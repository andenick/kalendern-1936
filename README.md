# Kalendern 1936 — Stockholm Tax Directory Extraction

Pipeline code to structure-extract Swedish *Taxeringskalender* (tax directories) into
per-person tax records. The flagship target is the 1936 Bonnier *Taxeringskalender* for
Greater Stockholm (high-income taxpayers, A–Ö by surname, two columns per page); the same
year-agnostic runner also handles earlier GUB-digitised volumes (1912, 1914) that ship with
an embedded OCR text layer.

This is a **code-only** release. The ~18.6 GB of page scans and OCR model weights are
**not** included — see [`data/MANIFEST.md`](data/MANIFEST.md) for sources.

## What it does

Two volume "kinds" (see `Technical/volumes.json`):

- **`ocr_pdf`** (GUB digitisations, e.g. 1912/1914): mine the embedded OCR text layer →
  word extraction → page classification → record parsing. CPU-only.
- **`image_scans`** (e.g. 1936 SSA photographs): an image OCR pipeline —
  preprocess → gutter/column split → multi-engine OCR (and/or a GGUF VLM such as dots.ocr
  served via llama.cpp) → consensus fusion → semantic parsing → A–Ö / income QA.

```
gutter-split -> per-column OCR [multi-engine + optional VLM] -> consensus fusion
            -> Python semantic rules (emdash / Hustru / parish / A.-B.) -> A-Ö & income QA
```

## Repository layout

- `Technical/run_volume.py` — year-agnostic entry point (`--list`, `--volume <id>`)
- `Technical/volumes.json` — volume registry
- `Technical/pipeline/` — image pipeline stages (`s0`–`s6`, assemble, parse, agreement report)
- `Technical/gub/` — GUB PDF-text path (extract / quality / parse) + dataset/LoRA tooling
- `Technical/ocr_engines/` — per-engine runners (PaddleOCR, docTR, Tesseract, Kraken, …)
- `Technical/vlm/` — llama.cpp GGUF VLM serving + prompts (`serve_model.ps1`)
- `Technical/run_surya.py` — Surya layout/recognition smoke run

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# then install whichever OCR engines you intend to run (see requirements.txt comments)
```

### Environment variables

Inputs are read from `DATA_ROOT`; **everything written** goes under `OUTPUT_ROOT` —
final tables and reports *and* the intermediates (per-page words JSON, rendered page
images, column crops, the bake-off crop manifest, the LoRA training pairs). `DATA_ROOT`
is treated as read-only and the checkout is never written into, so pointing `OUTPUT_ROOT`
at a scratch disk relocates the entire working set. Source material is expected at
`<DATA_ROOT>/Inputs/...` (e.g. `Inputs/GUB0128142.pdf`, `Inputs/Images/`), matching the
`source_pdf` / `image_dir` entries in `Technical/volumes.json`. The one root that is not
derived from these two is `GOLD_DIR`, which is a root of its own but is still anchored on
the repository — it defaults to `<repo>/data/gold`, not to the working directory.

| Variable | Purpose | Default |
|---|---|---|
| `DATA_ROOT` | read-only tree holding the source scans / PDFs, read as `<DATA_ROOT>/Inputs/...` | the repository root |
| `OUTPUT_ROOT` | tree everything is written under, intermediates included | `<repo>/Outputs` |
| `NATIVE_PY` | Python interpreter for CPU OCR steps | current interpreter |
| `CONSENSUS_HARNESS` | dir containing `consensus_entropy.py` (multi-engine fusion); a dependency-free fallback is embedded | unset → fallback |
| `LLAMA_SERVER` | path to a llama.cpp `llama-server` build (VLM serving) | `llama-server.exe` on PATH |
| `MODELS_DIR` | dir holding the GGUF OCR/VLM model files | `models` |
| `SERVE_CONFIG` | path to the VLM serve config used by `Technical/vlm/serve_model.ps1` (copy `Technical/vlm/serve_config.json.example`) | `Technical/vlm/serve_config.json` |
| `GPU_GUARD_PATTERN` | regex; if any `python.exe` command line matches, `serve_model.ps1` aborts instead of contending for the GPU | unset → no guard |
| `GOLD_DIR` | human-verified gold pages (training/eval); a root of its own, written by `gub/build_gub_dataset.py` and read back by `gub/train_taxkal_lora.py` | `<repo>/data/gold` |
| `MODEL_DIR` | base model for LoRA fine-tuning | `models/LightOnOCR-2-1B` |
| `EVAL_HARNESS` | dir containing eval `scorers` (optional) | unset |
| `TESSERACT_EXE` | Tesseract binary | the standard Windows install path if present, else `tesseract` on `PATH` |
| `KRAKEN_EXE` | Kraken binary | in-repo `experiments/kraken_venv` if present, else `kraken` on `PATH` |
| `KRAKEN_MODELS` | dir of Kraken `*.mlmodel` recognition models | `Technical/experiments/kraken_models` |
| `MEDIATOR_ENDPOINT` | served-VLM endpoint used by `gub/mediate_local.py --mode vlm` | `http://127.0.0.1:8080` |

Copy `.env.example` to `.env` and edit it (or export the variables in your shell), then check
the setup:

```bash
python scripts/check_setup.py   # prints OK / MISSING <name>: <how to fix>; exit 1 if DATA_ROOT is missing
```

The folder locations are resolved in one module, `paths.py`: command-line value, environment
variable, `.env`, then a default inside the repository.

### Run

```bash
python Technical/run_volume.py --list                   # works from a clean clone
python Technical/run_volume.py --volume taxkal_1912     # needs that volume's source PDF
```

### What is runnable from a clone, and what is not

Be aware before you start:

- **`--list`** works with nothing installed beyond `requirements.txt`.
- **The 1912 / 1914 `ocr_pdf` path is fully automated** (`gub_extract` → `gub_quality` →
  `parse_taxkal`) once you supply the volume's source PDF at the path named in
  `Technical/volumes.json`. See [`data/MANIFEST.md`](data/MANIFEST.md) for where to get it.
- **The 1936 `image_scans` path is NOT automated.** `run_volume.py --volume stockholm_1936`
  prints a manual step list and runs nothing. The step that drives a served VLM over every
  column crop is done by a batch driver that is **not part of this repository** — you must
  supply your own. The stages either side of it (`run_crop_all`, `run_tess_all`,
  `run_assemble_all`, `kalendern_parse`) are shipped and run on their own.
- **Two modules need an external component that does not ship here**:
  `pipeline/s3_fuse.py` and `gub/mediate_local.py` require a `consensus_entropy` module
  (point `CONSENSUS_HARNESS` at it); `mediate_local.py --mode vlm` additionally requires an
  `http_client` module. Both import cleanly and fail with an explicit message telling you
  what is missing — they never silently degrade. `pipeline/agreement_report.py` computes
  gold-free cross-engine agreement with a **self-contained fallback** and needs nothing
  external.
- **`pipeline/s5_correct.py` (LM post-correction) is optional and not wired into any
  runner**; call it directly if you want it.

## API keys — bring your own

The pipeline runs **locally/offline** and needs **no API keys**. Heavy OCR/VLM models are
downloaded by their respective libraries (e.g. Hugging Face / PaddleOCR) on first use; if a
model is gated, set that library's standard auth (e.g. `HF_TOKEN`) per its own docs.

## Data

The source images (Stockholm Stadsarkiv photographs) and GUB digitisations are described in
[`data/MANIFEST.md`](data/MANIFEST.md). No data ships in this repository.

## License

Dual-licensed:

- **Code** (everything under `Technical/`, plus scripts and tooling) — **MIT**.
- **Data & documentation** produced by this project — **CC BY 4.0**.

Full text in [`LICENSE`](LICENSE); the split is summarised in [`LICENSES.md`](LICENSES.md).
Source page scans, GUB digitisations and OCR/VLM model weights keep their own terms — none
of them are redistributed here.

## Citation

See [`CITATION.cff`](CITATION.cff).
