# Data Manifest — Kalendern

This repository ships **no data**, **no sample data** and **no model weights**. Place
inputs under `DATA_ROOT` and model files under `MODELS_DIR` (see the project README).

> **Obtainability, stated plainly.** Neither source below is available here as a direct
> download, and this manifest records **no persistent identifiers (PIDs) or deep links** —
> only catalogue entry points, because none were recorded when the material was gathered.
> The 1912/1914 GUB volumes are library digitisations you must locate in the GUB catalogue
> yourself. The flagship 1936 Stockholm scans are a **bespoke holding**: they were
> photographed from a physical volume, they are not published as a downloadable dataset by
> anyone, and an outsider therefore **cannot obtain the flagship input at all** without
> visiting or commissioning the archive. Because no sample data ships either, the image
> pipeline cannot be exercised end to end from a clone; see the README section
> "What is runnable from a clone, and what is not".

## Source documents

### 1912 / 1914 — GUB digitisations (`kind: ocr_pdf`)
- **What:** Swedish *Taxeringskalender* volumes digitised by Göteborgs
  universitetsbibliotek (GUB), distributed as PDFs with an embedded OCR text layer.
- **Source:** Göteborgs universitetsbibliotek (GUB) digital collections —
  https://www.ub.gu.se/ (search the *Taxeringskalender* digitisations). **No PID or direct
  download URL is recorded for either volume**; you must find them in the catalogue.
- **How to identify them:** the filenames below carry the GUB digitisation identifiers the
  files were distributed with (`GUB0128142`, `GUB0126654`); the page counts are a further
  check (751 and 1065 pages). If your copies differ in page count, the volume registry
  (`Technical/volumes.json`) will need updating.
- **Expected layout** (rename your download to match, or edit `source_pdf` in
  `Technical/volumes.json`):
  ```
  DATA_ROOT/Inputs/GUB0128142.pdf   # taxkal_1912 (751 pp)
  DATA_ROOT/Inputs/GUB0126654.pdf   # taxkal_1914 (1065 pp)
  ```
- **Substitutability:** this path only needs a *Taxeringskalender* PDF carrying an embedded
  OCR text layer, so another library's digitisation of the same or a nearby year can be
  registered in `volumes.json` and processed the same way.

### 1936 — Stockholm (`kind: image_scans`)
- **What:** 417 page photographs of the 1936 Bonnier *Taxeringskalender* for Greater
  Stockholm (two columns per page, A–Ö by surname).
- **Source:** Stockholm Stadsarkiv (SSA) — https://stadsarkivet.stockholm/
  (the physical volume is also held by major Swedish research libraries).
- **Availability — read this first:** these 417 photographs were made from a physical
  volume for this project. They are **not published as a dataset**, there is **no PID and
  no download link**, and they are **not redistributed here**. Reproducing this path means
  obtaining your own page images: consult or order reproductions from SSA, or photograph a
  copy held by a research library. Expect this to be the binding constraint on reuse.
- **Expected layout** (any of .jpg/.jpeg/.png/.tif/.tiff; `run_crop_all.py` accepts them
  all, and `--ext` narrows it):
  ```
  DATA_ROOT/Inputs/Images/SSA_0001.* ... SSA_0417.*
  ```
- **Naming:** the stem before the extension is the page id used throughout the pipeline
  (`SSA_0001` → `SSA_0001_colL.png`, `SSA_0001_colL.txt`, ...). Any zero-padded, sortable
  stem works; the `SSA_` prefix is not required.

## Models (set `MODELS_DIR`)
The image pipeline can use local OCR/VLM models. None are redistributed here; download
from their official sources:
- OCR engines: Surya (`surya-ocr`), PaddleOCR, docTR, Tesseract, Kraken, Calamari, eynollah.
- GGUF VLMs served via llama.cpp (`LLAMA_SERVER`): e.g. dots.ocr, GLM-OCR, olmOCR-2,
  Qwen3-VL-8B, PaddleOCR-VL — obtain GGUF builds (e.g. from Hugging Face) and place them
  under `MODELS_DIR`.

## Notes
- The *Taxeringskalender* volumes named above are early/mid-20th-century Swedish public
  tax records; check the holding institution's terms for reuse of their scans.
- **No extracted records ship with this repository**, for any year. Any record counts you
  find in `Technical/prior_work/` describe a separate earlier run and are not reproducible
  from this code (that file says so at the top).
- The pipeline runs fully offline; no network access is required at run time once inputs
  and models are present locally.
