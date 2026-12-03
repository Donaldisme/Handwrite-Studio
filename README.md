# Handwrite Studio — Personalized Handwriting Synthesis & Worksheet PDF Compositor

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/ML-PyTorch%20Stroke%20Synthesis-EE4C2C?logo=pytorch&logoColor=white)
![Web UI](https://img.shields.io/badge/Collector-HTML5%20Canvas%20%2B%20Local%20Studio-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

**Handwrite Studio** is an end-to-end handwriting synthesis and document composition toolkit that renders English prose, mathematical expressions (fractions, exponents, radicals, inequalities), and structured steps into natural, personalized handwritten pages and overlays them cleanly onto worksheet PDFs.

<p align="center">
  <img src="docs/assets/compose-demo.png" alt="Handwrite Studio Synthesized Math and English Worksheet Demo" width="760">
</p>

## System Pipeline

```mermaid
flowchart LR
    A["Interactive Stroke Collector<br/>artifact_collector.html + collect_server.py"] --> B["Glyph & Stroke Bank Builder<br/>build_bank.py / 01_handwriting_data_pipeline.ipynb"]
    B --> C["Neural / Procedural Stroke Engine<br/>02_train_handwriting_model.ipynb"]
    C --> D["Math & Text Layout Compositor<br/>studio/ + tools/"]
    D --> E["High-DPI Handwritten PDF / PNG<br/>Worksheet Overlay or Blank Sheet"]
```

## Key Capabilities

- **Personalized Stroke Capture (`artifact_collector.html`, `collect_server.py`)**: Browser-based pressure/stroke collector for capturing custom alphanumeric and mathematical glyph banks.
- **Mathematical Layout Engine**: Supports inline equations, stacked fractions (`p/q`, `(2x+1)/(x-4)`), superscripts (`x³`), square roots (`√(x+1)`), and multi-line derivations with natural baseline jitter and kerning variation.
- **Training & Data Pipeline Notebooks (`notebooks/`)**: Complete reproducible notebooks for dataset preprocessing (`01_handwriting_data_pipeline.ipynb`), custom glyph collection (`01b_collect_own_handwriting.ipynb`), and PyTorch model training (`02_train_handwriting_model.ipynb`).
- **Studio & CLI Compositor (`studio/`, `tools/`)**: Renders directly onto existing PDF worksheets or generates standalone handwritten answer sheets.

## Repository Structure

```text
├── notebooks/
│   ├── 01_handwriting_data_pipeline.ipynb
│   ├── 01b_collect_own_handwriting.ipynb
│   └── 02_train_handwriting_model.ipynb
├── studio/                  # Interactive local studio web server & layout engine
├── tools/                   # PDF rendering, math layout, and glyph utilities
├── artifact_collector.html  # Browser-based handwriting stroke collector
├── collect_server.py        # Local backend for saving collected stroke artifacts
├── build_bank.py            # Compiles personal glyph banks from collected samples
└── docs/assets/             # Rendered handwriting synthesis showcase
```
