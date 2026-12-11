# CLAUDE.md — FYP project brief (read at the start of every session)

## Who / where
- Hamad Ali (BSCS-HC-134, ML-HYD-FL23/BSCS-132), final-year BSCS, NUML Hyderabad campus.
- Group: Haseebullah Khan (ML-HYD-FL23/BSCS-115), Fizza Siddiqui (ML-HYD-FL23/BSCS-138). Neither codes; they do research, data verification, slides, logbook and manual inspection.
- Supervisor: Ms. Javiriya Hameed Arain.
- Hamad does all the technical work. Explain decisions so he can defend them in front of the committee.

## The project
**Flood Extent Mapping from Sentinel-1 SAR Imagery with Improved Cross-Region Generalisation.**

Deep learning models segment flood water from Sentinel-1 radar well when training and test data come from the same flood events, but accuracy drops on events and regions absent from training, because radar backscatter varies with terrain, soil and land cover. This loss has not been measured under one controlled protocol, the available fixes have not been compared against each other, and no evaluation exists for Pakistan.

**Research question:** can a flood segmentation model be trained so it still works accurately on flood events and regions it has never seen?

**Framing rule:** this is an *investigation into whether* techniques reduce the gap. It does not promise a specific numerical improvement. A small or zero improvement is a valid, reportable result.

## Method pipeline
1. Train U-Net (ImageNet-pretrained encoder) on the Sen1Floods11 hand-labelled subset under the CONVENTIONAL protocol → within-dataset baseline IoU.
2. Leave-one-event-out (LOEO): retrain with each flood event withheld, evaluate on the withheld event → **the generalisation gap** = IoU(within-dataset) − mean IoU(held-out events). This is the core result.
3. Mitigations, each applied individually under the identical protocol: stronger augmentation; multi-dataset training with Kuro Siwo; test-time domain adaptation (CIM-TTDA style).
4. Validate on Pakistan 2022 (Sindh/Balochistan) and 2025 (Punjab/KP).
5. Web app: upload a Sentinel-1 tile → flood mask + inundated area in km². CPU inference.

**Split rule (non-negotiable):** every experiment that measures performance on unseen events uses splits **by flood event, never random**. A random split puts tiles from one event on both sides and inflates results.
The ONLY exception is the conventional within-dataset baseline (step 1), which deliberately uses the official Sen1Floods11 split so we can measure how much that inflation is. Label it clearly as "conventional" everywhere.

## Data
| Source | Where | Notes |
|---|---|---|
| Sen1Floods11 v1.1 | `gs://sen1floods11/v1.1/` (also HTTPS: `https://storage.googleapis.com/sen1floods11/...`) | 4,831 chips, 512×512, 11 events; 446 hand-labelled. Paths: `data/flood_events/HandLabeled/{S1Hand,LabelHand,S2Hand}`, splits at `splits/flood_handlabeled/`. ~14 GB full; we only need S1Hand + LabelHand (well under 2 GB). Verify paths by listing the bucket. |
| Kuro Siwo | `github.com/Orion-AI-Lab/KuroSiwo`, `scripts/download_kuro_siwo.sh` | 43 events, CC BY. Multi-dataset training + cross-dataset test. Not needed for the 40% prototype. |
| Sentinel-1 GRD, Pakistan | Copernicus Browser (`browser.dataspace.copernicus.eu`) | Free. GRD not SLC. Aug–Sep 2022; Jun–Sep 2025. Not needed for the 40% prototype. |
| TU Wien Pakistan 2022 | DOI 10.48436/zvvmh-nan78 | CC BY 4.0. `flood_frequency.tif` (60 MB) for figures; `FLOOD-HM-MASKED.zip` (347 MB) for date-matched validation, in Equi7Grid (needs reprojection). Values 0=no flood, 1=flood, 255=masked. |

- SAR GeoTIFFs are in dB, bands VV and VH. Normalisation ranges: VV [-23, 0], VH [-28, -5]. Labels: -1 nodata (ignore in loss and metrics), 0 not water, 1 water. Sen1Floods11 pixels are 10 m.
- The event name is the filename prefix before the first underscore (e.g. `Bolivia_...`). Verify on the real files.
- **Open question to check:** whether "Pakistan" is one of the 11 Sen1Floods11 events. Research Question 5.3 claims Pakistani riverine monsoon flooding is absent from the training data; if a Pakistan event exists, tell Hamad so the wording can be fixed.
- The proposal's Table 4 states 357/45/44 tiles (8/1/2 events) for the event-wise split. Compute the real numbers; never force them to match.

**Caveat to state in writing:** TU Wien masks are algorithm output validated against CEMS, not hand-annotated truth. The Pakistan comparison is against an independent reference product, not absolute ground truth. flood_frequency is aggregated 10 Aug – 23 Sep; don't compare it directly to a single-date model output.

## Metrics
IoU on the water class (primary), F1, precision, recall. Aggregate TP/FP/FN over the whole test set (also report mean per-tile IoU for reference). Each computed under both protocols. The headline number is the gap between them, and later how much each technique reduces it. Recall is weighted over precision: a missed flooded area costs more than a false alarm.

## Tooling / constraints
- Python, PyTorch, `segmentation-models-pytorch`, rasterio, FastAPI (+ React later; plain HTML/JS is fine for the 40% demo).
- GPU: Google Colab (T4) and Kaggle free tier (30 h/week). Disconnect when idle.
- Local machine: Windows, AMD RX 580, unusable for training (no CUDA, no ROCm for Polaris). Use it for writing code, CPU smoke tests and the CPU demo only. Do NOT download the full dataset locally; data lives on Google Drive and is downloaded inside Colab.
- Notebooks stay thin (clone repo, install, run `python -m src...`). All logic lives in `src/`. Do not try to attach an MCP to a Colab runtime.
- Long Colab runs must be resume-safe (skip runs whose results already exist on Drive).

## Repo layout
```
src/data.py  src/model.py  src/train.py  src/evaluate.py  src/utils.py
configs/*.yaml          # one file per experiment; every run identical except one variable
scripts/download_data.py
notebooks/colab_run.ipynb
app/                    # FastAPI + simple frontend, CPU inference
tests/                  # pytest
results/                # CSVs, summary.md, figures, split manifests
```
Why: the project is a controlled comparison across events and techniques, so every run must differ in exactly one variable. Configs + git history make that provable; notebook outputs do not. Commit after each working step.

## Rules for code and results
- Never invent or estimate results. Every number reported must come from an actual run.
- Code quality is marked by the committee (organisation, naming, modularity, comments): keep it clean and commented.
- Ask before anything destructive, before downloading more than ~2 GB, or when a step needs an account, token or Hamad's action. When Hamad must do something (e.g. run the Colab notebook), give exact numbered steps.

## Academic rules (NUML CS SOP)
- 40% progress evaluation: "40% of project work must be implemented", quantified by modules / functional requirements. Present the prototype as modules: data pipeline, training, evaluation, web demo.
- Four chapters (Ch1 Introduction, Ch2 Background and Existing Work, Ch3 Requirements Specification, Ch4 System Modelling) must be submitted countersigned by the supervisor, plus a supervisor-signed undertaking of 40% completion. Bring the meeting log or lose 50% of the presentation marks.
- References: IEEE format; recent literature (2023+) except the dataset paper (Sen1Floods11, 2020) and architecture paper (U-Net, 2015).
- Report formatting (SOP §3.8): A4; margins 1" top/bottom/right, 1.25" left; Times New Roman; chapter titles 18 pt bold; headings 16/14 down to 12 pt bold; body 12 pt, 1.5 line spacing, justified; separator page before each chapter; captions TNR 10 pt, table titles above, figure titles below, numbered by chapter (Figure 2.1); figures referred to in the text before they appear.
- Plagiarism: similarity ≤15%, AI-generated text ≤19%. Hamad writes the thesis prose himself; AI gives feedback, not paragraphs.
- SDGs: 9, 11 (target 11.5), 13 (target 13.1).

## Timeline
- 7th semester: Sep 2026 – Feb 2027. 8th: Mar – Aug 2027.
- Proposal + proposal defence: done (Oct 2026). Revised proposal submitted after DAC comments.
- **40% Progress Evaluation: Wednesday 16 December 2026** — four chapters + prototype + presentation.
- Triage: if something must be cut, cut the mitigation experiments, never the generalisation gap. "Gap measured, mitigations underway" is a credible 40% defence.

## Ch3/Ch4 note
SOP Appendix D is shaped for a CRUD app (use cases, database requirements, ER diagram, 4+1 views). This project is a training pipeline plus a one-screen upload tool. Use substitutes approved by the supervisor: pipeline / data-flow diagrams, an experiment design matrix as functional requirements, a use case for the web demo, and a written justification for sections that don't apply (e.g. no database).

## Open items
- Whether 2025 Pakistan reference flood maps exist (Copernicus EMS / UNOSAT). If not, validation falls back to 2022 alone.
- Whether all four source licences permit redistribution (for the supervisor's benchmark-release suggestion); if not, release split manifests + code, not imagery.
- Whether "Pakistan" is a Sen1Floods11 event (see Data).

## Today I'm working on
40% prototype for 16 Dec: data pipeline → conventional baseline → LOEO gap → web demo.
