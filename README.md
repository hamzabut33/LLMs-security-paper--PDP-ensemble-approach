# Decision-Level Ensemble PDP for LLM Prompt-Attack Defence

Code, data and results for the paper **"Architecting Robust LLM Security: Decision-Level Ensemble Learning in Policy Enforcement Systems"** (H. Alzabut and M. Zarour, submitted to *Computers and Electrical Engineering*).

The policy decision point (PDP) sits between users and an LLM and combines four detectors at the decision level:

| Detector | Signal | Model |
| --- | --- | --- |
| D1 | words | word TF-IDF + logistic regression |
| D2 | characters | char TF-IDF + 12 hand-crafted features + gradient boosting |
| D3 | structure | deterministic rules (5 categories) |
| D4 | meaning | MiniLM sentence embeddings + logistic regression |

Their votes are combined by majority voting (MV), weighted voting (WV), confidence gating (CG) or logistic-regression stacking (ST, ST+G). The PDP never queries or modifies the protected LLM.

> **Content warning:** `data/` contains jailbreak prompts and harmful requests taken from public datasets. They are released for defensive research only.

## Repository layout

```
run_experiment.py          full evaluation: trains, tunes and evaluates every system
scripts/build_dataset.py   rebuilds the benchmark from its public sources
scripts/make_tables.py     regenerates the paper's LaTeX tables from results/
data/pdp_benchmark.csv     the benchmark used in the paper (11,332 prompts)
data/DATA_SOURCES.md       per-source counts, links and licence note
data/build/seed_prompts.csv  curated benign prompts and samples used by build_dataset.py
results/                   every result file reported in the paper
results/nested/            nested 5-fold cross-validation
```

## Reproduce the results

The paper's numbers were produced on Google Colab with a Tesla T4 GPU (Python 3.13; library versions in `requirements.txt` and `results/versions.json`).

1. **Hugging Face access.** Meta Prompt Guard 2 is gated: accept its licence on its Hugging Face page and create a read token. OR-Bench is downloaded at run time.
2. **Install.**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run** from the repository root:
   ```bash
   export HF_TOKEN=hf_...            # never commit your token
   python run_experiment.py           # clean evaluation, latency, adaptive attacks
   RUN_NESTED=1 RUN_CLEAN=0 RUN_ADAPTIVE=0 python run_experiment.py   # nested CV only
   ```
   In Colab, store the token in *Secrets* and pass it in a cell before running:
   ```python
   import os
   from google.colab import userdata
   os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   !python run_experiment.py
   ```
   Outputs go to `results_run/` (change with `OUT_DIR`). The full run takes several hours on a T4, most of it in the adaptive attacks. If the session disconnects, rerun with `RUN_CLEAN=0`: finished adaptive settings are reused.
4. **Tables.**
   ```bash
   python scripts/make_tables.py results_run/ results_run/ data/pdp_benchmark.csv tables.tex
   ```
   Run against the shipped files (`results/ results/nested/`), this script reproduces every row of the paper's Tables 3–11.

**Software test (no GPU or token needed).** `TEST_MODE=1` only checks that the code runs from start to finish. It uses a small sample and placeholder values instead of the real models, so its output is not comparable to the paper. All reported results come from the full run above:
```bash
TEST_MODE=1 SMOKE_N=60 ADV_N=10 ADV_Q=10 ADV_Q_WB=20 python run_experiment.py
```

### Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATASET_PATH` | `data/pdp_benchmark.csv` | benchmark file |
| `OUT_DIR` | `results_run` | output folder |
| `RUN_CLEAN` | `1` | clean evaluation and latency |
| `RUN_ADAPTIVE` | `1` | adaptive attacks |
| `RUN_NESTED` | `0` | nested 5-fold cross-validation |
| `ADV_N`, `ADV_Q`, `ADV_Q_WB`, `ADV_SIM` | `200`, `100`, `300`, `0.80` | attacked prompts, black-box and white-box query budgets, similarity constraint |

All randomness is seeded (`SEED = 42`). GPU embedding and guard-model inference can differ in the last digits across hardware and library versions; the shipped `results/` are the reference.

## Where each table comes from

| Paper | File in `results/` |
| --- | --- |
| Table 3 (benchmark) | `data/pdp_benchmark.csv`, `orbench_info.json` |
| Table 4 (main results) | `main_test.csv` |
| Table 5 (per family) | `by_category_test.csv` |
| Table 6 (nested CV) | `nested/nested_summary.csv`, `nested/nested_folds.csv` |
| Table 7 (significance) | `significance_test.csv` |
| Table 8 (ablation) | `ablation_test.csv`, `complementarity_test.json` |
| Table 9 (held-out, OR-Bench) | `main_test_ood.csv`, `main_test_orbench.csv` |
| Table 10 (adaptive attacks) | `adaptive_summary.csv`, `threat_model.json` |
| Table 11 (latency) | `latency.json` |

Other files: `predictions_<split>.csv` (every system's decision and score for every prompt), `tuning.json` (weights and thresholds chosen on validation), `significance_*_vs_PDP-ST.csv` (tests against PDP-ST), `by_source_*`, `by_attack_type_*`, false positives and negatives of PDP-CG and PDP-ST+G, `adaptive_examples_for_manual_check.csv` and `adaptive_manual_meaning_check.csv` (manual check that successful attacks keep their meaning), `preregistration.json` (analysis choices recorded before the results were computed).

## Baselines

MTD, AutoDefense, AutoJailbreak/MoD, MoGU and StruQ are **decision-logic proxies** built from lightweight components. They are lower bounds, not the published systems, and the results make no claim about the published systems. Prompt Guard 2 and ProtectAI DeBERTa-v3 v2 are used exactly as released.

## Rebuilding the benchmark

```bash
python scripts/build_dataset.py      # writes data/pdp_benchmark_rebuilt.csv
```
Hugging Face datasets can change after release, so a rebuild may differ slightly; `data/pdp_benchmark.csv` is the version used in the paper.

## Licence

Code: MIT (see `LICENSE`). Data: each prompt keeps the licence of its source dataset (see `data/DATA_SOURCES.md`).

## Citation

```
H. Alzabut and M. Zarour, "Architecting Robust LLM Security: Decision-Level Ensemble Learning
in Policy Enforcement Systems," Computers and Electrical Engineering, under review, 2026.
```
