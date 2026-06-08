# Political Bias Detection in News Text

Fine-tuning a transformer to classify news sentences as **biased / non-biased**, with a research-grade evaluation framework that asks the harder question: *does the model actually learn linguistic bias signals, or just recognize which outlet wrote the sentence?*

> **Source code is private.** This repo documents architecture, methodology, and results. Code available on request.

---

## The Research Question

Most bias classifiers report a single F1 score and stop there. This project goes further:

**If you train on outlets A–N and test on held-out outlet O, does performance collapse?**

A large, statistically significant drop means the model learned *publication fingerprints* — stylistic artifacts of specific outlets — rather than transferable linguistic cues for bias. The outlet-holdout and topic-holdout ablations are the central contribution; the headline is the **generalization gap**, not the raw accuracy.

---

## Results

All experiments complete. Numbers traced to timestamped `results/*.json` in the private repo.

### Experiment 1 — Binary Detection (biased / non-biased)

Evaluated on BABE (~3,700 expert-annotated sentences), 3 random seeds, test set touched once per model.

| Metric | Mean ± Std | 95% CI range |
|---|---|---|
| Test Macro F1 | **0.870 ± 0.005** | [0.829, 0.907] |
| Test Biased-class F1 | **0.880 ± 0.004** | [0.835, 0.917] |
| ROC AUC | **0.937** | (seed 42) |
| PR AUC | **0.956** | (seed 42) |
| Biased F1 @ tuned threshold | **0.919** | threshold = 0.40, seed 42 |

### Experiment 2 — Factuality Classification (3-class)

`factual` / `somewhat` / `opinionated` from BABE's real `label_opinion` annotations.

| Metric | Mean ± Std |
|---|---|
| Test Macro F1 | **0.794 ± 0.024** |

### Experiment 3 — Generalization Ablations (the central finding)

The headline metric is the **gap** = in-distribution macro F1 − held-out macro F1, measured by the same trained model on matched test sets.

**Outlet holdout (9 folds):**

| | Value |
|---|---|
| Mean in-dist macro F1 | 0.859 |
| Mean held-out macro F1 | 0.783 |
| **Mean gap** | **0.076 ± 0.047** |
| Folds significant (p < 0.05) | **5 / 9** |

Largest gaps: Federalist (+0.134, p=0.010), Reuters (+0.119, p<0.001), Fox News (+0.098, p=0.010), USA Today (+0.095, p=0.024), MSNBC (+0.076, p=0.040).

**Topic holdout (22 folds):**

| | Value |
|---|---|
| Mean in-dist macro F1 | 0.870 |
| Mean held-out macro F1 | 0.835 |
| **Mean gap** | **0.036 ± 0.069** |
| Folds significant (p < 0.05) | **4 / 22** |

Topic fingerprinting is weaker and less consistent than outlet fingerprinting. Some topics (gun control, vaccine) show negative gaps — the model generalizes *better* to those topics than in-distribution, likely because their vocabulary is distinctive enough to learn from.

### vs. GPT-4o-mini Zero-Shot Baseline (200 seeded test sentences)

| Model | Macro F1 | Biased F1 |
|---|---|---|
| GPT-4o-mini (zero-shot) | 0.778 | 0.829 |
| DeBERTa-v3-base (fine-tuned) | **0.870** | **0.880** |
| **Improvement** | **+9.2 pp** | **+5.1 pp** |

---

## Features

| Component | Description |
|---|---|
| **Binary classifier** | DeBERTa-v3-base fine-tuned on biased/non-biased sentence labels |
| **Factuality classifier** | 3-class (`factual` / `somewhat` / `opinionated`) using BABE's `label_opinion` annotations |
| **Outlet-holdout ablation** | Leave-one-outlet-out evaluation with matched in-distribution control |
| **Topic-holdout ablation** | Leave-one-topic-out; checks if bias signals are topic-general |
| **Statistical testing** | Bootstrap 95% CIs + McNemar/gap significance on ablation gaps |
| **SHAP explanations** | Token-level attributions → highlighted HTML showing which words drove "biased" |
| **Article pipeline** | Sentence-tokenize an article, score each sentence, return overall bias score + flagged spans |
| **LLM baseline** | Zero-shot GPT comparison on 200 seeded test sentences |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Data Layer                            │
│  BABE (HuggingFace)  ──►  data.py  ──►  harmonized schema   │
│  MBIC (optional CSV)        │           (text, label,        │
│                             │            outlet, topic,      │
│                             ▼            opinion_label)      │
│                     train/val/test.parquet  (fixed splits)   │
└──────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                      Training Layer                          │
│  configs/*.yaml  ──►  train.py  ──►  HF Trainer             │
│  (exp1_binary,          │            DeBERTa-v3-base          │
│   exp2_opinion,         │            multi-seed + bootstrap  │
│   exp3_ablations)       ▼            CIs                     │
│                  models/<run>/seed<N>/                       │
└──────────────────────────────────────────────────────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
┌─────────────────┐  ┌─────────────┐  ┌────────────────────┐
│  evaluate.py    │  │ ablations.py│  │   explain.py        │
│  Metrics,       │  │ Outlet +    │  │   SHAP token        │
│  calibration,   │  │ topic       │  │   attributions →    │
│  PR/ROC, tuned  │  │ holdouts,   │  │   HTML highlight    │
│  threshold      │  │ gap + sig.  │  └────────────────────┘
└─────────────────┘  └─────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  pipeline.py    │
                    │  Article-level  │
                    │  bias analyzer  │
                    └─────────────────┘
```

---

## Tech Stack

- **Model**: `microsoft/deberta-v3-base` (HuggingFace Transformers)
- **Training**: PyTorch + HuggingFace `Trainer`, `datasets`
- **Metrics**: scikit-learn, scipy, custom bootstrap CI engine
- **Explainability**: SHAP (token-level attributions)
- **NLP utility**: NLTK sentence tokenizer
- **LLM baseline**: OpenAI API (zero-shot, seeded 200-sample comparison)
- **Compute**: Kaggle T4 GPU (single card, ~2–3 hrs full pipeline)
- **Config**: YAML with inheritance (`extends: base.yaml`)
- **CI**: GitHub Actions — ruff lint, pytest, CPU smoke test on every push

---

## Dataset

**BABE** (`mediabiasgroup/BABE` on HuggingFace) — ~3,700 sentences expert-annotated for bias, with `outlet` (18 publications) and `topic` (23 topics) metadata. Fully public and reproducible; no manual download required.

**MBIC** — optional supplement (no longer has a standalone repo). Drop a local CSV to include it; omit for a fully reproducible BABE-only build.

---

## Reproducibility

- `seed=42` everywhere (torch, numpy, random, train_test_split)
- Fixed train/val/test splits saved to `data/processed/` — all experiments run on identical data
- Every run logs its full resolved config + metrics to a timestamped `results/*.json`; nothing overwrites prior results
- `RESULTS.md` is generated from those JSONs — never hand-edited

---

## Honest Limitations

- Labels are human annotator judgments, not objective ground truth — we model *perceived* bias
- ~3,700 sentences is small; single-seed estimates are within noise (hence multi-seed + CIs)
- Center/neutral text is hardest to classify; expect lower recall on non-biased examples
- **Outlet fingerprinting is real**: 5/9 outlet-holdout folds are significant — the model does partially learn publication style. Reuters and Federalist show the largest drops (0.119 and 0.134 gap). This is a finding, not a failure
- **Topic fingerprinting is weak**: only 4/22 topic-holdout folds are significant, and some topics generalize *better* OOD — the bias signal appears more topic-robust than outlet-robust
- Left/right direction classification is out of scope (contested labels, weaker data)

---

## Repository Layout (private source)

```
configs/          yaml configs (one per experiment, extends base.yaml)
data/             raw downloads + harmonized splits (gitignored)
notebooks/        kaggle_runbook.ipynb — one-click end-to-end run
results/          logged metrics + plots (checked in)
scripts/          smoke_test.sh, make_results_table.py
src/              training, evaluation, ablation, explanation, pipeline
tests/            pytest unit suite (~CI-enforced)
```
