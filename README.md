# Political Bias Detection in News Text

Fine-tuning a transformer to classify news sentences as **biased / non-biased**, with a research-grade evaluation framework that asks the harder question: *does the model actually learn linguistic bias signals, or just recognize which outlet wrote the sentence?*

> **Source code is private.** This repo documents architecture, methodology, and results. Code available on request.

---

## The Research Question

Most bias classifiers report a single F1 score and stop there. This project goes further:

**If you train on outlets A–N and test on held-out outlet O, does performance collapse?**

A large, statistically significant drop means the model learned *publication fingerprints* — stylistic artifacts of specific outlets — rather than transferable linguistic cues for bias. The outlet-holdout and topic-holdout ablations are the central contribution; the headline is the **generalization gap**, not the raw accuracy.

---

## Results (Experiment 1 — Binary Detection)

Evaluated on BABE (~3,700 expert-annotated sentences), 3 random seeds, test set touched once per model.

| Metric | Mean ± Std | 95% CI range |
|---|---|---|
| Test Macro F1 | **0.870 ± 0.005** | [0.829, 0.907] |
| Test Biased-class F1 | **0.880 ± 0.004** | [0.835, 0.917] |

Bootstrap 95% CIs reported per seed. Ablation results (outlet-holdout, topic-holdout) pending a full Kaggle run.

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
- If the outlet-holdout gap is large, the model has partially learned fingerprints — that is a finding to report, not a failure to hide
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
