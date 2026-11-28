# Arena submission plan: <MODEL_NAME>

> Instantiate by copying this file to
> `speech-spoof-bench/docs/plans/<YYYY-MM-DD>-<model-slug>-arena-submission.md`
> and filling every `<...>` placeholder. Delete this quote block.
>
> The **"Plan (reviewed at the gate)"** section is what the user approves — fill it
> *before* building anything. Everything under **"Execution log"** is filled
> autonomously as the per-dataset cycle runs (the audit trail).

---

# Plan (reviewed at the 🚦 PLAN GATE — before any wrapper/compute)

- **Source repo:** <https://github.com/...>
- **Model name / slug:** <Name> / <name-slug>  (slug MUST be lowercase; must not clash with a dataset name)
- **Checkpoint:** <which checkpoint + why "best"; local path; missing → BLOCKED, ask>
- **Paper:** <arxiv_id / url, or "none — unpublished tier">
- **params_millions:** <n, or "count after load">
- **Training data:** <corpora + splits trained on (incl. any eval/test splits); overlapping Arena datasets → `system.trained_on` / `provenance.yaml` models: entry, or "none">
- **Date:** <YYYY-MM-DD>

## Wrapper approach
- Base class: <SimpleAntiSpoofingModel | AntiSpoofingModel (batched)>
- **Bona-fide score** = <which model output; higher must mean more bona fide>
- Input window: <e.g. fixed first-N-sample crop; no resampling>
- Source files ported: <_net.py origin, any reuse from a reference model>

## Datasets (dynamic discovery) + cycle order
- Discovered (`benchmarks/*/` dirs with `eval.yaml`): <list>
- **Cycle order (smallest/cheapest first):** <DS1, DS2, ...>  (DeepVoice before EmoSpoofTTS/LRLspoof)

## 🚦 PLAN GATE — present the above; await explicit OK. Build/compute nothing before this.

---

# Execution log (filled autonomously after approval)

## Setup (one-time)
- [ ] Wrapper built (`_net.py`, `<model>.py`, `meta.yaml`, `sweep.py`, `test_<model>.py`); unit tests pass (incl. `batch_size > 1`)
- [ ] Datasets registered locally (`local list` confirms); never `--no-local`
- [ ] Batch size tuned on one RTX 4070 Ti Super (index from `nvidia-smi -L`; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx>`); `batch_size = <n>`
- [ ] Model added to `MODEL_MAP` (EmoSpoofTTS) + `MODELS` (LRLspoof) drivers
- [ ] TRT engine per GPU model in use; full-dataset parity |ΔEER| ≤ 0.25, Spearman ≥ 0.999
- [ ] Model repo `SpeechAntiSpoofingBenchmarks/<Model>` created; checkpoint uploaded (pinned `<sha>`)

## Per-dataset cycle (ONE MR at a time; skip-and-continue on failure)

| # | Dataset | EER% | skipped | reproduce Δ | MR | verify-pr | merged | badge | outcome / skip reason |
|---|---------|-----:|--------:|------------:|----|-----------|--------|-------|-----------------------|
| 1 | <DS> | | | | #<N> | | | | LIVE / SKIPPED:<why> |
| 2 | ... | | | | | | | | |

(Self-check before each MR: sane EER, `n_skipped ≈ 0`, reproduce self-consistency.
Fail → SKIP this dataset, fill the reason, continue. Red verify-pr → SKIP, leave MR
open. Fill `reproduction: match: scoring` at merge.)

## Final report
- Live on Arena: <list + tier/rank from `/badge/<slug>/tier.json`>
- Skipped: <dataset + reason each>  (all same reason → flag systemic wrapper bug)

## Notes / guideline discrepancies
- <record any official-doc inaccuracies; propose fix + ask before editing official docs>
