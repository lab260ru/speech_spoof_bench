---
name: submitting-arena-model
description: Use when adding/submitting a new anti-spoofing model to the Speech Anti-Spoofing Arena leaderboard from a model source repo URL, when backfilling existing models onto new datasets, or when working under $ARENA_WORK/<Model>/. Triggers on a model source repo URL plus "add/submit this model to the arena".
---

# Submitting a model to the Arena

## Overview

Drive a new model from a source repo URL onto the Arena leaderboard.
**There is exactly ONE approval gate: the written plan.** You build nothing and
compute nothing before it. After the plan is approved, run the whole pipeline
**autonomously, one dataset at a time** — `compute → open PR → verify → merge →
badge → next dataset` — and report at the end. The authoritative steps live in the
repo's own docs; this skill is the controllable runbook over them.

Paths use the roots from `arena-maintainer` §1 (`$ARENA_DATASETS`, `$ARENA_MODELS`,
`$ARENA_WORK`, `$ARENA_PY`). Set them before anything else.

**Input:** a model source repo URL (e.g. `https://github.com/lab260ru/ResCapsGuard`).
Infer the rest: name and **slug (always lowercase)** from the repo name; paper from the
repo/README (none → unpublished tier); `params_millions` by counting checkpoint params.
**Check the name against dataset names** (manifest `core_set`/`extended` ids +
`SpeechAntiSpoofingBenchmarks/*` dataset repos): a model can't reuse a dataset's name
(the SONAR paper's model became **SONAR-Full** because `SONAR` is a dataset).

## Read these first (do not skip)

- `.claude/skills/arena-maintainer/SKILL.md` (+ `reference.md`) — roots, env, credentials, GPU
  rules, the landing path and known traps. Load it before this runbook.
- `speech-spoof-bench/docs/submitting/submit-model.md` — official submission guide
- `speech-spoof-bench/docs/developing/new-model.md` — wrapper internals + gotchas;
  **the "Submitting manually" section is the per-dataset PR path used below**
- `speech-spoof-bench/docs/developing/testing-and-pitfalls.md` — verification matrix
- A reference model repo, e.g. `SpeechAntiSpoofingBenchmarks/W2V2-AASIST` or `.../AASIST`
  (`hf download <repo> --local-dir $ARENA_MODELS/<repo>`): wrapper, `_net.py`, `meta.yaml`,
  `arena_entry.yaml`, `trt_<module>.py`, README. Copy its structure.
- For a **spoof-only / 1-SRR** dataset (`metrics: [srr_complement]` in its `eval.yaml`, e.g.
  LRLspoof, EmoSpoofTTS): read "Spoof-only 1-SRR datasets" below FIRST.

## The single gate (the only routine stop)

| Gate | When | Present to user | Proceed on |
|------|------|-----------------|------------|
| **Plan** | Plan written, **before** building the wrapper or computing anything | the written plan: model/slug, checkpoint (source + license), paper/params, wrapper approach (base class, which output is the bona-fide score, input window), the discovered dataset list + cycle order, the GPUs you are asking for | explicit OK |

After this gate, **do not ask for routine approval** — run the per-dataset cycle to the end,
then report. Stop-and-ask only for an **upfront blocker** (see Control rules).

## Workflow

### Before the gate
1. **Read the canon** (above) + a reference model repo.
2. **Write the plan.** Copy `plan-template.md` from this skill to
   `speech-spoof-bench/docs/plans/<YYYY-MM-DD>-<model-slug>-arena-submission.md` and fill the
   **upfront decisions only**: model, slug, checkpoint, paper/params, wrapper approach (base
   class; higher score = bona fide; input window), the **dataset list** (the live manifest's
   `core_set`; check each has a local snapshot `$ARENA_DATASETS/arena/<DS>/eval.yaml`, or the
   external audio it needs, §1 of arena-maintainer) and the **cycle order** (smallest/cheapest
   first, so a systemic wrapper bug surfaces fast). **Training data:** record which corpora/splits
   the checkpoint was trained on (paper + repo protocols; check whether *eval/test* splits were used
   too — AntiDeepfake trained on ASVspoof2019 LA eval). Overlap is handled by provenance
   (`docs/architecture/provenance.md`): overlapping Arena ids in `meta.yaml` `system.trained_on`,
   and/or a `models:` entry in `arena-manifest/provenance.yaml`. Those cells become n/a* — still
   compute and submit them. **Order constraint:** DeepVoice must be merged before the 1-SRR
   datasets (their threshold is the model's own DeepVoice EER threshold).
3. **🚦 PLAN GATE.** Present the plan; proceed on explicit OK. Build/compute nothing first.

### After approval — one-time setup
4. **Build a self-contained model dir** `$ARENA_WORK/<Model>/model/` (it becomes the model repo):
   - wrapper `<module>.py` — `AntiSpoofingModel` subclass. Three gotchas: higher score = bona fide
     (label 0 = bona fide, 1 = spoof); load weights in `load()`, **not** `__init__`; **never
     resample** (audio arrives at `expected_sample_rate`).
   - `_net.py` (ported network), `meta.yaml`, README, LICENSE, optional `trt_<module>.py`.
   - **`arena_entry.yaml`** (`module`, `class`, `trt_module`, `trt_class` or `null`, `sample_rate`,
     `devices`) — every driver discovers the model from it; there is no central registry.
   - Weights resolved **relative to the wrapper file**, falling back to
     `hf_hub_download(<model repo>, <file>)`; no private absolute paths anywhere. Upstream weights you
     only download: snapshot into `$ARENA_MODELS/<org>/<repo>/` (read-only) and symlink.
   - Dev-only helpers (`sweep.py`, parity/poll scripts, tests with local paths) stay in
     `$ARENA_WORK/<Model>/` outside `model/`, or are excluded from the upload.
   Run unit tests with `PYTHONPATH=$ARENA_WORK/<Model>/model $ARENA_PY -m pytest ...`, including a
   real `batch_size > 1` test.
5. **Register datasets locally — never re-download per model.** `speech-spoof-bench local set
   SpeechAntiSpoofingBenchmarks/<DS> $ARENA_DATASETS/arena/<DS>`; verify `local list`. All
   `run`/`reproduce` read local by default — **never pass `--no-local`**.
6. **Tune batch size** on one of the GPUs the user granted (arena-maintainer §4: `nvidia-smi -L`,
   `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx>`, assert the card name). Set
   `batch_size` as a class attr with a dated comment and the card name; tune on the card type the
   lanes will use. TensorRT: `tools/build_engines.py` builds the engine for the current card (see
   below).
7. **Create the model repo** `SpeechAntiSpoofingBenchmarks/<Model>` (public) and upload the model dir
   once (commit-pinned). >1 GB → bypass the network proxy (`env -u HTTP_PROXY -u HTTPS_PROXY -u
   http_proxy -u https_proxy <cmd>`); same for downloading big source weights. Then check
   self-containment: a fresh `hf download` of the repo into a temp dir must import and `load()` with
   `PYTHONPATH=<that dir>`.

### The per-dataset cycle (autonomous; ONE PR at a time, in the chosen order)
**Open only one PR at a time** — never start the next dataset's PR until the current one is merged
or skipped (batching PRs trips the `hf-ci` 1-running + 1-pending cap and silently drops verify runs).

**Run compute and submission side by side.** One PR at a time is a rule for *PRs*, not compute:
- **Compute lanes** — one `setsid nohup` lane per granted GPU, each working through its share of
  datasets and writing `results/<DS>/result.yaml` (or touching `results/<DS>/FAILED`). Template:
  `tools/run_lanes.example.sh`.
- **One submit loop** — `tools/run_submit.sh "<DS list>"` takes whichever remaining dataset finished
  first and runs `tools/cycle.py <DS>`: open PR → verify-pr (re-dispatch once if silent) →
  self-check (`reproduce --scoring`) → stamp reproduction → merge → badge (fallback if the comment
  never posts) → backlink `result.yaml` + `badges/<DS>.md`. Exit codes: 0 live, 3 verify-pr
  red/silent, 4 self-check fail (skip and continue). Resumable: reuses an open PR.
- **Watching:** watch `$ARENA_WORK/logs/` lane + submit logs with a background until-loop that exits
  on a new `DONE`/`CYCLE` line, then re-launch it.

For each dataset:

  a. **Compute.** From `$ARENA_WORK/<Model>/`:
     `PYTHONPATH=model $ARENA_PY -m speech_spoof_bench.cli run --model-module <module>:<class>
     --datasets SpeechAntiSpoofingBenchmarks/<DS> --output-dir ./results` (local). Writes
     `results/<DS>/{scores.txt,result.yaml}`. Non-standard sets: see the sections below.
  b. **Self-check (every dataset).** EER sane (not ~50 % random, not ~`100−true` inversion),
     `n_skipped ≈ 0`, and reproduce self-consistency (recompute EER from `scores.txt` + local labels;
     must equal `result.yaml`). **On any failure → SKIP this dataset** (record why), continue.
  c. **Open the PR (manual upload path).** `submit` re-streams the full audio and 404s on
     locally-registered datasets — don't use it. Upload `results/<DS>/scores.txt` to the model repo at
     `.eval_results/SpeechAntiSpoofingBenchmarks/<DS>/scores.txt` (commit-pinned); write
     `submissions/<DS>/<slug>.yaml` (manifest-pinned dataset `revision`, **commit-pinned**
     `scores_url`, `scores_sha256`, `bench_version`; empty `reproduction`); open one PR on the
     dataset repo.
  d. **Verify.** Wait for the `verify-pr` verdict; detect it by **content** (`"verify-pr"` + ✅/❌),
     not by author. No verdict in ~10 min → re-fire once. **Red ❌ or still silent → SKIP** (leave the
     PR open, record), continue.
  e. **Merge.** Fill `reproduction` on the PR branch (`match: inference` — we re-ran the model, ★;
     `match: scoring` only for third-party scores we did not recompute; `reproduced_by`,
     `reproduced_at`, `reproduced_bench_version`), then merge. Empty block → the Arena **hides** the row.
  f. **Badge.** Wait for the `post-merge-badge` comment; add its EER + dynamic tier/rank snippets to
     the model README and HF model card; upload the backlink `result.yaml` to the model repo
     (`.eval_results/<DS>/result.yaml`). No comment → build the snippet from the reference format
     (`docs/architecture/badges.md`). Verify every badge renders:
     `curl -s '<url>' | grep -o '<title>[^<]*</title>'` shows the score, not `404`. For 1-SRR datasets
     write the label as `1--SRR%25` (renders "1-SRR%").
  g. **Next dataset.**

### After the cycle
8. **Report** the per-dataset outcome table: live (EER) vs skipped (+ reason). Confirm the model is
   live via `/badge/<slug>/tier.json`. Most/all skipped for the **same** reason → flag a likely
   systemic wrapper bug.

---

## Computing with TensorRT engines

A model may ship `trt_<module>.py` with a **drop-in class** `<Class>TRT` (named in
`arena_entry.yaml` as `trt_module`/`trt_class`): it reuses `score_batch` preprocessing
byte-identically and only swaps the net for an engine (FP16 kept iff it preserves ranking, else
FP32; hard Spearman parity floor ≥ 0.99 at build). Use it for GPU-heavy SSL models, huge or
disk-bound sets and backfills — 2–5× throughput. Same interface:
`m = <Class>TRT(); m.load(); m.score_batch(audios, srs)`; for a registered dataset point the runner
at it (`--model-module trt_<module>:<Class>TRT`).

- **Engines are per card type.** Built in `$ARENA_WORK/<Model>/model/`; the sidecar
  `trt_<module>.json` is keyed by the card name with its `.plan` file. No key for your card →
  `$ARENA_PY tools/build_engines.py ...` on the granted card (export + parity per model; see
  `--help`), or `$ARENA_PY trt_<module>.py export` in the model dir. `m.load()` reads the sidecar and
  sets `batch_size` to the best batch. A "plan across different models of devices" warning on a
  second card of the same model is harmless, but check parity once on it. Engines are never uploaded.
- **Full-dataset parity rule.** Also score one small dataset fully with both; accept TensorRT if
  **|ΔEER| ≤ 0.25 points and Spearman ≥ 0.999**, else ask the user or use PyTorch. FP32 engines run
  with TF32 by default, which can drift deep/unrolled nets — clear `BuilderFlag.TF32`. Submit the
  parity dataset from the PyTorch scores.
- **ONNX > 2 GB** (e.g. two XLS-R encoders) → `DYNAMO_EXPORT = True` (dynamo export + external data).
- **Input shape:** if the net takes `(B,1,T)`, add the `unsqueeze(1)` in `_ExportNet` and reshape in
  `_TRTCallable` so the TRT class keeps `score_batch`'s `(B,T)` interface.
- Some models have no engine (exporter defects, recurrent nets): `trt_module: null`, use PyTorch.
- **Two models in one process:** same-named modules (`_net`) clash — import A, purge A's dir from
  `sys.modules`, then import B; pin each with `torch.cuda.set_device(idx)` (current device is
  per-thread, so two GPU threads run concurrently).

## Spoof-only 1-SRR datasets (srr_complement)

Spoof-only sets (no bona fide) are scored on **1−SRR** (`srr_complement`, **lower is better**).
Today: **LRLspoof** (`lab260/LRLspoof`, 1.3M TTS utts, audio in `$ARENA_DATASETS/LRLspoof_flac/`) and
**EmoSpoofTTS** (36k). Tell-tale: `metrics: [srr_complement]` in `eval.yaml`, `category: spoof_only`
in the manifest.

- **Threshold transfer.** t\* is the model's OWN DeepVoice EER threshold:
  `t* = get_metric("eer_percent").fn(dv_scores, dv_labels).extras["threshold"]` from
  `$ARENA_WORK/<Model>/results/DeepVoice/scores.txt` + `$ARENA_DATASETS/arena/DeepVoice/data/labels.parquet`;
  **sanity: the recomputed EER must equal the DeepVoice `result.yaml`**. Score =
  `get_metric("srr_complement").fn(scores, labels, {"threshold": t*})`. Carry t\* in a
  `calibration: {source_dataset: SpeechAntiSpoofingBenchmarks/DeepVoice, threshold: t*}` block
  (`cycle.py` copies it from `result.yaml`).
- **Scoring needs a driver**, not `run`: walk `data/labels.parquet`, read each clip from the local
  audio copy, resample per file to the model's `sample_rate` (YOU are the runner here), batch through
  the model (TRT class if available), write `<utterance_id> <score>`, then finalize `result.yaml` with
  t\* and `calibration`. Use the generic driver in `tools/` if one covers the set; otherwise write one
  on the `tools/ruasd_multi.py` pattern (one sequential reader, fan-out to several models,
  `--assign`, resumable, `--finalize`) and add it to `tools/`.
- **Disk-bound, not GPU-bound** (millions of small files): one process, one sequential reader feeding
  all models; `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`; ~32 loader threads.
- **Corrupt WAVs:** some declare a `data`-chunk size of 0 but real PCM follows — ffmpeg fallback
  (`ffmpeg -i f -f f32le -ac 1 -` reads to EOF). Truly-empty files stay skipped.
- **`n_trials` = the FULL label count** (scored + skipped).
- **Verification: the normal PR cycle** (both sets are on the webhook watch list). Self-check with
  `speech-spoof-bench reproduce --scoring <yaml>`, stamp `match: inference`, merge. Direct-commit to
  main only if verify-pr is down. Board check: `cd arena && PYTHONPATH=. python -c "import ingest;
  print([(r.system_slug,r.scores) for r in ingest.load_state(force_refresh=True).rows if 'LRLspoof' in r.dataset_id])"`.
- **lab260 writes need the lab260 HF token** (arena-maintainer §3); scores.txt still goes to the SAS
  model repo with `HF_TOKEN`.

## Labels-only datasets over external audio (RuASD / RuASD-Hard, ADD)

Some Core entries ship only `data/labels.parquet` + `eval.yaml`; the audio lives elsewhere.
- **RuASD + RuASD-Hard** (audio = the `lab260/RuASD` Parquet configs in
  `$ARENA_DATASETS/RuASD_parquet/data/`):
  `$ARENA_PY tools/ruasd_multi.py --assign "ModelA:<gpu>,ModelB:<gpu>" [--trt] --finalize` — one reader
  of the shards, per-file resample, fan-out to several models (module/class from each
  `arena_entry.yaml`), writes both RuASD and RuASD-Hard scores in one pass, resumable; `--finalize`
  writes each `result.yaml`. Then `tools/ruasd_submit.py <Model>` uploads both scores, runs
  `reproduce --scoring`, stamps the reproduction block (`match: inference` by default — the
  maintainer re-ran the model, ★) and commits the yamls to each dataset repo
  (`LAB260_TOKEN_FILE` if your `HF_TOKEN` can't write `lab260/*`). See each tool's `--help`.
  Many models at once: write a plan `{"<gpu>": [["ModelA","ModelB"], ...]}` and start one
  `setsid nohup $ARENA_PY tools/lanes.py PLAN.json <gpu>` per granted GPU. Each pass runs
  `build_engines.py` → `parity.py` (J-SPAW_LA: PyTorch here vs the live scores = environment check,
  TRT vs PyTorch = the |ΔEER| ≤ 0.25 / Spearman ≥ 0.999 rule) → `ruasd_multi.py --trt --finalize`
  (TRT only where parity passed) → `ruasd_submit.py`. A model whose PyTorch parity run fails or
  doesn't reproduce its live scores is skipped (`$ARENA_WORK/<Model>/SKIPPED`), never submitted.
  Smoke first: `ruasd_multi.py --assign "<Model>:<gpu>" --trt --limit 2000 --out-suffix _smoke`.
  Throughput: the slowest model in a pass sets the pace (bounded queues) — group models of similar
  speed. On 8× RTX 6000 Ada: ~1,150 clips/s for AASIST-L alone, 65–100 clips/s for passes with an
  SSL-1B/2B model.
- **ADD22_eval_31 / ADD2023_track12_test_r1** (audio from the challenge organisers in
  `$ARENA_DATASETS/external/<DS>/`): a local-dir driver walking `labels.parquet` (uid → file), same
  resample/resume rules; then the normal `cycle.py` PR path.
- Group models per GPU so a pass fits memory; several models on one saturated GPU cost about the same
  total time as running them one by one, and the set is read once.

---

## Backfill run (existing models → new datasets)

When datasets are added, every already-submitted model needs scores for them. Maintainer operation:
no new wrappers, no plan gate beyond the user granting GPUs.

1. **Identify gaps.** `submissions/<DS>/<slug>.yaml` with `reproduced_by:` = done; `result.yaml` in
   `$ARENA_WORK/<Model>/results/<DS>/` = computed, not yet submitted. Fresh model dirs: `hf download`
   the model repo into `$ARENA_MODELS/` and symlink it into `$ARENA_WORK/<Model>/model/`.
2. **Compute on the granted GPUs** (setsid nohup, one lane per GPU, indices from `nvidia-smi -L`):
   ```bash
   export CUDA_DEVICE_ORDER=PCI_BUS_ID; mkdir -p $ARENA_WORK/logs
   setsid nohup bash -c "cd $ARENA_WORK/<Model> && CUDA_VISIBLE_DEVICES=<A> PYTHONPATH=model \
     $ARENA_PY -m speech_spoof_bench.cli run ..." >> $ARENA_WORK/logs/run_gpuA.log 2>&1 &
   ```
3. **Submit.** Either `run_submit.sh`/`cycle.py` per model (one PR at a time per dataset repo), or
   open all PRs and land them with `tools/force_merge.py` (bypasses a burst-dropped verify-pr; you
   verified locally), or `tools/backfill_audit.py` for a managed resumable loop.
4. **Verify all done:** count `reproduced_by:` in the local submission yamls; spot-check
   `curl -s https://<host>/badge/<slug>/tier.json` → HTTP 200.

### Tools for backfills

- `tools/force_merge.py <Model> <DS> <PR>` — reads the PR branch yaml, fills `reproduction`, uploads it
  to the PR branch, writes the local copy, merges (3 retries, 8 s stagger), polls for the badge,
  uploads the backlink `result.yaml`. Idempotent. Slug/model repo come from the model's `meta.yaml`.
- `tools/backfill_audit.py --models ... --datasets ... --submit-cmd ... --resume-cmd ...` — state from
  local yaml + open-PR listing + active processes; never opens a duplicate PR; respects the 2-open-PR
  cap per repo.
- `tools/tidy_submissions.py [--apply]` — one-commit-per-repo clean-up of merged submissions.

### State conventions

| Signal | Meaning |
|--------|---------|
| `$ARENA_WORK/<M>/results/<DS>/result.yaml` exists | Compute done |
| `$ARENA_WORK/<M>/submissions/<DS>/<slug>.yaml` has `reproduced_by:` | PR merged |
| … exists, no `reproduced_by:` | PR open, not merged |
| Open PR on the dataset repo whose title contains the model name | Active PR (`get_repo_discussions`) |

Check compute readiness by `result.yaml` (written at the end), never `scores.txt` (written progressively).

## Control rules

- **One gate.** The written plan is the only routine stop.
- **Skip, don't halt.** A per-dataset failure (compute error, insane/inverted EER, reproduce mismatch,
  red `verify-pr`, persistent badge miss) → skip it, record why, continue. Surface all skips.
- **Stop only for upfront blockers** — missing checkpoint, wrong-domain or ambiguous source repo,
  broken environment (no GPU granted, HF auth fails, can't create the model repo). Ask, then continue.
- **One PR at a time** per model.
- **Local data only.** Datasets come from `$ARENA_DATASETS` via the local registry; never `--no-local`.
- **Proxy off for >1 GB transfers** (arena-maintainer §2); keep it for small ops.
- **Guideline fixes: propose, then ask** for official docs (`docs/submitting/*`, `docs/developing/*`)
  — report + wait, record in the plan. This skill file is the user's to edit on request.

## Common pitfalls (lived runs)

| Symptom | Cause / fix |
|---------|-------------|
| EER ≈ (100 − true) | Score direction flipped — higher must mean bona fide |
| Numbers drift, `reproduce` disagrees | Double resampling — don't resample in the wrapper |
| `--model-module` import fails/slow | Heavy work in `__init__` — move to `load()`; set `PYTHONPATH` to the model dir |
| TooManySkips abort | `> 5%` of trials skipped — fix audio handling |
| Passes bs=1, wrong at bs>1 | Batch bug hidden by per-item fallback — test real `batch_size > 1` |
| 404 / re-streams full audio at `submit` | Use the manual per-dataset upload path, not `submit` |
| Model works here, fails from a fresh download | Absolute/private path or missing file in the repo — resolve weights relative to `__file__` with `hf_hub_download` fallback; re-test from a clean `hf download` |
| Driver says model unknown | `arena_entry.yaml` missing or wrong in the model dir |
| verify-pr "never posted" but PR is fine | Verdict is authored by the submitter account — detect by content |
| Some verify runs dropped on a burst | >1 PR open at once — one at a time, or `force_merge.py` for backfills |
| Merged model not on the board | Empty `reproduction` block — fill `match: inference` at merge |
| EER badge "404: badge not found" (hyphenated dataset, e.g. CD-ADD) | Old comment; re-dispatch `post-merge-badge` or escape `-` as `--`; verify with `curl … \| grep '<title>'` |
| verify-pr fails ~200 s on the largest dataset | Label-stream 429 at scale — re-dispatch; confirm with local `reproduce --scoring` |
| Can't write/PR to `lab260/*` (403 even on a PR) | Fine-grained `HF_TOKEN` is entity-scoped — use the lab260 token for that repo |
| >1 GB transfer crawls / stalls | Network proxy — unset the proxy vars for it |
| HF 500 on `merge_pull_request` | Parallel merges — retry with ~8 s stagger |
| Duplicate PR for one (model, dataset) | A surviving `setsid` lane from an earlier session — kill old PIDs; check `get_repo_discussions()` first |
| `change_discussion_status(status=...)` TypeError | Parameter is `new_status=` |
| `n_trials mismatch` | `n_trials` = full label count (`len(scores) + n_skipped`) |
| Disk-bound set at ~30 utt/s | Two processes reading one disk — single-reader multi-model driver |
| 0 frames from valid-looking wavs | Corrupt `data`-chunk size — ffmpeg fallback |
| Two TRT models in one process give wrong scores | `_net` module clash — purge `sys.modules` between imports |
| `torch.onnx.export`: protobuf > 2 GB | `DYNAMO_EXPORT = True` |
| TRT EER a bit off PyTorch on the full check | TF32 in the FP32 engine; accept within \|ΔEER\| ≤ 0.25 and Spearman ≥ 0.999 |
| PyTorch much slower on a smaller card | Build a TRT engine for that card too (`build_engines.py`) |
| 1-SRR dataset can't compute t\* | DeepVoice not merged yet; order DeepVoice first |
| `sleep` blocked by the harness | Background until-loop watcher on the logs |
| Model trained on a test corpus shows a normal score | Declare `system.trained_on` or a `provenance.yaml` `models:` entry |

## Reference

`plan-template.md` (this dir) — instantiate at step 2. `tools/`:

| Tool | What |
|---|---|
| `cycle.py <DS>` | one dataset end to end (PR → verify-pr → self-check → merge → badge → backlink); run from `$ARENA_WORK/<Model>/`; needs `ARENA_SUBMITTER_HF`, `ARENA_SUBMITTER_CONTACT`; optional `GITHUB_TOKEN_FILE`, `LAB260_TOKEN_FILE`, `ARENA_PY`; bench version from the installed package |
| `run_submit.sh "<DS list>"` | one-PR-at-a-time submit loop over `cycle.py` |
| `run_lanes.example.sh` | per-GPU compute lanes to copy and adapt |
| `ruasd_multi.py` / `ruasd_submit.py` | RuASD + RuASD-Hard: multi-model single-reader scoring / submit |
| `build_engines.py --gpu N <Model...>` | TensorRT engine per model for that card (sidecar key = card name), with build parity |
| `parity.py --gpu N <Model...>` | full small-dataset parity: PyTorch vs live scores (env check) and TRT vs PyTorch → `parity.json` |
| `lanes.py PLAN.json <gpu>` | one compute lane: engines → parity → RuASD scoring → submit, per pass |
| `force_merge.py`, `backfill_audit.py`, `tidy_submissions.py` | backfill and clean-up helpers |
