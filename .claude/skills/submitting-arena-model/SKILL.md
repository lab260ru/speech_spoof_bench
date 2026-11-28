---
name: submitting-arena-model
description: Use when adding/submitting a new anti-spoofing model to the Speech Anti-Spoofing Arena leaderboard from a model source repo URL, or when working under benchmarks/<Model>/. Triggers on a model source repo URL plus "add/submit this model to the arena".
---

# Submitting a model to the Arena

## Overview

Drive a new model from a source repo URL onto the Arena leaderboard.
**There is exactly ONE approval gate: the written plan.** You build nothing and
compute nothing before it. After the plan is approved, run the whole pipeline
**autonomously, one dataset at a time** — `compute → open MR → verify → merge →
add badge → next dataset` — and report at the end. The authoritative steps live
in the repo's own docs; this skill is the controllable runbook over them.

**Input:** a model source repo URL (e.g. `https://github.com/lab260ru/ResCapsGuard`).
Infer the rest: name and **slug (always lowercase)** from the repo name; paper
from the repo/README (none → unpublished tier); `params_millions` by counting
checkpoint params. **Check the name against dataset names** (`benchmarks/*/eval.yaml`
dirs + `SpeechAntiSpoofingBenchmarks/*` dataset repos): a model can't reuse a
dataset's name (the SONAR paper's model became **SONAR-Full**, its own name for the
main model, because `SONAR` is already a dataset).

## Read these first (do not skip)

- `.claude/skills/arena-maintainer/SKILL.md` (+ `reference.md`) — workspace, credentials, GPU rules,
  the landing path and known traps. Load it before this runbook.
- `speech-spoof-bench/docs/submitting/submit-model.md` — official submission guide
- `speech-spoof-bench/docs/developing/new-model.md` — wrapper internals + gotchas;
  **the "Submitting manually" section is the per-dataset MR path used below**
- `speech-spoof-bench/docs/developing/testing-and-pitfalls.md` — verification matrix
- A reference model dir: `benchmarks/Res2TCNGuard/` or `benchmarks/W2V2-AASIST/`
  (copy its structure: wrapper, `_net.py`, `meta.yaml`, `sweep.py`,
  `test_*.py`, `results/`, `submissions/`, `README.md`, `implementation-notes.md`)
- `benchmarks/TRT_README.md` + `TRT_STATUS.md` — TensorRT engine export + drop-in
  inference classes (faster compute; see "Computing with TensorRT engines")
- For a **spoof-only / 1-SRR** dataset (`metrics: [srr_complement]` in its
  `eval.yaml`, e.g. LRLspoof): read "Spoof-only 1-SRR datasets" below FIRST — the
  cycle changes (threshold transfer, custom bulk driver, `calibration` block).

## The single gate (the only routine stop)

| Gate | When | Present to user | Proceed on |
|------|------|-----------------|------------|
| **Plan** | Plan written, **before** building the wrapper or computing anything | the written plan: model/slug, checkpoint (local path), paper/params, wrapper approach (base class, which output is the bona-fide score, input window), the dynamically-discovered dataset list + the cycle order | explicit OK |

After this gate, **do not ask for routine approval** — run the per-dataset cycle
to the end, then report. Stop-and-ask only for an **upfront blocker** (see Control
rules), never for a per-dataset failure.

## Workflow

### Before the gate
1. **Read the canon** (above) + a reference model dir.
2. **Write the plan.** Copy `plan-template.md` from this skill to
   `speech-spoof-bench/docs/plans/<YYYY-MM-DD>-<model-slug>-arena-submission.md`
   and fill the **upfront decisions only**: model, slug, checkpoint, paper/params,
   wrapper approach (base class; higher score = bona fide; input window), the
   **discovered dataset list** (every `benchmarks/*/` dir with an `eval.yaml` —
   model dirs have `meta.yaml`, skip those) and the **cycle order**
   (smallest/cheapest dataset first, so a systemic wrapper bug surfaces fast and
   the first leaderboard row appears quickly). **Training data:** record which corpora/splits the
   checkpoint was trained on (paper + repo protocols; check whether *eval/test* splits were used
   too — AntiDeepfake trained on ASVspoof2019 LA eval). Overlap with Arena datasets is handled by
   provenance (`speech-spoof-bench/docs/architecture/provenance.md`): put overlapping Arena
   dataset ids in `meta.yaml` `system.trained_on`, and/or add a `models:` entry (slug glob +
   corpora + `source:` URL) to `arena-manifest/provenance.yaml`. Those cells become n/a* (out of
   the Mean, no penalty) — still compute and submit them. **Order constraint:** DeepVoice must be
   merged before the 1-SRR datasets (EmoSpoofTTS, LRLspoof), because their threshold
   is the model's own DeepVoice EER threshold. This file is the audit trail.
3. **🚦 PLAN GATE.** Present the plan; proceed on explicit OK. Build/compute nothing first.

### After approval — one-time setup
4. **Build the wrapper** in `benchmarks/<Model>/` — `AntiSpoofingModel` subclass.
   Three gotchas: higher score = bona fide (label 0 = bonafide, 1 = spoof); load
   weights in `load()`, **not** `__init__`; **never resample** (audio arrives at
   `expected_sample_rate`). Copy `sweep.py` + `test_<model>.py` from the reference
   and adapt; run the unit tests (include a real `batch_size > 1` test).
   **Register the model in the special drivers too** (datasets the standard `run`
   can't score):
   - `benchmarks/EmoSpoofTTS/_score_emospoof.py` → add to `MODEL_MAP`:
     `"<Model>": ("<module>:<Class>", "trt_<module>:<Class>TRT")`
   - `benchmarks/LRLspoof/_score_lrlspoof.py` → add to `MODELS`:
     `"<slug>": dict(dir="<Model>", module="trt_<module>", cls="<Class>TRT")`;
     then `benchmarks/_finalize_lrl.py <Model>` writes `result.yaml` (t\* from DeepVoice)
   - ADD22_eval_31 / ADD2023_track12_test_r1 (labels-only entries) need no edit:
     `benchmarks/_score_localdir.py <Model> <mod>:<Class> <DS> <local audio dir> --gpu N`
     (audio dirs: see `benchmarks/SONAR-Full/run_lanes.sh`).
5. **Register datasets locally — never download.** `speech-spoof-bench local set
   SpeechAntiSpoofingBenchmarks/<DS> benchmarks/<DS>`; verify `local list`. All
   `run`/`reproduce` read local by default — **never pass `--no-local`**.
6. **Tune batch size** via `sweep.py` on one of the GPUs the user granted for this job.
   **Don't trust hard-coded GPU indices — the hardware changes.** Run `nvidia-smi -L` first,
   pin the card (torch order ≠ nvidia-smi):
   `export CUDA_DEVICE_ORDER=PCI_BUS_ID; export CUDA_VISIBLE_DEVICES=<idx>`, and
   assert `torch.cuda.get_device_name()` in the script. Never use cards the user did not
   grant (they may run someone else's training). Set `batch_size` as a class attr with a
   dated comment and the card name; tune on the card type the lanes will use.
7. **Create the model repo** `SpeechAntiSpoofingBenchmarks/<Model>` (public) and
   upload the checkpoint once (commit-pinned). **If the checkpoint is >1 GB, bypass the network
   proxy for the upload** (see Control rules): `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy
   -u https_proxy python upload.py`. Same when **downloading** a >1 GB checkpoint/source weights.

### The per-dataset cycle (autonomous; ONE dataset at a time, in the chosen order)
**Open only one MR at a time** — never start the next dataset's MR until the
current one is merged or skipped. (Batching MRs trips the `hf-ci` 1-running +
1-pending cap and silently drops verify runs — the failure this workflow exists
to avoid.)

**Run compute and submission side by side (recommended; used for SONAR-Full,
24/24 live).** One PR at a time is a rule for *PRs*, not for compute. Don't run
compute → wait for CI → compute next. Instead:
- **Compute lanes** — one `setsid nohup` lane per allowed GPU, each working through
  its share of datasets and writing `results/<DS>/result.yaml` (or touching
  `results/<DS>/FAILED`). Example: `tools/run_lanes.example.sh`.
- **One submit loop** — `tools/run_submit.sh "<DS list>"` takes whichever remaining
  dataset finished first and runs `tools/cycle.py <DS>` on it: open PR → verify-pr
  (re-dispatch once via GitHub Actions if silent) → self-check (`reproduce --scoring`)
  → stamp reproduction → merge → badge (fallback if the comment never posts) →
  backlink `result.yaml` + `badges/<DS>.md`. Exit codes: 0 live, 3 verify-pr red/silent,
  4 self-check fail (skip and continue). Resumable: reuses an open PR.
- **Watching:** the harness blocks `sleep` chains. Watch `logs/lanes.log` +
  `logs/submit.log` with a background until-loop that exits on a new
  `DONE`/`CYCLE` line, then re-launch it.

For each dataset:

  a. **Compute.** `speech-spoof-bench run --model-module <mod>:<Class> --datasets
     SpeechAntiSpoofingBenchmarks/<DS> --output-dir ./results` (local). Writes
     `results/<DS>/` (`scores.txt` + `result.yaml`).
  b. **Self-check (the smoke test, every dataset).** EER sane (not ~50% random,
     not ~`100−true` inversion), `n_skipped ≈ 0`, and a **reproduce
     self-consistency** check (recompute EER from your `scores.txt` + local labels;
     must equal `result.yaml` within tolerance). **On any failure → SKIP this
     dataset** (record the reason), continue to the next. Do NOT open an MR for it.
  c. **Open the MR (manual upload path).** `submit` re-streams the full audio and
     404s on locally-registered datasets — don't use it. Instead: upload
     `results/<DS>/scores.txt` to the model repo at
     `.eval_results/SpeechAntiSpoofingBenchmarks/<DS>/scores.txt` (commit-pinned);
     write `submissions/<DS>/<slug>.yaml` (manifest-pinned dataset `revision`,
     **commit-pinned** `scores_url`, `scores_sha256`, `bench_version`; omit the
     `reproduction` block); open one PR on the dataset repo.
  d. **Verify.** Wait for the `verify-pr` verdict. **The verdict comment is posted
     AS the submitter account** (HF_BOT_TOKEN = submitter token) — detect it by
     **content** (`"verify-pr"` + ✅/❌), NOT by author. No verdict in ~10 min →
     re-fire by committing a no-op to `refs/pr/<N>`. **Red ❌ (or still silent
     after one re-dispatch) → SKIP** (leave the MR open, record), continue.
  e. **Merge.** Fill the `reproduction` block on the PR branch (`match: inference` — we re-ran the model ourselves, so it shows ★; `match: scoring` only for third-party scores we did not recompute, e.g. M1;
     `reproduced_by`/`reproduced_at`/`reproduced_bench_version`), then merge. An
     empty reproduction block makes the Arena **hide** the model.
  f. **Badge.** Wait for the `post-merge-badge` comment; add its per-dataset EER +
     dynamic tier/rank snippets to `benchmarks/<Model>/README.md` and the HF model
     card; upload the per-dataset backlink `result.yaml` to the model repo
     (`.eval_results/<DS>/result.yaml`). The badge workflow has **no sweep
     backstop** — if its comment doesn't post, the snippet is deterministic; add it
     from the reference format (`docs/architecture/badges.md`).
     Verify every badge renders: `curl -s '<url>' | grep -o '<title>[^<]*</title>'`
     must show the score, not `404`. (The hyphen bug — `CD-ADD` needing `CD--ADD` —
     was fixed in the package on 2026-10-28, and re-dispatching `post-merge-badge`
     repairs an old comment in place.) For 1-SRR datasets the CI label reads
     "SRR COMPLEMENT"; in the README write it as `1--SRR%25` (renders "1-SRR%").
  g. **Next dataset.**

### After the cycle
8. **Report** the per-dataset outcome table: live (EER) vs skipped (+ reason).
   Confirm the model is live via the badge endpoint `/badge/<slug>/tier.json`. If
   most/all datasets were skipped for the **same** reason, flag a likely systemic
   wrapper bug.

---

## Computing with TensorRT engines (faster compute; for HDD-bound / huge datasets)

Most models carry a **self-contained** `benchmarks/<Model>/trt_<entry_module>.py`
that exports a TensorRT engine and a **drop-in inference class** `<Model>TRT`
numerically faithful to PyTorch (hard Spearman parity floor ≥0.99; FP16 kept iff it
preserves ranking, else FP32). 24/27 models export — see `benchmarks/TRT_README.md`
+ `TRT_STATUS.md`. The class reuses the original `score_batch` preprocessing
byte-identically and only swaps `net` for the engine, so scores match PyTorch and it
auto-selects the GPU's best batch.

**When to use:** GPU-heavy SSL models, huge/HDD-bound datasets, or any time 2–5×
throughput matters (esp. backfills and the 1-SRR driver below). Same interface as the
PyTorch wrapper: `m = <Class>TRT(); m.load(); m.score_batch(audios, srs)`. For a
**normally-registered** dataset you can point the runner straight at the TRT class —
`speech-spoof-bench run --model-module trt_<module>:<Class>TRT …` — for faster compute;
for non-registered audio (the 1-SRR driver), import the class directly.

- **Check the engine is built for your GPU.** `benchmarks/<Model>/trt_<slug>.json`
  must have a key matching the card (e.g. `RTX_4070_Ti_SUPER`) + its `.plan` file.
  Engines are GPU-arch-specific; if absent, build it:
  `cd benchmarks/<Model> && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx> python trt_<module>.py export`
  (introspect shapes → ONNX → engine → parity → batch sweep → sidecar). `m.load()`
  reads the sidecar and sets `m.batch_size = best_batch` automatically.
- **Mixed GPU models → one engine per model.** The sidecar is keyed per GPU (e.g.
  `RTX_4070_Ti_SUPER` and `RTX_5060_Ti` side by side); export once on each card type.
  TensorRT is worth it on the 5060 Ti: SONAR-Full ran at 23 utt/s in PyTorch vs 58 utt/s
  with TensorRT. A "plan across different models of devices" warning on a second
  card of the same model is harmless, but check parity once on it.
- **ONNX > 2 GB** (e.g. two XLS-R encoders, ~2.6 GB) breaks the protobuf limit → set
  `DYNAMO_EXPORT = True` (dynamo export + external data) in the TRT script.
- **Full-dataset parity rule.** Build parity (Spearman ≥ 0.99 on sample clips) isn't
  enough; also score one small dataset fully with both. Accept TensorRT if
  **|ΔEER| ≤ 0.25 points and Spearman ≥ 0.999**; otherwise ask the user or use PyTorch.
  FP32 engines run with TF32 on by default, which caused a small drift for SONAR-Full
  (J-SPAW EER 9.83 vs 9.625; user accepted). Submit that parity dataset from the
  PyTorch scores.
- **Input shape:** if the net takes `(B,1,T)`, add the `unsqueeze(1)` in `_ExportNet`
  and reshape in `_TRTCallable` so the TRT class keeps `score_batch`'s `(B,T)` interface.
- **Three models have no engine** (RawTFNet, Res2TCNGuard, ResCapsGuard — exporter
  defect); use their PyTorch `score_batch`.
- **Loading TWO TRT models in one process:** both dirs ship a module named `_net`, so
  import model A, then purge A's dir from `sys.modules` before importing B (else B
  silently gets A's `_net`). Pin each to its own card with `torch.cuda.set_device(idx)`
  (PyTorch current-device is per-thread, so two GPU threads run concurrently).

## Spoof-only 1-SRR datasets (srr_complement) — the LRLspoof variant

Some datasets are **spoof-only** (no bonafide) and scored on **1−SRR**
(`srr_complement`, **lower is better**) instead of EER. Today: **LRLspoof**
(`lab260/LRLspoof`, 1.3M TTS spoof utts) and **EmoSpoofTTS** (36k; driver
`benchmarks/EmoSpoofTTS/_score_emospoof.py <Model> --gpu N`). Tell-tale: the dataset `eval.yaml` lists
`metrics: [srr_complement]` and the manifest marks it `category: spoof_only`. The
per-dataset cycle changes substantially — reference impl:
`benchmarks/LRLspoof/_score_lrlspoof_dual.py` + `_submit_lrlspoof.py`.

- **Threshold transfer (no EER possible).** The operating point **t\*** is the model's
  OWN DeepVoice EER threshold:
  `t* = get_metric("eer_percent").fn(dv_scores, dv_labels).extras["threshold"]`
  (recompute from `benchmarks/<Model>/results/DeepVoice/scores.txt` +
  `benchmarks/DeepVoice/data/labels.parquet`; **sanity: must == the stored DeepVoice
  `result.yaml` EER**). The model MUST already carry a DeepVoice submission. Score =
  `get_metric("srr_complement").fn(scores, labels, {"threshold": t*})`. Carry t\* in a
  submission **`calibration: {source_dataset: SpeechAntiSpoofingBenchmarks/DeepVoice,
  threshold: t*}`** block.
- **The standard runner can't score it** — the audio isn't in the arena entry (only
  `data/labels.parquet` ships; the ~500 GB lives as a source tarball at a local path).
  Write a bespoke bulk driver that walks `labels.parquet`, loads each wav from the
  source tree (`utterance_id` = path relative to the root), batches it through the
  model (use the TRT class above), and writes `<utterance_id> <score>`.
- **Compute is DISK-bound, not GPU-bound** (millions of small files on one HDD). Do
  NOT run one process per model — two processes double-read the disk and seek-thrash
  (~30 utt/s, ~12 h). Instead **one process, ONE sequential reader feeding both GPUs**
  (decoupled per-GPU queues; each file read exactly once) → ~2× faster, both models
  finish together, neither waits on the other. `OMP_NUM_THREADS=1` +
  `torch.set_num_threads(1)` (thread oversubscription tanks resample ~3×); ~32 loader
  threads (more regresses). Make it resumable (skip uids already written).
- **You MUST resample per-file** to `expected_sample_rate` in the driver — the source
  audio is mixed-rate and `score_batch` ignores the passed sr. This is the one place
  the "never resample" rule flips: the standard runner normally delivers audio at the
  right rate, but here YOU are the runner. Use `torchaudio.functional.resample`.
- **Corrupt WAVs:** some files declare a `data`-chunk size of 0 (soundfile/torchaudio
  read 0 frames) but real PCM follows — add an **ffmpeg fallback**
  (`ffmpeg -i f -f f32le -ac 1 -` reads to EOF). Truly-empty files stay skipped.
- **`n_trials` = the FULL label count** (scored + skipped). The verifier enforces
  `len(scores) + n_skipped == n_trials` — set it to the dataset size, not `len(scores)`.
- **Verification: the normal PR cycle** (since 2026-10-28 `lab260/LRLspoof` is on the
  Arena webhook watch-list, so verify-pr runs on it; EmoSpoofTTS always had it).
  Open a PR, wait for the verify-pr verdict, then self-check with
  **`speech-spoof-bench reproduce --scoring <yaml>`** (fetches scores_url, checks sha,
  recomputes srr from `calibration.threshold`), stamp `reproduction: {match: inference}`,
  merge. `tools/cycle.py` does all of this and adds the `calibration` block from
  `result.yaml`. Direct-commit to main only if verify-pr is down. To check the board
  locally: `cd arena && PYTHONPATH=. python -c "import ingest; print([(r.system_slug,r.scores)
  for r in ingest.load_state(force_refresh=True).rows if 'LRLspoof' in r.dataset_id])"`.
- **lab260 writes need the lab260 HF token** — the default fine-grained
  `HF_TOKEN` 403s on lab260 even for a PR. Expected at `~/.lab260_hf_token` (chmod 600);
  pass it explicitly to `HfApi(token=...)`. (scores.txt still uploads to the SAS model
  repo with the normal `HF_TOKEN`.)
- **Badge:** 1−SRR shields badge — escape the `1-SRR` hyphen as `1--SRR`
  (`…/badge/1--SRR%25%20on%20LRLspoof-19.68%25-lightgrey`); LRLspoof itself has no
  hyphen. Verify it renders (`curl … | grep '<title>'`).

## Labels-only datasets over external audio (RuASD / RuASD-Hard pattern)

Some Core entries ship only `data/labels.parquet` + `eval.yaml`; the audio stays in another repo
(e.g. `lab260/RuASD` WebDataset tars, which also feed `SpeechAntiSpoofingBenchmarks/RuASD-Hard`).
The standard `run` can't read them. Use the dataset's own driver in `benchmarks/<DS>/`:

- `RuASD/ruasd_multi.py --assign "ModelA:0,ModelB:1,ModelC:2[+3]" --finalize` — one tar reader, per-file
  resample to 16 kHz, fan-out to several models, writes both RuASD and RuASD-Hard scores in one pass,
  resumable; `--finalize` writes each `result.yaml` (EER via the package metric).
- A new model needs an entry `"<ModelDir>": [module, class]` in `RuASD/specs.json` (TRT class only if
  the sidecar has an engine for the lane's card).
- `RuASD/submit.py <ModelDir>` — uploads both scores to the model repo in one commit, writes the two
  yamls (template = the model's live DeepVoice submission), runs `reproduce --scoring`, adds the
  reproduction block (`match: scoring`) and commits to each dataset repo's `submissions/`
  (lab260 token for `lab260/RuASD`, `HF_TOKEN` for RuASD-Hard). Failed reproduce -> `<slug>.FAILED`.
- The same shape exists for LRLspoof (`LRLspoof/lrl_multi.py`, 1-SRR, see above).
- Group models per GPU so a pass fits memory; several models on one saturated GPU cost about the same
  total time as running them one by one, and the set is read once.

---

## Backfill run (existing models → new datasets)

When new datasets are added to the Arena, every already-submitted model needs
scores computed and PRs merged for those datasets. This is a maintainer
operation: no new wrappers, no plan gate. The scripts in `tools/` automate it.

### Workflow

1. **Identify gaps.** `reproduced_by:` in local YAML = already done. `result.yaml`
   in `benchmarks/<Model>/results/<DS>/` = compute done, not yet submitted.

2. **Compute on the allowed GPUs in parallel** (setsid nohup, separate CUDA_VISIBLE_DEVICES;
   indices from `nvidia-smi -L`, they change):
   ```bash
   export CUDA_DEVICE_ORDER=PCI_BUS_ID
   # GPU A (one half of models):
   setsid nohup bash -c 'CUDA_VISIBLE_DEVICES=<A> speech-spoof-bench run ...' >> /tmp/run_gpuA.log 2>&1 &
   # GPU B (other half):
   setsid nohup bash -c 'CUDA_VISIBLE_DEVICES=<B> speech-spoof-bench run ...' >> /tmp/run_gpuB.log 2>&1 &
   ```
   Use `setsid` so compute survives session end (background jobs die at ~60 min otherwise).

3. **Submit via force-merge** (don't open sequential one-at-a-time PRs for backfills —
   that takes hours; open all PRs then force-merge, bypassing the broken CI path):
   ```bash
   # Open all PRs in parallel (submit_one.py without waiting for verify-pr):
   for model in ...; do
     for ds in ...; do
       setsid nohup python3 /tmp/submit_one.py $model $ds >> /tmp/sub_${model}_${ds}.log 2>&1 &
     done
   done
   # Once PRs are open, force-merge each one:
   python3 tools/force_merge.py <MODEL> <DS> <PR_NUM> >> /tmp/fm.log 2>&1
   ```
   Or use `tools/backfill_audit.py` for a managed loop that handles state tracking,
   open-PR detection, and resume automatically.

4. **Verify all done:**
   ```bash
   merged=0
   for model in ...; do slug=...; for ds in ...; do
     grep -q "reproduced_by:" benchmarks/$model/submissions/$ds/$slug.yaml 2>/dev/null && merged=$((merged+1))
   done; done; echo "merged=$merged/N"
   ```
   Spot-check Arena: `curl -s https://<arena>/badge/<slug>/tier.json` for each model → HTTP 200.

### force_merge.py — bypass verify-pr CI

**When to use:** verify-pr CI drops all verify runs silently (PR-burst symptom:
no verdicts after 50+ minutes despite PRs being open and the Space running).
As maintainer, scores are verified locally → fill the reproduction block directly.

```bash
python3 tools/force_merge.py <MODEL> <DS> <PR_NUM>
# e.g.: python3 tools/force_merge.py AASIST-L DeepVoice 25
```

The script: reads PR branch YAML, fills `reproduction` block, uploads to PR
branch, writes locally (so `is_locally_merged()` sees it as done), merges,
polls for badge, uploads backlink `result.yaml`. Idempotent — safe to re-run
after a failed attempt (if reproduction block was already uploaded, skips that
step and merges directly). Retries HF 500s up to 3× with 8s stagger.

**Before running:** update `TODAY`, `BENCH_VERSION`, `MODEL_CFG` in the script.

### backfill_audit.py — managed submission loop

Tracks state via three-way check: local YAML `reproduced_by:` + HF API open-PR
listing + `pgrep` for active processes. Prevents duplicate PRs by checking PR
titles before submitting fresh. Calls `submit_one.py` / `resume_pr.py` serially;
use `force_merge.py` directly for faster parallel merges once PRs are open.

**Before running:** update `MODELS`, `DATASETS`, `MODEL_SLUG`, paths to
`submit_one.py` / `resume_pr.py`.

### State conventions

| Signal | Meaning |
|--------|---------|
| `benchmarks/<M>/results/<DS>/result.yaml` exists | Compute done |
| `benchmarks/<M>/submissions/<DS>/<slug>.yaml` has `reproduced_by:` | PR merged |
| `benchmarks/<M>/submissions/<DS>/<slug>.yaml` exists, no `reproduced_by:` | PR open, not merged |
| Open PR on dataset repo whose title contains model display name | Active PR (find via `get_repo_discussions`) |

**Key:** use `result.yaml` (written atomically at end of run) to check compute
readiness — not `scores.txt` (written progressively, present before run finishes).

## Control rules

- **One gate.** The written plan is the only routine stop. After approval, run the
  per-dataset cycle to the end without asking.
- **Skip, don't halt.** A **per-dataset** failure (compute error, insane/inverted
  EER, reproduce mismatch, red `verify-pr`, persistent badge miss) → **skip that
  dataset, record why, continue with the rest.** Never abort the whole run for one
  dataset. Surface all skips in the final report.
- **Stop only for upfront blockers** — a **missing checkpoint**, a **wrong-domain
  or genuinely ambiguous source repo** (e.g. a singing-voice repo for a speech
  arena), or a **broken environment** (no GPU, HF auth fails, can't create the
  model repo). These are not per-dataset; continuing serves nothing. Ask, then
  continue.
- **One MR at a time.** Never open the next dataset's MR before the current is
  merged/skipped.
- **Local-only.** Datasets come from `benchmarks/` via the local registry; never
  download, never `--no-local`.
- **Disable the network proxy for >1 GB transfers.** This env routes HTTP(S) through a network
  proxy (`HTTP_PROXY`/`HTTPS_PROXY`, distinct from RTK) that throttles/drops large transfers. For
  any HF transfer >1 GB (uploading the checkpoint, downloading a big source checkpoint), run the
  command with the proxy vars unset — `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy
  <cmd>` (or `unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy` first). Keep the proxy for small
  ops (scores.txt upload, MR/PR commits, verify polling).
- **Guideline fixes: propose, then ask** for *official* docs (`docs/submitting/*`,
  `docs/developing/*`) — report + wait, record in `implementation-notes.md`. This
  skill file itself is the user's to edit on request.

## Common pitfalls (from testing-and-pitfalls.md + lived runs)

| Symptom | Cause / fix |
|---------|-------------|
| EER ≈ (100 − true) | Score direction flipped — higher must mean bona fide |
| Numbers drift, `reproduce` disagrees | Double resampling — don't resample |
| `--model-module` import fails/slow | Heavy work in `__init__` — move to `load()` |
| TooManySkips abort | `> 5%` of trials skipped — fix audio handling |
| Passes bs=1, wrong at bs>1 | Batch bug hidden by per-item fallback — test real `batch_size > 1` |
| 404 / re-streams full audio at `submit` | Use the manual per-dataset upload path, not `submit` |
| verify-pr "never posted" but PR is fine | Verdict is authored by the submitter account — detect by content, not author |
| Some verify runs dropped on a burst | You opened >1 MR at once — open exactly one at a time |
| Merged model not on the board | Empty `reproduction` block — fill `match: inference` at merge |
| EER badge shows "404: badge not found" (hyphenated dataset, e.g. CD-ADD) | Old comment from before the 2026-10-28 package fix. Re-dispatch `post-merge-badge` (edits the comment in place) or escape `-` as `--` by hand; verify with `curl … \| grep '<title>'` |
| verify-pr fails ~200s, no verdict, on the largest dataset (e.g. 611k-trial ASVspoof2021_DF) | Un-retried label-stream (429/blip) at scale, not a real mismatch — re-dispatch (sweep backstop helps); confirm correctness with `reproduce --no-local` |
| Can't write/PR to a non-org model repo (e.g. `lab260/AASIST3`) | Fine-grained token is entity-scoped — opening even a PR cross-org 403s; needs a token scoped to that org, then commit scores directly to its main |
| Checkpoint upload/download (>1 GB) crawls / stalls / drops | Transfer is going through the network proxy; unset `HTTP_PROXY`/`HTTPS_PROXY` for it (`env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy …`) |
| No verify-pr verdicts after 50+ min despite PRs open and Space RUNNING | PR-burst drop — opening many PRs simultaneously causes CI to silently drop verify runs. Use `tools/force_merge.py` to bypass: fill reproduction block directly (scores verified locally) and merge. |
| HF `500 Internal Server Error` on `merge_pull_request` | Simultaneous parallel merges overload HF's merge endpoint. Retry with ~8s stagger — succeeds on 2nd or 3rd attempt. `force_merge.py` has built-in 3-attempt retry. |
| Duplicate PR opened for same (model, dataset) pair | Surviving `setsid`-launched lane bash scripts from a prior session create new PRs while your new orchestrator also submits. Kill old PIDs explicitly (`kill <PID>`). Before submitting fresh, always check `get_repo_discussions()` for existing open PRs with model display name in title. |
| `change_discussion_status(status='closed')` raises TypeError | Parameter is `new_status=`, not `status=`. Full call: `api.change_discussion_status(repo_id=..., discussion_num=N, new_status='closed', repo_type='dataset')` |
| Compute readiness check sees false-positive (scores.txt present, run still in flight) | Check `result.yaml` existence, not `scores.txt`. `scores.txt` is written progressively; `result.yaml` is written atomically at end of run. |
| Spoof-only dataset (LRLspoof) — EER smoke-test makes no sense, no bonafide | It's a **1-SRR (`srr_complement`)** dataset; score via DeepVoice **threshold transfer** + a custom bulk driver, not `run`. See "Spoof-only 1-SRR datasets". |
| `reproduce`/submit fails "n_trials mismatch" | `n_trials` must be the FULL label count (`len(scores) + n_skipped`), not `len(scores)`. |
| LRLspoof (or any HDD-bound dataset) computes at ~30 utt/s / ~12 h | Two processes double-read one HDD → seek thrash. Use the single-reader **dual-GPU** driver (each file read once); `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`, ~32 loader threads. |
| `soundfile`/`torchaudio` reads 0 frames on valid-looking wavs | Corrupt WAV `data`-chunk size (declares 0, real PCM follows); ffmpeg reads to EOF — add an ffmpeg fallback in the loader. Truly-empty files stay skipped. |
| Two TRT models in one process give wrong scores | Both dirs ship a `_net` module; import A, then purge A's dir from `sys.modules` before importing B. Pin each with `torch.cuda.set_device(idx)`. |
| Model name already taken by a dataset (e.g. SONAR) | Use the paper's own variant name (SONAR-Full); check names at plan time |
| `torch.onnx.export` fails: protobuf > 2 GB | Large model (two SSL encoders) → `DYNAMO_EXPORT = True` in the TRT script |
| TRT EER a bit off PyTorch on the full-dataset check (e.g. 9.83 vs 9.625) | TF32 in the FP32 engine; accept if \|ΔEER\| ≤ 0.25 and Spearman ≥ 0.999, else ask the user / use PyTorch |
| PyTorch slow on the RTX 5060 Ti (~2.5× slower than the 4070 Ti SUPER) | Build a TRT engine on the 5060 Ti too (separate sidecar key); 23 → 58 utt/s for SONAR-Full |
| EmoSpoofTTS/LRLspoof driver says model unknown | Add the model to `MODEL_MAP` / `MODELS` in `_score_emospoof.py` / `_score_lrlspoof.py` (step 4) |
| 1-SRR dataset can't compute t\* | DeepVoice not merged yet; order DeepVoice first |
| Waiting with `sleep` gets blocked by the harness | Use a background until-loop watcher on the lane/submit logs; re-launch after each event |
| Model trained on a test set's corpus/eval split but shows a normal score | Not declared: add `system.trained_on` (Arena ids) or a `provenance.yaml` `models:` entry; the cell then shows n/a* |
| Can't commit to `lab260/*` (403 even on a PR) | Default `HF_TOKEN` is fine-grained/SAS-scoped; lab260 needs the lab260 HF token at `~/.lab260_hf_token` (pass explicitly to `HfApi(token=...)`). |

## Reference

`plan-template.md` (this dir) — instantiate at step 2; the upfront half is what
the plan gate reviews, the per-dataset half is the execution log filled
autonomously. Reference models: `benchmarks/Res2TCNGuard/`, `benchmarks/W2V2-AASIST/`.

`tools/force_merge.py` — force-merge a single open PR without waiting for verify-pr
CI. Update `TODAY`, `BENCH_VERSION`, `MODEL_CFG` before use. Idempotent.

`tools/cycle.py` (needs env `ARENA_SUBMITTER_HF` + `ARENA_SUBMITTER_CONTACT` for the submission's
`submitter` block; optional `GITHUB_TOKEN_FILE`, `LAB260_TOKEN_FILE`) — one dataset end to end (PR → verify-pr → self-check → merge → badge →
backlink). Run from `benchmarks/<Model>/`; reads name/slug from `meta.yaml`. Bump
`BENCH_VERSION` before use. `tools/run_submit.sh "<DS list>"` — one-PR-at-a-time submit
loop over `cycle.py`. `tools/run_lanes.example.sh` — per-GPU compute lanes (SONAR-Full,
incl. ADD22/ADD23/EmoSpoofTTS/LRLspoof driver calls) to copy and adapt.

`tools/backfill_audit.py` — managed submission loop for backfill runs (existing
models → new datasets). Update `MODELS`, `DATASETS`, `MODEL_SLUG` before use.

`benchmarks/TRT_README.md` + `TRT_STATUS.md` — TensorRT export/inference reference.

`benchmarks/LRLspoof/_score_lrlspoof_dual.py` + `_submit_lrlspoof.py` — reference
single-reader/dual-GPU scoring driver and the 1-SRR submit flow (upload → reproduce
--scoring → direct-commit) used for XLSR-SLS + Nes2Net on LRLspoof (2026-06-22).
