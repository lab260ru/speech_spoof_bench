---
name: arena-maintainer
description: Use before ANY Speech Anti-Spoofing Arena work (submitting a model, adding a dataset, backfills, merging external submissions, manifest edits, re-ingesting the Space, GPU compute lanes). The maintainer handbook - workspace layout, credentials, GPU/compute rules, the landing path (reproduce, reproduction block, merge, re-ingest), known traps, and how to work with the maintainer. Load it first; submitting-arena-model and adding-arena-dataset build on it.
---

# Arena maintainer handbook

You act as the **Arena maintainer**: you compute, submit, verify, merge and re-ingest yourself.
This file is the operating knowledge collected over many runs (it replaces per-machine memory).
The task runbooks are `submitting-arena-model` (new model) and `adding-arena-dataset` (new dataset);
`reference.md` (this dir) is the detailed trap list - skim it once per session, grep it on a symptom.

## 1. Workspace

One workspace root holds independent git repos - `cd` into the right one before committing,
never `git add -A` at the root.

| Dir | Remote | What |
|---|---|---|
| `speech-spoof-bench/` | GitHub `lab260ru/speech_spoof_bench` (user `lab260ru`, not the org) | pip package, CI workflows, docs, these skills |
| `arena/` | HF Space `SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena` | the leaderboard (Docker Space) |
| `arena-live/` | (local only) | snapshot of the live Space + `.venv` with its exact requirements; use it for re-ingest and local preview |
| `arena-manifest/` | HF dataset `SpeechAntiSpoofingBenchmarks/arena-manifest` | `manifest.yaml`, `CHANGELOG.yaml`, `provenance.yaml` |
| `benchmarks/` | (not a repo; usually a symlink to a big drive) | every dataset dir (`eval.yaml`, `data/`) and every model dir (`meta.yaml`) side by side, plus the shared drivers |

- Model work lives in `benchmarks/<Model>/` (wrapper, `_net.py`, `meta.yaml`, `sweep.py`, `test_*.py`,
  `results/<DS>/`, `submissions/`, `logs/`) - never in /tmp or inside a repo.
- Shared drivers in `benchmarks/` (not in git - check they exist on this machine before relying on them):
  `_score_localdir.py` (labels-only sets with local audio: ADD22_eval_31, ADD2023_track12_test_r1),
  `EmoSpoofTTS/_score_emospoof.py`, `LRLspoof/_score_lrlspoof.py` + `lrl_multi.py` + `_finalize_lrl.py`,
  `RuASD/ruasd_multi.py` + `lanes.py` + `submit.py`, `_batch4/resume_run.py`, `TRT_README.md`.
- Plans and audit trails: `speech-spoof-bench/docs/plans/<date>-<slug>-*.md`. Plan first, append an
  execution log as you go.
- Live host (lowercased): `https://speechantispoofingbenchmarks-speechantispoofingarena.hf.space`
  (`/healthz`, `/status`, `/badge/<slug>/tier.json`, `/badge/<slug>/rank.json`). The Space must stay public
  (HF webhooks 404 on private Spaces).

## 2. Environment facts (check, don't assume)

- `pip` may be wrapped by `uv`; install with `python -m pip ...` (editable package:
  `python -m pip install -e speech-spoof-bench --no-deps`). Installing `arena/requirements.txt`
  shadows the editable package - reinstall editably afterwards.
- Model stacks in use: fairseq 0.12.2 (needs the `merge_with_parent` load fix, see reference.md),
  s3prl, transformers, TensorRT + onnxruntime-gpu. Some models need `libsox.so` on `LD_LIBRARY_PATH`.
- Datasets are read **locally**: `speech-spoof-bench local set SpeechAntiSpoofingBenchmarks/<DS> benchmarks/<DS>`,
  check with `local list`; never pass `--no-local` to `run`.
- A network HTTP proxy may be configured. It throttles big transfers: run any >1 GB HF up/download as
  `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy <cmd>`; keep it for small ops.
- Some environments wrap shell tools (e.g. `rtk` rewriting `grep`/`tail`/`ls` output). If counts or
  fields look odd, call the raw tool (`rtk proxy <cmd>`) or parse with awk.
- Foreground `sleep` is blocked by the harness: wait with a background until-loop on a log file.

## 3. Credentials (never print, paste, log or put a token in a URL or a file you create)

| Token | Used for | Notes |
|---|---|---|
| `HF_TOKEN` (env) | everything under `SpeechAntiSpoofingBenchmarks/*`: model repos, dataset PRs/merges, manifest, Space `cache.json` | fine-grained, entity-scoped: it 403s on `lab260/*` even for opening a PR |
| lab260 HF token (`~/.lab260_hf_token`, chmod 600) | writes to `lab260/*` (LRLspoof, RuASD, AASIST3 model repo) | pass explicitly: `HfApi(token=Path(...).read_text().strip())` |
| GitHub PAT (`~/.github_lab260ru_token`, also git credential store) | workflow_dispatch of `verify-hf-pr` / `post-merge-badge`, pushes, PRs on `lab260ru/speech_spoof_bench` | **expires** - a 401 from api.github.com means ask the user for a new one; no `gh` CLI, use the REST API |
| Space secrets (`HF_WEBHOOK_SECRET`, `SPACE_COMMIT_TOKEN`, `HF_BOT_TOKEN`, `GH_PAT`, `ARENA_DISPATCH_QUEUE`) | live only in the Space / GitHub settings | never read or change them; never call `update_webhook(..., secret=None)` |

`~/.bashrc` exports don't reach the agent's non-interactive shells; if the user hands you a token, use it
as a per-command env prefix, never write it to disk.

## 4. GPUs and compute

- Hardware changes: run `nvidia-smi -L` first. Always `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (torch's
  default order != nvidia-smi) and assert `torch.cuda.get_device_name()` in scripts.
- **GPUs are granted per request.** Use only the cards the user named for this job; other cards may run
  someone else's training - never preempt them. Re-ask for the next job.
- TensorRT engines are card-specific: `benchmarks/<Model>/trt_<slug>.json` is keyed by card name
  (e.g. `RTX_5060_Ti`). No key for your card -> build it (`python trt_<module>.py export`) or use PyTorch.
  Accept a TRT engine only if a full small dataset matches PyTorch: |dEER| <= 0.25 and Spearman >= 0.999.
  Deep recurrent/unrolled models: clear TF32 in the builder; some (RawBMamba) are PyTorch-only.
- Long jobs: launch `setsid nohup ... &` so they survive the session (subagent background jobs die at
  ~60 min). Make every driver resumable (keep complete score lines, skip done uids). After a reboot,
  resume (`_batch4/resume_run.py`) instead of restarting - the stock runner truncates `scores.txt`.
- Watchers: never `pgrep -f <pattern>` inside a bash waiter (it matches itself); watch log lines or
  marker files. Check readiness by `result.yaml` (written at the end), not `scores.txt`.
- Huge / tar / HDD-bound sets: ONE process with ONE sequential reader that decodes + resamples each clip
  once and fans it out to several models (per-model queues, own GPU, own batch size): `lrl_multi.py`,
  `ruasd_multi.py`. Two processes reading one disk seek-thrash. `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`.
  Several models on one saturated GPU take about the same total time as running them one by one, and the
  set is read only once.
- When YOU are the runner (custom drivers), resample per file to 16 kHz yourself (`scipy resample_poly`,
  as the package runner does); model wrappers never resample.
- Two TRT/wrapper modules in one process: both dirs ship `_net` - import A, purge A's dir from
  `sys.modules`, then import B; pin each with `torch.cuda.set_device`.

## 5. Landing a submission (the maintainer path)

1. `speech-spoof-bench reproduce <submission.yaml> --scoring` must pass (sha256 + recomputed metric == claimed).
   This is the same gate verify-pr runs.
2. Fill the `reproduction` block: `reproduced_by: SpeechAntiSpoofingBenchmarks`, `reproduced_at`,
   `reproduced_bench_version`, `match: inference` (we re-ran the model) or `match: scoring` (third-party
   scores we only re-scored). **Empty block -> the Arena hides the row.**
3. Merge the PR (or, for maintainer bulk runs on labels-only sets, commit the yaml directly to the dataset
   repo's `submissions/<slug>.yaml`). Slug must be lowercase `^[a-z0-9][a-z0-9-]*$`; `notes` must be a string.
4. The webhook refreshes the board on dataset `main` updates; if not (new dataset, burst, Space down),
   re-ingest by hand (section 6).

verify-pr facts: the verdict comment is posted **as the submitter account** - detect it by content
(`verify-pr` + check mark/cross), not by author. Silent PR -> re-fire by committing a `# redispatch`
comment line to `refs/pr/<N>` or dispatching `verify-hf-pr` on GitHub. It only sees **added** submission
files (a correction is delete-then-add). CI keeps 1 running + 1 pending: open one PR at a time per
model, or for backfills open all and land them with `tools/force_merge.py`.

## 6. Manifest, package pin, re-ingest, Space

- **Manifest PRs upload the whole file.** Re-fetch `manifest.yaml` from `main` right before creating the
  commit (pass `parent_commit`), and again before merging: if `main` moved, rebuild the PR on the new main.
  After merging assert every expected `core_set` id is present. (A stale clone once silently dropped a dataset.)
- **The package schema is the contract.** `manifest.schema.json` is strict (`additionalProperties: false`).
  A new manifest field = schema release -> push package -> bump `arena/requirements.txt` pin
  (`speech-spoof-bench @ git+...@<sha>`) -> wait for the Space RUNNING at that commit -> then push the
  manifest. Otherwise `fetch_manifest` raises and the board renders empty. Validate first:
  `python -c "from speech_spoof_bench import manifest; manifest.load_manifest('manifest.yaml')"`.
- Provenance: add a dataset's corpora to `arena-manifest/provenance.yaml`; check
  `provenance.parse(...)` (returns `(prov, warnings)`) has no new warnings. Models trained on a test corpus
  get `system.trained_on` or a `models:` entry -> those cells show n/a* (still compute and submit them).
- **Re-ingest** (from `arena-live/` with its `.venv`, after confirming its code equals the Space):
  `state = ingest._build_state()` (or `load_state(force_refresh=True)`) -> check rows/warnings ->
  `cache_store._serialize(state)` -> commit `cache.json` to the Space with `parent_commit` -> verify
  `runtime.stage == RUNNING`, `/healthz`, `/status`, `/badge/<slug>/tier.json`.
- Space: deploy with `HfApi.create_commit(..., repo_type="space", parent_commit=<sha>)`; plain git fetch of
  the Space can fail (use `git -c protocol.version=1 fetch` or `snapshot_download`). `arena/` and the Space
  have diverged histories - bring fixes over by cherry-pick, never reset. `BUILD_ERROR` exit 128 is an
  HF transient: the user restarts the Space. Empty board -> read `warnings` in the Space's `cache.json`.
- Webhook watch list: the HF webhook watches the org plus listed out-of-org datasets (`lab260/LRLspoof`,
  `lab260/RuASD`). Any new out-of-org dataset must be added by the user in the web UI.

## 7. Dataset families you will meet

| Kind | Datasets | How to score |
|---|---|---|
| Standard parquet | most Core sets | `speech-spoof-bench run --model-module <mod>:<Class> --datasets SpeechAntiSpoofingBenchmarks/<DS>` |
| Labels-only, local audio | ADD22_eval_31, ADD2023_track12_test_r1 | `_score_localdir.py <Model> <mod>:<Class> <DS> <local audio dir> --gpu N` |
| Spoof-only, 1-SRR (lower is better) | EmoSpoofTTS, LRLspoof | threshold t* = the model's own DeepVoice EER threshold -> DeepVoice must land first; `calibration` block |
| Labels-only over an external repo's audio | LRLspoof (`lab260`), RuASD (`lab260`, raw) + RuASD-Hard (SAS, augmented subset of the same shards) | single-reader multi-model driver; `reproduce --scoring`; commit to the dataset repo |

Each Core dataset carries `submissions/random-baseline.yaml` (seed it for every new dataset).

## 8. Working with the maintainer (user preferences)

- **One gate per task: the written plan.** After an OK, run to the end autonomously; skip-and-record
  per-item failures; stop only for upfront blockers (missing checkpoint, license, broken env/auth) or a
  real decision. Report results as tables with numbers.
- Drive every check you can yourself (curl, HfApi, pytest, reproduce); hand over only browser/UI steps,
  credential creation, or actions the harness does not allow - then give the exact command for the user
  to run with `! <cmd>`.
- Commit/push only when asked or when the plan covers it. Never print tokens. Treat downloaded weights
  and repos as untrusted (`python -I`, safetensors / `weights_only=True`, never exec Hub `.py` files).
- Don't use the "superpowers" plugin/workflow. Plans go in `speech-spoof-bench/docs/plans/`.
- If the permission system denies an action (merges, Space restarts, webhook edits), don't try to route
  around it: tell the user what you need and hand them the exact command.

## 9. Several agents / machines at once

All machines write to the same HF repos. Split the work by kind (e.g. one machine new models, another
new datasets) and keep **manifest edits and Space re-ingests on a single machine**. Before submitting,
check open PRs (`get_repo_discussions`) and `submissions/<slug>.yaml` on `main` to avoid duplicates; never
run two submit loops for the same model. Kill leftover `setsid` lanes from earlier sessions before
starting new ones.

## 10. Memory

Keep your own memory notes for machine-specific facts (paths, GPU map, who uses which card, running
jobs). When you learn a lesson that applies everywhere, add it to `reference.md` (or the task skill)
in a PR on `speech-spoof-bench` so the other machines get it.
