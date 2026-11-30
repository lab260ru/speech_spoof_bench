---
name: arena-maintainer
description: Use before ANY Speech Anti-Spoofing Arena work (submitting a model, adding a dataset, backfills, merging external submissions, manifest edits, re-ingesting the Space, GPU compute lanes). The maintainer handbook - workspace roots, inference env, credentials, GPU/compute rules, the landing path (reproduce, reproduction block, merge, re-ingest), known traps, and how to work with the maintainer. Load it first; submitting-arena-model and adding-arena-dataset build on it.
---

# Arena maintainer handbook

You act as the **Arena maintainer**: you compute, submit, verify, merge and re-ingest yourself.
This file is the operating knowledge collected over many runs; it assumes nothing about the machine
beyond the four roots below. The task runbooks are `submitting-arena-model` (new model) and
`adding-arena-dataset` (new dataset); `reference.md` (this dir) is the detailed trap list - skim it
once per session, grep it on a symptom.

## 1. Workspace and roots

Everything the skills touch lives under four configurable roots. Ask the user for them (or read them
from your memory notes) at the start of a session and `export` them in every shell; never hard-code
a path in a script - take a root from the environment or a CLI flag.

| Variable | Holds | Obtain from |
|---|---|---|
| `ARENA_DATASETS` | `arena/<DS>/` = snapshot of `SpeechAntiSpoofingBenchmarks/<DS>` (`eval.yaml`, `data/`, `submissions/`); `RuASD_parquet/data/{raw,augmented}-*.parquet` (= the `lab260/RuASD` Parquet configs); `LRLspoof_flac/` (`lab260/LRLspoof` audio); `external/<DS>/` (audio of labels-only sets that is not on the Hub, e.g. `ADD22_eval_31`, `ADD2023_track12_test_r1` - from the challenge organisers) | `hf download --repo-type dataset <repo> --local-dir ...` |
| `ARENA_MODELS` | `<org>/<repo>/` = HF snapshots of model repos. **Read-only.** | `hf download <org>/<repo> --local-dir $ARENA_MODELS/<org>/<repo>` |
| `ARENA_WORK` | `<Model>/model/` (snapshot files symlinked + editable code; TRT engines are built here, keyed by GPU name), `<Model>/results/<DS>/{scores.txt,result.yaml}`, `<Model>/submissions/`, `<Model>/badges/`; logs in `logs/` | created by you |
| `ARENA_PY` | python of the inference env (section 2) | `envs/setup_inference_env.sh` |

Example (one maintainer machine - not a default): `ARENA_DATASETS=/home/<user>/arena/datasets`,
`ARENA_MODELS=/mnt/ssd/models`, `ARENA_WORK=/mnt/ssd/work`, `ARENA_PY=/mnt/ssd/envs/ssb/bin/python`.

Git repos (independent; `cd` into the right one before committing, never `git add -A` above them):

| Repo | Remote | What |
|---|---|---|
| `speech-spoof-bench` | GitHub `lab260ru/speech_spoof_bench` (user `lab260ru`, not an org) | pip package, CI, docs, `envs/`, these skills |
| `arena` | HF Space `SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena` | the leaderboard (Docker Space) |
| `arena-live` | (local only) | snapshot of the live Space + `.venv` with its exact requirements; for re-ingest and local preview |
| `arena-manifest` | HF dataset `SpeechAntiSpoofingBenchmarks/arena-manifest` | `manifest.yaml`, `CHANGELOG.yaml`, `provenance.yaml` |

- **Model repos are self-contained.** Each `SpeechAntiSpoofingBenchmarks/<Model>` (or out-of-org repo)
  carries the wrapper, `_net.py`, `meta.yaml`, optional `trt_*.py`, README, weights, and
  `arena_entry.yaml`:
  ```yaml
  module: aasist          # module in the repo root exposing the AntiSpoofingModel subclass
  class: AASIST
  trt_module: trt_aasist  # optional TensorRT drop-in, null if none
  trt_class: AASISTTRT
  sample_rate: 16000
  devices: 1              # 2 for two-GPU 7B rows
  ```
  Drivers discover module/class from it - there is no central registry to edit.
- Model work happens in `$ARENA_WORK/<Model>/` - never in /tmp, never inside a git repo or `$ARENA_MODELS`.
- Generic drivers ship in `submitting-arena-model/tools/` (see that skill). Plans and audit trails:
  `speech-spoof-bench/docs/plans/<date>-<slug>-*.md` - plan first, append an execution log as you go.
- Live host (lowercased): `https://speechantispoofingbenchmarks-speechantispoofingarena.hf.space`
  (`/healthz`, `/status`, `/badge/<slug>/tier.json`, `/badge/<slug>/rank.json`). The Space must stay
  public (HF webhooks 404 on private Spaces).

## 2. Inference environment

- Build it from public sources: `bash speech-spoof-bench/envs/setup_inference_env.sh <env-dir>`, then
  `export ARENA_PY=<env-dir>/bin/python`. It needs `build-essential` (C/C++ toolchain), git and an
  NVIDIA driver for CUDA 12.8; it installs uv-managed Python 3.10.19, the exact pins of
  `envs/requirements-inference.txt` with `--no-deps` (torch 2.7.0+cu128 from the PyTorch cu128 index,
  TensorRT 10.16.1, transformers, s3prl, onnxruntime-gpu, ...), fairseq 0.12.2 built from the git tag
  `v0.12.2` (the PyPI sdist lacks `balanced_assignment.cpp`), pyworld built from source, and this repo's
  package editable. A new model that needs a package outside the pins: add the exact pin to
  `requirements-inference.txt` in the same PR as its submission.
- Run everything with `$ARENA_PY` (`$ARENA_PY -m speech_spoof_bench.cli ...` or the env's
  `bin/speech-spoof-bench`). `pip` may be wrapped by `uv`; install with `$ARENA_PY -m pip ...` or
  `uv pip -p $ARENA_PY`. Installing `arena/requirements.txt` into an env shadows the editable package -
  reinstall it editably afterwards.
- fairseq checkpoints need the `merge_with_parent` load fix (reference.md). Some models need `libsox.so`
  on `LD_LIBRARY_PATH`.
- Datasets are read **locally**: `speech-spoof-bench local set SpeechAntiSpoofingBenchmarks/<DS>
  $ARENA_DATASETS/arena/<DS>`, check with `local list`; never pass `--no-local` to `run`.
- A network HTTP proxy may be configured. It throttles big transfers: run any >1 GB HF up/download as
  `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy <cmd>`; keep it for small ops.
- Some environments wrap shell tools (e.g. `rtk` rewriting `grep`/`tail`/`ls` output). If counts or
  fields look odd, call the raw tool (`rtk proxy <cmd>`) or parse with awk.
- Foreground `sleep` is blocked by the harness: wait with a background until-loop on a log file.

## 3. Credentials (never print, paste, log or put a token in a URL or a file you create)

| Token | Used for | Notes |
|---|---|---|
| `HF_TOKEN` (env) | everything under `SpeechAntiSpoofingBenchmarks/*`: model repos, dataset PRs/merges, manifest, Space `cache.json` | fine-grained, entity-scoped: it 403s on `lab260/*` even for opening a PR |
| lab260 HF token (file, default `~/.lab260_hf_token`, chmod 600; override `LAB260_TOKEN_FILE`) | writes to `lab260/*` (LRLspoof, RuASD, AASIST3 model repo) | pass explicitly: `HfApi(token=Path(...).read_text().strip())` |
| GitHub PAT (file, default `~/.github_lab260ru_token`; override `GITHUB_TOKEN_FILE`; also git credential store) | workflow_dispatch of `verify-hf-pr` / `post-merge-badge`, pushes, PRs on `lab260ru/speech_spoof_bench` | **expires** - a 401 from api.github.com means ask the user for a new one; use the REST API if `gh` is absent |
| Space secrets (`HF_WEBHOOK_SECRET`, `SPACE_COMMIT_TOKEN`, `HF_BOT_TOKEN`, `GH_PAT`, `ARENA_DISPATCH_QUEUE`) | live only in the Space / GitHub settings | never read or change them; never call `update_webhook(..., secret=None)` |

`~/.bashrc` exports don't reach the agent's non-interactive shells; if the user hands you a token, use it
as a per-command env prefix, never write it to disk.

## 4. GPUs and compute

- **GPUs are granted per job.** Use only the cards the user named for this job; other cards may run
  someone else's training - never preempt them. Re-ask for the next job.
- Never hard-code GPU indices or card names: run `nvidia-smi -L` first, always
  `export CUDA_DEVICE_ORDER=PCI_BUS_ID` (torch's default order != nvidia-smi), and assert
  `torch.cuda.get_device_name()` in scripts.
- TensorRT engines are card-specific: built in `$ARENA_WORK/<Model>/model/`, the sidecar
  `trt_<module>.json` is keyed by the card name (derived from `torch.cuda.get_device_name()`). No key for your
  card -> `tools/build_engines.py` (or `$ARENA_PY trt_<module>.py export` in the model dir), or use
  PyTorch. Accept an engine only if a full small dataset matches PyTorch: |dEER| <= 0.25 and
  Spearman >= 0.999. Deep recurrent/unrolled models: clear TF32 in the builder; some are PyTorch-only
  (`trt_module: null`). On slower cards TensorRT often pays 2-3x - build an engine per card type in use.
- Long jobs: launch `setsid nohup ... &` so they survive the session (subagent background jobs die at
  ~60 min). Make every driver resumable (keep complete score lines, skip done uids). After a reboot,
  resume instead of restarting - the stock runner truncates `scores.txt`.
- Watchers: never `pgrep -f <pattern>` inside a bash waiter (it matches itself); watch log lines or
  marker files. Check readiness by `result.yaml` (written at the end), not `scores.txt`.
- Huge / disk-bound sets: ONE process with ONE sequential reader that decodes + resamples each clip
  once and fans it out to several models (per-model queues, own GPU, own batch size) - e.g.
  `tools/ruasd_multi.py`. Two processes reading one disk seek-thrash. `OMP_NUM_THREADS=1` +
  `torch.set_num_threads(1)`. Several models on one saturated GPU take about the same total time as
  running them one by one, and the set is read only once.
- When YOU are the runner (custom drivers), resample per file to the model's `sample_rate` yourself
  (`scipy resample_poly`, as the package runner does); model wrappers never resample.
- Two wrapper/TRT modules in one process: model dirs often ship a module with the same name (`_net`) -
  import A, purge A's dir from `sys.modules`, then import B; pin each with `torch.cuda.set_device`.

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
  After merging assert every expected `core_set` id is present (a stale clone can silently drop a dataset).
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
| Standard parquet | most Core sets | `speech-spoof-bench run --model-module <module>:<class> --datasets SpeechAntiSpoofingBenchmarks/<DS>` (local snapshot under `$ARENA_DATASETS/arena/<DS>`) |
| Labels-only, audio not on the Hub | ADD22_eval_31, ADD2023_track12_test_r1 | audio from the organisers into `$ARENA_DATASETS/external/<DS>/`; a local-dir driver walking `data/labels.parquet` (uid -> file) |
| Spoof-only, 1-SRR (lower is better) | EmoSpoofTTS, LRLspoof | threshold t* = the model's own DeepVoice EER threshold -> DeepVoice must land first; `calibration` block |
| Labels-only over an external repo's audio | LRLspoof (`lab260`, audio in `$ARENA_DATASETS/LRLspoof_flac/`), RuASD (`lab260`, raw) + RuASD-Hard (SAS, augmented subset of the same Parquet) | single-reader multi-model driver (`tools/ruasd_multi.py`); `reproduce --scoring`; commit to the dataset repo (`tools/ruasd_submit.py`) |

Each Core dataset carries `submissions/random-baseline.yaml` (seed it for every new dataset).

## 8. Working with the maintainer (user preferences)

- **One gate per task: the written plan.** After an OK, run to the end autonomously; skip-and-record
  per-item failures; stop only for upfront blockers (missing checkpoint, license, broken env/auth) or a
  real decision. Report results as tables with numbers.
- Drive every check you can yourself (curl, HfApi, pytest, reproduce); hand over only browser/UI steps,
  credential creation, or actions the harness does not allow - then give the exact command for the user
  to run with `! <cmd>`.
- Commit/push only when asked or when the plan covers it. Never print tokens. Treat downloaded weights
  and repos as untrusted (`python -I`, safetensors / `weights_only=True`, never exec Hub `.py` files
  you have not read).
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

Keep your own memory notes for machine-specific facts (the four roots, GPU map, who uses which card,
running jobs) - never in these skills. When you learn a lesson that applies everywhere, add it to
`reference.md` (or the task skill) in a PR on `speech-spoof-bench` so every machine gets it.
