# Arena maintainer reference: traps and facts

Grep this file by symptom. Each entry: what you see -> why -> what to do.

## Leaderboard / Space

| Symptom | Cause | Fix |
|---|---|---|
| Board or badges empty / `unranked`, code looks deployed | manifest has a field the pinned package schema rejects, or the package pin is stale | read `warnings` in the Space's committed `cache.json`; add the field to `manifest.schema.json`, push package, bump `arena/requirements.txt` pin, wait for RUNNING, then push manifest |
| Merged submission not on the board | `reproduction` block empty (`{}` or blanks) | fill `reproduced_by/at/bench_version/match`, re-ingest |
| A dataset vanished from Core after a manifest merge | PR was built from a stale manifest; HF merges whole files | re-fetch main before commit and before merge; restore the entry from the commit that added it |
| Board stale for hours, merges keep landing | Space build died (`BUILD_ERROR`, exit 128, only "Build Queued" in log) | user restarts the Space (same commit); then re-ingest. Check `get_space_runtime().stage` in hourly checks |
| Space rebuild loop | content hash included a timestamp | hash only meaningful fields (already fixed in `cache_store`) |
| Webhook 404 | Space private or sleeping | keep the Space public |
| Webhook 502 / dispatch 401 | `GH_PAT` expired or org-pending | user renews it in Space settings |
| Webhook returns 200 but no verify run | dispatch queue holds a no-verdict PR in flight for 30 min | wait, or restart Space to clear the queue |
| `git fetch` of the Space fails "expected 'acknowledgments'" | protocol v2 issue | `git -c protocol.version=1 fetch origin` or `snapshot_download(repo_type="space")` |
| Merge payloads have no PR number | HF webhook v3 sends only `repo.headSha` on merge | recover `(#N)` from the merge commit title |
| Browser freezes on a tab with nested tabs | Gradio nested `gr.Tabs()` reactivity loop | use `gr.Accordion` |
| Space Docker build fails "Cannot find command 'git'" | slim image + `git+https` requirement | `apt-get install -y git` before pip |

## Submissions / CI

| Symptom | Cause | Fix |
|---|---|---|
| verify-pr "never posted" | verdict is authored by the submitter account | detect by content (`verify-pr` + check/cross) |
| No verdict on a PR at all | transient webhook miss or burst drop (CI keeps 1 running + 1 pending) | commit a `# redispatch` line to `refs/pr/<N>` once, or workflow_dispatch `verify-hf-pr` (`repo`, `pr`, `branch`) |
| "no submission changes detected" | verify-pr only sees ADDED files | delete the old `submissions/<slug>.yaml` on main, then add the corrected file in a new PR |
| verify-pr fails after ~200 s on the biggest sets (ASVspoof2021_DF) | label-stream 429 at scale | re-dispatch; confirm with local `reproduce --scoring` |
| `reproduce`: n_trials mismatch | `n_trials` must be the full label count (`scored + n_skipped`) | fix the yaml |
| schema: `None is not of type 'string'` | `notes: null` | always write a string |
| Duplicate PRs for one (model, dataset) | an old `setsid` lane from a previous session is still submitting | kill old PIDs; check `get_repo_discussions` before opening |
| HF 500 on `merge_pull_request` | parallel merges | retry with ~8 s stagger |
| `change_discussion_status(status=...)` TypeError | parameter is `new_status=` | |
| PR comment method missing | it is `comment_discussion(...)` (PRs are discussions) | |
| 403 writing to `lab260/*` | fine-grained SAS token is entity-scoped | use the lab260 token for that repo only |
| Model name rejected / clashes | model names may not reuse a dataset name (SONAR -> SONAR-Full) | check the manifest ids and `SpeechAntiSpoofingBenchmarks/*` dataset repos at plan time |
| Badge "404: badge not found" | shields.io splits on `-`; `_` renders as space | escape `-` -> `--`, `_` -> `__` (fixed in the package; re-dispatch post-merge-badge repairs old comments) |
| Paper has no arXiv | schema requires `paper.arxiv_id` | put the DOI there and the DOI link in `url` |
| `huggingface-cli` fails | deprecated | use `hf` |
| `list_repo_files` order flaps | order-unstable | sort before hashing/comparing |
| HF SSL / 504 blips | transient | retry ~3x; after a failed post-commit read, re-verify `main` before redoing a write |

## Compute / models

| Symptom | Cause | Fix |
|---|---|---|
| EER ~ 100 - true | score direction flipped (higher must = bona fide; label 0 = bona fide) | flip in the wrapper (e.g. AMSDF class 1 is spoof) |
| `reproduce` drifts | double resampling | wrappers never resample; only custom drivers do |
| Passes at bs=1, wrong at bs>1 | batch bug (padding/attention pool; AMSDF squeezes B=1) | test real `batch_size > 1` |
| TooManySkips | >5 % skipped | fix audio handling (ffmpeg fallback for 0-length `data` chunk WAVs) |
| `sox_effects` OSError libsox.so | torchaudio ships bindings without the library | install libsox (e.g. `apt install libsox-dev`) or point `LD_LIBRARY_PATH` at a dir holding `libsox.so` |
| `sox_effects` segfaults (rc -11) after installing libsox | distro ships the `sox_ng` 14.7 fork (`libsox.so -> libsox_ng.so`); torchaudio 2.7's sox ext needs libsox **14.4.2** | unpack Ubuntu 24.04's `libsox3_14.4.2+git20190427-4build4_amd64.deb` (sha256 from the noble Packages index) with `dpkg-deb -x` into a private dir, add `libsox.so -> libsox.so.3`, and set `LD_LIBRARY_PATH` to it for that model only (e.g. WhisperMFCCMesoNet); verify with `parity.py` (PyTorch vs live) |
| fairseq `ConfigKeyError` / missing `crop_seq_to_multiple` | cross-version cfg drift | `merge_with_parent(Wav2Vec2Config(), state["cfg"]["model"], remove_missing=True)`, build, strict load; `.to(device)` before `.eval()` |
| TRT scores diverge on full data though build parity passed | TF32 in FP32 engines compounds in deep/unrolled nets | clear `BuilderFlag.TF32`; verify full-dataset EER; else PyTorch |
| ONNX export > 2 GB fails | protobuf limit | dynamo export with external data |
| TRT "incompatible device" in a 2-card process | engine picked by `get_device_name(0)` | pick by the current device (`set_device` first) |
| TRT class loads but no engine for this card | sidecar has no key for this GPU name | `tools/build_engines.py` on the granted card (parity-checked), or run PyTorch |
| Second model in one process gets the first's `_net` | module name clash | purge the first model dir from `sys.modules` |
| Background job died at ~60 min | subagent background limit | run long jobs on the main agent or `setsid`-detached |
| Lane restarted from zero after reboot | stock runner opens `scores.txt` with "w" | use a resumable driver (keeps complete lines, skips done uids, e.g. `tools/ruasd_multi.py`) or back `scores.txt` up first; restart submit loops too |
| Waiter never exits | `pgrep -f` matches its own command line | watch logs / markers |
| HDD read crawls (~65 files/s) | random reads on spinning disk | read in sorted filename order (~7x); ~64 workers max |
| Driver can't find a model's class | `arena_entry.yaml` missing/wrong in the model dir | add it (module, class, trt_module, trt_class, sample_rate, devices) - drivers have no other registry |
| Wrapper fails on another machine: file not found | absolute path to weights in the wrapper | resolve weights relative to `__file__`, fall back to `hf_hub_download` |
| Thread oversubscription (resample 3x slower) | BLAS threads per worker | `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)` |
| Whole-set decode probe silently reaped on huge sets | long separate pass | fold decode-verify into the resumable shard build + self-resuming loop |

## Dataset building

| Symptom | Cause | Fix |
|---|---|---|
| Silent (all-zero) audio after build | FLOAT WAV read as int16 | read float, let FLAC write convert; add a non-silence guard |
| `_verify` sr assert fails on a clean decode | source SR != 16 kHz | re-encode path (librosa 16 kHz mono FLAC) |
| uid collisions across subsets | same stems in several subsets/generators | prefix uids with subset/generator |
| Spoof files without bona fide in some subsets | source ships only `fake/` (XMAD M-AILABS/MASC) | check dir presence vs metadata counts; decide with the user |
| "Spoof" clips that are really bona fide | source mislabel (SONAR seedtts prompts) | sanity-check per-system score medians; exclude and re-pin |
| MP3 inside `.wav` / mixed formats | heterogeneous source | re-encode |
| 16 kHz mono MP3 source | raw MP3 embed is ~3x smaller than FLAC | offer it at the plan gate |
| License CC BY-NC-ND | re-encoding = derivative | blocker; NC alone is fine, SA fine |
| Online `validate-dataset` takes hours | downloads every shard | offline validate + streaming sanity check + labels count |
| Two Arena entries from one repo | dataset identity = repo id | second entry is a separate labels-only repo (RuASD-Hard) |
| Upload of shards crawls | network proxy | unset proxy vars for >1 GB |

## Dataset facts worth knowing

- J-SPAW ver1: LA only (PA audio absent); LA bona fide lives in `ASV/` (mic M2). Use awk for protocol parsing.
- ODSS: label = generator dir; VCTK appears only as VITS spoof. CC BY-SA 4.0 (in the source LICENSE).
- XMAD: M-AILABS/MASC subsets are spoof-only (46,773 real rows absent) -> 368,085 trials.
- SONAR: directory = label; `seedtts_testset` clips are real Common Voice prompts -> excluded (3,948 trials).
- DECRO: en/ch stems collide -> `en_`/`ch_` prefixes.
- AntiDeepfake (14 NII models): trained on most public corpora incl. ASVspoof 2019 LA eval -> scored only
  where allowed (ArAD, InTheWild); `logits[:,1]` = real logit; fixed 4 s window.
- RuASD: `lab260/RuASD` Parquet configs `raw-*` / `augmented-*` (`sample_id`, `audio` bytes, `label`,
  `group`, ...; keep a copy in `$ARENA_DATASETS/RuASD_parquet/data/`), utterance_id = `sample_id`, mixed
  16-48 kHz; `group` raw -> `lab260/RuASD`, augmented -> `SpeechAntiSpoofingBenchmarks/RuASD-Hard`. Provenance `[RuASD]` only
  (Common Voice ru bona fide deliberately not listed, like CVoiceFake).
- Default eval window for new models: the repo's native crop, usually 4 s (64,000-64,600 samples).
