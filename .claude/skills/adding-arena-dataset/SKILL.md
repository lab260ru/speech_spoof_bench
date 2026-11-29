---
name: adding-arena-dataset
description: Use when packaging or adding a new dataset into the Speech Anti-Spoofing Arena from a raw audio directory plus a label/protocol file, or when working under a new $ARENA_DATASETS/arena/<Dataset>/. Triggers on a raw audio path plus "add/package/prepare this dataset for the arena".
---

# Adding a dataset to the Arena

## Overview

Drive a raw audio dir + its label/protocol into an Arena-ready HF dataset, all the way to a
**live leaderboard row**. **There is exactly ONE approval gate: the written plan.** Build,
validate, push, open the manifest + baseline PRs, **and land them yourself** (merge, reproduce,
re-ingest, commit the Space cache) autonomously after it. You ARE the maintainer — do not stop to
hand off merge/re-ingest steps; the user does not want to be asked each time. The authoritative
shape + rules live in the repo docs; this skill is the controllable runbook over them. Paths use
the roots from `arena-maintainer` §1 (`$ARENA_DATASETS`, `$ARENA_WORK`, `$ARENA_PY`).

**Input:** a raw audio dir + a protocol/label source. Infer the rest: the dataset **Name**
(keep the source's casing — e.g. `ASVspoof5`, `CD-ADD` — it is used verbatim for `$ARENA_DATASETS/arena/<Name>/`,
the HF repo `SpeechAntiSpoofingBenchmarks/<Name>`, and the manifest id; there is **no** separate
lowercase repo slug — lowercase slugs are a model-submission concept); the protocol column→field
mapping and expected counts; license (confirm redistribution); manifest set (**Core by default**;
Extended only if explicitly requested).

## Read these first (do not skip)

- `.claude/skills/arena-maintainer/SKILL.md` (+ `reference.md`) — roots, env, credentials, the
  manifest/re-ingest mechanics and known traps. Load it before this runbook.
- `speech-spoof-bench/docs/developing/new-dataset.md` — canonical repo shape, the D1–D7 checks
- `speech-spoof-bench/docs/submitting/submit-dataset.md` — publish + manifest-PR path
- `speech-spoof-bench/docs/architecture/versioning.md` — Core vs Extended, re-pinning
- A reference dataset repo (snapshot it to `$ARENA_DATASETS/arena/<DS>/`, it ships its
  `build_parquet.py`): `SpeechAntiSpoofingBenchmarks/ASVspoof5` (clean **raw-byte embed** path) or
  `SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA` (**re-encode** path for undecodable source FLAC)

## The single gate (the only routine stop)

| Gate | When | Present to user | Proceed on |
|------|------|-----------------|------------|
| **Plan** | Plan written, **before** building/probing/pushing | dataset **Name** (source casing; = `$ARENA_DATASETS/arena/<Name>/` + HF repo + manifest id, no lowercase slug), raw source paths, protocol column→field map + expected total/bonafide/spoof, license (+redistribution), manifest set (**Core by default**; Extended only if explicitly requested — flag the coverage impact), builder path (clean-embed vs re-encode, pending the probe), shard sizing | explicit OK |

After this gate, **do not ask for routine approval** — run the pipeline to the end, then report.
Stop only for an upfront blocker (see Control rules).

## Workflow

### Before the gate
1. **Read the canon** (above) + a reference dataset dir.
2. **Write the plan** by copying `plan-template.md` from this skill to
   `speech-spoof-bench/docs/plans/<YYYY-MM-DD>-<slug>-arena-dataset.md`; fill the upfront half.
3. **🚦 PLAN GATE.** Present it; proceed on explicit OK. Probe/build/push nothing first.

### After approval (autonomous)
Work under **`$ARENA_DATASETS/arena/<Dataset>/`** (next to the other dataset snapshots; put
`$ARENA_DATASETS` on a big drive — the parquet lands there). Run the package with `$ARENA_PY`.

  a. **Scaffold.** From `$ARENA_DATASETS/arena/`: `speech-spoof-bench scaffold-dataset --name <N>
     --output-dir ./<N>`; copy `LICENSE.txt`/`.gitattributes`/`.gitignore` from a reference dir.
  b. **Probe decodability on EVERY clip** with soundfile (the decoder HF/validator/models use).
     Parallelise, but read in **sorted filename order** (spinning disk: ~7× vs random; worker
     count plateaus ~64). **0 failures → embed raw bytes (CLEAN, fast). Any failure → re-encode
     path** (librosa→clean 16 kHz FLAC, see `ASVspoof2021_LA`). A sample probe can lie — probe all.
  c. **Build.** Fork the reference `build_parquet.py`: 4 columns (`path`, `audio`@16k, `label`,
     `notes` JSON with a unique stable `utterance_id`); process **sorted by `utterance_id`**;
     resumable + atomic per shard; **delete stale `-of-NNNNN` shards** before writing; ~300–420
     MB/shard; assert expected counts; emit `data/labels.parquet` at the end.
  d. **Validate offline** until green: `speech-spoof-bench validate-dataset ./<N> --skip-submissions`.
     D6 needs an `arxiv` front-matter key — no arXiv? put the **DOI** there.
  e. **Push.** `create_repo(<org>/<N>, repo_type="dataset", exist_ok=True)` +
     `HfApi().upload_large_folder(...)` (resumable). **Bypass the network proxy for this >1 GB
     transfer** (see Control rules): unset `HTTP_PROXY`/`HTTPS_PROXY` for the push command
     (`env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python push.py`). Then a **fast online sanity check**:
     `load_dataset(..., streaming=True)` first rows decode + read `data/labels.parquet` counts.
     **Do NOT run the full online `validate-dataset`** — it downloads every shard (~80 GB / hours)
     and xet is content-addressed, so offline-green + this sanity check is sufficient. Capture the SHA.
  f. **Manifest PR.** Edit local `arena-manifest/manifest.yaml` (add to **`core_set` by default**;
     `extended` only if explicitly requested) at the pinned **lowercase-hex** SHA; append a
     `dataset_added` `CHANGELOG.yaml` event; **add the dataset's `datasets:` entry to
     `arena-manifest/provenance.yaml`** (corpora of its bona fide audio + cloned/converted
     speakers, with official splits where known, e.g. `["LibriTTS:test"]`; add new `corpora:`
     with `from:` links; cite the source in a comment; omit if it has no public source corpus —
     see `speech-spoof-bench/docs/architecture/provenance.md`) and check
     `provenance.parse(yaml.safe_load(open('provenance.yaml')))` returns no warnings; validate with
     `python -c "from speech_spoof_bench import manifest; manifest.load_manifest('manifest.yaml')"`;
     open the PR via `HfApi().create_commit(..., create_pr=True)`; then **revert the local clone**
     (the PR holds the change). No `schema_version`/`ranking_version` bump (data change).
  g. **Seed the random baseline.** Give the dataset its first leaderboard row + an end-to-end
     submission smoke test: submit the package's random baseline
     (`speech_spoof_bench.examples.random_baseline:RandomBaseline`, model repo
     `SpeechAntiSpoofingBenchmarks/random-baseline-asas`, EER≈50%) against the new dataset
     **via `submitting-arena-model`** — **REQUIRED SUB-SKILL** for the compute→MR→verify→merge→
     reproduction mechanics; do not duplicate them here. Every Core dataset already carries a
     `submissions/random-baseline.yaml`. The submission's `verify-pr` only routes once the dataset
     is ingested — but you are the maintainer and reproduce it yourself in step (h), so you do **not**
     wait on CI.
  h. **Land it (you are the maintainer — autonomous, no hand-off).** Take the two PRs all the way to
     a live leaderboard row. Keep the proxy ON (these are all small ops).
     1. **Merge the manifest PR.** Re-fetch `arena-manifest` `main` and diff it against the PR head —
        confirm the PR is **purely additive** (= old `main` + your new entry; no other `core_set` id
        dropped). If `main` moved since you opened it (a concurrent dataset add), the PR would silently
        drop that entry — re-open from fresh `main` first (arena-maintainer §6).
        Then `HfApi().merge_pull_request(<arena-manifest>, <num>, repo_type="dataset")`.
     2. **Reproduce the baseline = the verify-pr gate, run locally.** `speech-spoof-bench reproduce
        <submissions/random-baseline.yaml> --scoring` (new dataset registered locally; this checks
        `scores_sha256` + recomputes EER == claimed, Δ 0.0). This is the *exact same* check verify-pr
        runs, so you don't need CI (arena-maintainer §5).
     3. **Fill the reproduction block + merge the submission PR.** On the submission PR branch
        (`refs/pr/<N>`) set `reproduction:` (`match: inference` — we ran the baseline ourselves, ★, `reproduced_by`, `reproduced_at`,
        `reproduced_bench_version`) — an **empty block makes the Arena hide the row** — then merge
        the PR.
     4. **Re-ingest + commit the Space cache.** From `arena-live/` (its `.venv`): `state =
        ingest.load_state(force_refresh=True)`; assert the new dataset's row is present and
        `len(state.warnings)==0`; `cache_store._serialize(state)` → write `cache.json` →
        `HfApi().upload_file("cache.json", repo_id=<Space>, repo_type="space")`. Verify live:
        `space_info().runtime.stage==RUNNING`, `GET {host}/healthz`, `/badge/random-baseline/tier.json`.
        Host = `speechantispoofingbenchmarks-speechantispoofingarena.hf.space` (lowercased).
        Full mechanics: arena-maintainer §6.
  i. **Report** repo + SHA + manifest PR (merged) + baseline submission PR (merged) + the live
     leaderboard confirmation (tier/rank from the badge endpoint). Nothing should be left as a
     maintainer to-do — you did them.

## Control rules

- **One gate.** The written plan is the only routine stop; run the pipeline **including the
  maintainer landing (merge → reproduce → re-ingest → commit Space cache)** to the end after OK.
  Never stop to ask the user to merge/re-ingest — you are the maintainer and do it yourself.
- **Never touch the source dataset** — read-only; all output under `$ARENA_DATASETS/arena/<Dataset>/`.
- **Disable the network proxy for >1 GB transfers.** This env routes HTTP(S) through a network
  proxy (`HTTP_PROXY`/`HTTPS_PROXY`, distinct from RTK) that throttles/drops large transfers. For
  any HF transfer >1 GB (uploading dataset shards, downloading a checkpoint), run the command with
  the proxy vars unset — `env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy <cmd>` (or
  `unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy` in the shell first). Keep the proxy for
  small ops (manifest PR, `validate-dataset`, streaming sanity check).
- **Probe the whole set**, never just a sample, before choosing the clean path.
- **Local-clone hygiene.** Revert `arena-manifest` working edits once the PR is open.
- **Stop only for upfront blockers** — no redistribution rights (license forbids it), a
  missing/garbled protocol or id↔file mismatch, or a broken env / HF auth. Ask, then continue.
- **Guideline fixes: propose, then ask** before editing official docs (`docs/developing/*`,
  `docs/submitting/*`). This skill file itself is the user's to edit on request.

## Variant: labels-only entry over an external repo's audio (LRLspoof / RuASD)

When the dataset already lives in another HF repo (e.g. the lab's own `lab260/<Name>`) and the
owner wants it **unmodified** (WebDataset tars, source tarball), don't repackage the audio:

- **Whole-set scan instead of a build:** read every sample once (metadata + full soundfile decode)
  into `_build/meta.parquet` (key, tar/path, group, label, sr, duration, ok). It gives the counts,
  decode failures, duplicate keys and the reader index the scoring driver needs.
- **Add only small files** to the source repo: `data/labels.parquet` (utterance_id = the stable
  sample key, label 0 bona fide / 1 spoof, sorted), `eval.yaml`, and README front matter merged in
  place (`arena-ready` tag, an `arxiv` key, `configs` kept pointing at the original data so
  `load_dataset` still works) plus a short Arena section. Validate with
  `speech-spoof-bench validate-dataset <dir> --labels-only`.
- **One repo = one Arena entry** (identity = repo id). A second evaluation split (e.g. an augmented
  "hard" group) becomes a separate labels-only repo under `SpeechAntiSpoofingBenchmarks/` whose card
  says where its audio is.
- Writing to an out-of-org repo needs that org's token; ask the user to add the repo to the Arena
  webhook watch list (web UI) so verify-pr covers external submissions.
- Seed the random baseline by uploading its scores to `random-baseline-asas`, `reproduce --scoring`,
  and committing the stamped yaml to `submissions/random-baseline.yaml` on each dataset repo; those
  commits are the manifest pins.
- Scoring needs a single-reader multi-model driver and a submit script — `submitting-arena-model/tools/`
  `ruasd_multi.py` + `ruasd_submit.py` are the pattern (models discovered from `arena_entry.yaml`);
  a new set gets its own pair there, see `submitting-arena-model`. Keep a local copy of the audio
  under `$ARENA_DATASETS/<Name>_<format>/` or `$ARENA_DATASETS/external/<Name>/`.
- Manifest entries may carry `paper_url`; provenance lists the dataset's own corpus (`[Name]`) when
  the maintainer decides not to expand its bona fide sources.

## Common pitfalls (lived runs)

| Symptom | Cause / fix |
|---------|-------------|
| Sample probe clean, build ships undecodable audio | Decode-probe the **whole** set before raw-embed |
| Source read crawls | Spinning-disk random reads (~65 f/s) don't scale with workers; read **sorted by filename** (~440 f/s); ~64 workers plateaus |
| "Where did 80 GB go?" | The build writes under `$ARENA_DATASETS/arena/<Name>/` — put that root on a big drive |
| Publish step hangs for hours | Online `validate-dataset` downloads **every** shard; use streaming + `labels.parquet` sanity check instead |
| `upload_large_folder` crawls / stalls / drops on big shards | Transfer is going through the network proxy; unset `HTTP_PROXY`/`HTTPS_PROXY` for the >1 GB push (`env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy …`) |
| D6 fails: missing `arxiv` | Front-matter needs `arxiv`; no arXiv → put the **DOI** there |
| `_verify` count wrong after re-shard | Stale `-of-NNNNN` shards — delete mismatched-suffix shards first |
| Coverage shifts for every model | Datasets default to **Core** (re-computes coverage) — expected; call it out in the PR. Extended only if explicitly requested |
| New dataset shows an empty board | Seed it: submit the random baseline (`…random_baseline:RandomBaseline`) via `submitting-arena-model` — every Core dataset carries `submissions/random-baseline.yaml` |
| Manifest clone diverges / accidental push | Revert local `arena-manifest` edits after opening the PR |
| Re-shard breaks all submissions | `utterance_id` is the immutable join key — keep ids stable |
| HF repo created with a lowercased name | The dataset id is the **CamelCase Name** (e.g. `ASVspoof5`), used for dir + repo + manifest id; don't lowercase it — lowercase slugs are model-side only |
| Models trained on the new dataset's source corpus aren't flagged n/a* | Its `provenance.yaml` `datasets:` entry is missing — add it in the manifest PR (step f) |
| Merged manifest PR dropped another dataset | The PR uploaded the WHOLE file from a stale `main` snapshot; re-fetch `main` + diff for purely-additive before `merge_pull_request` |
| Merged baseline still not on the board | Empty `reproduction` block → Arena hides it; fill `match: inference` before merging, then re-ingest + commit `cache.json` to the Space |
| verify-pr never routes for the new dataset's submission | Expected — webhook only fires once the dataset is in the manifest + Space re-ingested; don't wait on it, reproduce locally and self-merge |

## Reference

`plan-template.md` (this dir) — instantiate at step 2; the upfront half is the gate, the
execution-log half is filled autonomously. Reference datasets: `SpeechAntiSpoofingBenchmarks/ASVspoof5`,
`SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA`.
