# Arena dataset plan: <DATASET_NAME>

> Instantiate by copying this file to
> `speech-spoof-bench/docs/plans/<YYYY-MM-DD>-<slug>-arena-dataset.md` and filling every
> `<...>`. Delete this quote block.
>
> The **"Plan (reviewed at the gate)"** section is what the user approves — fill it *before*
> probing/building/pushing. Everything under **"Execution log"** is filled autonomously.

---

# Plan (reviewed at the 🚦 PLAN GATE — before any probe/build/push)

- **Dataset Name:** <Name>  (source casing, e.g. `ASVspoof5` — used verbatim for `$ARENA_DATASETS/arena/<Name>/`, HF repo `SpeechAntiSpoofingBenchmarks/<Name>`, and the manifest id; no lowercase slug)
- **Raw source (read-only):** audio dir <path>; protocol/label file <path>
- **Date:** <YYYY-MM-DD>

## Protocol → schema mapping
- id column → `utterance_id` (= audio filename stem): <which column>
- label column → bonafide/spoof: <which column + value meaning>
- extra `notes` fields to keep: <list, or "none">
- **Expected counts:** total <n> / bonafide <n> / spoof <n>
- **Source corpora (provenance):** <bona fide audio + cloned speakers, e.g. `LibriTTS:test`, `VCTK`; or "original recordings — omit"> → `arena-manifest/provenance.yaml` `datasets:` entry in the manifest PR

## License & redistribution
- SPDX / HF tag: <e.g. odc-by>; redistribution permitted: <yes — basis>

## Manifest placement
- **Set:** Core (default)  | <Extended — only if explicitly requested>  (Core re-computes coverage for every existing submission)

## Build approach (confirm clean vs re-encode after the whole-set probe)
- Source SR / format: <e.g. 16 kHz mono FLAC>; clip duration range: <s>
- Path: <CLEAN raw-byte embed | re-encode (undecodable source)>  — finalize after the probe
- Shard sizing: ~<300–420> MB/shard → ~<n> shards; reference dataset to fork: <SpeechAntiSpoofingBenchmarks/...>

## 🚦 PLAN GATE — present the above; await explicit OK. Probe/build/push nothing before this.

---

# Execution log (filled autonomously after approval)

- [ ] Scaffolded at `$ARENA_DATASETS/arena/<N>/`; LICENSE/.gitattributes/.gitignore copied
- [ ] **Whole-set decodability probe:** <fails>/<total> → path = <CLEAN | re-encode>
- [ ] Read params: <workers>, sorted order; build time <m>; shards <n>; size <GB>; counts asserted
- [ ] `validate-dataset ./<N> --skip-submissions` → D1–D7 green
- [ ] Pushed `SpeechAntiSpoofingBenchmarks/<N>` @ `<sha>`; online sanity (stream + labels.parquet) OK
- [ ] Manifest PR (`<core_set|extended>` @ `<sha>` + CHANGELOG `dataset_added`): <PR URL>; local clone reverted
- [ ] Random-baseline seeded (via `submitting-arena-model`): submission PR <URL>; EER≈50%

## Land it (maintainer — autonomous, no hand-off)
- [ ] Manifest PR merged (re-fetched `main`, confirmed purely additive, no silent drop): <merge confirm>
- [ ] Baseline reproduced locally (`reproduce --scoring`, Δ EER 0.0, sha matched)
- [ ] Reproduction block filled (`match: inference`) + submission PR merged: <merge confirm>
- [ ] Re-ingested (`ingest.load_state(force_refresh=True)`, row present, 0 warnings) + `cache.json` committed to Space
- [ ] Live confirm: Space RUNNING, `/healthz` ok, `/badge/random-baseline/tier.json` shows the row

## Notes / guideline discrepancies
- <record any official-doc inaccuracies; propose fix + ask before editing official docs>
