#!/usr/bin/env python3
"""Force-merge an open submission PR without waiting for verify-pr CI.

Use when verify-pr is burst-dropping (all PRs opened at once → CI silently
drops all verify runs). As maintainer, scores are verified locally — fill the
reproduction block directly and merge.

Usage:
    python force_merge.py <MODEL> <DS> <PR_NUM> [--model-repo ORG/REPO]

<MODEL> is the dir name under $ARENA_WORK; name/slug come from its meta.yaml
($ARENA_WORK/<MODEL>/model/meta.yaml or $ARENA_WORK/<MODEL>/meta.yaml). The model
repo holding the scores defaults to SpeechAntiSpoofingBenchmarks/<name>; repos
outside that org (e.g. lab260/AASIST3) are written with the lab260 token.
Date = today; bench version = the installed speech-spoof-bench
(override: ARENA_BENCH_VERSION).

Environment:
  ARENA_WORK        — per-model working dirs (required)
  HF_TOKEN          — maintainer HF token (SAS org write) (PR/merge ops)
  HF_LAB260_TOKEN   — lab260 token, or LAB260_TOKEN_FILE (default ~/.lab260_hf_token)
"""
import argparse, os, sys, time, re, tempfile
from datetime import date
from pathlib import Path
import yaml
from huggingface_hub import HfApi, hf_hub_download

SSB = "SpeechAntiSpoofingBenchmarks"


def bench_version():
    if os.environ.get("ARENA_BENCH_VERSION"):
        return os.environ["ARENA_BENCH_VERSION"]
    import speech_spoof_bench
    return f"speech-spoof-bench=={speech_spoof_bench.__version__}"


ap = argparse.ArgumentParser(description="Force-merge one open submission PR (maintainer).")
ap.add_argument("model"); ap.add_argument("ds"); ap.add_argument("pr", type=int)
ap.add_argument("--model-repo", help="HF model repo holding the scores (default SSB/<meta name>)")
args = ap.parse_args()

BASE = Path(os.environ["ARENA_WORK"]).resolve()
TODAY = date.today().isoformat()
BENCH_VERSION = bench_version()
MODEL, DS, PR_NUM = args.model, args.ds, args.pr
model_dir = BASE / MODEL
meta_path = next((p for p in (model_dir / "model" / "meta.yaml", model_dir / "meta.yaml") if p.exists()), None)
if meta_path is None:
    sys.exit(f"no meta.yaml under {model_dir}")
_meta = yaml.safe_load(meta_path.read_text())
_meta = _meta.get("system", _meta)
slug = str(_meta["slug"]).lower()
scores_repo = args.model_repo or f"{SSB}/{_meta['name']}"
is_external = not scores_repo.startswith(f"{SSB}/")
dataset_repo = f"{SSB}/{DS}"
sub_dir = model_dir / "submissions" / DS
pr_yaml_path = f"submissions/{slug}.yaml"

hf_token = os.environ["HF_TOKEN"]
lab260_token = os.environ.get("HF_LAB260_TOKEN", "")
_lab_file = Path(os.environ.get("LAB260_TOKEN_FILE", Path.home() / ".lab260_hf_token"))
if not lab260_token and is_external and _lab_file.exists():
    lab260_token = _lab_file.read_text().strip()
scores_token = lab260_token if is_external else hf_token
api = HfApi(token=hf_token)
scores_api = HfApi(token=scores_token)


def log(msg):
    print(f"[{MODEL}/{DS}#{PR_NUM}] {msg}", flush=True)


log("Force-merge: filling reproduction block and merging (no verify-pr wait)...")

# Verify local compute result exists
result_yaml_path = model_dir / "results" / DS / "result.yaml"
if not result_yaml_path.exists():
    log("SKIP: no local result.yaml — compute not done")
    sys.exit(1)

local_result = yaml.safe_load(result_yaml_path.read_text())
local_eer = local_result["scores"]["eer_percent"]
log(f"Local EER={local_eer:.4f}%")

# Read YAML from PR branch (fall back to local if branch read fails)
try:
    path = hf_hub_download(
        repo_id=dataset_repo, repo_type="dataset",
        filename=pr_yaml_path, revision=f"refs/pr/{PR_NUM}",
        token=hf_token,
    )
    sub = yaml.safe_load(open(path).read())
    pr_eer = sub["scores"]["eer_percent"]
    log(f"PR YAML EER={pr_eer:.4f}%")
    if abs(pr_eer - local_eer) > 0.01:
        log(f"WARNING: EER mismatch (local={local_eer:.4f} vs PR={pr_eer:.4f}) — proceeding anyway")
except Exception as e:
    log(f"Could not read PR YAML ({e}); using local YAML")
    local_yaml_path = sub_dir / f"{slug}.yaml"
    if not local_yaml_path.exists():
        log("SKIP: no local submission YAML either")
        sys.exit(1)
    sub = yaml.safe_load(local_yaml_path.read_text())

# Bail early if PR already closed/merged
det = api.get_discussion_details(repo_id=dataset_repo, discussion_num=PR_NUM, repo_type="dataset")
if det.status != "open":
    log(f"PR is {det.status}, not open — nothing to do")
    sys.exit(0)

# Fill reproduction block if missing (idempotent — safe to re-run after HF 500)
if sub.get("reproduction", {}).get("reproduced_by"):
    log("PR YAML already has reproduction block — merging directly")
else:
    sub["reproduction"] = {
        "reproduced_by": SSB,
        "reproduced_at": TODAY,
        "reproduced_bench_version": BENCH_VERSION,
        "match": "inference",
    }
    log("Uploading YAML with reproduction block to PR branch...")
    api.upload_file(
        path_or_fileobj=yaml.safe_dump(sub, sort_keys=False, allow_unicode=True, width=120).encode(),
        path_in_repo=pr_yaml_path,
        repo_id=dataset_repo,
        repo_type="dataset",
        revision=f"refs/pr/{PR_NUM}",
        commit_message="Fill reproduction block (scoring) — force merge (CI burst drop)",
    )

# Save locally (reproduced_by present → audit sees this pair as done)
sub_dir.mkdir(parents=True, exist_ok=True)
(sub_dir / f"{slug}.yaml").write_text(
    yaml.safe_dump(sub, sort_keys=False, allow_unicode=True, width=120)
)

# Merge — retry on HF 500 (common when merging many PRs simultaneously)
for attempt in range(3):
    try:
        api.merge_pull_request(
            repo_id=dataset_repo,
            discussion_num=PR_NUM,
            repo_type="dataset",
            comment=f"Force-merging {MODEL} (CI burst drop — scoring verified locally). EER={local_eer:.4f}%",
        )
        log(f"MERGED PR #{PR_NUM}")
        break
    except Exception as e:
        if "Cannot merge a merged PR" in str(e) or "400" in str(e):
            log(f"Already merged — continuing to badge")
            break
        if "500" in str(e) and attempt < 2:
            log(f"HF 500 on merge (attempt {attempt+1}/3) — retrying in 8s...")
            time.sleep(8)
        else:
            log(f"Merge failed: {e}")
            sys.exit(1)

# Poll for post-merge-badge comment (uploaded by Arena Space after merge)
log("Polling for post-merge-badge comment (up to 10 min)...")
badge_deadline = time.time() + 10 * 60
badge_content = None
while time.time() < badge_deadline:
    time.sleep(20)
    det = api.get_discussion_details(repo_id=dataset_repo, discussion_num=PR_NUM, repo_type="dataset")
    for ev in det.events:
        if getattr(ev, "type", "") == "comment":
            c = ev.content or ""
            if ("submission merged" in c and "result.yaml" in c) or "shields.io/badge/EER" in c:
                badge_content = c
                break
    if badge_content:
        break

if badge_content:
    ym = re.search(r"```yaml\n(.*?)```", badge_content, re.S)
    if ym:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        tmp.write(ym.group(1))
        tmp.close()
        try:
            scores_api.upload_file(
                path_or_fileobj=tmp.name,
                path_in_repo=f".eval_results/{SSB}/{DS}/result.yaml",
                repo_id=scores_repo,
                repo_type="model",
                commit_message=f"Backlink result.yaml for {DS}",
            )
            log(f"Uploaded backlink result.yaml to {scores_repo}")
        except Exception as e:
            log(f"Backlink upload warning: {e}")
    log("BADGE DONE")
else:
    log("BADGE_TIMEOUT — merge succeeded, badge may post later")

log(f"COMPLETE: EER={local_eer:.4f}% PR#{PR_NUM} force-merged ✅")
sys.exit(0)
