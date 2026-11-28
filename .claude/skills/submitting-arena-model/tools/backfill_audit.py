#!/usr/bin/env python3
"""Backfill audit — smart scheduler for submitting existing models to new datasets.

Tracks state via three checks per (model, dataset) pair:
  1. Local YAML has reproduced_by: → done, skip
  2. result.yaml missing → compute not ready, skip
  3. Open PR exists for this model on dataset repo → resume (if no active process)
  4. Otherwise → submit fresh (respecting 2-open-PR cap per repo)

Runs in a loop until all pairs are merged or no progress for 5 rounds.

Usage:
    python backfill_audit.py

Before running, update MODELS, DATASETS, MODEL_SLUG, MODEL_DISPLAY to match
the current set of models and new datasets being backfilled.

This script calls submit_one.py and resume_pr.py — keep those in /tmp or
update the paths below.

Environment:
  HF_TOKEN         — maintainer HF token (SAS org write)
  HF_LAB260_TOKEN  — lab260 token (for AASIST3)
"""
import os, sys, subprocess, time
from pathlib import Path
from huggingface_hub import HfApi

os.environ.setdefault("HF_LAB260_TOKEN", "")  # set before running if needed

# ── Update these per backfill run ───────────────────────────────────────────
BASE = Path(os.environ.get("ARENA_BENCHMARKS", "benchmarks")).resolve()  # the benchmarks/ dir
SSB = "SpeechAntiSpoofingBenchmarks"

MODELS = [
    "WhisperMFCCMesoNet", "W2V2-AASIST", "XLSR-SLS", "AASIST3",
    "ResCapsGuard", "Res2TCNGuard", "RawTFNet", "Nes2Net", "AASIST", "AASIST-L",
]
DATASETS = ["J-SPAW_LA", "ArAD", "DeepVoice", "ODSS", "DECRO", "HABLA"]

MODEL_SLUG = {
    "WhisperMFCCMesoNet": "whisper-mfcc-mesonet",
    "W2V2-AASIST":        "w2v2-aasist",
    "XLSR-SLS":           "xlsr-sls",
    "AASIST3":            "aasist3",
    "ResCapsGuard":       "rescapsguard",
    "Res2TCNGuard":       "res2tcnguard",
    "RawTFNet":           "rawtfnet",
    "Nes2Net":            "nes2net",
    "AASIST":             "aasist",
    "AASIST-L":           "aasist-l",
}

# Display name as it appears in PR titles (used to find existing open PRs)
MODEL_DISPLAY = {k: k for k in MODELS}

SUBMIT_ONE = "/tmp/submit_one.py"   # update if moved
RESUME_PR  = "/tmp/resume_pr.py"    # update if moved
# ── End config ──────────────────────────────────────────────────────────────

api = HfApi()


def log(msg):
    print(f"[audit] {msg}", flush=True)


def is_locally_merged(model, ds):
    slug = MODEL_SLUG[model]
    p = BASE / model / "submissions" / ds / f"{slug}.yaml"
    return p.exists() and "reproduced_by:" in p.read_text()


def is_compute_ready(model, ds):
    return (BASE / model / "results" / ds / "result.yaml").exists()


def is_active_process(model, ds):
    result = subprocess.run(["pgrep", "-a", "python3"], capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if f"submit_one.py {model} {ds}" in line or f"resume_pr.py {model} {ds}" in line:
            return True
    return False


def get_open_prs(ds):
    try:
        discs = list(api.get_repo_discussions(repo_id=f"{SSB}/{ds}", repo_type="dataset"))
        return {d.num: d.title for d in discs if d.is_pull_request and d.status == "open"}
    except Exception as e:
        log(f"  Error fetching PRs for {ds}: {e}")
        return {}


def find_open_pr_for_model(open_prs, model):
    display = MODEL_DISPLAY[model]
    for num, title in open_prs.items():
        if display in title:
            return num
    return None


def run_submit(model, ds):
    log(f"  Fresh submit: {model}/{ds}")
    r = subprocess.run(["python3", SUBMIT_ONE, model, ds], timeout=1400)
    return r.returncode == 0


def run_resume(model, ds, pr_num):
    log(f"  Resume PR#{pr_num}: {model}/{ds}")
    r = subprocess.run(["python3", RESUME_PR, model, ds, str(pr_num)], timeout=1400)
    return r.returncode == 0


def main():
    log("=== Backfill audit started ===")
    no_progress = 0

    while True:
        done, todo, blocked = [], [], []
        for model in MODELS:
            for ds in DATASETS:
                if is_locally_merged(model, ds):
                    done.append((model, ds))
                elif not is_compute_ready(model, ds):
                    blocked.append((model, ds))
                else:
                    todo.append((model, ds))

        total = len(MODELS) * len(DATASETS)
        log(f"State: {len(done)}/{total} merged, {len(todo)} todo, {len(blocked)} no-compute")

        if len(done) == total or (not todo and not blocked):
            log(f"ALL {total} SUBMISSIONS MERGED. Done.")
            break

        # Fetch open PRs once per round per dataset
        ds_open_prs = {}
        for ds in DATASETS:
            ds_open_prs[ds] = get_open_prs(ds)
            time.sleep(0.3)

        submitted = 0
        for model, ds in todo:
            if is_locally_merged(model, ds):
                continue

            open_prs = ds_open_prs[ds]
            existing_pr = find_open_pr_for_model(open_prs, model)

            if existing_pr is not None:
                if is_active_process(model, ds):
                    log(f"  {model}/{ds}: PR#{existing_pr} open + active process — skip")
                    continue
                log(f"  {model}/{ds}: PR#{existing_pr} open, no active process — resuming")
                if run_resume(model, ds, existing_pr):
                    submitted += 1
                    ds_open_prs[ds] = get_open_prs(ds)
            else:
                if is_active_process(model, ds):
                    log(f"  {model}/{ds}: active process opening PR — skip")
                    continue
                if len(open_prs) >= 2:
                    log(f"  {model}/{ds}: {ds} at 2-PR cap — skip")
                    continue
                if run_submit(model, ds):
                    submitted += 1
                    ds_open_prs[ds] = get_open_prs(ds)

        log(f"Round done: submitted={submitted}")
        if submitted == 0:
            no_progress += 1
            if no_progress >= 5:
                any_active = any(is_active_process(m, d) for m, d in todo)
                if any_active:
                    no_progress = 0
                    log("Active processes still running — sleeping 90s...")
                    time.sleep(90)
                else:
                    log("No progress for 5 rounds and no active processes. Stopping.")
                    break
            else:
                log(f"No progress {no_progress}/5 — sleeping 60s")
                time.sleep(60)
        else:
            no_progress = 0
            time.sleep(5)


if __name__ == "__main__":
    main()
