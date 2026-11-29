#!/usr/bin/env python3
"""Backfill audit — smart scheduler for submitting existing models to new datasets.

Tracks state via three checks per (model, dataset) pair:
  1. Local YAML has reproduced_by: → done, skip
  2. result.yaml missing → compute not ready, skip
  3. Open PR exists for this model on dataset repo → resume (if no active process)
  4. Otherwise → submit fresh (respecting 2-open-PR cap per repo)

Runs in a loop until all pairs are merged or no progress for 5 rounds.

Usage:
    python backfill_audit.py --models AASIST,AASIST-L --datasets J-SPAW_LA,ArAD \\
        [--submit-cmd "..." --resume-cmd "..."]

Models are dir names under $ARENA_WORK; name (as it appears in PR titles) and slug come
from each model's meta.yaml ($ARENA_WORK/<M>/model/meta.yaml or $ARENA_WORK/<M>/meta.yaml).

By default both fresh submits and resumes run tools/cycle.py <DS> (it reuses an open PR) with
cwd = $ARENA_WORK/<M>. Custom commands are templates with {model}, {ds}, {pr}, {work}
placeholders, e.g. --resume-cmd "python3 my_resume.py {model} {ds} {pr}".

Environment:
  ARENA_WORK       — per-model working dirs (required)
  ARENA_PY         — python for cycle.py (default: this interpreter)
  HF_TOKEN         — maintainer HF token (SAS org write); cycle.py also needs
                     ARENA_SUBMITTER_HF / ARENA_SUBMITTER_CONTACT
"""
import argparse, os, shlex, subprocess, sys, time
from pathlib import Path

import yaml
from huggingface_hub import HfApi

SSB = "SpeechAntiSpoofingBenchmarks"
CYCLE = Path(__file__).resolve().parent / "cycle.py"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--models", required=True, help="comma-separated model dirs under $ARENA_WORK")
ap.add_argument("--datasets", required=True, help="comma-separated dataset names (SpeechAntiSpoofingBenchmarks/<DS>)")
ap.add_argument("--submit-cmd", default=None, help="template; default: cycle.py {ds} in {work}")
ap.add_argument("--resume-cmd", default=None, help="template; default: cycle.py {ds} in {work}")
ap.add_argument("--timeout", type=int, default=3600, help="seconds per submit/resume call")
ARGS = ap.parse_args()

BASE = Path(os.environ["ARENA_WORK"]).resolve()
PY = os.environ.get("ARENA_PY", sys.executable)
MODELS = [m for m in ARGS.models.split(",") if m]
DATASETS = [d for d in ARGS.datasets.split(",") if d]


def _meta(model):
    for p in (BASE / model / "model" / "meta.yaml", BASE / model / "meta.yaml"):
        if p.exists():
            m = yaml.safe_load(p.read_text())
            return m.get("system", m)
    raise SystemExit(f"no meta.yaml for {model} under {BASE / model}")


MODEL_SLUG = {m: str(_meta(m)["slug"]).lower() for m in MODELS}
# Display name as it appears in PR titles (used to find existing open PRs)
MODEL_DISPLAY = {m: _meta(m)["name"] for m in MODELS}

api = HfApi()


def log(msg):
    print(f"[audit] {msg}", flush=True)


def is_locally_merged(model, ds):
    p = BASE / model / "submissions" / ds / f"{MODEL_SLUG[model]}.yaml"
    return p.exists() and "reproduced_by:" in p.read_text()


def is_compute_ready(model, ds):
    return (BASE / model / "results" / ds / "result.yaml").exists()


def _cmd(template, model, ds, pr=""):
    if template is None:
        return [PY, str(CYCLE), ds]
    return shlex.split(template.format(model=model, ds=ds, pr=pr, work=BASE / model))


def is_active_process(model, ds):
    """A running submit/resume for this pair: its cmdline matches and (for cycle.py) cwd is the model dir."""
    wants = [" ".join(_cmd(ARGS.submit_cmd, model, ds)), " ".join(_cmd(ARGS.resume_cmd, model, ds))]
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
            cwd = os.readlink(proc / "cwd")
        except OSError:
            continue
        for w in wants:
            tail = w.split(" ", 1)[-1]  # ignore the interpreter path
            if tail and tail in cmd and (CYCLE.name not in tail or Path(cwd) == BASE / model):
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
    r = subprocess.run(_cmd(ARGS.submit_cmd, model, ds), cwd=BASE / model, timeout=ARGS.timeout)
    return r.returncode == 0


def run_resume(model, ds, pr_num):
    log(f"  Resume PR#{pr_num}: {model}/{ds}")
    r = subprocess.run(_cmd(ARGS.resume_cmd, model, ds, pr_num), cwd=BASE / model, timeout=ARGS.timeout)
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
