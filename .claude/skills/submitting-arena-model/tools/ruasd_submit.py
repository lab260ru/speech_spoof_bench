#!/usr/bin/env python3
"""Land RuASD (lab260/RuASD) + RuASD-Hard (SpeechAntiSpoofingBenchmarks/RuASD-Hard) results for finished models.

Maintainer path for these labels-only entries (no verify-pr bot on them): the same gate verify-pr runs
(`speech-spoof-bench reproduce --scoring`) is run here, then the yaml is committed to the dataset repo's main.

Per model (reads $ARENA_WORK/<Model>/results/<DS>/{scores.txt,result.yaml} written by ruasd_multi.py --finalize):
  1. template = the model's live DeepVoice submission (system / submitter / scores repo) from the Hub;
  2. upload both scores.txt to that model repo in ONE commit (.eval_results/<dataset id>/scores.txt), pinned by sha;
  3. write the two submission yamls (dataset revision = the result.yaml's = the manifest pin) and run
     `reproduce --scoring` on each; a failure renames the local yaml to .FAILED and skips that dataset;
  4. add the reproduction block and commit submissions/<slug>.yaml to each dataset repo.
Skips a dataset whose submissions/<slug>.yaml already exists on the Hub (no duplicates; safe to re-run).

Tokens: HF_TOKEN for SpeechAntiSpoofingBenchmarks/*; lab260/* writes use $LAB260_TOKEN_FILE if set (a
fine-grained org token), else HF_TOKEN.
  python ruasd_submit.py AASIST-L [Model ...]   [--match scoring|inference] [--dry-run]
"""
import argparse
import datetime
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

DS = {"RuASD": "lab260/RuASD", "RuASD-Hard": "SpeechAntiSpoofingBenchmarks/RuASD-Hard"}
PART = {"RuASD": "raw part of RuASD", "RuASD-Hard": "augmented / hard part of RuASD"}
ORDER = ["schema_version", "system", "dataset", "scores", "artifact", "reproduction", "submitter", "submitted_at",
         "notes"]


def apis():
    sas = HfApi(token=os.environ.get("HF_TOKEN"))
    tf = os.environ.get("LAB260_TOKEN_FILE")
    lab = HfApi(token=Path(tf).read_text().strip()) if tf else sas
    return lambda repo: lab if repo.startswith("lab260/") else sas


def exists(api, repo, path):
    try:
        return api.file_exists(repo, path, repo_type="dataset")
    except Exception:  # noqa: BLE001
        return False


def submit(model, work, api_for, match, dry, cli):
    import speech_spoof_bench
    bench = f"speech-spoof-bench=={speech_spoof_bench.__version__}"
    today = datetime.date.today().isoformat()
    res = {d: yaml.safe_load((work / model / "results" / d / "result.yaml").read_text()) for d in DS}
    slug_guess = None
    dv = None
    # the slug is the one the model already uses on the board; find it via the wrapper's meta.yaml
    meta = yaml.safe_load((work / model / "model" / "meta.yaml").read_text())
    slug_guess = (meta.get("system") or meta).get("slug")
    dv = yaml.safe_load(open(hf_hub_download("SpeechAntiSpoofingBenchmarks/DeepVoice", f"submissions/{slug_guess}.yaml",
                                             repo_type="dataset")))
    slug = dv["system"]["slug"]
    todo = [d for d in DS if not exists(api_for(DS[d]), DS[d], f"submissions/{slug}.yaml")]
    if not todo:
        print(model, "already submitted on both"); return 0
    repo = "/".join(dv["artifact"]["scores_url"].split("huggingface.co/")[1].split("/")[:2])
    for d in todo:
        p = work / model / "results" / d / "scores.txt"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == res[d]["artifact"]["scores_sha256"], (model, d, "sha")
        assert res[d]["scores"]["n_skipped"] == 0 or res[d]["scores"]["n_skipped"] / res[d]["scores"]["n_trials"] < 0.05
    if dry:
        print(model, slug, "would submit", {d: round(res[d]["scores"]["eer_percent"], 3) for d in todo}, "scores ->", repo)
        return 0
    ops = [CommitOperationAdd(f".eval_results/{DS[d]}/scores.txt", str(work / model / "results" / d / "scores.txt"))
           for d in todo]
    c = api_for(repo).create_commit(repo, ops, repo_type="model", commit_message=f"RuASD + RuASD-Hard scores for {slug}")
    bad = 0
    for d in todo:
        did, r = DS[d], res[d]
        spec, card = r["model"]["spec"], r["model"].get("gpu", "")
        backend = (f"TensorRT engine ({card.replace('NVIDIA ', '')}; parity-checked vs PyTorch)"
                   if spec.split(":")[0].startswith("trt_") else "PyTorch reference path")
        n_ok = r["scores"]["n_trials"] - r["scores"]["n_skipped"]
        sub = {"schema_version": dv.get("schema_version", 4), "system": dv["system"],
               "dataset": {"id": did, "revision": r["dataset"]["revision"], "split": "test"},
               "scores": {"eer_percent": float(r["scores"]["eer_percent"]), "n_trials": int(r["scores"]["n_trials"]),
                          "n_skipped": int(r["scores"]["n_skipped"])},
               "artifact": {"scores_url": f"https://huggingface.co/{repo}/resolve/{c.oid}/.eval_results/{did}/scores.txt",
                            "scores_sha256": r["artifact"]["scores_sha256"], "bench_version": bench},
               "submitter": dv["submitter"], "submitted_at": today,
               "notes": (f"{dv['system']['name']} on {d} ({PART[d]}). {backend}. Audio read from the lab260/RuASD "
                         f"Parquet shards, resampled per file to 16 kHz (scipy resample_poly, as the package runner), "
                         f"scored with the model's Arena wrapper `{spec}` (same preprocessing as its other Arena "
                         f"cells). {n_ok:,} of {r['scores']['n_trials']:,} scored. Verified with reproduce --scoring.")}
        out_dir = work / model / "submissions" / d
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{slug}.yaml"
        p.write_text(yaml.safe_dump(sub, sort_keys=False, allow_unicode=True))
        o = subprocess.run([cli, "reproduce", str(p), "--scoring"], capture_output=True, text=True)
        txt = o.stdout + o.stderr
        if o.returncode != 0 or "OK reproduced" not in txt:
            p.rename(p.with_suffix(".FAILED"))
            print(model, d, "REPRODUCE FAILED", txt[-800:], flush=True)
            bad += 1
            continue
        sub["reproduction"] = {"reproduced_by": "SpeechAntiSpoofingBenchmarks", "reproduced_at": today,
                               "reproduced_bench_version": bench, "match": match}
        p.write_text(yaml.safe_dump({k: sub[k] for k in ORDER}, sort_keys=False, allow_unicode=True))
        api_for(did).create_commit(did, [CommitOperationAdd(f"submissions/{slug}.yaml", str(p))], repo_type="dataset",
                                   commit_message=f"Add {slug} submission (EER {sub['scores']['eer_percent']:.2f}%, "
                                                  f"reproduced --scoring)")
        print(model, d, f"EER {sub['scores']['eer_percent']:.3f}", "committed", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--match", default="inference", choices=["scoring", "inference"],
                    help="reproduction.match: inference = the maintainer re-ran the model (star); scoring = third-party scores only re-scored")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    work = Path(os.environ["ARENA_WORK"])
    cli = str(Path(sys.executable).with_name("speech-spoof-bench"))
    api_for = apis()
    bad = 0
    for m in a.models:
        try:
            bad += submit(m, work, api_for, a.match, a.dry_run, cli)
        except Exception as e:  # noqa: BLE001
            print(m, "SUBMIT ERROR", type(e).__name__, e, flush=True)
            bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
