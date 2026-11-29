#!/usr/bin/env python3
"""One dataset, end to end: open PR -> verify-pr verdict -> self-check -> merge -> badge.

Usage:  cd $ARENA_WORK/<Model> && $ARENA_PY <skill>/tools/cycle.py <DS>
        (needs results/<DS>/{scores.txt,result.yaml} and meta.yaml (name, slug) in cwd or cwd/model/)
Env:    ARENA_SUBMITTER_HF, ARENA_SUBMITTER_CONTACT (required: the submission's submitter block);
        optional GITHUB_TOKEN_FILE, LAB260_TOKEN_FILE, ARENA_PY (python for `reproduce`),
        ARENA_BENCH_VERSION (default: the installed speech-spoof-bench), ARENA_GH_REPO,
        CYCLE_VERIFY_WAIT / CYCLE_BADGE_WAIT (minutes).
Exit:   0 merged + badged | 2 no result | 3 verify-pr red/silent | 4 self-check fail | 5 merge fail

Order requested by the maintainer: verify-pr first, then our own self-check
(`reproduce --scoring` against local labels + EER sanity), then merge, then badge.
Resumable: reuses an open PR, skips steps already done.
"""
import hashlib, json, os, re, subprocess, sys, tempfile, time
from datetime import date
from pathlib import Path

import requests
import yaml
from huggingface_hub import HfApi

ROOT = Path.cwd()
MANIFEST_REPO = "SpeechAntiSpoofingBenchmarks/arena-manifest"
SSB = "SpeechAntiSpoofingBenchmarks"
META_PATH = next((p for p in (ROOT / "meta.yaml", ROOT / "model" / "meta.yaml") if p.exists()), None)
if META_PATH is None:
    sys.exit(f"no meta.yaml in {ROOT} or {ROOT / 'model'}")
_META = yaml.safe_load(META_PATH.read_text())
_META = _META.get("system", _META)  # meta.yaml nests name/slug under system:
NAME = _META["name"]
SLUG = _META["slug"]  # lowercase
MODEL_REPO = f"{SSB}/{NAME}"


def _bench_version():
    if os.environ.get("ARENA_BENCH_VERSION"):
        return os.environ["ARENA_BENCH_VERSION"]
    try:
        import speech_spoof_bench
        return f"speech-spoof-bench=={speech_spoof_bench.__version__}"
    except ImportError:
        from importlib.metadata import version
        return f"speech-spoof-bench=={version('speech-spoof-bench')}"


BENCH_VERSION = _bench_version()
TODAY = date.today().isoformat()
SUBMITTER = {"hf_username": os.environ["ARENA_SUBMITTER_HF"],      # HF account that submits (the maintainer)
             "contact": os.environ["ARENA_SUBMITTER_CONTACT"]}  # contact written into every submission
GH = f"https://api.github.com/repos/{os.environ.get('ARENA_GH_REPO', 'lab260ru/speech_spoof_bench')}/actions/workflows"
GH_TOKEN_FILE = Path(os.environ.get("GITHUB_TOKEN_FILE", Path.home() / ".github_lab260ru_token"))
LAB260_TOKEN = Path(os.environ.get("LAB260_TOKEN_FILE", Path.home() / ".lab260_hf_token"))
ARENA = "https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena"

DS = sys.argv[1]
api = HfApi()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} {DS}] {m}", flush=True)


def manifest_entry(ds):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(MANIFEST_REPO, "manifest.yaml", repo_type="dataset", force_download=True)
    for it in yaml.safe_load(Path(p).read_text())["core_set"]:
        if it["id"].split("/")[-1] == ds:
            return it["id"], it["revision"]
    raise SystemExit(f"{ds} not in manifest core_set")


DS_ID, DS_REV = manifest_entry(DS)
dapi = HfApi(token=LAB260_TOKEN.read_text().strip()) if DS_ID.startswith("lab260/") else api
PR_PATH = f"submissions/{SLUG}.yaml"


def comments(pr):
    det = dapi.get_discussion_details(repo_id=DS_ID, discussion_num=pr, repo_type="dataset")
    return det, [e for e in det.events if getattr(e, "type", "") == "comment"]


def verdict(pr):
    # Posted AS the submitter account (bot token == submitter): detect by content, not author.
    for e in reversed(comments(pr)[1]):
        c = e.content or ""
        if "verify-pr" in c.lower() and ("✅" in c or "❌" in c):
            return ("PASS" if "✅" in c else "FAIL"), c
    return None, None


def gh_dispatch(workflow, inputs):
    if not GH_TOKEN_FILE.exists():
        log(f"no GitHub token at {GH_TOKEN_FILE}; cannot dispatch {workflow}"); return
    headers = {"Authorization": f"Bearer {GH_TOKEN_FILE.read_text().strip()}",
               "Accept": "application/vnd.github+json"}
    r = requests.post(f"{GH}/{workflow}/dispatches", headers=headers, timeout=30,
                      json={"ref": "main", "inputs": inputs})
    log(f"dispatched {workflow} -> HTTP {r.status_code}")


def wait(fn, minutes, every=20):
    end = time.time() + minutes * 60
    while time.time() < end:
        try:
            v = fn()
        except Exception as e:  # transient network error (e.g. ConnectError) -> keep waiting
            log(f"wait: {type(e).__name__}: {e}"); v = None
        if v and v[0]:
            return v
        time.sleep(every)
    return None


def build_sub(res, scores_url, sha):
    meta = yaml.safe_load(META_PATH.read_text())
    sysm = meta["system"]
    sub = {
        "schema_version": 4,
        # paper is optional (no-paper models, e.g. Spectra-0, omit it); trained_on goes via provenance.yaml
        "system": {k: sysm[k] for k in ["name", "slug", "description", "code", "checkpoint",
                                         "params_millions", "paper"] if sysm.get(k) is not None},
        "dataset": {"id": DS_ID, "revision": DS_REV, "split": "test"},
        "scores": {k: v for k, v in res["scores"].items() if v is not None},
        "artifact": {"scores_url": scores_url, "scores_sha256": sha, "bench_version": BENCH_VERSION},
        "reproduction": {},
        "submitter": SUBMITTER,
        "submitted_at": TODAY,
        "notes": " ".join(meta["notes"].split()),
    }
    sub["system"]["description"] = " ".join(sub["system"]["description"].split())
    if res.get("calibration"):
        sub = {**{k: sub[k] for k in ["schema_version", "system", "dataset", "scores"]},
               "calibration": res["calibration"],
               **{k: sub[k] for k in ["artifact", "reproduction", "submitter", "submitted_at", "notes"]}}
    return sub


def dump(sub):
    return yaml.safe_dump(sub, sort_keys=False, allow_unicode=True, width=100)


def find_open_pr():
    for d in dapi.get_repo_discussions(repo_id=DS_ID, repo_type="dataset"):
        if d.is_pull_request and d.status == "open" and NAME in d.title:
            return d.num
    return None


def self_check(sub, res):
    """Our gate: EER/SRR sanity + independent reproduce --scoring on local labels."""
    sc = sub["scores"]
    metric = "eer_percent" if "eer_percent" in sc else "srr_complement"
    v = float(sc[metric])
    if metric == "eer_percent" and v >= 45:
        return False, f"EER {v:.2f}% ~ random/inverted"
    if sc["n_trials"] and sc["n_skipped"] / sc["n_trials"] > 0.01:
        return False, f"n_skipped {sc['n_skipped']}/{sc['n_trials']} > 1%"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(dump(sub)); tmp = f.name
    cli = ([os.environ["ARENA_PY"], "-m", "speech_spoof_bench.cli"] if os.environ.get("ARENA_PY")
           else ["speech-spoof-bench"])
    r = subprocess.run(cli + ["reproduce", tmp, "--scoring"],
                       capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
    return r.returncode == 0, f"{metric}={v:.4f}; reproduce rc={r.returncode}: " + " | ".join(tail)


def badge_lines(pr):
    for e in reversed(comments(pr)[1]):
        c = e.content or ""
        if "<!-- ssb:badge -->" in c:
            return [l for l in c.splitlines() if l.startswith("[![")]
    return None


def fallback_badges(sub):
    sc = sub["scores"]
    lab, val = ("EER%", sc["eer_percent"]) if "eer_percent" in sc else ("1-SRR%", sc["srr_complement"])  # already a percent (e.g. 78.77)
    esc = lambda s: requests.utils.quote(s.replace("_", "__").replace("-", "--"))
    name = DS_ID.split("/")[1]
    v = f"{val:.2f}".rstrip("0").rstrip(".")
    url = f"https://img.shields.io/badge/{esc(lab + ' on ' + name)}-{esc(v + '%')}-lightgrey"
    ep = "https://img.shields.io/endpoint?url=https://speechantispoofingbenchmarks-speechantispoofingarena.hf.space/badge/" + SLUG
    return [f"[![{lab} {v} on {name}]({url})]({ARENA}?system={SLUG})",
            f"[![arena tier]({ep}/tier.json)]({ARENA}?system={SLUG})",
            f"[![arena rank]({ep}/rank.json)]({ARENA}?system={SLUG})"]


def renders(url):
    try:
        t = requests.get(url, timeout=30).text
        m = re.search(r"<title>([^<]*)</title>", t)
        return bool(m) and "404" not in m.group(1) and "not found" not in m.group(1).lower()
    except Exception:
        return False


def main():
    res_dir = ROOT / "results" / DS
    if not (res_dir / "result.yaml").exists():
        log("no result.yaml"); sys.exit(2)
    res = yaml.safe_load((res_dir / "result.yaml").read_text())
    local_sub = ROOT / "submissions" / DS / f"{SLUG}.yaml"
    if local_sub.exists() and "reproduced_by" in local_sub.read_text() and (ROOT / "badges" / f"{DS}.md").exists():
        log("already merged + badged"); sys.exit(0)

    # 1. scores.txt -> model repo (commit-pinned), open PR (or reuse)
    pr = find_open_pr()
    if pr is None:
        sha = hashlib.sha256((res_dir / "scores.txt").read_bytes()).hexdigest()
        assert sha == res["artifact"]["scores_sha256"], "scores.txt sha != result.yaml"
        art = f".eval_results/{DS_ID}/scores.txt"
        ci = api.upload_file(path_or_fileobj=str(res_dir / "scores.txt"), path_in_repo=art,
                             repo_id=MODEL_REPO, commit_message=f"scores for {DS}")
        msha = ci.oid
        sub = build_sub(res, f"https://huggingface.co/{MODEL_REPO}/resolve/{msha}/{art}", sha)
        local_sub.parent.mkdir(parents=True, exist_ok=True)
        local_sub.write_text(dump(sub))
        metric = "EER" if "eer_percent" in sub["scores"] else "1-SRR"
        val = sub["scores"].get("eer_percent", sub["scores"].get("srr_complement"))
        cr = dapi.upload_file(path_or_fileobj=dump(sub).encode(), path_in_repo=PR_PATH,
                              repo_id=DS_ID, repo_type="dataset", create_pr=True,
                              commit_message=f"Add {NAME} submission for {DS} ({metric}={val:.4f})")
        pr = int(str(cr.pr_url).rstrip("/").split("/")[-1])
        log(f"opened PR #{pr}")
    else:
        sub = yaml.safe_load(local_sub.read_text())
        log(f"reusing open PR #{pr}")

    # 2. verify-pr verdict (re-dispatch once if silent)
    # CYCLE_VERIFY_WAIT / CYCLE_BADGE_WAIT (minutes): shorten when the HF webhook is not delivering
    vw, bw = float(os.environ.get("CYCLE_VERIFY_WAIT", 12)), float(os.environ.get("CYCLE_BADGE_WAIT", 10))
    v = wait(lambda: verdict(pr), vw)
    if not v:
        log(f"verify-pr silent after {vw:g} min -> re-dispatching")
        gh_dispatch("verify-hf-pr.yml", {"repo": DS_ID, "pr": str(pr), "branch": f"refs/pr/{pr}"})
        v = wait(lambda: verdict(pr), 20)
    if not v:
        log("SKIP: verify-pr silent after re-dispatch (PR left open)"); sys.exit(3)
    log(f"verify-pr: {v[0]}")
    if v[0] != "PASS":
        log("SKIP: verify-pr red:\n" + v[1][:1500]); sys.exit(3)

    # 3. self-check
    ok, why = self_check(sub, res)
    log(f"self-check {'PASS' if ok else 'FAIL'}: {why}")
    if not ok:
        sys.exit(4)

    # 4. stamp reproduction + merge
    sub["reproduction"] = {"reproduced_by": SSB, "reproduced_at": TODAY,
                           "reproduced_bench_version": BENCH_VERSION,
                           # we ran the model ourselves from its checkpoint -> ★ inference (2026-10-29)
                           "match": "inference"}
    dapi.upload_file(path_or_fileobj=dump(sub).encode(), path_in_repo=PR_PATH, repo_id=DS_ID,
                     repo_type="dataset", revision=f"refs/pr/{pr}",
                     commit_message="Fill reproduction block (inference, maintainer re-ran the model)")
    local_sub.write_text(dump(sub))
    for attempt in range(3):
        try:
            dapi.merge_pull_request(repo_id=DS_ID, discussion_num=pr, repo_type="dataset",
                                    comment="verify-pr ✅ + maintainer self-check (reproduce --scoring) passed. Merging.")
            break
        except Exception as e:
            if "already" in str(e).lower() or "merged" in str(e).lower():
                break
            if attempt == 2:
                log(f"merge failed: {e}"); sys.exit(5)
            time.sleep(10)
    log(f"MERGED #{pr}")

    # 5. badge: wait for post-merge-badge comment; re-dispatch once; else deterministic fallback
    lines = wait(lambda: (badge_lines(pr),), bw)
    if not lines:
        msha = next((c.commit_id for c in dapi.list_repo_commits(DS_ID, repo_type="dataset")
                     if re.search(rf"\(#{pr}\)\s*$", c.title or "")), None)
        if msha:
            gh_dispatch("post-merge-badge.yml", {"repo": DS_ID, "pr": str(pr), "sha": msha})
            lines = wait(lambda: (badge_lines(pr),), 10)
    lines = lines[0] if lines else None
    src = "comment"
    if not lines or not renders(re.search(r"\]\((https://img\.shields\.io/badge/[^)]+)\)", lines[0]).group(1)):
        lines, src = fallback_badges(sub), "fallback"
    bd = ROOT / "badges"; bd.mkdir(exist_ok=True)
    (bd / f"{DS}.md").write_text("\n".join(lines) + "\n")
    try:
        api.upload_file(path_or_fileobj=str(res_dir / "result.yaml"),
                        path_in_repo=f".eval_results/{DS_ID}/result.yaml",
                        repo_id=MODEL_REPO, commit_message=f"Backlink result.yaml for {DS}")
    except Exception as e:
        log(f"backlink warn: {e}")
    log(f"COMPLETE PR#{pr} badge({src}): {lines[0][:120]}")


if __name__ == "__main__":
    main()
