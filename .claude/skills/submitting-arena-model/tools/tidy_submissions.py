"""Maintainer clean-up of merged submissions on every Arena dataset repo.

One commit per dataset repo, doing three things:
  1. reproduction.match "scoring" -> "inference" (★: maintainers re-ran the model),
     except the slugs in --keep (third-party scores never recomputed, e.g. m1);
  2. delete stray duplicates submissions/<DS>/<slug>.yaml that have no reproduction
     block when the merged submissions/<slug>.yaml holds the same scores (same sha);
  3. system.params_millions -> one value per model (the largest declared, i.e. the
     counted one; the Arena already displays that and warns about the mismatch).
Also applies 1 and 3 to the local copies in $ARENA_WORK/<Model>/submissions/ (--work).

Dry run by default; pass --apply to commit. Then re-ingest the Arena (cache.json).
lab260/* repos are written with the token in LAB260_TOKEN_FILE (default ~/.lab260_hf_token).
"""
from __future__ import annotations

import argparse
import glob
import os

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

ORG = "SpeechAntiSpoofingBenchmarks"
LAB260_TOKEN = os.path.expanduser(os.environ.get("LAB260_TOKEN_FILE", "~/.lab260_hf_token"))


def dataset_repos() -> list[str]:
    path = hf_hub_download(f"{ORG}/arena-manifest", "manifest.yaml", repo_type="dataset")
    m = yaml.safe_load(open(path))
    return sorted({e["id"] for e in m.get("core_set", []) + m.get("extended", [])})


def slug_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0].lower()


def fix(sub: dict, keep: set[str], params: dict[str, float]) -> list[str]:
    """Edit a submission in place; return what changed."""
    changed = []
    slug = str((sub.get("system") or {}).get("slug", "")).lower()
    rep = sub.get("reproduction") or {}
    if rep.get("match") == "scoring" and slug not in keep:
        rep["match"] = "inference"
        changed.append("inference")
    system = sub.get("system") or {}
    want = params.get(slug)
    if want is not None and system.get("params_millions") not in (None, want):
        system["params_millions"] = want
        changed.append("params")
    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--keep", default="m1", help="comma-separated slugs left as ✔ scoring")
    ap.add_argument("--work", default=os.environ.get("ARENA_WORK"),
                    help="per-model working dirs holding local submission copies (default $ARENA_WORK; "
                         "unset -> skip local copies)")
    args = ap.parse_args()
    keep = {s.strip().lower() for s in args.keep.split(",") if s.strip()}

    api = HfApi()
    lab = HfApi(token=open(LAB260_TOKEN).read().strip()) if os.path.exists(LAB260_TOKEN) else api

    # Pass 1: read everything (merged submissions only: top-level submissions/<slug>.yaml).
    loaded: dict[str, dict[str, dict]] = {}
    strays: dict[str, list[str]] = {}
    for repo in dataset_repos():
        client = lab if repo.startswith("lab260/") else api
        files = [f for f in client.list_repo_files(repo, repo_type="dataset")
                 if f.startswith("submissions/") and f.endswith(".yaml")]
        subs = {f: yaml.safe_load(open(client.hf_hub_download(repo, f, repo_type="dataset")))
                for f in files}
        loaded[repo] = subs
        top = {slug_of(f): s for f, s in subs.items() if f.count("/") == 1}
        strays[repo] = [
            f for f, s in subs.items()
            if f.count("/") == 2 and not s.get("reproduction")
            and slug_of(f) in top and top[slug_of(f)].get("reproduction")
            and top[slug_of(f)].get("scores_sha256") == s.get("scores_sha256")
        ]

    params: dict[str, float] = {}
    for subs in loaded.values():
        for f, s in subs.items():
            if f in sum(strays.values(), []):
                continue
            system = s.get("system") or {}
            slug, p = str(system.get("slug", "")).lower(), system.get("params_millions")
            if slug and p is not None:
                params[slug] = max(params.get(slug, p), p)

    # Pass 2: build one commit per repo.
    totals = {"inference": 0, "params": 0, "stray": 0}
    for repo, subs in loaded.items():
        ops, notes = [], []
        for f in strays[repo]:
            ops.append(CommitOperationDelete(path_in_repo=f))
            notes.append(f"delete {f}")
            totals["stray"] += 1
        for f, s in subs.items():
            if f in strays[repo]:
                continue
            changed = fix(s, keep, params)
            if changed:
                for c in changed:
                    totals[c] += 1
                ops.append(CommitOperationAdd(
                    path_in_repo=f,
                    path_or_fileobj=yaml.safe_dump(s, sort_keys=False, allow_unicode=True).encode()))
        n_edit = sum(isinstance(o, CommitOperationAdd) for o in ops)
        print(f"{repo}: {n_edit} edited, {len(strays[repo])} stray deleted {notes}")
        if args.apply and ops:
            client = lab if repo.startswith("lab260/") else api
            client.create_commit(repo, ops, repo_type="dataset",
                                 commit_message="Tidy submissions: ★ inference (maintainers re-ran "
                                                "these models), one params value per model, drop "
                                                "unverified duplicate files")
    mode = "applied" if args.apply else "dry run"
    print(f"HF ({mode}): {totals['inference']} -> inference, {totals['params']} params fixed, "
          f"{totals['stray']} stray files deleted")

    n_local = 0
    if not args.work:
        print("local copies: skipped (no --work / ARENA_WORK)")
        return
    for p in glob.glob(os.path.join(args.work, "*", "submissions", "*", "*.yaml")):
        s = yaml.safe_load(open(p))
        if isinstance(s, dict) and fix(s, keep, params):
            n_local += 1
            if args.apply:
                open(p, "w").write(yaml.safe_dump(s, sort_keys=False, allow_unicode=True))
    print(f"local copies ({mode}): {n_local} to update")


if __name__ == "__main__":
    main()
