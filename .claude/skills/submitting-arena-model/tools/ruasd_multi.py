#!/usr/bin/env python3
"""Score RuASD (raw) + RuASD-Hard (augmented) for SEVERAL models from ONE decode of the RuASD Parquet shards.

Data   : $ARENA_DATASETS/RuASD_parquet/data/{raw,augmented}-*.parquet  (= the lab260/RuASD Parquet configs;
         columns sample_id + audio{bytes,path}); utterance_id = sample_id.
Labels : data/labels.parquet of lab260/RuASD and SpeechAntiSpoofingBenchmarks/RuASD-Hard at the revision the
         Arena manifest pins (downloaded once, small).
Models : $ARENA_WORK/<Model>/model/ = a self-contained model repo; module/class come from its arena_entry.yaml
         (`--trt` uses trt_module/trt_class; its sidecar must hold an engine for this GPU -> build_engines.py).
Output : $ARENA_WORK/<Model>/results/{RuASD,RuASD-Hard}/scores.txt (+ result.yaml with --finalize).

Every clip is decoded + resampled ONCE (float32 mono, scipy resample_poly with gcd factors = the package
runner's _to_float32_mono_16k) by a pool of decoder processes and fanned out to every model's queue; each
model has its own consumer thread pinned to its GPU and its own batch size. Resumable: complete score lines
are kept and skipped.

  python ruasd_multi.py --assign "AASIST-L:1,RawNetLite:1,Nes2Net-X-CtrSVDD:2" --trt --finalize
  python ruasd_multi.py --assign "AASIST-L:1" --trt --limit 2000 --out-suffix _smoke    # smoke test
GPU indices are nvidia-smi indices (CUDA_DEVICE_ORDER=PCI_BUS_ID is set here). Use only GPUs you were granted.
"""
import argparse
import glob
import hashlib
import importlib
import io
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from math import gcd
from pathlib import Path

DSETS = {"raw": ("RuASD", "lab260/RuASD"), "augmented": ("RuASD-Hard", "SpeechAntiSpoofingBenchmarks/RuASD-Hard")}
SR = 16000


def env_path(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        sys.exit(f"set ${name}")
    return Path(v)


# ----------------------------------------------------------------------------- decoding (worker processes)
_SKIP = _WANT = None


def _init(skip, want):
    global _SKIP, _WANT
    os.environ["OMP_NUM_THREADS"] = "1"
    _SKIP, _WANT = skip, want


def _decode_unit(args):
    """One (file, row_group, start, stop, group) slice -> list of (uid, group, float32 16k mono array | None)."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    path, rg, start, stop, grp = args
    out = []
    t = pq.ParquetFile(path).read_row_group(rg, columns=["sample_id", "audio"]).slice(start, stop - start)
    for uid, a in zip(t.column("sample_id").to_pylist(), t.column("audio").to_pylist()):
        if uid not in _WANT[grp] or uid in _SKIP:
            continue
        try:
            y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
            y = y.mean(axis=1).astype(np.float32) if y.shape[1] > 1 else y[:, 0]
            if sr != SR:
                g = gcd(int(sr), SR)
                y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
            out.append((uid, grp, np.ascontiguousarray(y, dtype=np.float32)))
        except Exception as e:  # noqa: BLE001
            out.append((uid, grp, None))
            print(f"decode fail {uid}: {e}", flush=True)
    return out


# ----------------------------------------------------------------------------- helpers
def read_done(p):
    """Keep only complete '<uid> <float>' lines (rewrites the file) and return the uid set."""
    done, good = set(), []
    if p.exists():
        for ln in p.read_text().split("\n")[:-1]:
            x = ln.split()
            if len(x) == 2:
                try:
                    float(x[1])
                    good.append(ln)
                    done.add(x[0])
                except ValueError:
                    pass
        p.write_text("".join(f"{ln}\n" for ln in good))
    return done


def manifest_revisions():
    import yaml
    from huggingface_hub import hf_hub_download
    m = yaml.safe_load(open(hf_hub_download("SpeechAntiSpoofingBenchmarks/arena-manifest", "manifest.yaml",
                                            repo_type="dataset")))
    pins = {e["id"]: e for e in m["core_set"]}
    return {did: (pins[did]["revision"], int(pins[did]["n_trials"])) for _, did in DSETS.values()}


def load_labels(did, rev):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    t = pq.read_table(hf_hub_download(did, "data/labels.parquet", repo_type="dataset", revision=rev))
    return dict(zip(t.column("utterance_id").to_pylist(), (int(x) for x in t.column("label").to_pylist())))


def entry_of(mdir, use_trt):
    import yaml
    e = yaml.safe_load((mdir / "arena_entry.yaml").read_text())
    if use_trt and e.get("trt_module"):
        return e, e["trt_module"], e["trt_class"]
    return e, e["module"], e["class"]


def purge_modules(d):
    dp = os.path.realpath(str(d))
    for n, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and os.path.realpath(f).startswith(dp + os.sep):
            del sys.modules[n]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assign", required=True, help="Model:gpu[+gpu2][:pt],...  (nvidia-smi indices)")
    ap.add_argument("--trt", action="store_true", help="use the TensorRT class from arena_entry.yaml when it has one")
    ap.add_argument("--decoders", type=int, default=24, help="decoder processes")
    ap.add_argument("--slice", type=int, default=64, help="rows per decode task")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N uids of each dataset")
    ap.add_argument("--out-suffix", default="", help="write results/<DS><suffix>/ (e.g. _smoke)")
    ap.add_argument("--finalize", action="store_true", help="write result.yaml (EER via the package metric)")
    a = ap.parse_args()

    work = env_path("ARENA_WORK")
    data = env_path("ARENA_DATASETS") / "RuASD_parquet" / "data"
    assign, force_pt = [], set()
    for x in a.assign.split(","):  # Model:gpu[+gpu2][:pt]  (:pt = PyTorch even with --trt)
        f = x.split(":")
        assign.append((f[0], [int(g) for g in f[1].split("+")]))
        if len(f) > 2 and f[2] == "pt":
            force_pt.add(f[0])
    gpus = sorted({g for _, gs in assign for g in gs})
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import torch
    torch.set_num_threads(1)

    revs = manifest_revisions()
    labels = {g: load_labels(did, revs[did][0]) for g, (_, did) in DSETS.items()}
    for g, (dn, did) in DSETS.items():
        assert len(labels[g]) == revs[did][1], f"{dn}: labels {len(labels[g])} != manifest n_trials {revs[did][1]}"
    want = {g: set(labels[g]) for g in DSETS}
    if a.limit:  # smoke test: the first N rows (shard order) of each dataset
        import pyarrow.parquet as pq
        for g in DSETS:
            ids = []
            for f in sorted(glob.glob(str(data / f"{g}-*.parquet"))):
                ids += pq.read_table(f, columns=["sample_id"]).column(0).to_pylist()
                if len(ids) >= a.limit:
                    break
            want[g] = set(ids[: a.limit]) & want[g]

    models = []
    for name, gs in assign:
        mdir = work / name / "model"
        ent, mod, cls = entry_of(mdir, a.trt and name not in force_pt)
        assert int(ent.get("sample_rate", SR)) == SR, f"{name}: sample_rate {ent.get('sample_rate')} != {SR}"
        dev = gpus.index(gs[0])
        if len(gs) > 1:  # two-GPU rows: wrappers place themselves on the listed visible devices
            os.environ["NII_QWEN_DEVICES"] = os.environ["HOLI_DEVICES"] = ",".join(f"cuda:{gpus.index(g)}" for g in gs)
        torch.cuda.set_device(dev)
        sys.path.insert(0, str(mdir))
        with torch.cuda.device(dev):
            m = getattr(importlib.import_module(mod), cls)()
            m.load()
        sys.path.remove(str(mdir))
        purge_modules(mdir)
        outs, done = {}, set()
        for g, (dn, _) in DSETS.items():
            p = work / name / "results" / f"{dn}{a.out_suffix}" / "scores.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            outs[g] = p
            done |= read_done(p)
        bs = int(getattr(m, "batch_size", 16))
        card = torch.cuda.get_device_name(dev)
        models.append(dict(name=name, dev=dev, gpu=gs, model=m, bs=bs, outs=outs, done=done, card=card,
                           q=queue.Queue(maxsize=512), n=0, nan=0, spec=f"{mod}:{cls}"))
        print(f"loaded {name} on gpu{gs} ({card}) {mod}:{cls} bs={bs} resume={len(done)}", flush=True)

    skip = set.intersection(*(x["done"] for x in models)) if models else set()
    import pyarrow.parquet as pq
    units, taken = [], {g: 0 for g in DSETS}
    for g in DSETS:
        for f in sorted(glob.glob(str(data / f"{g}-*.parquet"))):
            md = pq.ParquetFile(f).metadata
            for rg in range(md.num_row_groups):
                n = md.row_group(rg).num_rows
                units += [(f, rg, s, min(s + a.slice, n), g) for s in range(0, n, a.slice)]
                taken[g] += n
                if a.limit and taken[g] >= a.limit:
                    break
            if a.limit and taken[g] >= a.limit:
                break
    n_total = sum(len(w - skip) for w in want.values())
    print(f"units={len(units)} clips to decode~{n_total}", flush=True)

    def consumer(x):
        torch.cuda.set_device(x["dev"])
        buf = []
        fs = {g: p.open("a") for g, p in x["outs"].items()}

        def flush():
            with torch.cuda.device(x["dev"]):
                sc = x["model"].score_batch([b[2] for b in buf], [SR] * len(buf))
            assert len(sc) == len(buf), (len(sc), len(buf))
            for (u, g, _), s in zip(buf, sc):
                s = float(s)
                if not np.isfinite(s):
                    x["nan"] += 1
                    continue
                fs[g].write(f"{u} {s:.6f}\n")
                x["n"] += 1
            for f in fs.values():
                f.flush()
            buf.clear()

        while True:
            it = x["q"].get()
            if it is None:
                if buf:
                    flush()
                break
            buf.append(it)
            if len(buf) >= x["bs"]:
                flush()
        for f in fs.values():
            f.close()
        print(f"consumer {x['name']} finished +{x['n']} nan={x['nan']}", flush=True)

    def guarded(x):
        try:
            consumer(x)
        except BaseException:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"FATAL consumer {x['name']} died -> exit 3 (scores kept; rerun resumes)", flush=True)
            os._exit(3)

    th = [threading.Thread(target=guarded, args=(x,), daemon=True) for x in models]
    for t in th:
        t.start()

    t0, read, fail, last = time.time(), 0, 0, 0.0
    ctx = mp.get_context("spawn")
    sem = threading.BoundedSemaphore(2 * a.decoders)  # backpressure: at most 2x decoders slices in flight
    results = queue.Queue()

    with ctx.Pool(a.decoders, initializer=_init, initargs=(skip, want)) as pool:
        def submit_all():
            for u in units:
                sem.acquire()
                pool.apply_async(_decode_unit, (u,), callback=results.put,
                                 error_callback=lambda e: results.put(e))
        threading.Thread(target=submit_all, daemon=True).start()
        for _ in range(len(units)):
            res = results.get()
            sem.release()
            if isinstance(res, BaseException):
                raise res
            for u, g, y in res:
                if y is None:
                    fail += 1
                    continue
                for x in models:
                    if u not in x["done"]:
                        x["q"].put((u, g, y))
                read += 1
            if time.time() - last > 60:
                last = time.time()
                print(f"{time.strftime('%H:%M:%S')} decoded {read}/{n_total} {read / (last - t0):.1f}/s fail={fail} | "
                      + " ".join(f"{x['name']}={x['n']}/q{x['q'].qsize()}" for x in models), flush=True)
    for x in models:
        x["q"].put(None)
    for t in th:
        t.join()
    print(f"FINISHED decoded={read} fail={fail} elapsed={(time.time() - t0) / 3600:.2f}h", flush=True)

    if a.finalize:
        import yaml
        import speech_spoof_bench
        from speech_spoof_bench.metrics import get_metric
        for x in models:
            for g, (dn, did) in DSETS.items():
                labs = {u: labels[g][u] for u in labels[g] if u in want[g]}
                p = x["outs"][g]
                sc = {}
                for ln in p.read_text().splitlines():
                    q = ln.split()
                    if len(q) == 2:
                        sc[q[0]] = q[1]
                order = [u for u in labs if u in sc]
                p.write_text("".join(f"{u} {sc[u]}\n" for u in order))
                e = get_metric("eer_percent").fn({u: float(sc[u]) for u in order}, {u: labs[u] for u in order})
                res = {"model": {"name": x["name"], "spec": x["spec"], "gpu": x["card"]},
                       "dataset": {"id": did, "revision": revs[did][0], "split": "test"},
                       "scores": {"eer_percent": float(e.value), "n_trials": len(labs),
                                  "n_skipped": len(labs) - len(order)},
                       "artifact": {"scores_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                    "bench_version": f"speech-spoof-bench=={speech_spoof_bench.__version__}"}}
                (p.parent / "result.yaml").write_text(yaml.safe_dump(res, sort_keys=False))
                print(f"[{x['name']}] {dn} EER={e.value:.4f}% scored={len(order)}/{len(labs)}", flush=True)


if __name__ == "__main__":
    main()
