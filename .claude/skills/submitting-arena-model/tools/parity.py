#!/usr/bin/env python3
"""Per-model full-dataset parity on a small Arena dataset (default J-SPAW_LA, 2,397 clips) on THIS machine.

Runs the standard runner (`speech-spoof-bench run`, local dataset registry) with the PyTorch class and, if the
model has one, the TensorRT class; compares both with the model's LIVE Arena scores on that dataset
(.eval_results/SpeechAntiSpoofingBenchmarks/<DS>/scores.txt in the model repo snapshot).
  env_ok : PyTorch here reproduces the live scores (Spearman >= 0.999 and |dEER| <= 0.25)
  trt_ok : TensorRT matches PyTorch (Spearman >= 0.999 and |dEER| <= 0.25)  -- the skill's TRT acceptance rule
Writes $ARENA_WORK/<Model>/parity.json.   python parity.py --gpu 1 AASIST-L [Model ...]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr


def read_scores(p):
    out = {}
    for ln in Path(p).read_text().splitlines():
        x = ln.split()
        if len(x) == 2:
            out[x[0]] = float(x[1])
    return out


def compare(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 10:
        return None
    return float(spearmanr([a[u] for u in k], [b[u] for u in k])[0])


def eer(scores, labels):
    from speech_spoof_bench.metrics import get_metric
    k = [u for u in labels if u in scores]
    return float(get_metric("eer_percent").fn({u: scores[u] for u in k}, {u: labels[u] for u in k}).value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--dataset", default="J-SPAW_LA")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    work = Path(os.environ["ARENA_WORK"])
    did = f"SpeechAntiSpoofingBenchmarks/{a.dataset}"
    import pyarrow.parquet as pq
    lab = pq.read_table(Path(os.environ["ARENA_DATASETS"]) / "arena" / a.dataset / "data" / "labels.parquet")
    labels = dict(zip(lab.column("utterance_id").to_pylist(), (int(x) for x in lab.column("label").to_pylist())))
    cli = str(Path(sys.executable).with_name("speech-spoof-bench"))
    for m in a.models:
        mdir = work / m / "model"
        ent = yaml.safe_load((mdir / "arena_entry.yaml").read_text())
        rep = {"dataset": did}
        runs = {"pt": f"{ent['module']}:{ent['class']}"}
        if ent.get("trt_module"):
            runs["trt"] = f"{ent['trt_module']}:{ent['trt_class']}"
        sc = {}
        for k, spec in runs.items():
            out = work / m / f"parity_{k}"
            got = list(out.glob("**/scores.txt")) if (out / a.dataset / "result.yaml").exists() else []
            if not got:
                env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
                           SSB_TRT_GPU=str(a.gpu), PYTHONPATH=str(mdir))
                (work / m / "logs").mkdir(parents=True, exist_ok=True)
                with open(work / m / "logs" / f"parity_{k}.log", "a") as lf:
                    rc = subprocess.run([cli, "run", "--model-module", spec, "--datasets", did, "--output-dir", str(out)],
                                        cwd=mdir, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
                got = list(out.glob("**/scores.txt"))
                if rc != 0 or not got:
                    rep[f"{k}_error"] = f"run rc={rc}"
                    continue
            sc[k] = read_scores(got[0])
            rep[f"eer_{k}"] = eer(sc[k], labels)
        live = mdir / ".eval_results" / did / "scores.txt"
        if live.exists():
            sc["live"] = read_scores(live)
            rep["eer_live"] = eer(sc["live"], labels)
        if "pt" in sc and "live" in sc:
            rep["spearman_pt_live"] = compare(sc["pt"], sc["live"])
            rep["env_ok"] = bool(rep["spearman_pt_live"] is not None and rep["spearman_pt_live"] >= 0.999
                                 and abs(rep["eer_pt"] - rep["eer_live"]) <= 0.25)
        else:
            rep["env_ok"] = None  # nothing live to compare with
        if "pt" in sc and "trt" in sc:
            rep["spearman_pt_trt"] = compare(sc["pt"], sc["trt"])
            rep["trt_ok"] = bool(rep["spearman_pt_trt"] is not None and rep["spearman_pt_trt"] >= 0.999
                                 and abs(rep["eer_pt"] - rep["eer_trt"]) <= 0.25)
        else:
            rep["trt_ok"] = False
        (work / m / "parity.json").write_text(json.dumps(rep, indent=1))
        print(m, json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
