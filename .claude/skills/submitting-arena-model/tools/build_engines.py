#!/usr/bin/env python3
"""Build the TensorRT engine of each model for THIS machine's GPU type (if its sidecar lacks one).

A model repo's TRT drop-in (`trt_module` in arena_entry.yaml) keeps engines per card name in its sidecar
`trt_<slug>.json`. `python <trt_module>.py export` does ONNX -> engine (FP16, FP32 fallback) -> parity vs
PyTorch on real clips (Spearman floor) -> batch sweep -> sidecar entry. Parity clips are read from
$ARENA_PARITY_DIR or $ARENA_DATASETS/arena/<PARITY_DATASET>/data.

  python build_engines.py --gpu 1 AASIST-L Nes2Net-X-CtrSVDD ...   (nvidia-smi index; one card at a time)
Exit 1 if any export failed (its log: $ARENA_WORK/<Model>/logs/trt_export.log); the model then runs PyTorch.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


def card_key(gpu):
    name = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=name", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()
    return name.replace("NVIDIA ", "").replace("GeForce ", "").strip().replace(" ", "_")


def has_engine(mdir, key):
    for side in glob.glob(str(mdir / "trt_*.json")):
        try:
            e = json.loads(Path(side).read_text()).get(key)
        except ValueError:
            continue
        if e and (mdir / e["engine"]).exists():
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    work = Path(os.environ["ARENA_WORK"])
    key = card_key(a.gpu)
    bad = []
    for m in a.models:
        mdir = work / m / "model"
        ent = yaml.safe_load((mdir / "arena_entry.yaml").read_text())
        if not ent.get("trt_module"):
            print(f"{m}: no TRT module -> PyTorch", flush=True); continue
        if has_engine(mdir, key) and not a.force:
            print(f"{m}: engine for {key} present", flush=True); continue
        (work / m / "logs").mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu), SSB_TRT_GPU=str(a.gpu))
        with open(work / m / "logs" / "trt_export.log", "a") as lf:
            rc = subprocess.run([sys.executable, f"{ent['trt_module']}.py", "export"], cwd=mdir, env=env,
                                stdout=lf, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and has_engine(mdir, key)
        print(f"{m}: export {'OK' if ok else f'FAILED rc={rc}'} ({key})", flush=True)
        if not ok:
            bad.append(m)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
