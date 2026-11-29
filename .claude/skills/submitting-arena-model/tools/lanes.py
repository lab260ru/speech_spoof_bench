#!/usr/bin/env python3
"""RuASD / RuASD-Hard compute lanes: one lane per granted GPU, each running its passes in order.

Plan file (JSON): {"<gpu index>": [["ModelA", "ModelB"], ["ModelC"], ...], ...}  -- a pass = models that share
one decode of the dataset on that GPU (group so they fit the card's memory).
Per pass:  build_engines.py (TRT engine for this card)  ->  parity.py (J-SPAW_LA: PyTorch vs live, TRT vs PyTorch)
           ->  ruasd_multi.py --trt --finalize (TRT where trt_ok, else PyTorch; env_ok=False -> model skipped)
           ->  ruasd_submit.py (unless --no-submit).
A pass whose models all have both result.yaml is not recomputed. A failed compute is retried once (resumable).
  python lanes.py PLAN.json 3            # run lane for GPU 3 (launch one per GPU with setsid nohup)
Logs: $ARENA_WORK/logs/lane<gpu>.log (+ per-pass logs).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
WORK = Path(os.environ["ARENA_WORK"])
LOGS = WORK / "logs"


def log(s):
    print(time.strftime("%m-%d %H:%M:%S"), s, flush=True)


def done(m):
    return all((WORK / m / "results" / d / "result.yaml").exists() for d in ("RuASD", "RuASD-Hard"))


def run(cmd, logname):
    with open(LOGS / logname, "a") as lf:
        return subprocess.run([PY, *cmd], stdout=lf, stderr=subprocess.STDOUT).returncode


def run_pass(models, gpu, submit, decoders):
    todo = [m for m in models if not done(m)]
    if todo:
        tag = f"{models[0]}"
        run([str(HERE / "build_engines.py"), "--gpu", gpu, *todo], f"pass_{tag}.log")
        run([str(HERE / "parity.py"), "--gpu", gpu, *todo], f"pass_{tag}.log")
        assign = []
        for m in todo:
            p = json.loads((WORK / m / "parity.json").read_text()) if (WORK / m / "parity.json").exists() else {}
            if p.get("env_ok") is False or "eer_pt" not in p:
                why = "PyTorch run failed on the parity set" if "eer_pt" not in p else "PyTorch here does not reproduce its live scores"
                log(f"SKIP {m}: {why} ({p})")
                (WORK / m / "SKIPPED").write_text(json.dumps(p))
                continue
            assign.append(f"{m}:{gpu}" + ("" if p.get("trt_ok") else ":pt"))
        if assign:
            for attempt in (1, 2):
                log(f"START {assign} attempt {attempt}")
                rc = run([str(HERE / "ruasd_multi.py"), "--assign", ",".join(assign), "--trt", "--finalize",
                          "--decoders", str(decoders)], f"pass_{tag}.log")
                if rc == 0 and all(done(x.split(":")[0]) for x in assign):
                    log(f"DONE {assign}")
                    break
                log(f"FAILED {assign} rc={rc}")
    ready = [m for m in models if done(m)]
    if submit and ready:
        rc = run([str(HERE / "ruasd_submit.py"), *ready], "submit.log")
        log(f"SUBMIT {ready} rc={rc}")


def main():
    plan, gpu = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]
    submit = "--no-submit" not in sys.argv
    decoders = int(os.environ.get("ARENA_DECODERS", "24"))
    LOGS.mkdir(parents=True, exist_ok=True)
    for p in plan[gpu]:
        run_pass(p, gpu, submit, decoders)
    log(f"LANE {gpu} ALL DONE")


if __name__ == "__main__":
    main()
