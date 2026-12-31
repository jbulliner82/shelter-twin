"""Run the planned fine-tuning runs in results/finetune/runs.json one after another on the graphics card.

It never starts by itself: it needs --coordinator-says-card-is-free on the command line, and even then it
refuses while the card looks busy (another job's memory or load). It never stops anything.
Usage: python -I src/run_queue.py --coordinator-says-card-is-free [run name ...]
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def card_free():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        util, mem = [float(x) for x in out.split(",")]
    except Exception as e:
        print("could not read the graphics card state:", e)
        return False
    print(f"graphics card: {util:.0f}% busy, {mem:.0f} MB in use")
    return util < 10 and mem < 3000   # the Windows desktop alone uses about 1.2 GB


def main():
    plan = json.load(open(os.path.join(ROOT, "results", "finetune", "runs.json")))
    if "--coordinator-says-card-is-free" not in sys.argv:
        print("Not starting. The graphics card is off-limits until the coordinator says it is free.\n"
              "When told so, run: python -I src/run_queue.py --coordinator-says-card-is-free")
        return 1
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    for run in plan["runs"]:
        if wanted and run["name"] not in wanted:
            continue
        if "needs" in run and "BEST" in run["args"]:
            print(f"skipping {run['name']}: {run['needs']}")
            continue
        done_flag = "TARGET.json" if run.get("script") == "distill.py" else "KEEP.json"
        if os.path.exists(os.path.join(ROOT, "results", "finetune", run["name"], done_flag)):
            print(f"{run['name']} already finished")
            continue
        if not card_free():
            print("The graphics card is in use by something else. Not starting. Nothing was stopped.")
            return 1
        cmd = [sys.executable, "-I", os.path.join(ROOT, "src", run.get("script", "finetune.py")), "--run", run["name"], "--device", "cuda"] + run["args"]
        print("starting:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"{run['name']} ended with code {rc}; stopping the queue")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
