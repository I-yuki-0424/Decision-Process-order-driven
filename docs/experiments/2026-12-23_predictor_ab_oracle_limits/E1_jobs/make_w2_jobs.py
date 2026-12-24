"""Writes t046-w2.json, the Kaggle job list of E1 arm W2 (run from the repo root; standard library only)."""
import json

D = "docs/experiments/2026-12-23_predictor_ab_oracle_limits/"
jobs = []
for s in (7400, 7401):
    rec = json.load(open(f"{D}results/E1/translog__s{s}.json"))
    jobs.append(dict(name=f"W2__s{s}", cmd=["python", "scripts/run_predictor_tok.py", "--seed", str(s), "--ckpt", f"/kaggle/working/W2__s{s}.ckpt", "--out", "-"],
                     out=f"W2__s{s}.json", sec=12600, env={"DPOD_POLICY_RECORD": json.dumps(rec, separators=(",", ":"))}))
json.dump(jobs, open(D + "E1_jobs/t046-w2.json", "w"), indent=1)
