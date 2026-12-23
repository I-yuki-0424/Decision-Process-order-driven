import json, sys
def job(arm, seed, sec):
    cmd = ["python","scripts/run_epa_mini.py","--arm","ppo_gru","--arm-kwargs",'{"ln": true, "skip": true, "tp_coef": 1.0}',
           "--seeds",str(seed),"--steps","1000000","--num-envs","64","--num-steps","64","--epochs","4","--minibatches","8",
           "--lr","1e-3","--gamma","0.97","--lam","0.625","--clip","0.2","--ent","0.01","--vf","1.0","--max-grad-norm","0.5",
           "--value-norm","0.99","--adv-norm","batch","--warmup","0.05","--eval-envs","256","--tuning-budget","TASK-046 E2, no tuning"]
    if arm == "C0":
        cmd += ["--protocol","EP-A-tuning","--role","tune"]
    else:
        cmd += ["--dyna","oracle","--protocol","oracle-diag-ratio","--role","diag","--dyna-kwargs",
                json.dumps({"im_h": 1, "im_envs": {"r1":4096,"r2":8192,"r4":16384}[arm]})]
    return {"name": f"{arm}__s{seed}", "cmd": cmd + ["--out","-"], "out": f"{arm}__s{seed}.json", "sec": sec, "env": {}}


if __name__ == "__main__":   # python make_jobs.py OUT.json arm:seed:expected_seconds ...
    specs = [a.split(":") for a in sys.argv[2:]]
    with open(sys.argv[1], "w") as f:
        json.dump([job(a, int(s), int(sec)) for a, s, sec in specs], f, indent=1)
