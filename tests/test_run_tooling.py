"""TASK-048 a2: saved parameters, evaluation-only script and the Kaggle builder (gpu / cpu kernels, job files, fetch).

The test container has no git: the builder's git calls are answered from the working tree. No kernel is pushed, no credential is read.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path[:0] = [".", "scripts"]
import jax  # noqa: E402
import numpy as np  # noqa: E402

import eval_saved_params  # noqa: E402
import kaggle_predab as kp  # noqa: E402
import result_schema  # noqa: E402
import run_epa_mini  # noqa: E402
import run_predictor_trees  # noqa: E402
from src.pipeline.saved_params import params_path  # noqa: E402

COMMIT = "c" * 40
SMALL = ["--steps", "256", "--num-envs", "8", "--num-steps", "16", "--epochs", "1", "--minibatches", "2", "--role", "diag", "--protocol", "diag-test"]


def run_mini(*argv):
    with mock.patch.object(sys, "argv", ["run_epa_mini.py", *SMALL, *argv]), mock.patch.dict(os.environ, GIT_COMMIT=COMMIT, GIT_DIRTY="0"):
        run_epa_mini.main()


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f) if path.endswith(".pkl") else json.load(f)


class TestPhaseAndRewardGuards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = os.path.join(tmp.name, "x.json")

    def run_guarded(self, *argv):
        """main() up to the first statement after the refusals: nothing is built or trained."""
        with mock.patch.object(run_epa_mini, "run_provenance", side_effect=AssertionError("passed the refusals")):
            run_mini("--arm", "ppo_mlp", "--seeds", "1", "--out", self.out, *argv)

    def test_gate_and_phase_must_match(self):
        final = ["--role", "final", "--protocol", "EP-A"]
        for extra in (["--gate-id", "G5.1"], ["--gate-id", "G1.2", "--phase", "5"]):
            with self.assertRaisesRegex(SystemExit, "--gate-id .*--phase"):
                self.run_guarded(*final, *extra)
        for bad in ("5.1", "G5", "G.1", "G5.1.2", ""):
            with self.assertRaisesRegex(SystemExit, "--gate-id must have the form"):
                self.run_guarded(*final, "--gate-id", bad)
        for extra in (["--gate-id", "G5.1", "--phase", "5"], ["--gate-id", "G1.2"], ["--gate-id", "G1.S"]):
            with self.assertRaisesRegex(AssertionError, "passed the refusals"):
                self.run_guarded(*final, *extra)

    def test_rs0_is_refused_only_for_final_ep_a(self):
        for value in ("0", "0.5"):
            with self.assertRaisesRegex(SystemExit, "--rew-small"):
                self.run_guarded("--role", "final", "--protocol", "EP-A", "--rew-small", value)
        for extra in (["--role", "final", "--protocol", "EP-A", "--rew-small", "1"],
                      ["--role", "final", "--protocol", "EP-A-rs0-diag", "--rew-small", "0"],
                      ["--role", "diag", "--protocol", "EP-A", "--seeds", "7001", "--rew-small", "0"]):
            with self.assertRaisesRegex(AssertionError, "passed the refusals"):
                self.run_guarded(*extra)

    def test_phase_reaches_the_written_record(self):
        run_mini("--arm", "ppo_mlp", "--seeds", "7001", "--eval-envs", "8", "--phase", "5", "--out", self.out)
        self.assertEqual(load(self.out)["phase"], 5)


class TestSavedParams(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def test_saved_policy_is_evaluated_with_identical_metrics(self):
        out = os.path.join(self.d, "mlp__s7001.json")
        run_mini("--arm", "ppo_mlp", "--seeds", "7001", "--eval-seed-offset", "382", "--out", out, "--save-params", self.d + "/params")
        self.assertEqual(os.listdir(self.d + "/params"), ["mlp__s7001__params.pkl"])
        path = self.d + "/params/mlp__s7001__params.pkl"
        re_out = os.path.join(self.d, "re.json")
        with mock.patch.object(eval_saved_params.Trainer, "update", create=True, side_effect=AssertionError("trained")):
            eval_saved_params.main([path, "--results", self.d, "--out", re_out])
        (f,) = load(re_out)["files"]
        row = load(out)["per_seed"][0]
        self.assertTrue(f["identical"])
        self.assertEqual(f["max_abs_difference"], 0.0)
        self.assertEqual(f["test_seed"], 7383)
        self.assertEqual(len(f["evaluated"]["achievement_rates_pct"]), 22)
        for k in ("reward_pct", "score_pct", "eval_mean_length", "achievement_rates_pct"):
            self.assertEqual(f["evaluated"][k], row[k])

        # the comparison can fail: other parameters give other numbers
        saved = load(path)
        saved["params"] = jax.tree_util.tree_map(lambda x: x * 0 + 1, saved["params"])
        saved["params"] = jax.tree_util.tree_map(lambda x: x * np.arange(x.shape[-1], dtype=x.dtype) if x.ndim else x, saved["params"])
        with open(path, "wb") as fh:
            pickle.dump(saved, fh)
        # ... and a bundle as returned by a kernel is accepted; its own results are used
        bundle = os.path.join(self.d, "k", "bundle.tar.gz")
        os.makedirs(os.path.dirname(bundle))
        with tarfile.open(bundle, "w:gz") as tf:
            tf.add(out, "mlp__s7001.json")
            tf.add(path, "params/mlp__s7001__params.pkl")
        eval_saved_params.main([self.d + "/k/**/bundle.tar.gz", "--results", self.d + "/k", "--out", re_out])
        self.assertFalse(load(re_out)["files"][0]["identical"])

        # a result of another commit is not accepted
        saved["provenance"]["git_commit"] = "d" * 40
        with open(path, "wb") as fh:
            pickle.dump(saved, fh)
        with self.assertRaisesRegex(SystemExit, "0 result files"):
            eval_saved_params.main([path, "--results", self.d, "--out", re_out])

    def test_dyna_saves_the_world_model_and_changes_nothing(self):
        args = ["--arm", "ppo_gru", "--seeds", "7001,7002", "--eval-envs", "8", "--dyna", "learned", "--dyna-kwargs",
                json.dumps(dict(im_envs=8, im_h=2, im_epochs=1, im_minibatches=2, im_start=0.0, buf_k=2, wm_steps=1, wm_batch=16, wm_c=4,
                                wm_hidden=8))]
        run_mini(*args, "--out", self.d + "/a.json")
        run_mini(*args, "--out", self.d + "/b.json", "--save-params", self.d + "/p")
        self.assertEqual(sorted(os.listdir(self.d + "/p")), ["b__s7001__params.pkl", "b__s7002__params.pkl"])
        a, b = load(self.d + "/a.json"), load(self.d + "/b.json")
        for ra, rb in zip(a["per_seed"], b["per_seed"]):
            for k in set(ra) - {"train_seconds", "wall_seconds"}:
                self.assertEqual(json.dumps(ra[k]), json.dumps(rb[k]), k)
        s1, s2 = (load(f"{self.d}/p/b__s{s}__params.pkl") for s in (7001, 7002))
        leaves = jax.tree_util.tree_leaves
        self.assertEqual(sum(x.size for x in leaves(s1["world_model"])), b["config"]["model_params"])
        # the model is the trained one, not its initial value, and belongs to its own seed
        tr = run_epa_mini.DynaTrainer(run_epa_mini.ARM_BUILDERS["ppo_gru"](), run_epa_mini.PPOConfig(**s1["config"]), model="learned",
                                      **s1["dyna_kwargs"])
        st = tr.init(jax.random.PRNGKey(7001))
        self.assertTrue(any((x != np.asarray(y)).any() for x, y in zip(leaves(s1["world_model"]), leaves(st["wm"]))))
        for _ in range(tr.n_updates):
            st, _ = tr.update(st)
        for x, y in zip(leaves(s1["world_model"]), leaves(st["wm"])):
            np.testing.assert_array_equal(x, np.asarray(y))
        self.assertTrue(any((x != y).any() for x, y in zip(leaves(s1["world_model"]), leaves(s2["world_model"]))))

    def test_names_and_old_names(self):
        self.assertEqual(params_path("p", "x/W0__s7400.json"), "p/W0__s7400__params.pkl")
        self.assertEqual(eval_saved_params.result_name("p/tf_gru__diag__s1002.pkl", dict(seed=1002)), "tf_gru__diag.json")
        self.assertEqual(eval_saved_params.result_name("p/C0__s1__params.pkl", dict(seed=1)), "C0__s1.json")

    def test_every_runner_has_the_flag(self):
        for name in ("epa_mini", "translog", "predictor_v3", "predictor_tok", "predictor_trees", "reward_head_diag"):
            with open(f"scripts/run_{name}.py") as f:
                self.assertIn('ap.add_argument("--save-params"', f.read(), name)

    def test_trees_find_a_kaggle_log(self):
        import run_predictor_tok
        src = os.path.join(self.d, "s7400")
        os.makedirs(src)
        with open(src + "/manifest.json", "w") as f:
            f.write("{}")
        with tarfile.open(self.d + "/translog_s7400.tar", "w") as tf:
            tf.add(src, "s7400")
        rec = dict(per_seed=[dict(seed=7400)], translog=dict(manifest_sha256=hashlib.sha256(b"{}").hexdigest()))
        real = run_predictor_tok.glob.glob
        a = mock.Mock(seed=7400, log_dir="", policy_record="", time_fit=0)
        with mock.patch.object(run_predictor_tok.glob, "glob", lambda p, **k: real(p.replace("/kaggle/input", self.d), **k)), \
                mock.patch.dict(os.environ, DPOD_POLICY_RECORD=json.dumps(rec)):
            log_dir, policy = run_predictor_trees.inputs(a)
        self.assertEqual(policy, rec)
        self.assertTrue(os.path.isfile(log_dir + "/manifest.json"))

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "xgboost not installed")
    def test_packed_trees_predict_the_same(self):
        import xgboost as xgb
        import zlib
        x = np.arange(40, dtype=np.float32).reshape(20, 2)
        b = xgb.train(dict(max_depth=2), xgb.DMatrix(x, label=x[:, 0] % 7), 3)
        models = {k: dict(classes=None, booster=b) for k in run_predictor_trees.pt.TARGETS}
        back = xgb.Booster()
        back.load_model(bytearray(zlib.decompress(run_predictor_trees.pack_models(models)["reward"]["booster"])))
        np.testing.assert_array_equal(back.inplace_predict(x), b.inplace_predict(x))


def job(**kw):
    j = dict(name="j1", cmd=["python", "scripts/run_epa_mini.py", "--arm", "ppo_mlp", "--out", "-"], out="r/j1.json", sec=1)
    j.update(kw)
    return {k: v for k, v in j.items() if v is not None}


TREES = dict(name="X", cmd=["python", "scripts/run_predictor_trees.py", "--seed", "7400", "--rounds", "2", "--out-dir", "trees", "--save-params", "params"],
             out=None, outs=["trees/X0__s7400.json", "trees/X1__s7400.json"])


def fake_git(*args):
    if args[0] == "status":
        return b""
    if args[0] == "ls-tree":
        return "\n".join(os.path.join(r, f) for top in ("src", "scripts") for r, _, fs in os.walk(top) for f in fs).encode()
    if args[0] == "cat-file":
        with open(args[2].removeprefix("HEAD:"), "rb") as f:
            return f.read()
    raise AssertionError(args)


class TestKaggleBuilder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name
        real = kp.from_source
        prov = lambda: dict(GIT_COMMIT=COMMIT, GIT_DIRTY="0", EVALUATOR_COMMIT=COMMIT)
        for name, new in (("KROOT", self.d + "/k"), ("git", fake_git), ("is_pushed", lambda: True),
                          ("from_source", lambda path, n: prov if n == "host_provenance" else real(path, n))):
            p = mock.patch.object(kp, name, new)
            p.start()
            self.addCleanup(p.stop)

    def jobs(self, *jobs):
        path = self.d + "/jobs.json"
        with open(path, "w") as f:
            json.dump(jobs, f)
        return path

    def build(self, lane, *jobs):
        kp.build("t-" + lane, self.jobs(*jobs), lane=lane)
        k = f"{self.d}/k/t-{lane}/"
        cells = ["".join(c["source"]) for c in load(k + "run.ipynb")["cells"]]
        for c in cells:
            compile(c, "cell", "exec")
        return load(k + "kernel-metadata.json"), cells, load(k + "jobs.json")

    def embedded(self, cells, name):
        """A file embedded by the notebook, decoded from the cell that writes it."""
        files = {}
        fake = mock.Mock(side_effect=lambda path, mode: mock.Mock(write=lambda data: files.__setitem__(path, data)))
        with mock.patch("os.makedirs"):
            exec(cells[3], {"open": fake})
        return files["/tmp/code/" + name].decode()

    def test_gpu_build(self):
        meta, cells, jobs = self.build("gpu", job(cmd=job()["cmd"] + ["--save-params", "params"]))
        self.assertEqual((meta["enable_gpu"], meta["machine_shape"]), ("true", "NvidiaTeslaT4"))
        self.assertIn("jax[cuda12]==0.12.1", cells[0])
        self.assertNotIn("xgboost", cells[0])
        self.assertIn(f"COMMIT = '{COMMIT}'", cells[0])
        self.assertTrue(cells[2].endswith("'gpu')"))
        self.assertIn("need 2 x T4", cells[2])
        self.assertEqual(jobs[0]["cmd"][-1], "/tmp/results/params")
        self.assertIn("scripts/run_epa_mini.py", cells[3])
        self.assertIn("src/pipeline/saved_params.py", cells[3])

    def test_cpu_build_and_its_runner(self):
        script = "import json, os, sys\nd = sys.argv[sys.argv.index('--out-dir') + 1]\n" \
                 "json.dump([os.environ['JAX_PLATFORMS'], os.environ['CUDA_VISIBLE_DEVICES']], open(d + '/X0__s7400.json', 'w'))\n"
        meta, cells, jobs = self.build("cpu", job(**TREES))
        self.assertEqual(meta["enable_gpu"], "false")
        self.assertNotIn("machine_shape", meta)
        self.assertIn("xgboost-cpu==3.5.0", cells[0])
        self.assertNotIn("cuda", cells[0].split("import os")[0])
        self.assertTrue(cells[2].endswith("'cpu')"))
        self.assertIn("scripts/run_predictor_tok.py", cells[3])   # found through the import inside run_predictor_trees.inputs
        # the embedded runner, with a small job script, no GPU tools on PATH
        w = self.d + "/w"
        os.makedirs(w)
        with open(w + "/job.py", "w") as f:
            f.write(script)
        with open(w + "/jobs.json", "w") as f:
            json.dump([dict(jobs[0], cmd=["python", "job.py", "--out-dir", "trees"])], f)
        runner = self.embedded(cells, "runner.py").replace(kp.RESULTS, self.d + "/res").replace("time.sleep(20)", "time.sleep(0)")
        r = subprocess.run([sys.executable, "-c", runner], cwd=w, env=dict(os.environ, JAX_PLATFORMS="cpu", PATH=""), capture_output=True, text=True)
        self.assertIn("cpu0 X: rc=0", r.stdout, r.stdout + r.stderr)
        self.assertEqual(load(self.d + "/res/trees/X0__s7400.json"), ["cpu", ""])

    def test_runner_out_jobs_as_before(self):
        w = self.d + "/w"
        os.makedirs(w)
        with open(w + "/job.py", "w") as f:
            f.write("import sys\nopen(sys.argv[2], 'w').write('1')\n")
        with open(w + "/jobs.json", "w") as f:
            json.dump([dict(name="a", cmd=["python", "job.py", "--out", "-"], out="x/a.json", sec=1, env={})], f)
        os.makedirs(self.d + "/bin")
        with open(self.d + "/bin/nvidia-smi", "w") as f:
            f.write("#!/bin/sh\necho 'GPU 0: Tesla T4'\n")
        os.chmod(self.d + "/bin/nvidia-smi", 0o755)
        runner = kp.from_source("scripts/kaggle_t025.py", "RUNNER").replace("/kaggle/working", self.d + "/res").replace("time.sleep(20)", "pass")
        env = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
        r = subprocess.run([sys.executable, "-c", runner], cwd=w, env=dict(env, PATH=self.d + "/bin:" + env["PATH"]), capture_output=True, text=True)
        self.assertIn("gpu0 a: rc=0", r.stdout, r.stdout + r.stderr)
        self.assertEqual(load(self.d + "/res/x/a.json"), 1)

    def test_job_validation(self):
        ok = [job(), job(**TREES), job(name="root", cmd=["python", "scripts/x.py", "--out-dir", "."], out=None, outs=["y.json"])]
        self.assertEqual(len(kp.load_jobs(self.jobs(*ok))), 3)
        t = TREES
        cmd = ["python", "scripts/run_predictor_trees.py", "--out-dir"]
        params = ["--save-params", "params"]
        bad = {
            "outs without --out-dir": [job(out=None, outs=["r/a.json"])],
            "--out-dir without outs": [job(**dict(t, outs=None))],
            "--out-dir with out": [job(**dict(t, outs=None, out="trees/a.json"))],
            "both out and outs": [job(**dict(t, out="trees/a.json"))],
            "both flags": [job(**dict(t, cmd=t["cmd"] + ["--out", "-"]))],
            "empty outs": [job(**dict(t, outs=[]))],
            "outs is a string": [job(**dict(t, outs="trees/a.json"))],
            "outside the directory": [job(**dict(t, outs=["X0__s7400.json"]))],
            "absolute": [job(**dict(t, outs=["/trees/a.json"]))],
            "climbs out": [job(**dict(t, outs=["trees/../../a.json"]))],
            "twice in one job": [job(**dict(t, outs=["trees/a.json", "trees/./a.json"]))],
            "of another job": [job(out="trees/X0__s7400.json"), job(**t)],
            "no directory given": [job(**dict(t, cmd=cmd))],
            "absolute directory": [job(**dict(t, cmd=cmd + ["/trees"]))],
            "same parameter file": [job(cmd=job()["cmd"] + params), job(name="j2", out="s/j1.json", cmd=job()["cmd"] + params)],
        }
        for what, jobs in bad.items():
            with self.subTest(what), self.assertRaisesRegex(SystemExit, "kaggle_predab: "):
                kp.load_jobs(self.jobs(*jobs))

    def test_build_refuses_an_unpushed_commit(self):
        with mock.patch.object(kp, "is_pushed", lambda: False), self.assertRaisesRegex(SystemExit, "push first"):
            self.build("gpu", job())

    def test_kernel_env(self):
        _, cells, _ = self.build("cpu", job(**TREES))
        ns = dict(RESULTS=self.d + "/res", LANE="cpu", KERNEL="t-cpu", COMMIT=COMMIT, ENV=dict(os.environ), VPY=sys.executable,
                  FREEZE=[sys.executable, "-m", "pip", "freeze"])
        log = io.StringIO()
        with mock.patch.dict(os.environ, KAGGLE_DOCKER_IMAGE="img@sha256:1", KAGGLE_USER_SECRETS_TOKEN="hidden-value"), contextlib.redirect_stdout(log):
            exec(cells[1], ns)
        with open(self.d + "/res/kernel_env.json") as f:
            text = f.read()
        info = json.loads(text)
        self.assertEqual((info["image_id"], info["code_commit"], info["gpu_names"]), ("img@sha256:1", COMMIT, []))
        self.assertTrue(any(p.startswith("jax==") for p in info["pip_freeze"]))
        self.assertTrue(info["python"].startswith("3."))
        self.assertIn("KAGGLE_USER_SECRETS_TOKEN", info["kaggle_variable_names"])
        self.assertNotIn("hidden-value", text + log.getvalue())

    def test_fetch_returns_parameters_and_environment(self):
        a = job(name="a", out="r/a.json", cmd=job()["cmd"] + ["--save-params", "params"])
        b = job(name="b", out="r/b.json", cmd=job()["cmd"] + ["--save-params", "params"])
        self.build("cpu", a, b, job(**TREES))
        files = {"r/a.json": b"{}", "params/a__params.pkl": b"A", "trees/X0__s7400.json": b"{}", "trees/X1__s7400.json": b"{}",
                 "params/X0__s7400__params.pkl": b"X0", "params/X1__s7400__params.pkl": b"X1", "kernel_env.json": b"{}", "r/b.json": b"{}"}

        def kaggle(*args):
            with tarfile.open(args[args.index("-p") + 1] + "/bundle.tar.gz", "w:gz") as tf:
                for name, data in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            return 0, ""

        dest, log = self.d + "/dest", io.StringIO()
        with mock.patch.object(kp, "kaggle", kaggle):
            with contextlib.redirect_stdout(log):
                self.assertEqual(kp.fetch("t-cpu", dest), 1)
            self.assertIn("fetched 4/4 result files and 3 parameter files", log.getvalue())
            self.assertIn("missing: parameters of r/b.json", log.getvalue())
            files["params/b__params.pkl"] = b"B"
            self.assertEqual(kp.fetch("t-cpu", dest), 0)
        self.assertTrue(os.path.isfile(dest + "/logs/kernel_env_t-cpu.json"))
        with open(dest + "/params/SHA256SUMS") as f:
            sums = dict(reversed(line.split()) for line in f)
        self.assertEqual(sums, {f"{n}__params.pkl": hashlib.sha256(d).hexdigest() for n, d in
                                (("a", b"A"), ("b", b"B"), ("X0__s7400", b"X0"), ("X1__s7400", b"X1"))})


class TestPushedCheck(unittest.TestCase):
    def check(self, contains, live):
        answers = {"fetch": b"", "ls-remote": "".join(f"{COMMIT}\trefs/heads/{b}\n" for b in live).encode(),
                   "branch": "".join(f"refs/remotes/{b}\n" for b in contains).encode()}
        with mock.patch.object(kp, "git", lambda *a: answers[a[0]]):
            return kp.is_pushed()

    def test_is_pushed(self):
        self.assertTrue(self.check(["origin/a/b"], ["main", "a/b"]))
        self.assertFalse(self.check([], ["main"]))
        self.assertFalse(self.check(["origin/gone"], ["main"]))    # deleted on origin, stale local ref
        self.assertFalse(self.check(["other/main"], ["main"]))


class TestPhase5PrecheckWiring(unittest.TestCase):
    """TASK-20261228-051: --oracle-success and --commit-k in the runner, and the job files."""

    DIR = "docs/experiments/2026-12-28_phase5_prechecks"
    Z2_ARM = ["--arm", "ppo_gru", "--arm-kwargs", '{"ln": true, "skip": true, "tp_coef": 1.0}', "--adv-norm", "batch", "--value-norm", "0.99",
              "--seeds", "8090", "--phase", "5", "--eval-envs", "2"]
    ORACLE = ["--oracle-success", "--protocol", "oracle-diag-phase5-precheck"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def test_guards(self):
        def run(*argv):
            with mock.patch.object(run_epa_mini, "run_provenance", side_effect=AssertionError("passed the refusals")):
                run_mini("--arm", "ppo_gru", "--seeds", "8090", "--out", self.d + "/x.json", *argv)

        commit = ["--commit-k", "2"]
        bad = [["--oracle-success"], self.ORACLE + ["--role", "final", "--seeds", "1"], self.ORACLE + ["--role", "replication", "--protocol", "oracle-replication"],
               commit + ["--role", "final", "--seeds", "1"], self.ORACLE + commit, ["--commit-accept", "0.5"], ["--commit-k", "1"],
               commit + ["--commit-accept", "1.5"]]
        for new in (self.ORACLE, commit):
            bad += [new + extra for extra in (["--dyna", "learned"], ["--replay-k", "2"], ["--rew-small", "0"], ["--eval-at", "100"],
                                              ["--arm", "ppo_mlp"])]
        for argv in bad:
            with self.subTest(argv), self.assertRaisesRegex(SystemExit, "--"):
                run(*argv)
        for argv in (self.ORACLE, self.ORACLE + ["--role", "tune"], commit, commit + ["--commit-accept", "0"]):
            with self.subTest(argv), self.assertRaisesRegex(AssertionError, "passed the refusals"):
                run(*argv)

    def test_tiny_runs_write_valid_records(self):
        with open("docs/experiments/MODEL_REGISTRY.yaml", encoding="utf-8") as f:
            registry = f.read()
        steps = 256
        arms = {"oracle": (self.ORACLE, "+oracle_succ", 17 * steps, (1254375, 879780)),
                "commit2": (["--commit-k", "2"], "+commit2rand", 0, (1324519, 949924)),
                "commit4": (["--commit-k", "4"], "+commit4rand", 0, (1329127, 954532))}
        for name, (extra, suffix, aux, params) in arms.items():
            with self.subTest(name):
                out = f"{self.d}/{name}.json"
                run_mini(*self.Z2_ARM, *extra, "--save-params", self.d + "/params", "--out", out)
                r = load(out)
                self.assertEqual(result_schema.validate(r), [])
                self.assertEqual((r["phase"], r["gate_id"], r["gate_eligible"]), (5, None, False))
                self.assertEqual((r["env_steps_total"], r["env_steps_auxiliary"]), (steps, aux))
                self.assertEqual((r["params_total"], r["params_deployed"]), params)
                self.assertEqual(r["arm"], "gru256+ln+skip+tp1" + suffix)
                self.assertIn(f'arms: ["{r["arm"]}"]', registry)
                row = r["per_seed"][0]
                self.assertIn("precheck", row)
                if name == "oracle":
                    self.assertEqual((r["arm_key"], r["config"]["oracle_success"], row["branch_match"]), ("ppo_gru_oracle_succ", True, 1.0))
                    self.assertGreater(row["eval_branch_steps"], 0)
                else:
                    k = int(name[-1])
                    self.assertEqual((r["arm_key"], r["config"]["commit_k"], r["config"]["commit_accept"]), ("ppo_gru_commit", k, 1 / (k + 1)))
                    for field in ("commit_f", "decisions_per_env_step", "acting_macs_rel", "train_commit_f", "train_decisions_left_out"):
                        self.assertIn(field, row)
                saved = load(f"{self.d}/params/{name}__params.pkl")
                self.assertEqual((saved["arm_key"], saved["arm"]), (r["arm_key"], r["arm"]))

    def test_job_files(self):
        jobs = {n: kp.load_jobs(f"{self.DIR}/jobs/t051-{n}.json") for n in ("smoke", "a", "b")}
        seen = {}
        for n, js in jobs.items():
            for j in js:
                a = run_epa_mini.build_parser().parse_args(j["cmd"][2:])
                arm = "P1" if a.oracle_success else f"P{a.commit_k}" if a.commit_k else "P0"
                self.assertEqual((j["name"], j["out"], a.phase, a.role, a.gate_id), (f"{arm}__s{a.seeds}", j["name"] + ".json", 5, "diag", None))
                self.assertEqual(a.steps, 100000 if n == "smoke" else 1000000)
                seen.setdefault(n, []).append((arm, int(a.seeds)))
        self.assertEqual(sorted(seen["smoke"]), [(p, 8090) for p in ("P0", "P1", "P2", "P4")])
        runs = seen["a"] + seen["b"]
        self.assertEqual(sorted(runs), sorted((p, s) for p in ("P0", "P1", "P2", "P4") for s in range(8000, 8010)))
        with mock.patch.object(sys, "path", [self.DIR, *sys.path]):
            sys.modules.pop("make_jobs", None)
            import make_jobs
            sys.modules.pop("make_jobs", None)
        make_jobs.main(self.d)
        for n in jobs:
            self.assertEqual(load(f"{self.d}/t051-{n}.json"), load(f"{self.DIR}/jobs/t051-{n}.json"))


class TestPhase5CheckWiring(unittest.TestCase):
    """TASK-20261230-052: --commit-check in the runner, and the job files."""

    DIR = "docs/experiments/2026-12-30_phase5_g52_screening"
    COMMIT = ["--commit-k", "2", "--commit-check", "learned"]
    SEED_FIELDS = ("commit_f", "decisions_per_env_step", "acting_macs_rel", "train_commit_f", "train_decisions_left_out",
                   "train_commit_f_post", "train_thr_f", "train_coin_share", "chk_threshold", "chk_threshold_curve",
                   "chk_level_curve", "chk_level", "chk_labels_total", "chk_cut_share", "chk_loss_curve", "chk_grad_norm_curve", "head_entropy_curve",
                   "eval_harm_rank_corr", "eval_harm_pred_mean", "eval_harm_actual_mean", "eval_harm_commits", "eval_accept0")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def test_guards(self):
        def run(*argv):
            with mock.patch.object(run_epa_mini, "run_provenance", side_effect=AssertionError("passed the refusals")):
                run_mini("--arm", "ppo_gru", "--seeds", "8092", "--out", self.d + "/x.json", *argv)

        c = self.COMMIT
        bad = [["--commit-check", "random"], ["--commit-f", "0.5"], ["--commit-k", "2", "--commit-coin-updates", "3"],
               ["--commit-k", "2", "--commit-coin-share", "0.1"], c + ["--commit-accept", "0.5"], c + ["--protocol", "EP-A"],
               c + ["--role", "final", "--seeds", "1"], c + ["--gate-id", "G5.2"], c + ["--oracle-success"],
               c + ["--commit-f", "1.5"], c + ["--commit-coin-updates", "0"], c + ["--commit-coin-share", "-0.1"]]
        bad += [c + extra for extra in (["--dyna", "learned"], ["--replay-k", "2"], ["--rew-small", "0"], ["--eval-at", "100"],
                                        ["--arm", "ppo_mlp"])]
        for argv in bad:
            with self.subTest(argv), self.assertRaisesRegex(SystemExit, "--"):
                run(*argv)
        for argv in (c, ["--commit-k", "4", "--commit-check", "random", "--commit-f", "0.4"]):
            with self.subTest(argv), self.assertRaisesRegex(AssertionError, "passed the refusals"):
                run(*argv)

    def test_tiny_runs_write_valid_records(self):
        with open("docs/experiments/MODEL_REGISTRY.yaml", encoding="utf-8") as f:
            registry = f.read()
        for check, k, suffix, params in (("learned", 2, "+commit2chk_learned", (1368297, 993702)),
                                         ("random", 4, "+commit4chk_rand", (1383785, 1009190))):
            with self.subTest(check):
                out = f"{self.d}/{check}.json"
                run_mini(*TestPhase5PrecheckWiring.Z2_ARM, "--seeds", "8092", "--commit-k", str(k), "--commit-check", check, "--commit-coin-updates", "1",
                         "--save-params", self.d + "/params", "--out", out)
                r = load(out)
                self.assertEqual(result_schema.validate(r), [])
                self.assertEqual((r["phase"], r["gate_id"], r["gate_eligible"], r["env_steps_total"]), (5, None, False, 256))
                self.assertEqual((r["params_total"], r["params_deployed"]), params)
                self.assertEqual((r["arm"], r["arm_key"]), ("gru256+ln+skip+tp1" + suffix, "ppo_gru_commit_chk"))
                self.assertIn(f'arms: ["{r["arm"]}"]', registry)
                self.assertEqual([r["config"][x] for x in ("commit_k", "commit_check", "commit_f_target", "commit_coin_updates",
                                                           "commit_coin_share")], [k, check, 0.52, 1, 0.1])
                self.assertAlmostEqual(r["config"]["commit_accept"], 0.52 / (k - 0.52 * (k - 1)))
                self.assertEqual([x for x in self.SEED_FIELDS if x not in r["per_seed"][0]], [])
                self.assertEqual(r["per_seed"][0]["eval_accept0"]["commit_f"], 0)
                saved = load(f"{self.d}/params/{check}__params.pkl")
                self.assertEqual((saved["arm_key"], saved["arm"]), (r["arm_key"], r["arm"]))

    def test_job_files(self):
        with mock.patch.object(sys, "path", [self.DIR, *sys.path]):
            sys.modules.pop("make_jobs", None)
            import make_jobs
            sys.modules.pop("make_jobs", None)
        make_jobs.main(self.d)
        for n, count in (("smoke", 5), ("a", 25), ("b", 25)):
            made = load(f"{self.d}/t052-{n}.json")
            self.assertEqual(len(made), count)
            self.assertEqual(made, load(f"{self.DIR}/jobs/t052-{n}.json"))
            kp.load_jobs(f"{self.DIR}/jobs/t052-{n}.json")


if __name__ == "__main__":
    unittest.main()
