"""Phase 5 G5.2 screening, arms R2, R4 (coin) and L2, L4 (learned check): commits of k actions, told what was executed.

Specification: docs/experiments/2026-12-30_phase5_g52_screening/README.md (pre-registered; do not change one without the other).
Built on epa_commit.py, which stays unchanged together with GRUArm, Trainer and the evaluation loop. New against P2 / P4:
  * told: the k actions of the previous accepted commit enter the GRU input of the next decision (zero-initialised, 3.2);
  * check: a small network predicts at the decision the harm of the proposal = the summed KL between what a shadow agent that
    looks would do and what the head fixed in advance (4.1, 4.2). Own top-level key params["chk"] = own gradient clip and Adam;
  * acceptance: R by a coin, L by "predicted harm < theta" (3.3). theta is a quantile over the last training rollout (its
    level follows the share of decisions that lay below the theta in force, Amendment 2) and is
    frozen for the evaluation in params["thr"] (4.4).
The shadow state only makes labels and evaluation statistics; it is kept apart from the acting carry.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import rankdata

from src.model.epa_policies import N_ACT, GRUArm, _ap, _ortho, n_params
from src.pipeline.epa_commit import COIN_STREAM, CommitGRUArm, CommitTrainer, _logp_ent, _wmean
from src.pipeline.epa_harness import PPOConfig, env_step, evaluate_first_episodes, masked_achievements, summarize_achievements

CHECK_HIDDEN = 64
KIND_STREAM = 101   # coin or threshold decision: fold_in(k1, 101); the coin itself stays fold_in(k1, 100)
NONE = N_ACT        # stored index of "nothing told"; its one-hot is all zeros
THETA_TAIL = 0.04   # share of the last updates whose thresholds are averaged for the evaluation
LEVEL_GAIN = 0.25   # Amendment 2: level a <- clip(a + LEVEL_GAIN (p - b), LEVEL_MIN p, LEVEL_MAX p)
LEVEL_MIN, LEVEL_MAX = 0.5, 2.0

# curve columns after those of CommitTrainer (0-11; column 8, grad_norm, covers params["pi"] only)
(C_THETA, C_LABELS, C_COMMITS, C_CHK_SUM, C_CHK_N, C_CHK_GRAD, C_HEAD_ENT, C_COIN, C_THR, C_THR_ACC,
 C_LEVEL) = range(12, 23)


class CheckCarry(NamedTuple):
    """CommitCarry plus `told`; everything the policy may read."""
    h: jnp.ndarray
    pending: jnp.ndarray
    pos: jnp.ndarray
    left: jnp.ndarray
    accepted: jnp.ndarray
    told: jnp.ndarray      # (N, k) actions executed under the previous accepted commit, or NONE


class Shadow(NamedTuple):
    """Measurement of the running commit; never read by the policy."""
    s: jnp.ndarray         # (N, W) state of an agent that looks at every tick
    head: jnp.ndarray      # (N, k-1, 17) log-probabilities from which actions 2..k were drawn
    harm: jnp.ndarray      # (N,) KL sum so far
    pred: jnp.ndarray      # (N,) the check's prediction at the decision
    valid: jnp.ndarray     # (N,) the decision was seen by this Shadow (False: the commit began in an earlier rollout)


class Rule(NamedTuple):
    """Who accepts (section 3.3), scalars."""
    coin: jnp.ndarray      # every decision is a coin decision
    share: jnp.ndarray     # otherwise the probability of one
    p: jnp.ndarray         # acceptance probability of the coin
    theta: jnp.ndarray     # a threshold decision accepts if predicted harm < theta


def _rule(coin, share, p, theta):
    return Rule(jnp.asarray(coin, jnp.bool_), *(jnp.asarray(x, jnp.float32) for x in (share, p, theta)))


def accept_prob(f, k):
    """Share of accepted decisions at which a share f of the steps is under an accepted commit."""
    return f / (k - f * (k - 1))


def quantile_threshold(pred, dec, p):
    """Midpoint of the m-th and (m+1)-th smallest prediction over the M ticks with `dec`, m = round(p M): pred < theta holds
    for m of M."""
    s, total = jnp.sort(jnp.where(dec, pred, jnp.inf).reshape(-1)), dec.sum()
    m = jnp.round(p * total).astype(jnp.int32)
    lo = s[jnp.maximum(m - 1, 0)]                                     # m = 0: the smallest value, nothing is below it
    hi = jnp.where(m < total, s[jnp.minimum(m, s.size - 1)], lo + 1.0)   # m = M: above the largest value
    return 0.5 * (lo + hi)


def rank_corr(a, b):
    """Spearman correlation with average ranks; None where it is not defined."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


class CheckGRUArm(CommitGRUArm):
    """CommitGRUArm plus the told input and the check. Every parameter of CommitGRUArm keeps its init."""

    def __init__(self, base: GRUArm, k: int):
        super().__init__(base, k)
        if not (self.ln and self.skip):
            raise ValueError("the check arms are defined for ln=True, skip=True")

    def init(self, key):
        out = super().init(key)
        out["pi"]["told"] = jnp.zeros((N_ACT * self.k, self.width))
        k1, k2 = jax.random.split(jax.random.fold_in(key, 0x81))
        out["chk"] = {"h": _ortho(k1, self.feat_dim + N_ACT * self.k, CHECK_HIDDEN, jnp.sqrt(2.0)), "o": _ortho(k2, CHECK_HIDDEN, 1, 0.01)}
        return out

    def _onehot(self, acts):
        return jax.nn.one_hot(acts, N_ACT).reshape(acts.shape[:-1] + (N_ACT * self.k,))

    def tell(self, params, told):
        """`params` for one network call with told (N, k): GRU input = LN(x) + onehot(told) @ W, written as a per-env bias of
        that LayerNorm so that GRUArm's forward pass is used unchanged."""
        pi = params["pi"]
        g = pi["ln"]["gru_in"]
        ln = dict(pi["ln"], gru_in=dict(g, b=g["b"] + self._onehot(told) @ pi["told"]))
        return dict(params, pi=dict(pi, ln=ln))

    def check(self, params, hh, acts):
        """Predicted harm of the proposal; hh = [h_new, embedding]. No gradient leaves the check."""
        p = params["chk"]
        return _ap(p["o"], jnp.tanh(_ap(p["h"], jnp.concatenate([jax.lax.stop_gradient(hh), self._onehot(acts)], -1))))[..., 0]

    def param_counts(self, params):
        total, dep = super().param_counts(params)
        return total, dep + n_params(params["pi"]["told"]) + n_params(params["chk"]) + n_params(params.get("thr", {}))

    def acting_macs(self, params):
        macs, base = super().acting_macs(params)
        return macs + int(params["pi"]["told"].size + params["chk"]["h"]["w"].size + params["chk"]["o"]["w"].size), base


class CommitCheckTrainer(CommitTrainer):
    """check: "random" (R) or "learned" (L). f: target share of committed steps. coin_updates: the first updates, in which L
    uses the coin too. coin_share: L's share of coin decisions afterwards. accept_p: a number makes EVERY decision, in training
    and evaluation, a coin decision with this probability (tests; 0 = P0); None = accept_prob(f, k).

    train() returns {"pi", "chk", "thr"}; evaluate() and param_counts() expect that tree."""

    def __init__(self, arm: GRUArm, cfg: PPOConfig, k: int, check: str, f=0.52, coin_updates=12, coin_share=0.1, accept_p=None):
        if check not in ("random", "learned"):
            raise ValueError("check must be 'random' or 'learned'")
        if not (0.0 <= f <= 1.0 and 0.0 <= coin_share <= 1.0 and int(coin_updates) >= 1):
            raise ValueError("f and coin_share must be in [0, 1] and coin_updates >= 1 (the first rollout has no threshold)")
        super().__init__(arm, cfg, k, accept_prob(f, k) if accept_p is None else accept_p)
        self.arm = CheckGRUArm(arm, self.k)
        self.check, self.f, self.coin_updates, self.coin_share = check, float(f), int(coin_updates), float(coin_share)
        self.all_coin = check == "random" or accept_p is not None
        self.name_suffix = f"+commit{self.k}chk_" + ("rand" if check == "random" else "learned")
        self.chk_coef = 1.0   # pre-registered; 0 only in the test that the check's loss changes nothing else
        self.level_gain = LEVEL_GAIN   # pre-registered (Amendment 2); 0 = the rule before it, level p throughout (tests)

    # -- acting --------------------------------------------------------------------------------------------------------
    def init_commit(self, n) -> CheckCarry:
        return CheckCarry(*super().init_commit(n), jnp.full((n, self.k), NONE, jnp.int32))

    def init_shadow(self, n) -> Shadow:
        z = jnp.zeros((n,))
        return Shadow(self.arm.init_carry(n), jnp.zeros((n, self.k - 1, N_ACT)), z, z, jnp.zeros((n,), jnp.bool_))

    def init(self, key):
        # neither is read before the first update has set it
        return dict(super().init(key), theta=jnp.zeros(()), level=jnp.asarray(self.accept_p, jnp.float32))

    def _act(self, params, c: CheckCarry, sh: Shadow, obs, k1, rule: Rule):
        """One tick before the env step: (executed action, carry with that action consumed, shadow, decision record). One
        network call per env: from h at a decision (used for acting), from the shadow state inside a commit (harm only)."""
        arm, k = self.arm, self.k
        dec = c.left == 0
        pick = lambda a, b: jnp.where(dec.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        logits, value, h2, hh = arm._core(arm.tell(params, pick(c.told, NONE)), pick(c.h, sh.s), obs)
        a1 = jax.random.categorical(k1, logits)
        acts = jnp.zeros((obs.shape[0], k), a1.dtype).at[:, 0].set(a1)
        lps, heads = [_logp_ent(logits, a1)[0]], []
        ctx = arm.head_context(params, hh)
        for j in range(2, k + 1):
            lj = arm.head_logits(params, ctx, acts, j)
            aj = jax.random.categorical(jax.random.fold_in(k1, j), lj)
            acts = acts.at[:, j - 1].set(aj)
            lps.append(_logp_ent(lj, aj)[0])
            heads.append(jax.nn.log_softmax(lj))
        pred = arm.check(params, hh, acts)
        by_coin = rule.coin | (jax.random.uniform(jax.random.fold_in(k1, KIND_STREAM), dec.shape) < rule.share)
        coin = jax.random.uniform(jax.random.fold_in(k1, COIN_STREAM), dec.shape) < rule.p
        accept = jnp.where(by_coin, coin, pred < rule.theta)
        planned = jnp.where(accept, k, 1)
        pending, pos = pick(acts, c.pending), pick(jnp.zeros_like(c.pos), c.pos)
        a = jnp.take_along_axis(pending, pos[:, None], 1)[:, 0]
        nxt = CheckCarry(pick(h2, c.h), pending, pos + 1, pick(planned, c.left) - 1, pick(accept, c.accepted), c.told)

        look = jax.nn.log_softmax(logits)   # inside a commit: the actor on the shadow state
        fixed = jnp.take_along_axis(sh.head, jnp.maximum(pos - 1, 0)[:, None, None], 1)[:, 0]
        kl = (jnp.exp(look) * (look - fixed)).sum(-1)
        sh = Shadow(h2, pick(jnp.stack(heads, 1), sh.head), pick(jnp.zeros_like(kl), sh.harm + kl), pick(pred, sh.pred), dec | sh.valid)
        # full: this tick executes the k-th action of an accepted commit (also if it ends the episode)
        full = nxt.accepted & (nxt.left == 0) & sh.valid
        return a, nxt, sh, dict(dec=dec, planned=planned, acts=acts, lps=jnp.stack(lps, -1), val=value, acc=nxt.accepted,
                                by_coin=by_coin, told=c.told, full=full, pred=sh.pred)   # pred: at a decision the new one

    def _end(self, c: CheckCarry, done):
        """As CommitTrainer; a finished commit is told to the next decision if it was accepted and the episode goes on."""
        told = jnp.where((c.left == 0)[:, None], jnp.where(c.accepted[:, None], c.pending, NONE), c.told)
        return super()._end(c, done)._replace(told=jnp.where(done[:, None], NONE, told))

    def _rollout(self, params, st, key):
        cfg, N, T, k = self.cfg, self.cfg.num_envs, self.cfg.num_steps, self.k
        rule = _rule(self.all_coin | (st["u"] < self.coin_updates), self.coin_share, self.accept_p, st["theta"])

        def body(s, x):
            env_st, obs, c, sh, ep_ret = s
            kk, t = x
            k1, k2 = jax.random.split(kk)
            a, c, sh, rec = self._act(params, c, sh, obs, k1, rule)
            nobs, env_st, r, d = env_step(jax.random.split(k2, N), env_st, a)
            c = self._end(c, d)
            ep2 = ep_ret + r
            rt = r if cfg.rew_small == 1.0 else jnp.where(jnp.abs(r) >= 0.5, r, cfg.rew_small * r)
            # inclusion (5.2): a threshold decision needs room for k ticks even if rejected
            room = jnp.where(rec["by_coin"], rec["planned"], k)
            tr = dict(rec, obs=obs, act=a, rew=rt, done=d, nobs=nobs, fin_ret=jnp.where(d, ep2, 0.0), last=c.left == 0,
                      inc=rec["dec"] & (t + room <= T), harm=sh.harm)
            return (env_st, nobs, c, sh, jnp.where(d, 0.0, ep2)), tr

        (env_st, obs, c, _, ep_ret), traj = jax.lax.scan(
            body, (st["env"], st["obs"], st["carry"], self.init_shadow(N), st["ep_ret"]), (jax.random.split(key, T), jnp.arange(T)))
        _, last_v, _ = self.arm.step(self.arm.tell(params, c.told), c.h, obs)
        # a label found at the last tick of a complete commit belongs to its decision, k - 1 ticks earlier
        back = lambda x: jnp.concatenate([x, jnp.zeros((k - 1, N), x.dtype)])[k - 1:]
        lab = back(traj.pop("full"))
        return env_st, obs, c, ep_ret, dict(traj, lab=lab, harm=jnp.where(lab, back(traj["harm"]), 0.0)), last_v

    # -- loss ----------------------------------------------------------------------------------------------------------
    def _gae(self, traj, last_v):
        """As CommitTrainer, but the third value is the number of actions that enter the ratio and the entropy (5.1): the
        executed ones of a coin decision, all k of a threshold decision."""
        adv, ret, n = super()._gae(traj, last_v)
        return adv, ret, jnp.where(traj["by_coin"], n, self.k)

    def _make_batch(self, st, traj, last_v):
        batch, vn = super()._make_batch(st, traj, last_v)
        return dict(batch, **{x: traj[x] for x in ("told", "lab", "harm")}), vn

    def _forward_all(self, params, mb):
        """CommitTrainer._forward_rec with the stored told input, plus the check's prediction at every tick."""
        arm = self.arm

        def body(h, x):
            obs, acts, dec, done, told = x
            logits, value, h2, pred, hh = arm.step_aux(arm.tell(params, told), h, obs, acts[:, 0])
            ctx = arm.head_context(params, hh)
            out = [_logp_ent(logits, acts[:, 0])] + [_logp_ent(arm.head_logits(params, ctx, acts, j), acts[:, j - 1])
                                                    for j in range(2, self.k + 1)]
            lps, ents = (jnp.stack(z, -1) for z in zip(*out))
            return arm.advance(jnp.where(dec[:, None], h2, h), obs, None, done), (value, pred, lps, ents, arm.check(params, hh, acts))

        return jax.lax.scan(jax.checkpoint(body) if self.cfg.remat else body, mb["h0"][0],
                            (mb["obs"], mb["acts"], mb["dec"], mb["done"], mb["told"]))[1]

    def _forward_rec(self, params, mb):
        return mb["fwd"] if "fwd" in mb else self._forward_all(params, mb)[:4]   # "fwd": already computed by _loss_rec

    def _loss_rec(self, params, mb, ent_coef=None):
        """(PPO loss + loss of the check, [the 6 terms of CommitTrainer, squared error sum, labels, head entropy])."""
        *fwd, pred = self._forward_all(params, mb)
        loss, aux = super()._loss_rec(params, dict(mb, fwd=fwd), ent_coef)
        y = mb["lab"].astype(jnp.float32)
        err = (y * (pred - mb["harm"]) ** 2).sum()
        head_ent = _wmean(fwd[3][..., 1:].mean(-1), mb["inc"].astype(jnp.float32))
        return loss + self.chk_coef * err / jnp.maximum(y.sum(), 1.0), jnp.concatenate([aux, jnp.stack([err, y.sum(), head_ent])])

    def _next_level(self, st, traj):
        """Level of the quantile after this update (Amendment 2). b = share of all decisions of the rollout, coin decisions
        included, whose acting-time prediction lay below the theta in force. The first rollout had no theta: level p."""
        dec, p = traj["dec"], self.accept_p
        b = (dec & (traj["pred"] < st["theta"])).sum() / jnp.maximum(dec.sum(), 1)
        a = jnp.clip(st["level"] + self.level_gain * (p - b), LEVEL_MIN * p, min(LEVEL_MAX * p, 1.0))   # a level is a share: <= 1
        return jnp.where(st["u"] == 0, p, a).astype(jnp.float32)

    def _update(self, st):
        cfg, nmb, N = self.cfg, self.cfg.minibatches, self.cfg.num_envs
        key, kr, ku = jax.random.split(st["key"], 3)
        env_st, obs, carry, ep_ret, traj, last_v = self._rollout(st["params"], st, kr)
        batch, vn = self._make_batch(st, traj, last_v)
        ent_coef = None
        if cfg.ent_final >= 0:
            ent_coef = cfg.ent + (cfg.ent_final - cfg.ent) * st["u"].astype(jnp.float32) / max(self.n_updates - 1, 1)

        def epoch(po, kk):
            perm = jax.random.permutation(kk, N)
            mbs = jax.tree_util.tree_map(
                lambda x: x[:, perm].reshape((x.shape[0], nmb, N // nmb) + x.shape[2:]).swapaxes(0, 1), batch)

            def mb_step(c, mb):
                p, o = c
                (_, aux), g = jax.value_and_grad(self._loss_rec, has_aux=True)(p, mb, ent_coef)
                upd, o = self.opt.update(g, o, p)
                norms = jnp.stack([optax.global_norm(g["pi"]), optax.global_norm(g["chk"])])
                return (optax.apply_updates(p, upd), o), jnp.concatenate([aux, norms])

            return jax.lax.scan(mb_step, po, mbs)

        (params, opt), aux = jax.lax.scan(epoch, (st["params"], st["opt"]), jax.random.split(ku, cfg.epochs))
        level = self._next_level(st, traj)
        theta = quantile_threshold(self._forward_all(params, batch)[4], traj["dec"], level)   # parameters after the update
        m = aux.mean((0, 1))   # [pg, vl, ent, wl, kl, clipfrac, check error sum, labels, head entropy, grad norm pi, grad norm chk]
        share = lambda x: x.astype(jnp.float32).mean()
        total = lambda x: x.sum().astype(jnp.float32)
        dec, thr = traj["dec"], traj["dec"] & ~traj["by_coin"]
        stats = jnp.concatenate([
            m[:4], jnp.stack([traj["fin_ret"].sum(), total(traj["done"])]), m[4:6], m[9:10],
            jnp.stack([share(traj["acc"]), share(dec), share(dec & ~traj["inc"]),
                       theta, total(traj["lab"]), total(traj["inc"] & traj["acc"]), m[6], m[7], m[10], m[8],
                       share(dec & traj["by_coin"]), share(thr), share(thr & traj["acc"]), level])])
        return dict(params=params, opt=opt, env=env_st, obs=obs, carry=carry, ep_ret=ep_ret, key=key, vn=vn, u=st["u"] + 1,
                    theta=theta, level=level), stats

    def train(self, seed: int, log_every: int = 0, log_fn=print):
        """Trainer.train; the frozen threshold joins the returned parameters, so --save-params stores it too."""
        params, curve, seconds = super().train(seed, log_every, log_fn)
        tail = max(1, round(THETA_TAIL * self.n_updates))
        return dict(params, thr={"theta": jnp.asarray(curve[-tail:, C_THETA].mean(), jnp.float32)}), curve, seconds

    # -- evaluation ----------------------------------------------------------------------------------------------------
    def _make_eval_chunk(self, chunk):
        @jax.jit
        def eval_chunk(params, carry, rule, count, env_st, obs, ach, alive, length, key):
            def body(s, kk):
                (c, sh), count, env_st, obs, ach, alive, length = s
                k1, k2 = jax.random.split(kk)
                a, c, sh, rec = self._act(params, c, sh, obs, k1, rule)
                nobs, env_st, _, d = env_step(jax.random.split(k2, obs.shape[0]), env_st, a)
                ach = jnp.maximum(ach, masked_achievements(env_st.achievements, d[:, None], alive[:, None]))   # at EVERY tick
                count = count + (jnp.stack([rec["dec"], rec["acc"]], -1) & alive[:, None])
                length = length + alive.astype(jnp.int32)
                return ((self._end(c, d), sh), count, env_st, nobs, ach, alive & ~d, length), (sh.pred, sh.harm, rec["full"] & alive)

            return jax.lax.scan(body, (carry, count, env_st, obs, ach, alive, length), jax.random.split(key, chunk))

        return eval_chunk

    def _evaluate(self, params, seed, n_envs, rule):
        """(harness metrics, [decisions, ticks under an accepted commit, ticks], predicted harm, actual harm of the accepted
        complete commits), all over first episodes."""
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 0xE7A1)   # as Trainer.evaluate
        kept = dict(count=jnp.zeros((n_envs, 2), jnp.int32), harm=[])

        def eval_fn(params, carry, *rest):
            carry = carry if isinstance(carry, tuple) else (self.init_commit(n_envs), self.init_shadow(n_envs))   # starts as the bare h
            (carry, kept["count"], *out), rows = self.eval_fn(params, carry, rule, kept["count"], *rest)
            pred, harm, full = (np.asarray(x) for x in rows)
            kept["harm"].append(np.stack([pred[full], harm[full]]))
            return (carry, *out)

        ach, length, censored = evaluate_first_episodes(self.arm, params, key, n_envs, eval_fn=eval_fn)
        out = summarize_achievements(ach)
        out.update(eval_episodes=int(n_envs), eval_censored=censored, eval_mean_length=float(length.mean()))
        counts = [int(x) for x in np.asarray(kept["count"]).sum(0)] + [int(length.sum())]
        return out, counts, *np.concatenate(kept["harm"], 1)

    def evaluate(self, params, seed: int, n_envs: int = 256):
        """CommitTrainer.evaluate's keys, the eval_harm_* fields and eval_accept0 (same seed and keys, everything rejected)."""
        theta = params["thr"]["theta"]
        out, (decisions, committed, ticks), pred, harm = self._evaluate(params, seed, n_envs, _rule(self.all_coin, 0.0, self.accept_p, theta))
        macs, macs0 = self.arm.acting_macs(params)
        out["precheck"] = dict(f=committed / ticks, decisions=decisions, env_steps=ticks, decisions_per_env_step=decisions / ticks,
                               macs_per_env_step=decisions * macs / ticks, macs_ratio_to_control=decisions * macs / (ticks * macs0))
        some = len(harm) > 0
        out.update(eval_harm_rank_corr=rank_corr(pred, harm), eval_harm_pred_mean=float(pred.mean()) if some else None,
                   eval_harm_actual_mean=float(harm.mean()) if some else None, eval_harm_commits=len(harm))
        zero, (_, committed0, ticks0), _, _ = self._evaluate(params, seed, n_envs, _rule(True, 0.0, 0.0, theta))
        out["eval_accept0"] = dict({x: zero[x] for x in ("reward_pct", "score_pct", "achievement_rates_pct", "eval_mean_length", "eval_censored")},
                                   commit_f=committed0 / ticks0)
        return out

    # -- record fields -------------------------------------------------------------------------------------------------
    def config_fields(self) -> dict:
        """The keys added to `config` in the result file (section 8)."""
        return dict(commit_k=self.k, commit_accept=self.accept_p, commit_check=self.check, commit_f_target=self.f,
                    commit_coin_updates=self.coin_updates, commit_coin_share=self.coin_share)

    def run_fields(self, params) -> dict:
        return dict(super().run_fields(params), chk_threshold=float(params["thr"]["theta"]))

    def train_fields(self, curve) -> dict:
        post = curve[self.coin_updates:]
        bins = np.array_split(curve, min(10, len(curve)))
        binned = lambda col: [float(b[:, col].mean()) for b in bins]
        per = lambda c, num, den: float(c[:, num].sum() / c[:, den].sum()) if len(c) and c[:, den].sum() > 0 else None
        q = per(post, C_THR_ACC, C_THR)
        uncut = per(curve, C_LABELS, C_COMMITS)   # an accepted, included commit has a label unless an episode end cut it
        return dict(super().train_fields(curve),
                    train_commit_f_post=float(post[:, 9].mean()) if len(post) else None,
                    train_thr_f=None if q is None else self.k * q / (self.k * q + 1.0 - q),
                    train_coin_share=per(post, C_COIN, 10),
                    chk_threshold_curve=binned(C_THETA), chk_level_curve=binned(C_LEVEL), chk_level=float(curve[-1, C_LEVEL]),
                    chk_labels_total=int(round(float(curve[:, C_LABELS].sum(dtype=np.float64)))),
                    chk_cut_share=None if uncut is None else 1.0 - uncut,
                    chk_loss_curve=[per(b, C_CHK_SUM, C_CHK_N) for b in bins], chk_grad_norm_curve=binned(C_CHK_GRAD),
                    head_entropy_curve=binned(C_HEAD_ENT))
