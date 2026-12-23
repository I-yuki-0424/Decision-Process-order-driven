"""Integer transition log of a Craftax-Classic symbolic policy run (TASK-20261223-046 E1). numpy only: no jax import.

One directory per seed: one .npy per field with leading axes (update, T, N), plus manifest.json (shapes, dtypes, sha256 of
every .npy file, caller's metadata). Each observation (1345 floats) is stored as
  *_block uint8 (63,)  block class of each of the 7 x 9 cells
  *_mob   uint8 (32,)  the 63 x 4 mob flags, bit packed
  *_inv   uint8 (12,)  inventory counts (observation = count x float16(0.1) in float16: what the env's `/ 10.0` compiles to)
  *_intr  uint8 (4,)   intrinsics (same)
  *_tail  float32 (6,) direction one-hot (4), light level, sleeping: kept exact
for both `obs` (before the step) and `nobs` (returned by the step; where `done`, the first observation of the next episode),
plus act uint8, rew float32, done bool. `encode_obs` refuses an observation that would not decode to the identical floats.

measure_only_ach.npy holds the env's true achievement vector BEFORE each step as packed bits. MEASUREMENT ONLY, NEVER A
MODEL INPUT: `rollout` and `iter_chunks` do not return it.
"""
import hashlib
import json
import os

import numpy as np

NCELL, NB, NM = 63, 17, 4
TILE = NB + NM
MAPD = NCELL * TILE                   # 1323
NINV, NINT, NTAIL, NACH = 12, 4, 6, 22
OBS_DIM = MAPD + NINV + NINT + NTAIL  # 1345
OBS_PARTS = {"block": (np.uint8, (NCELL,)), "mob": (np.uint8, ((NCELL * NM + 7) // 8,)), "inv": (np.uint8, (NINV,)),
             "intr": (np.uint8, (NINT,)), "tail": (np.float32, (NTAIL,))}
MEASURE_ONLY = "measure_only_ach"
MEASURE_ONLY_NOTE = "measurement only, never a model input"
FIELDS = dict({f"{p}_{k}": v for p in ("obs", "nobs") for k, v in OBS_PARTS.items()},
              act=(np.uint8, ()), rew=(np.float32, ()), done=(np.bool_, ()),
              **{MEASURE_ONLY: (np.uint8, ((NACH + 7) // 8,))})
MANIFEST = "manifest.json"
FORMAT = "epa_translog_v1"


def decode_obs(parts):
    """dict of OBS_PARTS arrays with any leading axes -> float32 (..., 1345)."""
    block = parts["block"]
    lead = block.shape[:-1]
    out = np.zeros(lead + (OBS_DIM,), np.float32)
    grid = out[..., :MAPD].reshape(lead + (NCELL, TILE))
    np.put_along_axis(grid, block[..., None].astype(np.intp), 1.0, -1)
    grid[..., NB:] = np.unpackbits(parts["mob"], axis=-1, count=NCELL * NM).reshape(lead + (NCELL, NM))
    # craftax 1.7.0 renderer divides a float16 array by 10; XLA multiplies by the float16 reciprocal (7 -> 0.69970703, not 0.7001953)
    tenth = lambda x: x.astype(np.float16) * np.float16(0.1)
    out[..., MAPD:MAPD + NINV] = tenth(parts["inv"])
    out[..., MAPD + NINV:MAPD + NINV + NINT] = tenth(parts["intr"])
    out[..., -NTAIL:] = parts["tail"]
    return out


def encode_obs(obs):
    """float32 (..., 1345) -> dict of OBS_PARTS arrays. Raises ValueError unless decode_obs gives back exactly `obs`."""
    obs = np.asarray(obs)
    if obs.dtype != np.float32 or obs.shape[-1] != OBS_DIM:
        raise ValueError(f"expected float32 (..., {OBS_DIM}), got {obs.dtype} {obs.shape}")
    lead = obs.shape[:-1]
    grid = obs[..., :MAPD].reshape(lead + (NCELL, TILE))
    count = lambda a, b: np.clip(np.rint(obs[..., a:b] * 10.0), 0, 255).astype(np.uint8)
    parts = dict(block=np.argmax(grid[..., :NB], -1).astype(np.uint8),
                 mob=np.packbits((grid[..., NB:] > 0.5).reshape(lead + (NCELL * NM,)), axis=-1),
                 inv=count(MAPD, MAPD + NINV), intr=count(MAPD + NINV, MAPD + NINV + NINT), tail=obs[..., -NTAIL:].copy())
    back = decode_obs(parts)
    if not np.array_equal(back, obs):
        bad = np.argwhere(back != obs)
        i = tuple(bad[0])
        raise ValueError(f"observation does not round-trip: {len(bad)} values differ, first at {i}: {obs[i]!r} -> {back[i]!r}")
    return parts


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class LogWriter:
    def __init__(self, path, n_updates, num_steps, num_envs):
        if os.path.exists(os.path.join(path, MANIFEST)):
            raise FileExistsError(f"a complete log already exists in {path}")
        os.makedirs(path, exist_ok=True)
        self.path, self.lead = path, (n_updates, num_steps, num_envs)
        self.arr = {k: np.lib.format.open_memmap(os.path.join(path, k + ".npy"), mode="w+", dtype=dt, shape=self.lead + sh)
                    for k, (dt, sh) in FIELDS.items()}
        self.written = set()

    def put(self, u, roll):
        """Rollout u: obs, nobs (T, N, 1345) float32; act, rew, done (T, N); ach (T, N, 22), the true vector before each step."""
        for p in ("obs", "nobs"):
            for k, v in encode_obs(roll[p]).items():
                self.arr[f"{p}_{k}"][u] = v
        for k in ("act", "rew", "done"):
            x = np.asarray(roll[k])
            self.arr[k][u] = x
            if not np.array_equal(self.arr[k][u], x):
                raise ValueError(f"{k} does not round-trip")
        self.arr[MEASURE_ONLY][u] = np.packbits(np.asarray(roll["ach"]) > 0.5, axis=-1)
        self.written.add(u)

    def close(self, meta):
        """Flush, hash every array and write the manifest (last, so its presence marks a complete log). Returns it."""
        if self.written != set(range(self.lead[0])):
            raise ValueError(f"log incomplete: {len(self.written)} of {self.lead[0]} rollouts written")
        arrays = {}
        for k, a in self.arr.items():
            a.flush()
            f = os.path.join(self.path, k + ".npy")
            arrays[k] = dict(shape=list(a.shape), dtype=str(a.dtype), bytes=os.path.getsize(f), sha256=_sha256(f))
        arrays[MEASURE_ONLY]["note"] = MEASURE_ONLY_NOTE
        man = dict(format=FORMAT, axes=["update", "t", "env"], n_updates=self.lead[0], num_steps=self.lead[1],
                   num_envs=self.lead[2], arrays=arrays, **meta)
        with open(os.path.join(self.path, MANIFEST), "w") as f:
            json.dump(man, f, indent=1)
        self.arr = {}
        return man


class TransLog:
    """Read access to one log directory (memory mapped)."""

    def __init__(self, path, verify=False):
        with open(os.path.join(path, MANIFEST)) as f:
            self.manifest = json.load(f)
        if self.manifest["format"] != FORMAT:
            raise ValueError(f"unknown log format {self.manifest['format']}")
        self.n_updates, self.num_steps, self.num_envs = (self.manifest[k] for k in ("n_updates", "num_steps", "num_envs"))
        if verify:
            for k, a in self.manifest["arrays"].items():
                if _sha256(os.path.join(path, k + ".npy")) != a["sha256"]:
                    raise ValueError(f"sha256 mismatch: {k}")
        self.arr = {k: np.load(os.path.join(path, k + ".npy"), mmap_mode="r") for k in FIELDS}

    def _decode(self, index):
        a = self.arr
        out = {p: decode_obs({k: np.asarray(a[f"{p}_{k}"][index]) for k in OBS_PARTS}) for p in ("obs", "nobs")}
        out.update(act=np.asarray(a["act"][index]).astype(np.int32), rew=np.array(a["rew"][index]), done=np.array(a["done"][index]))
        return out

    def rollout(self, u):
        """Rollout u as the trainer saw it: obs, nobs (T, N, 1345) float32; act int32, rew float32, done bool (T, N)."""
        return self._decode(u)

    def iter_chunks(self, updates=None, rows=4096):
        """Flat dicts of at most `rows` transitions, in (update, t, env) order over `updates` (default all)."""
        per = self.num_steps * self.num_envs
        ups = np.arange(self.n_updates) if updates is None else np.asarray(list(updates), np.int64)
        for s in range(0, len(ups) * per, rows):
            i = np.arange(s, min(s + rows, len(ups) * per))
            t, n = np.divmod(i % per, self.num_envs)
            yield self._decode((ups[i // per], t, n))

    def achievements_measurement_only(self, u):
        """bool (T, N, 22): true achievement vector before each step. For scoring only, never a model input."""
        return np.unpackbits(np.asarray(self.arr[MEASURE_ONLY][u]), axis=-1, count=NACH).astype(bool)
