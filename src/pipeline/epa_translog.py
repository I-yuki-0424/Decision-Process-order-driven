"""Integer transition log of a Craftax-Classic symbolic policy run (TASK-20261223-046 E1). numpy only: no jax import.

One directory per seed: one .npy per field with leading axes (update, T, N), plus manifest.json (shapes, dtypes, sha256 of
every .npy file, caller's metadata). Each observation (1345 floats) is stored as
  *_block uint8 (63,)  block class of each of the 7 x 9 cells
  *_mob   uint8 (32,)  the 63 x 4 mob flags, bit packed
  *_inv   uint8 (12,)  inventory counts
  *_intr  uint8 (4,)   intrinsics counts
  *_tail  float32 (6,) direction one-hot (4), light level, sleeping: kept exact
for both `obs` (before the step) and `nobs` (returned by the step; where `done`, the first observation of the next episode),
plus act uint8, rew float32, done bool. The float32 of a count depends on how the backend compiles the renderer's `/ 10.0`
(PC CPU and GPU: float16(count) x float16(0.1), e.g. 7 -> 0.69970703), so the manifest stores the table `count_values`
(count -> float32), built from the data and one-to-one over the whole run. `encode_obs` refuses a second value for a count,
a value that is not about count / 10, and an observation that would not decode to the identical floats.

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
FORMAT = "epa_translog_v2"
NCOUNT = 256


def new_table():
    """count -> float32 observation value; NaN = count not seen."""
    return np.full(NCOUNT, np.nan, np.float32)


def decode_obs(parts, table):
    """dict of OBS_PARTS arrays with any leading axes, and the count table -> float32 (..., 1345)."""
    block = parts["block"]
    lead = block.shape[:-1]
    out = np.zeros(lead + (OBS_DIM,), np.float32)
    grid = out[..., :MAPD].reshape(lead + (NCELL, TILE))
    np.put_along_axis(grid, block[..., None].astype(np.intp), 1.0, -1)
    grid[..., NB:] = np.unpackbits(parts["mob"], axis=-1, count=NCELL * NM).reshape(lead + (NCELL, NM))
    out[..., MAPD:MAPD + NINV] = table[parts["inv"]]
    out[..., MAPD + NINV:MAPD + NINV + NINT] = table[parts["intr"]]
    out[..., -NTAIL:] = parts["tail"]
    return out


def _learn(table, counts, values):
    """Adds the (count, value) pairs to `table`. ValueError if a count would get two values."""
    pairs = np.unique(np.stack([counts.ravel().astype(np.uint64), values.ravel().view(np.uint32).astype(np.uint64)], 1), axis=0)
    for k, bits in pairs:
        v = np.array(bits, np.uint32).view(np.float32)[()]
        if not abs(float(v) * 10.0 - int(k)) <= 0.05:
            raise ValueError(f"inventory/intrinsics value {v!r} is not a count / 10")
        if np.isnan(table[k]):
            table[k] = v
        elif table[k] != v:
            raise ValueError(f"count {k} has two observed values: {table[k]!r} and {v!r}")


def encode_obs(obs, table):
    """float32 (..., 1345) -> dict of OBS_PARTS arrays; new counts are added to `table` (see new_table). Raises ValueError
    unless decode_obs gives back exactly `obs`."""
    obs = np.asarray(obs)
    if obs.dtype != np.float32 or obs.shape[-1] != OBS_DIM:
        raise ValueError(f"expected float32 (..., {OBS_DIM}), got {obs.dtype} {obs.shape}")
    lead = obs.shape[:-1]
    grid = obs[..., :MAPD].reshape(lead + (NCELL, TILE))
    count = lambda a, b: np.clip(np.rint(obs[..., a:b] * 10.0), 0, 255).astype(np.uint8)
    for a, b in ((MAPD, MAPD + NINV), (MAPD + NINV, MAPD + NINV + NINT)):
        _learn(table, count(a, b), np.ascontiguousarray(obs[..., a:b]))
    parts = dict(block=np.argmax(grid[..., :NB], -1).astype(np.uint8),
                 mob=np.packbits((grid[..., NB:] > 0.5).reshape(lead + (NCELL * NM,)), axis=-1),
                 inv=count(MAPD, MAPD + NINV), intr=count(MAPD + NINV, MAPD + NINV + NINT), tail=obs[..., -NTAIL:].copy())
    back = decode_obs(parts, table)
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
        self.table = new_table()

    def put(self, u, roll):
        """Rollout u: obs, nobs (T, N, 1345) float32; act, rew, done (T, N); ach (T, N, 22), the true vector before each step."""
        for p in ("obs", "nobs"):
            for k, v in encode_obs(roll[p], self.table).items():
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
                   num_envs=self.lead[2], arrays=arrays,
                   count_values={str(k): float(v) for k, v in enumerate(self.table) if not np.isnan(v)}, **meta)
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
        self.table = new_table()
        for k, v in self.manifest["count_values"].items():
            self.table[int(k)] = v
        if verify:
            for k, a in self.manifest["arrays"].items():
                if _sha256(os.path.join(path, k + ".npy")) != a["sha256"]:
                    raise ValueError(f"sha256 mismatch: {k}")
        self.arr = {k: np.load(os.path.join(path, k + ".npy"), mmap_mode="r") for k in FIELDS}

    def _decode(self, index):
        a = self.arr
        out = {p: decode_obs({k: np.asarray(a[f"{p}_{k}"][index]) for k in OBS_PARTS}, self.table) for p in ("obs", "nobs")}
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
