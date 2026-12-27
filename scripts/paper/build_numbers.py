"""Generate every number, table and figure-data file of the interim paper from the committed result files.

Reads   docs/Latex/phase1_interim/numbers/<section>.json   (format: numbers/README.md)
Writes  docs/Latex/phase1_interim/generated/{numbers.tex, tables/*.tex, figdata/*.json, sources.json}
Nothing is typed by hand: a value comes from a result file (scripts/result_schema.py), from the <references> or <gate>
elements of docs/core/MASTER_GUIDANCE.xml, or from two other macros (`derive`). Standard library only; the output is a
pure function of the inputs (no dates, no absolute paths), so it can be compared byte for byte.

    python3 scripts/paper/build_numbers.py          # write generated/
    python3 scripts/paper/build_numbers.py --check  # exit 1 if generated/ is stale
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from result_schema import load_result, validate  # noqa: E402

PAPER = "docs/Latex/phase1_interim"
GUIDANCE = "docs/core/MASTER_GUIDANCE.xml"
ADAPTER = "src/environment/craftax_env_adapter.py"
SOURCE_PREFIX = "docs/experiments/"
MACRO_RE = re.compile(r"dp[A-Z][A-Za-z]*\Z")
NAME_RE = re.compile(r"[A-Z][A-Za-z]*\Z")
GATE, TUNING, ORACLE = "gate block", "tuning seeds", "oracle upper-bound control"
EVIDENCE = (GATE, TUNING, ORACLE)
SPREAD = "mean, SE = sample SD / sqrt(n)"
FACTS = ("protocol", "seeds", "n", "statistic", "evidence")
# Files of one selection must agree on these; otherwise two configurations would be averaged.
UNIFORM = ("protocol", "role", "arm", "arm_key", "arm_kwargs", "config", "env_steps_total", "env_steps_auxiliary",
           "episode_limit", "observation", "params_total", "params_deployed")
SUFFIX = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9}
STATISTICS = ("mean", "se", "sd", "mean_minus_2se", "min", "max", "n", "mean_se", "at_seed", "at_position", "value", "seeds",
              "diff_paired_mean", "diff_paired_se", "diff_paired_mean_se", "diff_paired_mean_minus_2se")
SPEC_KEYS = {"name", "select", "select_b", "statistic", "field", "achievement", "format", "divide", "ref", "attr", "gate",
             "pattern", "derive", "seed", "position", "label", "head", "evidence", "note"}


class SpecError(ValueError):
    """A spec or a source file that must not reach the paper."""


# ---------------------------------------------------------------- formatting

def tex_escape(s):
    table = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(c, "\\" + c if c in "&%$#_{}" else c) for c in str(s))


def fmt(value, spec):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if spec:
            raise SpecError(f"format {spec!r} needs a number, got {value!r}")
        return tex_escape(value if isinstance(value, str) else json.dumps(value))
    if isinstance(value, float) and not math.isfinite(value):
        raise SpecError(f"non-finite value {value}")
    if not spec:
        if isinstance(value, float) and not value.is_integer():
            raise SpecError("a non-integer value needs a `format`")
        spec = "d"
    if spec[-1:] == "d":
        if float(value) != int(value):
            raise SpecError(f"integer format {spec!r} for {value}")
        value = int(value)
    text = format(value, spec)
    if not float(text.replace(",", "").rstrip("%")):
        text = text.lstrip("-")          # no "-0.00"
    return r"\ensuremath{-}" + text[1:] if text.startswith("-") else text


def number(text):
    """'4.0M' -> 4e6; used only when a quoted reference value is formatted or enters a derived number."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)([KMB]?)\s*", str(text))
    if not m:
        raise SpecError(f"reference value {text!r} is not a number")
    return float(m[1]) * SUFFIX[m[2]]


def parse_seeds(spec):
    """[172, 173], '172-181' or '1-3,7' -> sorted list of ints."""
    if isinstance(spec, str):
        out = []
        for part in spec.split(","):
            a, _, b = part.strip().partition("-")
            out += range(int(a), int(b or a) + 1)
    else:
        out = [int(s) for s in spec]
    if not out or len(set(out)) != len(out):
        raise SpecError(f"empty or duplicated seed list: {spec!r}")
    return sorted(out)


def seeds_text(seeds):
    runs = []
    for s in sorted(seeds):
        if runs and s == runs[-1][1] + 1:
            runs[-1][1] = s
        else:
            runs.append([s, s])
    return ", ".join(str(a) if a == b else f"{a}--{b}" for a, b in runs)


def dig(obj, path):
    for part in path.split("."):
        try:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise SpecError(f"field {path!r}: no {part!r}") from None
    return obj


# ---------------------------------------------------------------- sources

def tree_size(result):
    """Size record of a tree-ensemble predictor (E1 arms X0 and X1), else None."""
    return (result.get("predictor") or {}).get("size_last_refit")


class Selection:
    """The per-seed rows of one arm: `files`, `seeds`, `rows` (seed -> per_seed row), `head` (first file)."""

    def __init__(self, name, spec, root):
        self.name = name
        unknown = set(spec) - {"sources", "arm", "where", "seeds", "seeds_subset_reason"}
        if unknown:
            raise SpecError(f"selection {name}: unknown keys {sorted(unknown)}")
        patterns = [spec["sources"]] if isinstance(spec.get("sources"), str) else spec.get("sources") or []
        if not patterns or "seeds" not in spec:
            raise SpecError(f"selection {name}: `sources` and `seeds` are required")
        paths = set()
        for p in patterns:
            if not p.startswith(SOURCE_PREFIX) or ".." in p:
                raise SpecError(f"selection {name}: {p} is not under {SOURCE_PREFIX} (use the plain copy, not output/)")
            hits = glob.glob(p, root_dir=root, recursive=True)
            if not hits:
                raise SpecError(f"selection {name}: no file matches {p}")
            paths.update(h.replace(os.sep, "/") for h in hits if h.endswith(".json"))
        where = dict(spec.get("where") or {})
        if "arm" in spec:
            where["arm"] = spec["arm"]
        self.files, self.rows, self.head = [], {}, None
        for path in sorted(paths):
            r = load_result(os.path.join(root, path))
            if r["kind"] == "lfs_pointer":
                raise SpecError(f"{path}: un-smudged LFS pointer")
            missing = validate(r)
            if missing:
                raise SpecError(f"{path}: refused, schema fields missing: {', '.join(missing)}")
            if r["kind"] != "run":
                raise SpecError(f"{path}: refused, not a run ({r['kind']})")
            if any(dig(r, k) != v for k, v in where.items()):
                continue
            if self.head is None:
                self.head = r
            for k in UNIFORM:
                if k == "params_total" and tree_size(r) and tree_size(self.head):
                    continue             # fitted trees: the size follows the data of the seed, not the configuration
                if r[k] != self.head[k]:
                    raise SpecError(f"selection {name}: {path} differs from {self.files[0]} in `{k}`; narrow it with `where`")
            self.files.append(path)
            for row in r["per_seed"]:
                if row["seed"] in self.rows:
                    raise SpecError(f"selection {name}: seed {row['seed']} occurs twice ({path})")
                self.rows[row["seed"]] = row
        want = parse_seeds(spec["seeds"])
        lost = [s for s in want if s not in self.rows]
        if lost:
            raise SpecError(f"selection {name}: incomplete seed block, missing seeds {seeds_text(lost)}")
        extra = [s for s in self.rows if s not in want]
        if extra and not spec.get("seeds_subset_reason"):
            raise SpecError(f"selection {name}: files hold seeds {seeds_text(extra)} that `seeds` leaves out "
                            "(add them, or give `seeds_subset_reason`)")
        self.seeds = want
        self.rows = {s: self.rows[s] for s in want}

    def column(self, field):
        out = []
        for s in self.seeds:
            v = dig(self.rows[s], field)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise SpecError(f"selection {self.name}: seed {s}, field {field}: {v!r} is not a finite number")
            out.append(v)
        return out


def mean(x):
    return math.fsum(x) / len(x)


def stderr(x):
    if len(x) < 2:
        raise SpecError("an SE needs at least two seeds")
    return statistics.stdev(x) / math.sqrt(len(x))


def evidence_fits(evidence, head):
    """The stated level must agree with what the file says about itself. role `replication` fits gate or tuning."""
    oracle = str(head["protocol"]).startswith("oracle")
    if oracle or evidence == ORACLE:
        return oracle and evidence == ORACLE
    return head["role"] == "replication" or (evidence == GATE) == (head["role"] == "final")


class Value:
    def __init__(self, text, raw=None, files=(), selections=(), refs=()):
        self.text, self.raw = text, raw
        self.files, self.selections, self.refs = sorted(set(files)), list(selections), sorted(set(refs))


# ---------------------------------------------------------------- builder

class Builder:
    def __init__(self, root=ROOT, paper=None):
        self.root = Path(root)
        self.paper = Path(paper) if paper else self.root / PAPER
        tree = ET.parse(self.root / GUIDANCE).getroot()
        block = tree.find(".//references")
        self.refs = {e.get("id"): e for e in block if e.tag in ("ref", "derived")}
        self.gates = {e.get("id"): re.sub(r"\s+", " ", e.text or "").strip() for e in tree.iter("gate")}
        self.achievements = self._achievement_names()
        self.specs = {}
        for path in sorted((self.paper / "numbers").glob("*.json")):
            if path.name in ("allow.json", "arms.json"):
                continue
            spec = json.loads(path.read_text(encoding="utf-8"))
            unknown = set(spec) - {"selections", "macros", "tables", "figures"}
            if unknown:
                raise SpecError(f"numbers/{path.name}: unknown keys {sorted(unknown)}")
            self.specs[path.stem] = spec
        self.selection_specs, self._selections = {}, {}
        self.macro_specs, self._macros, self._open = {}, {}, []
        names = set()
        for section, spec in self.specs.items():
            for name, s in (spec.get("selections") or {}).items():
                self._unique(self.selection_specs, name, section)
                self.selection_specs[name] = s
            for m in spec.get("macros") or []:
                name = str(m.get("name"))
                if not MACRO_RE.match(name) or name.startswith("dpFacts"):
                    raise SpecError(f"{section}: macro name {name!r} must be `dp` + CamelCase letters, not dpFacts*")
                self._unique(self.macro_specs, name, section)
                self.macro_specs[name] = m
            for t in (spec.get("tables") or []) + (spec.get("figures") or []):
                name = str(t.get("name"))
                if not NAME_RE.match(name) or name in names:
                    raise SpecError(f"{section}: table/figure name {name!r} must be CamelCase letters and unique")
                names.add(name)

    @staticmethod
    def _unique(seen, name, section):
        if name in seen:
            raise SpecError(f"{section}: {name} is defined twice")

    def _achievement_names(self):
        for node in ast.parse((self.root / ADAPTER).read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ACHIEVEMENT_NAMES":
                return ast.literal_eval(node.value)
        raise SpecError(f"ACHIEVEMENT_NAMES not found in {ADAPTER}")

    def selection(self, name):
        if name not in self._selections:
            if name not in self.selection_specs:
                raise SpecError(f"unknown selection {name!r}")
            self._selections[name] = Selection(name, self.selection_specs[name], self.root)
        return self._selections[name]

    def field(self, spec):
        if "achievement" in spec:
            if spec["achievement"] not in self.achievements:
                raise SpecError(f"unknown achievement {spec['achievement']!r}")
            return f"achievement_rates_pct.{self.achievements.index(spec['achievement'])}"
        if not spec.get("field"):
            raise SpecError("`field` (or `achievement`) is required")
        return spec["field"]

    def macro(self, name):
        if name not in self._macros:
            if name not in self.macro_specs:
                raise SpecError(f"unknown macro {name!r}")
            if name in self._open:
                raise SpecError("circular `derive`: " + " -> ".join(self._open + [name]))
            self._open.append(name)
            try:
                self._macros[name] = self.value(self.macro_specs[name])
            except SpecError as e:
                raise SpecError(f"{name}: {e}") from None
            finally:
                self._open.pop()
        return self._macros[name]

    def value(self, spec):
        unknown = set(spec) - SPEC_KEYS
        if unknown:
            raise SpecError(f"unknown keys {sorted(unknown)}")
        kinds = [k for k in ("select", "ref", "gate", "derive") if k in spec]
        if len(kinds) != 1:
            raise SpecError("exactly one of `select`, `ref`, `gate`, `derive` is required")
        return getattr(self, "_from_" + kinds[0])(spec)

    def _quoted(self, text, spec, source):
        """A value quoted from the guidance: verbatim unless a `format` is given."""
        if spec.get("format") or spec.get("divide"):
            raw = number(text) / spec.get("divide", 1)
            return Value(fmt(raw, spec.get("format")), raw, refs=[source])
        return Value(tex_escape(text), text, refs=[source])

    def _from_ref(self, spec):
        e = self.refs.get(spec["ref"])
        if e is None:
            raise SpecError(f"no reference {spec['ref']!r} in {GUIDANCE}")
        text = e.get(spec.get("attr") or "")
        if text is None:
            raise SpecError(f"reference {spec['ref']} has no attribute {spec.get('attr')!r}")
        return self._quoted(text, spec, spec["ref"])

    def _from_gate(self, spec):
        if spec["gate"] not in self.gates:
            raise SpecError(f"no gate {spec['gate']!r} in {GUIDANCE}")
        found = re.findall(spec.get("pattern") or "(?!)", self.gates[spec["gate"]])
        if len(found) != 1 or not isinstance(found[0], str):
            raise SpecError(f"`pattern` must have one group and match gate {spec['gate']} once, got {found}")
        return self._quoted(found[0], spec, "gate " + spec["gate"])

    def _from_derive(self, spec):
        d = spec["derive"]
        args = [self.macro(a) for a in d.get("args", [])]
        if d.get("op") not in ("sub", "div") or len(args) != 2:
            raise SpecError("`derive` is {op: sub|div, args: [macro, macro]}")
        a, b = (x.raw if isinstance(x.raw, (int, float)) else number(x.raw) for x in args)
        raw = (a - b if d["op"] == "sub" else a / b) / spec.get("divide", 1)
        return Value(fmt(raw, spec.get("format")), raw, args[0].files + args[1].files,
                     args[0].selections + args[1].selections, args[0].refs + args[1].refs)

    def _from_select(self, spec):
        spec = dict(spec)
        shorthand = spec.get("statistic")
        if shorthand == "params":
            spec.update(statistic="value", field=spec.get("field", "params_total"), format=spec.get("format", ",d"))
        elif shorthand == "wall_time":
            spec.update(statistic="mean", field=spec.get("field", "wall_seconds"))
        elif shorthand == "rate":
            spec.update(statistic="mean")
        stat, sel = spec.get("statistic"), self.selection(spec["select"])
        if stat not in STATISTICS:
            raise SpecError(f"unknown statistic {stat!r}")
        paired = stat.startswith("diff_paired")
        if paired != ("select_b" in spec):
            raise SpecError("`select_b` goes with the diff_paired_* statistics")
        used, f, scale = [sel], spec.get("format"), spec.get("divide", 1)

        def done(text, raw=None):
            return Value(text, raw, [p for s in used for p in s.files], used)

        if stat == "n":
            return done(fmt(len(sel.seeds), f), len(sel.seeds))
        if stat == "seeds":
            return done(seeds_text(sel.seeds))
        if stat == "value":
            field = self.field(spec)
            if field.startswith("per_seed."):
                found = [dig(sel.rows[s], field[len("per_seed."):]) for s in sel.seeds]
            else:
                found = [dig(load_result(self.root / p), field) for p in sel.files]
            if any(v != found[0] for v in found):
                raise SpecError(f"field {field!r} is not the same in all files of {sel.name}")
            raw = found[0]
            if scale != 1:
                raw = raw / scale
            return done(fmt(raw, f), raw)
        x = sel.column(self.field(spec))
        if stat == "at_seed":
            if spec.get("seed") not in sel.seeds:
                raise SpecError(f"seed {spec.get('seed')!r} is not in {sel.name}")
            raw = x[sel.seeds.index(spec["seed"])] / scale
            return done(fmt(raw, f), raw)
        if stat == "at_position":            # k-th seed in ascending order: per-seed tables whose rows have different seeds
            k = spec.get("position")
            if not isinstance(k, int) or k < 1:
                raise SpecError("`at_position` needs `position` >= 1")
            return done(fmt(x[k - 1] / scale, f), x[k - 1] / scale) if k <= len(x) else done("--")
        if paired:
            other = self.selection(spec["select_b"])
            if other.seeds != sel.seeds:
                raise SpecError(f"paired difference: {sel.name} and {other.name} have different seeds")
            used.append(other)
            x = [a - b for a, b in zip(x, other.column(self.field(spec)))]
            stat = stat[len("diff_paired_"):]
        x = [v / scale for v in x]
        if stat == "mean_se":
            return done(fmt(mean(x), f) + r" $\pm$ " + fmt(stderr(x), f))
        raw = {"mean": mean, "se": stderr, "sd": statistics.stdev, "min": min, "max": max,
               "mean_minus_2se": lambda v: mean(v) - 2 * stderr(v)}[stat](x)
        return done(fmt(raw, f), raw)

    # ------------------------------------------------------------ facts, tables, figures

    def facts(self, item, uses):
        """Check the declared caption facts against the files; return the caption sentence. uses: [(evidence, Value)]."""
        facts = item.get("facts") or {}
        absent = [k for k in FACTS if not facts.get(k)]
        if absent:
            what = "no evidence level" if absent == ["evidence"] else "missing caption facts: " + ", ".join(absent)
            raise SpecError(what)
        if facts["statistic"] != SPREAD:
            raise SpecError(f"facts.statistic must be {SPREAD!r}")
        protocols, seeds, ns, levels = set(), set(), set(), []
        for level, value in uses:
            level = level or facts["evidence"]
            if level not in EVIDENCE:
                raise SpecError(f"evidence level {level!r} is not one of {EVIDENCE}")
            for s in value.selections:
                if not evidence_fits(level, s.head):
                    raise SpecError(f"evidence level {level!r} does not fit {s.name} "
                                    f"(protocol {s.head['protocol']}, role {s.head['role']})")
                protocols.add(s.head["protocol"])
                seeds.update(s.seeds)
                ns.add(len(s.seeds))
                levels += [level] if level not in levels else []
        if facts["evidence"] not in EVIDENCE or (levels and facts["evidence"] not in levels):
            raise SpecError(f"facts.evidence {facts['evidence']!r}: the rows carry {levels}")

        def aslist(v):
            return v if isinstance(v, list) else [v]
        for key, declared, found in (("protocol", set(aslist(facts["protocol"])), protocols),
                                     ("seeds", set(parse_seeds(facts["seeds"])), seeds), ("n", set(aslist(facts["n"])), ns)):
            if declared != found:
                raise SpecError(f"facts.{key} says {sorted(declared)}, the files say {sorted(found)}")
        refs = sorted({r for _, v in uses for r in v.refs})
        text = (f"Protocol {tex_escape(', '.join(sorted(protocols)))}; training seeds {seeds_text(seeds)}; "
                f"$n = {', '.join(map(str, sorted(ns)))}$ seeds per arm; mean and SE (sample SD$/\\sqrt{{n}}$); "
                f"evidence level: {', '.join(levels)}.")
        if refs:
            text += " Quoted values: " + ", ".join(self.ref_label(r) for r in refs) + "."
        return text

    def ref_label(self, ref):
        """Source id with its caveat ids (roadmap rule P12)."""
        caveat = self.refs[ref].get("caveat") if ref in self.refs else None
        return tex_escape(ref) + (f" (caveat {tex_escape(caveat)})" if caveat else "")

    def table(self, t):
        self._keys(t, {"name", "caption", "facts", "columns", "rows", "rows_from", "select", "label_head", "note"})
        rows = t.get("rows") or []
        if t.get("rows_from") == "achievements":
            rows = [{"label": tex_escape(n.replace("_", " ")), "achievement": n} for n in self.achievements]
        elif t.get("rows_from") == "seeds":
            rows = [{"label": str(s), "seed": s} for s in self.selection(t["select"]).seeds]
        columns = t.get("columns") or []
        if not rows or not columns or not t.get("caption"):
            raise SpecError("`caption`, `columns` and `rows` (or `rows_from`) are required")
        uses, body, per_row = [], [], []
        for row in rows:
            cells, mine = [], []
            for col in columns:
                if "ref" in row:
                    cell = self._ref_cell(row, col)
                else:
                    spec = {**col, **row}
                    if t.get("rows_from") == "seeds":
                        spec.setdefault("select", t["select"])
                    cell = self.value({k: v for k, v in spec.items() if k not in ("attr", "head", "label")})
                cells.append(cell.text)
                mine.append((row.get("evidence"), cell))
            uses += mine
            sel = {s.name: s for _, v in mine for s in v.selections}
            per_row.append((seeds_text({x for s in sel.values() for x in s.seeds}) if sel else "--",
                            (row.get("evidence") or (t.get("facts") or {}).get("evidence", "")) if sel else "quoted"))
            body.append([row["label"]] + cells)
        facts = self.facts(t, uses)
        heads = [t.get("label_head", "")] + [c.get("head", "") for c in columns]
        # Rows from different seed blocks or evidence levels say so in the table itself.
        for i, head in enumerate(("Seeds", "Evidence")):
            if len({p[i] for p in per_row} - {"--", "quoted"}) > 1:
                heads.append(head)
                body = [b + [p[i]] for b, p in zip(body, per_row)]
        lines = ["% Generated by scripts/paper/build_numbers.py; do not edit.", r"\begin{table}[htbp]", r"\centering\small",
                 rf"\caption{{{t['caption']} {facts}}}", rf"\label{{tab:{t['name']}}}",
                 rf"\begin{{tabular}}{{@{{}}l{'r' * (len(heads) - 1)}@{{}}}}", r"\toprule",
                 " & ".join(heads) + r" \\", r"\midrule"]
        lines += [" & ".join(b) + r" \\" for b in body] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines) + "\n", facts, [v for _, v in uses]

    def _ref_cell(self, row, col):
        attr = col.get("attr")
        if not attr or self.refs.get(row["ref"]) is None or self.refs[row["ref"]].get(attr) is None:
            if row["ref"] not in self.refs:
                raise SpecError(f"no reference {row['ref']!r} in {GUIDANCE}")
            return Value("--", refs=[row["ref"]])
        cell = self._from_ref({"ref": row["ref"], "attr": attr})
        se = self.refs[row["ref"]].get(attr.replace("_pct", "_se"))
        if str(col.get("statistic", "")).endswith("mean_se") and se:
            cell.text += r" $\pm$ " + tex_escape(se)
        return cell

    @staticmethod
    def _keys(item, known):
        if set(item) - known:
            raise SpecError(f"unknown keys {sorted(set(item) - known)}")

    def figure(self, f):
        """figdata of one figure. kinds: seed_points, curve, achievements (drawn by make_figures.py)."""
        self._keys(f, {"name", "kind", "facts", "series", "panels", "field", "x_label", "y_label", "x_max", "note"})
        kind, series, uses, refs = f.get("kind"), f.get("series") or [], [], []
        if not series:
            raise SpecError("`series` is required")

        def r6(v):
            return round(float(v), 6)

        def column(s, field):
            sel = self.selection(s["select"])
            uses.append((s.get("evidence"), Value("", files=sel.files, selections=[sel])))
            return sel, sel.column(field)

        out = {"name": f["name"], "kind": kind}
        if kind == "seed_points":
            out["panels"] = []
            for p in f.get("panels") or []:
                panel = {"label": p["label"], "series": [], "references": []}
                for s in series:
                    sel, x = column(s, p["field"])
                    panel["series"].append({"label": s["label"], "seeds": sel.seeds, "values": [r6(v) for v in x],
                                            "mean": r6(mean(x)), "se": r6(stderr(x))})
                for ref in p.get("references") or []:
                    v = self._from_ref(ref)
                    refs.append(v)
                    panel["references"].append({"label": ref["ref"], "value": number(v.raw)})
                out["panels"].append(panel)
        elif kind == "curve":
            out.update(x_label=f["x_label"], y_label=f["y_label"], series=[])
            for s in series:
                points = len(dig(self.selection(s["select"]).rows[self.selection(s["select"]).seeds[0]], f["field"]))
                cols = [column(s, f"{f['field']}.{i}")[1] for i in range(points)]
                step = f.get("x_max", points) / points
                out["series"].append({"label": s["label"], "x": [r6(step * (i + 1)) for i in range(points)],
                                      "mean": [r6(mean(c)) for c in cols], "se": [r6(stderr(c)) for c in cols]})
        elif kind == "achievements":
            out.update(labels=[n.replace("_", " ") for n in self.achievements], series=[])
            for s in series:
                cols = [column(s, f"achievement_rates_pct.{i}")[1] for i in range(len(self.achievements))]
                out["series"].append({"label": s["label"], "mean": [r6(mean(c)) for c in cols], "se": [r6(stderr(c)) for c in cols]})
        else:
            raise SpecError(f"unknown figure kind {kind!r}")
        facts = self.facts(f, uses + [(None, v) for v in refs])
        return json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n", facts, [v for _, v in uses] + refs

    # ------------------------------------------------------------ output

    def build(self):
        """{path relative to generated/: text}"""
        out, sources = {}, {}
        tex = ["% Generated by scripts/paper/build_numbers.py from numbers/*.json; do not edit."]
        for section, spec in self.specs.items():
            tex.append(f"% --- {section}")
            src = sources[section] = {"macros": {}, "tables": {}, "figures": {}}
            for m in spec.get("macros") or []:
                v = self.macro(m["name"])
                tex.append(rf"\newcommand{{\{m['name']}}}{{{v.text}}}")
                src["macros"][m["name"]] = self._source([v])
            for kind, make, target in (("tables", self.table, "tables/{}.tex"), ("figures", self.figure, "figdata/{}.json")):
                for item in spec.get(kind) or []:
                    try:
                        text, facts, values = make(item)
                    except SpecError as e:
                        raise SpecError(f"{section}: {kind[:-1]} {item['name']}: {e}") from None
                    except KeyError as e:
                        raise SpecError(f"{section}: {kind[:-1]} {item['name']}: missing key {e}") from None
                    out[target.format(item["name"])] = text
                    tex.append(rf"\newcommand{{\dpFacts{item['name']}}}{{{facts}}}")
                    src[kind][item["name"]] = self._source(values)
            tex.append(f"% --- end {section}")
        out["numbers.tex"] = "\n".join(tex) + "\n"
        out["sources.json"] = self._dump(sources)
        return out

    @staticmethod
    def _source(values):
        entry = {"files": sorted({f for v in values for f in v.files})}
        refs = sorted({r for v in values for r in v.refs})
        if refs:
            entry["quoted"] = [f"{GUIDANCE}#{r}" for r in refs]
        return entry

    @staticmethod
    def _dump(sources):
        """One line per macro, so that parallel edits of different sections merge."""
        blocks = []
        for section, kinds in sources.items():
            parts = []
            for kind, entries in kinds.items():
                rows = ",\n".join(f"   {json.dumps(n)}: {json.dumps(e)}" for n, e in entries.items())
                parts.append(f"  {json.dumps(kind)}: {{" + (f"\n{rows}\n  }}" if rows else "}"))
            blocks.append(f" {json.dumps(section)}: {{\n" + ",\n".join(parts) + "\n }")
        return "{\n" + ",\n".join(blocks) + "\n}\n"


def stale(built, generated):
    """Problems of the committed generated/ directory against freshly built content."""
    generated = Path(generated)
    problems = []
    for rel, text in sorted(built.items()):
        path = generated / rel
        if not path.is_file():
            problems.append(f"generated/{rel} is missing")
        elif path.read_bytes() != text.encode("utf-8"):
            problems.append(f"generated/{rel} is stale")
    have = {p.relative_to(generated).as_posix() for p in generated.rglob("*") if p.is_file()} if generated.is_dir() else set()
    return problems + [f"generated/{rel} is no longer produced by any spec" for rel in sorted(have - set(built))]


def write(built, generated):
    generated = Path(generated)
    for p in (list(generated.rglob("*")) if generated.is_dir() else []):
        if p.is_file() and p.relative_to(generated).as_posix() not in built:
            p.unlink()
    for rel, text in built.items():
        path = generated / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing")
    args = ap.parse_args()
    try:
        b = Builder()
        built = b.build()
    except (SpecError, ValueError) as e:
        sys.exit(f"build_numbers: {e}")
    if args.check:
        problems = stale(built, b.paper / "generated")
        if problems:
            sys.exit("build_numbers: " + "\n".join(problems) + "\nrun: python3 scripts/paper/build_numbers.py")
    else:
        write(built, b.paper / "generated")
    print(f"build_numbers: {len(built)} files {'up to date' if args.check else 'written'}")


if __name__ == "__main__":
    main()
