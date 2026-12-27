"""Refuse a paper whose numbers are not traceable. Rules (exit 1 when one is broken):
  (a) no typed number in *.tex (outside generated/) or in the texts of numbers/*.json: decimals, 1,234 and 12\\%. Exempt are
      LaTeX lengths (0.9\\textwidth, 2.5cm, no space before the unit), arXiv ids and version numbers in \\texttt, and
      what numbers/allow.json lists with a reason
  (b) every \\dpXxx macro, generated table and figure used in the text exists
  (c) every source file is covered by a `pass` row of evidence/CONFORMANCE.md and by no `fail` row. A failing `cmp-*` or
      `pool-*` row is about a combination: it does not condemn its files, but no single macro may combine files of two of
      its sets, unless one passing row covers them all. Reruns of a reproduction check have no row; allow.json names them
  (d) generated/ equals a fresh build
  (e) every table and figure states its evidence level (enforced while building)
  (f) a macro takes its value from the arm that its name gives, and a label `Z0` to `Z4` stands on that arm: every
      selection names its `arm`; a macro name starts with `dp` + its selection (or dpWhyTab + the rest of it), and any other
      name is bound to a selection in numbers/arms.json
  (g) no typed integer or number word before "percent", "points" or "seeds", unless allow.json lists that phrase for the file
With --draft, (c) only warns.

    python3 scripts/paper/check_numbers.py [--draft]
"""
import argparse
import fnmatch
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_numbers as bn  # noqa: E402

TYPED = re.compile(r"(?<![\w.])(?:\d{1,3}(?:(?:,|\{,\}|\\,)\d{3})+(?:\.\d+)?"      # 1,254,358
                   r"|\d*(?:\.|\{\.\}|\{,\})\d+(?:[eE][-+]?\d+)?"                  # 49.33  .5  1.0e-3  49{,}33
                   r"|\d+[eE][-+]?\d+"                                            # 1e-3
                   r"|\d+(?=\s*\\?%))")                                           # 95\%
_WORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen"
         r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|half)")
_GAP = r"(?:\\[,;!]|\\ |[\s~${}-])"
# "61 percent", "forty-nine points", "ten fresh training seeds": at most two words between the number and the noun
COUNTED = re.compile(rf"(?<![\w.\\-])(?:\d+|{_WORD}(?:{_GAP}+(?:and{_GAP}+)?{_WORD})*){_GAP}+(?:(?!and\b|or\b|to\b)[a-z]+{_GAP}+){{0,2}}"
                     r"(?:percent|per\s+cent|(?:percentage\s+)?points?|seeds?)\b", re.I)
LENGTH = re.compile(r"(?<![\w.])\d*\.?\d+(?:(?:pt|cm|mm|in|em|ex|bp|pc)\b"
                    r"|\\(?:textwidth|linewidth|columnwidth|textheight|paperheight|paperwidth|baselineskip)\b)")
ARXIV = r"(?:arXiv:\s?)?\d{4}\.\d{4,5}(?:v\d+)?"
VERSION = r"(?:[A-Za-z][\w-]*==\d[\w.]*|v\d+(?:\.\d+)+|\d+\.\d+\.\d+[\w.]*|(?:Python|CUDA|Ubuntu|Debian|TeX Live) \d+(?:\.\d+)*)"
EXEMPT_TT = re.compile(rf"\s*(?:{ARXIV}|{VERSION})\s*\Z")
TEXTTT = re.compile(r"\\texttt\{([^{}]*)\}")
# Arguments that are names, not prose.
NAMES = re.compile(r"\\(?:label|ref|eqref|pageref|autoref|cite[a-z]*|input|include|includegraphics|url|bibliography)\*?"
                   r"(?:\[[^\]]*\])?\{[^{}]*\}")
MACRO = re.compile(r"\\(dp[A-Z][A-Za-z]*)")
SWALLOWED = re.compile(r"\\(dp[A-Z][A-Za-z]*)\s+(?=[A-Za-z0-9(])")


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!\\)((?:\\\\)*)%.*", r"\1", line) for line in text.split("\n"))


def load_allow(paper):
    path = paper / "numbers" / "allow.json"
    entries, problems = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else [], []
    for i, e in enumerate(entries):
        where = f"numbers/allow.json entry {i + 1}"
        if not str(e.get("reason") or "").strip():
            problems.append(f"{where}: no reason")
        if sum(k in e for k in ("text", "regex", "source")) != 1:
            problems.append(f"{where}: give exactly one of `text`, `regex` and `source`")
        elif "source" in e:
            if "/results/REPRO/" not in e["source"] or ".." in e["source"]:
                problems.append(f"{where}: a `source` exemption is only for the reruns under results/REPRO/")
        elif "text" in e and not e.get("file"):
            problems.append(f"{where}: a `text` exemption needs its `file`")
        elif "regex" in e and re.search(e["regex"], " 0.5 49.33 1,254,358 95\\% "):
            problems.append(f"{where}: regex {e['regex']!r} would exempt any plain number")
    return entries, problems


def typed_numbers(text, where, allow):
    """Typed numbers in `text` as '<where>:<line>: ...' problems."""
    text = strip_comments(text)
    text = NAMES.sub(lambda m: "\n" * m[0].count("\n"), text)
    text = TEXTTT.sub(lambda m: " " if EXEMPT_TT.match(m[1]) else m[0], text)
    text = LENGTH.sub(" ", text)
    for e in allow:
        if "source" not in e and e.get("file") in (None, where):
            text = text.replace(e["text"], " ") if "text" in e else re.sub(e["regex"], " ", text)
    return [f"{where}:{n}: typed number {m[0]!r}; define a macro in numbers/ (or allow.json with a reason)"
            for n, line in enumerate(text.split("\n"), 1) for m in TYPED.finditer(line)]


def typed_counts(text, where, allow):
    """Typed integers and number words before "percent", "points" or "seeds". An allow.json text must equal the whole phrase."""
    def norm(s):
        return re.sub(r"\s+", " ", s)
    text = NAMES.sub(lambda m: "\n" * m[0].count("\n"), strip_comments(text))
    known = {norm(e["text"]) for e in allow if "text" in e and e.get("file") == where}
    return [f"{where}:{text.count(chr(10), 0, m.start()) + 1}: typed count {norm(m[0])!r}; define a macro in numbers/ "
            "(or allow.json with a reason)" for m in COUNTED.finditer(text) if norm(m[0]) not in known]


def arm_problems(specs, paper):
    """Macros and labels whose name gives another arm than their selection (rule f)."""
    path = paper / "numbers" / "arms.json"
    bound = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    selections = {n: s for spec in specs.values() for n, s in (spec.get("selections") or {}).items()}
    z_arms = {m[1]: s.get("arm") for s in selections.values() if (m := re.search(r"/results/Z/(Z[0-4])__s", str(s.get("sources"))))}
    problems = [f"selection {n}: no `arm`" for n, s in sorted(selections.items()) if "arm" not in s]
    problems += [f"numbers/arms.json: unknown selection {n}" for n in sorted(set(bound) - set(selections))]
    for section, spec in specs.items():
        for m in spec.get("macros") or []:
            if "select" not in m:
                continue
            stem = re.sub(r"^WhyTab", "Why", m["name"][2:])
            prefix = max((n for n in selections if re.match(rf"{n}(?![a-z])", stem)), key=len, default=None)
            want = {prefix} if prefix else {n for n, patterns in bound.items() if any(fnmatch.fnmatchcase(m["name"], p) for p in patterns)}
            if want != {m["select"]}:
                named = ", ".join(sorted(want)) or "no selection"
                problems.append(f"numbers/{section}.json: \\{m['name']} takes {m['select']}, but its name gives {named} (see numbers/arms.json)")
        for item in (spec.get("tables") or []) + (spec.get("figures") or []):
            for part in ("rows", "columns", "series"):
                for x in item.get(part) or []:
                    ids = re.findall(r"\bZ[0-4]\b", x.get("label") or x.get("head") or "")
                    for z, name in zip(ids, (x.get("select"), x.get("select_b"))):
                        if name in selections and selections[name].get("arm") != z_arms.get(z):
                            problems.append(f"numbers/{section}.json: {item['name']}: label {z} stands on {name}, which is not arm {z_arms.get(z)}")
    return problems


def conformance(path, root):
    """(files with a pass row, {file: row id} with a fail row, problems, combinations) of evidence/CONFORMANCE.md.
    combinations: {"pass": [(row id, [files per glob])], "fail": [...]}, the failing ones only for `cmp-*` and `pool-*` rows."""
    header, ok, bad, problems, combos = None, set(), {}, [], {"pass": [], "fail": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        lower = [c.lower() for c in cells]
        if "result files" in lower and "verdict" in lower:
            header = lower
            continue
        if header is None or all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        row = dict(zip(header, cells))
        verdict = row.get("verdict", "").strip("*` ").lower()
        globs = re.findall(r"`([^`]+)`", row.get("result files", ""))
        if verdict not in ("pass", "fail") or not globs:
            problems.append(f"CONFORMANCE.md row {cells[0]!r}: needs globs in backticks and the verdict pass or fail")
            continue
        sets = [{f.replace("\\", "/") for f in glob.glob(g.strip(), root_dir=root, recursive=True)} for g in globs]
        combination = cells[0].startswith(("cmp-", "pool-"))
        if verdict == "pass" or combination:
            combos[verdict].append((cells[0], sets))
        for files in sets:
            if verdict == "pass":
                ok |= files
            elif not combination:
                bad.update(dict.fromkeys(files, cells[0]))
    return ok, bad, problems, combos


def combination_problems(sources, combos):
    """Macros that compute one number from files of two sets of a failing comparison or pool."""
    problems = []
    for kinds in sources.values():
        for name, e in kinds["macros"].items():
            files = set(e["files"])
            for row, sets in combos["fail"]:
                if sum(bool(files & s) for s in sets) > 1 and not any(files <= set().union(*p) for _, p in combos["pass"]):
                    problems.append(f"\\{name} combines files of the failing row {row} of evidence/CONFORMANCE.md")
    return problems


def source_problems(sources, paper, root, allow=()):
    path = paper / "evidence" / "CONFORMANCE.md"
    if not path.is_file():
        return [f"{path.relative_to(root) if path.is_relative_to(root) else path} does not exist: no source file has been "
                "checked for conformance yet. Only `make draft` can build the paper now."]
    ok, bad, problems, combos = conformance(path, root)
    problems += combination_problems(sources, combos)
    repro = {f.replace("\\", "/") for e in allow if "source" in e for f in glob.glob(e["source"], root_dir=root)}
    users = {}
    for kinds in sources.values():
        for kind, entries in kinds.items():
            for name, e in entries.items():
                for f in e["files"]:
                    if kind == "macros" and f in repro and name.startswith("dpDevRepro"):
                        continue
                    users.setdefault(f, []).append(name)
    for f, names in sorted(users.items()):
        if f in bad or f not in ok:
            why = f"has a `fail` row ({bad[f]})" if f in bad else "has no `pass` row"
            problems.append(f"{f} {why} in evidence/CONFORMANCE.md; used by {', '.join(names[:3])}"
                            + (f" and {len(names) - 3} more" if len(names) > 3 else ""))
    return problems


def check(root=bn.ROOT, paper=None):
    """(errors, conformance problems)"""
    root = Path(root)
    paper = Path(paper) if paper else root / bn.PAPER
    try:
        builder = bn.Builder(root, paper)
        built = builder.build()
    except (bn.SpecError, ValueError) as e:
        return [f"numbers/: {e}"], []
    allow, errors = load_allow(paper)
    if errors:
        return errors, []
    errors += bn.stale(built, paper / "generated")
    errors += arm_problems(builder.specs, paper)
    defined = set(re.findall(r"\\newcommand\{\\(dp\w+)\}", built["numbers.tex"]))
    sources = json.loads(built["sources.json"])
    figures = {n for s in sources.values() for n in s["figures"]}

    def text_rules(text, where):
        errors.extend(typed_numbers(text, where, allow))
        errors.extend(typed_counts(text, where, allow))
        clean = strip_comments(text)
        for name in sorted(set(MACRO.findall(clean)) - defined):
            errors.append(f"{where}: undefined macro \\{name}")
        for name in sorted(set(SWALLOWED.findall(clean))):
            errors.append(f"{where}: write \\{name}{{}} before a space (TeX swallows it)")
        return clean

    for path in sorted(paper.rglob("*.tex")):
        where = path.relative_to(paper).as_posix()
        if where.split("/")[0] in ("generated", "build", "evidence"):
            continue
        clean = text_rules(path.read_text(encoding="utf-8"), where)
        for t in re.findall(r"\\input\{generated/([^{}]+)\}", clean):
            if t not in built and t + ".tex" not in built:
                errors.append(f"{where}: \\input of unknown generated/{t}")
        for name in re.findall(r"\\includegraphics\*?(?:\[[^\]]*\])?\{(?:figures/)?([^{}]+?)(?:\.pdf)?\}", clean):
            if name not in figures:
                errors.append(f"{where}: figure {name} is not declared in numbers/")
            elif f"\\dpFacts{name}" not in clean:
                errors.append(f"{where}: the caption of figure {name} lacks \\dpFacts{name}{{}} (protocol, seeds, n, SE, evidence)")
    for section, spec in builder.specs.items():
        for item in (spec.get("tables") or []) + (spec.get("figures") or []):
            texts = [item.get(k) for k in ("caption", "label_head", "x_label", "y_label")]
            for part in ("rows", "columns", "series", "panels"):
                texts += [x.get(k) for x in item.get(part) or [] for k in ("label", "head")]
            text_rules("\n".join(t for t in texts if t), f"numbers/{section}.json")
    return errors, source_problems(sources, paper, root, allow)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draft", action="store_true", help="missing or failing conformance only warns")
    args = ap.parse_args()
    errors, conf = check()
    for p in errors + ([] if args.draft else conf):
        print(f"ERROR   {p}")
    for p in conf if args.draft else []:
        print(f"WARNING {p}")
    if errors or (conf and not args.draft):
        sys.exit("check_numbers: FAILED")
    print("check_numbers: ok" + (" (DRAFT)" if args.draft else ""))


if __name__ == "__main__":
    main()
