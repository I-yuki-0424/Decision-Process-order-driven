"""Refuse a paper whose numbers are not traceable. Rules (exit 1 when one is broken):
  (a) no typed number in *.tex (outside generated/) or in the texts of numbers/*.json: decimals, 1,234 and 12\\%. Exempt are
      LaTeX lengths (0.9\\textwidth, 2.5cm, no space before the unit), arXiv ids and version numbers in \\texttt, and
      what numbers/allow.json lists with a reason
  (b) every \\dpXxx macro, generated table and figure used in the text exists
  (c) every source file is covered by a `pass` row of evidence/CONFORMANCE.md
  (d) generated/ equals a fresh build
  (e) every table and figure states its evidence level (enforced while building)
With --draft, (c) only warns.

    python3 scripts/paper/check_numbers.py [--draft]
"""
import argparse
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
        if ("text" in e) == ("regex" in e):
            problems.append(f"{where}: give either `text` or `regex`")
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
        if e.get("file") in (None, where):
            text = text.replace(e["text"], " ") if "text" in e else re.sub(e["regex"], " ", text)
    return [f"{where}:{n}: typed number {m[0]!r}; define a macro in numbers/ (or allow.json with a reason)"
            for n, line in enumerate(text.split("\n"), 1) for m in TYPED.finditer(line)]


def conformance(path, root):
    """(files with a pass row, {file: row id} with a fail row, problems) of evidence/CONFORMANCE.md."""
    header, ok, bad, problems = None, set(), {}, []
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
        for g in globs:
            files = {f.replace("\\", "/") for f in glob.glob(g.strip(), root_dir=root, recursive=True)}
            if verdict == "pass":
                ok |= files
            else:
                bad.update(dict.fromkeys(files, cells[0]))
    return ok, bad, problems


def source_problems(sources, paper, root):
    path = paper / "evidence" / "CONFORMANCE.md"
    if not path.is_file():
        return [f"{path.relative_to(root) if path.is_relative_to(root) else path} does not exist: no source file has been "
                "checked for conformance yet. Only `make draft` can build the paper now."]
    ok, bad, problems = conformance(path, root)
    users = {}
    for kinds in sources.values():
        for kind, entries in kinds.items():
            for name, e in entries.items():
                for f in e["files"]:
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
    defined = set(re.findall(r"\\newcommand\{\\(dp\w+)\}", built["numbers.tex"]))
    sources = json.loads(built["sources.json"])
    figures = {n for s in sources.values() for n in s["figures"]}

    def text_rules(text, where):
        errors.extend(typed_numbers(text, where, allow))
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
    return errors, source_problems(sources, paper, root)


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
