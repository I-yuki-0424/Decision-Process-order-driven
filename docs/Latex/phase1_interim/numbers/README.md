# Numbers of the interim paper

One file per section, `numbers/<section>.json`; `references.json` holds quoted values, `allow.json` the exemptions,
`arms.json` the macro names that do not begin with their selection.
After editing a spec run `python3 scripts/paper/build_numbers.py` and commit the changed files of `generated/` with it.
Edit only the two files of your section (`sections/<section>.tex`, `numbers/<section>.json`); after a merge conflict in
`generated/` rerun the command. `make -C docs/Latex/phase1_interim draft` builds `phase1_interim_draft.pdf`.
Worked example: `03_gates` (macros, table, figure).

## Selections

```json
"J_LP": {"sources": "docs/experiments/<exp>/results/<block>/G_lp1__s*.json", "arm": "...", "where": {"config.rew_small": 1.0}, "seeds": "172-181"}
```

`sources`: glob or list of globs from the repo root, only plain copies under `docs/experiments/`. `arm` and `where` (nested
field path -> value) filter; `seeds` is the complete block. Refused: a file whose `validate()` fails, a missing or doubled seed,
seeds in the files that `seeds` leaves out (unless `seeds_subset_reason` says why), and files that differ in configuration.
Names are shared by all sections and must be unique, so start them with something of your section.

## Macros

`{"name": "dpGatesJGruRewardMean", ...}`: `dp` + CamelCase, letters only; use it as `\dpGatesJGruRewardMean{}` (the braces keep
the following space). Exactly one value source:

| key | value |
|---|---|
| `select` + `statistic` | see below; `field` is a path in the `per_seed` row, `achievement` a name such as `eat_plant` |
| `ref` + `attr` | attribute of a `<ref>` in `docs/core/MASTER_GUIDANCE.xml`; name the source id and its caveats in the text (rule P12) |
| `gate` + `pattern` | regex with one group over the text of a `<gate>` |
| `derive` | `{"op": "sub" or "div", "args": [macro, macro]}`, computed from unrounded values |

Statistics: `mean`, `se` (sample SD / sqrt n), `sd`, `mean_minus_2se`, `min`, `max`, `n`, `seeds`, `mean_se`, `at_seed` (+ `seed`),
`at_position` (+ `position` k: the k-th seed in ascending order, `--` beyond the last; for per-seed tables whose rows have different seeds),
`rate` (+ `achievement`), `params` (`params_total`, or `field`), `wall_time` (mean `wall_seconds`), `value` (field of the file, or
`per_seed.<path>`; must agree in all files: hyperparameters such as `config.lr`), and `diff_paired_mean`, `_se`, `_mean_se`,
`_mean_minus_2se` (`select` minus `select_b` by seed). `format` is a Python format (`.2f`, `,d`, `g`); `divide` rescales
(seconds to minutes: 60).

### Names and arms

`check_numbers.py` binds a name to its arm. Every selection states its `arm`. A macro takes its value (`select`) from the selection its name begins with
(`dpGatesZTwoRewardMean`: `GatesZTwo`; `dpWhyTabXxx` counts as `dpWhyXxx`); any other name needs a pattern under its selection in `arms.json`. A row, column or
series label with `Z0` to `Z4` must stand on the arm of that block Z agent.

Limits, to be checked by reading: the baseline `select_b` of a macro, labels without a block Z id, two configurations with the same `arm` string (for example two
learning rates), and a selection whose name, arm and sources are all changed together.

## Tables and figures

Both need `facts`: `protocol`, `seeds`, `n`, `statistic` (always `mean, SE = sample SD / sqrt(n)`) and `evidence` (`gate block`,
`tuning seeds` or `oracle upper-bound control`). They are compared with the files and printed in the caption. A row may set its
own `evidence`; then the table gets a column for it.

- Table: `columns` (`head` + macro keys; `attr` for quoted rows) x `rows` (`label` + `select`, or `label` + `ref`), or
  `"rows_from": "achievements"` (columns carry `select`) or `"rows_from": "seeds"` with a table-level `select`, `statistic: at_seed`.
  Column and row keys are merged into one macro spec. Use: `\input{generated/tables/<Name>}`, label `tab:<Name>`.
- Figure: `kind` is `seed_points` (`series`, `panels` with `field` and `references`), `curve` (`series`, `field` of an array,
  `x_label`, `y_label`, `x_max`) or `achievements` (`series`); at most three series for the last two. Use:
  `\includegraphics{figures/<Name>.pdf}` with `\dpFacts<Name>{}` in the caption.

## Typed numbers

`check_numbers.py` rejects typed decimals, `1,234`, `1e-3` and `12\%` in the text and in spec labels. Free: LaTeX lengths without
a space before the unit, `\texttt{2502.01591}`, `\texttt{v0.4}`, `\texttt{jax==0.4.30}`. Everything else needs an entry in
`allow.json`: `{"text": "...", "file": "sections/02_methods.tex", "reason": "..."}` or `{"regex": "...", "reason": "..."}`.

An integer or number word before "percent", "points" or "seeds" (at most two words between) is rejected too; here the `text` of an exemption must equal the
whole phrase in the message and holds for that file only. An exempted phrase passes wherever it stands in the file, and integers before other words ("runs",
"arms") are not reported: check both by reading.

## Conformance

`evidence/CONFORMANCE.md`: Markdown table `id | result files | role | evidence level | verdict | failing item or note`, globs in
backticks, verdict `pass` or `fail`. A source file needs a `pass` row and no `fail` row. A failing `cmp-*` or `pool-*`
row does not condemn its files; it forbids a macro that combines two of its file sets (unless one `pass` row covers them all).
Reruns of a reproduction check are not results and have no row: `{"source": "<glob under results/REPRO/>", "reason": "..."}` in
`allow.json` admits them for macros named `dpDevRepro*` only. Without the file only `make draft` works.
