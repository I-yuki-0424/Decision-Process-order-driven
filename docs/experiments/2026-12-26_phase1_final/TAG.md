# Tag `phase1-interim-v1`

| item | value |
|---|---|
| tag | `phase1-interim-v1` (annotated; tag object `78d357124aea9121f3bceb7eb7500e455ce47887`) |
| commit | `147a09a90309338010255722a3e496227000517b` (merge of PR #96, `t048/conformance-repro`; tip of `origin/main` at tagging) |
| date | 2026-12-27 13:59:03 +0900 |
| message | Interim report of Phase 1 (docs/Latex/phase1_interim/phase1_interim.pdf). Block Z: G1.0 and G1.1 relations met, G1.2 not met. |
| PDF SHA-256 | `fa3e4a30b0095a418370ad97ecf42ecdc6103cd171d16fe169776838a5abf646` |

This file was added after the tag, so it is not in the tagged commit.

The tag states measured relations only. Closing G1.1, the admissibility of rs0 under P5 and the roadmap edit after ADR-003 remain
open owner decisions. `current_phase` and the gate definitions are unchanged.

## Checks before tagging

All run on 2026-12-27 on the VPS, in a fresh clone of the GitHub repository (`GIT_LFS_SKIP_SMUDGE=1`, new temporary directory,
removed afterwards) checked out at the commit above. Python 3.12.3. The paper build used the existing image `dpod-paper:87b22297bd88`
(the hash of `docs/Latex/phase1_interim/Dockerfile`).

| # | command | result |
|---|---|---|
| a | `make -C docs/Latex/phase1_interim`; `git status --porcelain`; `sha256sum` of the PDFs | exit 0, 36 pages; status empty; built `build/phase1_interim.pdf`, the copied `phase1_interim.pdf` and the committed PDF (`git show HEAD:...`) all have the SHA-256 above |
| b | `python3 scripts/paper/check_numbers.py` (strict) | exit 0, `check_numbers: ok` |
| c | `python3 scripts/paper/check_conformance.py` | exit 0, `158 rows (118 pass, 40 fail), 679 result files, 0 mismatches` |
| d | `python3 scripts/paper/build_manifest.py --check` | exit 0, `466 runs behind the pass rows, 466 result and 102 parameter hashes recomputed, 0 mismatches` |
| e | `python3 scripts/check_lfs_remote.py output/phase1/final_t048` | exit 0, `total 334: present 334, missing 0 (result JSON 0)`; this covers all 102 LFS paths named in the manifest (its 466 result paths are plain files) |
| f | `git lfs pull -I <4 paths>`, then `sha256sum` against the pointer's object id | 4 of 4 match (table below) |
| g | `git branch -r --contains <commit>` for each distinct `commit` of `evidence/MANIFEST.csv` | 35 commits, 0 unreachable; all 35 are ancestors of the tagged commit |

After the checks, `git fetch` showed `origin/main` unmoved, and `git ls-remote --tags origin` showed no tag. After the push it showed
`refs/tags/phase1-interim-v1^{}` = `147a09a90309338010255722a3e496227000517b`.

### Downloaded objects (check f), under `output/phase1/final_t048/`

| kind | file | bytes | SHA-256 (equal to the pointer's oid) |
|---|---|---|---|
| result | `Z/Z2__s192.json` | 4,471 | `7eac01f055220a73e4c06a14ff52170b6a6cdd8b45ca7ad711faefb2b2aa8e1b` |
| parameters | `params/Z3__s195__params.pkl` | 6,089,194 | `c558fb7fd03fe2325371a489c78cc670c4d734d1fded0cf9facafa2e798a33c4` |
| SHA256SUMS | `params/SHA256SUMS` | 7,788 | `60fb6bc444d05da876edc648146ba08dcdf01f8a42715b0efb902dc4cabb66ad` |
| E1 | `E1/X1__s7402.json` | 117,819 | `57cf346fdaaccc7a08be27769f07fa57448bbb8576df3a93d9426fe5a9befdec` |
