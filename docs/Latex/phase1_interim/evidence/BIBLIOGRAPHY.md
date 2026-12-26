# Bibliography of the Phase 1 interim paper

Companion of `../refs.bib`. All lookups were made on 2026-12-26. arXiv metadata: `https://export.arxiv.org/api/query?id_list=<ids>`
(HTTP 200); each `https://arxiv.org/abs/<id>` below also answered 200. DOI metadata: `https://doi.org/<doi>` with
`Accept: application/x-bibtex` (HTTP 200, served by Crossref).

## Entries

| key | id | URL that resolved | date checked | cited for |
|---|---|---|---|---|
| dedieu2025improving | arXiv:2502.01591 (v3) | https://arxiv.org/abs/2502.01591 | 2026-12-26 | Table 1: gate references MFRL_4M_reimpl and MFRL_best |
| moon2023achievement | arXiv:2307.03486 | https://arxiv.org/abs/2307.03486 | 2026-12-26 | Achievement Distillation; its PPO baseline is the MFRL baseline that Dedieu et al. reimplement |
| matthews2024craftax | arXiv:2402.16801 | https://arxiv.org/abs/2402.16801 | 2026-12-26 | Craftax-Classic environment |
| hafner2021crafter | arXiv:2109.06780 | https://arxiv.org/abs/2109.06780 | 2026-12-26 | Crafter benchmark and score definition |
| hafner2023dreamerv3 | arXiv:2301.04104 | https://arxiv.org/abs/2301.04104 | 2026-12-26 | DreamerV3, model-based reference |
| schulman2017ppo | arXiv:1707.06347 | https://arxiv.org/abs/1707.06347 | 2026-12-26 | PPO |
| cho2014gru | doi:10.3115/v1/D14-1179, arXiv:1406.1078 | https://doi.org/10.3115/v1/D14-1179 | 2026-12-26 | GRU |
| schwarzer2021spr | arXiv:2007.05929 | https://arxiv.org/abs/2007.05929 | 2026-12-26 | SPR, basis of the latent-prediction auxiliary |
| sutton1991dyna | doi:10.1145/122344.122377 | https://doi.org/10.1145/122344.122377 | 2026-12-26 | Dyna |
| nikishin2022primacy | arXiv:2205.07802 | https://arxiv.org/abs/2205.07802 | 2026-12-26 | primacy bias and periodic resets |
| schwarzer2023bbf | arXiv:2305.19452 | https://arxiv.org/abs/2305.19452 | 2026-12-26 | BBF |
| gallici2025pqn | arXiv:2407.04811 | https://arxiv.org/abs/2407.04811 | 2026-12-26 | PQN |
| vaswani2017attention | arXiv:1706.03762 | https://arxiv.org/abs/1706.03762 | 2026-12-26 | Transformer |
| chen2016xgboost | doi:10.1145/2939672.2939785, arXiv:1603.02754 | https://doi.org/10.1145/2939672.2939785 | 2026-12-26 | XGBoost |

`doi.org` redirects these DOIs to the publisher (`dl.acm.org`, `aclweb.org`); the publisher pages themselves were not opened.

## Year and venue

`year` of a `@misc` entry is the year of the first arXiv version. A venue is given only where the arXiv comment field or the
DOI record states it (`note` holds the venue from the arXiv comment).

- `hafner2021crafter`: the arXiv comment says ICLR 2022; the year stays 2021.
- `schwarzer2021spr`: year 2020 (first version). The comment mentions an ICLR camera-ready without a year.
- `gallici2025pqn`: year 2024; the latest version is dated 2025 and the API states no venue.
- `moon2023achievement`: NeurIPS 2023 per arXiv; Dedieu et al. cite it as 2024.
- `matthews2024craftax`, `hafner2023dreamerv3`, `schulman2017ppo`, `schwarzer2021spr`, `vaswani2017attention`: no publication
  venue confirmed by the sources used, so none is printed.

## Left out (no DOI or arXiv id resolved)

Searched: arXiv API (title and author queries), and for R2D2 and SR-SPR also Crossref and DataCite title queries; for JAX,
Crossref and DataCite. None returned the work. Do not `\cite` these keys; `refs.bib` does not have them.

- Kapturowski et al., "Recurrent Experience Replay in Distributed Reinforcement Learning" (R2D2). Dedieu et al.'s reference
  list gives it as an ICLR paper and prints no DOI or arXiv id.
- D'Oro et al. 2023, SR-SPR ("... Breaking the Replay Ratio Barrier").
- Bradbury et al., JAX. It is software; Dedieu et al.'s reference list cites it by repository URL
  (`http://github.com/jax-ml/jax`, 2018), which can go in a footnote of the paper.

## Check of the reference values against Dedieu et al. 2025, Table 1

Source read: `https://arxiv.org/html/2502.01591v3` (the HTML rendering of v3), Table 1 and sections 3.1, 3.2 and 4.
Compared with the `<references>` block of `docs/core/MASTER_GUIDANCE.xml`.

| ref | Table 1 row | reward % (guidance / paper) | score % (guidance / paper) | parameters (guidance / paper) |
|---|---|---|---|---|
| MFRL_4M_reimpl | Previous best MFRL (our implementation) | 47.40 ± 0.58 / 47.40 ± 0.58 | 10.71 ± 0.29 / 10.71 ± 0.29 | 4.0M / 4.0M |
| MFRL_best | Our best MFRL | 55.49 ± 1.33 / 55.49 ± 1.33 | 16.77 ± 1.11 / 16.77 ± 1.11 | 55.6M / 55.6M |

**Outcome: no difference.** All values, standard errors and parameter counts match.

- Observation modality: **image**, a 63×63 pixel view that includes the inventory (section on the environment and the input of
  the MFRL algorithm). It is not the symbolic observation.
- Protocol: Craftax-classic, 1M environment interactions, mean and standard error over 10 seeds.
- MFRL_best is described as PPO with a larger Impala-style CNN and a GRU.
- For context: the same table gives the published Moon et al. numbers (46.91 / 15.60) with `*`, meaning measured on Crafter.
  The reimplementation on Craftax-classic has a score of 10.71.
