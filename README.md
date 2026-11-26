# Discrepancy between trials and observational studies of 4CMenB against gonorrhoea: model code

Code for the article *Possible explanations for the discrepancy between randomised trials and
observational studies of the effectiveness of 4CMenB vaccine against gonorrhoea: a modelling study*
(Midtbø, Rø, Brynildsrud, Eldholm, Gran and LeBlanc). It contains the transmission model, the
parameter sweeps the article ran, and the scripts that turn their output into every figure and
table.

The model is an agent-based model of gonorrhoea (NG) and chlamydia (CT) in two linked
populations: a trial group, standing for gay, bisexual and other men who have sex with men
(GBMSM), and an observational group, standing for adolescents and young adults. Each run conducts a
GoGoVax-sized randomised trial in the trial group and an observational case-control study in the
observational group, at the same time. Some runs also simulate an England-like vaccination
programme. The Supplement describes the model, the vaccine models, the simulated studies and the
calibration. The calibrated values are in the sweep files, and the `calibration-check` sweep runs
them against the targets (Figure S2).

## Contents

| Folder | Contents |
|---|---|
| `src/ngdiscrepancy/` | The model: configuration and defaults (`config.py`), the daily step (`kernels.py`, Numba), set-up and study events (`model.py`), output tables (`output.py`), sweeps (`sweep.py`) |
| `sweeps/` | The article's sweeps: every parameter value and seed of every run |
| `analysis/` | Summaries of finished sweeps, and one script per figure or table |
| `source_data/` | The values plotted in each figure and given in each table, as CSV, for reading without rerunning |
| `tests/` | Unit and invariant tests |
| `reproduce.sh` | Runs everything, in order |

## Installation

Python 3.11 or later. From the repository's root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

The dependencies are pinned in `pyproject.toml` (numpy 1.26.4, Numba 0.59.1, pandas 2.2.2,
SciPy 1.13.1, matplotlib 3.8.4). The article's runs used Python 3.12 on Linux. Numba compiles the
kernels on first use and caches them, so the first run takes longer.

To check the installation:

```bash
python -m pytest                                    # about a minute
python -m ngdiscrepancy.sweep plan sweeps/smoke_test.toml
python -m ngdiscrepancy.sweep run runs/smoke-test --procs 2   # two runs, about two minutes
python analysis/summarise.py runs/smoke-test
```

## Reproducing the article

```bash
./reproduce.sh            # or: ./reproduce.sh simulate, then ./reproduce.sh analyse
```

`simulate` plans and runs the 11 sweeps into `runs/`: about 670 core-hours (roughly 18 hours on
38 cores) and 35 GB of output. A sweep is resumable, so rerunning the command continues where it
stopped. `analyse` then writes every figure and table to `output/<name>/`: the figure as PDF and
PNG, the values it plots (`data.csv`) and `provenance.json` (the run folders and code commit). Set
`PROCS` to limit the number of worker processes; the environment variables `NGD_RUNS` and
`NGD_OUTPUT` move the two folders.

A run is determined by its configuration and seed, so the same versions of the dependencies on the
same platform reproduce the article's runs exactly. Elsewhere, floating-point differences may change
individual runs, and results then agree with the article's within simulation error.

| Item | Script | Sweeps |
|---|---|---|
| Figure 1 (study design) | `figure1.py` | none |
| Figure 2 (VE under each hypothesis) | `figure2.py` | differential-intensity-key, -rest, -extra; activity-weights; light-encounters; equal-intensity-key, -rest |
| Figure 3 (England-like programme) | `england.py` | england-programme, england-equal-intensity |
| Figures S1 and S2 (model overview, calibration) | `figureS1_S2.py`, after `partner_numbers.py` | calibration-check; differential-intensity-key (partner numbers) |
| Figure S3 (blunting window) | `figureS3.py` | differential-intensity-*, equal-intensity-* |
| Figure S4 and Table S6 (every vaccine model) | `figureS4.py` | differential-intensity-* |
| Figure S5 (agreement probabilities) | `figureS5.py` | differential-intensity-* |
| Figure S6 (trial cumulative incidence) | `figureS6.py` | differential-intensity-key, -rest |
| Table S1, model values | `tableS1.py`, with Figures S1 and S2 | calibration-check |
| Table S4 (England impact measures) | `tableS4.py` | the three England sweeps |
| Table S5 (reproduction number) | `tableS5.py` | the three England sweeps |
| Supplement: UKHSA's dose classification | `england_ukhsa_doses.py` | the three England sweeps |
| Supplement: precision at England's scale | `england_power.py` | england-programme, england-equal-intensity |

Tables S2 and S3 and the trial protocol describe the studies and the simulations; they contain no
model output.

The VE sweeps also run a fourth observational setting (per-act probability 0.15, 70% of NG
symptomatic), which the article excludes as implausible; the scripts select the three plausible
settings. The England sweep `england-programme` also contains equal-intensity rows with blunting
over 18 months, which Figure 3 replaces by `england-equal-intensity`'s 12-month rows.

## Running your own simulations

```python
from ngdiscrepancy import Model, make_config
from ngdiscrepancy import output

cfg = make_config({"seed": 1, "trial": {"cohorts": [{"name": "main", "n_per_arm": 325, "V0": 0.5}]}})
m = Model(cfg).run()
output.write_run(m, "runs/example/run1")
```

`make_config` merges overrides into the defaults (`config.DEFAULTS`) and rejects unknown keys;
`load_config(path)` reads a TOML file. The defaults are generic starting values: the article's
values are in the sweep files, whose format is described in `sweep.py`. A sweep is planned into a
manifest (one row per run, with its full configuration) and then run:

```bash
python -m ngdiscrepancy.sweep plan sweeps/<name>.toml    # writes runs/<name>/manifest.csv
python -m ngdiscrepancy.sweep run runs/<name>            # writes each run's tables and run_metrics.csv
```

Times in a run's individual tables are days relative to the start of the trial's per-protocol
follow-up (day 1 is its first day), and 99999 means never.

## Names in the code

| Code | Article |
|---|---|
| burst (`bursts`, `burst_summary`, `pbar_b`, `p_b`) | exposure episode: the acts within one partnership while the partner is infectious and the receiver susceptible; `pbar_b` is mean P_e, the incidence-weighted mean probability that an exposure episode infects |
| tier group 0, tier group 1 | the observational group, the trial group |
| programme | the observational cohort and its case-control study |
| rollout | the England-like programme |
| cohort `main` | the simulated trial |
| `V0`, `alpha` | intrinsic protection V0; mode of protection, 0 leaky and 1 all-or-nothing |
| `blunting_b`, `blunting_trigger`, `blunting_window` | protection after blunting, b x V0; `window` (NG in the `blunting_window` days before dose 1) or `concurrent` (NG at a dose) |
| exposure channels (`exposure.channels`) | a reduced form of anatomical sites: in the differential-intensity worlds the trial group's acts are split between a high- and a low-probability channel, and the observational group's are in one channel |
| cell label `trial_D_...`, `trial_S_...` | the trial group's world: differential intensity (D) or equal intensity (S); then the observational setting (`obs_c0.7_p<p>_s<s>`), its calibrated scale and the CT per-act probabilities |
| `__act_k<κ>`, `__light_L<rate>_p<p_L>` in a label | activity weights with gamma shape κ; light encounters with per-act probability p_L |
| `agreement`: agrees, at the edge, disagrees | the agreement criteria |

## Licence

MIT; see `LICENSE`. To cite the code, cite the article (`CITATION.cff`).
