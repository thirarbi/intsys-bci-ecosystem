# intsys-bci-ecosystem

Simulation for Bagian VI (block diagram, flowchart, pseudocode, simulation) of a
TF4108 *Sistem Cerdas* group report. The report argues that intelligence comes from
interacting ecosystem components (data, algorithm, computation, humans, application,
regulation) rather than from the algorithm alone. The case is
[a video about the BCI ecosystem](https://www.youtube.com/watch?v=tpVMz5f_MFo): two
harpy eagles released on Barro Colorado Island (BCI), where the monkeys had never
met an aerial predator. Tags such as `[08:07]` in the diagrams and code comments are
timestamps in that video.

> **The model is illustrative and uncalibrated.** The video's numbers are a
> narrative, not field data. Nothing here predicts the real island; the results
> describe the model's own behaviour.

## How the system works

### Block diagram: who interacts with whom

![Block diagram of the multi-agent BCI system](graphs/Fig4_Diagram_Blok.png)

Three kinds of actor share one environment (the island: population `N`, kills, forest
structure). Each week:

1. **Prey agents (monkey troops)** take in the eagle, alarms and humans, compare their
   threat estimate `w` with a threshold `theta`, and output an action plus an alarm.
2. **The predator agent (the eagle pair)** reads canopy movement, picks a target and a
   tactic (solo or flush-ambush) according to its skill `s`, and hunts.
3. **The environment** records the result: who was killed and the new population.
4. **The supervisor (human-on-the-loop)** monitors kills, compares them with the
   limit `K*`, and decides when to act, after a delay `d`.

The dashed arrows are the feedback loops that make the system more than one algorithm:

| Loop | What it does | In the code |
|---|---|---|
| **B1** learning from loss | a troop that loses a member raises `w` and lowers `theta` | `belajar` |
| **R2** alarms from other agents | a troop that hears an alarm raises its `w` | `amati`, `siarkan_alarm`, and the `w` update in `run` |
| **R1** success raises skill | each kill makes the eagles better hunters | `EaglePair.berburu` |
| **B4** human intervention with delay | kills above `K*` lead to eagle removal `d` weeks later | `Supervisor.evaluasi` |

R1 and R2 reinforce (more kills, more skill; more alarms, more vigilance), while B1 and
B4 balance. The simulation shows how these loops trade off.

### Flowchart: what one troop does each week

![Flowchart of the ATL rule for one troop](graphs/Fig5_Flowchart_ATL.png)

The flowchart is the ATL (Adaptive Threat Learning) rule for a single troop, repeated
every week:

1. **Observe** the environment (`amati`). If another troop raised an alarm, update `w`
   by social learning (R2).
2. **Decide.** If `w < theta` the troop eats. Otherwise it is alert and picks, in
   priority order: *mob* (large troop, mixed species), *approach humans*, or *hide
   quietly*. Alert troops broadcast an alarm (`pilih_aksi`, `siarkan_alarm`).
3. **Learn.** If a member was lost and the loss was observed, update `w` and `theta`
   (B1). Otherwise `w` decays slowly (habituation).

## What the model is

A stochastic agent-based model, one step per week (default 260 weeks).

- **Prey agents** are monkey troops (132 troops, 5 species, 1,800 animals). Each
  troop runs the ATL (Adaptive Threat Learning) rule from the flowchart: a threat
  weight `w` and an alert threshold `theta`; alert troops hide, mob or approach
  humans and broadcast an alarm, others eat. Troops learn from their own losses
  (B1), from other troops' alarms (R2), and habituate when nothing happens.
- **Predator agent** is the eagle pair: picks targets, chooses solo or
  flush-ambush tactics, and learns from success (R1).
- **Supervisor** is the human-on-the-loop: if weekly kills exceed `K*`, it waits
  `d` weeks and then withdraws the eagles (B4).

The function names in `model.py` follow the report's pseudocode (`amati`,
`pilih_aksi`, `siarkan_alarm`, `belajar`, `EaglePair.berburu`,
`Supervisor.evaluasi`). Video timestamps such as `[08:07]` are kept in comments as
evidence for the grading rubric.

### Modelling choices beyond the spec

- **Alarm weighting.** If every alert troop broadcast at full weight, alarms would
  trigger alarms forever, even after the eagles are gone. An alert troop's alarm
  counts 1.0 if it lost a member, 0.3 if it was attacked without loss, and 0 if it
  saw no eagle. `results/alarm_rule.csv` shows the effect of this choice.
- **Refuge effect.** Hunt success scales with `(n / n_start) ** refuge_exp`
  (default 2), an assumption. `results/refuge.csv` and the sensitivity test compare
  1 and 2.
- Updates are synchronous: every troop acts on the state at the start of the week.

## Setup

Python 3.10+ with numpy, matplotlib and pytest only.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m pytest -q            # unit tests and invariants
python -m bci_atl.main         # regenerate every CSV and figure (a few minutes, uses all cores)
python bci_atl/lampiran.py     # the short appendix version, prints the scenario table
```

Each scenario is just a `Params` override, e.g. no data is `Params(q=0.0)` and slow
governance is `Params(k_star=10, delay=12)`:

```python
from bci_atl.model import Params, run
r = run(Params(), seed=1)
r.N[-1] / 1800 * 100          # final population, % of N0
```

## Layout

```
bci_atl/
  model.py        Params, Troops, EaglePair, Supervisor, run()
  experiments.py  scenarios A-G, 2x2 design, sweeps, re-exposure, sensitivity
  figures.py      Fig. 6, 7, 7b, 7c and the sweep figure
  main.py         regenerates everything with one command
  RESULTS.md      Table IX, claim verdicts, and facts for sections VI-D and VI-E
  lampiran.py     single-file version for the report appendix
  tests/          pytest suite (includes a check that lampiran.py equals model.py)
  results/        CSV, NPZ and PNG output
graphs/           block diagram (Fig. 4) and flowchart (Fig. 5)
context/          assignment prompt and source diagrams (git-ignored)
```

## Scenarios

| ID | Scenario | Change |
|---|---|---|
| A | Baseline | none |
| B | No sharing | alarms are not transmitted |
| C | Predator does not learn | skill fixed |
| D1 | No data | `q = 0`, full algorithm kept |
| D2 | Simple algorithm | alert troops can only hide |
| D3 | Neither | D1 and D2 together |
| E | Slow governance | `K* = 10`, delay 12 weeks |
| F | Fast governance | `K* = 10`, delay 2 weeks |
| G | No predator | zero eagles |

All scenarios use 50 seeds, the same seeds across scenarios. Tables report the mean
and the 95% confidence interval of the mean; time-series bands show the 2.5-97.5
percentile range across seeds.
