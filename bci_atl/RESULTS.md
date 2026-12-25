# Results: ATL agent-based model, BCI

**The model is illustrative and uncalibrated.** The video's numbers are a narrative,
not field data, and every number below is a property of the model, not of the island.
Regenerate everything with `python -m bci_atl.main` (about 9 minutes on 12 cores).

## How to read the numbers

- 50 seeds per scenario (seeds 0-49), the same seeds in every scenario.
- Tables: mean and 95% confidence interval of the mean, `mean [lo, hi]`.
- Figure bands: 2.5-97.5 percentile range across seeds. The line is the seed mean.
- Populations are in % of N0 = 1,800. Kills are animals per week.
- "Peak" is the maximum of the 4-week trailing mean of weekly kills. Table IX gives
  the seed-mean of each run's peak week (8.9); Fig. 6 marks the peak of the mean
  curve (week 8).
- Year 1 is weeks 0-51. N52 is the population at the start of week 52.

## Parameters

No starting parameter from the spec was changed, so there is nothing to log.
Choices the spec left open, which I have to be able to defend:

| Choice | Value | Why |
|---|---|---|
| Troops per species | `round(population / troop size)`, members spread evenly | gives 132 troops; spider monkeys are 12 troops (10 of 21, 2 of 20) because `round(12.5)` is 12 |
| Alarm weight of an alert troop | 1.0 if it lost a member, 0.3 if attacked with no loss, 0 if not attacked | stops alarms from triggering alarms forever (see "Alarm rule" below) |
| Refuge exponent | 2 (also run with 1) | assumption from the spec |
| Flush-ambush | only against an alert target, only on the two adults' hunts | fledgling hunts are solitary |
| Removal by supervisor | withdraws adults and fledglings together, `delay` weeks after the first week with kills > K* | B4 [13:00] |
| Hunt order | sequential within a week | each kill shrinks the troop and lowers the next hunt's success through the refuge term |

## Table IX (new)

| id | scenario | peak kills/wk | peak week | year-1 kills | N52 (%) | N104 (%) | N260 (%) | final mean w |
|---|---|---|---|---|---|---|---|---|
| A | Baseline | 14.3 [14.0, 14.5] | 8.9 [8.3, 9.5] | 341.1 [338.1, 344.1] | 82.8 [82.6, 83.0] | 74.3 [74.1, 74.5] | 57.6 [57.3, 57.9] | 0.81 [0.81, 0.81] |
| B | No sharing | 14.3 [14.0, 14.5] | 8.9 [8.3, 9.5] | 402.7 [399.9, 405.5] | 79.6 [79.4, 79.7] | 69.7 [69.5, 70.0] | 52.4 [52.1, 52.6] | 0.36 [0.36, 0.36] |
| C | Predator does not learn | 8.1 [7.9, 8.3] | 7.5 [6.2, 8.7] | 202.8 [200.8, 204.8] | 90.2 [90.0, 90.3] | 87.0 [86.9, 87.2] | 79.6 [79.4, 79.8] | 0.80 [0.79, 0.80] |
| D1 | No data (q = 0) | 17.2 [17.0, 17.4] | 14.1 [12.9, 15.2] | 652.4 [648.8, 656.0] | 66.7 [66.5, 66.9] | 48.0 [47.8, 48.2] | 27.8 [27.6, 28.1] | 0.00 [0.00, 0.00] |
| D2 | Simple algorithm | 14.5 [14.3, 14.8] | 9.3 [8.7, 9.9] | 385.7 [382.0, 389.5] | 80.4 [80.2, 80.6] | 69.7 [69.4, 69.9] | 51.7 [51.5, 52.0] | 0.81 [0.81, 0.81] |
| D3 | Neither | 17.2 [17.0, 17.4] | 14.1 [12.9, 15.2] | 652.4 [648.8, 656.0] | 66.7 [66.5, 66.9] | 48.0 [47.8, 48.2] | 27.8 [27.6, 28.1] | 0.00 [0.00, 0.00] |
| E | Slow governance (K* = 10, d = 12) | 14.3 [14.0, 14.5] | 8.9 [8.3, 9.5] | 172.6 [169.1, 176.1] | 92.0 [91.8, 92.2] | 93.9 [93.7, 94.1] | 98.2 [98.1, 98.3] | 0.03 [0.03, 0.03] |
| F | Fast governance (K* = 10, d = 2) | 10.8 [10.4, 11.2] | 4.5 [4.1, 4.8] | 54.3 [50.4, 58.1] | 98.2 [98.0, 98.4] | 99.2 [99.1, 99.4] | 101.5 [101.4, 101.6] | 0.01 [0.01, 0.01] |
| G | No predator | 0.0 | n/a | 0.0 | 100.8 [100.8, 100.8] | 101.5 [101.5, 101.5] | 102.9 [102.9, 102.9] | 0.00 [0.00, 0.00] |

For G the "peak week" of 3.0 in `results/table_ix.csv` is an artefact (argmax of an all-zero series); ignore it.
Source: `results/table_ix.csv` (also `table_ix.md`).

## Claims

| Claim | Verdict | Evidence |
|---|---|---|
| Escalation then reversal | **Supported** | Kills rise from 7.3/wk (week 0) to a 4-week peak of 14.3 at week ~9 as eagle skill goes 0.30 to 0.76 (week 10); they fall to ~4/wk by week 30 as mean w rises (0.22 at week 10, 0.55 at 26, 0.74 at 52). The kill *rate* reverses; the *population* never recovers in A. The shape comes from rules R1 and B1; the peak week depends on gamma and alpha. Escalation is mostly eagle learning: with skill fixed (C) the peak is 8.1, not 14.3. |
| Data matters more than algorithm complexity | **Supported in the model, with a caveat** | 2x2 on week-260 population: main effect of data +26.9 pp [26.7, 27.0], of algorithm +2.9 pp [2.8, 3.0], interaction +5.9 pp [5.7, 6.1]. With refuge exponent 1: data +36.5 pp, algorithm +3.8 pp. D1 is true by construction (next section); the q sweep and the interaction carry the evidence. |
| Sharing helps | **Supported** | A 57.6 vs B 52.4 at week 260 (5.2 pp); year-1 kills 341 vs 403. Holds in 300/300 sensitivity sets (smallest margin 2.5 pp). |
| Delay increases losses | **Supported** | Week-260 population falls monotonically with d: 102.2% (d = 0), 101.5 (2), 100.9 (4), 99.4 (8), 98.2 (12), 97.2 (16), 95.3 (26); about 0.26 pp per week of delay. Year-1 kills: E 173, F 54. All delays still end far above A (57.6). |
| Fast protection leaves prey fragile | **Supported, by a built-in mechanism** | Re-exposure kills in 52 weeks (equal populations, fresh naive eagles): A 183 [179, 187], E 284 [280, 288], F 328 [324, 331], G 337 [334, 341]. F is 79% worse than A and within 3% of the never-exposed prey (G). The mechanism is habituation (lambda = 0.01): without a predator w decays, mean w at the start of re-exposure is A 0.82, E 0.15, F 0.04, G 0.007. Fragility therefore follows from lambda > 0; its size depends on lambda, which re-exposure did not vary. |
| Stable at ~60% | **Not supported** | See "Model vs video" below. |

### D1 (no data) is true by construction

With q = 0 no loss is ever observed, so w never rises (test: `test_no_data_means_w_never_rises`),
no troop ever becomes alert, and the mobbing and human-approach branches are never
reached. The better algorithm is never activated, so D1 and D3 are the same
simulation (identical series). That D1 is far worse than A (27.8 vs 57.6) follows from
the design; it is not an experimental finding about algorithms. The informative evidence is:

- **q sweep** (week-260 population): q = 0 gives 27.8, 0.1 gives 42.8, 0.25 gives 53.1, 0.5 gives 56.0, 1 gives 57.6. The gain saturates: most of it is there by q ~ 0.25, and even q = 0.1 recovers about half of the gap.
- **2x2 interaction** of +5.9 pp: the algorithm is worth more when there is data to run it on.
- D2 (simple algorithm) is about as costly as B (no sharing): 51.7 vs 52.4.

## Equilibrium test (A to week 520)

Population slope over weeks 468-520: **-1.79 % of N0 per year** [-1.93, -1.64].
That is more than 1% per year in magnitude, so this is a **slow decline**, not an equilibrium.
N260 = 57.6%, N520 = 44.4%. The mean crosses 60% at week 231.

## Model vs video

- The video claims stability near 60% after one year [18:25-18:47]. In the model the population is **82.8% at week 52**, still falling, and reaches ~60% only around week 231 (year 4-5).
- The old report model's "60% at week 104" is **74.3%** here, and the old statement "new equilibrium ~60%" has no counterpart: this model has no equilibrium within 520 weeks.
- Fledglings joining at week 70 [20:11] add only a small bump: weekly kills go from 3.4 (weeks 60-69) to 4.1 (weeks 70-79), about +19%, and Fig. 6 shows no second escalation.
- In A every troop is vigilant for most of the run. The MAKAN share is 0 by about week 40 (Fig. 7b), because w (~0.8) stays well above theta (0.25-0.45). Habituation (1%/week) is outweighed by continuing losses and alarms. All troops therefore pay the 30% foraging cost permanently. This is a model feature that needs defending.

## Alarm rule (modelling choice beyond the spec)

`results/alarm_rule.csv`, 20 seeds. Mean w and week-260 population (% of N0 = N / 18):

| Rule (loss / attacked / not attacked) | A: w at 104 | A: w at 260 | E: w at 104 | E: w at 260 | A: N260 | E: N260 |
|---|---|---|---|---|---|---|
| 1 / 0.3 / 0 (used) | 0.82 | 0.81 | 0.15 | 0.03 | 57.4 | 98.2 |
| 1 / 0 / 0 (loss only) | 0.70 | 0.64 | 0.13 | 0.03 | 57.1 | 98.2 |
| 1 / 1 / 1 (every alert troop calls fully) | 0.87 | 0.87 | **0.86** | **0.86** | 58.0 | 97.3 |

With full-weight calls from every alert troop (last row), alarms keep themselves going:
in E the eagles are withdrawn at about week 14 (range 12-17 over seeds; F: week 4, range 2-7), yet w stays at 0.86 forever and the troops never
relax. That is the failure the rule prevents. It matters for governance and re-exposure
(E, F), and little for A.

## Other tests

- **Refuge exponent 1 vs 2** (`results/refuge.csv`): exponent 1 lowers every predator scenario (A 43.9, B 37.5, C 76.7, D1 3.6, D2 36.4 at week 260) and barely changes E, F, G (98.1, 101.6, 102.9). All the orderings below hold under both.
- **Sensitivity** (300 random parameter sets, each parameter x U(0.7, 1.3), refuge exponent 1 or 2, 5 seeds each, `results/sensitivity_summary.csv`):

| Ordering on final population | Holds in |
|---|---|
| D1 < D2 | 300/300 (100%) |
| D1 < B | 300/300 (100%) |
| B < A | 300/300 (100%) |
| A < C | 300/300 (100%) |

  Smallest margins across sets: A - B 2.5 pp, B - D1 11.3 pp, D2 - D1 13.4 pp, C - A 14.7 pp. Week-260 population in A varies widely across sets (22%-69%), so the orderings are robust even though the levels are not. Note that "all 300" is partly structural: D1 can never learn, and a predator that learns can only help the predator. Re-exposure and the 60% result were not part of the sensitivity test.

## Facts and numbers for sections VI-D and VI-E

Facts only, no prose.

- Setup: 132 troops (40 capuchin, 25 howler, 12 spider monkey, 25 tamarin, 30 night monkey), 1,800 animals, 1 week per step, 260 weeks, 50 seeds, same seeds per scenario.
- Eagle skill: 0.30 at start, 0.76 at week 10, 0.84 at week 26, capped at 0.85.
- Mean troop threat weight w in A: 0.02 (week 0), 0.22 (10), 0.55 (26), 0.74 (52), 0.82 (104), 0.81 (260).
- Kills in A: 4-week peak 14.3/wk around week 8-9; year-1 total 341; ~3.4/wk at weeks 60-69, ~2.4/wk at week 259.
- Population in A: 82.8% (week 52), 74.3% (104), 57.6% (260), 44.4% (520). Crosses 60% at week 231. Slope -1.79 pp/yr late.
- Predator learning (C vs A): peak 8.1 vs 14.3; week-260 population 79.6 vs 57.6 (+22 pp).
- Sharing (B vs A): 52.4 vs 57.6 (-5.2 pp); w at the end 0.36 vs 0.81.
- Data x algorithm, week-260 population: A (both) 57.6, D2 (data only) 51.7, D1 (algorithm only) 27.8, D3 (neither) 27.8. Main effects: data +26.9 pp, algorithm +2.9 pp, interaction +5.9 pp.
- q sweep: 27.8 / 42.8 / 53.1 / 56.0 / 57.6 for q = 0 / 0.1 / 0.25 / 0.5 / 1.
- Governance: E (d = 12) ends at 98.2%, F (d = 2) at 101.5%, G (no predator) at 102.9%. Year-1 kills: A 341, E 173, F 54. Delay sweep: 102.2% at d = 0 down to 95.3% at d = 26.
- Re-exposure (52 weeks, reset populations): kills A 183, E 284, F 328, G 337. Mean w at the start: A 0.82, E 0.15, F 0.04, G 0.007.
- Orderings D1 < D2, D1 < B, B < A, A < C hold in 300/300 random parameter sets.
- Video vs model: stable ~60% after one year [18:25-18:47] vs 82.8% at week 52 and a continuing decline.
- Caveats to state: the model is uncalibrated; D1 is true by construction; fragility follows from habituation; all troops stay vigilant in A; the alarm-weight rule and refuge exponent are my assumptions.
