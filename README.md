# How much of BOPO's job-shop gap can a better finish recover?

[English](README.md) · [中文](README.zh-CN.md)

**Once the first 40% of BOPO's greedy decisions were fixed, changing the remaining 60% could recover at most 47.26% of the original gap on average.** For schedules selected from 512 candidates, that upper limit fell to 37.90%. These results cover all 40 Taillard and DMU instances of sizes 30×20 and 50×20, with 10 instances in each benchmark–size group. Each instance has equal weight.

| Frozen fraction of all operations | Greedy | Best of 512 |
| --- | ---: | ---: |
| 40% | 34.75%–47.26% | 20.02%–37.90% |
| 50% | 29.03%–35.02% | 15.24%–22.86% |

Each entry bounds the best attainable recovery for this fixed collection of instances. The lower endpoint comes from feasible schedules checked by replay. The upper endpoint comes from lower bounds on the shortest possible makespan given the prefix. Some subgroups still straddle 50%. For example, the greedy Taillard 30×20 result at the 40% cut is 35.18%–62.42%. [Greedy results by instance](h1_validation/per_instance.csv) · [Best-of-512 results by instance](h1_validation/per_instance_k512.csv)

## What the percentages measure

BOPO selects the next job and appends its next operation after both the job and its machine are free. Freezing the first fraction of those actions fixes their machine order and the availability times at the cut. Given the trajectory makespan `C`, the reference makespan `B`, and the optimum `V` under that fixed prefix, the recoverable fraction is `(C − V) / (C − B)`. Each trajectory is measured against its own original gap. The baseline mean gaps relative to the reference were 19.94% for greedy and 12.58% for best-of-512. The latter selects the shortest of one greedy and 511 sampled full schedules per instance. In the best-of-512 CSV, the column named `greedy` holds the **selected** trajectory's makespan.

The table uses the best-known makespans supplied with BOPO. Allowing for uncertainty about the true optimum using published global lower and upper bounds, the greedy 40% cut gives **32.67%–47.11%**. Sampling uncertainty across instances is a separate question. For example, the percentile 95% bootstrap interval for the greedy 40% **upper endpoint** is 41.59%–52.74%, using 10,000 resamples of instances stratified by benchmark and size. The fixed-suite bound establishes the conclusion for these 40 cases. [Reference values](h1_validation/reference_match.csv) · [Greedy summaries and bootstrap intervals](h1_validation/summary.json)

## What changed when the policy tried again?

- **64 alternative finishes.** At 60% completion of each greedy trajectory, 64 continuations started from the same prefix and recurrent policy state. They beat the original finish on 34 of 40 instances. The average range, `(worst − best) / best`, was 5.79%. Retaining the better of the original and the best new finish recovered 13.02% of the original gap on average. [Branch outcomes and best tails](h1_probe/results/tails)
- **80 matched pairs of decisions.** Each instance supplied a high-/low-congestion pair in each of two stages (40–70% and 70–100%). Pairs shared the same progress decile and number of candidate jobs. For each decision we substituted the highest-probability eligible rival on the same machine, then resumed greedy decoding. Absolute makespan changes averaged 0.964% for high congestion and 0.842% for low congestion. The paired difference was +0.122 percentage points (95% stratified instance bootstrap interval −0.124 to +0.353). This intervention did not establish a larger effect in the high-congestion group. [Paired results](h1_probe/results/same_machine_summary.json)

## Data coverage

The four greedy cut points at 40%, 50%, 60% and 70% have 10,240 sampled continuation makespans in total. The full-schedule experiment records 20,480 candidate makespans. Action sequences are available for each greedy trajectory, each winning continuation and each selected full schedule. The release also includes the forced-action interventions and the completion witnesses used to bound recovery. All 40 original instances are embedded in the trajectory records. [Selected schedules and candidate makespans](h1_bounds/k512/trajectories) · [Intervention traces](h1_probe/results/same_machine) · [Conditional-solver witnesses](h1_validation/certificates) · [Summary figure](h1_validation/prefix_gap.png)

## Reproduce the tables

From the repository root with Python 3.12, the following commands replay feasible witnesses and regenerate both per-instance tables and their summaries from the saved records.

```sh
python -m pip install numpy
python h1_validation/aggregate.py
python h1_validation/aggregate.py --k512
```

The greedy run checks five cuts on 40 instances (200 rows). The best-of-512 run checks the 40% and 50% cuts (80 rows). An optional validation compares the prefix-constrained CP-SAT model with exhaustive enumeration on 210 small cases.

```sh
python -m pip install ortools==9.14.6206
python h1_validation/check_conditional.py
```

## Sources and related work

The audited checkpoint comes from Liao et al.'s ICML 2025 paper and official implementation. The global-bound comparison uses a pinned ScheduleOpt snapshot. [BOPO paper](https://proceedings.mlr.press/v267/liao25a.html) · [BOPO JSP implementation](https://github.com/L-Z-7/BOPO/tree/2739fbfe39a478755173c892b80c4b06f9f59b05/JSP) · [ScheduleOpt bounds snapshot](https://github.com/ScheduleOpt/benchmarks/blob/cee951e41cc96410e39e4e40c6eed4ae525e4892/jobshop/solutions/bks.json) · [Third-party materials](THIRD_PARTY.md)

Ingimundardóttir and Runarsson (2018, Fig. 4) studied a closely related question. They forced a single suboptimal dispatch along an optimal trajectory and solved for the best completion. On two random 10×10 job-shop distributions they found that a single late mistake could cost more than an early one. Here the frozen prefix includes every decision made by the released BOPO policy up to the cut, so the measured loss can accumulate across many decisions. Echeverria et al. also used a learned front end followed by constraint programming to construct flexible job-shop schedules. [Ingimundardóttir and Runarsson](https://doi.org/10.1007/s10951-017-0534-0) · [Echeverria et al.](https://doi.org/10.1016/j.eswa.2024.125895)
