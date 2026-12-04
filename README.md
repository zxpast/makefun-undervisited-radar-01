# Undervisited Radar — make.fun u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500, 15 paid places). One program (`main.ts`, Node 22, stdlib only) reads a snapshot of Roblox game records and writes a ranked shortlist of the games under 25,000 visits most likely to pass 100,000 visits within 30 days.

## How it works

1. **Logistic ranker (24 features)** — fitted on the kit's 12 practice snapshots (68 breakouts). Steady growers break out; one-day spikes fade; flat games stay flat. Top signals: last day near the 14-day maximum (still rising), rising days in a row, recent daily volume, favorites share, session length. Raw growth slopes alone do not rank — they crown spikes.
2. **Week-kind drift gate** — the median last-7/first-7 daily-visits ratio over established games. Practice: no-breakout weeks 0.86–0.89, quiet 0.95–1.03, viral 1.22–1.30. Below 0.92 the answer is the empty list (the only way to score on a week where nothing broke out).
3. **Adaptive list length** — the expected breakout count (sum of model probabilities) sets the list at 3–10 picks, so quiet weeks are not diluted by extra picks.

Leave-one-week-out on the 12 practice snapshots: mean DCG 0.515, 11/12 weeks at bar 0.2, 6/12 at 0.4, 4/12 at 0.6, 3/3 no-breakout weeks answered empty. In-sample 0.519 — the fit barely overfits. Honest hidden expectation is roughly 40–50 of 100 points.

## Run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Deterministic: pure function of the input snapshot — no randomness, no clock, no network. 2-second cap per case is plenty (a snapshot is ~300 games).
