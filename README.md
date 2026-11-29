# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mihawnk-nft/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mihawnk-nft/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty **Vibration Trend Classification and Onset
Estimation** — classify a vibration-amplitude series into
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimate the change onset within ±4 days.

Pure Python 3.13 standard library, one file (`main.py`), deterministic
(two runs write identical bytes). Reads one JSON line per case from
`MAKEFUN_INPUT_DIR` (default `/input`), writes `{"label", "onset_time"}`
per case to `MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem.

## How it works (all in log space)

1. **Glitches removed** — a reading far from both neighbouring medians is
   an isolated sensor glitch (it still counts as an active timestamp).
2. **Inactive floor peeled off** — low value clusters far below the active
   level are floor readings from periods when the machine was off; a
   flat, normally-sampled low prefix is kept (a genuine pre-step plateau).
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Spike** — an episode of ≥3 readings over ≥1.5 days, peaking ≥1.8× a
   *local* pre-episode baseline, recovering to within 1.35× of it. A
   decaying restart transient is rejected by shape: a genuine spike
   rises to its peak over days, a transient's smoothed peak sits at (or
   within a day of) the episode's start.
5. **Step / rise** — a split scan finds the largest persistent level
   shift (shift × fraction of post readings above the pre median). Rise
   vs step comes from the transition duration and the climb after the
   ramp. A step must show its new level in the first half of the
   post-split span, otherwise it is not a confirmed change.
6. **Onset** — a two-threshold walk-back on the rolling-median series.
   For a rise the onset is refined with a windowed quadratic hinge fit
   (flat baseline, then a quadratic rise), which is unbiased for
   accelerating, linear, two-stage, and decelerating rises; a gap of
   over 12 days between the two estimates means a flat operating-level
   plateau sits between them, so the walk-back stays. A step across an
   inactive period takes the gap midpoint as its onset.
7. **Rule C** — a clear departure only at the very end, with 2–5 elevated
   readings and under 7 days from the departure midpoint to the last
   active timestamp, is `insufficient_data` (unless it is a decaying
   transient or a return to a sustained earlier high regime).

## Measured results

- Public examples: **8/8, score 100** (house scorer).
- Synthetic stress suites (39 cases each, irregular sampling, gaps,
  floor spans, restart transients, op-level plateaus, heavy-tail noise,
  all four rise shapes, all step shapes, rules A/B/C): **39/39 on two
  independent seeds**.
- Worst case (30,000 readings): **0.11–0.45 s per case** (cap 1.2 s).

## License

MIT — see `LICENSE`.
