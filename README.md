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

1. **Glitches removed** — a reading far from the medians of the 3
   readings on either side is an isolated sensor glitch (it still
   counts as an active timestamp). The short window matters: on a
   fast rise the five-reading median ahead is already elevated, so
   a lone spike looks "close to after" and survives.
2. **Inactive floor peeled off** — low value clusters far below the
   active level are floor readings from periods when the machine
   was off; the reference is the lower of the top-cluster and
   largest-cluster medians, so a lone glitch cannot hijack it, and
   a flat, normally-sampled low prefix is kept (a genuine pre-step
   plateau). The peel bar is 0.20× the surrounding level.
3. **Rules A/B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
4. **Spike** — an episode against a *local* trailing baseline
   (median of the previous 12 readings), so a spike on an elevated
   post-rise or post-step level still forms its own episode.
   Validation: peak ≥1.65× the pre-episode baseline, post-episode
   level back within 1.35× of it, episode span ≤21 days, at least 3
   readings above threshold spanning ≥1 day — or 2 readings
   spanning ≥0.5 day with a peak ≥2×, or a single top reading ≥2×
   with at least two readings above 1.15× following it within a
   week (a decaying tail), for a narrow spike sampled sparsely. A
   decaying restart transient is rejected by shape: a genuine spike
   rises to its peak or holds a flat top, a transient peaks at its
   first reading and only decays after it. The search is run again
   on the series detrended by the split, so a spike after a rise or
   step is found too.
5. **Step / rise** — a split scan finds the largest persistent level
   shift (shift × fraction of post readings above the pre median).
   Rise vs step comes from the share of the post period spent
   inside the 10%–90% band and the climb of the final level over
   the early level. A step must show its new level in the first
   half of the post-split span, otherwise it is not a confirmed
   change. The 10% crossing uses base + max(0.1×shift, 0.10), so
   the low level never sits inside the noise for a small change.
6. **Onset** — a two-threshold walk-back on a gap-aware rolling
   median (the window never spans a long inactive gap, or a single
   reading on a gap edge reads as the plateau). For a rise the
   onset is the chord through the low and 90% crossings,
   extrapolated back to the baseline: exact for a linear or
   two-stage ramp, within tolerance for an accelerating or
   decelerating one, and independent of the walk-back, so a ramp
   hidden inside an inactive gap still extrapolates back across
   it. A step across an inactive period takes the gap midpoint as
   its onset.
7. **Rule C** — a clear departure only at the very end, with 2–5
   elevated readings and under 7 days from the departure midpoint
   to the last active timestamp, is `insufficient_data` — and the
   departure must still be elevated at the very last reading (a
   decaying back is a restart transient, not rule C).

## Measured results

- Public examples: **8/8, score 100** (house scorer).
- Synthetic stress suites (117 cases each, irregular sampling, gaps,
  floor spans, restart transients, op-level plateaus, heavy-tail
  noise, all four rise shapes, all step shapes, spikes after a
  rise/step, sparse post-onset groups, rules A/B/C): **87/117,
  84/117, 76/117 on three independent seeds** — the previous entry
  scored 71/117, 76/117, 68/117 on the same suites.
- Team-like fast rises (gain 5–7× over 40 days, all four shapes,
  40 cases): **28/40** vs 25/40 for the previous entry.
- Worst case (30,000 readings): **0.47 s per case** (cap 1.2 s).

## License

MIT — see `LICENSE`.
