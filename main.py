#!/usr/bin/env python3
"""Classify a vibration series and estimate when its baseline changed.

Pure Python 3.13 standard library, one file, deterministic. For every
case it reads one JSON line (``timestamps`` and ``values``) from
``MAKEFUN_INPUT_DIR`` (default ``/input``) and writes one JSON line
``{"label": ..., "onset_time": ...}`` to ``MAKEFUN_OUTPUT_DIR``
(default ``/output``) under the same stem.

Everything is done in log space, because the values are positive
amplitudes and the effects of interest are multiplicative (a step is a
ratio, a spike is a ratio, a glitch is a ratio).

Pipeline, in order:

* Isolated sensor glitches are dropped (they still count as active
  timestamps for the data-sufficiency rules).
* Low readings from inactive periods are peeled off as floor, except
  that a flat, normally sampled low prefix is kept: it may be the
  genuine plateau before a step.
* Rules A/B: fewer than 15 active readings, or an active span under
  14 days, is ``insufficient_data`` no matter what the shape looks like.
* Spike first: one multi-reading, multi-day elevation that peaks well
  above a *local* pre-episode baseline and then recovers toward it. A
  decaying restart transient is rejected by shape -- a real spike
  climbs to its peak over days, a transient's smoothed peak sits at
  its start.
* Otherwise a split scan hunts for the largest persistent level shift
  (shift size times the share of post-split readings above the pre
  median, so the split lands on the change instead of before it).
  Transition length plus the climb after the ramp separates a slow
  ``sustained_rise`` from an abrupt ``step_stable``. Onset comes from
  a two-threshold walk-back on the rolling median; a rise gets a
  quadratic-hinge refinement, a step across a long inactive gap takes
  the gap midpoint.
* Rule C: a clear departure confined to the very tail, with only 2-5
  elevated readings and under 7 days from the departure midpoint to
  the last reading, is ``insufficient_data`` -- unless it is a
  decaying transient or a return to a sustained earlier high regime.
* Anything else is ``no_change``.
"""
import json
import math
import os
from statistics import median

# Log-space thresholds.  A ratio r between two levels is log(r) apart.
CLUSTER_GAP = 0.4      # log gap that splits value clusters apart
GLITCH_DIST = math.log(3.0)
SPIKE_THRESH = math.log(1.3)
SPIKE_PEAK = math.log(1.8)
SPIKE_RECOVER = math.log(1.35)
STEP_MIN = math.log(1.16)
STEP_FRAC = 0.75
TAIL_END = math.log(1.10)


def rolling_median(vals, half=2):
    """Median of a sliding window (width 2*half+1) around each point."""
    out = []
    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def mark_glitches(y, window=5):
    """Flag readings far from BOTH neighbouring medians.

    A reading is a glitch when it sits further than GLITCH_DIST from
    the median of the readings before it *and* from the median of
    the readings after it (each side only counts when it holds at
    least 3 readings).  A reading close to either side is kept.
    """
    n = len(y)
    bad = [False] * n
    for i in range(n):
        before = y[max(0, i - window):i]
        after = y[i + 1:min(n, i + window + 1)]
        if len(before) < 3 and len(after) < 3:
            continue
        isolated = True
        for side in (before, after):
            if len(side) >= 3 and abs(y[i] - median(side)) <= GLITCH_DIST:
                isolated = False
                break
        if isolated:
            bad[i] = True
    return bad


def low_clusters(y, glitch):
    """Group non-glitch log-values into tight clusters.

    Values are sorted; a gap of at least CLUSTER_GAP starts a new
    cluster.  Returns ``{index: cluster_id}`` for every reading in a
    cluster that lies far below the top cluster (0 = lowest cluster).
    Clusters between the floor and the top that are not far below the
    top stop the scan: they belong to the active regime.
    """
    keep = [i for i in range(len(y)) if not glitch[i]]
    if len(keep) < 2:
        return {}
    ordered = sorted((y[i], i) for i in keep)
    groups = []
    current = [ordered[0]]
    for k in range(1, len(ordered)):
        if ordered[k][0] - ordered[k - 1][0] >= CLUSTER_GAP:
            groups.append(current)
            current = [ordered[k]]
        else:
            current.append(ordered[k])
    groups.append(current)
    if len(groups) < 2:
        return {}
    top_level = median([v for v, _ in groups[-1]])
    floor = {}
    for cid, grp in enumerate(groups[:-1]):
        if max(v for v, _ in grp) <= top_level + math.log(0.45):
            for _, i in grp:
                floor[i] = cid
        else:
            break
    return floor


def floor_readings(low, y, t):
    """Decide which low readings are inactive floor.

    ``low`` maps index -> cluster id.  Consecutive indices of one
    cluster form a run.  A run of at least 2 is floor when either:

    (a) its level sits far below the levels temporally adjacent to it
        (much lower than BOTH sides when both exist) -- a floor block
        sitting among normal readings.  A baseline block that merely
        precedes a rise or a step sits near its neighbours' level, so
        it is not floor.  Adjacent levels are taken from non-low
        readings only, because a floor block's own neighbours are
        often floor too, which would hide it; or

    (b) it sits far below the global active median AND is sampled
        much more sparsely than the active readings -- a staircase of
        floor readings while the machine is mostly off, where every
        step sits close to the next so (a) cannot see it.
    """
    n = len(t)
    floor = set()
    if not low:
        return floor
    lows = sorted(low)
    runs = []
    start = prev = lows[0]
    for i in lows[1:]:
        if i == prev + 1 and low[i] == low[prev]:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))
    live = [i for i in range(n) if i not in low]
    active_med = median([y[i] for i in live]) if live else 0.0
    live_gaps = [t[live[k + 1]] - t[live[k]] for k in range(len(live) - 1)]
    typical_gap = median(live_gaps) if live_gaps else 0.0
    for a, b in runs:
        if b - a + 1 < 2:
            continue  # a lone low reading is a glitch during activity
        level = median([y[i] for i in range(a, b + 1)])
        before = [y[i] for i in range(a - 1, -1, -1)
                  if i not in low][:5]
        after = [y[i] for i in range(b + 1, n) if i not in low][:5]
        sides = []
        if before:
            sides.append(median(before))
        if after:
            sides.append(median(after))
        if sides and level < min(sides) + math.log(0.25):
            floor.update(range(a, b + 1))
            continue
        if not sides:
            continue  # the whole series is one low run: the baseline
        run_gaps = [t[k + 1] - t[k] for k in range(a, b)]
        run_gap = median(run_gaps) if run_gaps else 0.0
        if (level < active_med + math.log(0.1) and typical_gap > 0 and
                run_gap > 3.0 * typical_gap):
            floor.update(range(a, b + 1))
    return floor


def episodes_above(ac_t, ac_y, thr):
    """Maximal stretches above ``thr``, tolerating up to 2 readings
    below it inside a stretch (a cycle dip must not split one)."""
    m = len(ac_y)
    eps = []
    i = 0
    while i < m:
        if ac_y[i] > thr:
            j = i
            last = i
            below = 0
            while j + 1 < m:
                if ac_y[j + 1] > thr:
                    last = j + 1
                    below = 0
                    j += 1
                elif below < 2:
                    below += 1
                    j += 1
                else:
                    break
            eps.append((i, last))
            i = last + 1
        else:
            i += 1
    return eps


def find_spike(ac_t, ac_y):
    """A genuine multi-reading, multi-day elevation that recovers.

    The pre-episode baseline is LOCAL (readings in the 20 days
    before the episode): a step's post region must not count as the
    baseline of a later cycle peak.  Only readings actually above
    the threshold count toward the episode's size and span, so a
    lone glitch plus tolerated fillers cannot form a spike.  When
    several episodes qualify, the strongest (highest peak ratio)
    wins.  A decaying restart transient is rejected by shape: a
    genuine spike rises to its peak over days, while a transient's
    smoothed peak sits at (or within a day of) the episode's start.
    Returns ``("spike_recovery", onset)`` or None.
    """
    m = len(ac_y)
    if m < 15:
        return None
    thr = median(ac_y) + SPIKE_THRESH
    best = None
    for a, b in episodes_above(ac_t, ac_y, thr):
        above = [i for i in range(a, b + 1) if ac_y[i] > thr]
        if len(above) < 3:
            continue
        if ac_t[above[-1]] - ac_t[above[0]] < 1.5:
            continue
        pre = ac_y[:a]
        if len(pre) < 6 or (ac_t[a - 1] - ac_t[0]) < 10.0:
            continue
        # A confirmed change needs at least 7 readings at/after
        # onset spanning at least 14 days (episode + recovery).
        if len(range(a, m)) < 7 or ac_t[-1] - ac_t[a] < 14.0:
            continue
        post = ac_y[b + 1:]
        if len(post) < 3:
            continue
        recent = [ac_y[i] for i in range(a)
                  if ac_t[a] - ac_t[i] <= 20.0]
        base = median(recent) if len(recent) >= 3 else median(pre)
        peak = max(ac_y[i] for i in above)
        if peak < base + SPIKE_PEAK:
            continue
        if median(post) > base + SPIKE_RECOVER:
            continue
        sm = rolling_median(ac_y[a:b + 1])
        peak_at = ac_t[a + sm.index(max(sm))]
        if peak_at - ac_t[a] < 1.0:
            continue  # restart transient, not a spike
        ratio = peak - base
        if best is None or ratio > best[0]:
            best = (ratio, a)
    if best is None:
        return None
    _, a = best
    onset = (ac_t[a - 1] + ac_t[a]) / 2.0 if a > 0 else ac_t[a]
    return ("spike_recovery", onset)


def best_split(ac_t, ac_y):
    """Best persistent level shift.

    Score = shift size times the fraction of post readings above the
    pre median, so the split lands on the change rather than before
    it.  Returns ``(shift, split_time, pre_median, frac)`` or None.
    Dense series are strided so the scan stays cheap.
    """
    m = len(ac_t)
    stride = max(1, m // 1500)
    st = ac_t[::stride]
    sy = ac_y[::stride]
    k = len(st)
    best = None
    for s in range(k):
        pre = sy[:s]
        post = sy[s:]
        if len(pre) < 6 or len(post) < 7:
            continue
        if st[s - 1] - st[0] < 10.0 or st[-1] - st[s] < 14.0:
            continue
        pm = median(pre)
        d = median(post) - pm
        if d <= 0:
            continue
        frac = sum(1 for x in post if x > pm) / len(post)
        score = d * frac
        if best is None or score > best[0]:
            best = (score, d, st[s], pm, frac)
    if best is None:
        return None
    _, d, split_time, pm, frac = best
    return (d, split_time, pm, frac)


def walk_back(vals, start, thr, tol=2):
    """Walk back from ``start`` while values stay above ``thr``,
    tolerating up to ``tol`` consecutive values at or below it (a
    single cycle dip must not stop the walk).  Returns the index
    where the departure begins."""
    k = start
    below = 0
    last = start
    while k > 0:
        if vals[k - 1] > thr:
            below = 0
            k -= 1
            last = k
        else:
            below += 1
            if below > tol:
                break
            k -= 1
    return last


def solve_3x3(mat, vec):
    """Solve a 3x3 linear system by Gaussian elimination with partial
    pivoting.  Returns the solution or None when singular."""
    aug = [row[:] + [bb] for row, bb in zip(mat, vec)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(aug[r][c]))
        aug[c], aug[p] = aug[p], aug[c]
        if abs(aug[c][c]) < 1e-12:
            return None
        for r in range(3):
            if r != c:
                f = aug[r][c] / aug[c][c]
                for k in range(c, 4):
                    aug[r][k] -= f * aug[c][k]
    return [aug[i][3] / aug[i][i] for i in range(3)]


def hinge_onset(ac_t, sm, walk_onset):
    """Onset of a rise from a quadratic hinge fit.

    Model: ``y = a + b*u + c*u^2`` with ``u = max(0, t - t0)``.  The
    quadratic term absorbs acceleration (convex) or deceleration
    (concave), so ``t0`` is not biased the way a straight-line hinge
    is.  The fit runs only over the early rise (up to the walk-back
    onset + 25 days, or until the series reaches 70% of its final
    level), so a saturated tail cannot drag ``t0`` early.  Returns
    None when the fit is degenerate.
    """
    n = len(ac_t)
    first_level = median(sm[: max(1, n // 4)])
    final_level = median(sm[int((n - 1) * 0.9):])
    t_end = walk_onset + 25.0
    for i in range(n):
        if sm[i] >= first_level + 0.7 * (final_level - first_level):
            t_end = min(t_end, ac_t[i])
            break
    idx = [i for i in range(n) if ac_t[i] <= t_end]
    if len(idx) < 12:
        return None
    # Bound the cost for very dense series (up to 30000 readings):
    # subsample the fit window to ~300 points; the smoothed series
    # is dense enough that this does not change the fit.
    if len(idx) > 300:
        step = len(idx) // 300
        idx = idx[::step]
    best = None
    for ci in idx[:-5]:
        t0 = ac_t[ci]
        s = [0.0] * 9
        tv = [0.0] * 3
        for i in idx:
            u = max(0.0, ac_t[i] - t0)
            pw = (1.0, u, u * u)
            for r in range(3):
                tv[r] += pw[r] * sm[i]
                for cc in range(3):
                    s[r * 3 + cc] += pw[r] * pw[cc]
        mat = [[s[r * 3 + cc] for cc in range(3)] for r in range(3)]
        coef = solve_3x3(mat, tv)
        if coef is None:
            continue
        a, b, c = coef
        if b <= 0:
            continue
        rss = 0.0
        for i in idx:
            u = max(0.0, ac_t[i] - t0)
            rss += (sm[i] - (a + b * u + c * u * u)) ** 2
        if best is None or rss < best[0]:
            best = (rss, t0)
    if best is None:
        return None
    t0 = best[1]
    j = 0
    while j < n and ac_t[j] < t0:
        j += 1
    if 0 < j < n:
        return (ac_t[j - 1] + ac_t[j]) / 2.0
    return t0


def label_split(ac_t, ac_y, split_time, pre_med):
    """Classify a validated split as step/rise and estimate onset.

    Onset comes from a two-threshold walk-back on the smoothed
    series: a high threshold finds the departure region, a low one
    (baseline + max(0.10 log, 2 robust sigmas)) finds where the
    series first left the baseline.  Smoothing keeps daily/weekly
    cycles and single dips from pulling the onset back.

    Returns ``(label, onset, departure_index)``.
    """
    m = len(ac_t)
    sm = rolling_median(ac_y)
    base = median(sm[: max(1, m // 4)])
    mad = median([abs(x - base) for x in sm[: max(1, m // 4)]])
    sig = 1.4826 * mad
    si = 0
    while si < m and ac_t[si] < split_time:
        si += 1
    if si >= m:
        si = m - 1
    thr_hi = base + max(0.35, 4 * sig)
    thr_lo = base + max(0.10, 2 * sig)
    dep = walk_back(sm, si, thr_hi)
    dep = walk_back(sm, dep, thr_lo)
    onset = (ac_t[dep - 1] + ac_t[dep]) / 2.0 if dep > 0 else ac_t[dep]
    # Rise vs step: how long the transition takes, and how much the
    # level climbs after the ramp.
    tail = median([math.exp(v)
                   for v in ac_y[-max(1, (15 * m) // 100):]])
    base_v = math.exp(base)
    lvl90 = base_v + 0.9 * (tail - base_v)
    t_reach = None
    for i in range(dep, m):
        if math.exp(ac_y[i]) >= lvl90:
            t_reach = ac_t[i]
            break
    post_span = ac_t[-1] - onset
    trans_frac = ((t_reach - onset) / post_span
                  if t_reach is not None and post_span > 0 else 1.0)
    early_idx = [i for i in range(dep, m)
                 if ac_t[dep] + 5.0 <= ac_t[i] <= ac_t[dep] + 10.0]
    if len(early_idx) >= 3:
        early = median([math.exp(ac_y[i]) for i in early_idx])
    else:
        near = [math.exp(ac_y[i]) for i in range(dep, min(m, dep + 3))]
        early = median(near) if near else tail
    climb = (tail / early) if early > 0 else 1.0
    is_rise = trans_frac >= 0.25 and climb >= 1.3
    if not is_rise:
        fin_log = median(sm[int((m - 1) * 0.9):])
        # Skip a flat pre-change bump: if the level at dep is still
        # far below the final level and the series is flat after dep,
        # the walk-back stopped on a cycle peak or an operating-level
        # bump, not the change.  Move dep forward to where a genuine
        # climb (>= 0.15 log over 5 days) starts.
        if sm[dep] < base + 0.5 * (fin_log - base):
            for i in range(dep, m):
                if ac_t[i] - ac_t[dep] > 20.0:
                    break
                j = i
                while j + 1 < m and ac_t[j + 1] - ac_t[i] <= 5.0:
                    j += 1
                if j > i and ac_t[j] - ac_t[i] >= 3.0 and \
                        sm[j] - sm[i] >= 0.15 and sm[i] >= base + 0.05:
                    dep = i
                    break
        onset = (ac_t[dep - 1] + ac_t[dep]) / 2.0 if dep > 0 else ac_t[dep]
        # Step across an inactive period: if the change happens
        # during a long gap (level low before it, at the new level
        # after it), the onset is the gap midpoint -- the readings
        # bracketing the true onset are the gap's ends.
        gaps = [ac_t[k + 1] - ac_t[k] for k in range(m - 1)]
        g_med = median(gaps) if gaps else 0.0
        gap_min = max(4.0, 3.0 * g_med)
        for i in range(dep, m - 1):
            if ac_t[i] - ac_t[dep] > 20.0:
                break
            if ac_t[i + 1] - ac_t[i] < gap_min:
                continue
            if sm[i] >= base + 0.5 * (fin_log - base):
                continue
            if sm[i + 1] < base + 0.5 * (fin_log - base):
                continue
            onset = (ac_t[i] + ac_t[i + 1]) / 2.0
            break
        return ("step_stable", onset, dep)
    # Rise onset: the level crossing is late for a slow rise, so
    # refine with the quadratic hinge when it precedes the walk-back
    # by 5-12 days.  A gap over 12 days means a flat elevated
    # plateau (a recurring operating level) sits between them, so
    # the walk-back onset is the real departure.
    qh = hinge_onset(ac_t, sm, onset)
    if qh is not None:
        gap = onset - qh
        if 5.0 < gap <= 12.0:
            onset = qh
    return ("sustained_rise", onset, dep)


def hump_as_spike(ac_t, ac_y, dep, pre_med):
    """Safety net: a step-shaped split whose post group is really a
    hump (elevated middle, recovered end) is a spike.  Returns
    ``("spike_recovery", onset)`` or None."""
    post_y = ac_y[dep:]
    if len(post_y) < 10:
        return None
    win = 5
    sm = []
    for i in range(len(post_y) - win + 1):
        sm.append(median(post_y[i:i + win]))
    if not sm:
        return None
    if max(sm) < pre_med + math.log(1.5):
        return None
    if median(post_y[-max(1, len(post_y) // 4):]) > \
            pre_med + math.log(1.35):
        return None
    imax = sm.index(max(sm))
    if imax > len(sm) - 2:
        return None
    a = dep + imax
    onset = (ac_t[a - 1] + ac_t[a]) / 2.0 if a > 0 else ac_t[a]
    return ("spike_recovery", onset)


def tail_only(ac_t, ac_y, act_t_all):
    """Rule C: a clear departure only at the very end, with 2-5
    elevated readings and under 7 days from the departure midpoint
    to the last active timestamp, is insufficient data.  A decaying
    back (a restart transient) or a return to a sustained earlier
    high regime does not trigger it."""
    m = len(ac_y)
    if m < 10:
        return False
    base = median(ac_y[:-5]) if m > 10 else median(ac_y)
    thr = base + math.log(1.2)
    j = m - 1
    if ac_y[j] <= thr and m >= 2 and ac_y[j - 1] > thr:
        j -= 1
    if ac_y[j] <= thr:
        return False
    cnt = 0
    dips = 0
    k = j
    first = j
    while k >= 0:
        if ac_y[k] > thr:
            cnt += 1
            first = k
            k -= 1
        elif dips < 1 and cnt > 0:
            dips += 1
            k -= 1
        else:
            break
    if cnt < 2 or cnt > 5:
        return False
    if median(ac_y[first:j + 1]) < base + math.log(1.3):
        return False
    if ac_y[j] < base + math.log(1.15):
        return False  # decaying back: a restart transient
    t_first = ac_t[first]
    pre_times = [tt for tt in act_t_all if tt < t_first]
    if not pre_times:
        return False
    t_pre = pre_times[-1]
    t_last = act_t_all[-1]
    if t_last - (t_pre + t_first) / 2.0 >= 7.0:
        return False
    # A return to an earlier high regime does not trigger C: only a
    # SUSTAINED earlier regime counts (a brief transient bump is not
    # a regime).
    tail_med = median(ac_y[first:j + 1])
    pre = ac_y[:first]
    for s in range(0, len(pre) - 9):
        if ac_t[s + 9] - ac_t[s] < 10.0:
            continue
        if median(pre[s:s + 10]) >= tail_med + math.log(0.8):
            return False
    return True


def classify(t, v):
    """Return ``(label, onset_time_or_None)`` for one series."""
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = [math.log(x) if x > 0 else -30.0 for x in v]
    glitch = mark_glitches(y)
    low = low_clusters(y, glitch)
    floor = floor_readings(low, y, t)
    active_all = [i for i in range(n) if i not in floor]
    if len(active_all) < 15:
        return ("insufficient_data", None)
    act_t_all = [t[i] for i in active_all]
    if act_t_all[-1] - act_t_all[0] < 14.0:
        return ("insufficient_data", None)
    ac = [(t[i], y[i]) for i in active_all if not glitch[i]]
    if len(ac) < 15:
        return ("insufficient_data", None)
    ac_t = [p[0] for p in ac]
    ac_y = [p[1] for p in ac]
    spike = find_spike(ac_t, ac_y)
    if spike is not None:
        return spike
    split = best_split(ac_t, ac_y)
    if split is not None:
        d, split_time, pre_med, frac = split
        last20 = median(ac_y[(4 * len(ac_y)) // 5:])
        if d >= STEP_MIN and frac >= STEP_FRAC and \
                last20 - pre_med >= TAIL_END:
            label, onset, dep = label_split(ac_t, ac_y, split_time,
                                            pre_med)
            if label == "step_stable":
                # A step must show its new level in the first half
                # of the post-split span.  A split whose elevation
                # is only at the tail is not a confirmed change
                # (rule C may apply instead).  This is checked
                # against the split, not the walk-back onset, so a
                # slightly early onset estimate cannot void a
                # genuine step.
                post = [(ac_t[i], ac_y[i]) for i in range(len(ac_y))
                        if ac_t[i] >= split_time]
                mid = split_time + 0.5 * (ac_t[-1] - split_time)
                first_half = [yy for tt, yy in post if tt < mid]
                if len(first_half) >= 3 and \
                        median(first_half) < pre_med + math.log(1.15):
                    pass  # fall through to rule C / no_change
                else:
                    hump = hump_as_spike(ac_t, ac_y, dep, pre_med)
                    if hump is not None:
                        return hump
                    return (label, onset)
            else:
                return (label, onset)
    if tail_only(ac_t, ac_y, act_t_all):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r",
                  encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = round(float(onset), 4)
            onset = min(max(onset, ts[0]), ts[-1])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
