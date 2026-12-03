#!/usr/bin/env python3
"""Vibration trend classifier v2 (make.fun). Stdlib only.

Reads one JSON line per case from MAKEFUN_INPUT_DIR, writes
{"label", "onset_time"} per case to MAKEFUN_OUTPUT_DIR.
Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  A case passes only if the label is right and,
for a change, the onset is within +/-4 days of the bracket of
adjacent readings around the true onset.
"""
import json
import math
import os
from statistics import median

STEP_MIN = 0.15
STEP_FRAC = 0.60
TAIL_END = math.log(1.15)
SPIKE_THRESH = math.log(1.3)
SPIKE_PEAK = math.log(1.65)
SPIKE_RECOVER = math.log(1.35)
GLITCH_DIST = math.log(3.0)
CLUSTER_GAP = 0.4


def rolling_median(vals, half=2, times=None):
    """Median of a small window around each reading.

    When times are given, the window is also time-limited (6
    days): a window must not span a long inactive gap, or the
    median mixes the pre-gap level with the post-gap level and
    a single reading on the gap edge reads as the plateau.
    """
    out = []
    for i in range(len(vals)):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        if times is not None:
            w = [vals[j] for j in range(lo, hi)
                 if abs(times[j] - times[i]) <= 6.0]
            out.append(median(w) if len(w) >= 2 else vals[i])
        else:
            out.append(median(vals[lo:hi]))
    return out


def mark_glitches(y, window=3):
    """A reading far from BOTH neighbouring medians is a glitch.

    The window is short (3 readings a side): on a fast rise the
    five-reading median ahead is already elevated, so a lone
    spike looks 'close to after' and survives.  A genuine step
    or ramp reading is close to the median ahead, so it is kept.
    """
    n = len(y)
    bad = [False] * n
    for i in range(n):
        before = y[max(0, i - window):i]
        after = y[i + 1:min(n, i + window + 1)]
        if len(before) < 2 or len(after) < 2:
            continue
        if abs(y[i] - median(before)) > GLITCH_DIST and \
                abs(y[i] - median(after)) > GLITCH_DIST:
            bad[i] = True
    return bad


def low_clusters(y, glitch):
    """Group non-glitch log-values into tight clusters.

    A cluster is low when its max sits far below the reference
    level.  The reference is the LOWER of the top cluster's median
    and the largest cluster's median: a lone surviving glitch can
    hijack the top cluster and would otherwise drag the whole
    baseline down into the floor.  The top and reference clusters
    themselves are never low.
    """
    keep = [i for i in range(len(y)) if not glitch[i]]
    if len(keep) < 2:
        return {}
    ordered = sorted((y[i], i) for i in keep)
    groups = []
    cur = [ordered[0]]
    for k in range(1, len(ordered)):
        if ordered[k][0] - ordered[k - 1][0] >= CLUSTER_GAP:
            groups.append(cur)
            cur = [ordered[k]]
        else:
            cur.append(ordered[k])
    groups.append(cur)
    if len(groups) < 2:
        return {}
    meds = [median([v for v, _ in g]) for g in groups]
    top = len(groups) - 1
    largest = max(range(len(groups)), key=lambda i: len(groups[i]))
    ref = min(meds[top], meds[largest])
    floor = {}
    for cid, grp in enumerate(groups):
        if cid == top or cid == largest:
            continue
        if max(v for v, _ in grp) <= ref + math.log(0.25):
            for _, i in grp:
                floor[i] = cid
    return floor


def floor_readings(low, y, t):
    """Decide which low readings are inactive floor.

    A run of >=2 consecutive low readings is floor when either
    (a) its level sits far below the levels temporally adjacent
    to it (much lower than BOTH sides when both exist), or
    (b) it sits far below the global active median AND is sampled
    much more sparsely than the active readings.
    The (a) bar is 0.20x: a real baseline before a <=5x step is
    never peeled, while a true floor block (<=0.1x) always is.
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
            continue
        level = median([y[i] for i in range(a, b + 1)])
        before = [y[i] for i in range(a - 1, -1, -1)
                  if i not in low][:5]
        after = [y[i] for i in range(b + 1, n) if i not in low][:5]
        sides = []
        if before:
            sides.append(median(before))
        if after:
            sides.append(median(after))
        if sides and level < min(sides) + math.log(0.20):
            floor.update(range(a, b + 1))
            continue
        if not sides:
            continue
        run_gaps = [t[k + 1] - t[k] for k in range(a, b)]
        run_gap = median(run_gaps) if run_gaps else 0.0
        if (level < active_med + math.log(0.1) and typical_gap > 0 and
                run_gap > 3.0 * typical_gap):
            floor.update(range(a, b + 1))
    return floor


def find_spike(at, ay, t_min=None):
    """A genuine multi-reading, multi-day elevation that recovers.

    Episodes are found against a LOCAL trailing baseline (median of
    the previous 12 readings), so a spike on an elevated post-rise
    or post-step level still forms its own episode, and a step's
    post region is not mistaken for one.  An episode ends when the
    series returns close to its pre-episode baseline; only shallow
    dips are bridged, so a glitch just before a decaying transient
    cannot merge into one fake spike.  Validation: peak >=1.65x the
    pre-episode baseline, post-episode level back within 1.35x of
    it, episode span <=21 days (a longer plateau is an operating
    level, not a spike), at least 3 readings above threshold
    spanning >=1 day — or 2 readings spanning >=0.5 day with a
    peak >=2x, for a narrow spike sampled sparsely — and a
    transient shape is rejected: a real spike rises to its peak or
    holds a flat top, a transient peaks at its first reading and
    only decays after it.
    """
    m = len(ay)
    if m < 15:
        return None
    base = []
    for i in range(m):
        lo = max(0, i - 12)
        w = ay[lo:i]
        base.append(median(w) if len(w) >= 3 else
                    (median(ay[:i]) if i >= 3 else ay[0]))
    eps = []
    i = 0
    while i < m:
        if ay[i] > base[i] + SPIKE_THRESH:
            a = i
            j = i
            last = i
            below = 0
            while j + 1 < m:
                if ay[j + 1] > base[a] + math.log(1.15):
                    last = j + 1
                    below = 0
                    j += 1
                elif below < 1 and ay[j + 1] > base[a] + math.log(1.15) - 0.10:
                    below += 1
                    j += 1
                else:
                    break
            eps.append((a, last))
            i = last + 1
        else:
            i += 1
    best = None
    for a, b in eps:
        if t_min is not None and at[a] < t_min:
            continue
        above = [i for i in range(a, b + 1)
                 if ay[i] > base[a] + SPIKE_THRESH]
        span = at[above[-1]] - at[above[0]] if len(above) >= 2 else 0.0
        # A genuine spike is multi-reading and multi-day.  A
        # narrow spike sampled sparsely may show only two readings
        # above the threshold, so that case is accepted when the
        # peak is high (2x the local baseline — two noise readings
        # never reach that) and the two span at least half a day.
        # A spike whose top is caught by a single reading still
        # counts when the peak is >=2x and at least two readings
        # above 1.15x follow it within a week (a decaying tail) —
        # a lone glitch has no such tail.
        peak0 = max(ay[i] for i in above) if above else -1e18
        ok_wide = len(above) >= 3 and span >= 1.0
        ok_narrow = len(above) >= 2 and span >= 0.5 and \
            peak0 >= base[a] + math.log(2.0)
        pk0 = max(above, key=lambda i: ay[i]) if above else None
        tail = 0
        if pk0 is not None:
            for i in range(pk0 + 1, b + 1):
                if at[i] - at[pk0] <= 7.0 and \
                        ay[i] > base[a] + math.log(1.15):
                    tail += 1
        ok_single = len(above) >= 1 and tail >= 2 and \
            peak0 >= base[a] + math.log(2.0)
        if not (ok_wide or ok_narrow or ok_single):
            continue
        if span > 21.0:
            continue
        if len(ay[:a]) < 6 or (at[a - 1] - at[0]) < 10.0:
            continue
        if m - a < 7 or at[-1] - at[a] < 14.0:
            continue
        if m - b - 1 < 3:
            continue
        postw = [ay[i] for i in range(b + 1, m) if at[i] - at[b] <= 15.0]
        if len(postw) < 3:
            postw = ay[b + 1:b + 8]
        post_med = median(postw) if postw else ay[-1]
        peak = max(ay[i] for i in above)
        if peak < base[a] + SPIKE_PEAK:
            continue
        if post_med > base[a] + SPIKE_RECOVER:
            continue
        pk = max(above, key=lambda i: ay[i])
        # A transient peaks at its first reading and only decays
        # after it.  A single above-threshold reading cannot be
        # judged as decaying, so the rejection needs at least two.
        if len(above) >= 2 and pk == above[0]:
            dec = True
            for k in range(1, len(above)):
                if ay[above[k]] > ay[above[k - 1]] + 0.10:
                    dec = False
                    break
            if dec:
                continue
        ratio = peak - base[a]
        if best is None or ratio > best[0]:
            best = (ratio, a)
    if best is None:
        return None
    _, a = best
    onset = (at[a - 1] + at[a]) / 2.0 if a > 0 else at[a]
    return ("spike_recovery", onset)


def best_split(at, ay):
    """Best persistent level shift: shift size times the share of
    post-split readings above the pre median.  Dense series are
    strided so the scan stays cheap."""
    m = len(at)
    stride = max(1, m // 1500)
    st = at[::stride]
    sy = ay[::stride]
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
    tolerating up to ``tol`` consecutive values at or below it."""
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


def label_split(at, ay, split_time, pre_med):
    """Classify a validated split as step/rise and estimate onset.

    Onset comes from a two-threshold walk-back on the smoothed
    series.  A flat pre-change bump is skipped BEFORE the rise/step
    decision, so a walk-back that stopped on a cycle peak or an
    operating-level bump cannot masquerade as a rise.
    Rise vs step: how long the transition takes in time against
    the post-onset span, plus how much the level still climbs
    after the ramp.  A step crosses its band in a day or two;
    a rise spends most of its post period inside it.  A rise onset
    is refined with the chord through the low and 90% crossings,
    extrapolated back to the baseline, when the walk-back lags the
    low crossing by >3 days; a step across an inactive period
    takes the gap midpoint.
    Returns ``(label, onset, departure_index)``.
    """
    m = len(at)
    sm = rolling_median(ay, times=at)
    base = median(sm[:max(1, m // 4)])
    mad = median([abs(x - base) for x in sm[:max(1, m // 4)]])
    sig = 1.4826 * mad
    si = 0
    while si < m and at[si] < split_time:
        si += 1
    if si >= m:
        si = m - 1
    thr_hi = base + max(0.35, 4 * sig)
    thr_lo = base + max(0.10, 2 * sig)
    dep = walk_back(sm, si, thr_hi)
    dep = walk_back(sm, dep, thr_lo)
    onset = (at[dep - 1] + at[dep]) / 2.0 if dep > 0 else at[dep]
    fin_log = median(sm[int((m - 1) * 0.9):])
    if sm[dep] < base + 0.5 * (fin_log - base):
        for i in range(dep, m):
            if at[i] - at[dep] > 20.0:
                break
            j = i
            while j + 1 < m and at[j + 1] - at[i] <= 5.0:
                j += 1
            if j > i and at[j] - at[i] >= 3.0 and \
                    sm[j] - sm[i] >= 0.15 and sm[i] >= base + 0.05:
                dep = i
                break
        onset = (at[dep - 1] + at[dep]) / 2.0 if dep > 0 else at[dep]
    post_med = median(ay[si:]) if si < m else fin_log
    delta = post_med - base
    # The 10% level sits inside the noise when the change is small,
    # so the low crossing uses base + max(0.1*delta, 0.10): the
    # fraction f10 at that level drives the onset chord below.
    # t10 is the first reading above that level after the last
    # reading below it at or before the walk-back departure (a
    # search from the series start finds early noise bumps
    # instead).  t90 is the first reading above the 90% level
    # after t10.
    t10 = None
    t90 = None
    t90_found = False
    f10 = 0.1
    if delta > 0:
        f10 = max(0.1, 0.10 / delta)
        lvl10 = base + f10 * delta
        i10 = None
        for i in range(dep, -1, -1):
            if sm[i] < lvl10:
                i10 = i
                break
        if i10 is None:
            t10 = at[0]
            i10 = -1
        else:
            t10 = at[i10 + 1] if i10 + 1 < m else at[i10]
        for i in range(i10 + 1, m):
            if sm[i] >= base + 0.9 * delta:
                t90 = at[i]
                t90_found = True
                break
        if t90 is None:
            t90 = at[-1]
    # Rise vs step in TIME: how long the transition takes against
    # the post-onset span.  A step crosses its band in a day or
    # two; a rise spends most of its post period inside it.
    if t10 is not None and t90 is not None and t90 > t10:
        trans_frac = (t90 - t10) / (at[-1] - onset) \
            if at[-1] > onset else 0.0
    else:
        trans_frac = 0.0
    # How much the level still climbs after the 10% crossing: for a
    # step the final level is already reached there (climb ~1), for
    # a rise it keeps climbing.  Measured from the final level so a
    # late walk-back departure cannot collapse it.
    climb = math.exp(fin_log - base - 0.1 * delta) if delta > 0 else 1.0
    is_rise = trans_frac >= 0.30 and climb >= 1.15
    if not is_rise:
        gaps = [at[k + 1] - at[k] for k in range(m - 1)]
        g_med = median(gaps) if gaps else 0.0
        gap_min = max(4.0, 3.0 * g_med)
        for i in range(dep, m - 1):
            if at[i] - at[dep] > 20.0:
                break
            if at[i + 1] - at[i] < gap_min:
                continue
            if sm[i] >= base + 0.5 * (fin_log - base):
                continue
            nxt = sm[i + 1:min(m, i + 4)]
            if not nxt or median(nxt) < base + 0.5 * (fin_log - base):
                continue
            onset = (at[i] + at[i + 1]) / 2.0
            break
        return ("step_stable", onset, dep)
    # Rise onset: the walk-back is late for a slow rise (it finds
    # where the level left the baseline, not where the ramp began).
    # Use the chord through the low and 90% crossings, extrapolated
    # back to the baseline: exact for a linear or two-stage ramp,
    # within tolerance for an accelerating or decelerating one,
    # and it does not depend on the walk-back at all — so a ramp
    # hidden inside an inactive gap still extrapolates back
    # across it.  Only when the 90% level was really crossed;
    # otherwise keep the walk-back onset.  Clamped to the series
    # start and never after the low crossing.
    if t10 is not None and t90_found and t90 is not None and \
            t90 > t10 and delta > 0 and f10 < 0.9:
        onset = min(max(t10 - f10 * (t90 - t10) / (0.9 - f10),
                        at[0]), t10)
    return ("sustained_rise", onset, dep)


def hump_as_spike(at, ay, dep, pre_med):
    """Safety net: a step-shaped split whose post group is really a
    hump (elevated middle, recovered end) is a spike.  The hump
    must start near the baseline -- a step's post region is already
    at its new level -- unless the hump is very strong (>=2x)."""
    post_y = ay[dep:]
    if len(post_y) < 10:
        return None
    win = 5
    sm = [median(post_y[i:i + win])
          for i in range(len(post_y) - win + 1)]
    if not sm:
        return None
    if max(sm) < pre_med + math.log(1.8):
        return None
    if median(post_y[-max(1, len(post_y) // 4):]) > \
            pre_med + math.log(1.35):
        return None
    imax = sm.index(max(sm))
    if imax > len(sm) - 2:
        return None
    if median(post_y[:3]) > pre_med + math.log(1.2) and \
            max(sm) < pre_med + math.log(2.0):
        return None
    a = dep + imax
    onset = (at[a - 1] + at[a]) / 2.0 if a > 0 else at[a]
    return ("spike_recovery", onset)


def tail_only(at, ay, act_t_all):
    """Rule C: a clear departure only at the very end, with 2-5
    elevated readings and under 7 days from the departure midpoint
    to the last active timestamp, is insufficient data.  The
    departure must still be elevated at the very last reading: a
    decay back to baseline is a restart transient, not rule C.
    A return to a sustained earlier high regime does not trigger
    it either."""
    m = len(ay)
    if m < 10:
        return False
    base = median(ay[:-5]) if m > 10 else median(ay)
    thr = base + math.log(1.2)
    if ay[m - 1] < base + math.log(1.15):
        return False
    j = m - 1
    if ay[j] <= thr and m >= 2 and ay[j - 1] > thr:
        j -= 1
    if ay[j] <= thr:
        return False
    cnt = 0
    dips = 0
    k = j
    first = j
    while k >= 0:
        if ay[k] > thr:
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
    if median(ay[first:j + 1]) < base + math.log(1.3):
        return False
    if ay[j] < base + math.log(1.15):
        return False
    t_first = at[first]
    pre_times = [tt for tt in act_t_all if tt < t_first]
    if not pre_times:
        return False
    t_pre = pre_times[-1]
    t_last = act_t_all[-1]
    if t_last - (t_pre + t_first) / 2.0 >= 7.0:
        return False
    tail_med = median(ay[first:j + 1])
    pre = ay[:first]
    for s in range(0, len(pre) - 9):
        if at[s + 9] - at[s] < 10.0:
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
    split = best_split(ac_t, ac_y)
    # A spike on an elevated post-shift level is swallowed by the
    # shift's own episode, so look for it on a detrended series
    # (post-split readings shifted down by the split's size) first;
    # a rise or step cannot fake a spike there, because a spike
    # must recover and neither does.
    spike = None
    if split is not None:
        d0, st0, pm0, fr0 = split
        if d0 >= STEP_MIN and fr0 >= STEP_FRAC:
            dy = [y - d0 if tt >= st0 else y
                  for tt, y in zip(ac_t, ac_y)]
            spike = find_spike(ac_t, dy, t_min=st0)
    if spike is None:
        spike = find_spike(ac_t, ac_y)
    if spike is not None:
        return spike
    if split is not None:
        d, split_time, pre_med, frac = split
        # The change must persist to the very end: the last few
        # readings, not the last fifth (a slow rise is still low
        # through most of its last fifth).
        last5 = median(ac_y[-5:])
        if d >= STEP_MIN and frac >= STEP_FRAC and \
                last5 - pre_med >= TAIL_END:
            label, onset, dep = label_split(ac_t, ac_y, split_time,
                                            pre_med)
            if label == "step_stable":
                post = [(ac_t[i], ac_y[i]) for i in range(len(ac_y))
                        if ac_t[i] >= split_time]
                mid = split_time + 0.5 * (ac_t[-1] - split_time)
                first_half = [yy for tt, yy in post if tt < mid]
                if len(first_half) >= 3 and \
                        median(first_half) < pre_med + math.log(1.15):
                    pass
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
