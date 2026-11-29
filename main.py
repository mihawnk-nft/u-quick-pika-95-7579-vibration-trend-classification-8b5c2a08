#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Pure Python 3.13 standard library. Reads one JSON line per case from
MAKEFUN_INPUT_DIR (default /input), writes {"label", "onset_time"} per case
to MAKEFUN_OUTPUT_DIR (default /output) with the same stem.

Method (log-space throughout; values are positive amplitudes):
  1. Isolated sensor glitches are removed: a reading far from BOTH the
     median of the readings before it and the median of the readings
     after it. Glitches still count as active timestamps.
  2. Low inactive floor readings are peeled off: sorted log-values are
     split into tight clusters at large gaps; clusters far below the top
     cluster's level are floor. Runs of floor readings are then judged
     by position: bracketed/suffix runs are inactive; a prefix run is
     inactive only when it is sparse, not flat, or far below the active
     level (a flat, normally-sampled prefix is a genuine pre-step
     plateau, which must be kept).
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data.
  4. Spike: one episode of >=3 readings above threshold over >=1.5
     days, peaking >=1.8x the LOCAL pre-episode baseline, with >=6
     pre-episode readings spanning >=10 days and a recovery to within
     1.35x of that baseline (strongest episode wins). An episode
     whose smoothed peak comes within a day of its start is a
     decaying restart transient, not a spike: a genuine spike rises
     to its peak over days.
  5. Step/rise: a split scan finds the largest persistent level shift,
     scored by shift size times the fraction of post readings above the
     pre median (so the split lands on the change, not before it).
     Rise vs step comes from the transition duration and the climb
     after the ramp. A step must show its new level in the first
     half of the post-split span, else it is not a confirmed change.
     Onset comes from a two-threshold walk-back on the
     rolling-median series. For a rise the onset is refined with a
     windowed quadratic hinge fit (flat baseline, then a quadratic
     rise): the hinge is used when it precedes the walk-back by
     5-12 days (the level crossing is simply late for a slow rise);
     a gap over 12 days means a flat elevated plateau sits between
     them, so the walk-back stays.
  6. Rule C: a clear departure only at the very end, with 2-5 elevated
     active readings and under 7 days from the departure midpoint to
     the last active timestamp, means insufficient_data (unless it is
     a decaying restart transient or a return to an earlier high
     regime).
  7. Otherwise no_change.
"""
import json
import math
import os
from statistics import median

LOG2 = math.log(2.0)
LOG3 = math.log(3.0)
GAP = 0.4  # log gap that splits value clusters


def detect_glitches(y, w=5):
    """Isolated readings far from both neighbouring medians."""
    n = len(y)
    bad = [False] * n
    for i in range(n):
        pre = [y[j] for j in range(max(0, i - w), i)]
        post = [y[j] for j in range(i + 1, min(n, i + w + 1))]
        if len(pre) < 3 and len(post) < 3:
            continue
        ok = True
        for grp in (pre, post):
            if len(grp) >= 3:
                if abs(y[i] - median(grp)) <= LOG3:
                    ok = False
                    break
        if ok:
            bad[i] = True
    return bad


def floor_clusters(y, glitch):
    """Tight value clusters far below the top cluster's level.

    Returns dict index -> cluster id (0 = lowest) for floor readings.
    """
    idx = [i for i in range(len(y)) if not glitch[i]]
    if len(idx) < 2:
        return {}
    sv = sorted((y[i], i) for i in idx)
    clusters = []
    cur = [sv[0]]
    for k in range(1, len(sv)):
        if sv[k][0] - sv[k - 1][0] >= GAP:
            clusters.append(cur)
            cur = [sv[k]]
        else:
            cur.append(sv[k])
    clusters.append(cur)
    if len(clusters) < 2:
        return {}
    top_med = median([v for v, _ in clusters[-1]])
    floor = {}
    for cid, cl in enumerate(clusters[:-1]):
        if max(v for v, _ in cl) <= top_med + math.log(0.45):
            for v, i in cl:
                floor[i] = cid
        else:
            break
    return floor


def floor_runs(low, y, t):
    """Decide which low readings are inactive floor (vs glitch/active).

    low: dict index -> cluster id. Runs are index-consecutive readings
    of one cluster. A run is floor when either:
    (a) its level is far below the levels temporally adjacent to it
        (much lower than BOTH sides when both exist) -- a floor block
        amid normal readings; a baseline block that merely precedes
        a rise or a step sits at its neighbours' level and is NOT
        floor; or
    (b) it is far below the global active median AND sampled much
        more sparsely than the active readings -- a staircase of floor
        readings while the machine is mostly off, whose every step
        sits close to the next so (a) cannot see it.
    """
    n = len(t)
    floor = set()
    if not low:
        return floor
    lows = sorted(low)
    runs = []
    a = p = lows[0]
    for i in lows[1:]:
        if i == p + 1 and low[i] == low[p]:
            p = i
        else:
            runs.append((a, p))
            a = p = i
    runs.append((a, p))
    nonlow = [i for i in range(n) if i not in low]
    act_med = median([y[i] for i in nonlow]) if nonlow else 0.0
    agaps = [t[nonlow[k + 1]] - t[nonlow[k]]
             for k in range(len(nonlow) - 1)]
    g_act = median(agaps) if agaps else 0.0
    for a, b in runs:
        if b - a + 1 < 2:
            continue  # isolated low reading: a glitch during activity
        run_level = median([y[i] for i in range(a, b + 1)])
        # Adjacent levels from NON-low readings only: a floor block's
        # own neighbours are often floor too, which would hide it.
        prev = [y[i] for i in range(a - 1, -1, -1)
                if i not in low][:5]
        nxt = [y[i] for i in range(b + 1, n) if i not in low][:5]
        sides = []
        if prev:
            sides.append(median(prev))
        if nxt:
            sides.append(median(nxt))
        if sides and run_level < min(sides) + math.log(0.25):
            floor.update(range(a, b + 1))
            continue
        if not sides:
            continue  # the whole series is one low run: the baseline
        rg = [t[k + 1] - t[k] for k in range(a, b)]
        g_run = median(rg) if rg else 0.0
        if (run_level < act_med + math.log(0.1) and g_act > 0 and
                g_run > 3.0 * g_act):
            floor.update(range(a, b + 1))
    return floor


def find_episodes(ac_t, ac_y, thr):
    """Maximal runs above thr, tolerating up to 2 readings below inside."""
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


def detect_spike(ac_t, ac_y):
    """A genuine multi-reading, multi-day elevation that peaks and then
    recovers toward the earlier baseline.

    The pre-episode baseline is LOCAL (readings in the 20 days before
    the episode): a step's post region must not count as the baseline
    of a later cycle peak. Only readings actually above the threshold
    count toward the episode's size and span, so a lone glitch plus
    tolerated fillers cannot form a spike. If several episodes
    qualify, the strongest (highest peak ratio) wins.
    """
    m = len(ac_y)
    if m < 15:
        return None
    gmed = median(ac_y)
    thr = gmed + math.log(1.3)
    best = None
    for a, b in find_episodes(ac_t, ac_y, thr):
        above = [i for i in range(a, b + 1) if ac_y[i] > thr]
        if len(above) < 3:
            continue
        if ac_t[above[-1]] - ac_t[above[0]] < 1.5:
            continue
        pre = ac_y[:a]
        if len(pre) < 6 or (ac_t[a - 1] - ac_t[0]) < 10.0:
            continue
        # confirmed-change shape: at least 7 readings at/after onset
        # spanning at least 14 days (episode + recovery).
        post_on = [i for i in range(a, m)]
        if len(post_on) < 7 or ac_t[-1] - ac_t[a] < 14.0:
            continue
        post = ac_y[b + 1:]
        if len(post) < 3:
            continue
        loc = [ac_y[i] for i in range(a) if ac_t[a] - ac_t[i] <= 20.0]
        lpre = median(loc) if len(loc) >= 3 else median(pre)
        peak = max(ac_y[i] for i in above)
        if peak < lpre + math.log(1.8):
            continue
        if median(post) > lpre + math.log(1.35):
            continue
        # Restart transient vs spike: a genuine spike rises to its
        # peak over days; a transient decays from the restart, so
        # its smoothed peak sits at (or within a day of) the
        # episode's start.
        esm = smooth5(ac_y[a:b + 1])
        pk_i = esm.index(max(esm))
        if ac_t[a + pk_i] - ac_t[a] < 1.0:
            continue
        ratio = peak - lpre
        if best is None or ratio > best[0]:
            best = (ratio, a)
    if best is None:
        return None
    _, a = best
    onset = (ac_t[a - 1] + ac_t[a]) / 2.0 if a > 0 else ac_t[a]
    return ("spike_recovery", onset)


def split_scan(ac_t, ac_y):
    """Best persistent level shift. Score = shift x fraction of post
    readings above the pre median, so the split lands on the change.
    Returns (d, split_time, pre_median, frac) or None."""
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


def smooth5(vals):
    """Rolling median (window 5) of a log series."""
    out = []
    for i in range(len(vals)):
        lo = max(0, i - 2)
        hi = min(len(vals), i + 3)
        out.append(median(vals[lo:hi]))
    return out


def walk_back_tol(vals, si, thr, tol=2):
    """Walk back from si while values stay above thr, tolerating up
    to `tol` consecutive values at or below it (a single cycle dip
    must not stop the walk). Returns the departure index."""
    k = si
    below = 0
    last = si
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


def solve3(mat, vec):
    """Solve a 3x3 linear system by Gaussian elimination."""
    m3 = [row[:] + [bb] for row, bb in zip(mat, vec)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m3[r][c]))
        m3[c], m3[p] = m3[p], m3[c]
        if abs(m3[c][c]) < 1e-12:
            return None
        for r in range(3):
            if r != c:
                f = m3[r][c] / m3[c][c]
                for k in range(c, 4):
                    m3[r][k] -= f * m3[c][k]
    return [m3[i][3] / m3[i][i] for i in range(3)]


def qhinge_onset(ac_t, sm, walk_onset):
    """Onset of a rise from a quadratic hinge fit.

    Model: y = a + b*u + c*u^2 with u = max(0, t - t0). The quadratic
    term absorbs acceleration (convex) or deceleration (concave),
    so t0 is not biased the way a straight-line hinge is. The fit
    runs only over the early rise (up to the walk-back onset + 25
    days, or until the series reaches 70% of its final level), so a
    saturated tail cannot drag t0 early. Returns None when the fit
    is degenerate.
    """
    n = len(ac_t)
    sm0 = median(sm[: max(1, n // 4)])
    smf = median(sm[int((n - 1) * 0.9):])
    t_end = walk_onset + 25.0
    for i in range(n):
        if sm[i] >= sm0 + 0.7 * (smf - sm0):
            t_end = min(t_end, ac_t[i])
            break
    idx = [i for i in range(n) if ac_t[i] <= t_end]
    if len(idx) < 12:
        return None
    # Bound the cost for very dense series (up to 30000 readings):
    # subsample the fit window to ~300 points; the smoothed series
    # is dense enough that this does not change the fit.
    if len(idx) > 300:
        stride = len(idx) // 300
        idx = idx[::stride]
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
        coef = solve3(mat, tv)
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


def classify_step_rise(ac_t, ac_y, split_time, pre_med):
    """Classify a validated split as step/rise and estimate onset.

    Onset comes from a two-threshold walk-back on the smoothed
    series: a high threshold finds the departure region, a low one
    (baseline + max(0.10 log, 2 robust sigmas)) finds where the
    series first left the baseline. Smoothing keeps daily/weekly
    cycles and single dips from pulling the onset back.
    """
    m = len(ac_t)
    sm = smooth5(ac_y)
    sm0 = median(sm[: max(1, m // 4)])
    mad = median([abs(x - sm0) for x in sm[: max(1, m // 4)]])
    sig = 1.4826 * mad
    si = 0
    while si < m and ac_t[si] < split_time:
        si += 1
    if si >= m:
        si = m - 1
    thr_hi = sm0 + max(0.35, 4 * sig)
    thr_lo = sm0 + max(0.10, 2 * sig)
    dep = walk_back_tol(sm, si, thr_hi)
    dep = walk_back_tol(sm, dep, thr_lo)
    if dep > 0:
        onset = (ac_t[dep - 1] + ac_t[dep]) / 2.0
    else:
        onset = ac_t[dep]
    # Rise vs step: how long the transition takes, and how much the
    # level climbs after the ramp.
    late = median([math.exp(v) for v in ac_y[-max(1, (15 * m) // 100):]])
    base_v = math.exp(sm0)
    lvl90 = base_v + 0.9 * (late - base_v)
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
        early = median(near) if near else late
    climb = (late / early) if early > 0 else 1.0
    is_rise = trans_frac >= 0.25 and climb >= 1.3
    if not is_rise:
        fin_log = median(sm[int((m - 1) * 0.9):])
        # Skip a flat pre-change bump: if the level at dep is still
        # far below the final level and the series is flat after dep,
        # the walk-back stopped on a cycle peak or an operating-level
        # bump, not the change. Move dep forward to where a genuine
        # climb (>= 0.15 log over 5 days) starts.
        if sm[dep] < sm0 + 0.5 * (fin_log - sm0):
            for i in range(dep, m):
                if ac_t[i] - ac_t[dep] > 20.0:
                    break
                j = i
                while j + 1 < m and ac_t[j + 1] - ac_t[i] <= 5.0:
                    j += 1
                if j > i and ac_t[j] - ac_t[i] >= 3.0 and \
                        sm[j] - sm[i] >= 0.15 and sm[i] >= sm0 + 0.05:
                    dep = i
                    break
        if dep > 0:
            onset = (ac_t[dep - 1] + ac_t[dep]) / 2.0
        else:
            onset = ac_t[dep]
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
            if sm[i] >= sm0 + 0.5 * (fin_log - sm0):
                continue
            if sm[i + 1] < sm0 + 0.5 * (fin_log - sm0):
                continue
            onset = (ac_t[i] + ac_t[i + 1]) / 2.0
            break
        return ("step_stable", onset, dep)
    # Rise onset: the level crossing is late for a slow rise, so
    # refine with the quadratic hinge when it precedes the
    # walk-back by 5-12 days. A gap over 12 days means a flat
    # elevated plateau (a recurring operating level) sits between
    # them, so the walk-back onset is the real departure.
    qh = qhinge_onset(ac_t, sm, onset)
    if qh is not None:
        gap = onset - qh
        if 5.0 < gap <= 12.0:
            onset = qh
    return ("sustained_rise", onset, dep)


def hump_is_spike(ac_t, ac_y, dep, pre_med):
    """Safety net: a step-shaped split whose post group is really a
    hump (elevated middle, recovered end) is a spike."""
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
    if median(post_y[-max(1, len(post_y) // 4):]) > pre_med + math.log(1.35):
        return None
    imax = sm.index(max(sm))
    if imax > len(sm) - 2:
        return None
    a = dep + imax
    onset = (ac_t[a - 1] + ac_t[a]) / 2.0 if a > 0 else ac_t[a]
    return ("spike_recovery", onset)


def rule_c(ac_t, ac_y, act_t_all):
    """Tail-only departure with 2-5 elevated readings -> insufficient."""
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
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = [math.log(x) if x > 0 else -30.0 for x in v]
    glitch = detect_glitches(y)
    low = floor_clusters(y, glitch)
    floor = floor_runs(low, y, t)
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
    spike = detect_spike(ac_t, ac_y)
    if spike is not None:
        return spike
    best = split_scan(ac_t, ac_y)
    if best is not None:
        d, split_time, pre_med, frac = best
        last20 = median(ac_y[(4 * len(ac_y)) // 5:])
        if d >= math.log(1.16) and frac >= 0.75 and \
                last20 - pre_med >= math.log(1.10):
            label, onset, dep = classify_step_rise(ac_t, ac_y, split_time,
                                                   pre_med)
            if label == "step_stable":
                # A step must show its new level in the first half of
                # the post-split span. A split whose elevation is
                # only at the tail is not a confirmed change (rule C
                # may apply instead). This is checked against the
                # split, not the walk-back onset, so a slightly early
                # onset estimate cannot void a genuine step.
                post = [(ac_t[i], ac_y[i]) for i in range(len(ac_y))
                        if ac_t[i] >= split_time]
                mid = split_time + 0.5 * (ac_t[-1] - split_time)
                first_half = [yy for tt, yy in post if tt < mid]
                if len(first_half) >= 3 and \
                        median(first_half) < pre_med + math.log(1.15):
                    pass  # fall through to rule C / no_change
                else:
                    hump = hump_is_spike(ac_t, ac_y, dep, pre_med)
                    if hump is not None:
                        return hump
                    return (label, onset)
            else:
                return (label, onset)
    if rule_c(ac_t, ac_y, act_t_all):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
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
