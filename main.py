"""Vibration Trend Classification and Onset Estimation.

Reads one case (a JSON object with equal-length "timestamps" and "values"
arrays) from each .in file in MAKEFUN_INPUT_DIR and writes a JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python standard library, deterministic.
"""

import json
import math
import os
from statistics import median

LN = math.log


# ---------------------------------------------------------------- helpers

def mad_sigma(xs, med=None):
    """Robust noise scale of a sample from its median absolute deviation."""
    if not xs:
        return 0.0
    m = median(xs) if med is None else med
    return 1.4826 * median([abs(x - m) for x in xs])


def find_floor_threshold(values):
    """Return the largest value that still counts as a low inactive (floor)
    reading, or None when the series shows no separated floor cluster.

    Floor readings form a tight low cluster split from the active readings
    by a wide multiplicative gap in the sorted values.
    """
    s = sorted(values)
    n = len(s)
    if n < 6:
        return None
    best = None  # (ratio, split_index)
    for i in range(1, n - 4):
        lower_n = i + 1
        if lower_n < 2:
            continue
        if s[i] <= 0:
            continue
        ratio = s[i + 1] / s[i]
        if ratio >= 1.45 and (best is None or ratio > best[0]):
            best = (ratio, i)
    if best is None:
        return None
    _, i = best
    lower = s[: i + 1]
    upper = s[i + 1:]
    # the low cluster must be tight and clearly below the active level
    if lower[-1] / lower[0] > 12.0:
        return None
    if median(upper) / median(lower) < 2.0:
        return None
    return lower[-1]


def glitch_flags(xs):
    """Flag isolated single readings that disagree wildly with their
    neighbours while the neighbours agree with each other."""
    m = len(xs)
    flags = [False] * m
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        neigh = [xs[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if abs(xs[i] - med) > LN(2.2) and (max(neigh) - min(neigh)) < LN(2.0):
            flags[i] = True
    return flags


# ---------------------------------------------------------------- analysis

def cusum_split(xs):
    """Index k maximising the upward mean shift between xs[:k] and xs[k:],
    with its weighted score.  O(n) via prefix sums."""
    m = len(xs)
    pref = [0.0]
    for x in xs:
        pref.append(pref[-1] + x)
    total = pref[m]
    best_k, best_s = None, 0.0
    for k in range(6, m - 2):
        diff = (total - pref[k]) / (m - k) - pref[k] / k
        if diff <= 0:
            continue
        s = diff * math.sqrt(k * (m - k) / m)
        if s > best_s:
            best_s, best_k = s, k
    return best_k, best_s


def onset_index(xs, k, theta, max_back=200):
    """Walk back from the detected change index k: the onset is the first
    index whose preceding 5 readings are no longer above theta, i.e. the
    last index that still belongs to the baseline."""
    j = k
    steps = 0
    while j > 1 and steps < max_back:
        if median(xs[max(0, j - 5):j]) > theta:
            j -= 1
            steps += 1
        else:
            break
    return j


def analyse(ts, vs):
    """Return (label, onset_time) for one raw case."""
    n = len(ts)
    floor_max = find_floor_threshold(vs)
    active = [(ts[i], vs[i]) for i in range(n)
              if floor_max is None or vs[i] > floor_max]

    # Rule A: fewer than 15 active readings.
    if len(active) < 15:
        return "insufficient_data", None
    # Rule B: active readings span less than 14 days.
    if active[-1][0] - active[0][0] < 14.0:
        return "insufficient_data", None

    at = [p[0] for p in active]
    xs_all = [LN(p[1]) for p in active]
    flags = glitch_flags(xs_all)
    clean = [(at[i], xs_all[i]) for i in range(len(at)) if not flags[i]]
    if len(clean) < 12:
        clean = list(zip(at, xs_all))
    ct = [p[0] for p in clean]
    xs = [p[1] for p in clean]
    m = len(xs)

    # ---- sustained change scan (step / rise) ------------------------------
    k, _ = cusum_split(xs)
    step = None
    if k is not None:
        pre, post = xs[:k], xs[k:]
        base = median(xs[: max(6, k // 2)])
        d_med = median(post) - base
        sig = mad_sigma(pre, median(pre)) or mad_sigma(xs)
        thresh = max(LN(1.20), 2.8 * sig * math.sqrt(1.0 / k + 1.0 / (m - k)))
        if d_med > thresh:
            step = (k, base, d_med, sig)

    # ---- spike scan on binned medians -------------------------------------
    spike = None
    bsize = 5
    bins = []
    for i in range(0, m, bsize):
        seg = xs[i:i + bsize]
        bins.append((median(ct[i:i + bsize]), median(seg), len(seg)))
    if len(bins) >= 6:
        meds = sorted(b[1] for b in bins)
        low_level = meds[len(meds) // 4]
        pk = max(range(len(bins)), key=lambda i: bins[i][1])
        elev = bins[pk][1] - low_level
        lower_bins = meds[: max(3, (3 * len(meds)) // 5)]
        sig_b = mad_sigma(lower_bins, median(lower_bins)) or 0.05
        if elev > max(LN(1.45), 3.0 * sig_b) and pk < len(bins) - 1:
            thr_b = low_level + 0.5 * elev
            lo_b = pk
            while lo_b > 0 and bins[lo_b - 1][1] > thr_b:
                lo_b -= 1
            hi_b = pk
            while hi_b < len(bins) - 1 and bins[hi_b + 1][1] > thr_b:
                hi_b += 1
            if hi_b < len(bins) - 1 and lo_b >= 1:  # elevation is mid-series
                tail = [b[1] for b in bins[hi_b + 1:]]
                tail_level = median(tail)
                pre_level = median([b[1] for b in bins[:lo_b]])
                # a recurring pattern (cycle, alternating regimes) is not a
                # spike: its elevated bins form several separate blocks
                def count_blocks(seg):
                    runs, prev = 0, False
                    for x in seg:
                        if x > thr_b and not prev:
                            runs += 1
                        prev = x > thr_b
                    return runs

                pre_bins = [b[1] for b in bins[:lo_b]]
                outside = pre_bins + tail
                frac_above = sum(1 for x in outside if x > thr_b) / len(outside)
                blocks_out = count_blocks(pre_bins) + count_blocks(tail)
                count = sum(b[2] for b in bins[lo_b:hi_b + 1])
                span = ct[min(m - 1, (hi_b + 1) * bsize - 1)] - ct[lo_b * bsize]
                if (tail_level <= low_level + 0.45 * elev
                        and pre_level <= low_level + 0.45 * elev
                        and frac_above <= 0.25 and blocks_out <= 2
                        and count >= 4 and span >= 1.0):
                    spike = (lo_b, low_level, elev, tail_level)

    # ---- decide ------------------------------------------------------------
    if spike is not None:
        lo_b, low_level, elev, tail_level = spike
        j0 = lo_b * bsize
        base_spike = median(xs[:j0]) if j0 >= 6 else low_level
        theta_s = base_spike + max(0.10, 0.25 * elev)
        j = onset_index(xs, j0, theta_s)
        onset = (ct[j - 1] + ct[j]) / 2.0 if j > 0 else ct[0]
        if step is None:
            return "spike_recovery", onset
        # both patterns fired: the spike wins when its tail truly recovers
        if tail_level <= low_level + 0.45 * elev:
            return "spike_recovery", onset

    if step is None:
        return "no_change", None

    k, base, d_med, sig = step
    theta = base + max(0.10, 0.12 * d_med)
    j = onset_index(xs, k, theta)
    onset = (ct[j - 1] + ct[j]) / 2.0 if j > 0 else ct[0]

    # Rule C: a clear upward departure only at the very end, with 2 to 5
    # elevated active readings (glitches excluded) and a short tail window.
    elevated = m - j
    if 2 <= elevated <= 5 and j >= 0.6 * m:
        first_elev = ct[j]
        pre_times = [t for t in at if t < first_elev]
        if pre_times:
            mid = (pre_times[-1] + first_elev) / 2.0
            if at[-1] - mid < 7.0:
                return "insufficient_data", None

    post = xs[j:]
    third = max(3, len(post) // 3)
    rise = median(post[-third:]) - median(post[third:2 * third])
    rise_thresh = max(0.12, 0.30 * d_med,
                      2.5 * sig * math.sqrt(2.0 / third))
    label = "step_stable"
    if rise > rise_thresh:
        label = "sustained_rise"
    else:
        k2, _ = cusum_split(post) if len(post) >= 12 else (None, 0.0)
        if k2 is not None:
            d2 = median(post[k2:]) - median(post[:k2])
            if d2 > max(LN(1.25), 2.8 * sig * math.sqrt(1.0 / k2 + 1.0 / (len(post) - k2))):
                label = "sustained_rise"
    return label, onset


# ---------------------------------------------------------------- driver

def solve_case(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = analyse(ts, vs)
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(onset, 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        answer = solve_case(data)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
