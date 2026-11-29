"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
per matching .out file in MAKEFUN_OUTPUT_DIR (default /output).
Stdlib only. Deterministic: two runs write identical bytes.
"""
import json, math, os, statistics as st


def floor_mask(t, v):
    """True where a reading is a low inactive-floor reading, else False."""
    sv = sorted(v)
    n = len(v)
    q90 = sv[min(n - 1, int(0.9 * n))]
    best = None
    for i in range(n - 1):
        lo, hi = sv[i], sv[i + 1]
        if hi <= q90 and hi > lo and hi / lo > 1.4 and (best is None or hi / lo > best[0]):
            best = (hi / lo, (lo * hi) ** 0.5)
    if not best:
        return [False] * n
    thr = best[1]
    low = [x < thr for x in v]
    if sum(low) == 0 or sum(low) == n:
        return [False] * n
    li = max(i for i, f in enumerate(low) if f)
    hi_n = sum(1 for f in low if not f)
    frac = sum(1 for i, f in enumerate(low) if not f and i < li) / max(1, hi_n)
    span = t[li] - min(t[i] for i, f in enumerate(low) if f)
    gap = 0.0
    for i in range(n - 1):
        if low[i] != low[i + 1]:
            gap = max(gap, t[i + 1] - t[i])
    tot = t[-1] - t[0]
    if frac > 0.05 or span > 0.6 * tot or gap > 0.2 * tot:
        return low
    return [False] * n


def med3(v):
    """3-point running median (glitch removal), endpoints use nearest 2."""
    out = []
    for i in range(len(v)):
        a = v[i - 1] if i > 0 else v[i]
        b = v[i]
        c = v[i + 1] if i < len(v) - 1 else v[i]
        out.append(st.median([a, b, c]))
    return out


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b


def l1(xs, m):
    return sum(abs(x - m) for x in xs)


def raw_spike(ta, vf):
    """Rolling-median spike detector on the active series; returns onset or None."""
    import bisect as _bi
    n = len(vf)
    gaps = sorted(ta[i + 1] - ta[i] for i in range(n - 1))
    mg = gaps[len(gaps) // 2] if gaps else 1.0
    hw = max(7, int(15.0 / max(mg, 1e-9)))
    base = []
    win = sorted(vf[:min(n, hw + 1)])
    for i in range(n):
        m = len(win)
        base.append(win[m // 2] if m % 2 else 0.5 * (win[m // 2 - 1] + win[m // 2]))
        if i - hw >= 0:
            j = _bi.bisect_left(win, vf[i - hw])
            del win[j]
        if i + hw + 1 < n:
            _bi.insort(win, vf[i + hw + 1])
    j = 0
    while j < n:
        if vf[j] > 1.4 * base[j]:
            k = j
            while k < n and vf[k] > 1.4 * base[k]:
                k += 1
            if k - j >= 4 and (ta[k - 1] - ta[j]) >= 2.0:
                run_med = st.median(vf[j:k])
                run_base = st.median(base[j:k])
                if run_med > 1.7 * run_base:
                    rec = [jj for jj in range(k, min(n, k + 12)) if vf[jj] <= 1.25 * base[jj]]
                    if len(rec) >= 4:
                        o = (ta[j - 1] + ta[j]) / 2 if j > 0 else ta[0]
                        pre = [x for x in ta if x < o]
                        post = [x for x in ta if x >= o]
                        if len(pre) >= 6 and len(post) >= 7 and (post[-1] - post[0]) >= 14:
                            return o
            j = k
        else:
            j += 1
    return None


def classify(t, v):
    fm = floor_mask(t, v)
    ta = [tj for tj, f in zip(t, fm) if not f]
    va = [vj for vj, f in zip(v, fm) if not f]
    if len(ta) < 4:
        return ("insufficient_data", None)
    if max(va) / min(va) < 2.0 and max(va) < 0.15:
        return ("insufficient_data", None)
    if len(ta) < 15:
        return ("insufficient_data", None)
    if ta[-1] - ta[0] < 14:
        return ("insufficient_data", None)
    vf = med3(va)
    n = len(vf)
    for i in (0, n - 1):
        m = st.median(vf[max(0, i - 2):i + 3])
        if vf[i] > 1.5 * m or vf[i] < m / 1.5:
            vf[i] = m
    y = [math.log(x) for x in vf]
    # Rule C tail check: 2-5 elevated readings touching the end, <7 days.
    L0c = st.median(vf)
    run = []
    for j in range(n - 1, -1, -1):
        if vf[j] > 1.5 * L0c:
            run.append(j)
        else:
            break
    if 2 <= len(run) <= 5:
        j0 = min(run)
        t_first = ta[j0]
        t_prev = ta[j0 - 1] if j0 > 0 else t_first
        if ta[-1] - (t_prev + t_first) / 2 < 7:
            return ("insufficient_data", None)
    # Log-space equal-count bin medians.
    B = min(40, max(8, n // 10))
    per = n // B
    rem = n % B
    bins = []
    idx = 0
    for b in range(B):
        sz = per + (1 if b < rem else 0)
        j = idx + sz
        idx = j
        bins.append((b, st.median(y[j - sz:j]), j - sz, j))
    bm = [b[1] for b in bins]
    # Step scan: best single split by L1 cost.
    best_step = None
    for k in range(1, B):
        m1 = st.median(bm[:k])
        m2 = st.median(bm[k:])
        cc = l1(bm[:k], m1) + l1(bm[k:], m2)
        if best_step is None or cc < best_step[0]:
            best_step = (cc, k, m2 - m1)
    # Rise scan: flat then linear, L1 cost.
    best_rise = None
    for k in range(2, B - 2):
        m1 = st.median(bm[:k])
        a, b = linfit(list(range(k, B)), bm[k:])
        cc = l1(bm[:k], m1) + sum(abs(bm[i] - (a + b * i)) for i in range(k, B))
        if best_rise is None or cc < best_rise[0]:
            best_rise = (cc, k, (a + b * (B - 1)) - m1, (a + b * k) - m1)
    # Spike scan: best interior elevated interval that recovers.
    best_spike = None
    for a in range(1, B - 1):
        for c in range(a + 1, B):
            inn = bm[a:c]
            out = bm[:a] + bm[c:]
            if len(inn) < 1 or len(out) < 3:
                continue
            mi = st.median(inn)
            mo = st.median(out)
            mb = st.median(bm[:a])
            ma = st.median(bm[c:])
            if abs(mb - ma) > 0.65 * abs(mi - mo):
                continue
            cc = l1(inn, mi) + l1(out, mo)
            if best_spike is None or cc < best_spike[0]:
                best_spike = (cc, a, c, mi - mo)
    # Spike raw-data verification: >=4 elevated readings spanning >=2 days.
    spike_verified = False
    spike_L0s = None
    if best_spike:
        a, c = best_spike[1], best_spike[2]
        ia, ic = bins[a][2], bins[c - 1][3]
        out_vals = [vf[j] for j in range(n) if j < ia or j >= ic]
        L0s = st.median(out_vals) if out_vals else st.median(vf)
        spike_L0s = L0s
        el = [(ta[j], vf[j]) for j in range(ia, ic) if vf[j] > 1.4 * L0s]
        spike_verified = len(el) >= 4 and (el[-1][0] - el[0][0]) >= 2.0
    # Decision: step, then rise, then spike on cost ties; spike preferred
    # when its cost is within 1.35x of the best candidate's cost.
    step_ok = best_step[2] >= 0.14
    rise_ok = best_rise[2] >= 0.40 and best_rise[3] <= 0.75 * best_rise[2]
    spike_ok = best_spike is not None and abs(best_spike[3]) >= 0.14
    cands = []
    if step_ok:
        cands.append((best_step[0], 0, 'step_stable', best_step[1]))
    if rise_ok:
        cands.append((best_rise[0], 1, 'sustained_rise', best_rise[1]))
    if spike_ok and spike_verified:
        cands.append((best_spike[0], 2, 'spike_recovery', best_spike[1]))
    if not cands:
        o = raw_spike(ta, vf)
        if o is not None:
            return ("spike_recovery", round(o, 4))
        return ("no_change", None)
    cands.sort()
    cost, _, label, kbin = cands[0]
    sp = [c for c in cands if c[2] == 'spike_recovery']
    if sp and sp[0][0] <= 1.35 * cost:
        cost, _, label, kbin = sp[0]

    # Refine onset on the raw (de-glitched) series.
    onset = None
    if label == 'step_stable':
        lo = max(6, bins[kbin][2] - (n // B))
        hi = min(n - 7, bins[kbin][3] + (n // B))
        sd = max(1, n // 1000)
        td = ta[::sd]
        yd = y[::sd]
        nd = len(yd)
        lod = max(6, lo // sd)
        hid = min(nd - 7, hi // sd)
        best = None
        for k in range(lod, hid + 1):
            m1 = st.median(yd[:k])
            m2 = st.median(yd[k:])
            cc = l1(yd[:k], m1) + l1(yd[k:], m2)
            if best is None or cc < best[0]:
                best = (cc, k)
        k = best[1]
        onset = (td[k - 1] + td[k]) / 2
        # Override: one large abrupt adjacent jump is the step.
        bj = None
        for kk in range(max(1, lo), min(n - 1, hi) + 1):
            dj = abs(y[kk] - y[kk - 1])
            if bj is None or dj > bj[0]:
                bj = (dj, kk)
        if bj and math.exp(bj[0]) >= 1.8:
            o2 = (ta[bj[1] - 1] + ta[bj[1]]) / 2
            if abs(o2 - onset) > 4:
                onset = o2
    elif label == 'sustained_rise':
        # Value-space scan on a downsampled copy (<=600 pts) for the breakpoint.
        sd = max(1, n // 600)
        td = ta[::sd]
        vd = vf[::sd]
        nd = len(vd)
        bestv = None
        for k in range(6, nd - 6):
            m = st.median(vd[:k])
            xs2 = td[k:]
            ys2 = vd[k:]
            n2 = len(xs2)
            mx = sum(xs2) / n2
            my = sum(ys2) / n2
            sxx = sum((x - mx) ** 2 for x in xs2)
            sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs2, ys2))
            b2 = sxy / sxx if sxx else 0.0
            a2 = my - b2 * mx
            cc = sum(abs(v - m) for v in vd[:k]) + sum(abs(yy - (a2 + b2 * x)) for x, yy in zip(xs2, ys2))
            if bestv is None or cc < bestv[0]:
                bestv = (cc, k)
        k = bestv[1]
        L0 = st.median(vf[:max(4, n // 4)])
        bt = td[k]
        xs = []
        ys = []
        for j in range(n):
            if ta[j] >= bt and 1.3 * L0 < vf[j] < 3.0 * L0:
                xs.append(ta[j])
                ys.append(vf[j])
        if len(xs) < 4:
            xs = []
            ys = []
            for j in range(n):
                if ta[j] >= bt and vf[j] > 1.3 * L0:
                    xs.append(ta[j])
                    ys.append(vf[j])
        # Window 30th-percentile line (robust to operating-level readings);
        # its intersection with the baseline level is the onset.
        pts = []
        if len(xs) >= 4:
            t0, t1 = xs[0], xs[-1]
            for w in range(5):
                a1 = t0 + (t1 - t0) * w / 5
                b1 = t0 + (t1 - t0) * (w + 1) / 5
                vals = [yy for xx, yy in zip(xs, ys) if a1 <= xx < b1]
                if len(vals) >= 2:
                    vals.sort()
                    pts.append(((a1 + b1) / 2, vals[int(0.3 * (len(vals) - 1))]))
        if len(pts) >= 3:
            a, b = linfit([p[0] for p in pts], [p[1] for p in pts])
            if b > 0:
                x0 = (L0 - a) / b
                if ta[0] <= x0 <= ta[-1]:
                    onset = min(ta[-1], x0 + 1.0)
        if onset is None and len(xs) >= 4:
            a, b = linfit(xs, ys)
            if b > 0:
                x0 = (L0 - a) / b
                if ta[0] <= x0 <= ta[-1]:
                    onset = x0
        if onset is None:
            onset = (td[k - 1] + td[k]) / 2
    else:  # spike_recovery
        a, c = best_spike[1], best_spike[2]
        ia, ic = bins[a][2], bins[c - 1][3]
        j0 = None
        for thr in (1.8, 1.4):
            for j in range(ia, ic):
                if vf[j] > thr * spike_L0s:
                    j0 = j
                    break
            if j0 is not None:
                break
        if j0 is None:
            j0 = ia
        onset = (ta[j0 - 1] + ta[j0]) / 2 if j0 > 0 else ta[0]
    # Rule C / confirmation, with an operating-level guard: a post-onset level
    # inside the pre-onset normal range is no_change, not insufficient_data.
    def guard():
        pre_v = [vf[j] for j in range(n) if ta[j] < onset]
        post_v = [vf[j] for j in range(n) if ta[j] >= onset]
        q90 = sorted(pre_v)[int(0.9 * (len(pre_v) - 1))] if pre_v else 0
        if post_v and st.median(post_v) <= 1.25 * q90:
            return ("no_change", None)
        return ("insufficient_data", None)
    kpost = sum(1 for tj in ta if tj > onset)
    if kpost <= 5 and (ta[-1] - onset) < 7:
        o = raw_spike(ta, vf)
        if o is not None:
            return ("spike_recovery", round(o, 4))
        return guard()
    pre = [tj for tj in ta if tj < onset]
    post = [tj for tj in ta if tj >= onset]
    if len(pre) < 6 or len(post) < 7 or (post[-1] - post[0]) < 14:
        o = raw_spike(ta, vf)
        if o is not None:
            return ("spike_recovery", round(o, 4))
        return guard()
    return (label, round(onset, 4))


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(ind, name), "r", encoding="utf-8") as f:
                d = json.load(f)
            lab, on = classify([float(x) for x in d["timestamps"]],
                               [float(x) for x in d["values"]])
        except Exception:
            lab, on = ("no_change", None)
        with open(os.path.join(outd, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
