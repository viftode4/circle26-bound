"""End-to-end check of the transition-cycle cell matrices (T <= 14 cover) against REAL cells.
referee26b, 7 Dec 2026.

Each entry E of interval_cell_matrix(h, sp, prices, corner, rows, cols) claims: for every convex cell
containing its disk (radius r), with one wall edge (corner = 0) or two wall edges meeting at a square
corner (corner = 1), whose exterior half-angles (in units of pi) at the transition vertices lie in
  left  in [1/2 - hi_row, 1/2 - lo_row],   right in [lo_col, hi_col],
and with m sides in total,   2 h r - h^2 A + sum_e p_e x_e - sp m  <=  E / 10^12.
Wall edges have length <= 1 and r <= 1/2. For corner cells the two prices may go on either edge.

Here we build real polygons: wall line(s), the two transition sides (lines through the wall vertices at
the given angles, at distance r + s from the centre, s >= 0), and k free sides tangent to the disk.
The disk may sit above the wall (gap g >= 0). The polygon is the exact half-plane intersection; its
side count, wall-edge lengths and area are measured on the polygon itself. A candidate whose wall vertex
is cut away by a free side is rejected (its transition angle would not be the one in the box).
We maximise the charge over everything (angles inside the box, r, g, s, free normals) with Powell from
tangential starts and random starts. A value above E/10^12 is a false entry.

usage: tcverify.py tcm.pkl out.pkl [workers] [mmax]
"""
import sys, math, pickle, random, time
import numpy as np
from scipy.optimize import minimize

SCALE = 10**12
BIG = 6.0


def clip(poly, a, b, c):
    """Keep a*x + b*y <= c."""
    out = []
    n = len(poly)
    for i in range(n):
        P = poly[i]; Q = poly[(i + 1) % n]
        fp = a * P[0] + b * P[1] - c; fq = a * Q[0] + b * Q[1] - c
        if fp <= 0:
            out.append(P)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
    return out


def area_sides(poly):
    n = len(poly)
    A = 0.0
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        A += x1 * y2 - x2 * y1
    # side count: drop zero-length edges and straight vertices
    pts = []
    for p in poly:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-10:
            pts.append(p)
    while len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-10:
        pts.pop()
    m = 0
    n = len(pts)
    for i in range(n):
        a = pts[i - 1]; b = pts[i]; c = pts[(i + 1) % n]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cr) > 1e-13:
            m += 1
    return A / 2, m


def cell(params, corner, k):
    """Return (polygon, r, x-tuple) or None if infeasible."""
    aL, aR, r, g1, g2, s1, s2 = params[:7]
    psis = params[7:7 + k]
    if r <= 0 or not (0 < aL < 0.5 and 0 < aR < 0.5):
        return None
    if corner == 0:
        c = (0.0, r + g1)
        thL = math.pi * (1 - 2 * aL); thR = math.pi * (1 - 2 * aR)
        nL = (math.sin(thL), -math.cos(thL))          # inward
        nR = (-math.sin(thR), -math.cos(thR))         # inward
        p = (nL[0] * c[0] + nL[1] * c[1] - r - s1) / nL[0]
        q = (nR[0] * c[0] + nR[1] * c[1] - r - s2) / nR[0]
        x = q - p
        if not (0 <= x <= 1):
            return None
        poly = [(-BIG, 0.0), (BIG, 0.0), (BIG, BIG), (-BIG, BIG)]
        P, Q = (p, 0.0), (q, 0.0)
        poly = clip(poly, -nL[0], -nL[1], -(nL[0] * p))
        poly = clip(poly, -nR[0], -nR[1], -(nR[0] * q))
        # each wall vertex must survive the other transition side
        if nR[0] * (p - q) < -1e-12 or nL[0] * (q - p) < -1e-12:
            return None
        xs = (x,)
    else:
        c = (r + g1, r + g2)
        th1 = math.pi * (1 - 2 * aL); th2 = math.pi * (1 - 2 * aR)
        nP = (-math.sin(th1), -math.cos(th1))
        nQ = (-math.cos(th2), -math.sin(th2))
        p = (nP[0] * c[0] + nP[1] * c[1] - r - s1) / nP[0]
        q = (nQ[0] * c[0] + nQ[1] * c[1] - r - s2) / nQ[1]
        if not (0 <= p <= 1 and 0 <= q <= 1):
            return None
        P, Q = (p, 0.0), (0.0, q)
        poly = [(0.0, 0.0), (BIG, 0.0), (BIG, BIG), (0.0, BIG)]
        poly = clip(poly, -nP[0], -nP[1], -(nP[0] * p))
        poly = clip(poly, -nQ[0], -nQ[1], -(nQ[1] * q))
        # each wall vertex must survive the other transition side
        if nQ[0] * p - nQ[1] * q < -1e-12 or nP[1] * q - nP[0] * p < -1e-12:
            return None
        xs = (p, q)
    for psi in psis:
        a, b = math.cos(psi), math.sin(psi)
        cc = a * c[0] + b * c[1] + r
        for V in (P, Q):
            if a * V[0] + b * V[1] > cc + 1e-12:
                return None
        poly = clip(poly, a, b, cc)
    if len(poly) < 3:
        return None
    if any(abs(v[0]) >= BIG - 1e-9 or v[1] >= BIG - 1e-9 for v in poly):
        return None  # not closed by the cell's own sides
    if corner == 1 and not any(math.hypot(z[0], z[1]) < 1e-12 for z in poly):
        return None  # the square corner was cut away: the wall edges are shorter than claimed
    # Measure on the polygon itself: each wall vertex must be a vertex whose exterior half-angle is
    # the one claimed, and the wall edge must have the claimed length.
    for V_, a_ in ((P, aL), (Q, aR)):
        idx = [t for t, z in enumerate(poly) if math.hypot(z[0] - V_[0], z[1] - V_[1]) < 1e-9]
        if len(idx) != 1:
            return None
        t = idx[0]; n = len(poly)
        A_, C_ = poly[t - 1], poly[(t + 1) % n]
        u = (A_[0] - V_[0], A_[1] - V_[1]); w = (C_[0] - V_[0], C_[1] - V_[1])
        lu, lw = math.hypot(*u), math.hypot(*w)
        if lu < 1e-9 or lw < 1e-9:
            return None
        th = math.acos(max(-1.0, min(1.0, (u[0] * w[0] + u[1] * w[1]) / (lu * lw))))
        if abs((math.pi - th) / (2 * math.pi) - a_) > 1e-8:
            return None
    # disk inside (it is, by construction of the lines, but check the wall vertices are vertices)
    return poly, r, xs


def charge(params, corner, k, h, sp, prices):
    res = cell(params, corner, k)
    if res is None:
        return None
    poly, r, xs = res
    A, m = area_sides(poly)
    val = 2 * h * r - h * h * A - sp * m
    if corner == 0:
        val += prices[0] * xs[0]
    else:
        val += max(prices[0] * xs[0] + prices[1] * xs[1], prices[1] * xs[0] + prices[0] * xs[1])
    return val, m


def tangential_start(aL, aR, m, corner, h, prices, rng, jitter):
    k = m - 3 if corner == 0 else m - 4
    if k < 0:
        return None
    avail = 1.0 if corner == 0 else 0.75
    nfree = m - 2 if corner == 0 else m - 3
    beta = (avail - aL - aR) / nfree
    if beta <= 0 or beta >= 0.5:
        return None
    first = aR if corner == 0 else aL
    psis = [-math.pi / 2 + 2 * math.pi * (first + j * beta) for j in range(1, k + 1)]
    # radius maximising 2 h r - h^2 r^2 F + p x for the tangential polygon
    F = sum(math.tan(math.pi * a) for a in (aL, aR)) + nfree * math.tan(math.pi * beta) + (1 if corner else 0)
    X = math.tan(math.pi * aL) + math.tan(math.pi * aR) + (2 if corner else 0)  # x per unit r (approx)
    r = (2 * h + max(prices) * X) / (2 * h * h * F)
    r = min(r, 0.49)
    v = [aL, aR, r, 0.0, 0.0, 0.0, 0.0] + psis
    if jitter:
        v[2] *= math.exp(rng.gauss(0, 0.3)); v[2] = min(v[2], 0.49)
        for i in (3, 4, 5, 6):
            v[i] = abs(rng.gauss(0, 0.02)) if rng.random() < 0.6 else 0.0
        for i in range(7, 7 + k):
            v[i] += rng.gauss(0, 0.15)
    return v, k


def best_entry(job):
    (key_id, i, j, Lb, Rb, corner, h, sp, prices, E, mmax, seed) = job
    rng = random.Random(seed)
    best = (-1e9, None, None)
    if corner == 1 and mmax >= 3:
        # corner triangle O, P = (t, 0), Q = (0, t tan th): one line carries both transition sides.
        # a1 = (1 - th/pi)/2 must lie in Lb and a2 = 3/4 - a1 in Rb. The disk is the incircle.
        lo, hi = max(Lb[0], 0.75 - Rb[1], 0.25 + 1e-9), min(Lb[1], 0.75 - Rb[0], 0.5 - 1e-9)
        if lo <= hi:
            for n in range(41):
                a1 = lo + (hi - lo) * n / 40
                th = math.pi * (1 - 2 * a1)
                tn = math.tan(th)
                if tn <= 0:
                    continue
                inr = (1 + tn - 1 / math.cos(th)) / 2          # r / t
                tmax = min(1.0, 1 / tn, 0.5 / inr)
                for pa, pb in ((prices[0], prices[-1]), (prices[-1], prices[0])):
                    al = 2 * h * inr + pa + pb * tn
                    be = h * h * tn / 2
                    t = min(tmax, al / (2 * be))
                    val = al * t - be * t * t - 3 * sp
                    if val > best[0]:
                        best = (val, 3, [a1, 0.75 - a1, inr * t, 0, 0, 0, 0])
    # Tangential family in closed form (all sides tangent, disk on the wall(s)): exact optimal r
    # on a 9 x 9 angle grid of the box, every m up to 3 * mmax.
    cl0 = lambda B: (max(B[0], 1e-6), min(B[1], 0.5 - 1e-6))
    L0, R0 = cl0(Lb), cl0(Rb)
    for u in range(9):
        for w in range(9):
            aL = L0[0] + (L0[1] - L0[0]) * u / 8; aR = R0[0] + (R0[1] - R0[0]) * w / 8
            tL, tR = math.tan(math.pi * aL), math.tan(math.pi * aR)
            for m in range(3, 3 * mmax + 1):
                nf = m - 2 - corner
                if nf < 1:
                    continue
                beta = ((1 - corner / 4) - aL - aR) / nf
                if not 0 < beta < 0.5:
                    continue
                F = tL + tR + nf * math.tan(math.pi * beta) + corner
                if corner == 0:
                    al = 2 * h + prices[0] * (tL + tR)
                else:
                    al = 2 * h + max(prices[0] * (1 + tL) + prices[-1] * (1 + tR), prices[-1] * (1 + tL) + prices[0] * (1 + tR))
                xmax = (tL + tR) if corner == 0 else max(1 + tL, 1 + tR)
                r = min(al / (2 * h * h * F), 0.5, 1 / xmax)
                val = al * r - h * h * F * r * r - sp * m
                if val > best[0]:
                    best = (val, m, [aL, aR, r, 0, 0, 0, 0])
    for m in range(3, mmax + 1):
        k = m - 3 if corner == 0 else m - 4
        if k < 0:
            continue
        cl = lambda B: (max(B[0], 1e-6), min(B[1], 0.5 - 1e-6))
        bounds = [cl(Lb), cl(Rb), (1e-4, 0.5), (0, 0.5), (0, 0.5), (0, 0.5), (0, 0.5)] + [(-4 * math.pi, 4 * math.pi)] * k
        if corner == 0:
            bounds[4] = (0, 0)  # g2 unused for a straight cell

        seen = [-1e9, None]  # best feasible point ever evaluated (scipy's bounded Powell can return a worse one)

        def f(v):
            v = [min(max(vi, lo), hi) for vi, (lo, hi) in zip(v, bounds)]
            res = charge(v, corner, k, h, sp, prices)
            if res is None:
                return 1.0
            if res[0] > seen[0]:
                seen[0] = res[0]; seen[1] = v
            return -res[0]

        starts = []
        # angle points: box corners, centre, and the point nearest the water level
        Lb, Rb = bounds[0], bounds[1]
        pts = [(Lb[0], Rb[0]), (Lb[1], Rb[1]), (Lb[0], Rb[1]), (Lb[1], Rb[0]),
               ((Lb[0] + Lb[1]) / 2, (Rb[0] + Rb[1]) / 2)]
        for t, (aL, aR) in enumerate(pts):
            for jit in (False, True):
                s = tangential_start(aL, aR, m, corner, h, prices, rng, jit)
                if s is not None:
                    starts.append(s[0])
        for v0 in starts:
            v0 = [min(max(vi, lo), hi) for vi, (lo, hi) in zip(v0, bounds)]
            if f(v0) >= 1.0:
                continue
            res = minimize(f, v0, method='Powell', bounds=bounds,
                           options=dict(maxfev=2500 + 400 * k, xtol=1e-9, ftol=1e-13))
        for _ in range(3):  # polish the best point found
            if seen[1] is not None:
                minimize(f, seen[1], method='Nelder-Mead',
                         options=dict(maxfev=1500 + 300 * k, xatol=1e-11, fatol=1e-14))
        if seen[0] > best[0]:
            best = (seen[0], m, [float(t) for t in seen[1]])
    return key_id, i, j, E, best


def main():
    rec = pickle.load(open(sys.argv[1], 'rb'))
    out = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    mmax = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    only = sys.argv[5] if len(sys.argv) > 5 else None
    keys = list(rec)
    jobs = []
    for kid, key in enumerate(keys):
        h, sp, prices, corner, rows, cols, sh = key
        mat = rec[key]
        for i, (lo, hi) in enumerate(rows):
            Lb = (float(0.5 - hi), float(0.5 - lo))
            for j, (clo, chi) in enumerate(cols):
                E = mat[i][j]
                if E is None:
                    continue
                jobs.append((kid, i, j, Lb, (float(clo), float(chi)), corner, float(h), float(sp),
                             tuple(map(float, prices)), E, mmax, 1000 * kid + 37 * i + j))
    # Fine refinement matrices (> 2000 entries): keep the top 3% by E and a random 3%.
    rs = random.Random(7)
    sizes = {}
    for jb in jobs:
        sizes.setdefault(jb[0], []).append(jb)
    jobs = []
    for kid, js in sizes.items():
        if len(js) <= 2000:
            jobs += js
            continue
        js.sort(key=lambda jb: -jb[9])
        top = js[:len(js) * 3 // 100]
        jobs += top + rs.sample(js[len(top):], len(js) * 3 // 100)
    if only:
        a, b = map(int, only.split(':'))
        jobs = jobs[a:b]
    rs.shuffle(jobs)
    import os
    if os.environ.get('REVERSE'):   # second process: walk the same shuffled order backwards
        jobs.reverse()
    if os.environ.get('MID'):   # third process: a slice of the same shuffled order, skipping entries in SKIP pkls
        a, b = map(int, os.environ['MID'].split(':'))
        jobs = jobs[a:b]
        done = set()
        for f in os.environ.get('SKIP', '').split(','):
            if f:
                try:
                    done |= {(r[0], r[1], r[2]) for r in pickle.load(open(f, 'rb'))['results']}
                except Exception as e:
                    print('skip file', f, e, flush=True)
        jobs = [jb for jb in jobs if (jb[0], jb[1], jb[2]) not in done]
    results = []
    if len(sys.argv) > 6:   # resume: skip entries already in a previous output
        prev = pickle.load(open(sys.argv[6], 'rb'))['results']
        done = {(r[0], r[1], r[2]) for r in prev}
        jobs = [jb for jb in jobs if (jb[0], jb[1], jb[2]) not in done]
        results = list(prev)
        print('resuming with', len(results), 'done', flush=True)
    print(len(keys), 'matrices', len(jobs), 'entries', flush=True)
    t = time.time()
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for n, r in enumerate(pool.imap_unordered(best_entry, jobs, chunksize=4)):
                results.append(r)
                if r[4][0] > r[3] / SCALE:
                    print('VIOLATION', r[0], r[1], r[2], r[3] / SCALE, r[4], flush=True)
                if n % 100 == 0:
                    sl = min(x[3] / SCALE - x[4][0] for x in results if x[4][0] > -0.5)
                    print(n, round(time.time() - t), 'min slack %.3e' % sl, flush=True)
                    pickle.dump({'keys': keys, 'results': results}, open(out, 'wb'))
    else:
        for r in map(best_entry, jobs):
            results.append(r)
    bad = [(r[3] / SCALE - r[4][0], r) for r in results if r[4][0] > r[3] / SCALE]
    slack = sorted((r[3] / SCALE - r[4][0], r[0], r[1], r[2], r[4][1]) for r in results)
    print('entries', len(results), 'violations', len(bad), 'time', time.time() - t)
    for s in slack[:15]:
        print('slack %.3e key %d row %d col %d m %s' % s)
    pickle.dump({'keys': keys, 'results': results}, open(out, 'wb'))


if __name__ == '__main__':
    main()
