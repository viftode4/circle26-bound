"""Circle26 T16+ exhaustive verifier. Uses no numerical optimizer."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import accumulate, product, combinations, combinations_with_replacement
from pathlib import Path
import json
from intervals import Fixed as Real
from certify import Q, SCALE, perimeter_profiles_sq, transition_plane, wall_angle_cap
from vertex_power import PRICES, wall_star_losses
from peel import disks

N = 26
ROOT = Path(__file__).resolve().parent
h, s, b, c, d = map(Q, PRICES[26])
a = Q(".237489196132")
TARGET = Q("2.664445")
budget = h * h + 26 * a + 138 * b + 32 * c + 4 * d - 8 * s - 2 * h * TARGET


def ball(x):
    return Real(x.numerator) / x.denominator


def angles(m, n, k, p):
    x, y, u, v, z = p
    if k == 4:
        w = x + y - Q(1, 4) - z
        return [
            [Q(1, 4), x, y, Q(3, 4) - x - y],
            [Q(1, 2) - x, u, z] + [(Q(1, 2) + x - u - z) / (m - 3)] * (m - 3),
            [Q(1, 2) - y, v, w] + [(Q(1, 2) + y - v - w) / (n - 3)] * (n - 3),
        ]
    return [
        [Q(1, 4), x, y] + [(Q(3, 4) - x - y) / (k - 3)] * (k - 3),
        [Q(1, 2) - x, u] + [(Q(1, 2) + x - u) / (m - 2)] * (m - 2),
        [Q(1, 2) - y, v] + [(Q(1, 2) + y - v) / (n - 2)] * (n - 2),
    ]


def loss(m, n, k, point):
    zero = [Q(0)] * 5
    basis = [angles(m, n, k, [Q(i == j) for i in range(5)]) for j in range(5)]
    origin = angles(m, n, k, zero)
    p = [Q(round(float(x) * 10**9), 10**9) for x in point]
    value = ball(3 * a + (m + n + k) * b + 6 * c + d - s * (1 + p[2] + p[3]))
    grad = [Real(0), Real(0), -ball(s), -ball(s), Real(0)]
    for i, row in enumerate(angles(m, n, k, p)):
        assert sum(row) == 1 and min(row) > 0 and max(row) < Q(1, 2)
        t = [ball(x).tan_pi() for x in row]
        value -= 1 / sum(t)
        for j in range(5):
            grad[j] += (
                Real.pi()
                * sum(v * v * ball(x - y) for v, x, y in zip(t, basis[j][i], origin[i]))
                / sum(t) ** 2
            )
    return value - sum(abs(v) * ball(max(x, Q(1, 2) - x)) for v, x in zip(grad, p))


def multisets(count, boundary_angles, corner, budget, slack):
    """Group degree multisets by side sum. Each price is rounded down."""
    minimum = 3 + corner  # At least two distinct neighboring cells at a corner.
    types = []
    for degree in range(minimum, N + 3):
        price = slack(degree, boundary_angles, corner) * SCALE // 1
        if price <= budget:
            types.append((degree, price))
    groups = defaultdict(list)
    for pattern in combinations_with_replacement(types, count):
        cost = sum(price for _, price in pattern)
        if cost <= budget:
            degrees = tuple(degree for degree, _ in pattern)
            groups[sum(degrees)].append((degrees, cost))
    return groups


def inventories(transitions, budget, slack):
    corners = multisets(4, 2, 1, budget, slack)
    straights = multisets(transitions - 4, 2, 0, budget, slack)
    interiors = multisets(N - transitions, 0, 0, budget, slack)
    sides = 6 * N - 2 - transitions
    for corner_sum, corner_patterns in corners.items():
        for straight_sum, straight_patterns in straights.items():
            inside_patterns = interiors.get(sides - corner_sum - straight_sum, ())
            for (cs, cost_c), (ss, cost_s), (ins, cost_i) in product(
                corner_patterns, straight_patterns, inside_patterns
            ):
                if cost_c + cost_s + cost_i <= budget:
                    yield cs, ss, ins


def orders(multiset):
    """Generate each permutation once, including heavily repeated degrees."""
    counts = Counter(multiset)
    current = []

    def generate():
        if len(current) == len(multiset):
            yield tuple(current)
            return
        for degree in counts:
            if counts[degree]:
                counts[degree] -= 1
                current.append(degree)
                yield from generate()
                current.pop()
                counts[degree] += 1

    yield from generate()


@lru_cache(None)
def slack(m, w, k):
    val = a + b * m + c * w + d * k - wall_angle_cap(m, w, k, s, sample_steps=28)
    assert val >= 0
    return val


profiles = sorted(
    {
        min(p[j:] + p[:j] for j in range(4) for p in (q, q[::-1]))
        for q in product(range(3, 8), repeat=4)
        if sum(q) == 16
    }
)

DEN = 10**8


@lru_cache(None)
def unit(m, k):
    w = 0 if k < 0 else 2
    k = max(k, 0)
    return slack(m, w, k) * DEN // 1


def fill(strength):
    tab = {}
    for key, p in json.loads((ROOT / "points.json").read_text()).items():
        k, m, n = map(int, key)
        assert min(k, m, n) >= 4 and len(p) == 5
        val = loss(m, n, k, p)
        low = int(float(val) * DEN) - 1
        assert val > ball(Q(low, DEN))
        tab[k, m, n] = low
    if strength:
        tab[4, 5, 5], tab[4, 5, 6] = strength
    return tab


@lru_cache(None)
def price(k, m, n):
    if n < m:
        return price(k, n, m)
    return max(unit(k, 1) + unit(m, 0) + unit(n, 0), table.get((k, m, n), 0))


@lru_cache(None)
def least(cs, ss):
    if not cs:
        return sum(unit(x, 0) for x in ss)
    return min(
        price(cs[0], x, y) + least(cs[1:], rem)
        for x, y, rem in {
            (ss[i], ss[j], ss[:i] + ss[i + 1 : j] + ss[j + 1 :])
            for i, j in combinations(range(len(ss)), 2)
        }
    )


def screen(cs, ss, ins):
    inside = sum(unit(x, -1) for x in ins)
    if least(cs, ss) + inside > budget * DEN:
        return
    for p in [(4,4,4,4)]:
        corners = tuple(accumulate((0, *p[:-1])))
        sym = [
            tuple((i + sign * j) % 16 for j in range(16))
            for i in corners
            for sign in (-1, 1)
            if {(i + sign * j) % 16 for j in corners} == set(corners)
        ]
        for cs1 in orders(cs):
            if any(
                tuple(cs1[corners.index(perm[i])] for i in corners) < cs1
                for perm in sym
            ):
                continue
            for ss1 in orders(ss):
                it = iter(ss1)
                word = tuple(
                    cs1[corners.index(i)] if i in corners else next(it)
                    for i in range(16)
                )
                if any(
                    tuple(word[i] for i in perm) < word
                    for perm in sym
                    if all(word[perm[i]] == word[i] for i in corners)
                ):
                    continue
                expense = inside + sum(
                    price(word[i], word[i - 1], word[(i + 1) % 16]) for i in corners
                )
                expense += sum(
                    unit(word[(i + j) % 16], 0)
                    for i, l in zip(corners, p)
                    for j in range(2, l - 1)
                )
                if expense <= budget * DEN:
                    yield (
                        p,
                        corners,
                        word,
                        tuple(x - 1 - (i in corners) for i, x in enumerate(word)),
                    )


def certify(system, proposal):
    inc, budgets, _, cells = system
    p = list(map(Q, proposal["prices"]))
    u = list(map(Q, proposal["angles"]))
    assert len(p) == len(budgets) and len(u) == len(inc)
    cap = ball(sum(x * y for x, y in zip(p, budgets)))
    for cols in cells:
        assert sum(u[j] for j in cols) == 1 and all(0 < u[j] < Q(1, 2) for j in cols)
        t = [ball(u[j]).tan_pi() for j in cols]
        q = 1 / sum(t)
        shifts = []
        cap += q
        for j, v in zip(cols, t):
            g = -Real.pi() * (q * v) ** 2
            cap -= g * ball(u[j])
            shifts.append((g - ball(sum(p[i] for i in inc[j]))).upper())
        cap += sum(sorted(shifts)[-2:]) / 2
    return cap.sqrt()


def preliminaries():
    square, long_edge = transition_plane(26, h, prices=(s, b, c, d))
    assert square(16) == 26 * a + 138 * b + 32 * c + 4 * d - 8 * s
    assert 2 * c - b - s / 2 < 0
    edge = lambda length: long_edge(length, Q(0), Q(0), 1, False)
    from threshold import best
    cost=best[0]
    print("T17 separate, affine squared", square(17), "long edge", cost, "budget", budget, flush=True)
    assert cost > budget
    from pair import solve
    assert solve()(16)<TARGET**2
    pivot, left, right = (4, 2, 1), (5, 2, 0), (6, 2, 0)
    plane = {(m, w, k): a + b * m + c * w + d * k for m, w, k in [pivot, left, right]}
    floor = {
        kind: max(
            (
                plane[kind]
                - f * f * wall_angle_cap(*kind, s / f**2, sample_steps=28)
                - budget
            )
            / (2 * h * (1 - f))
            for f in (Q(i, 16) for i in range(1, 16))
        )
        for kind in plane
    }
    floor = {k: Q(v * 10**6 // 1, 10**6) for k, v in floor.items()}
    assert min(floor.values()) > 0
    print(floor, flush=True)
    verified = []
    for j, cut in [(left, ".005"), (right, ".004")]:
        for bins in [128,192,256] if j == left else [96,128,192]:
            loss = next(
                wall_star_losses(
                    26,
                    bins,
                    interior=True,
                    scales=(h, s),
                    charges=(plane, budget),
                    loss_limit=Q(cut),
                    radius_floors=floor,
                    flank_pairs=((left, j),),
                )
            )[-1]
            print(j, bins, loss, float(loss), flush=True)
            if loss >= Q(cut):
                verified.append(Q(cut) * DEN // 1)
                break
        else:
            raise ArithmeticError("increase bins")
    return verified


def incidence(faces, corners, rim, inner):
    assert len(faces) == 34
    rows = (
        list(faces) + [(i, (i + 1) % 16) for i in range(16)] + [(i,) for i in corners]
    )
    inc = [(i, N + j) for j, row in enumerate(rows) for i in row]
    cells = [[] for _ in range(N)]
    for j, (i, _) in enumerate(inc):
        cells[i].append(j)
    assert tuple(map(len, cells[:16])) == rim
    assert tuple(sorted(map(len, cells[16:]))) == tuple(inner)
    budgets = [Q(1)] * N + [Q(1, 2)] * 50 + [Q(1, 4)] * 4
    return inc, budgets, None, cells


