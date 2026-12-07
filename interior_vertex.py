#!/usr/bin/env python3
"""Replay simultaneous interior-angle marks on a specified 26-disk class."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from math import ceil

from certify import PI_LOWER, SCALE, wall_angle_tan
from transition_cycle import angular_weight, cycle_charge, weighted_wall_cap


DISPLACEMENT = Q(3, 500)
BAND = Q(6, 25), Q(13, 50)


def reference_range(sides, corner, boundary):
    free = sides - boundary - corner
    available = 1 - Q(corner, 4)
    return tuple((available - boundary * endpoint) / free for endpoint in reversed(BAND))


@lru_cache(maxsize=None)
def mark_remainder(sides, corner, boundary):
    low, _ = reference_range(sides, corner, boundary)
    tangent_lo, _ = wall_angle_tan(low - DISPLACEMENT)
    assert tangent_lo > 0
    # Half of the lower second derivative of tan(pi*x), times displacement^2.
    return (PI_LOWER * DISPLACEMENT)**2 * tangent_lo * (1 + tangent_lo**2)


def marked_weights(weight, sides, corner, boundary, mark_price):
    last = sides - corner - boundary if mark_price else 0
    remainder = mark_remainder(sides, corner, boundary)
    return [1 / (1 / weight + marks * remainder) for marks in range(last + 1)]


def triple_remainder(cells):
    """Lower bound the sum of tangent remainders at one triple vertex."""
    ranges = [reference_range(*cell) for cell in cells]
    gap_up = Q(1, 2) - sum(hi for _, hi in ranges)
    gap_down = sum(lo for lo, _ in ranges) - Q(1, 2)
    gap = max(Q(0), gap_up, gap_down)
    if not gap:
        return Q(0)
    curvature = []
    for lo, _ in ranges:
        tan_lo, tan_hi = wall_angle_tan(lo)
        if gap_up > 0:
            coefficient = PI_LOWER**2 * tan_lo * (1 + tan_lo**2)
        else:
            coefficient = (PI_LOWER * lo * (1 + tan_lo**2) - tan_hi) / lo**2
        assert coefficient > 0
        curvature.append(coefficient)
    return gap**2 / sum(1 / coefficient for coefficient in curvature)


@lru_cache(maxsize=1)
def corner_vertex_remainders():
    quad, pent, straight, inside = (4, 1, 2), (5, 1, 2), (5, 0, 2), (6, 0, 0)
    quad_vertex = triple_remainder((quad, straight, straight))
    mixed = triple_remainder((pent, straight, inside))
    straight_neighbor = triple_remainder((pent, straight, straight))
    shared = triple_remainder((pent, straight, pent))
    return quad_vertex, mixed, straight_neighbor, shared


def priced_remainder(weight, end, price, cap):
    """Upper bound the local cap plus a price on clipped tangent remainders."""
    if not price or not end:
        return cap(weight)
    tolerance = Q(1, 2000000)

    def value(remainder):
        return cap(1 / (1 / weight + remainder))

    left, right = value(Q(0)), value(end)
    lower = max(left, right + price * end)
    intervals = [(-left - price * end, Q(0), end, left)]
    while -intervals[0][0] > lower + tolerance:
        _, lo, hi, cap_lo = heappop(intervals)
        mid = (lo + hi) / 2
        cap_mid = value(mid)
        lower = max(lower, cap_mid + price * mid)
        heappush(intervals, (-cap_lo - price * mid, lo, mid, cap_lo))
        heappush(intervals, (-cap_mid - price * hi, mid, hi, cap_mid))
    return -intervals[0][0]


@lru_cache(maxsize=None)
def cell_charges(h, prices, sides, corner, bins, mark_price, remainder_price, ceiling):
    intervals = tuple(zip(bins, bins[1:]))
    rows = []
    for lo, hi in intervals:
        left = Q(1, 2) - hi, Q(1, 2) - lo
        row = []
        for right in intervals:
            weight = angular_weight(sides, corner, *sorted((left, right)))
            assert weight is not None
            if remainder_price:
                def cap(adjusted):
                    return weighted_wall_cap(h, adjusted, prices, sides)

                bound = priced_remainder(weight, ceiling, remainder_price, cap)
            else:
                bound = max(weighted_wall_cap(h, marked_weight, prices, sides) + mark_price * marks
                            for marks, marked_weight in
                            enumerate(marked_weights(weight, sides, corner, 2, mark_price)))
            row.append(ceil(bound * SCALE))
        rows.append(tuple(row))
    return tuple(rows)


def priced_corner_patterns(quadrilaterals):
    """Yield the clipped angle budgets for the possible pentagon neighbors."""
    quad, mixed, straight, shared = corner_vertex_remainders()
    assert len({quad, mixed, straight, shared}) == 4
    pentagons = [i for i in range(4) if i not in quadrilaterals]
    for first, second in ((shared, shared), (mixed, mixed), (mixed, straight),
                          (straight, mixed), (straight, straight)):
        charges = [quad] * 4
        for i, charge in zip(pentagons, (first, second)):
            charges[i] = charge
        required = sum(charges[i] for i in quadrilaterals)
        required += 2 * shared if first == shared else 2 * (first + second)
        interior_ceiling = 2 * mixed * (first, second).count(mixed)
        possible_wall_middles = tuple(i for i, charge in enumerate(charges) if charge == straight)
        yield charges, required, interior_ceiling, possible_wall_middles


def upper_sum(counts, prices, bin_count, mark_price, *, remainder_price=Q(0)):
    """Cover 4,4,5,5 corners, ten five-sided wall cells and twelve interior hexagons."""
    assert len(counts) == 4 and min(counts) >= 2 and sum(counts) == 14
    assert len(prices) == 4 and min(prices) >= 0
    assert bin_count > 0 and min(mark_price, remainder_price) >= 0
    assert not (mark_price and remainder_price)
    assert not remainder_price or min(counts) >= 3
    straight = reference_range(5, 0, 2)
    small_corner = reference_range(4, 1, 2)
    large_corner = reference_range(5, 1, 2)
    inside = reference_range(6, 0, 0)
    assert small_corner[0] + 2 * straight[0] >= Q(1, 2) + 3 * DISPLACEMENT
    assert large_corner[1] + straight[1] + max(straight[1], large_corner[1], inside[1]) <= (
        Q(1, 2) - 3 * DISPLACEMENT)
    # The two quadrilateral corners each give a vertex, disjoint from the
    # pentagonal corners. The latter each give two vertices, sharing at most two.
    forced_marks = 4
    h = Q("2.72")
    bins = tuple(BAND[0] + (BAND[1] - BAND[0]) * i / bin_count for i in range(bin_count + 1))
    weight = 1 / (6 * wall_angle_tan(Q(1, 6))[0])
    ordinary = [([Q(0)] * 4, Q(0), Q(0), ())]
    best = None
    for quadrilaterals in combinations(range(4), 2):
        patterns = priced_corner_patterns(quadrilaterals) if remainder_price else ordinary
        for charges, required, interior_ceiling, middles in patterns:
            matrices = []
            for i, t in enumerate(counts):
                corner = 4 if i in quadrilaterals else 5
                pair = tuple(sorted((prices[i - 1], prices[i])))
                ceiling = (corner - 3) * charges[i]
                matrices.append(cell_charges(h, pair, corner, 1, bins, mark_price, remainder_price, ceiling))
                for position in range(t - 1):
                    neighbor = None
                    if position == 0:
                        neighbor = i
                    elif position == t - 2:
                        neighbor = (i + 1) % 4
                    clips = [charges[neighbor]] if neighbor is not None else []
                    clips.extend(charges[j] for j in middles if j != neighbor for _ in range(2))
                    ceiling = sum(sorted(clips, reverse=True)[:3])
                    matrices.append(cell_charges(h, (prices[i],), 5, 0, bins,
                                                 mark_price, remainder_price, ceiling))
            if remainder_price:
                interior = priced_remainder(weight, interior_ceiling, remainder_price, lambda adjusted: adjusted)
            else:
                interior = max(value + marks * mark_price for marks, value in
                               enumerate(marked_weights(weight, 6, 0, 0, mark_price)))
            charge = forced_marks * mark_price + required * remainder_price
            value = cycle_charge(matrices) + 12 * interior - charge
            best = value if best is None else max(best, value)
    return (h**2 + best - sum(prices)) / (2 * h)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--remainder-price", type=Q)
    args = parser.parse_args()
    if args.bins < 1:
        parser.error("--bins must be positive")
    counts = (3, 3, 3, 5)
    prices = (Q("0.165"), Q("0.165"), Q("0.165"), Q("0.085"))
    if args.remainder_price is not None:
        if args.remainder_price < 0:
            parser.error("--remainder-price must be nonnegative")
        required = min(required for _, required, _, _ in priced_corner_patterns((0, 1)))
        upper = upper_sum(counts, prices, args.bins, Q(0), remainder_price=args.remainder_price)
        units = ceil(upper * SCALE)
        lower = required * SCALE // 1
        print(f"Required tangent remainder >= {lower // SCALE}.{lower % SCALE:012d}")
        print(f"Remainder price {args.remainder_price}, upper {units // SCALE}.{units % SCALE:012d}")
        return
    for mark_price in map(Q, ("0", "0.000002", "0.000005", "0.00001")):
        upper = upper_sum(counts, prices, args.bins, mark_price)
        assert upper > 0
        units = ceil(upper * SCALE)
        print(f"Mark price {float(mark_price):.6f}, upper {units // SCALE}.{units % SCALE:012d}", flush=True)


if __name__ == "__main__":
    main()
