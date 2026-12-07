#!/usr/bin/env python3
"""Bound selected wall profiles using a matching of priced shared edges."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil

from certify import NEIGHBOR_RADIUS_FLOORS as RADIUS_FLOORS
from certify import SCALE, polygon_side_majorant, wall_angle_tan
from transition_cycle import angular_weight, cell_matrix, cycle_charge, weighted_wall_cap


HALF = Q(1, 2)
FREE = (Q(0), HALF)
CORNER_BAND = (Q(1, 10), Q(6, 25))
STRAIGHT_BAND = (Q(1, 10), HALF)
PROFILES = {
    26: (((3, 4, 4, 4), Q('2.67'), Q('.0118'), (Q('.165'), Q('.115'), Q('.115'), Q('.115'))),),
    32: (((4, 4, 4, 5), Q('3.06402'), Q('.0134'), (Q('.155'), Q('.155'), Q('.155'), Q('.125'))),
         ((3, 4, 5, 5), Q('2.985'), Q('.011'), (Q('.17'), Q('.13'), Q('.099'), Q('.099'))),
         ((3, 5, 4, 5), Q('2.985'), Q('.011'), (Q('.17'), Q('.099'), Q('.13'), Q('.099')))),
}


def reflect(interval):
    return HALF - interval[1], HALF - interval[0]


def edge_factors(transition, h, radius_floor, share):
    """Use a price no larger than share times either cell's edge weight."""
    straight = reflect(transition)
    if not min(transition[0], straight[0]) or not share:
        return Q(1), Q(1), Q(0)
    low = min(transition[0], straight[0], CORNER_BAND[0], STRAIGHT_BAND[0])
    tangent = wall_angle_tan(low)[0]
    price = share * radius_floor * tangent**2 / (2 * (1 + tangent**2))
    corner_tau = sum(wall_angle_tan(x)[1] for x in (transition[1], CORNER_BAND[1]))
    straight_tau = sum(wall_angle_tan(x)[0] for x in (straight[0], STRAIGHT_BAND[0]))
    corner_factor = Q(ceil((1 + h * price * corner_tau / 2) * SCALE), SCALE)
    straight_factor = Q(ceil((1 - h * price * straight_tau / 2) * SCALE), SCALE)
    assert straight_factor > 0
    return corner_factor, straight_factor, share


@lru_cache(maxsize=256)
def side_caps(disks, h, side_price, prices, corner, share):
    caps = []
    for sides in range(3, disks + 4):
        free = sides - corner
        weight = 1 / (corner + free * wall_angle_tan((1 - Q(corner, 4)) / free)[0])
        cap = weighted_wall_cap(h, weight, prices, sides, angular_share=share)
        caps.append((cap - side_price * sides, sides))
    return tuple(sorted(caps, reverse=True))


def constrained_cap(disks, h, side_price, prices, corner, angles, factor, share, corner_hulls=((), ())):
    adjusted_h = h / factor
    adjusted_prices = tuple(price / factor**2 for price in prices)
    # Relative to factor=1 the objective changes by 2*h*(factor-1)*r, with r<=1/2.
    shift_bound = h * max(0, factor - 1)
    best = None
    for cell_bound, sides in side_caps(disks, h, side_price, prices, corner, share):
        global_bound = cell_bound + shift_bound
        if best is not None and global_bound <= best:
            break
        weight = angular_weight(sides, corner, *sorted(angles))
        if weight is None:
            continue
        weight = Q(ceil(weight * 20000), 20000)
        cap = factor**2 * weighted_wall_cap(adjusted_h, weight, adjusted_prices, sides,
                                             angular_share=share, corner_hulls=corner_hulls) - side_price * sides
        cap = min(cap, global_bound)
        best = cap if best is None else max(cap, best)
    return None if best is None else ceil(best * SCALE)


@lru_cache(maxsize=None)
def paired_matrix(disks, h, side_price, corner_prices, straight_prices, bins, share):
    intervals = tuple(zip(bins, bins[1:]))
    corner_base = cell_matrix(disks, h, side_price, corner_prices, 1, bins)
    straight_base = cell_matrix(disks, h, side_price, straight_prices, 0, bins)
    rows = [[None] * len(intervals) for _ in intervals]
    for j, shared in enumerate(intervals):
        k_corner, k_straight, usable = edge_factors(shared, h, RADIUS_FLOORS[disks], share)
        corner_bands = ((FREE, Q(1), Q(0)),) if not usable else (
            ((Q(0), CORNER_BAND[0]), Q(1), Q(0)),
            ((CORNER_BAND[1], HALF), Q(1), Q(0)),
            (CORNER_BAND, k_corner, usable),
        )
        straight_bands = ((FREE, Q(1), Q(0)),) if not usable else (
            ((Q(0), STRAIGHT_BAND[0]), Q(1), Q(0)),
            (STRAIGHT_BAND, k_straight, usable),
        )

        corners = [tuple(constrained_cap(disks, h, side_price, corner_prices, 1,
                                         (reflect(left), shared, band), factor, alpha)
                         for band, factor, alpha in corner_bands)
                   for left in intervals] if usable else ()
        straights = [tuple(constrained_cap(disks, h, side_price, straight_prices, 0,
                                           (reflect(shared), right, band), factor, alpha)
                           for band, factor, alpha in straight_bands)
                     for right in intervals] if usable else ()
        for i, row in enumerate(rows):
            for k, old in enumerate(row):
                a, b = corner_base[i][j], straight_base[j][k]
                if a is None or b is None:
                    continue
                bound = a + b
                if usable:
                    low, high, charged = corners[i]
                    short, priced = straights[k]
                    branches = [(low, b), (high, b), (a, short), (charged, priced)]
                    candidates = [x + y for x, y in branches if x is not None and y is not None]
                    if not candidates:
                        continue
                    bound = min(bound, max(candidates))
                row[k] = bound if old is None else max(old, bound)
    return tuple(map(tuple, rows))


def profile_upper(disks, counts, h, side_price, prices, bins, share):
    matrices = []
    for i, transitions in enumerate(counts):
        assert transitions >= 2
        corner_prices = tuple(sorted((prices[i - 1], prices[i])))
        straight_prices = (prices[i],)
        matrices.append(paired_matrix(disks, h, side_price, corner_prices, straight_prices, bins, share))
        if transitions > 2:
            straight = cell_matrix(disks, h, side_price, straight_prices, 0, bins)
            matrices.extend([straight] * (transitions - 2))
    transitions = sum(counts)
    constant, _ = polygon_side_majorant(disks, side_price)
    budget = h**2 + (disks - transitions) * constant + side_price * (6 * disks - 2 - transitions)
    return (budget - sum(prices) + cycle_charge(matrices)) / (2 * h)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--disks', type=int, choices=tuple(PROFILES), default=26)
    parser.add_argument('--bins', type=int, default=20)
    parser.add_argument('--share', type=Q, default=Q(1, 5))
    args = parser.parse_args()
    if args.bins < 1 or not 0 <= args.share < 1:
        parser.error('require positive bins and an angular share in [0,1)')
    bins = tuple(Q(i, 2 * args.bins) for i in range(args.bins + 1))
    for counts, h, side_price, prices in PROFILES[args.disks]:
        baseline = profile_upper(args.disks, counts, h, side_price, prices, bins, Q(0))
        endpoint = ceil(baseline * SCALE)
        print(f'{args.disks} {counts}: baseline {endpoint // SCALE}.{endpoint % SCALE:012d}', flush=True)
        upper = profile_upper(args.disks, counts, h, side_price, prices, bins, args.share)
        assert upper <= baseline
        endpoint = ceil(upper * SCALE)
        print(f'{args.disks} {counts}: certified {endpoint // SCALE}.{endpoint % SCALE:012d}', flush=True)


if __name__ == '__main__':
    main()
