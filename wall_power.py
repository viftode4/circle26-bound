#!/usr/bin/env python3
"""Charge tangent power discrepancies at corner-to-wall transitions."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil

from certify import SCALE, polygon_side_majorant, wall_angle_tan
from shared_edge import HALF, PROFILES, RADIUS_FLOORS, constrained_cap, profile_upper, reflect
from transition_cycle import cell_matrix, cycle_charge


RADIUS_CEILING = Q(1, 3)


def profile_radius_ceiling(disks, transitions):
    sum_floor = Q('2.635') if disks == 26 else Q('2.939')
    ceiling = Q('.225') if disks == 26 else Q('.205')
    constant, side_price = polygon_side_majorant(disks, Q('.013'))
    for sides in range(3, disks + 4):
        weight = 1 / (sides * wall_angle_tan(Q(1, sides))[0])
        other = (disks - 1) * constant + side_price * (6 * disks - 2 - transitions - sides)
        if ceiling / weight <= (sum_floor - ceiling) / other:
            return RADIUS_CEILING
        if ceiling**2 / weight + (sum_floor - ceiling)**2 / other <= 1:
            return RADIUS_CEILING
    return ceiling


@lru_cache(maxsize=None)
def power_price(corner_interval, share, radius_floor):
    lo, hi = corner_interval
    if not lo or hi > Q(1, 4):
        return Q(0), Q(0)
    tangent = wall_angle_tan(lo)[0]
    price = share * radius_floor * tangent**2 / (1 + tangent**2)
    return price * wall_angle_tan(hi)[1], -price * wall_angle_tan(HALF - hi)[0]


@lru_cache(maxsize=None)
def projection_price(corner_interval, share, radius_floor):
    lo, hi = corner_interval
    if hi > Q(1, 4):
        return Q(0), Q(0)
    lower = wall_angle_tan(lo)[0]
    upper = wall_angle_tan(hi)[1]
    price = share * radius_floor * (1 + lower) / (1 + upper**2)
    return price * upper**2, -price


@lru_cache(maxsize=None)
def corner_wall_hull(angle):
    lo, hi = angle
    if not lo or hi == HALF:
        return ()
    tangent = wall_angle_tan(lo)[0]
    slope = min(Q(1, 2), tangent**2 / (1 + tangent**2))
    slope = Q(slope * SCALE // 1, SCALE)
    return slope, Q(ceil(slope * (1 + wall_angle_tan(hi)[1]) * SCALE), SCALE)


@lru_cache(maxsize=None)
def power_matrix(disks, h, side_price, prices, bins, share, corner, charged_left, charged_right,
                 corner_hulls, projection, reference_radius, radius_ceiling):
    if not (corner and corner_hulls) and (not share or not (charged_left or charged_right)):
        return cell_matrix(disks, h, side_price, prices, corner, bins)
    intervals = tuple(zip(bins, bins[1:]))
    radius_scale = reference_radius or RADIUS_FLOORS[disks]
    price = projection_price if projection else power_price

    def correction(angle, charged):
        if not charged:
            return Q(0), Q(0)
        if corner:
            positive, negative = price(angle, share, radius_scale)
            return positive, -negative
        return price(reflect(angle), share, radius_scale)[1], Q(0)

    matrix = []
    for incoming in intervals:
        left = reflect(incoming)
        row = []
        for right in intervals:
            shifts, amounts = zip(correction(left, charged_left), correction(right, charged_right))
            shift = sum(shifts)
            amount = sum(amounts)
            hulls = tuple(map(corner_wall_hull, (left, right))) if corner and corner_hulls else ((), ())
            angular_share = share if corner and amount else Q(0)

            def cap(adjustment):
                # Round the coefficient of r upward for repeated local subproblems.
                factor = Q(ceil((1 + h * adjustment / 2) * 10000), 10000)
                assert factor > 0
                return constrained_cap(disks, h, side_price, prices, corner, (left, right),
                                       factor, angular_share, hulls)

            bound = cap(shift)
            if bound is not None and reference_radius and amount:
                excess = radius_ceiling * amount
                lower_branch = cap(shift - excess / reference_radius)
                assert lower_branch is not None
                bound = max(bound, lower_branch + ceil(h**2 * excess * SCALE))
            row.append(bound)
        matrix.append(tuple(row))
    return tuple(matrix)


def power_upper(disks, counts, h, side_price, prices, bins, share, corner_hulls=False, projection=False,
                reference_radius=None):
    matrices = []
    transitions = sum(counts)
    radius_ceiling = profile_radius_ceiling(disks, transitions) if reference_radius else RADIUS_CEILING
    for i, transitions in enumerate(counts):
        assert transitions >= 3
        pair = (prices[i - 1], prices[i])
        if not corner_hulls:
            pair = tuple(sorted(pair))
        matrices.append(power_matrix(disks, h, side_price, pair, bins, share, 1, True, True,
                                     corner_hulls, projection, reference_radius, radius_ceiling))
        for j in range(1, transitions):
            matrices.append(power_matrix(disks, h, side_price, (prices[i],), bins, share,
                                         0, j == 1, j == transitions - 1, False, projection,
                                         reference_radius, radius_ceiling))
    constant, _ = polygon_side_majorant(disks, side_price)
    budget = h**2 + (disks - transitions) * constant + side_price * (6 * disks - 2 - transitions)
    return (budget - sum(prices) + cycle_charge(matrices)) / (2 * h)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--disks', type=int, choices=tuple(PROFILES), default=26)
    parser.add_argument('--bins', type=int, default=20)
    parser.add_argument('--shares', type=Q, nargs='+', default=[Q(1, 5), Q(1, 2), Q(1)])
    parser.add_argument('--corner-hulls', action='store_true')
    parser.add_argument('--projection', action='store_true')
    parser.add_argument('--reference-radius', type=Q)
    args = parser.parse_args()
    if args.bins < 1 or any(not 0 <= share <= 1 for share in args.shares):
        parser.error('require positive bins and angular shares in [0,1]')
    if args.reference_radius is not None and not (args.projection and 0 < args.reference_radius <= RADIUS_CEILING):
        parser.error('a reference radius in (0,1/3] requires --projection')
    sum_floor = Q('2.635') if args.disks == 26 else Q('2.939')
    assert RADIUS_CEILING > sum_floor / args.disks
    assert Q('3.14') * (RADIUS_CEILING**2 + (sum_floor - RADIUS_CEILING)**2 / (args.disks - 1)) > 1
    bins = tuple(Q(i, 2 * args.bins) for i in range(args.bins + 1))
    for counts, h, side_price, prices in PROFILES[args.disks]:
        baseline = profile_upper(args.disks, counts, h, side_price, prices, bins, Q(0))
        endpoint = ceil(baseline * SCALE)
        print(f'{args.disks} {counts}: baseline {endpoint // SCALE}.{endpoint % SCALE:012d}', flush=True)
        for share in args.shares:
            upper = power_upper(args.disks, counts, h, side_price, prices, bins, share,
                                args.corner_hulls, args.projection, args.reference_radius)
            endpoint = ceil(upper * SCALE)
            print(f'{args.disks} {counts} share={share}: {endpoint // SCALE}.{endpoint % SCALE:012d}',
                  flush=True)


if __name__ == '__main__':
    main()
