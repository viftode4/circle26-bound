#!/usr/bin/env python3
"""Replay complementary wall angles for non-spanning boundary cycles."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil, isqrt

from certify import (HULL_CHORDS, SCALE, combined_perimeter_cases_sq,
                     polygon_side_majorant, wall_angle_tan, wall_polygon_tangents)


@lru_cache(maxsize=None)
def angular_weight(sides, corner, left, right, *extra):
    """Maximal tangent-polygon weight given intervals for distinguished angles."""
    available = 1 - Q(corner, 4)
    intervals = (left, right, *extra)
    remaining = sides - corner - len(intervals)
    if remaining < 0 or sum(lo for lo, _ in intervals) > available:
        return None
    if sum(hi for _, hi in intervals) + Q(remaining, 2) < available:
        return None

    def clamp(value, interval):
        return min(interval[1], max(interval[0], value))

    def total(value):
        return remaining * value + sum(clamp(value, interval) for interval in intervals)

    stops = sorted({Q(0), Q(1, 2), *(x for interval in intervals for x in interval)})
    for lo, hi in zip(stops, stops[1:]):
        total_lo, total_hi = total(lo), total(hi)
        if total_lo <= available <= total_hi:
            value = lo if total_hi == total_lo else lo + (hi - lo) * (available - total_lo) / (total_hi - total_lo)
            break
    else:
        raise AssertionError("feasible angle box has no minimizer")
    angles = [(clamp(value, interval), 1) for interval in intervals]
    if remaining:
        angles.append((value, remaining))
    if any(angle == Q(1, 2) for angle, _ in angles):
        return None  # The minimum is at a singular endpoint throughout the box.
    denominator = corner + sum(count * wall_angle_tan(angle)[0] for angle, count in angles)
    return 1 / denominator


def priced_tangent(h, weight, price, slope, quadratic, lo, hi):
    """Maximize the radius-area contribution plus a price on one edge."""
    if not slope:
        return min(weight, 1 / quadratic) + price * hi
    scaled = h * slope
    curvature = weight * quadratic
    if curvature >= 1:
        return max(max(0, 2 - scaled * x)**2 / (4 * quadratic) + price * x for x in (lo, hi))
    first = (1 - curvature) / scaled
    last = 2 * first / (1 + curvature)
    factor = weight / first

    def bound(x):
        if x <= first:
            return weight + price * x
        if x >= last:
            return max(0, 2 - scaled * x)**2 / (4 * quadratic) + price * x
        z = factor * x
        return z * (2 - z / weight) + price * x

    candidates = [lo, hi]
    if lo < last and hi > first:
        stationary = (2 * factor + price) * weight / (2 * factor**2)
        candidates.append(max(lo, first, min(hi, last, stationary)))
    return max(map(bound, candidates))


@lru_cache(maxsize=None)
def approximate_hulls(hulls):
    return tuple((float(slope), float(quadratic)) for slope, quadratic in hulls)


def priced_hulls(weight, hulls, lo, hi, blends):
    q, left, right = map(float, (weight, lo, hi))
    approximate = approximate_hulls(hulls)
    best = None
    for h, price, rest in blends:
        size, p, scale = map(float, (h, price, rest))
        value, index = min((priced_tangent(size, q, p, *hull, left, right), i)
                           for i, hull in enumerate(approximate))
        candidate = (value / scale, h, price, rest, index)
        best = candidate if best is None else min(best, candidate)
    # The approximate choice selects a valid majorant. It never sets its value.
    _, h, price, rest, index = best
    return min(weight + price * hi, priced_tangent(h, weight, price, *hulls[index], lo, hi)) / rest


@lru_cache(maxsize=None)
def weighted_wall_cap(h, weight, prices, sides, support_hull=(), angular_share=Q(0),
                      corner_hulls=((), ())):
    hulls = HULL_CHORDS + wall_polygon_tangents(sides)
    hull_share = 1 - angular_share
    if angular_share:
        hulls = tuple((hull_share * slope, hull_share * quadratic + angular_share / weight)
                      for slope, quadratic in hulls)
    if len(prices) == 1:
        if support_hull:
            slope, correction = support_hull
            quadratic = 1 / weight - hull_share * correction
            if quadratic > 0:
                hulls += ((hull_share * slope, quadratic),)
        blends = ((h, prices[0], Q(1)),)
        return max(priced_hulls(weight, hulls, Q(i, 8), Q(i + 1, 8), blends)
                   for i in range(8))

    # Minimize over area blends before taking the worst length interval and ordering.
    edges = tuple(zip(prices, corner_hulls))
    ordered = (edges,) if edges[0] == edges[1] else (edges, edges[::-1])
    bound = Q(0)
    for (long, long_hull), (short, _) in ordered:
        order_hulls = hulls
        if long_hull:
            slope, correction = long_hull
            quadratic = 1 / weight - hull_share * correction
            if quadratic > 0:
                order_hulls += ((hull_share * slope, quadratic),)
        for i in range(16):
            lo, hi = Q(i, 16), Q(i + 1, 16)
            blends = [(h, long + short, Q(1))]
            fractions = [Q(1, 10), Q(1, 5), Q(2, 5)]
            triangle = hull_share * h**2 * lo / 2
            if 0 < short < triangle:
                fractions.append(short / triangle)
            for fraction in fractions:
                rest = 1 - fraction
                effective = long + max(0, short - fraction * triangle)
                blends.append((h * rest, effective * rest, rest))
            cap = priced_hulls(weight, order_hulls, lo, hi, blends)
            bound = max(bound, cap)
    return bound


@lru_cache(maxsize=None)
def edge_support_hull(left, right):
    """Return C and C*U for the excess area bound C*r*(L-r*U)."""
    if not min(left[0], right[0]) or max(left[1], right[1]) == Q(1, 2):
        return ()
    lower = [wall_angle_tan(interval[0])[0] for interval in (left, right)]
    upper = [wall_angle_tan(interval[1])[1] for interval in (left, right)]
    coefficient = min(tangent**2 / (1 + tangent**2) for tangent in lower)
    inward_cotangent = sum(tangent - 1 / tangent for tangent in upper)
    if inward_cotangent > 0:
        coefficient = min(coefficient, sum(lower) / inward_cotangent)
    slope = Q(coefficient * SCALE // 1, SCALE)
    return slope, Q(ceil(slope * sum(upper) * SCALE), SCALE)


@lru_cache(maxsize=None)
def interval_cell_matrix(disks, h, side_price, prices, corner, intervals, support_hulls=False,
                         *, outgoing=None):
    if outgoing is None:
        outgoing = intervals
    unrestricted = []
    for sides in range(3, disks + 4):
        free = sides - corner
        weight = 1 / (corner + free * wall_angle_tan((1 - Q(corner, 4)) / free)[0])
        unrestricted.append((weighted_wall_cap(h, weight, prices, sides) - side_price * sides, sides))
    unrestricted.sort(reverse=True)

    rows = []
    for lo, hi in intervals:
        left = Q(1, 2) - hi, Q(1, 2) - lo
        row = []
        for right in outgoing:
            support = edge_support_hull(*sorted((left, right))) if support_hulls and not corner else ()
            best = None
            for global_bound, sides in unrestricted:
                if best is not None and global_bound <= best:
                    break
                weight = angular_weight(sides, corner, *sorted((left, right)))
                if weight is None:
                    continue
                # Round upward to share repeated radius-area computations.
                weight = Q(ceil(weight * 20000), 20000)
                value = weighted_wall_cap(h, weight, prices, sides, support) - side_price * sides
                value = min(value, global_bound)
                best = value if best is None else max(best, value)
            row.append(ceil(best * SCALE) if best is not None else None)
        rows.append(tuple(row))
    return tuple(rows)


def cell_matrix(disks, h, side_price, prices, corner, bins, support_hulls=False):
    return interval_cell_matrix(disks, h, side_price, prices, corner,
                                tuple(zip(bins, bins[1:])), support_hulls)


def closed_charges(matrices):
    states = len(matrices[0])
    for initial in range(states):
        values = [None] * states
        values[initial] = 0
        for matrix in matrices:
            following = [None] * len(matrix[0])
            for previous, value in enumerate(values):
                if value is None:
                    continue
                for state, charge in enumerate(matrix[previous]):
                    if charge is not None:
                        candidate = value + charge
                        old = following[state]
                        following[state] = candidate if old is None else max(old, candidate)
            values = following
        yield values[initial]


def cycle_charge(matrices):
    return Q(max(value for value in closed_charges(matrices) if value is not None), SCALE)


def cycle_matrices(disks, counts, h, side_price, prices, intervals, support_hulls):
    matrices = []
    for i, transitions in enumerate(counts):
        pair = tuple(sorted((prices[i - 1], prices[i])))
        matrices.append(interval_cell_matrix(disks, h, side_price, pair, 1, intervals))
        if transitions > 1:
            straight = interval_cell_matrix(disks, h, side_price, (prices[i],), 0,
                                            intervals, support_hulls)
            matrices.extend([straight] * (transitions - 1))
    return tuple(matrices)


def refine_cycle_charge(disks, counts, h, side_price, prices, matrices, intervals,
                        support_hulls, subdivisions, cutoff):
    refined = []
    conditioned = {}
    for i in range(len(matrices)):
        rotation = matrices[i:] + matrices[:i]
        if rotation not in conditioned:
            retained = tuple(index for index, value in enumerate(closed_charges(rotation))
                             if value is not None and value > cutoff)
            conditioned[rotation] = tuple(
                (lo + (hi - lo) * Q(j, subdivisions), lo + (hi - lo) * Q(j + 1, subdivisions))
                for index in retained for lo, hi in (intervals[index],) for j in range(subdivisions)
            )
        refined.append(conditioned[rotation])
    if not all(refined):
        return cutoff

    fine_matrices = []
    for i, transitions in enumerate(counts):
        pair = tuple(sorted((prices[i - 1], prices[i])))
        step = len(fine_matrices)
        fine_matrices.append(interval_cell_matrix(
            disks, h, side_price, pair, 1, refined[step], outgoing=refined[(step + 1) % len(refined)],
        ))
        for _ in range(transitions - 1):
            step = len(fine_matrices)
            fine_matrices.append(interval_cell_matrix(
                disks, h, side_price, (prices[i],), 0, refined[step], support_hulls,
                outgoing=refined[(step + 1) % len(refined)],
            ))
    # Each rotated cycle has the same maximum. Enumerate starts at the
    # transition with the fewest retained intervals.
    start = min(range(len(refined)), key=lambda i: len(refined[i]))
    rotation = fine_matrices[start:] + fine_matrices[:start]
    return max((value for value in closed_charges(rotation)
                if value is not None and value > cutoff), default=cutoff)


def transition_cycle_sq(disks, counts, h, side_price, prices, bins, *, support_hulls=False,
                        refinement=None):
    intervals = tuple(zip(bins, bins[1:]))
    matrices = cycle_matrices(disks, counts, h, side_price, prices, intervals, support_hulls)
    transitions = sum(counts)
    assert len(matrices) == transitions
    constant, _ = polygon_side_majorant(disks, side_price)
    budget = h**2 + (disks - transitions) * constant + side_price * (6 * disks - 2 - transitions)
    budget -= sum(prices)
    charge = cycle_charge(matrices) * SCALE
    if refinement is not None:
        subdivisions, score = refinement
        cutoff = (2 * h * score - budget) * SCALE
        if charge > cutoff:
            fine_charge = refine_cycle_charge(disks, counts, h, side_price, prices, matrices,
                                              intervals, support_hulls, subdivisions, cutoff)
            charge = min(charge, fine_charge)
    upper = (budget + Q(charge, SCALE)) / (2 * h)
    assert upper > 0
    return upper**2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--disks", type=int, choices=(26, 32), default=26)
    parser.add_argument("--bins", type=int, default=24)
    parser.add_argument("--balanced-bins", type=int,
                        help="use this many bins for the leading balanced profiles")
    parser.add_argument("--balanced-coarse-bins", type=int,
                        help="use this coarse grid before pruning the balanced profiles")
    parser.add_argument("--balanced-prune-score", type=Q,
                        help="refine only angle bins that can exceed this score")
    parser.add_argument("--global-replay", action="store_true",
                        help="combine the cycle bounds with the full case cover")
    parser.add_argument("--refine-profiles", action="store_true",
                        help="also refine the remaining high-charge fourteen-transition profiles")
    parser.add_argument("--support-hulls", action="store_true",
                        help="include the support-offset area bound on straight wall cells")
    args = parser.parse_args()
    if args.bins < 1:
        parser.error("--bins must be positive")
    if args.balanced_bins is not None and args.balanced_bins < 1:
        parser.error("--balanced-bins must be positive")
    coarse_bins = args.balanced_coarse_bins if args.balanced_coarse_bins is not None else args.bins
    if coarse_bins < 1 or (args.balanced_coarse_bins is not None and args.balanced_prune_score is None):
        parser.error("--balanced-coarse-bins must be positive and requires --balanced-prune-score")
    if args.balanced_prune_score is not None and (
        args.balanced_bins is None or args.balanced_bins % coarse_bins
    ):
        parser.error("--balanced-prune-score requires --balanced-bins to be a multiple of the coarse grid")
    if args.refine_profiles and not args.global_replay:
        parser.error("--refine-profiles requires --global-replay")
    bins = tuple(Q(i, 2 * args.bins) for i in range(args.bins + 1))
    if args.disks == 26:
        h, side_price = Q("2.72"), Q("0.0134")
        profiles = ((3, 3, 4, 4), (3, 4, 3, 4))
        price_by_count = {2: Q("0.20"), 3: Q("0.165"), 4: Q("0.115"), 5: Q("0.085")}
        if args.global_replay:
            profiles += ((3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 3, 5), (2, 4, 4, 4), (3, 4, 4, 4))
    else:
        h, side_price = Q("3.06402"), Q("0.0134")
        profiles = ((4, 4, 4, 4),)
        price_by_count = {2: Q("0.22"), 3: Q("0.185"), 4: Q("0.155"), 5: Q("0.125")}
        if args.global_replay:
            profiles += ((3, 4, 4, 4), (3, 4, 5, 4), (3, 3, 4, 4), (3, 4, 3, 4),
                         (3, 3, 3, 5), (2, 4, 4, 4), (3, 4, 4, 5))
    bounds = {}
    balanced = {(3, 3, 4, 4), (3, 4, 3, 4)} if args.disks == 26 else {(4, 4, 4, 4)}
    for counts in profiles:
        prices = tuple(price_by_count[count] for count in counts)
        profile_h, profile_side_price = h, side_price
        profile_bins = bins
        profile_support_hulls = args.support_hulls
        refinement = None
        if counts in balanced and args.balanced_bins is not None:
            if args.balanced_prune_score is None:
                profile_bins = tuple(Q(i, 2 * args.balanced_bins) for i in range(args.balanced_bins + 1))
            else:
                profile_bins = tuple(Q(i, 2 * coarse_bins) for i in range(coarse_bins + 1))
                refinement = args.balanced_bins // coarse_bins, args.balanced_prune_score
        if args.disks == 26 and counts in balanced:
            profile_h, profile_side_price = Q("2.7892"), Q("0.01297")
            prices = tuple(Q("0.27" if count == 3 else "0.06") for count in counts)
        if args.disks == 32 and counts == (3, 4, 4, 5):
            prices = tuple(map(Q, (".20", ".095", ".17", ".095")))
            profile_bins = tuple(Q(i, 64) for i in range(33))
            profile_support_hulls = True
        if args.disks == 26 and counts in ((3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 3, 5)):
            profile_bins = tuple(Q(i, 56) for i in range(29))
            profile_support_hulls = True
            if counts == (3, 3, 3, 3):
                prices = (Q("0.20"),) * 4
            elif counts == (3, 3, 3, 4):
                refinement = 16, Q("2.67190")
            else:
                refinement = 8, Q("2.67190")
        bound = transition_cycle_sq(args.disks, counts, profile_h, profile_side_price, prices,
                                    profile_bins, support_hulls=profile_support_hulls, refinement=refinement)
        bounds[counts] = bound
        upper = isqrt(bound.numerator * SCALE**2 // bound.denominator) + 1
        print(f"{counts}: upper {upper // SCALE}.{upper % SCALE:012d}", flush=True)
    if args.global_replay:
        refine = None
        if args.refine_profiles:
            threshold = Q("2.673" if args.disks == 26 else "2.9715")**2

            def refine(counts, prices, old_bound):
                if old_bound <= threshold:
                    return old_bound
                bound = transition_cycle_sq(args.disks, counts, h, side_price, prices, bins,
                                            support_hulls=args.support_hulls)
                upper = isqrt(bound.numerator * SCALE**2 // bound.denominator) + 1
                print(f"{counts}: refined upper {upper // SCALE}.{upper % SCALE:012d}", flush=True)
                return bound

        cases = combined_perimeter_cases_sq(args.disks, bounds, cycle_refiner=refine)
        limiting = max(cases, key=cases.get)
        bound = cases[limiting]
        upper = isqrt(bound.numerator * SCALE**2 // bound.denominator) + 1
        print(f"Limiting case: {limiting}")
        print(f"Global upper bound: {upper // SCALE}.{upper % SCALE:012d}")


if __name__ == "__main__":
    main()
