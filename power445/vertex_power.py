#!/usr/bin/env python3
"""Certify power and angle discrepancies in clusters of cells at corners."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import ceil, pi, tan

from certify import (NEIGHBOR_RADIUS_FLOORS, PI_LOWER, PI_UPPER, SCALE, one_angle_cap,
                     wall_angle_cap, wall_angle_tan)

HALF = Q(1, 2)
TYPES = ((4, 2, 1), (5, 2, 1), (5, 2, 0), (6, 0, 0), (7, 0, 0))
PRICES = {
    26: ('2.6744', '0.14421432', '0.00853099', '0.02996199', '-0.00636818'),
    32: ('2.9737', '0.14496441', '0.00848030', '0.03012282', '-0.00638280'),
}


def wall_projection_shifts(h, small_angle, corner, radius_floor):
    """Radius coefficient adjustments for the small-angle owner and its neighbor."""
    lo, hi = small_angle
    assert 0 <= lo <= hi <= Q(1, 4)
    lower, upper = wall_angle_tan(lo)[0], wall_angle_tan(hi)[1]
    cost = h * radius_floor * (corner + lower) / (2 * (1 + upper**2))
    return cost * upper**2, -cost


def invert_curvature(matrix):
    """Invert the positive definite curvature matrix over the rationals."""
    size = len(matrix)
    inverse = [list(row) + [Q(i == j) for j in range(size)]
               for i, row in enumerate(matrix)]
    for i, row in enumerate(inverse):
        pivot = row[i]
        assert pivot > 0
        inverse[i] = row = [value / pivot for value in row]
        for j, other in enumerate(inverse):
            if j != i:
                multiplier = other[i]
                inverse[j] = [x - multiplier * y for x, y in zip(other, row)]
    return tuple(tuple(row[size:]) for row in inverse)


def derivative_bounds(positive, negative, denominator):
    candidates = [p * difference / value**2
                  for difference in (positive[0]**2 - negative[1]**2,
                                     positive[1]**2 - negative[0]**2)
                  for p in (PI_LOWER, PI_UPPER) for value in denominator]
    return min(candidates), max(candidates)


def interior_sample(lo, hi, approximate):
    units = 2**24
    position = round((approximate - float(lo)) / float(hi - lo) * units)
    return lo + (hi - lo) * Q(max(1, min(units - 1, position)), units)


@lru_cache(maxsize=16384)
def free_angle_cap(kind, price, interval):
    """Upper bound q + price*z with one distinguished interior half-angle x."""
    sides, wall, corner = kind
    lo, hi = interval
    available = 1 - Q(corner, 4)
    rest = sides - wall - corner - 1
    if not wall:
        x = max(lo, min(hi, available / (rest + 1)))
        return 1 / (corner + wall_angle_tan(x)[0] + rest * wall_angle_tan((available - x) / rest)[0])

    def ranges(x):
        return max(0, available - x - Q(rest, 2)), min(Q(wall, 2), available - x)

    def sample_wall(x):
        low, high = map(float, ranges(x))
        if rest:
            for _ in range(24):
                z = (low + high) / 2
                a = tan(pi * x)
                b = tan(pi * z / wall)
                c = tan(pi * (float(available) - x - z) / rest)
                d = corner + a + wall * b + rest * c
                if float(price) + pi * (c*c - b*b) / (d*d) > 0:
                    low = z
                else:
                    high = z
        return (low + high) / 2

    def approximate(x):
        z = sample_wall(x)
        terms = corner + tan(pi * x) + wall * tan(pi * z / wall)
        if rest:
            terms += rest * tan(pi * (float(available) - x - z) / rest)
        return 1 / terms + float(price) * z

    left, right = map(float, interval)
    for _ in range(28):
        u, v = (2 * left + right) / 3, (left + 2 * right) / 3
        if approximate(u) < approximate(v):
            left = u
        else:
            right = v
    x = interior_sample(lo, hi, (left + right) / 2)
    low_z, high_z = ranges(x)
    z = interior_sample(low_z, high_z, sample_wall(float(x))) if rest else low_z
    ax, az = wall_angle_tan(x), wall_angle_tan(z / wall)
    ay = wall_angle_tan((available - x - z) / rest) if rest else (Q(0), Q(0))
    denominator = tuple(corner + a + wall * b + rest * c for a, b, c in zip(ax, az, ay))
    base = 1 / denominator[0] + price * z
    if not rest:
        derivative = derivative_bounds(az, ax, denominator)
        return base + max((g - price) * (u - x) for u in interval for g in derivative)

    dx = derivative_bounds(ay, ax, denominator)
    dz = derivative_bounds(ay, az, denominator)
    vertices = {lo, hi}
    vertices.update(u for u in (available - Q(rest, 2), available - Q(wall, 2)) if lo < u < hi)
    return base + max(gx * (u - x) + (price + gz) * (v - z)
                      for u in vertices for v in ranges(u) for gx in dx for gz in dz)


def pentagon_cluster_angle_loss(plane, price, middle, *, h=None, radius_floors=None,
                                shared=(), link=None, short_flank=False):
    """Bound the four-cell contribution with both wall and triple angle sums."""
    pivot, flank = TYPES[1:3]
    assert middle == flank or middle in ((5, 0, 0), TYPES[3])
    left = (4, 2, 0) if short_flank else flank
    kinds = pivot, left, flank, middle
    weights = tuple(Q(1, 2) if cell in shared else Q(1) for cell in range(4))

    def angles(point):
        a, b, u, d, f, x, y, *middle_wall = point
        v = Q(3, 4) - a - b - u
        left_free = left[0] - 3
        left_rest = (HALF + a - d - x) / left_free
        right_rest = (HALF + b - f - y) / 2
        first, second = HALF - u - x, HALF - v - y
        if middle_wall:
            g, = middle_wall
            between = (HALF - d, g, first, second, HALF + d - g - first - second)
        else:
            remaining = middle[0] - 2
            between = (first, second) + ((1 - first - second) / remaining,) * remaining
        return ((a, b, u, v), (HALF - a, d, x) + (left_rest,) * left_free,
                (HALF - b, f, y, right_rest, right_rest), between)

    if middle == flank:
        samples = (
            (".24133853", ".24111708", ".13420556", ".25131191",
             ".24395053", ".18459577", ".18596038", ".24063549"),
            (".24132515", ".24111206", ".13420000", ".25132748",
             ".24420547", ".18464147", ".18595994", ".24088319"),
        )
    else:
        samples = (
            (".24159460", ".24159460", ".13340540", ".24427003",
             ".24427003", ".18415908", ".18415908"),
        )

    dimensions = len(samples[0])
    origins = angles((Q(0),) * dimensions)
    shifts = [angles(tuple(Q(i == j) for j in range(dimensions))) for i in range(dimensions)]

    coefficients = tuple(
        tuple(tuple(x - y for x, y in zip(shift[cell], origin)) for shift in shifts)
        for cell, origin in enumerate(origins)
    )
    if link is None:
        link_constant = Q(0)
        link_gradient = (Q(0),) * dimensions
    else:
        cell, angle, multiplier = link
        link_constant = multiplier * origins[cell][angle]
        link_gradient = tuple(multiplier * direction[angle] for direction in coefficients[cell])

    # Each free coordinate occurs as an actual angle in one of these rows.
    axes = ((0, 0), (0, 1), (0, 2), (1, 1), (2, 1), (1, 2), (2, 2))
    if middle == flank:
        axes += ((3, 1),)
    first_middle, second_middle = (2, 3) if middle == flank else (0, 1)
    triples = (((0, 2), (1, 2), (3, first_middle)),
               ((0, 3), (2, 2), (3, second_middle)))

    def weighted_sample(sample):
        # Coordinate ascent only chooses the point used by the rational proof.
        directions = tuple(tuple(tuple(map(float, c[axis])) for c in coefficients)
                           for axis in range(dimensions))
        wall_derivative = tuple(float(price) * sum(float(w) * sum(row[:kind[1]])
                                                   for w, row, kind in zip(weights, direction, kinds))
                                for direction in directions)
        point = list(map(float, sample))
        for _ in range(50):
            change = 0.0
            for axis, direction in enumerate(directions):
                rows = angles(point)
                bounds = [sorted((-x / c, (.5 - x) / c))
                          for row, dr in zip(rows, direction) for x, c in zip(row, dr) if c]
                lo, hi = max(b[0] for b in bounds), min(b[1] for b in bounds)
                for _ in range(26):
                    step = (lo + hi) / 2
                    gradient = wall_derivative[axis] + float(link_gradient[axis])
                    for row, dr, kind, weight in zip(rows, direction, kinds, weights):
                        tips = [tan(pi * (x + step*c)) for x, c in zip(row, dr)]
                        gradient -= float(weight) * pi * sum(c * t*t for c, t in zip(dr, tips)) \
                            / (kind[2] + sum(tips))**2
                    if gradient > 0:
                        lo = step
                    else:
                        hi = step
                step = (lo + hi) / 2
                point[axis] += step
                change = max(change, abs(step))
            if change < 1e-8:
                break
        candidate = tuple(Q(round(x * 10**9), 10**9) for x in point)
        return candidate if all(0 < x < HALF for row in angles(candidate) for x in row) else sample

    def local(point):
        """Value and derivative enclosures of the weighted score at another center."""
        rows = angles(point)
        assert all(0 < angle < HALF for row in rows for angle in row)
        tangents = tuple(tuple(wall_angle_tan(angle) for angle in row) for row in rows)
        denoms = tuple(tuple(kind[2] + sum(t) for t in zip(*row))
                       for kind, row in zip(kinds, tangents))
        wall_term = price * sum(w * sum(row[:kind[1]]) for w, row, kind in zip(weights, rows, kinds))
        wall_term += link_constant + sum(g * x for g, x in zip(link_gradient, point))
        gradients = []
        for coeff, tangent, denom in zip(coefficients, tangents, denoms):
            derivatives = []
            for direction in coeff:
                terms = [sorted(-c * (1 + t**2) for t in enclosure)
                         for c, enclosure in zip(direction, tangent)]
                bounds = [p * value / d**2 for p, value, d in
                          product((PI_LOWER, PI_UPPER), map(sum, zip(*terms)), denom)]
                derivatives.append((min(bounds), max(bounds)))
            gradients.append(derivatives)
        wall_gradient = tuple(link_gradient[axis] + price * sum(w * sum(coeff[axis][:kind[1]])
                              for w, coeff, kind in zip(weights, coefficients, kinds))
                              for axis in range(dimensions))

        def weighted(factors):
            squared = [w * f**2 for w, f in zip(weights, factors)]
            upper = wall_term + sum(f2 / denom[0] for f2, denom in zip(squared, denoms))
            derivative = tuple(tuple(g + sum(f2 * entry[axis][end]
                                              for f2, entry in zip(squared, gradients))
                                     for end in (0, 1)) for axis, g in enumerate(wall_gradient))
            return upper, derivative

        floats = (float(wall_term), tuple(float(d[0]) for d in denoms))
        return rows, weighted, floats

    def box_ranges(rows, widths):
        return tuple(tuple((angle - spread, angle + spread)
                           for angle, column in zip(row, zip(*coeff))
                           for spread in (sum(abs(c) * w for c, w in zip(column, widths)),))
                     for row, coeff in zip(rows, coefficients))

    def box_tangents(ranges):
        lower = tuple(tuple(wall_angle_tan(lo)[0] for lo, _ in row) for row in ranges)
        higher = tuple(tuple(wall_angle_tan(hi)[1] for _, hi in row) for row in ranges)
        denom_max = tuple(kind[2] + sum(row) for kind, row in zip(kinds, higher))
        return lower, higher, tuple(tuple(PI_LOWER**2 * t / d**2 for t in row)
                                   for row, d in zip(lower, denom_max))

    def transfer_choices(lower, higher, ranges):
        """The same triple and wall transfers as the box proof, priced on one sub-box."""
        zero = (Q(0),) * len(kinds)
        adjustments = []
        for triple in triples:
            lows = [lower[cell][i] for cell, i in triple]
            highs = [higher[cell][i] for cell, i in triple]
            prices = [radius_floors[kinds[cell]] * t**2 / (1 + t**2)
                      for (cell, _), t in zip(triple, lows)]
            choices = [zero]
            for receiver in range(3):
                delta = [Q(0)] * 4
                receiver_cell, _ = triple[receiver]
                transfer = sum(weights[cell] * prices[j]
                               for j, (cell, _) in enumerate(triple) if j != receiver)
                for j, (cell, _) in enumerate(triple):
                    delta[cell] = (-transfer * lows[j] / weights[receiver_cell] if j == receiver
                                   else prices[j] * highs[j])
                choices.append(tuple(h * term / 2 for term in delta))
            adjustments.append(choices)
        for wall, flank_cell in enumerate((1, 2)):
            lo, hi = ranges[0][wall]
            if lo < Q(1, 4) < hi:
                continue
            if hi <= Q(1, 4):
                payer, neighbor, small = 0, flank_cell, (lo, hi)
            else:
                payer, neighbor, small = flank_cell, 0, (HALF - hi, HALF - lo)
            kind = kinds[payer]
            own, other = wall_projection_shifts(h, small, kind[2], radius_floors[kind])
            delta = list(zero)
            delta[payer], delta[neighbor] = own, other
            adjustments.append([tuple(share * d for d in delta)
                                for share in (Q(0), Q(1, 4), Q(1, 2), Q(1))])
        return adjustments

    def subbox_bound(sample, widths, goal, budget):
        """Branch and bound over sub-boxes of one box around the sample.

        Every sub-box is bounded by min over transfer choices priced on that
        sub-box alone, using the curvature of the whole box (outer bound only,
        since sub-box centers are not the sample) for the concave quadratic
        and coupled bounds. The result bounds the score over the whole box.
        """
        _, _, outer = box_tangents(box_ranges(angles(sample), widths))
        row_curvature = tuple(tuple(Q((w * a * SCALE) // 1, SCALE) for a in row)
                              for w, row in zip(weights, outer))
        curvature = tuple(row_curvature[cell][i] for cell, i in axes)
        directions = [(c, direction) for row, coeff in zip(row_curvature, coefficients)
                      for c, direction in zip(row, zip(*coeff))]
        hessian = [[sum(c * direction[i] * direction[j] for c, direction in directions)
                    for j in range(dimensions)] for i in range(dimensions)]
        hessian_inverse = invert_curvature(hessian)
        import heapq

        def evaluate(center, sub):
            rows, weighted, (wall_float, denom_float) = local(center)
            ranges = box_ranges(rows, sub)
            lower, higher, _ = box_tangents(ranges)
            adjustments = transfer_choices(lower, higher, ranges)
            combos = []
            for terms in product(*adjustments):
                factors = tuple(1 + sum(cell) for cell in zip(*terms))
                assert min(factors) > 0
                approx = wall_float + sum(float(w) * float(f)**2 / d
                                          for w, f, d in zip(weights, factors, denom_float))
                combos.append((approx, factors))
            combos.sort(key=lambda item: item[0])
            best, best_derivative = None, None
            for _, factors in combos[:3]:
                value, derivative = weighted(factors)
                slopes = [max(abs(lo), abs(hi)) for lo, hi in derivative]
                curves = [c * factors[cell]**2 for c, (cell, _) in zip(curvature, axes)]
                locations = [min(w, s / (2 * c)) for s, c, w in zip(slopes, curves, sub)]
                quad = value + sum(s * x - c * x**2 for s, c, x in zip(slopes, curves, locations))
                middle_gradient = [w * (lo + hi) / 2 for w, (lo, hi) in zip(sub, derivative)]
                remainder = sum(w * (hi - lo) / 2 for w, (lo, hi) in zip(sub, derivative))
                gain = sum(x * y * hessian_inverse[i][j] / (sub[i] * sub[j])
                           for i, x in enumerate(middle_gradient)
                           for j, y in enumerate(middle_gradient))
                coupled = value + remainder + gain / (4 * min(factors)**2)
                bound = min(quad, coupled)
                if best is None or bound < best:
                    best, best_derivative = bound, derivative
                if best <= goal:
                    break
            return best, best_derivative

        # Best first: always split the sub-box with the largest bound. The
        # leaves always partition the box, so their largest bound bounds it.
        counter = 0
        bound, derivative = evaluate(tuple(sample), tuple(widths))
        heap = [(-bound, counter, tuple(sample), tuple(widths), derivative)]
        nodes, passed = 1, 0
        while heap and -heap[0][0] > goal and nodes < budget:
            _, _, center, sub, derivative = heapq.heappop(heap)
            axis = max(range(dimensions),
                       key=lambda i: sub[i] * max(map(abs, derivative[i])))
            half = sub[axis] / 2
            for sign in (-1, 1):
                child = list(center)
                child[axis] += sign * half
                narrow = list(sub)
                narrow[axis] = half
                bound, child_derivative = evaluate(tuple(child), tuple(narrow))
                nodes += 1
                counter += 1
                heapq.heappush(heap, (-bound, counter, tuple(child), tuple(narrow), child_derivative))
        worst = -heap[0][0]
        if __import__('os').environ.get('DBG'):
            print('  subbox nodes', nodes, 'passed leaves', passed, 'worst', float(worst), flush=True)
        return worst

    def support(sample):
        rows = angles(sample)
        assert all(0 < angle < HALF for row in rows for angle in row)
        tangents = tuple(tuple(wall_angle_tan(angle) for angle in row) for row in rows)
        denoms = tuple(tuple(kind[2] + sum(t) for t in zip(*row))
                       for kind, row in zip(kinds, tangents))
        wall_term = price * sum(w * sum(row[:kind[1]]) for w, row, kind in zip(weights, rows, kinds))
        wall_term += link_constant + sum(g * x for g, x in zip(link_gradient, sample))
        gradients = []
        for coeff, tangent, denom in zip(coefficients, tangents, denoms):
            derivatives = []
            for direction in coeff:
                terms = [sorted(-c * (1 + t**2) for t in enclosure)
                         for c, enclosure in zip(direction, tangent)]
                bounds = [p * value / d**2 for p, value, d in
                          product((PI_LOWER, PI_UPPER), map(sum, zip(*terms)), denom)]
                derivatives.append((min(bounds), max(bounds)))
            gradients.append(derivatives)
        wall_gradient = tuple(link_gradient[axis] + price * sum(w * sum(coeff[axis][:kind[1]])
                              for w, coeff, kind in zip(weights, coefficients, kinds))
                              for axis in range(dimensions))

        def weighted(factors):
            squared = [w * f**2 for w, f in zip(weights, factors)]
            upper = wall_term + sum(f2 / denom[0] for f2, denom in zip(squared, denoms))
            derivative = tuple(tuple(g + sum(f2 * entry[axis][end]
                                              for f2, entry in zip(squared, gradients))
                                     for end in (0, 1)) for axis, g in enumerate(wall_gradient))
            return upper, derivative

        ones = (Q(1),) * 4
        base, slope = weighted(ones)
        upper = base + sum(max(d * (x - point) for d, x in product(derivative, (Q(0), HALF)))
                           for point, derivative in zip(sample, slope))
        if h is None:
            return upper
        lower_base = wall_term + sum(w / denom[1] for w, denom in zip(weights, denoms))
        def intervals(widths):
            return tuple(tuple((angle - spread, angle + spread)
                               for angle, column in zip(row, zip(*coeff))
                               for spread in (sum(abs(c) * w for c, w in zip(column, widths)),))
                         for row, coeff in zip(rows, coefficients))

        def tangent_curvature(ranges):
            lower = tuple(tuple(wall_angle_tan(lo)[0] for lo, _ in row) for row in ranges)
            higher = tuple(tuple(wall_angle_tan(hi)[1] for _, hi in row) for row in ranges)
            denom_max = tuple(kind[2] + sum(row) for kind, row in zip(kinds, higher))
            return lower, higher, tuple(tuple(PI_LOWER**2 * t / d**2 for t in row)
                                       for row, d in zip(lower, denom_max))

        trials = map(Q, (".002", ".004", ".006", ".008", ".010", ".012", ".016",
                         ".020", ".024", ".028", ".032", ".040", ".048"))
        boxes = ((wall_width,) * 2 + (width,) * (dimensions - 2) for width in trials
                 for wall_width in sorted({width, min(width, Q(".008"))}))
        for widths in boxes:
            ranges = intervals(widths)
            if any(lo <= 0 or hi >= HALF for row in ranges for lo, hi in row):
                continue
            lower, higher, outer = tangent_curvature(ranges)
            _, _, inner = tangent_curvature(intervals(tuple(w / 2 for w in widths)))
            # The angle sum in each row is constant. Cauchy's inequality
            # bounds its reciprocal tangent weight's curvature by
            # -2*pi**2*sum(tan(angle)*direction**2)/denom**2.
            row_curvature = tuple(tuple(Q((w * (a + 3*b) * SCALE / 4) // 1, SCALE)
                                        for a, b in zip(outside, inside))
                                  for w, outside, inside in zip(weights, outer, inner))
            curvature = tuple(row_curvature[cell][i] for cell, i in axes)

            def quadratic(factors, *, boundary=False):
                value, derivative = weighted(factors)
                slopes = [max(abs(lo), abs(hi)) for lo, hi in derivative]
                curves = [c * factors[cell]**2 for c, (cell, _) in zip(curvature, axes)]
                locations = [min(w, s / (2 * c)) for s, c, w in zip(slopes, curves, widths)]
                peaks = [s * x - c * x**2 for s, c, x in zip(slopes, curves, locations)]
                value += sum(peaks)
                if boundary:
                    value += max(s * w - c * w**2 - peak
                                 for s, c, w, peak in zip(slopes, curves, widths, peaks))
                return value

            directions = [(c, direction) for row, coeff in zip(row_curvature, coefficients)
                          for c, direction in zip(row, zip(*coeff))]
            matrix = [[widths[i] * widths[j] * sum(c * direction[i] * direction[j]
                                                   for c, direction in directions)
                       for j in range(dimensions)] for i in range(dimensions)]
            box_slope = sum(w * max(abs(lo), abs(hi)) for w, (lo, hi) in zip(widths, slope))
            inverse = invert_curvature(matrix)
            face_curvature = 1 / max(row[i] for i, row in enumerate(inverse))
            exterior = min(quadratic(ones, boundary=True), base + box_slope - face_curvature)
            # Every ray from the sample through the box boundary has
            # nonincreasing score beyond that boundary by concavity.
            _dbg = __import__('os').environ.get('DBG')
            if _dbg: print('  box', [float(w) for w in widths[:3]], 'exterior', float(exterior), 'lower_base', float(lower_base), 'upper', float(upper), flush=True)
            if exterior >= lower_base or exterior >= upper:
                continue
            zero = (Q(0),) * len(kinds)
            adjustments = []
            for triple in triples:
                lows = [lower[cell][i] for cell, i in triple]
                highs = [higher[cell][i] for cell, i in triple]
                prices = [radius_floors[kinds[cell]] * t**2 / (1 + t**2)
                          for (cell, _), t in zip(triple, lows)]
                choices = [zero]
                for receiver in range(3):
                    delta = [Q(0)] * 4
                    receiver_cell, _ = triple[receiver]
                    # The transferred area price is paid at the payer's weight.
                    # The objective will multiply the receiver's shift by its
                    # own weight when evaluating the adjusted cap.
                    transfer = sum(weights[cell] * prices[j]
                                   for j, (cell, _) in enumerate(triple) if j != receiver)
                    for j, (cell, _) in enumerate(triple):
                        delta[cell] = (-transfer * lows[j] / weights[receiver_cell] if j == receiver
                                       else prices[j] * highs[j])
                    for _sh in ((Q(1, 4), Q(1, 2), Q(3, 4), Q(1)) if __import__('os').environ.get('TSHARES') else (Q(1),)):
                        choices.append(tuple(_sh * h * term / 2 for term in delta))
                adjustments.append(choices)

            for wall, flank_cell in enumerate((1, 2)):
                lo, hi = ranges[0][wall]
                if lo < Q(1, 4) < hi:
                    continue
                if hi <= Q(1, 4):
                    payer, neighbor, small = 0, flank_cell, (lo, hi)
                else:
                    payer, neighbor, small = flank_cell, 0, (HALF - hi, HALF - lo)
                kind = kinds[payer]
                own, other = wall_projection_shifts(h, small, kind[2], radius_floors[kind])
                delta = list(zero)
                delta[payer], delta[neighbor] = own, other
                adjustments.append([tuple(share * d for d in delta)
                                    for share in (Q(0), Q(1, 4), Q(1, 2), Q(1))])
            for terms in product(*adjustments):
                factors = tuple(1 + sum(cell) for cell in zip(*terms))
                assert min(factors) > 0
                # Use the interval midpoint gradient in the exact quadratic
                # maximum and pay its uncertainty over the unit box.
                adjusted, gradient = weighted(factors)
                center = [w * (lo + hi) / 2 for w, (lo, hi) in zip(widths, gradient)]
                remainder = sum(w * (hi - lo) / 2 for w, (lo, hi) in zip(widths, gradient))
                gain = sum(x * y * entry for x, row in zip(center, inverse)
                           for y, entry in zip(center, row))
                coupled = adjusted + remainder + gain / (4 * min(factors)**2)
                upper = min(upper, max(exterior, min(quadratic(factors), coupled)))
                if upper == exterior:
                    break
            _sub = __import__('os').environ.get('SUBBOX')
            _all = __import__('os').environ.get('SUBBOX_ALL')
            if ((_sub and middle == (5, 0, 0) and link is None and not shared) or _all) and exterior < upper:
                goal = sum(w * plane[kind] for w, kind in zip(weights, kinds)) - Q(_sub or '1')
                goal = max(goal, exterior)
                if goal < upper:
                    inside = subbox_bound(sample, widths, goal, int(__import__('os').environ.get('SUBBOX_NODES', '4000')))
                    if _dbg: print('  subbox interior', float(inside), 'goal', float(goal), flush=True)
                    upper = min(upper, max(exterior, inside))
            if _dbg: print('  -> upper after box', float(upper), 'exterior', float(exterior), flush=True)
        return upper

    samples = tuple(tuple(map(Q, sample)) for sample in samples)
    if shared or middle == (5, 0, 0) or short_flank or link is not None:
        samples = (weighted_sample(samples[0]),)
    upper = min(map(support, samples))
    target = sum(w * plane[kind] for w, kind in zip(weights, kinds))
    rounded = Q((target - upper) * SCALE // 1, SCALE)
    return max(0, rounded) if link is None else rounded


def pentagonal_cluster_losses(plane, price, h, radius_floors):
    """Return cluster losses, with a separate pair bound that halves interior middles."""
    straight, interior = TYPES[2:4]

    def loss(middle, *shared):
        return pentagon_cluster_angle_loss(plane, price, middle, h=h,
                                           radius_floors=radius_floors, shared=shared)

    single = min(loss(straight), loss(interior))
    interior_middle = loss(interior, 3)
    # A straight middle cannot flank another pivot. The only possible
    # overlap is an interior hexagon shared by two clusters, so among
    # three clusters there is one disjoint from the other two.
    half_middle_pair = 2 * min(single, interior_middle)
    pair = max(single, half_middle_pair)
    return single, pair, pair + single, half_middle_pair


def linked_two_pentagon_middle_loss(plane, price, h, radius_floors, typed_loss, ordinary_pair):
    """Charge four pentagonal corners, two with pentagon middles, across a wall link."""
    typed, straight, interior = (5, 0, 0), TYPES[2], TYPES[3]
    link_price = Q(3, 200)

    def loss(middle, link=None):
        return pentagon_cluster_angle_loss(
            plane, price, middle, h=h, radius_floors=radius_floors,
            shared=(3,) if middle == interior else (), link=link,
        )

    # A straight middle attaches to the left flank, so the linked transition
    # is on the right flank. Reflect the local cluster coordinates as needed.
    typed_link = loss(typed, (1, 1, link_price))
    ordinary_link = min(loss(straight, (2, 1, link_price)),
                        loss(interior, (1, 1, link_price)))
    ordinary_single = min(loss(straight), loss(interior))
    # The normalized angles at the link sum to 1/2. With two unlinked
    # ordinary clusters, use their pair bound instead of two single charges.
    return link_price / 2 + min(
        2 * typed_link + ordinary_pair,
        typed_link + ordinary_link + typed_loss + ordinary_single,
        2 * ordinary_link + 2 * typed_loss,
    )


def affine_charges(disks, price, b, c, d):
    outside = [(wall_angle_cap(m, w, k, price, sample_steps=28), m, w, k)
               for m in range(3, disks + 4) for k in (0, 1) for w in range(2*k, m-k+1, 2)]
    outside += [(price * (1 - Q(k, 4)), 3, 0, k) for k in (2, 3)]
    a = Q(ceil(max(u - m*b - w*c - k*d for u, m, w, k in outside) * SCALE), SCALE)
    other_loss = min(a + m*b + w*c + k*d - u for u, m, w, k in outside if (m, w, k) not in TYPES)
    return {kind: a + kind[0]*b + kind[1]*c + kind[2]*d for kind in TYPES}, other_loss


def triple_losses(disks, bins):
    h, price, b, c, d = map(Q, PRICES[disks])
    plane, other_loss = affine_charges(disks, price, b, c, d)
    intervals = tuple((Q(i, 2*bins), Q(i+1, 2*bins)) for i in range(bins))
    floor = NEIGHBOR_RADIUS_FLOORS[disks]

    @lru_cache(maxsize=None)
    def cap(kind, i, factor=Q(1)):
        value = factor**2 * free_angle_cap(kind, price / factor**2, intervals[i])
        return Q(ceil(value * SCALE), SCALE)

    def price_box(kinds, indices, unpriced):
        angles = [intervals[i] for i in indices]
        lower = [wall_angle_tan(lo)[0] for lo, _ in angles]
        # A singular upper endpoint occurs only when the other two bins start at zero.
        if any(hi == HALF for _, hi in angles):
            return unpriced
        upper = [wall_angle_tan(hi)[1] for _, hi in angles]
        weights = [floor * tangent**2 / (1 + tangent**2) for tangent in lower]
        for receiver in range(3):
            for share in (Q(1, 2), Q(1)):
                factors = [1 + h * share * w * u / 2 for w, u in zip(weights, upper)]
                factors[receiver] = 1 - h * share * (sum(weights) - weights[receiver]) * lower[receiver] / 2
                assert factors[receiver] > 0
                unpriced = min(unpriced, sum(cap(t, i, f) for t, i, f in zip(kinds, indices, factors)))
        return unpriced

    best_angle, best_power = other_loss, other_loss
    for pair in combinations_with_replacement(TYPES[:3], 2):
        kinds = (TYPES[0], *pair)
        target = sum(plane[kind] for kind in kinds)
        local = [[cap(kind, i) for i in range(bins)] for kind in kinds]
        boxes = [(local[0][i] + local[1][j] + local[2][k], (i, j, k))
                 for i in range(bins) for j in range(bins-i+1)
                 if j < bins
                 for k in range(max(0, bins-i-j-3), min(bins-1, bins-i-j)+1)]
        boxes.sort(reverse=True)
        priced = max(price_box(kinds, boxes[0][1], boxes[0][0]), Q(0))
        for unpriced, indices in boxes[1:]:
            if unpriced <= priced:
                break
            priced = max(priced, price_box(kinds, indices, unpriced))
        best_angle = min(best_angle, target - boxes[0][0])
        best_power = min(best_power, target - priced)
        yield kinds, target - boxes[0][0], target - priced
    yield None, max(0, best_angle), max(0, best_power)


def corner_box(first, second):
    low, high = Q(1, 4), Q(3, 4)
    if first[0] + second[0] >= high or first[1] + second[1] <= low:
        return ()
    points = {(x, y) for x, y in product(first, second) if low <= x + y <= high}
    points.update((x, total - x) for x, total in product(first, (low, high))
                  if second[0] <= total - x <= second[1])
    points.update((total - y, y) for y, total in product(second, (low, high))
                  if first[0] <= total - y <= first[1])
    return tuple(sorted(points))


@lru_cache(maxsize=16384)
def corner_cap(price, first, second):
    """Keep both wall angles of the four-sided pivot in their respective bins."""
    points = corner_box(first, second)
    if not points:
        return None
    u, v = (sum(axis) / len(points) for axis in zip(*points))
    x, y, z = (wall_angle_tan(angle) for angle in (u, v, Q(3, 4) - u - v))
    denominator = tuple(1 + a + b + c for a, b, c in zip(x, y, z))
    du, dv = derivative_bounds(z, x, denominator), derivative_bounds(z, y, denominator)
    base = 1 / denominator[0] + price * (u + v)
    return base + max((price + g) * (a - u) + (price + h) * (b - v)
                      for (a, b), g, h in product(points, du, dv))


@lru_cache(maxsize=16384)
def wall_and_free_angle_cap(kind, price, wall_interval, free_interval):
    """Keep one wall angle and one interior angle in their prescribed bins."""
    sides, wall, corner = kind
    rest = sides - wall - corner - 1
    assert wall == 2 and rest > 0
    available = 1 - Q(corner, 4)
    totals = (available, available - HALF, available - rest * HALF,
              available - (rest + 1) * HALF)
    pairs = set(product(wall_interval, free_interval))
    pairs.update((x, total - x) for x, total in product(wall_interval, totals)
                 if free_interval[0] <= total - x <= free_interval[1])
    pairs.update((total - y, y) for y, total in product(free_interval, totals)
                 if wall_interval[0] <= total - y <= wall_interval[1])
    vertices = []
    for x, y in sorted(pairs):
        remaining = available - x - y
        low, high = max(0, remaining - rest * HALF), min(HALF, remaining)
        if low <= high:
            vertices.extend((x, y, z) for z in {low, high})
    if not vertices:
        return None

    sample = tuple(sum(axis) / len(vertices) for axis in zip(*vertices))
    if HALF in sample or (available - sum(sample)) / rest == HALF:
        # An angle fixed at pi/2 forces q to vanish throughout the polytope.
        return price * max(x + z for x, _, z in vertices)

    def approximate_gradient(point):
        angles = (*point, (float(available) - sum(point)) / rest)
        tangents = tuple(tan(pi * max(0, min(.5, angle))) for angle in angles)
        denominator = corner + sum(tangents[:3]) + rest * tangents[3]
        return tuple(pi * (tangents[3]**2 - value**2) / denominator**2
                     + (float(price) if axis != 1 else 0)
                     for axis, value in enumerate(tangents[:3]))

    for _ in range(12):
        here = tuple(map(float, sample))
        gradient = approximate_gradient(here)
        vertex = max(vertices, key=lambda point: sum(g * float(x) for g, x in zip(gradient, point)))
        direction = tuple(float(x) - y for x, y in zip(vertex, here))
        if sum(g * d for g, d in zip(gradient, direction)) < 1e-8:
            break
        lo, hi = 0, 256
        while hi - lo > 1:
            mid = (lo + hi) // 2
            point = tuple(x + d * mid / 256 for x, d in zip(here, direction))
            slope = approximate_gradient(point)
            if sum(g * d for g, d in zip(slope, direction)) > 0:
                lo = mid
            else:
                hi = mid
        share = Q(min(255, max(1, hi)), 256)
        sample = tuple(x + share * (y - x) for x, y in zip(sample, vertex))

    x, y, z = sample
    tangents = tuple(wall_angle_tan(angle) for angle in (*sample, (available - sum(sample)) / rest))
    denominator = tuple(corner + a + b + c + rest * d for a, b, c, d in zip(*tangents))
    residual = tangents[-1]
    dx, dy, dz = (derivative_bounds(residual, tangent, denominator) for tangent in tangents[:3])
    base = 1 / denominator[0] + price * (x + z)
    return base + max((price + gx) * (a - x) + gy * (b - y) + (price + gz) * (c - z)
                      for (a, b, c), gx, gy, gz in product(vertices, dx, dy, dz))


def compatible_flanks(intervals, low, high):
    """Enumerate closed flank bins whose sum can lie in [1/2-high, 1/2-low]."""
    n = len(intervals)
    # In units of 1/(2n), the sum of bins i,j spans [i+j, i+j+2].
    # Keep equality at either endpoint, including single-point overlap.
    first = ceil((HALF - high) * (2*n)) - 2
    last = ((HALF - low) * (2*n)) // 1
    for i, u in enumerate(intervals):
        for j in range(max(0, first-i), min(n, last-i+1)):
            yield u, intervals[j]


def wall_star_losses(disks, bins, interior=False, *, scales=None, charges=None, loss_limit=None,
                     coupled_angles=False, radius_floors=None, flank_pairs=None):
    if scales is None:
        h, price, b, c, d = map(Q, PRICES[disks])
        plane, other_loss = affine_charges(disks, price, b, c, d)
    else:
        h, price = scales
        plane, other_loss = charges
    intervals = tuple((Q(i, 2*bins), Q(i+1, 2*bins)) for i in range(bins))
    pivot = TYPES[0]
    if radius_floors is None:
        radius_floors = dict.fromkeys(TYPES[:3], NEIGHBOR_RADIUS_FLOORS[disks])
    if flank_pairs is None:
        flank_pairs = combinations_with_replacement(TYPES[:3], 2)

    @lru_cache(maxsize=None)
    def center(i, j, factor=Q(1)):
        bound = corner_cap(price / factor**2, intervals[i], intervals[j])
        return None if bound is None else Q(ceil(factor**2 * bound * SCALE), SCALE)

    @lru_cache(maxsize=None)
    def neighbor(kind, i, factor=Q(1)):
        bound = one_angle_cap(kind[0], kind[2], price / factor**2, *intervals[bins-1-i], Q(1))
        return Q(ceil(factor**2 * bound * SCALE), SCALE)

    @lru_cache(maxsize=None)
    def shifts(kind, i):
        if i < bins // 2:
            small, payer = intervals[i], pivot
        else:
            small, payer = intervals[bins-1-i], kind
        own, other = wall_projection_shifts(h, small, payer[2], radius_floors[payer])
        return (own, other) if i < bins // 2 else (other, own)

    def priced_bound(kinds, i, j, unpriced, cutoff):
        left, right = kinds
        a, x = shifts(left, i)
        b, y = shifts(right, j)
        best = unpriced
        shares = (Q(0), Q(1, 2), Q(1))
        for p, q in product(shares, repeat=2):
            if p or q:
                assert 1 + p*a + q*b > 0 and 1 + p*x > 0 and 1 + q*y > 0
                best = min(best, center(i, j, 1 + p*a + q*b)
                           + neighbor(left, i, 1 + p*x) + neighbor(right, j, 1 + q*y))
                if best <= cutoff:
                    break
        return best

    @lru_cache(maxsize=16384)
    def tagged(kind, angle, factor=Q(1)):
        value = factor**2 * free_angle_cap(kind, price / factor**2, angle)
        return Q(ceil(value * SCALE), SCALE)

    @lru_cache(maxsize=16384)
    def coupled(kind, i, angle, factor=Q(1)):
        upper = min(neighbor(kind, i, factor), tagged(kind, angle, factor))
        if not coupled_angles or kind == pivot:
            return upper
        value = wall_and_free_angle_cap(kind, price / factor**2, intervals[bins-1-i], angle)
        if value is None:
            return Q(0)
        return min(upper, Q(ceil(factor**2 * value * SCALE), SCALE))

    def cluster_bound(kinds, i, j, upper, cutoff):
        left, right = kinds
        first, second = intervals[i], intervals[j]
        low = max(0, Q(3, 4) - first[1] - second[1])
        high = min(HALF, Q(3, 4) - first[0] - second[0])
        a, x = shifts(left, i)
        b, y = shifts(right, j)
        left_wall, right_wall = neighbor(left, i), neighbor(right, j)
        candidates = []
        for u, v in compatible_flanks(intervals, low, high):
            start = max(low, HALF - u[1] - v[1])
            end = min(high, HALF - u[0] - v[0])
            if start > end:
                continue
            corner = (start, end) if start < end else (low, high)
            cap = (min(center(i, j), tagged(pivot, corner))
                   + min(left_wall, tagged(left, u))
                   + min(right_wall, tagged(right, v)))
            if cap > cutoff:
                candidates.append((cap, corner, u, v))
        candidates.sort(reverse=True)
        best = cutoff
        for cap, corner, u, v in candidates:
            if cap <= best:
                break
            cap = min(cap, upper, min(center(i, j), tagged(pivot, corner))
                      + coupled(left, i, u) + coupled(right, j, v))
            if cap <= best:
                continue
            free = (corner, u, v)
            if all(angle[1] < HALF for angle in free):
                lower = [wall_angle_tan(angle[0])[0] for angle in free]
                higher = [wall_angle_tan(angle[1])[1] for angle in free]
                weights = [radius_floors[kind] * tangent**2 / (1 + tangent**2)
                           for kind, tangent in zip((pivot, left, right), lower)]
                for receiver in range(3):
                    correction = [h * weight * tangent / 2 for weight, tangent in zip(weights, higher)]
                    correction[receiver] = -h * (sum(weights) - weights[receiver]) * lower[receiver] / 2
                    for share in (Q(0), Q(1, 2), Q(1)):
                        f0, f1, f2 = (1 + delta + share * wall for delta, wall in
                                      zip(correction, (a+b, x, y)))
                        assert min(f0, f1, f2) > 0
                        bound = (min(center(i, j, f0), tagged(pivot, corner, f0))
                                 + coupled(left, i, u, f1) + coupled(right, j, v, f2))
                        cap = min(cap, bound)
                        if cap <= best:
                            break
                    if cap <= best:
                        break
            best = max(best, cap)
        return best

    best_angle, best_power = other_loss, other_loss
    for pair in flank_pairs:
        left, right = pair
        target = plane[pivot] + plane[left] + plane[right]
        boxes = [(value + neighbor(left, i) + neighbor(right, j), i, j)
                 for i, j in product(range(bins), repeat=2)
                 if (value := center(i, j)) is not None]
        boxes.sort(reverse=True)
        # A larger upper bound is sufficient once this much slack is certified.
        priced = Q(0) if loss_limit is None else target - loss_limit
        for unpriced, i, j in boxes:
            if unpriced <= priced:
                break
            bound = priced_bound(pair, i, j, unpriced, priced)
            if interior and bound > priced:
                bound = cluster_bound(pair, i, j, bound, priced)
            priced = max(priced, bound)
        best_angle = min(best_angle, target - boxes[0][0])
        best_power = min(best_power, target - priced)
        yield (pivot, *pair), target - boxes[0][0], target - priced
    yield None, max(0, best_angle), max(0, best_power)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--disks', type=int, choices=tuple(PRICES), default=26)
    parser.add_argument('--bins', type=int, default=64)
    parser.add_argument('--wall-star', action='store_true')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--coupled-angles', action='store_true',
                        help='keep both distinguished angles at each five-sided neighbor')
    args = parser.parse_args()
    if args.bins < 2:
        parser.error('--bins must be at least 2')
    if (args.wall_star or args.joint) and args.bins % 2:
        parser.error('the wall and joint replays require an even number of bins')
    if args.coupled_angles and not args.joint:
        parser.error('--coupled-angles requires --joint')
    results = (wall_star_losses(args.disks, args.bins, args.joint, coupled_angles=args.coupled_angles)
               if args.wall_star or args.joint
               else triple_losses(args.disks, args.bins))
    for kinds, angle, power in results:
        print(kinds or 'global forced cluster', int(angle * SCALE // 1), int(power * SCALE // 1),
              'in units of 10^-12', flush=True)


if __name__ == '__main__':
    main()
