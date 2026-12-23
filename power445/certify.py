#!/usr/bin/env python3
"""Verify global upper bounds for 26 and 32 disks using arXiv:2610.13962v1."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate, combinations, combinations_with_replacement, permutations, product
from math import ceil, factorial, isqrt, lcm, pi, tan


SCALE = 10**12
NEIGHBOR_RADIUS_FLOORS = {26: Q('0.013652323693'), 32: Q('0.011340346672')}
FLOOR_CLASS_START = {26: Q('2.635983084918'), 32: Q('2.939572771207')}
PI_LOWER = Q("3.1415926535897932384626433832")
PI_UPPER = Q("3.1415926535897932384626433833")
WALL_ORDERS = tuple(tuple((start + direction * i) % 4 for i in range(4))
                    for start in range(4) for direction in (-1, 1))
BOX_PARTITION_COUNTS = {
    (2, 2, 2, 2): 38,
    (2, 2, 2, 3): 79,
    (2, 2, 2, 4): 152,
    (2, 2, 3, 3): 167,
    (2, 3, 2, 3): 170,
    (3, 3, 3, 3): 788,
}


def sin_partial(x, terms):
    return sum((-1)**i * x**(2*i + 1) / factorial(2*i + 1) for i in range(terms))


def cos_partial(x, terms):
    return sum((-1)**i * x**(2*i) / factorial(2*i) for i in range(terms))


def tan_lower(pi_multiple):
    x = pi_multiple * PI_LOWER
    assert 0 <= x < Q(11, 10)
    return sin_partial(x, 8) / cos_partial(x, 9)


def tan_upper(pi_multiple):
    x = pi_multiple * PI_UPPER
    assert 0 <= x < Q(11, 10)
    return sin_partial(x, 9) / cos_partial(x, 8)


def regular_angle_mark_loss(sides, displacement):
    """Minimum reciprocal-tangent loss per downward-marked angle."""
    reference = Q(1, sides)
    assert 0 < displacement < reference
    tangent_lo, tangent_hi = wall_angle_tan(reference)
    endpoint_lo, _ = wall_angle_tan(reference - displacement)
    # The tangent remainder increases as the angle moves below the endpoint.
    remainder = endpoint_lo - tangent_hi + displacement * PI_LOWER * (1 + tangent_lo**2)
    assert remainder > 0
    denominator = sides * tangent_hi
    return remainder / (denominator * (denominator + sides * remainder))


def six_side_cap():
    # In (24), at m=6, the corner constraint is active. Apply tan(t) >=
    # t + t**3/3 to both tangent terms and write s = x*pi.
    pi_lower, pi_upper = Q(333, 106), Q(22, 7)
    largest = Q(0)
    for index in range(1500):
        lo, hi = Q(index, 1000), Q(index + 1, 1000)
        denominator = (1 + 3 * pi_lower / 4 + (lo * pi_lower)**3 / 96
                       + ((Q(3, 2) - hi) * pi_lower)**3 / 216)
        linear_pi = pi_upper if hi >= 1 else pi_lower
        largest = max(largest, 1 / denominator + (hi - 1) * linear_pi / 50)
    return largest


def four_transition_sq():
    cap6 = Q("0.271")
    assert six_side_cap() < cap6
    # In the last category each cell has at least seven sides, which
    # consumes seven from the 150-side budget even if it has more.
    caps = {3: Q("0.230"), 4: Q("0.2524"), 5: Q("0.26214661"),
            6: cap6, 7: Q("0.273")}
    interior = 22
    transitions = 4
    side_budget = 150
    # In the generic dual, the four boundary cells contain the boundary cycle.
    # Comparing the mixed vertex count from each side gives D_B >= 4*T+7.
    boundary_side_floor = 4 * transitions + 7

    g_lower = {m: 1 / (m * wall_angle_tan(Q(1, m))[1]) for m in (5, 6)}
    g = {m: 1 / (m * wall_angle_tan(Q(1, m))[0]) for m in range(4, 8)}
    unbalanced_loss = min(2 * g_lower[5] - g[4] - g[6],
                          2 * g_lower[6] - g[5] - g[7])
    assert unbalanced_loss > Q("0.0054")
    mark_loss = min(regular_angle_mark_loss(m, Q(1, 90)) for m in (5, 6))

    results = []
    for sides in combinations_with_replacement(caps, 4):
        boundary_degree = sum(sides)
        if sides[-1] < 7 and boundary_degree < boundary_side_floor:
            continue
        inside_degree = side_budget - max(boundary_degree, boundary_side_floor)
        average, excess = divmod(inside_degree, interior)
        other = (interior - excess) * g[average] + excess * g[average + 1]
        if sides[-1] < 7:
            assert average == 5
            pentagons = interior - excess
            mixed_upper = boundary_degree - 3 * transitions - 4
            # At most two pentagonal angles occur at a mixed vertex.
            # A pure vertex containing a pentagon gives one downward mark.
            marks = ceil(Q(5 * pentagons - 2 * mixed_upper, 3))
            assert marks > 0
            other -= min(unbalanced_loss, marks * mark_loss)
        results.append((sum(caps[side] for side in sides) + other, sides))
    return max(results)


@lru_cache(maxsize=None)
def reciprocal_cost_upper(sides, marks):
    """Outward-rounded bound on the reciprocal of the cost in (6)."""
    if sides == 4:
        return SCALE // 4
    if sides == 3:
        marks = 0
    remaining = sides - marks
    pi_multiple = Q(4 - marks, 4 * remaining)
    bound = SCALE / (marks + remaining * tan_lower(pi_multiple))
    return -(-bound.numerator // bound.denominator)


def five_transition_sq():
    # Section 3.6 distributes nine marks among at most five cells.
    # Lemma 3.9 caps each cell at three marks. Ignore all finer topology.
    partitions = [
        marks for count in range(3, 6)
        for marks in combinations_with_replacement(range(1, 4), count)
        if sum(marks) == 9
    ]
    assert len(partitions) == 6
    best = None
    for partition in partitions:
        unmarked = 26 - len(partition)
        scores = {0: (0, ())}
        for marks in partition:
            next_scores = {}
            for used, (score, witness) in scores.items():
                for sides in range(3, 30):
                    count = used + sides
                    if count + 3 * unmarked > 149:
                        break
                    candidate = (score + reciprocal_cost_upper(sides, marks),
                                 (*witness, (sides, marks)))
                    if count not in next_scores or candidate > next_scores[count]:
                        next_scores[count] = candidate
            scores = next_scores

        # Lemma 3.6 balances the unmarked cells. All 149 sides
        # may be used, since their unmarked costs increase with side count.
        for used, (score, witness) in scores.items():
            sides, excess = divmod(149 - used, unmarked)
            score += (unmarked - excess) * reciprocal_cost_upper(sides, 0)
            if excess:
                score += excess * reciprocal_cost_upper(sides + 1, 0)
            candidate = (score, witness, unmarked, sides, excess)
            if best is None or candidate > best:
                best = candidate

    score, *witness = best
    assert score == 7_379_455_266_023
    return Q(score, SCALE), witness


def sqrt_floor(value):
    return Q(isqrt(value.numerator * SCALE**2 // value.denominator), SCALE)


def marked_plane_bounds():
    # Equations (9) and (11), with outward intervals for g5 and g6.
    g5_lo, g6_lo = (1 / (m * tan_upper(Q(1, m))) for m in (5, 6))
    g5_hi, g6_hi = (1 / (m * tan_lower(Q(1, m))) for m in (5, 6))
    a_hi = 6 * g5_hi - 5 * g6_lo
    b_hi = g6_hi - g5_lo
    c_hi = (Q(1, 4) - 2 * g5_lo + g6_hi) / 4
    a, b, c = (Q(ceil(value * SCALE), SCALE) for value in (a_hi, b_hi, c_hi))
    assert b > 0 and c < 0
    return a, b, c


def fixed_area_loss(h, area, weight_root_upper):
    difference = h * sqrt_floor(area) - weight_root_upper
    return max(0, difference)**2


def hull_chord_coefficients():
    # Rational points (half-width, height) on the upper quarter of the disk.
    points = []
    for step in range(25):
        t = Q(step, 24)
        points.append(((1 - t**2) / (1 + t**2), 2 * t / (1 + t**2)))
    coefficients = []
    for index in (3, 6, 8, 9, 12):
        width, height = points[index]
        cap = sum((x0 + x1) * (y1 - y0)
                  for (x0, y0), (x1, y1) in zip(points[index:], points[index + 1:]))
        quadratic = width * (1 + height) + cap
        coefficients.append(((1 + height) / 2, Q(quadratic * SCALE // 1, SCALE)))
    return tuple(coefficients)


HULL_CHORDS = hull_chord_coefficients()


@lru_cache(maxsize=None)
def hull_contribution(h, length, weight, chords=HULL_CHORDS):
    contribution = weight
    for slope, quadratic in chords:
        linear = slope * length
        hull_maximizer = (2 / h - linear) / (2 * quadratic)
        if hull_maximizer <= 0:
            return Q(0)
        if weight * quadratic >= 1:
            hull_peak = (2 - h * linear)**2 / (4 * quadratic)
            contribution = min(contribution, hull_peak)
            continue
        junction = linear / (1 / weight - quadratic)
        if junction > weight / h:
            radius = min(junction, hull_maximizer)
            bound = 2 * h * radius - h**2 * (linear * radius + quadratic * radius**2)
            contribution = min(contribution, bound)
    return contribution


@lru_cache(maxsize=None)
def hull_weight_line(h, length, reference):
    # Blend the angular and hull area inequalities before maximizing in r.
    best = (reference, Q(0), Q(1))
    for slope, quadratic in HULL_CHORDS:
        linear = slope * length
        junction = linear / (1 / reference - quadratic)
        blend = min(1, max(0, (2 * junction / reference - 2 / h) / linear))
        numerator = (2 - h * blend * linear)**2 / 4
        denominator = 1 - blend + blend * quadratic * reference
        value = numerator * reference / denominator
        gradient = numerator * (1 - blend) / denominator**2
        candidate = (value, value - gradient * reference, gradient)
        best = min(best, candidate)
    _, intercept, gradient = best
    scale = SCALE
    return Q(ceil(intercept * scale), scale), Q(ceil(gradient * scale), scale)


@lru_cache(maxsize=None)
def wall_hull_loss(coefficients, h, length, area, pair_linear):
    a, b, c = coefficients
    pair_loss_factor = min(1, max(0, h * pair_linear - 1))**2
    losses = []
    for sides in range(3, 30):
        maximum_marks = 4 if sides == 4 else 3
        for marks in range(maximum_marks + 1):
            weight = Q(reciprocal_cost_upper(sides, marks), SCALE)
            contribution = hull_contribution(h, length, weight)
            contribution = min(contribution, weight * (1 - pair_loss_factor))
            # Four right-angle wall marks force an opposite-wall strip.
            area_floor = max(area, length) if marks == 4 else area
            if area_floor:
                weight_root = sqrt_floor(weight) + Q(1, SCALE)
                contribution = min(contribution, weight - fixed_area_loss(h, area_floor, weight_root))
            losses.append(a + b * sides + c * marks - contribution)
    return Q(max(0, min(losses)) * SCALE // 1, SCALE)


def wall_partitions(walls):
    partitions = []
    for tail in product(range(len(walls)), repeat=len(walls) - 1):
        labels = (0, *tail)
        if any(label > 1 + max(labels[:i]) for i, label in enumerate(labels) if i):
            continue
        if len(set(zip(walls, labels))) != len(walls):
            continue
        partitions.append(tuple(tuple(i for i, label in enumerate(labels) if label == owner)
                                for owner in range(max(labels) + 1)))
    return partitions


def boundary_crossing(partition, order):
    position = {segment: i for i, segment in enumerate(order)}
    chords = [tuple(combinations(sorted(position[i] for i in group), 2))
              for group in partition]
    return any(a < c < b < d or c < a < d < b
               for left, right in combinations(chords, 2)
               for a, b in left for c, d in right)


def wall_group_geometry(lengths, group, walls):
    length = max(lengths[wall] for wall in group)
    pair_linear = Q(0)
    area = Q(0)
    for left, right in combinations(group, 2):
        if abs(walls[right] - walls[left]) == 2:
            area = max(area, (lengths[left] + lengths[right]) / 2)
        else:
            short, long = sorted((lengths[left], lengths[right]))
            area = max(area, short * long / 2)
            pair_linear = max(pair_linear, Q(17, 20) * (short + min(long, 3 * short)))
    return length, area, pair_linear


def wall_profile_loss(counts, lengths, walls, partitions, angle_loss, corner_segments=()):
    least = None
    for partition in partitions:
        loss = 0
        for group in partition:
            geometry = wall_group_geometry(lengths, group, walls)
            required_corner = any(counts[walls[segment]] == 1 or segment in corner_segments
                                  for segment in group)
            loss += angle_loss(*geometry, len(group), required_corner)
            if least is not None and loss >= least:
                break
        least = loss if least is None else min(least, loss)
    assert least is not None
    return least


def two_segment_loss(counts, lengths, walls, partitions, extra_walls, extra_partitions, angle_loss):
    assert counts[0] == 2
    cuts = (lengths[0], Q("0.36"), Q("0.40"), Q("0.44"))
    losses = [wall_profile_loss(counts, (cuts[-1], *lengths[1:]), walls,
                                partitions, angle_loss)]
    for lower, upper in zip(cuts, cuts[1:]):
        augmented = (lower, *lengths[1:], (1 - upper) / counts[0])
        losses.append(wall_profile_loss(counts, augmented, extra_walls,
                                        extra_partitions, angle_loss))
    return min(losses)


def three_segment_loss(counts, lengths, walls, partitions, extended, extended_partitions,
                       angle_loss, target):
    assert counts[0] == 2 and extended[4:] == (0, 0)
    # Indices zero, four and five are now in physical order on wall zero.
    corner_segments = (0, 5)
    cuts = (Q(1, 3), Q("0.35"), Q("0.37"), Q("0.40"), Q("0.44"))
    first_only = (cuts[-1], *lengths[1:])
    least = wall_profile_loss(counts, first_only, walls, partitions, angle_loss)
    if least <= target:
        return target
    for lower, upper in zip(cuts, cuts[1:]):
        middle_min = (1 - upper) / 2
        middle_max = upper
        for step in range(3):
            low_middle = middle_min + step * (middle_max - middle_min) / 3
            high_middle = middle_min + (step + 1) * (middle_max - middle_min) / 3
            short = 1 - upper - high_middle
            assert short > 0
            for first, middle, last in permutations((lower, low_middle, short)):
                augmented = (first, *lengths[1:], middle, last)
                loss = wall_profile_loss(counts, augmented, extended, extended_partitions,
                                         angle_loss, corner_segments)
                least = min(least, loss)
                if least <= target:
                    return target  # The existing proof already guarantees this loss.
    return max(least, target)


def corner_wall_partitions(counts):
    walls = tuple(wall for wall, count in enumerate(counts) for _ in range(count + 1))
    starts = tuple(accumulate((0, *(count + 1 for count in counts[:-1]))))
    corners = tuple((start, (start - 1) % len(walls)) for start in starts)
    corner_slots = {segment for group in corners for segment in group}
    middle = tuple(i for i in range(len(walls)) if i not in corner_slots)

    def assign(groups, remaining):
        order = range(len(walls))
        if boundary_crossing(groups, order):
            return
        if not remaining:
            yield groups
            return
        segment, *tail = remaining
        yield from assign((*groups, (segment,)), tail)
        for i, group in enumerate(groups):
            if all(walls[other] != walls[segment] for other in group):
                yield from assign((*groups[:i], (*group, segment), *groups[i+1:]), tail)

    return walls, tuple(assign(corners, middle))


def unit_wall_intervals(lower, upper):
    total_lower, total_upper = sum(lower), sum(upper)
    if not total_lower <= 1 <= total_upper:
        return None
    return (tuple(max(lo, 1 - total_upper + hi) for lo, hi in zip(lower, upper)),
            tuple(min(hi, 1 - total_lower + lo) for lo, hi in zip(lower, upper)))


def boxed_corner_loss(counts, angle_loss, target):
    walls, partitions = corner_wall_partitions(counts)
    assert len(partitions) == BOX_PARTITION_COUNTS[counts]
    cuts = {
        2: (Q(1, 3), Q("0.35"), Q("0.37"), Q("0.40"), Q("0.44"), Q(1)),
        3: (Q(1, 4), Q("0.27"), Q("0.295"), Q("0.33"), Q("0.40"), Q(1)),
        4: (Q(1, 5), Q("0.22"), Q("0.25"), Q("0.30"), Q("0.38"), Q(1)),
    }
    if counts == (3, 3, 3, 3):
        cuts[3] = (Q(1, 4), Q("0.255"), Q("0.260"), *cuts[3][1:])
    intervals = [tuple(zip(cuts[count], cuts[count][1:])) for count in counts]
    symmetries = [order for order in WALL_ORDERS if tuple(counts[i] for i in order) == counts]
    target_units = target * SCALE
    assert target_units.denominator == 1
    target_units = target_units.numerator
    least = None

    @lru_cache(maxsize=None)
    def group_loss(geometry, required_corner):
        group_walls, lengths = zip(*geometry)
        measures = wall_group_geometry(lengths, tuple(range(len(geometry))), group_walls)
        opposite = any(abs(left - right) == 2 for left, right in combinations(group_walls, 2))
        loss = angle_loss(*measures, len(geometry), required_corner,
                          complete=True, opposite=opposite)
        assert SCALE % loss.denominator == 0
        return loss.numerator * (SCALE // loss.denominator)

    groups = tuple(dict.fromkeys((tuple(sorted(group)), i < 4)
                                 for partition in partitions for i, group in enumerate(partition)))
    group_ids = {group: i for i, group in enumerate(groups)}
    partition_ids = [tuple(group_ids[tuple(sorted(group)), i < 4]
                           for i, group in enumerate(partition)) for partition in partitions]

    def evaluate_group(group_id, lengths):
        segments, required_corner = groups[group_id]
        geometry = tuple((walls[segment], lengths[segment]) for segment in segments)
        return group_loss(geometry, required_corner)

    def refine(partition, wall_intervals, bound, limit, depth):
        if bound >= limit or depth == 0:
            return bound
        wall, segment = max(((wall, i) for wall, (lower, _) in enumerate(wall_intervals)
                             for i in range(len(lower))),
                            key=lambda pair: (wall_intervals[pair[0]][1][pair[1]]
                                              - wall_intervals[pair[0]][0][pair[1]]))
        lower, upper = wall_intervals[wall]
        if lower[segment] == upper[segment]:
            return bound
        midpoint = (lower[segment] + upper[segment]) / 2
        children = (unit_wall_intervals(lower, (*upper[:segment], midpoint, *upper[segment+1:])),
                    unit_wall_intervals((*lower[:segment], midpoint, *lower[segment+1:]), upper))
        child_bounds = []
        for child in children:
            if child is None:
                continue
            child_intervals = (*wall_intervals[:wall], child, *wall_intervals[wall+1:])
            lengths = sum((lo for lo, _ in child_intervals), ())
            child_bound = max(bound, sum(evaluate_group(i, lengths) for i in partition))
            child_bounds.append(refine(partition, child_intervals, child_bound, limit, depth - 1))
        return min(child_bounds)

    def choices(count, box):
        lower, upper = box
        short = max(Q(0), 1 - count * upper)
        return [tuple(lower if i == position else short for i in range(count + 1))
                for position in range(count + 1)]

    for boxes in product(*intervals):
        if boxes != min(tuple(boxes[i] for i in order) for order in symmetries):
            continue
        for outlines in product(*(choices(count, box) for count, box in zip(counts, boxes))):
            lengths = sum(outlines, ())
            losses = [None] * len(groups)
            for partition in partition_ids:
                loss = 0
                for group_id in partition:
                    if losses[group_id] is None:
                        losses[group_id] = evaluate_group(group_id, lengths)
                    loss += losses[group_id]
                    if least is not None and loss >= least:
                        break
                if counts in ((2, 2, 3, 3), (2, 3, 2, 3)) and len(partition) == 10:
                    limit = min(47 * SCALE // 1000, least) if least is not None else 47 * SCALE // 1000
                    if loss < limit:
                        wall_intervals = tuple(unit_wall_intervals(lo, (hi,) * len(lo))
                                               for lo, (_, hi) in zip(outlines, boxes))
                        assert all(interval is not None for interval in wall_intervals)
                        loss = refine(partition, wall_intervals, loss, limit, 12)
                if loss <= target_units:
                    return target
                least = loss if least is None else min(least, loss)
    assert least is not None
    return Q(least, SCALE)


def wall_cases_sq(coefficients, plane, angle_plane, angle_loss):
    assert Q(7, 10)**2 < Q(1, 2)
    walls = (0, 1, 2, 3)
    extra_walls = (*walls, 0)
    partitions = wall_partitions(walls)
    extra_partitions = wall_partitions(extra_walls)
    assert len(partitions) == 15 and len(extra_partitions) == 37
    all_three_walls = (*extra_walls, 0)
    all_three_partitions = [partition for partition in wall_partitions(all_three_walls)
                            if not boundary_crossing(partition, (0, 4, 5, 1, 2, 3))]
    assert len(all_three_partitions) == 48
    multipliers = tuple(Q(value) for value in ("2.70", "2.73", "2.77"))
    scores = {}
    for counts in product(range(1, 10), repeat=4):
        transitions = sum(counts)
        if transitions > 12:
            continue
        if counts != min(tuple(counts[i] for i in order) for order in WALL_ORDERS):
            continue  # Rotate and reflect the square.
        lengths = tuple(Q(1, count + 1) for count in counts)
        profile_upper = 0
        for partition in partitions:
            groups = tuple(wall_group_geometry(lengths, group, walls) for group in partition)
            upper = plane(transitions)
            for h in multipliers:
                loss = sum(wall_hull_loss(coefficients, h, *geometry) for geometry in groups)
                radius_sum = (h**2 + plane(transitions) - loss) / (2 * h)
                assert radius_sum > 0
                upper = min(upper, radius_sum**2)
            if transitions >= 8:
                loss = 0
                for group, geometry in zip(partition, groups):
                    required_corner = any(counts[walls[segment]] == 1 for segment in group)
                    loss += angle_loss(*geometry, len(group), required_corner)
                upper = min(upper, angle_plane(transitions, loss))
            profile_upper = max(profile_upper, upper)
        if transitions >= 8 and profile_upper > Q("2.685")**2:
            loss = Q(0)
            if counts[0] == 2:
                loss = two_segment_loss(counts, lengths, walls, partitions, extra_walls,
                                        extra_partitions, angle_loss)
                if angle_plane(transitions, loss) > Q("2.686")**2:
                    loss = three_segment_loss(counts, lengths, walls, partitions,
                                              all_three_walls, all_three_partitions,
                                              angle_loss, loss)
            if counts in BOX_PARTITION_COUNTS:
                loss = boxed_corner_loss(counts, angle_loss, loss)
            if loss:
                profile_upper = min(profile_upper, angle_plane(transitions, loss))
        scores[transitions] = max(scores.get(transitions, 0), profile_upper)
    assert set(scores) == set(range(4, 13))
    return scores


@lru_cache(maxsize=None)
def wall_angle_tan(angle):
    lo, hi = angle * PI_LOWER, angle * PI_UPPER
    assert 0 <= lo <= hi < Q(8, 5)
    cosine_lo = cos_partial(hi, 8)
    assert cosine_lo > 0
    lower = sin_partial(lo, 8) / cos_partial(lo, 9)
    upper = sin_partial(hi, 9) / cosine_lo
    return Q(lower * SCALE // 1, SCALE), Q(ceil(upper * SCALE), SCALE)


@lru_cache(maxsize=None)
def wall_polygon_tangents(sides):
    """Bounds from the convex wall-area function in Denoual's Lemma 10."""
    tangents = []
    for step in range(2, 22):
        alpha = Q(step, 48)
        if alpha <= Q(1, sides):
            continue
        beta = (1 - 2 * alpha) / (sides - 2)
        alpha_lo, alpha_hi = wall_angle_tan(alpha)
        beta_lo, beta_hi = wall_angle_tan(beta)
        slope = 1 - (1 + beta_hi**2) / (1 + alpha_lo**2)
        intercept = 2 * alpha_lo * (1 + beta_lo**2) / (1 + alpha_hi**2) + (sides - 2) * beta_lo
        tangents.append((Q(slope * SCALE // 1, SCALE), Q(intercept * SCALE // 1, SCALE)))
    assert tangents and all(slope >= 0 and intercept > 0 for slope, intercept in tangents)
    return tuple(tangents)


@lru_cache(maxsize=None)
def adjacent_wall_weight(sides):
    """Split exterior half-angles into the two arcs between adjacent walls."""
    return max(1 / (inner * wall_angle_tan(Q(1, 4 * inner))[0]
                    + (sides - inner) * wall_angle_tan(Q(3, 4 * (sides - inner)))[0])
               for inner in range(2, sides - 1))


def wall_edge_losses(costs, max_edges):
    """Minimum charge for each number of corners and wall edges."""
    losses = [Q(0)]
    for edges in range(1, max_edges + 1):
        losses.append(min(losses[edges - count] + costs[count, 0]
                          for count in range(1, min(4, edges) + 1)))
    by_corners = [losses]
    for corners in range(1, 5):
        layer = []
        for edges in range(max_edges + 1):
            options = []
            for (count, owned), cost in costs.items():
                if 0 < owned <= corners and count <= edges:
                    prior = by_corners[corners - owned][edges - count]
                    if prior is not None:
                        options.append(prior + cost)
            layer.append(min(options, default=None))
        by_corners.append(layer)
    return by_corners


@lru_cache(maxsize=None)
def marked_tangents(count, total, marks):
    """Lower tangent sum with at least marks angles at or above 3*pi/8."""
    threshold = Q(3, 8)
    if marks * threshold > total or marks > count:
        return None
    if total >= count * threshold or not marks:
        return count * wall_angle_tan(total / count)[0]
    return (marks * wall_angle_tan(threshold)[0] +
            (count - marks) * wall_angle_tan((total - marks * threshold) / (count - marks))[0])


@lru_cache(maxsize=None)
def marked_weight(sides, corner, adjacent, marks):
    if adjacent:
        candidates = []
        for inner in range(2, sides - 1):
            outer = marked_tangents(sides - inner, Q(3, 4), marks)
            if outer is not None:
                candidates.append(marked_tangents(inner, Q(1, 4), 0) + outer)
        return 1 / min(candidates) if candidates else None
    terms = marked_tangents(sides - corner, 1 - Q(corner, 4), marks)
    return None if terms is None else 1 / (corner + terms)


@lru_cache(maxsize=None)
def perimeter_cell_loss(disk_count, h, constant, side_price, angle_price, prices, corner, *,
                        inner_radius=Q(0), radius_limit=None, marks=0):
    edges = len(prices)
    min_sides = max(3, 2 * edges - corner)
    price_orders = (prices, prices[::-1]) if edges == 2 and prices[0] != prices[1] else (prices,)
    total_price = sum(prices)
    available = 1 - Q(corner, 4)
    wall_transitions = 2 * (edges - corner)
    separate_walls = edges == 2 and corner == 0
    loss = None
    for sides in range(min_sides, disk_count + 4):
        plane = constant + side_price * sides
        weight = 1 / (corner + (sides - corner) *
                      wall_angle_tan(available / (sides - corner))[0])
        if separate_walls:
            weight = min(weight, adjacent_wall_weight(sides))
        if marks:
            constrained = marked_weight(sides, corner, separate_walls, marks)
            if constrained is None:
                continue
            weight = min(weight, constrained)
        if loss is not None and plane - weight - total_price - angle_price * available >= loss:
            continue
        hulls = HULL_CHORDS + wall_polygon_tangents(sides)

        def cap(multiplier, length, angular_price):
            limit = hull_contribution(multiplier, length, weight, hulls)
            if radius_limit is not None:
                scaled_radius = min(multiplier * radius_limit, weight)
                limit = min(limit, scaled_radius * (2 - scaled_radius / weight))
            if angular_price:
                bound = wall_angle_cap(sides, wall_transitions, corner, angular_price, limit)
                if separate_walls and sides > 4:
                    for target in (angle_price, 2 * angle_price, 4 * angle_price):
                        share = angular_price / target
                        angle_cap = adjacent_wall_angle_cap(sides, target)
                        bound = min(bound, share * angle_cap + (1 - share) * limit)
                return bound
            return limit

        intervals = [(Q(0), Q(1))]
        while intervals:
            lo, hi = intervals.pop()
            hull_limit = cap(h, lo, angle_price)
            bound = hull_limit + total_price * hi
            if edges == 2 and lo >= Q(1, 10):
                # Apply the two wall prices in both possible length orders.
                # The triangle containing the corner disk adds 7/5 of its
                # radius to the short edge's area coefficient.
                short_radius = Q(12, 5) * inner_radius
                limits = []
                for long_price, short_price in price_orders:
                    local_bound = bound
                    fractions = dict.fromkeys((short_price / (h**2 * (inner_radius + lo / 2)),
                                               short_price / (h**2 * (short_radius + lo / 2)),
                                               Q(1, 10), Q(1, 5), Q(2, 5)))
                    for fraction in fractions:
                        assert 0 < fraction < 1
                        remainder = 1 - fraction
                        blended = cap(h * remainder, lo, angle_price * remainder) / remainder
                        long_net = long_price - fraction * h**2 * inner_radius
                        short_net = short_price - fraction * h**2 * short_radius
                        blended += long_net * (hi if long_net >= 0 else lo)
                        blended += max(0, short_net - fraction * h**2 * lo / 2) * hi
                        local_bound = min(local_bound, blended)
                    limits.append(local_bound)
                bound = max(limits)
            candidate = plane - bound
            if loss is not None and candidate >= loss:
                continue
            if hi - lo <= Q(1, 512):
                loss = candidate
                continue
            midpoint = (lo + hi) / 2
            intervals.extend(((lo, midpoint), (midpoint, hi)))
    assert loss is not None
    return Q(loss * SCALE // 1, SCALE)


def polygon_side_majorant(disk_count, side_price):
    if side_price is None:
        return marked_plane_bounds()[:2]
    assert side_price > 0
    constant = max(1 / (m * wall_angle_tan(Q(1, m))[0]) - side_price * m
                   for m in range(3, disk_count + 4))
    return constant, side_price


def perimeter_profiles_sq(disk_count, h, price, max_transitions=12, *,
                          angle_price=Q(0), side_price=None, corner_split=None,
                          regular_bounds=None, mark_price=Q(0)):
    """Charge the perimeter, paired angles and the exact boundary-edge count."""
    constant, side_price = polygon_side_majorant(disk_count, side_price)
    assert h >= 2 and 0 < 2 * price <= h**2 - 2 * h
    assert angle_price >= 0 and mark_price >= 0
    assert corner_split is None or 0 < corner_split < Q(1, 2)

    def wall_loss(edges, corner, **kwargs):
        return min(perimeter_cell_loss(disk_count, h, constant, side_price, angle_price,
                                       (price,) * edges, corner, marks=marks, **kwargs)
                   - mark_price * marks for marks in range(3 if mark_price else 1))

    costs = {(1, 0): wall_loss(1, 0), (2, 1): wall_loss(2, 1)}
    for edges in range(2, 5):
        for corner in range(edges):
            if edges == 2 and corner:
                continue
            # At least one pair of opposite edges pays for its own length.
            costs[edges, corner] = (constant + side_price * max(3, 2 * edges - corner)
                                    - price * (edges - 2) - angle_price * (1 - Q(corner, 4)))

    # Adjacent edges with no owned corner are counted separately from opposite edges.
    adjacent = wall_loss(2, 0)
    if corner_split is not None:
        large_adjacent = max(adjacent, wall_loss(2, 0, inner_radius=corner_split))
        small_corner_costs = {kind: cost for kind, cost in costs.items() if kind[1]}
        small_corner_costs[2, 1] = max(costs[2, 1], wall_loss(2, 1, radius_limit=corner_split))

    by_corners = wall_edge_losses(costs, max_transitions + 4)
    cases = {}
    for transitions in range(max_transitions + 1):
        profiles = {}
        for adjacent_count in range((transitions + 4) // 2 + 1):
            edges = transitions + 4 - 2 * adjacent_count
            ordinary = by_corners[4][edges]
            if ordinary is None:
                continue
            loss = ordinary + adjacent_count * adjacent
            if adjacent_count and corner_split is not None:
                large = ordinary + adjacent_count * large_adjacent
                small = min(cost + by_corners[4 - owned][edges - count]
                            for (count, owned), cost in small_corner_costs.items()
                            if count <= edges and by_corners[4 - owned][edges - count] is not None)
                loss = max(loss, min(large, small + adjacent_count * adjacent))
            # Each adjacent-wall noncorner cell marks one complementary angle.
            loss += mark_price * adjacent_count
            side_budget = 6 * disk_count - 2 - transitions
            upper = (h**2 + disk_count * constant + side_price * side_budget
                     - 4 * price - angle_price * transitions / 2 - loss) / (2 * h)
            assert upper > 0
            bound = upper**2
            if regular_bounds and (transitions, adjacent_count) in regular_bounds:
                # The separate wall calculation assumes no owner of opposite
                # wall edges. Charge one spanning cell explicitly in the complement.
                spanning_losses = [cost + by_corners[4 - owned][edges - count]
                                   for (count, owned), cost in costs.items()
                                   if (count, owned) not in ((1, 0), (2, 1)) and count <= edges
                                   and by_corners[4 - owned][edges - count] is not None]
                spanning_bound = Q(0)
                if spanning_losses:
                    spanning_loss = min(spanning_losses) + adjacent_count * (adjacent + mark_price)
                    spanning_upper = upper - (spanning_loss - loss) / (2 * h)
                    assert spanning_upper > 0
                    spanning_bound = spanning_upper**2
                bound = min(bound, max(regular_bounds[transitions, adjacent_count], spanning_bound))
            profiles[adjacent_count] = bound
        if profiles:
            cases[transitions] = profiles
    return cases


def perimeter_cases_sq(disk_count, h, price, max_transitions=12, **kwargs):
    profiles = perimeter_profiles_sq(disk_count, h, price, max_transitions, **kwargs)
    return {transitions: max(bound.values()) for transitions, bound in profiles.items()}


def separate_wall_bounds_sq(disk_count, transitions, h, side_price, angle_price, price_levels,
                            corner_split, max_adjacent, cycle_bounds=None, *, cycle_refiner=None):
    """Price each wall in the case of four corner owners and no opposite pair."""
    constant, side_price = polygon_side_majorant(disk_count, side_price)

    def loss(prices, corner, **kwargs):
        return perimeter_cell_loss(disk_count, h, constant, side_price, angle_price,
                                   tuple(sorted(prices)), corner, **kwargs)

    profiles = []
    for first in range(1, transitions - 2):
        for second in range(1, transitions - first - 1):
            for third in range(1, transitions - first - second):
                counts = (first, second, third, transitions - first - second - third)
                if counts == min(tuple(counts[i] for i in order) for order in WALL_ORDERS):
                    profiles.append(counts)
    assert profiles
    base = h**2 + disk_count * constant + side_price * (6 * disk_count - 2 - transitions)
    base -= angle_price * transitions / 2
    scale = lcm(SCALE, *(price.denominator for price in price_levels))

    def units(value):
        scaled = value * scale
        assert scaled.denominator == 1
        return scaled.numerator

    schedules = []
    for prices in product(price_levels, repeat=4):
        pairs = tuple((prices[i - 1], price) for i, price in enumerate(prices))
        central = tuple(units(loss((price,), 0)) for price in prices)
        corners = tuple(units(loss(pair, 1)) for pair in pairs)
        fixed = sum(map(units, prices)) + sum(corners)
        adjacent = large_adjacent = small_extra = ()
        if max_adjacent:
            adjacent = tuple(units(loss(pair, 0)) for pair in pairs)
            large_adjacent = tuple(max(ordinary, units(loss(pair, 0, inner_radius=corner_split)))
                                   for ordinary, pair in zip(adjacent, pairs))
            small_extra = tuple(max(0, units(loss(pair, 1, radius_limit=corner_split)) - ordinary)
                                for ordinary, pair in zip(corners, pairs))
        schedules.append((fixed, central, adjacent, large_adjacent, small_extra, prices))

    cases = {}
    cycle_bounds = cycle_bounds or {}
    assert cycle_bounds.keys() <= set(profiles)
    for adjacent_count in range(max_adjacent + 1):
        least = None
        refined = Q(0)
        for locations in combinations_with_replacement(range(4), adjacent_count):
            small_locations = tuple(sorted(set(locations)))
            incidence = tuple(locations.count(i) + locations.count((i + 1) % 4) for i in range(4))
            for counts in profiles:
                singles = tuple(count - 1 - shared for count, shared in zip(counts, incidence))
                if min(singles) < 0:
                    continue
                best_large = None
                best_small = [None] * len(small_locations)
                preferred_prices = None
                for fixed, central, adjacent, large_adjacent, small_extra, prices in schedules:
                    charge = fixed + sum(count * cost for count, cost in zip(singles, central))
                    large = charge + sum(large_adjacent[i] for i in locations)
                    if best_large is None or large > best_large:
                        best_large = large
                        preferred_prices = prices
                    if small_locations:
                        unpriced = charge + sum(adjacent[i] for i in locations)
                        for k, corner in enumerate(small_locations):
                            small = unpriced + small_extra[corner]
                            if best_small[k] is None or small > best_small[k]:
                                best_small[k] = small
                profile = min((best_large, *best_small))
                if adjacent_count == 0 and (counts in cycle_bounds or cycle_refiner is not None):
                    old_upper = (base - Q(profile, scale)) / (2 * h)
                    assert old_upper > 0
                    bound = old_upper**2
                    if counts in cycle_bounds:
                        bound = min(bound, cycle_bounds[counts])
                    if cycle_refiner is not None:
                        bound = min(bound, cycle_refiner(counts, preferred_prices, bound))
                    refined = max(refined, bound)
                else:
                    least = profile if least is None else min(least, profile)
        if least is not None:
            upper = (base - Q(least, scale)) / (2 * h)
            assert upper > 0
            cases[transitions, adjacent_count] = max(upper**2, refined)
        elif refined:
            cases[transitions, adjacent_count] = refined
    return cases


@lru_cache(maxsize=16384)
def wall_angle_cap(sides, boundary, corner, slope, limit=None, *, sample_steps=18):
    interior = sides - boundary - corner
    available = 1 - Q(corner, 4)
    if (sides, boundary, corner) == (4, 4, 0):
        # Either adjacent-wall angles limit q, or opposite walls force a >= r.
        cap = Q(177, 1000)
        assert 32 * cap**2 > 1
        return (cap if limit is None else min(cap, limit)) + slope
    if not boundary:
        return 1 / (corner + interior * wall_angle_tan(available / interior)[0])
    if not interior:
        cap = 1 / (corner + boundary * wall_angle_tan(available / boundary)[0])
        return (cap if limit is None else min(cap, limit)) + slope * available
    return wall_angle_group_cap(boundary, interior, available, (corner, corner),
                                slope, limit, sample_steps)


def wall_angle_group_cap(boundary, interior, available, fixed_tangents, slope, limit, sample_steps):
    left = max(0, available - Q(interior, 2))
    right = min(available, Q(boundary, 2))
    lo, hi = left, right
    approximate_limit = float(limit) if limit is not None else float("inf")
    fixed_weight = float(fixed_tangents[0])
    for _ in range(sample_steps):
        point = (lo + hi) / 2
        t_wall = tan(pi * float(point / boundary))
        t_interior = tan(pi * float((available - point) / interior))
        denominator = fixed_weight + boundary * t_wall + interior * t_interior
        derivative = float(slope)
        if 1 / denominator <= approximate_limit:
            derivative += pi * (t_interior**2 - t_wall**2) / denominator**2
        if derivative > 0:
            lo = point
        else:
            hi = point
    sample = (lo + hi) / 2
    wall_lo, wall_hi = wall_angle_tan(sample / boundary)
    inside_lo, inside_hi = wall_angle_tan((available - sample) / interior)
    denom_lo = fixed_tangents[0] + boundary * wall_lo + interior * inside_lo
    denom_hi = fixed_tangents[1] + boundary * wall_hi + interior * inside_hi
    derivatives = [slope + numerator * pi_bound / denominator**2
                   for numerator in (inside_lo**2 - wall_hi**2, inside_hi**2 - wall_lo**2)
                   for pi_bound in (PI_LOWER, PI_UPPER)
                   for denominator in (denom_lo, denom_hi)]
    gradient = max(derivatives)
    intercept = 1 / denom_lo + (slope - gradient) * sample
    intercept += (gradient - min(derivatives)) * (sample - left)
    if limit is None:
        return max(intercept + gradient * left, intercept + gradient * right)
    points = [left, right]
    if gradient != slope:
        crossing = (limit - intercept) / (gradient - slope)
        if left < crossing < right:
            points.append(crossing)
    return max(min(intercept + gradient * point, limit + slope * point) for point in points)


def pentagon_wall_angle_cap(slope, sample_steps):
    # Opposite walls give area >= r and total angle <= 1. This bound uses h >= 2.
    caps = [slope]
    # The one-edge connector of perpendicular wall sides has a turn of pi/2 or 3*pi/2.
    for fixed in (Q(1, 4), Q(3, 4)):
        tangent = tuple(2 * value for value in wall_angle_tan(fixed / 2))
        cap = wall_angle_group_cap(2, 1, 1 - fixed, tangent, slope, None, sample_steps)
        caps.append(cap + slope * fixed)
    return max(caps)


@lru_cache(maxsize=None)
def adjacent_wall_angle_cap(sides, slope):
    """Keep the transition-angle sum separate on each arc between two walls."""
    assert sides >= 5
    totals = (Q(1, 4), Q(3, 4))
    caps = []
    for inside in range(2, sides - 1):
        counts = (inside - 2, sides - inside - 2)
        if 0 in counts:
            i = counts.index(0)
            fixed = totals[i]
            tangent = tuple(2 * value for value in wall_angle_tan(fixed / 2))
            caps.append(slope * fixed + wall_angle_group_cap(
                2, counts[1-i], totals[1-i], tangent, slope, None, 18))
            continue

        ranges = tuple((max(0, total - Q(count, 2)), total)
                       for total, count in zip(totals, counts))
        sample = [(float(lo) + float(hi))/2 for lo, hi in ranges]
        for _ in range(12):
            for i, (total, count) in enumerate(zip(totals, counts)):
                other = 1-i
                constant = (2 * tan(pi * sample[other] / 2)
                            + counts[other] * tan(pi * (float(totals[other]) - sample[other])
                                                  / counts[other]))
                lo, hi = map(float, ranges[i])
                for _ in range(21):
                    point = (lo + hi) / 2
                    wall = tan(pi * point / 2)
                    interior = tan(pi * (float(total) - point) / count)
                    denom = constant + 2 * wall + count * interior
                    if float(slope) + pi * (interior**2 - wall**2) / denom**2 > 0:
                        lo = point
                    else:
                        hi = point
                sample[i] = (lo + hi) / 2
        grid = 2**26
        points = tuple(min(hi - Q(1, grid), max(lo + Q(1, grid), Q(round(x * grid), grid)))
                       for x, (lo, hi) in zip(sample, ranges))
        walls = tuple(wall_angle_tan(z/2) for z in points)
        interiors = tuple(wall_angle_tan((total - z)/count)
                          for total, count, z in zip(totals, counts, points))
        denominator = tuple(sum(2*w[end] + n*t[end] for w, n, t in zip(walls, counts, interiors))
                            for end in (0, 1))
        value = 1 / denominator[0] + slope * sum(points)
        for (lo, hi), z, wall, interior in zip(ranges, points, walls, interiors):
            numerators = (interior[0]**2 - wall[1]**2, interior[1]**2 - wall[0]**2)
            value += max((slope + numerator*p/d**2) * (endpoint-z)
                         for numerator, p, d, endpoint in
                         product(numerators, (PI_LOWER, PI_UPPER), denominator, (lo, hi)))
        caps.append(value)
    return max(caps)


@lru_cache(maxsize=None)
def one_angle_cap(sides, corner, slope, lower, upper, limit):
    # Keep one of the two transition angles distinct in the angular bound.
    remaining = sides - 2 - corner
    available = 1 - Q(corner, 4)
    lower = max(lower, available - Q(remaining + 1, 2))
    upper = min(upper, available)
    assert remaining > 0 and lower < upper <= Q(1, 2)

    def y_range(x):
        return max(0, available - x - Q(remaining, 2)), min(Q(1, 2), available - x)

    available_float = float(available)
    slope_float = float(slope)

    def approximate(x):
        lo = max(0.0, available_float - x - remaining / 2)
        hi = min(0.5, available_float - x)
        for _ in range(25):
            y = (lo + hi) / 2
            terms = (tan(pi * x), tan(pi * y), tan(pi * (available_float - x - y) / remaining))
            denominator = corner + terms[0] + terms[1] + remaining * terms[2]
            derivative = slope_float
            if 1 / denominator <= limit_float:
                derivative += pi * (terms[2]**2 - terms[1]**2) / denominator**2
            if derivative > 0:
                lo = y
            else:
                hi = y
        return (lo + hi) / 2

    limit_float = float(limit)
    lo, hi = lower, upper
    for _ in range(19):
        x = (lo + hi) / 2
        xf = float(x)
        yf = approximate(xf)
        terms = (tan(pi * xf), tan(pi * yf), tan(pi * (available_float - xf - yf) / remaining))
        denominator = corner + terms[0] + terms[1] + remaining * terms[2]
        derivative = slope_float
        if 1 / denominator <= limit_float:
            derivative += pi * (terms[2]**2 - terms[0]**2) / denominator**2
        if derivative > 0:
            lo = x
        else:
            hi = x
    x = (lo + hi) / 2
    low_y, high_y = y_range(x)
    grid = 2**23
    y = Q(round(approximate(float(x)) * grid), grid)
    if not low_y < y < high_y:
        y = (low_y + high_y) / 2
    x_tan, y_tan, rest = (wall_angle_tan(angle) for angle in (x, y, (available - x - y) / remaining))
    denom_lo = corner + x_tan[0] + y_tan[0] + remaining * rest[0]
    denom_hi = corner + x_tan[1] + y_tan[1] + remaining * rest[1]

    def derivative_bounds(term):
        candidates = [slope + numerator * p / denom**2
                      for numerator in (rest[0]**2 - term[1]**2, rest[1]**2 - term[0]**2)
                      for p in (PI_LOWER, PI_UPPER) for denom in (denom_lo, denom_hi)]
        return min(candidates), max(candidates)

    dx, dy = derivative_bounds(x_tan), derivative_bounds(y_tan)
    points = {lower, upper}
    points.update(point for point in (available - Q(remaining, 2), available - Q(1, 2))
                  if lower < point < upper)
    base = 1 / denom_lo + slope * (x + y)
    vertices = {(xx, yy) for xx in points for yy in y_range(xx)}
    bound = Q(0)
    for gx, gy in product(dx, dy):
        endpoints = [(base + gx * (xx - x) + gy * (yy - y), limit + slope * (xx + yy))
                     for xx, yy in vertices]
        bound = max(bound, max(min(tangent, line) for tangent, line in endpoints))
        for (t1, l1), (t2, l2) in combinations(endpoints, 2):
            d1, d2 = t1 - l1, t2 - l2
            if d1 * d2 < 0:
                bound = max(bound, (d1 * l2 - d2 * l1) / (d1 - d2))
    return bound


@lru_cache(maxsize=None)
def tangent_wall_cap(h, length, sides, corner, slope, weight, limit, current):
    # Each endpoint's extension triangle stays on its side of the disk centre.
    for low, high in ((Q("0.15"), Q("0.25")), (Q("0.18"), Q("0.25")),
                      (Q("0.18"), Q("0.275")), (Q("0.19"), Q("0.29")),
                      (Q("0.20"), Q("0.30"))):
        sine = sin_partial(PI_LOWER * low, 8)
        coefficient = Q(sine**2 * SCALE // 1, SCALE)
        _, tan_hi = wall_angle_tan(high)
        tangent_sum = 1 + tan_hi if corner else 2 * tan_hi
        obtuse_shift = max(0, (tan_hi - 1 / tan_hi) / 2) * (1 if corner else 2)
        # If r >= 2*qhat/h the ordinary angular contribution is nonpositive.
        coefficient /= 1 + 4 * coefficient * obtuse_shift * weight / (h * length)
        assert 0 < coefficient * length * h < 2 and tangent_sum * coefficient * weight < 1
        linear = coefficient * length
        quadratic = 1 / weight - tangent_sum * coefficient
        good_limit = min(limit, (2 - h * linear)**2 / (4 * quadratic))
        for chord_slope, chord_quadratic in HULL_CHORDS:
            for blend in (Q(1, 4), Q(1, 2), Q(3, 4)):
                l = (1 - blend) * linear + blend * chord_slope * length
                q = (1 - blend) * quadratic + blend * chord_quadratic
                assert 2 - h * l > 0 and q > 0
                good_limit = min(good_limit, (2 - h * l)**2 / (4 * q))
        factor = (2 - h * linear)**2 / (4 * (1 - tangent_sum * coefficient * weight))
        good = wall_angle_cap(sides, 2, corner, slope, good_limit)
        if Q(1, 10) <= factor < 1:
            good = min(good, factor * wall_angle_cap(sides, 2, corner, slope / factor))
        if good >= current:
            continue
        bad = max(one_angle_cap(sides, corner, slope, Q(0), low, limit),
                  one_angle_cap(sides, corner, slope, high, Q(1, 2), limit))
        if bad >= current:
            continue
        current = min(current, max(good, bad))
    return current


def boundary_pair_deficits(types, a, b, c, d, slope, h, radius_floor):
    """Affine slack from a nonstandard type or two disjoint corner transitions."""
    ordinary = {(5, 2, 0), (6, 0, 0), (7, 0, 0), (4, 2, 1), (5, 2, 1)}

    def plane(m, w, k):
        return a + b * m + c * w + d * k

    slack = min(plane(m, w, k) - cap for m, w, k, cap in types if (m, w, k) not in ordinary)
    slack = min(slack, *(plane(3, 0, k) - slope * (1 - Q(k, 4)) for k in (2, 3)))
    intervals = tuple((Q(i, 384), Q(i + 1, 384)) for i in range(192))
    corner = (4, 2, 1)

    @lru_cache(maxsize=None)
    def cap(kind, interval, factor=Q(1)):
        factor_sq = factor**2
        return factor_sq * one_angle_cap(kind[0], kind[2], slope / factor_sq, *interval, Q(1))

    angle_loss, projected_loss = slack, slack
    for kind in sorted(ordinary):
        if not kind[1]:
            continue
        boxes = sorted(((cap(corner, interval) + cap(kind, complement), interval, complement)
                        for interval, complement in zip(intervals, reversed(intervals))), reverse=True)
        pair_cap, projected_cap = boxes[0][0], Q(0)
        for unpriced, interval, complement in boxes:
            if unpriced <= projected_cap:
                break
            if interval[1] <= Q(1, 4):
                payer, other, small, large = corner, kind, interval, complement
            else:
                payer, other, small, large = kind, corner, complement, interval
            lo, hi = wall_angle_tan(small[0])[0], wall_angle_tan(small[1])[1]
            maximum_price = radius_floor * (payer[2] + lo) / (1 + hi**2)
            priced = unpriced
            for fraction in (Q(1, 8), Q(1, 4), Q(3, 8), Q(1, 2), Q(3, 4), Q(1)):
                adjustment = h * fraction * maximum_price / 2
                assert adjustment < 1
                bound = cap(payer, small, 1 + adjustment * hi**2) + cap(other, large, 1 - adjustment)
                priced = min(priced, bound)
            projected_cap = max(projected_cap, priced)
        target = plane(*corner) + plane(*kind)
        angle_loss = min(angle_loss, 2 * (target - pair_cap))
        projected_loss = min(projected_loss, 2 * (target - projected_cap))
    return max(0, angle_loss), max(0, projected_loss)


def transition_plane(disk_count=26, h=Q("2.69"), *, prices=None, paired_deficit=False,
                     joint_deficit=False, joint_threshold=None, single_adjacent=False):
    """Return a transition bound and a wall loss function.

    With single_adjacent, the bound applies to four distinct corner owners,
    exactly one adjacent-wall noncorner owner, and no opposite-wall owner.
    """
    assert h >= 2
    sample_steps = 18 if prices is None else 28
    if prices is None:
        prices = ("0.14", "0.008820", "0.029064", "-0.006285")
    slope, b, c, d = map(Q, prices)
    assert slope >= 0 and b > 0 and c >= 0

    def cap(sides, boundary, corner):
        if (sides, boundary, corner) == (5, 4, 0):
            return pentagon_wall_angle_cap(slope, sample_steps)
        generic = wall_angle_cap(sides, boundary, corner, slope, sample_steps=sample_steps)
        if boundary // 2 + corner >= 3:
            # Three wall edges include an opposite pair. The convex hull of
            # the disk's parallel diameter and a point on each wall has area r.
            # For h >= 2 the radius-area term is nonpositive.
            return min(generic, slope * (1 - Q(corner, 4)))
        if (sides, boundary, corner) == (6, 4, 0):
            # Two wall edges are adjacent or span the square. In the latter
            # case 2*h*r - h**2*A <= 0 and the angle price is at most slope.
            return min(generic, max(slope, adjacent_wall_angle_cap(sides, slope)))
        return generic

    types = [
        (sides, boundary, corner, cap(sides, boundary, corner))
        for sides in range(3, disk_count + 4) for corner in (0, 1)
        for boundary in range(2 * corner, sides - corner + 1, 2)
    ]
    # Multiple-corner cells span opposite walls, so their area is at least r.
    # Their radius-area contribution is nonpositive when h >= 2.
    intercepts = [cap - (b * m + c * w + d * k) for m, w, k, cap in types]
    intercepts.extend(slope * (1 - Q(k, 4)) - 3 * b - d * k for k in (2, 3))
    a = Q(ceil(max(intercepts) * SCALE), SCALE)
    assert 2 * c - b - slope / 2 < 0
    angle_deficit, pair_deficit, joint_loss, fifteen_transition_loss = (Q(0),) * 4
    assert not joint_deficit or paired_deficit
    assert joint_threshold is None or joint_deficit
    assert not single_adjacent or joint_threshold is not None
    adjacent_deficit = Q(0)
    if paired_deficit:
        angle_deficit, pair_deficit = boundary_pair_deficits(
            types, a, b, c, d, slope, h, NEIGHBOR_RADIUS_FLOORS[disk_count])

    def angular_budget(transitions):
        side_budget = 6 * disk_count - 2 - transitions
        return (disk_count * a + side_budget * b + 2 * transitions * c + 4 * d
                - slope * transitions / 2)

    def squared(transitions, loss=Q(0)):
        angular_dual = angular_budget(transitions)
        if single_adjacent:
            assert not loss and transitions >= joint_threshold[0]
            upper = (h**2 + angular_dual - adjacent_deficit) / (2 * h)
            return max(upper, joint_threshold[1])**2
        if not loss and angular_dual - angle_deficit >= 4:
            # The angle-only inequality holds for all h >= 2.
            if not paired_deficit:
                return angular_dual
            geometric_deficit = pair_deficit
            minimum = FLOOR_CLASS_START[disk_count]
            if joint_threshold is None:
                if transitions >= 5:
                    geometric_deficit = max(geometric_deficit, joint_loss)
            elif transitions >= joint_threshold[0]:
                geometric_deficit = max(geometric_deficit, joint_loss)
                if transitions == 15:
                    geometric_deficit = max(geometric_deficit, fifteen_transition_loss)
                minimum = max(minimum, joint_threshold[1])
            projected = (h**2 + angular_dual - geometric_deficit) / (2 * h)
            assert projected > 0
            projected = max(projected, minimum)
            return min(angular_dual - angle_deficit, projected**2)
        radius_sum = (h**2 + angular_dual - max(angle_deficit, loss)) / (2 * h)
        assert radius_sum > 0
        return radius_sum**2

    boundary_types = sorted((a + b * m + c * w + d * k - cap, m, w, k, cap)
                            for m, w, k, cap in types if w)

    @lru_cache(maxsize=None)
    def loss(length, area, pair_linear, walls, required_corner, complete=False, opposite=False,
             kind=None):
        bound = Q(1)
        pair_loss = min(1, max(0, h * pair_linear - 1))**2
        for ordinary_slack, m, w, k, cap in boundary_types:
            if ordinary_slack >= bound:
                break
            if kind is not None and (m, w, k) != kind:
                continue
            if complete:
                if k != required_corner or w != 2 * (walls - k):
                    continue
            else:
                if required_corner and not k:
                    continue
                corner_join = k if pair_linear else 0
                if w < 2 * (walls - corner_join):
                    continue
            weight = 1 / (k + (m - k) * wall_angle_tan((1 - Q(k, 4)) / (m - k))[0])
            limit = Q(0) if opposite else min(
                hull_contribution(h, length, weight),
                hull_contribution(h, length, weight, wall_polygon_tangents(m)),
                weight * (1 - pair_loss),
            )
            if area and limit:
                weight_root = sqrt_floor(weight) + Q(1, SCALE)
                limit = min(limit, weight - fixed_area_loss(h, area, weight_root))
            improved_cap = min(cap, wall_angle_cap(m, w, k, slope, limit))
            if length:
                intercept, gradient = hull_weight_line(h, length, weight - Q("0.02"))
                if Q(1, 10) <= gradient < 1:
                    weighted_cap = intercept + gradient * wall_angle_cap(m, w, k, slope / gradient)
                    improved_cap = min(improved_cap, weighted_cap)
            pair_gradient = 1 - pair_loss
            if Q(1, 10) <= pair_gradient < 1:
                paired_cap = pair_gradient * wall_angle_cap(m, w, k, slope / pair_gradient)
                improved_cap = min(improved_cap, paired_cap)
            if w == 2 and m > w + k and length >= Q(1, 4):
                improved_cap = tangent_wall_cap(h, length, m, k, slope, weight, limit, improved_cap)
            bound = min(bound, ordinary_slack + cap - improved_cap)
        return Q(bound * SCALE // 1, SCALE)

    if joint_deficit:
        from vertex_power import (TYPES, linked_two_pentagon_middle_loss,
                                  pentagon_cluster_angle_loss, pentagonal_cluster_losses,
                                  wall_star_losses)

        extra_straight = (6, 2, 0)
        tall_straight = (7, 2, 0)
        extra_corner = (6, 2, 1)
        tall_corner = (7, 2, 1)
        short_straight = (4, 2, 0)
        small_interior = (5, 0, 0)
        type_slacks = {(m, w, k): a + b*m + c*w + d*k - cap for m, w, k, cap in types}
        type_slacks.update({(3, 0, k): a + 3*b + k*d - slope * (1 - Q(k, 4)) for k in (2, 3)})
        extra_slack = type_slacks[extra_straight]
        tall_slack = type_slacks[tall_straight]
        extra_corner_slack = type_slacks[extra_corner]
        short_straight_slack = type_slacks[short_straight]
        small_slack = type_slacks[small_interior]
        # The corner count uses at least six sides on an interior cell.
        other_slack = min(slack for kind, slack in type_slacks.items()
                          if kind not in TYPES
                          and kind not in (extra_straight, tall_straight, extra_corner, tall_corner,
                                           short_straight, small_interior)
                          and not (kind[1:] == (0, 0) and kind[0] >= 6))
        # Euler on the clipped diagram: sum over cells of (m + w/2 + k - 6) <= 2,
        # since w/2 + k wall segments close each boundary cell (degenerate
        # vertices only lower the sum). An unlisted wall owner with surplus
        # >= 3 therefore forces a distinct cell with a side deficit: a
        # four-sided straight owner, an interior pentagon or another unlisted
        # type. Charge that deficit alongside its own slack.
        unlisted_slack = other_slack
        if not single_adjacent:
            deficit_slack = min(unlisted_slack, short_straight_slack, small_slack)
            other_slack = min(
                slack + deficit_slack if kind[1] and kind[2] <= 1
                and kind[0] + kind[1] // 2 + kind[2] - 6 >= 3 else slack
                for kind, slack in type_slacks.items()
                if kind not in TYPES
                and kind not in (extra_straight, tall_straight, extra_corner, tall_corner,
                                 short_straight, small_interior)
                and not (kind[1:] == (0, 0) and kind[0] >= 6))
        # A seven-sided corner uses two surplus sides and leaves at most
        # three quadrilateral corners. Unless another unlisted type occurs,
        # Euler requires a four-sided straight owner or an interior pentagon.
        tall_corner_loss = type_slacks[tall_corner] + min(
            type_slacks[tall_corner], unlisted_slack, short_straight_slack, small_slack,
        )
        other_slack = min(other_slack, type_slacks[tall_corner] if single_adjacent else tall_corner_loss)
        # With two six-sided straight owners and no interior pentagon, either
        # one corner cluster avoids both or one lies between two corners.
        corner_long = loss(Q(1, 3), Q(0), Q(0), 1, False, kind=TYPES[0])
        extra_long = loss(Q(1, 3), Q(0), Q(0), 1, False, kind=extra_straight)
        # With two interior pentagons and k >= 1 extra straight owners,
        # Euler forces at least k quadrilateral corners. On long walls
        # their triples are disjoint. Some triple has at most one extra.
        # If it has none, pay an extra separately. Otherwise pay the
        # modified triple. two_small_and_extra covers both alternatives.
        # With three small cells, price one corner below unless
        # a fourth exception or an interior surplus already pays.
        extend = disk_count == 26 and joint_threshold == (16, Q("2.667711")) and not single_adjacent
        third = small_slack + min(
            slack for (m,w,k), slack in type_slacks.items()
            if (w == k == 0 and m >= 7) or (m,w,k) == extra_straight
        ) if extend else min(small_slack, 2 * extra_slack)
        ceiling = min(other_slack, 2 * small_slack + third,
                      2 * extra_slack + corner_long, extra_slack + extra_long,
                      short_straight_slack + min(short_straight_slack
                                                 + min(short_straight_slack, (3 if extend else 2) * extra_slack, small_slack),
                                                 (third + small_slack if extend else 2 * small_slack), small_slack + (3 if extend else 2) * extra_slack),
                      # Without a side deficit, one tall straight leaves no
                      # room for another surplus. Price a lone deficit below.
                      tall_slack + min(tall_slack + (min(short_straight_slack, small_slack) if extend else 0),
                                       min(short_straight_slack, small_slack)
                                       + min(short_straight_slack, small_slack, (2 if extend else 1) * extra_slack,
                                             extra_corner_slack)),
                      # With c six-sided corners and d deficit owners, Euler
                      # requires d >= 2*c - 2 plus the other surplus sides.
                      # The explicit corner cases cover zero or one deficit.
                      extra_corner_slack + 2 * min(short_straight_slack, small_slack))
        if extend:
            # Residual type audit covers exactly the trial budget.
            ceiling = min(ceiling, Q(1869360329,125000000000))
        short_wall = loss(Q(1, 3), Q(0), Q(0), 1, False)
        needed = ceiling / 2 if short_wall >= ceiling else max(short_wall / 2, ceiling - pair_deficit / 2)
        needed = max(needed, ceiling - small_slack, ceiling - short_straight_slack)
        exceptions = (short_straight, extra_straight, small_interior)
        plane = {(m, w, k): a + b*m + c*w + d*k for m, w, k in (*TYPES, *exceptions)}
        base_floor = NEIGHBOR_RADIUS_FLOORS[disk_count]
        radius_floors = dict.fromkeys((*TYPES[:4], *exceptions), base_floor)

        if joint_threshold is not None:
            transitions, score = joint_threshold
            assert transitions >= 5 and score >= FLOOR_CLASS_START[disk_count]
            allowance = h**2 + angular_budget(transitions) - 2*h*score
            factors = tuple(Q(i, 16) for i in range(1, 16))
            for kind in radius_floors:
                floor = max(
                    (plane[kind] - f**2 * wall_angle_cap(*kind, slope / f**2, sample_steps=28)
                     - allowance) / (2*h*(1-f)) for f in factors
                )
                radius_floors[kind] = max(base_floor, Q(floor * SCALE // 1, SCALE))
        if not single_adjacent:
            pentagon_loss, two_pentagons, three_pentagons, half_middle_pair = (
                pentagonal_cluster_losses(plane, slope, h, radius_floors)
            )
            small_middle_loss = max(small_slack, pentagon_cluster_angle_loss(
                plane, slope, small_interior, h=h, radius_floors=radius_floors,
            ))
            short_flank_loss = max(short_straight_slack, min(
                pentagon_cluster_angle_loss(plane, slope, TYPES[2], short_flank=True),
                pentagon_cluster_angle_loss(plane, slope, TYPES[3], short_flank=True, shared=(3,)),
            ))
            short_flank_small_middle_loss = max(
                short_straight_slack + small_slack,
                pentagon_cluster_angle_loss(plane, slope, small_interior, short_flank=True),
            )
            quad_losses = {}
            for flanks, target in (
                ((short_straight, TYPES[2]), ceiling - min(extra_slack + pentagon_loss, three_pentagons)),
                ((extra_straight, TYPES[2]), ceiling - short_straight_slack - pentagon_loss),
            ):
                deficit = sum(type_slacks[flank] for flank in flanks)
                star = wall_star_losses(
                    disk_count, 128 if extend and flanks[0] == extra_straight else 64,
                    interior=True, scales=(h, slope), charges=(plane, ceiling),
                    loss_limit=max(target, deficit), radius_floors=radius_floors,
                    flank_pairs=(flanks,),
                )
                kind, _, cluster_deficit = next(star)
                assert kind == (TYPES[0], *flanks)
                quad_losses[flanks] = max(deficit, cluster_deficit)
            short_quad_loss = quad_losses[short_straight, TYPES[2]]
            extra_quad_loss = quad_losses[extra_straight, TYPES[2]]
        straight_cluster = Q(0)
        ordinary_bins = int(__import__("os").environ.get("BINS", "192")) if disk_count == 26 and not single_adjacent else 96
        ordinary_star = wall_star_losses(
            disk_count, ordinary_bins, interior=True, scales=(h, slope), charges=(plane, ceiling),
            loss_limit=needed, radius_floors=radius_floors, flank_pairs=((TYPES[2], TYPES[2]),),
        )
        kind, _, refined_cluster = next(ordinary_star)
        assert kind == (TYPES[0], TYPES[2], TYPES[2])
        for kind, _, cluster_slack in wall_star_losses(disk_count, 64, interior=True,
                                                      scales=(h, slope), charges=(plane, ceiling),
                                                      loss_limit=needed, radius_floors=radius_floors,
                                                      flank_pairs=((TYPES[2], TYPES[2]),) if single_adjacent else None):
            if kind == (TYPES[0], TYPES[2], TYPES[2]):
                straight_cluster = max(refined_cluster, cluster_slack)
            if kind is None and not single_adjacent:
                # With no short wall, the corner triples of boundary owners
                # are disjoint. Two quadrilateral corners leave two pentagons
                # and force the interior cells to be hexagons by Euler.
                long_walls = 2 * straight_cluster + min(straight_cluster, two_pentagons)
                ordinary = max(cluster_slack + pair_deficit / 2, min(long_walls, short_wall))
                one_extra = min(extra_slack + min(2 * cluster_slack, short_wall),
                                extra_slack + corner_long, extra_long)
                one_extra = max(one_extra, min(short_wall,
                                               extra_slack + 3 * straight_cluster,
                                               extra_quad_loss + 2 * straight_cluster))
                two_extra = min(short_wall, 2 * extra_slack + 2 * straight_cluster)
                one_short = min(short_wall,
                                short_straight_slack + straight_cluster + min(straight_cluster, two_pentagons),
                                short_quad_loss + min(straight_cluster, three_pentagons))
                # Two four-sided flanks around a quad pivot would force
                # their opposite wall neighbors to coincide, closing a
                # four-owner boundary cycle.
                # With four pentagonal corners, at most two clusters have a
                # short flank. If both do, halve all interior hexagon middle
                # charges so the four clusters can be added.
                two_short_pentagons = max(
                    2 * short_straight_slack + two_pentagons,
                    min(2 * short_straight_slack + three_pentagons,
                        2 * short_flank_loss + half_middle_pair),
                )
                two_short = min(short_wall,
                                short_quad_loss + short_straight_slack,
                                2 * short_straight_slack + straight_cluster,
                                two_short_pentagons)
                one_extra_corner = min(short_wall, extra_corner_slack + 3 * straight_cluster)
                # The two exceptions cancel in the side budget, leaving at
                # least two quadrilateral corners. With long walls, the short
                # straight owner can touch at most one of their triples.
                extra_corner_and_smaller = min(
                    short_wall,
                    extra_corner_slack + min(short_straight_slack, small_slack) + straight_cluster,
                )
                # The two surplus owners and one deficit force the three
                # other corners to be quads. At most two triples are touched.
                extra_corner_and_extra = min(
                    short_wall, extra_corner_slack + extra_slack
                    + min(short_straight_slack, small_slack) + straight_cluster,
                )
                one_tall = min(short_wall, tall_slack + 3 * straight_cluster)
                tall_and_deficit = min(short_wall, tall_slack + min(short_straight_slack, small_slack)
                                       + straight_cluster)
                # With one interior pentagon and one extra straight, two
                # quads are forced. With more extra straights, at least one
                # quad still avoids them and two extra affine slacks suffice.
                small_and_extra = min(short_wall,
                                      small_slack + extra_slack + 2 * straight_cluster,
                                      small_slack + extra_quad_loss + straight_cluster,
                                      small_slack + 2 * extra_slack + straight_cluster)
                two_small_and_extra = min(short_wall,
                                          2 * small_slack + extra_slack + straight_cluster,
                                          2 * small_slack + extra_quad_loss)
                mixed_slack = short_straight_slack + extra_slack
                # If both exceptions flank the same quad, the others are
                # ordinary. Exactly two quads leave a pentagonal cluster
                # whose middle is unaffected by either exception.
                short_and_extra = min(short_wall,
                                      mixed_slack + straight_cluster + min(straight_cluster, pentagon_loss),
                                      short_quad_loss + extra_slack + straight_cluster,
                                      extra_quad_loss + short_straight_slack + straight_cluster,
                                      short_quad_loss + extra_quad_loss + pentagon_loss)
                # A sole quad with both exceptional flanks leaves three
                # pentagonal corners. The extra straight and the other
                # deficit owner can spoil at most two of their clusters.
                mixed_and_deficit = min(
                    short_wall,
                    min(short_straight_slack, small_slack)
                    + min(mixed_slack + min(straight_cluster, pentagon_loss),
                          short_quad_loss + extra_slack, extra_quad_loss + short_straight_slack),
                )
                if extend:
                    # In the mixed case select any quad. Two short flanks
                    # are impossible. Charge both unlike flanks jointly.
                    pair = (short_straight, extra_straight)
                    kind, _, both = next(wall_star_losses(
                        disk_count, 64, interior=True, scales=(h, slope),
                        charges=(plane, ceiling), radius_floors=radius_floors,
                        flank_pairs=(pair,)))
                    assert kind == (TYPES[0], *pair)
                    deficit = min(short_straight_slack, small_slack)
                    mixed_and_deficit = min(
                        short_wall, deficit + min(
                            mixed_slack + straight_cluster,
                            short_quad_loss + extra_slack,
                            extra_quad_loss + short_straight_slack, both))
                    # 2S+2E forces two disjoint triples. At most one
                    # can have EE and SS is impossible. Price one other
                    # triple just as above, leaving S+E outside its bill.
                    mixed_and_deficit = min(mixed_and_deficit, mixed_slack + min(
                        mixed_slack + straight_cluster, short_quad_loss + extra_slack,
                        extra_quad_loss + short_straight_slack, both))
                    # 3P alone. One quad suffices, or take a single
                    # pentagonal corner and inspect only its own middle.
                    mixed_and_deficit = min(mixed_and_deficit, 2*small_slack + min(
                        small_slack + straight_cluster, small_slack + pentagon_loss,
                        small_middle_loss))
                    # 2P+S: charge one quad (possibly with S flank).
                    # Without quads take a pivot away from S. Its middle
                    # cannot be S, which would close a four-owner cycle.
                    mixed_and_deficit = min(mixed_and_deficit,
                        2*small_slack + short_quad_loss,
                        2*small_slack + short_straight_slack + straight_cluster,
                        2*small_slack + short_straight_slack + pentagon_loss,
                        small_slack + short_straight_slack + small_middle_loss)
                    # Tall + deficit + extra forces four quads. At most
                    # three triples have exceptional flanks.
                    tall_and_deficit = min(tall_and_deficit,
                        tall_slack + deficit + extra_slack + straight_cluster)
                    # Short + small + two extras forces at least two
                    # quads. Three exceptional flanks cannot fill both.
                    mixed_and_deficit = min(mixed_and_deficit, small_slack + min(
                        short_straight_slack + 2*extra_slack + straight_cluster,
                        short_quad_loss + 2*extra_slack,
                        extra_quad_loss + short_straight_slack + extra_slack))
                short_and_two_extra = min(short_wall,
                                          short_straight_slack + 2*extra_slack + straight_cluster,
                                          short_quad_loss + 2*extra_quad_loss)
                # The four exceptions use two surplus sides, so all four
                # corners are quads. On long walls either a triple avoids the
                # exceptions or each triple contains exactly one exception.
                short_and_three_extra = min(short_wall,
                                            short_straight_slack + 3*extra_slack + straight_cluster,
                                            short_quad_loss + 3*extra_quad_loss)
                # With no quadrilateral corner, the two side deficits
                # leave all other interior owners hexagonal. If the short
                # flank and small middle lie in different corner clusters,
                # charge the typed middle and the two unaffected clusters.
                short_and_small_pentagons = max(
                    min(short_straight_slack + small_slack + three_pentagons,
                        short_straight_slack + small_middle_loss + two_pentagons),
                    min(short_straight_slack + small_slack + three_pentagons,
                        short_flank_small_middle_loss + three_pentagons,
                        short_flank_loss + small_middle_loss + half_middle_pair),
                )
                short_and_small = min(
                    short_wall,
                    short_quad_loss + small_slack,
                    straight_cluster + short_straight_slack + small_slack,
                    short_and_small_pentagons,
                )
                # With just one quad, every other interior owner is
                # hexagonal. Pay for the interior pentagon inside its typed
                # cluster if it is a middle, and separately otherwise.
                small_only = max(small_slack + cluster_slack, min(
                    short_wall,
                    small_slack + 2 * straight_cluster,
                    straight_cluster + small_slack + three_pentagons,
                    straight_cluster + small_middle_loss + two_pentagons,
                ))
                # With no quad, charge three ordinary clusters if at most
                # one exception is a middle. Otherwise both typed clusters
                # can be charged alongside the remaining ordinary pair.
                two_typed = 2 * small_middle_loss + two_pentagons
                other_joint_loss = min(
                    ceiling, ordinary, one_extra, two_extra, one_short, two_short,
                    one_extra_corner, extra_corner_and_smaller, extra_corner_and_extra,
                    one_tall, tall_and_deficit, small_only, small_and_extra, two_small_and_extra,
                    short_and_extra, mixed_and_deficit, short_and_two_extra, short_and_three_extra,
                    short_and_small, short_wall, 2 * small_slack + straight_cluster,
                    # No typed middle: all four ordinary clusters at half
                    # weight on shared interior hexagons. Exactly one typed
                    # middle: the other three ordinary clusters are disjoint
                    # from the typed cluster. Both typed is in two_typed.
                    min(2 * small_slack + 2 * half_middle_pair,
                        small_slack + small_middle_loss + three_pentagons),
                )
                joint_loss = min(other_joint_loss, two_typed)
                if disk_count == 26 and joint_threshold is not None and joint_threshold[0] == 15:
                    # Long walls have at least four segments each. At 19
                    # total segments one of them must have exactly four.
                    linked = linked_two_pentagon_middle_loss(
                        plane, slope, h, radius_floors, small_middle_loss, two_pentagons,
                    )
                    fifteen_transition_loss = min(other_joint_loss, max(two_typed, linked))
                    import json as _j
                    _names='ceiling other_slack unlisted_slack small_slack extra_slack short_straight_slack extra_corner_slack tall_slack tall_corner_loss corner_long extra_long short_wall needed pair_deficit straight_cluster cluster_slack refined_cluster pentagon_loss two_pentagons three_pentagons half_middle_pair small_middle_loss short_flank_loss short_flank_small_middle_loss short_quad_loss extra_quad_loss ordinary one_extra two_extra one_short two_short_pentagons two_short one_extra_corner extra_corner_and_smaller extra_corner_and_extra one_tall tall_and_deficit small_and_extra two_small_and_extra short_and_extra mixed_and_deficit short_and_two_extra short_and_three_extra short_and_small_pentagons short_and_small small_only two_typed linked other_joint_loss fifteen_transition_loss'.split()
                    _L=locals()
                    _j.dump({n: float(_L[n]) for n in _names}|{'type_slacks':{str(k):float(v) for k,v in type_slacks.items()}}, open('entries.json','w'), indent=1)
        if single_adjacent:
            adjacent_deficit = Q(1)
            other_exception = min(other_slack, small_slack, short_straight_slack,
                                  extra_corner_slack, tall_slack)
            for sides in range(4, disk_count + 4):
                if type_slacks[sides, 4, 0] >= adjacent_deficit:
                    continue
                weight = adjacent_wall_weight(sides)
                charge = a + sides * b + 4 * c
                cap = (weight + slope if sides == 4
                       else adjacent_wall_angle_cap(sides, slope))
                slack = charge - cap
                if sides in (5, 6):
                    # The repeated boundary owner forces sides-2 quadrilateral
                    # corners when all other wall types are ordinary.
                    cluster_count = sides - 4
                    # A lone six-sided straight owner would require a fifth
                    # quadrilateral if the adjacent owner already has six sides.
                    exceptional = min(other_exception, cluster_count * extra_slack)
                    limit = hull_contribution(h, Q(1, 3), weight,
                                              HULL_CHORDS + wall_polygon_tangents(sides))
                    long_cap = min(cap, limit + slope, (adjacent_wall_angle_cap(sides, 2*slope) + limit)/2)
                    slack = min(slack + min(exceptional, cluster_count * straight_cluster, short_wall),
                                charge - long_cap)
                adjacent_deficit = min(adjacent_deficit, slack)
    return squared, loss


def companion_cases_sq():
    disk_count = 32
    a, b, _ = marked_plane_bounds()
    # A two-corner cell has area >= r and consumes at least three sides.
    # The diagram has at least three transitions. See Agarwal v1, §3.4.
    multi_corner = (disk_count - 1) * a + (6 * disk_count - 8) * b
    assert multi_corner > 4
    angle_plane, angle_loss = transition_plane(disk_count, Q(3))
    cases = {"multi-corner": multi_corner, "thirteen or more transitions": angle_plane(13)}
    walls = (0, 1, 2, 3)
    partitions = wall_partitions(walls)
    assert len(partitions) == 15
    scores = {}
    for counts in product(range(1, 10), repeat=4):
        transitions = sum(counts)
        if transitions > 12:
            continue
        if counts != min(tuple(counts[i] for i in order) for order in WALL_ORDERS):
            continue
        lengths = tuple(Q(1, count + 1) for count in counts)
        loss = wall_profile_loss(counts, lengths, walls, partitions, angle_loss)
        upper = angle_plane(transitions, loss)
        scores[transitions] = max(scores.get(transitions, 0), upper)
    assert set(scores) == set(range(4, 13))
    cases.update({f"{transitions} transitions": upper for transitions, upper in scores.items()})
    return cases


def circle26_cases_sq():
    four_sq, corners = four_transition_sq()
    five_sq, boundary = five_transition_sq()
    assert five_sq < Q("7.380565")
    a, b, c = marked_plane_bounds()

    def plane(transitions):
        return 26 * a + (154 - transitions) * b + (4 + transitions) * c

    angle_plane, angle_loss = transition_plane()
    case_sq = {"multi-corner": Q("7.190081"), "thirteen or more transitions": angle_plane(13)}
    for transitions, squared in wall_cases_sq((a, b, c), plane, angle_plane, angle_loss).items():
        case_sq[f"{transitions} transitions"] = squared
    assert max(case_sq.values()) < Q("2.693")**2
    print(f"Four-transition worst corner sizes: {corners}")
    print(f"Four-transition squared upper bound: {float(four_sq):.12f}")
    print(f"Five-transition maximizing relaxed types and unmarked allocation: {boundary}")
    print(f"Five-transition squared upper bound: {float(five_sq):.12f}")
    return case_sq


AFFINE_TAIL_THRESHOLDS = {26: (15, Q(__import__("os").environ.get("THRESH", "2.67190"))), 32: (17, Q("2.97230"))}


def affine_tail(disk_count):
    from vertex_power import PRICES

    h, *prices = map(Q, PRICES[disk_count])
    angle, _ = transition_plane(disk_count, h, prices=prices, paired_deficit=True,
                                joint_deficit=True, joint_threshold=AFFINE_TAIL_THRESHOLDS[disk_count])
    return angle


def combined_perimeter_cases_sq(disk_count, cycle_bounds=None, *, cycle_refiner=None):
    assert disk_count in (25, 26, 31, 32)
    if disk_count <= 26:
        last = 15 if cycle_bounds else 14
        h, side_price, angle_price = Q("2.72"), Q("0.0134"), Q("0.02")
        split = Q("0.065")
        price_levels = (Q("0.115"), Q("0.14"), Q("0.165"))
        fourteen_cycle = {counts: bound for counts, bound in (cycle_bounds or {}).items()
                          if sum(counts) == 14}
        regular = separate_wall_bounds_sq(disk_count, 14, h, side_price, angle_price,
                                           price_levels, split, 4, fourteen_cycle,
                                           cycle_refiner=cycle_refiner)
        if cycle_bounds:
            dense_levels = tuple(map(Q, (".085", ".100", ".115", ".128", ".14", ".152",
                                         ".165", ".183", ".20")))
            dense = separate_wall_bounds_sq(disk_count, 14, h, side_price, angle_price,
                                             dense_levels, split, 0, fourteen_cycle)
            regular[14, 0] = min(regular[14, 0], dense[14, 0])
        for transitions in (11, 12, 13, 15):
            selected = {counts: bound for counts, bound in (cycle_bounds or {}).items()
                        if sum(counts) == transitions}
            if selected or (cycle_bounds and transitions in (11, 12)):
                max_adjacent = 4 if transitions <= 13 else 0
                levels = (tuple(map(Q, (".085", ".115", ".14", ".165", ".20")))
                          if transitions <= 13 else price_levels)
                regular.update(separate_wall_bounds_sq(disk_count, transitions, h, side_price, angle_price,
                                                       levels, split, max_adjacent, selected))
                if transitions == 15:
                    # referee26b: dense length prices for the zero-adjacent T=15 class, as at T=14.
                    dense15 = separate_wall_bounds_sq(disk_count, 15, h, side_price, angle_price,
                                                      tuple(map(Q, (".085", ".100", ".115", ".128", ".14",
                                                                    ".152", ".165", ".183", ".20"))),
                                                      split, 0, selected)
                    regular[15, 0] = min(regular[15, 0], dense15[15, 0])
        if cycle_bounds and disk_count == 26:
            from vertex_power import PRICES

            tuned_h, *prices = map(Q, PRICES[disk_count])
            adjacent, _ = transition_plane(disk_count, tuned_h, prices=prices, paired_deficit=True,
                                           joint_deficit=True, joint_threshold=(14, Q("2.67270")),
                                           single_adjacent=True)
            regular[14, 1] = min(regular[14, 1], adjacent(14))
        middle = perimeter_profiles_sq(disk_count, h, Q("0.14"), last, angle_price=angle_price,
                                       side_price=side_price, corner_split=split,
                                       regular_bounds=regular)
        high = perimeter_profiles_sq(disk_count, Q("2.68235"), Q("0.0156"), last,
                                     angle_price=Q("0.1328"), side_price=Q("0.00911"),
                                     corner_split=Q("0.065"))
        marked = high
        if cycle_bounds:
            marked = perimeter_profiles_sq(disk_count, Q("2.69"), Q("0.075"), last,
                                           angle_price=Q("0.09"), side_price=Q("0.010"),
                                           corner_split=Q("0.060"), mark_price=Q("0.02"))
        perimeter = {transitions: max(bounds.values()) for transitions, bounds in middle.items()}
        for transitions in range(11 if cycle_bounds else 13, last + 1):
            assert middle[transitions].keys() == high[transitions].keys() == marked[transitions].keys()
            perimeter[transitions] = max(min(bound, high[transitions][count], marked[transitions][count])
                                         for count, bound in middle[transitions].items())
        angle_h = Q("2.6783")
    else:
        last = 16
        h, side_price, angle_price = Q("3.06402"), Q("0.01102755"), Q("0.06434")
        split = Q("0.04343")
        regular = None
        if cycle_bounds:
            price_levels = (Q("0.11"), Q("0.13207"), Q("0.155"), Q("0.185"))
            last_cycle = {counts: bound for counts, bound in cycle_bounds.items()
                          if sum(counts) == last}
            regular = separate_wall_bounds_sq(disk_count, last, h, side_price, angle_price,
                                               price_levels, split, 4, last_cycle)
            # Use denser length prices when every owner meets just one wall or its own corner.
            dense_levels = tuple(map(Q, (".095", ".11", ".122", ".13207", ".144", ".155",
                                         ".17", ".185", ".20")))
            dense = separate_wall_bounds_sq(disk_count, last, h, side_price, angle_price,
                                             dense_levels, split, 0, last_cycle)
            key = last, 0
            regular[key] = min(regular[key], dense[key])
            earlier_cycle = {counts: bound for counts, bound in cycle_bounds.items()
                             if sum(counts) == last - 1}
            if earlier_cycle:
                regular.update(separate_wall_bounds_sq(disk_count, last - 1, h, side_price, angle_price,
                                                       price_levels, split, 0, earlier_cycle))
            fourteen_cycle = {counts: bound for counts, bound in cycle_bounds.items()
                              if sum(counts) == 14}
            regular.update(separate_wall_bounds_sq(disk_count, 14, h, side_price, angle_price,
                                                   price_levels, split, 0, fourteen_cycle,
                                                   cycle_refiner=cycle_refiner))
            regular.update(separate_wall_bounds_sq(disk_count, 13, h, side_price, angle_price,
                                                   price_levels, split, 4))
            twelve_levels = tuple(map(Q, (".095", ".11", ".13207", ".155", ".185", ".20")))
            regular.update(separate_wall_bounds_sq(disk_count, 12, h, side_price, angle_price,
                                                   twelve_levels, split, 4))
        profiles = perimeter_profiles_sq(disk_count, h, Q("0.13207"), last, angle_price=angle_price,
                                         side_price=side_price, corner_split=split,
                                         regular_bounds=regular)
        if cycle_bounds:
            marked = perimeter_profiles_sq(disk_count, h, Q("0.13207"), last, angle_price=angle_price,
                                           side_price=side_price, corner_split=split,
                                           mark_price=Q("0.02"))
            perimeter = {t: max(min(bound, marked[t][count]) for count, bound in bounds.items())
                         for t, bounds in profiles.items()}
        else:
            perimeter = {t: max(bounds.values()) for t, bounds in profiles.items()}
        angle_h = Q("2.978")
    assert set(perimeter) == set(range(2, last + 1))
    angle, _ = transition_plane(disk_count, angle_h)
    angle_bounds = [angle]
    if cycle_bounds:
        angle_bounds.append(affine_tail(disk_count))
    cases = {f"{t} transitions": min(bound, *(plane(t) for plane in angle_bounds))
             for t, bound in perimeter.items()}
    cases[f"{last + 1} or more transitions"] = min(plane(last + 1) for plane in angle_bounds)
    if cycle_bounds and disk_count == 26:
        # referee26b: a second affine tail whose joint threshold starts at T=16. Its radius floors use
        # the T=16 allowance at score TAIL16, so T>=16 is not clamped up to the T=15 threshold.
        from vertex_power import PRICES

        tail_h, *tail_prices = map(Q, PRICES[disk_count])
        tail16, _ = transition_plane(disk_count, tail_h, prices=tail_prices, paired_deficit=True,
                                     joint_deficit=True,
                                     joint_threshold=(16, Q(__import__("os").environ.get("TAIL16", "2.668"))))
        key = f"{last + 1} or more transitions"
        cases[key] = min(cases[key], tail16(last + 1))
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--disks", type=int, choices=(25, 26, 31, 32), default=26)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wall-profiles", action="store_true",
                      help="replay the earlier wall-profile certificate")
    mode.add_argument("--affine-tail", action="store_true",
                      help="replay the high-transition affine certificate for 26 or 32 disks")
    args = parser.parse_args()
    if args.affine_tail:
        if args.disks not in AFFINE_TAIL_THRESHOLDS:
            parser.error("--affine-tail requires 26 or 32 disks")
        tail = affine_tail(args.disks)
        start, _ = AFFINE_TAIL_THRESHOLDS[args.disks]
        for transitions in (start, start + 1):
            squared = tail(transitions)
            upper = isqrt(squared.numerator * SCALE**2 // squared.denominator) + 1
            print(f"{args.disks} disks, at least {transitions} transitions: {upper // SCALE}.{upper % SCALE:012d}")
        return
    if args.wall_profiles:
        if args.disks not in (26, 32):
            parser.error("--wall-profiles requires 26 or 32 disks")
        case_sq = circle26_cases_sq() if args.disks == 26 else companion_cases_sq()
    else:
        case_sq = combined_perimeter_cases_sq(args.disks)
    limiting = max(case_sq, key=case_sq.get)
    bound_sq = case_sq[limiting]
    scale = SCALE
    upper = isqrt(bound_sq.numerator * scale**2 // bound_sq.denominator) + 1
    assert Q(upper, scale)**2 > bound_sq
    for case, squared in case_sq.items():
        rounded = -(-squared.numerator * scale // squared.denominator)
        print(f"Final squared bound, {case}: {rounded // scale}.{rounded % scale:012d}")
    print(f"Limiting case: {limiting}")
    print(f"Global upper bound: {upper // scale}.{upper % scale:012d}")
    other_upper = denoual_upper(args.disks)
    print(f"Denoual Theorem U' upper bound: {other_upper // scale}.{other_upper % scale:012d}")


def denoual_upper(disk_count):
    # Theorem U' subtracts at least 0.059535 for N <= 268.
    assert 1 <= disk_count <= 268
    g6_upper = 1 / (6 * tan_lower(Q(1, 6)))
    g5_lower = 1 / (5 * tan_upper(Q(1, 5)))
    lambda_sq = (disk_count + 2) * g6_upper - 2 * g5_lower
    return int((sqrt_floor(lambda_sq) - Q("0.059535")) * SCALE) + 1


if __name__ == "__main__":
    main()
