"""Rational two-wall certificate. Read CORNER.md for the geometry."""

from floor25 import F, block, ceil, envelope, shapes, tangent, vertices, wall


def corner(m):
    if m == 3:
        assert 2 * (F(2, F(11716, 10000)) - 1) ** 2 < 1
        return [(0, F(11716, 10000), 0)]
    lines = []
    for i in range(1, 100):
        a = F(3, 4 * (m - 1)) + (F(3, 8) - F(3, 4 * (m - 1))) * F(i, 100)
        b = (F(3, 4) - 2 * a) / (m - 3)
        t, u = tangent(a)
        v, w = tangent(b)
        s = 1 - w / u
        if not 0 < s < F(85, 100):
            continue
        q = 1 - 2 * s + 2 * (1 - s) * t + (m - 3) * v
        # corner triangle D >= (1+1/sqrt(2))/2 times perimeter on walls
        q = min(q, (F(".85355") - s) * F("6.8284"))
        # one short edge: its length <= s and other edge satisfies single-wall line
        q = min(
            q,
            max(
                -intercept / slope - s * s
                for _, slope, intercept in wall(m)
                if 1 / slope >= s
            ),
        )
        lines.append((1 / s, -q / s))
    return envelope(lines + [(2 * a, 2 * b) for _, a, b in wall(m)])


def table():
    yield "inside", [(m, block(m, F(1)), F(0), F(0)) for m in range(3, 30)]
    groups = {"plain": [], "double": [], "large": [], "corner": []}
    for m in range(3, 30):
        for kind, lo, Z in shapes(m):
            X = corner(m) if kind == "corner" else wall(m)
            if kind == "double":
                # L <= X+sqrt(2D), and for r<=.14 use the trapped disk.
                raw = [(2 * a, 2 * b) for _, a, b in X] + [
                    (a + F(1, 4), b + 2) for _, a, b in X
                ]
                groups["large"].extend(
                    (m, d, x, z) for d, x, z in vertices(lo, envelope(raw), Z)
                )
                k = min(a * lo + b for _, a, b in X)
                k = F((k * 100) // 1, 100)
                assert k >= 0
                u = k / 2 + F(".42")
                X = envelope(
                    raw
                    + [
                        ((1 + u * a) / (u + F(".30")), u * b / (u + F(".30")))
                        for _, a, b in X
                    ]
                )
            groups[kind].extend((m, d, x, z) for d, x, z in vertices(lo, X, Z))
    yield from groups.items()


def verify(data, h, b, p, s):
    h, b, p, s = map(F, (h, b, p, s))
    caps = {}
    assert h > 2 and h * h - 4 * p >= 2 * h and min(p, s, b) >= 0
    for name, rows in data.items():
        delta = F(".3") if name == "large" else 0
        cap = max(
            (
                (1 + delta + p * x / (2 * h)) ** 2 / d
                + s * z
                - b * m
                - 2 * h * delta * F(".14"),
                m,
            )
            for m, d, x, z in rows
        )
        if name != "inside":
            r0 = F(".042")
            assert 64 * h * r0 >= 1
            cap = max(cap, (2 * h * r0 - 64 * h * h * r0**2 + 2 * p + s - 3 * b, 0))
        caps[name] = F(ceil(cap[0] * 10**9), 10**9)
        print(name, float(caps[name]), cap[1], end=" ")
    a, l, c, d = [caps[k] for k in ("inside", "plain", "corner", "double")]
    if (h,b,p,s)==tuple(map(F,("2.849",".01339869",".264",".03077"))):
        assert a==F(".208282996")
    l = max(l, (a + max(d, caps["large"])) / 2)
    for e in range(2, 5):
        for k in range(e + 1):
            if e == 2 and k:
                continue
            assert (
                p * (e - 2 if e < 4 else 0) + s * (1 - F(k, 4))
                <= a + (l - a) * (e - 2 * k) + (c - a) * k + 3 * b
            ), (e, k)
    print("adjusted", float(l))
    assert l - a - b - s / 2 >= 0
    return (h * h + 12 * a + 10 * l + 4 * c + b * 140 - 4 * p - 7 * s) / (2 * h)


def low_bound(u25):
    assert F("2.663") - u25 >= F(".042")
    score = verify(dict(table()), "2.849", ".01339869", ".264", ".03077")
    upper = max(F("2.663"), score)
    assert upper == F(948566793, 356125000)
    return upper


if __name__ == "__main__":
    print("Given U25 <= 2.621, T<=14:", low_bound(F("2.621")))
