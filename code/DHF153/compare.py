from fractions import Fraction
from hashlib import sha256
import csv
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "84606fd1f74978affcef8cbf453ce10850c3b784fe3c92f7f8537b83bc41a5f2",
    "multi-reference.csv": "4946aa746343df416162af1b4ca02bea66fecb2d78b526fa12d2b09b847d031e"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def gamma(r, a, b, n, signs=(1, 1, 1)):
    z = sum((complex(*h['coefficients'][n]) * math.prod((s ** d for s, d in zip(signs, h['delta']))) for h in r['hopping'] if (h['a'], h['b']) == (a, b)))
    if not math.isfinite(abs(z)) or abs(z.imag) > 1e-11:
        raise ValueError('Non-real Fourier coefficient at a real high-symmetry point')
    return z.real

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Local pairs above and below the continuum.
    Eqs. (1), (6)–(7), (32)–(38), (45)–(47), pp. 2–3, 6–8.
    """
    import json
    from fractions import Fraction

    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    values = {}
    for k, spin, anisotropy, bands, points in data:
        key = f"z{2 * k} S{Fraction(spin)} D{anisotropy}"
        order = 3 if spin == 1 and anisotropy > 0 else 2
        gamma = [1, 0, -1] if k < 3 else [1, 1 / 3, -1 / 3, -0.5]
        grid = [[v] * (1 if k == 1 else 2) for v in (0, 0.25, 0.5)]
        if k == 3:
            grid.append([1 / 3, -1 / 3])
        pairs = []
        for band, point, g, q in zip(bands, points, gamma, grid, strict=True):
            require(band["q"] == point["q"] == q and not point["cutoff_limited"], "Momentum and cutoff")
            one = vector(band["branches"][0]["energy"], order, "One spin flip")
            close(values.setdefault((key, "one", 0), one[0]), one[0], "One-body offset")
            close(one[1], g * values.setdefault((key, "one gamma", 1), one[1]), "One-body phase")
            for u in one[2:]:
                close(u, 0, "One-body truncation")
            poles = [p for shell in point["shells"] for p in shell["poles"]]
            pole = (min if anisotropy > 0 else max)(poles, key=lambda p: p["energy"][0])
            require(pole["status"] == ("bound" if anisotropy > 0 else "antibound"), "Side")
            require(pole["multiplicity"] == 1 and pole["cutoff_error"] < 1e-10, "Local pole")
            pair = vector(pole["energy"], order, "Two flips")
            close(values.setdefault((key, "pair", 0), pair[0]), pair[0], "Pair offset")
            close(pair[1], 0, "Local pair has no first-order transfer")
            pairs.append(pair)
        for n in range(2, order + 1):
            y = (pairs[0][n] - pairs[1][n]) / (1 - gamma[1])
            x = pairs[0][n] - y
            for g, p in zip(gamma, pairs):
                close(p[n], x + y * g, "Nearest-neighbor transfer")
            if n == 3 and k < 3:
                close(x, 0, "No triangle")
                close(y, 0, "No triangular transfer")
            else:
                values[key, "pair", n], values[key, "pair gamma", n] = x, y

    references = read_csv("base-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)

check_base()

def check_multi():
    import csv, json, math
    from fractions import Fraction

    with open("result.json") as f:
        data = json.load(f)["multi"]
    values = {}

    for spin,n,points in data:
        model = f"S{Fraction(spin)} n{n}"
        assert [p["q"] for p in points]==[[0],[.125],[.25],[.5]]
        bands = [p["branches"][0]["energy"] for p in points]
        for k in (0,2):
            values[model,"local",k] = bands[0][k]
            assert all(abs(e[k]-bands[0][k])<2e-13 for e in bands)
        # The fourth-order diagonal shift is independent of the hopping.
        center = (bands[0][n]+bands[-1][n])/2
        hop = (bands[0][n]-bands[-1][n])/2
        for p,e in zip(points,bands):
            assert abs(e[n]-center-hop*math.cos(2*math.pi*p["q"][0]))<2e-13
        values[model,"motion",n] = hop

    with open("multi-reference.csv",newline="") as f:
        refs = list(csv.DictReader(f))
    for row in refs:
        v = values.pop((row["model"],row["observable"],int(row["power"])))
        diff = v-float(Fraction(row["source"]))
        status = "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"
        row.update(actual=v,residual=diff,status=status)
    assert not values
    with open("multi-comparison.csv","w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=refs[0])
        w.writeheader()
        w.writerows(refs)

check_multi()
