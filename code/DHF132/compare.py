import math
from fractions import Fraction
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "7a31a6474c68133554d09f9bbf913c004b3cd2eb17ea8f6b6b25fab7284d5115",
    "disorder-reference.csv": "7d7b03010434f38a93439bdd69166f144101b0bb937e6f24b6e647339615b873"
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
    """Bound and antibound triplets at bond defects.
    Eqs. (2)–(4) p. 2, Eqs. (16), (17) and (20) p. 3.
    """
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    values, rows = {}, []
    require(len(data) == 14, "Defect settings")
    for size, count, d, leg, bands in data:
        require([v["q"] for v in bands] == [[0], [.5]], "Supercell edges")
        levels = []
        for p in bands:
            require(len(p["branches"]) == size, "Folded rung count")
            outliers = []
            for b in p["branches"]:
                require(b["multiplicity"] == 3, "Isotropic triplet")
                g, v = vector(b["energy"], 1, "Linear branch")
                close(g, 1, "Reference rung")
                if abs(v) > .125+1e-10:
                    outliers.append(v)
            levels.append(sorted(outliers, key=abs, reverse=True))
        expected = (1+int(count == 2 and abs(d) > .125)) if count else 2*int(leg > 0)
        for line in levels:
            require(len(line) == expected, "Isolated levels")
        for i, (x, y) in enumerate(zip(*levels)):
            center = (x+y)/2
            width = abs(x-y)
            weak = d == .0625
            require(width < ({16: 5e-6, 24: 2e-8} if weak else {16: 1e-9, 24: 1e-13})[size], "Image overlap")
            rows.append(dict(rungs=size, defects=count, rung_change=d, leg_change=leg,
                             band=i, periodic=x, antiperiodic=y, center=center, width=width))
            if i and count == 2:
                close(center, .325 if d > 0 else -.325, "Second parity branch", 1e-9)
            elif size == 24:
                if count:
                    values["Eq16" if count == 1 else "Eq20", str(d), 1] = center
                else:
                    values["Eq17", str(1 if center > 0 else -1), 1] = center
    write_csv("images.csv", rows)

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

def check_disorder():
    """Fig. 6. Count levels of the disordered first-order triplet band by inertia."""
    import json
    from fractions import Fraction
    import numpy as np

    with open("result.json") as f:
        data = json.load(f)["disorder"]

    def band(points):
        energies = [sum(p["branches"][0]["energy"]) for p in points]
        hi, center, lo = energies
        assert abs(hi+lo-2*center) < 1e-12
        return center, (hi-lo)/4

    clean, t = band(data[0])
    impurity, t1 = band(data[1])
    assert abs(t-t1) < 1e-12

    def counts(sites, edges):
        # Eliminate all but the last rung on the periodic chain. Each negative
        # pivot counts one eigenvalue below the corresponding bin boundary.
        x = edges[:, None]
        end = sites[-1]-x
        link, pivot = t, sites[0]-x
        count = np.zeros(pivot.shape, dtype=int)
        for v in sites[1:-1]:
            count += pivot < 0
            inv = 1/pivot
            end -= link*link*inv
            link = -t*link*inv
            pivot = v-x-t*t*inv
        end -= (t+link)**2/pivot
        assert np.isfinite(end).all()
        return count + (pivot < 0) + (end < 0)

    rng = np.random.default_rng(132)
    edges = np.arange(813, 901)/1000 + 1e-11
    samples = []
    for _ in range(32):
        ranks = np.argsort(rng.random((1000,64)), axis=0)
        sites = np.where(ranks < 100, impurity, clean)
        samples.append(np.diff(counts(sites, edges), axis=0))
    ensemble = np.hstack(samples)
    mean = ensemble.mean(axis=1)
    se = ensemble.std(axis=1, ddof=1)/np.sqrt(ensemble.shape[1])
    by_x = {(k+813.5)/1000: pair for k, pair in enumerate(zip(mean, se))}
    comparisons = []
    for row in read_csv("disorder-reference.csv"):
        value, error = by_x.pop(float(row["x"])) if row["x"] else (2*t, "")
        residual = value-float(Fraction(row["source"]))
        status = "ungraded"
        if row["tolerance"]:
            status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=float(value), residual=float(residual),
                                calculation_se=error, status=status))
    assert not by_x
    write_csv("disorder-comparison.csv", comparisons)


check_disorder()
