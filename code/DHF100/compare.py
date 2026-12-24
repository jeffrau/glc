import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "e34620e340f93d118f04168485d052dc428a9ce98221d79b832bd55a999ab69e",
    "dimers-reference.csv": "ab1dddb70e9b380b835d055373a1eb8da3e0dc2d8f271efea280f2bc824bccab",
    "dispersion-reference.csv": "c0ef054038b8be7bb7df2f0ae0bcb7794808fac3870d1ec7f35505c151b92805"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r['hopping']:
        if h['a'] == h['b'] == flavor:
            d = h['delta'][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h['coefficients'][n]
                close(y, 0, 'imaginary hopping')
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def ladder_value(result, obs, n, *, per_cell=False, alternating=False):
    if obs == 'energy':
        return result['series']['energy_per_cell' if per_cell else 'energy_per_site']['coefficients'][n]
    if obs.startswith('dispersion '):
        return hopping_sum(result, n, harmonic=int(obs.split()[1]))
    require(obs in ('gap', 'boundary'), obs)
    return hopping_sum(result, n, staggered=(obs == 'gap') != alternating)

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Eqs. (6), (8) and (9).
    Use energy per rung and combine ±d for each cosine.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    orders = {'rung_y0_5': 13}
    require(set(data) == set(orders), "Missing or unexpected calculations")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
    values = {}
    for key in keys:
        model, obs, n = key
        values[key] = ladder_value(data["rung_y0_5"], obs, n, per_cell=True)

    assert len(references)

    comparisons = []
    for row in references:
        actual = float(values[row["model"], row["observable"], int(row["power"])])
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_dispersion():
    """Four-leg energies and both triplet dispersions, Eqs. (22)–(24)."""
    import json
    import math


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["dispersion"]

    require(set(data) == {"odd", "even", "joint", "bands"}, "triplet controls")
    values, norms, harmonics = {}, [], []
    for parity, first in [("odd", 1), ("even", 4)]:
        r = data[parity]
        levels = [f["local_level"] for f in r["excitation_flavors"]]
        require(levels == [first, first+1, first+2] and r["computed_order"] == 2, parity)
        for hop in r["hopping"]:
            if hop["a"] != hop["b"]:
                for x, y in hop["coefficients"]:
                    close(math.hypot(x, y), 0, "no mixing within triplet")
        for n in range(3):
            site = r["series"]["energy_per_site"]["coefficients"][n]
            rung = r["series"]["energy_per_cell"]["coefficients"][n]
            close(4*site, rung, "four spins per cell")
            close(site, data["odd"]["series"]["energy_per_site"]["coefficients"][n], parity)
            if n == 1:
                close(site, 0, "linear energy")
            elif parity == "odd":
                # The left side of (22) is Eg/(4L). Keep the per-rung control separate.
                rhs = -(3+2*math.sqrt(3))/4 if n == 0 else -(16+3*math.sqrt(3))/24
                values["open4", "energy_per_spin", n] = site
                norms.append(dict(power=n, printed=rhs, per_spin=site, per_rung=rung,
                                  residual_per_spin=site-rhs, residual_per_rung=rung-rhs))
            for k in range(3):
                # Both signed translations contribute to a single cosine amplitude.
                x = hopping_sum(r, n, harmonic=k)
                for i in (1, 2):
                    close(hopping_sum(r, n, harmonic=k, flavor=i), x, (parity, n, k))
                if k > n or (n == 1 and k == 0):
                    close(x, 0, (parity, n, k))
                else:
                    values["open4", f"{parity} cos{k}", n] = x
                    harmonics.append(dict(parity=parity, power=n, harmonic=k, coefficient=x))
    # This control uses the production eigenbranches of the joint nine-flavor problem.
    # Compare their Fourier coefficients with the separately retained triplets.
    joint = data["joint"]
    # Eq. (21) for equal rung bonds. Check every level including multiplicities.
    expected = ([-(3+2*math.sqrt(3))/4] + [-0.25-math.sqrt(2)/2]*3 + [-0.25]*3
                + [-(3-2*math.sqrt(3))/4] + [-0.25+math.sqrt(2)/2]*3 + [0.75]*5)
    for observed, exact in zip(joint["local_frames"][0]["levels"], expected, strict=True):
        close(observed, exact, "four-site rung spectrum")
    bands = data["bands"]
    require([point["q"][0] for point in bands] == [0, 0.25, 0.5], "band momenta")
    require([f["local_level"] for f in joint["excitation_flavors"]] ==
            [1, 2, 3, 4, 5, 6, 8, 9, 10], "three complete multiplets")
    for point in bands:
        require([b["multiplicity"] for b in point["branches"]] == [3, 3, 3], "triplet degeneracies")
    for i, parity in enumerate(["odd", "even"]):
        for n in range(3):
            u, v, w = (p["branches"][i]["energy"][n] for p in bands)
            for k, coeff in enumerate([(u+2*v+w)/4, (u-w)/2, (u-2*v+w)/4]):
                close(coeff, hopping_sum(data[parity], n, harmonic=k), (parity, n, k))

    # In the joint basis the first-order coupling B cos(k) between the odd triplets
    # shifts both the constant and cos(2k) by -|B|^2/(2*spacing) at second order.
    low, _, high = bands[0]["branches"]
    spacing = high["energy"][0] - low["energy"][0]
    close(spacing, math.sqrt(2), "odd triplet separation")
    norm2 = 0
    for j in range(6, 9):
        coupling = sum(complex(*h["coefficients"][1]) for h in joint["hopping"]
                       if h["a"] == 0 and h["b"] == j and abs(h["delta"][0]) == 1)
        norm2 += abs(coupling)**2
    close(norm2, 1/6, "odd mixing strength")
    mixing = []
    for k in range(3):
        diagonal = hopping_sum(joint, 2, harmonic=k, flavor=0)
        physical = values["open4", f"odd cos{k}", 2]
        shift = -norm2/(2*spacing) if k != 1 else 0
        close(physical-diagonal, shift, ("mixing", k))
        mixing.append(dict(harmonic=k, diagonal=diagonal, spacing=spacing, coupling_squared=norm2,
                           shift=shift, physical=physical))
    write_csv("mixing.csv", mixing)
    write_csv("normalization.csv", norms)
    write_csv("harmonics.csv", harmonics)

    references = read_csv("dispersion-reference.csv")
    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("dispersion-comparison.csv", comparisons)


check_dispersion()

def check_dimers():
    """Two weakly coupled ladders. Separate the mean and half the even–odd splitting."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["dimers"]
    references = read_csv("dimers-reference.csv")

    refs = {(r["model"], r["observable"], int(r["power"])) for r in references}
    nodes = [-1, 0, 1]
    require(len(data) == 4, "four central bond strengths")
    values, rows, samples = {}, [], {}
    for ratio in nodes + [0.5]:
        r = data[str(ratio)]
        require(r["computed_order"] == 2 and len(r["excitation_flavors"]) == 6, ratio)
        for hop in r["hopping"]:
            for x, y in hop["coefficients"]:
                close(y, 0, "real hopping")
                if hop["a"] % 3 != hop["b"] % 3:
                    close(x, 0, "conserved spin projection")

        for n in range(3):
            samples[ratio, "energy_per_rung", n, 0] = r["series"]["energy_per_cell"]["coefficients"][n]
            for k in range(3):
                def harmonic(i, j):
                    return math.fsum(h["coefficients"][n][0] for h in r["hopping"]
                                     if h["a"] == i and h["b"] == j and abs(h["delta"][0]) == k)

                # Reflection leaves the diagonal A and off-diagonal B identical on either side.
                mean, half = harmonic(0, 0), harmonic(0, 3)
                for i in range(6):
                    close(harmonic(i, i), mean, "equivalent dimers and spin projections")
                    close(harmonic(i, (i+3) % 6), half, "symmetric inter-dimer hopping")
                samples[ratio, "mean", n, k] = mean
                samples[ratio, "half_splitting", n, k] = half
                rows.append(dict(ratio=ratio, power=n, harmonic=k, odd=mean-half, even=mean+half))

    for ratio, obs, n, k in samples:
        if ratio != 0:
            continue
        poly = interpolate(nodes, [samples[d, obs, n, k] for d in nodes])
        close(sum(x*0.5**i for i, x in enumerate(poly)), samples[0.5, obs, n, k], "holdout")
        for i, x in enumerate(poly):
            key = "two_ladders", f"{obs} central^{i} cos{k}", n
            if key in refs:
                values[key] = float(x)
            else:
                close(float(x), 0, key)
    write_csv("branches.csv", rows)

    assert len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("dimers-comparison.csv", comparisons)


check_dimers()
