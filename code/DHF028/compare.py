import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['factor', 'source'])
inventory = {
    "base-energy-references.csv": "a01d1345037ac89dcd5c2fa3c5c8c2d9a1e2a061f3b18a69c5f5688743148df2",
    "base-reference.csv": "d97b21dc602543ab25062f6bd95b75a7aaf0734fbac11a6d6ce952a4595e2d06",
    "bonds-reference.csv": "7863c11311590b7d0d04d27f057cb4dbbb1bd4ee6c8b611414181768b716f399",
    "triangles-reference.csv": "011b4c53691dff1fbd3293e68ad9edb8febb17049cb7efce54eaed691e9a0199"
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

import math, csv, json
from fractions import Fraction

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
    """DHF028. Extract the independent couplings in Eqs. (29)–(31)."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]
    references = read_csv("base-reference.csv")

    sizes = dict(free=3, reversed=3, full=6, alternating=3, stripes=6, offset=6)
    require(data.keys() == sizes.keys(), "six flux configurations")
    energy = {}
    for name, size in sizes.items():
        require(len(data[name]) == size, name)
        # Only the same-cell diagonal survives the Brillouin-zone average.
        # Remove the field shift, then take half the trace per dimer.
        for row in data[name]:
            vector(row, 8, name)
            require(abs(row[0]-3) < 2e-12, (name, "isolated dimer"))
        e = [math.fsum(c)/(2*size) for c in zip(*data[name])]
        e[0] -= 2
        require(max(map(abs, e[1::2])) < 2e-10, (name, "odd order"))
        energy[name] = e

    rows, values = [], {}
    for n in range(0, 9, 2):
        free, reverse, full, alt, stripes, offset = [energy[k][n] for k in sizes]
        require(abs(free-reverse) < 2e-10, ("time reversal", n))
        constant = (free+full)/2
        # Three dimers per dodecagon. Remove its sign from each energy.
        u, a, s, o = [3*w*(constant-e) for w, e in [(1, free), (-1, alt), (-1, stripes), (1, offset)]]
        # The sums of triangle-sign products at separations 1,2,3 are
        # (6,6,3), (-6,6,-3), (2,-2,-3) and (-2,-2,3), respectively.
        near = (u-a+s-o)/16
        second = (u+a-s-o)/16
        opposite = ((u-a)/2-6*near)/3
        hexagon = (u+a)/2-6*second
        if n < 6:
            require(abs(hexagon) < 2e-10, ("hexagon onset", n))
        else:
            values["dimer", "hexagon", n] = hexagon
        if n < 8:
            require(max(map(abs, (near, second, opposite))) < 2e-10, ("triangle onset", n))
        else:
            require(max(near, second, opposite)-min(near, second, opposite) < 2e-10,
                    "triangle separations give different couplings")
            values["dimer", "triplet", n] = near
        values["dimer", "constant", n] = constant
        rows.append(dict(power=n, free=free, reversed=reverse, full=full, alternating=alt,
                         stripes=stripes, offset=offset, constant=constant, hexagon=hexagon,
                         pair_1=near, pair_2=second, pair_3=opposite))
    write_csv("couplings.csv", rows)

    # Eqs. (34)–(35) give the same sector energies for arbitrary J′.
    checks = []
    for r in read_csv("base-energy-references.csv"):
        n = int(r["power"])
        ref = float(Fraction(r["factor"])*Fraction(1, 2)**(1-n))
        v = energy[r["model"]][n]
        require(abs(v-ref) < 2e-10, r)
        checks.append(dict(**r, source=ref, actual=v, residual=v-ref))
    require(len(checks) == 10, "two published energies")
    write_csv("energies.csv", checks)

    assert len(values) == len(references)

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

def check_bonds():
    """DHF028. Local derivatives on strong and weak bonds, Eqs. (32)–(33)."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["bonds"]

    require(len(data) == 20, "five bonds and four shifts")
    rows, samples = [], {}
    for link, row, flux in [("14", 0, 0), ("25", 0, -2), ("25", 1, 2), ("31", 0, 1), ("31", 1, -1)]:
        weak = link == "31"
        def trace(step):
            diag = data[f"{link}_{row}_{step}"]
            require(len(diag) == 6, link)
            for v in diag:
                vector(v, 6, link)
            # Change only one bond per cell. The constant field shift cancels.
            return [math.fsum(c)/2 for c in zip(*diag)]

        slopes = []
        for h in (0.001, 0.002):
            slopes.append([(m-p)/(2*h) for m, p in zip(trace(-h), trace(h))])
        for n, (fine, coarse) in enumerate(zip(*slopes)):
            value = (4*fine-coarse)/3
            if n%2 or (weak and n == 0):
                require(abs(value) < 1e-8, (link, row, n))
                continue
            # On a weak bond we varied λ(1+step), so dE/dstep has an extra λ.
            power = n-int(weak)
            samples[flux, power] = value
            rows.append(dict(bond=link, row=row, flux_sum=flux, power=power,
                             small_step=fine, large_step=coarse, actual=value))
    write_csv("derivatives.csv", rows)

    values = {}
    for n in (0, 2, 4, 6):
        middle = samples[0, n]
        require(abs((samples[2, n]+samples[-2, n])/2-middle) < 1e-8, ("linear flux", n))
        slope = (samples[2, n]-samples[-2, n])/4
        values["strong", "constant", n] = middle
        if n == 6:
            values["strong", "per_flux", n] = slope
        else:
            require(abs(slope) < 1e-8, ("strong onset", n))
    for n in (1, 3, 5):
        values["weak", "constant", n] = (samples[1, n]+samples[-1, n])/2
        slope = (samples[1, n]-samples[-1, n])/2
        if n == 5:
            values["weak", "per_flux", n] = slope
        else:
            require(abs(slope) < 1e-8, ("weak onset", n))

    references = read_csv("bonds-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("bonds-comparison.csv", comparisons)


check_bonds()

def check_triangles():
    """DHF028. Test the induced chiral hopping and the gap in Eqs. (48)–(49)."""
    import json
    from fractions import Fraction
    from math import sqrt


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["triangles"]

    require(len(data) == 4, "two levels for both triangle orientations")
    bands, terms, values = [], [], {}
    for sign in [1, -1]:
        for level in [1, 2]:
            result = data[f"{sign}_{level}"]
            hops = {(a, b, x, y): [complex(*z) for z in c]
                    for a, b, (x, y, _), c in result["hopping"]}
            require(len(hops) == len(result["hopping"]) == 20, (sign, level))
            for (a, b, x, y), c in hops.items():
                require(len(c) == 3 and all(abs(z-hops[b, a, -x, -y][n].conjugate()) < 2e-12
                                            for n, z in enumerate(c)), "Hermitian hopping")
            # Half the same-cell trace per triangle of the band below the
            # central mode gives the constant of the effective Hamiltonian.
            if level == 1:
                for n in range(3):
                    value = sum(hops[i, i, 0, 0][n].real for i in range(2))/4
                    if n == 0:
                        value -= 2
                    if n == 1:
                        require(abs(value) < 2e-12, "no linear constant")
                    elif sign == 1:
                        values["triangle", "constant", n] = value
                    else:
                        require(abs(values["triangle", "constant", n]-value) < 2e-12, n)
                continue

            # Cyclic x-z, z-y and y-x paths on the first sublattice. Reversing
            # the triangle flux or changing sublattice reverses the sign.
            for a in (0, 1):
                for x, y in [(-1, 0), (0, 1), (1, -1)]:
                    t = hops[a, a, x, y][2]
                    require(abs(t.real) < 2e-12, "chiral hopping is imaginary")
                    k = t.imag*sign*(-1)**a/(2*sqrt(3))
                    terms.append(dict(flux=sign, sublattice=a, dx=x, dy=y,
                                      imaginary=t.imag, coefficient_over_sqrt3=k))
            points = result["bands"]
            require(len(points) == 3, "Γ and both valleys")
            for point, q in zip(points, [[0, 0], [1/3, -1/3], [-1/3, 1/3]]):
                require(point["known_order"] == 2 and point["q"] == q, "momentum")
                branch = point["branches"]
                order = 1 if q == [0, 0] else 2
                require(len(branch) == 2 and all(b["multiplicity"] == 1 and b["splitting_order"] == order
                                                 for b in branch), ("splitting", q))
                lo, hi = [vector(b["energy"], 2, q) for b in branch]
                for n in range(3):
                    center = 4 if n == 0 else 0
                    require(abs(lo[n]+hi[n]-2*center) < 2e-12, ("band center", q, n))
                    half = (hi[n]-lo[n])/2
                    if n != order:
                        require(abs(half) < 2e-12, (q, n))
                    bands.append(dict(flux=sign, q1=q[0], q2=q[1], power=n,
                                      lower=lo[n]-center, upper=hi[n]-center, half_width=half))
                # At Γ three equal bonds yield a half splitting of 6 |J_eff|.
                # At a Dirac point the positive Majorana energy is the gap.
                if order == 1:
                    key = ("triangle", "nearest", 1)
                    val = (lo[1]-hi[1])/12
                else:
                    key = ("triangle", "gap", 2)
                    val = hi[2]
                require(abs(values.setdefault(key, val)-val) < 2e-12, (key, q, sign))
    estimates = [row["coefficient_over_sqrt3"] for row in terms]
    require(max(estimates)-min(estimates) < 2e-12, "orientation or flux dependence")
    values["triangle", "chiral_over_sqrt3", 2] = estimates[0]
    write_csv("branches.csv", bands)
    write_csv("chirality.csv", terms)

    references = read_csv("triangles-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("triangles-comparison.csv", comparisons)


check_triangles()
