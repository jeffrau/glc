import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "73244d4c0a0305124beef1ebddb27cc6a0cf0e9e70babaec42a288a8e6809152",
    "strings-reference.csv": "cfb894f3b2c7da93a35c5805697078c7e3e75e2aa1e6cb6309db91642ac59898"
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

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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
    """Compare local correlations, flux energies and fermion-number probabilities."""
    import json
    import math
    from fractions import Fraction



    def multiply(a, b):
        # Matrix product for the measured coefficients at two fixed orders.
        result = {}
        by_row = {}
        for (i, j), v in b.items():
            by_row.setdefault(i, []).append((j, v))
        for (i, k), v in a.items():
            for j, w in by_row.get(k, []):
                result[i, j] = result.get((i, j), 0) + v*w
        return result


    def square(a, order):
        result = [{} for _ in range(order+1)]
        for i, left in enumerate(a):
            for j, right in enumerate(a[:order+1-i]):
                dest = result[i+j]
                for k, value in multiply(left, right).items():
                    dest[k] = dest.get(k, 0) + value
        return result


    def convolve(a, b):
        return [math.fsum(a[i]*b[n-i] for i in range(n+1)) for n in range(len(a))]


    def projector(tensor, order):
        # A one-site Pauli flip has unit amplitude. Undo the per-site normalization.
        n = len(tensor[0])
        require(len(tensor) == order+1, "tensor orders")
        series = []
        for block in tensor:
            require(len(block) == n and all(len(r) == n for r in block), "probe dimensions")
            require(all(abs(y) < 1e-13 for row in block for x, y in row), "real projector")
            series.append({(i, j): n*x for i, row in enumerate(block) for j, (x, y) in enumerate(row) if x})
        for power, (a, b) in enumerate(zip(series, square(series, order))):
            close(sum(v for (i, j), v in a.items() if i == j), n/2 if power == 0 else 0, "rank", 5e-10)
            for k in a.keys() | b.keys():
                close(a.get(k, 0), b.get(k, 0), "projector", 5e-10)
                close(a.get(k, 0), a.get(k[::-1], 0), "real symmetry", 5e-10)
        return series


    def weights(vacuum, final):
        # For each canonical fermion pair of excitation probability p, the squared
        # projector difference has four eigenvalues p. Compute the three power sums.
        order = len(vacuum)
        require(vacuum[0] == final[0], "common zero-order space")
        delta = [{k: a.get(k, 0)-b.get(k, 0) for k in a.keys() | b.keys()} for a, b in zip(vacuum, final)]
        def trace(a):
            return [math.fsum(v for (i, j), v in m.items() if i == j)/4 for m in a]

        d2 = square(delta, order)
        t = trace(d2)
        u = trace(square(d2, order))
        v6 = math.fsum(x*d2[2].get((j, i), 0) for (i, j), x in multiply(d2[2], d2[2]).items())/4
        # Elementary symmetric polynomials give the first three factorial moments.
        tt = convolve(t, t)
        e2 = [(x-y)/2 for x, y in zip(tt, u)]
        e3 = [0]*6+[(t[2]**3-3*t[2]*u[4]+2*v6)/6]
        four = [x-3*y for x, y in zip(e2, e3)]
        two = [x-2*y+3*z for x, y, z in zip(t, e2, e3)]
        zero = [int(n == 0)-x+y-z for n, (x, y, z) in enumerate(zip(t, e2, e3))]
        return {0: zero, 2: two, 4: four, 6: e3}


    def observables(data, x, y, radius=3, y_sign=1):
        sites = [(i, j) for i in range(-radius, radius+1) for j in range(-radius, radius+1)
                 if abs(i)+abs(j) <= radius]

        def block(name):
            raw = data[f"{x}_{y}_{name}"]
            require(len(raw[0]) == 2*len(sites), "patch size")
            return projector(raw, 5)

        def correlations(p):
            # C = -2P_ab with the sign of the corresponding hopping.
            a = 2*sites.index((0, 0))
            def bond(d):
                b = 2*sites.index(d)+1
                return [-2*c.get((a, b), 0) for c in p]

            cx, cy, cz = bond((1, 0)), [y_sign*v for v in bond((0, 1))], bond((0, 0))
            energy = [-0.5*cz[0]] + [-0.5*cz[n]-x*cx[n-1]-y*cy[n-1] for n in range(1, 5)]
            return cx, cy, cz, energy

        v = block("vacuum")
        free, full = correlations(v), correlations(block("full"))
        results = {op: weights(v, block(op)) for op in ["z", "y"]}
        return free, full, results


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    cases = [(1, 0), (0, 1), (1, 1), (1, 0.5), (0.5, 1), (0.75, 0.5)]
    require(len(data) == 4*len(cases), "all operations and ratios")
    probabilities, bonds, samples = [], [], {}
    for x, y in cases:
        free, full, results = observables(data, x, y)
        for sector, (cx, cy, cz, e) in zip(["vacuum", "full"], [free, full]):
            for n in range(5):
                # Local Hellmann-Feynman identity at Jz = 1/2.
                close(cz[n], 2*(n-1)*e[n], "strong bond derivative")
                if n:
                    close(x*cx[n-1]+y*cy[n-1], -n*e[n], "weak bond derivative")
                bonds.append(dict(x=x, y=y, sector=sector, power=n, Cxx=cx[n], Cyy=cy[n], Czz=cz[n], energy=e[n]))
            for c in (cx, cy):
                for v in c[::2]:
                    close(v, 0, "weak bond parity")
            for v in cz[1::2]:
                close(v, 0, "strong bond parity")
        cx, cy, cz, ef = free
        ev = full[-1]
        for n in (0, 2):
            close(ef[n], ev[n], "plaquette onset")
        sample = {"constant": [(a+b)/2 for a, b in zip(ef, ev)],
                  "plaquette": [(a-b)/2 for a, b in zip(ef, ev)], "Czz": cz,
                  "Cxx": cx, "Cyy": cy}
        for op, levels in results.items():
            for n in range(7):
                p = [levels[k][n] for k in (0, 2, 4, 6)]
                close(sum(p), int(n == 0), "weight sum")
                close(p[3], 0, "six fermions")
                if op == "z" or n < 6:
                    close(p[2], 0, "four-fermion onset")
                if n%2:
                    for value in p:
                        close(value, 0, "weight parity")
                probabilities.append(dict(x=x, y=y, operation=op, power=n, I0=p[0], I2=p[1], I4=p[2], I6=p[3]))
            for k in (2, 4):
                sample[f"I{k}{op}"] = levels[k]
        samples[x, y] = sample
    write_csv("weights.csv", probabilities)
    write_csv("bonds.csv", bonds)

    # Use the axes to isolate pure powers. Subtract them before resolving mixed terms.
    values = {}
    for model, powers in [("constant", [0, 2, 4]), ("Czz", [0, 2]), ("plaquette", [4]),
                          ("I2z", [2, 4, 6]), ("I2y", [2, 4, 6]), ("I4y", [6])]:
        for n in powers:
            def f(x, y):
                return samples[x, y][model][n]

            pure = f(1, 0)
            close(f(0, 1), pure, "exchanged axes")
            if model in ("plaquette", "I4y"):
                close(pure, 0, "absent pure monomial")
            else:
                values[model, "pure" if n else "one", n] = pure
            mixed = 0
            if n == 4 and model != "constant":
                mixed = values[model, "Jx2_Jy2", n] = f(1, 1)-2*pure
            if n == 6:
                # Two unequal ratios recover Jx^4 Jy^2 and Jx^2 Jy^4 separately.
                u = f(1, 0.5) - (1+1/64)*pure
                v = f(0.5, 1) - (1+1/64)*pure
                a, b = 16*(4*u-v)/15, 16*(4*v-u)/15
                close(a, b, "mixed axis exchange")
                mixed = values[model, "Jx4_Jy2_and_Jx2_Jy4", n] = (a+b)/2
            for x, y in cases:
                pred = pure*(x**n+y**n) if n else pure
                pred += mixed*x*x*y*y*(x*x+y*y if n == 6 else 1)
                close(f(x, y), pred, (model, x, y, n))
    weak = samples[1, 0]["Cxx"][1]
    for (x, y), sample in samples.items():
        close(sample["Cxx"][1], x*weak, "x bond")
        close(sample["Cyy"][1], y*weak, "y bond")
    values["Cxx_Cyy", "pure", 1] = weak

    references = read_csv("base-reference.csv")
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

def check_strings():
    """Excitation probability of the horizontal string through second order."""
    import json
    import math


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["strings"]

    lengths, slopes = [], []
    require(len(data) == 20, "two orientations, two ratios and five lengths")
    for m in [1, 2, 3, 4, 25]:
        n = 2*(2*m+1)
        for y in [1, 0.5]:
            before, after = (data[f"{m}_{y}_{s}"] for s in (1, -1))
            require(len(before) == len(after) == 2 and before[0] == after[0], "common bare space")
            for matrix in [before[1], after[1]]:
                require(len(matrix) == n and all(len(row) == n for row in matrix), "site probes")
            # Undo GLC's per-site normalization. Each pair contributes four
            # equal eigenvalues to the squared difference of the projectors.
            loss = math.fsum(abs(n*(complex(*a)-complex(*b)))**2
                             for r, t in zip(before[1], after[1]) for a, b in zip(r, t))/4
            slopes.append(-loss/(m*(1+y*y)))
            lengths.append(dict(flips=m, x=1, y=y, power=2, actual=-loss, eq17=-m*(1+y*y),
                                residual=m*(1+y*y)-loss))
    for slope in slopes:
        close(slope, slopes[0], "linear length and coupling dependence")
    write_csv("lengths.csv", lengths)

    values = {("P0", "per_flip_per_axis", 2): slopes[-1]}

    references = read_csv("strings-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("strings-comparison.csv", comparisons)


check_strings()
