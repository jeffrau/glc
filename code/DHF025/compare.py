import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-correlation-references.csv": "c3a64c9cea0956edd423e91d1feaec01c72babb003e435126d9417951d743e73",
    "base-reference.csv": "0217ef8a2f3558f214af1d79d2907e034f34f20ad33bf52bcb81c54e589da5dc",
    "chains-reference.csv": "4056fd5bf464ec6e935681c72bc3e1c2816b664e792d5c890748b788d40c22c4",
    "chains-weight-references.csv": "0d260af7a67a440f8a1b6704b6cf7a2cae9ddd6692641022310d397d33a9863c",
    "strings-eq65.csv": "a47ba9e7df1bbd80a1be0d183479303e5544eadd22f808fe44d8ea3d3be660da",
    "strings-reference.csv": "94b2b05b83db754e885391019245bfa134be9efc9abfa2a69eff53ceec52d120"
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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """DHF025. Trace the lower one-particle bands using Eqs. (41), (46) and Appendix F."""
    import json
    import math
    from collections import defaultdict
    from fractions import Fraction



    def check_spectrum(name, hops, size):
        # In any gauge the cell average of the sum of squared negative bands,
        # per z dimer, is (2Jz)^2 + (2Jx)^2 + (2Jy)^2. For zero flux the full
        # squared dispersion is known in every Fourier component, Eq. (40).
        norm = [0.0]*11
        for (a, b, x, y), c in hops.items():
            reverse = hops[b, a, -x, -y]
            require(max(abs(u-v) for u, v in zip(c, reverse)) < 2e-13, (name, "reversal", a, b, x, y))
            for n in range(11):
                norm[n] += sum(c[m]*reverse[n-m] for m in range(n+1))
        for n, v in enumerate(norm):
            require(abs(v/size-{0: 1, 2: 8}.get(n, 0)) < 2e-9, (name, "band norm", n, v))
        if name != "free":
            return
        square = defaultdict(float)
        for (_, _, x, y), c in hops.items():
            for (_, _, u, v), d in hops.items():
                for m, s in enumerate(c):
                    if s:
                        for n, t in enumerate(d[:11-m]):
                            if t:
                                square[x+u, y+v, m+n] += s*t
        exact = {(0, 0, 0): 1, (0, 0, 2): 8, (1, -1, 2): 4, (-1, 1, 2): 4,
                 (1, 0, 1): 2, (-1, 0, 1): 2, (0, 1, 1): 2, (0, -1, 1): 2}
        for k in square.keys() | exact.keys():
            require(abs(square[k]-exact.get(k, 0)) < 2e-9, ("Eq. 40", k, square[k]))


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]
    references = read_csv("base-reference.csv")

    sizes = {"free": 1, "full": 2, "rows": 4, "bands": 4}
    require(data.keys() == sizes.keys(), "four flux patterns")
    entries, values = [], {}
    for name, size in sizes.items():
        hops = {}
        for a, b, (x, y, z), c in data[name]:
            require(0 <= a < size and 0 <= b < size and z == 0 and (a, b, x, y) not in hops, name)
            hops[a, b, x, y] = vector(c, 10, name)
        local = [hops[i, i, 0, 0] for i in range(size)]
        for c in local:
            require(c[0] == 3, "isolated dimer")
            c[0] -= 4  # Undo the uniform shift on each single spin flip.
        check_spectrum(name, hops, size)
        # Only the zero translation contributes to the Brillouin-zone
        # average. The Majorana energy is half the occupied-band trace.
        for n in range(11):
            trace = math.fsum(c[n] for c in local)
            energy = trace/(2*size)
            if n%2:
                require(abs(energy) < 2e-10, (name, "odd power", n))
            else:
                values[name, "energy", n] = energy
            entries.append(dict(model=name, power=n, dimers=size, trace=trace, per_dimer=energy))
    write_csv("energies.csv", entries)

    # Eq. (56). At equal Jx and Jy either transverse derivative gives half
    # the common derivative. The Jz derivative follows from homogeneity.
    checks = []
    for r in read_csv("base-correlation-references.csv"):
        n = int(r["power"])
        name = r["model"]
        if r["observable"] == "Czz":
            value = 2*(n-1)*values[name, "energy", n]
        else:
            require(r["observable"] == "Cxx", r)
            value = -(n+1)*values[name, "energy", n+1]/2
        delta = value-float(Fraction(r["source"]))
        require(abs(delta) < 2e-10, r)
        checks.append(dict(**r, actual=value, residual=delta))
    require(len(checks) == 14, "Eqs. 57–60")
    write_csv("correlations.csv", checks)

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

def check_chains():
    """Check both axes, dimer hoppings and pure powers of the spectral weights."""
    import json
    from fractions import Fraction



    def product(a, b):
        return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(11)]


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["chains"]
    references = read_csv("chains-reference.csv")

    series = {k: list(map(Fraction, v)) for k, v in data.items() if k != "hopping"}
    hops = {int(k): list(map(Fraction, v)) for k, v in data["hopping"].items()}
    require(set(hops) == set(range(-10, 11)), "displacements")
    require(all(len(v) == 11 for v in [*series.values(), *hops.values()]), "order ten")
    for op in ("energy", "strong", "weak", "moment"):
        require(series["x_"+op] == series["y_"+op], (op, "axis exchange"))
    energy = series["x_energy"]
    require(energy == series["dimer_energy"], "spin and dimer energies")
    for n, e in enumerate(energy):
        require(not (n%2 and e), ("energy parity", n))
        require(series["x_strong"][n] == 2*(n-1)*e, ("zz derivative", n))
        if n:
            require(series["x_weak"][n-1] == -n*e, ("xx derivative", n))
        require(sum(v[n] for v in hops.values()) == {0: 1, 1: -2}.get(n, 0), ("Eq. 42", n))
        for d, v in hops.items():
            require(v[n] == hops[-d][n], ("reversal", d, n))
            if abs(d) > n or (n-d)%2:
                require(v[n] == 0, ("range or parity", d, n))

    # Eq. (40) on a chain, in the gauge with the minimum at k = 0.
    # Check all displacements, including harmonics beyond Appendix D.
    expected = {(0, 0): 1, (1, 1): -2, (-1, 1): -2, (0, 2): 4}
    for d in range(-10, 11):
        terms = [product(c, hops[d-i]) for i, c in hops.items() if d-i in hops]
        for n, v in enumerate(map(sum, zip(*terms))):
            require(v == expected.get((d, n), 0), ("Eq. 40", d, n))
    require(all(v == 0 for v in series["x_moment"][1::2]), "even moment")
    require(all(v == 0 for v in series["x_weak"][::2]), "odd weak bond")

    # A single Z connects two degenerate vacuum sectors. Its squared matrix
    # element equals the square of the ordered moment in a fixed spin branch.
    weight = product(series["x_moment"], series["x_moment"])
    observables = {"energy": energy, "Czz": series["x_strong"], "Cxx": series["x_weak"],
                   "I0z": weight, "mu": hops[0]}
    # Eq. (D1) has an explicit minus sign in front of each path amplitude.
    for d in range(1, 5):
        observables[f"D{d}"] = [-v for v in hops[d]]
    records = []
    values = {}
    for r in references:
        n = int(r["power"])
        value = observables[r["observable"]][n]
        require(value == Fraction(r["source"]), (r, value))
        records.append(dict(**r, actual=value, residual=value-Fraction(r["source"])))
        values[r["model"], r["observable"], n] = value
    write_csv("fractions.csv", records)

    # Additional identities follow from the same vacuum weight. Different
    # insertions in the Fig. 23 string act on independent chains on either axis.
    powers = {1: weight}
    for m in range(2, 5):
        powers[m] = product(powers[m-1], weight)
    # Eq. (67) gives B = -log I0z on an axis. Terms above cubic start at order 8.
    loss = [1-weight[0]]+[-v for v in weight[1:]]
    square = product(loss, loss)
    cube = product(square, loss)
    checks = []
    for r in read_csv("chains-weight-references.csv"):
        n = int(r["power"])
        if r["observable"] == "I2z":
            v = loss[n]
        elif r["observable"] == "P":
            v = powers[int(r["length"])][n]
        else:
            require(r["observable"] == "B", r)
            v = loss[n]+square[n]/2+cube[n]/3
        require(v == Fraction(r["source"]), (r, v))
        checks.append(dict(**r, actual=v, residual=v-Fraction(r["source"])))
    require(len(checks) == 15, "spectral identities")
    write_csv("weights.csv", checks)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = Fraction(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("chains-comparison.csv", comparisons)


check_chains()

def check_strings():
    """Vacuum probabilities of two-dimensional spin strings, Eqs. (63)–(67)."""
    import json
    import math
    from fractions import Fraction



    def log_probability(initial, final):
        # log P = Tr log(1 - D²) / 4, with D the difference of the measured
        # projectors. Undo the normalization per physical site at q = 0.
        n = len(initial[0])
        require(len(initial) == len(final) == 6 and final[0] == initial[0], "common dimer space")
        require(n == 92, "46 dimers")
        d = []
        for a, b in zip(initial, final):
            require(all(len(r) == n for r in a+b) and len(a) == len(b) == n, "site probes")
            block = {(i, j): n*(complex(*v)-complex(*w)) for i, (ra, rb) in enumerate(zip(a, b))
                     for j, (v, w) in enumerate(zip(ra, rb)) if v != w}
            for (i, j), x in block.items():
                close(x.imag, 0, "real hopping")
                close(abs(x-block.get((j, i), 0)), 0, "symmetric tensor")
            d.append({k: z.real for k, z in block.items()})

        def inner(a, b):
            return math.fsum(x*b.get(k, 0) for k, x in a.items())

        # D² is needed as a matrix through fourth order. Higher terms
        # enter only the trace and can be evaluated by inner products.
        square = [{} for _ in range(5)]
        for i in range(1, 4):
            for j in range(1, 5-i):
                dest = square[i+j]
                for (s, k), x in d[i].items():
                    for t in range(n):
                        if (k, t) in d[j]:
                            dest[s, t] = dest.get((s, t), 0) + x*d[j][k, t]
        tr6 = math.fsum(x*square[2].get((j, k), 0)*square[2].get((k, i), 0)
                        for (i, j), x in square[2].items() for k in range(n))
        log_p = [0, 0]
        for power in range(2, 7):
            tr2 = math.fsum(inner(d[i], d[power-i]) for i in range(1, power))
            tr4 = math.fsum(inner(square[i], square[power-i]) for i in range(2, power-1))
            log_p.append(-(tr2+tr4/2+(tr6/3 if power == 6 else 0))/4)
        for x in log_p[1::2]:
            close(x, 0, "even powers")
        return log_p[2], log_p[4], log_p[6]


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["strings"]
    references = read_csv("strings-reference.csv")

    require(len(data) == 10, "two coupling ratios and five lengths")
    table = read_csv("strings-eq65.csv")
    require(len(table) == 16, "probability references")
    rows, logs, values = [], {}, {}
    for y in [1, 0.5]:
        for m in range(1, 5):
            a, b, c = logs[m, y] = log_probability(data[f"{y}_0"], data[f"{y}_{m}"])
            p = {0: 1, 2: a, 4: b+a*a/2, 6: c+a*b+a**3/6}
            for row in table:
                if int(row["length"]) != m:
                    continue
                n = int(row["power"])
                pure, mix = (float(Fraction(row[k])) for k in ["pure", "mixed"])
                ref = pure*(1+y**n if n else 1) + mix*(y*y if n == 4 else y*y+y**4)
                close(p[n], ref, ("Eq. 65", y, m, n), 2e-11)
                rows.append(dict(y=y, length=m, power=n, actual=p[n], eq65=ref, residual=p[n]-ref))
    write_csv("probabilities.csv", rows)

    # Fit log P = A - m B using m = 1,2. Lengths three and four test linearity.
    coeffs = []
    for j, n in enumerate((2, 4, 6)):
        for name in ("A", "B"):
            amplitude = {}
            for y in (1, 0.5):
                b = logs[1, y][j]-logs[2, y][j]
                a = logs[1, y][j]+b
                for m in (3, 4):
                    close(logs[m, y][j], a-m*b, ("linearity", y, m, n))
                amplitude[y] = a if name == "A" else b
            # A pure term multiplies (1+y^n), a mixed term multiplies
            # y² at fourth order and y²+y⁴ at sixth order.
            if n == 2:
                pure, mixed = amplitude[1]/2, 0
                close(amplitude[0.5], 1.25*pure, "quadratic scaling")
            else:
                r = 1+0.5**n
                s = 0.25 if n == 4 else 0.3125
                t = 1 if n == 4 else 2
                mixed = (r*amplitude[1]-2*amplitude[0.5])/(r*t-2*s)
                pure = (amplitude[1]-t*mixed)/2
                values["log_P", name+"_mixed", n] = mixed
            close(pure, 0 if name == "A" else [1, 2, 16/3][j], ("axis", name, n))
            coeffs.append(dict(term=name, power=n, pure=pure, mixed=mixed, equal=amplitude[1], half=amplitude[0.5]))
    write_csv("logarithms.csv", coeffs)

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
