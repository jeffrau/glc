import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "9444c98d325b1234959ada35ee845e6503eee97c5198ccc8aca26cf05552746b",
    "vortices-figure2.csv": "429a49fd126e6eaaa494d9b21958649f610a83d35e37e29276974a6a7521db66",
    "vortices-reference.csv": "b8388ab8ab40d109624977c1acda419dffbcc65aaaa4e9b1cc690fb6069072c4"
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
    """Recover the plaquette couplings, dispersion and local response in DHF026."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    require(len(data) == 16, "eight sector energies and eight bond shifts")

    def trace(flux, y, d=0):
        raw = data[f"{flux}_{y}_{d}"]["diagonal"]
        size = {"free": 1, "full": 2, "rows": 4, "bands": 4}[flux]
        require(len(raw) == size, flux)
        for c in raw:
            vector(c, 4 if d else 6, flux)
        # Half the total lower-band trace. Remove the common field shift.
        t = [math.fsum(col)/2 for col in zip(*raw)]
        t[0] -= 5*size/2
        require(max(map(abs, t[1::2])) < 1e-10, flux)
        return t


    sectors, points, response = [], [], []
    plaquette, pair_x, pair_y, pure = {}, {}, {}, {}
    for y in [1, 0.5]:
        f, u, r, b = [[v/size for v in trace(name, y)]
                      for name, size in [("free", 1), ("full", 2), ("rows", 4), ("bands", 4)]]
        # Order six is the last order with just a constant, one plaquette and
        # adjacent pairs. The four flux patterns resolve those four terms.
        for n in range(0, 7, 2):
            mean = (f[n]+u[n])/2
            e = (r[n]+mean)/2
            c = (u[n]-f[n])/2
            xpair = (r[n]-b[n])/2
            ypair = (b[n]-mean)/2
            ref = {0: -0.5, 2: -(1+y*y)/2, 4: -(1+y**4)/8, 6: -(1+y**6)/8}[n]
            require(abs(e-ref) < 2e-10, ("Eq. 11", n, y))
            if n < 6:
                require(abs(xpair)+abs(ypair) < 2e-10, ("pair onset", n))
            if n < 4:
                require(abs(c) < 2e-10, ("plaquette onset", n))
            sectors.append(dict(Jy_over_Jx=y, power=n, free=f[n], full=u[n], rows=r[n], bands=b[n],
                                constant=e, eq11=ref, plaquette=c, pair_x=xpair, pair_y=ypair))
            plaquette[y, n], pair_x[y, n], pair_y[y, n] = c, xpair, ypair
        # In this gauge the positive particle energy is 5 minus the lower band.
        bands = data[f"free_{y}_0"]["bands"]
        shifts = {}
        for q, c in bands:
            v = [-a for a in vector(c, 6, q)]
            v[0] += 5
            tx, ty = (2*math.pi*t for t in q)
            expected = [1, -2*(math.cos(tx)+y*math.cos(ty)), 2*(math.sin(tx)+y*math.sin(ty))**2]
            for n, ref in enumerate(expected):
                require(abs(v[n]-ref) < 2e-10, ("Eq. 15", q, n))
                points.append(dict(Jy_over_Jx=y, qx=q[0], qy=q[1], power=n, actual=v[n], eq15=ref))
            shifts[tuple(q)] = v
        require(len(shifts) == len(bands) == 5, "five momenta")
        plus, minus = shifts[0.25, 0.25][2], shifts[0.25, -0.25][2]
        pure[y] = (plus+minus)/2
        require(abs((plus-minus)/2/y-4) < 2e-10, "mixed sine harmonic")

    # Values at y=1 and y=1/2 separate y² from y⁴.

    def separate(one, half):
        quartic = (one-4*half)/0.75
        return one-quartic, quartic


    values = {}
    for row in sectors:
        if row["Jy_over_Jx"] == 1:
            values["flux", "constant", row["power"]] = row["constant"]
    values["band", "constant", 0] = 5 - data["free_1_0"]["bands"][0][1][0]
    values["flux", "Jx2_Jy2", 4] = plaquette[1, 4]
    require(abs(plaquette[1, 4]-4*plaquette[0.5, 4]) < 2e-10, "plaquette scaling")
    for name, table in [("flux", plaquette), ("pair_x", pair_x), ("pair_y", pair_y)]:
        x, y = separate(table[1, 6], table[0.5, 6])
        if name != "pair_y":
            values[name, "Jx4_Jy2", 6] = x
        else:
            require(abs(x) < 2e-10, name)
        if name != "pair_x":
            values[name, "Jx2_Jy4", 6] = y
        else:
            require(abs(y) < 2e-10, name)

    # shifts here are the y=1/2 data. The sum isolates the x harmonic.
    values["band", "cos_x", 1] = (shifts[0, 0][1]+shifts[0, 0.5][1])/2
    values["band", "cos_y", 1] = shifts[0, 0][1]+shifts[0.5, 0][1]
    values["band", "sin2_y", 2] = (pure[1]-pure[0.5])/0.75
    values["band", "sin2_x", 2] = pure[1]-values["band", "sin2_y", 2]
    values["band", "sin_x_sin_y", 2] = plus-minus

    for flux in ("free", "rows"):
        deriv = {}
        for h in (0.001, 0.002):
            deriv[h] = [(m-p)/(2*h) for m, p in zip(trace(flux, 1, -h), trace(flux, 1, h))]
        for n in (0, 2, 4):
            v = (4*deriv[0.001][n]-deriv[0.002][n])/3
            response.append(dict(flux=flux, power=n, small=deriv[0.001][n], large=deriv[0.002][n], Czz=v))
            if n < 4:
                require(abs(v-{0: 1, 2: -2}[n]) < 1e-8, ("Fig. 5", n))
    # In alternating rows the left and right signs reverse at dimer zero.
    # The constant follows from the measured fourth-order energy by homogeneity.
    constant = 6*next(s["constant"] for s in sectors if s["power"] == 4 and s["Jy_over_Jx"] == 1)
    f, r = [row["Czz"]-constant for row in response if row["power"] == 4]
    values["Czz", "left_or_right", 4] = (f-r)/4
    values["Czz", "up_or_down", 4] = (f+r)/4
    write_csv("sectors.csv", sectors)
    write_csv("momenta.csv", points)
    write_csv("response.csv", response)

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

def check_vortices():
    """Check the connected energy shifts in Fig. 2 and list each untested power."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["vortices"]

    require(set(data) == {"vacuum", "far", "edge", "vertical", "horizontal"}, "defect configurations")
    trace = {}
    for name, raw in data.items():
        require(len(raw) == 16, "4 × 4 magnetic cell")
        for c in raw:
            vector(c, 8, name)
            require(c[0] == 3, "unperturbed band")
        trace[name] = [math.fsum(col)/2 for col in zip(*raw)]
    # The extensive field shift drops out. A pair with separation (2,2)
    # costs twice the isolated energy at the orders used here.
    values, rows = {}, []
    for name in ("single", "edge", "vertical", "horizontal"):
        start = {"single": 4, "edge": 6, "vertical": 8, "horizontal": 8}[name]
        for n in range(9):
            if name == "single":
                v = (trace["far"][n]-trace["vacuum"][n])/2
            else:
                v = trace[name][n]-trace["far"][n]
            if n%2 or n < start:
                require(abs(v) < 2e-9, (name, n, "onset or parity", v))
            else:
                values[name, "shift", n] = v
    for ref in read_csv("vortices-figure2.csv"):
        k = ref["model"], "shift", int(ref["power"])
        if k in values:
            v = values[k]
            rows.append(dict(**ref, actual=v, residual=v-float(Fraction(ref["source"])), coverage="checked"))
        else:
            require(k[-1] == 10, ref)
            rows.append(dict(**ref, actual="", residual="", coverage="deferred"))
    require(len(rows) == 11 and sum(r["coverage"] == "checked" for r in rows) == 7, "Figure 2 coverage")
    write_csv("coverage.csv", rows)

    references = read_csv("vortices-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("vortices-comparison.csv", comparisons)


check_vortices()
