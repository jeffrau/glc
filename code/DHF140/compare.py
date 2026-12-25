"""Compare with Krull, Drescher and Uhrig, Phys. Rev. B 86, 125113 (2012), Tables VI and VII.

Table VI lists the ground-state energy per rung. Table VII lists the amplitude t_d for a triplet
to hop d rungs in either direction. For y = 1 it gives the energy of the triplet, Eq. (66),
    ω(k) = t_0 + 2 Σ_d t_d cos(dk).
For y = 1.2 there are separate amplitudes between even rungs (M_ee), between odd rungs (M_oo)
and between an even and an odd rung (M_eo). The two bands are, Eq. (75),
    ω±(k) = (M_ee + M_oo)/2 ± √[(M_ee - M_oo)²/4 + M_eo²].
How a dressed triplet is shared between even and odd rungs is a choice of basis. It changes the
separate amplitudes but not the bands. So the comparison is made for
    trace d   coefficient of exp(ikd) in M_ee + M_oo = ω+ + ω-
    split d   coefficient of exp(ikd) in (M_ee - M_oo)² + 4 M_eo² = (ω+ - ω-)²,
formed in the same way from the printed amplitudes and from those of GLC. M_eo starts at order x,
so its printed x¹³ terms would first enter at x¹⁴ and are not tested.
"""
import csv
import json
from collections import defaultdict
from math import fsum

# Both tables are kept as {(ladder, quantity, power of x): (value, error)}.
with open("reference.csv") as f:
    printed = {(row["model"], row["observable"], int(row["power"])):
               (float(row["source"]), float(row["tolerance"])) for row in csv.DictReader(f)}
with open("result.json") as f:
    result = json.load(f)
computed = {}
for ladder, series in result["energy"].items():
    for n, c in enumerate(series):
        computed[ladder, "energy", n] = c, 0
for ladder, amplitudes in result["hopping"].items():
    for start, end, d, series in amplitudes:
        rungs = "" if ladder == "y=1" else "eo"[start] + "eo"[end] + " "
        for n, c in enumerate(series):
            computed[ladder, f"{rungs}t{d}", n] = c, 0

def with_bands(table):
    """Replace the amplitudes for y = 1.2 by trace d and split d, with their rounding errors."""
    y, order = "y=1.2", 13  # the last order of Table VII for this ladder
    out = {key: x for key, x in table.items() if key[0] != y or key[1] == "energy"}
    # D is M_ee - M_oo for even d and 2 M_eo for odd d.
    D = {}
    for n in range(order + 1):
        for d in range(n + 1):
            if d % 2:
                x, dx = table[y, f"eo t{d}", n]
                D[n, d] = D[n, -d] = 2*x, 2*dx
            else:
                (x, dx), (z, dz) = table[y, f"ee t{d}", n], table[y, f"oo t{d}", n]
                out[y, f"trace{d}", n] = x + z, dx + dz
                D[n, d] = D[n, -d] = x - z, dx + dz
    # The squares of the two parts are the products that hop an even distance.
    values, errors = defaultdict(list), defaultdict(list)
    for (m, a), (x, dx) in D.items():
        for (n, b), (z, dz) in D.items():
            if m + n <= order and a + b >= 0 and (a + b) % 2 == 0:
                values[y, f"split{a+b}", m + n].append(x*z)
                errors[y, f"split{a+b}", m + n].append(abs(x)*dz + abs(z)*dx + dx*dz)
    for key in values:
        out[key] = fsum(values[key]), fsum(errors[key]) + 2e-13  # and floating-point rounding
    return out

computed = with_bands(computed)
rows = []
for key, (source, tolerance) in with_bands(printed).items():
    ladder, quantity, power = key
    calculated, _ = computed[key]
    residual = calculated - source
    rows.append(dict(model=ladder, observable=quantity, power=power, source=source,
                     tolerance=tolerance, actual=calculated, residual=residual,
                     status="match" if abs(residual) <= tolerance else "mismatch"))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(sum(row["status"] == "match" for row in rows), "of", len(rows), "agree")
