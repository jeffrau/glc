"""Fig. S10. Bare gap, Dlog Padés, critical couplings and exponents."""
import csv
import json
import numpy as np
from numpy.polynomial import polynomial as poly

with open("result.json") as f:
    gaps = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Match Δ′/Δ through power L+M using Δ through L+M+1.
def extrapolant(gap, l, m):
    d = []
    for i in range(l+m+1):
        d.append(((i+1)*gap[i+1] - sum(gap[i-j]*d[j] for j in range(i))) / gap[0])
    matrix = [[d[i-j] if i >= j else 0 for j in range(1, m+1)] for i in range(l+1, l+m+1)]
    q = np.r_[1, np.linalg.solve(matrix, -np.array(d[l+1:]))]
    p = np.convolve(d, q)[:l+1]
    roots = poly.polyroots(q)
    weights = poly.polyval(roots, p) / poly.polyval(roots, poly.polyder(q))
    pole = min((i for i, z in enumerate(roots) if z.real > 0 and abs(z.imag) < 1e-8),
               key=lambda i: roots[i].real)
    # Integrate the polynomial part and simple poles with Δ(0) = 1.
    smooth = poly.polyint(poly.polydiv(p, q)[0])
    def curve(x):
        return np.exp(poly.polyval(x, smooth) + sum(weights*np.log(1-x/roots.astype(complex)))).real
    return roots[pole].real, weights[pole].real, curve

fits, families = {}, {}
for row in rows:
    if not row["l"]:
        continue
    shell, l, m = row["shell"], int(row["l"]), int(row["m"])
    if (shell, l, m) not in fits:
        fits[shell, l, m] = extrapolant(gaps[shell], l, m)
    if row["observable"] == "critical":
        # Last displayed member of each L−M family, independently in each panel.
        fam = families.setdefault(shell, {})
        fam[l-m] = max(fam.get(l-m, (0, 0)), (l, m))

for row in rows:
    shell, name = row["shell"], row["observable"]
    if name == "bare":
        value = poly.polyval(float(row["x"]), gaps[shell])
    elif row["l"]:
        pole, exponent, curve = fits[shell, int(row["l"]), int(row["m"])]
        if name == "gap":
            value = curve(float(row["x"]))
        else:
            value = exponent if name == "exponent" else pole
    else:
        index = 0 if name.startswith("critical") else 1
        selected = [fits[shell, l, m][index] for l, m in families[shell].values()]
        value = np.std(selected) if name.endswith("width") else np.mean(selected)
    delta = value - float(row["source"])
    row.update(actual=value, residual=delta,
               status="match" if abs(delta) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(sum(r["status"] == "match" for r in rows), "of", len(rows), "agree")
