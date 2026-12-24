import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "af9224edd44231f230e063edc0bd21f96f7fae6b26f3953033b720e7dd63d76c"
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

def key(row):
    return (row['model'], row['observable'], int(row['power']))

"""Compare Taylor coefficients from Eqs. (3)–(7), (13)–(16) and Tables 7–8."""
import csv
import json
from fractions import Fraction
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

estimates = {}
for key, grid in data.items():
    family = key.split()[0]
    if family not in ("low", "fixed"):
        continue
    model, width = key.rsplit(" ", 1)
    width = float(width)
    t, *orders = np.array(grid).T
    low = family == "low"
    domain = [0 if low else -width, width]
    for sites, values in enumerate(orders, 1):
        # K^n needs ≤ n+1 sites. A configuration at μ^n has ≤ n defects.
        n = sites if low else sites-1
        if (not low and n < 2) or n > (6 if low else 7):
            continue
        series = Chebyshev.fit(t, values, len(t)-1, domain=domain).convert(kind=Polynomial)
        # The variances measure (μ ∂μ)² log Z and ∂K² log Z.
        v = series.coef[n]/n**2 if low else series.coef[n-2]/(n*(n-1))
        estimates.setdefault((model,n), {})[len(t)] = float(v)
    if low and len(orders)==7 and len(t)>=18:
        # At seventh order, impose the first allowed power of each site increment.
        v = 0
        for j, inc in enumerate(np.diff(orders, axis=0, prepend=0), 1):
            x = t/width
            basis = np.polynomial.chebyshev.chebvander(2*x-1, len(t)-1-j)*x[:,None]**j
            fit = np.linalg.lstsq(basis, inc, rcond=None)[0]
            poly = Chebyshev(fit, domain=domain).convert(kind=Polynomial)
            v += poly.coef[7-j]/width**j
        estimates.setdefault((model,7), {})[len(t)] = float(v/49)

for row in rows:
    model, n = row["model"], int(row["power"])
    tol = float(row["tolerance"])
    if (model,n) in estimates:
        values = estimates[model,n]
        nodes = 22 if row["observable"]=="fixed" else (21 if n==7 else 18)
        value = values[nodes]
        row["grid_difference"] = max(abs(v-value) for k,v in values.items() if k>=18 or len(values)==2)
    else:
        value = data[model][n]
        row["grid_difference"] = ""
    number = float if tol else Fraction
    diff = number(value) - number(row["source"])
    row.update(actual=value, residual=str(diff), status="match" if abs(diff)<=tol else "mismatch")

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
