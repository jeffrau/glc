import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bc0157524cd80e755fd72600b145991fd5a24adb9cfa26cbf02a65aca829e369"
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

def require(condition, message):
    if not condition:
        raise ValueError(message)

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

"""Table 1 and Eqs. (4.14)–(4.16). Coefficients of β at fixed chemical potentials."""
import csv
from fractions import Fraction
from itertools import combinations
import json
from math import cosh, fsum, prod

with open("result.json") as f:
    data = json.load(f)

# Table 1 gives j! bⱼ. Its references expand log(2 cosh βh) and M = (2 cosh βh)⁻²,
# then subtract βΔ/2 for Eq. (3.7) with the spin Hamiltonian's scalar removed.
values = {}
for model, series in data.items():
    if "," in model:
        assert len(series) == 11
        for n in range(1, 11):
            values[model, "logZ", n] = Fraction(series[n])

# At higher rank compare log T₁⁽¹⁾(0) = log Z per site + βJΔ from Eq. (3.7).
# The references expand Q₁⁽ᵏ⁾ at fixed μ. The β³ term includes −JΔ Var(μ)/d from βJ b₁.
def record(model, series, J, delta):
    assert len(series) == 4
    for n in range(1, 4):
        values[model, "logT", n] = series[n] + (J*delta if n == 1 else 0)

for d in (3, 4, 5):
    record(f"d{d}", data[f"d{d}"], 1, 1.25)
samples = dict(data["four"])
for eta in (0, 1, 1.5):
    record(f"eta={eta}", samples[cosh(eta)], 0.48, cosh(eta))

# Reflection flips sinh η, leaving only even powers. Since sinh² η = Δ² − 1,
# the coefficient at power n is a polynomial in Δ of degree at most n.
continued = [0]
errors = []
for n in range(1, 4):
    estimates = []
    for grid in combinations(samples, n+1):
        def interpolate(x):
            return fsum(samples[t][n] * prod((x-u)/(t-u) for u in grid if u != t) for t in grid)
        errors.extend(abs(interpolate(x)-samples[x][n]) for x in samples if x not in grid)
        estimates.append(interpolate(0.5))  # η = iπ/3
    continued.append(fsum(estimates)/len(estimates))
assert max(errors) < 2e-13
print("Largest held-out error", max(errors))
record("eta=i", continued, 0.48, 0.5)

with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len(values) == 171
for row in rows:
    actual = values.pop((row["model"], row["observable"], int(row["power"])))
    source = Fraction(row["source"])
    residual = actual - source if isinstance(actual, Fraction) else actual - float(source)
    status = "match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch"
    row.update(actual=actual, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
