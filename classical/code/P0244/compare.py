"""Compare with Oitmaa and Gibberd, J. Phys. C 6, 2077 (1973), Eqs. (12) and (17).

The paper expands the susceptibility per spin in v = tanh(J/kT) and w = tanh(J4/kT),
    χ = Σ_j <σ_0 σ_j> = 1 + 2 Σ_r H_r(v) wʳ.
Compared here are 1 and H_0 ("plain"), and H_1 for models A and B.

GLC gives χ in powers of K = J/kT for each ratio p/K or t/K (see reproduce.py). To fourth order
in t, the extra signs are the same as p = t² - 8t⁴/3 together with w = -2t⁴, so that
    [t⁴] χ = [p²] χ - (8/3) [p] χ - 2 [w] χ,
where [x] is the coefficient of x. This gives [w] χ = 2 H_1.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(x, y):
    """Coefficients of the polynomial through the points (x, y)."""
    total = [0]*len(x)
    for xi, yi in zip(x, y):
        term = [yi]  # becomes yi Π_j (x - xj)/(xi - xj)
        for xj in x:
            if xj != xi:
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

def in_v(series):
    """Substitute K = arctanh v = v + v³/3 + v⁵/5 + ... in a series in K."""
    orders = range(len(series))
    K = [Fraction(n % 2, max(n, 1)) for n in orders]
    total, power = [0 for n in orders], [Fraction(n == 0) for n in orders]
    for c in series:
        total = [a + c*b for a, b in zip(total, power)]
        power = [sum(power[j]*K[n-j] for j in range(n+1)) for n in orders]
    return total

plain = [Fraction(c) for c in result["J4 = 0"]]
chi = in_v(plain)
series = {"plain": [chi[0]] + [c/2 for c in chi[1:]]}

for model in ("A", "B"):
    # With p = sK or t = sK, the term Kᵏ pʲ or Kᵏ tʲ gives sʲ at order k+j.
    p_runs = [plain] + [[Fraction(c) for c in run] for run in result[model]["p"]]
    t_runs = [plain] + [[Fraction(c) for c in run] for run in result[model]["t"]]
    p = range(len(p_runs))
    t2 = [t*t for t in range(len(t_runs))]  # Only even powers of t occur.
    w = []
    for k in range(6):
        t4 = polynomial(t2, [run[k+4] for run in t_runs])[2]
        p1 = polynomial(p, [run[k+1] for run in p_runs])[1]
        p2 = polynomial(p, [run[k+2] for run in p_runs])[2]
        w.append((p2 - Fraction(8, 3)*p1 - t4)/2)
    series[f"plaquette{model.lower()}"] = [c/2 for c in in_v(w)]

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
