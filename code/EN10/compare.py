"""Compare with Devakul and Singh, Phys. Rev. B 90, 064424 (2014), at λ = 1.

critical.csv holds the critical coupling α_c = 0.3982 ± 0.0008 and the exponent γ = 1.51 ± 0.02 of
the susceptibility χ ~ (α_c - α)^-γ (page 2). The ± is the spread of the paper's approximants. It
does not say which ones, so the three Padé approximants nearest the diagonal are listed.

reference.csv holds the two curves for λ = 1 in Fig. 4, the entropy s_2 per unit length. The
caption names two approximants, a [4,4] Padé and a biased differential approximant
[T=0, M=3, L=5]. It does not say which curve is which, so both are listed against both curves.

Nothing is graded. `power` is the highest power of α that an approximant uses.
"""
import csv
import json
import numpy as np
from numpy.polynomial.polynomial import polymul, polyval
from scipy.integrate import solve_ivp
import glc

with open("result.json") as f:
    result = json.load(f)
with open("critical.csv") as f:
    critical = list(csv.DictReader(f))
with open("reference.csv") as f:
    curves = list(csv.DictReader(f))
rows = []

# χ'/χ has a simple pole at α_c with residue -γ.
for L, M in [(4, 6), (5, 5), (6, 4)]:
    fit = glc.dlog_pade(result["chi"], L, M)
    pole = min(p.real for p in fit.poles if abs(p.imag) < 1e-9 and p.real > 0)
    estimates = {"critical coupling": pole, "exponent": -glc.pade_residue(fit, pole).real}
    for row in critical:
        rows.append({"observable": row["observable"], "approximant": f"[{L}/{M}]", "power": 11,
                     "paper": row["source"], "spread": row["spread"],
                     "estimate": estimates[row["observable"]]})
print(sum(abs(row["estimate"] - float(row["paper"])) <= float(row["spread"]) for row in rows),
      "of", len(rows), "critical parameters lie within the quoted spread")

# s_2 starts at α². The caption says that the approximants are for s_2/λ², which must mean
# F = s_2/α², because λ = 1 here.
F = np.array(result["s2"][2:])
pade = glc.pade(F, 4, 4)

# Differential approximant P F' + Q F = R with P, Q, R of degree L = 5, M = 3, T = 0. Biased:
# P(α_c) = 0 at the paper's α_c. With P = (1 - α/α_c)(1 + p_1 α + ... + p_4 α⁴), the powers
# α⁰ to α⁸ of the equation fix p_1 ... p_4, q_0 ... q_3 and R, and use all of the series.
alpha_c = 0.3982
bias = [1, -1/alpha_c]
G = polymul(bias, np.arange(1, 10)*F[1:])[:9]  # (1 - α/α_c) F'

def times_power(series, k):
    return np.concatenate([np.zeros(k), series])[:9]

columns = ([times_power(G, k) for k in range(1, 5)] + [times_power(F, k) for k in range(4)]
           + [-np.eye(9)[0]])
*p, q0, q1, q2, q3, R = np.linalg.solve(np.transpose(columns), -G)
P, Q = polymul(bias, [1, *p]), [q0, q1, q2, q3]

last = max(float(row["alpha"]) for row in curves if float(row["alpha"]) < alpha_c)
biased = solve_ivp(lambda a, F: (R - polyval(a, Q)*F) / polyval(a, P), [0, last], [F[0]],
                   method="DOP853", dense_output=True, rtol=1e-12, atol=1e-14).sol

for row in curves:
    a = float(row["alpha"])
    point = {"observable": "s_2", "trace": row["trace"], "alpha": row["alpha"],
             "paper": row["source"]}
    rows.append({**point, "approximant": "[4/4]", "power": 10, "estimate": a*a*pade.evaluate(a)})
    # The equation is singular at α_c, so the last blue point has no estimate.
    rows.append({**point, "approximant": "biased", "power": 11,
                 "estimate": a*a*biased(a)[0] if a < alpha_c else None})

for row in rows:
    if row["estimate"] is not None:
        row["difference"] = row["estimate"] - float(row["paper"])
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, ["observable", "trace", "alpha", "approximant", "power", "paper",
                                "spread", "estimate", "difference"])
    writer.writeheader()
    writer.writerows(rows)
