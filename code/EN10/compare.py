"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "critical.csv": "a3e2b0991e0111f8d0ae0cc67e124f81640d62dab95ac5592c4677c579d2a990",
    "reference.csv": "79fbd5d834e0d6c228b5c6c50c5aba0809249f2dbf4700d893c3de15d8275b45"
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

import glc
import numpy as np
from numpy.polynomial.polynomial import polyval, polyroots, polyder
from scipy.integrate import solve_ivp

with open("result.json") as f:
    data = json.load(f)

# Figs. 2–3. The susceptibility diverges as (αc − α)^(−γ).
with open("critical.csv", newline="") as f:
    targets = {row["observable"]:row for row in csv.DictReader(f)}
assert set(targets) == {"critical coupling", "exponent"}
chi = glc.Series(data["chi"])
assert chi.order == 11
with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["observable", "L", "M", "paper", "spread", "estimate", "difference"])
    for l, m in [(4, 6), (5, 5), (6, 4)]:
        fit = chi.dlog_pade(l, m)
        x = min(z.real for z in fit.poles if abs(z.imag) < 1e-9 and z.real > 0)
        gamma = -polyval(x, fit.numerator) / polyval(x, polyder(fit.denominator))
        for name, value in [("critical coupling", x), ("exponent", gamma)]:
            paper = float(targets[name]["source"])
            out.writerow([name, l, m, paper, targets[name]["spread"], value, value-paper])

# Fig. 4. Keep both colour assignments and their signed differences.
s = np.array(data["s2"])
assert len(s) == 12 and not np.any(s[:2])
F = s[2:]
pade = glc.pade(F, 4, 4)

# One reading of the biased IDA. P₅ F′ + Q₃ F = R₀ with F=s₂/α².
# P₅ has a prescribed zero at αc, leaving nine unknowns through α¹¹.
ac = 0.3982
d = np.arange(1, 10) * F[1:]
h = np.convolve(d, [1, -1/ac])[:9]
def col(v, k):
    return np.pad(v, (k, 0))[:9]
A = np.array([col(h, k) for k in range(1, 5)] + [col(F, k) for k in range(4)] + [-np.eye(9)[0]]).T
u = np.linalg.solve(A, -h)
P = np.convolve([1, -1/ac], np.r_[1, u[:4]])
Q, R = u[4:8], u[8]
assert np.max(abs(A @ u + h)) < 1e-10
assert not any(0 < z.real < ac-1e-8 and abs(z.imag) < 1e-9 for z in polyroots(P))
def rhs(x, y):
    return (R - polyval(x, Q)*y) / polyval(x, P)
stop = max(float(r["alpha"]) for r in rows if float(r["alpha"]) < ac)
ida = solve_ivp(rhs, [0, stop], [F[0]], method="DOP853", dense_output=True,
                rtol=1e-12, atol=1e-14)
assert ida.success

# Evaluate both methods on both paths. The IDA is singular at the bias.
with open("curve.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["trace", "alpha", "source", "pade44", "ida035", "pade_minus_source", "ida_minus_source"])
    for row in rows:
        x, y = float(row["alpha"]), float(row["source"])
        p = x*x*pade.evaluate(x)
        i = x*x*ida.sol(x)[0] if x < ac else None
        w.writerow([row["trace"], row["alpha"], row["source"], p, i, p-y, i-y if i is not None else None])
