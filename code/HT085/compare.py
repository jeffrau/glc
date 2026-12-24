"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "219abe385c555cbc10ab0e7881541f369e8c636e62b1b2803eabb6d81dbb6fa7"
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

from fractions import Fraction
from collections import defaultdict
import glc
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    raw = json.load(f)
energy, chi = ([Fraction(x) for x in raw[name]] for name in ("energy", "susceptibility"))
assert len(energy) == len(chi) == 10 and not chi[0]
# C = −β² dU/dβ. Fit C/β² and χ/β using all coefficients through β⁹ in U and χ.
coeff = {"C": [-i*float(v) for i, v in enumerate(energy) if i],
         "chi": list(map(float, chi[1:]))}
paths = defaultdict(list)
for row in rows:
    paths[row["observable"], row["trace"]].append((float(row["T"]), float(row["source"])))
for path in paths.values():
    path.sort()

with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["observable", "L", "M", "trace", "T", "paper", "half_stroke", "estimate", "difference"])
    for name, a in coeff.items():
        for l, m in [(4, 4), (3, 5), (5, 3)]:
            fit = glc.pade(a, l, m)
            poles = sorted(1/z.real for z in fit.poles if z.real > 0 and abs(z.imag) < 1e-9)
            print(name, (l, m), "positive pole temperatures", poles)
            def at(T):
                if poles and T <= poles[-1]:
                    return None
                factor = 1/T**2 if name == "C" else 0.375 * 1.9**2/T  # emu/mol for χ
                return factor * fit.evaluate(1/T)
            high, shared = {}, defaultdict(list)
            for row in rows:
                if row["observable"] != name:
                    continue
                T, y = float(row["T"]), float(row["source"])
                half = float(row["half_stroke"])
                v = at(T)
                out.writerow([name, l, m, row["trace"], T, y, half, v, v-y if v is not None else None])
                if name == "C" and T >= 6.1:
                    high[T, y] = v is not None and abs(v-y) <= half
                shared[T].append(y)
            curves = [p for (obs, _), p in paths.items() if obs == name]
            if name == "C":
                print("Distinct vertices above 6.1 K", sum(high.values()), "of", len(high))
                full = [(T, ys) for T, ys in shared.items() if len(ys) == len(curves)]
                inside = [at(T) is not None and min(ys)-half <= at(T) <= max(ys)+half for T, ys in full]
                print("Within spread at shared temperatures", sum(inside), "of", len(full))
                # Stationary points of β² P(β)/Q(β) on the pole-free part of the curve.
                P = Polynomial([0, 0, *fit.numerator])
                Q = Polynomial(fit.denominator)
                for z in (P.deriv()*Q - P*Q.deriv()).roots():
                    if abs(z.imag) < 1e-9 and 1/18 < z.real < 1/2 and at(1/z.real) is not None:
                        print("Extremum (T, C)", 1/z.real, at(1/z.real))
            else:
                values = [np.interp(6, *zip(*p)) for p in curves if p[0][0] <= 6 <= p[-1][0]]
                print("χ at 6 K", at(6), "paper range", min(values), max(values))
print("Inset maxima (T, C)", [max(p, key=lambda v: v[1]) for (obs, _), p in paths.items() if obs == "C"])
