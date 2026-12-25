"""Compare with Rosner et al., Phys. Rev. Lett. 88, 186405 (2002), Fig. 3.

The figure shows the susceptibility χ (8 curves) and the specific heat C (inset, 9 curves), from
"different Padé approximations" to the series through β⁹. The paper does not say which ones.
Here every curve is compared with the three [L/M] nearest the diagonal that use all nine
coefficients, L + M = 8, for C/β² and χ/β. That choice is ours, so no point is graded.

C = dU/dT = -β² dU/dβ per spin. Per mole, χ is N_A g² μ_B²/k_B = 0.375 g² emu K/mol times
the series, with g = 1.9 as in the caption. half_stroke is half the width of the printed line.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
import numpy as np
from numpy.polynomial import Polynomial
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

U = [float(Fraction(c)) for c in result["energy"]]
chi = [float(Fraction(c)) for c in result["susceptibility"]]
series = {"C": [-n*U[n] for n in range(1, 10)],  # C/β²
          "chi": chi[1:]}                        # χ/β
prefactor = {"C": lambda T: 1/T**2, "chi": lambda T: 0.375 * 1.9**2 / T}

curves = defaultdict(list)
for row in reference:
    curves[row["observable"], row["trace"]].append((float(row["T"]), float(row["source"])))

rows = []
for name in series:
    drawn = [sorted(curve) for (observable, _), curve in curves.items() if observable == name]
    for L, M in [(4, 4), (3, 5), (5, 3)]:
        fit = glc.pade(series[name], L, M)
        P, Q = Polynomial(fit.numerator), Polynomial(fit.denominator)
        # Follow the approximant down from high temperature to its first pole.
        pole = max([1/z.real for z in Q.roots() if z.real > 0 and abs(z.imag) < 1e-9], default=0)

        def value(T):
            return prefactor[name](T) * P(1/T)/Q(1/T)

        at = defaultdict(list)  # points at each temperature: (published, half line width)
        for row in reference:
            if row["observable"] != name:
                continue
            T, source, half = float(row["T"]), float(row["source"]), float(row["half_stroke"])
            at[T].append((source, half))
            calculated = value(T) if T > pole else None
            # C below 4 K is plotted apart, because [4/4] grows rapidly near its pole at 2.35 K.
            rows.append({**row, "interval": "T ≥ 4 K" if T >= 4 else "T < 4 K",
                         "L": L, "M": M, "actual": calculated,
                         "residual": None if calculated is None else calculated - source,
                         "status": "ungraded"})

        print(f"{name} [{L}/{M}]: first pole at", f"{pole:.2f} K" if pole else "no temperature")
        if name == "C":
            # The curves separate below T = J2 = 6.1 K. Several share the same points above it.
            points = {(T, source, half) for T in at if T >= 6.1 for source, half in at[T]}
            close = [abs(value(T) - source) <= half for T, source, half in points]
            print("  above 6.1 K,", sum(close), "of", len(close), "points are within half a line width")
            shared = {T: p for T, p in at.items() if len(p) == len(drawn)}
            inside = []
            for T, p in shared.items():
                sources, half = [source for source, _ in p], p[0][1]
                inside.append(T > pole and min(sources) - half <= value(T) <= max(sources) + half)
            print("  inside the spread of the nine curves at", sum(inside), "of", len(inside), "temperatures")
            if not pole:
                T = np.linspace(2, 18, 16001)
                print(f"  peak C = {value(T).max():.3f} at {T[value(T).argmax()]:.2f} K")
        else:
            at_6K = [np.interp(6, *zip(*curve)) for curve in drawn]
            print(f"  at 6 K {value(6):.6f} emu/mol, published {min(at_6K):.6f} to {max(at_6K):.6f}")

peaks = [max(curve, key=lambda p: p[1]) for (name, _), curve in curves.items() if name == "C"]
print("published peaks: C from {:.3f} to {:.3f}".format(min(C for _, C in peaks), max(C for _, C in peaks)),
      "at {:.2f} to {:.2f} K".format(min(T for T, _ in peaks), max(T for T, _ in peaks)))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
