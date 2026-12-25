"""Compare with the phase boundaries in Fig. 3 of Koga and Kawakami, Phys. Rev. Lett. 84, 4461 (2000).

The figure shows the critical λ against α = J'/J. The dashed curve comes from the staggered
susceptibility and the solid curve from the triplet gap. The paper assumes the exponents of the
three-dimensional classical Heisenberg model,
    χ ~ (λc - λ)^-γ with γ = 1.4,   Δ ~ (λc - λ)^ν with ν = 0.71,
so χ^(1/γ) and Δ^(-1/ν) have a simple pole at λc. A Padé approximant of each gives λc as its
first positive real pole.

The paper does not say which approximants it used, so nothing here is graded. For χ the
table lists [2/2], [1/3] and [3/1]. For Δ it lists [3/2], or [4/1] where [3/2] has no positive
pole. half_stroke is half the thickness of the drawn line, in units of λ.

At J/J' = 0.3299 and 0.41723 the first pole of [3/2] lies far below the curve, almost cancelled by
a zero of the numerator. The next pole, at 0.603 and 0.633, lies close to the curve.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def first_pole(series, numerator, denominator):
    poles = series.pade(numerator, denominator).poles
    return min((p.real for p in poles if p.real > 0 and abs(p.imag) < 1e-9), default=None)

rows = []
for point in reference:
    series = glc.Series(result[point["observable"]][point["ratio"]])
    if point["observable"] == "susceptibility":
        simple = series.power(1/1.4)
        fits = {f"{l}/{m}": first_pole(simple, l, m) for l, m in [(2, 2), (1, 3), (3, 1)]}
    else:
        simple = series.power(-1/0.71)
        fits = {"3/2": first_pole(simple, 3, 2)}
        if fits["3/2"] is None:
            fits = {"4/1": first_pole(simple, 4, 1)}
    for fit, pole in fits.items():
        paper = float(point["source"])
        rows.append({"observable": point["observable"], "J_over_Jprime": float(point["ratio"]),
                     "paper": paper, "half_stroke": point["half_stroke"], "order": series.order,
                     "fit": fit, "lambda": pole, "difference": pole - paper})

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)

for observable, fit in [("susceptibility", "2/2"), ("susceptibility", "1/3"),
                        ("susceptibility", "3/1"), ("gap", "3/2"), ("gap", "4/1")]:
    chosen = [r for r in rows if (r["observable"], r["fit"]) == (observable, fit)]
    inside = sum(abs(r["difference"]) <= float(r["half_stroke"]) for r in chosen)
    print(f"{observable} [{fit}]: {inside} of {len(chosen)} points within half the line thickness")

# The Shastry-Sutherland model is at λ = 1. The paper quotes α = 0.86(1) from the gap.
# Interpolate linearly in J/J'. The curves reach λ = 1 above J/J' = 0.9.
for observable, fit in [("susceptibility", "2/2"), ("gap", "3/2")]:
    near = sorted((r["J_over_Jprime"], r["paper"], r["lambda"]) for r in rows
                  if (r["observable"], r["fit"]) == (observable, fit) and r["J_over_Jprime"] > 0.9)
    ratio, paper, calculated = np.array(near).T
    print(f"α at λ = 1 from the {observable}: {1/np.interp(1, calculated, ratio):.4f},",
          f"drawn curve {1/np.interp(1, paper, ratio):.4f}")
