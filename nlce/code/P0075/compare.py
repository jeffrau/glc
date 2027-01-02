"""Yahne et al., Phys. Rev. X 14, 011005 (2024), Figs. 6(a) and 7(a).
Only the bare seventh-order heat capacity counts directly. The Euler starting term
and the three susceptibility angles are inferred. All differences are GLC minus paper.
"""
import csv
import json
from math import fsum, log10, sqrt
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Heat per mole of Ce. Transform increments 2 through 7, retaining the isolated spin
# and one-tetrahedron terms. Compare at the original temperatures on the log axis.
heat = data.pop("heat")
R = 8.31446261815324
values = dict(zip(heat["T"], zip(*heat["increments"], strict=True), strict=True))
rows = []
for row in reference:
    curve = row["model"]
    if curve not in ("bare", "Euler"):
        continue
    T = float(row["T_K"])
    inc = values[T]
    if len(inc) != 8:
        raise ValueError("Expected the single spin and orders 1 to 7")
    y = R * (fsum(inc) if curve == "bare" else glc.euler(increments=inc, start=2))
    delta = y - float(row["source"])
    inside = abs(delta) <= float(row["tolerance"])
    rows.append(dict(row, x=log10(T), actual=y, residual=delta,
                     status=("match" if inside else "mismatch") if curve == "bare" else "ungraded"))
for curve in ("bare", "Euler"):
    part = [r for r in rows if r["model"] == curve]
    print(curve, sum(abs(r["residual"]) <= float(r["tolerance"]) for r in part), "of", len(part), "within width")

# Eqs. (D7) and (D8). Average orders three and four at 0.01 T. Remove each unknown
# fitted multiplier by dividing both traces by their respective first visible point.
c, mu_B, h = 9.65, 0.05788381806, 0.01
for name, run in data.items():
    chi = {T: c*mu_B*(M3 + M4)/(2*h) for T, M3, M4 in zip(run["T"], run["M"][3], run["M"][4], strict=True)}
    curve = sorted((float(r["T_K"]), float(r["source"]), float(r["resolution"]), r)
                   for r in reference if r["model"] == name)
    low = max((y - dy)/chi[T] for T, y, dy, _ in curve)
    high = min((y + dy)/chi[T] for T, y, dy, _ in curve)
    T0, y0, dy0, _ = curve[0]
    inside = 0
    for T, y, dy, row in curve[1:]:
        ratio = y/y0
        width = max((y + dy)/(y0 - dy0) - ratio, ratio - (y - dy)/(y0 + dy0))
        calculated = chi[T]/chi[T0]
        rows.append(dict(row, x=T, source=ratio, resolution=width, tolerance=width,
                         actual=calculated, residual=calculated-ratio, status="ungraded"))
        inside += abs(calculated-ratio) <= width
    print(name, inside, "of", len(curve)-1, "within width, effective g", 2.57*sqrt(low), 2.57*sqrt(high))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
