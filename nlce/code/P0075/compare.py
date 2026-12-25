"""Compare with Fig. 7(a) of Yahne et al., Phys. Rev. X 14, 011005 (2024).

Eqs. (D7) and (D8) define the susceptibility in emu/(mol Ce Oe) as
    χ = c M/h,  c = 9.65 emu T²/(mol Ce meV),  averaged over third and fourth order.
Each curve is also multiplied by a factor ε fitted to experiment, which the paper does not
print. Every point is therefore divided by the point at the lowest temperature of its curve,
in the figure and in the calculation, and ε drops out. The paper does not print the angles
behind the curves. They are inferred from Fig. 7(b), so the points are not graded. The script
prints how many lie within the drawn width ("resolution"). It also prints the g factor 2.57 √ε
that fits all points of a curve. The paper gives 2.2 for abc, Eq. (2).
"""
import csv
import json
from math import sqrt

c, mu_B, h = 9.65, 0.05788381806, 0.01  # emu T²/(mol meV), meV/T, T

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

rows = []
for name, run in result.items():
    chi = {T: c*mu_B*(M3 + M4)/(2*h) for T, M3, M4 in zip(run["T"], run["M"][3], run["M"][4])}
    curve = [(float(row["x"]), float(row["source"]), float(row["resolution"]), row)
             for row in reference if row["model"] == name]
    curve.sort(key=lambda point: point[0])

    lowest = max((y - dy)/chi[T] for T, y, dy, _ in curve)
    highest = min((y + dy)/chi[T] for T, y, dy, _ in curve)

    T0, y0, dy0, _ = curve[0]
    inside = 0
    for T, y, dy, row in curve[1:]:
        ratio = y/y0
        # The largest change of the ratio when both readings move within the drawn width.
        width = max((y + dy)/(y0 - dy0) - ratio, ratio - (y - dy)/(y0 + dy0))
        calculated = chi[T]/chi[T0]
        rows.append(dict(row, source=ratio, resolution=width, actual=calculated,
                         residual=calculated - ratio, status="ungraded"))
        inside += abs(calculated - ratio) <= width
    print(f"{name}: {inside} of {len(curve) - 1} within the drawn width, "
          f"g from {2.57*sqrt(lowest):.3f} to {2.57*sqrt(highest):.3f}")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
