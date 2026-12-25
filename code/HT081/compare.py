"""Compare with Richter, Müller, Lohmann and Schmidt, Phys. Procedia 75, 813 (2015), Figs. 1-3.

Figure 1  uniform susceptibility χ_0 against T, from the Padé approximant [6,5] in β
Figure 2  heat capacity C against T, from the Padé approximant [5,6]
Figure 3  structure factor, Eq. (2), S_Q = Σ_r cos(Q·r) <Sᶻ_0 Sᶻ_r>, from the sum through β⁹:
          at T = 2 along a path in the Brillouin zone and, in the insets, at its peak against T
The tolerance is half the width of the printed line.

The curves in Fig. 3 are three times Eq. (2), which gives <S_0·S_r> in place of <Sᶻ_0 Sᶻ_r>. This
is inferred from the paper's own figures: at Q = 0 Eq. (2) equals T χ_0, and the inset of
Fig. 3(a) is three times T χ_0 from Fig. 1(a). That inset follows 3 T χ_0 at low T as well, where
the sum through β⁹ falls below it. It seems to show an approximant and not the sum, and its eight
points at the lowest T disagree here. The inset of Fig. 3(b) agrees with the sum at every point.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

chi = {model: glc.pade(s["chi"], 6, 5) for model, s in result.items() if "chi" in s}
C = {model: glc.pade(s["C"], 5, 6) for model, s in result.items() if "C" in s}

primitive = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2
correlations = {}
for model, s in result.items():
    if "SzSz" in s:
        cells, coefficients = zip(*s["SzSz"])
        correlations[model] = np.array(cells) @ primitive, np.array(coefficients)

def structure_factor(model, Q, T):
    r, coefficients = correlations[model]
    return 3 * np.cos(r @ Q) @ (coefficients @ (1/T)**np.arange(10))

# Corners I, II, III, IV, V, I of the path. In reference.csv they are at x = 0, 1, ..., 5. The
# curves have 200 points per section. The first point is taken to be at I, which puts the peaks at
# the corners.
corners = np.pi * np.array([[0, 0, 0], [0, 0, 1], [2, 2, 2], [2, 2, 0], [1, 1, 1], [0, 0, 0]])

for row in reference:
    model, x = row["model"], float(row["x"])
    if row["observable"] == "Fig 3 path":
        k = int(x)
        Q = corners[k] + (x - k)*(corners[k+1] - corners[k])
        calculated = structure_factor(model, Q, T=2)
    elif row["observable"] == "Fig 3 inset":
        # The peak is at I for the ferromagnet and at III for the antiferromagnet.
        calculated = structure_factor(model, corners[0] if "J1=-1" in model else corners[2], T=x)
    elif "susceptibility" in row["observable"]:
        calculated = chi[model].evaluate(1/x)
    else:
        calculated = C[model].evaluate(1/x)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
