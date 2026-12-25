"""Compare with Müller, Mikeska and Cavadini, cond-mat/0312042, Eqs. (7) to (10) and Figs. 1 and 2.

Through order 4 in λ the paper writes the intensity per dimer as
    I(q) = sin²(qd/2) Σ_j μ_j cos(j qa) + sin(qd) Σ_j ν_j sin(j qa) + Λ,
    Λ = λ⁴ [cos(2qd) - cos(2qa)] / 128.                                          (10)
  mu0 to mu4  μ_j. μ_0 is twice the average over qa and qd, as in the sum rule, Eq. (12).
  nu1 to nu4  ν_j
  Lambda_a2   coefficient of cos(2qa) in Λ
  Lambda_d2   coefficient of cos(2qd) in Λ
Rows named figure_λ_order, such as 1_0.8_10, are points on the curves of Figs. 1 and 2 at
x = qa/π, with the series summed through that order. The tolerance is half the width of the
drawn line.

GLC gives cos(qd) in Λ where the paper prints cos(2qd). This looks like a misprint: two spins
of the chain are n a or n a ± d apart, so by the paper's own Eq. (A.2) the intensity has no
harmonic 2qd. The curves at λ = 0.8 agree with GLC, and the printed term would move them by up
to 2λ⁴/128 = 0.0064, which is more than the tolerance.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Intensity per dimer, which has two spins. The last index is the power of λ.
grid = 2*np.array(result["grid"]).reshape(12, 4, -1)
figure = {"1": 2*np.array(result["figure 1"]), "2": 2*np.array(result["figure 2"])}

qa = 2*np.pi*np.arange(12)/12
I0, I90, I180, I270 = grid.transpose(1, 0, 2)  # at qd = 0, π/2, π and 3π/2
average = (I0 + I90 + I180 + I270)/4  # ½ Σ_j μ_j cos(j qa) + the terms of Λ without qd

series = {"mu0": 2*average.mean(axis=0)}
for j in range(1, 5):
    # sin²(qd/2) is 0 at qd = 0 and 1 at π. sin(qd) is 1 at π/2 and -1 at 3π/2.
    series[f"mu{j}"] = 2*np.cos(j*qa) @ (I180 - I0)/12
    series[f"nu{j}"] = 2*np.sin(j*qa) @ (I90 - I270)/2 / 12
series["Lambda_a2"] = 2*np.cos(2*qa) @ average/12 - series["mu2"]/2
series["Lambda_d2"] = (I0 - I90 + I180 - I270).mean(axis=0)/4
# Averaged over qa, I0 - I180 is -μ_0 plus twice the coefficient of cos(qd) in Λ.
cos_qd = ((I0 - I180).mean(axis=0) + series["mu0"])/2
print("coefficient of λ⁴ cos(qd) in Λ, times 128:", 128*cos_qd[4])

for row in reference:
    order = int(row["power"])
    if row["x"]:
        number, coupling, _ = row["model"].split("_")
        point = round(float(row["x"])*749/8)  # the 750 points divide 0 ≤ qa/π ≤ 8 evenly
        calculated = figure[number][point, :order+1] @ float(coupling)**np.arange(order + 1)
    else:
        calculated = series[row["observable"]][order]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
