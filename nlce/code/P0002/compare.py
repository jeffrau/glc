"""Compare with the curves for density n = 1 in Rigol, Bryant and Singh, Phys. Rev. E 75, 061119 (2007).

  S      entropy per site, S = ln Z + E/T, Eq. (8), Figs. 4 and 6
  chi_t  t times the susceptibility χ = <(Σ Sᶻ)²>/NT, Eq. (9), Fig. 7
  Cv     heat capacity per site, Figs. 10 and 12
against T/t, where J/t is 0.3 in Figs. 6 and 12 and 0.5 in the others. The curves are three or four
cycles of Wynn's algorithm (the column "parameter"), here applied to the sums through 13 sites of
the quantity in the figure. 34 readings at low temperature disagree. The numbers show that the
authors did something else in three places, and with these changes every reading agrees:
  - in S they extrapolated ln Z and E separately,
  - the curve for three cycles in Fig. 7 uses the sums through 12 sites,
  - the curve in Fig. 12 has three cycles, not the four given in its key.
The second number printed below counts the readings that agree this way.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def wynn(sums, cycles):
    """ε_k(n) = ε_{k-2}(n+1) + 1/[ε_{k-1}(n+1) - ε_{k-1}(n)], starting from the sums ε_0(n).
    A cycle is two steps. Returns the estimate that uses the largest clusters."""
    before, epsilon = np.zeros_like(sums), sums
    for _ in range(2*cycles):
        before, epsilon = epsilon, before[1:len(epsilon)] + 1/np.diff(epsilon, axis=0)
    return epsilon[-1]

# One row for each number of sites, one column for each temperature.
T = np.array(result["T"])
log_Z, E, Cv, chi = (np.array(result[k]) for k in ("log Z", "energy", "heat capacity", "chi"))
sums = {"S": log_Z + E/T, "Cv": Cv, "chi_t": 2*chi}  # t = 2J in Fig. 7

agree_otherwise = 0
for row in reference:
    quantity, cycles = row["channel"], int(row["parameter"])
    at = result["T"].index(float(row["temperature"]))  # T/J
    calculated = wynn(sums[quantity], cycles)[at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

    if quantity == "S":
        otherwise = (wynn(log_Z, cycles) + wynn(E, cycles)/T)[at]
    elif row["observable"] == "f7_n100_w3":
        otherwise = wynn(sums[quantity][:-1], cycles)[at]
    elif row["observable"] == "f12_n100_w4":
        otherwise = wynn(sums[quantity], 3)[at]
    else:
        otherwise = calculated
    agree_otherwise += abs(otherwise - float(row["source"])) <= float(row["tolerance"])

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With the three changes above,", agree_otherwise, "would agree")
