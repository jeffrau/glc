"""Compare with the calculated curves in Figs. 7 and 8 of Xu et al., Phys. Rev. B 99, 144420 (2019).

  chi_3          Fig. 7, inverse susceptibility in mol Nd/emu, from the third order
  h0_4 to h2_4   Fig. 8, heat capacity in J/(mol Nd K) in fields of 0, 0.2, 0.5, 1 and 2 T along
                 [111]. The column "power" is the order of the Euler average, Eq. (E3) or (E4).
The column "x" is the temperature in K.

The fourth-order curves at 0, 0.2 and 0.5 T disagree between 0.08 and 0.36 K.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

R = 8.31446261815324  # J/(mol K)
N_A_mu_B2 = 0.37514809612095706  # N_A μ_B²/k_B in emu K/mol
van_vleck = 0.0039  # emu/mol Nd, added in Fig. 7

for row in reference:
    run = result[row["model"]]
    calculated = run[row["power"]][run["T"].index(float(row["x"]))]
    if row["observable"] == "inverse":
        calculated = 1/(van_vleck + N_A_mu_B2*calculated)
    else:
        calculated *= R

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
