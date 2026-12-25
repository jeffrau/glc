"""Compare with the curve NLC2 in Fig. 2(b) of Benton, Phys. Rev. Lett. 121, 037203 (2018).

Inverse susceptibility in mol Pr/emu against the temperature "x" in K. Only the piece from 3.31 to
3.37 K is compared, where no measured point covers the curve. The paper averages over 10⁶
realizations of the random fields and this calculation over 16 sets of 128 fields. The column
"simulation_se" is the standard error of this calculation, and "resolution" is that of the figure.
The paper gives no error for its average, so the rows are not graded.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    chi = np.array(json.load(f))  # meV⁻¹, one row for each set of random fields
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

mu_eff = 2.45  # μ_B
k_B = 0.08617333262145  # meV/K
N_A_mu_B2 = 0.37514809612095706*k_B  # N_A μ_B² is 0.3751 emu K/mol, here in emu meV/mol
chi *= N_A_mu_B2*mu_eff**2

mean = chi.mean(axis=0)
error = chi.std(axis=0, ddof=1)/np.sqrt(len(chi))
within = 0
for i, row in enumerate(reference):
    calculated = 1/mean[i]
    residual = calculated - float(row["source"])
    within += abs(residual) <= float(row["resolution"])
    row.update(actual=calculated, residual=residual, simulation_se=error[i]/mean[i]**2,
               status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(within, "of", len(reference), "within the resolution of the figure")
