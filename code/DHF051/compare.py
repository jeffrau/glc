"""Trebst et al., Figs. 1–3 (Figs. 2–4 in the preprint).
Figure 1 shows the ladder singlet energy. Figure 2 shows binding energies at
δ = 0.6. Figure 3 multiplies S₂ by 10 and T₂ by 25 at K = π/2.
"""
import csv
import json

with open("result.json") as file:
    spectra = {(panel, n, x): (edge, levels) for panel, n, x, edge, levels in json.load(file)}
with open("reference.csv") as file:
    reference = list(csv.DictReader(file))

for row in reference:
    panel, branch = row["panel"], row["branch"]
    x, n = float(row["x"]), int(row["power"])
    if panel == "fixed" and x == 1:
        value = 0.0  # isolated dimers
    else:
        edge, levels = spectra[panel, n, x]
        mult = 1 if branch[0] == "S" else 3
        energy = sorted(e for m, e in levels if m == mult)[int(branch[1])-1]
        value = energy
        if panel == "binding":
            value = 1.6*(edge-energy)
        if panel == "fixed":
            value = (1+x)*(edge-energy)*{"S2": 10, "T2": 25}.get(branch, 1)
    difference = value - float(row["source"])
    row.update(actual=value, residual=difference,
               status="match" if abs(difference) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(r["status"] == "match" for r in reference), "of", len(reference), "agree")

