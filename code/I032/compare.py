"""Compare with Singh, Fisher and Shankar, Phys. Rev. B 39, 2562 (1989).

Eq. (2.1) is S_zz = Σ_j (-1)^j (<Sᶻ_0 Sᶻ_j> - <Sᶻ_0><Sᶻ_j>) in powers of x = 1/Δ².
Eq. (2.2) is S_+- in powers of y = 1/Δ, defined in Eq. (1.3) as
    S_+- = Σ_j (-1)^j (<Sˣ_0 Sˣ_j> + <Sʸ_0 Sʸ_j>).
The paper uses Pauli matrices, so its correlations are four times those of spin 1/2.
The x and y terms are equal by symmetry about the z axis.

Eq. (2.2) starts at 1. The definition gives 2 at y = 0, where only j = 0 contributes.
The comparison follows the definition. The last line printed is for one component alone.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {
    "Szz": [4*c for c in result["zz"][::2]],  # only even powers of y
    "Splusminus": [4*2*c for c in result["yy"]],
}
one_component = 0
for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    source, tolerance = float(row["source"]), float(row["tolerance"])
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")
    if row["observable"] == "Splusminus":
        one_component += abs(calculated/2 - source) <= tolerance

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With one transverse component,", one_component, "of the 13 terms of Eq. (2.2) agree")
