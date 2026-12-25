"""Compare with the three bands in Flynn and Singh, Phys. Rev. B 100, 121108 (2019), Fig. 2(b).

The energies are in units of the field B along the path Γ-M-K-Γ. The paper does not say at which
order it stops. A point agrees if the sums through every order from 1 to 13 lie within the drawn
line. "actual" is the sum through order 13. The field and the in-plane part of D make directions in
the zone unequal, and the paper does not say which M and K it uses. The path here goes through
M = (0, -1/2) and K = (1/3, -1/3). It and its mirror image are the only ones that fit the figure.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    hopping = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# "column" counts pixels across the journal's image. Γ, M, K and Γ are at the ticks below.
# "x" is the same position as a fraction of the path.
ticks = [910, 1132, 1260.5, 1515]
corners = np.array([[0, 0], [0, -1/2], [1/3, -1/3], [0, 0]])  # reciprocal lattice units
column = np.array([int(row["column"]) for row in reference])
q = np.stack([np.interp(column, ticks, component) for component in corners.T], axis=1)

# Bloch matrix of each order, summed through orders 1 to 13. Its eigenvalues are the bands.
H = np.zeros((len(q), 14, 3, 3), complex)
for t in hopping:
    amplitude = np.array(t["real"]) + 1j*np.array(t["imag"])
    H[:, :, t["i"], t["j"]] += np.outer(np.exp(2j*np.pi*(q @ t["R"])), amplitude)
bands = np.linalg.eigvalsh(H.cumsum(axis=1)[:, 1:])

for row, energies in zip(reference, bands):
    calculated = energies[:, ["lower", "middle", "upper"].index(row["observable"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated[-1], residual=residual[-1],
               status="match" if np.all(abs(residual) <= float(row["tolerance"])) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
