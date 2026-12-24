"""Fig. 2(b). Reference energies and half-widths from the printed curves."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "896016abc575b013e9adbd8a4e2ac2ae3cd06830e70a2db25a2d65e5d47bf7b3"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")

import glc
import numpy as np

# Journal raster columns at Γ, M, K, Γ, in reciprocal lattice coordinates.
columns = np.array([int(r["column"]) for r in rows])
vertices = np.array([[0,0], [0,-.5], [1/3,-1/3], [0,0]])
q = np.stack([np.interp(columns, [910,1132,1260.5,1515], v) for v in vertices.T], axis=1)
h = np.zeros((len(q), 14, 3, 3), complex)
for (i, j, shift), terms in glc.Result.load("result.json").hopping.items():
    h[:, :, i, j] += np.outer(np.exp(2j*np.pi*(q @ shift[:2])), terms)
if np.max(abs(h-h.conj().swapaxes(-1,-2))) > 1e-12:
    raise ValueError("Non-Hermitian hopping")
# Diagonalize each partial sum separately. Compare to the stroke midpoint.
bands = np.linalg.eigvalsh(h.cumsum(axis=1)[:, 1:])
for r, levels in zip(rows, bands):
    energies = levels[:, int(r["band"])]
    delta = energies - float(r["source"])
    fits = np.all(abs(delta) <= float(r["tolerance"]))
    r.update(actual=energies[-1], residual=delta[-1], order_values=json.dumps(energies.tolist()),
             spread_pixels=np.ptp(energies)*332/.30, status="match" if fits else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
