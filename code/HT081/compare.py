"""Figs. 1–3. Signed differences are GLC minus the paper at the same order."""
import glc
import numpy as np
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "0d51262635a6f6b0049ab7ef0682a8fdb9b695842be686c3a16aea75419b8130"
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

with open("result.json") as f:
    data = json.load(f)

# Eq. (2) gives Szz. Test Fig. 3 as 3 Szz, the isotropic dot product.
# For paths, x in reference.csv is (sample index - 1)/200. Insets use T.
# Each tolerance is half the vertical stroke width in the plotted units.
# Positions 0–5 label I, II, III, IV, V, I in primitive reciprocal coordinates.
nodes = np.array([[0,0,0], [.25,.25,-.25], [.5,.5,.5], [0,0,1], [.25,.25,.25], [0,0,0]])
fits = {}
for model, s in data.items():
    if "chi" in s:
        fits[model, "chi"] = glc.pade(s["chi"], 6, 5)
    if "heat" in s:
        fits[model, "heat"] = glc.pade(s["heat"], 5, 6)
    if "zz" in s:
        delta = np.array([p["delta"] for p in s["zz"]])
        coeff = np.array([p["coefficients"] for p in s["zz"]])
        zz = (coeff[:,:,0] + 1j * coeff[:,:,1]) @ (0.5 ** np.arange(10))
        fits[model, "path"] = delta, zz

for row in rows:
    model, obs, x = row["model"], row["observable"], float(row["x"])
    if obs == "Fig 3 path":
        k = min(int(x), 4)
        q = nodes[k] + (x-k) * (nodes[k+1] - nodes[k])
        delta, zz = fits[model, "path"]
        actual = 3 * (np.exp(2j * np.pi * (delta @ q)) @ zz).real
    elif obs == "Fig 3 inset":
        actual = 3 * np.polynomial.polynomial.polyval(1/x, data[model]["peak"])
    else:
        key = "chi" if obs.endswith("susceptibility") else "heat"
        actual = fits[model, key].evaluate(1/x)
    residual = actual - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
    row.update(actual=actual, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
