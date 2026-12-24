"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "92e59044242bdb4bd3479ab2bce502a519f894744c221cdff5f04108d9a1e1f5"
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

with open("result.json") as f:
    data = json.load(f)

with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["channel", "L", "M", "paper", "spread", "exponent", "difference"])
    for row in rows:
        name = row["channel"]
        target = float(row["source"])
        chi = data[name]["chi"]
        assert len(chi) == 15 and chi[0] == 0 and not any(chi[1::2])
        # z = β². Strip the leading z, then form (1−z) d log(χ/z) / dz.
        derivative = glc.Series(chi[2::2]).logarithm().derivative().coefficients
        biased = np.convolve([1, -1], derivative)[:6]
        for l, m in [(2, 3), (3, 2)]:
            fit = glc.pade(biased, l, m)
            if any(0 < z.real <= 1 and abs(z.imag) < 1e-9 for z in fit.poles):
                raise ValueError("Pole between z = 0 and z = 1")
            value = fit.evaluate(1)
            out.writerow([name, l, m, target, row["spread"], value, value-target])
        # In this limit the biased magnetization series is constant.
        moment = glc.Series(data[name]["moment"][::2])
        slope = moment.logarithm().derivative().coefficients
        print(name, "biased magnetization series", np.convolve([-1, 1], slope)[:-1])
