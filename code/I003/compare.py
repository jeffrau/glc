import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "2d143862549a88ac0cdaf1f3138f7382380d825fadc6af24b7b10a05e09e7ad8",
    "plane-reference.csv": "321aa42c243d78ecfb10b557c75c230a137324874f93a6e90f0a280361fb8acd"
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



def sensitivity(row, series, numerator, point=1, scale=1, shift=0):
    import glc
    denominator = len(series) - numerator - 1
    def fit(change):
        return glc.pade(series, numerator + change, denominator - change)
    poles = [z.real for z in fit(0).poles if z.real > 0 and abs(z.imag) < 1e-9]
    row.update(first_positive_pole=min(poles, default=""),
               lower_numerator=scale*fit(-1).evaluate(point) + shift,
               higher_numerator=scale*fit(1).evaluate(point) + shift)

def check_base():
    """Figs. 2–5. Evaluate one near-diagonal Padé at λ = 1 with no fit selection."""
    import csv
    import json
    import glc

    with open("result.json") as f:
        data = json.load(f)["base"]

    with open("base-reference.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        obs, x = row["observable"], float(row["x"])
        D = 1 if obs == "axis" else x
        result = data[f"{D:g}"]
        if obs in ("energy", "moment"):
            series = result[obs]
        else:
            series = result["magnon"][round(10*x) if obs == "axis" else 0]
        # A sublattice rotation reverses λ. Keep the endpoint zero at order eleven.
        assert len(series) == int(row["power"]) + 1 and max(map(abs, series[1::2])) < 1e-10
        value = glc.pade(series[::2], 3, len(series[::2])-4).evaluate(1)
        if obs == "energy":
            value += D
        sensitivity(row, series[::2], 3, shift=D if obs == "energy" else 0)
        row.update(actual=value, residual=value-float(row["source"]), status="ungraded")

    with open("base-comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


check_base()

def check_plane():
    """Planar modes. The authors do not give Padé degrees."""
    import csv
    import glc
    import json

    with open("result.json") as f:
        data = json.load(f)["plane"]
    with open("plane-reference.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        a = data[row["model"]][round(10*float(row["x"]))]
        assert len(a) == 11 and max(map(abs, a[1::2])) < 1e-10
        value = glc.pade(a[::2], 3, 2).evaluate(1)
        sensitivity(row, a[::2], 3)
        row.update(actual=value, residual=value-float(row["source"]), status="ungraded")
    with open("plane-comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


check_plane()
