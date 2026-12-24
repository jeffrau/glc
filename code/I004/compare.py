import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ae0cf8e6f1ffb6aedeacb577d840012082f0ed0bc4e827de18458ee52625cd0f"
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


"""Figs. 1, 3, 4 and 6. Full-order Padé estimates. The authors omit the degree pairs."""
import csv
import json
from math import comb, sqrt
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))


def sensitivity(row, series, numerator, point=1, scale=1, shift=0):
    import glc
    denominator = len(series) - numerator - 1
    def fit(change):
        return glc.pade(series, numerator + change, denominator - change)
    poles = [z.real for z in fit(0).poles if z.real > 0 and abs(z.imag) < 1e-9]
    row.update(first_positive_pole=min(poles, default=""),
               lower_numerator=scale*fit(-1).evaluate(point) + shift,
               higher_numerator=scale*fit(1).evaluate(point) + shift)

for row in rows:
    obs, x = row["observable"], float(row["x"])
    if obs in ("band", "gap"):
        D = 2 if obs == "band" else -x
        point = data["large"][round(x*20) if obs == "band" else 20]
        branch, = point["branches"]
        assert branch["multiplicity"] == 2
        a = branch["energy"]
        value = D*glc.pade(a, 7, 7).evaluate(1/D)
    elif obs in ("field", "huse"):
        a = data["field"]
        if obs == "huse":  # λ = 2δ − δ², truncated through δ¹⁴
            a = [sum(a[j]*comb(j,n-j)*2**(2*j-n)*(-1)**(n-j)
                     for j in range((n+1)//2, n+1)) for n in range(15)]
        value = glc.pade(a, 7, 7).evaluate(1)
    else:
        if obs in ("defect", "defectgap"):
            D = 1 if obs == "defect" else x
            a = data[f"defect{D:g}"][round(x*20)+10 if obs == "defect" else (10 if D == 1 else 0)]
        else:
            a = data[f"{x:g}"]["energy" if obs == "energy" else "moment"]
        assert max(map(abs, a[1::2])) < 1e-10
        # The Néel series are even. A log derivative uses one power of λ².
        if obs == "pole":
            poles = glc.Series(a[::2]).dlog_pade(4, 4).poles
            value = sqrt(min(z.real for z in poles if z.real > 0 and abs(z.imag) < 1e-9))
        else:
            degree = (len(a)-1)//2
            value = glc.pade(a[::2], degree-degree//2, degree//2).evaluate(1)
    assert len(a) == int(row["power"]) + 1
    if obs in ("gap", "band"):
        sensitivity(row, a, 7, point=1/D, scale=D)
    elif obs in ("field", "huse"):
        sensitivity(row, a, 7)
    elif obs == "pole":
        row.update(first_positive_pole=value**2, lower_numerator="", higher_numerator="")
    else:
        sensitivity(row, a[::2], degree-degree//2)
    row.update(actual=value, residual=value-float(row["source"]), status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
