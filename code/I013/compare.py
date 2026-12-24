import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ba2587827de955040ab1db875c43b7f91fd3331f9f2566f05dd72bc8f8f79b7c"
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


from collections import defaultdict
from math import fsum
import glc
import csv, json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

values = {}
for t in (0, 1):
    name = f"triangular_t{t}"
    for quantity in ("energy", "observable"):
        for n, v in enumerate(data[name][quantity]):
            # Restore the constant t(1−λ)/2 in Eqs. (7)–(8).
            if quantity == "energy" and n < 2:
                v += (1-2*n)*t/2
            values[name, quantity, n] = v

result = glc.Result(data["magnon"])
assert result.order == 9 and result["auxiliary_field"] == [1]
# Each cosine harmonic collects the full reflection orbit of its hopping.
terms = defaultdict(list)
for (a, b, (u, v, z)), series in result.hopping.items():
    assert a == b == z == 0
    m, n = max((abs(2*u-v), abs(v)), (abs(2*v-u), abs(u)), (abs(u+v), abs(u-v)))
    for r, v in enumerate(series):
        assert abs(v.imag) < 2e-13
        if n <= r and m+n <= 2*r:
            terms[r, m, n].append(v.real)
        else:
            assert abs(v.real) < 2e-13
for (r, m, n), orbit in terms.items():
    size = 1 if m == 0 else 6 if n == 0 or m == 3*n else 12
    assert len(orbit) == size and max(orbit)-min(orbit) < 1e-12
    values["triangular_t1", f"c_{m}_{n}", r] = fsum(orbit)

results = []
for row in targets:
    k = row["model"], row["observable"], int(row["power"])
    actual = values[k]
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
