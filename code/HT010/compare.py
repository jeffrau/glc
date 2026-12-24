"""Table I. Expand ln Z/N and Tχ/N in x = −βJ/4."""
import csv
import json
from decimal import Decimal
from fractions import Fraction

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.json", newline="") as f:
    reference = json.load(f)
if sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest() != "bc7eaf5994a4a5c7327b9d532fd1b584e3c59022f1e41391e13456fc9cf1a106":
    raise ValueError("Changed reference inventory in reference.json")

with open("result.json") as f:
    series = json.load(f)["series"]
with open("reference.json") as f:
    printed = json.load(f)
log_z = series["log_partition_per_site"]
assert log_z["log_offset"] == {"argument": "4096", "multiplier": "1/12"}
a = log_z["coefficients"]
b = series["susceptibility_per_site"]["coefficients"][1:]

with open("comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["series","n","source","actual","residual","tolerance","decision"])
    for key, terms in [("a", a), ("b", b)]:
        for n, source in enumerate(printed[key]):
            if key == "a" and n == 0:
                writer.writerow([key, 0, "ln 2", "ln 2", 0, 0, "constant"])
                continue
            width = Fraction(10)**Decimal(source).as_tuple().exponent / 2
            value = Fraction(terms[n])*(-4)**n if n < len(terms) else None
            diff = value - Fraction(source) if value is not None else None
            status = "open" if diff is None else "inside" if abs(diff) <= width else "outside"
            if status == "inside" and (n == 0 or (key == "a" and n == 1)):
                status = "constant"
            writer.writerow([key, n, source, value, diff, width, status])
