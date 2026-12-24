"""Table II. Compare one right-angle corner. The doubled value is a diagnostic."""
import csv
import json

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['observable', 'power', 'source', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 3]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "9eff9bc233fa0b6b0cfb4731d27cb07a2fb4d2ee00f4108c44b1066e5be598c2":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as ref, open("comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["observable","power","source","tolerance","actual","residual","decision","two_corners"])
    for observable, power, source, tol in list(csv.reader(ref))[1:]:
        n = int(power)
        terms = data[observable]
        value = terms[n] if n < len(terms) else None
        diff = value - float(source) if value is not None else None
        decision = "open" if diff is None else "inside" if abs(diff) <= float(tol) else "outside"
        pair = 2*value if observable == "corner" and value is not None else None
        writer.writerow([observable, n, source, tol, value, diff, decision, pair])
        if decision == "outside":
            print(observable, n, diff)
