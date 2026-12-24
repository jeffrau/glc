import csv
import json
from fractions import Fraction as F
from decimal import Decimal

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['model', 'observable', 'power', 'source', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 4]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "e6f0c237fdeeeb516f6615334037816eb5b1be6ace9cb3e476a18eb35cf96404":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

def value(model, observable, n):
    # Tables III and IV give the sum for two right angles. GLC returns one.
    # See arXiv:1406.0185v2, note 38. Straight boundaries need no factor.
    return data[observable][n] * (2 if observable in ("high_corner", "low_corner") else 1)

with open("reference.csv") as ref, open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["model", "observable", "power", "source", "tolerance", "actual", "residual", "decision"])
    for model, observable, power, source, tol in list(csv.reader(ref))[1:]:
        actual = value(model, observable, int(power))
        bound = Decimal(tol)
        diff = Decimal(str(actual)) - Decimal(source)
        decision = "inside" if abs(diff) <= bound else "outside"
        writer.writerow([model, observable, power, source, tol, actual, diff, decision])
        if decision == "outside":
            print(model, observable, power, diff)
