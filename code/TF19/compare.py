import csv
import json
from fractions import Fraction as F

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['model', 'observable', 'power', 'source', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 4]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "691b058d2083fce92753f481f89ebbd8cd941ac65bac1dfbe4810670940c1d0d":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

def value(model, observable, n):
    if observable == "energy":
        return (data["energy"][n] - .5*(n == 0))/2
    return data["gamma"][0]["energy"][n]

with open("reference.csv") as ref, open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["model", "observable", "power", "source", "tolerance", "actual", "residual", "decision"])
    for model, observable, power, source, tol in list(csv.reader(ref))[1:]:
        actual = value(model, observable, int(power))
        target, bound = F(source), F(tol)
        if not bound:
            actual = F(actual)
        elif not isinstance(actual, (int, F)):
            target, bound = float(target), float(bound)
        diff = actual - target
        decision = "inside" if abs(diff) <= bound else "outside"
        writer.writerow([model, observable, power, source, tol, actual, diff, decision])
        if decision == "outside":
            print(model, observable, power, diff)
