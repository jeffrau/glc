# Tables I–IV and VII. Each tolerance is half the last printed unit.
import csv
import json

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['model', 'observable', 'power', 'source', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 4]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "14c9428db297a432e5ee4845b74ebffcb9f293ddf28c99f2e4bfde2a6efbe696":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

series = {"two": {"lnZ": data["two"]["lnZ"]}, "four": {"lnZ": data["four"]["lnZ"]},
          "response": {k: data[k] for k in ("chixx_over_beta", "chiyy_over_beta")},
          "equal": {k: data[k] for k in ("C2_x", "C2_y")},
          "uniform": {"chi111_over_beta": data["chi111_over_beta"]}}

with open("reference.csv") as ref, open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["table", "model", "series", "power", "source", "tolerance", "actual", "residual", "decision"])
    for model, table, power, source, tolerance in list(csv.reader(ref))[1:]:
        for name, values in series[model].items():
            n = int(power)
            actual = error = None
            decision = "open"
            if n < len(values):
                actual = values[n]
                error = actual - float(source)
                decision = "inside" if abs(error) <= float(tolerance) else "outside"
            writer.writerow([table, model, name, n, source, tolerance, actual, error, decision])
            if decision != "inside":
                print(table, name, n, decision, error)
