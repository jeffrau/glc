import csv
import json
from fractions import Fraction as F
import math

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['model', 'observable', 'power', 'source', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 4]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "9cec11af6baf665e79da73939a67ce3ec15ffa9bb4b5c3e5ed3e7ad8820c1080":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

def polynomial(nodes, samples):
    # Newton divided differences, converted to monomial coefficients.
    c = list(map(F, samples))
    x = list(map(F, nodes))
    for step in range(1, len(c)):
        for i in range(len(c)-1, step-1, -1):
            c[i] = (c[i]-c[i-1])/(x[i]-x[i-step])
    p = [c[-1]]
    for a, b in reversed(list(zip(x[:len(c)-1], c[:-1]))):
        p = [u - a*v for u, v in zip([b]+p, p+[0])]
    return p

def value(model, observable, n):
    degree = int(observable.split("^")[1])
    if observable.startswith("energy"):
        grid = [0, 8, -8, 2, -2, 6, -6, 5, -5]
        nodes = [F(i, 8) for i in grid]
        values = [F(data[f"energy_{i}"]["series"]["energy_per_site"]["coefficients"][n])
                  / (1-2*x)**2 for i, x in zip(grid, nodes)]
    else:
        grid = [0, 8, -2, 10, 2, 6, 4]
        nodes = [1-F(i, 4) for i in grid]
        distance = int(observable.split()[1])
        values = [math.fsum(h["coefficients"][n][0] for h in data[f"dispersion_{i}"]["hopping"]
                            if h["a"] == h["b"] == 0 and abs(h["delta"][0]) == distance)
                  for i in grid]
    return float(polynomial(nodes, values)[degree])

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
