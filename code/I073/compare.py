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
if sha256(json.dumps(keys).encode()).hexdigest() != "16c8af1efbfef136f99cec4456a78475bed48de4a39066c84b93365826c8a2a0":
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
    nodes = [0, 1, -1, .5, -.5, .875, -.875, .25, -.25, .75]
    # Tχ shifts the index of the susceptibility series by one.
    samples = [data[f"grid_ladder_{i}"]["series"]["susceptibility_per_site"]["coefficients"][n+1]
               for i in range(n+1)]
    degree = int(observable.split("^")[1])
    return float(polynomial(nodes, samples)[degree])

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
