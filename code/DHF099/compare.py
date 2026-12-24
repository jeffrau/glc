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
if sha256(json.dumps(keys).encode()).hexdigest() != "7be2dfe098a4683b256790386440c19dc32cd0b76950b8b6f112ffa5abcc577e":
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

grid = [-1, -0.5, 0.5, 1]
hops = {key: {tuple(h["delta"][:2]): h["coefficients"] for h in result["hopping"]
              if h["a"] == h["b"] == 0} for key, result in data.items()}

def value(model, observable, n):
    label, power, u, v = observable.split("_")
    delta = int(label[1]), int(label[2])
    def amplitude(i, j):
        return hops[f"{i}{j}"].get(delta, [(0, 0)]*4)[n][0]
    # Recover the coefficient of u^a v^b in the hopping amplitude.
    rows = [polynomial(grid, [amplitude(i,j) for j in range(4)]) for i in range(4)]
    return float(polynomial(grid, [r[int(v[1:])] for r in rows])[int(u[1:])])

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
