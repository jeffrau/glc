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
if sha256(json.dumps(keys).encode()).hexdigest() != "eeba98f2dc52b3370e21750092087ec7be72782aa0df244234be93a5d707d6e0":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

def coefficient(result, name, n):
    return result["series"][name + "_per_site"]["coefficients"][n]

def value(model, observable, n):
    if model == "rung_isotropic":
        result = data["rung9"]
        if observable == "energy":
            return coefficient(result["ground" if n == 9 else "rung_y0_5"], "energy", n)
        distance = int(observable.split()[1])
        return math.fsum(h["coefficients"][n][0] for h in result["rung_y0_5"]["hopping"]
                         if h["a"] == h["b"] == 0 and abs(h["delta"][0]) == distance)
    if model.startswith("ladder_"):
        leg = model[-1]
        order = 14 if leg == "2" else 13
        return coefficient(data[f"thermal{order}_{leg}_0"]["dhf006_" + model], observable, n)

    label = model.removeprefix("ordered_ladder_")
    if observable == "chi_perp":
        order = 13 if label.startswith("2") else 11
        return coefficient(data[f"perp{order}_{label}"][model + "_chi_perp_sites"], "susceptibility", n)
    if observable != "chi_parallel":
        return coefficient(data["fields_" + label][label + "_0"], observable, n)
    # Central field derivative, step 1/2048 in the spin convention.
    fields = data[("fields14_" if label == "2_-1" else "fields_") + label]
    def moment(j):
        return F(coefficient(fields[f"{label}_{j}"], "observable", n))
    weights = [F(4,5), -F(1,5), F(4,105), -F(1,280)]
    return float(2048*sum(c*(moment(j)-moment(-j)) for j, c in enumerate(weights, 1)))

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
