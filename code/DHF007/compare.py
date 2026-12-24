import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "734f94a00c2e22ab96ae908a4b5c75f12fddec23e581c9b9eac3caf78445eb7c"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r['hopping']:
        if h['a'] == h['b'] == flavor:
            d = h['delta'][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h['coefficients'][n]
                close(y, 0, 'imaginary hopping')
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def ladder_value(result, obs, n, *, per_cell=False, alternating=False):
    if obs == 'energy':
        return result['series']['energy_per_cell' if per_cell else 'energy_per_site']['coefficients'][n]
    if obs.startswith('dispersion '):
        return hopping_sum(result, n, harmonic=int(obs.split()[1]))
    require(obs in ('gap', 'boundary'), obs)
    return hopping_sum(result, n, staggered=(obs == 'gap') != alternating)

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Eqs. (28)–(30), (39), (60) and (61).
Strip the isolated-dimer form factor and resolve intensity and amplitude harmonics.
"""
import json
import math



def angular_average(values, harmonic):
    # Half-grid points (j+1/2) pi / M avoid the removable singularity at q=0.
    size = len(values)
    weights = [math.cos((j+.5)*math.pi*harmonic/size) for j in range(size)]
    factor = (2 if harmonic else 1) / size
    return [factor * math.fsum(a*b for a,b in zip(weights,row)) for row in zip(*values)]


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

with open("source.json", encoding="utf-8") as stream:
    metadata = json.load(stream)
orders = metadata["orders"]
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
r = data["input"]
grid = 4*(r["computed_order"]+2)
envelope = []
for j in range(grid):
    xs = r["series"][f"one_particle_weight_q{j}_probe0"]["coefficients"]
    envelope.append([4*x/(1-math.cos((j+.5)*math.pi/grid)) for x in xs])
amps = r["dynamics"]["probes"][0]["transition_amplitudes"]
left = [x for x in amps if x["b"] == 0]
bare = {x["a"]: complex(*x["coefficients"][0]) for x in left if not x["delta"][0]}
for key in keys:
    _, obs, n = key
    if obs.startswith("amplitude "):
        k = int(obs.split()[1])
        x = 4*math.fsum((bare.get(a["a"], 0).conjugate()*complex(*a["coefficients"][n])).real
                        for a in left if abs(a["delta"][0]) == k)
    elif obs.startswith("intensity "):
        x = angular_average(envelope, 2*int(obs.split()[1]))[n]
    else:
        x = ladder_value(r, obs, n, alternating=True)
    values[key] = x

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
