import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "figure-reference.csv": "e33f3052fe60456c08900546d20c27ce09b982f070aba9535b61d39c4faec789",
    "reference.csv": "fd55e8575565ade95ff28a4d13dcf6cc9541e83684b307167e6953761141871d"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")

import csv, json, math
from fractions import Fraction
def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def curve_point(row, actual, source, width=None, *, pade=None, **details):
    source = float(source)
    lo, hi = (float(row['low']), float(row['high'])) if width is None else (source - float(width), source + float(width))
    require(math.isfinite(actual) and lo <= source <= hi, f'Invalid figure data {row}')
    point = dict(row, actual=actual, residual=actual - source, raw_inside=lo <= actual <= hi)
    if pade is not None:
        require(math.isfinite(pade), 'Invalid Padé value')
        point.update(pade=pade, pade_residual=pade - source, pade_inside=lo <= pade <= hi)
    elif 'pade_degrees' in details:
        point.update(pade='', pade_residual='', pade_inside='')
    return dict(point, **details)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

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

"""Eqs. (7)–(10) and (12), Figs. 1–2.
Project the intensity and evaluate both figures at the displayed truncations.
"""
import json
import math
from fractions import Fraction as F


SAMPLES = (12, 16)


def read_series(r, name):
    s = r["series"][name]
    values = s["coefficients"]
    if (s["known_order"] != r["computed_order"] or len(values) != r["computed_order"]+1
            or not all(map(math.isfinite, values))):
        raise ValueError(f"Incomplete {name} series")
    return values


def projection(samples, k, trig=math.cos):
    size = len(samples)
    return (2 if k else 1)*math.fsum(x*trig(math.tau*i*k/size) for i, x in enumerate(samples))/size


def intensity_data(runs, mode):
    count = SAMPLES[mode]
    r = runs[f"weights{mode}"]
    samples = [read_series(r, f"one_particle_weight_q{i}_probe0") for i in range(4*count)]
    terms = {}
    for n in range(5):
        mu, nu, d2, mean = [], [], [], []
        for i in range(count):
            a, b, c, d = (2*w[n] for w in samples[4*i:4*i+4])
            mu.append(c-a)
            nu.append((b-d)/2)
            d2.append((a+c-b-d)/4)
            mean.append((a+b+c+d)/4)
        # Define mu0 by the independent integral (12). It need not equal
        # minus twice the coefficient of cos(qd) if (10) is incomplete.
        terms["mu0", n] = 2*projection(mean, 0)
        for k in range(1, 5):
            terms[f"mu{k}", n] = projection(mu, k)
            terms[f"nu{k}", n] = projection(nu, k, math.sin)
        terms["Lambda_d2", n] = projection(d2, 0)
        terms["Lambda_a2", n] = projection(mean, 2)-terms["mu2", n]/2
    return terms


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

orders = {"weights0": 4, "weights1": 4, "curves": 10}
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
main, alternate = [intensity_data(data, mode) for mode in (0, 1)]
for key in keys:
    model, obs, n = key
    values[key] = main[obs, n]
for idx, x in main.items():
    close(x, alternate[idx], idx)
rows = []
figure_points = read_csv("figure-reference.csv")
for row in figure_points:
    i = 750*(int(row["figure"])-1) + int(row["i"])
    coeffs = read_series(data["curves"], f"one_particle_weight_q{i}_probe0")
    value = 2*math.fsum(x*float(row["coupling"])**j
                        for j, x in enumerate(coeffs[:int(row["order"])+1]))
    rows.append(curve_point(row, value, row["source"], .0042857))
write_csv("figure-comparison.csv", rows)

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
