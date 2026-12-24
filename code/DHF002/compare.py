import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "8ab7facba55e051c252c01fe12e0cb5fc692a2dc40dc95d5d63bd74ae2f769f0"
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


def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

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

"""Supplementary Notes 5–6, Eqs. (9)–(12), (14), (18), (20) and (23).
Convert the field and intensity conventions and check the general-spin formulas.
"""
import json
import math
from decimal import Decimal
from fractions import Fraction as F



def printed_unit(literal):
    # The supplement truncates some decimals. Short exact constants such as
    # 0.125 and 2.0 do not receive a rounding allowance.
    value = Decimal(literal)
    return 0 if len(value.as_tuple().digits) < 6 else 10.0**value.as_tuple().exponent


def check_formula(poly, spin, value, label):
    expected = math.fsum(float(a)*spin**int(k) for k, a in poly.items())
    limit = math.fsum(printed_unit(a)*spin**int(k) for k, a in poly.items())
    if not abs(value-expected) <= limit + 2e-14*(1+abs(value)):
        raise ValueError(f"DHF002 general-spin formula differs at {label}: {value} vs {expected}")
    return expected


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
with open("DHF002.json", encoding="utf-8") as stream:
    source = json.load(stream)["data"]
gaps = {}
for s in range(1, 5):
    low, high = branches(data[f"weight{s}"], [[0, 0, 0]])[0]["branches"]
    require(low["energy"][1] < high["energy"][1], "Unresolved Γ branch")
    gaps[s] = low["energy"]
for key, ref in zip(keys, references, strict=True):
    model, kind, n = key
    if kind == "gamma_gap":
        values[key] = gaps[int(model[-1])][n]/math.sqrt(3)**n
        continue
    s = int(model[-1])
    probe = data[f"weight{s}"]
    energy = coefficients(data[f"energy{s}"], "energy")
    if kind == "energy":
        native = math.sqrt(3)*energy[n]
    else:
        # Odd sublattice parity selects only the lower Γ branch.
        point, = probe["dynamics"]["momenta"]
        low, high = point["band_tensors"]
        require(not any(point["q"]) and low[0][0][0] > 0 and abs(complex(*high[0][0])) < 1e-18,
                "Unexpected intensity in the upper band")
        weight = probe["series"]["one_particle_weight_q0_probe0"]["coefficients"]
        close(weight[1], 0, "linear weight")
        close(coefficients(probe, "energy")[n], energy[n], "probe energy", 2e-12)
        native = 6*weight[n]
    x = native/math.sqrt(3)**n
    values[key] = x
    if n <= 4:
        formula = source["general_"+kind].get(str(n))
        if formula:
            check_formula(formula, s/2, x, key)
    if kind == "weight" and s > 1 and n >= 2:
        # Eq. (23) scaling hypothesis. Preserve the literal comparison.
        scale = (2/(3*math.sqrt(3)))**n
        printed = float(F(ref["source"]))
        require(abs(x*scale-printed) <= float(ref["tolerance"]), f"Scaling failed at {key}")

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
