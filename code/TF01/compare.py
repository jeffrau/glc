import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a89b9aee9066282ecccfeaf17b022f78272b1d5f2fa6515970ce98434f311324"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Tables 1, 5 and 7. Test field derivatives with two step sizes and compare zero-field moments and energy."""

import json
import math
from decimal import Decimal


ORDERED = {"chain": (20, 512), "square": (16, 256), "triangle": (14, 128)}
DERIVATIVES = ("chi", "-dchi/dh", "d2chi/dh2")
GRIDS = (range(-6, 7), range(-12, 13, 2))
SAMPLES = sorted(set().union(*GRIDS))


def ordered_checks(runs, values, published):
    convergence = []
    for lattice, (order, step) in ORDERED.items():
        model = "tf_" + lattice
        direct = coefficients(
            runs[model if lattice == "chain" else "field_" + model], "susceptibility"
        )
        scale = 2 if lattice == "chain" else 1
        source = published[lattice]
        samples = {i: coefficients(runs[f"{model}_h{step}_{i}"], "observable") for i in SAMPLES}
        for n in range(order // 2):
            power = 2 * n + 2
            # At fixed lambda power M(h) is not polynomial. These are numerical
            # derivatives, even though the existing interpolator retains exact ratios.
            fits = [
                monomials([i / step for i in grid], [samples[i][power] for i in grid])
                for grid in GRIDS
            ]
            for k, (obs, factor) in enumerate(zip(DERIVATIVES, (1, -2, 6), strict=True), 1):
                x, coarse = (float(fit[k] * scale * factor) for fit in fits)
                ref = source[obs][n]
                unit = 10.0 ** Decimal(ref).as_tuple().exponent
                delta = abs(x - coarse) / unit
                if not delta <= 0.1:
                    raise ValueError(f"Unstable TF01 field derivative {model} {obs} at {n}")
                native = direct[power] if k == 1 and power < len(direct) else None
                if native is not None and not math.isclose(x, native, rel_tol=2e-11, abs_tol=2e-12):
                    raise ValueError(f"TF01 direct response mismatch {model} at {n}")
                convergence.append(
                    dict(
                        model=model,
                        observable=obs,
                        power=n,
                        lambda_order=power,
                        step=1 / step,
                        fine=x,
                        coarse=coarse,
                        change_in_last_units=delta,
                        native_susceptibility=native,
                    )
                )
                values[model, obs, n] = x
    return convergence


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
published = {m: {obs: [] for obs in DERIVATIVES} for m in ORDERED}
for row in sorted(references, key=lambda row: int(row["power"])):
    if row["observable"] in DERIVATIVES:
        published[row["model"][3:]][row["observable"]].append(row["source"])
values = {}
write_csv("convergence.csv", ordered_checks(data, values, published))
for key in keys:
    model, obs, n = key
    if obs == "M":
        values[key] = coefficients(data[model], "observable")[2 * n]
    elif obs == "C":
        # For row n the curvature uses the energy coefficient at λ^(2n+2).
        m = 2 * (n + 1)
        values[key] = -m * (m + 1) * coefficients(data[model], "energy")[m]

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
