import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "95ee7fe3453ebc9f3a5163e07344a71bb31f723b52f2b337921c1e633b362e0d"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

def require(condition, message):
    if not condition:
        raise ValueError(message)

import csv, json, math
from fractions import Fraction
import glc

with open("result.json") as f:
    data = json.load(f)
values = {}
def require(ok, message):
    assert ok, message
def endpoint(fit, scale, count):
    # Integrate the smooth remainder of the log derivative. λ = 1−u³
    # cancels the endpoint factor (1−λ)^(-2/3) in the outer integral.
    log_amplitude = total = 0
    for j in range(count):
        u = 1-(j+.5)/count
        x = 1-u**3
        step = 3*u*u*fit.evaluate(x)/count
        total += 3*x*scale*math.exp(log_amplitude+step/2)/count
        log_amplitude += step
    return total


r = glc.Result(data)
q = data["input"]["expansion"]["momenta"]
require(len(q) > 16 and data["computed_order"] == 7, "Momentum mesh or order")


def onsite(rows):
    # Divide out the two-site average and normalize by <(Sz)^2> = 1/4.
    return [8*math.fsum(c)/len(q) for c in zip(*rows)]


one = onsite([r.series(f"one_particle_weight_q{i}_probe0").coefficients for i in range(len(q))])
# Pair amplitudes start at order one, so their square is known through eight.
two = onsite([pt.total_weight("left").coefficients for pt in r.pair_weight_series(q)])
require(len(two) == 9 and two[:2] == [0, 0], "Pair onset")
require(all(abs(one[j]+two[j]-int(j == 0)) < 1e-13 for j in range(4)), "Sum rule")
# Strip the zero at the origin before taking log(I₂′/λ).
pair = glc.Series(glc.Series(two).derivative().coefficients[1:])

for row in csv.DictReader(open("reference.csv")):
    table, label = row["model"].split("_")
    m,n = map(int,label)
    series = glc.Series(one) if table == "I" else pair
    dlog = series.logarithm().derivative()
    quantity = row["observable"]
    if quantity == "biased_exponent":
        fixed = dlog*glc.Series([-1,1]+[0]*(dlog.order-1))
        value = fixed.pade(m,n).evaluate(1)
    elif quantity == "integral":
        smooth = glc.pade([v-2/3 for v in dlog.coefficients], m,n)
        assert not any(0<p.real<=1 and abs(p.imag)<1e-10 for p in smooth.poles)
        value = endpoint(smooth,pair.coefficients[0],16384)
        assert abs(value-endpoint(smooth,pair.coefficients[0],8192)) < 2e-9
    else:
        fit = series.dlog_pade(m,n)
        pole = min((p for p in fit.poles if p.real>0 and abs(p.imag)<1e-10),key=lambda p:p.real)
        value = pole.real if quantity=="pole" else glc.pade_residue(fit,pole).real
    values[row["model"],quantity,7] = value

with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
rows = []
for row in refs:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    residual = float(actual) - float(Fraction(row["source"]))
    assert math.isfinite(residual)
    status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    rows.append(dict(row, actual=actual, residual=residual, status=status))
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
