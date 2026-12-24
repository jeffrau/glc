import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6152b16488c8cab5d0302dca06ddbe4f29014eb6d0ac661e4ea9fefed7861d3f"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

import numpy as np

def triplet(result):
    # One triplet per plaquette. Check every hopping block is scalar before Fourier summing.
    blocks = [{}, {}, {}]
    for hop in result["hopping"]:
        assert hop["a"] == hop["b"]
        blocks[hop["a"]][tuple(hop["delta"][:2])] = [complex(*z) for z in hop["coefficients"]]
    for block in blocks[1:]:
        assert block.keys() == blocks[0].keys()
        assert all(np.allclose(block[r], blocks[0][r], rtol=0, atol=1e-11) for r in block)
    shifts = np.array(list(blocks[0]))
    coefficients = np.array(list(blocks[0].values()))
    assert coefficients.shape[1] == result["computed_order"]+1
    def dispersion(x):
        k = (x,0) if x <= 1 else (1,x-1) if x <= 2 else (3-x,3-x)
        values = np.exp(1j*np.pi*(shifts @ k)) @ coefficients
        assert np.max(abs(values.imag)) < 1e-11
        return values.real
    return dispersion

bands = {k:triplet(r) for k,r in data.items()}
# The fifth-order gap fixes a fourth-order logarithmic derivative.
gap = glc.Series(bands["0.2"](0))
l0,l1,l2,l3,l4 = (gap.derivative()/gap).coefficients
pole = l3/l4
assert abs(gap.dlog_pade(3,1).poles[0]-pole) < 1e-11

for row in rows:
    key = row["model"]
    n = int(row["power"])
    j = float(row["J1"])
    path = float(row["x"]) if row["observable"].startswith("path") else 0
    coefficients = bands[key](path)
    assert len(coefficients) > n
    if row["observable"].startswith("dlog"):
        # Integrate l0+l1*x+l2*x²+l3*x³/(1−x/pole) up to the first pole.
        assert n == 5 and 0 <= j < pole
        u = j/pole
        integral = l0*j+l1*j**2/2+l2*j**3/3-l3*pole**4*(math.log1p(-u)+u+u*u/2+u**3/3)
        value = math.exp(integral)
    else:
        value = float(np.polynomial.polynomial.polyval(j, coefficients[:n+1]))
    control = ""
    if n == 4:
        external = bands.get("cut"+key,bands[key])(0)
        control = float(np.polynomial.polynomial.polyval(j,external))
    row.update(omit_internal=control, diagnostic_residual=control-float(row["source"]) if control!="" else "",
               closure=pole if row["observable"].startswith("dlog") else "")
    delta = value - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=delta, status=status)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
