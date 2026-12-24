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
    "reference.csv": "c7338d493d9fdd0a3bfdf07e1b3e45f2404c9ecb90ce3959bc38ddfafe2aa930"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
import glc

def equations(j):
    a, b, c, d = 2+7*j, 2+5*j, 1+3*j, 1+4*j
    E0 = -2*j-1
    E2 = -2*j**2/a
    E4 = -j**4/a**2*(1/(6*j)+4/c+12/(1+6*j)-46/a+56/(4+13*j))
    L0 = 8*j
    L2 = 4*(4*j**2/a-3*j**2/b)
    L4 = 4*(-j**4/b**2*(9/(8*j)+11/2+2/d-3/b+7/a+7/(2+10*j))
            +j**4/a**2*(1/(3*j)+4/c+11/(1+6*j)-61/a-7/(2+10*j)+56/(4+13*j))
            -7*j**4/((1+5*j)*b*a))
    Lg = -2*j**3*d/b**2
    Lc = -8*j**4*(3+4*j)/(b**2*d)
    T = (1+911*j/270+j**2*(16/a-181/(45*c))
         +4*j**3/3*(1/a**2-1/(20*c**2))+j**4/(2*c**3)
         +j**4/a**2*(9/(1+6*j)-13/a))
    Tg = -8*j**2/c*(1+j/(60*c)*(j+(4-33*j)/(3*c)))
    return E0, E2, E4, L0, L2, L4, Lg, Lc, T, Tg


q = [[0,0],[.5,-.5],[.5,0],[1/3,0]]
keys = [("E",0), ("E",2), ("E",4), ("L",0), ("L",2), ("L_offset",4),
        ("L_gamma2",4), ("L_cos_product",4), ("T_M_sum",4), ("T_Gamma_minus_M_sum",4)]
values, vertices = {}, {}
for name, run in data.items():
    j = float(name)
    result = glc.Result(run["longitudinal"])
    assert result["computed_order"] == 4
    if j == 2:  # Onsite reversals coincide with nearest-neighbour pairs here.
        branch, = run["transverse"][0]["branches"]
        vertices["LC4T",j] = sum(branch["energy"]), sum(equations(j)[8:])
        continue
    pair = result["isolated_pair"]
    assert [(s["a"],s["b"],s["relative"]) for s in pair["pair_types"]] == [(0,0,[0,0,0]),(1,1,[0,0,0])]
    e = result.energy.coefficients
    t, l = [], []
    for k, tr, lr in zip(q, run["transverse"], result.isolated_pair_series(), strict=True):
        assert k == tr["q"] == lr["q"]
        branch, = tr["branches"]
        pole, = lr.poles
        assert branch["multiplicity"] == pole.multiplicity == 2
        t.append(branch["energy"])
        l.append(pole.energy.coefficients)
    assert all(len(v) == 5 for v in [e,*t,*l])
    g, x, m, v = [s[4] for s in l]
    lc = m-x
    lg = g-m-lc
    assert abs(v-m-(lg+lc)/4) < 1e-11
    ref = equations(j)
    vertices["LC4L",j] = sum(l[0]), sum(ref[3:8])
    vertices["LC4T",j] = sum(t[0]), sum(ref[8:])
    if j == .4:
        actual = (e[0], e[2], e[4], l[0][0], l[0][2], m, lg, lc, sum(t[2]), sum(t[0])-sum(t[2]))
        values = dict(zip(keys,zip(actual,ref)))
        print("Transverse X minus M at orders two and four", t[1][2]-t[2][2], t[1][4]-t[2][4])
        print("Fourth-order diagonal residual",t[3][4]-t[2][4]-(t[0][4]-t[2][4])/4)

results = []
for row in targets:
    obs = row["observable"]
    if row["x"]:
        actual, formula = vertices[obs,float(row["x"])]
        status = "ungraded"
    else:
        actual, formula = values[obs,int(row["power"])]
        assert float(row["source"]) == formula
        status = "match" if abs(actual-formula) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=actual-float(row["source"]),status=status,formula=formula))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
