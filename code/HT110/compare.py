import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "9679e230c4da0415c4f346626244300c370a064ff5fcf2472cad9f7e48731f0f"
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


"""Uniform susceptibility through β^10. β = 1/T in units of |J1|."""
import csv, json
from functools import lru_cache
from fractions import Fraction as F
import glc
from numpy.polynomial import Polynomial

with open("result.json") as f:
    grid = {tuple(map(F,k.split(","))): list(map(F,v)) for k,v in json.load(f).items()}

# Reserve this entire solve so neither lookup nor interpolation can use it.
held_out = grid.pop((F(1,2),3,2))

def susceptibility(spin, j1, j2):
    if (spin,j1,j2) in grid:
        return [0]+grid[spin,j1,j2]
    # [β^k] Tχ is homogeneous of degree k. The pure second shell fixes its top term.
    points = [(b/a, a, v) for (s,a,b),v in grid.items() if s==spin and a]
    assert len(points) >= 9
    terms = [0]
    for k, top in enumerate(grid[spin,0,1]):
        value = top*j2**k
        for x,a,v in points[:k]:
            term = v[k]/a**k-top*x**k
            for z,_,_ in points[:k]:
                if z!=x:
                    term *= (j2-z*j1)/(x-z)
            value += term*j1
        terms.append(value)
    return terms

assert susceptibility(F(1,2),F(3),F(2))[1:] == held_out

@lru_cache(None)
def fit(s,a,b,m):
    chi = susceptibility(s,a,b)
    assert len(chi)==11
    return glc.pade(glc.Series(list(map(float,chi))),m,10-m)

@lru_cache(None)
def peak(s,a,b,m):
    r = fit(s,a,b,m)
    p,q = Polynomial(r.numerator),Polynomial(r.denominator)
    # Select the broad peak. Discard pole-adjacent extrema within 10% in beta.
    roots = (p.deriv()*q-p*q.deriv()).roots()
    valid = [x.real for x in roots if abs(x.imag)<1e-7 and x.real>0
             and all(abs(x.real-v)>.10*x.real for v in r.poles)
             and (p.deriv(2)(x.real)*q(x.real)-p(x.real)*q.deriv(2)(x.real))<0
             and r.evaluate(x.real)>0]
    if not valid:
        raise ValueError((s,a,b,m,roots))
    beta = max(valid, key=r.evaluate)
    return 1/(beta*float(s*(s+1))), r.evaluate(beta)

with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
for row in refs:
    s,a,b,m = (F(row["spin"]),F(row["j1"]),F(row["j2"]),int(row["numerator"]))
    if row["kind"]=="curve":
        beta=1/(float(row["x"])*float(s*(s+1)))
        r=fit(s,a,b,m)
        assert not any(abs(x.imag)<1e-8 and 0<x.real<=beta for x in r.poles)
        value=r.evaluate(beta)
    else:
        value=peak(s,a,b,m)[row["kind"]=="height"]
    diff=value-float(row["source"])
    row.update(actual=value,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch")
with open("comparison.csv","w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=refs[0])
    writer.writeheader()
    writer.writerows(refs)
