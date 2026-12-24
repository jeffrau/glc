import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "44196d7549ba6b7f5e0f6d81c321e09c987d889b935ca7bdbf340fe24ba9eceb"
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

def key(row):
    return (row['model'], row['observable'], int(row['power']))

"""Recover homogeneous coefficients and evaluate the plotted susceptibility."""
import csv
import json
from fractions import Fraction as F
from math import comb, prod

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Newton basis binom(X,i) in ascending monomial powers.
basis = [[F(1)]]
for i in range(4):
    p = basis[-1]
    basis.append([(a-i*b)/(i+1) for a,b in zip([F(0)]+p, p+[F(0)])])
terms = {}
for kind,start,stop in [("chi",1,5), ("cv",2,4)]:
    for n in range(start,stop+1):
        d = n - (kind=="chi")
        for i in range(d+1):
            for j in range(d-i+1):
                diff = sum((-1)**(i+j-x-y)*comb(i,x)*comb(j,y)*F(data[f"{x},{y}"][kind][n])
                           for x in range(i+1) for y in range(j+1))
                for u,a in enumerate(basis[i]):
                    for v,b in enumerate(basis[j]):
                        k = f"{d-u-v}{u}{v}",kind,n
                        terms[k] = terms.get(k,0) + diff*a*b
        for key,J in [("test",(-2,3,5)),("fig2",(-15,14,-3))]:
            check = sum(value*prod(x**int(p) for x,p in zip(J,m))
                            for (m,o,k),value in terms.items() if o==kind and k==n)
            assert check == F(data[key][kind][n])

def pade(c,m,n):
    # Formal Padé in inverse temperature, with denominator constant one.
    a=[[c[k-j] for j in range(1,n+1)] + [-c[k]] for k in range(m+1,m+n+1)]
    for j in range(n):
        a[j]=[x/a[j][j] for x in a[j]]
        for i in range(n):
            if i!=j:
                a[i]=[v-a[i][j]*w for v,w in zip(a[i],a[j])]
    q=[F(1)]+[row[-1] for row in a]
    product=[sum(q[j]*c[k-j] for j in range(min(k,n)+1)) for k in range(m+n+1)]
    assert all(x==0 for x in product[m+1:])
    return product[:m+1],q

def poly(p,z):
    return sum(a*z**i for i,a in enumerate(p))

curves = {}
assert len({(r["model"],r["observable"],r["power"],r["x"]) for r in rows})==len(rows)
with open("comparison.csv","w") as f:
    writer = csv.DictWriter(f,[*rows[0],"actual","residual","status"])
    writer.writeheader()
    for r in rows:
        model,name,power = r["model"],r["observable"],int(r["power"])
        if r["x"]:
            if name not in curves:
                m,n = (13,0) if name.endswith("raw") else map(int,name[-2:])
                assert m+n == power
                curves[name] = pade(list(map(F,data[model]["chi"])),m,n)
            p,q = curves[name]
            scale = 20
            z = scale/F(r["x"])
            actual = float(1000*poly(p,z)/(scale*poly(q,z)))
            residual = actual - float(r["source"])
        else:
            actual = terms.pop((model,name,power))
            residual = actual - F(r["source"])
        writer.writerow(dict(r,actual=actual,residual=residual,
                             status="match" if abs(residual)<=F(r["tolerance"]) else "mismatch"))
assert not terms
