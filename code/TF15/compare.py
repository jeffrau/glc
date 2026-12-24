import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "79b04c8cb12ab35588ab8d551cdfc1110fdcd59c989612c440186048355d64c5"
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

"""Table I, Appendix and selected resolved traces from Figs. 1–2."""
import csv
import json
import math
from functools import lru_cache
from fractions import Fraction as F

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

def solve(matrix):
    """Exact elimination on a small augmented matrix."""
    for j in range(len(matrix)):
        k = next(k for k in range(j,len(matrix)) if matrix[k][j])
        matrix[k],matrix[j] = matrix[j],matrix[k]
        matrix[j] = [x / matrix[j][j] for x in matrix[j]]
        for k,row in enumerate(matrix):
            if k != j:
                matrix[k] = [x-row[j]*y for x,y in zip(row,matrix[j])]
    return [row[-1] for row in matrix]

def fields(y):
    # Seven values fix a degree-six polynomial in (Γ/J)².
    assert all(int(v)==v and abs(v)<2**53 for v in y)
    return solve([[F(a)**(2*j) for j in range(7)] + [F(v)]
                  for a,v in enumerate(y,1)])

values = {}
for n in range(1,7):
    polynomials = [fields([data[f"{a},{q}"][n] for a in range(1,8)])
                   for q in ("000","200","111","100","110")]
    for j,(a,b,c,d,e) in enumerate(zip(*polynomials)):
        # Invert the first four momenta. The fifth checks the cubic basis.
        u = (a+3*b)/4
        z = (u+c)/2
        f2 = u-z
        f1 = (a-u+3*d-3*z-f2)/2
        f3 = a-u-f1
        assert e == z-f2/3
        for h,v in enumerate([z,f1,f2,f3]):
            assert v.denominator == 1 and (not v or 0<j<=n)
            values[f"alpha^{2*j}",f"f{h}",2*n] = int(v)

# Alternating sum over the edge subsets selects histories using every bond.
@lru_cache(None)
def graph_terms(graph,ij,power):
    size = sum(key.startswith(graph+",") and key.endswith(",1") for key in data)
    y = []
    for a in range(1,8):
        y.append(sum((-1)**((size-1)^b).bit_count()*data[f"{graph},{b},{a}"][ij][power//2]
                     for b in range(size)))
    return fields(y)

def polyval(coefs,z):
    v = 0
    for a in reversed(coefs):
        v = a + z*v
    return v

def nickel(mom,L,l,m):
    # Expand the transformed resolvent times ζ in u = 1/ζ² (Eq. 17).
    c = [sum(mom[j]*math.comb(n+j,n-j)*(-L*L)**(n-j) for j in range(n+1))
         for n in range(l+m+1)]
    den = [F(1)] + solve([[c[i-j] for j in range(1,m+1)] + [-c[i]]
                         for i in range(l+1,l+m+1)])
    num = [sum(c[i-j]*den[j] for j in range(min(i,m)+1)) for i in range(l+1)]
    den,num = list(map(float,den)),list(map(float,num))
    def spectrum(x):
        if abs(x)>=2*L:
            return 0.
        z = (x + 1j*math.sqrt(4*float(L*L)-x*x))/2
        return -(polyval(num,z**-2)/polyval(den,z**-2)/z).imag/math.pi
    return spectrum

@lru_cache(None)
def curve(model,obs):
    panel,ratio = model.split("-")
    fig = int(panel[0])
    order = obs.split("_")[1]
    p = sum(map(int,order))
    series = data["chain"+ratio]
    # Use frequencies measured in units of 2Γ instead of 2J.
    mom = [F(v)/F(ratio)**(2*j) for j,v in enumerate(series[:p+1])]
    L = F(["2.5","2","1"]["abc".index(panel[1])])
    spec = nickel(mom,L,*map(int,order))
    if fig == 1:
        return spec
    # Cosine transform on the physical cut, x = 2λ sin θ (Eq. 13).
    step = math.pi/(2*4096)
    grid = []
    for j in range(4096):
        angle = (j+.5)*step
        w = float(2*L)*math.sin(angle)
        grid.append((w,2*step*float(2*L)*math.cos(angle)*spec(w)))
    return lambda t: sum(weight*math.cos(t*w) for w,weight in grid)

# Two diagnostic checks distinct from the printed coefficients.
for ratio in ("0.5","1","2"):
    assert data["chain"+ratio] == data["edge"+ratio]
print("Three shared triangles, C(8,4) on the central pair:",graph_terms("G16","12",12)[2])

results = []
for row in targets:
    model,obs,power = row["model"],row["observable"],int(row["power"])
    if row["x"]:
        actual = curve(model,obs)(float(row["x"]))
    elif model.startswith("G"):
        graph,ij = model.split("-")
        m,n = map(int,obs[1:].split("_"))
        assert m+n==power
        v = graph_terms(graph,ij,power)[n//2]
        assert v.denominator==1
        actual = int(v)
    else:
        actual = values[model,obs,power]
    diff = actual-float(row["source"])
    status = "match" if abs(diff)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=diff, status=status))
with open("comparison.csv","w",newline="") as f:
    wr = csv.DictWriter(f,fieldnames=results[0])
    wr.writeheader()
    wr.writerows(results)
