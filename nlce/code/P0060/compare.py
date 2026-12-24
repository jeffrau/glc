import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "7d1e1c062fc76011cda4e2c34fc27556d7f8798c0e7ae2b49a55d5aa8deffb35"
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
from fractions import Fraction as F
from functools import lru_cache
from math import comb,factorial,fsum,log,isfinite

L=500
M=1000
def grid():return [L/i for i in range(1,M+1)]

@lru_cache(None)
def bernstein(k):
    # Interpolate nodes 0 through 5, and convert to degree-five Bernstein on [k,k+1].
    assert 0<=k<=4
    columns=[]
    for i in range(6):
        p=[F(1)]
        for j in range(6):
            if j==i:continue
            q=[F(0)]*(len(p)+1)
            for a,w in enumerate(p):
                q[a]+=w*F(k-j,i-j)
                q[a+1]+=w*F(1,i-j)
            p=q
        columns.append([sum(p[j]*F(comb(b,j),comb(5,j)) for j in range(b+1)) for b in range(6)])
    return tuple(zip(*columns))

def prove_rank(N):
    n=5 if N in (2,3) else 4
    W=4*n
    A=sum(count*((1<<k)-1) for k,count in enumerate([0,1,2,6,19,63]) if k<=n)/2
    return 26*W**8*A*120/(factorial(6)*L**6)
def verify_slope(N,cv,ecv):
    # cv and ecv include an exact zero at infinite temperature.
    assert len(cv)==len(ecv)==M+1
    slopes=[-.5*(1-1/(N*N))]+[-cv[i]*(L/i)**2 for i in range(1,M+1)]
    error=[0.]+[ecv[i]*(L/i)**2+1.e-8 for i in range(1,M+1)]
    if not all(isfinite(v) for v in slopes+error) or min(error)<0:raise ValueError('invalid derivative data')
    pad=prove_rank(N)
    bounds=[]
    for i in range(M):
        base=min(max(0,i-2),M-5)
        upper=max(fsum(float(v)*slopes[base+j]+abs(float(v))*error[base+j] for j,v in enumerate(row)) for row in bernstein(i-base))
        bounds.append(upper+pad+1e-12*(1+abs(upper)))
    return bounds

def thermal_brackets(N,data,targets):
    """Data maps exact requested temperatures to (e,s,cv,err_e,err_s,err_cv) per site in J units.
    The last three entries are nonnegative absolute bounds. Include validated numerical error.
    Returns a derivative upper bound and a list of intervals (βlo,βhi,Δs_min,Δs_max) or None.
    None means unresolved. The independently tagged T=.5 marker must be checked directly.
    """
    assert 2<=N<=10
    e,s,cv,ee,es,ecv=map(list,zip((0.,log(N),0.,0.,0.,0.),*(data[t] for t in grid())))
    if any(min(a)<0 for a in [ee,es,ecv]) or not all(isfinite(u) for a in (e,s,ee,es) for u in a):
        raise ValueError('unbounded or negative input errors')
    ee=[0.]+[v+2e-10 for v in ee[1:]]
    es=[0.]+[v+4e-10 for v in es[1:]]
    upper=max(verify_slope(N,cv,ecv))
    out=[]
    for X in targets:
        x=float(X)
        if upper>=0 or x>0 or x<e[-1]+ee[-1]:
            out.append(None);continue
        i=max(y for y,z in enumerate(e) if z-ee[y]>=x)
        j=min(y for y,z in enumerate(e) if z+ee[y]<=x)
        if j<i or j-i>2:
            out.append(None);continue
        a=i/L;b=j/L
        p=s[i]-log(N);q=s[j]-log(N)
        lo=max(p-es[i]-b*(e[i]+ee[i]-x),q-es[j]+a*(x-e[j]-ee[j]))
        hi=min(p+es[i]-a*(e[i]-ee[i]-x),q+es[j]+b*(x-e[j]+ee[j]))
        out.append(None if lo>hi+1.e-12 else (a,b,lo-1.e-12,hi+1.e-12))
    return upper,out


# ds/de = beta. Bound each prediction using the slopes on both sides.
samples = {}
for t,e,s,c in zip(data["temperatures"], data["energy"], data["entropy"], data["heat"], strict=True):
    samples[t] = (e,s,c,*(2e-9+2e-10*abs(u) for u in (e,s,c)))
xs = [float(r["x"]) for r in targets if r["observable"]=="relation"]
upper, intervals = thermal_brackets(2, samples, xs)
assert upper < 0
brackets = dict(zip(xs, intervals))
results = []
for row in targets:
    x, ref, tol = (float(row[k]) for k in ("x","source","tolerance"))
    if row["observable"] == "relation":
        a,b,lo,hi = brackets[x]
        ea,sa = samples[L/round(L*a)][:2] if a else (0., log(2))
        eb,sb = samples[L/round(L*b)][:2]
        u = (x-ea)/(eb-ea)
        # Hermite interpolation is used for display only.
        actual = sa-log(2)+(sb-sa)*u*u*(3-2*u)+(eb-ea)*u*(1-u)*(a*(1-u)-b*u)
        assert lo <= actual <= hi and ref-tol <= lo <= hi <= ref+tol
    else:
        actual = samples[x][0] if row["observable"]=="energy" else samples[x][1]-log(2)
        lo = hi = actual
    delta = actual - ref
    status = "match" if abs(delta) <= tol else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status, lower=lo, upper=hi))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
