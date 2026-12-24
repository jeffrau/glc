"""Recover the printed susceptibility polynomials using exact rational arithmetic."""
import csv
import json
from math import factorial
from fractions import Fraction as F

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['dimension', 'power', 'b_power', 'source'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "ccd3f387529ca7d94e0f2b79c823305ac2d56b92a2bdef42b25807f38181edc9":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)

def coefficients(d, n):
    # j_n(a,b) = a^n P((b/a)^2). Restore the printed 2^n n! normalization.
    m = n // 2 + 1
    x = [F(b*b, 9) for b in range(m)]
    y = [F(data[f"{d},3,{b}"][n+1]) * factorial(n) * F(2, 3)**n for b in range(m)]
    result = [F(0)] * m
    for i, value in enumerate(y):
        basis = [value]
        for j, t in enumerate(x):
            if i != j:
                basis = [(u - t*v)/(x[i] - t) for u, v in zip([0]+basis, basis+[0])]
        result = [a+b for a,b in zip(result, basis)]
    for a, b in [(3,0), (3,1), (3,2), (3,3), (0,3)]:
        check = sum(c*a**(n-2*i)*b**(2*i) for i,c in enumerate(result))
        if check != F(data[f"{d},{a},{b}"][n+1]) * factorial(n) * 2**n:
            raise ValueError("Inconsistent susceptibility grid")
    return result

terms = {(d,n): coefficients(d,n) for d in (1,2,3) for n in range(1,8)}
with open("reference.csv") as ref, open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["dimension","power","b_power","source","actual","residual","tolerance","decision"])
    for d,n,b,source in list(csv.reader(ref))[1:]:
        value = terms[int(d),int(n)][int(b)//2]
        diff = value - F(source)
        writer.writerow([d,n,b,source,value,diff,0,"outside" if diff else "inside"])
