"""Boundary spin in the variables of the perturbation calculation on p. 17."""
import csv
import json
import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))

expected = [(0, '0'), (2, '0'), (4, '0'), (4, '2')]
if sorted((int(r["power"]), r["gamma_power"]) for r in refs) != sorted(expected):
    raise ValueError("Missing or duplicate published coefficient")

# Up to degree four only an even number of parallel-spin flips can return to the vacuum.
# At least two antiparallel flips are needed to create and remove the first defects.
p = np.arange(5)/4
coefs = []
for n in (12,14):
    a = np.array([v for k,v in sorted(data.items(),key=lambda t:float(t[0].split("_")[1]))
                  if k.startswith(str(n)+"_")])
    if a.shape != (5,5) or not np.isfinite(a).all():
        raise ValueError("Incomplete order or parameter grid")
    c = np.stack([a[0], a[-1]-a[0]])
    np.testing.assert_allclose(c[0]+p[:,None]**2*c[1], a, rtol=0,atol=1e-12)
    coefs.append(c)
np.testing.assert_allclose(*coefs,rtol=0,atol=1e-12)
with open("comparison.csv","w") as f:
    out = csv.DictWriter(f,fieldnames=list(refs[0])+["actual","difference"])
    out.writeheader()
    for r in refs:
        value = c[int(r["gamma_power"])//2,int(r["power"])]
        out.writerow(dict(**r,actual=value,difference=value-int(r["coefficient"])))
