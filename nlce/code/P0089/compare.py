import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "abee33940599d1362264a563333ef6421314d54649f77fa32bdd981ba9cd4fb6"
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


import csv,json
from hashlib import sha256
from math import comb, fsum
with open("result.json") as f:
    data = json.load(f)
with open("triangles.json") as f:
    graphs = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))

weights = {}
delta = [0.]*13
for key,g in graphs.items():
    weights[key] = data["tri"][key] - fsum(weights[k]*m for k,m in g["children"].items())
    delta[g["order"]] += weights[key]*g["placements"]/6
partial = [fsum(delta[:n+1]) for n in range(13)]
def euler(seq,n):
    return fsum(comb(n-1,j-1)*seq[j] for j in range(1,n+1))/2**(n-1)

# Diagnostic only. At one triangle, omit bond corrections from the first partial sum.
isolated = fsum(data["tri"][k]*g["placements"]/6 for k,g in graphs.items() if g["order"]==1)
out = []
for r in refs:
    n = int(r["power"])
    kind = r["observable"]
    alt = ""
    if kind=="ground":
        z = data["hex"][n-1]
    elif kind=="euler":
        z = euler([0]+data["hex"],n)
    elif kind=="triangle":
        z = euler(partial,n)
        alt = z + (isolated-partial[1])/2**(n-1)
    else:
        z = data[kind][r["model"]][int(r["x"])-1]
    diff = z - float(r["source"])
    out.append(dict(r,actual=z,residual=diff,first_triangle_only=alt,
                    alternate_difference="" if alt=="" else alt-float(r["source"]),
                    role={"euler":"derived","triangle":"conditional"}.get(kind,"paired"),
                    status="match" if abs(diff)<=float(r["tolerance"]) else "mismatch"))
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,out[0])
    w.writeheader()
    w.writerows(out)
"""Statistics of two registered maps. Standalone NumPy code for compare.py."""
import numpy as np


def compare_maps(source, calculation):
    """Both grids are in plotted units. Mask before differencing. Never fit a scale."""
    spec = source["spec"]
    if spec != calculation["spec"]:
        raise ValueError("Map registration, units, channel or expansion orders differ")
    dx, dy = (np.abs(np.diff(spec[k]["edges"])) for k in ("x", "y"))
    area = np.outer(dy, dx)
    if spec["weighting"] == "uniform":
        if not np.allclose(area, area[0, 0], rtol=1e-10, atol=0):
            raise ValueError("Unequal sampling requires physical area weights")
        weights = np.ones_like(area)
    elif spec["weighting"] == "area":
        weights = area
    else:
        raise ValueError("Unknown sampling weights")
    if not np.isfinite(area.sum()) or not (area > 0).all():
        raise ValueError("Invalid map cell areas")
    paper, glc = (np.asarray(g["values"], float) for g in (source, calculation))
    usable, available = (np.asarray(g["mask"]) == "" for g in (source, calculation))
    if any(x.shape != area.shape for x in (paper, glc, usable, available)):
        raise ValueError("Expected one entry per cell in y, x order")
    for values, mask in ((paper, usable), (glc, available)):
        if not np.array_equal(np.isfinite(values), mask):
            raise ValueError("Masked values must be absent and usable values finite")
    valid = usable & available
    if not valid.any():
        raise ValueError("Empty map intersection")
    delta = glc[valid] - paper[valid]
    w = weights[valid]
    w = w / w.sum()
    error = np.abs(delta)
    order = np.argsort(error)
    # Inverse empirical CDF. An exact boundary belongs to the lower bin.
    cumulative = np.cumsum(weights[valid][order], dtype=np.longdouble)
    index = np.searchsorted(cumulative, cumulative[-1] * 95 / 100)
    stats = dict(mae=float(np.sum(w * error)), bias=float(np.sum(w * delta)),
                 p95=float(error[order[index]]), maximum=float(error.max()),
                 cells=valid.size, usable=int(usable.sum()), matched=int(valid.sum()),
                 usable_area=float(area[usable].sum() / area.sum()),
                 matched_area=float(area[valid].sum() / area[usable].sum()),
                 total_support=float(area[valid].sum() / area.sum()))
    if not all(np.isfinite(v) for v in stats.values()):
        raise ValueError("Nonfinite map statistics")
    difference = np.full(valid.shape, np.nan)
    difference[valid] = delta
    return stats, valid, difference

digests = {'fig5a': 'b51d5528930c0cdc88cfc0601f79ec71b99fb34fc543fd4b2c12d021abb093a6', 'fig5b': '062067cb1b653f97fa7d66cd4e02652006c158c46425f3e50011adb747997ac0', 'fig5c': '7e0c5897e3d140c262e829328005bc592fbb2483de24d09a18021230e895034e'}
for k,digest in digests.items():
    with open("map-"+k+".json","rb") as f:
        raw = f.read()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Map reference changed")
    stats,valid,residual = compare_maps(json.loads(raw),data["maps"][k])
    print(k, stats)
