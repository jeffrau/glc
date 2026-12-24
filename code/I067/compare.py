import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1f84774b16211cbaf46d1903e8402db29be7a52b2f504776796a7341ab364b85"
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

"""Check the printed large-anisotropy expressions after expanding their cosines."""
import csv
import json
import math

import glc
import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

q = [[j/24] for j in range(13)]
k = np.arange(13) * math.pi/12
models = [1, -1, 0, 3]
actual = {}
dispersion, residue = [], []


def fit(basis, values, tolerance):
    # The excess nodes check the harmonic range and the pair cutoff.
    a = np.asarray(basis)
    b = np.asarray(values)
    coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    assert rank == a.shape[1] and abs(a @ coeff - b).max() < tolerance
    for j in range(len(a)):
        keep = np.arange(len(a)) != j
        trial, _, rank, _ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
        assert rank == a.shape[1] and np.max(abs(a[j] @ trial - b[j])) < tolerance
    return coeff


def cosines(angle, values, highest, tolerance):
    return fit(np.cos(np.outer(angle, range(highest+1))), values, tolerance)


for d in models:
    r = glc.Result(data[str(d)])
    points = r.band_branches(q)
    energies, weights = [], []
    for j, point in enumerate(points):
        branch, = point["branches"]
        assert point["q"] == q[j] and branch["multiplicity"] == 2
        assert point["known_order"] >= 3
        energies.append(branch["energy"][:4])
        weights.append(r.one_particle_weight("Sx", momentum=q[j]).coefficients[:3])
    dispersion.append(cosines(k, energies, 3, 2e-12))
    residue.append(cosines(k, weights, 2, 2e-12))

    # First-order pair hopping and interaction. A 48-step grid includes
    # both continuum extrema at q/2 and q/2 + 1/2 for every total momentum.
    even, odd = [r.pair_bound_series(q, order=1, mesh=48, flavor_exchange=parity)
                 for parity in ("symmetric", "antisymmetric")]
    positions, like, opposite, pole_weights = [], [], [], []
    boundaries = []
    for j, (a, b) in enumerate(zip(even, odd, strict=True)):
        assert a["q"] == b["q"] == q[j] and a["status"] == b["status"]
        assert not (a["cutoff_limited"] or b["cutoff_limited"])
        if a["status"] == "no_splitting":
            assert d == 0 and j == 12
            continue
        for channel in (a, b):
            shell, = channel["shells"]
            assert channel["splitting_order"] == 1 and not shell["rejected"]
            interval, = shell["continuum"]
            assert np.max(abs(np.array(interval)-np.array(a["shells"][0]["continuum"][0]))) < 2e-12
        boundaries.append(interval)
        if a["status"] != "resolved":
            assert not a.poles and not b.poles
            continue
        # The like-charge doublet is exchange-even. The two neutral states
        # have opposite exchange parity and equal energies at this order.
        dark, doublet = sorted(a.poles, key=lambda p: p.multiplicity)
        bright, = b.poles
        assert [p.multiplicity for p in [dark, doublet, bright]] == [1, 2, 1]
        for p in (dark, doublet, bright):
            base, slope = p.energy.coefficients
            assert abs(base-2) < 2e-12
            assert ((p.status == "bound" and slope < interval[0]) or
                    (p.status == "antibound" and slope > interval[1]))
        assert abs(bright.energy.coefficients[1]-dark.energy.coefficients[1]) < 2e-9
        positions.append(j)
        like.append(doublet.energy.coefficients[1])
        opposite.append(bright.energy.coefficients[1])
        assert all(abs(p.weight("Sz").coefficients[2]) < 2e-9 for p in [dark, doublet])
        pole_weights.append(bright.weight("Sz").coefficients[2])
    pair = np.array([w.total_weight("Sz").coefficients[2] for w in r.pair_weight_series(q)])
    static = [r["series"][f"static_structure_q{j}_probe2"]["coefficients"][2] for j in range(13)]
    assert abs(pair-static).max() < 2e-12
    for m, value in enumerate(cosines(k, pair, 1, 2e-12)):
        key = "XXZ", "longitudinal_"+str(m), 2
        assert abs(actual.setdefault(key, value)-value) < 2e-12
    edges, = fit(np.cos(k[:len(boundaries),None]/2), boundaries, 2e-12)
    if d == 1:
        actual["XXZ","lower",1], actual["XXZ","upper",1] = edges
    else:
        assert abs(edges[0]-actual["XXZ","lower",1]) < 2e-12
        assert abs(edges[1]-actual["XXZ","upper",1]) < 2e-12
    if not d:
        assert not positions
        continue
    assert positions == list(range(9 if abs(d)==1 else 0,13))
    for name, values in [("like", like), ("opposite", opposite)]:
        for m, value in enumerate(cosines(k[positions], values, 1, 2e-9)):
            actual[str(d),name+"_"+str(m),1] = value

    for name, values in [("pole", pole_weights), ("scattering", pair[positions]-pole_weights)]:
        for m, value in enumerate(cosines(k[positions], values, 2, 2e-9)):
            actual[str(d),name+"_"+str(m),2] = value
# At least two transverse steps are needed for a zz interaction to
# affect an isolated exciton, and one to create a pair in the residue.
for name, series in [("exciton", dispersion), ("transverse", residue)]:
    values = np.array(series)
    for n in range(values.shape[2]):
        degree = int(n == values.shape[2]-1)
        coeff = fit(np.vander(models, degree+1, increasing=True), values[:,:,n], 2e-12)
        for j, harmonics in enumerate(coeff):
            for m, value in enumerate(harmonics):
                key = "XXZ", f"{name}_{j}{m}", n
                actual[key] = value
                if not any((r["model"],r["observable"],int(r["power"])) == key for r in rows):
                    assert abs(value) < 2e-12

# Ground energy requires two transverse exchanges before any zz factors.
energy = [data[str(d)]["series"]["energy_per_site"]["coefficients"] for d in models]
for n in range(5):
    degree = max(0, n-2)
    coeff = fit(np.vander(models, degree+1, increasing=True), np.array(energy)[:,n], 2e-12)
    for j, value in enumerate(coeff):
        actual["XXZ", "ground_"+str(j), n] = value
        if (n-j) % 2:
            assert abs(value) < 2e-12

# Eq. (4.10e). The leading Sz pair source has separation one. Only the
# first site of the relative chain has a contact energy. The first two
# normalized spectral moments therefore fix its energy V and hopping t.
r = glc.Result(data["-1"])
for j in [6, 8, 10]:
    estimates = []
    for radius in (2, 5):
        point, = r.pair_spectrum([q[j]], order=1, at=0.1, cutoff=radius, mesh=48)
        w = np.array([level.weight("Sz") for level in point.levels])
        z = np.array([level.energy-2 for level in point.levels])
        weight = w.sum()
        v = np.dot(w, z)/weight
        t2 = np.dot(w, (z-v)**2)/weight
        estimates.append([weight, v, t2])
    assert np.max(np.abs(np.subtract(*estimates))) < 2e-12
    # For the uniform tail the retarded self energy solves Σ = t²/(z−Σ).
    # Inside the band Im Σ < 0. Take the continuous part only.
    for row in rows:
        if row["observable"] != "spectrum_"+str(j):
            continue
        offset = float(row["x"]) - 2
        sigma = (offset - 1j*math.sqrt(4*t2-offset**2))/2
        value = -(weight/(offset-v-sigma)).imag/math.pi
        actual["-1",row["observable"],1,row["x"]] = value
    if j == 6:
        # At k = π/2 the maximum lies inside the continuum. Express its
        # shift from the unperturbed frequency as a coefficient of J/A.
        actual["-1","peak",1] = 4*v*t2/(v*v+t2)/0.1

for row in rows:
    key = row["model"], row["observable"], int(row["power"])
    if row["x"]:
        key = (*key, row["x"])
    value = float(actual[key])
    delta = value - float(row["source"])
    assert math.isfinite(delta)
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=delta, status=status)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
