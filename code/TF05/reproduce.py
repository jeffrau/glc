"""Table 1. Positive ordered branch and longitudinal response."""
from math import sqrt
import glc
import json

data = {}
# Orders in λ for energy and moment, susceptibility, then the mass gap.
cases = [('square', 20, 16, 16), ('tri', 20, 14, 14), ('honey', 22, 18, 10)]
for name, nm, nc, ng in cases:
    second = [0,1] if name == "square" else [.5,sqrt(3)/2]
    cell = glc.unit_cell([1,0], second, coordinates="fractional")
    cell.add_site([0,0,0])
    if name == "honey":
        cell.add_site([1/3,1/3])
    model = glc.model(cell, spin=.5, field=[2,0,0])
    model.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,-1]])
    # A half turn about z reverses the transverse field without changing these observables.
    opts = dict(axes=[[0,0,1]]*len(cell.sites), algorithm="sites", symmetry=True,
                limits=dict(max_clusters=20000000, max_support_workspace_bytes=1400*1024**2))
    z = glc.spin("z")
    c = glc.ising(model, order=nm, arithmetic="quad", **opts)
    c.add_observable("M", z)
    r = c.run(threads=1)
    data[name+"_EM"] = [r.energy.coefficients, r.expectation("M").coefficients]
    c = glc.ising(model, order=nc, arithmetic="quad", **opts)
    c.add_static_response(z, method="direct")
    data[name+"_chi"] = c.run(threads=1).static_response().susceptibility.coefficients

    precision = "floating" if name == "honey" else "quad"
    c = glc.ising(model, order=ng, arithmetic=precision, **opts)
    c.add_excitations()
    r = c.run(threads=1)
    if name == "honey":
        # The lower branch at Γ splits off at second order.
        gap = min(r.branches([0,0,0]), key=lambda b:b["energy"][2])["energy"]
    else:
        gap = r.band_series([0,0,0]).coefficients
    data[name+"_gap"] = gap

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
