"""Table 2. Pauli field −σᶻ and high-field perturbation −x σˣσˣ."""
import json
import glc

cells = {"sc": ([1,0,0], [0,1,0], [0,0,1]),
         "bcc": ([-1,1,1], [1,-1,1], [1,1,-1]),
         "fcc": ([0,1,1], [1,0,1], [1,1,0])}
data = {}
for lattice, vectors in cells.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0,0,0])
    model = glc.model(cell, spin=0.5, field=[0,0,2])  # σ = 2S
    model.add_exchange(glc.neighbours(cell), [[-4,0,0], [0,0,0], [0,0,0]])

    n = {"sc":9, "bcc":8, "fcc":7}[lattice]
    # The cubic lattices exceed the default cluster allowance even with symmetry.
    opts = dict(axes=[[0,0,1]], algorithm="sites", symmetry=True, limits=dict(max_clusters=2_500_000))
    calc = glc.ising(model, order=n, arithmetic="rational", **opts)
    calc.add_excitations()
    result = calc.run(threads=4)
    gap = result.band_series([0,0,0]).coefficients
    energy = result.energy.coefficients
    if lattice != "bcc":  # One more energy term is cheap without the gap.
        e = glc.ising(model, order=n+1, arithmetic="rational", **opts)
        energy = e.run(threads=4).energy.coefficients

    response = glc.ising(model, order=n, **opts)
    response.add_static_response(glc.spin([2,0,0]))  # Uniform probe along the ordering axis.
    chi = response.run(threads=4).static_response().susceptibility.coefficients
    data[lattice] = dict(energy=list(map(str, energy)), gap=list(map(str, gap)), chi=chi)


# Longer Γ series on the three lattices.
for name,n in [("sc",10),("bcc",9),("fcc",8)]:
    cell = glc.unit_cell(*cells[name])
    cell.add_site([0,0,0])
    model = glc.model(cell, spin=.5, field=[0,0,2])
    model.add_exchange(glc.neighbours(cell), [[-4,0,0],[0,0,0],[0,0,0]])
    if name == "sc":
        calc = glc.high_field(model, order=n, symmetry=True, limits=dict(max_clusters=400000))
        calc.add_excitations(momenta=[[0,0,0]])
        r = calc.run(threads=8)
        data["sc10"] = dict(energy=r.energy.coefficients, gap=r.band_series([0,0,0]).coefficients,
                            clusters=r["cluster_count"], orbits=r["cluster_orbits"])
    else:
        calc = glc.ising(model, order=n, axes=[[0,0,1]], algorithm="sites",
                         arithmetic="rational", symmetry=True, limits=dict(max_clusters=6000000))
        calc.add_excitations()
        r = calc.run(threads=6)
        data[name+str(n)] = dict(energy=r.energy.coefficients_text,
                                 gap=r.band_series([0,0,0]).coefficients_text)

# Table 3. Resolve small ordered-phase coefficients in binary128.
for name, nm, nc, ng in [('sc', 20, 18, 16), ('bcc', 18, 16, 14), ('fcc', 16, 14, 12)]:
    cell = glc.unit_cell(*cells[name], coordinates="fractional")
    cell.add_site([0,0,0])
    model = glc.model(cell, spin=.5, field=[2,0,0])
    model.add_exchange(glc.neighbours(cell), [[0,0,0],[0,0,0],[0,0,-1]])
    opts = dict(axes=[[0,0,1]], algorithm="sites", symmetry=True, arithmetic="quad",
                limits=dict(max_clusters=20000000, max_support_workspace_bytes=1400*1024**2))
    z = glc.spin("z")
    c = glc.ising(model, order=nm, **opts)
    c.add_observable("M", z)
    r = c.run(threads=1)
    data[name+"_EM"] = [r.energy.coefficients, r.expectation("M").coefficients]
    x = glc.ising(model, order=nc, **opts)
    x.add_static_response(z, method="direct")
    data[name+"_chi"] = x.run(threads=3 if name == "sc" and nc == 18 else 1).static_response().susceptibility.coefficients
    g = glc.ising(model, order=ng, **opts)
    g.add_excitations()
    data[name+"_gap"] = g.run(threads=1).band_series([0,0,0]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
