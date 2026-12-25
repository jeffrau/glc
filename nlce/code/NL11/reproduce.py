"""Smith et al., Phys. Rev. X 12, 021015 (2022). Ce2Zr2O7 with vacancies.

Pseudospin 1/2 on the pyrochlore lattice, Eq. (2),
    H = Σ_<ij> [Ja Sᵃ_i Sᵃ_j + Jb Sᵇ_i Sᵇ_j + Jc Sᶜ_i Sᶜ_j].
Numerical linked cluster expansion in tetrahedra: the heat capacity to fourth order without
vacancies (Fig. 6) and with 5% (Fig. 13), the susceptibility to second order with 14%
(Fig. 7), and the scattering of polarized neutrons to third order (Fig. 8).
"""
import csv
import json
import numpy as np
import glc

k_B = 0.08617333262145  # meV/K

# Ja, Jb and Jc in meV.
exchange = {"A": (0.064, 0.063, 0.011), "B": (0.089, -0.007, -0.027),
            "Ap": (0.067, 0.067, 0.012), "Bp": (0.089, 0.006, -0.037)}

def coupling(Ja, Jb, Jc):
    return [[Ja, 0, 0], [0, Jb, 0], [0, 0, Jc]]

# Evaluate at the temperatures (K) read from the figures. compare.py subtracts from each curve
# of Fig. 7 its value at the last temperature where it is visible, listed here by π/θ.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
highest = {"0": 2.991190714763, "8": 2.994697728791, "4": 2.982423179693}
temperatures = {"chi": set(highest.values())}
for row in reference:
    name = "chi" if row["observable"] == "chi" else row["model"]
    temperatures.setdefault(name, set()).add(float(row["x"]))
T = {name: sorted(values) for name, values in temperatures.items()}
data = {"T": T, "highest": highest}

# Without vacancies the sums come from the lattice expansion.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
for name in ("A", "B"):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(bonds, coupling(*exchange[name]))
    # Double precision is enough here, and faster for the 8192 states of 13 spins.
    calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=4,
                    temperatures=[k_B*t for t in T[name]], arithmetic="double")
    heat = calc.run(threads=8).heat_capacity()
    data[name] = {n: heat.at_order(n) for n in (2, 3, 4)}

# With vacancies a cluster of tetrahedra falls into connected pieces. The file lists every
# different piece. Each is solved here as one isolated cell, and compare.py averages.
with open("pieces.json") as f:
    pieces = json.load(f)

def isolated(piece, J, T):
    n = piece["sites"]
    cell = glc.unit_cell([1])
    spins = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    for i, j in piece["bonds"]:
        model.add_exchange(spins[i], spins[j], [0], coupling(*J))
    return glc.nlce(model, expansion=glc.cells(), order=1, temperatures=[k_B*t for t in T],
                    arithmetic="double")

for name in ("Ap", "Bp"):
    data[name] = {}
    for key, piece in pieces["heat"].items():
        result = isolated(piece, exchange[name], T[name]).run()
        data[name][key] = result.heat_capacity(per="cell").at_order(1)

# Response along a cubic axis, for pseudospins along each of a, b and c. The local z axes of
# the four sublattices have projections ±1/√3 on the cubic axis. "signs" lists these signs.
data["chi"] = {}
for key, piece in pieces["chi"].items():
    calc = isolated(piece, exchange["A"], T["chi"])
    for axis in "xyz":
        calc.add_expectation(axis, glc.spin(axis, weights=piece["signs"]))
        calc.add_susceptibility(axis)
    result = calc.run()
    data["chi"][key] = [result.susceptibility(axis, per="cell").at_order(1) for axis in "xyz"]

# Fig. 8(b,d), set A without vacancies. The neutrons see moments along the local z axes, from
# Eqs. (E1)-(E3) at θ = 0. Equal-time correlations at 0.5 K minus those at 10 K.
model = glc.model(cell, spin=0.5)
model.add_exchange(bonds, coupling(*exchange["A"]))
calc = glc.nlce(model, expansion=glc.simplices(4, bonds=bonds), order=3,
                temperatures=[k_B*0.5, k_B*10], arithmetic="double")
calc.add_static_structure_factor({"Sz": glc.spin("z")})
result = calc.run(threads=8)
z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
primitive = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])/2  # in units of the lattice constant
sites = np.array([[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]])

def form_factor(s2):
    """Dipole form factor of Ce3+ with g_J = 6/7, for s2 = (|Q|/4π)² in 1/Å²."""
    j0 = 0.2291*np.exp(-18.18*s2) + 0.7897*np.exp(-5.807*s2) - 0.0191
    j2 = s2*(2.1284*np.exp(-8.9174*s2) + 1.1229*np.exp(-2.8371*s2) + 0.01108)
    return j0 + 4*j2/3

def intensity(channel, h, l):
    """Scattering at Q = (h, h, l) in units of 2π/a, per spin. The spin flips for moments in the
    scattering plane and perpendicular to Q, and not for moments along n."""
    n = np.array([1, -1, 0])/np.sqrt(2)
    Q = np.array([h, h, l])
    length = np.sqrt((Q**2).sum(axis=0))
    if channel == "flip":
        direction = np.divide(np.cross(n, Q, axisb=0, axisc=0), length,
                              out=np.full_like(Q, np.nan), where=length > 1e-9)
    else:
        direction = np.broadcast_to(n[:, None, None], Q.shape)
    moment = np.tensordot(z, direction, 1)  # for each of the four sites
    total = 0
    for increment in result["increments"]:
        for term in increment:
            if term["quantity"] == "covariance":
                i, j = term["a"], term["b"]
                r = (np.add(term["delta"], sites[j]) - sites[i]) @ primitive
                (cold, _), (hot, _) = term["values"]
                total += (cold - hot)/4 * moment[i]*moment[j]*np.cos(2*np.pi*np.tensordot(r, Q, 1))
    return total * form_factor((length/(2*10.735))**2)**2

# The authors' units are arbitrary. Both maps are divided by the mean without spin flip over the
# momenta where its colour can be read, on the authors' two grids.
paper, maps = {}, {}
for panel, channel in (("fig8b", "flip"), ("fig8d", "no flip")):
    with open(f"map-{panel}.json") as f:
        paper[panel] = json.load(f)
    spec = paper[panel]["spec"]
    maps[panel] = intensity(channel, *np.meshgrid(spec["x"]["centres"], spec["y"]["centres"]))
mean = maps["fig8d"][np.array(paper["fig8d"]["mask"]) == ""].mean()
data["maps"] = {panel: {
    "spec": paper[panel]["spec"], "kind": "glc",
    "values": np.where(np.isfinite(values), values/mean, None).tolist(),
    "mask": np.where(np.isfinite(values), "", "undefined").tolist(),
    "method": "Fourier sum of the spin correlations from GLC with the form factor of Ce³⁺."}
    for panel, values in maps.items()}

with open("result.json", "w") as f:
    json.dump(data, f)
