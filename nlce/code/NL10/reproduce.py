"""Jaubert et al., Phys. Rev. Lett. 115, 267208 (2015). Yb2Ti2O7.

Spin 1/2 on the pyrochlore lattice, H = Σ_<ij> S_i·J_ij·S_j, with exchange in the global cubic axes, Eq. (1).

Figs. 2 and 3(a): numerical linked cluster expansion in tetrahedra for the equal-time spin correlations
in zero field. P_n is the sum through n tetrahedra. For Fig. 2, ΔC follows from the correlators at
each P_n, and the Euler transformation of the supplement then starts with the step from P_2 to P_3.
Fig. 3(a) shows P_4. The paper does not say so, but P_4 fits it and E_4 does not.

Coefficient file attached to the supplement: high-temperature series in β = 1/T for the correlators
of the order parameters, for eight values of J1. The inset of Fig. 2 shows Padé approximants to three of
them, which compare.py forms.
"""
import json
from itertools import combinations
import numpy as np
import glc

J2, J3, J4 = -0.22, -0.29, 0  # meV
J1_values = [0, -0.03, -0.05, -0.06, -0.0675, -0.07, -0.0725]  # meV, Fig. 2
T = [0.55, 0.8, 1, 1.5, 2.2, 3.3, 5, 8.5]  # K
g_perp, g_z = 4.18, 1.77  # caption of Fig. 3
k_B = 0.08617333262145  # meV/K
axes = "xyz"

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
sites = [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]]
spins = [cell.add_site(r) for r in sites]
primitive = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])/2  # in units of the cubic cell a

# Each tetrahedron as (spin, cell). One lies inside a cell and one joins four cells.
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]

def exchange(J1):
    """Eq. (1) is the matrix of the bond 01. Rotations of the tetrahedron give the other five."""
    return {(0, 1): [[J2, J4, J4], [-J4, J1, J3], [-J4, J3, J1]],
            (0, 2): [[J1, -J4, J3], [J4, J2, J4], [J3, -J4, J1]],
            (0, 3): [[J1, J3, -J4], [J3, J1, -J4], [J4, J4, J2]],
            (1, 2): [[J1, -J3, J4], [-J3, J1, -J4], [-J4, J4, J2]],
            (1, 3): [[J1, J4, -J3], [-J4, J2, J4], [-J3, -J4, J1]],
            (2, 3): [[J2, -J4, J4], [J4, J1, -J3], [-J4, -J3, J1]]}

def hamiltonian(J1, K_per_meV):
    model = glc.model(cell, spin=0.5)
    for t in tetrahedra:
        for (i, a), (j, b) in combinations(t, 2):
            bond = cell.bond(spins[i], spins[j], np.subtract(b, a).tolist())
            model.add_exchange(bond, (K_per_meV*np.array(exchange(J1)[i, j])).tolist())
    return model

def correlations(J1):
    """<S_i^a S_j^b> by order, as (n, i, a, j, b, r_j - r_i, values at every T)."""
    model = hamiltonian(J1, 1/k_B)
    units = glc.units([[spins[i].at(shift) for i, shift in t] for t in tetrahedra])
    # GLC finds the rotations of space and spin that relate the clusters.
    calc = glc.nlce(model, expansion=units, order=4, temperatures=T, arithmetic="double",
                    symmetry={"action": "spin_space"})
    calc.add_static_structure_factor({a: glc.spin(a) for a in axes})
    result = calc.run(threads=8)
    probes = result["components"]
    for n, increment in enumerate(result["increments"]):
        for term in increment:
            if term["quantity"] == "covariance":
                p, q = probes[term["a"]], probes[term["b"]]
                r = (np.add(term["delta"], q["position"]) - p["position"]) @ primitive
                yield (n, sites.index(p["position"]), axes.index(p["name"]),
                       sites.index(q["position"]), axes.index(q["name"]), r,
                       np.array([complex(*v) for v in term["values"]]))

# Order parameters of one tetrahedron, Eqs. (2)-(4) of the supplement, as vectors over (site, axis).
# One component of each is enough by symmetry.
U1 = np.array([[-2, 1, 1], [-2, -1, -1], [2, 1, -1], [2, -1, 1]])/(2*np.sqrt(6))
SFM1 = np.array([[1, 0, 0]]*4)/2
SFM2 = -np.array([[0, 1, 1], [0, -1, -1], [0, -1, 1], [0, 1, -1]])/(2*np.sqrt(2))

# The momenta (h, h, l) of Fig. 3(a) in units of 2π/a, with one row for each l.
with open("map-fig3a-sf.json") as f:
    spec = json.load(f)["spec"]
h, l = np.meshgrid(spec["x"]["centres"], spec["y"]["centres"])
Q = np.array([h, h, l])

data = {"T": T, "dC": {}}
for J1 in J1_values:
    uniform = np.zeros((5, 4, 3, 4, 3, len(T)))  # summed over all cells, by order
    scattering = np.zeros((5, 3, 3, *h.shape), complex)
    # Moment of a spin along the cubic axes, in μ_B. The local z axis points along [111] and so on.
    z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
    g = [g_perp*np.eye(3) + (g_z - g_perp)*np.outer(v, v) for v in z]
    for n, i, a, j, b, r, value in correlations(J1):
        uniform[n, i, a, j, b] += value.real
        if J1 == -0.06:  # Fig. 3(a) at 1 K
            scattering[n] += (np.outer(g[i][:, a], g[j][:, b])[..., None, None]/4
                              * value[T.index(1)]*np.exp(2j*np.pi*np.tensordot(r, Q, 1)))

    # Fig. 2: ΔC = C_U(1) - C_SFM per primitive cell. C_SFM is the larger eigenvalue of the
    # 2 x 2 matrix of the ferromagnetic and the splayed component.
    C = np.cumsum(uniform, axis=0)  # P_0 to P_4
    pair = lambda u, v: np.einsum("ia,niajbt,jb->nt", u, C, v)
    c11, c12, c22 = pair(SFM1, SFM1), pair(SFM1, SFM2), pair(SFM2, SFM2)
    C_SFM = (c11 + c22)/2 + np.sqrt((c11 - c22)**2/4 + c12**2)
    steps = np.diff(pair(U1, U1) - C_SFM, axis=0, prepend=0).T.tolist()  # for each T
    data["dC"][str(J1)] = {"E3": [glc.euler(increments=s[:4], start=3) for s in steps],
                           "E4": [glc.euler(increments=s, start=3) for s in steps]}

    if J1 == -0.06:
        # Neutrons polarized along [1, -1, 0], normal to the (h, h, l) plane. Their spin flips on the
        # moments in the plane and perpendicular to Q, and not on those along the polarization.
        S = scattering.sum(axis=0).real  # P_4
        normal = np.array([1, -1, 0])/np.sqrt(2)
        across = np.cross(normal, Q, axisb=0, axisc=0)/np.sqrt((Q**2).sum(axis=0))
        SF = np.einsum("aij,abij,bij->ij", across, S, across)
        NSF = np.einsum("a,abij,b->ij", normal, S, normal)
        # The colour scale runs from zero to the largest spin-flip intensity.
        data["largest_SF"] = SF.max()  # μ_B² per Yb
        data["maps"] = {}
        for key, values in (("fig3a-sf", SF), ("fig3a-nsf", NSF)):
            with open(f"map-{key}.json") as f:
                spec = json.load(f)["spec"]
            data["maps"][key] = {
                "spec": spec, "kind": "glc", "mask": [[""]*h.shape[1]]*h.shape[0],
                "values": (values/SF.max()).tolist(),
                "method": "Fourier sum of the moment correlations from GLC, without a form factor."}

# The coefficient file, through β⁸. Its units follow from 11.605 K/meV. The last order takes about 90 minutes
# on 16 cores for each J1.
S = glc.spin_components()
def operator(vectors):
    return glc.onsite([float(x)*S[0] + float(y)*S[1] + float(z)*S[2] for x, y, z in vectors])

data["series"] = {}
for J1 in [-0.15, -0.12, -0.09, -0.07, -0.065, -0.06, -0.03, 0]:  # meV
    calc = glc.high_temperature(hamiltonian(J1, 11.605), order=8, symmetry=True,
                                limits={"max_clusters": 10**8})
    # The file has the opposite sign of SFM2 from Eq. (4). Only the mixed correlator depends on it.
    calc.add_static_structure_factor({"U1": operator(U1), "SFM1": operator(SFM1), "SFM2": operator(SFM2),
                                      "sum": operator(SFM1 - SFM2)})
    result = calc.run(threads=16)
    C = {name: np.array(result.variance(name, per="cell").coefficients)
         for name in ("U1", "SFM1", "SFM2", "sum")}
    mixed = (C["sum"] - C["SFM1"] - C["SFM2"])/2
    data["series"][str(J1)] = {"U1 U1": C["U1"].tolist(), "SFM1 SFM1": C["SFM1"].tolist(),
                               "SFM2 SFM2": C["SFM2"].tolist(), "SFM1 SFM2": mixed.tolist()}

with open("result.json", "w") as f:
    json.dump(data, f)
