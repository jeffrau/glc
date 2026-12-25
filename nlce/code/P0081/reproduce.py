"""Sumeet, Hörmann and Schmidt, Phys. Rev. B 110, 155128 (2024), Figs. 5 and 6.

Ferromagnetic Ising chain in a transverse field, Eq. (1),
    H = -h Σ_ν Z_ν - J Σ_<ν,µ> X_ν X_µ,
with Pauli matrices X and Z. Numerical linked cluster expansion for the ground-state energy
per site, in units of h. The clusters are open chains, exactly diagonalized.
"""
import csv
import json
import glc

# Fig. 5 has curves for chains of up to 12 sites, evaluated here at the values of J/h read
# from the figure. Fig. 6 is for J/h = 1 and goes to 18 sites.
with open("reference.csv") as f:
    couplings = sorted({row["x"] for row in csv.DictReader(f) if row["model"] == "chain"})

data = {}
for x in [*couplings, "critical"]:
    if x == "critical":
        J, order, settings = 1, 18, {}
    else:
        J, order = float(x), 12
        # The iterative ground-state solver does not converge for some of these chains. With
        # up to 12 sites full diagonalization ("ed") is fast enough in double precision.
        settings = {"solver": "ed", "arithmetic": "double"}
    # With spins S = σ/2 the field is 2 and the exchange is -4J.
    chain = glc.model(field=[0, 0, 2])
    site = chain.add_spin(0.5)
    chain.add_exchange(site, site, [1], [[-4*J, 0, 0], [0, 0, 0], [0, 0, 0]])

    calc = glc.nlce(chain, expansion=glc.rectangles(), order=order, ground_state=True, **settings)
    energy = calc.run(threads=8).energy
    data[x] = [energy.at_order(N)[0] for N in range(1, order + 1)]

with open("result.json", "w") as f:
    json.dump(data, f)
