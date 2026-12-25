"""Tang, Iyer and Rigol, Phys. Rev. B 91, 161109(R) (2015), Fig. 2 and Supplemental Fig. 5(a).

Hard-core bosons on a chain at half filling, Eq. (1),
    H = Σ_i [-t (b†_i b_{i+1} + h.c.) + V (n_i - 1/2)(n_{i+1} - 1/2) + h_i (n_i - 1/2)].
With b† = S⁺ and n = Sᶻ + 1/2 this is the spin-1/2 chain
    H = Σ_i [-2t (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}) + V Sᶻ_i Sᶻ_{i+1} + h_i Sᶻ_i].
It starts in equilibrium at temperature T_I with t = 0.5, V = 2.5 and no field. The quench is to
t = 1, V = 2 and a random field h_i = ±h. The quench conserves the energy, so the energy
afterwards is the average of the final Hamiltonian in the initial state. The field term averages
to zero there, because <Sᶻ> = 0 at half filling. The energy is then the same for every h.

Numerical linked cluster expansion in chains of up to l = 14 sites: the sum through l is the
result for l sites minus the result for l - 1 sites.
"""
import json
import glc

model = glc.model()
site = model.add_spin(0.5)
neighbours = model.add_exchange(site, site, [1], [[-1, 0, 0], [0, -1, 0], [0, 0, 2.5]])

# In one dimension the "rectangles" are the chains of neighbouring sites.
settings = dict(expansion=glc.rectangles(), order=14, arithmetic="double")

# Fig. 2: <Sˣ_0 Sˣ_r> in the initial state at T_I = 2. A chain of 14 sites reaches r = 13.
calc = glc.nlce(model, temperatures=[2], **settings)
calc.add_static_structure_factor({"Sx": glc.spin("x")})
result = calc.run(threads=8)
correlation = [result.connected_correlation("Sx", "Sx", [r]).at_order(14)[0].real
               for r in range(14)]

# Fig. 5(a): energy per site after the quench.
T_I = [i/10 for i in range(1, 11)]
calc = glc.nlce(model, temperatures=T_I, **settings)
calc.add_expectation("energy", glc.bond_operator(neighbours.bond,
                                                 [[-2, 0, 0], [0, -2, 0], [0, 0, 2]]))
energy = calc.run(threads=8).expectation("energy")

with open("result.json", "w") as f:
    json.dump({"correlation": correlation, "T_I": T_I,
               "energy": {l: energy.at_order(l) for l in (13, 14)}}, f)
