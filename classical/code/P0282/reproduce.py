"""Singh and Fisher, J. Appl. Phys. 63, 3994 (1988), Eqs. (6) and (8).

Ising spin glass on the hypercubic lattice in d dimensions. The paper does not write the
Hamiltonian. With s_i = ±1 and the usual sign,
    H = -Σ_<ij> J_ij s_i s_j,
where the bonds J_ij are independent and have a symmetric law, for example ±J. The paper sets
1/χ_SG = 0 for χ_SG = Σ_j [<s_0 s_j>²], Eq. (1), and solves for the critical point in powers
of 1/σ, σ = 2d - 1. Square brackets average over the bonds.

GLC does not average over disorder, so 1/χ_SG is built up from star graphs (see compare.py).
These are the graphs that do not fall apart when one site is removed. A star graph with n
bonds starts at wⁿ, w = [tanh²(J_ij/kT)] ~ 1/σ, and spans n/2 dimensions at most. So a single
bond, the square and the ring of six bonds are all that is needed through 1/σ³ relative to
the leading term. GLC gives <s_0 s_r> on the two rings.
"""
import json
import glc

data = {}
for n in (4, 6):
    data[n] = []
    # Reversing a spin changes the sign of both its bonds. Only the product of all signs matters.
    for sign in (1, -1):
        model = glc.model()
        spins = [model.add_spin(0.5, [i/n]) for i in range(n)]
        for i in range(n):
            J = sign if i == n-1 else 1
            model.add_exchange(spins[i], spins[(i+1) % n], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*J]])
        # Exact series in K = J/kT. <s_0 s_r> starts at K or later, so K¹¹ gives its square through w⁶.
        calc = glc.high_temperature(model, order=11, algorithm="abstract_graphs", arithmetic="rational")
        calc.add_static_structure_factor({"s": glc.spin([0, 0, 2])})  # s = 2Sᶻ
        result = calc.run()
        data[n].append([[str(c) for c in result.connected_correlation(("s", 0), ("s", r))] for r in range(1, n)])

with open("result.json", "w") as f:
    json.dump(data, f)
