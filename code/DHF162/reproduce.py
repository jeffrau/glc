"""Verkholyak and Strečka, Phys. Rev. B 94, 144410 (2016). Spin-1/2 orthogonal-dimer chain, Eq. (1),

    H = Σ_i [J s_{1,i}·s_{2,i} - h (sᶻ_{1,i} + sᶻ_{2,i})]
        + J' Σ_i (s_{1,2i} + s_{2,2i})·(s_{2,2i-1} + s_{1,2i+1}),
with vertical dimers at even sites and horizontal dimers at odd ones. J = 1. Energies that fix
the ends of the magnetization plateaux, to second order in
  - the transverse part J'xx of J', with its Ising part J' kept in the unperturbed chain (Sec. IV),
  - the whole of J', about isolated dimers (Appendix G).
The total spin of a vertical dimer is conserved. With spin 0 the dimer decouples. With spin 1 it
is one site of spin 1 here, which leaves out its constant exchange energy J/4.
"""
import json
import glc

data = {"Ising": {}, "dimers": {}}

# Section IV. In second order both transverse terms act on the same vertical dimer, since each
# one has to return to its state. So it is enough to take one polarized vertical dimer v and its
# horizontal neighbours ab and cd. The next vertical dimers act on a and d as fields -J' Sᶻ, with
# Sᶻ = 0 for a singlet and 1 for a polarized triplet. The three combinations give D00, D01 and D11
# of Eq. (24). They do not depend on h, because J'xx conserves the total Sᶻ. At h = 1 the state with
# v polarized and singlets on ab and cd is the lowest.
cell = glc.unit_cell([1])
a, b, v, c, d = [cell.add_site([0]) for _ in range(5)]
for Jp in [0.25, 0.5, 0.7]:
    energies = {}
    for name, left, right, h in [("D00", 0, 0, 1), ("D01", 0, 1, 1), ("D11", 1, 1, 1),
                                 ("moving singlet", 1, 1, 1.1 + Jp)]:
        model = glc.model(cell, spin={a: 0.5, b: 0.5, v: 1, c: 0.5, d: 0.5}, field=[0, 0, h])
        model.set_field(a, [0, 0, h - Jp*left])
        model.set_field(d, [0, 0, h - Jp*right])
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(c, d, [0], 1)
        Ising = {}
        for s in (b, c):
            bond = model.add_exchange(v, s, [0], [[1, 0, 0], [0, 1, 0], [0, 0, Jp]])
            Ising[bond] = [[0, 0, 0], [0, 0, 0], [0, 0, Jp]]
        calc = glc.local_product(model, blocks=[[a, b, v, c, d]], reference_exchanges=Ising, order=2)
        if name == "moving singlet":
            # Above the field J + J' everything is polarized. The lowest excitation is a singlet
            # on ab or cd, and J'xx moves it from one to the other.
            calc.add_excitations()
            branches = calc.run().band_branches([[0]])[0]["branches"]
            energies[name] = [branch["energy"][2] for branch in branches]
        else:
            # Both horizontal dimers are singlets, apart from the admixture due to the Ising part.
            energies[name] = calc.run().energy_per_cell.coefficients[2]
    data["Ising"][Jp] = energies

# Appendix G. All vertical dimers are polarized. The horizontal dimer ab is a singlet for h < J
# and a polarized triplet for h > J, and the excitation is the other of the two states.
cell = glc.unit_cell([1])
a, b, v = [cell.add_site([0]) for _ in range(3)]
for name, h in [("one-half plateau", 0.8), ("saturated", 1.2)]:
    model = glc.model(cell, spin={a: 0.5, b: 0.5, v: 1}, field=[0, 0, h])
    dimer = model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, v, [0], 1)
    model.add_exchange(v, a, [1], 1)
    calc = glc.local_product(model, blocks=[[a, b, v]], strong=[dimer], order=2)
    calc.add_excitations()
    result = calc.run()
    # The amplitude J'²/4J in Eq. (G4) is positive, so the lowest excitation has momentum π.
    data["dimers"][name] = {"h": h, "energy": result.energy_per_cell.coefficients,
                            "gap": result.band_series([0.5]).coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
