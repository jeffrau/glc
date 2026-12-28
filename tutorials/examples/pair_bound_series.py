"""Energy and residue of a pair pole with nonconserving anisotropic exchange."""
import glc

m = glc.model(field=[0, 0, 2])
a = m.add_spin(.5)
bond = m.cell.bond(a, a, [1])
m.add_exchange(bond, [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]])
q = glc.bond_operator(bond, [[1, 0, 0], [0, -1, 0], [0, 0, 0]])

calc = glc.high_field(m, order=6)
calc.add_two_particle(momenta=[])
calc.add_dynamical_structure_factor({"Q": q})
result = calc.run()

momenta = [[0], [.173], [.5]]
for point in result.pair_bound_series(momenta, mesh=64):
    print("q", point["q"], point["status"], "radii", point["cutoff_history"])
    for pole in point.poles:
        weight = pole.weight("Q")
        print(pole.status, "energy", list(pole.energy.coefficients))
        print("weight through", weight.order, list(weight.coefficients))
    for shell in point["shells"]:
        for candidate in shell["rejected"]:
            print("unresolved", candidate["reason"])
