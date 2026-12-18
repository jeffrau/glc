"""Ordered thermal spin and bond covariances on an XXZ chain."""
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
m = glc.model(cell, spin=.5, field=[0, 0, .8])
bond = cell.bond(a, a, [1])
m.add_exchange(bond, [[1, 0, 0], [0, 1, 0], [0, 0, 1.3]])

calc = glc.high_temperature(m, order=4)
calc.add_observable({
    **glc.cartesian_spins(prefix=""),
    "bond": glc.bond_operator([bond], 1),
})
calc.add_covariances(momenta=[[0], [.5]])
r = calc.run()

for name in r.observable_names:
    v = r.variance(name)
    print(name, "variance through beta^", v.order, v.coefficients)
print("Cxy", r.covariance("x", "y").coefficients)
print("Cz,bond at q=1/4", r.covariance("z", "bond", momentum=[.25]).coefficients)
print("Szz at q=1/2", r.variance("z", momentum=[.5]).coefficients)
print("Transverse susceptibility", r.susceptibility("x").coefficients)
