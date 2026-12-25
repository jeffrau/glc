"""Pfeuty and Elliott, J. Phys. C 4, 2370 (1971).

Spin-1/2 Ising model in a transverse field on the d-dimensional hypercubic lattice, Eq. (1.1),
    H = -Γ Σ_i Sˣ_i - J Σ_<ij> Sᶻ_i Sᶻ_j,
with q = 2d neighbours. Two expansions at zero temperature:
  1. in x = 2Γ/(qJ) about the ordered state, for the magnetization, Eqs. (3.2) and (3.3)
  2. in y = qJ/(2Γ) about the state with every spin along the field, for the correlation sum
     G = Σ_n <Sᶻ_i Sᶻ_(i+n)>, Eqs. (4.2) and (4.3), and the excitation energy, Eq. (4.14)
"""
import json
import glc

data = {}
for d in [1, 2, 3]:
    q = 2*d
    cell = glc.unit_cell(*[[int(i == j) for j in range(d)] for i in range(d)])
    cell.add_site([0]*d)
    # With Γ = 1 and J = 2/q, both x and y are one. GLC then returns the coefficients of
    # their powers, and energies in units of Γ.
    model = glc.model(cell, spin=0.5, field=[1, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -2/q]])

    calc = glc.ising(model, axes=[[0, 0, 1]], order=6, algorithm="sites")
    calc.add_observable("M", glc.spin("z"))
    M = calc.run().expectation("M").coefficients

    calc = glc.high_field(model, order=4)
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    calc.add_excitations()
    result = calc.run()
    G = result.variance("Sz", momentum=[0]*d).coefficients
    # The energy depends on momentum through γ(k) = (1/d) Σ_a cos k_a. On the diagonal
    # k = (2π/6)(m, m, ...) it is 1, 1/2, -1/2 and -1 for m = 0, 1, 2 and 3.
    omega = [result.band_series([m/6]*d).coefficients for m in range(4)]
    data[d] = {"M": M, "G": G, "omega": omega}

with open("result.json", "w") as f:
    json.dump(data, f)
