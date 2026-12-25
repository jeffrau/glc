"""Collins, Phys. Rev. B 4, 1588 (1971), Tables I and II. Frequency moments of a paramagnet.

Heisenberg model H = -2J Σ S_i·S_j over nearest-neighbour bonds of the simple cubic and bcc
lattices. The moments are those of Im χ(k,ω)/ω,
    <ωᵖ> = ∫ dω ωᵖ⁻¹ Im χ(k,ω) / ∫ dω ω⁻¹ Im χ(k,ω),  p = 2, 4,
as series in βJ at long wavelength for the ferromagnet (Table I) and in β|J| at the ordering
wavevector for the antiferromagnet (Table II).

Im χ(k,ω) is proportional to (1 - e^(-βω)) S(k,ω), and S(k,-ω) = e^(-βω) S(k,ω). So
    <ωᵖ> = 2 M_(p-1)(k) / χ(k),
with the static susceptibility χ(k) and the odd moments of S(k,ω),
    M_n(k) = Σ_R exp(ik·R) <[...[[Sᶻ_0, H], H]..., H] Sᶻ_R>  (n commutators).
The paper does not print H. The factor 2 is that of Rushbrooke and Wood, whose notation it uses.
"""
import json
from itertools import product
import glc

lattices = {
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
Q = [1/2, 1/2, 1/2]  # (½½½) for sc and (100) for bcc, in primitive reciprocal vectors
# For odd n the average of A Sᶻ_R in M_n is half that of [A, Sᶻ_R], where A is the nested
# commutator. A extends over n bonds, so M_n(R) vanishes beyond three bonds at any β.
separations = list(product(range(-3, 4), repeat=3))

data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    for S in (0.5, 1, 2.5):
        for J in (1, -1):
            model = glc.model(cell, spin=S)
            model.add_exchange(glc.neighbours(cell), -2*J)
            moments = {}
            for n, order in [(1, 4), (3, 2)]:  # the paper stops at n + order = 5
                calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs")
                calc.add_frequency_moments({"Sz": glc.spin("z")}, powers=[n])
                result = calc.run()
                if J > 0:
                    # M_n(k) vanishes at k = 0. This is the coefficient of kx².
                    rows = []
                    for R in separations:
                        x = sum(r*v[0] for r, v in zip(R, vectors))
                        M = result.frequency_moment_at("Sz", n, delta=R).coefficients
                        rows.append([-x**2/2*m.real for m in M])
                    moments[n] = [sum(column) for column in zip(*rows)]
                else:
                    moments[n] = result.frequency_moment("Sz", n, momentum=Q).coefficients

            # The order counts two powers of β that belong to the field, so 5 gives χ through β⁴.
            calc = glc.high_temperature(model, order=5, algorithm="abstract_graphs")
            calc.add_expectation("Sz", glc.spin("z"))
            calc.add_susceptibility("Sz", spatial=True)
            chi = calc.run().susceptibility("Sz", momentum=[0, 0, 0] if J > 0 else Q)
            data[f"{name},{S},{J}"] = {"M1": moments[1], "M3": moments[3], "chi": chi.coefficients}

with open("result.json", "w") as f:
    json.dump(data, f, indent=1)
