"""Janson et al., Phys. Rev. Lett. 117, 037206 (2016). Coupled spin-1/2 trimers in volborthite.

Strong bonds J form trimers with spins S_0 - S_1 - S_2, Fig. 2(a). The ends S_0 and S_2 of all
trimers form chains along b, with J1 between first and J2 between second neighbours. J' joins
the centre S_1 of a trimer to ends of its neighbours. With J = 1,
    H = Σ_trimers (S_0·S_1 + S_1·S_2) + J1 Σ S_i·S_j + J2 Σ S_i·S_j + J' Σ S_i·S_j - h Σ_i Sᶻ_i,
where the last three exchange sums run over the pairs just named.
Expansion in J1, J2 and J' about isolated trimers, as in the supplement, which is part of
arXiv:1509.07333v2. The result is the amplitude for one excited trimer to hop.
"""
import json
import glc

# The centres of the trimers form a triangular lattice with steps u and v, Fig. S3. Trimers A
# lie along u and trimers B along v. The cell vectors are b = u + v and v - u, and B is at u.
# S_0, S_1 and S_2 of A are at -u/2, 0 and u/2. Those of B are at u - v/2, u and u + v/2.
cell = glc.unit_cell([1, 0], [0, 1])
A = [cell.add_site([t/4, -t/4]) for t in (-1, 0, 1)]
B = [cell.add_site([1/2 + t/4, -1/2 + t/4]) for t in (-1, 0, 1)]

# Hops between a trimer A and a second trimer, as (0, type of the second, its cell), where type 0
# is A and 1 is B. The comments give the distance.
# The names are those of the effective couplings 𝒥1, 𝒥2, 𝒥2', ... between trimers in Table S4,
# not of the exchange J1 and J2 between spins.
hops = {"onsite": (0, 0, (0, 0, 0)),
        "J1": (0, 1, (0, 0, 0)),    # u
        "J2": (0, 0, (1, 0, 0)),    # u + v
        "J2p": (0, 0, (0, 1, 0)),   # v - u
        "J3": (0, 0, (1, -1, 0)),   # 2u
        "J3p": (0, 0, (1, 1, 0)),   # 2v
        "J4": (0, 1, (1, 0, 0)),    # 2u + v
        "J5": (0, 0, (2, 0, 0))}    # 2(u + v)

def hopping(J1, Jp, J2, h, order):
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    for S0, S1, S2 in (A, B):
        model.add_exchange(S0, S1, [0, 0], 1)
        model.add_exchange(S1, S2, [0, 0], 1)
        for end in (S0, S2):
            model.add_exchange(end, end, [1, 0], J2)
    # The end i of A next to the trimers B at ±u, and then the end i of B at ±v next to A.
    for i, shift in [(2, [0, 0]), (0, [-1, 1])]:
        model.add_exchange(A[i], B[i], shift, J1)
        model.add_exchange(A[i], B[1], shift, Jp)
    for i, shift in [(0, [0, 1]), (2, [-1, 0])]:
        model.add_exchange(A[i], B[i], shift, J1)
        model.add_exchange(A[1], B[i], shift, Jp)

    # Exchange inside a trimer and the field are the unperturbed part.
    calc = glc.local_product(model, blocks=[A, B], order=order)
    calc.add_excitations()  # the lowest one
    table = calc.run().hopping
    zero = [0]*(order + 1)
    return {"J1": J1, "Jp": Jp, "J2": J2,
            "hops": {name: [c.real for c in table.get(hop, zero)] for name, hop in hops.items()}}

# An isolated trimer has total Sᶻ = 1/2 for 0 < h < 3/2, the 1/3 plateau, and 3/2 above.
# The value of h only selects the state and its lowest excitation.
single = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
data = {
    # Plateau, Sᶻ = 1/2 -> -1/2, which costs h. Six points fix a quadratic form in the couplings.
    # The last point has the couplings of volborthite, Eq. (9).
    "low": [hopping(*J, h=0.4, order=2)
            for J in single + [(1, 1, 0), (1, 0, 1), (0, 1, 1), (-0.5, -0.2, 0.2)]],
    # Plateau, 1/2 -> 3/2, which costs 3/2 - h. The paper stops at first order here.
    "plateau": [hopping(*J, h=1.1, order=1) for J in single],
    # Saturation, 3/2 -> 1/2, which costs h - 3/2.
    "saturated": [hopping(*J, h=1.9, order=1) for J in single],
}
with open("result.json", "w") as f:
    json.dump(data, f)
