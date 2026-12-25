"""Tucker, J. Phys. C 11, 4377 (1978). Heisenberg paramagnet with diluted bonds.

    H = -½ Σ_mn [J0(R_mn) c⁰_mn Sᶻ_m Sᶻ_n + J+(R_mn) c⁺_mn S⁺_m S⁻_n],
Eqs. (1) and (18) for spin 1/2 without single-ion anisotropy. The sum counts each bond
twice, so a bond has -J0 c⁰ SᶻSᶻ - J+ c⁺ (SˣSˣ + SʸSʸ). The switches c⁰ and c⁺ are 0 or 1 at
random. In model (a) they are the same for a bond, and in model (b) they are independent.
Frequency moments at infinite temperature, averaged over the switches,
    <[H,[H,...[H, Sᵅ_R]...]] Sᵅ_0>  (n commutators),
for n = 2 and 4 on five lattices, and n = 6 for the isotropic chain and square lattice.

Each site gets a label that H does not change, and the label sets the switches of its bonds.
At infinite temperature all labels are equally likely, which averages over the switches.
A switch is on if (label & mask) has an odd number of binary ones. With a different mask for
each bond, every switch is on with probability 1/2 and any two of them are independent.
That is enough for n = 4, where at most two switches of one label occur together. For n = 6
a label has only one switch on the chain and two on the square lattice.
"""
import json
import numpy as np
import glc

S = {"x": np.array([[0, 1], [1, 0]])/2,
     "y": np.array([[0, -1j], [1j, 0]])/2,
     "z": np.array([[1, 0], [0, -1]])/2}

def diluted(vectors, bonds, independent):
    """Model with switches on bonds = [(shift, J0, J+), ...], and its site."""
    labels = 2**(len(bonds)*(1 + independent)).bit_length()  # more than the largest mask

    def switched(k, mask):
        on = [(label & mask).bit_count() % 2 for label in range(labels)]
        return np.kron(np.diag(on), S[k])

    operators = {k: np.kron(np.eye(labels), S[k]) for k in S}
    terms = []
    for mask, (shift, J0, Jplus) in enumerate(bonds, start=1):
        for k, J in [("x", Jplus), ("y", Jplus), ("z", J0)]:
            if k == "z" and independent:
                # The label at the far end of the bond has the second switch.
                name = f"z{mask + len(bonds)}"
                operators[name] = switched(k, mask + len(bonds))
                terms.append((k, name, shift, -J))
            else:
                operators[f"{k}{mask}"] = switched(k, mask)
                terms.append((f"{k}{mask}", k, shift, -J))
    model = glc.model(glc.unit_cell(*vectors))
    site = model.add_local(np.zeros((2*labels, 2*labels)), operators, [0]*len(vectors))
    for left, right, shift, coupling in terms:
        model.add_product(site, left, site, right, shift, coupling)
    return model, site

lattices = {
    "line":   [[1]],
    "square": [[1, 0], [0, 1]],
    "sc":     [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc":    [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc":    [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}
separations = {"line": [[0], [1], [2], [3]],
               "square": [[0, 0], [1, 0], [2, 0], [3, 0], [1, 1], [2, 1]]}
J = 2

def sixth_moments(result, lattice, operator):
    return {"".join(map(str, R)): result.frequency_correlation(operator, delta=R)[6].real
            for R in separations[lattice]}

data = {"n=2,4": {}, "n=6": {}}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0]*len(vectors))
    for model_name in ["a", "b"]:
        # J0 = J and J+ = GJ for first neighbours, J0 = HJ and J+ = LJ for second neighbours.
        for G, H, L in [(1, 0, 0), (0.5, 0, 0), (2, 0, 0), (0.5, -1, 0.25)]:
            bonds = [(b.shift, J, G*J) for b in glc.neighbours(cell)]
            if H:
                if model_name == "b" and lattice in ("sc", "fcc"):
                    continue  # 18 switches per site, and matrices twice as large
                bonds += [(b.shift, H*J, L*J) for b in glc.neighbours(cell, shell=2)]
            isotropic = lattice in separations and model_name == "a" and G == 1

            model, site = diluted(vectors, bonds, independent=model_name == "b")
            calc = glc.frequency_moments(model, order=6 if isotropic else 4)
            calc.add_observable({k: glc.operator(site, k) for k in "xz"})
            result = calc.run()
            for q in [1, 2, 3, 4]:  # in eighths of the first reciprocal vector
                for k in "xz":
                    moments = result.frequency_moments(
                        k, momentum=[q/8] + [0]*(len(vectors) - 1), per="cell")
                    data["n=2,4"][f"{lattice},{model_name},{G},{H},{L},{q},{k}"] = {
                        n: moments[n].real for n in (2, 4)}
            if isotropic:
                data["n=6"][f"{lattice} c=1/2"] = sixth_moments(result, lattice, "z")

# The same isotropic magnets with every bond present.
for lattice in separations:
    cell = glc.unit_cell(*lattices[lattice])
    cell.add_site([0]*len(lattices[lattice]))
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), -J)
    calc = glc.frequency_moments(model, order=6)
    calc.add_observable("z", glc.spin("z"))
    data["n=6"][f"{lattice} c=1"] = sixth_moments(calc.run(), lattice, "z")

with open("result.json", "w") as f:
    json.dump(data, f)
