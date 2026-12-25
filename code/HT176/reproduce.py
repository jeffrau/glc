"""Bühler, Löw, Schmidt and Uhrig, Phys. Rev. B 67, 134428 (2003). Two-leg ladder with ring exchange.

    H = Σ_i { J⊥ S1_i·S2_i + J∥ (S1_i·S1_{i+1} + S2_i·S2_{i+1})
              + 2Jcyc [(S1_i·S1_{i+1})(S2_i·S2_{i+1}) + (S1_i·S2_i)(S1_{i+1}·S2_{i+1})
                       - (S1_i·S2_{i+1})(S2_i·S1_{i+1})] },  Eq. (1),
with spin 1/2. S1_i and S2_i are the two spins of rung i. High-temperature series in β = J⊥/T
for log Z and the uniform susceptibility, for a set of values of x = J∥/J⊥ and xcyc = Jcyc/J⊥.
"""
import json
import numpy as np
import glc

# The four states of a rung are one site. The operator "xz" is Sˣ on leg 1 times Sᶻ on leg 2,
# and "i" stands for the identity.
one_spin = {"i": np.eye(2),
            "x": np.array([[0, 1], [1, 0]])/2,
            "y": np.array([[0, -1j], [1j, 0]])/2,
            "z": np.array([[1, 0], [0, -1]])/2}
operators = {a + b: np.kron(A, B).tolist() for a, A in one_spin.items() for b, B in one_spin.items()}
S1_S2 = sum(np.kron(one_spin[a], one_spin[a]) for a in "xyz").tolist()
operators["S1.S2"] = S1_S2

data = []
# The coefficient of βⁿ is a polynomial in x and xcyc of degree n, at most six. These 28 points
# fix its 28 coefficients.
for i in range(7):
    for j in range(7 - i):
        x, xcyc = (i - 2)/2, (j - 2)/2
        model = glc.model()  # a chain of rungs
        rung = model.add_local(S1_S2, operators, physical_spins=2)
        model.add_product(rung, "S1.S2", rung, "S1.S2", [1], 2*xcyc)
        for a in "xyz":
            model.add_product(rung, a+"i", rung, a+"i", [1], x)  # leg 1
            model.add_product(rung, "i"+a, rung, "i"+a, [1], x)  # leg 2
            for b in "xyz":
                # Sum over a and b: (S1_i·S1_{i+1})(S2_i·S2_{i+1}), then (S1_i·S2_{i+1})(S2_i·S1_{i+1}).
                model.add_product(rung, a+b, rung, a+b, [1], 2*xcyc)
                model.add_product(rung, a+b, rung, b+a, [1], -2*xcyc)

        calc = glc.high_temperature(model, order=6)
        calc.add_observable("Sz", glc.components([glc.operator(rung, "zi"), glc.operator(rung, "iz")]))
        result = calc.run()
        data.append({"x": x, "xcyc": xcyc,  # both series are per spin
                     "log_partition": result.log_partition().coefficients,
                     "susceptibility": result.susceptibility("Sz").coefficients})

with open("result.json", "w") as f:
    json.dump(data, f)
