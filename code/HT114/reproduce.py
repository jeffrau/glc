"""Böhm and Leschke, J. Phys. A 25, 1043 (1992), Table 1. Spin-1/2 Heisenberg chain.

    H = -2J Σ_n S_n·S_{n+1},  J = 1.
At infinite temperature the correlations have the short-time expansion, Eqs. (2) and (8),
    <Sᶻ_0 Sᶻ_n(t)> / <Sᶻ_0 Sᶻ_0> = Σ_l (-1)ˡ M_2l(n) (Jt)²ˡ / (2l)!
GLC returns the moments M. They are calculated through order 30 in the infinite chain, where
they vanish for n > 15.
"""
import json
import glc

chain = glc.model()
spin = chain.add_spin(0.5)
chain.add_exchange(spin, spin, [1], -2)

# The moments are integers of up to 23 digits, too long for double precision.
calc = glc.frequency_moments(chain, order=30, arithmetic="quad")
calc.add_observable("z", glc.spin([0, 0, 2]))  # 2Sᶻ has unit variance, so this is the ratio above.
result = calc.run()

# The decimal output keeps every digit. Each number is written as text.
moments = result.to_decimal_dict()["frequency_moments"]["covariance"]
data = {row["delta"][0]: [str(real) for real, imaginary in row["coefficients"]] for row in moments}
with open("result.json", "w") as f:
    json.dump(data, f)
