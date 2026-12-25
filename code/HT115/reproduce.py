"""Böhm and Leschke, Physica A 199, 116 (1993), Tables I-III. Spin-1 chains.

    H = -Js Σ_n [Sˣ_n Sˣ_{n+1} + Sʸ_n Sʸ_{n+1} + (1-η) Sᶻ_n Sᶻ_{n+1}],
with η = 0 for the XXX chain and η = 1 for the XX chain. At infinite temperature the
correlations have the short-time expansion, Eqs. (5) and (7),
    <Sᵅ_0 Sᵅ_n(t)> / <Sᵅ_0 Sᵅ_0> = Σ_l (-1)ˡ M_2l(n) (Jt)²ˡ / (2l)!
GLC returns the moments of <Sᵅ_0 Sᵅ_n(t)> for Js = 1. The even ones do not depend on the sign
of H, so H is entered without its minus sign.
"""
import json
import glc

XXX = 1
XX = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]

data = {}
for name, exchange, axis, order in [
        ("XXXz", XXX, "z", 18), ("XXz", XX, "z", 22), ("XXx", XX, "x", 22)]:
    chain = glc.model()
    spin = chain.add_spin(1)
    chain.add_exchange(spin, spin, [1], exchange)
    # The moments of order 20 and 22 have more digits than double precision holds. The runs to
    # order 22 need up to 24 GB of memory, so the default limit of 8 GB is raised.
    calc = glc.frequency_moments(chain, order=order, arithmetic="quad" if order == 22 else None,
                                 limits={"max_support_workspace_bytes": 32 * 1024**3})
    calc.add_observable(axis, glc.spin(axis))
    result = calc.run()
    if order == 22:
        rows = result.to_decimal_dict()["frequency_moments"]["covariance"]
        data[name] = {row["delta"][0]: [str(re) for re, im in row["coefficients"]] for row in rows}
    else:
        data[name] = {n: result.frequency_correlation(axis, delta=[n]).real for n in range(10)}

with open("result.json", "w") as f:
    json.dump(data, f)
