"""Jiang et al., arXiv:2602.05912, Table S4(a), third-order NLCE.

Open spin-1/2 chains of n = 4, 6 and 8 sites with random couplings, Eq. (D2),
    H = Σ_i J_i Z_i Z_{i+1} + Σ_i g_i X_i + Σ_i z_i Z_i,
at inverse temperature β = 2, with Pauli matrices X and Z. The transverse-field model TF
has z = 0 and L = 2n-1 coefficients. The mixed-field model MF has all L = 3n-1.
For every Pauli term in H, the numerical linked cluster sum over intervals of up to three
sites is compared with the exact expectation value. Eq. (D1) averages the squared error
over the L terms and over chains with independent uniform coefficients in [-b, b].
"""
import json
import numpy as np
import glc

# The paper uses three sets of 8192 chains and does not list them. Here 128 chains are drawn
# for each case, so the averages can only agree within their statistical errors.
chains = 128
rng = np.random.default_rng(4919)

data = {}
for n in [4, 6, 8]:
    for family, L in [("TF", 2*n - 1), ("MF", 3*n - 1)]:
        for ensemble, b in [("regional", 2/np.sqrt(L)), ("broad", 1)]:
            errors = []
            for c in rng.uniform(-b, b, (chains, L)):
                J, g = c[:n-1], c[n-1:2*n-1]
                z = c[2*n-1:] if family == "MF" else np.zeros(n)

                # With spins S = σ/2 the exchange is 4J. GLC takes the field as -h·S.
                chain = glc.model()
                spins = [chain.add_spin(0.5) for _ in range(n)]
                terms = {}
                for i in range(n):
                    chain.set_field(spins[i], [-2*g[i], 0, -2*z[i]])
                    only_i = [2*(j == i) for j in range(n)]
                    terms[f"x{i}"] = glc.spin("x", weights=only_i)  # X_i
                    if family == "MF":
                        terms[f"z{i}"] = glc.spin("z", weights=only_i)  # Z_i
                ZZ = np.diag([0, 0, 4.])
                for i in range(n - 1):
                    link = chain.add_exchange(spins[i], spins[i+1], [0], (J[i]*ZZ).tolist())
                    terms[f"zz{i}"] = glc.bond_operator([link.bond], ZZ.tolist())  # Z_i Z_{i+1}

                # The whole chain is the only cluster of n sites, so order n is exact.
                calc = glc.nlce(chain, order=n, expansion=glc.sites(), betas=[2])
                calc.add_expectation(terms)
                result = calc.run()
                values = [result.expectation(name, per="cell") for name in terms]
                errors.append(np.mean([(v.at_order(3)[0] - v.at_order(n)[0])**2 for v in values]))
            data.setdefault(f"{family}_{ensemble}", {})[n] = errors

with open("result.json", "w") as f:
    json.dump(data, f)
