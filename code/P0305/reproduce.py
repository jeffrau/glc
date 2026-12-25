"""Oitmaa, Hamer and Zheng, Series Expansion Methods for Strongly Interacting Lattice
Models (Cambridge, 2006), Chapter 7. Spin-1/2 Heisenberg chains at finite temperature.

Uniform chain, in powers of x = βJ/4 with J > 0. The free energy and uniform
susceptibility are for the ferromagnet, H = -J Σ_i S_i·S_{i+1}. The staggered
susceptibility is for the antiferromagnet, H = J Σ_i S_i·S_{i+1}.

Alternating chain, Eq. (7.72) with J = 1, in powers of λ at fixed β and in powers of β,
    H = Σ_i S_{2i}·S_{2i+1} + 4λ Σ_i S_{2i-1}·S_{2i}.
The book adds 3/4 per strong bond, which changes only the term of log Z linear in β. compare.py
puts it back.
"""
import json
import numpy as np
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])

def chain(strong, weak):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], strong)
    model.add_exchange(b, a, [1], weak)
    return model

def open_chain(n, J):
    # The sites of one large cell, with no bonds between cells.
    segment = glc.unit_cell([n + 1])
    sites = [segment.add_site([i]) for i in range(n)]
    model = glc.model(segment, spin=0.5)
    for i, j in zip(sites, sites[1:]):
        model.add_exchange(i, j, [0], J)
    return model

def thermal(model, weights, order):
    """log Z and kT times the susceptibility of Σ_i weights[i] Sᶻ_i, per cell."""
    # The order counts two powers of β that belong to the field.
    calc = glc.high_temperature(model, order=order, arithmetic="rational", algorithm="abstract_graphs")
    calc.add_observable("M", glc.spin("z", weights=weights))
    result = calc.run()
    return {"log Z": result.log_partition(per="cell").coefficients_text,
            "T chi": result.susceptibility("M", per="cell").coefficients_text[1:]}

# With J = 4 the coefficients of βⁿ are those of xⁿ. The magnetization is uniform for the
# ferromagnet and staggered for the antiferromagnet.
data = {"chain": {"ferromagnet": thermal(chain(-4, -4), [1, 1], order=6),
                  "antiferromagnet": thermal(chain(4, 4), [1, -1], order=6)}}
# Open chains of one to five spins, Tables 7.4-7.7.
data["open"] = [{"ferromagnet": thermal(open_chain(n, -4), [1]*n, order=8),
                 "antiferromagnet": thermal(open_chain(n, 4), [(-1)**i for i in range(n)], order=7)}
                for n in range(1, 6)]

# Alternating chain at fixed β. Each weak bond must act at least twice, so clusters of up
# to three dimers give log Z through λ⁴. These λ are used to fit a polynomial.
betas = [0.5, 1, 2]
data["fixed beta"] = []
for lam in 0.25*np.polynomial.chebyshev.chebpts1(29):
    calc = glc.nlce(chain(1, 4*lam), betas=betas, order=3, expansion=glc.cells())
    # Contributions of clusters of one, two and three dimers.
    data["fixed beta"].append([lam, calc.run().log_partition(per="cell").increments])

# Alternating chain in powers of β. The coefficient of βⁿ is a polynomial of degree n in
# the weak exchange 4λ, so 17 values fix it through β¹⁶.
data["powers of beta"] = []
for weak in range(-8, 9):
    calc = glc.high_temperature(chain(1, weak), order=16, arithmetic="rational",
                                algorithm="abstract_graphs")
    data["powers of beta"].append([weak, calc.run().log_partition(per="cell").coefficients_text])

# Ground-state energy per dimer in powers of λ.
calc = glc.local_product(chain(1, 4), blocks=[[a, b]], order=4)
data["ground energy"] = calc.run().energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
