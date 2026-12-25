"""Rojas, Corrêa Silva, de Souza and Thomaz, Physica A 356, 575 (2005). Spin-1 ladder with equal
couplings between all spins of neighbouring rungs.

    H = Σ_i [ -2J₀ + g S_i·S_i + J (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1} + Δ Sᶻ_i Sᶻ_{i+1})
              - h Sᶻ_i + d (Sᶻ_i)² ],  Eq. (2),
where S_i = σ_i + τ_i is the sum of the two spins 1 on rung i. For g = J₀/2 the first two terms
are the exchange J₀ σ_i·τ_i. Appendix A gives the free energy per rung W = -(log Z)/β through β⁶.
The series of log Z through β⁷ is calculated for nine sets of couplings.
"""
import json
import glc

settings = {f"Delta={Delta}": (1, Delta, 0, 0, 0, 0) for Delta in [-1, 0.5, 1, 1.5]}
settings.update({  # (J, Δ, J₀, g, d, h)
    "F1a": (1, -0.3, 1, 0.5, -0.35, 0),  # Fig. 1(a)
    "F1b": (1, 1, -1, -0.5, 0, 0),       # Fig. 1(b)
    "F3": (1, 1, -1, -0.5, 0, 1),        # Fig. 3 at h = 1
    "A": (1/2, -3/4, 1/4, 1/4, 1/8, 3/8),
    "B": (-3/4, 5/4, -1/4, -1/8, 1/4, 1/2),
})

sz = glc.spin_components()[2]
data = {}
for name, (J, Delta, J0, g, d, h) in settings.items():
    # On a rung, S·S = 4 + 2 σ·τ and (Sᶻ)² = (σᶻ)² + (τᶻ)² + 2 σᶻτᶻ. The terms of a single spin,
    # with half of the constant 4g - 2J₀, go into onsite.
    onsite = d*sz**2 - h*sz + 2*g - J0
    model = glc.model()
    sigma = model.add_spin(1, [0], onsite=onsite)
    tau = model.add_spin(1, [0.5], onsite=onsite)
    if g or d:
        model.add_exchange(sigma, tau, [0], [[2*g, 0, 0], [0, 2*g, 0], [0, 0, 2*(g + d)]])
    links = [model.cell.bond(a, b, [1]) for a in (sigma, tau) for b in (sigma, tau)]
    model.add_exchange(links, [[J, 0, 0], [0, J, 0], [0, 0, J*Delta]])
    result = glc.high_temperature(model, order=7).run()
    data[name] = result.log_partition(per="cell").coefficients  # A cell is a rung.

with open("result.json", "w") as f:
    json.dump(data, f)
