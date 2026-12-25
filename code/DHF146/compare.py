"""Compare with the supplement of Janson et al., Phys. Rev. Lett. 117, 037206 (2016).

Equations and tables are numbered as in arXiv:1509.07333v2.

Low field. In the 1/3 plateau every trimer is a pseudospin T = 1/2 that points up. The effective
model, Eq. (7), is Σ 𝒥_Δr T_r·T_{r+Δr} - h Σ Tᶻ_r. One flipped pseudospin hops by Δr with
amplitude 𝒥_Δr/2, so 𝒥 is twice the amplitude from GLC.
    Eq6, Eq8       coefficients in 𝒥 for J = 1. With 1, p and 2 for J1, J' and J2,
                   J3_1p is the coefficient of J1 J' in 𝒥3. J2p is 𝒥2' and J3p is 𝒥3'
    first, second  𝒥 to first and second order for the couplings of Eq. (9), Table S4
    I, II          the second-order model with only the first three or four 𝒥
    hc1, Q         field where a flipped trimer costs no energy, and Q/2π for its momentum
                   (Q, 0)/b

High field. Trimers with Sᶻ = 1/2 and 3/2 are the two states of another pseudospin. Its couplings
𝒥ˣʸ and 𝒥ᶻ and the centre h0 are given in Eq. (24) and, for volborthite, in Eq. (25).
    hc2, hc3       end of the plateau and saturation, Eq. (28)
    width_T        hc3 - hc2 in tesla. The printed 2.6 T does not follow from Eqs. (25) and (27),
                   which give 3.85 K or 2.66 T
Energies are divided by k_B. Capital H is the field in tesla.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J = 252  # K
J1, Jp, J2 = -0.5, -0.2, 0.2  # in units of J, Eq. (9)
kelvin_per_tesla = 2.151*0.671713815  # g μ_B/k_B with g from the paper

low, plateau, saturated = [{(run["J1"], run["Jp"], run["J2"]): run["hops"] for run in result[state]}
                           for state in ("low", "plateau", "saturated")]
names = ["J1", "J2", "J2p", "J3", "J3p", "J4", "J5"]
single = {"1": (1, 0, 0), "p": (0, 1, 0), "2": (0, 0, 1)}
calculated = {}

def lowest(J1=0, J2=0, J2p=0, J3=0, J3p=0, J4=0, J5=0):
    """Minimum of the lower band without its constant, Eqs. (14)-(16), and Q/2π."""
    Q = np.linspace(0, np.pi, 5001)               # k·(u+v), along b
    P = np.linspace(0, 2*np.pi, 101)[:, None]     # k·(u-v)
    ku, kv = (Q + P)/2, (Q - P)/2
    even = (J2*np.cos(ku + kv) + J2p*np.cos(ku - kv) + J5*np.cos(2*ku + 2*kv)
            + (J3 + J3p)/2*(np.cos(2*ku) + np.cos(2*kv)))
    mixing = J1*(np.cos(ku) + np.cos(kv)) + J4*(np.cos(2*ku + kv) + np.cos(ku + 2*kv))
    odd = (J3 - J3p)/2*(np.cos(2*ku) - np.cos(2*kv))
    band = even - np.hypot(mixing, odd)
    _, q = np.unravel_index(band.argmin(), band.shape)
    return band.min(), Q[q]/(2*np.pi)

# Low field, coefficients of the linear and quadratic terms.
for name in names:
    square = {}
    for a, x in single.items():
        _, linear, square[a] = 2*np.array(low[x][name])
        calculated["Eq6", f"{name}_{a}"] = linear
        calculated["Eq8", f"{name}_{a}{a}"] = square[a]
    for a, b in ["1p", "12", "p2"]:
        both = tuple(np.add(single[a], single[b]))
        calculated["Eq8", f"{name}_{a}{b}"] = 2*low[both][name][2] - square[a] - square[b]

# Low field, volborthite.
terms = {name: 2*J*np.array(low[J1, Jp, J2][name]) for name in names}
first = {name: x[1] for name, x in terms.items()}
second = {name: x[1] + x[2] for name, x in terms.items()}
models = {"first": first, "second": second,
          "I": {name: second[name] for name in names[:3]},
          "II": {name: second[name] for name in names[:4]}}
for model, exchange in models.items():
    for name, x in exchange.items():
        calculated[model, name] = x
    # The constant is minus the sum of the exchange over all neighbours, Eq. (11).
    constant = -sum(x*(2 if name in ("J1", "J4") else 1) for name, x in exchange.items())
    minimum, Q = lowest(**exchange)
    hc1 = -(constant + minimum)
    calculated[model, "hc1_K"] = hc1
    calculated[model, "Hc1_T"] = hc1/kelvin_per_tesla
    calculated[model, "Q"] = Q

# High field, coefficients of the linear terms. The first-order cost of one flip is
# ±(h0 - h) - (2 𝒥ᶻ1 + 𝒥ᶻ2), with plus in the plateau and minus at saturation, Eq. (26).
xxz = {}
for a, x in single.items():
    up, down = plateau[x]["onsite"][1], saturated[x]["onsite"][1]
    z = -(up + down)/2
    # J1 and J' join trimers at u and v. J2 joins trimers at u + v.
    xxz[a] = {"xy1": 2*plateau[x]["J1"][1], "z1": z/2 if a != "2" else 0,
              "xy2": 2*plateau[x]["J2"][1], "z2": z if a == "2" else 0, "h0": (up - down)/2}
    for name, c in xxz[a].items():
        calculated["Eq24", f"{name}_{a}"] = c

# High field, volborthite.
exchange = {name: J*(J1*xxz["1"][name] + Jp*xxz["p"][name] + J2*xxz["2"][name])
            for name in xxz["1"]}
h0 = 3/2*J + exchange.pop("h0")
for name, x in exchange.items():
    calculated["Eq25", name] = x
minimum, Q = lowest(J1=exchange["xy1"], J2=exchange["xy2"])
half_width = 2*exchange["z1"] + exchange["z2"] - minimum  # Eqs. (26) and (27)
hc2, hc3 = h0 - half_width, h0 + half_width
for name, x in [("h0", h0), ("hc2", hc2), ("hc3", hc3), ("Q", Q), ("Hc2", hc2/kelvin_per_tesla),
                ("Hc3", hc3/kelvin_per_tesla), ("width_T", (hc3 - hc2)/kelvin_per_tesla)]:
    calculated["high", name] = x

for row in reference:
    x = calculated[row["model"], row["observable"]]
    residual = x - float(Fraction(row["source"]))
    row.update(actual=x, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
