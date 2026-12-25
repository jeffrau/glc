"""Compare with Gelfand, Singh and Huse, J. Stat. Phys. 59, 1093 (1990), Tables III-VIII.

All quantities are per spin. The tables print, with η = ±1 for equal or opposite sublattices:
  E       energy, times 4 for spin 1/2 in Table III, 800 and 8 in Tables IV and V, 2 in Tables VII and VIII
  M       staggered magnetization, Eq. (1.9), 2M in Table III
  mu0     μ₀ = Σ_i η_0i <S₀·S_i>, Eq. (1.4). Tables IV and V print 4μ₀.
  mu2     μ₂, the same sum weighted with r², Eq. (1.5). Tables IV and V print 4μ₂.
  L0, L2  μ₀ and μ₂ for SᶻSᶻ alone, less <S₀ᶻ><S_iᶻ>, Eq. (1.10), Table VI
  A0, A2  μ₀ and μ₂ for SᶻSᶻ + Δ(SˣSˣ + SʸSʸ), Eq. (4.6), Table VII
  B0, B2  μ₀ and μ₂ in Table VIII
  D       <S₁·S₂> - <S₀·S₁> with the dimers on bonds such as (0,1), Eq. (4.3)
  chi     χ = -∂²E/∂H² in a staggered field along z, Eq. (1.8). chi1000 is 1000χ.
Models "a..." are Table VII with Δ in the name, "b..." Table VIII with β, "i..." Table VI with λ.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def second_moment(structure_factor, length, dimension):
    """μ₂ = 2d ξ² S. GLC's ξ² = -∇²S/(2d S) at the Néel wavevector, and -∇²S is the sum weighted with r²."""
    return [2*dimension*sum(structure_factor[p]*length[n-p] for p in range(n+1))
            for n in range(min(len(structure_factor), len(length)))]

def times(factor, series):
    return [factor*c for c in series]

table = {}
table["ising"] = {"4E": times(4, result["ising"]["E"]), "2M": times(2, result["ising"]["M"])}

# The dimer expansions for spin 1/2 are isotropic, so <S·S> is three times <SᶻSᶻ>.
for name in ("chain", "columnar", "staggered", "honeycomb"):
    r = result[name]
    dimension = 1 if name == "chain" else 2
    energy = 800 if name == "chain" else 8
    table[name] = {f"{energy}E": times(energy, r["E"]), "4mu0": times(4*3, r["zz"]),
                   "4mu2": times(4*3, second_moment(r["zz"], r["length²"], dimension)), "chi": r["chi"]}

for name in ("i1", "i0.8", "i0.4"):
    r = result[name]
    table[name] = {"E": r["E"], "M": r["M"], "L0": r["zz"]}
table["i1"]["L2"] = second_moment(result["i1"]["zz"], result["i1"]["length²"], 1)

halved = {}       # χ with ±1 in place of ±2 for S₁ᶻ - S₂ᶻ on the dimer states |1,-1> and |-1,1>
fixed_onsite = {} # A0 with 2(1+2Δ)/3 in place of <(S₀,S₀)_Δ>
for name, delta, m, chi, scale in (("a0.6", 0.6, "A", "chiZ", 1), ("a1", 1, "A", "chiZ", 1),
                                   ("a1.6", 1.6, "A", "chiZ", 1), ("b1", 1, "B", "chiB", 1),
                                   ("b50", 1, "B", "chi1000", 1000)):
    r = result[name]
    mu0 = [z + 2*delta*x for x, z in zip(r["xx"], r["zz"])]
    mu2 = [z + 2*delta*x for x, z in zip(second_moment(r["xx"], r["length² x"], 1),
                                         second_moment(r["zz"], r["length² z"], 1))]
    table[name] = {"2E": times(2, r["E"]), m+"0": mu0, m+"2": mu2, chi: times(scale, r["chi"])}
    halved[name, chi] = times(scale, r["chi halved"])
    if "D" in r:
        table[name]["D"] = r["D"]
    if name in ("a0.6", "a1.6"):
        # <(S₀,S₀)_Δ> = <(Sᶻ)²> + Δ(2 - <(Sᶻ)²>) for spin 1
        onsite = [(1 - delta)*c for c in r["(Sz)²"]]
        onsite[0] += 2*delta
        fixed_onsite[name, "A0"] = [c - o for c, o in zip(mu0, onsite)]
        fixed_onsite[name, "A0"][0] += 2*(1 + 2*delta)/3

for row in reference:
    calculated = table[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Most of the differences are in χ and A0. Two changes to the calculation reproduce the printed
# numbers. That the authors made them is inferred from this agreement alone, and the comparison
# above does not use them. The paper's λ⁰ terms were calculated separately, by hand (p. 1140).
for text, changed, lowest in (
        ("χ beyond λ⁰ with the matrix elements ±2 of the staggered field set to ±1", halved, 1),
        ("A0 at Δ = 0.6 and 1.6 with the on-site term 2(1+2Δ)/3", fixed_onsite, 0)):
    agree = [abs(changed[row["model"], row["observable"]][int(row["power"])] - float(row["source"]))
             <= float(row["tolerance"]) for row in reference
             if (row["model"], row["observable"]) in changed and int(row["power"]) >= lowest]
    print(sum(agree), "of", len(agree), "agree:", text)
