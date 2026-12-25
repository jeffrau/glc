"""Compare with Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Fig. 1(b), left inset.

Heat capacity per site with k_B = 1, summed through clusters of eight sites, for the U in the column
"model". Eq. (7) corrects for the change of μ with T at constant density. At one particle per site
the correction is zero, because H at μ = U/2 is symmetric between particles and holes.

The caption says that the curves are Euler sums for the last six terms. Euler's method replaces the
sums S_m, ..., S_8 by the averages of neighbours until one number is left.
  tail6  starts from S_2, which transforms the last six terms
  tail5  starts from S_3. The last six terms through nine sites begin at the same place.
Neither gives the published curves at low temperature. Van Wijngaarden's form of the method, the
routine eulsum of Numerical Recipes, does so at every point if it starts from S_3. The last line
printed below counts these points.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def euler(sums):
    while len(sums) > 1:
        sums = [(s + t)/2 for s, t in zip(sums, sums[1:])]
    return sums[0]

def van_wijngaarden(terms):
    """Sum the terms, averaging once more with each new term unless that average is larger."""
    averages, total = [terms[0]], terms[0]/2
    for term in terms[1:]:
        new = [term]
        for a in averages:
            new.append((new[-1] + a)/2)
        if abs(new[-1]) <= abs(new[-2]):
            total += new[-1]/2
            averages = new
        else:
            total += new[-1]
            averages = new[:-1]
    return total

adaptive = []
for row in reference:
    run = result[row["model"]]
    at = run["T"].index(float(row["x"]))
    terms = [values[at] for values in run["Cv"]]  # clusters with 1, 2, ..., 8 sites
    S = [sum(terms[:n]) for n in range(9)]        # sums through n sites
    calculated = euler(S[2:] if row["observable"] == "tail6" else S[3:])

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual, status="ungraded")
    if row["tolerance"]:  # only tail6 is graded
        row["status"] = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        other = S[3] + van_wijngaarden(terms[3:])
        adaptive.append(abs(other - float(row["source"])) <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(adaptive), "agree")
print("With van Wijngaarden's form,", sum(adaptive), "would agree")
