import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "reference.csv": "8d5187e9820dac168d9934d2137e7277665fdced4f0501acf3cde4f53ede616f"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Tables I–III.
Check the full alternating-chain tables, including the extra power fixed by the pair amplitudes.
"""
import json
import math
from collections import defaultdict

import glc



def angular_average(values, harmonic):
    # Half-grid points (j+1/2) pi / M avoid the removable singularity at q=0.
    size = len(values)
    weights = [math.cos((j+.5)*math.pi*harmonic/size) for j in range(size)]
    factor = (2 if harmonic else 1) / size
    return [factor * math.fsum(a*b for a,b in zip(weights,row)) for row in zip(*values)]


def ratio(numerator, denominator):
    out = []
    for n,x in enumerate(numerator):
        out.append((x-math.fsum(out[n-i]*denominator[i] for i in range(1,n+1)))/denominator[0])
    return out


def probes(result, n, paired):
    names = {"S":"static_structure", "S1":"one_particle_weight"}
    if paired:
        names["S2"]="two_particle_weight"
    data = {}
    grid = 4*(n+2)
    samples = {}
    for i,(key,field) in enumerate(names.items()):
        # The paper takes the transverse spin sum for a dimer. The calculation
        # supplies a diagonal spin component per physical spin, a factor four.
        points = [[4*x for x in result.series(f"{field}_q{j}_probe0").coefficients]
                  for j in range(grid+2)]
        data[key+"_pi"], data[key+"_2pi"] = points[-2:]
        samples[key] = points[:-2]
        harmonics = [angular_average(samples[key], k) for k in range(2*n+4)]
        for k,row in enumerate(harmonics):
            data[f"{key} harmonic {k}"] = row
            if any(abs(x)>2e-12 for j,x in enumerate(row) if k>2*j+1):
                raise ValueError("unexpected harmonic range")
        data["R"+key[1:]] = [-math.fsum(k*k*x for k,x in enumerate(row))/8
                             for row in zip(*harmonics)]
        data["Phi"+key[1:]]=harmonics[0]
        if i:
            data["W"+key[1:]]=angular_average([ratio(x,y) for x,y in
                zip(samples[key],samples["S"],strict=True)],0)
    return data


def real_space_moments(result, k):
    """The pair center drops out of A†A within each output row.

    For DHF016 the two components lie half a dimer apart. Integrating
    over the zone keeps equal displacements. The second derivative
    multiplies each product by minus the squared distance.
    """
    groups = defaultdict(list)
    channels = result["dynamics"]["probes"][0]["components"]
    terms = result["two_particle"]["probes"][0]["transition_amplitudes"]
    for a in terms:
        center = channels[a["component"]]["position"][0]+a["displacement"][0]
        d = int(round(2*center))
        require(d == 2*center, "expected half-dimer positions")
        c = [complex(*v) for v in a["coefficients"]]
        require(c[0] == 0 and len(c) == k, "unproven pair amplitude order")
        groups[a["row"]].append((d,c))
    pieces, second = [], []
    for group in groups.values():
        for d,c in group:
            for f,b in group:
                # Two transverse components per dimer. The
                # transition amplitudes have no per-site normalization.
                z = 2*math.fsum((c[j].conjugate()*b[k-j]).real for j in range(1,k))
                if d == f:
                    pieces.append(z)
                second.append(-(d-f)**2*z/8)
    return math.fsum(pieces), math.fsum(second)


def additional_weights(result, single):
    n = result["computed_order"]
    k = n + 1
    grid = 4*(n+2)
    momenta = [[(j+.5)/grid] for j in range(grid)] + [[.5],[1.]]
    require(result["input"]["expansion"]["momenta"] == momenta, "wrong momentum grid")
    require(single["input"]["model"] == result["input"]["model"] and
            single["input"]["dynamics"] == result["input"]["dynamics"] and
            single["computed_order"] >= k, "need a matching one-triplet solve through N+1")
    weights = []
    ratios = []
    for j, point in enumerate(result.pair_weight_series(momenta)):
        # Select the single longitudinal probe by its label.
        probe, = point.probes
        total = point.total_weight(probe)
        require(point["amplitude_order"] == n and total.order >= k, "leading power insufficient")
        values = [4*x for x in total.coefficients[:k+1]]
        old = result.series(f"two_particle_weight_q{j}_probe0").coefficients
        require(values[0] == values[1] == 0 and
                all(abs(x-4*y)<2e-13 for x,y in zip(values[:-1],old,strict=True)),
                "inconsistent two-particle weights")
        weights.append(values[k])
        if j < grid:
            # S_2/S has no constant. The product by the missing denominator
            # coefficient at k is exactly zero, so S through k-1 suffices.
            denom = result.series(f"static_structure_q{j}_probe0").coefficients
            quotient = [0.]
            for i in range(1,k+1):
                q = values[i]/4 - math.fsum(quotient[i-l]*denom[l] for l in range(1,i))
                quotient.append(q/denom[0])
            ratios.append(quotient[k])
    points = [[v] for v in weights[:grid]]
    fourier = [angular_average(points,h)[0] for h in range(2*k+2)]
    data = dict(S2_pi=weights[-2], S2_2pi=weights[-1], Phi2=fourier[0],
                R2=-math.fsum(h*h*z for h,z in enumerate(fourier))/8,
                W2=math.fsum(ratios)/grid)
    phi, curvature = real_space_moments(result, k)
    require(abs(phi-data["Phi2"]) < 2e-13 and abs(curvature-data["R2"]) < 2e-12,
            "inconsistent Fourier and real-space pair moments")
    # Direct moments avoid magnifying roundoff in the smallest harmonics.
    data.update(Phi2=phi, R2=curvature)
    return data


def poles(result, data, cutoff):
    for i, parity in enumerate(("odd", "even"), 1):
        point, = result.pair_bound_series(
            [[.5]], cutoff=cutoff, mesh=128, relative_parity=parity, flavor_exchange="antisymmetric")
        require(len(point["shells"]) == 1 and point["splitting_order"] == i, "wrong order of continuum splitting")
        triplet, = point.bound_states
        require(triplet.multiplicity == 3, "missing triplet projector")
        probe, = point.probes
        weight = triplet.weight(probe)
        require(weight.order >= 12+i, "Incomplete pole tensor")
        data[f"T{i}_pi"] = [4*x for x in weight.coefficients]
    # The two parity sectors contribute separate lines at π.
    data["S2pc_pi"] = [x-a-b for x, a, b in zip(data["S2_pi"], data["T1_pi"], data["T2_pi"])]


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

with open("source.json", encoding="utf-8") as stream:
    metadata = json.load(stream)
orders = metadata["orders"]
require(set(data) == set(orders), "Missing or unexpected calculations")
for model, order in orders.items():
    require(data[model]["computed_order"] == order, f"Wrong order for {model}")

references = read_csv("reference.csv")
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
single, pair = glc.Result(data["single"]), glc.Result(data["pair"])
terms = probes(single, single.order, False)
paired = probes(pair, pair.order, True)
tail = additional_weights(pair, single)
for label, x in tail.items():
    paired[label].append(x)
# Odd and even relative parity isolate the two triplets at π.
# At radius 96 the even pole is unresolved at order 12.
poles(pair, paired, cutoff=160)
for key, ref in zip(keys, references, strict=True):
    _, obs, n = key
    if obs == "W2":
        # Test the column-heading hypothesis separately. Grade W2 literally.
        require(abs(terms["W1"][n]-float(ref["source"])) <= float(ref["tolerance"]),
                f"W1 heading check failed at {n}")
    values[key] = (terms if obs in terms else paired)[obs][n]

assert len(values) == len(references)

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
