# Choosing a particle sector

[Python guide](../python-interface.md) · [One-particle spectra](excitations.md) · [Bound states and continua](pairs.md)

An excitation of a spin-one ion can be described as a transition to
another local level or as two spin deviations on the same ion. Both
descriptions can give the same line. They keep different states in
the effective Hamiltonian. This page compares them and then builds
two-particle states out of triplet excitations on dimers.

## Choose the local states

The **vacuum** is the reference product state. A one-particle basis
state replaces the vacuum on one site or block by one retained local
state. Each choice of basis site and retained level is a flavor.
Other local states can still occur virtually.

| Request | Meaning of the default selection |
|---|---|
| `ising` with `add_excitations()` | One spin deviation from the specified axis at each basis site. Level $l$ has projection $S-l$. Diagonal exchange contributes to the energy. |
| `high_field` with `add_excitations()` | Level 1 in increasing local reference energy, with level 0 the unique vacuum. |
| `local_product` with `add_excitations()` | The full lowest excited multiplet on each reference block. |
| Spin reference with `add_two_particle()` | Two sites of grade 1 or, where allowed, one site of grade 2. The associated single-particle sector uses grade 1 on every site. |
| `local_product` with `add_two_particle()` | Two distinct blocks, each in a retained excited level. Different flavors on the same block still exclude one another. |

Use `levels="all"` to keep all excited levels in an ordinary
one-particle calculation. For an explicit selection, give one list
per basis site or block, for example `levels=[[1, 2], [1]]`.
An empty inner list skips a site. Retain at least one flavor overall.
Level zero always belongs to the vacuum. With grouped spins the lists
refer to blocks in the compiled cell. A local-product selection must
keep complete degenerate multiplets. `levels="lowest_multiplet"`
makes the local-product default explicit.

A spin pair calculation has a specific one-deviation sector. Let the
solver select it. A local-product pair calculation accepts `levels`
for the flavors on each block. Direct isolated families require a
spin reference. See excitation spaces for
the basis conventions.

## Two deviations on one spin

Take $S=1$ and choose a high-field expansion of the chain

$$
H(\lambda)=\sum_j[-4S_j^z-(S_j^z)^2]
 +\lambda\sum_j(S_j^xS_{j+1}^x+S_j^yS_{j+1}^y).
$$

In descending order of $m_z$, the reference energies are $-5,0,3$.
The local excitation gaps are 5 and 8. Two separated deviations cost
10 and a double costs 8. The occupation states are normalized, so
$Q=(S^x)^2-(S^y)^2$ has a unit transition matrix element to the double.

```python
import glc

chain = glc.model(field=[0, 0, 4])
s = chain.add_spin(1, onsite=[[-1, 0, 0], [0, 0, 0], [0, 0, -1]])
chain.add_exchange(s, s, [1], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
quad = glc.onsite({s: [[0, 0, 1], [0, 0, 0], [1, 0, 0]]})
calc = glc.high_field(chain, order=4)
calc.add_two_particle()
calc.add_dynamical_structure_factor({"Q": quad})
spin = calc.run(threads=1)
grading, = spin.two_particle.particle_grading
double = (0, 0, (0, 0, 0))
print(grading["source"], grading["gaps"])           # axial, [0, 5, 8]
print(grading["double_interaction"])                # -2
print(spin.two_particle.interaction[double, double, (0, 0, 0)])
```

The pair type `(0, 0, (0, 0, 0))` has both deviations on the same
site. Its interaction at power zero is $8-2(5)=-2$. This state is
absent for spin $1/2$. At zero momentum the local double couples to
an adjacent pair with amplitude $2\lambda$ and denominator $8-10=-2$.
The second-order energy correction is $-2\lambda^2$. The weight on
the double loses $\lambda^2$ to the separated configurations.

```python
spin_point, = spin.pair_bound_series([[0]])
pole, = spin_point["shells"][0]["poles"]
print(pole["energy"])
print([t[0][0][0] for t in pole["tensor"]])

local_levels = glc.high_field(chain, order=4)
local_levels.add_excitations(levels="all")
local_levels.add_dynamical_structure_factor({"Q": quad})
both = local_levels.run(threads=1)
single_branch, double_branch = both.band_branches([[0]])[0]["branches"]
print(double_branch["energy"])
```

The pole energy and the upper local branch both give
$(8,0,-2,0,0)$ through fourth order, up to roundoff. The exclusive
weight coefficients are $(1,0,-1,0,0)$. The local-level calculation
integrates out the separated pair states. The full pair calculation
keeps them and can also resolve their continuum. Counting both
representations of the same pole in a spectral sum would double
its weight. Agreement near zero coupling does not establish that
the line remains isolated all the way to $\lambda=1$.

## How spin grading works

A **grade** counts deviations in the local reference basis. It tells
the solver which states belong to the one- and two-particle sectors.
Interactions can change this number.

- In an Ising calculation the specified axes give the grading.
- For `high_field` the default checks whether the local reference
  Hamiltonian commutes with a spin projection along an axis $\hat n$
  and has a unique fully polarized ground state. The axis points along
  that state. The number operator is $N=S I-\hat n\cdot\mathbf S$.
  This test also works at zero physical field. It uses the full
  onsite term, including the Zeeman coupling if present.
- With [independent reference fields](references.md#physical-and-independent-fields)
  it is the chosen reference Hamiltonian that determines the grading.
  Physical onsite terms can enter the perturbation.
- If automatic grading fails, decide whether a physical assignment is
  available. Energy order alone can give a different particle content.

### An explicit assignment that changes the spectrum by sector

Consider an isolated spin-one ion with reference energies $0,5,3$ in
descending $m_z$. The spin operator $S^x$ connects the vacuum only to
the state at energy 5. Its squared matrix element is $1/2$. Automatic
grading gives that state one deviation even though another excitation
lies lower.

The following example deliberately reverses the two excited grades.
**Expect a `UserWarning`** from the explicit request. Both number
matrices pass the algebraic tests.

```python
ion = glc.model()
u = ion.add_spin(1, onsite=[[0, 0, 0], [0, 5, 0], [0, 0, 3]])

def line_weights(grades=None):
    setup = glc.high_field(ion, order=2)
    setup.add_two_particle(particle_grading=grades)
    setup.add_dynamical_structure_factor({"x": glc.spin([1, 0, 0])})
    return setup.run(threads=1)

natural = line_weights()
number = [[0, 0, 0], [0, 2, 0], [0, 0, 1]]
swapped = line_weights([{"number": number}])
```

```python
def x_weights(result):
    band, = result.spectrum([[0]])
    pairs, = result.pair_weight_series([[0]])
    return (band["probes"][0]["band_weights"][0],
            pairs["total_tensor_series"][0][0][0][0])

for result in (natural, swapped):
    row, = result.two_particle.particle_grading
    print(row["gaps"], x_weights(result))
```

| Assignment | Gaps by grade | Single weight | Pair weight |
|---|---|---:|---:|
| Automatic | 0, 5, 3 | 0.5 | 0 |
| Explicit | 0, 3, 5 | 0 | 0.5 |

The same energy-five line moves into a different sector. There are no
intersite couplings in this example, so every weight is constant.
For a general interacting system the choice also affects which
configurations must be separated from the rest of the spectrum.

For a high-field pair request with explicit grades, give one entry per
basis site. Each entry is `"auto"` or `{"number": N}` in the original
spin basis. The same option is available on `add_isolated_pair` for
a high-field reference. Each matrix must be finite, Hermitian and have
exactly the eigenvalues $0,1,\ldots,2S$. It must diagonalize the local
reference Hamiltonian in its eigenbasis, with grade zero the unique
vacuum. The solver also checks sector separation on finite supports.

Inspect `result.two_particle.grading_warning` and each site's `basis`,
`gaps` and `spin_from_vacuum` before interpreting the full pair result.
Compare matrix elements or follow projectors from a limit with known
particle content. The grading reference
explains the checks and their limitations.

## Two excited dimers

Return to the alternating spin-half chain with strong exchange 1,
weak exchange 0.2 and no field. Each block has a singlet vacuum
and three triplet flavors. Order counts insertions of the weak link.

```python
cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
m = glc.model(cell, spin=0.5)
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], 0.2)
triplets = glc.local_product(m, blocks=[[a, b]], order=4)
triplets.add_two_particle(levels="lowest_multiplet")
triplets.add_dynamical_structure_factor(glc.cartesian_spins())
dimer = triplets.run(threads=1)
print(dimer["excitation_flavors"])
print(dimer.two_particle.flavor_blocks)      # (0, 0, 0)
print(dimer.two_particle.double_occupancy)   # False
```

All three flavors belong to block 0. A pair can place two triplets
in **different cells** on copies of that block. A single dimer cannot
host two triplets. The original spin positions still enter each
transition amplitude. The normalization counts two spins per cell.

### Resolve a symmetry channel

At total momentum $q=1/2$ the parity of the relative cell separation
is conserved for this calculation. The two spin-one triplets can
combine into total spin 0, 1 or 2. The spin-one combination is
antisymmetric under exchange of the two flavor indices. Select it
at odd separations.

```python
channel, = dimer.pair_bound_series(
    [[0.5]], relative_parity="odd", relative_axis=0,
    flavor_exchange="antisymmetric", probes={"z": "Sz"})
triplet, = channel["shells"][0]["poles"]
print(triplet["multiplicity"], triplet["energy"])
print([tensor[0][0][0] for tensor in triplet["tensor"]])
```

The energy starts at $2-0.05\lambda+0.00625\lambda^2$. There are
three degenerate states. The summed $S^{zz}$ pole weight per physical
spin starts at $0.00125\lambda^2$.

| Option of `pair_bound_series` | Selection |
|---|---|
| `relative_parity="odd"` or `"even"` | Odd or even integer separation along the chosen cell axis. |
| `relative_axis=0` | First primitive translation. An alternative axis is a zero-based translation index. |
| `flavor_exchange="antisymmetric"` or `"symmetric"` | Exchange the two flavor labels at fixed relative separation. |
| `None` for the two selections | Keep the unrestricted channel. |

These projections require a single bare pair shell and an invariant
subspace. GLC checks the hopping, interaction and coupling to the exterior
through the requested order. For example, at $q=0.2$ the relative
parity selection above fails. Drop the invalid selection and inspect
the unrestricted result. A level outside its channel's continuum can
overlap a continuum in another channel.

### Three different known orders

```python
print(triplet["vector_order"], triplet["amplitude_order"], triplet["tensor_order"])
# 3 4 5
```

The splitting starts at first order, leaving three orders of the pole
eigenvector. A spin on one singlet cannot create two bare triplets.
The pair source begins at first order, so the amplitude is known
through fourth order. Its squared magnitude is known through fifth
order. See order bookkeeping
for the general rule.

### Resolved neutron intensity

Use the complete Cartesian basis for unpolarized neutron scattering.
The next call includes all pair channels at a specified coupling,
so its result includes more than the odd-separation pole above.

```python
magnetic, = dimer.neutron_spectrum([[0.5]], sector="two", at=1, cutoff=12,
                                    mesh=32, frequencies=[1.9, 2, 2.1], eta=0.02)
exclusive = dimer.neutron_intensity([0.5], sector="two")
print(magnetic["integrated_intensity"])
print(magnetic["intensity"])
print(exclusive.order, exclusive.coefficients, exclusive(1))
```

At $q=1/2$ the integrated intensity from evaluated amplitudes is
approximately 0.00276605 per spin. The fifth-order integrated series
evaluated at 1 gives 0.00276543. Squaring the evaluated amplitudes
includes some terms above fifth order. A difference here is expected.
The frequency grid only samples the spectrum at three energies.
`integrated_intensity` sums the unbroadened groups. Use the
[resolution checks](pairs.md#check-the-resolution) before interpreting
a continuum line shape.

## When a symmetry protects a pair

A two-particle state can have exactly the same reference energy as a
different excitation. The calculation can still work if a conserved
quantity distinguishes them. GLC checks the **reference and perturbation
separately**, including every interaction between blocks.

Consider a tube made of four-spin rings. The perimeter exchange is 1.
Between neighboring rings each spin couples to its counterpart with
strength 1 and to the next spin around the ring with strength 0.25.

```python
tube_cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1], dimension=1)
ring = [tube_cell.add_site([0, y, z])
        for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
tube_model = glc.model(tube_cell, spin=0.5)
for i, site in enumerate(ring):
    neighbor = ring[(i + 1) % 4]
    tube_model.add_exchange(site, neighbor, [0], 1)
    tube_model.add_exchange(site, site, [1], 1)
    tube_model.add_exchange(site, neighbor, [1], 0.25)

tube_calc = glc.local_product(tube_model, blocks=[ring], order=4)
tube_calc.add_two_particle()
actions = glc.symmetry(tube_calc.request(), internal=True)
print([(g["name"], g["modulus"]) for g in actions["generators"]])
tube_result = tube_calc.run(threads=1)
print(tube_result["internal_symmetry"]["charge_certificates"])  # 4
print(tube_result.series("energy_per_site").coefficients)
```

A simultaneous one-step rotation of every ring gives the vacuum phase
$+1$ and the lowest triplet phase $-1$. A pair of triplets has energy 2
above the vacuum and phase $+1$. The single-ring states at energy 2
have phases $-1$ or $\pm i$. A symmetry-preserving Hamiltonian cannot
connect those two spaces. Rotating only one ring would change the
inter-ring links.

To ask for this rotation explicitly, supply a map from each constituent
index to its image in the order used in `blocks`. A failed explicit check
raises an error identifying the support.

```python
cycle = dict(name="cycle", local=[dict(constituent_map=[1, 2, 3, 0])])
manual = glc.local_product(
    tube_model, blocks=[ring], order=2,
    internal_symmetry=dict(generators=[cycle]),
)
manual.add_two_particle()
charges = manual.run(threads=1)["local_frames"][0]["internal_charges"]
print(charges["cycle"][:4])  # [0, 2, 2, 2] modulo four
```

Use `internal_symmetry="off"` for the earlier full-space control.
The unadapted tube then stops at the resonance check. A physical
change to just one straight exchange also breaks the protection.
When a conserved label is shared, the solver checks connectivity on
the full product. A reachable degeneracy still stops the calculation.

The internal symmetry reference covers
matrix sites, charge conventions, diagnostics and limits of discovery.

## Distinguishing two singlets from a triplet

Each block below consists of two spin-half dimers with exchange 1.
Every spin of one dimer couples to both spins of the other with
exchange 0.75. The first excited singlet costs 0.5. Two excited
singlets on different blocks therefore cost exactly as much as one
triplet, whose gap is 1. Both sectors contain $M=0$, so conserving
$S^z$ alone cannot settle this example. The two singlets have total
spin zero, while the triplet has total spin one.

```python
import glc

plaquettes = glc.model()
p0, p1, p2, p3 = block = [plaquettes.add_spin(.5, [i / 4]) for i in range(4)]
plaquettes.add_exchange(p0, p1, [0], 1)
plaquettes.add_exchange(p2, p3, [0], 1)
for left in (p0, p1):
    for right in (p2, p3):
        plaquettes.add_exchange(left, right, [0], .75)
plaquettes.add_exchange(p3, p0, [1], .5)

singlets = glc.local_product(plaquettes, blocks=[block], order=3)
singlets.add_two_particle()
spin_result = singlets.run(threads=1)
spin_report = spin_result["internal_symmetry"]
print(spin_report["mode"])  # auto
print(spin_report["su2_certificates"])  # 3
print(spin_report["packet_twice_spin"][0])  # [0, 0, 2, 2, 2, 4]
print(spin_result["largest_cluster_states"])  # 686
```

The interblock exchange enters the perturbation and preserves total
spin. Here the default calculation uses total spin for three finite
solves. Setting `internal_symmetry="su2"` explicitly gives the same
coefficients. Setting `internal_symmetry="off"` leaves the collision
unresolved and the solver stops. For an independent full-space control
use `limits=dict(compact_states=False)` with total spin enabled.

On the four-spin tube above, the cyclic charge already protects the
triplet pair. Total spin by itself would leave a shared singlet channel.
The default checks the cyclic charge first.

Continue to [accuracy and computational cost](accuracy.md) or return
to the [Python guide](../python-interface.md).
