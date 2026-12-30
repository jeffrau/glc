# 2. Building Hamiltonians

[Python guide](../python-interface.md) · [First calculations](getting-started.md) · [Choosing a reference](references.md)

Start with a chain of alternating spins $1/2$ and 1. We will give its two
links different exchange tensors and its sites different magnetic moments.
The same construction also works for layers and three-dimensional lattices.
The [second example](#finite-matrix-spaces) uses a two-level system with
complex hopping and no spin interpretation.

Run the Python blocks in order, starting here with a fresh session.

## The cell fixes the translation convention

The chain has repeat distance 2. Put $A$ at 0 and $B$ at 1. The additional
vectors specify an embedding in three dimensions. Only the first vector
generates translations.

```python
from fractions import Fraction
import glc

cell = glc.unit_cell([2, 0, 0], [0, 3, 0], [0, 0, 4], dimension=1)
a = cell.add_site([0], label="A")
b = cell.add_site([1], label="B")
print(b.index, b.position)                  # 1 (0.5, 0.0, 0.0)
print(cell.reciprocal_vector([0.5]))       # (pi/2, 0, 0), numerically
```

`glc.unit_cell(*vectors, dimension=None, coordinates="cartesian")` takes
one to three independent primitive vectors as rows. By default their count
is the periodic dimension. For a layer with a specified out-of-plane scale,
pass three vectors and `dimension=2`. Fill the cell before constructing
a model from it.

| Input or result | Convention |
|---|---|
| `cell.add_site(position, label=None)` | Cartesian by default. Set `coordinates="fractional"` on the cell to give coefficients of the primitive vectors instead. |
| `cell.sites`, `a.index`, `a.position` | Sites in insertion order, zero-based index and fractional position. GLC keeps the supplied image, even outside the first cell. |
| `cell.fractional(position)` | Converts the cell's chosen input coordinates to fractional coordinates. |
| `cell.cartesian(b.position)` | Converts fractional coordinates to a Cartesian vector. |
| `cell.reciprocal_vector(q)` | Converts reciprocal lattice units to a Cartesian wavevector, including $2\pi$. |
| `b.at([1])` | An image of $B$ in the next translation cell, useful for [grouping spins](references.md#dimers-across-a-cell-boundary). |

Keep the handles returned by `add_site`. A site belongs to one cell.
The optional hashable `label` distinguishes species during geometric
symmetry discovery. It does not assign a spin, a coupling or a field.

### Choose bonds by displacement or distance

A bond from $a$ to $b$ with integer shift $d$ has displacement
$\mathbf r_b-\mathbf r_a+\sum_i d_i\mathbf a_i$. A zero shift joins
different sites inside the same cell. A nonzero shift can connect a
site to its own translated image.

```python
inside = cell.bond(a, b, [0])
outside = cell.bond(b, a, [1])
links = cell.neighbours()
for link in links:
    print(link.a.index, link.b.index, link.shift, link.vector, link.length)

if glc.has_spglib:
    classes = glc.neighbour_classes(cell)
    print([len(group.members) for group in classes])  # [2]
```

Both links are of length 1. The shell contains `inside` and the reverse
of `outside`. Their Cartesian vectors along the chain are $+1$ and $-1$
when both start at $A$. A bond and `bond.reversed()` have the same `key`.
Reversal swaps the endpoints and negates the shift.

- `cell.neighbours(shell=1, tolerance=1e-8)` and the equivalent
  `glc.neighbours(cell, shell=1, tolerance=1e-8)` return a tuple with
  one orientation of every link per cell at the requested nonzero distance.
  Shells are numbered from 1. The tolerance is an absolute distance in
  the units of the lattice vectors. Crystal Geometry searches the periodic
  directions, counting height differences in every distance. It skips links
  no longer than the tolerance and groups distances within that tolerance
  of the shortest member of each shell.
- `glc.neighbour_classes(cell, shell=1, tolerance=1e-8, symmetry_tolerance=1e-6)`
  uses spglib to split that shell into spatial orbits. Each orbit has a
  `representative` bond, a `length` and a tuple of `members`. A spatial
  operation can relate two links even if their exchange tensors, applied
  fields or chosen reference break it. GLC checks the actual calculation
  separately when [reducing clusters by symmetry](performance.md#check-the-symmetry-action).

A near neighbour can have a large integer shift. For example, $-a_1+7a_2$
is a unit step to the left on this square lattice.

```python
square = glc.unit_cell([1, 7], [0, 1])
origin = square.add_site([0, 0])
print([link.shift for link in square.neighbours()])  # [(-1, 7, 0), (0, -1, 0)]
```

## Spins, fields and anisotropy

For ordinary spins the physical Hamiltonian has the form

$$
H=\sum_{R,(a,b,d)}\mathbf S_{Ra}^{\mathsf T}J_{ab}(d)\mathbf S_{R+d,b}
+\sum_{R,a}\left[U_a-\mu_B\mathbf B_a^{\mathsf T}g_a\mathbf S_{Ra}\right].
$$

Each exchange occurs once in the link sum. $U_a$ is an onsite operator.
Use a consistent energy unit for exchange, $U_a$ and $\mu_B B$. If the
field is in tesla, set `mu_b` in the chosen energy unit per tesla.

```python
m = glc.model(cell, spin={a: Fraction(1, 2), b: 1},
              field=[0, 0, 2], mu_b=0.5)
m.set_g(a, 2)
m.set_g(b, [[2, 0, 0.4], [0, 2, 0], [0, 0, 3]])
m.set_field(b, [0, 0, 1])
m.set_onsite(b, [[-0.25, 0, 0], [0, 0, 0], [0, 0, -0.25]])
```

`glc.model(cell, spin=..., field=None, mu_b=1, name="model")` accepts a
common spin or a mapping covering every site. Use positive integers,
half-integers such as `0.5` and `1.5`, or `Fraction(3, 2)`. GLC checks the
value exactly. A value close to a half-integer is invalid. This choice
specifies the representation of the spin. [Rational calculations](accuracy.md#when-to-request-rational-arithmetic)
have additional restrictions on couplings and spin size.

Each setter replaces the corresponding property on the model.

- `m.set_g(a, g)` accepts a scalar times the identity or a real $3\times3$
  matrix. The default is the identity.
- `m.set_field(b, field)` overrides the uniform field at $b$. Here the
  local field is 1 along $z$. It is not added to the uniform 2.
  The vector multiplying $-\mathbf S$ is $\mu_B g^{\mathsf T}\mathbf B$.
  The entry $g_{xz}=0.4$ therefore has no effect for this field direction.
- `m.set_onsite(b, h)` takes a [spin polynomial](#build-onsite-spin-polynomials)
  or a Hermitian matrix of size $2S_b+1$ in descending $m_z$ order.
  The example gives $U_b=-0.25(S_b^z)^2$.
  The Zeeman term is included separately.

### Assign the exchanges

For a diagonal exchange, NumPy users can pass `np.diag([Jx, Jy, Jz])`
directly to `add_exchange`. The entries follow the model's $x,y,z$ axes.
NumPy promotes a mixture of integers and floats to floats. To preserve
the original scalar types and integer zeros in a saved request, use
`np.diag(np.array([Jx, Jy, Jz], dtype=object))`. A scalar still gives
isotropic exchange. The following tensor includes off-diagonal terms.

```python
j = [[0.2, 0.05, 0], [-0.05, 0.2, 0], [0, 0, 0.3]]
first = m.add_exchange(inside, j)
second = m.add_exchange(b, a, [1], 0.1)
print(first.bond.vector, second.bond.vector)
```

The antisymmetric entries contribute
$0.05(S_a^x S_b^y-S_a^y S_b^x)$ on the first link. Writing the same
interaction in the opposite orientation requires $J^{\mathsf T}$.
Reversing a geometry handle alone does not transpose a tensor you supply.
A repeated physical exchange, even in the reverse orientation, raises
an error. Sum contributions on a link before adding it.

| Call | What it adds | Return value |
|---|---|---|
| `m.add_exchange(a, b, shift, j)` | One oriented exchange, including between placed block constituents | One exchange handle |
| `m.add_exchange(bond, j)` | One oriented exchange between physical spin sites | One exchange handle |
| `m.add_exchange(bonds, j)` | The same tensor on an iterable of bonds | A tuple of handles, even for a one-element iterable |

In each form, `j` may be positional or passed as `j=`. A scalar means
$j I_3$. For XYZ exchange use a diagonal matrix. A three-vector is not
an exchange tensor. For different tensors within a shell, loop over
the bonds and choose the tensor using the endpoints, shift or vector.
`glc.bond_energy(first)` includes the assigned coupling.
[Bond operators](../python-interface.md#bond-observables) let you measure
a different tensor on an existing exchange.

### Check the field convention before a longer run

Choose the onsite terms as $H_0$ and the exchanges as $V$. A calculation
takes a snapshot of the model when you construct it. Changing the field
later affects only new calculations.

```python
original = glc.high_field(m, order=2)
m.set_field(b, [0, 0, 2])
changed = glc.high_field(m, order=2)

before = original.run(threads=1)
after = changed.run(threads=1)
print(before.energy_per_cell.coefficients)  # (-2.75, 0.2, 0.0)
print(after.energy_per_cell.coefficients)   # (-4.25, 0.2, 0.0)
```

Originally $A$ contributes $-2(1/2)=-1$ and $B$ contributes
$-1.5(1)-0.25=-1.75$ per cell. Doubling the field at $B$ lowers the
constant term by 1.5. Both spins point along $+z$, so the first-order
exchange energy is $(0.3+0.1)(1/2)(1)=0.2$. The transverse exchanges
annihilate the fully polarized state. This explains the vanishing second
order for these parameters.

### Build onsite spin polynomials

Use `glc.spin_components()` to write a single-ion Hamiltonian once and
apply it to sites of different spin. Here the last term is sixth order.

```python
sx, sy, sz = glc.spin_components()
D, E, K = -0.25, 0.04, 0.01
anisotropy = D*sz**2 + E*(sx**2 - sy**2) + K*sx**2*sy**2*sz**2

ions = glc.model()
ion = ions.add_spin(1.5, onsite=anisotropy)
other = ions.add_spin(1, position=[0.5])
ions.set_onsite(other, anisotropy)
assert ions.get_onsite(ion) == anisotropy
h32 = anisotropy.matrix(spin=1.5)
assert len(h32) == 4
```

The components are commuting variables for **one spin**. Use real
coefficients, `+`, `-`, `*`, division by a nonzero scalar and nonnegative
integer powers. The constant term multiplies the identity. The polynomial
retains the original coefficients, even when two expressions give the
same quantum matrix. For example, `sx**2` and `sz**2` both give $I/4$ at
spin $1/2$, but distinguish the $x$ and $z$ axes.

For a quantum calculation GLC averages **all distinct orderings of each
complete monomial**. For example, `sx**2 * sy` gives

$$
\frac{S_x^2 S_y + S_x S_y S_x + S_y S_x^2}{3}.
$$

At spin $1/2$ this gives $S_y/12$. Grouping the factors differently in
Python leaves the result unchanged. Real coefficients give a Hermitian
matrix in descending $m_z$ order. If the order of the factors matters,
supply the desired Hermitian matrix directly. The existing dense onsite
limit is $S\le 50$. For [rational calculations](accuracy.md#when-to-request-rational-arithmetic),
use integer, `Fraction` or `Decimal` coefficients. The existing spin and
matrix restrictions still apply. With exact coefficients, real matrix entries
that are exactly integral are written as integers in the request. Floating
coefficients keep floating-point values, even when they round to integers.

Use linear combinations for local axes. The following expression describes
an easy axis along $(3,4,0)/5$. Evaluating it on a vector uses its actual
components, with no normalization or spin-length factor.

```python
u = (3*sx + 4*sy)/5
easy_axis = -u**2
assert easy_axis([3, 4, 0]) == -25
assert easy_axis.evaluate([-4, 3, 0]) == 0
assert 25 * easy_axis.terms[(1, 1, 0)] == -24

px, py = glc.spin_components(2)
planar = px**4 + py**4
assert planar([1, 2]) == 17
```

`glc.spin_components(n)` supports any positive number of real components
for polynomial arithmetic and evaluation. Only three components $(x,y,z)$
can be converted to a quantum matrix. `p.dimension` gives the number of
components and `p.terms` returns a dictionary from exponent tuples to
coefficients. Use the same polynomials in a [classical thermal expansion](classical.md).

`m.get_onsite(a)` returns the original polynomial, a copy of a supplied
matrix or `None`. It excludes the Zeeman term. This also works for a
constituent of a placed block. A quantum calculation request and its JSON
contain the resolved matrices. Classical requests retain the polynomial terms. Keep the model if you need to recover
the polynomial. A matrix by itself has no unique classical interpretation.

### Construct higher-rank onsite operators

`glc.spin_tensor(spin=S, rank=k, q=q)` returns a matrix $T_{kq}$ for
$0\le k\le 2S$ and $-k\le q\le k$. Its squared Hilbert–Schmidt norm
$\mathrm{Tr}(T_{kq}^\dagger T_{kq})$ is one. Use
`glc.spin_multipoles(h)` for the inverse decomposition. Entry
`[k][k+q]` is $\mathrm{Tr}(T_{kq}^\dagger h)$.

```python
quadrupole = glc.spin_tensor(spin=1, rank=2, q=0)
components = glc.spin_multipoles(quadrupole)
print(components[2][2])                    # 1, within rounding
```

A single component with $q\ne0$ need not be Hermitian. Combine components
into a Hermitian onsite operator before passing it to `set_onsite`.

## Exchange models with Swim

For bilinear exchange with one spin length, build the Hamiltonian in
either package. This spin-$3/2$ chain has one ferromagnetic bond per
cell. The field energy is $\mu_B B=0.25$ and $g=2$, so the coefficient
of $-S^z$ is $0.5$.

```python
magnet = glc.model(glc.unit_cell([1]), field=[0, 0, 1], mu_b=0.25)
atom = magnet.add_spin(1.5, g=2)
magnet.add_exchange(atom, atom, [1], -1)
```

With Swim installed, copy the chain and give it a polarized spin
configuration. The energy per cell is $-S^2-0.5S=-3$.

```pycon
>>> import swim as sw
>>> chain = sw.spin_model.from_glc(magnet, order=[[0, 0, 1]])
>>> chain.spin, chain.energy()
(1.5, -3.0)
>>> restored = glc.model.from_swim(chain, spin=chain.spin)
```

Swim takes the imported spin as its default. In the other direction,
supply physical `spin` explicitly because a Swim calculation can change
the spin length. The frame becomes `g`. GLC exports each laboratory
field multiplied by `mu_b` once and imports it as a site override with
`mu_b=1`. To sweep the field after importing, change the site fields.
A uniform field alone has no effect on sites with overrides.

### Check the direction of an exchange

A bond can point in opposite directions in the two packages. For this
Dzyaloshinskii–Moriya interaction, the sign of the antisymmetric part
determines which momentum has the higher energy.

```python
dm = glc.model(field=[0, 0, 2])
spin = dm.add_spin(0.5)
dm.add_exchange(spin, spin, [1], [[-1, 0.25, 0], [-0.25, -1, 0], [0, 0, -1]])
calc = glc.high_field(dm, order=3)
calc.add_excitations()
dm_result = calc.run(threads=1)
for k in (0.25, -0.25):
    print(k, dm_result.band_series([k]).evaluate(1))  # 3.25, then 2.75
```

Reversal negates the shift and transposes the matrix. The converters
copy the supplied links directly, even if the shell tolerances differ.
Swim stores both directions. GLC sums contributions to each direction,
checks the transposed reverse at the opposite shift to relative tolerance
$10^{-11}$ in Frobenius norm, and takes the half-sum in one orientation.
A missing or inconsistent reverse raises an error.

### Inspect the model data

Use `magnet.spin_model_data()` to inspect the copy without installing
Swim. It returns a dictionary with Cartesian `vectors` and `sites`,
moment `frames`, laboratory `fields` in energy units, physical `spin`
and `exchanges`. Each exchange is `(i, j, shift, J)`, with zero-based
indices and one entry per physical bond. Values use binary64, so exact
coefficients can round. A nonfinite coefficient or a nonzero value that
rounds to zero raises an error.

Choose the order or expansion reference separately. Species labels,
scattering coordinates and length metadata do not transfer. Swim requires
the periodic vectors along $x$ in 1D and in the $xy$ plane in 2D.
Sites can still have heights. Mixed spins, classical sites, blocks,
matrix spaces, operator products and single-ion terms are outside the
conversion. An exchange with a translated image of the same site is valid.

## Finite matrix spaces

A model can also grow one site at a time. Start with `glc.model(cell)`
on an empty cell, or `glc.model()` for a chain of period one. Place sites
through the model in this form. A model built from a populated cell has
a fixed site list.

Use a two-level basis $(|0\rangle,|1\rangle)$ with energies 0 and 2.
The only coupling is directed hopping
$i\,0.25\,c_R^\dagger c_{R+1}$ plus its Hermitian conjugate. These
operators act on local tensor factors and commute on different sites.

```python
matrix = glc.model()
u = matrix.add_local([[0, 0], [0, 2]], {
    "create": [[0, 0], [1, 0]],
    "destroy": [[0, 1], [0, 0]],
})
hop = matrix.cell.bond(u, u, [1])
matrix.add_product(hop, "create", "destroy", 0.25j)
matrix.add_product(u, "destroy", u, "create", [1], -0.25j)

local = glc.local_product(matrix, order=3)
local.add_excitations()
bands = local.run(threads=1)
right = bands.band_series([0.25])
left = bands.band_series([-0.25])
print(right.coefficients)                  # (2.0, -0.5, 0.0, 0.0)
print(left.coefficients)                   # (2.0,  0.5, 0.0, 0.0)
```

Here $H_0$ is the diagonal onsite matrix on every site and $V$ contains
both hopping terms. In the one-excitation sector the two orientations
give $\Delta(q)=2-0.5\lambda\sin(2\pi q)$. The opposite signs at the two
momenta check the orientation and the complex conjugation.

| Call | Meaning |
|---|---|
| `m.add_spin(spin, position=(0,), g=..., field=..., onsite=...)` | Place a physical spin and return its site handle. The three optional onsite keywords default to `None`. |
| `m.add_local(h0, operators, position=(0,), v=None, offsets=None, physical_spins=None)` | Place a finite matrix space and return its site handle. |
| `m.add_product(bond, left, right, coefficient=1)` | Add the product of the two named operators on one link. An iterable applies the product on every selected link. |
| `m.add_product(a, left, b, right, shift, coefficient=1)` | Add a product with explicit endpoints and a shift of the second endpoint. |

`add_product` appends terms and returns `None`. It accepts a real or
complex coefficient as the last argument or by keyword. Supply **both**
terms of a conjugate pair. Operator names refer to the endpoint where
they act. Physical spins provide `"sx"`, `"sy"` and `"sz"`.

Supply square matrices of a common dimension $d\ge2$ at each matrix
site. The local Hamiltonian is `h0` plus $\lambda$ times the optional
weak onsite matrix `v`. Both must be Hermitian. The dictionary of named
operators can include non-Hermitian matrices. Use `offsets` to specify
operator positions relative to the site in the cell's input convention.
Set `physical_spins` only when the number of represented spins is known.
Without a complete physical count, use `bands.energy_per_cell` and
`per="cell"` for thermal quantities.

## Mix a spin with a three-level site

On a populated cell, replace `spin=` by `sites=` and supply one
specification per site. `glc.spin_site` accepts the same spin and onsite
keywords as `add_spin`. `glc.local_space` accepts the matrix arguments
of `add_local`. Positions already belong to the cell.

```python
mixed_cell = glc.unit_cell([1])
s = mixed_cell.add_site([0])
t = mixed_cell.add_site([0.5])
h0 = [[0, 0, 0], [0, 3, 0], [0, 0, 7]]
x = [[0, 1, 0], [1, 0, 2], [0, 2, 0]]
mixed = glc.model(mixed_cell, sites={
    s: glc.spin_site(0.5, field=[0, 0, 1]),
    t: glc.local_space(h0, {"x": x}),
})
mixed.add_product(s, "sz", t, "x", [0], 0.1)
gs = glc.local_product(mixed, order=2).run(threads=1)
print(gs.energy_per_cell.coefficients)
```

At $\lambda=0$ the spin is up and the other site is in level zero.
$V=0.1 S^z X$ connects that state to level one with matrix element 0.05.
The first-order correction vanishes and the second-order energy per
cell is $-(0.05)^2/3=-1/1200$. This check uses no assumption about a
spin assigned to the three levels.

Continue with [choosing a reference](references.md) to group physical
spins into dimers, switch the expansion or select an independent field.

## Infinite cylinders

Build the interactions on the original layer first. `glc.cylinder` identifies
sites related by the wrap vector $C$ and keeps the axis $T$ infinite.
The result is a one-dimensional translation model with the original
physical embedding. Choose the expansion on `tube.model`. In particular,
a linked cluster can wind around this cylinder.

```python
plane = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 8])
site = plane.add_spin(0.5)
plane.add_exchange(glc.neighbours(plane.cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
tube = glc.cylinder(plane, axis=[1, 0], wrap=[0, 4])

q = tube.momentum([1/8, 1/2])       # [0.125, 2]
calc_tube = glc.high_field(tube.model, order=2)
calc_tube.add_excitations(momenta=[])
calc_tube.add_dynamical_structure_factor({"x": glc.spin("x")})
point, = calc_tube.run().spectrum([q], order=1)
bright = [level.energy for level in point.levels if level.weight("x") > 1e-10]
print(bright)                        # [8.5857864376...] = 10 - sqrt(2)
```

The four sites in the axial cell give four folded bands. The transverse
phase selects the band at the requested physical momentum. At first order
its energy is $8-2[\cos(2\pi q_x)+\cos(2\pi q_y)]$.
Pass momenta in **original reciprocal units** to `tube.momentum`.
It returns $[q\cdot T,q\cdot C]$, with an optional third embedding
coordinate carried through. The second entry must be integral within
`tol`. Keep that integer and the full axial coordinate. Reducing either
modulo one can change the measured intensity. Raw spectral calls on the
one-dimensional model cannot check which original momentum you intended.

Both integer rows can be tilted, negative or nonprimitive. For instance
`axis=[1, 0], wrap=[1, 4]` requires $q_x+4q_y$ integral. To keep a
reference pattern periodic, put its full period in the original cell
and give both rows in those units.

| Object | Meaning |
|---|---|
| `tube.axis`, `tube.wrap`, `tube.cells` | Integer rows and a sorted tuple of original cell translations, one per copy. There are $\lvert\det(T,C)\rvert$ copies. |
| `tube.labels` | One pair of original translation and original basis index per new site, in insertion order. Each site also keeps its species label. |
| `tube.locate(site, shift)` | Return the wrapped handle and the axial image index $n$ of an original site translated by `shift`. |
| `tube.repeat(per_site)` | Tile a sequence in original basis order or a mapping keyed by original sites. Use this for axes, fields and probe weights. |
| `tube.exchanges` | Exchange handles of the wrapped model, after merging coincident interactions. Use these with `bond_energy` or `strong`. |

```python
seam, n = tube.locate(site, [2, -1])
assert (seam.index, n) == (3, 2)
axes = tube.repeat({site: [0, 0, 1]})
ising_tube = glc.ising(tube.model, axes=axes, algorithm="sites", order=3)
```

For a directed link starting in copy $r$ with shift $d$, GLC writes
$r+d=r'+nT+wC$. Only $w$ drops out. A width-two ring can place two
interactions on one bond. GLC transposes reversed exchange tensors and
adds both contributions. It preserves individual named operator products.
A link that closes onto a single site is rejected. Increase the
circumference or specify its onsite physics separately.

This construction also applies to matrix sites and placed blocks.
Constituent positions and operator offsets transform with the cell.
For a new grouping, wrap the physical spins first and use the resulting
site handles. Each solver keeps its usual restrictions on local spaces,
observables and arithmetic. Boundary twists and open ends are outside
this construction. A geometric search with `neighbours(tube.model.cell)`
sees only axial translations and cannot reconstruct the seam.

For [two-particle spectra](pairs.md) the relative cutoff $R$ counts **axial
translations only**. With $b$ spin-half sites, the complete hard-core
pair basis has $b(b-1)/2+b^2R$ states before any further projection.
All separations around the wrap are present at each retained axial separation.
Convergence in $R$ and dependence on circumference are different checks.

## Constructor signatures

The star separates positional arguments from keyword-only options.
`*vectors` accepts one to three positional vectors.

```text
glc.unit_cell(*vectors, dimension=None, coordinates='cartesian')
glc.neighbours(cell, shell=1, *, tolerance=1e-08)
glc.neighbour_classes(cell, shell=1, *, tolerance=1e-08, symmetry_tolerance=1e-06)
glc.supercell(m, repeats)
glc.cylinder(m, *, axis, wrap)
tube.locate(site, shift)
tube.repeat(per_site)
tube.momentum(q, *, tol=1e-10)
glc.model(cell=None, *, spin=None, sites=None, field=None, mu_b=1, name='model')
glc.spin_site(spin, *, g=None, onsite=None, field=None)
glc.local_space(h0, operators, *, v=None, offsets=None, physical_spins=None)
glc.block()
```
