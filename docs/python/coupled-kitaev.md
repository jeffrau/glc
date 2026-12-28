# When the upper magnon enters the continuum

[Experimental method](experimental.md) · [Short example](../../examples/python/coupled_kitaev_111.py) · [Reproduce the figures](../../scripts/check_coupled_kitaev.py)

The spin-$1/2$ honeycomb Heisenberg–Kitaev model in a [111] field
has a particularly useful test at the pure ferromagnetic Kitaev point.
The upper magnon loses weight to a continuum as the field decreases.
McClarty et al. compare spin waves, time-dependent DMRG and 24-site
exact diagonalization in [Supplemental Fig. 5](https://jeffrau.ca/assets/papers/top-magnons-2018-sm.pdf#page=9)
of [Phys. Rev. B **98**, 060404(R) (2018)](https://doi.org/10.1103/PhysRevB.98.060404).
The antiferromagnetic counterpart appears in Supplemental Fig. 4.

Here $J=0$, $K=-1$, and the field magnitude is $h$ in

$$
H = 2K\sum_{\langle ij\rangle_\gamma} S_i^\gamma S_j^\gamma
  - \frac{h}{\sqrt 3} \sum_i (S_i^x+S_i^y+S_i^z).
$$

The packaged `kitaev_111` example supplies the unit cell and bond
directions. Each nonzero exchange entry is multiplied by $2K$. The native
basis positions are fractional. Pass `coordinates="fractional"` when
creating the Python cell so the second site stays at $(1/3,1/3)$.
The relative phase between sublattices controls the spin intensity.

![Eighth-order coupled spectra at three fields with the 24-site levels](figures/coupled-kitaev.png)

**Reading the plots.** The intensity is the trace of the Cartesian spin
response per spin, with a common Gaussian standard deviation 0.03 and
logarithmic color scale. The purple line is the estimated bottom of the
two-particle continuum, from the independent propagation of separated
partners on a $32\times32$ momentum mesh. Each momentum has two single
states and 449 pair states for an open relative-coordinate radius $R=7$.
The field $h=1.5$ interpolates between the two published fields.

The red dots are the visible ED marker centers in Fig. 5(c), digitized
using each panel's zero and four energy ticks. They carry no intensity
information. The drawing is clipped at 4 in the paper. In particular, the
bright computed upper feature at $\Gamma'$ near 4.10 at $h=2$ is above
the published window. The embedded PDF contains a clipped ED marker centred at 4.0980.
The visible ED level near 3.67 is a different level. The path has 181 momenta in the
extended zone, with vertices $(1,1)$, $(1/2,1/2)$, $(0,0)$,
$(1/3,-1/3)$ and $(1/2,-1/2)$. Keeping the reciprocal translations
preserves the sublattice interference.

## A field scan at fixed momentum

![Spectrum at (0.75,0.75) showing the loss of concentrated spectral weight and a control without conversion](figures/coupled-field.png)

At $(0.75,0.75)$, halfway from $\Gamma'$ to M, the upper peak approaches
the estimated two-particle edge around $h=1.9$. The line shown in purple
falls past the bright feature between 1.875 and 1.85 on this grid. This is
a momentum-specific estimate. The lower excitation remains isolated.
The plot subtracts $h$ from the energy axis to show the redistribution.

For the bottom panel, remove the lowest pole group. Slide an interval
of full width 0.10 over all the remaining **unbroadened** poles and
report the largest fraction of their total weight in that interval.
The orange control sets just the conversion block and its adjoint to
zero while keeping the diagonal blocks and both probe columns fixed.
It isolates the effect of explicit mixing in the joint Hamiltonian.

| Field | Upper weight in the window | Conversion off |
|---:|---:|---:|
| 3.0 | 94% | 99% |
| 2.0 | 75% | 98% |
| 1.5 | 39% | 97% |
| 1.0 | 20% | 95% |

Download the [81-point field scan](data/coupled-field.csv) and the
[order, reference and cutoff checks](data/coupled-controls.csv).
The controls list the first and second box energies separately from the
brightest level above the lowest group. In the continuum these need
not coincide. The window diagnostic is intended for the selected
midpoint, where the lowest mode is isolated.

## Accuracy and limitations

- At $h=2$ the lower energies at $\Gamma$, M and K are 1.8173, 2.3972
  and 2.6949. The plotted ED points give 1.8172, 2.3973 and 2.6948.
  The upper M and K energies are 3.1231 and 2.7873, compared with
  3.1234 and 2.7879.
- At $h=1.5$ the weight fraction at the selected momentum ranges from
  36% to 39% at radii 6, 7 and 9. At radius 6, varying orders five
  through eight gives 35% to 37%. The spreading survives these checks.
- **At $h=1$ the line shape is sensitive to truncation.** At radius 6,
  the weight fraction changes from 32% at sixth order to 19% at
  eighth order. The eighth-order K energies are 1.435 and 1.514,
  compared with ED levels at 1.517 and 1.575. Changing the reference
  field from $h+1$ to $h+2$ moves them to 1.521 and 1.530. The low-field
  calculation does not establish a quantitative decay rate or K-point gap.
- As an independent sign check, at $K=+1,h=3$ the eighth-order K
  energies are 1.6693 and 1.9152, versus 1.6689 and 1.9155 in
  Supplemental Fig. 4(c). At $h=4$ they are 2.7586 and 2.9338, matching
  the displayed points to four decimals.

## Reference field and reproduction

With the physical field as the reference, the raw series gives negative
energies at $h=1$. In the figures we include the polarized exchange
field in the reference. This contributes one energy unit along [111],
since a spin sees one bond of each type and $-2KS=1$. The perturbation
removes the added field. With $u=1/(h+s)$ and shift $s=1$, the normalized
interpolating field is $1-su$ and the exchange is $2Ku$.
Multiplying the Hamiltonian by $h+s$ restores the desired model exactly.

The short example uses `glc.high_field(..., reference_fields=...)`
directly. The longer script computes one unit-exchange expansion to
eighth order, then uses `glc.Series.compose` to apply the same
change of variable $2Ku/(1-su)$ to each matrix element and each probe
amplitude. Hamiltonian blocks also acquire the energy prefactor $1-su$.
At sixth order all four blocks and all six source tables agree with a
direct shifted-reference calculation to within $2.3\times10^{-16}$.
Both approaches use `glc.experimental.coupled` and its spectrum solver.

After [installing GLC](getting-started.md), run the short example from
the repository root. The second command generates the full field scan and
requires NumPy and Matplotlib.

```sh
python examples/python/coupled_kitaev_111.py
python scripts/check_coupled_kitaev.py build/field-study --threads 16 --checks
```

The direct sixth-order solve took about 19 seconds and the eighth-order
unit-exchange solve about four and a half minutes with 16 workers. The longer
script also evaluates the spectra, saves unbroadened levels and weights,
and produces both figures, `field.csv` and, with `--checks`,
`controls.csv`. These checks include deliberately unstable unshifted
runs. Use `--unit build/field-study/unit.json` to reuse the expansion,
or `--plot-only` for saved spectra.
