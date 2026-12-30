# Python examples

[Python guide](../../docs/python-interface.md) · [API index](../../docs/python/api.md) · [Native input](../../docs/python/migration.md)

Start with the [square magnet](heisenberg_square.py) for a neighbor
shell, the [Néel reference](neel_square_sites.py) for an excitation
spectrum or the [mixed-spin cell](custom_unit_cell.py) for exchange
tensors and local fields. The [ladder](local_ladder.py) and
[alternating chain](alternating_triplets.py) group physical spins
at expansion time. The [matrix example](local_matrices.py) uses
complex hopping without specifying a spin.

The [pair examples](../../docs/python/pairs.md) use `glc.pairs` to read
bound-state energies and select weights by probe name.

After [installing GLC](../../docs/python/getting-started.md#install-and-check-the-package),
run a downloaded script with `python heisenberg_square.py` in the
directory where you saved it. Each script has fixed inputs. To change
the order, fields or other parameters, edit the script.

From the repository root you can run the same example and try saving
and reloading a spectrum.

```sh
python examples/python/heisenberg_square.py
python examples/python/tfim_chain_dynamics.py
python examples/python/saved_spectrum.py
```

The second command writes `dynamics.json` in the working directory.
The third reads it and evaluates a new momentum path.
For a different input, keep the [site map](../../docs/python/results.md#save-the-physical-site-map)
with a grouped result.

Most scripts build a Hamiltonian directly. Others use `glc.load_example` to read an
editable request from the installed package. The [input guide](../../docs/python/migration.md#edit-and-export-an-input)
shows how to modify that request and export it for the CLI.

The [coupled example](coupled.py) uses
[`glc.experimental.coupled`](../../docs/python/experimental.md) to evaluate
a joint one- and two-particle Hamiltonian through order eight.
The [Kitaev field scan](coupled_kitaev_111.py) uses the same experimental
solver for the [honeycomb comparison](../../docs/python/coupled-kitaev.md).

## Choosing a calculation

For the same spin-half square antiferromagnet, compare
[heisenberg_square.py](heisenberg_square.py) with [nlce.py](nlce.py).
The first prints coefficients of powers of $\beta$. The second prints
partial sums at $T/J=1,2,4$ as the largest cluster grows from one to
four sites. Read `result.susceptibility("mz").coefficients` in the first
and `chi.at_order(4)` in the second. See the [NLCE guide](../../docs/python/nlce.md)
for other cluster families, planning and ground states.

| Question | Script |
|---|---|
| How do I compare Ising, planar and Heisenberg unit spins? | [Classical square lattice](classical_square.py) with `components = 1`, `2` or `3` |
| How do I mix uniform moments, a staggered spin and bond order? | [Thermal response matrix](thermal_response.py) |
| Is the static susceptibility the equal-time variance? | [Ordered covariances through fourth order](thermal_covariance.py) |
| How do I get real-space correlations, a second-moment length or magnetic scattering? | [Reuse Cartesian channels](measurement_analysis.py) |
| How do I measure longitudinal and transverse correlations separately? | [XXZ equal-time pairs](equal_time.py) |
| How do I select only one family of bound states? | [Isolated Néel pairs](isolated_neel.py) |
| How do I assign one or two deviations on a higher spin? | [Automatic and explicit grading](particle_grading.py) |
| How do I keep fractions through a calculation? | [Néel series through order six and XX heat capacity through order 32](exact_series.py), requires GMP. The order-32 trace is a larger calculation. |

## Model scripts

The table gives the default requested order. Individual observables
can have different [known orders](../../docs/python/observables.md#normalization-and-known-order).
To save a calculation, add `result.save("result.json")` after the call
that produces `result`. The last column flags spatial discovery
enabled by the script or its input. A dash means the example runs
without spglib. For input parameters see the script or the corresponding
[packaged model](../native/).

| Script | Calculation | Order | Requires spglib |
|---|---|---:|---|
| [thermal_response.py](thermal_response.py) | high_temperature, full magnetic tensor and spin–bond responses | 6 | — |
| [local_thermal_response.py](local_thermal_response.py) | high_temperature, uniform and rung-staggered moments | 4 | — |
| [anisotropic_chain.py](anisotropic_chain.py) | high_field | 3 | — |
| [diamond_heisenberg_neel.py](diamond_heisenberg_neel.py) | ising | 4 | Yes |
| [diamond_heisenberg_thermal.py](diamond_heisenberg_thermal.py) | high_temperature | 4 | Yes |
| [diamond_j1j2_neel.py](diamond_j1j2_neel.py) | ising | 4 | Yes |
| [heisenberg_chain.py](heisenberg_chain.py) | high_temperature | 6 | — |
| [heisenberg_compass_square.py](heisenberg_compass_square.py) | ising | 4 | Yes |
| [heisenberg_compass_square_ground.py](heisenberg_compass_square_ground.py) | ising | 4 | Yes |
| [heisenberg_compass_square_spin_one.py](heisenberg_compass_square_spin_one.py) | ising | 4 | Yes |
| [heisenberg_kitaev_honeycomb.py](heisenberg_kitaev_honeycomb.py) | high_temperature | 4 | Yes |
| [heisenberg_square.py](heisenberg_square.py) | high_temperature | 4 | — |
| [heisenberg_square_spin_one.py](heisenberg_square_spin_one.py) | high_temperature | 4 | — |
| [j1j2_square.py](j1j2_square.py) | high_temperature | 4 | Yes |
| [kitaev_111.py](kitaev_111.py) | high_field | 4 | Yes |
| [kitaev_111_pair_response.py](kitaev_111_pair_response.py) | high_field, Kitaev pair weights at Gamma, M and K | 4 | — |
| [kitaev_111_bond_dynamics.py](kitaev_111_bond_dynamics.py) | high_field | 4 | Yes |
| [kitaev_111_dynamics.py](kitaev_111_dynamics.py) | high_field | 4 | Yes |
| [kitaev_111_ground.py](kitaev_111_ground.py) | high_field | 4 | Yes |
| [neel_square.py](neel_square.py) | ising | 4 | Yes |
| [neel_square_sites.py](neel_square_sites.py) | ising | 4 | — |
| [pyrochlore_anisotropic.py](pyrochlore_anisotropic.py) | high_temperature | 4 | — |
| [spin_one_multilevel.py](spin_one_multilevel.py) | high_field | 4 | — |
| [tfim_chain.py](tfim_chain.py) | high_field | 6 | — |
| [pair_response.py](pair_response.py) | high_field, two-particle transverse Ising structure factor | 6 | — |
| [ising_pairs.py](ising_pairs.py) | Ising-reference bound energy and bond spectral weight | 4 | — |
| [higher_spin_pairs.py](higher_spin_pairs.py) | high_field, arbitrary spin with optional local pair probe | 6 | — |
| [pair_bound_series.py](pair_bound_series.py) | high_field, anisotropic pole energy and residue series | 6 | — |
| [pair_spectrum.py](pair_spectrum.py) | high_field, XXZ bound pair and continuum | 4 | — |
| [reference_fields.py](reference_fields.py) | high_field, staggered reference fields and honeycomb XXZ pair response | 4 | — |
| [two_particle.py](two_particle.py) | high_field, pair interaction | 6 | — |
| [tfim_chain_bond_dynamics.py](tfim_chain_bond_dynamics.py) | high_field | 4 | — |
| [tfim_chain_dynamics.py](tfim_chain_dynamics.py) | high_field | 4 | — |
| [tfim_chain_high_temperature.py](tfim_chain_high_temperature.py) | high_temperature | 6 | — |
| [tfim_chain_ordered.py](tfim_chain_ordered.py) | ising | 6 | Yes |
| [tfim_square.py](tfim_square.py) | high_field | 4 | Yes |
| [tfim_square_sites.py](tfim_square_sites.py) | equivalent high-field via sites | 4 | Yes |
| [tfim_square_ordered.py](tfim_square_ordered.py) | ising | 4 | — |

The square model in [tfim_square_sites.py](tfim_square_sites.py) uses
the $+x$ reference. Its $S^z S^z$ exchange has zero diagonal in that
basis, so the site calculation and high-field expansion agree. This
equivalence depends on the Hamiltonian and the chosen reference.

## Spin and lattice symmetries

[Explicit generators](symmetry_explicit.py) work without spglib. The
[ladder](symmetry_ladder.py) also uses explicit generators and needs NumPy.
The following scripts require spglib.

- [Onsite tensors](onsite_symmetry.py) uses NumPy to check higher-rank terms.
- [Structure factors](symmetry_structure_factor.py) uses covariant probes
  for both one- and two-particle responses.
- [Spin-space symmetry](spin_space.py) uses NumPy to infer spin rotations
  for the triangular antiferromagnet. Its `rotated_kitaev()` and
  `square_exchange()` functions construct further anisotropic examples.

See [symmetry actions](../../docs/python/performance.md#check-the-symmetry-action)
for the tests that precede reuse of a cluster.

## Composite sites and operator products

For a composite site, start with [grouping physical spins](../../docs/python/references.md#local-product-expansion).
For a site defined by its operators, see [finite matrix spaces](../../docs/python/hamiltonians.md#finite-matrix-spaces).

| Script | Calculation | Order |
|---|---|---|
| [local_ladder.py](local_ladder.py) | Strong rungs, crossed legs and interference | 4 |
| [local_bilayer.py](local_bilayer.py) | Spin-one gap, velocity and staggered field | 4 |
| [alternating_triplets.py](alternating_triplets.py) | Full and exclusive weights and two bound poles | 4, pole weights 5 and 6 |
| [local_matrices.py](local_matrices.py) | Complex hopping and thermal trace | 3 and 4 |

## Analysis and parameter sweeps

| Script | Purpose | Requirements or controls |
|---|---|---|
| [saved_spectrum.py](saved_spectrum.py) | Evaluate another momentum path using saved hopping and amplitudes. | Reads `dynamics.json` from the chain dynamics example. |
| [compass_angle_sweep.py](compass_angle_sweep.py) | Sweep the spin-one ferromagnetic Heisenberg-compass couplings. | spglib, two workers, three angles at order four. |
| [extrapolation.py](extrapolation.py) | Compare Padé, Dlog-Padé and differential approximants. | spglib for the packaged model. |
| [thermal_qfi.py](thermal_qfi.py) | Compare [staggered QFI on the Heisenberg chain](../../docs/python/thermal-qfi.md) at several orders and Padé degrees. | Writes `thermal-qfi.json` for the [figure script](../../docs/python/figures/plot_qfi.py). |
| [entropy_exact.py](entropy_exact.py) | Check entropy continuation against an analytic gapless example. | Explicit low-temperature inputs. |
| [entropy_spin_one.py](entropy_spin_one.py) | Use an independent ground energy and assumed $T^2$ heat capacity. | Two workers, order 8. Inspect rejected fits. |
| [xx_chain_high_temperature.py](xx_chain_high_temperature.py) | Compute spin-half XX coefficients. | spglib, order 8. |
