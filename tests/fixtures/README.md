# Regression fixtures

- `entropy_synthetic.json` supplies synthetic series for the entropy tests.
- `i006-chain.csv` contains the powers and exact rational coefficients used in
  the equal-time correlation test for the [Heisenberg chain](https://arxiv.org/abs/cond-mat/0007237).
- `exact-neel-14.json` is a saved rational calculation of the square-lattice
  magnon dispersion. The test loads it even when GMP is unavailable.
- `neel-magnon.json` contains the three comparison series from
  [Table I](https://doi.org/10.1103/PhysRevB.71.184440), with the source,
  expansion convention and momentum labels.

The [verification collections](https://jeffrau.ca/glc/verification.html) have
the paper-by-paper comparisons and their inputs.
