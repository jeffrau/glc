"""Zero-field square ferromagnet with classical unit spins and J = -1."""
import argparse
import glc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--components", type=int, choices=(1, 2, 3), default=3)
parser.add_argument("--order", type=int, default=6)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--save", help="write the complete result as JSON")
args = parser.parse_args()

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(args.components))
model.add_exchange(glc.neighbours(cell), -1)
calc = glc.high_temperature(model, order=args.order)
# The default sign lives along z. The xy plane and the sphere both contain x.
direction = [0, 0, 1] if args.components == 1 else [1, 0, 0]
calc.add_observable("s", glc.spin(direction))
result = calc.run(threads=args.threads)

# Remove the leading beta and divide by the Curie constant 1/N.
chi = result.susceptibility("s")
print("log Z per site", result.log_partition().coefficients)
print("N chi/beta through power", chi.order - 1,
      tuple(args.components * c for c in chi.coefficients[1:]))
if args.save:
    result.save(args.save)
