#!/usr/bin/env python3
"""Check the CLI against the exact spectrum and dipole/quadrupole weights of spin one."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT/'build/glc')
    args = parser.parse_args()
    # H = 0.2 Sz^2 - Sz: ground |+1>, excited gaps 0.8 and 2.
    # Sx connects |+1> to |0> with weight 1/2; Sx^2-Sy^2 connects to |-1> with weight 1.
    model = {'model': {'dimension': 1, 'field': [0, 0, 1],
        'sites': [{'twice_spin': 2, 'onsite': [[.2,0,0],[0,0,0],[0,0,.2]]}], 'bonds': []},
        'expansion': {'kind': 'high_field', 'order': 2, 'excitation_levels': 'all'},
        'dynamics': {'probes': [
            {'kind': 'spin', 'name': 'Sx', 'direction': [1,0,0]},
            {'kind': 'onsite', 'name': 'Q', 'matrices': [[[0,0,1],[0,0,0],[1,0,0]]]}]}}
    with tempfile.TemporaryDirectory(prefix='glc-multilevel-') as directory:
        source = Path(directory)/'input.json'
        for levels, gaps, weights in [('all', [.8,2.], [.5,1.]), ([[1]], [.8], [.5,0.]), ([[2]], [2.], [0.,1.])]:
            model['expansion']['excitation_levels'] = levels
            source.write_text(json.dumps(model))
            run = subprocess.run([str(args.binary.resolve()), 'run', str(source)],
                                 capture_output=True, text=True, check=True)
            result = json.loads(run.stdout)
            actual = result['bands'][0]['energies']
            assert len(actual) == len(gaps)
            assert all(abs(a-b)<1e-12 for a,b in zip(actual,gaps)), (actual,gaps)
            assert ('series' in result['bands'][0]) == (len(gaps)==1)
            expected_levels = [1,2] if levels=='all' else levels[0]
            assert [f['local_level'] for f in result['excitation_flavors']] == expected_levels
            point = result['dynamics']['momenta'][0]
            for probe, weight in zip(point['probes'], weights):
                coefficients = probe['total_weight_series']['coefficients']
                assert abs(coefficients[0]-weight)<1e-12, (levels,probe)
                assert all(abs(c)<1e-12 for c in coefficients[1:])
        # Exercise the documented coupled, two-sublattice example as well.
        run = subprocess.run([str(args.binary.resolve()), 'run', str(ROOT/'examples/native/spin_one_multilevel.json')],
                             capture_output=True, text=True, check=True)
        result = json.loads(run.stdout)
        assert len(result['excitation_flavors']) == 4
        assert all(len(p['energies'])==4 for p in result['bands'])
    print('Multilevel CLI: exact spin-one energies, dipole/quadrupole weights, selected levels, and coupled example passed')


if __name__ == '__main__':
    main()
