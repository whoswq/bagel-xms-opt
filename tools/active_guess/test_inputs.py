"""Fast black-box active_guess input, export and error tests (no PySCF)."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/active_guess"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    args = parser.parse_args()
    exe = args.exe.resolve()
    mol, hf, guess, export = json.loads((EXAMPLES / 'water.json').read_text())['bagel']
    mol.update(basis='cc-pvdz', df_basis='cc-pvdz-jkfit')
    lp, oh, other = guess['targets']
    cas = dict(title='casscf', nstate=1, algorithm='noopt')
    save = dict(title='save_ref', file='start')
    ao = dict(type='ao', element='O', orbital='2py')
    pi = dict(type='pi', atoms=[1], plane=[1, 2, 3])
    count = 0

    def launch(folder, blocks, error=None):
        nonlocal count
        (folder / 'input.json').write_text(json.dumps(dict(bagel=blocks)))
        result = subprocess.run(
            [exe, 'input.json'],
            cwd=folder,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=90,
        )
        log = result.stdout
        if error:
            if 'EXCEPTION' not in log or error not in log:
                raise AssertionError((error, log[-1200:]))
        elif 'EXCEPTION' in log or 'METHOD:' not in log:
            raise AssertionError(log[-1200:])
        count += 1
        return log

    def run(blocks, error=None):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            log = launch(folder, blocks, error)
            if not error and any(x['title'] == 'active_guess' for x in blocks):
                d = json.loads((folder / 'guess.json').read_text())
                if not (d['rotation_error'] < 1.0e-12 and d['density_error'] < 1.0e-12):
                    raise AssertionError(d)
                return d, log
            return None, log

    _, baseline = run([mol, hf])
    assert 'ACTIVE_GUESS' not in baseline
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        log = launch(folder, [mol, hf, guess, export, save, cas])
        assert re.search(r'nclosed\s+:\s+2\b', log) and re.search(r'nact\s+:\s+6\b', log)
        d = json.loads((folder / 'guess.json').read_text())
        assert d['rhf_energy'] == float(re.search(r'RHF_RESULT energy=(\S+)', baseline)[1])
        launch(folder, [dict(title='load_ref', file='start'), dict(export, file='loaded.molden')])
        a = (folder / 'guess.molden').read_text()
        assert a == (folder / 'loaded.molden').read_text()
        energies = list(map(float, re.findall(r'Ene=\s+(\S+)', a)))
        assert len(energies) == len(d['orbitals'])
        assert all(abs(x - y['energy']) <= 5.01e-7 for x, y in zip(energies, d['orbitals']))
        assert sum(map(float, re.findall(r'Occup=\s+(\S+)', a))) == 10.0

    def small(targets, **kwargs):
        return run([mol, hf, dict(guess, targets=targets, nelec=2, nact=2, **kwargs)])[0]

    a, b = small([ao]), small([pi])
    assert a['occupied_candidates'] == b['occupied_candidates'] == 1
    assert math.isclose(
        a['orbitals'][4]['weight'], b['orbitals'][4]['weight'], rel_tol=1.0e-12, abs_tol=1.0e-12
    )
    assert small([ao], threshold=1.0)['orbitals'][4]['auto_filled']
    for h in ('p', 'sp', 'sp2', 'sp3'):
        r = small([dict(oh, hybrid=[h, '1s'])])
        assert [x['source'] for x in r['orbitals'][4:6]] == ['sigma(1,2)', 'sigma*(1,2)']
    mixed = dict(guess, targets=[dict(lp, hybrid='sp2'), oh, dict(type='ao', atom=1, orbital='2px')])
    r, _ = run([mol, hf, mixed])
    assert r['orbitals'][2]['source'] == 'lone_pair(1)' and r['orbitals'][5]['source'] == 'sigma*(1,2)'
    # The out-of-plane lone pair is vacant in this closed-shell dication.
    run([mol, dict(hf, charge=2), guess], 'vanishing or dependent projected direction')
    charged = dict(guess, targets=[dict(lp, direction=[0, 0, -1]), oh, other])
    r, _ = run([mol, dict(hf, charge=2), charged, cas])
    assert r['nclosed'] == 1 and sum(x['occupation'] for x in r['orbitals']) == 8
    # H2F+ has an odd nuclear charge and ten electrons. Its CI block must
    # inherit the +1 charge even when the user supplies only hf.charge.
    atoms = [dict(mol['geometry'][0], atom='F'), *mol['geometry'][1:]]
    cation = [dict(mol, geometry=atoms), dict(hf, charge=1), dict(guess, nelec=2, nact=2, targets=[pi])]
    r, log = run([*cation, cas])
    assert r['nclosed'] == 4 and sum(x['occupation'] for x in r['orbitals']) == 10
    assert re.search(r'nclosed\s+:\s+4\b', log) and re.search(r'nact\s+:\s+2\b', log)
    run([*cation, dict(cas, charge=0)], 'conflicting CASSCF charge')
    r, _ = run([mol, hf, dict(guess, nelec=2, nact=1, targets=[lp])])
    assert r['active_virtual'] == 0

    argon = dict(mol, geometry=[dict(atom='Ar', xyz=[0.0, 0.0, 0.0])])
    valence = [dict(type='ao', atom=1, orbital=o) for o in ('3s', '3px', '3py', '3pz')]
    r, _ = run([argon, hf, dict(guess, nelec=8, nact=4, targets=valence)])
    assert r['occupied_candidates'] == 4 and r['nclosed'] == 5

    # A closed 3d shell supplies one occupied radial direction per component.
    # In the span of two d shells, five directions are then purely virtual.
    zinc = dict(mol, df_basis='tzvpp-jkfit',
                geometry=[dict(atom='Zn', xyz=[0, 0, 0], basis='cc-pvtz')])
    d = dict(type='ao_shell', atom=1, angular='d', contractions=[1, 2])
    projection = dict(guess, nelec=10, nact=10, threshold=1.e-8,
                      selection='projection', targets=[d])
    r, _ = run([zinc, hf, projection])
    assert r['occupied_candidates'] == 5 and r['virtual_candidates'] == 10
    assert r['nclosed'] == 10 and r['active_occupied'] == r['active_virtual'] == 5
    orbitals = r['orbitals']
    assert math.isclose(sum(x['weight'] for x in orbitals), 10, abs_tol=1.e-10, rel_tol=0)
    assert all(x['source'] == 'avas' and not x['auto_filled'] for x in orbitals[10:20])
    assert all(x['weight'] > 0.95 for x in orbitals[10:15])
    assert all(abs(x['weight'] - 1) < 1.e-10 for x in orbitals[15:20])
    for block, radial in [(orbitals[10:15], 1), (orbitals[15:20], 2)]:
        assert all(x['valence_overlaps'][0]['ao'].startswith(f'1/d[{radial}].') for x in block)
    run([zinc, hf, dict(projection, nact=9)], 'projection cutoff splits a degenerate group')
    # Combine a MINAO occupied target with all five components of the Ar d shell.
    one = dict(type='ao_shell', element='Ar', angular='d', contractions=[1])
    mixed = dict(projection, nelec=2, nact=6, threshold=0.2, targets=[valence[0], one])
    r, _ = run([argon, hf, mixed])
    assert r['occupied_candidates'] == 1 and r['virtual_candidates'] == 5
    assert all(abs(x['weight'] - 1) < 1.e-10 for x in r['orbitals'][9:14])
    run([argon, hf, dict(mixed, targets=[one])], 'insufficient occupied projection rank')
    run([argon, hf, dict(mixed, nact=7)], 'insufficient virtual projection rank')
    run([argon, hf, dict(mixed, targets=[one, dict(valence[0], orbital='d[1].1')])],
        'unavailable valence AO')
    run([dict(argon, cartesian=True), hf, mixed], 'ao_shell requires spherical')

    run([mol, guess], 'immediately follow')
    run([mol, dict(hf, maxiter=1), guess], 'did not converge')
    for changes, error in [
        (dict(nelec=5), 'match the HF spin'),
        (dict(nact=99), 'CAS must fit'),
        (dict(threshold=-0.1), 'threshold'),
        (dict(selection='energy'), 'selection must be frontier or projection'),
        (dict(targets=[dict(d, angular='3d')]), 'Unknown angular number'),
        (dict(targets=[dict(d, contractions=[])]), 'nonempty contractions array'),
        (dict(targets=[dict(d, contractions=[0])]), 'ao_shell contraction out of range'),
        (dict(targets=[d]), 'ao_shell contraction out of range'),
        (dict(targets=[dict(d, contractions=[1, 1])]), 'duplicate ao_shell contraction'),
        (dict(targets=[]), 'empty targets'),
        (dict(targets=[dict(lp, atom=0)]), 'index out of range'),
        (dict(targets=[dict(lp, direction=[0, 0, 0])]), 'degenerate'),
        (dict(targets=[dict(pi, plane=[1, 1, 2])]), 'degenerate'),
        (dict(targets=[dict(pi, normal=[1, 0, 0])]), 'exactly one'),
        (dict(targets=[dict(oh, atoms=[2, 2])]), 'degenerate'),
        (dict(targets=[dict(lp, hybrid='sp4')]), 'invalid hybrid'),
        (dict(targets=[dict(lp, hybird='sp3')]), 'unexpected keyword'),
        (dict(targets=[ao, pi]), 'linearly dependent'),
        (dict(targets=[dict(ao, orbital='1s')]), 'unavailable valence'),
        (dict(targets=[dict(pi, atoms=[2])]), 'missing MINAO'),
        (dict(nelec=4), 'too many named occupied'),
        (dict(nact=4), 'too many named virtual'),
        (dict(active=[1, 2]), 'manual active'),
        (dict(diagnostics='missing/guess.json'), 'cannot write'),
    ]:
        run([mol, hf, dict(guess, **changes)], error)
    for change in (
        dict(active=[1, 2]),
        dict(nclosed=1),
        dict(nact=5),
        dict(nelec=4),
        dict(charge=2),
        dict(restart=True),
    ):
        run([mol, hf, guess, export, dict(cas, **change)], 'active_guess:')
    print(f'{count} input and export checks passed')


if __name__ == '__main__':
    main()
