#!/usr/bin/env python3
"""THE TWO OpenFOAM VARIANTS THAT MAKE A CASE'S ENVELOPE (tests/e2e/run_case.sh).

  variants.py ulp <case> <solver>   one cell of U (interFoam: alpha.<phase1>) moved by one ulp, in 0/
  variants.py pcg <case> <solver>   the pressure solves (p or p_rgh, their Final, pcorr) as PCG + DIC
  variants.py cap <case> interFoam  a DIAGNOSTIC arm, not part of the envelope: p_rgh's (non-final) entry, where it
                                    names PCG + DIC, at relTol min(entry, 1e-3)

Both edit a copy of the staged case in place and write <case>/e2e_variant.json saying exactly what changed.

ulp: the cell is the first one at or after nCells/2 whose first component is nonzero, moved one ulp toward zero
(math.nextafter); a field that is zero everywhere has cell nCells/2 set to one ulp of 1.0. The case is otherwise
untouched: this arm measures how far OpenFOAM's own answer moves under round-off.

pcg: brae's default path solves every pressure equation with its own AMG-preconditioned PCG in place of the case's
entry, so OpenFOAM's sensitivity to that change of linear solver belongs to the envelope (the user's decision of
2026-12-18). The entries are those OpenFOAM's solve resolves -- an exact key first, then the patterns, the last
one written first (dictionary.C, csearch) -- and each is written back under its exact name with solver PCG,
preconditioner DIC and the resolved entry's tolerance, relTol, maxIter and minIter. An exact key outranks every
pattern, so a pattern shared with another field ("(p|U)Final") is left as it was for that field. When every
resolved entry already is PCG + DIC that arm would be the base run again, and the envelope would hold no change of
pressure solver at all while brae still makes one; there the entries are written as GAMG with the DIC smoother
instead (OpenFOAM's own algebraic multigrid, the nearest of its solvers to brae's), same tolerance, relTol, maxIter
and minIter. The json names the solver written.

cap: brae's default path stops the non-final p_rgh solves that the final one follows at relTol min(entry, 1e-3)
where the entry names PCG with DIC (device_inter_pressure_step.cuh, AmgPcgKnobs::dicInnerRelTol). This arm asks
OpenFOAM the same, as nearly as fvSolution can: the p_rgh entry OpenFOAM resolves, written back under its exact
name with that relTol, so EVERY non-final p_rgh solve takes it, where brae leaves a corrector further back than the
one before the last at the entry's own. p_rghFinal and pcorr resolve as before. It tells whether brae's default
path falls inside the spread between the base run and this one; it is not one of the envelope's arms.
"""

import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import foamio  # noqa: E402

PRESSURE = {
    'interFoam': ['p_rgh', 'p_rghFinal', 'pcorr', 'pcorrFinal'],
    'pimpleFoam': ['p', 'pFinal', 'pcorr', 'pcorrFinal'],
}
KEEP = ('tolerance', 'relTol', 'maxIter', 'minIter')


def first_phase(case):
    for name in ('transportProperties', 'thermophysicalProperties'):
        p = os.path.join(case, 'constant', name)
        if os.path.exists(p):
            m = re.search(r'^\s*phases\s*\(\s*(\w+)', open(p).read(), re.M)
            if m:
                return m.group(1)
    return 'water'


def expand_uniform(case, rel):
    out = subprocess.run(['foamDictionary', '-expand', '-entry', 'internalField', '-value', rel],
                         cwd=case, capture_output=True, text=True, check=True).stdout
    nums = [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', out.replace('uniform', ''))]
    return nums


def ulp(case, solver):
    field = 'alpha.' + first_phase(case) if solver == 'interFoam' else 'U'
    rel = os.path.join('0', field)
    path = os.path.join(case, rel)
    n = foamio.ncells(case)
    try:
        kind, vals, uniform = foamio.internal(path)
    except ValueError:
        vals = expand_uniform(case, rel)
        kind = 'vector' if len(vals) == 3 else 'scalar'
        uniform = True
    nc = foamio.NCOMP[kind]
    if uniform:
        vals = vals * n
        if re.search(r'^\s*#include', foamio.read_bytes(path).decode('latin-1'), re.M):
            # an included file can say `value $internalField;` too (caseDicts/setConstraintTypes, 0/U of
            # pimpleFoam/RAS/oscillatingInletPeriodicAMI2D): expanded now, those patches keep the shipped uniform
            # value, which rewrite_ascii then puts in place of every reference left in the file itself
            text = subprocess.run(['foamDictionary', '-expand', rel], cwd=case, capture_output=True, text=True,
                                  check=True).stdout
            if os.path.exists(path + '.gz'):
                os.remove(path + '.gz')
            with open(path, 'w') as f:
                f.write(text)
    cell = None
    for c in list(range(n // 2, n)) + list(range(0, n // 2)):
        if vals[c * nc] != 0.0:
            cell = c
            break
    if cell is None:
        cell = n // 2
        old = vals[cell * nc]
        new = math.ulp(1.0)
    else:
        old = vals[cell * nc]
        new = math.nextafter(old, 0.0)
    vals[cell * nc] = new
    foamio.rewrite_ascii(path, kind, vals)
    return {'arm': 'ulp', 'field': field, 'cell': cell, 'component': 0, 'old': repr(old), 'new': repr(new),
            'was_uniform': uniform}


def parse_entries(text):
    """Top-level entries of a dictionary body: list of (key, body or None, value text, start, end)."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i] in ' \t\r\n':
            i += 1
        if i >= n:
            break
        if text.startswith('//', i):
            i = text.index('\n', i) + 1 if '\n' in text[i:] else n
            continue
        start = i
        if text[i] == '"':
            j = text.index('"', i + 1)
            key = text[i + 1:j]
            i = j + 1
        else:
            m = re.match(r'[^\s{;]+', text[i:])
            key = m.group(0)
            i += len(key)
        while i < n and text[i] in ' \t\r\n':
            i += 1
        if i < n and text[i] == '{':
            depth = 0
            j = i
            while True:
                if text[j] == '{':
                    depth += 1
                elif text[j] == '}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            out.append((key, text[i + 1:j], None, start, j + 1))
            i = j + 1
        else:
            j = text.index(';', i)
            out.append((key, None, text[i:j].strip(), start, j + 1))
            i = j + 1
    return out


def block(text, name):
    m = re.search(r'^%s\s*\{' % re.escape(name), text, re.M)
    if m is None:
        return None
    i = m.end() - 1
    depth = 0
    j = i
    while True:
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                return i + 1, j
        j += 1


def resolve(entries, name):
    """OpenFOAM's lookup: the exact key, else the patterns from the last written to the first."""
    for key, body, _, _, _ in entries:
        if key == name and body is not None:
            return key, body
    for key, body, _, _, _ in reversed(entries):
        if body is None or not re.search(r'[.*+?()|\[\]]', key):
            continue
        try:
            if re.fullmatch(key, name):
                return key, body
        except re.error:
            continue
    return None, None


def settings(body):
    d = {}
    for key, sub, val, _, _ in parse_entries(body):
        d[key] = sub if sub is not None else val
    return d


def pcg(case, solver):
    expanded = subprocess.run(['foamDictionary', '-expand', 'system/fvSolution'], cwd=case,
                              capture_output=True, text=True, check=True).stdout
    b = block(expanded, 'solvers')
    body = expanded[b[0]:b[1]]
    entries = parse_entries(body)
    added = []
    for name in PRESSURE[solver]:
        key, sub = resolve(entries, name)
        if key is None:
            continue
        s = settings(sub)
        pre = s.get('preconditioner')
        was = '%s/%s' % (s.get('solver'), pre if isinstance(pre, str) else ('dict' if pre is not None else None))
        kept = {k: s[k] for k in KEEP if k in s and isinstance(s[k], str)}
        added.append({'name': name, 'resolved_from': key, 'was': was, 'kept': kept})
    swapped = all(a['was'] == 'PCG/DIC' for a in added)
    written = ['        solver GAMG;', '        smoother DIC;'] if swapped else ['        solver PCG;',
                                                                          '        preconditioner DIC;']
    new_entries = []
    for a in added:
        lines = written + ['        %s %s;' % (k, v) for k, v in a['kept'].items()]
        new_entries.append('    %s\n    {\n%s\n    }\n' % (a['name'], '\n'.join(lines)))
    # an exact key of the same name is replaced, not duplicated: a repeated keyword MERGES under OpenFOAM's
    # default input mode, which would have carried a GAMG entry's smoother into the PCG one
    names = set(a['name'] for a in added)
    keep_text = []
    for key, sub, val, start, end in entries:
        if key in names:
            continue
        keep_text.append('    ' + body[start:end].strip() + '\n')
    new_body = '\n' + ''.join(keep_text) + ''.join(new_entries)
    expanded = expanded[:b[0]] + new_body + expanded[b[1]:]
    with open(os.path.join(case, 'system', 'fvSolution'), 'w') as f:
        f.write(expanded)
    return {'arm': 'pcg', 'entries': added, 'written': 'GAMG/DIC' if swapped else 'PCG/DIC',
            'identical_to_base': not added}


CAP = 1e-3


def cap(case, solver):
    if solver != 'interFoam':
        raise SystemExit('variants.py cap: the cap is interFoam\'s p_rgh rule; %s has none' % solver)
    expanded = subprocess.run(['foamDictionary', '-expand', 'system/fvSolution'], cwd=case,
                              capture_output=True, text=True, check=True).stdout
    b = block(expanded, 'solvers')
    body = expanded[b[0]:b[1]]
    entries = parse_entries(body)
    key, sub = resolve(entries, 'p_rgh')
    if key is None:
        raise SystemExit('variants.py cap: no entry resolves p_rgh')
    s = settings(sub)
    pre = s.get('preconditioner')
    was = '%s/%s' % (s.get('solver'), pre if isinstance(pre, str) else ('dict' if pre is not None else None))
    if was != 'PCG/DIC':
        raise SystemExit('variants.py cap: p_rgh resolves to %s, where brae applies no cap' % was)
    kept = {k: s[k] for k in KEEP if k in s and isinstance(s[k], str)}
    rel = float(kept.get('relTol', '0'))
    capped = min(rel, CAP)
    kept['relTol'] = repr(capped)
    lines = ['        solver PCG;', '        preconditioner DIC;'] + ['        %s %s;' % (k, v) for k, v in kept.items()]
    keep_text = ['    ' + body[st:en].strip() + '\n' for k, sb, v, st, en in entries if k != 'p_rgh']
    new_body = '\n' + ''.join(keep_text) + '    p_rgh\n    {\n%s\n    }\n' % '\n'.join(lines)
    expanded = expanded[:b[0]] + new_body + expanded[b[1]:]
    with open(os.path.join(case, 'system', 'fvSolution'), 'w') as f:
        f.write(expanded)
    return {'arm': 'cap', 'name': 'p_rgh', 'resolved_from': key, 'was': was, 'relTol_was': rel,
            'relTol': capped, 'identical_to_base': capped == rel}


def main():
    arm, case, solver = sys.argv[1], sys.argv[2], sys.argv[3]
    arms = {'ulp': ulp, 'pcg': pcg, 'cap': cap}
    if arm not in arms:
        raise SystemExit('variants.py: the arm is ulp, pcg or cap, not %s' % arm)
    rec = arms[arm](case, solver)
    with open(os.path.join(case, 'e2e_variant.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
