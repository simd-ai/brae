#!/usr/bin/env python3
"""THE BOUNDARY-CONDITION ROW GATE: one (solver, boundary-condition type) row against serial OpenFOAM v2412, on the
solver's default path.

    row_gate.py <row id>             the row (tests/bc_rows/rows.py --list), every assertion below
    row_gate.py --premise <row id>   OpenFOAM's side only (the premise): for developing a row where no GPU is

A row (tests/bc_rows/rows.py) names a fixture (tests/bc_rows/fixtures.py) and one or more ARMS. An arm puts the row's
condition on a patch (`edits`, with whatever the other fields need on that patch) and names the NEAREST PLAUSIBLE
WRONG FORM of the condition (`wrong`, applied over the edits): the form a port that misread OpenFOAM's source would
have run, such as an inletOutlet without its switch, a slip without its projection onto the patch.

EVERY ARM ASSERTS, in this order:
  premise   OpenFOAM with the wrong form differs from OpenFOAM with the condition by more than CONTROL_FACTOR times the
            bound on the arm's field. Otherwise the fixture cannot tell the condition from its wrong form, and no
            agreement below could mean anything: the arm FAILS, it does not pass vacuously.
  gate      brae (the front door, `brae -case`, run as a customer runs it: tests/default_path_run.sh) after the same
            number of steps, every field, internal values and every patch's written values, within the bound of
            OpenFOAM with the condition.
  control   brae against OpenFOAM with the wrong form: more than CONTROL_FACTOR times the bound away. This is the
            negative control on the condition itself (the user's decision D5, 2026-12-14: an OpenFOAM-side control
            that replaces exactly this condition counts; a generic control does not).
  restart   (a stateful condition, `restart` in the spec) brae stopped at the spec's step and restarted from its own
            write, against OpenFOAM stopped and restarted the same way, at the end: within the bound. The restart's
            write must carry the patch (asserted), so a restart that silently re-initialised the condition from 0/ is
            not compared against nothing. An arm's `restart_edit` (a function of the restart step's directory) edits both
            codes' writes alike before they restart, with OpenFOAM restarted unedited as its premise.
  balance   (`balance` in the spec, the radiation rows) the P1 model's absorbed radiation over the cells and its net
            flux through the patches (tests/radiation/energy_balance.py), brae's each within the bound of OpenFOAM's.

A REFUSAL ARM (`refused`, a regex) asserts instead that brae stops at start-up and its log names the setting: a setting
brae does not honour, which it must not run on without. Only brae runs, on the case as OpenFOAM meshed it; the row's doc
carries OpenFOAM's measured response to the setting. An arm's `refused_under` (a variable, a regex and optionally the
variable's values, ('1',) when absent; or a list of these) makes it a refusal arm when the gate runs with that variable at
one of those values, an opt-in driver's own refusal, and an ordinary arm otherwise. An arm's
`boundary_edit` (a function of the boundary file's text) edits the mesh's boundary file after meshing, for an entry the
mesher's write leaves out. An arm's `system_late` (system files) is written over the case after meshing and setFields, for a
file OpenFOAM's mesher or setFields cannot read. An arm's `brae_first` (an option, -partition) has brae run the case with it before the
gate's run, which must exit 0 too.

THE BOUND. Both codes solve every linear system tight (fixtures.py), so they follow one trajectory; the spec's bound
(default BOUND below) is the fixture's, set from what the fixture's rows measured, and every arm prints its
MEASURED figure beside it. A row that needs a looser bound says why in its spec, with the measurement.

THE COMPARISON. tests/check_fields.py's relative L2 (a vector by its largest component), each patch's norm floored at
the internal field's RMS, so a patch whose values are about zero reads its difference against the field's size. A row
whose spec says `point_fields` (a moving-mesh row, tests/bc_rows/rows_point.py) may also name `polyMesh/points` in its
`compare` list: point_fields.py reads that file as the points' displacement from constant/polyMesh/points, held to the
same bound. No other row's comparison changes.

Exit 0 when every arm passes, 1 when one fails, 77 when brae or OpenFOAM is not available (ctest SKIP_RETURN_CODE).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import check_fields   # noqa: E402
import fixtures       # noqa: E402
import rows           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
BRAE = os.environ.get('BRAE_BIN', os.path.join(ROOT, 'build', 'brae'))
OFBASHRC = os.environ.get('OFBASHRC', '/usr/lib/openfoam/openfoam2412/etc/bashrc')
# MEASURED on the fixtures' first rows (row_gate MEASURED lines): brae against OpenFOAM after the spec's steps; the
# bound is set above the worst a correct condition left, the control factor far above what any arm's own solves leave
BOUND = 1e-8
CONTROL_FACTOR = 1e3

failures = 0


def say(what, ok, figure=''):
    global failures
    print('  %-86s %s%s' % (what, 'ok' if ok else 'FAIL', ('  ' + figure) if figure else ''), flush=True)
    if not ok:
        failures += 1


# time() pinned in both codes, for a row whose condition seeds its generator from the clock (the spec's `time_pin`, a
# reason); set by main(), empty for every other row
PIN_ENV = {}
# the arm's own environment (its `env`, a value a case names by `$`), for both codes' runs of it; a container takes
# APPTAINERENV_<name> (SINGULARITYENV_<name>) as <name>. Set by main() for each arm
ARM_ENV = {}


def pin_clock(W):
    """build tests/time_pin.c and preload it into OpenFOAM and brae alike, as tests/pimple_dfm_inlet_vs_openfoam.sh does.
    A container takes APPTAINERENV_<name> (SINGULARITYENV_<name>) as <name>; the host's LD_PRELOAD does not reach it"""
    so = os.path.join(W, 'time_pin.so')
    r = subprocess.run(['gcc', '-shared', '-fPIC', '-O2', '-o', so, os.path.join(ROOT, 'tests', 'time_pin.c')],
                       stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        return False
    PIN_ENV.update(LD_PRELOAD=so, APPTAINERENV_LD_PRELOAD=so, SINGULARITYENV_LD_PRELOAD=so, BRAE_TIME_PIN='1764600000')
    return True


def foam(case, *commands, log):
    """run OpenFOAM commands in the case, in OpenFOAM's environment; True when every one exits 0"""
    script = 'source "%s" > /dev/null 2>&1; cd "%s" || exit 1; %s' % (
        OFBASHRC, case, ' && '.join('%s > %s.log 2>&1' % (c, c.split()[0]) for c in commands))
    r = subprocess.run(['bash', '-c', script], stdin=subprocess.DEVNULL, env=dict(os.environ, **PIN_ENV, **ARM_ENV))
    if r.returncode != 0:
        tail = ''
        for c in commands:
            p = os.path.join(case, c.split()[0] + '.log')
            if os.path.exists(p):
                tail = open(p, errors='replace').read()[-600:]
        print('    %s: %s failed (%s)\n%s' % (log, commands, r.returncode, tail))
    return r.returncode == 0


# the case-solver variable a row runs brae under (rows.py CASE_SOLVER, the user's decision D4), set by main(); None is
# the default path
CASE_SOLVER_VAR = None


def brae(case, log, first=None):
    """the front door on the case, as a customer runs it; OpenFOAM's environment for #includeEtc. None of the suite's
    case-solver variables reaches brae but the row's own, if it names one. `first`: an option brae runs the case with
    before (an arm's `brae_first`, -partition), into the same log"""
    run = '"%s" -case . > brae.log 2>&1' % BRAE
    if first:
        run = '"%s" %s -case . > brae.log 2>&1 && "%s" -case . >> brae.log 2>&1' % (BRAE, first, BRAE)
    script = 'source "%s" > /dev/null 2>&1; cd "%s" && %s' % (OFBASHRC, case, run)
    env = {k: v for k, v in os.environ.items() if k not in rows.CASE_SOLVER_VARS}
    if CASE_SOLVER_VAR:
        env[CASE_SOLVER_VAR] = '1'
    env.update(PIN_ENV)
    env.update(ARM_ENV)
    r = subprocess.run(['bash', '-c', script], stdin=subprocess.DEVNULL, env=env)
    path = os.path.join(case, 'brae.log')
    text = open(path, errors='replace').read() if os.path.exists(path) else ''
    # a control's INJECTED line, echoed whatever the exit: a control run that reaches the end prints no log below
    for line in sorted({l.strip() for l in text.splitlines() if re.search(r'CONTROL \S+ INJECTED', l)}):
        print('    %s: %s' % (log, line[:300]))
    if r.returncode != 0:
        # brae's refusal names itself on one line, often far above the log's tail
        said = [l for l in text.splitlines() if re.search(r'error|ERROR|refus|unsupported|not ported', l)
                and 'NOTICE' not in l]
        print('    %s: brae exit %d: %s\n%s' % (log, r.returncode, said[0][:600] if said else '', text[-800:]))
    return r.returncode == 0


def time_name(fx, step, dt):
    return '%.10g' % (step * dt) if fx['transient'] else str(step)


def compare(a, b, names, patch=None):
    """the worst relative L2 over the fields `names` (internal and every patch), and over `patch` alone when named:
    (worst, where, worst on the patch)"""
    worst = (0.0, '')
    on_patch = 0.0
    for f in names:
        fa = check_fields.read(os.path.join(a, f))
        fb = check_fields.read(os.path.join(b, f))
        if fb is None:
            continue
        if fa is None:
            return float('inf'), f + ' not written', float('inf')
        bi = fb.get('internal')
        g = abs(bi).max(axis=1) if bi is not None and bi.ndim == 2 else abs(bi)
        rms = float((g * g).mean() ** 0.5) if len(g) > 1 else 0.0
        for where in fb:
            if where != 'internal' and where not in fa:
                continue
            r = check_fields.relative(fa.get(where), fb.get(where), 0.0 if where == 'internal' else rms)
            if r is None:
                return float('inf'), f + ' ' + where + ' sizes differ', float('inf')
            if r > worst[0]:
                worst = (r, f + ' ' + where)
            if where == patch:
                on_patch = max(on_patch, r)
    return worst[0], worst[1], on_patch


def stage(W, name, fx, base, arm, spec, steps, write_at, dt, wrong=False):
    """a case directory with the arm's condition (or its wrong form over it), meshed by OpenFOAM: True when it meshes"""
    case = os.path.join(W, name)
    fields = {f: dict(d, patches=dict(d['patches'])) for f, d in base.items()}
    edits = list(arm['edits']) + (list(arm['wrong']) if wrong else [])
    later = []
    for field, patch, entry in edits:
        if field not in fields:
            raise SystemExit('row error: the fixture has no field %s' % field)
        if entry is None:
            # the patch is gone (a wedge's sides replace frontAndBack)
            fields[field]['patches'].pop(patch, None)
        elif callable(entry):
            # a value along the patch: written once the mesh gives the faces' centres
            later.append((field, patch, entry))
            fields[field]['patches'][patch] = 'type calculated; value uniform 0;'
        else:
            fields[field]['patches'][patch] = entry
    for field, value in (arm.get('internal') or {}).items():
        fields[field]['internal'] = value
    types = dict(spec.get('patch_types') or {})
    types.update(arm.get('patch_types') or {})
    if wrong:
        types.update(arm.get('wrong_patch_types') or {})
    # system files: the row's, the arm's, and (the wrong form) the arm's wrong ones over them
    system = dict(spec.get('system') or {})
    system.update(arm.get('system') or {})
    if wrong:
        system.update(arm.get('wrong_system') or {})
    # constant/ files: the row's, the arm's, and (the wrong form) the arm's wrong ones over them -- for a condition that
    # lives in a model dictionary (constant/turbulenceProperties) rather than on a patch
    constant = dict(spec.get('constant') or {})
    constant.update(arm.get('constant') or {})
    if wrong:
        constant.update(arm.get('wrong_constant') or {})
    fixtures.write_case(case, fx, fields, steps, write_at, dt, types, spec.get('schemes'), spec.get('solution'),
                        constant, spec.get('libs'), spec.get('geometry'), spec.get('set_box'),
                        spec.get('p_solver'), system)
    if not foam(case, 'blockMesh', log=name + ' mesh'):
        return case, False
    # OpenFOAM's own mesh utilities after blockMesh, in order (createBaffles -overwrite cuts the jump cyclics, and
    # writes their patch fields into 0/)
    for k, utility in enumerate(spec.get('mesh_utils') or []):
        if not foam(case, utility, log='%s mesh %d' % (name, k + 1)):
            return case, False
    # the arm's own edit of the boundary file as the mesher wrote it (a key OpenFOAM's write leaves out at the value the
    # arm needs, such as restartUncoveredSourceFace false, faceAreaWeightAMI.C:826-833)
    edit = arm.get('wrong_boundary_edit' if wrong else 'boundary_edit')
    if edit:
        path = os.path.join(case, 'constant', 'polyMesh', 'boundary')
        text = open(path).read()
        edited = edit(text)
        if edited == text:
            print('    %s: the arm\'s boundary edit changed nothing' % name)
            return case, False
        open(path, 'w').write(edited)
    for field, patch, fn in later:
        fields[field]['patches'][patch] = fn(fixtures.face_centres(case, patch))
    for field in sorted({x[0] for x in later}):
        open(os.path.join(case, '0', field), 'w').write(fixtures.field_text(field, fields[field]))
    if fx['fluid'] == 'twoPhase' and not foam(case, 'setFields', log=name + ' setFields'):
        return case, False
    # after setFields too, whose mesh reads fvSchemes
    for f, text in (arm.get('system_late') or {}).items():
        open(os.path.join(case, 'system', f), 'w').write(text)
    return case, True


def stop_said(pattern, m_of, text, of_text, arm, bound):
    """whether brae's log says OpenFOAM's message (a group `value` within the bound of OpenFOAM's), and the figure; with
    the arm's `stop_time`, at OpenFOAM's last `Time =` before it, or before the first (brae's last up to its line's end)"""
    if 'value' in m_of.groupdict():
        v = float(m_of.group('value'))
        hit = next((m for m in re.finditer(pattern, text) if abs(float(m.group('value')) - v) <= bound * abs(v)), None)
        found = (hit.group(0), hit.end()) if hit else None
    else:
        i = text.find(m_of.group(0))
        found = (m_of.group(0), i + len(m_of.group(0))) if i >= 0 else None
    if found is None:
        return False, 'brae stopped on another message'
    said = '"%s" in its log' % found[0]
    if not arm.get('stop_time'):
        return True, said
    t_of = re.findall(r'^Time = (\S+)', of_text[:m_of.start()], re.M)
    eol = text.find('\n', found[1])
    t_br = re.findall(r'(?<![A-Za-z])Time = ([0-9][0-9.eE+-]*)', text[:eol if eol >= 0 else len(text)])
    t_of, t_br = (t_of[-1] if t_of else None), (t_br[-1] if t_br else None)
    where = lambda t: 'at Time = %s' % t if t else 'before the first Time'
    return t_of == t_br, '%s %s, OpenFOAM %s' % (said, where(t_br), where(t_of))


def stop_arm(A, tag, fx, base, arm, spec, steps, write_at, dt, premise_only, bound):
    """an arm on which OpenFOAM stops (rows.arm's `stop`: the regex of OpenFOAM's FatalError message, and what it is):
    PREMISE OpenFOAM stops on the case with that message; GATE brae stops too, with the message OpenFOAM gave (stop_said),
    and the arm fails where brae runs on or stops on another"""
    pattern, what = arm['stop']
    right, m1 = stage(A, 'of', fx, base, arm, spec, steps, write_at, dt)
    say('%s: OpenFOAM meshes the case' % tag, m1)
    if not m1:
        return
    ok_of = foam(right, fx['app'], log=tag + ' OpenFOAM (expected to stop)')
    log_of = os.path.join(right, fx['app'] + '.log')
    of_text = open(log_of, errors='replace').read() if os.path.exists(log_of) else ''
    m_of = re.search(pattern, of_text)
    say('%s: PREMISE OpenFOAM stops: %s' % (tag, what), not ok_of and m_of is not None,
        'MEASURED %s' % (('"%s"' % m_of.group(0)) if m_of else ('it ran to the end' if ok_of else 'another stop')))
    if premise_only or m_of is None:
        return
    ours, m3 = stage(A, 'brae', fx, base, arm, spec, steps, write_at, dt)
    ok_brae = m3 and brae(ours, tag + ' brae (expected to stop)')
    log_br = os.path.join(ours, 'brae.log')
    text = open(log_br, errors='replace').read() if os.path.exists(log_br) else ''
    said, figure = stop_said(pattern, m_of, text, of_text, arm, bound)
    say('%s: GATE brae stops where OpenFOAM stops, with its message' % tag, m3 and not ok_brae and said,
        'MEASURED %s' % ('brae ran to the end' if ok_brae else figure))


def main():
    args = sys.argv[1:]
    premise_only = args[:1] == ['--premise']
    if premise_only:
        args = args[1:]
    if len(args) != 1 or args[0] not in rows.rows():
        print('usage: row_gate.py [--premise] <row id>   (tests/bc_rows/rows.py --list)')
        return 2
    rid = args[0]
    spec = rows.spec(rid)
    if spec.get('point_fields'):
        # the mesh points as a field (point_fields.py), for this row's comparisons only
        import point_fields
        point_fields.install()
    if not premise_only and not os.access(BRAE, os.X_OK):
        print('SKIP: no brae at %s' % BRAE)
        return 77
    if not os.path.exists(OFBASHRC):
        print('SKIP: real OpenFOAM not available')
        return 77
    fx = fixtures.FIXTURES[spec['fixture']]
    steps = int(spec['steps'])
    restart = spec.get('restart')
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    bound = float(spec.get('bound') or BOUND)
    base = fixtures.base_fields(fx)
    # a row's own fields beside the fixture's (the radiation model's G, which it reads MUST_READ)
    base.update(spec.get('fields') or {})
    names = spec.get('compare') or sorted(base.keys())
    keep = os.environ.get('KEEP_W')
    W = keep or tempfile.mkdtemp(prefix='bc_row_')
    if keep:
        shutil.rmtree(W, ignore_errors=True)
        os.makedirs(W)
    print('== bc row %s: %s on fixture %s (%s), %d steps, bound %g%s' % (
        rid, spec['type'], spec['fixture'], fx['app'], steps, bound, ', restart at %d' % restart if restart else ''))
    print('   %s' % spec['doc'])
    global CASE_SOLVER_VAR
    if spec.get('case_solver'):
        CASE_SOLVER_VAR, why = spec['case_solver']
        print('   brae runs under %s=1, a case-solver variable (the user\'s decision D4, 2026-12-14): %s'
              % (CASE_SOLVER_VAR, why))
    if fx['app'] != spec['solver']:
        print('FAIL: the fixture runs %s, the row is %s' % (fx['app'], spec['solver']))
        return 1
    if spec.get('time_pin'):
        if not pin_clock(W):
            print('FAIL: building the time() pin (tests/time_pin.c)')
            return 1
        print('   both codes run with time() pinned at %s (tests/time_pin.c): %s'
              % (PIN_ENV['BRAE_TIME_PIN'], spec['time_pin']))
    write_at = [steps] + ([restart] if restart else [])
    t_end = time_name(fx, steps, dt)
    for arm in spec['arms']:
        tag = arm['name']
        show = lambda es: ' | '.join('%s/%s: %s' % (f, p, 'a profile along the patch' if callable(e) else e)
                                    for f, p, e in es)
        print('-- %s: %s' % (tag, show(arm['edits'])))
        print('   wrong form: %s' % show(arm['wrong']))
        ARM_ENV.clear()
        for k, v in sorted((arm.get('env') or {}).items()):
            ARM_ENV.update({k: v, 'APPTAINERENV_' + k: v, 'SINGULARITYENV_' + k: v})
            print('   environment: %s=%r, for both codes' % (k, v))
        A = os.path.join(W, tag)
        os.makedirs(A, exist_ok=True)
        refused = arm.get('refused')
        under = arm.get('refused_under') or []
        for u in (under if isinstance(under, list) else [under]):
            if os.environ.get(u[0]) in (u[2] if len(u) > 2 else ('1',)):
                refused = u[1]
        if refused:
            # A REFUSAL ARM (`refused`, a regex on brae's log): a setting brae does not honour, which it must refuse at
            # start-up by name rather than run on without it. OpenFOAM's runs, with it and without, are on record in the
            # row's doc; here only brae runs, on the case as OpenFOAM meshed it
            print('   refused: brae must stop and its log match /%s/' % refused)
            if premise_only:
                continue
            ours, m3 = stage(A, 'brae', fx, base, arm, spec, steps, write_at, dt)
            say('%s: OpenFOAM meshes the case' % tag, m3)
            if not m3:
                continue
            ran = brae(ours, tag + ' brae')
            text = open(os.path.join(ours, 'brae.log'), errors='replace').read()
            hit = re.search(refused, text)
            said = hit.group(0)[:300] if hit else ('brae ran to step %d' % steps if ran else 'brae stopped without it')
            say('%s: REFUSAL brae stops and names it' % tag, not ran and hit is not None, said)
            continue
        if arm.get('stop'):
            stop_arm(A, tag, fx, base, arm, spec, steps, write_at, dt, premise_only, bound)
            continue
        right, m1 = stage(A, 'of', fx, base, arm, spec, steps, write_at, dt)
        wrong, m2 = stage(A, 'of_wrong', fx, base, arm, spec, steps, write_at, dt, wrong=True)
        say('%s: OpenFOAM meshes both cases' % tag, m1 and m2)
        if not (m1 and m2):
            continue
        ok_right = foam(right, fx['app'], log=tag + ' OpenFOAM')
        ok_wrong = foam(wrong, fx['app'], log=tag + ' OpenFOAM (wrong form)')
        say('%s: OpenFOAM runs the condition and its wrong form to step %d' % (tag, steps), ok_right and ok_wrong)
        if not (ok_right and ok_wrong):
            continue
        # every field: a condition can act on another field only (alphat's wall value on T, never on alphat inside)
        d_wrong, where_wrong, _ = compare(os.path.join(wrong, t_end), os.path.join(right, t_end), names)
        say('%s: PREMISE the fixture tells the condition from its wrong form (> %g)' % (tag, CONTROL_FACTOR * bound),
            d_wrong > CONTROL_FACTOR * bound, 'MEASURED %.3e (%s)' % (d_wrong, where_wrong))
        if premise_only:
            continue
        ours, m3 = stage(A, 'brae', fx, base, arm, spec, steps, write_at, dt)
        ok_brae = m3 and brae(ours, tag + ' brae', arm.get('brae_first'))
        say('%s: brae runs the case to step %d' % (tag, steps), ok_brae)
        if not ok_brae:
            continue
        d, where, d_patch = compare(os.path.join(ours, t_end), os.path.join(right, t_end), names, arm['patch'])
        say('%s: GATE brae within the bound of OpenFOAM, every field and patch' % tag, d <= bound,
            'MEASURED %.3e (%s)%s' % (d, where, ', on %s %.3e' % (arm['patch'], d_patch) if arm['patch'] else ''))
        if spec.get('balance'):
            # a row's own integral check (tests/radiation/energy_balance.py: the P1 model's absorbed radiation S and the
            # net radiative flux Q through the patches), brae's against OpenFOAM's at the row's bound
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'radiation'))
            import energy_balance
            Sb, Qb, _ = energy_balance.balance(ours, t_end)
            So, Qo, _ = energy_balance.balance(right, t_end)
            dS = abs(Sb - So) / abs(So)
            dQ = abs(Qb - Qo) / abs(Qo)
            say('%s: BALANCE brae\'s absorbed radiation and boundary flux within the bound of OpenFOAM\'s' % tag,
                max(dS, dQ) <= bound, 'MEASURED S %.3e, Q %.3e (OpenFOAM\'s (S - Q)/|S| %.3e)' % (dS, dQ, (So - Qo) / abs(So)))
        dc, wc, _ = compare(os.path.join(ours, t_end), os.path.join(wrong, t_end), names)
        say('%s: CONTROL brae is not the wrong form (> %g from it)' % (tag, CONTROL_FACTOR * bound),
            dc > CONTROL_FACTOR * bound, 'MEASURED %.3e (%s)' % (dc, wc))
        if restart:
            t_mid = time_name(fx, restart, dt)
            of_r = os.path.join(A, 'of_restart')
            br_r = os.path.join(A, 'brae_restart')
            # each code restarts from its OWN write at the restart step: a copy of its case with the later times gone
            for src, dst in ((right, of_r), (ours, br_r)):
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns(t_end, '*.log'))
            mid = os.path.join(br_r, t_mid, arm['field'])
            fb = check_fields.read(mid) if os.path.exists(mid) else None
            say('%s: RESTART brae wrote the field and its patch at step %d' % (tag, restart),
                fb is not None and (arm['patch'] is None or arm['patch'] in fb))
            # an arm's restart_edit edits both writes at the restart step alike; OpenFOAM restarted unedited is its premise
            edit = arm.get('restart_edit')
            of_u = os.path.join(A, 'of_restart_unedited')
            if edit:
                shutil.copytree(right, of_u, ignore=shutil.ignore_patterns(t_end, '*.log'))
                for dst in (of_r, br_r):
                    edit(os.path.join(dst, t_mid))
            ok1 = foam(of_r, fx['app'], log=tag + ' OpenFOAM restart')
            ok2 = brae(br_r, tag + ' brae restart')
            say('%s: RESTART both codes restart from their own write at step %d' % (tag, restart), ok1 and ok2)
            if ok1 and edit:
                ok3 = foam(of_u, fx['app'], log=tag + ' OpenFOAM restart unedited')
                du, wu, _ = compare(os.path.join(of_u, t_end), os.path.join(of_r, t_end), names) if ok3 else (0, '', 0)
                say('%s: RESTART PREMISE the edit moves OpenFOAM\'s restart (> %g)' % (tag, CONTROL_FACTOR * bound),
                    ok3 and du > CONTROL_FACTOR * bound, 'MEASURED %.3e (%s)' % (du, wu))
            if ok1 and ok2:
                dr, wr, _ = compare(os.path.join(br_r, t_end), os.path.join(of_r, t_end), names, arm['patch'])
                say('%s: RESTART brae restarted within the bound of OpenFOAM restarted' % tag, dr <= bound,
                    'MEASURED %.3e (%s)' % (dr, wr))
    print('%s: %d failures' % (rid, failures))
    if not keep:
        shutil.rmtree(W, ignore_errors=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
