"""Switches written in Switch's other words (unit DICTSWITCH). OpenFOAM reads a bool or a Switch entry through
Switch::parse (bool.C:53-57, Switch.C:87-140): true, yes, on, any, y, t and 1 are on; false, no, off, none, n, f and 0
are off; a label is bool(label) (Switch.C:223-241); any other word, and a block, stop it. brae compared some of these
entries against a few of the words by hand, so the others read as the default.

  fvSolution-switchWords    pimpleFoam: PIMPLE's finalOnLastPimpleIterOnly (pimpleControl.C:53-54) written `y` and
                            `any`, over two outer correctors with p's own entry unsolved, so only pFinal solves p
                            and only where finalInnerIter() holds (pimpleControlI.H:98-112). Wrong: the switch
                            absent. Written as a block, OpenFOAM stops (dictionaryEntry.C:70-79) and brae must stop
                            with its message. rhoSimpleFoam: SIMPLE's consistent written `true` and `on`, its
                            transonic `true` (solutionControl.C:50-51). Wrong: the fixture's `no`
  turbulenceProperties-switchWords  RAS's turbulence (RASModel.C:70) written `none`, `f` and `false`, which freeze the
                            model after validate(), and `off` beside them. Wrong: `on`
  kOmegaSST-switchWords     F3 written `y` in kOmegaSSTCoeffs (kOmegaSSTBase.C:372-379): refused by name, as `F3 true`
                            is, by interFoam's reader and rhoCentralFoam's closure
  SpalartAllmaras-switchWords  ft2 written `y` in SpalartAllmarasCoeffs (SpalartAllmarasBase.C:288-295): refused by
                            name, as `ft2 true` is
  controlDict-blockDeltaT   rhoSimpleFoam's deltaT written as a block, after meshing: OpenFOAM stops (TimeIO.C:274),
                            and brae must stop with its message

The control: BRAE_CONTROL_SWITCH_WORDS_HAND=1 compares these switches against the few words by hand again, and the
switchWords rows go red.
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_norm

STOP = r'Attempt to return stream of primitives from a dictionary entry'
PIMPLE_ONE = 'PIMPLE { nOuterCorrectors 1;'
# p's own entry at a tolerance its scaled initial residual (at most 1) is always under: no iteration at any solve
UNSOLVED = 'solver GAMG; smoother GaussSeidel; tolerance 10; relTol 0; maxIter 1000;'


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_dictswitch: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def system_arm(name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['system'] = {'fvSolution': right}
    a['wrong_system'] = {'fvSolution': wrong}
    return a


def final_case(fx, entry):
    """two outer correctors, `entry` in PIMPLE, and p's own entry unsolved beside the fixture's pattern for pFinal"""
    v = one(fixtures.solution(fx, None), PIMPLE_ONE, 'PIMPLE { nOuterCorrectors 2; %s' % entry)
    return rows_norm.add_entries(v, [('p', UNSOLVED)])


def b_solution_switch(fx, base):
    """PIMPLE's finalOnLastPimpleIterOnly, SIMPLE's consistent and transonic, in Switch's other words. Wrong: off"""
    if fx['app'] == 'pimpleFoam':
        arms = [system_arm('finalOnLast_' + w, 'p', final_case(fx, 'finalOnLastPimpleIterOnly %s; ' % w),
                           final_case(fx, '')) for w in ('y', 'any')]
        a = rows.arm('finalOnLast_block', 'p', None, [], [])
        a['system'] = {'fvSolution': final_case(fx, 'finalOnLastPimpleIterOnly { value yes; } ')}
        a['stop'] = (STOP, 'a value read from a block stops OpenFOAM (dictionaryEntry.C:70-79)')
        return arms + [a]
    v = fixtures.solution(fx, None)
    return [system_arm('consistent_true', 'p', one(v, 'consistent no;', 'consistent true;'), v),
            system_arm('consistent_on', 'p', one(v, 'consistent no;', 'consistent on;'), v),
            system_arm('transonic_true', 'p', one(v, 'transonic no;', 'transonic true;'), v)]


def turbulence(fx, word, coeffs=''):
    return fixtures.header('dictionary', 'turbulenceProperties') + (
        'simulationType RAS;\nRAS { RASModel %s; turbulence %s; printCoeffs off; %s}\n' % (fx['closure'], word, coeffs))


def b_turbulence_switch(fx, base):
    """RAS's turbulence written `none`, `f`, `false` and `off`, each freezing the model. Wrong: `on`"""
    arms = []
    for w in ('none', 'f', 'false', 'off'):
        a = rows.arm('turbulence_' + w, 'nut', None, [], [])
        a['constant'] = {'turbulenceProperties': turbulence(fx, w)}
        a['wrong_constant'] = {'turbulenceProperties': turbulence(fx, 'on')}
        arms.append(a)
    return arms


# interFoam's reader (inter_turbulence_cpp.cu) and rhoCentralFoam's closure (kOmegaSST.cu), as rows_sstswitch.py has them
F3_SAID = {'interFoam': r'sets `F3 yes`\. kOmegaSSTBase multiplies F23 by F3',
           'rhoCentralFoam': r'the F3 near-wall switch is set\. kOmegaSSTBase multiplies F23 by F3'}


def b_sst_switch(fx, base):
    """F3 written `y`: refused by name"""
    a = rows.arm('F3_y', 'nut', None, [], [])
    a['constant'] = {'turbulenceProperties': turbulence(fx, 'on', 'kOmegaSSTCoeffs { F3 y; } ')}
    a['refused'] = F3_SAID[fx['app']]
    return [a]


def b_sa_switch(fx, base):
    """ft2 written `y`: refused by name"""
    a = rows.arm('ft2_y', 'nuTilda', None, list(rows_norm.SA_WALLS), [])
    a['constant'] = {'turbulenceProperties': fixtures.header('dictionary', 'turbulenceProperties') + (
        'simulationType RAS;\nRAS { RASModel SpalartAllmaras; turbulence on; printCoeffs off; '
        'SpalartAllmarasCoeffs { ft2 y; } }\n')}
    a['refused'] = r'SpalartAllmarasCoeffs ft2 is on; the ft2 laminar-suppression term'
    return [a], rows_norm.sa_extra(fx)


def b_block_delta_t(fx, base):
    """deltaT written as a block, after meshing: OpenFOAM stops (TimeIO.C:274, dictionaryEntry.C:70-79)"""
    c = fixtures.control_dict(fx, 20, [20], fixtures.time_step(fx))
    a = rows.arm('deltaT', 'U', None, [], [])
    a['system_late'] = {'controlDict': one(c, 'deltaT 1;\n', 'deltaT { value 1; }\n')}
    a['stop'] = (STOP, 'a value read from a block stops OpenFOAM (dictionaryEntry.C:70-79)')
    return [a]


TYPES = {
    'fvSolution-switchWords': ('any', b_solution_switch, 'pimpleFoam rhoSimpleFoam', False),
    'turbulenceProperties-switchWords': ('ras', b_turbulence_switch, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'kOmegaSST-switchWords': ('ras', b_sst_switch, 'interFoam rhoCentralFoam', False),
    'SpalartAllmaras-switchWords': ('ras', b_sa_switch, 'simpleFoam pimpleFoam', False),
    'controlDict-blockDeltaT': ('any', b_block_delta_t, 'rhoSimpleFoam', False),
}
