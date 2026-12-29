"""A keyword written again, in a re-opened block or by a substitution (unit DICTMERGE). OpenFOAM keeps one entry per
keyword: a block written again merges into the block of that name, recursively, anything else replaces the entry in its
place (dictionary.C:641-670, :806-848); `$name;` reads name's dictionary first and adds its entries that way
(dictionary.C:415-444); and a model's dictionary is a copy, whose patterns are tried last listed first
(dictionary.C:111-125, solution.C:71-78).

  dynamicMeshDict-reopenedBlock  rotatingMotion's omega (Function1New.C:36-150): a block, a value after it, and the
                                 coefficients re-opened with a block again (wrong: omega 0.25, the value); omega a
                                 block re-opened inside the re-opened coefficients, which merges (wrong: omega 0.1)
  turbulenceProperties-reopenedBlock  kOmegaSSTCoeffs' betaStar a block, a value, then a block in the re-opened
                                 coefficients: OpenFOAM stops on a block read as a value (dictionaryEntry.C:70-79);
                                 RAS re-opened, its kOmegaSSTCoeffs merging (wrong: no betaStar 0.1)
  turbulenceProperties-dollarMerge  `$extra;` where extra writes kOmegaSSTCoeffs as a value and then as a block, which
                                 merges into the block already there (wrong: no betaStar 0.1)
  fvSolution-dollarMerge         simpleFoam: `$more;` in relaxationFactors where more writes equations as a value and
                                 then as a block, k 0.7 merged in (wrong: k 0.9)
  fvSolution-patternRepeat       simpleFoam: `".*" 0.5; "U.*" 0.7; ".*" 0.9;`, and ".*" 0.9 in a re-opened block:
                                 U 0.7, the replaced ".*" keeping its place (wrong: U 0.9)
  turbulenceProperties-repeatOrder  `"betaSta." 0.1; "betaS.*" 0.08; "betaSta." 0.11;` (betaStar 0.08; wrong: 0.11);
                                 `betaStar 0.1; betaStar 0.08;` re-opened with 0.11 (betaStar 0.11; wrong: 0.08)

The controls: BRAE_CONTROL_DICT_MERGE_SHALLOW=1 merges a re-opened block one level deep and keeps a value a merged block
meets (the reopenedBlock rows go red); BRAE_CONTROL_DICT_SPLICE_RAW=1 splices `$name;` as written (the dollarMerge rows);
BRAE_CONTROL_DICT_REPEAT_APPENDED=1 appends a repeated value and moves a replaced pattern last (patternRepeat,
repeatOrder).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictget
import rows_dictorder

L = fixtures.L
H = fixtures.H

AT = 'origin (%r %r 0); axis (0 0 1);' % (L / 2, H / 2)


def motion_twice(first, second):
    """constant/dynamicMeshDict: rows_dictget.rotating with rotatingMotionCoeffs written twice"""
    return fixtures.header('dictionary', 'dynamicMeshDict') + """
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone channel;
solidBodyMotionFunction rotatingMotion;
rotatingMotionCoeffs
{
%s
}
rotatingMotionCoeffs
{
%s
}
""" % (first, second)


def b_motion_reopened(fx, base):
    """rotatingMotionCoeffs re-opened: omega's block replaces the value written after the first block's omega, and a
    re-opened omega block merges into the one before. Wrong: the earlier omega"""
    cases = (('valueThenBlock', AT + ' omega { type constant; value 0.1; } omega 0.25;', 'omega { type constant; value 0.5; }',
              0.25),
             ('nestedBlock', AT + ' omega { type constant; value 0.1; }', 'omega { value 0.5; }', 0.1))
    arms = []
    for name, first, second, wrong in cases:
        a = rows.arm(name, 'U', None, [], [])
        a['constant'] = {'dynamicMeshDict': motion_twice(first, second)}
        a['wrong_constant'] = {'dynamicMeshDict': rows_dictorder.motion_file(AT + ' omega %r;' % wrong)}
        arms.append(a)
    _, extra = rows_dictget.b_omega(fx, base)
    return arms, extra


def turbulence(fx, coeffs, top='', again=''):
    return fixtures.header('dictionary', 'turbulenceProperties') + top + (
        'simulationType RAS;\nRAS { RASModel %s; turbulence on; printCoeffs off; %s}\n%s' % (fx['closure'], coeffs,
                                                                                            again))


def b_turbulence_reopened(fx, base):
    """betaStar a block in the re-opened coefficients after a value, where OpenFOAM stops; RAS re-opened with
    kOmegaSSTCoeffs again, which merges. Wrong: no betaStar 0.1"""
    s = rows.arm('valueThenBlock', 'k', None, [], [])
    s['constant'] = {'turbulenceProperties': turbulence(
        fx, 'kOmegaSSTCoeffs { betaStar { unused 1; } betaStar 0.1; } kOmegaSSTCoeffs { betaStar { unused 2; } } ')}
    s['stop'] = (rows_dictget.STOP, 'a value read from a block stops OpenFOAM (dictionaryEntry.C:70-79)')
    a = rows.arm('nestedBlock', 'k', None, [], [])
    a['constant'] = {'turbulenceProperties': turbulence(fx, 'kOmegaSSTCoeffs { betaStar 0.1; } ',
                                                         again='RAS { kOmegaSSTCoeffs { a1 0.31; } }\n')}
    a['wrong_constant'] = {'turbulenceProperties': turbulence(fx, 'kOmegaSSTCoeffs { a1 0.31; } ')}
    return [s, a]


def b_turbulence_dollar(fx, base):
    """`$extra;` adds extra's entries as read: kOmegaSSTCoeffs the block, merged. Wrong: no betaStar 0.1"""
    a = rows.arm('valueThenBlock', 'k', None, [], [])
    a['constant'] = {'turbulenceProperties': turbulence(
        fx, 'kOmegaSSTCoeffs { betaStar 0.1; } $extra; ', 'extra { kOmegaSSTCoeffs 5; kOmegaSSTCoeffs { a1 0.31; } }\n')}
    a['wrong_constant'] = {'turbulenceProperties': turbulence(fx, 'kOmegaSSTCoeffs { a1 0.31; } ')}
    return [a]


def b_solution_dollar(fx, base):
    """`$more;` in relaxationFactors adds more's equations block, merged into the one there. Wrong: k 0.9"""
    v = rows_dictget.solution(fx)
    line = rows_dictget.relax_line(v)
    right = ('more { equations 5; equations { k 0.7; } }\n'
             'relaxationFactors { equations { U 0.9; ".*" 0.9; } $more; }')
    return [rows_dictget.system_arm('valueThenBlock', 'k', {'fvSolution': v.replace(line, right)},
                                    {'fvSolution': v.replace(line, 'relaxationFactors { equations { U 0.9; ".*" 0.9; } }')})]


def b_solution_pattern(fx, base):
    """a pattern written again keeps its first place, and the copy tries the last listed first. Wrong: U 0.9"""
    v = rows_dictget.solution(fx)
    line = rows_dictget.relax_line(v)
    wrong = {'fvSolution': v.replace(line, 'relaxationFactors { equations { ".*" 0.9; } }')}
    cases = (('inBlock', 'relaxationFactors { equations { ".*" 0.5; "U.*" 0.7; ".*" 0.9; } }'),
             ('reopened', 'relaxationFactors { equations { ".*" 0.5; "U.*" 0.7; } }\n'
                          'relaxationFactors { equations { ".*" 0.9; } }'))
    return [rows_dictget.system_arm(name, 'U', {'fvSolution': v.replace(line, right)}, wrong) for name, right in cases]


def b_turbulence_repeat(fx, base):
    """a pattern written again keeps its first place; a value written twice is one entry, which the re-opened block
    replaces. Wrong: the other betaStar"""
    arms = []
    for name, coeffs, wrong in (('patternRepeat', 'kOmegaSSTCoeffs { "betaSta." 0.1; "betaS.*" 0.08; "betaSta." 0.11; } ',
                                 0.11),
                                ('duplicateMerge', 'kOmegaSSTCoeffs { betaStar 0.1; betaStar 0.08; } '
                                                   'kOmegaSSTCoeffs { betaStar 0.11; } ', 0.08)):
        a = rows.arm(name, 'k', None, [], [])
        a['constant'] = {'turbulenceProperties': turbulence(fx, coeffs)}
        a['wrong_constant'] = {'turbulenceProperties': turbulence(fx, 'kOmegaSSTCoeffs { betaStar %r; } ' % wrong)}
        arms.append(a)
    return arms


TYPES = {
    'dynamicMeshDict-reopenedBlock': ('lam', b_motion_reopened, 'pimpleFoam', False),
    'turbulenceProperties-reopenedBlock': ('ras', b_turbulence_reopened, 'simpleFoam', False),
    'turbulenceProperties-dollarMerge': ('ras', b_turbulence_dollar, 'simpleFoam', False),
    'fvSolution-dollarMerge': ('ras', b_solution_dollar, 'simpleFoam', False),
    'fvSolution-patternRepeat': ('ras', b_solution_pattern, 'simpleFoam', False),
    'turbulenceProperties-repeatOrder': ('ras', b_turbulence_repeat, 'simpleFoam', False),
}
