"""A keyword written both as a value and as a block (unit DICTORDER). OpenFOAM keeps one entry per keyword, the one
written last: two blocks merge, anything else replaces (dictionary.C:641-670), and a replacing pattern is tried first
(dictionarySearch.C:264-299). brae kept values and blocks apart and took the block, or refused the keyword.

  dynamicMeshDict-omegaOrder     rotatingMotion's omega (Function1New.C:36-150) as `omega { constant 0.1 } omega 0.25`,
                                 as `omega 0.1; omega { constant 0.25 }`, and as `$base; omega 0.25` where base holds the
                                 block. Wrong: the other one
  uniformFixedValue-function1Order  p's outlet uniformValue (PatchFunction1New.C) as a constant-level sine block then a
                                 sine word with its Coeffs, and the reverse. Wrong: the level
  turbulenceProperties-coeffOrder  kOmegaSSTCoeffs' betaStar as `betaStar { unused 1; } betaStar 0.1;` (wrong: no
                                 betaStar); the reverse, where OpenFOAM stops on a block read as a value; F3's literal
                                 lookup (Switch.C:174-182) beside `"F.*" on;`, with betaStar 0.1 (wrong: no betaStar)
  fvSolution-relaxationOrder     simpleFoam: `"U.*" { constant 0.5 } ".*" 0.9` (U 0.9), `".*" 0.9; "U.*" { constant
                                 0.5 }` (U 0.5), `".*" 0.9; ".*Final" { constant 1 }` and `".*Final"` a table, which
                                 SIMPLE never asks for (fvMatrix.C:1250-1263). pimpleFoam: UFinal from a block written
                                 after ".*", and ".*" written after it. Wrong: the other one
  fvOptions-function1Dicts       vectorSemiImplicitSource's U as `{ explicit ..; implicit ..; }` (SemiImplicitSource.C:
                                 91-166) and as its tuple; actuationDiskSource's diskDir as a Function1 block
                                 (actuationDiskSource.C:213). Wrong: no source; diskDir (1 0 0)

The controls: BRAE_CONTROL_DICT_ORDER_UNREAD=1 reads a value and a block of one name as before (the order rows go red);
BRAE_CONTROL_RELAX_FINAL_SIMPLE=1 looks a <field>Final factor up under SIMPLE (the table arm is refused);
BRAE_CONTROL_SWITCH_PATTERN_KEYS=1 lets a pattern answer F3 (refused); BRAE_CONTROL_FVOPTIONS_FUNCTION1_UNREAD=1 reads
fvOptions rates and diskDir as values (refused).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictget
import rows_dictswitch
import rows_smisc

L = fixtures.L
H = fixtures.H
D = fixtures.D


def motion_file(body, before=''):
    """constant/dynamicMeshDict: rows_dictget.rotating with the coeffs' body as given"""
    return fixtures.header('dictionary', 'dynamicMeshDict') + """
%s
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone channel;
solidBodyMotionFunction rotatingMotion;
rotatingMotionCoeffs
{
%s
}
""" % (before, body)


def b_motion_order(fx, base):
    """omega written as a value and as a block, in both orders and through a substitution. Wrong: the other one"""
    at = 'origin (%r %r 0); axis (0 0 1);' % (L / 2, H / 2)
    cases = (('blockThenValue', at + ' omega { type constant; value 0.1; } omega 0.25;', '', 0.1),
             ('valueThenBlock', at + ' omega 0.1; omega { type constant; value 0.25; }', '', 0.1),
             ('dollarBase', '$base; omega 0.25;', 'base { %s omega { type constant; value 0.1; } }' % at, 0.1))
    arms = []
    for name, body, before, wrong in cases:
        a = rows.arm(name, 'U', None, [], [])
        a['constant'] = {'dynamicMeshDict': motion_file(body, before)}
        a['wrong_constant'] = {'dynamicMeshDict': motion_file(at + ' omega %r;' % wrong)}
        arms.append(a)
    _, extra = rows_dictget.b_omega(fx, base)
    return arms, extra


def b_ufv_order(fx, base):
    """p's outlet uniformValue a sine block and a sine word, in both orders. Wrong: the level"""
    te = rows_smisc.t_end(fx)
    amp = 0.1 * rows.u_speed(fx) ** 2
    coeffs = 'frequency %r; amplitude %%r; scale 1; level 0; t0 %r;' % (1.5 / te, 0.1 * te)
    block = 'uniformValue { type sine; %s }' % (coeffs % 0.0)
    word = 'uniformValue sine; uniformValueCoeffs { %s }' % (coeffs % amp)
    wrong = [('p', 'outlet', 'type uniformFixedValue; uniformValue constant 0;')]
    block_late = 'uniformValue sine; uniformValueCoeffs { %s } uniformValue { type sine; %s }' % (
        coeffs % 0.0, coeffs % amp)
    return [rows.arm('blockThenValue', 'p', 'outlet', [('p', 'outlet', 'type uniformFixedValue; %s %s' % (block, word))],
                     wrong),
            rows.arm('valueThenBlock', 'p', 'outlet', [('p', 'outlet', 'type uniformFixedValue; %s' % block_late)],
                     wrong)]


def b_coeff_order(fx, base):
    """betaStar written as a block and as a value, in both orders; F3 beside a pattern. Wrong: no betaStar"""
    turb = lambda coeffs: {'turbulenceProperties': rows_dictswitch.turbulence(fx, 'on', 'kOmegaSSTCoeffs { %s } '
                                                                              % coeffs)}
    a = rows.arm('blockThenValue', 'k', None, [], [])
    a['constant'] = turb('betaStar { unused 1; } betaStar 0.1;')
    a['wrong_constant'] = {'turbulenceProperties': rows_dictswitch.turbulence(fx, 'on')}
    s = rows.arm('valueThenBlock', 'k', None, [], [])
    s['constant'] = turb('betaStar 0.1; betaStar { unused 1; }')
    s['stop'] = (rows_dictget.STOP, 'a value read from a block stops OpenFOAM (dictionaryEntry.C:70-79)')
    f = rows.arm('F3pattern', 'k', None, [], [])
    f['constant'] = turb('"F.*" on; betaStar 0.1;')
    f['wrong_constant'] = {'turbulenceProperties': rows_dictswitch.turbulence(fx, 'on')}
    return [a, s, f]


def b_relax_order(fx, base):
    """relaxation factors written as values and blocks, in both orders. Wrong: the other one"""
    v = rows_dictget.solution(fx)
    line = rows_dictget.relax_line(v)
    at = lambda eq: {'fvSolution': v.replace(line, 'relaxationFactors { equations { %s } }' % eq)}
    block = rows_dictget.constant_block
    if fx['app'] == 'simpleFoam':
        cases = (('blockThenPattern', '"U.*" %s ".*" 0.9;' % block(0.5), 'U 0.5; ".*" 0.9;'),
                 ('patternThenBlock', '".*" 0.9; "U.*" %s' % block(0.5), '".*" 0.9;'),
                 ('finalBlock', '".*" 0.9; ".*Final" %s' % block(1), 'U 1; ".*" 0.9;'),
                 ('finalTable', '".*" 0.9; ".*Final" { type table; values ((0 1) (100 1)); }', 'U 1; ".*" 0.9;'))
    else:
        cases = (('finalBlockLast', '".*" 0.9; ".*Final" %s' % block(0.7), '".*" 0.9;'),
                 ('patternLast', '".*Final" %s ".*" 0.9;' % block(0.7), 'UFinal 0.7; ".*" 0.9;'))
    arms = []
    for name, right, wrong in cases:
        arms.append(rows_dictget.system_arm(name, 'U', at(right), at(wrong)))
    return arms


def disk_topo_set():
    """a cell set and zone, `disk`, across the channel at its middle"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name disk; type cellSet; action new; source boxToCell; box (%r -1 -1) (%r 1 1); }
    { name disk; type cellZoneSet; action new; source setToCellZone; set disk; }
);
""" % (L / 2 - 0.1, L / 2 + 0.1)


def options(body):
    return {'fvOptions': fixtures.header('dictionary', 'fvOptions') + body + '\n'}


def b_fvoptions(fx, base):
    """a momentum source's U and a disk's diskDir written as Function1 dictionaries. Wrong: no source; diskDir (1 0 0)"""
    u = rows.u_speed(fx)
    rate = 0.5 * u * u / L
    semi = ('momentum { type vectorSemiImplicitSource; selectionMode all; volumeMode specific; sources { U %s } }')
    none = options(semi % '((0 0 0) 0);')
    arms = []
    for name, src in (('semiDict', '{ explicit (%r 0 0); implicit %r; }' % (rate, -0.1 * u / L)),
                      ('semiTuple', '((%r 0 0) %r);' % (rate, -0.1 * u / L))):
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = options(semi % src)
        a['wrong_system'] = none
        arms.append(a)
    if fx['app'] == 'simpleFoam':
        disk = ('turbine { type actuationDiskSource; variant Froude; selectionMode cellSet; cellSet disk; diskArea %r; '
                'diskDir %s; Cp 0.386; Ct 0.58; monitorMethod points; monitorCoeffs { points ((%r %r %r)); } }')
        at = lambda d: options(disk % (H * D, d, L / 4, H / 2, D / 2))
        a = rows.arm('diskDirDict', 'U', None, [], [])
        a['system'] = at('{ type constant; value (0.8 0.6 0); }')
        a['wrong_system'] = at('(1 0 0)')
        arms.append(a)
    return arms, {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': disk_topo_set()}}


TYPES = {
    'dynamicMeshDict-omegaOrder': ('lam', b_motion_order, 'pimpleFoam', False),
    'uniformFixedValue-function1Order': ('any', b_ufv_order, 'pimpleFoam', False),
    'turbulenceProperties-coeffOrder': ('ras', b_coeff_order, 'simpleFoam', False),
    'fvSolution-relaxationOrder': ('any', b_relax_order, 'simpleFoam pimpleFoam', False),
    'fvOptions-function1Dicts': ('any', b_fvoptions, 'simpleFoam pimpleFoam', False),
}
