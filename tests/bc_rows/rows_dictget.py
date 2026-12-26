"""Values written as dictionaries (unit DICTGET). OpenFOAM's lookup finds a keyword's block as it finds its value, a
literal keyword first, else the last pattern that matches (dictionarySearch.C:264-299); a value read from a block stops
it with "Attempt to return stream of primitives from a dictionary entry" (dictionaryEntry.C:70-79), and where the value
is a Function1 the block is its dictionary form (Function1New.C:36-149). brae's value lookup saw values only, so a block
read as absent and the reader's default ran.

  controlDict-blockValue    endTime written `endTime { value 20; }`, after meshing (blockMesh reads endTime too):
                            OpenFOAM stops (TimeIO.C:340-355), and brae must stop with its message
  fvSolution-blockValue     nNonOrth: SIMPLE's (PIMPLE's) nNonOrthogonalCorrectors, consistent: its consistent, written
                            as a block: OpenFOAM stops (solutionControl.C:46-58), and brae must stop with its message
  fvSolution-relaxationFunction1  a relaxation factor written as a Function1 dictionary, `{ type constant; value v; }`,
                            which OpenFOAM evaluates at each relax() (solution.C:337-418). simpleFoam: equation, U 0.5
                            beside ".*" 0.9; field, fields' p 0.7; default, equations' default 0.5 beside U 0.9. Wrong:
                            the block unread (U 0.9; no p relaxation; k and omega unrelaxed). pimpleFoam: final, UFinal
                            0.7 beside ".*" 1; default, equations' default 0.7 alone. Wrong: the block unread (UFinal 1;
                            nothing relaxed). rhoSimpleFoam: equation, U 0.5; energy, e 0.5; field, p 0.5. Wrong: the
                            fixture's U 0.7, e 0.7, p 0.3. Refused by name (simpleFoam): table, U a table of time, which
                            OpenFOAM evaluates at each relax() and brae reads once
  dynamicMeshDict-omegaFunction1  rotatingMotion's omega, a Function1 of time integrated over time (rotatingMotion.C:58-72),
                            the whole channel turning about its centre: number, `omega 0.25;` (a guard); dictionary,
                            `omega { type constant; value 0.25; }`; table, `omega table ((0 0.1) (1 5));`.
                            Wrong: omega 0 (number, dictionary), the table's start value 0.1 as a constant (table)

The controls: BRAE_CONTROL_DICT_BLOCK_VALUE_ABSENT=1 reads a value written as a block as absent, and the blockValue rows
run on; BRAE_CONTROL_RELAX_BLOCK_UNREAD=1 leaves a relaxation factor written as a block unfound, and the
relaxationFunction1 rows go red; BRAE_CONTROL_MOTION_OMEGA_SCALAR=1 reads omega as the last token of a value, and the
omegaFunction1 dictionary and table arms go red.
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows

L = fixtures.L
H = fixtures.H

STOP = r'Attempt to return stream of primitives from a dictionary entry'


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_dictget: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def solution(fx):
    return fixtures.solution(fx, None)


def stop_arm(name, field, system=None, late=None):
    a = rows.arm(name, field, None, [], [])
    if system:
        a['system'] = system
    if late:
        a['system_late'] = late
    a['stop'] = (STOP, 'a value read from a block stops OpenFOAM (dictionaryEntry.C:70-79)')
    return a


def system_arm(name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['system'] = right
    a['wrong_system'] = wrong
    return a


def b_control_block(fx, base):
    """endTime written as a block, after meshing: OpenFOAM stops (TimeIO.C:340-355, dictionaryEntry.C:70-79)"""
    c = fixtures.control_dict(fx, 20, [20], fixtures.time_step(fx))
    return [stop_arm('endTime', 'U', late={'controlDict': one(c, 'endTime 20;\n', 'endTime { value 20; }\n')})]


def b_solution_block(fx, base):
    """nNonOrthogonalCorrectors and consistent written as blocks in SIMPLE (PIMPLE): OpenFOAM stops
    (solutionControl.C:46-58, dictionaryEntry.C:70-79)"""
    v = solution(fx)
    n = one(v, 'nNonOrthogonalCorrectors 0; ', 'nNonOrthogonalCorrectors { value 0; } ')
    if fx['transient']:
        c = one(v, 'PIMPLE { ', 'PIMPLE { consistent { value yes; } ')
    else:
        c = one(v, 'consistent yes; ', 'consistent { value yes; } ')
    return [stop_arm('nNonOrth', 'p', system={'fvSolution': n}), stop_arm('consistent', 'p', system={'fvSolution': c})]


def relax_line(v):
    line = [l for l in v.splitlines() if l.startswith('relaxationFactors')]
    if len(line) != 1:
        raise SystemExit('rows_dictget: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % len(line))
    return line[0]


def constant_block(value):
    return '{ type constant; value %s; }' % value


def b_relaxation(fx, base):
    """relaxation factors written as Function1 dictionaries (solution.C:337-418, Function1New.C:36-149). Wrong: the
    block unread"""
    v = solution(fx)
    line = relax_line(v)
    at = lambda text: {'fvSolution': v.replace(line, text)}
    if fx['app'] == 'simpleFoam':
        arms = [system_arm('equation', 'U', at('relaxationFactors { equations { U %s ".*" 0.9; } }' % constant_block(0.5)),
                           at(line)),
                system_arm('field', 'p',
                           at('relaxationFactors { fields { p %s } equations { U 0.9; ".*" 0.9; } }' % constant_block(0.7)),
                           at(line)),
                system_arm('default', 'k', at('relaxationFactors { equations { U 0.9; default %s } }' % constant_block(0.5)),
                           at('relaxationFactors { equations { U 0.9; } }'))]
        a = rows.arm('table', 'U', None, [], [])
        a['system'] = at('relaxationFactors { equations { U { type table; values ((0 0.5) (100 0.9)); } ".*" 0.9; } }')
        a['refused'] = r'`U` is not a constant factor but the Function1 `table`'
        arms.append(a)
        return arms
    if fx['app'] == 'pimpleFoam':
        return [system_arm('final', 'U', at('relaxationFactors { equations { UFinal %s ".*" 1; } }' % constant_block(0.7)),
                           at(line)),
                system_arm('default', 'U', at('relaxationFactors { equations { default %s } }' % constant_block(0.7)),
                           at('relaxationFactors { equations { } }'))]
    eq = 'relaxationFactors { fields { p %s rho 1; } equations { U %s e %s ".*" 0.7; } }'
    return [system_arm('equation', 'U', at(eq % ('0.3;', constant_block(0.5), '0.7;')), at(line)),
            system_arm('energy', 'e', at(eq % ('0.3;', '0.7;', constant_block(0.5))), at(line)),
            system_arm('field', 'p', at(eq % (constant_block(0.5), '0.7;', '0.7;')), at(line))]


def zone_topo_set():
    """one cell zone holding the whole channel"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name channel; type cellSet; action new; source boxToCell; box (-1 -1 -1) (%r 1 1); }
    { name channel; type cellZoneSet; action new; source setToCellZone; set channel; }
);
""" % (L + 1)


def rotating(omega):
    """constant/dynamicMeshDict: the channel's zone turning about its centre, rotatingMotion's omega as given"""
    return fixtures.header('dictionary', 'dynamicMeshDict') + """
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone channel;
solidBodyMotionFunction rotatingMotion;
rotatingMotionCoeffs
{
    origin (%r %r 0);
    axis (0 0 1);
    omega %s;
}
""" % (L / 2, H / 2, omega)


def b_omega(fx, base):
    """rotatingMotion's omega as a number, a Function1 dictionary and a table (rotatingMotion.C:58-72: the angle is
    omega's integral from 0 to t). Wrong: omega 0, and for the table its start value as a constant"""
    arms = []
    for name, right, wrong in (('number', '0.25;', '0;'),
                               ('dictionary', '{ type constant; value 0.25; }', '0;'),
                               ('table', 'table ((0 0.1) (1 5));', '0.1;')):
        a = rows.arm(name, 'U', None, [], [])
        a['constant'] = {'dynamicMeshDict': rotating(right)}
        a['wrong_constant'] = {'dynamicMeshDict': rotating(wrong)}
        arms.append(a)
    names = sorted(base.keys())
    # correctPhi defaults to mesh.dynamic() (createDyMControls.H), so pcorr is solved
    solve = ('solvers\n{\n    "pcorr.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }\n'
             '}\n')
    return arms, {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': zone_topo_set()}, 'solution': solve,
                  'compare': names + ['meshPhi', 'polyMesh/points'], 'point_fields': True}


TYPES = {
    'controlDict-blockValue': ('any', b_control_block, 'simpleFoam', False),
    'fvSolution-blockValue': ('any', b_solution_block, 'simpleFoam pimpleFoam', False),
    'fvSolution-relaxationFunction1': ('any', b_relaxation, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'dynamicMeshDict-omegaFunction1': ('lam', b_omega, 'pimpleFoam', False),
}
