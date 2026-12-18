"""The sixDoF point conditions (Phase 3, the user's decision D2 of 2026-12-18): sixDoFRigidBodyDisplacement and
uncoupledSixDoFRigidBodyDisplacement on pimpleFoam, interFoam and rhoCentralFoam. rows.py reads TYPES here (unit_types).

A sixDoF point condition IS a rigid body: its patch's points move as the body that sixDoFRigidBodyMotion integrates, from
the fluid's force and moment on the patch (the coupled condition, sixDoFRigidBodyDisplacementPointPatchVectorField.C:
186-245, a forces function object about the body's centre of rotation) or from gravity alone (the uncoupled one,
uncoupledSixDoFRigidBodyDisplacementPointPatchVectorField.C:150-180, the registry's g or zero). It runs under
displacementLaplacian (fixedValuePointPatchField: the cell field's patch is cellMotion), and it writes the body -- its
state, its coefficients, its restraints and constraints -- in its own entry (.C:250-262), which a restart reads back.

The fixtures are rows_point.py's: interFoam's tank, whose INLET is the body (a paddle sliding along x, or turning about
its centre), and pimpleFoam's and rhoCentralFoam's channel, whose TOP wall is the body (lifting along y, or turning about
z); the other walls fixed, the inlet and outlet (or the tank's walls) zeroGradient so their points slide, the motion
spread by displacementLaplacian with diffusivity inverseDistance (<body patch>), solved as tight as the flow.

Every arm compares the flow, meshPhi, pointDisplacement (whose body patch carries the body's state), cellDisplacement and
the moved points; the restart arm restarts each code from its own write half way, where the condition reads its own
written entries: centreOfRotation and the state, initialCentreOfMass and initialOrientation (which differ from the
current then: the variant `differs from current (restart)`), and initialPoints (`present (restart)`).

THE VARIANT LINES (phase3_bc_variants.csv, one group, `coefficient / mode`), one arm each where the line changes what the
body does, the wrong form the nearest misreading of that line (the user's decision D5, 2026-12-14):
  Newmark, symplectic, CrankNicolson             arms newmark, symplectic, crankNicolson (wrong: another solver)
  linearSpring, linearDamper                     arm newmark, arm damper (wrong: the restraint dropped)
  linearSpringDamper                             the row uncoupledSixDoFRigidBodyDisplacement-linearSpringDamper, no
                                                 restart (OpenFOAM's own stops: its write omits `anchor`) (wrong: dropped)
  softWall                                       arm softWall, the wall's normal against the body's motion so it is in
                                                 contact from the first update (softWall.C: d < 0) (wrong: dropped)
  sphericalAngularSpring, sphericalAngularDamper arm turning (wrong: the spring dropped), arm turningDamped
  linearAxialAngularSpring, tabulatedAxial...    arms axialSprings, tabulated (wrong: the spring dropped)
  constraints line, orientation / plane / point, axis   every arm holds the body by them; arm plane (wrong: the
                                                 plane's normal turned, so the body leaves it)
  centreOfRotation != centreOfMass               arm turning (wrong: the centre of rotation at the centre of mass)
  non-zero initial state                         every arm starts moving (velocity or angular momentum)
  accelerationRelaxation, accelerationDamping    arm relaxation (wrong: both at their default 1)
  updateConstraints true                         NO ARM: OpenFOAM recomputes the same tensors from the same
                                                 constraints at every update (sixDoFRigidBodyMotion.C:310-332 against
                                                 the construction's, :230-277), so no run can see the line
  initialCentreOfMass/initialOrientation, initialPoints   every arm's restart
The coupled condition has one arm per fixture (the body under the fluid's load; wrong: the uncoupled condition, the
load dropped).
"""
import fixtures
import rows
import rows_point

H = fixtures.H
L = fixtures.L
D = fixtures.D


def run_time(fx):
    return rows_point.run_time(fx)


def body_patch(fx):
    return 'inlet' if fx['app'] == 'interFoam' else 'top'


def centre(fx):
    """the body patch's centre: the paddle's (x = 0, half the water's depth) or the top wall's"""
    if fx['app'] == 'interFoam':
        return (0.0, 0.5 * H, 0.5 * D)
    return (0.5 * L, H, 0.5 * D)


def vec(v):
    return '(%r %r %r)' % tuple(v)


def body(fx, translate=True, solver='Newmark', restraints='', constraints=None, extra='', mass=None):
    """the body's dictionary entries. A sliding body (translate) moves along the patch's normal at a speed that takes it
    a sixth of a cell in the run, held to that line and to its orientation; a turning one (translate False) turns about z
    through 2e-3 rad in the run, its centre held. The stiffness and damping below are scaled on the run time T so each
    restraint changes the body's path by an amount of the order of the path itself"""
    T = run_time(fx)
    c = centre(fx)
    normal = (1, 0, 0) if fx['app'] == 'interFoam' else (0, 1, 0)
    cell = (L / fixtures.NX) if fx['app'] == 'interFoam' else (H / fixtures.NY)
    m = mass or 1.0
    state = ''
    if translate:
        speed = cell / 6.0 / T
        state = 'velocity %s;\n' % vec([speed * n for n in normal])
        cons = constraints if constraints is not None else (
            'slide { sixDoFRigidBodyMotionConstraint line; centreOfRotation %s; direction %s; }\n'
            'fixed { sixDoFRigidBodyMotionConstraint orientation; }\n' % (vec(c), vec(normal)))
    else:
        Iz = 0.1
        state = 'angularMomentum (0 0 %r);\n' % (Iz * 2e-3 / T)
        cons = constraints if constraints is not None else (
            'pinned { sixDoFRigidBodyMotionConstraint point; centreOfRotation %s; }\n'
            'turn { sixDoFRigidBodyMotionConstraint axis; axis (0 0 1); }\n' % vec(c))
    return ('centreOfMass %s;\nmass %r;\nmomentOfInertia (0.1 0.1 0.1);\n%s%s'
            'solver { type %s; }\nrestraints { %s }\nconstraints { %s }\n'
            % (vec(c), m, state, extra, solver, restraints, cons))


def stiff(fx, m=1.0):
    """a linear spring's stiffness whose force over the run changes the path by about its own size: 0.64 m / T^2"""
    return 0.64 * m / run_time(fx) ** 2


def spring(fx, m=1.0):
    c = vec(centre(fx))
    return ('spring { sixDoFRigidBodyMotionRestraint linearSpring; anchor %s; refAttachmentPt %s; stiffness %r; '
            'damping %r; restLength 0; }' % (c, c, stiff(fx, m), 0.2 * m / run_time(fx)))


def point_file(fx, entry):
    """0/pointDisplacement: the body patch's condition, the far wall fixed, the walls beside the body sliding"""
    p = body_patch(fx)
    if fx['app'] == 'interFoam':
        pats = [('inlet', entry), ('outlet', 'type fixedValue; value uniform (0 0 0);'), ('top', 'type zeroGradient;'),
                ('bottom', 'type zeroGradient;')]
    else:
        pats = [('inlet', 'type zeroGradient;'), ('outlet', 'type zeroGradient;'), ('top', entry),
                ('bottom', 'type fixedValue; value uniform (0 0 0);')]
    pats.append(('frontAndBack', 'type empty;'))
    assert any(n == p for n, _ in pats)
    return rows_point.point_field('pointVectorField', 'pointDisplacement', '[0 1 0 0 0 0 0]', '(0 0 0)', pats)


def condition(fx, coupled, text):
    t = 'sixDoFRigidBodyDisplacement' if coupled else 'uncoupledSixDoFRigidBodyDisplacement'
    # a kinematic p (pimpleFoam) needs `rho rhoInf` (forces.C:348-353); interFoam and rhoCentralFoam take their rho
    rho = 'rho rhoInf; rhoInf 1; ' if (coupled and fx['app'] == 'pimpleFoam') else ''
    return 'type %s; %s%s value uniform (0 0 0);' % (t, rho, text.replace('\n', ' '))


def edits(fx):
    if fx['app'] == 'interFoam':
        return list(rows_point.TANK)
    return rows_point.channel_edits(fx)


def six_arm(fx, name, right, wrong, coupled=False, wrong_coupled=None, constant=None):
    a = rows.arm(name, 'pointDisplacement', body_patch(fx), edits(fx), [])
    if fx['app'] == 'interFoam':
        a['internal'] = {'U': 'uniform (0 0 0)'}
    wc = coupled if wrong_coupled is None else wrong_coupled
    a['system'] = {'../0/pointDisplacement': point_file(fx, condition(fx, coupled, right))}
    a['wrong_system'] = {'../0/pointDisplacement': point_file(fx, condition(fx, wc, wrong))}
    if constant:
        a['constant'] = constant
    return a


def mesh(fx, constant=None):
    """displacementLaplacian with the sixDoF library loaded, the cell displacement solved tight"""
    p = body_patch(fx)
    c = {'dynamicMeshDict': rows_point.dynamic_mesh(
        'displacementLaplacian', 'displacementLaplacianCoeffs { diffusivity inverseDistance (%s); }' % p).replace(
        'motionSolverLibs (fvMotionSolvers);', 'motionSolverLibs (fvMotionSolvers sixDoFRigidBodyMotion);')}
    c.update(constant or {})
    solve = rows_point.DISPLACEMENT_SOLVE
    if fx['app'] == 'pimpleFoam':
        # correctPhi defaults to mesh.dynamic() (createDyMControls.H), so pcorr is solved
        solve = solve.replace('\n}\n', '\n    "pcorr.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; '
                                       'maxIter 5000; }\n}\n')
    if fx['app'] == 'interFoam':
        compare = list(rows_point.TANK_COMPARE)
        out = {'constant': c, 'solution': solve, 'set_box': (-1, -1, L + 1, rows_point.DEPTH), 'compare': compare,
               'point_fields': True}
    else:
        base = sorted(fixtures.base_fields(fx).keys())
        out = {'constant': c, 'solution': solve,
               'compare': base + ['meshPhi', 'pointDisplacement', 'cellDisplacement', 'polyMesh/points'],
               'point_fields': True}
    return out


TABLE = """(
    (-0.1 -0.05)
    (0 0)
    (0.1 0.05)
)
"""


def b_uncoupled(fx, base):
    """uncoupledSixDoFRigidBodyDisplacement: the patch's points moved as the body integrated under gravity alone (the
    registry's g -- interFoam's; pimpleFoam and rhoCentralFoam register none, so zero) and its restraints and constraints,
    from its initial state (uncoupledSixDoFRigidBodyDisplacementPointPatchVectorField.C:150-180). One arm per variant
    line that changes the body, the wrong form that line misread (the module's table)"""
    return [a for a in b_uncoupled_arms(fx) if a['name'] != 'mooring'], mesh(fx, {'moment.dat': TABLE})


def b_uncoupled_arms(fx):
    """the uncoupled row's arms, the linearSpringDamper one included (its own row takes it)"""
    T = run_time(fx)
    c = vec(centre(fx))
    sp = spring(fx)
    arms = [
        six_arm(fx, 'newmark', body(fx, solver='Newmark', restraints=sp), body(fx, solver='symplectic', restraints=sp)),
        six_arm(fx, 'symplectic', body(fx, solver='symplectic', restraints=sp), body(fx, solver='Newmark', restraints=sp)),
        # CrankNicolson at its defaults (aoc 0.5, voc 0.5, CrankNicolson.C:53-54) is Newmark's at its own (MEASURED,
        # local OpenFOAM v2412: identical to the last digit), so the arm sets both coefficients. Wrong: the defaults
        six_arm(fx, 'crankNicolson', body(fx, solver='CrankNicolson; aoc 0.8; voc 0.7', restraints=sp),
                body(fx, solver='CrankNicolson', restraints=sp)),
        six_arm(fx, 'damper', body(fx, restraints='d { sixDoFRigidBodyMotionRestraint linearDamper; coeff %r; }'
                                  % (2.0 / T)), body(fx)),
        six_arm(fx, 'mooring', body(fx, restraints=(
            'chain { sixDoFRigidBodyMotionRestraint linearSpringDamper; anchor %s; refAttachmentPt %s; psi 0.8; '
            'wn %r; restLength 0; numberOfChains 2; frelax 0.6; }' % (c, c, 6.0 / T))), body(fx)),
        six_arm(fx, 'softWall', body(fx, restraints=(
            'wall { sixDoFRigidBodyMotionRestraint softWall; anchor %s; refAttachmentPt %s; wallNormal %s; psi 0.7; '
            'C %r; }' % (c, c, vec((-1, 0, 0) if fx['app'] == 'interFoam' else (0, -1, 0)), 0.2))), body(fx)),
        six_arm(fx, 'relaxation', body(fx, restraints=sp, extra='accelerationRelaxation 0.7;\naccelerationDamping 0.9;\n'),
                body(fx, restraints=sp)),
        six_arm(fx, 'plane', body(fx, restraints=sp, constraints=(
            'flat { sixDoFRigidBodyMotionConstraint plane; centreOfRotation %s; normal (0 0 1); }\n'
            'fixed { sixDoFRigidBodyMotionConstraint orientation; }\n' % c)),
                body(fx, restraints=sp, constraints=(
                    'flat { sixDoFRigidBodyMotionConstraint plane; centreOfRotation %s; normal (1 1 0); }\n'
                    'fixed { sixDoFRigidBodyMotionConstraint orientation; }\n' % c))),
    ]
    ks = stiff(fx, 0.1)
    off = list(centre(fx))
    off[1] -= 0.1 * H
    turning = body(fx, translate=False, restraints=(
        'twist { sixDoFRigidBodyMotionRestraint sphericalAngularSpring; stiffness %r; damping 0; }' % ks),
        extra='centreOfRotation %s;\n' % vec(off))
    arms += [
        six_arm(fx, 'turning', turning, body(fx, translate=False, restraints=(
            'twist { sixDoFRigidBodyMotionRestraint sphericalAngularSpring; stiffness %r; damping 0; }' % ks))),
        six_arm(fx, 'turningDamped', body(fx, translate=False, restraints=(
            'drag { sixDoFRigidBodyMotionRestraint sphericalAngularDamper; coeff %r; }' % (0.2 / T))),
                body(fx, translate=False)),
        six_arm(fx, 'axialSprings', body(fx, translate=False, restraints=(
            'axial { sixDoFRigidBodyMotionRestraint linearAxialAngularSpring; axis (0 0 1); stiffness %r; '
            'damping %r; }' % (ks, 0.02 / T))), body(fx, translate=False)),
        six_arm(fx, 'tabulated', body(fx, translate=False, restraints=(
            'tab { sixDoFRigidBodyMotionRestraint tabulatedAxialAngularSpring; axis (0 0 1); '
            'file "$FOAM_CASE/constant/moment.dat"; outOfBounds clamp; angleFormat radians; damping 0; }')),
                body(fx, translate=False)),
    ]
    return arms


def b_uncoupled_mooring(fx, base):
    """uncoupledSixDoFRigidBodyDisplacement held by linearSpringDamper (the mooring arm of the row above), a row of its
    own WITHOUT a restart: linearSpringDamper::write omits `anchor` (linearSpringDamper.C:176-188) and reads it when it
    first restrains (:82-91), so OpenFOAM stops on its own restart -- MEASURED, local and job 6912782: \"Missing or invalid
    Function1 entry: anchor\" -- and brae, which writes what OpenFOAM writes, stops the same way"""
    return [a for a in b_uncoupled_arms(fx) if a['name'] == 'mooring'], mesh(fx, {'moment.dat': TABLE})


def b_coupled(fx, base):
    """sixDoFRigidBodyDisplacement: the patch's points moved as the body the fluid's force and moment on the patch drive
    (a forces object about the body's centre of rotation, .C:214-224, then the body's update, .C:239), held by a spring
    on its line. Wrong: the uncoupled condition, the fluid's load dropped. The mass is set so the fluid's load moves the
    body by about its initial motion in the run: the tank's water pushes the paddle with ~150 N, the channel's flow the
    top wall with ~5 N (pimpleFoam) or ~1e4 N (rhoCentralFoam)"""
    m = {'interFoam': 2000.0, 'pimpleFoam': 10.0, 'rhoCentralFoam': 10.0}[fx['app']]
    right = body(fx, restraints=spring(fx, m), mass=m)
    return [six_arm(fx, 'body', right, right, coupled=True, wrong_coupled=False)], mesh(fx)


TYPES = {
    'uncoupledSixDoFRigidBodyDisplacement': ('lam', b_uncoupled, 'interFoam pimpleFoam rhoCentralFoam', True),
    'uncoupledSixDoFRigidBodyDisplacement-linearSpringDamper': ('lam', b_uncoupled_mooring,
                                                                'interFoam pimpleFoam rhoCentralFoam', False),
    'sixDoFRigidBodyDisplacement': ('lam', b_coupled, 'interFoam pimpleFoam rhoCentralFoam', True),
}
