"""The point conditions of U13 (Phase 2): the pointPatchFields a motion solver's point field carries. rows.py reads TYPES
here (unit_types).

A point condition acts on the mesh: the motion solver's point field takes it at the solver's updateCoeffs, the Laplace
equation for the cell motion carries it into the mesh (cellMotionBoundaryTypes, fvMotionSolverTemplates.C:36-67: a
fixedValue-derived point condition is the cell field's `cellMotion`), and the moved points carry it into the flow
through the mesh flux. So every row compares the moved points (`polyMesh/points`, as their displacement from
constant/polyMesh/points: point_fields.py, which row_gate.py installs for a spec saying `point_fields`), the point
field, the cell motion field and meshPhi, and the flow, at the end of the run; the restart arm of a time-dependent
condition restarts each code from its own write half way.

interFoam (displacementLaplacian on pointDisplacement): a tank, the fixture's water layer at half the height and at rest,
whose INLET is a paddle -- a wall (movingWallVelocity) that the condition moves, as the wave-maker tutorials stage one
(tutorials/multiphase/interFoam/laminar/waves/waveMakerPiston: the paddle's diffusivity inverseDistance (paddle), the
walls beside it zeroGradient so their points slide). The outlet is a fixed wall, the top open to the atmosphere.

pimpleFoam and rhoCentralFoam (velocityComponentLaplacian on pointMotionUy, as tutorials/.../movingCone stages it): the
fixture's channel with its TOP wall moving across the flow (movingWallVelocity on both walls), the bottom fixed, the inlet
and outlet zeroGradient so their points slide. oscillatingVelocity and angularOscillatingVelocity are vector conditions,
so their rows stage velocityLaplacian on pointMotionU (velocityLaplacianFvMotionSolver.C) instead.

Each arm's condition and its wrong form live in the point field file itself (0/pointDisplacement, 0/pointMotionU<c>),
staged per arm through the arm's system files ('../0/<field>'): the fixture has no point field for an edit to name.
The wrong forms are the nearest misreading of each condition (the user's decision D5, 2026-12-14), said per arm.
"""
import fixtures
import rows

H = fixtures.H
L = fixtures.L
DEPTH = 0.5 * H

# the displacement equation solved as tight as the flow (fixtures.py TIGHT); written out, not `$cellDisplacement`, so
# each entry is the same whichever way a reader resolves a variable
DISPLACEMENT_SOLVE = """
solvers
{
    cellDisplacement { solver GAMG; smoother GaussSeidel; tolerance 1e-13; relTol 0; maxIter 5000; }
    cellDisplacementFinal { solver GAMG; smoother GaussSeidel; tolerance 1e-13; relTol 0; maxIter 5000; }
}
"""


def dynamic_mesh(solver, coeffs):
    """constant/dynamicMeshDict; motionSolverLibs, without which OpenFOAM stops: `Unknown solver type <solver>`
    (motionSolver.C:137, measured)"""
    return fixtures.header('dictionary', 'dynamicMeshDict') + """
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver %s;
%s
""" % (solver, coeffs)


def run_time(fx):
    """the fixture's run length: rows.spec's steps (200 supersonic, else 20) of its time step"""
    return (200 if fx['fluid'] == 'supersonic' else 20) * fixtures.time_step(fx)


def point_field(cls, name, dims, zero, patches):
    bf = ''.join('    %s\n    {\n        %s\n    }\n' % (p, e.strip()) for p, e in patches)
    return fixtures.header(cls, name) + """
dimensions %s;
internalField uniform %s;
boundaryField
{
%s}
""" % (dims, zero, bf)


# ---- interFoam: the paddle tank -------------------------------------------------------------------------------------

TANK = [('U', 'inlet', 'type movingWallVelocity; value uniform (0 0 0);'),
        ('U', 'outlet', 'type noSlip;'),
        ('alpha.water', 'inlet', 'type zeroGradient;'),
        ('alpha.water', 'outlet', 'type zeroGradient;')]
TANK_COMPARE = ['U', 'alpha.water', 'p_rgh', 'Uf', 'meshPhi', 'pointDisplacement', 'cellDisplacement',
                'polyMesh/points']
ZERO_V = '(0 0 0)'


def displacement_file(paddle):
    return point_field('pointVectorField', 'pointDisplacement', '[0 1 0 0 0 0 0]', ZERO_V, [
        ('inlet', paddle),
        ('outlet', 'type fixedValue; value uniform (0 0 0);'),
        ('top', 'type zeroGradient;'),
        ('bottom', 'type zeroGradient;'),
        ('frontAndBack', 'type empty;')])


def paddle_arm(name, paddle, wrong):
    a = rows.arm(name, 'pointDisplacement', 'inlet', TANK, [])
    a['internal'] = {'U': 'uniform (0 0 0)'}
    a['system'] = {'../0/pointDisplacement': displacement_file(paddle)}
    a['wrong_system'] = {'../0/pointDisplacement': displacement_file(wrong)}
    return a


def tank(constant=None, libs=None):
    c = {'dynamicMeshDict': dynamic_mesh('displacementLaplacian',
                                         'displacementLaplacianCoeffs { diffusivity inverseDistance (inlet); }')}
    c.update(constant or {})
    out = {'constant': c, 'solution': DISPLACEMENT_SOLVE, 'set_box': (-1, -1, L + 1, DEPTH),
           'compare': list(TANK_COMPARE), 'point_fields': True}
    if libs:
        out['libs'] = libs
    return out


# the paddle's stroke: a centimetre (a fifth of a cell) at 10 rad/s, so the 20 steps of 0.01 s see 2 rad of it
AMP = 0.01
OMEGA = 10.0


def b_oscillating_displacement(fx, base):
    """oscillatingDisplacement on the paddle: amplitude*sin(omega*t) (oscillatingDisplacementPointPatchVectorField.C:
    103-116). Wrong: the same amplitude and omega as amplitude*cos(omega*t) -- the phase misread; OpenFOAM's
    waveDisplacement with no waveNumber is exactly that (waveDisplacementPointPatchVectorField.C:103-121)"""
    right = 'type oscillatingDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)
    wrong = 'type waveDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)
    return [paddle_arm('paddle', right, wrong)], tank()


def b_angular_oscillating_displacement(fx, base):
    """angularOscillatingDisplacement: the paddle a flap hinged at its foot, angle0 + amplitude*sin(omega*t) about z,
    each point rotated from its p0 (angularOscillatingDisplacementPointPatchVectorField.C:153-175; p0 the patch's
    points when the entry is absent, :78-85, and written, :189). Wrong: angle0 dropped, the flap swinging about upright"""
    form = ('type angularOscillatingDisplacement; axis (0 0 1); origin (0 0 0); angle0 %r; amplitude 0.03; omega %r; '
            'value uniform (0 0 0);')
    return [paddle_arm('flap', form % (-0.02, OMEGA), form % (0.0, OMEGA))], tank()


def b_wave_displacement(fx, base):
    """waveDisplacement: amplitude*cos(omega*t - waveNumber & x) on the paddle's points
    (waveDisplacementPointPatchVectorField.C:103-121), a wave travelling up the paddle. Wrong: waveNumber dropped (its
    default zero, :62), the paddle moving as one"""
    form = 'type waveDisplacement; amplitude (%r 0 0); omega %r; waveNumber (0 %r 0); value uniform (0 0 0);'
    right = form % (AMP, OMEGA, 6.0)
    wrong = 'type waveDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)
    return [paddle_arm('paddle', right, wrong)], tank()


# timeVaryingUniformFixedValue's table (interpolationTable: a file, read with openFoamTableReader, which reads a bare
# List<Tuple2<scalar, Type>> -- no FoamFile header -- interpolationTable.C:98-115, openFoamTableReader.C:42-54). Its last
# time lies inside the run, so the run crosses the bound: outOfBounds clamp holds the last value
def table(rows_):
    return '(\n' + ''.join('    (%r %s)\n' % r for r in rows_) + ')\n'


def b_time_varying_uniform_fixed_value(fx, base):
    """timeVaryingUniformFixedValue: the table's value at the time (timeVaryingUniformFixedValuePointPatchField.C:
    111-120), linear between its entries and clamped outside them (interpolationTable.C:310-459). Wrong: the value at the
    start's time held, the table read once and never updated"""
    if fx['app'] == 'interFoam':
        # a displacement table: clamped BEFORE its first entry (the first three steps hold it), and still moving at the
        # restart step and at the end. A table that clamped past its last entry held the paddle still from 0.15 s, and
        # meshPhi at the end was round-off on both sides (4.6e-18), which a relative L2 reads as 2.35 (job 6749113)
        t = table([(0.03, '(0.002 0 0)'), (0.09, '(0.012 0 0)'), (0.3, '(-0.008 0 0)')])
        right = ('type timeVaryingUniformFixedValue; file "$FOAM_CASE/constant/pointTable"; outOfBounds clamp; '
                 'value uniform (0 0 0);')
        wrong = 'type fixedValue; value uniform (0.002 0 0);'
        return [paddle_arm('paddle', right, wrong)], tank({'pointTable': t})
    t_end = run_time(fx)
    speed = 0.25 if fx['app'] == 'pimpleFoam' else 10.0
    t = table([(0.0, '%r' % (0.4 * speed)), (0.4 * t_end, '%r' % speed), (0.75 * t_end, '%r' % (-0.5 * speed))])
    right = ('type timeVaryingUniformFixedValue; file "$FOAM_CASE/constant/pointTable"; outOfBounds clamp; '
             'value uniform 0;')
    wrong = 'type fixedValue; value uniform %r;' % (0.4 * speed)
    return [wall_arm(fx, 'top_wall', right, wrong)], channel(fx, {'pointTable': t})


def b_zero_fixed_value(fx, base):
    """zeroFixedValue (libsnappyHexMesh, loaded by `libs`): zero, whatever its `value` entry says
    (zeroFixedValuePointPatchField.C: the dictionary constructor ignores it and assigns Zero). Wrong: the entry read as a
    fixedValue, the patch moving by its `value`"""
    if fx['app'] == 'interFoam':
        # the paddle moves; the far wall carries the condition, its value the paddle's stroke
        osc = 'type oscillatingDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)

        def far(entry):
            return point_field('pointVectorField', 'pointDisplacement', '[0 1 0 0 0 0 0]', ZERO_V, [
                ('inlet', osc),
                ('outlet', entry),
                ('top', 'type zeroGradient;'),
                ('bottom', 'type zeroGradient;'),
                ('frontAndBack', 'type empty;')])
        a = rows.arm('far_wall', 'pointDisplacement', 'outlet', TANK, [])
        a['internal'] = {'U': 'uniform (0 0 0)'}
        a['system'] = {'../0/pointDisplacement': far('type zeroFixedValue; value uniform (%r 0 0);' % -AMP)}
        a['wrong_system'] = {'../0/pointDisplacement': far('type fixedValue; value uniform (%r 0 0);' % -AMP)}
        a['edits'] = TANK + [('U', 'outlet', 'type movingWallVelocity; value uniform (0 0 0);')]
        return [a], tank(libs=['snappyHexMesh'])
    speed = 0.25 if fx['app'] == 'pimpleFoam' else 10.0

    def walls(entry):
        return vcl_file([('top', 'type fixedValue; value uniform %r;' % speed), ('bottom', entry)])
    a = rows.arm('bottom_wall', 'pointMotionUy', 'bottom', channel_edits(fx), [])
    a['system'] = {'../0/pointMotionUy': walls('type zeroFixedValue; value uniform %r;' % speed)}
    a['wrong_system'] = {'../0/pointMotionUy': walls('type fixedValue; value uniform %r;' % speed)}
    out = channel(fx)
    out['libs'] = ['snappyHexMesh']
    return [a], out


def b_solid_body_motion_displacement(fx, base):
    """solidBodyMotionDisplacement: the solid-body function's transformation of the paddle's points as the mesh was
    built, less those points (solidBodyMotionDisplacementPointPatchVectorField.C:162-177; the points from
    constant/polyMesh/points, :137-159), one arm per motion function brae ports (the variant solidBodyMotionFunction,
    :63). Wrong: the same function moving the other way (its velocity, omega or amplitude negated) -- the transformation
    applied inverted, the septernion's sense misread"""
    def sbm(function, coeffs):
        return ('type solidBodyMotionDisplacement; solidBodyMotionFunction %s; %sCoeffs { %s } '
                'value uniform (0 0 0);' % (function, function, coeffs))
    arms = []
    for name, function, right, wrong in (
            ('linear', 'linearMotion', 'velocity (0.05 0 0);', 'velocity (-0.05 0 0);'),
            ('oscillatingLinear', 'oscillatingLinearMotion', 'amplitude (%r 0 0); omega %r;' % (AMP, OMEGA),
             'amplitude (%r 0 0); omega %r;' % (-AMP, OMEGA)),
            ('rotating', 'rotatingMotion', 'origin (0 0 0); axis (0 0 1); omega 0.15;',
             'origin (0 0 0); axis (0 0 1); omega -0.15;'),
            ('axisRotation', 'axisRotationMotion', 'origin (0 0 0); radialVelocity (0 0 8);',
             'origin (0 0 0); radialVelocity (0 0 -8);'),
            ('oscillatingRotating', 'oscillatingRotatingMotion', 'origin (0 0 0); amplitude (0 0 2); omega %r;' % OMEGA,
             'origin (0 0 0); amplitude (0 0 -2); omega %r;' % OMEGA),
            ('multi', 'multiMotion',
             'slide { solidBodyMotionFunction linearMotion; linearMotionCoeffs { velocity (0.02 0 0); } } '
             'tilt { solidBodyMotionFunction rotatingMotion; rotatingMotionCoeffs { origin (0 0 0); axis (0 0 1); '
             'omega 0.1; } }',
             'slide { solidBodyMotionFunction linearMotion; linearMotionCoeffs { velocity (-0.02 0 0); } } '
             'tilt { solidBodyMotionFunction rotatingMotion; rotatingMotionCoeffs { origin (0 0 0); axis (0 0 1); '
             'omega -0.1; } }')):
        arms.append(paddle_arm(name, sbm(function, right), sbm(function, wrong)))
    # SDA (SDA.C:79-118): sway, heave and roll about x, of which the channel's x-y plane takes the sway alone (heave and
    # roll move points along the empty z). lamda 2 runs the coefficients' rescaling (:131-139); dTp is not zero, as
    # the roll phase divides by dTp/dTi (:88). Wrong: the sway's amplitude negated. MEASURED (local OpenFOAM v2412):
    # premise 2.000e+00 (meshPhi bottom); OpenFOAM against itself with swayA moved by 1e-12 (relative) 1.1e-12, and
    # swayA 0.0044 (nearby) 1.0e-01 from this arm
    sda = ('CofG (0 0 0); lamda 2; rollAmax 0; rollAmin 0; heaveA 0; swayA %r; Q 1; Tp 0.5; Tpn 0.5; dTi 1; dTp 0.1;')
    arms.append(paddle_arm('SDA', sbm('SDA', sda % 0.004), sbm('SDA', sda % -0.004)))
    # tabulated6DoFMotion (tabulated6DoFMotion.C:76-129): a table of translation and rotation (degrees, XYZ order)
    # against time, spline-interpolated (the default, :155-160), its times spanning the run; the paddle slides along x
    # and turns about z at its foot. Wrong: the table's values negated. MEASURED: premise 5.576e+00 (Uf internal);
    # OpenFOAM against itself with the 0.1 s translation moved by 1e-12 (relative) 1.8e-12, and 10 % larger (nearby)
    # 4.5e-02 from this arm. drivenLinearMotion, the one function left out, is refused by name
    # (solid_body_motion_function_cpp.cu): its displacement is a registry field something else drives
    tab = ('CofG (0 0 0); timeDataFileName "$FOAM_CASE/constant/%s";')
    arms.append(paddle_arm('tabulated6DoF', sbm('tabulated6DoFMotion', tab % 'motion6DoF.dat'),
                           sbm('tabulated6DoFMotion', tab % 'motion6DoF_wrong.dat')))
    # the table as the tutorial interFoam/laminar/oscillatingBox/constant/6DoF.dat writes it: no count
    # (ListIO.C:290-294 reads the list from its `(`) and an entry commented out. Wrong: that entry read, as a reader
    # taking the comment for data would. MEASURED (local OpenFOAM v2412): premise 3.219e-01 (Uf internal); OpenFOAM
    # against itself with the 0.1 s translation moved by 1e-12 (relative) 1.8e-12, and 10 % larger (nearby) 4.5e-02
    # from this arm
    arms.append(paddle_arm('tabulated6DoF_countless', sbm('tabulated6DoFMotion', tab % 'motion6DoF_countless.dat'),
                           sbm('tabulated6DoFMotion', tab % 'motion6DoF_countless_wrong.dat')))
    return arms, tank({'motion6DoF.dat': six_dof_table(1), 'motion6DoF_wrong.dat': six_dof_table(-1),
                       'motion6DoF_countless.dat': six_dof_table_countless(True),
                       'motion6DoF_countless_wrong.dat': six_dof_table_countless(False)})


def six_dof_table(sign):
    """tabulated6DoFMotion's file: a List<Tuple2<scalar, Vector2D<vector>>> (tabulated6DoFMotion.C:158-174) headed
    by its count, as the tutorials' (interFoam/laminar/sloshingTank3D6DoF/constant/6DoF.dat), x translation and z
    rotation in degrees at each time, the last time past the run's end (0.2 s) as the table must hold the time
    (:76-95). OpenFOAM reads the list without its count too (ListIO.C:290-294), which brae refused before Arrhenius
    6831725 showed it and reads now (six_dof_table_countless, the arm tabulated6DoF_countless)"""
    rows_ = ((0.0, 0.0, 0.0), (0.05, 0.002, 0.3), (0.1, 0.006, 0.8), (0.15, 0.008, 1.0), (0.2, 0.007, 0.9),
             (0.25, 0.004, 0.5))
    return ('%d\n(\n' % len(rows_) + ''.join('    (%r ((%r 0 0) (0 0 %r)))\n' % (t, sign * x, sign * r)
                                             for t, x, r in rows_) + ')\n')


def six_dof_table_countless(commented):
    """six_dof_table(1)'s entries without the count, with one more entry between 0.1 and 0.15 s commented out by `//`
    (commented True) or read (False), as oscillatingBox/constant/6DoF.dat comments entries out"""
    rows_ = ((0.0, 0.0, 0.0), (0.05, 0.002, 0.3), (0.1, 0.006, 0.8), (0.12, 0.012, 2.0), (0.15, 0.008, 1.0),
             (0.2, 0.007, 0.9), (0.25, 0.004, 0.5))
    lines = []
    for t, x, r in rows_:
        mark = '//' if (commented and t == 0.12) else ''
        lines.append('    %s(%r ((%r 0 0) (0 0 %r)))\n' % (mark, t, x, r))
    return '(\n' + ''.join(lines) + ')\n'


def wave_maker(motion, extra=''):
    return ('type waveMaker; motionType %s; n (1 0 0); waveHeight 0.02; initialDepth %r; wavePeriod 0.4; '
            'rampTime 0.1; wavePhase 0; %svalue uniform (0 0 0);' % (motion, DEPTH, extra))


def b_wave_maker(fx, base):
    """waveMaker on the paddle, one arm per motionType (waveMakerPointPatchVectorField.C:170: piston, flap, solitary) and
    one for secondOrder (:187, the piston's second-order stroke, :382-388). Wrong: the piston's arms take the flap's
    motion, the flap's and the solitary's the piston's, secondOrder's the first-order stroke"""
    return [paddle_arm('piston', wave_maker('piston'), wave_maker('flap')),
            paddle_arm('flap', wave_maker('flap'), wave_maker('piston')),
            paddle_arm('solitary', wave_maker('solitary'), wave_maker('piston')),
            paddle_arm('secondOrder', wave_maker('piston', 'secondOrder true; '), wave_maker('piston'))], tank()


# conditions brae refuses by name: each row stages the condition as a case would, so its refusal and OpenFOAM's own
# behaviour on it are both on record

def b_value(fx, base):
    """value: a valuePointPatchField that is not fixedValue-derived, so the fv motion solvers' cellMotionBoundaryTypes
    hands the cell field its type name and OpenFOAM stops (fvPatchFieldNew.C:49, `Unknown patchField type value`,
    measured). Wrong: fixedValue with the same value"""
    return refused_arm(fx, 'type value; value uniform %s;', 'type fixedValue; value uniform %s;')


def b_expr_value(fx, base):
    """exprValue: a valuePointPatchField too (exprValuePointPatchField.H:66), so OpenFOAM stops the same way under an fv
    motion solver (measured). Wrong: fixedValue at the expression's start value"""
    if fx['app'] == 'interFoam':
        right = 'type exprValue; valueExpr "vector(%r*sin(%r*time()), 0, 0)"; value uniform (0 0 0);' % (AMP, OMEGA)
        return refused_arm(fx, right, 'type fixedValue; value uniform %s;')
    right = 'type exprValue; valueExpr "%r*sin(%r*time())"; value uniform 0;' % (0.25, 30.0)
    return refused_arm(fx, right, 'type fixedValue; value uniform %s;')


def refused_arm(fx, right, wrong):
    if fx['app'] == 'interFoam':
        v = '(%r 0 0)' % AMP
        return [paddle_arm('paddle', right.replace('%s', v), wrong.replace('%s', v))], tank()
    speed = 0.25 if fx['app'] == 'pimpleFoam' else 10.0
    return [wall_arm(fx, 'top_wall', right.replace('%s', repr(speed)), wrong.replace('%s', repr(speed)))], channel(fx)


# an edgeMesh of the paddle's line, 2 cm in front of it, for the two conditions that read one (constant/triSurface)
PADDLE_EMESH = fixtures.header('featureEdgeMesh', 'paddle.eMesh') + """
2
(
(0.02 0 0)
(0.02 %r 0)
)
1
(
(0 1)
)
""" % H


def b_edge_slip_displacement(fx, base):
    """edgeSlipDisplacement: slides the paddle's points along the feature edges of an edgeMesh file
    (edgeSlipDisplacementPointPatchVectorField.C); not fixedValue-derived (its .H:64), so OpenFOAM stops under an fv
    motion solver as for `value`. Wrong: zeroGradient"""
    right = 'type edgeSlipDisplacement; file "paddle.eMesh"; velocity (0.1 0.1 0.1); frozenPointsZone none;'
    return [paddle_arm('paddle', right, 'type zeroGradient;')], tank({'triSurface/paddle.eMesh': PADDLE_EMESH})


def b_point_attraction(fx, base):
    """pointAttraction: attracts the paddle's points to the nearest points of an edgeMesh file
    (pointAttractionDisplacementPointPatchVectorField.H:30-40); not fixedValue-derived, as edgeSlipDisplacement. Wrong:
    zeroGradient"""
    right = 'type pointAttraction; file "paddle.eMesh"; velocity (0.1 0.1 0.1); frozenPointsZone none;'
    return [paddle_arm('paddle', right, 'type zeroGradient;')], tank({'triSurface/paddle.eMesh': PADDLE_EMESH})


def surface_displacement(plane, mode, extra=''):
    """a surfaceDisplacement entry on the paddle: the plane (a searchable surface's dictionary body), the projectMode and
    what follows it. velocity (0.1 0.1 0.1): each step's move clipped to |velocity*deltaT| = 1.73 mm (:449-462)"""
    return ('type surfaceDisplacement; value uniform (0 0 0); velocity (0.1 0.1 0.1); geometry { front { %s } } '
            'projectMode %s; %s' % (plane, mode, extra))


# the plane x + 0.06 y = 0.04 in front of the paddle, in each form searchablePlane reads (plane.C:177-235). Tilted, so
# the paddle reaches it from the top down: its top (1 cm away) by step 6, its foot (4 cm away) never in the run's
# 3.46 cm of clipped motion, so at every step some points still move at the velocity limit and the others sit on the
# plane. A plane parallel to the paddle (the row's first fixture, 2 cm in front) stopped all of it at step 12, and
# meshPhi at the end was round-off on both sides (2.3e-17, job 6783729), which a relative L2 cannot compare
PLANE_POINT_NORMAL = ('type searchablePlane; planeType pointAndNormal; '
                      'pointAndNormalDict { point (0.04 0 0); normal (1 0.06 0); }')
PLANE_EQUATION = 'type searchablePlane; planeType planeEquation; planeEquationDict { a 1; b 0.06; c 0; d -0.04; }'
PLANE_EMBEDDED = ('type searchablePlane; planeType embeddedPoints; '
                  'embeddedPointsDict { point1 (0.04 0 0); point2 (0.01 0.5 0); point3 (0.04 0 1); }')
# ...and tilted across the empty direction too, x + 0.06 y + 0.3 z = 0.04, the `plane` alias with no planeType. Not
# 0.2 z: the plane then passed through the paddle's top back corner (0, 0.5, 0.05), which the on-the-surface test
# (within SMALL, :151-162) held still for the whole run, a knife edge a 1e-12 move of the plane would tip
PLANE_TILTED_Z = 'type plane; point (0.04 0 0); normal (1 0.06 0.3);'


def b_surface_displacement(fx, base):
    """surfaceDisplacement: the paddle's points projected onto the searchable surfaces of `geometry` by projectMode,
    each step's move toward the projection clipped to |velocity*deltaT| (surfaceDisplacementPointPatchVectorField.C:
    52-294, 428-466); here a plane tilted in front of the paddle, read in each planeType. One arm per projectMode and one
    with wedgePlane, each with its own wrong form:
      nearest      the nearest point on the plane, along its normal; wrong: projectDirection (staged, and ignored under
                   nearest, :326-331) read as the direction, the fixedNormal projection along x
      pointNormal  both ways along the patch's point normals, made at each step from the paddle as it stands (they tilt
                   where the paddle bends onto the plane); wrong: the normals of the paddle as built, held -- fixedNormal
                   along x
      fixedNormal  both ways along projectDirection (-1 -0.2 0): the ray its way misses and the one the other way hits
                   (:185-256); wrong: nearest, the direction dropped
      wedgePlane   fixedNormal along x onto a plane tilted in z, with z (the empty direction) knocked out of the start
                   and the ray and put back on the hit (:173-183, :261-264); wrong: wedgePlane dropped, the front and back
                   points hitting the plane at different x
    restart: the condition keeps nothing but the point field it reads (patchInternalField, :437), which the motion solver
    writes and reads back, and a restart from 0/ would set out from the paddle as built: both codes restart half way"""
    return [
        paddle_arm('nearest',
                   surface_displacement(PLANE_POINT_NORMAL, 'nearest', 'projectDirection (1 0 0);'),
                   surface_displacement(PLANE_POINT_NORMAL, 'fixedNormal', 'projectDirection (1 0 0);')),
        paddle_arm('pointNormal',
                   surface_displacement(PLANE_EMBEDDED, 'pointNormal'),
                   surface_displacement(PLANE_EMBEDDED, 'fixedNormal', 'projectDirection (1 0 0);')),
        paddle_arm('fixedNormal',
                   surface_displacement(PLANE_EQUATION, 'fixedNormal', 'projectDirection (-1 -0.2 0);'),
                   surface_displacement(PLANE_EQUATION, 'nearest')),
        paddle_arm('wedgePlane',
                   surface_displacement(PLANE_TILTED_Z, 'fixedNormal', 'projectDirection (1 0 0); wedgePlane 2;'),
                   surface_displacement(PLANE_TILTED_Z, 'fixedNormal', 'projectDirection (1 0 0);'))], tank()


def surface_slip(plane, mode, extra=''):
    """a surfaceSlipDisplacement entry on the floor: the plane (a searchable surface's dictionary body), the projectMode
    and what follows it. No `value`: the condition is a pointPatchField, not a fixedValue (its .H:74-76)"""
    return ('type surfaceSlipDisplacement; geometry { floor { %s } } projectMode %s; %s' % (plane, mode, extra))


def floor_file(floor):
    """the paddle tank's pointDisplacement with the paddle oscillating and `floor` on the bottom"""
    osc = 'type oscillatingDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)
    return point_field('pointVectorField', 'pointDisplacement', '[0 1 0 0 0 0 0]', ZERO_V, [
        ('inlet', osc),
        ('outlet', 'type fixedValue; value uniform (0 0 0);'),
        ('top', 'type zeroGradient;'),
        ('bottom', floor),
        ('frontAndBack', 'type empty;')])


def floor_arm(name, floor, wrong):
    """the condition on the bottom (the floor), its arm's field cellDisplacement: the point patch writes no `value`
    (pointPatchField::write, :475-501) and the cell field's slip writes one (surfaceSlipDisplacementFvPatchField.H:
    137-142), so the restart's check of the written patch reads the cell field"""
    a = rows.arm(name, 'cellDisplacement', 'bottom', TANK, [])
    a['internal'] = {'U': 'uniform (0 0 0)'}
    a['system'] = {'../0/pointDisplacement': floor_file(floor)}
    a['wrong_system'] = {'../0/pointDisplacement': floor_file(wrong)}
    return a


# the plane y + 0.2 z = 0.009 just above and below the floor, tilted across the empty direction: the floor's front
# corners (z = 0) lie 9 mm under it and its back corners (z = 0.05) 1 mm over it, at every x, so the projection moves
# them up on one side and down on the other, and the rays one way miss where the other way hits
PLANE_FLOOR = ('type searchablePlane; planeType pointAndNormal; '
               'pointAndNormalDict { point (0 0.009 0); normal (0 1 0.2); }')
PLANE_FLOOR_EQUATION = ('type searchablePlane; planeType planeEquation; '
                        'planeEquationDict { a 0; b 1; c 0.2; d -0.009; }')
PLANE_FLOOR_EMBEDDED = ('type searchablePlane; planeType embeddedPoints; '
                        'embeddedPointsDict { point1 (0 0.009 0); point2 (1 0.009 0); point3 (0 0.004 0.025); }')


def b_surface_slip_displacement(fx, base):
    """surfaceSlipDisplacement: the floor's points, as the point field holds them, projected onto the searchable
    surfaces of `geometry` by projectMode and written into the point field (surfaceSlipDisplacementPointPatchVectorField
    .C:53-296, 441-472); the cell field's patch is a slip (cellMotionBoundaryTypes, fvMotionSolverTemplates.C:36-67).
    The projection is surfaceDisplacement's, but it reaches the mesh only through the cellMotion patches that share the
    floor's points: displacementLaplacian projects in solve() (:345), the paddle's and the outlet's face averages read
    the projected corners (:349), and curPoints does not project again (pointPatchField.C:300-310), so the floor's own
    points take the interpolated slip values. MEASURED with OpenFOAM v2412 on this tank: the floor never leaves y = 0
    (largest |dy| of its points at step 20: 0), and the paddle's first cellMotion face holds y 1.9e-03 from its corner.
    Here a plane tilted across the empty direction, read in three planeTypes; the paddle oscillates. One arm per
    projectMode and one with wedgePlane, each with its own wrong form (OpenFOAM against the wrong form at step 20):
      nearest      the nearest point on the plane; wrong: a plain slip, no projection: 9.046e-02 (U internal)
      pointNormal  both ways along the floor's point normals; wrong: nearest, along the plane's normal:
                   1.447e-02 (cellDisplacement outlet)
      fixedNormal  both ways along projectDirection (0.3 1 0); wrong: pointNormal: 9.795e-02 (U internal)
      wedgePlane   fixedNormal along y with z (the empty direction) knocked out and put back; wrong: wedgePlane dropped,
                   the front and back corners hitting the tilted plane at different heights: 9.407e-02 (cellDisplacement
                   outlet)
    OpenFOAM against itself with the plane moved by 1e-12 (relative): 1.0e-12, 1.4e-12, 1.4e-12, 1.1e-12 in the four
    arms, so no point sits on a knife edge (SMALL's on-the-surface test, the rays' ends). A nearby plane: its tilt
    0.2 -> 0.22 (nearest, fixedNormal; pointNormal its third point 0.5 mm lower) 9.9e-03, 1.7e-02, 9.7e-03; under
    wedgePlane the tilt across z moves nothing (6.1e-13: it is knocked out, as it should be), and the plane 0.5 mm
    higher 9.4e-03 (local premise, OpenFOAM v2412).
    restart: the condition keeps nothing of its own; the point field and the cell field are written and read back, and
    the slip's value is evaluated again from the read cells on the start mesh (basicSymmetryFvPatchField.C:58-68): both
    codes restart half way"""
    return [
        floor_arm('nearest',
                  surface_slip(PLANE_FLOOR, 'nearest'),
                  'type slip;'),
        floor_arm('pointNormal',
                  surface_slip(PLANE_FLOOR_EMBEDDED, 'pointNormal'),
                  surface_slip(PLANE_FLOOR_EMBEDDED, 'nearest')),
        floor_arm('fixedNormal',
                  surface_slip(PLANE_FLOOR_EQUATION, 'fixedNormal', 'projectDirection (0.3 1 0);'),
                  surface_slip(PLANE_FLOOR_EQUATION, 'pointNormal')),
        floor_arm('wedgePlane',
                  surface_slip(PLANE_FLOOR, 'fixedNormal', 'projectDirection (0 1 0); wedgePlane 2;'),
                  surface_slip(PLANE_FLOOR, 'fixedNormal', 'projectDirection (0 1 0);'))], tank()


def b_lumped_point_displacement(fx, base):
    """lumpedPointDisplacement: the paddle moved by a lumpedPointMovement model coupled to an external structural code
    (lumpedPointDisplacementPointPatchVectorField.C, constant/lumpedPointMovement). Wrong: fixedValue at rest"""
    return [paddle_arm('paddle', 'type lumpedPointDisplacement; value uniform (0 0 0);',
                       'type fixedValue; value uniform (0 0 0);')], tank()


def b_uniform_interpolated_displacement(fx, base):
    """uniformInterpolatedDisplacement: the named point field, read from every time directory that holds it and
    weighted in time (uniformInterpolatedDisplacementPointPatchVectorField.C:111-256). The fixture starts from
    latestTime, so no time after 0 can hold a sample; the field is staged in constant/ and in 0/ instead, which
    fileOperation::sortTimes lists as two samples at time 0, constant's first. linearInterpolationWeights takes the last
    sample strictly below the time (findLower), so every step of the run reads 0/'s and none reads constant's: a port
    that listed the times in another order, or took the first sample, moves the paddle backwards. 0/'s inlet is a
    fixedValue at twice its internal field, which the condition reads only through the loaded field's
    correctBoundaryConditions (:204-217). What this does NOT show: the linear blend between two distinct times.
    The paddle holds its place from the first step, so the far wall oscillates (as in the zeroFixedValue row) to keep
    the flow and meshPhi alive to the end: with both walls still, meshPhi at the end was round-off on both sides
    (about 1e-18), which a relative L2 reads as 1.9 (job 6778242). Wrong: fixedValue at rest"""
    right = ('type uniformInterpolatedDisplacement; field pointDisplacementSource; interpolationScheme linear; '
             'value uniform (0 0 0);')
    wrong = 'type fixedValue; value uniform (0 0 0);'
    far = 'type oscillatingDisplacement; amplitude (%r 0 0); omega %r; value uniform (0 0 0);' % (AMP, OMEGA)
    rest = [('outlet', 'type zeroGradient;'),
            ('top', 'type zeroGradient;'),
            ('bottom', 'type zeroGradient;'),
            ('frontAndBack', 'type empty;')]

    def moving(paddle):
        return point_field('pointVectorField', 'pointDisplacement', '[0 1 0 0 0 0 0]', ZERO_V, [
            ('inlet', paddle),
            ('outlet', far),
            ('top', 'type zeroGradient;'),
            ('bottom', 'type zeroGradient;'),
            ('frontAndBack', 'type empty;')])
    a = rows.arm('paddle', 'pointDisplacement', 'inlet', TANK, [])
    a['internal'] = {'U': 'uniform (0 0 0)'}
    a['edits'] = TANK + [('U', 'outlet', 'type movingWallVelocity; value uniform (0 0 0);')]
    # the sample every step reads: the paddle two centimetres forward, through its fixedValue
    source = point_field('pointVectorField', 'pointDisplacementSource', '[0 1 0 0 0 0 0]', '(%r 0 0)' % AMP,
                         [('inlet', 'type fixedValue; value uniform (%r 0 0);' % (2 * AMP))] + rest)
    # the sample no step reads: a centimetre back
    shadow = point_field('pointVectorField', 'pointDisplacementSource', '[0 1 0 0 0 0 0]', '(%r 0 0)' % -AMP,
                         [('inlet', 'type zeroGradient;')] + rest)
    a['system'] = {'../0/pointDisplacement': moving(right),
                   '../0/pointDisplacementSource': source}
    a['wrong_system'] = {'../0/pointDisplacement': moving(wrong)}
    return [a], tank({'pointDisplacementSource': shadow})


# ---- pimpleFoam and rhoCentralFoam: the moving top wall ----------------------------------------------------------------

def channel_edits(fx):
    return [('U', 'top', 'type movingWallVelocity; value uniform (0 0 0);'),
            ('U', 'bottom', 'type movingWallVelocity; value uniform (0 0 0);')]


def vcl_file(walls):
    patches = [('inlet', 'type zeroGradient;'), ('outlet', 'type zeroGradient;')] + list(walls)
    patches.append(('frontAndBack', 'type empty;'))
    return point_field('pointScalarField', 'pointMotionUy', '[0 1 -1 0 0 0 0]', '0', patches)


def wall_arm(fx, name, right, wrong):
    a = rows.arm(name, 'pointMotionUy', 'top', channel_edits(fx), [])
    bottom = ('bottom', 'type fixedValue; value uniform 0;')
    a['system'] = {'../0/pointMotionUy': vcl_file([('top', right), bottom])}
    a['wrong_system'] = {'../0/pointMotionUy': vcl_file([('top', wrong), bottom])}
    return a


def channel(fx, constant=None):
    c = {'dynamicMeshDict': dynamic_mesh('velocityComponentLaplacian', 'component y;\ndiffusivity uniform;')}
    c.update(constant or {})
    solve = """
solvers
{
    cellMotionUy { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }
    cellMotionUyFinal { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }
"""
    if fx['app'] == 'pimpleFoam':
        # correctPhi defaults to mesh.dynamic() (createDyMControls.H), so pcorr is solved
        solve += '    "pcorr.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }\n'
    solve += '}\n'
    base = sorted(fixtures.base_fields(fx).keys())
    return {'constant': c, 'solution': solve,
            'schemes': 'laplacianSchemes { laplacian(diffusivity,cellMotionU) Gauss linear uncorrected; }\n',
            'compare': base + ['meshPhi', 'pointMotionUy', 'cellMotionUy', 'polyMesh/points'], 'point_fields': True}


def velocity_file(top):
    return point_field('pointVectorField', 'pointMotionU', '[0 1 -1 0 0 0 0]', ZERO_V, [
        ('inlet', 'type zeroGradient;'),
        ('outlet', 'type zeroGradient;'),
        ('top', top),
        ('bottom', 'type fixedValue; value uniform (0 0 0);'),
        ('frontAndBack', 'type empty;')])


def velocity_laplacian(fx, name, right, wrong):
    """the vector conditions' rows: velocityLaplacian on pointMotionU (velocityLaplacianFvMotionSolver.C)"""
    a = rows.arm(name, 'pointMotionU', 'top', channel_edits(fx), [])
    a['system'] = {'../0/pointMotionU': velocity_file(right)}
    a['wrong_system'] = {'../0/pointMotionU': velocity_file(wrong)}
    solve = """
solvers
{
    cellMotionU { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }
    cellMotionUFinal { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }
"""
    if fx['app'] == 'pimpleFoam':
        solve += '    "pcorr.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }\n'
    solve += '}\n'
    base = sorted(fixtures.base_fields(fx).keys())
    return [a], {'constant': {'dynamicMeshDict': dynamic_mesh('velocityLaplacian', 'diffusivity uniform;')},
                 'solution': solve,
                 'schemes': 'laplacianSchemes { laplacian(diffusivity,cellMotionU) Gauss linear uncorrected; }\n',
                 'compare': base + ['meshPhi', 'pointMotionU', 'cellMotionU', 'polyMesh/points'],
                 'point_fields': True}


def wall_stroke(fx):
    """(amplitude in m, omega in rad/s): about 2 rad over the run, the wall's stroke a third of a cell"""
    return 0.01, 2.0 / run_time(fx)


def b_oscillating_velocity(fx, base):
    """oscillatingVelocity: the velocity that puts the wall's points at p0 + amplitude*sin(omega*t) at the end of the
    step, (p0 + amplitude*sin(omega*t) - localPoints)/deltaT (oscillatingVelocityPointPatchVectorField.C). Wrong: the
    wall at rest"""
    amp, omega = wall_stroke(fx)
    right = 'type oscillatingVelocity; amplitude (0 %r 0); omega %r; value uniform (0 0 0);' % (amp, omega)
    return velocity_laplacian(fx, 'top_wall', right, 'type fixedValue; value uniform (0 0 0);')


def b_oscillating_velocity_regex(fx, base):
    """oscillatingVelocity's row with laplacian(diffusivity,cellMotionU) given by the pattern
    "laplacian\\(diffusivity,cellMotionU\\)" Gauss linear uncorrected beside the corrected default. Wrong: the wall at rest"""
    arms, spec = b_oscillating_velocity(fx, base)
    old = 'laplacian(diffusivity,cellMotionU) Gauss linear uncorrected'
    assert old in spec['schemes']
    spec['schemes'] = spec['schemes'].replace(old, '"laplacian\\(diffusivity,cellMotionU\\)" Gauss linear uncorrected')
    arms[0]['name'] = 'top_wallRegex'
    return arms, spec


def b_oscillating_velocity_broad(fx, base):
    """oscillatingVelocity's row with the motion's laplacian given by "laplacian\\(diffusivity,cell.*\\)", which no flow
    laplacian can match, Gauss linear uncorrected beside the corrected default. Wrong: the wall at rest"""
    arms, spec = b_oscillating_velocity(fx, base)
    old = 'laplacian(diffusivity,cellMotionU) Gauss linear uncorrected'
    assert old in spec['schemes']
    spec['schemes'] = spec['schemes'].replace(old, '"laplacian\\(diffusivity,cell.*\\)" Gauss linear uncorrected')
    arms[0]['name'] = 'top_wallBroad'
    return arms, spec


MOVING_DDTCORR = (('ddtCorr_backward', 'backward', 'interpolate(((2*U_0)-(0.5*U_0_0)))'),
                  ('ddtCorr_cn', 'CrankNicolson 0.9', 'interpolate((((1.9|deltaT)*U_0)+(0.9*ddtCorrDdt0(U))))'))


def b_oscillating_velocity_ddtcorr(fx, base):
    """oscillatingVelocity's moving channel under backward and CrankNicolson 0.9, whose ddtCorr interpolates U's old
    times by fvc::interpolate on a moving mesh (backwardDdtScheme.C:719-730, CrankNicolsonDdtScheme.C:1247-1253), that
    name cubic. OpenFOAM against no entry: p 5.4e-04 backward, 5.5e-04 CrankNicolson. Refused by name"""
    import re
    arms, spec = b_oscillating_velocity(fx, base)
    s = fixtures.schemes(fx, spec['schemes'])
    out = []
    for name, scheme, key in MOVING_DDTCORR:
        t = s.replace('ddtSchemes { default Euler; }', 'ddtSchemes { default %s; }' % scheme)
        t = t.replace('interpolationSchemes\n{\n    default linear;\n}',
                      'interpolationSchemes\n{\n    default linear;\n    %s cubic;\n}' % key)
        assert scheme in t and key in t
        a = rows.arm(name, 'pointMotionU', 'top', arms[0]['edits'], [])
        a['system'] = {'fvSchemes': t, '../0/pointMotionU': arms[0]['system']['../0/pointMotionU']}
        a['refused'] = r'interpolationSchemes `%s cubic` answers' % re.escape(key)
        out.append(a)
    return out, spec


def b_angular_oscillating_velocity(fx, base):
    """angularOscillatingVelocity: the velocity that turns the wall's points about its left end to angle0 +
    amplitude*sin(omega*t) by the end of the step (angularOscillatingVelocityPointPatchVectorField.C). Wrong: angle0
    dropped"""
    amp, omega = wall_stroke(fx)
    form = ('type angularOscillatingVelocity; axis (0 0 1); origin (0 %r 0); angle0 %r; amplitude %r; omega %r; '
            'value uniform (0 0 0);')
    return velocity_laplacian(fx, 'top_wall', form % (H, 0.004, amp, omega), form % (H, 0.0, amp, omega))


TYPES = {
    'oscillatingDisplacement': ('lam', b_oscillating_displacement, 'interFoam', True),
    'angularOscillatingDisplacement': ('lam', b_angular_oscillating_displacement, 'interFoam', True),
    'waveDisplacement': ('lam', b_wave_displacement, 'interFoam', True),
    'solidBodyMotionDisplacement': ('lam', b_solid_body_motion_displacement, 'interFoam', True),
    'waveMaker': ('lam', b_wave_maker, 'interFoam', True),
    'edgeSlipDisplacement': ('lam', b_edge_slip_displacement, 'interFoam', False),
    'pointAttraction': ('lam', b_point_attraction, 'interFoam', False),
    'surfaceDisplacement': ('lam', b_surface_displacement, 'interFoam', True),
    'surfaceSlipDisplacement': ('lam', b_surface_slip_displacement, 'interFoam', True),
    'lumpedPointDisplacement': ('lam', b_lumped_point_displacement, 'interFoam', False),
    # restart: the samples' times are listed and their interpolation weights taken at the time of the first update
    # (uniformInterpolatedDisplacementPointPatchVectorField.C:122-160), from the case's time directories as they then
    # stand, so a restart lists them again from its own write
    'uniformInterpolatedDisplacement': ('lam', b_uniform_interpolated_displacement, 'interFoam', True),
    'timeVaryingUniformFixedValue': ('lam', b_time_varying_uniform_fixed_value, 'interFoam pimpleFoam rhoCentralFoam',
                                     True),
    'zeroFixedValue': ('lam', b_zero_fixed_value, 'interFoam pimpleFoam rhoCentralFoam', False),
    'value': ('lam', b_value, 'interFoam pimpleFoam rhoCentralFoam', False),
    'exprValue': ('lam', b_expr_value, 'interFoam pimpleFoam rhoCentralFoam', False),
    'oscillatingVelocity': ('lam', b_oscillating_velocity, 'pimpleFoam rhoCentralFoam', True),
    'angularOscillatingVelocity': ('lam', b_angular_oscillating_velocity, 'pimpleFoam rhoCentralFoam', True),
    'oscillatingVelocity-cellMotionURegex': ('lam', b_oscillating_velocity_regex, 'pimpleFoam', False),
    'oscillatingVelocity-cellMotionUBroad': ('lam', b_oscillating_velocity_broad, 'pimpleFoam', False),
    'oscillatingVelocity-ddtCorr': ('lam', b_oscillating_velocity_ddtcorr, 'pimpleFoam', False),
}


# Every interFoam point row runs the case's own pressure solver (BRAE_PRESSURE_CASE_SOLVER, which selects the linear
# solver of p_rgh and of correctPhi's pcorr, nothing else), as interFoam's other tests do. Five pass the bound only
# with it; three pass the default path too, but at 0.40 to 0.98 of the bound by the same mechanism, which any change
# to the AMG-PCG's iterate would move across it, so their default-path figures are recorded here instead. On the
# default path brae solves them with its AMG-PCG and OpenFOAM with the case's PCG/DIC, both to 1e-12: two iterates of one
# system, which the free surface over the moving wall carries into Uf on the atmosphere patch. Each row's own patch stays
# within 1.7e-10 on the default path; the motion fields (pointDisplacement, cellDisplacement, the mesh points) within
# round-off. As the wave rows (rows_waves.py). Figures: GATE (and RESTART where the row has one), Arrhenius 6778242
# (default path) and 6778245 (case solver), brae b689da959d1048b7.
def _why(default, case):
    return ('default path %s: brae\'s AMG-PCG and the case\'s PCG/DIC stop at different iterates of the same p_rgh '
            'and pcorr systems and the free surface over the moving wall carries the difference into Uf; with the '
            'case\'s solver %s (Arrhenius 6778242, 6778245)' % (default, case))


CASE_SOLVER = {
    'interFoam/angularOscillatingDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('1.43e-8 (Uf top; the inlet 7.8e-11), restart 1.43e-8', '7.1e-13, restart 5.7e-13')),
    'interFoam/oscillatingDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('2.67e-8 (Uf top; the inlet 1.6e-10), restart 2.67e-8', '9.1e-13, restart 6.4e-13')),
    'interFoam/solidBodyMotionDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('7.55e-8 (Uf top, the multi arm; linear 4.23e-8, oscillatingLinear 2.67e-8, the three rotations '
             '1.0e-9 to 2.2e-9; every inlet within 1.7e-10), restarts the same',
             '3.2e-12 (the multi arm), restart 3.7e-12')),
    'interFoam/waveMaker': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('1.88e-7 (Uf top, the solitary arm; flap 1.08e-7, piston 2.34e-8, secondOrder 2.34e-8; every inlet '
             'within 1.7e-10), restart 1.88e-7', '7.5e-12 (the solitary arm), restart 7.2e-12')),
    'interFoam/zeroFixedValue': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('2.67e-8 (Uf top; the outlet 2.6e-12)', '8.7e-13')),
    'interFoam/timeVaryingUniformFixedValue': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('9.77e-9, 0.98 of the bound, restart 9.77e-9 (the same in 6778242 and 6778495)',
             '5.7e-13, restart 5.3e-13 (6778496)')),
    'interFoam/waveDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('8.23e-9, 0.82 of the bound, restart 8.23e-9 (6778495)', '3.1e-13 (6778496)')),
    'interFoam/uniformInterpolatedDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        _why('4.05e-9 (6778495)', '2.4e-10 (6778496)')),
    # the paddle of oscillatingDisplacement's row, whose default-path figure (2.67e-8, Uf top) this row's repeats
    'interFoam/surfaceSlipDisplacement': (
        'BRAE_PRESSURE_CASE_SOLVER',
        'default path 2.65e-8 to 2.88e-8 (Uf top; the floor within 3.3e-10), restarts the same (Arrhenius 6825619): '
        'brae\'s AMG-PCG and the case\'s PCG/DIC stop at different iterates of the same p_rgh and pcorr systems and the '
        'free surface over the moving wall carries the difference into Uf; with the case\'s solver 7.2e-13 to '
        '1.03e-12, restarts 7.9e-13 to 9.0e-13 (Arrhenius 6826243)'),
}
