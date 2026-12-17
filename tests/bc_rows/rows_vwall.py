"""The velocity conditions of walls, slip and mixed patches (unit U12, half B): one row per (solver, type), each arm the
condition where the fixture's flow acts on it and its nearest plausible wrong form (the user's decision D5, 2026-12-14).
rows.py reads TYPES here (unit_types). Every behaviour cited below is OpenFOAM v2412's
(src/finiteVolume/fields/fvPatchFields/derived/... unless another directory is named).

rotatingWallVelocity, freestream and freestreamVelocity in rhoCentralFoam are rows.py's own rows (the solver is already
in their lists); this file adds the seven types those rows do not cover.
"""
import fixtures
import rows


def wall_normal_sign(p):
    """the outward normal of the fixture's wall along y: +1 on the top, -1 on the floor"""
    return 1.0 if p == 'top' else -1.0


# ---------------------------------------------------------------------------------------------------------------------
# partialSlip: a transform condition, value = lerp((I - nn) & U_c, refValue, valueFraction) at every evaluate
# (partialSlipFvPatchField.C:160-184); valueFraction is mandatory, refValue read if present and zero otherwise (:74, :80)

def b_partial_slip(fx, base):
    """two arms on the wall. A fraction 0.3 of the way from slip to a still wall; wrong form slip, the fraction left
    out. The same with refValue, a wall sliding at half the inlet speed (the reference the fraction pulls towards);
    wrong form the same partialSlip without it, refValue left at its zero default"""
    p = rows.wall(fx)
    v = rows.wall_speed(fx)
    a = rows.arm('U_' + p, 'U', p, [('U', p, 'type partialSlip; valueFraction uniform 0.3;')],
                 [('U', p, 'type slip;')])
    r = rows.arm('U_' + p + '_refValue', 'U', p,
                 [('U', p, 'type partialSlip; valueFraction uniform 0.3; refValue uniform (%r 0 0);' % v)],
                 [('U', p, 'type partialSlip; valueFraction uniform 0.3;')])
    return [a, r]


# ---------------------------------------------------------------------------------------------------------------------
# fixedNormalSlip: a transform condition, value = n (n & fixedValue) + (I - nn) & U_c (fixedNormalSlipFvPatchField.C
# :148-168), fixedValue mandatory (:71)

def b_fixed_normal_slip(fx, base):
    """the wall drawing the flow out through it at 2 % of the inlet speed, slipping along it. Wrong form: slip, the
    normal velocity left out"""
    p = rows.wall(fx)
    s = wall_normal_sign(p) * 0.02 * rows.u_speed(fx)
    return [rows.arm('U_' + p, 'U', p, [('U', p, 'type fixedNormalSlip; fixedValue uniform (0 %r 0);' % s)],
                     [('U', p, 'type slip;')])]


# ---------------------------------------------------------------------------------------------------------------------
# translatingWallVelocity: a fixedValue whose value is U(t) less its normal component, set at construction (the value
# entry is not read, :55-60) and at every updateCoeffs (:66-80)

def b_translating_wall(fx, base):
    """the wall sliding at half the inlet speed, the condition's U leaning out of the wall by a tenth of that. Wrong
    form: fixedValue at U, the normal component left in"""
    p = rows.wall(fx)
    v = rows.wall_speed(fx)
    un = wall_normal_sign(p) * 0.1 * v
    return [rows.arm('U_' + p, 'U', p, [('U', p, 'type translatingWallVelocity; U constant (%r %r 0);' % (v, un))],
                     [('U', p, 'type fixedValue; value uniform (%r %r 0);' % (v, un))])]


# ---------------------------------------------------------------------------------------------------------------------
# fixedShearStress (src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/fixedShearStress): a fixedValue whose
# value is tauHat (tauHat & (tau/(deltaCoeffs nuEff) + U_c)) at every updateCoeffs (:99-126), from the turbulence
# model's nuEff on the patch; the value entry is not read, the patch starts at its cells' values (:55-60)

def b_fixed_shear_stress(fx, base):
    """the wall pulling the flow along at a stress of a tenth of the inlet's dynamic head (kinematic). Wrong form: slip,
    the stress left out"""
    p = rows.wall(fx)
    tau = 0.1 * 0.5 * rows.u_speed(fx) ** 2
    if fx['fluid'] == 'twoPhase':
        # The condition's wall value is tau/(deltaCoeffs nuEff) + U_c (fixedShearStressFvPatchVectorField.C:118-123),
        # and under the laminar water (nu 1e-6, deltaCoeffs 2 NY/H = 64) a tenth of the dynamic head, 2e-3, is a wall at
        # 31 m/s under a 0.2 m/s inflow. Driven so, the outlet's second face reverses (Ux -0.0055 in its cell at step 7)
        # and its flux sits at 0 or -1.7e-21, which U's inletOutlet there switches on (valueFraction neg(phi),
        # inletOutletFvPatchField.C:124): OpenFOAM against itself with tau moved by one ulp, or U by 1e-15, jumps to
        # 2.3e-02 on the outlet's U at step 8 and is 1.12e-03 apart at step 20. Here the stress whose wall value runs at
        # the inlet speed over the cells, nu U deltaCoeffs = 1.28e-5: OpenFOAM against itself at step 20 is 3.6e-14 (tau
        # moved by one ulp) and 5.1e-13 (U by 1e-12), and 3.0e-14 / 5.1e-13 at half the stress, 7.5e-14 / 5.2e-13 at
        # twice it, and 5.3e-10 with p_rgh and pcorr solved by GAMG in place of PCG-DIC (7.4e-10 at step 5, so not
        # growing); the premise (against slip) is 6.2e-03 on the outlet's U (3.1e-03 and 1.2e-02 at half and twice;
        # local OpenFOAM v2412, 2026-12-16)
        nu_water = 1e-6
        tau = nu_water * rows.u_speed(fx) * 2.0 * fixtures.NY / fixtures.H
    return [rows.arm('U_' + p, 'U', p, [('U', p, 'type fixedShearStress; tau (%r 0 0); value uniform (0 0 0);' % tau)],
                     [('U', p, 'type slip;')])]


# ---------------------------------------------------------------------------------------------------------------------
# fixedNormalInletOutletVelocity: directionMixed, refValue the normalVelocity sub-condition's value, valueFraction nn,
# and I on an inflow face under fixTangentialInflow (fixedNormalInletOutletVelocityFvPatchVectorField.C:121-143);
# fixTangentialInflow is mandatory (:34, dict.lookup), its null constructor's value true (:12)

def fniov(fix, u_ref):
    return ('type fixedNormalInletOutletVelocity; fixTangentialInflow %s; '
            'normalVelocity { type fixedValue; value uniform %s; } value uniform %s;' % (fix, u_ref, u_ref))


def b_fixed_normal_inlet_outlet(fx, base):
    """the variant fixTangentialInflow (the user's definition (f)) on the inlet, where every face takes flow in: false,
    the normal component fixed to normalVelocity's and the tangential taken from the cell; normalVelocity leaning a
    fifth of the inlet speed along the inlet, which only `true` fixes. Wrong form: true, the key's other value (it has
    no default to leave it at). And, where the flow leaves (the outlet, single phase): true, so the normal component is
    fixed and the tangential free; wrong form fixedValue at normalVelocity's value, the tangential held"""
    u = rows.u_speed(fx)
    lean = '(%r %r 0)' % (u, 0.2 * u)
    arms = [rows.arm('U_inlet_fixTangentialInflow', 'U', 'inlet', [('U', 'inlet', fniov('false', lean))],
                     [('U', 'inlet', fniov('true', lean))])]
    # ...and `true` on the inlet, the key's other value as an arm (valueFraction n n + neg(phi)(I - n n), .C:155-177: on
    # the inflow every component fixed); the outlet's arm runs `true` where no face takes flow in, which leaves it the
    # form `false` gives. Wrong: false
    arms.append(rows.arm('U_inlet_fixTangentialInflow_true', 'U', 'inlet', [('U', 'inlet', fniov('true', lean))],
                         [('U', 'inlet', fniov('false', lean))]))
    if fx['fluid'] != 'twoPhase':
        out = '(%r 0 0)' % u
        arms.append(rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', fniov('true', out))],
                             [('U', 'outlet', 'type fixedValue; value uniform %s;' % out)]))
    return arms


# ---------------------------------------------------------------------------------------------------------------------
# pressureInletOutletParSlipVelocity: mixed, refValue the cell's tangential velocity plus the flux's normal velocity
# (phi/magSf, or phi/(rho magSf) for a mass flux), valueFraction neg(phi)
# (pressureInletOutletParSlipVelocityFvPatchVectorField.C:117-156); the value entry is mandatory (:83)

def piov_entry(typ, extra=''):
    return 'type %s; %svalue uniform (0 0 0);' % (typ, extra)


def b_par_slip(fx, base):
    """where a pressure condition lets the flow in: the inlet under a total pressure (interFoam: the outlet the water
    leaves by, p_rgh a total pressure; supersonic: the top opened and held at 1.2 bar over the 1 bar stream). Wrong form
    pressureInletOutletVelocity, the inflow's tangential velocity held at zero and its normal one the cell's"""
    t = 'pressureInletOutletParSlipVelocity'
    if fx['fluid'] == 'supersonic':
        # The top held at 1.2 bar over the stream's 1 bar pushes flow in through every top face from the first step on
        # (U_b . n < 0 on all 40 faces at steps 1, 2, 3, 5, 10, 50, 100 and 200), so valueFraction neg(phi) is 1
        # everywhere and the tangential part of the cells' velocity is what the condition adds. At the stream's own 1
        # bar the stream runs along the top, phi there is near zero and its sign switches faces between the two
        # branches: OpenFOAM against itself with p moved by 1e-15 (relative) drifted by 1.8e-10 at step 75, 2.4e-06 at
        # 100 and 3.7e-02 at 200 (U moved by 1e-12: 3.3e-02), the size of the 4.1e-02 brae measured there (Arrhenius
        # 6800861). At 1.2 bar OpenFOAM against itself at step 200 is 5.1e-14 (p moved by 1e-15) and 1.4e-12 (U by
        # 1e-12), and 5.4e-14 / 2.4e-12 at 1.1 bar; the premise (against pressureInletOutletVelocity, the tangential
        # inflow held at zero) is 8.7e-01 on the top's U (7.4e-01 at 1.1 bar). 1.5 bar stops OpenFOAM's run before step
        # 100 (local OpenFOAM v2412, 2026-12-16). The permeable inlet's arm (rows.py b_permeable_alpha_piov) is pushed
        # in the same way, for the same reason
        e = rows.open_patch(base, fx, 'top', piov_entry(t))
        e = [x for x in e if x[0] != 'p'] + [('p', 'top', 'type fixedValue; value uniform 120000;')]
        return [rows.arm('U_top', 'U', 'top', e, [('U', 'top', piov_entry('pressureInletOutletVelocity'))],
                         {'top': 'patch'})]
    if fx['fluid'] == 'twoPhase':
        e = [('p_rgh', 'outlet', 'type totalPressure; p0 uniform 0; value uniform 0;'),
             ('U', 'outlet', piov_entry(t))]
        return [rows.arm('U_outlet', 'U', 'outlet', e, [('U', 'outlet', piov_entry('pressureInletOutletVelocity'))])]
    comp = fx['fluid'] == 'compressible'
    p0 = (100000 if comp else 0) + 0.6 * rows.u_speed(fx) ** 2 * (1.16 if comp else 1)
    e = [('p', 'inlet', 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0)),
         ('U', 'inlet', 'type %s; value uniform (%r 0 0);' % (t, rows.u_speed(fx)))]
    return [rows.arm('U_inlet', 'U', 'inlet', e,
                     [('U', 'inlet', 'type pressureInletOutletVelocity; value uniform (%r 0 0);' % rows.u_speed(fx))])]


# ---------------------------------------------------------------------------------------------------------------------
# rotatingPressureInletOutletVelocity: pressureInletOutletVelocity whose refValue is the tangential part of
# -omega ^ (Cf - axis (axis & Cf)), omega a Function1 evaluated once, at construction
# (rotatingPressureInletOutletVelocityFvPatchVectorField.C:35-50, :92-94)

def b_rotating_piov(fx, base):
    """the top opened to a total pressure above the channel's, so the flow comes in through it (interFoam: its own
    open top, the atmosphere; supersonic: held at 1.2 bar over the 1 bar stream), turning about the z axis at a rate
    whose tangential velocity on the top is half the inlet speed (-omega ^ r = (omega y, -omega x, 0), y the top's
    height). Wrong form pressureInletOutletVelocity, the rotation left out"""
    t = 'rotatingPressureInletOutletVelocity'
    om = 0.5 * rows.u_speed(fx) / fixtures.H
    rot = 'type %s; omega (0 0 %r); value uniform (0 0 0);' % (t, om)
    plain = 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    if fx['fluid'] == 'twoPhase':
        return [rows.arm('U_top', 'U', 'top', [('U', 'top', rot)], [('U', 'top', plain)])]
    comp = fx['fluid'] in ('compressible', 'supersonic')
    if fx['fluid'] == 'supersonic':
        # The top held at 1.2 bar over the stream's 1 bar, as the parSlip arm's (b_par_slip), pushes flow in through
        # every top face for the first 126 steps, and where it later lets flow out (10 faces at step 200) the flux is
        # far from zero: the smallest |U_y| on the top over all 200 steps is 1.9e-02 m/s (step 182), so neg(phi)
        # (pressureInletOutletVelocityFvPatchVectorField.C:180) picks the same faces in every run. Under a total
        # pressure of 1 bar the inflow's p0 - 0.5 rho |U|^2 (totalPressureFvPatchScalarField.C:174) sits under the
        # stream's own level, the top's U_y is round-off from step 4 (|U_y| 8e-16..1e-13, signs mixed), and OpenFOAM
        # against itself at step 200 drifted by 4.860e-03 with U moved by 1e-12 (relative) and 2.133e-02 with p moved
        # by 1e-15, the size of the 3.538e-03 brae measured there (Arrhenius 6806947). At 1.2 bar OpenFOAM against
        # itself at step 200 is 3.5e-12 (U by 1e-12) and 5.1e-13 (p by 1e-15), and 4.5e-12 / 4.9e-14 at 1.1 bar; the
        # premise (against pressureInletOutletVelocity, the rotation left out) is 4.88e-01 on the top's U (4.26e-01 at
        # 1.1 bar) (local OpenFOAM v2412, 2026-12-16)
        e = rows.freestream_top(fx, base, rot, 'type fixedValue; value uniform 120000;')
        return [rows.arm('U_top', 'U', 'top', e, [('U', 'top', plain)], {'top': 'patch'})]
    p0 = (100000 if comp else 0) + 0.5 * rows.u_speed(fx) ** 2 * (1.16 if comp else 1)
    e = rows.freestream_top(fx, base, rot, 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0))
    arms = [rows.arm('U_top', 'U', 'top', e, [('U', 'top', plain)], {'top': 'patch'})]
    if fx['fluid'] == 'incompressible' and not fx['transient']:
        # SIMPLE has no steady state with this top: its faces take flow in and let it out in a pattern that changes at
        # every iteration (Ux's initial residual 0.15-0.4), and over the 20 iterations OpenFOAM's run carries a change
        # in its input forward about 200-fold (U moved by 1e-12, relative: 2.1e-10 at iteration 20; by 1e-15: 2.1e-11).
        # A p solve stopped at 1e-12 leaves its solver's own error of that size at every iteration, and two solvers
        # stopped there part by more than the bound: PCG-DIC against GAMG is 1.16e-08 at iteration 20 (5.3e-08 and
        # 1.2e-08 for a top at 25 and 5), as brae's AMG-PCG was 1.028e-08 from GAMG (Arrhenius 6798080). Solved to
        # 1e-14, which GAMG reaches in 30-41 iterations and PCG-DIC in 49-53, PCG-DIC against GAMG is 8.0e-11 (5.0e-10
        # at 25, 1.1e-10 at 5), and to 1e-15 2.0e-11; the premise (against pressureInletOutletVelocity) stays 5.69e+00
        # on k (local OpenFOAM v2412, 2026-12-16). The p entry is restated whole, so it reads the same whether
        # OpenFOAM's merge or a replacement takes it; the pimple fixture's arm, transient and green at 5.5e-12, keeps
        # the fixture's 1e-12
        tight = fixtures.PTIGHT.replace('tolerance 1e-12;', 'tolerance 1e-14;')
        return arms, {'solution': 'solvers\n{\n    "(p|pFinal)" { solver GAMG; smoother GaussSeidel; %s }\n}\n' % tight}
    return arms


TYPES = {
    'partialSlip': ('any', b_partial_slip, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fixedNormalSlip': ('any', b_fixed_normal_slip, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                        False),
    'translatingWallVelocity': ('any', b_translating_wall,
                                'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fixedShearStress': ('any', b_fixed_shear_stress, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                         False),
    'fixedNormalInletOutletVelocity': ('any', b_fixed_normal_inlet_outlet,
                                       'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'pressureInletOutletParSlipVelocity': ('any', b_par_slip,
                                           'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'rotatingPressureInletOutletVelocity': ('any', b_rotating_piov,
                                            'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
}
