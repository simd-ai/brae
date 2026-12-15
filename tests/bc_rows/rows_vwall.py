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
    leaves by, p_rgh a total pressure; supersonic: the top opened to the ambient pressure). Wrong form
    pressureInletOutletVelocity, the inflow's tangential velocity held at zero and its normal one the cell's"""
    t = 'pressureInletOutletParSlipVelocity'
    if fx['fluid'] == 'supersonic':
        e = rows.open_patch(base, fx, 'top', piov_entry(t))
        e = [x for x in e if x[0] != 'p'] + [('p', 'top', 'type fixedValue; value uniform 100000;')]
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
    open top, the atmosphere), turning about the z axis at a rate whose tangential velocity on the top is half the
    inlet speed (-omega ^ r = (omega y, -omega x, 0), y the top's height). Wrong form pressureInletOutletVelocity, the
    rotation left out"""
    t = 'rotatingPressureInletOutletVelocity'
    om = 0.5 * rows.u_speed(fx) / fixtures.H
    rot = 'type %s; omega (0 0 %r); value uniform (0 0 0);' % (t, om)
    plain = 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    if fx['fluid'] == 'twoPhase':
        return [rows.arm('U_top', 'U', 'top', [('U', 'top', rot)], [('U', 'top', plain)])]
    comp = fx['fluid'] in ('compressible', 'supersonic')
    if fx['fluid'] == 'supersonic':
        p0 = 100000.0
    else:
        p0 = (100000 if comp else 0) + 0.5 * rows.u_speed(fx) ** 2 * (1.16 if comp else 1)
    e = rows.freestream_top(fx, base, rot, 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0))
    return [rows.arm('U_top', 'U', 'top', e, [('U', 'top', plain)], {'top': 'patch'})]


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
