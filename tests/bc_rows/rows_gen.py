"""The generic conditions (unit U14) and the Function1 forms they take (I3): one row per (solver, type), each arm the
condition where the fixture's flow acts on it and its nearest plausible wrong form (the user's decision D5,
2026-12-14). rows.py reads TYPES here (unit_types). Every behaviour cited below is OpenFOAM v2412's
(src/finiteVolume/fields/fvPatchFields/... unless another directory is named).

The Function1 forms an arm writes are the ones brae reads (constant, uniform, a bare value, table, polynomial); a
condition's form that brae does not evaluate is refused by name where the patch is built, and is not an arm here.
"""
import fixtures
import rows


def t_end(fx):
    """the time the row's last step ends at: 20 iterations of a steady solver, 20 steps (200 supersonic) of the
    fixture's time step"""
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    if not fx['transient']:
        return float(steps)
    return steps * fixtures.time_step(fx)


def gradient_target(fx, base):
    """fixedGradient's scalar arm (rows.b_fixed_gradient): the field, patch, the gradient and the patch's value"""
    f, p, g = {
        'incompressible': ('p', 'inlet', 100),
        'compressible': ('T', 'top', 2000),
        'twoPhase': ('p_rgh', 'outlet', 100),
        'supersonic': ('T', 'top', 2000),
    }[fx['fluid']]
    return f, p, g, rows.base_value(base, f, p)


# ---------------------------------------------------------------------------------------------------------------------
# uniformFixedGradient: fixedGradient whose gradient is a PatchFunction1 of time, set at every updateCoeffs
# (uniformFixedGradientFvPatchField.C:145-166); the dictionary constructor reads `uniformGradient` (:66-69) and the
# value entry, or evaluates the patch without one (:73-80)

def b_uniform_fixed_gradient(fx, base):
    """the scalar arm with `uniformGradient constant g` (a Function1 wrapped as a PatchFunction1, PatchFunction1New.C
    :138-161), the vector arm with `uniformGradient uniform (g 0 0)` (the ConstantField form, :100-113). Wrong:
    zeroGradient, the gradient left out"""
    f, p, g, v = gradient_target(fx, base)
    s = rows.arm(f + '_' + p, f, p,
                 [(f, p, 'type uniformFixedGradient; uniformGradient constant %r; value %s;' % (g, v))],
                 [(f, p, 'type zeroGradient;')])
    gu = 0.2 * rows.u_speed(fx)
    u = rows.arm('U_outlet', 'U', 'outlet',
                 [('U', 'outlet', 'type uniformFixedGradient; uniformGradient uniform (%r 0 0); '
                                  'value uniform (0 0 0);' % gu)],
                 [('U', 'outlet', 'type zeroGradient;')])
    return [s, u]


# ---------------------------------------------------------------------------------------------------------------------
# uniformInletOutlet: inletOutlet whose inflow value is a Function1 of time (uniformInletOutletFvPatchField.C:154-176:
# refValue = uniformInletValue(t), valueFraction = neg(phi))

def b_uniform_inlet_outlet(fx, base):
    """two arms. On the outlet, where the flow leaves: zeroGradient there; wrong form fixedValue at the inflow value,
    the switch held on (rhoSimpleFoam's T at 330 there: OpenFOAM's own wrong-form run aborted, local premise). On the inlet, where it enters: the inflow value 1.2 times the inlet's (T: 330 for 300); wrong
    form fixedValue at the inlet's own value, uniformInletValue left out"""
    fl = fx['fluid']
    f, val = {
        'incompressible': ('k', '1.5'),
        'compressible': ('T', '310'),
        'twoPhase': ('alpha.water', '0'),
        'supersonic': ('T', '400'),
    }[fl]
    out = rows.arm(f + '_outlet', f, 'outlet',
                   [(f, 'outlet', 'type uniformInletOutlet; uniformInletValue constant %s; value uniform %s;'
                     % (val, val))],
                   [(f, 'outlet', 'type fixedValue; value uniform %s;' % val)])
    if fl in ('compressible', 'supersonic'):
        inl = rows.arm('T_inlet', 'T', 'inlet',
                       [('T', 'inlet', 'type uniformInletOutlet; uniformInletValue constant 330; value uniform 300;')],
                       [('T', 'inlet', 'type fixedValue; value uniform 300;')])
    else:
        u = rows.u_speed(fx)
        inl = rows.arm('U_inlet', 'U', 'inlet',
                       [('U', 'inlet', 'type uniformInletOutlet; uniformInletValue constant (%r 0 0); '
                                       'value uniform (%r 0 0);' % (1.2 * u, u))],
                       [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])
    return [out, inl]


# ---------------------------------------------------------------------------------------------------------------------
# uniformMixed: mixed whose refValue, refGradient and valueFraction are PatchFunction1s of time
# (uniformMixedFvPatchField.C:73-125 reads them, :199-243 evaluates them): with uniformValue alone valueFraction is 1,
# with uniformGradient alone 0, with both uniformValueFraction is read

def mixed_target(fx):
    """mixed's own arm (rows.b_mixed): the field, patch and reference value, and the incompressible fixture's p on the
    inlet"""
    return {
        'incompressible': ('p', 'inlet', '30'),
        'compressible': ('T', 'top', '350'),
        'twoPhase': ('alpha.water', 'inlet', '1'),
        'supersonic': ('T', 'top', '350'),
    }[fx['fluid']]


def b_uniform_mixed(fx, base):
    """two arms. All three entries, a fraction 0.3 between the value and a zero gradient; wrong form fixedValue at the
    reference value, the fraction left out. The gradient alone (the fraction then 0, :236-238), as fixedGradient's
    arm; wrong form zeroGradient"""
    f, p, ref = mixed_target(fx)
    vf = 0.5 if fx['fluid'] == 'twoPhase' else 0.3
    three = rows.arm(f + '_' + p, f, p,
                     [(f, p, 'type uniformMixed; uniformValue constant %s; uniformGradient constant 0; '
                             'uniformValueFraction constant %r; value uniform %s;' % (ref, vf, ref))],
                     [(f, p, 'type fixedValue; value uniform %s;' % ref)])
    gf, gp, g, gv = gradient_target(fx, fixtures.base_fields(fx))
    grad = rows.arm(gf + '_' + gp + '_gradient', gf, gp,
                    [(gf, gp, 'type uniformMixed; uniformGradient constant %r; value %s;' % (g, gv))],
                    [(gf, gp, 'type zeroGradient;')])
    return [three, grad]


# ---------------------------------------------------------------------------------------------------------------------
# scaledFixedValue: a fixedValue scale(t) times the patch field its `refValue` dictionary builds
# (scaledFixedValueFvPatchField.C:57-75 constructs, :160-178 updates)

def b_scaled_fixed_value(fx, base):
    """the inlet's value scaled by `scale constant 1.2` (T: 1.1), refValue the inlet's own fixedValue. Wrong: the
    unscaled refValue, fixedValue at the inlet's value"""
    if fx['fluid'] in ('compressible', 'supersonic'):
        return [rows.arm('T_inlet', 'T', 'inlet',
                         [('T', 'inlet', 'type scaledFixedValue; scale constant 1.1; '
                                         'refValue { type fixedValue; value uniform 300; } value uniform 330;')],
                         [('T', 'inlet', 'type fixedValue; value uniform 300;')])]
    u = rows.u_speed(fx)
    return [rows.arm('U_inlet', 'U', 'inlet',
                     [('U', 'inlet', 'type scaledFixedValue; scale constant 1.2; '
                                     'refValue { type fixedValue; value uniform (%r 0 0); } value uniform (%r 0 0);'
                       % (u, 1.2 * u))],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


# ---------------------------------------------------------------------------------------------------------------------
# fixedProfile: a fixedValue whose face values are a Function1 of the face centre's distance along `direction` from
# `origin` (fixedProfileFvPatchField.C:72-88 constructs and evaluates, :129-140 updates: (dir & Cf) - origin)

def b_fixed_profile(fx, base):
    """two arms on the inlet, its value varying with height: a `table` profile (linear from 0.8 to 1.2 times the
    inlet's value), and a `polynomial` one (a parabola about mid-height, zero at the walls). Wrong: fixedValue at the
    inlet's uniform value, the profile left out"""
    h = fixtures.H
    if fx['fluid'] in ('compressible', 'supersonic'):
        tab = 'profile table ((0 300) (%r 340)); direction (0 1 0); origin 0;' % h
        poly = 'profile polynomial ((340 0) (%r 2)); direction (0 1 0); origin %r;' % (-40.0 / (0.5 * h) ** 2, 0.5 * h)
        return [rows.arm('T_inlet_table', 'T', 'inlet', [('T', 'inlet', 'type fixedProfile; %s value uniform 300;' % tab)],
                         [('T', 'inlet', 'type fixedValue; value uniform 300;')]),
                rows.arm('T_inlet_polynomial', 'T', 'inlet',
                         [('T', 'inlet', 'type fixedProfile; %s value uniform 300;' % poly)],
                         [('T', 'inlet', 'type fixedValue; value uniform 300;')])]
    u = rows.u_speed(fx)
    tab = 'profile table ((0 (%r 0 0)) (%r (%r 0 0))); direction (0 1 0); origin 0;' % (0.8 * u, h, 1.2 * u)
    c2 = -1.5 * u / (0.5 * h) ** 2
    poly = ('profile polynomial (((%r 0 0) (0 0 0)) ((%r 0 0) (2 0 0))); direction (0 1 0); origin %r;'
            % (1.5 * u, c2, 0.5 * h))
    return [rows.arm('U_inlet_table', 'U', 'inlet', [('U', 'inlet', 'type fixedProfile; %s value uniform (%r 0 0);'
                                                       % (tab, u))],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)]),
            rows.arm('U_inlet_polynomial', 'U', 'inlet',
                     [('U', 'inlet', 'type fixedProfile; %s value uniform (%r 0 0);' % (poly, u))],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


# ---------------------------------------------------------------------------------------------------------------------
# fixedMean and fixedMeanOutletInlet: the cells' values next to the patch, scaled (or shifted) so their area-weighted
# mean is meanValue(t), at every updateCoeffs (fixedMeanFvPatchField.C:96-129; fixedMeanOutletInletFvPatchField.C
# :104-135, as outletInlet's refValue)

def b_fixed_mean(fx, base):
    """where the cells next to the patch vary across it: the incompressible inlet's U (the walls' layers reach it), the
    compressible outlet's p, the water's outlet alpha, the supersonic outlet's T. Wrong: fixedValue at the mean,
    uniform over the patch (the cells' profile left out). On the incompressible outlet's p the cells are level across
    the channel, and the two forms differed by 5.5e-7 (pimpleFoam, local premise)"""
    if fx['fluid'] == 'incompressible':
        u = '(%r 0 0)' % rows.u_speed(fx)
        f, p, m = 'U', 'inlet', u
    else:
        f, p, m = {
            'compressible': ('p', 'outlet', '100000'),
            'twoPhase': ('alpha.water', 'outlet', '0.15'),
            'supersonic': ('T', 'outlet', '300'),
        }[fx['fluid']]
    return [rows.arm(f + '_' + p, f, p, [(f, p, 'type fixedMean; meanValue constant %s; value uniform %s;' % (m, m))],
                     [(f, p, 'type fixedValue; value uniform %s;' % m)])]


def b_fixed_mean_outlet_inlet(fx, base):
    """on the outlet, where the flow leaves (outflow faces fixed): the incompressible U, the compressible p, the
    water's alpha, the supersonic T. Wrong: outletInlet at the mean, the cells' profile left out (on the
    incompressible outlet's p, 5.5e-7 apart: pimpleFoam, local premise)"""
    if fx['fluid'] == 'incompressible':
        f, p, m = 'U', 'outlet', '(%r 0 0)' % rows.u_speed(fx)
    else:
        f, p, m = {
            'compressible': ('p', 'outlet', '100000'),
            'twoPhase': ('alpha.water', 'outlet', '0.15'),
            'supersonic': ('T', 'outlet', '300'),
        }[fx['fluid']]
    return [rows.arm(f + '_' + p, f, p,
                     [(f, p, 'type fixedMeanOutletInlet; meanValue constant %s; value uniform %s;' % (m, m))],
                     [(f, p, 'type outletInlet; outletValue uniform %s; value uniform %s;' % (m, m))])]


# ---------------------------------------------------------------------------------------------------------------------
# copiedFixedValue (libreactingMultiphaseSystem): a fixedValue copying another field's patch values at every
# updateCoeffs (phaseSystemModels/reactingEuler/multiphaseSystem/derivedFvPatchFields/copiedFixedValue/
# copiedFixedValueFvPatchScalarField.C:95-108). A scalar condition

def b_copied_fixed_value(fx, base):
    """k on the inlet copies nut's inlet values (k's inlet then about 0.01 where the fixture's is 0.375: a quieter
    inlet). Wrong: fixedValue at k's own inlet value, the copy never made"""
    k = rows.base_value(base, 'k', 'inlet')
    return [rows.arm('k_inlet', 'k', 'inlet',
                     [('k', 'inlet', 'type copiedFixedValue; sourceFieldName nut; value %s;' % k)],
                     [('k', 'inlet', 'type fixedValue; value %s;' % k)])], {'libs': ['reactingMultiphaseSystem']}


# ---------------------------------------------------------------------------------------------------------------------
# directionMixed: refValue, refGradient and a symmTensor valueFraction read once (directionMixedFvPatchField.C:73-87);
# evaluate (vf & refValue) + ((I - vf) & (pif + refGrad/deltaCoeffs)) (:156-175)

def b_direction_mixed(fx, base):
    """U on the inlet with only its x component fixed (valueFraction (1 0 0 0 0 0)), the other two zero-gradient.
    Wrong: fixedValue at refValue, every direction fixed"""
    u = rows.u_speed(fx)
    return [rows.arm('U_inlet', 'U', 'inlet',
                     [('U', 'inlet', 'type directionMixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); '
                                     'valueFraction uniform (1 0 0 0 0 0); value uniform (%r 0 0);' % (u, u))],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


# ---------------------------------------------------------------------------------------------------------------------
# fixedInternalValue: zeroGradient that holds the patch's cells at their current values in an equation that calls
# boundaryManipulate (fixedInternalValueFvPatchField.C:93-101, manipulateMatrix: setValues on faceCells;
# fvMatrix.C:1267-1276). No general solve calls it: the turbulence models' omega and epsilon equations do
# (kOmegaSSTBase.C:592, kEpsilon.C:267), so on U it is zeroGradient exactly (premise 0, pimpleFoam and interFoam)

def b_fixed_internal_value(fx, base):
    """omega (epsilon) on the outlet, its cells held where the solve found them. Wrong: zeroGradient, the constraint
    left out"""
    f = 'omega' if 'omega' in base else 'epsilon'
    return [rows.arm(f + '_outlet', f, 'outlet', [(f, 'outlet', 'type fixedInternalValue;')],
                     [(f, 'outlet', 'type zeroGradient;')])]


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'uniformFixedGradient': ('any', b_uniform_fixed_gradient, ALL, False),
    'uniformInletOutlet': ('any', b_uniform_inlet_outlet, ALL, False),
    'uniformMixed': ('any', b_uniform_mixed, ALL, False),
    'scaledFixedValue': ('any', b_scaled_fixed_value, ALL, False),
    'fixedProfile': ('any', b_fixed_profile, ALL, False),
    'fixedMean': ('any', b_fixed_mean, ALL, False),
    'fixedMeanOutletInlet': ('any', b_fixed_mean_outlet_inlet, ALL, False),
    'copiedFixedValue': ('ras', b_copied_fixed_value, ALL, False),
    'directionMixed': ('any', b_direction_mixed, ALL, False),
    'fixedInternalValue': ('ras', b_fixed_internal_value, ALL, False),
}
