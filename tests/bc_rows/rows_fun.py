"""Function1 forms on the conditions that hold one (Phase 3 batch P3-2e). rows.py reads TYPES here (unit_types). Every
Function1 entry below is read by brae's shared parser (function1_new.cuh), which builds each form of makeFunction1s.C as
Function1<Type>::New does (Function1New.C:36-150); tests/function1_forms_vs_openfoam.sh holds the evaluator itself to
OpenFOAM's value() and integrate() on every form. These rows hold the conditions:

  swirlFanVelocity-rpmTime          the swirl's rpm a `sine` of time in its rpmCoeffs dictionary (t0 a tenth into the
                                    run, amplitude 0.25 about the row's rpm, a cycle and a half over the run), read by
                                    rpm_->value(t) at every update (swirlFanVelocityFvPatchField.C:62-63). Wrong: rpm
                                    held at the sine's level, the row's constant.
  fanPressure-rpmTime               fanPressure nonDimensional with rpm the same `sine` of time
                                    (fanPressureFvPatchScalarField.C:184-212 reads rpm_->value(t) at every update).
                                    Wrong: rpm held at the level.
  swirlInletVelocity-radiusForms    the tangential velocity a polynomial of the radius (arm _tangential) and the radial
                                    velocity a `sine` of the radius (arm _radial): swirlInletVelocity evaluates each at
                                    every face's radius (swirlInletVelocityFvPatchVectorField.C:124-151). Wrong: each
                                    held at a constant.
  uniformFixedValue-forms           a scalar uniformValue (p's outlet on simpleFoam and pimpleFoam, T's inlet on
                                    rhoSimpleFoam and rhoCentralFoam: the scalar tables those drivers evaluate, as
                                    rows_smisc.b_ufv_bounds) as a `sine` (arm _sine) and as a constant `scale`d by a
                                    polynomial of time (arm _scale), uniformFixedValueFvPatchField.C:171-182. Wrong:
                                    the level.
  uniformTotalPressure-p0Sine       p0 a `sine` of time about rows_smisc.b_utp_bounds' p0 (uniformTotalPressure...C:149).
                                    Wrong: p0 the level.
  surfaceNormalFixedValue-rampSine  the ramp a `square` wave of time (surfaceNormalFixedValue...C:155-166), on simpleFoam,
                                    the driver that applies the ramp at every update. Wrong: the ramp at its level.
  outletMappedUniformInlet-forms    the outlets' fraction, offset and timeDelay and the patch's uniformValue as
                                    Function1s of time (b_outlet_mapped_forms). Wrong: each held at a constant.
  fan-jumpTableFile                 fan's jumpTable as a dictionary, `{ type tableFile; file "<constant>/fanJump"; }`
                                    (fanFvPatchField.C:111-115, TableFile.C:36-70): rows_jump.b_fan's curve as a
                                    two-point table over twice the inlet's speed. Wrong: the curve flat at its value at
                                    rest (the table's slope unread).
"""
import copy
import re

import fixtures
import rows
import rows_jump
import rows_smisc
import rows_prs
import rows_vtp


def sine_of(key, level, te):
    """`<key> sine;` with its <key>Coeffs: level*(1 + 0.25 sin(2 pi f (t - t0))), f a cycle and a half over the run, t0
    a tenth of the way in (Sine.C:31-58, SineI.H:44-117)"""
    return ('%s sine; %sCoeffs { frequency %r; amplitude 0.25; scale %r; level %r; t0 %r; }'
            % (key, key, 1.5 / te, level, level, 0.1 * te))


def b_swirl_fan_rpm_time(fx, base):
    """swirlFanVelocity's rpm a sine of time (rows_jump.b_swirl_fan's arm with its constant rpm made the sine's level).
    Wrong: the constant rpm"""
    got = rows_jump.b_swirl_fan(fx, base)
    arms, extra = got if isinstance(got, tuple) else (got, None)
    te = rows_smisc.t_end(fx)
    out = []
    for a in arms[:1]:
        sysd = a['system']['createBafflesDict']
        m = re.search(r'rpm constant (\S+);', sysd)
        if not m:
            raise SystemExit('row error: rows_jump.b_swirl_fan no longer writes `rpm constant <v>;`')
        rpm = float(m.group(1))
        b = copy.deepcopy(a)
        b['name'] = a['name'] + '_rpmSine'
        b['system'] = dict(a['system'])
        b['system']['createBafflesDict'] = sysd[:m.start()] + sine_of('rpm', rpm, te) + sysd[m.end():]
        b['wrong_system'] = dict(a['system'])
        out.append(b)
    return (out, extra) if extra is not None else out


def b_fan_pressure_rpm_time(fx, base):
    """fanPressure nonDimensional with rpm a sine of time (rows_vtp.b_fan_pressure_nondim's arm, its constant rpm made
    the sine's level). Wrong: the constant rpm"""
    src = rows_vtp.b_fan_pressure_nondim(fx, base)[0]
    te = rows_smisc.t_end(fx)
    const = 'rpm constant %r;' % rows_vtp.ND_RPM
    right = []
    held = None
    for f, p, e in src['edits']:
        if const in e:
            held = (f, p, e)
            e = e.replace(const, sine_of('rpm', rows_vtp.ND_RPM, te))
        right.append((f, p, e))
    if held is None:
        raise SystemExit('row error: rows_vtp.b_fan_pressure_nondim no longer writes `%s`' % const)
    a = dict(src)
    a['name'] = src['name'] + '_rpmSine'
    a['edits'] = right
    a['wrong'] = [held]
    return [a]


def b_swirl_radius_forms(fx, base):
    """swirlInletVelocity's tangential velocity a polynomial of the radius and its radial velocity a sine of the radius,
    on rows_smisc.b_swirl_bounds' inlet and axis. Wrong: each a constant (the polynomial's value on the axis, the sine's
    level). The radial velocity stays near 0.05 u on the axis (rows_smisc.b_swirl_bounds says why)"""
    u = rows.u_speed(fx)
    geo = 'origin (0 0.25 0.025); axis (1 0 0); value uniform (%r 0 0);' % u
    axial = 'axialVelocity constant %r;' % u
    tang_poly = 'tangentialVelocity polynomial ((%r 0) (%r 1));' % (0.05 * u, 0.6 * u)
    tang_const = 'tangentialVelocity constant %r;' % (0.05 * u)
    rad_sine = ('radialVelocity sine; radialVelocityCoeffs { frequency 6; amplitude 0.4; scale %r; level %r; t0 0.02; }'
                % (0.05 * u, 0.05 * u))
    rad_const = 'radialVelocity constant %r;' % (0.05 * u)
    t = 'type swirlInletVelocity;'
    return [rows.arm('U_inlet_tangential', 'U', 'inlet', [('U', 'inlet', '%s %s %s %s %s' % (t, axial, rad_const,
                                                                                              tang_poly, geo))],
                     [('U', 'inlet', '%s %s %s %s %s' % (t, axial, rad_const, tang_const, geo))]),
            rows.arm('U_inlet_radial', 'U', 'inlet', [('U', 'inlet', '%s %s %s %s %s' % (t, axial, rad_sine,
                                                                                         tang_const, geo))],
                     [('U', 'inlet', '%s %s %s %s %s' % (t, axial, rad_const, tang_const, geo))])]


def b_ufv_forms(fx, base):
    """uniformFixedValue's scalar uniformValue as a sine and as a scaled quarter-sine ramp of time (rows_smisc.b_ufv_bounds'
    site and level). Wrong: the level"""
    te = rows_smisc.t_end(fx)
    if 'T' in base:
        field, patch, level, amp = 'T', 'inlet', 300.0, 40.0
    else:
        field, patch, level, amp = 'p', 'outlet', 0.0, 0.1 * rows.u_speed(fx) ** 2
    sine = ('uniformValue sine; uniformValueCoeffs { frequency %r; amplitude %r; scale 1; level %r; t0 %r; }'
            % (1.5 / te, amp, level, 0.1 * te))
    # the scale a polynomial of time, 1 at the start and 1.1 at the end, on a constant value (the level, or on p the
    # sine's amplitude): T stays a temperature throughout
    scaled = ('uniformValue scale; uniformValueCoeffs { scale polynomial ((1 0) (%r 1)); value constant %r; }'
              % (0.1 / te, level if level else amp))
    const = 'type uniformFixedValue; uniformValue constant %r;' % level
    return [rows.arm('%s_%s_sine' % (field, patch), field, patch,
                     [(field, patch, 'type uniformFixedValue; %s' % sine)],
                     [(field, patch, const)]),
            rows.arm('%s_%s_scale' % (field, patch), field, patch,
                     [(field, patch, 'type uniformFixedValue; %s' % scaled)],
                     [(field, patch, const)])]


def b_utp_p0_sine(fx, base):
    """uniformTotalPressure's p0 a sine of time about rows_smisc.b_utp_bounds' p0. Wrong: p0 the level"""
    pf = rows.pressure(fx)
    patch, p0, _ = rows_prs.total_site(fx)
    rise = 0.3 * (p0 - rows_prs.level(fx)) if p0 != rows_prs.level(fx) else 10.0
    te = rows_smisc.t_end(fx)
    right = ('type uniformTotalPressure; p0 sine; p0Coeffs { frequency %r; amplitude %r; scale 1; level %r; t0 %r; } '
             'value uniform %r;' % (1.5 / te, rise, p0, 0.1 * te, rows_prs.level(fx)))
    wrong = 'type uniformTotalPressure; p0 constant %r; value uniform %r;' % (p0, rows_prs.level(fx))
    e, types = rows_prs.total_edits(fx, base, right)
    return [rows.arm(pf + '_' + patch + '_p0Sine', pf, patch, e, [(pf, patch, wrong)], types)]


def b_ramp_square(fx, base):
    """surfaceNormalFixedValue's ramp a square wave of time (Square.C, mark 1 space 1) between 0.5 and 1, a cycle and a
    half over the run. Wrong: the ramp at 0.75, its level"""
    u = rows.u_speed(fx)
    te = rows_smisc.t_end(fx)
    ramp = ('ramp square; rampCoeffs { frequency %r; amplitude 0.25; scale 1; level 0.75; t0 %r; mark 1; space 1; }'
            % (1.5 / te, 0.1 * te))
    right = 'type surfaceNormalFixedValue; refValue uniform %r; %s value uniform (%r 0 0);' % (-1.2 * u, ramp, u)
    wrong = 'type surfaceNormalFixedValue; refValue uniform %r; ramp constant 0.75; value uniform (%r 0 0);' % (
        -1.2 * u, u)
    return [rows.arm('U_inlet_rampSquare', 'U', 'inlet', [('U', 'inlet', right)], [('U', 'inlet', wrong)])]


def b_fan_jump_table_file(fx, base):
    """fan's jumpTable a tableFile given as a dictionary, the file in constant/. Wrong: the jump flat at the curve's
    value at rest"""
    u = rows.u_speed(fx)
    if fx['app'] == 'rhoCentralFoam':
        field = 'T'
        tj = rows_jump.t_jump(base)
        at0, at2u = -2 * tj, 0.0
        level = base['T']['internal']
    else:
        field = rows.pressure(fx)
        dp = 0.2 * rows_jump.head(fx)
        slope = -dp / u
        if fx['fluid'] == 'twoPhase':
            slope = 0.1 * slope
        at0, at2u = 2 * dp, 2 * dp + 2 * u * slope
        level = rows_jump.p_level(fx, base)
    table = '(\n    (0 %r)\n    (%r %r)\n)\n' % (at0, 2 * u, at2u)
    right = ('type fan; patchType cyclic; jumpTable { type tableFile; file "<constant>/fanJump"; } value %s;' % level)
    wrong = 'type fan; patchType cyclic; jumpTable constant %r; value %s;' % (at0, level)
    a = rows_jump.baffle_arm(fx, field, right, wrong, name=field + '_baffle_tableFile')
    a['constant'] = {'fanJump': table}
    return [a], dict(rows_jump.BAFFLES)


def b_outlet_mapped_forms(fx, base):
    """outletMappedUniformInlet's Function1s of time (rows_map.b_outlet_mapped_uniform_inlet's arms, each evaluated at
    the update's t, outletMappedUniformInletFvPatchField.C:326-374, 404-411): fraction a table from 0.9 to 1.0 over the
    run (arm _fractionTable; wrong: 0.9 held), offset a vector sine about zero (arm _offsetSine; wrong: zero), timeDelay
    a table from 1.5 to 3.5 steps with the stored history of rows_map's delay arm (arm _timeDelayTable; wrong: 1.5 steps
    held), and a uniformValue table from zero to a tenth of the inflow (arm _uniformValueTable; wrong: none).
    The _timeDelayTable arm runs on interFoam and rhoCentralFoam only: on the simpleFoam, pimpleFoam and rhoSimpleFoam
    fixtures OpenFOAM itself does not survive it (nut 9.5e+09 and 4.1e+18 at the inlet, rhoSimpleFoam stopping; Arrhenius
    6898941), so it cannot witness there"""
    u = rows.u_speed(fx)
    te = rows_smisc.t_end(fx)
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    head = 'type outletMappedUniformInlet; '
    tail = 'value uniform (%r 0 0);' % u
    hist = ('mapField List<vector> 2((%r 0 0) (%r 0 0)); mapTime List<scalar> 2(%r %r); '
            % (0.9 * u, 1.1 * u, 0.5 * dt, 1.5 * dt))

    def inlet(outlet, extra=''):
        return [('U', 'inlet', head + extra + 'outlets { outlet { ' + outlet + '} } ' + tail)]

    off = ('offset sine; offsetCoeffs { frequency %r; amplitude 1; scale (%r %r 0); level (0 0 0); t0 %r; } '
           % (1.5 / te, 0.05 * u, 0.02 * u, 0.1 * te))
    delay = [rows.arm('U_inlet_timeDelayTable', 'U', 'inlet',
                      inlet('fraction 0.98; timeDelay table ((0 %r) (%r %r)); %s' % (1.5 * dt, te, 3.5 * dt, hist)),
                      inlet('fraction 0.98; timeDelay %r; %s' % (1.5 * dt, hist)))]
    return [
        rows.arm('U_inlet_fractionTable', 'U', 'inlet', inlet('fraction table ((0 0.9) (%r 1.0)); ' % te),
                 inlet('fraction 0.9; ')),
        rows.arm('U_inlet_offsetSine', 'U', 'inlet', inlet('fraction 0.98; ' + off), inlet('fraction 0.98; ')),
        rows.arm('U_inlet_uniformValueTable', 'U', 'inlet',
                 inlet('fraction 0.98; ', 'uniformValue table ((0 (0 0 0)) (%r (%r 0 0))); ' % (te, 0.1 * u)),
                 inlet('fraction 0.98; ')),
    ] + (delay if fx['app'] in ('interFoam', 'rhoCentralFoam') else [])


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'swirlFanVelocity-rpmTime': ('ras', b_swirl_fan_rpm_time, ALL, True),
    'fanPressure-rpmTime': ('any', b_fan_pressure_rpm_time, ALL, True),
    'swirlInletVelocity-radiusForms': ('any', b_swirl_radius_forms, ALL, False),
    'uniformFixedValue-forms': ('any', b_ufv_forms, 'simpleFoam pimpleFoam rhoSimpleFoam rhoCentralFoam', True),
    'uniformTotalPressure-p0Sine': ('any', b_utp_p0_sine, ALL, True),
    'surfaceNormalFixedValue-rampSine': ('any', b_ramp_square, 'simpleFoam', False),
    'fan-jumpTableFile': ('any', b_fan_jump_table_file, ALL, True),
    # the registered swirlFanVelocity row (a constant rpm) with a restart. interFoam's restart was 2.776e-04 off
    # OpenFOAM's (nut internal; -rpmTime 4.254e-04): validate()'s grad(U) at the restart left out the written swirl jump
    # (kOmegaSSTBase.C:130-133 reads it through jumpCyclicFvPatchField::patchNeighbourField). With it 2.541e-09
    # (Arrhenius 6898941); CONTROL BRAE_CONTROL_VALIDATE_GRADU_NO_JUMP=1 restores 2.776e-04 / 4.254e-04 (6898983)
    'swirlFanVelocity-restart': ('ras', rows_jump.b_swirl_fan, 'interFoam pimpleFoam', True),
    'outletMappedUniformInlet-forms': ('any', b_outlet_mapped_forms, ALL, True),
}
