"""Variant rows of the thermal and pressure conditions (Phase 2, item (f), unit VTP): rows.py reads TYPES here
(unit_types). Each row runs one non-default value of one key of a condition another row already gates in its default
form, against the same condition with the key at its default (or at its other value) as the wrong form, so the premise
asserts the variant matters on the fixture. Every behaviour cited is OpenFOAM v2412's.

  fanPressure-in                    `direction in` (fanPressureFvPatchScalarField.C:91, :160, :214-218): dir = -1, the
                                    flow rate read as -gSum(phi) and the curve's rise ADDED to p0. The rows of rows.py
                                    run `direction out` only. On the patch the fixture's flow leaves by, so the rate is
                                    negative and the curve is read at max(rate, 0) = 0 (:203): the curve's head at no
                                    flow added to p0. Wrong: `direction out` with the same curve, the sign misread
  fanPressure-psi                   fanPressure with psi named: totalPressure::updateCoeffs(p0 - dir pdFan, Up)
                                    (:214-218) takes its high-speed branch (totalPressureFvPatchScalarField.C:175-197),
                                    gamma 1.4 and 1. Wrong: the same fan without psi, the rho-based form. On
                                    rhoSimpleFoam's inlet, blowing in, so that neg(phi) is 1 there and the curve is read
                                    at the inflow (the flow rate as -gSum(phi/rho))
  maxwellSlipU-variants             rhoCentralFoam's slip with thermalCreep on (maxwellSlipUFvPatchVectorField.C:
                                    170-180) and with curvature on (:182-189, tauMC registered before U's update,
                                    rhoCentralFoam.C:221, :232); rows.py's row runs both off. Wrong: both off
  porousBafflePressure-uniformJump  uniformJump true: Un = gAverage(Un) on every face before the jump
                                    (porousBafflePressureFvPatchField.C:66, :147-150). Wrong: the face-local default
  fan-modes                         fan's `mode` uniformVelocity and volumeFlowRate (fanFvPatchField.C:85,
                                    fanFvPatchFields.C:93-117): the curve read at the patch's area-averaged normal
                                    velocity, or at its summed flow rate, on every face. rows_jump.py's row runs the
                                    default, velocity, face by face. Wrong: mode velocity. nonDimensional is refused by
                                    name (fv_patch_field.cuh's FanCurve reader)
  plenumPressure-rho                the constant density a volumetric flux is weighted by, massFlowRate = -gSum(rho phi)
                                    (plenumPressureFvPatchScalarField.C:90, :210-221): rows_prs.py's row runs rho 1, at
                                    which the weighting cannot show. Wrong: rho 1
"""
import fixtures
import rows
import rows_baffles
import rows_jump
import rows_prs


# ---------------------------------------------------------------------------------------------------------------------
# fanPressure `direction in`

def b_fan_pressure_in(fx, base):
    """fanPressure with `direction in` on the patch rows.py's fanPressure row blows out of (supersonic: the top, opened),
    the curve falling from a head at no flow of 20 % of the dynamic head (rhoCentralFoam: 2000 Pa; interFoam: 20 Pa).
    The flow there leaves the domain, so the in-rate -gSum(phi) is negative and the rise is the curve's head at zero:
    p0 + head, where `direction out` reads the curve at the out-rate and subtracts it. Wrong: `direction out`

    MEASURED (Arrhenius job 6831238, one GH200, OpenFOAM v2412 serial): premise / gate simpleFoam 1.390e+00 / 3.399e-13,
    pimpleFoam 1.400e+00 / 9.562e-13, rhoSimpleFoam 6.954e-04 / 7.657e-13, interFoam 1.256e+00 / 6.501e-10,
    rhoCentralFoam 7.323e-02 / 8.185e-14. OpenFOAM against itself with the curve's head moved by 1e-12 (relative), local
    CPU, simpleFoam: 9.3e-13"""
    fluid = fx['fluid']
    if fluid == 'supersonic':
        e = rows.open_patch(base, fx, 'top', 'type pressureInletOutletVelocity; value uniform (0 0 0);')
        e = [x for x in e if x[0] != 'p']
        fan = ('type fanPressure; direction %s; fanCurve table ((0 2000) (10 0)); p0 uniform 100000; '
               'value uniform 100000;')
        return [rows.arm('p_top', 'p', 'top', e + [('p', 'top', fan % 'in')], [('p', 'top', fan % 'out')],
                         {'top': 'patch'})]
    q = rows.u_speed(fx) * fixtures.H * fixtures.D
    if fluid == 'compressible':
        head = 0.2 * 0.5 * 1.16 * rows.u_speed(fx) ** 2
        fan = ('type fanPressure; direction %%s; fanCurve table ((0 %r) (%r 0)); p0 uniform 100000; '
               'value uniform 100000;' % (head, 2 * q))
        pf = 'p'
    elif fluid == 'incompressible':
        head = 0.2 * 0.5 * rows.u_speed(fx) ** 2
        fan = 'type fanPressure; direction %%s; fanCurve table ((0 %r) (%r 0)); p0 uniform 0; value uniform 0;' % (
            head, 2 * q)
        pf = 'p'
    else:
        # interFoam: the outlet the water leaves by, as rows.py's row (on the inlet both forms diverged there)
        fan = 'type fanPressure; direction %s; fanCurve table ((0 20) (0.01 0)); p0 uniform 0; value uniform 0;'
        pf = 'p_rgh'
    e = [(pf, 'outlet', fan % 'in'), ('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
    return [rows.arm(pf + '_outlet', pf, 'outlet', e, [(pf, 'outlet', fan % 'out')])]


# ---------------------------------------------------------------------------------------------------------------------
# fanPressure with psi

def fan_extra(fx, p0):
    """the fan's own entries and p0 for rows_prs.psi_arms: blowing IN (rhoSimpleFoam's inlet; rhoCentralFoam's top),
    p0 under the psi row's total pressure by half the curve's head at no flow, so the operating point sits near it"""
    if fx['fluid'] == 'compressible':
        q = rows.u_speed(fx) * fixtures.H * fixtures.D
        return 'direction in; fanCurve table ((0 1000.0) (%r 0)); p0 uniform %r' % (2 * q, p0 - 500.0)
    return 'direction in; fanCurve table ((0 2000.0) (10 0)); p0 uniform %r' % (p0 - 1000.0)


def b_fan_pressure_psi(fx, base):
    """fanPressure's psi variants, gamma 1.4 (the power law) and 1 (linearised). Wrong: psi none

    MEASURED (Arrhenius job 6831238): premise / gate rhoSimpleFoam isentropic 2.311e-03 / 2.052e-12, linearised
    1.295e-03 / 2.204e-12; rhoCentralFoam 4.077e-04 / 3.015e-14 and 1.663e-04 / 3.750e-14. Before unit VTP rhoSimpleFoam
    dropped psi on a fanPressure (device_simple_foam.cuh, collectTotalPressurePsi), so its gate was the wrong form's"""
    return rows_prs.psi_arms(fx, base, 'fanPressure', fan_extra)


# ---------------------------------------------------------------------------------------------------------------------
# maxwellSlipU's two terms on rhoCentralFoam

def b_maxwell_variants(fx, base):
    """the rarefied wall's slip with thermal creep, refValue -= 3 nu/(4 T_b) (I - nn) & grad(T)_b (:170-180), and with
    the curvature term, refValue -= C1/rho (I - nn) & (n & tauMC_b) (:182-189), each alone. Wrong: both off

    MEASURED (Arrhenius job 6831238): premise / gate creep 1.840e-03 / 2.155e-15, curvature 9.784e-04 / 3.027e-15"""
    p = rows.wall(fx)
    e = ('type maxwellSlipU; accommodationCoeff 1; Uwall uniform (0 0 0); thermalCreep %s; curvature %s; '
         'value uniform (0 0 0);')
    off = [('U', p, e % ('off', 'off'))]
    return rows.rarefied(base, fx, [rows.arm('U_%s_creep' % p, 'U', p, [('U', p, e % ('on', 'off'))], list(off)),
                                    rows.arm('U_%s_curvature' % p, 'U', p, [('U', p, e % ('off', 'on'))], list(off))])


# ---------------------------------------------------------------------------------------------------------------------
# porousBafflePressure's uniformJump

def b_porous_uniform(fx, base):
    """rows_baffles.py's Darcy-Forchheimer baffle with uniformJump true: the jump from the patch's mean normal velocity
    on every face. Wrong: the same baffle face by face (uniformJump false, the default)

    MEASURED (Arrhenius job 6831238): premise / gate / restart simpleFoam 2.552e+01 / 6.733e-12 / 3.085e-12, pimpleFoam
    1.357e-02 / 3.072e-12 / 2.910e-12, rhoSimpleFoam 4.382e-03 / 5.488e-12 / 4.412e-12, interFoam 1.722e-03 /
    2.733e-10 / 2.383e-10. OpenFOAM against itself with D moved by 1e-12, local CPU, simpleFoam: 9.8e-14"""
    jump = ('type porousBafflePressure; patchType cyclic; D 1e5; I 2; length 0.1; %sjump uniform 0; value %s;'
            % ('%s', base[rows.pressure(fx)]['internal']))
    a = rows_baffles.jump_arm(fx, jump % 'uniformJump true; ')
    a['wrong_system'] = rows_baffles.jump_arm(fx, jump % '')['system']
    return [a], {'mesh_utils': ['createBaffles -overwrite']}


# ---------------------------------------------------------------------------------------------------------------------
# fan's mode

def b_fan_modes(fx, base):
    """rows_jump.py's fan (the curve 2 dp - (dp/u) Un, dp 20 % of the dynamic head, a tenth of the slope on interFoam)
    under mode uniformVelocity, read at UnAve = gSum(max(phi, 0))/gSum(magSf) (:93-105), and under mode volumeFlowRate,
    the same line in the patch's flow rate Q = gSum(max(phi, 0)) (:106-115), its slope divided by the baffle's area
    H x D so that Q/A stands where Un stood. Wrong: each curve under mode velocity, face by face; the volumeFlowRate arm's
    wrong form is the velocity line, so the arm tells the summed rate from the per-face velocity.

    On this baffle Q/A is UnAve exactly, so OpenFOAM runs the same flow in both arms and their figures match; what the
    volumeFlowRate arm holds is that brae reads ITS curve at the summed rate: read at UnAve, the curve's slope would be 1/A
    (40) times OpenFOAM's. MEASURED (Arrhenius job 6831238): premise / gate / restart simpleFoam 1.994e-02 / 8.6e-12 /
    3.4e-12, pimpleFoam 9.365e-03 / 3.1e-12 / 6.7e-12, rhoSimpleFoam 2.486e-03 / 4.2e-12 / 3.3e-12, interFoam
    8.988e-02 / 1.201e-10 / 1.136e-10. OpenFOAM against itself with the curve's head moved by 1e-12, local CPU, simpleFoam:
    2.2e-12 and 2.3e-12"""
    pf = rows.pressure(fx)
    dp = 0.2 * rows_jump.head(fx)
    slope = -dp / rows.u_speed(fx)
    if fx['fluid'] == 'twoPhase':
        slope = 0.1 * slope
    area = fixtures.H * fixtures.D
    level = rows_jump.p_level(fx, base)
    fan = 'type fan; patchType cyclic; mode %s; jumpTable polynomial 2((%r 0) (%r 1)); value %s;'
    vel = fan % ('velocity', 2 * dp, slope, level)
    return [rows_jump.baffle_arm(fx, pf, fan % ('uniformVelocity', 2 * dp, slope, level), vel,
                                 pf + '_baffle_uniformVelocity'),
            rows_jump.baffle_arm(fx, pf, fan % ('volumeFlowRate', 2 * dp, slope / area, level), vel,
                                 pf + '_baffle_volumeFlowRate')], dict(rows_jump.BAFFLES)


# ---------------------------------------------------------------------------------------------------------------------
# plenumPressure's rho

def b_plenum_rho(fx, base):
    """rows_prs.py's plenum with rho 1.2 in place of 1: the plenum's outflow -gSum(rho phi) 20 % up, its supply
    0.275 against an outflow of 1.2 x 0.25 on simpleFoam and pimpleFoam (a net drain where rho 1 fills it; rho 2 doubled
    the drain nine times over, by arithmetic). Wrong: rho 1

    MEASURED (Arrhenius job 6831238): premise / gate / restart simpleFoam 3.292e-02 / 1.141e-11 / 1.141e-11, pimpleFoam
    2.321e-01 / 1.405e-12 / 1.414e-12, interFoam 7.058e-05 / 3.164e-10 / 3.332e-10 (its supply is 0, so rho scales the
    outflow alone). OpenFOAM against itself with rho moved by 1e-12, local CPU, simpleFoam: 2.0e-13"""
    pf = rows.pressure(fx)
    patch, e = rows_prs.plenum_entry(fx, rows_prs.plenum_volume(fx))
    if 'rho 1.0; ' not in e:
        raise SystemExit('plenumPressure-rho: the plenum entry carries no `rho 1.0;`: %s' % e)
    edits = [(pf, patch, e.replace('rho 1.0; ', 'rho 1.2; '))]
    if fx['fluid'] == 'incompressible':
        edits.append(('U', patch, rows_prs.piov(fx)))
    return [rows.arm(pf + '_' + patch, pf, patch, edits, [(pf, patch, e)])]


TYPES = {
    'fanPressure-in': ('any', b_fan_pressure_in, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fanPressure-psi': ('any', b_fan_pressure_psi, 'rhoSimpleFoam rhoCentralFoam', False),
    'maxwellSlipU-variants': ('lam', b_maxwell_variants, 'rhoCentralFoam', False),
    'porousBafflePressure-uniformJump': ('any', b_porous_uniform, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
    'plenumPressure-rho': ('any', b_plenum_rho, 'simpleFoam pimpleFoam interFoam', True),
    'fan-modes': ('any', b_fan_modes, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
}
