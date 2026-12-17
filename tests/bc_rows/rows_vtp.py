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
import rows_tbaf
import rows_thermal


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



# ---------------------------------------------------------------------------------------------------------------------
# kappaMethod function on the three mapped couples (round 2 of unit VTP)

COUPLED_TYPES = {
    'compressible::turbulentTemperatureCoupledBaffleMixed': 'Tnbr T; ',
    'compressible::turbulentTemperatureRadCoupledMixed': 'Tnbr T; qrNbr none; qr none; ',
    'humidityTemperatureCoupledMixed': '',
}


def coupled_entry(typ, kappa, extra=''):
    return 'type %s; %s%s %svalue uniform 300;' % (typ, COUPLED_TYPES[typ], kappa, extra)


def kappa_function_builder(typ):
    """kappaMethod function on the master side only (temperatureCoupledBase.C:169-182, :397-402): the master's kappa
    the kappaValue PatchFunction1 in its own KDelta, and the slave's KDeltaNbr reads the master's kappa through
    nbrField.kappa(nbrField) (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:350,
    turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:496, humidityTemperatureCoupledMixedFvPatchScalarField
    .C:471). On one side only because on the supersonic fixture's laminar plate both sides alike would leave the
    valueFractions at 1/2 (rows_tbaf.b_coupled's layers). Wrong: the master's kappaMethod fluidThermo

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): T_plate_kappa_function on
    rhoSimpleFoam 1.342e-02 / 1.991e-13 (TTCBM), 3.021e-13 (TTRCM), 1.991e-13 (humidity); rhoCentralFoam 7.783e-02 /
    4.089e-13, 4.134e-13, 4.090e-13. T_plate_false_spellings (TTRCM): rhoSimpleFoam 7.996e-03 / 2.164e-13,
    rhoCentralFoam 3.078e-02 / 2.372e-13. Fail-proof BRAE_CONTROL_THERMAL_KAPPA_FUNCTION_AS_FLUID=1: every
    T_plate_kappa_function arm red at its premise, T_plate_false_spellings green. OpenFOAM against itself with
    kappaValue moved by 1e-12 (local CPU, rhoSimpleFoam TTCBM): 1.5e-13"""
    def build(fx, base):
        fluid = coupled_entry(typ, 'kappaMethod fluidThermo;')
        func = coupled_entry(typ, rows_thermal.kappa_function(fx))
        a = rows_tbaf.plate_arm(fx, base, 'T_plate_kappa_function', 'mappedWall', fluid, fluid)
        a['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, func) for x in a['edits']]
        arms = [a]
        if typ == 'compressible::turbulentTemperatureRadCoupledMixed':
            # the three switches spelled as OpenFOAM's Switch takes false (Switch.C:92-137; bool.C reads a bool
            # through it): thermalInertia f, useImplicit 0, verbose n, which brae refused as not false before round 2
            # of unit VTP. Wrong: the plate adiabatic (rows_tbaf.b_rad_coupled's T_plate)
            spelt = coupled_entry(typ, 'kappaMethod fluidThermo;', 'thermalInertia f; useImplicit 0; verbose n; ')
            arms.append(rows_tbaf.plate_arm(fx, base, 'T_plate_false_spellings', 'mappedWall', spelt,
                                            rows_tbaf.ADIABATIC))
        return arms, dict(rows_tbaf.PLATE)
    return build


# ---------------------------------------------------------------------------------------------------------------------
# fanPressure `direction in` on an inflow, simpleFoam, pimpleFoam and interFoam

def b_fan_pressure_inflow(fx, base):
    """fanPressure `direction in` on the patch the flow enters by, so that the curve is read at the inflow rate
    -gSum(phi) > 0 and its slope acts (fanPressureFvPatchScalarField.C:160-176, :203, :214-218): p0 + curve(Q). The
    curve falls from a head h0 at no flow to 0 at twice the fixture's flow rate, and p0 sits h0/2 under the inlet's
    total pressure of rows_prs.total_site, so the operating point lies inside the table. Wrong: totalPressure at
    p0 + h0, the curve read at no flow, so the arm holds the curve's slope times the rate alone. Not interFoam: the
    fixture's only inflow is its inlet, whose full-height water inflow against the 0.1 m layer is ill-posed under a total
    pressure (rows.py's fanPressure row); there, at p0 20 Pa against a baseline p_rgh of 1,175 to 3,288 Pa up the inlet,
    the inlet swung to +-37 m/s and brae and OpenFOAM parted at 1.369e-05 (U inlet, job 6833930), where OpenFOAM
    against itself with p0 moved by 1e-12 parts at 5.5e-09 (local CPU)

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): simpleFoam 9.762e-01 /
    4.047e-12, pimpleFoam 2.028e+00 / 4.821e-12; fail-proof BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED=1 red at
    7.659e-01 and 1.949e+00. OpenFOAM against itself with p0 moved by 1e-12 (local CPU, simpleFoam): 1.2e-12"""
    pf = rows.pressure(fx)
    u = rows.u_speed(fx)
    q = u * fixtures.H * fixtures.D
    patch, ptot, u_entry = rows_prs.total_site(fx)
    h0 = 0.4 * u * u
    level = 0
    p0 = ptot - 0.5 * h0
    fan = ('type fanPressure; direction in; fanCurve table ((0 %r) (%r 0)); p0 uniform %r; value uniform %r;'
           % (h0, 2 * q, p0, level))
    wrong = 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0 + h0, level)
    return [rows.arm('%s_%s_inflow' % (pf, patch), pf, patch, [(pf, patch, fan), ('U', patch, u_entry)],
                     [(pf, patch, wrong)])]


# ---------------------------------------------------------------------------------------------------------------------
# psi and gamma named on a kinematic p

def b_total_psi_kinematic(fx, base):
    """totalPressure with psi and gamma named on simpleFoam's and pimpleFoam's kinematic p: OpenFOAM's updateCoeffs
    takes the incompressible branch there and never reads psi (totalPressureFvPatchScalarField.C:203-207); the
    constructor reads gamma because psi is named (:66). brae refused the case before round 2 of unit VTP. Arm: the
    kinematic form with psi and gamma named; wrong, fixedValue at p0, the dynamic head left out (rows_prs.b_total_rcf's
    wrong form), so the arm holds that the case runs as OpenFOAM runs it

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): simpleFoam 2.553e+01 /
    4.293e-12, pimpleFoam 7.231e+00 / 3.626e-12; fail-proof BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM=1 red at
    3.441e-02 and 7.561e-03. OpenFOAM against itself with p0 moved by 1e-12 (local CPU, simpleFoam): 2.3e-12"""
    patch, p0, u_entry = rows_prs.total_site(fx)
    right = 'type totalPressure; psi thermo:psi; gamma 1.4; p0 uniform %r; value uniform 0;' % p0
    return [rows.arm('p_%s_psi_ignored' % patch, 'p', patch, [('p', patch, right), ('U', patch, u_entry)],
                     [('p', patch, 'type fixedValue; value uniform %r;' % p0)])]



# ---------------------------------------------------------------------------------------------------------------------
# nonDimensional: fanPressure's (fanPressureFvPatchScalarField.C:184-212) and fan's mode (fanFvPatchFields.C:119-147)

# rpm and dm at which the rate's factor 120/(pi^3 dm^3 rpm) is 1/2 and the rise's factor pi^4 (rpm dm)^2/1800 is 4, so
# that a curve given in the dimensional rate and rise, its rates halved and its rises quartered, is the same fan run
# nonDimensional: the right form then runs the operating point of the dimensional row it is built from. The two factors'
# product is not 1: at 1/2 and 2 a curve through the origin (rows.py's rhoSimpleFoam fan) reads the same either way, and
# that row's premise was 1.250e-05 (local)
ND_RPM = 9.060850033247018
ND_DM = 0.9488499966575887
ND_RATE = 0.5
ND_RISE = 4.0
ND_KEYS = 'rpm constant %r; dm %r; ' % (ND_RPM, ND_DM)


def nondim_table(entry):
    """`fanCurve table ((x y) ...)` with every x times ND_RATE and every y over ND_RISE"""
    import re
    m = re.search(r'fanCurve table \((.*?)\);', entry)
    pts = re.findall(r'\(\s*(\S+)\s+(\S+)\s*\)', m.group(1))
    body = ' '.join('(%r %r)' % (float(x) * ND_RATE, float(y) / ND_RISE) for x, y in pts)
    return entry[:m.start()] + 'fanCurve table (%s);' % body + entry[m.end():]


def b_fan_pressure_nondim(fx, base):
    """fanPressure nonDimensional true, rpm and dm (fanPressureFvPatchScalarField.C:109-113, :184-212): the flow rate
    made 120 Q/(pi^3 dm^3 rpm) before the curve and the curve's value made pd pi^4 (rpm dm)^2/1800 after it, the curve
    that of the dimensional row (simpleFoam, pimpleFoam: fanPressure-inflow's; rhoSimpleFoam, rhoCentralFoam, interFoam:
    rows.py's fanPressure row's) given in those units (ND_RATE, ND_RISE). Wrong: the same entry without nonDimensional,
    its curve read as dimensional. interFoam also carries arm p_rgh_inlet_nondim_off: `nonDimensional n`, which brae's
    interFoam refused as not false before round 2 of unit VTP; wrong, as rows.py's, totalPressure at p0

    MEASURED (Arrhenius jobs 6833930 and 6834272 for interFoam, one GH200, OpenFOAM v2412 serial, premise / gate):
    simpleFoam 6.529e-01 / 4.036e-12, pimpleFoam 1.907e+00 / 4.871e-12, rhoSimpleFoam 5.836e-04 / 2.066e-13,
    rhoCentralFoam 1.407e-02 / 3.800e-14, interFoam 5.509e-01 / 2.024e-10 (_nondim_off 9.907e-01 / 2.024e-10). Fail-proof
    BRAE_CONTROL_FAN_NONDIMENSIONAL_UNSCALED=1: every _nondim arm red at its premise, _nondim_off green. OpenFOAM
    against itself with rpm moved by 1e-12 (local CPU): simpleFoam 1.6e-12, interFoam 1.0e-12"""
    # interFoam: rows.py's site, the outlet blowing out; on the inlet (fanPressure-inflow's) the full-height water
    # inflow against the fixture's layer is ill-posed (rows.py), and brae and OpenFOAM part at 1.4e-05 there (job 6833930)
    if fx['fluid'] == 'incompressible':
        src = b_fan_pressure_inflow(fx, base)[0]
    else:
        src = rows.b_fan_pressure(fx, base)[0]
    pf = rows.pressure(fx) if fx['fluid'] != 'supersonic' else 'p'
    patch = src['patch']
    fan = [e for f, p, e in src['edits'] if f == pf and p == patch and 'fanPressure' in e][0]
    nd = nondim_table(fan)
    right = nd.replace('type fanPressure; ', 'type fanPressure; nonDimensional true; %s' % ND_KEYS)
    a = dict(src)
    a['name'] = '%s_%s_nondim' % (pf, patch)
    a['edits'] = [(f, p, right if (f == pf and p == patch) else e) for f, p, e in src['edits']]
    a['wrong'] = [(pf, patch, nd)]
    arms = [a]
    if fx['fluid'] == 'twoPhase':
        off = dict(src)
        off['name'] = '%s_%s_nondim_off' % (pf, patch)
        off['edits'] = [(f, p, e.replace('type fanPressure; ', 'type fanPressure; nonDimensional n; ')
                         if (f == pf and p == patch) else e) for f, p, e in src['edits']]
        arms.append(off)
    return arms


def b_fan_nondim(fx, base):
    """fan's mode nonDimensional (fanFvPatchFields.C:119-147): the curve read at 120 sum(Q)/(pi^3 dm^3 rpm) and its value
    made pdNonDim pi^4 (dm rpm)^2/1800 on every face, the curve fan-modes' volumeFlowRate line given in those units
    (ND_RATE, ND_RISE). Arm _nonDimensional: `mode nonDimensional`; arm _nonDimensional_compat: the older switch
    `nonDimensional yes` with no mode (fanFvPatchField.C:93-100); wrong, each the same curve under mode volumeFlowRate,
    read unscaled. Arm _both_switches: `nonDimensional yes; uniformJump yes`, which OpenFOAM's constructor ends in
    uniformVelocity (:93-106) and brae refused before round 2 of unit VTP; wrong, fan-modes' velocity line under mode
    velocity, as its uniformVelocity arm's

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): _nonDimensional and
    _compat on simpleFoam 1.130e+00 / 8.528e-12, pimpleFoam 1.117e+00 / 3.071e-12, rhoSimpleFoam 1.425e-03 /
    4.167e-12, interFoam 6.624e-01 / 1.201e-10; _both_switches 1.994e-02 / 8.469e-12, 9.365e-03 / 3.071e-12,
    2.486e-03 / 4.167e-12, 8.988e-02 / 1.201e-10; restart arms within 1.2e-10. Fail-proofs
    BRAE_CONTROL_FAN_NONDIMENSIONAL_UNSCALED=1 (the nonDimensional arms red at their premise, _both_switches green)
    and BRAE_CONTROL_FAN_MODE_VELOCITY=1 (every arm red). OpenFOAM against itself with rpm moved by 1e-12 (local
    CPU, simpleFoam): 3.4e-12"""
    pf = rows.pressure(fx)
    dp = 0.2 * rows_jump.head(fx)
    slope = -dp / rows.u_speed(fx)
    if fx['fluid'] == 'twoPhase':
        slope = 0.1 * slope
    area = fixtures.H * fixtures.D
    level = rows_jump.p_level(fx, base)
    table = 'jumpTable polynomial 2((%r 0) (%r 1));' % (2 * dp / ND_RISE, slope / area / (ND_RATE * ND_RISE))
    nd = 'type fan; patchType cyclic; mode nonDimensional; %s%s value %s;' % (ND_KEYS, table, level)
    compat = 'type fan; patchType cyclic; nonDimensional yes; %s%s value %s;' % (ND_KEYS, table, level)
    rate = 'type fan; patchType cyclic; mode volumeFlowRate; %s value %s;' % (table, level)
    vel_table = 'jumpTable polynomial 2((%r 0) (%r 1));' % (2 * dp, slope)
    both = 'type fan; patchType cyclic; nonDimensional yes; uniformJump yes; %s%s value %s;' % (ND_KEYS, vel_table, level)
    vel = 'type fan; patchType cyclic; mode velocity; %s value %s;' % (vel_table, level)
    return [rows_jump.baffle_arm(fx, pf, nd, rate, pf + '_baffle_nonDimensional'),
            rows_jump.baffle_arm(fx, pf, compat, rate, pf + '_baffle_nonDimensional_compat'),
            rows_jump.baffle_arm(fx, pf, both, vel, pf + '_baffle_both_switches')], dict(rows_jump.BAFFLES)



# ---------------------------------------------------------------------------------------------------------------------
# kappaMethod lookup (temperatureCoupledBase.C:152-162, :347-389), of T

KAPPA_LOOKUP = 'kappaMethod lookup; kappa T;'


def b_coupled_kappa_lookup(fx, base):
    """compressible::turbulentTemperatureCoupledBaffleMixed with kappaMethod lookup of T on the master side only: the
    master's kappa T's patch values there (patch_.patchField(T), :355-364), ~300 to 350 W/m/K, the slave's KDeltaNbr the
    master's through nbrField.kappa(nbrField) (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:350). Wrong:
    the master's kappaMethod fluidThermo

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): rhoSimpleFoam 7.074e-02 /
    3.162e-13, rhoCentralFoam 3.105e-02 / 5.418e-14; fail-proof BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_AS_FLUID=1 red
    at the premise"""
    typ = 'compressible::turbulentTemperatureCoupledBaffleMixed'
    fluid = coupled_entry(typ, 'kappaMethod fluidThermo;')
    look = coupled_entry(typ, KAPPA_LOOKUP)
    a = rows_tbaf.plate_arm(fx, base, 'T_plate_kappa_lookup', 'mappedWall', fluid, fluid)
    a['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, look) for x in a['edits']]
    return [a], dict(rows_tbaf.PLATE)


def b_ewhf_kappa_lookup(fx, base):
    """externalWallHeatFluxTemperature's flux mode with kappaMethod lookup of T: refGrad = q/kappa (:339-349), kappa T's
    patch values (temperatureCoupledBase.C:355-364). Wrong: the same flux with the thermo's kappaEff

    MEASURED (Arrhenius job 6833930, one GH200, OpenFOAM v2412 serial, premise / gate): rhoSimpleFoam 1.643e-01 /
    1.293e-13, rhoCentralFoam 2.766e-02 / 2.763e-13; fail-proof BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_AS_FLUID=1 red
    at the premise. OpenFOAM against itself with the flux moved by 1e-12 (local CPU, rhoSimpleFoam): 1.4e-13"""
    p = 'top'
    q = 2.0e5 if rows_thermal.sup(fx) else 2.0e3
    flux = 'mode flux; q uniform %r;' % q
    return [rows.arm('T_top_kappa_lookup', 'T', p, [('T', p, rows_thermal.ewhf(flux, KAPPA_LOOKUP))],
                     [('T', p, rows_thermal.ewhf(flux))])]


TYPES = {
    'fanPressure-in': ('any', b_fan_pressure_in, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fanPressure-psi': ('any', b_fan_pressure_psi, 'rhoSimpleFoam rhoCentralFoam', False),
    'maxwellSlipU-variants': ('lam', b_maxwell_variants, 'rhoCentralFoam', False),
    'porousBafflePressure-uniformJump': ('any', b_porous_uniform, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
    'plenumPressure-rho': ('any', b_plenum_rho, 'simpleFoam pimpleFoam interFoam', True),
    'fan-modes': ('any', b_fan_modes, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
    'fanPressure-inflow': ('any', b_fan_pressure_inflow, 'simpleFoam pimpleFoam', False),
    'fanPressure-nonDimensional': ('any', b_fan_pressure_nondim,
                                   'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fan-nonDimensional': ('any', b_fan_nondim, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
    'totalPressure-psi-kinematic': ('any', b_total_psi_kinematic, 'simpleFoam pimpleFoam', False),
    'compressible::turbulentTemperatureCoupledBaffleMixed-kappaFunction':
        ('any', kappa_function_builder('compressible::turbulentTemperatureCoupledBaffleMixed'), rows_tbaf.SOLVERS, False),
    'compressible::turbulentTemperatureRadCoupledMixed-kappaFunction':
        ('any', kappa_function_builder('compressible::turbulentTemperatureRadCoupledMixed'), rows_tbaf.SOLVERS, False),
    'compressible::turbulentTemperatureCoupledBaffleMixed-kappaLookup':
        ('any', b_coupled_kappa_lookup, rows_tbaf.SOLVERS, False),
    'externalWallHeatFluxTemperature-kappaLookup': ('any', b_ewhf_kappa_lookup, rows_tbaf.SOLVERS, False),
    'humidityTemperatureCoupledMixed-kappaFunction':
        ('any', kappa_function_builder('humidityTemperatureCoupledMixed'), rows_tbaf.SOLVERS, False),
}
