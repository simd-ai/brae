"""The velocity inlets and outlets of U12, half A (Phase 2): the conditions that form an inlet or outlet velocity
from the flux, a flow rate or the patch's geometry. rows.py reads TYPES here (unit_types).

WHERE EACH ACTS. A pressure-driven inlet goes on the channel's inlet with p fixed there (the flow is driven by the
pressure difference between the two ends), except in interFoam, whose inlet is the water's and whose atmosphere is the
top: there it replaces the top's pressureInletOutletVelocity under the fixture's totalPressure p_rgh. An outlet condition
goes on the outlet. A geometric inlet (swirl, cylindrical) replaces the inlet's fixedValue, its axis chosen so that the
velocity it forms lies in the channel's plane (a component along the empty direction is not solved).

THE WRONG FORMS (the user's decision D5, 2026-12-14): the nearest plausible misreading of each -- the flux's normal
component dropped for zeroGradient, the average left out, the direction left out, the inflow switch's normal component
extrapolated as pressureInletOutletVelocity does, the profile never formed (the `value` entry held). A variant's wrong form
is the condition with the key left out (its default).
"""
import fixtures
import rows


def inlet_level(fx):
    """the inlet's pressure under a pressure-driven inlet: the fixture's dynamic head over its outlet level"""
    u = rows.u_speed(fx)
    if fx['fluid'] == 'incompressible':
        return 0.6 * u * u
    return 100000 + 0.6 * 1.16 * u * u


def site(fx):
    """(patch, the value entry's vector) where a pressure-driven inlet acts"""
    if fx['fluid'] == 'twoPhase':
        return 'top', '(0 0 0)'
    return 'inlet', '(%r 0 0)' % rows.u_speed(fx)


def pin(fx):
    """the edits that fix the pressure on the inlet (the supersonic inlet's is fixed already, interFoam's top is the
    fixture's totalPressure)"""
    if fx['fluid'] in ('incompressible', 'compressible'):
        return [('p', 'inlet', 'type fixedValue; value uniform %r;' % inlet_level(fx))]
    return []


def direction(fx):
    """an inlet direction 0.2 off the patch normal, pointing into the domain"""
    return '(0.2 -1 0)' if fx['fluid'] == 'twoPhase' else '(1 0.2 0)'


# ---------------------------------------------------------------------------------------------------------------------
# from the flux

def b_pressure_inlet(fx, base):
    """U = n*phi/magSf, or n*phi/(rho_b*magSf) for a mass flux, at every updateCoeffs
    (pressureInletVelocityFvPatchVectorField.C:112-137). Wrong: zeroGradient, the flux's normal velocity left out"""
    s, v = site(fx)
    e = pin(fx) + [('U', s, 'type pressureInletVelocity; value uniform %s;' % v)]
    return [rows.arm('U_' + s, 'U', s, e, [('U', s, 'type zeroGradient;')])]


def b_pressure_inlet_uniform(fx, base):
    """pressureInletVelocity's value made uniform, nf*gSum(Sf & U)/gSum(magSf)
    (pressureInletUniformVelocityFvPatchVectorField.C:99-107). Wrong: pressureInletVelocity, the average left out.
    On the supersonic fixture the inlet's flux is its own value's (rhoCentralFoam's boundary flux is rho_b U_b . Sf), so
    a uniform start stays uniform under both forms (1.6e-14 apart, local OpenFOAM): there both start from a profile
    across the inlet, which the average flattens"""
    s, v = site(fx)
    if fx['fluid'] == 'supersonic':
        u = rows.u_speed(fx)

        def entry(typ):
            def at(centres):
                return 'type %s; value %s;' % (typ, fixtures.nonuniform(
                    [(u * (0.8 + 0.4 * c[1] / fixtures.H), 0.0, 0.0) for c in centres]))
            return at
        return [rows.arm('U_' + s, 'U', s, [('U', s, entry('pressureInletUniformVelocity'))],
                         [('U', s, entry('pressureInletVelocity'))])]
    e = pin(fx) + [('U', s, 'type pressureInletUniformVelocity; value uniform %s;' % v)]
    return [rows.arm('U_' + s, 'U', s, e, [('U', s, 'type pressureInletVelocity; value uniform %s;' % v)])]


def b_pressure_directed(fx, base):
    """U = inletDir*phi/((n & inletDir)*magSf) (pressureDirectedInletVelocityFvPatchVectorField.C:141-164), the
    direction 0.2 off the normal. Wrong: pressureInletVelocity, the direction left out"""
    s, v = site(fx)
    e = pin(fx) + [('U', s, 'type pressureDirectedInletVelocity; inletDirection uniform %s; value uniform %s;'
                    % (direction(fx), v))]
    return [rows.arm('U_' + s, 'U', s, e, [('U', s, 'type pressureInletVelocity; value uniform %s;' % v)])]


def b_pressure_directed_io(fx, base):
    """a mixed condition: refValue inletDir*phi/((n & inletDir)*magSf), valueFraction neg(phi)
    (pressureDirectedInletOutletVelocityFvPatchVectorField.C:155-182). Wrong: pressureNormalInletOutletVelocity, the
    direction left out"""
    s, v = site(fx)
    e = pin(fx) + [('U', s, 'type pressureDirectedInletOutletVelocity; inletDirection uniform %s; value uniform %s;'
                    % (direction(fx), v))]
    return [rows.arm('U_' + s, 'U', s, e,
                     [('U', s, 'type pressureNormalInletOutletVelocity; value uniform %s;' % v)])]


def b_pressure_normal_io(fx, base):
    """a mixed condition: refValue n*phi/magSf, valueFraction neg(phi)
    (pressureNormalInletOutletVelocityFvPatchVectorField.C:116-148). Wrong: pressureInletOutletVelocity, whose inflow
    fixes the tangential components only and extrapolates the normal one"""
    s, v = site(fx)
    e = pin(fx) + [('U', s, 'type pressureNormalInletOutletVelocity; value uniform %s;' % v)]
    return [rows.arm('U_' + s, 'U', s, e,
                     [('U', s, 'type pressureInletOutletVelocity; value uniform %s;' % v)])]


def b_flux_corrected(fx, base):
    """zeroGradient, then its normal component replaced by the flux's: U = U_c - n*(n & U_c) + n*phi/magSf at every
    evaluate, phi/(rho_b*magSf) under a mass flux (fluxCorrectedVelocityFvPatchVectorField.C:94-130). Wrong:
    zeroGradient. On the pressure-driven inlet, where the flow develops: at the channel's outlet the corrected flux and
    the cell's normal velocity agreed to 1.4e-08 (pimpleFoam) and 1.6e-06 (rhoSimpleFoam), the pressure gradient there
    uniform (local OpenFOAM premise, 2026-12-14). interFoam's top is open to the atmosphere and its flux there is the
    pressure's, so it keeps the outlet, where it told the two apart by 2.5e-04"""
    if fx['fluid'] == 'twoPhase':
        s = 'outlet'
        v = '(%r 0 0)' % rows.u_speed(fx)
        e = []
    elif fx['fluid'] == 'supersonic':
        # the supersonic outlet's corrected velocity fed its own flux and OpenFOAM stopped on a negative temperature
        # at step 30 (local, 2026-12-14). On the wall the flux is the wall's own, zero, so the condition holds the
        # normal velocity at zero where zeroGradient lets the cells' through
        s = 'top'
        v = '(0 0 0)'
        e = []
    else:
        s, v = site(fx)
        e = pin(fx)
    e = e + [('U', s, 'type fluxCorrectedVelocity; value uniform %s;' % v)]
    return [rows.arm('U_' + s, 'U', s, e, [('U', s, 'type zeroGradient;')])]


# ---------------------------------------------------------------------------------------------------------------------
# flowRateInletVelocity's variants. Its own row (rows.py, b_flow_rate) gates the volumetric rate against the value entry
# held; these are the keys that change what the rate means, each its own arm, the key set in the arm and the default in
# the wrong form.

def flow_rate_inlet_rates(fx):
    """(volumetric rate, mass rate, the rhoInlet entry where no rho is registered)"""
    u = rows.u_speed(fx)
    q = 1.2 * u * fixtures.H * fixtures.D
    m = 1.16 * q if fx['fluid'] in ('compressible', 'supersonic') else q
    ri = 'rhoInlet 2; ' if fx['fluid'] == 'incompressible' else ''
    return q, m, ri


def b_flow_rate_variants(fx, base):
    """flowRateInletVelocity's rate keys (flowRateInletVelocityFvPatchVectorField.C:60-100, updateCoeffs :200-238).
    Arm U_inlet_mass (variant volumetricFlowRate|massFlowRate, .C:72-82): massFlowRate, divided by the registered rho's
    patch values or, where none is registered, by rhoInlet (here 2, .C:225-233); wrong the volumetricFlowRate of the same
    number. Arm U_inlet_rho_none (variant rho, .C:80 and :208): massFlowRate with `rho none`, the volumetric branch;
    wrong the same entry under the default rho"""
    q, m, ri = flow_rate_inlet_rates(fx)
    v = 'value uniform (%r 0 0);' % rows.u_speed(fx)
    return [rows.arm('U_inlet_mass', 'U', 'inlet',
                     [('U', 'inlet', 'type flowRateInletVelocity; massFlowRate %r; %s%s' % (m, ri, v))],
                     [('U', 'inlet', 'type flowRateInletVelocity; volumetricFlowRate %r; %s' % (m, v))]),
            rows.arm('U_inlet_rho_none', 'U', 'inlet',
                     [('U', 'inlet', 'type flowRateInletVelocity; massFlowRate %r; rho none; %s%s' % (m, ri, v))],
                     [('U', 'inlet', 'type flowRateInletVelocity; massFlowRate %r; %s%s' % (m, ri, v))])]


def b_flow_rate_extrapolate(fx, base):
    """flowRateInletVelocity with `extrapolateProfile true` (variant extrapolateProfile, .C:68): the cells' profile, its
    normal component scaled (or shifted) to the rate and its tangential one kept (.C:162-191). Wrong: the uniform
    profile, the key's default"""
    q, m, ri = flow_rate_inlet_rates(fx)
    v = 'value uniform (%r 0 0);' % rows.u_speed(fx)
    return [rows.arm('U_inlet', 'U', 'inlet',
                     [('U', 'inlet', 'type flowRateInletVelocity; volumetricFlowRate %r; extrapolateProfile true; %s'
                       % (q, v))],
                     [('U', 'inlet', 'type flowRateInletVelocity; volumetricFlowRate %r; %s' % (q, v))])]


# ---------------------------------------------------------------------------------------------------------------------
# outlets matched to a flow rate

def outflow(fx):
    """1.2 times the fixture's inflow, volumetric"""
    return 1.2 * rows.u_speed(fx) * fixtures.H * fixtures.D


def b_flow_rate_outlet(fx, base):
    """the cells' outflow profile, its reverse flow removed, scaled (or shifted) to the rate
    (flowRateOutletVelocityFvPatchVectorField.C:143-182). Arm U_outlet: volumetricFlowRate, wrong zeroGradient.
    Arm U_outlet_mass (variant volumetricFlowRate|massFlowRate, .C:65-77): massFlowRate, wrong volumetricFlowRate at the
    same number; where no rho is registered OpenFOAM divides by rhoOutlet (.C:206-217), here 2. Arm U_outlet_rho_none
    (variant rho, .C:192): massFlowRate with `rho none`, the volumetric branch, wrong the same rate under the default
    rho"""
    u = rows.u_speed(fx)
    q = outflow(fx)
    v = 'value uniform (%r 0 0);' % u
    # the mass rate: the volumetric one times the gas's density; in interFoam the same number, so that both forms of
    # each variant arm keep the outlet's velocity within the fixture's Courant number
    m = 1.16 * q if fx['fluid'] in ('compressible', 'supersonic') else q
    # ...but on the supersonic fixture a mass rate above the inflow's drains the channel: the outlet's velocity
    # m/(rho_b*A) rises as rho_b falls, and OpenFOAM stopped on a negative temperature at step 29 (local, 2026-12-14).
    # There the mass arms draw 0.8 of the inflow's mass rate.
    if fx['fluid'] == 'supersonic':
        m = 0.8 * 1.16 * u * fixtures.H * fixtures.D
    ro = 'rhoOutlet 2; ' if fx['fluid'] == 'incompressible' else ''
    a = [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', 'type flowRateOutletVelocity; volumetricFlowRate %r; %s'
                                               % (q, v))],
                  [('U', 'outlet', 'type zeroGradient;')]),
         rows.arm('U_outlet_mass', 'U', 'outlet',
                  [('U', 'outlet', 'type flowRateOutletVelocity; massFlowRate %r; %s%s' % (m, ro, v))],
                  [('U', 'outlet', 'type flowRateOutletVelocity; volumetricFlowRate %r; %s' % (m, v))]),
         rows.arm('U_outlet_rho_none', 'U', 'outlet',
                  [('U', 'outlet', 'type flowRateOutletVelocity; massFlowRate %r; rho none; %s%s' % (m, ro, v))],
                  [('U', 'outlet', 'type flowRateOutletVelocity; massFlowRate %r; %s%s' % (m, ro, v))])]
    return a


def b_matched_flow_rate_outlet(fx, base):
    """the cells' outflow profile scaled to the inlet patch's flow rate, -gSum(Sf & U_inlet) after the inlet's own
    updateCoeffs (matchedFlowRateOutletVelocityFvPatchVectorField.C:125-185). Arm U_outlet: volumetric (the default),
    wrong zeroGradient. Arm U_outlet_mass (variant volumetric, .C:61): `volumetric false`, the mass rates with the
    registered rho on each patch (.C:213-225), wrong the default; only where a rho is registered: an incompressible
    solver's OpenFOAM stops there (.C:229-230), so the variant does not apply to simpleFoam and pimpleFoam"""
    v = 'value uniform (%r 0 0);' % rows.u_speed(fx)
    a = [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', 'type matchedFlowRateOutletVelocity; inletPatch inlet; %s'
                                               % v)],
                  [('U', 'outlet', 'type zeroGradient;')])]
    # not on the supersonic fixture either: the mass-matched outlet's velocity rises as the channel's density falls,
    # and OpenFOAM stopped on a negative temperature at step 145 (local, 2026-12-14); its default arm runs
    if fx['fluid'] not in ('incompressible', 'supersonic'):
        a.append(rows.arm('U_outlet_mass', 'U', 'outlet',
                          [('U', 'outlet', 'type matchedFlowRateOutletVelocity; inletPatch inlet; volumetric false; %s'
                            % v)],
                          [('U', 'outlet', 'type matchedFlowRateOutletVelocity; inletPatch inlet; %s' % v)]))
    return a


# ---------------------------------------------------------------------------------------------------------------------
# geometric inlets

def omega(fx):
    """a rotation whose velocity at 0.5 m from the axis is a tenth of the inlet speed, in rpm"""
    import math
    w = 0.2 * rows.u_speed(fx)
    return w * 60.0 / (2.0 * math.pi)


def b_swirl_flow_rate(fx, base):
    """the flow rate's mean normal velocity plus a rotation about the axis, (axis ^ omega*(Cf - origin)) + n*avgU, avgU
    -flowRate/gSum(magSf), divided by rho_b under a mass flux (swirlFlowRateInletVelocityFvPatchVectorField.C:145-198).
    The axis is z, 0.5 m upstream of the inlet's middle, so the rotation shears the inflow in the channel's plane.
    Wrong: flowRateInletVelocity at the same rate, the rotation left out"""
    u = rows.u_speed(fx)
    q = 1.2 * u * fixtures.H * fixtures.D
    mass = fx['fluid'] in ('compressible', 'supersonic')
    rate = 1.16 * q if mass else q
    e = ('type swirlFlowRateInletVelocity; flowRate constant %r; rpm constant %r; origin (-0.5 0.25 0.025); '
         'axis (0 0 1); value uniform (%r 0 0);' % (rate, omega(fx), u))
    w = 'type flowRateInletVelocity; %s %r; value uniform (%r 0 0);' % (
        'massFlowRate' if mass else 'volumetricFlowRate', rate, u)
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', e)], [('U', 'inlet', w)])]


def b_swirl_inlet(fx, base):
    """axial, radial and tangential velocities, each a Function1 of the radius from the axis
    (swirlInletVelocityFvPatchVectorField.C:124-151). The axis is the channel's, through the inlet's middle, so the
    radius is the distance from mid-height and the radial velocity spreads the inflow towards the walls; the axial
    velocity a table of the radius, 1.2 u on the axis and 0.8 u at the walls; no tangential velocity (it would lie along
    the empty direction). Wrong: fixedValue at the patch's value, the profile never formed"""
    u = rows.u_speed(fx)
    e = ('type swirlInletVelocity; origin (0 0.25 0.025); axis (1 0 0); axialVelocity table ((0 %r) (0.25 %r)); '
         'radialVelocity constant %r; tangentialVelocity constant 0; value uniform (%r 0 0);'
         % (1.2 * u, 0.8 * u, 0.05 * u, u))
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', e)],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


def b_cylindrical_inlet(fx, base):
    """a rotation, an axial and a radial velocity about an axis, each a Function1 of time
    (cylindricalInletVelocityFvPatchVectorField.C:125-150). The axis is z, 0.5 m upstream of the inlet's middle: the
    radial velocity (the fixture's speed) points into the channel and fans out, the rotation shears it; no axial
    velocity (along the empty direction). Wrong: fixedValue at the patch's value, the profile never formed"""
    u = rows.u_speed(fx)
    e = ('type cylindricalInletVelocity; origin (-0.5 0.25 0.025); axis (0 0 1); axialVelocity constant 0; '
         'radialVelocity constant %r; rpm constant %r; value uniform (%r 0 0);' % (u, omega(fx), u))
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', e)],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


# ---------------------------------------------------------------------------------------------------------------------
# the PID-controlled inlet

def pid_topo_set():
    """two face zones across the channel: `upstream` the whole section at x = 0.5, `downstream` the lower half of the
    section at x = 1.5, so the controller's venturi has two areas (pressurePIDControlInletVelocity...C:264-271 divides
    by Aa - Ab and takes log(Aa/Ab): one constant section is 0/0)"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name upF; type faceSet; action new; source boxToFace; box (0.49 -1 -1) (0.51 1 1); }
    { name upstream; type faceZoneSet; action new; source setToFaceZone; faceSet upF; }
    { name downF; type faceSet; action new; source boxToFace; box (1.49 -1 -1) (1.51 0.25 1); }
    { name downstream; type faceZoneSet; action new; source setToFaceZone; faceSet downF; }
);
"""


def b_pid(fx, base):
    """a uniform inlet velocity -nf*(QTarget + P*error + I*errorIntegral + D*errorDifferential)/A, the flow rate a
    venturi between two face zones would pass at the target pressure drop, controlled on the measured drop
    (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332); the error and its integral carry from one step to
    the next. The target is the drop the fixture's own inflow gives across the zones' areas. Wrong: fixedValue at the
    patch's value, the controller never run"""
    u = rows.u_speed(fx)
    rho = 1.0 if fx['fluid'] == 'incompressible' else (1000.0 if fx['fluid'] == 'twoPhase' else 1.16)
    aa = fixtures.H * fixtures.D
    ab = 0.5 * aa
    a = (1 / ab ** 2 - 1 / aa ** 2) / (2 * rho)
    q = u * fixtures.H * fixtures.D
    dp = a * q * q
    # under a mass flux the controller divides by the patch's rho, and its `rho` defaults to `none`, which OpenFOAM
    # then fails to look up (C:140, :244: "failed lookup of none", local rhoSimpleFoam premise 2026-12-14)
    named = 'rho rho; ' if fx['fluid'] in ('compressible', 'supersonic') else ''
    gains = 'P 0.1; I 0.01; '
    internal = None
    if fx['fluid'] == 'compressible':
        # rhoSimpleFoam's steady QMeasured = sqrt(deltaP/a) (C:307-311) needs a positive drop at every call. From the
        # uniform 1e5 start the first call measures -4.4e-11 (rounding) and every field is NaN; p starts instead at the
        # drop the fixed-inflow fixture settles to between the zones (3.6 to 3.8 Pa over 1 m at iterations 10 to 20,
        # local OpenFOAM). At P 0.1 and I 0.01 the controller's first step (+0.8% inflow) moves that drop to 437 Pa, then
        # -93 Pa, NaN at iteration 3; at P 0.01 and I 0.001, NaN at iteration 5; at P 0.001 and I 0.0001 it stays between
        # 3.7 and 4.8 Pa over the 20 iterations, the inflow rising 20.008 to 20.043 (local OpenFOAM, 2026-12-16)
        gains = 'P 0.001; I 0.0001; '
        g = 3.7
        cells = []
        for j in range(fixtures.NY):
            for i in range(fixtures.NX):
                x = (i + 0.5) * fixtures.L / fixtures.NX
                cells.append('%r' % (100000.0 + g * (fixtures.L - x)))
        internal = {'p': 'nonuniform List<scalar> %d (%s)' % (len(cells), ' '.join(cells))}
    e = ('type pressurePIDControlInletVelocity; upstream upstream; downstream downstream; deltaP %r; %s'
         'D 0; %svalue uniform (%r 0 0);' % (dp, gains, named, u))
    arm = rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', e)],
                   [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])
    if internal:
        arm['internal'] = internal
    arm['system'] = {'topoSetDict': pid_topo_set()}
    extra = {'mesh_utils': ['topoSet']}
    # A steady solve takes QMeasured = sqrt(deltaP/a) (C:307-311), NaN once the measured drop goes negative. Under the
    # simple fixture's SIMPLEC with p unrelaxed it does at iteration 2: 31.1 then -2.7, and every field is NaN from
    # there (local OpenFOAM, zones at x = 0.5 and 1.5; at 0.1 and 1.9, 41.6 then -9.8). With p relaxed 0.3, the
    # factor the compressible fixture already carries, it stays between 2.8 and 9.1 over the 20 iterations. The
    # equations' factors are the fixture's own, restated so the entry is the same whether merged or replaced.
    if fx['fluid'] == 'incompressible' and not fx['transient']:
        extra['solution'] = 'relaxationFactors { fields { p 0.3; } equations { U 0.9; ".*" 0.9; } }\n'
    return [arm], extra


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'pressureInletVelocity': ('any', b_pressure_inlet, ALL, False),
    'pressureInletUniformVelocity': ('any', b_pressure_inlet_uniform, ALL, False),
    'pressureDirectedInletVelocity': ('any', b_pressure_directed, ALL, False),
    'pressureDirectedInletOutletVelocity': ('any', b_pressure_directed_io, ALL, False),
    'pressureNormalInletOutletVelocity': ('any', b_pressure_normal_io, ALL, False),
    'fluxCorrectedVelocity': ('any', b_flux_corrected, ALL, False),
    'flowRateOutletVelocity': ('any', b_flow_rate_outlet, ALL, False),
    'matchedFlowRateOutletVelocity': ('any', b_matched_flow_rate_outlet, ALL, False),
    'swirlFlowRateInletVelocity': ('any', b_swirl_flow_rate, ALL, False),
    'swirlInletVelocity': ('any', b_swirl_inlet, ALL, False),
    'cylindricalInletVelocity': ('any', b_cylindrical_inlet, ALL, False),
    # flowRateInletVelocity's variant keys, as rows of their own: its row is rows.py's, whose builder this unit may not
    # edit
    'flowRateInletVelocity_variants': ('any', b_flow_rate_variants, ALL, False),
    'flowRateInletVelocity_extrapolateProfile': ('any', b_flow_rate_extrapolate, ALL, False),
    # rhoSimpleFoam on its own start and gains (b_pid): its steady QMeasured = sqrt(deltaP/a) (C:307-311) is NaN from
    # the first call on the compressible fixture's uniform 1e5 start, which measures a drop of -4.4e-11 (rounding)
    'pressurePIDControlInletVelocity': ('any', b_pid, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
}
