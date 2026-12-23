"""The pressure family of U11 (Phase 2): the pressure conditions with no row yet, and the forms of the total
pressures that rows.py's builders cannot build. rows.py reads TYPES here (unit_types). Every behaviour cited is OpenFOAM
v2412's, under src/finiteVolume/fields/fvPatchFields/derived/.

WHERE EACH ACTS. A total pressure goes on the inlet with pressureInletOutletVelocity, the flow driven by it (interFoam:
p_rgh on the outlet the water leaves by, as rows.py's totalPressure row; rhoCentralFoam: on the supersonic inlet, its
velocity and temperature held, so the condition sets the pressure the inflow carries in). A hydrostatic pressure fixes
the level at the outlet (rhoCentralFoam: the inlet, whose outflow takes p from inside). A fixed-flux pressure goes on
the walls, where U fixes its value and the two forms differ (constrainHbyA.C:56-67). The plenum and the syringe drive
the inlet (interFoam: the atmosphere at the top).

THE WRONG FORMS (the user's decision D5, 2026-12-14): for a hydrostatic pressure the rho*g term left out (fixedValue at
the reference value); for fixedFluxExtrapolatedPressure, fixedFluxPressure (the extrapolated HbyA left out, U's own
value in its place); for a total pressure the dynamic term's form (the rotation left out, a Function1 evaluated at the
start, the rho-based form in place of the isentropic one); for the plenum and the syringe the state frozen at the start.
A variant's wrong form is the condition with the key left out (its default), as rows_vin.py's.

THE VARIANTS (the frozen list of boundary-condition variants). `psi` and `gamma` act only where p is in Pa and a psi field is
registered: on a kinematic p the dimPressure/dimDensity branch ignores both (totalPressureFvPatchScalarField.C:217-221),
and interFoam registers no psi, so its lookup stops the run (:192-195). They are gated on rhoSimpleFoam and
rhoCentralFoam (the *_psi rows). plenumPressure's `rho` is one form per solver: present with a volumetric flux, absent
with a mass flux, the other a FatalError (plenumPressureFvPatchScalarField.C:213-243).
"""
import fixtures
import rows

# the fixtures' gas (fixtures.constant_files: perfectGas, molWeight 28.9): R and psi at 300 K
R_GAS = 8314.46261815324 / 28.9
PSI_300 = 1.0 / (R_GAS * 300.0)


def g_file():
    """constant/g for a fixture that has none: uniformDensityHydrostaticPressure reads it through meshObjects::gravity
    (gravityMeshObject.C:44-56, READ_MODIFIED), as interFoam's fixture writes it"""
    return (fixtures.header('uniformDimensionedVectorField', 'g')
            + 'dimensions [0 1 -2 0 0 0 0];\nvalue (0 -9.81 0);\n')


def t_end(fx):
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    if not fx['transient']:
        return float(steps)
    return steps * fixtures.time_step(fx)


def piov(fx):
    return 'type pressureInletOutletVelocity; value uniform (%r 0 0);' % rows.u_speed(fx)


# ---------------------------------------------------------------------------------------------------------------------
# uniformDensityHydrostaticPressure: a fixedValue, pRefValue + rho*((g & Cf) - (g & pRefPoint)) at every updateCoeffs
# (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142); the value entry until then, or evaluated at
# construction without one (:66-69)

def b_hydrostatic(fx, base):
    """the level fixed at the outlet (rhoCentralFoam: the supersonic inlet), the reference point at the patch's
    mid-height, so the profile keeps the level's mean and turns its gradient along the patch. Wrong: fixedValue at
    pRefValue, the rho*g term left out"""
    pf = rows.pressure(fx)
    patch, level, rho = {
        'incompressible': ('outlet', 0, 1.0),
        'compressible': ('outlet', 100000, 1.16),
        'twoPhase': ('outlet', 0, 1.0),
        'supersonic': ('inlet', 100000, 10.0),
    }[fx['fluid']]
    x = 0.0 if patch == 'inlet' else fixtures.L
    ref = '(%r %r %r)' % (x, 0.5 * fixtures.H, 0.5 * fixtures.D)
    e = [(pf, patch, 'type uniformDensityHydrostaticPressure; rho %r; pRefValue %r; pRefPoint %s; value uniform %r;'
          % (rho, level, ref, level))]
    a = rows.arm(pf + '_' + patch, pf, patch, e, [(pf, patch, 'type fixedValue; value uniform %r;' % level)])
    if fx['fluid'] == 'twoPhase':
        return [a]
    return [a], {'constant': {'g': g_file()}}


def b_hydrostatic_skew(fx, base):
    """b_hydrostatic's arm on the sheared channel (fixtures geometry 'skew'), whose internal faces are non-orthogonal.
    The momentum predictor's grad(p) reads the patch's stored value (the `value` entry at the first iteration, p.relax()'s
    blend after it); the pressure fvMatrix's constructor then runs updateCoeffs, which sets the formula (fvMatrix.C:396),
    before fvm::laplacian takes its corrected snGrad's explicit part from fvc::grad(p) (gaussLaplacianSchemes.C), so
    the first corrector's non-orthogonal correction reads the formula on the patch. simpleFoam: also with p relaxed 0.3
    under SIMPLE, where the stored value is the blend at every iteration. Wrong: fixedValue at pRefValue, the rho*g term
    left out"""
    arms, extra = b_hydrostatic(fx, base)
    extra['geometry'] = 'skew'
    if fx['app'] == 'simpleFoam':
        a = arms[0]
        r = rows.arm(a['name'] + '_relaxed', a['field'], a['patch'], a['edits'], a['wrong'])
        s = fixtures.solution(fx, None)
        for old, new in (('consistent yes;', 'consistent no;'),
                         ('relaxationFactors {', 'relaxationFactors { fields { p 0.3; }')):
            assert old in s
            s = s.replace(old, new)
        r['system'] = {'fvSolution': s}
        arms = arms + [r]
    return arms, extra


# ---------------------------------------------------------------------------------------------------------------------
# fixedFluxExtrapolatedPressure: fixedFluxPressure in every member (fixedFluxExtrapolatedPressureFvPatchScalarField.C),
# but constrainHbyA leaves HbyA's extrapolated value on its patches where U fixes its own (constrainHbyA.C:56-67), so
# constrainPressure's gradient carries the cells' HbyA flux through the face

def b_ffep(fx, base):
    """on the walls (interFoam: the floor under the water), where U is noSlip: fixedFluxPressure's gradient there is
    zero, this one's the extrapolated HbyA's normal flux over rAU. Wrong: fixedFluxPressure"""
    pf = rows.pressure(fx)
    lv = rows.fs_level(fx)
    walls = ['bottom'] if fx['fluid'] == 'twoPhase' else ['top', 'bottom']
    e = [(pf, w, 'type fixedFluxExtrapolatedPressure; value uniform %s;' % lv) for w in walls]
    wrong = [(pf, w, 'type fixedFluxPressure; value uniform %s;' % lv) for w in walls]
    return [rows.arm(pf + '_' + walls[0], pf, walls[0], e, wrong)]


# ---------------------------------------------------------------------------------------------------------------------
# the total pressures: totalPressureFvPatchScalarField.C:152-225, p0 - 0.5*rho*neg(phi)*|Up|^2 (Pa, psi none),
# p0/(1 + 0.5*psi*gM1ByG*neg(phi)*|Up|^2)^(1/gM1ByG) (psi set, gamma > 1), p0/(1 + 0.5*psi*neg(phi)*|Up|^2) (psi set,
# gamma <= 1), p0 - 0.5*neg(phi)*|Up|^2 (kinematic)

def total_site(fx):
    """(patch, p0 at the start, the U entry the patch takes): the inflow's dynamic head over the outlet level on the
    inlet; interFoam's outlet at the atmosphere's level. rhoCentralFoam: the top opened, p0 5e4 Pa over the channel's
    level drawing gas in across it. On the supersonic inlet the rho-based form is unstable: p_b = p0 - 0.5*psi*p_b*|U|^2
    multiplies a change of p_b by -0.5*psi*|U|^2 = -2.1 at 600 m/s and 300 K a step, and OpenFOAM's own rhoCentralFoam
    stopped on a negative temperature at step 34 (local, 2026-12-15); through the top the inflow is the normal velocity
    alone (pressureInletOutletVelocity) and the factor stays far below one"""
    u = rows.u_speed(fx)
    fluid = fx['fluid']
    if fluid == 'incompressible':
        return 'inlet', 0.6 * u * u, piov(fx)
    if fluid == 'compressible':
        return 'inlet', 100000 + 0.6 * 1.16 * u * u, piov(fx)
    if fluid == 'twoPhase':
        return 'outlet', 0.0, 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    return 'top', 150000.0, 'type pressureInletOutletVelocity; value uniform (0 0 0);'


def total_edits(fx, base, entry):
    """(edits, patch types): the condition on p and the U entry its patch takes; rhoCentralFoam's top opened, every
    other field the plain patch's entry"""
    pf = rows.pressure(fx)
    patch, _, u_entry = total_site(fx)
    if fx['fluid'] == 'supersonic':
        e = [x for x in rows.open_patch(base, fx, patch, u_entry) if x[0] != pf]
        return e + [(pf, patch, entry)], {patch: 'patch'}
    return [(pf, patch, entry), ('U', patch, u_entry)], {}


def rho_supersonic():
    """the supersonic fixture's density at its 1e5 Pa and 300 K"""
    return 100000 * PSI_300


def level(fx):
    """the value entry a total pressure starts from: the fixture's level"""
    return 100000 if fx['fluid'] in ('compressible', 'supersonic') else 0


def b_total_rcf(fx, base):
    """rhoCentralFoam's totalPressure, the rho-based form (psi none), on the top opened (total_site). rows.py's builder
    puts a kinematic p0 on the supersonic inlet, and OpenFOAM's own rhoCentralFoam stopped on it (exit 134). Wrong:
    fixedValue at p0, the dynamic pressure left out"""
    patch, p0, _ = total_site(fx)
    e, types = total_edits(fx, base, 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, level(fx)))
    return [rows.arm('p_' + patch, 'p', patch, e, [('p', patch, 'type fixedValue; value uniform %r;' % p0)], types)]


def psi_arms(fx, base, typ, extra):
    """the psi variants of a total pressure, gamma 1.4 (the power law) and 1 (linearised). Wrong: psi left out, the
    rho-based form at the same p0. On rhoSimpleFoam's inlet p0 is 5000 Pa over the outlet, so that the inflow reaches
    Mach 0.27 and the forms part by more than round-off"""
    patch, p0, _ = total_site(fx)
    if fx['fluid'] == 'compressible':
        p0 = 105000.0
    out = []
    for name, gamma in (('isentropic', 1.4), ('linearised', 1.0)):
        right = 'type %s; psi thermo:psi; gamma %r; %s; value uniform %r;' % (typ, gamma, extra(fx, p0), level(fx))
        wrong = 'type %s; %s; value uniform %r;' % (typ, extra(fx, p0), level(fx))
        e, types = total_edits(fx, base, right)
        out.append(rows.arm('p_%s_%s' % (patch, name), 'p', patch, e, [('p', patch, wrong)], types))
    return out


def b_total_psi(fx, base):
    """totalPressure's psi variants. Wrong: psi none"""
    return psi_arms(fx, base, 'totalPressure', lambda fx, p0: 'p0 uniform %r' % p0)


def p0_table(fx, p0):
    """p0 rising by 30 % of its head over the fixture's level over the run (10 Pa at interFoam's atmosphere)"""
    rise = 0.3 * (p0 - level(fx)) if p0 != level(fx) else 10.0
    return 'p0 table ((0 %r) (%r %r))' % (p0, t_end(fx), p0 + rise)


def b_uniform_total_forms(fx, base):
    """uniformTotalPressure where rows.py's builder (a kinematic p0 on the inlet) cannot serve: p0 a table rising over
    the run (uniformTotalPressureFvPatchScalarField.C:131-151, p0(t) at every updateCoeffs). Wrong: totalPressure at p0's
    value at the start"""
    pf = rows.pressure(fx)
    patch, p0, _ = total_site(fx)
    e, types = total_edits(fx, base, 'type uniformTotalPressure; %s; value uniform %r;' % (p0_table(fx, p0), level(fx)))
    return [rows.arm(pf + '_' + patch, pf, patch, e,
                     [(pf, patch, 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, level(fx)))], types)]


def b_uniform_total_psi(fx, base):
    """uniformTotalPressure's psi variants, p0 a table. Wrong: psi none"""
    return psi_arms(fx, base, 'uniformTotalPressure', p0_table)


def omega_table(fx):
    """omega about the z axis through the origin, rising threefold over the run. On the inlet (x = 0) the rotation's
    velocity is (-w*y, 0, 0) (rotatingTotalPressureFvPatchScalarField.C:107-118), at the start 0.3 of the inflow speed
    at the top; on rhoCentralFoam's top (y = H) it is (-w*H, w*x, 0), up to 1.2 times the inflow it adds to there"""
    w0 = {'incompressible': 6.0, 'compressible': 12.0, 'supersonic': 30.0, 'twoPhase': 4.0}[fx['fluid']]
    return 'omega table ((0 (0 0 %r)) (%r (0 0 %r)))' % (w0, t_end(fx), 3 * w0)


def b_rotating_total(fx, base):
    """totalPressure with the rotation's velocity added to U's in the dynamic term, omega a table of time. Wrong:
    totalPressure at the same p0, the rotation left out"""
    pf = rows.pressure(fx)
    patch, p0, _ = total_site(fx)
    e, types = total_edits(fx, base, 'type rotatingTotalPressure; p0 uniform %r; %s; value uniform %r;'
                           % (p0, omega_table(fx), level(fx)))
    return [rows.arm(pf + '_' + patch, pf, patch, e,
                     [(pf, patch, 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, level(fx)))], types)]


def b_rotating_total_psi(fx, base):
    """rotatingTotalPressure's psi variants. Wrong: psi none"""
    return psi_arms(fx, base, 'rotatingTotalPressure', lambda fx, p0: 'p0 uniform %r; %s' % (p0, omega_table(fx)))


# ---------------------------------------------------------------------------------------------------------------------
# plenumPressure: a plenum's density and temperature integrated in time from its supply and the patch's mass flow, the
# patch's pressure its isentropic exit pressure on inflow (plenumPressureFvPatchScalarField.C:179-301); the state written
# and read back (:305-325)

def plenum_entry(fx, volume):
    """(patch, the condition's entry with the plenum's volume): a plenum at the inlet's level (interFoam: the
    atmosphere's, the air leaving into it), its supply a little off the patch's flow so that the state moves"""
    fluid = fx['fluid']
    u = rows.u_speed(fx)
    area = fixtures.H * fixtures.D
    if fluid == 'incompressible':
        patch, level, rho, supply = 'inlet', 0.6 * u * u, 1.0, 1.1 * u * area
    elif fluid == 'compressible':
        patch, level, rho, supply = 'inlet', 100000 + 0.6 * 1.16 * u * u, None, 1.1 * 1.16 * u * area
    elif fluid == 'twoPhase':
        patch, level, rho, supply = 'top', 1.0, 1.0, 0.0
    else:
        # the exit pressure on the supersonic inflow is t ~ 0.042 of the plenum's (the isentropic ratio at
        # |U|^2 = 3.6e5 and 300 K): the plenum at 1e5/0.042 leaves the fixture's 1e5 at the inlet
        patch, level, rho, supply = 'inlet', 100000 / 0.0416, None, 0.9 * rho_supersonic() * u * area
    density = level / (R_GAS * 300.0)
    # the value entry the patch starts from: the exit pressure, the fixture's 1e5 on the supersonic inlet (the
    # plenum's 2.4e6 there sent 417 kg/s through the inlet in the first step, local)
    value = 100000 if fluid == 'supersonic' else level
    e = ('type plenumPressure; gamma 1.4; R %r; supplyMassFlowRate %r; supplyTotalTemperature 300; plenumVolume %r; '
         'plenumDensity %r; plenumTemperature 300; %sinletAreaRatio 1; inletDischargeCoefficient 1; value uniform %r;'
         % (R_GAS, supply, volume, density, ('rho %r; ' % rho) if rho else '', value))
    return patch, e


def plenum_volume(fx):
    """a volume whose state moves by a few per cent over the run under the mismatch between supply and flow (local
    premises: simpleFoam's plenum at 1e3 went to a negative density within the 20 iterations, at 1e4 it lost a third;
    pimpleFoam's at 4 a fifth; interFoam's at 40 doubled)"""
    return {'incompressible': 1.0e5 if not fx['transient'] else 40.0, 'compressible': 200.0, 'twoPhase': 400.0,
            'supersonic': 1.0e-2}[fx['fluid']]


def b_plenum(fx, base):
    """the plenum on the inlet with pressureInletOutletVelocity (interFoam: the top, the air leaving into it;
    rhoCentralFoam: the supersonic inlet, U held). `rho` present where the flux is volumetric (simpleFoam, pimpleFoam,
    interFoam), absent where it is a mass flux (rhoSimpleFoam, rhoCentralFoam). Wrong: the plenum's volume 1e30, its
    state frozen at the start"""
    pf = rows.pressure(fx)
    patch, e = plenum_entry(fx, plenum_volume(fx))
    _, wrong = plenum_entry(fx, 1e30)
    edits = [(pf, patch, e)]
    if fx['fluid'] in ('incompressible', 'compressible'):
        edits.append(('U', patch, piov(fx)))
    return [rows.arm(pf + '_' + patch, pf, patch, edits, [(pf, patch, wrong)])]


# ---------------------------------------------------------------------------------------------------------------------
# syringePressure: (psI*VsI + ams/psi)/Vs(t), the syringe's volume a piecewise function of time and ams the mass that
# has crossed the patch, integrated at every new time index (syringePressureFvPatchScalarField.C:148-228); ams written and
# read back (:231-248)

def syringe_entry(fx):
    """(patch, the condition's entry, the pressure it starts at): the piston accelerating over the first quarter of
    the run, steady to three quarters, decelerating to the end, compressing the syringe by 10 % (an absolute pressure:
    0.1 % on rhoSimpleFoam, 2 % on rhoCentralFoam; 10 % put 1e4 Pa, 36 dynamic heads, on rhoSimpleFoam's inlet, local)"""
    fluid = fx['fluid']
    te = t_end(fx)
    if fluid == 'incompressible':
        patch, ps, psi, vs = 'inlet', 60.0, 1.0, 100.0 if not fx['transient'] else 1.0
    elif fluid == 'compressible':
        patch, ps, psi, vs = 'inlet', 100000 + 0.6 * 1.16 * 400, PSI_300, 20000.0
    elif fluid == 'twoPhase':
        patch, ps, psi, vs = 'top', 10.0, PSI_300, 1.0e-3
    else:
        patch, ps, psi, vs = 'inlet', 100000.0, PSI_300, 1.0
    # Vs(te) = VsI + 0.5*Ap*Sp*0.25*te + Ap*Sp*0.5*te + 0.5*Ap*Sp*0.25*te = VsI + 0.75*Ap*Sp*te
    squeeze = {'incompressible': 0.1, 'twoPhase': 0.1, 'compressible': 0.001, 'supersonic': 0.02}[fluid]
    sp = -squeeze * vs / (0.75 * te)
    e = ('type syringePressure; Ap 1; Sp %r; VsI %r; tas 0; tae %r; tds %r; tde %r; psI %r; psi %r; ams 0; '
         'value uniform %r;' % (sp, vs, 0.25 * te, 0.75 * te, te, ps, psi, ps))
    return patch, e, ps


def b_syringe(fx, base):
    """the syringe on the inlet with pressureInletOutletVelocity (interFoam: the top, the air leaving into it;
    rhoCentralFoam: the supersonic inlet, U held). Wrong: fixedValue at its starting pressure, the state frozen"""
    pf = rows.pressure(fx)
    patch, e, ps = syringe_entry(fx)
    edits = [(pf, patch, e)]
    if fx['fluid'] in ('incompressible', 'compressible'):
        edits.append(('U', patch, piov(fx)))
    return [rows.arm(pf + '_' + patch, pf, patch, edits, [(pf, patch, 'type fixedValue; value uniform %r;' % ps)])]


def b_syringe_skew(fx, base):
    """b_syringe's arm on the sheared channel (fixtures geometry 'skew'), whose internal faces are non-orthogonal. The
    momentum predictor's grad(p) reads the patch's stored value; the pressure fvMatrix's constructor then runs
    updateCoeffs (fvMatrix.C:396), which writes the syringe's new pressure over it (syringePressureFvPatchScalarField.C:
    223-225), before fvm::laplacian takes its corrected snGrad's explicit part from fvc::grad(p) (gaussLaplacianSchemes.C),
    so the first corrector's non-orthogonal correction reads the new pressure on the patch. Wrong: fixedValue at its
    starting pressure, the state frozen"""
    return b_syringe(fx, base), {'geometry': 'skew'}


# the sheared channel with a pressure-driven inlet amplifies where a linear solve stops: OpenFOAM against itself, the
# fixture's tolerances (p 1e-12, the rest 1e-13) against 1e-15 everywhere, differs by 2.692e-09 on the simpleFoam plenum
# at step 20 (1.006e-08 at step 15), by 2.120e-09 on a fixedValue p there at step 11 and by 4.710e-08 on pimpleFoam's
# kOmegaSST fixedValue p at step 20 (v2412 runs). 1e-15 is out of reach: OpenFOAM's solves stall at round-off, up to
# 3.2e-14 on p, and a quarter of them ran to maxIter; at 1e-13 none does. The _tight rows run both codes on the same
# case with every linear-solver tolerance at TIGHT (relTol 0 as staged); the bound is the suite's
TIGHT = '1e-13'


def tight(fx, arms):
    """the arms, their wrong forms too, with every linear-solver tolerance of the fixture's fvSolution at TIGHT"""
    s = fixtures.solution(fx, None)
    assert s.count('tolerance 1e-12;') == 1 and s.count('tolerance 1e-13;') == 1, 'the fixture\'s tolerances moved'
    s = s.replace('tolerance 1e-12;', 'tolerance %s;' % TIGHT).replace('tolerance 1e-13;', 'tolerance %s;' % TIGHT)
    out = []
    for a in arms:
        a = dict(a)
        a['system'] = dict(a.get('system') or {}, fvSolution=s)
        out.append(a)
    return out


def b_syringe_skew_tight(fx, base):
    """b_syringe_skew at TIGHT tolerances (above): the first corrector's non-orthogonal correction reads the syringe's
    new pressure (syringePressureFvPatchScalarField.C:223-225, written in the pressure fvMatrix's constructor,
    fvMatrix.C:396). Wrong: fixedValue at its starting pressure, the state frozen"""
    return tight(fx, b_syringe(fx, base)), {'geometry': 'skew'}


def b_plenum_skew_tight(fx, base):
    """b_plenum on the sheared channel at TIGHT tolerances (above): the plenum's updateCoeffs writes
    lerp(p_old, p_new, fraction) (plenumPressureFvPatchScalarField.C:300) in the pressure fvMatrix's constructor
    (fvMatrix.C:396), and the first corrector's non-orthogonal correction reads it. Wrong: the plenum's volume 1e30, its
    state frozen at the start"""
    return tight(fx, b_plenum(fx, base)), {'geometry': 'skew'}


TYPES = {
    'uniformDensityHydrostaticPressure': ('any', b_hydrostatic,
                                          'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'uniformDensityHydrostaticPressure_skew': ('any', b_hydrostatic_skew, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fixedFluxExtrapolatedPressure': ('any', b_ffep, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
    'totalPressure_rcf': ('any', b_total_rcf, 'rhoCentralFoam', False),
    'totalPressure_psi': ('any', b_total_psi, 'rhoSimpleFoam rhoCentralFoam', False),
    'uniformTotalPressure_forms': ('any', b_uniform_total_forms, 'rhoSimpleFoam interFoam rhoCentralFoam', True),
    'uniformTotalPressure_psi': ('any', b_uniform_total_psi, 'rhoSimpleFoam rhoCentralFoam', True),
    'rotatingTotalPressure': ('any', b_rotating_total, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                              True),
    'rotatingTotalPressure_psi': ('any', b_rotating_total_psi, 'rhoSimpleFoam rhoCentralFoam', True),
    'plenumPressure': ('any', b_plenum, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'syringePressure': ('any', b_syringe, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'syringePressure_skew': ('any', b_syringe_skew, 'simpleFoam', False),
    'syringePressure_skew_tight': ('any', b_syringe_skew_tight, 'simpleFoam pimpleFoam', False),
    'syringePressure_skew_tight_lam': ('lam', b_syringe_skew_tight, 'simpleFoam pimpleFoam', False),
    'plenumPressure_skew_tight': ('any', b_plenum_skew_tight, 'simpleFoam pimpleFoam', False),
    'plenumPressure_skew_tight_lam': ('lam', b_plenum_skew_tight, 'simpleFoam pimpleFoam', False),
}
