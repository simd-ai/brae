"""Variant rows of the VFUV unit (Phase 2, definition of done item (f)): freestream's `freestreamBC`, the free stream
given by a condition of its own rather than by `freestreamValue`; and flowRateInletVelocity's and flowRateOutletVelocity's
`rho <name>`, a density the solver does not register. rows.py reads TYPES here (unit_types).

freestreamFvPatchField.C:59-82: without freestreamValue, OpenFOAM builds the `freestreamBC` sub-dictionary's condition
on the patch (fvPatchField::New) and requires the patch's own `value`; at every updateCoeffs it evaluates the condition
and takes its values as the refValue (:178-182) before inletOutlet's switch (:184); it writes the condition back in a
freestreamBC block (:194-199). The arms put it on the channel's top, the flow entering there so that the refValue is the
patch's value: each wrong form is the same freestream with `freestreamValue` the patch's own `value`, the sub-condition
never evaluated (the misreading the factory's control BRAE_CONTROL_FREESTREAM_BC_OUTER_VALUE=1 makes).
"""
import fixtures
import rows
import rows_vin


def top_inflow(fx):
    """the free stream the top's own `value` holds: the fixture's speed along the channel, a tenth of it into the domain
    through the top"""
    u = rows.u_speed(fx)
    return (u, -0.1 * u, 0.0)


def vec(v):
    return '(%r %r %r)' % v


def top_edits(fx, base, u_entry):
    """the top made a free stream: u_entry on U, freestreamPressure on the pressure (as rows.b_freestream), every other
    field the plain patch's entry"""
    lv = rows.fs_level(fx)
    return rows.freestream_top(fx, base, u_entry, 'type freestreamPressure; freestreamValue uniform %s; value uniform %s;'
                               % (lv, lv))


def wrong_u(fx):
    v = vec(top_inflow(fx))
    return [('U', 'top', 'type freestream; freestreamValue uniform %s; value uniform %s;' % (v, v))]


def mapped_files(fx, table):
    """constant/boundaryData/top: ten points along the top's face centres (z = D/2, x = 0.1 + 0.2 j, so that no face
    centre, x = 0.025 + 0.05 i, is as near to two points), the free stream growing along x; with `table` a second time
    (100 iterations on a steady solver, 1 s on a transient one) where it is 1.2 times faster"""
    u = rows.u_speed(fx)
    xs = [0.1 + 0.2 * j for j in range(10)]
    pts = [(x, fixtures.H, 0.5 * fixtures.D) for x in xs]
    at = lambda s: [(s * u * (1 + 0.2 * x / fixtures.L), -0.1 * s * u * (1 + 0.5 * x / fixtures.L), 0.0) for x in xs]
    lst = lambda vs: '%d\n(\n%s\n)\n' % (len(vs), '\n'.join(vec(v) for v in vs))
    files = {'boundaryData/top/points': lst(pts), 'boundaryData/top/0/U': lst(at(1.0))}
    if table:
        t1 = 100 if not fx['transient'] else 1
        files['boundaryData/top/%d/U' % t1] = lst(at(1.2))
    return files


def b_freestream_bc(fx, base):
    """freestream with `freestreamBC` in place of freestreamValue (freestreamFvPatchField.C:59-82, 171-185), on U at the
    channel's top where the flow enters. Arm U_top_fixed: a fixedValue sub-condition, 1.1 times the top's `value` along
    the channel and 1.5 times into it. Arm U_top_mapped: the v2412 tutorial's form (verificationAndValidation/
    atmosphericModels/atmFlatTerrain/successor, 0.orig/U): a timeVaryingMappedFixedValue with offset 0, setAverage off,
    mapMethod nearest and `value $internalField`, from constant/boundaryData/top's one time. Arms k_top (simpleFoam,
    pimpleFoam) and T_top (rhoSimpleFoam): the scalar condition, a fixedValue sub-condition at twice the inlet's k or at
    320 K, under U's free stream through the top. Each wrong form: freestreamValue the top's `value`.
    MEASURED (local OpenFOAM v2412) premise, the worst field: simpleFoam U_top_fixed 7.943e-01, U_top_mapped 4.193e-01,
    k_top 5.518e-01; pimpleFoam 5.936e-01, 3.765e-01, k_top 4.732e-01; rhoSimpleFoam 5.720e-01, 5.215e-01, T_top
    3.879e-01; interFoam 2.219e-02, 6.323e-03 (U top); rhoCentralFoam 1.251e-01, 1.047e-01. OpenFOAM against itself with
    the sub-condition's value moved by 1e-12 (relative): U_top_fixed simpleFoam 3.0e-12, pimpleFoam 2.5e-12, rhoSimpleFoam
    2.6e-12, rhoCentralFoam 1.0e-12; with the first boundaryData value moved by 1e-12: simpleFoam U_top_mapped 5.5e-13,
    interFoam 1.4e-13. Nearby: the fixedValue's inflow -0.14 u in place of -0.15 u, from this arm simpleFoam 2.8e-01,
    pimpleFoam 1.7e-01, rhoSimpleFoam 2.1e-01, interFoam 2.3e-03, rhoCentralFoam 2.9e-02"""
    v = vec(top_inflow(fx))
    u = rows.u_speed(fx)
    vs = vec((1.1 * u, -0.15 * u, 0.0))
    fixed = 'type freestream; freestreamBC { type fixedValue; value uniform %s; } value uniform %s;' % (vs, v)
    arms = [rows.arm('U_top_fixed', 'U', 'top', top_edits(fx, base, fixed), wrong_u(fx), {'top': 'patch'}),
            rows.arm('U_top_mapped', 'U', 'top', top_edits(fx, base, mapped_entry(fx)), wrong_u(fx), {'top': 'patch'})]
    plain = 'type freestream; freestreamValue uniform %s; value uniform %s;' % (v, v)
    if 'k' in base and fx['app'] in ('simpleFoam', 'pimpleFoam'):
        k0, _, _ = fixtures.turbulence_inlet(fx['fluid'])
        e = top_edits(fx, base, plain)
        e = [x for x in e if x[0] != 'k'] + [('k', 'top', 'type freestream; freestreamBC { type fixedValue; value '
                                                         'uniform %r; } value uniform %r;' % (2 * k0, k0))]
        arms.append(rows.arm('k_top', 'k', 'top', e,
                             [('k', 'top', 'type freestream; freestreamValue uniform %r; value uniform %r;' % (k0, k0))],
                             {'top': 'patch'}))
    if fx['app'] == 'rhoSimpleFoam':
        e = top_edits(fx, base, plain)
        e = [x for x in e if x[0] != 'T'] + [('T', 'top', 'type freestream; freestreamBC { type fixedValue; value '
                                                         'uniform 320; } value uniform 300;')]
        arms.append(rows.arm('T_top', 'T', 'top', e,
                             [('T', 'top', 'type freestream; freestreamValue uniform 300; value uniform 300;')],
                             {'top': 'patch'}))
    return arms, {'constant': mapped_files(fx, False)}


def mapped_entry(fx):
    v = vec(top_inflow(fx))
    return ('type freestream; freestreamBC { type timeVaryingMappedFixedValue; offset (0 0 0); setAverage off; '
            'mapMethod nearest; value $internalField; } value uniform %s;' % v)


def b_freestream_bc_table(fx, base):
    """freestream-freestreamBC's U_top_mapped with a second boundaryData time, where the driver re-evaluates the
    sub-condition at every update of U (DeviceSimpleSolver): the free stream interpolated in the run's time
    (MappedFile.C:655-757), on a steady solver in iteration count. Wrong: freestreamValue the top's `value`. MEASURED
    (local OpenFOAM v2412) premise: simpleFoam 5.930e-01, pimpleFoam 4.060e-01, rhoSimpleFoam 5.427e-01; the table against
    the same table held at its first time (the interpolation in time alone): simpleFoam 4.691e-01 at iteration 20,
    pimpleFoam 4.962e-02 at t = 0.08 s"""
    return ([rows.arm('U_top_table', 'U', 'top', top_edits(fx, base, mapped_entry(fx)), wrong_u(fx), {'top': 'patch'})],
            {'constant': mapped_files(fx, True)})


def rho_constant(fx):
    """the constant density the arms give rhoInlet|rhoOutlet: 2 on the incompressible fixtures (as rows_vin's mass arms),
    1.3 on the gases (rho about 1.16 at the fixtures' 1e5 Pa and 300 K), 1.5 under interFoam's mixture (1000 water,
    1 air)"""
    return {'incompressible': 2.0, 'compressible': 1.3, 'supersonic': 1.3, 'twoPhase': 1.5}[fx['fluid']]


def registers_rho(fx):
    """the solvers whose registry holds `rho` at U's updates (rhoSimpleFoam, interFoam, rhoCentralFoam; MEASURED,
    registeredScalarFields in each driver)"""
    return fx['app'] in ('rhoSimpleFoam', 'interFoam', 'rhoCentralFoam')


def flow_rate_rho_arms(fx, outlet):
    """the arms of flowRateInletVelocity-rho (outlet False) or flowRateOutletVelocity-rho (outlet True): see
    b_flow_rate_inlet_rho"""
    q, m, _ = rows_vin.flow_rate_inlet_rates(fx)
    c = rho_constant(fx)
    v = 'value uniform (%r 0 0);' % rows.u_speed(fx)
    off = '' if registers_rho(fx) else 'rho none; '
    if not outlet:
        inlet = 'type flowRateInletVelocity; massFlowRate %r; %%s%%srhoInlet %r; %s' % (m, c, v)
        arms = [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', inlet % ('rho rhoInf; ', ''))],
                         [('U', 'inlet', inlet % (off, ''))]),
                rows.arm('U_inlet_extrapolated', 'U', 'inlet',
                         [('U', 'inlet', inlet % ('rho rhoInf; ', 'extrapolateProfile true; '))],
                         [('U', 'inlet', inlet % (off, 'extrapolateProfile true; '))])]
        if fx['app'] == 'rhoSimpleFoam':
            thermo = 'type flowRateInletVelocity; massFlowRate %r; %%s%%s%s' % (m, v)
            arms += [rows.arm('U_inlet_thermo_rho', 'U', 'inlet', [('U', 'inlet', thermo % ('rho thermo:rho; ', ''))],
                              [('U', 'inlet', thermo % ('', ''))]),
                     rows.arm('U_inlet_extrapolated_thermo_rho', 'U', 'inlet',
                              [('U', 'inlet', thermo % ('rho thermo:rho; ', 'extrapolateProfile true; '))],
                              [('U', 'inlet', thermo % ('', 'extrapolateProfile true; '))])]
            for a in arms[2:]:
                a['system'] = {'fvSolution': rho_relaxed_solution(fx)}
        return arms
    # the outlet's mass rate as rows_vin.b_flow_rate_outlet's mass arms take it
    mo = q if fx['fluid'] != 'supersonic' else 0.8 * 1.16 * rows.u_speed(fx) * fixtures.H * fixtures.D
    mo = 1.16 * rows_vin.outflow(fx) if fx['fluid'] == 'compressible' else mo
    # ...and on the supersonic fixture a constant putting the rate by the base row's volumetric 18 (17.4): at 1.3 (10.7)
    # OpenFOAM against itself with rhoOutlet moved by 1e-12 was 3.2e-08 at t = 0.002 (exact at 0.001), and the volumetric
    # update at the rate F/c, the same sums but for rounding, 6.2e-08 from it, a fixture too ill-conditioned for 1e-8
    co = 0.8 if fx['fluid'] == 'supersonic' else c
    out = 'type flowRateOutletVelocity; massFlowRate %r; %%srhoOutlet %r; %s' % (mo, co, v)
    arms = [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', out % 'rho rhoInf; ')], [('U', 'outlet', out % off)])]
    if fx['app'] == 'rhoSimpleFoam':
        thermo = 'type flowRateOutletVelocity; massFlowRate %r; %%s%s' % (mo, v)
        arms.append(rows.arm('U_outlet_thermo_rho', 'U', 'outlet', [('U', 'outlet', thermo % 'rho thermo:rho; ')],
                             [('U', 'outlet', thermo % '')]))
        arms[-1]['system'] = {'fvSolution': rho_relaxed_solution(fx)}
    return arms


def rho_relaxed_solution(fx):
    """the fixture's fvSolution with rho relaxed 0.1 (fields { rho 0.1; }, rho.relax() at pEqn.H:107-110): the registered
    rho then lags the thermo's thermo:rho at every update of U's patches, not at the pressure corrector's alone"""
    text = fixtures.solution(fx, None)
    assert text.count('rho 1;') == 1
    return text.replace('rho 1;', 'rho 0.1;')


def b_flow_rate_inlet_rho(fx, base):
    """flowRateInletVelocity's `rho <name>` under a mass rate, a name the solver does not register: OpenFOAM's constant
    density rhoInlet (flowRateInletVelocityFvPatchVectorField.C:213-233) in place of the registered rho's patch values.
    Arms U_inlet and U_inlet_extrapolated (extrapolateProfile true, .C:162-191), each `rho rhoInf` with the constant
    rho_constant. Wrong: the default `rho rho` where the solver registers rho; on simpleFoam and pimpleFoam, which register
    no rho (so the default takes the same constant, .C:223-233), `rho none`, the volumetric branch (.C:208), since there
    the variant cannot differ from its default. MEASURED (local OpenFOAM v2412) premise, U_inlet / U_inlet_extrapolated:
    simpleFoam 1.752 / 1.764, pimpleFoam 1.597 / 1.593 (against rho none); rhoSimpleFoam 1.435e-01 / 1.458e-01, interFoam
    8.239e-01 / 6.021e-01, rhoCentralFoam 1.323e-01 / 1.327e-01 (against rho rho). OpenFOAM against itself with rhoInlet
    moved by 1e-12 (relative), U_inlet: simpleFoam 1.4e-12, pimpleFoam 1.2e-12, rhoSimpleFoam 1.2e-12, interFoam 1.3e-12,
    rhoCentralFoam 1.0e-12; nearby, rhoInlet 1 % higher, from this arm: simpleFoam 1.3e-02, pimpleFoam 1.3e-02,
    rhoSimpleFoam (1.31) 9.0e-03, interFoam 1.3e-02, rhoCentralFoam 8.0e-03.
    On rhoSimpleFoam arms U_inlet_thermo_rho and U_inlet_extrapolated_thermo_rho: `rho thermo:rho`, the heRhoThermo's
    registered density (.C:215-221), with rho relaxed 0.1 (rho_relaxed_solution) so that it is not the registered rho at
    the momentum assembly; wrong, the default `rho rho`. MEASURED premise 4.108e-03 / 4.108e-03 (at rho relaxation 1 the
    inlet's was 5.9e-04 and the outlet's 1.5e-05); with the mass rate moved by 1e-12 (relative) 1.2e-12; nearby, the
    rate 0.7 for 0.696: 6.6e-03 from this arm"""
    return flow_rate_rho_arms(fx, False), {}


def b_flow_rate_outlet_rho(fx, base):
    """flowRateOutletVelocity's `rho <name>`, as b_flow_rate_inlet_rho: the constant rhoOutlet
    (flowRateOutletVelocityFvPatchVectorField.C:197-217). Arm U_outlet; wrong as there. On rhoSimpleFoam arm
    U_outlet_thermo_rho, `rho thermo:rho` (.C:199-205), as the inlet's. MEASURED (local OpenFOAM v2412) premise:
    simpleFoam 1.528, pimpleFoam 1.553, rhoSimpleFoam 1.243e-01, interFoam 4.495e-01, rhoCentralFoam 6.492e-01 (rhoOutlet
    0.8); U_outlet_thermo_rho 8.551e-04. OpenFOAM against itself with rhoOutlet moved by 1e-12 (relative): simpleFoam
    1.5e-12, pimpleFoam 1.5e-12, rhoSimpleFoam 1.5e-12, interFoam 1.2e-12, rhoCentralFoam 1.2e-12; nearby, rhoOutlet 1 %
    higher, from this arm: simpleFoam 1.5e-02, pimpleFoam 1.5e-02, rhoSimpleFoam 1.4e-02, interFoam 4.7e-03,
    rhoCentralFoam (0.81) 1.5e-02"""
    return flow_rate_rho_arms(fx, True), {}


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

# The base rows freestream, freestreamVelocity and freestreamPressure (rows.py, b_freestream*) run no restart; these rows
# are the same arms with one, for the valueFraction a restart starts from: OpenFOAM's dictionary constructors set 1 on
# freestreamVelocity (freestreamVelocityFvPatchVectorField.C:55), 0 on freestreamPressure (freestreamPressureFvPatchScalar
# Field.C:61) and 0 on freestream (inletOutletFvPatchField.C:45, its base's), and the next updateCoeffs replaces it, so
# whatever reads it first after a restart reads the constructor's, not the last update's. Fail-proof
# BRAE_CONTROL_FREESTREAM_SEED_HALF=1 (fv_patch_field.cuh, freestreamSeedHalf): brae's former 0.5 on the first two.
# MEASURED (local OpenFOAM v2412, each row's arm restarted from its own write against its straight run, at the end): what
# OpenFOAM keeps off disk across the restart, freestream / freestreamVelocity / freestreamPressure: simpleFoam 1.8e-01 /
# 8.3e-02 / -, pimpleFoam 1.2e-02 / - / -, rhoSimpleFoam 9.2e-14 / 3.0e-04 / 3.0e-04, interFoam 5.4e-11 / 1.6e-10 /
# 1.6e-10, rhoCentralFoam 2.9e-04 / 3.0e-05 / 3.0e-05. Who reads the seed (SEED_HALF red, Arrhenius 6843176): simpleFoam
# (SIMPLEC's snGrad(p), and U's in validate()'s grad(U)), rhoSimpleFoam (U's, validate()), rhoCentralFoam; on interFoam
# and pimpleFoam the first read comes after an update, and the control leaves these rows green

TYPES = {
    # restart: the writer must write the freestreamBC block back, its sub-condition's entries with it (:194-199)
    'freestream-freestreamBC': ('any', b_freestream_bc, ALL, True),
    # a boundaryData table only where the driver re-evaluates the sub-condition (freestreamBCTableFields); interFoam and
    # rhoCentralFoam refuse it by name
    'freestream-freestreamBCtable': ('any', b_freestream_bc_table, 'simpleFoam pimpleFoam rhoSimpleFoam', True),
    # restart: the write must carry `rho <name>` and the constant back, or the restart takes the registered rho
    'flowRateInletVelocity-rho': ('any', b_flow_rate_inlet_rho, ALL, True),
    'flowRateOutletVelocity-rho': ('any', b_flow_rate_outlet_rho, ALL, True),
    # the base rows' solvers (rows.py:801-803), each with a restart
    'freestream-restart': ('any', rows.b_freestream, ALL, True),
    'freestreamVelocity-restart': ('any', rows.b_freestream_velocity, 'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                   True),
    'freestreamPressure-restart': ('any', rows.b_freestream_pressure, 'rhoSimpleFoam interFoam rhoCentralFoam', True),
}
