"""Switches read in Switch's other words, beyond the solution and model dictionaries (unit SWITCHWORD). OpenFOAM reads a
bool or a Switch through Switch (bool.C:53-57, Switch.C:87-140, :223-241, :357-370): true, yes, on, any, y, t and a label
not 0 are on; false, no, off, none, n, f and 0 are off; any other word stops it, "Expected true/false, on/off... found
<word>". brae compared these entries against a few of the words by hand, so the others read as the default, or as the
opposite, or were refused, or ran where OpenFOAM stops.

  controlDict-enabledSwitch  a function object's enabled (functionObjectList.C:1047): two scalarTransport objects on one
                            field s, the second `enabled none` or `enabled 0`, which OpenFOAM does not construct. Wrong:
                            the second enabled, both transporting s. `enabled maybe` stops OpenFOAM and must stop brae.
                            pimpleFoam only: simpleFoam's steady s reaches the inlet's 1 either way (1.6e-7 apart)
  U-useImplicitSwitch       U's inlet `useImplicit any` (fvPatchFieldBase.C:109), which stops OpenFOAM at U's first solve
                            ("Implicit option is not allowed for type: vector", fvMatrixSolve.C:116-120), and `useImplicit
                            maybe`, which stops it at the read
  SpalartAllmarasDDES-usefP2Switch  ZDES2020's usefP2 written `t` (SpalartAllmarasDDES.C:267-274). Wrong: false. `usefP2
                            maybe` under the standard shielding stops OpenFOAM, which reads usefP2 in every DDES
  SpalartAllmarasDDES-shieldingBare  shielding ZDES2020 and usefP2 written in LES{} with no SpalartAllmarasDDESCoeffs:
                            OpenFOAM reads them from coeffDict_ (LESModel.C:72), brae read the sub-dictionary alone and
                            ran the standard shielding. Wrong: the standard shielding
  SpalartAllmarasIDDES-shieldingUnread  shielding, Cd1, Cd2, usefP2 written for SpalartAllmarasIDDES, in LES{} and in its
                            Coeffs, a word not a shielding among them: only SpalartAllmarasDDES reads them
                            (SpalartAllmarasDDES.C:206-275), and OpenFOAM runs the IDDES. Wrong: SpalartAllmarasDDES
                            with the ZDES2020 shielding
  SpalartAllmarasDDES-shieldingLiteral  shielding found literally (Enum.C:179-219): under a pattern keyword OpenFOAM runs
                            the standard shielding (wrong: ZDES2020); `shielding bogus` stops it, and brae must stop with
                            its message; SpalartAllmarasDES reads none of them (wrong: SpalartAllmarasDDES)
  waveMaker-secondOrderSwitch  the piston's secondOrder written `t` (waveMakerPointPatchVectorField.C:187). Wrong: the
                            first-order stroke
  solidBodyMotionDisplacement-omegaEntry  oscillatingRotatingMotion's omega, a scalar readEntry
                            (oscillatingRotatingMotion.C:96), written `constant <value>`: OpenFOAM stops on the word
  cyclicAMI-switchWords     requireMatch and restartUncoveredSourceFace written `any` (AMIInterpolation.C:562,
                            faceAreaWeightAMI.C:599), gated against OpenFOAM (wrong: AMIMethod nearestFaceAMI, rows_ami's
                            control); interFoam's own check refuses restartUncoveredSourceFace `n` as it refuses false, and
                            takes requireMatch `any` on its cyclicAMI pair (wrong: the pair cut, as rows_coupled's)
  mappedField-setAverageSwitch, mappedFixedPushedInternalValue-setAverageSwitch  setAverage written `y`
                            (mappedPatchFieldBase.C:357-358), which the writers left out, so a restart from brae's own write
                            ran unscaled. Wrong: setAverage off
  epsilonWallFunction-lowReCorrectionSwitch  interFoam's walls with lowReCorrection `any`, which its writer left out
                            (epsilonWallFunctionFvPatchScalarField.C:338). Wrong: the walls without it
  waveVelocity-activeAbsorptionSwitch  the paddle's activeAbsorption written `none` and `any` (waveGenerationModel.C:94),
                            which brae stopped on. Wrong: the opposite
  exprFixedValue-evalOnConstructSwitch  evalOnConstruct written `n` (patchExprFieldBase.C:133), which brae refused as true.
                            Wrong: rows_coded2's
  GAMG-scaleCorrectionSwitch  interFoam's p_rgh on GAMG with scaleCorrection `any` (GAMGSolver.C:378), which brae stopped
                            on (wrong: p_rgh at a loose tolerance, the switch at its default changing nothing), and `maybe`,
                            which stops OpenFOAM at p_rgh's first solve
  controlDict-writeCompressionWord  writeCompression written `1`, which OpenFOAM reads as a word (TimeIO.C:392-398)
                            and stops on; brae ran. Not interFoam: there OpenFOAM's setFields stops on it first

The control: BRAE_CONTROL_SWITCH_WORDS_HAND=1 compares these switches against the few words by hand again,
BRAE_CONTROL_MOTION_OMEGA_SCALAR=1 reads omega as the last token of its value again, and
BRAE_CONTROL_DDES_COEFFS_SUBDICT_ONLY=1 reads the DDES shielding from the sub-dictionary alone again: the rows go red.
BRAE_CONTROL_SA_SHIELDING_ANY_MODEL=1 reads the shielding under every model of the family, through patterns, again.
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_ami
import rows_coded2
import rows_coupled
import rows_map
import rows_norm
import rows_point
import rows_waves
import rows_wfvar

SWITCH_STOP = r'Expected true/false, on/off\.\.\. found %s'


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_switchword: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def stop(a, word, what):
    a['stop'] = (SWITCH_STOP % word, what)
    return a


TRACERS = """
functions
{
    s2 { type scalarTransport; libs (solverFunctionObjects); writeControl writeTime; field s; D 1e-3; }
    s1 { type scalarTransport; libs (solverFunctionObjects); writeControl writeTime; field s; D 1e-1; enabled %s; }
}
"""


def b_enabled(fx, base):
    """two scalarTransport objects on s, inlet 1 into 0; the second's enabled `none`, `0` and `maybe`"""
    steps = 20
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    v = rows_norm.add_entries(fixtures.solution(fx, None),
                              [('s', 'solver smoothSolver; smoother symGaussSeidel; nSweeps 1; ' + fixtures.TIGHT)])
    c = fixtures.control_dict(fx, steps, [steps], dt)
    arms = []
    for name, word in (('enabled_none', 'none'), ('enabled_0', '0')):
        a = rows.arm(name, 's', None, [], [])
        a['system'] = {'controlDict': c + TRACERS % word, 'fvSolution': v}
        a['wrong_system'] = {'controlDict': c + TRACERS % 'true'}
        arms.append(a)
    a = rows.arm('enabled_maybe', 's', None, [], [])
    a['system'] = {'controlDict': c + TRACERS % 'maybe', 'fvSolution': v}
    arms.append(stop(a, 'maybe', 'a word Switch cannot read stops OpenFOAM (Switch.C:357-370)'))
    s = rows_norm.scalar_field(1.0, 'type zeroGradient;', 0.0)
    s['dims'] = '[0 0 0 0 0 0 0]'
    return arms, {'fields': {'s': s}, 'system': {'fvSchemes': rows_norm.with_divs(fx, ['div(phi,s) Gauss upwind'])},
                  'compare': sorted(list(base.keys()) + ['s'])}


def b_use_implicit(fx, base):
    """U's inlet with useImplicit `any` and `maybe`: OpenFOAM stops on each"""
    inlet = base['U']['patches']['inlet']
    a = rows.arm('useImplicit_any', 'U', 'inlet', [('U', 'inlet', inlet + ' useImplicit any;')], [])
    a['stop'] = (r'Implicit option is not allowed for type: vector', 'U solved with an implicit patch stops OpenFOAM '
                 '(fvMatrixSolve.C:116-120)')
    b = rows.arm('useImplicit_maybe', 'U', 'inlet', [('U', 'inlet', inlet + ' useImplicit maybe;')], [])
    return [a, stop(b, 'maybe', 'a word Switch cannot read stops OpenFOAM (Switch.C:357-370)')]


def ddes(coeffs, bare=False):
    """SpalartAllmarasDDES on cubeRootVol, its coefficients in SpalartAllmarasDDESCoeffs or (bare) in LES{} itself"""
    where = '    %s\n' % coeffs if bare else '    SpalartAllmarasDDESCoeffs { %s }\n' % coeffs
    return fixtures.header('dictionary', 'turbulenceProperties') + (
        'simulationType LES;\nLES { LESModel SpalartAllmarasDDES; turbulence on; printCoeffs off; delta cubeRootVol;\n'
        '    cubeRootVolCoeffs { deltaCoeff 1; }\n%s}\n' % where)


# nuTilda 1e-4 at the inlet and in the cells: at 1e-2 (rows_norm's) and 1e-3 OpenFOAM's fields with usefP2 true and
# false were identical at step 20
DDES_NU_TILDA = 1e-4


def ddes_arm(name, fx, turbulence, wrong_turbulence):
    v = rows_norm.add_entries(fixtures.solution(fx, None), [
        ('"nuTilda(|Final)"', 'solver smoothSolver; smoother symGaussSeidel; nSweeps 1; ' + fixtures.TIGHT)])
    a = rows.arm(name, 'nuTilda', None, list(rows_norm.SA_WALLS) + [
        ('nuTilda', 'inlet', 'type fixedValue; value uniform %r;' % DDES_NU_TILDA)], [])
    a['internal'] = {'nuTilda': 'uniform %r' % DDES_NU_TILDA}
    a['constant'] = {'turbulenceProperties': turbulence}
    if wrong_turbulence:
        a['wrong_constant'] = {'turbulenceProperties': wrong_turbulence}
    a['system'] = {'fvSolution': v}
    return a


def b_usefp2(fx, base):
    """SpalartAllmarasDDES with ZDES2020's usefP2 `t` (wrong: false), and usefP2 `maybe` under the standard shielding"""
    a = ddes_arm('usefP2_t', fx, ddes('shielding ZDES2020; usefP2 t;'), ddes('shielding ZDES2020; usefP2 false;'))
    b = ddes_arm('usefP2_maybe', fx, ddes('usefP2 maybe;'), None)
    return [a, stop(b, 'maybe', 'a word Switch cannot read stops OpenFOAM (Switch.C:357-370)')], rows_norm.sa_extra(fx)


def b_shielding_bare(fx, base):
    """SpalartAllmarasDDES with `shielding ZDES2020; usefP2 true;` in LES{} and no SpalartAllmarasDDESCoeffs, read from
    coeffDict_, LESDict_.optionalSubDict(type + "Coeffs") (LESModel.C:72, SpalartAllmarasDDES.C:207-274). Wrong: the
    standard shielding"""
    return [ddes_arm('shielding_bare', fx, ddes('shielding ZDES2020; usefP2 true;', bare=True), ddes('', bare=True))], \
        rows_norm.sa_extra(fx)


def sa_les(model, delta, coeffs, bare=False):
    """a SpalartAllmaras LES model on `delta`, its coefficients in <model>Coeffs or (bare) in LES{} itself"""
    where = '    %s\n' % coeffs if bare else '    %sCoeffs { %s }\n' % (model, coeffs)
    return fixtures.header('dictionary', 'turbulenceProperties') + (
        'simulationType LES;\nLES { LESModel %s; turbulence on; printCoeffs off; %s\n%s}\n' % (model, delta, where))


IDDES_DELTA = 'delta IDDESDelta; IDDESDeltaCoeffs { hmax maxDeltaxyz; maxDeltaxyzCoeffs {} }'
CRV_DELTA = 'delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 1; }'


def b_iddes_shielding(fx, base):
    """SpalartAllmarasIDDES, which derives from SpalartAllmarasDES and reads none of shielding, Cd1-Cd4, betaZDES and
    usefP2 (SpalartAllmarasIDDES.C:165-209; SpalartAllmarasDDES.C:206-275 alone does): `shielding ZDES2020; usefP2
    true;` in LES{}, `shielding ZDES2020; Cd1 20; Cd2 5;` and `shielding bogus; usefP2 maybe;` in its Coeffs. Wrong:
    SpalartAllmarasDDES with the ZDES2020 shielding"""
    wrong = ddes('shielding ZDES2020; usefP2 true;', bare=True)
    iddes = lambda c, bare=False: sa_les('SpalartAllmarasIDDES', IDDES_DELTA, c, bare)
    return [ddes_arm('flat', fx, iddes('shielding ZDES2020; usefP2 true;', True), wrong),
            ddes_arm('coeffs', fx, iddes('shielding ZDES2020; Cd1 20; Cd2 5;'), wrong),
            ddes_arm('bogus', fx, iddes('shielding bogus; usefP2 maybe;'), wrong)], rows_norm.sa_extra(fx)


def b_ddes_shielding_literal(fx, base):
    """SpalartAllmarasDDES's shielding, an Enum found literally (Enum.C:179-219): `"shield.*" ZDES2020;` runs the standard
    shielding (wrong: ZDES2020), `shielding bogus` stops OpenFOAM. SpalartAllmarasDES reads none of these: `shielding
    bogus; usefP2 maybe;` in its Coeffs runs (wrong: SpalartAllmarasDDES)"""
    b = ddes_arm('bogus', fx, ddes('shielding bogus;'), None)
    b['stop'] = (r'Lookup:shielding enumeration bogus is not in enumeration',
                 'shielding is standard or ZDES2020 (SpalartAllmarasDDES.C:206-214, Enum.C:209-215)')
    return [ddes_arm('pattern', fx, ddes('"shield.*" ZDES2020;'), ddes('shielding ZDES2020;')), b,
            ddes_arm('desBogus', fx, sa_les('SpalartAllmarasDES', CRV_DELTA, 'shielding bogus; usefP2 maybe;'), ddes(''))], \
        rows_norm.sa_extra(fx)


def b_wave_maker_switch(fx, base):
    """the piston's secondOrder `t`. Wrong: the first-order stroke"""
    return [rows_point.paddle_arm('secondOrder_t', rows_point.wave_maker('piston', 'secondOrder t; '),
                                  rows_point.wave_maker('piston'))], rows_point.tank()


def b_omega_entry(fx, base):
    """oscillatingRotatingMotion's omega written `constant <value>`: OpenFOAM stops on the word"""
    paddle = ('type solidBodyMotionDisplacement; solidBodyMotionFunction oscillatingRotatingMotion; '
              'oscillatingRotatingMotionCoeffs { origin (0 0 0); amplitude (0 0 2); omega constant %r; } '
              'value uniform (0 0 0);' % rows_point.OMEGA)
    a = rows_point.paddle_arm('omega_constant', paddle, paddle)
    a['stop'] = (r'Wrong token type - expected scalar value, found', 'a scalar readEntry stops on the word `constant` '
                 '(Scalar.C:145-175)')
    return [a], rows_point.tank()


def b_ami_switch(fx, base):
    """requireMatch and restartUncoveredSourceFace written `any`; interFoam: restartUncoveredSourceFace `n` refused, and
    requireMatch `any` on its pair"""
    if fx['fluid'] == 'twoPhase':
        arms, extra = rows_coupled.b_cyclic_ami(fx, base)
        pair = dict(arms[0], name='requireMatch_any')
        pair['boundary_edit'] = rows_ami.set_keys(('ami_a', 'ami_b'), (('requireMatch', 'any'),))
        n = rows_ami.refusal(base, 'restartUncoveredSourceFace_n', (('restartUncoveredSourceFace', 'n'),))
        n['refused'] = r"brae cyclicAMI: patch `ami_a` sets `restartUncoveredSourceFace n`"
        n['internal'] = {'U': 'uniform (0 0 0)'}
        n['system'] = {'blockMeshDict': rows_ami.cut_mesh('')}
        return [pair, n], extra
    return [rows_ami.carried(base, 'requireMatch_any', (('requireMatch', 'any'),), None),
            rows_ami.carried(base, 'restartUncoveredSourceFace_any', (('restartUncoveredSourceFace', 'any'),), None)]


def set_average_y(fx, head, patch_type):
    a = rows_map.set_average_arms(fx, head, patch_type)[0]
    a['name'] = 'U_inlet_setAverage_y'
    a['edits'] = [(f, p, one(e, 'setAverage true;', 'setAverage y;')) for f, p, e in a['edits']]
    return a


def b_mapped_field_sa(fx, base):
    """mappedField with setAverage `y`, restarted from each code's own write. Wrong: setAverage off"""
    head = ('type mappedField; sampleMode nearestCell; offset (%r 0 0); field U; interpolationScheme cell; '
            % rows_map.OFFSET_CELL)
    return [set_average_y(fx, head, None)]


def b_mapped_pushed_sa(fx, base):
    """mappedFixedPushedInternalValue with setAverage `y`, restarted from each code's own write. Wrong: setAverage off"""
    return [set_average_y(fx, 'type mappedFixedPushedInternalValue; interpolationScheme cell; ', rows_map.cell_patch())]


def b_epsilon_low_re_any(fx, base):
    """interFoam's walls with lowReCorrection `any`, restarted from each code's own write. Wrong: the walls without it"""
    arms, extra = rows_wfvar.b_epsilon_low_re(fx, base)
    a = arms[0]
    a['name'] = 'epsilon_walls_lowRe_any'
    a['edits'] = [(f, p, one(e, 'lowReCorrection true;', 'lowReCorrection any;')) for f, p, e in a['edits']]
    return [a], extra


def b_active_absorption(fx, base):
    """the paddle's activeAbsorption `none` and `any`. Wrong: the opposite"""
    arms = []
    for word, wrong in (('none', 'yes'), ('any', 'no')):
        a = rows_waves.wave_arm('U_inlet_activeAbsorption_' + word, 'U', [])
        a['constant'] = {'waveProperties': one(rows_waves.WAVE_PROPERTIES, 'activeAbsorption yes;',
                                               'activeAbsorption %s;' % word)}
        a['wrong_constant'] = {'waveProperties': one(rows_waves.WAVE_PROPERTIES, 'activeAbsorption yes;',
                                                     'activeAbsorption %s;' % wrong)}
        arms.append(a)
    return arms, rows_waves.extra()


def b_eval_on_construct(fx, base):
    """exprFixedValue's k at the inlet with evalOnConstruct `n`. Wrong: rows_coded2's"""
    a = rows_coded2.b_expr_fixed_value(fx, base)[0]
    a['name'] = 'k_inlet_evalOnConstruct_n'
    tag = 'type exprFixedValue;'
    a['edits'] = [(f, p, one(e, tag, tag + ' evalOnConstruct n;')) for f, p, e in a['edits']]
    a['wrong'] = [(f, p, one(e, tag, tag + ' evalOnConstruct n;')) for f, p, e in a['wrong']]
    return [a]


def b_write_compression(fx, base):
    """the controlDict with `writeCompression 1`: OpenFOAM stops on it"""
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    c = one(fixtures.control_dict(fx, 20, [20], dt), 'writeCompression off;', 'writeCompression 1;')
    a = rows.arm('writeCompression_1', 'U', None, [], [])
    # after meshing: blockMesh reads the controlDict too, and stops on it
    a['system_late'] = {'controlDict': c}
    a['stop'] = (r'Wrong token type - expected word, found', 'get<word> stops on a label (TimeIO.C:395-396, wordIO.C:66-80)')
    return [a]


PCG = 'p_rgh { solver PCG; preconditioner DIC; '


def gamg(fx, switch, tol=None):
    v = one(fixtures.solution(fx, None), PCG, 'p_rgh { solver GAMG; smoother GaussSeidel; scaleCorrection %s; ' % switch)
    if tol:
        v = one(v, 'scaleCorrection %s; %s' % (switch, fixtures.PTIGHT), 'scaleCorrection %s; %s' % (switch, tol))
    return v


def b_gamg_scale(fx, base):
    """p_rgh on GAMG with scaleCorrection `any` (wrong: p_rgh at a loose tolerance) and `maybe`"""
    a = rows.arm('scaleCorrection_any', 'p_rgh', None, [], [])
    a['system'] = {'fvSolution': gamg(fx, 'any')}
    a['wrong_system'] = {'fvSolution': gamg(fx, 'any', 'tolerance 1e-3; relTol 0.5; maxIter 5000;')}
    b = rows.arm('scaleCorrection_maybe', 'p_rgh', None, [], [])
    b['system'] = {'fvSolution': gamg(fx, 'maybe')}
    return [a, stop(b, 'maybe', 'a word Switch cannot read stops OpenFOAM at the first p_rgh solve (Switch.C:357-370)')]


ALL5 = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
TYPES = {
    'controlDict-enabledSwitch': ('any', b_enabled, 'pimpleFoam', False),
    'U-useImplicitSwitch': ('any', b_use_implicit, 'pimpleFoam', False),
    'SpalartAllmarasDDES-usefP2Switch': ('ras', b_usefp2, 'pimpleFoam', False),
    'SpalartAllmarasDDES-shieldingBare': ('ras', b_shielding_bare, 'pimpleFoam', False),
    'SpalartAllmarasIDDES-shieldingUnread': ('ras', b_iddes_shielding, 'pimpleFoam', False),
    'SpalartAllmarasDDES-shieldingLiteral': ('ras', b_ddes_shielding_literal, 'pimpleFoam', False),
    'waveMaker-secondOrderSwitch': ('lam', b_wave_maker_switch, 'interFoam', False),
    'solidBodyMotionDisplacement-omegaEntry': ('lam', b_omega_entry, 'interFoam', False),
    'cyclicAMI-switchWords': ('lam', b_ami_switch, ALL5, False),
    'mappedField-setAverageSwitch': ('any', b_mapped_field_sa, ALL5, True),
    'mappedFixedPushedInternalValue-setAverageSwitch': ('any', b_mapped_pushed_sa, ALL5, True),
    'epsilonWallFunction-lowReCorrectionSwitch': ('ke', b_epsilon_low_re_any, 'interFoam', True),
    'waveVelocity-activeAbsorptionSwitch': ('any', b_active_absorption, 'interFoam', False),
    'exprFixedValue-evalOnConstructSwitch': ('any', b_eval_on_construct, 'simpleFoam pimpleFoam', False),
    'GAMG-scaleCorrectionSwitch': ('lam', b_gamg_scale, 'interFoam', False),
    'controlDict-writeCompressionWord': ('any', b_write_compression, 'simpleFoam pimpleFoam rhoSimpleFoam rhoCentralFoam',
                                         False),
}

# the paddles' rows as rows_waves and rows_point run them
CASE_SOLVER = {'interFoam/waveVelocity-activeAbsorptionSwitch': ('BRAE_PRESSURE_CASE_SOLVER', rows_waves.WHY),
               'interFoam/waveMaker-secondOrderSwitch': rows_point.CASE_SOLVER['interFoam/waveMaker']}
