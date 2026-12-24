"""kOmegaSSTLM's fixture and rows (unit LM). The kOmegaSST channel made kOmegaSSTLM: ReThetat and gammaInt fixed at the
inlet, zeroGradient on the walls and the outlet; div(phi,ReThetat) and div(phi,gammaInt) upwind, `bounded` as div(phi,U)
is (pimpleFoam's driver takes no other); their solves the other fields' tight ones.

kOmegaSSTLM::correct() runs kOmegaSST's correct() first, then the transition equations (kOmegaSSTLM.C:608-611).

  kOmegaSSTLM-inlet   the two transition scalars fixed at the inlet. Their laplacians take DReThetatEff's and
                      DgammaIntEff's patch values there, sigmaThetat (nut + nu) and nut + nu from nut's patch value
                      (kOmegaSSTLM.C:538, :574; kOmegaSSTLM.H:266-289). Wrong: both zeroGradient at the inlet
  outletInlet-kStartLM  k's and omega's outlet outletInlet at twice their inlet values, no `value` (the cells'). F1 is
                      evaluated on the patch as max(F1, F3) (kOmegaSSTLM.C:42-52). Wrong: k zeroGradient at the outlet. F1's
                      patch half reads k's refValue there (mixedFvPatchField.C:255-262), so it also sees whether k switched
                      before F1 or at kEqn
  turbulentIntensityKineticEnergyInlet-LM  k's inlet the kOmegaSST row's turbulentIntensityKineticEnergyInlet, omega's
                      inlet fixed at twice the cells', so that F1 reads k's snGrad there. F1's patch half takes it under the
                      coefficients k's last updateCoeffs left, which runs at kEqn after omega's solve (kOmegaSSTBase.C:557-562,
                      :600): at the first iteration the constructor's valueFraction 0, so 0
                      (turbulentIntensityKineticEnergyInletFvPatchScalarField.C:96-98). CDkOmega is that times omega's
                      snGrad, 0 from the uniform start unless omega's face is off the cells' value. Wrong: k fixed at the
                      fixture's inlet k
  outletInlet-omegaSnGradLM  k fixed at the outlet at twice its inlet value, omega's outlet outletInlet at twice its inlet
                      value with no `value`: at the first iteration omega's snGrad in F1's CDkOmega is (outletValue -
                      omega_c) deltaCoeffs, its coefficients updated at the top of correct() (kOmegaSSTBase.C:541), while
                      its stored value is still the cells'. Wrong: omega zeroGradient at the outlet
  zeroGradient-inflowLM  (pimpleFoam) ReThetat, then gammaInt, zeroGradient at the inlet, every face inflow, in a case
                      that names no relaxation factor. fvMatrix::relax() then leaves each transition equation as assembled
                      (fvMatrix.C:1250-1263); relax(1) would not, the inflow face's convective coefficient being negative
                      (fvMatrix.C:1150, :1238, :1245). gammaInt's cells start at half its inlet value: from that value
                      the fixture cannot tell its two forms apart. Wrong: fixed at the inlet value
  kOmegaSSTLM-solverEntries  ReThetat and gammaInt on entries of their own, looser than k's and omega's: each solves on
                      the entry fvMatrix::solve() looks up, the Final one in PIMPLE's final iteration (kOmegaSSTLM.C:546,
                      :583; fvMatrix.C:1536-1541). Arms: T3A's 1e-8, relTol 0.1, maxIter 10 on both; on each alone;
                      GaussSeidel with nSweeps 2; PBiCGStab with the diagonal k and omega's solves take; and (pimpleFoam)
                      the Final entry loose, the base one tight. Wrong: both on the fixture's tight entry. gammaInt starts
                      at 0.5 (at 1 its solve has nothing to do) and the row runs 3 steps (by 20 the steady solution has
                      washed the solves' differences out to 3e-07). The pimpleFoam arm `outer` runs two outer correctors
                      with turbOnFinalIterOnly false, the base entry loose and the Final one tight, so the first corrector
                      solves on the base entry
  kOmegaSSTLM-solverEntryMissing  no entry for ReThetat (simpleFoam) or ReThetatFinal (pimpleFoam): OpenFOAM stops,
                      solution.C:474-478's lookup being mandatory. Arm `ReThetat_solver`: an entry with no `solver`, where
                      lduMatrix::solver::New stops (lduMatrixSolver.C:148)
  kOmegaSSTLM-solverRefused  entries this driver does not solve on, each refused by name: ReThetat on PBiCG, which OpenFOAM
                      runs on an asymmetric matrix (PBiCG.C); PBiCGStab preconditioned otherwise than k and omega are
                      (DILU, where the fixture's two run smoothSolver); smoothSolver with a smoother outside the
                      GaussSeidel family (DILU); nSweeps -2, OpenFOAM's fixed-count branch, and nSweeps 0, whose loop
                      never ends (smoothSolver.C:95-119, :202-209)
  kOmegaSSTLM-limitedGradU  grad(U) cellLimited from a start that varies along the channel: the transition sources take
                      fvc::grad(U) under that scheme (kOmegaSSTLM.C:517). Wrong: grad(U) unlimited
  kOmegaSSTLM-limitedScalarGrad  (simpleFoam) ReThetat and gammaInt from a start with extrema inside the channel, their
                      gradients cellLimited: limitedLinear 1's limiter takes grad(ReThetat) and grad(gammaInt)
                      (LimitedScheme.C:54), named, by a quoted pattern or by `default`, and each alone at 0.9;
                      linearUpwind takes the gradient it names (linearUpwind.C:70-82). Wrong: those gradients unlimited.
                      3 steps
  kOmegaSSTLM-limitedScalarGradSkew  the same start on the sheared channel, upwind, grad(ReThetat) and grad(gammaInt)
                      cellLimited: the corrected laplacian's correction takes them (correctedSnGrad.C:52-56). Wrong:
                      unlimited. 3 steps
  kOmegaSSTLM-scalarGradRefused  limiters and bases this driver does not compute on those gradients, refused by name:
                      cellMDLimited on grad(ReThetat), faceLimited on grad(gammaInt) and Gauss pointLinear under limitedLinear
                      (simpleFoam), cellMDLimited on the gradient linearUpwind names (simpleFoam; a guard only, the
                      linearUpwind gradient check refuses it as well), faceLimited on the sheared channel's corrected
                      laplacian (pimpleFoam)
  kOmegaSSTLM-relaxation  (simpleFoam) ReThetat and gammaInt each relaxed under its own name, by regex or `default`, or
                      not at all when nothing names it (kOmegaSSTLM.C:544, :581; solution.C:379-410): their own factors
                      beside omega's 0.9, only k and omega named, and `default 0.7`. Wrong: both at omega's factor. Run
                      under BRAE_SIMPLEFOAM_V2 too. 3 steps
  kOmegaSSTLM-scalarDivScheme  (simpleFoam) div(phi,ReThetat) and div(phi,gammaInt) limitedLinear 1 beside an upwind
                      omega, Gauss linear gradients: the default path runs it (wrong: both upwind); BRAE_SIMPLEFOAM_V2,
                      which transports them with div(phi,omega)'s scheme, refuses each by name. 3 steps
  kOmegaSSTLM-gammaIntCoeffs  (from lm_scalar_start's transition start, as the rows below) ca1, ca2, ce1 and ce2 each
                      from kOmegaSSTLMCoeffs, the model's coeffDict (RASModel.C:72, kOmegaSSTLM.C:367-428); ca1 and ca2
                      flat in RAS, where optionalSubDict falls back; ca1 in kOmegaSSTCoeffs, which kOmegaSSTLM never
                      opens. Wrong: the defaults (the last: ca1 from kOmegaSSTLMCoeffs). ca2, and a second ce2 arm,
                      from omega at RT = k/(nu omega) = 2: at the fixture's RT, about 1.2e3, Fturb = exp(-(RT/4)^4) is 0
                      and ca2 moves nothing. 3 steps: by 20 simpleFoam's gammaInt sits at a fixed point ca1 and ce2
                      barely move (5.8e-06, 3.3e-09)
  kOmegaSSTLM-ReThetatCoeffs  cThetat and sigmaThetat each from kOmegaSSTLMCoeffs, then both flat in RAS. Wrong: the
                      defaults. 3 steps
  kOmegaSSTLM-lambdaErr  lambdaErr 1e-2, then 1e-3, from kOmegaSSTLMCoeffs, at 1 % intensity from a developing U: at
                      the fixture's 5 % exp(-(Tu/1.5)^1.5) leaves the lambda loop a 1.2e-06 effect on the fields. Wrong:
                      1e-6. maxLambdaIter only sets where OpenFOAM warns (kOmegaSSTLM.C:303-308) and moved no field, so
                      it has no row. 3 steps
  kOmegaSSTLM-sstCoeffs  kOmegaSST's betaStar from kOmegaSSTLMCoeffs, then from kOmegaSSTCoeffs, which kOmegaSSTLM never
                      reads. Wrong: the default (the second: betaStar from kOmegaSSTLMCoeffs). 3 steps

The four coefficient rows also run under BRAE_SIMPLEFOAM_V2 (simpleFoam).

rows.py reads TYPES here (unit_types).
"""
import math
import re

import fixtures
import rows
import rows_wfcoeff

RE_IN = 100.0
GAMMA_IN = 1.0


def lm_fields(fx):
    out = {}
    for name, v in (('ReThetat', RE_IN), ('gammaInt', GAMMA_IN)):
        out[name] = dict(cls='volScalarField', dims='[0 0 0 0 0 0 0]', internal='uniform %r' % v, patches={
            'inlet': 'type fixedValue; value uniform %r;' % v, 'outlet': 'type zeroGradient;',
            'top': 'type zeroGradient;', 'bottom': 'type zeroGradient;', 'frontAndBack': 'type empty;'})
    return out


def lm_system(fx):
    s = fixtures.schemes(fx, None)
    line = '    div(phi,omega) bounded Gauss upwind;\n'
    if s.count(line) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSchemes has %d `%s` lines, not 1' % (s.count(line), line.strip()))
    scheme = 'bounded Gauss upwind' if not fx['transient'] else 'Gauss upwind'
    s = s.replace(line, line + '    div(phi,ReThetat) %s;\n    div(phi,gammaInt) %s;\n' % (scheme, scheme))
    v = fixtures.solution(fx, None)
    key = '"(U|k|omega|epsilon)(|Final)"'
    if v.count(key) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d `%s` entries, not 1' % (v.count(key), key))
    v = v.replace(key, '"(U|k|omega|epsilon|ReThetat|gammaInt)(|Final)"')
    return {'fvSchemes': s, 'fvSolution': v}


def lm_extra(fx):
    return {'constant': {'turbulenceProperties': rows_wfcoeff.turbulence_properties('kOmegaSSTLM', '')},
            'fields': lm_fields(fx), 'system': lm_system(fx)}


def under_lm(builder):
    """the builder's arms under kOmegaSSTLM; a builder may return (arms, extra), its extra over the model's"""
    def b(fx, base):
        built = builder(fx, base)
        arms, own = built if isinstance(built, tuple) else (built, {})
        extra = lm_extra(fx)
        extra.update(own)
        return arms, extra
    b.__doc__ = builder.__doc__ + '. Under kOmegaSSTLM'
    return b


def b_lm_inlet(fx, base):
    """ReThetat and gammaInt fixed at the inlet. Wrong: both zeroGradient there"""
    edits = [('ReThetat', 'inlet', 'type fixedValue; value uniform %r;' % RE_IN),
             ('gammaInt', 'inlet', 'type fixedValue; value uniform %r;' % GAMMA_IN)]
    wrong = [('ReThetat', 'inlet', 'type zeroGradient;'), ('gammaInt', 'inlet', 'type zeroGradient;')]
    return [rows.arm('ReThetat_inlet', 'ReThetat', 'inlet', edits, wrong)]


def b_k_start_lm(fx, base):
    """k's and omega's outlet outletInlet at twice their inlet values, no `value`. Wrong: k zeroGradient there"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * k)),
             ('omega', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * omega))]
    return [rows.arm('k_outlet', 'k', 'outlet', edits, [('k', 'outlet', 'type zeroGradient;')])]


def b_k_intensity_lm(fx, base):
    """k's inlet a turbulentIntensityKineticEnergyInlet at twice the fixture's intensity, omega's inlet fixed at twice the
    cells'. Wrong: k fixed at the fixture's inlet k"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'inlet', 'type turbulentIntensityKineticEnergyInlet; intensity 0.1; value uniform 1;'),
             ('omega', 'inlet', 'type fixedValue; value uniform %r;' % (2 * omega))]
    return [rows.v2_turbulent_inlet(fx, rows.arm('k_inlet', 'k', 'inlet', edits,
                     [('k', 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, 'k', 'inlet'))]),
                                    'k', 'turbulentIntensityKineticEnergyInlet')]


def b_omega_sngrad_lm(fx, base):
    """k fixed at the outlet at twice its inlet value, omega's outlet outletInlet at twice its inlet value, no `value`.
    Wrong: omega zeroGradient there"""
    k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
    edits = [('k', 'outlet', 'type fixedValue; value uniform %r;' % (2 * k)),
             ('omega', 'outlet', 'type outletInlet; outletValue uniform %r;' % (2 * omega))]
    return [rows.arm('omega_outlet', 'omega', 'outlet', edits, [('omega', 'outlet', 'type zeroGradient;')])]


def b_inflow_zero_gradient_lm(fx, base):
    """ReThetat, then gammaInt, zeroGradient at the inlet, no relaxationFactors. Wrong: fixed at the inlet value"""
    v, n = re.subn(r'relaxationFactors \{.*\}\n', '', lm_system(fx)['fvSolution'])
    if n != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % n)
    arms = []
    for name, value in (('ReThetat', RE_IN), ('gammaInt', GAMMA_IN)):
        a = rows.arm(name + '_inlet', name, 'inlet', [(name, 'inlet', 'type zeroGradient;')],
                     [(name, 'inlet', 'type fixedValue; value uniform %r;' % value)])
        a['system'] = {'fvSolution': v}
        if name == 'gammaInt':
            a['internal'] = {'gammaInt': 'uniform %r' % (0.5 * value)}
        arms.append(a)
    return arms


TIGHT = fixtures.TIGHT
LOOSE = 'tolerance 1e-8; relTol 0.1; maxIter 10;'
SMOOTH = 'solver smoothSolver; smoother symGaussSeidel; nSweeps 1;'
FIXTURE_KEY = '"(U|k|omega|epsilon)(|Final)"'


def lm_solution(fx, entries):
    """the fixture's fvSolution with the transition scalars on `entries`, (key, entry) each, beside k's and omega's"""
    v = fixtures.solution(fx, None)
    line = [l for l in v.splitlines() if l.strip().startswith(FIXTURE_KEY)]
    if len(line) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d `%s` entries, not 1' % (len(line), FIXTURE_KEY))
    return v.replace(line[0] + '\n', line[0] + '\n' + ''.join('    %s { %s }\n' % e for e in entries))


def solve_arm(name, entries, fx):
    a = rows.arm(name, 'ReThetat', None, [], [])
    a['internal'] = {'gammaInt': 'uniform 0.5'}
    a['system'] = {'fvSolution': lm_solution(fx, entries)}
    a['wrong_system'] = {'fvSolution': lm_system(fx)['fvSolution']}
    return a


def b_solver_entries(fx, base):
    """ReThetat and gammaInt on entries of their own. Wrong: both on the fixture's tight entry"""
    both = '"(ReThetat|gammaInt)(|Final)"'
    re_key, gi_key = '"(ReThetat|ReThetatFinal)"', '"(gammaInt|gammaIntFinal)"'
    arms = [solve_arm('own', [(both, SMOOTH + ' ' + LOOSE)], fx),
            solve_arm('ReThetat_only', [(re_key, SMOOTH + ' ' + LOOSE), (gi_key, SMOOTH + ' ' + TIGHT)], fx),
            solve_arm('gammaInt_only', [(gi_key, SMOOTH + ' ' + LOOSE), (re_key, SMOOTH + ' ' + TIGHT)], fx),
            solve_arm('sweeps', [(both, 'solver smoothSolver; smoother GaussSeidel; nSweeps 2; ' + LOOSE)], fx),
            solve_arm('PBiCGStab', [(both, 'solver PBiCGStab; preconditioner diagonal; ' + LOOSE)], fx)]
    if fx['transient']:
        arms.append(solve_arm('final', [('"(ReThetat|gammaInt)"', SMOOTH + ' ' + TIGHT),
                                        ('"(ReThetat|gammaInt)Final"', SMOOTH + ' ' + LOOSE)], fx))
        # two outer correctors, the turbulence on both: the first solves on the base entry (fvMatrix.C:1536-1541)
        a = solve_arm('outer', [('"(ReThetat|gammaInt)"', SMOOTH + ' ' + LOOSE),
                                ('"(ReThetat|gammaInt)Final"', SMOOTH + ' ' + TIGHT)], fx)
        a['system']['fvSolution'] = two_outer(a['system']['fvSolution'])
        a['wrong_system']['fvSolution'] = two_outer(a['wrong_system']['fvSolution'])
        arms.append(a)
    return arms


PIMPLE_ONE = 'PIMPLE { nOuterCorrectors 1;'


def two_outer(v):
    """pimpleFoam's fixture fvSolution with two outer correctors and the turbulence corrected on each"""
    if v.count(PIMPLE_ONE) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(PIMPLE_ONE), PIMPLE_ONE))
    return v.replace(PIMPLE_ONE, 'PIMPLE { nOuterCorrectors 2; turbOnFinalIterOnly false;')


def steps(builder, n):
    def b(fx, base):
        arms, extra = builder(fx, base)
        extra['steps'] = n
        return arms, extra
    b.__doc__ = builder.__doc__
    return b


def b_solver_entry_missing(fx, base):
    """no entry for the name ReThetat is solved on, then an entry with no `solver`: OpenFOAM stops"""
    name = 'ReThetatFinal' if fx['transient'] else 'ReThetat'
    entries = [('"(gammaInt|gammaIntFinal)"', SMOOTH + ' ' + TIGHT)]
    if fx['transient']:
        entries.append(('ReThetat', SMOOTH + ' ' + TIGHT))
    a = rows.arm('ReThetat_entry', 'ReThetat', None, [], [])
    a['system'] = {'fvSolution': lm_solution(fx, entries)}
    a['stop'] = (r"Entry '%s' not found in dictionary" % name, 'solution::solverDict finds no entry for ' + name)
    b = rows.arm('ReThetat_solver', 'ReThetat', None, [], [])
    b['system'] = {'fvSolution': lm_solution(fx, [('"(ReThetat|ReThetatFinal)"', TIGHT),
                                                  ('"(gammaInt|gammaIntFinal)"', SMOOTH + ' ' + TIGHT)])}
    b['stop'] = (r"Entry 'solver' not found in dictionary", 'lduMatrix::solver::New finds no `solver` in the entry')
    return [a, b]


def b_solver_refused(fx, base):
    """ReThetat on entries this driver does not solve on: refused by name"""
    def arm(name, entry, said):
        a = rows.arm(name, 'ReThetat', None, [], [])
        a['system'] = {'fvSolution': lm_solution(fx, [('"(ReThetat|ReThetatFinal)"', entry + ' ' + TIGHT),
                                                      ('"(gammaInt|gammaIntFinal)"', SMOOTH + ' ' + TIGHT)])}
        a['refused'] = r"solvers/ReThetat(Final)? " + said
        return a
    return [arm('ReThetat_PBiCG', 'solver PBiCG; preconditioner DILU;', r"asks `solver PBiCG; preconditioner DILU`"),
            arm('ReThetat_PBiCGStab_DILU', 'solver PBiCGStab; preconditioner DILU;',
                r"asks `solver PBiCGStab; preconditioner DILU`"),
            arm('ReThetat_smoother_DILU', 'solver smoothSolver; smoother DILU;',
                r"asks `solver smoothSolver; smoother DILU`"),
            arm('ReThetat_nSweeps_negative', 'solver smoothSolver; smoother symGaussSeidel; nSweeps -2;', r"nSweeps -2: "),
            arm('ReThetat_nSweeps_zero', 'solver smoothSolver; smoother symGaussSeidel; nSweeps 0;', r"nSweeps 0: ")]


GRAD = 'gradSchemes { default Gauss linear; }'
GRAD_LIMITED = 'gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }'


def developing(fx):
    """Ux = U0 (1 + 0.15 sin(2 pi x/L + 1) sin(pi y/H) + 0.1 (y/H)^2) in every cell, in blockMesh's cell order"""
    u = rows.u_speed(fx)
    vals = []
    for c in range(fixtures.NX * fixtures.NY):
        x = (c % fixtures.NX + 0.5) * fixtures.L / fixtures.NX
        eta = (c // fixtures.NX + 0.5) / fixtures.NY
        vals.append((u * (1.0 + 0.15 * math.sin(2 * math.pi * x / fixtures.L + 1.0) * math.sin(math.pi * eta)
                          + 0.1 * eta * eta), 0.0, 0.0))
    return fixtures.nonuniform(vals)


def b_limited_grad_u(fx, base):
    """grad(U) cellLimited from a start that varies along the channel. Wrong: grad(U) unlimited"""
    s = lm_system(fx)['fvSchemes']
    if s.count(GRAD) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSchemes has %d `%s` blocks, not 1' % (s.count(GRAD), GRAD))
    a = rows.arm('gradU_limited', 'gammaInt', None, [], [])
    a['internal'] = {'U': developing(fx)}
    a['system'] = {'fvSchemes': s.replace(GRAD, GRAD_LIMITED)}
    a['wrong_system'] = {'fvSchemes': s}
    return [a]


def lm_scalar_start(fx):
    """ReThetat = 100 (1 + 0.3 sin(4 pi x/L + 0.5) sin(pi y/H)) and gammaInt = 0.5 (1 + 0.4 sin(2 pi x/L + 1) cos(pi y/H))
    in every cell, in blockMesh's cell order: extrema inside the channel, where a cellLimited gradient is not the Gauss one"""
    re_vals, gi_vals = [], []
    for c in range(fixtures.NX * fixtures.NY):
        x = (c % fixtures.NX + 0.5) * fixtures.L / fixtures.NX
        eta = (c // fixtures.NX + 0.5) / fixtures.NY
        re_vals.append(RE_IN * (1.0 + 0.3 * math.sin(4 * math.pi * x / fixtures.L + 0.5) * math.sin(math.pi * eta)))
        gi_vals.append(0.5 * GAMMA_IN * (1.0 + 0.4 * math.sin(2 * math.pi * x / fixtures.L + 1.0) * math.cos(math.pi * eta)))
    return {'ReThetat': fixtures.nonuniform(re_vals), 'gammaInt': fixtures.nonuniform(gi_vals)}


LIMITED_LINEAR = 'bounded Gauss limitedLinear 1'
LINEAR_UPWIND = 'bounded Gauss linearUpwind limitedLM'


def lm_schemes(fx, div, grads):
    """lm_system's fvSchemes with div(phi,ReThetat) and div(phi,gammaInt) `div` (None: the fixture's) and gradSchemes `grads`"""
    s = lm_system(fx)['fvSchemes']
    scheme = 'bounded Gauss upwind' if not fx['transient'] else 'Gauss upwind'
    for f in ('ReThetat', 'gammaInt'):
        line = '    div(phi,%s) %s;\n' % (f, scheme)
        if s.count(line) != 1:
            raise SystemExit('rows_lm: lm_system\'s fvSchemes has %d `%s` lines, not 1' % (s.count(line), line.strip()))
        if div:
            s = s.replace(line, '    div(phi,%s) %s;\n' % (f, div))
    if s.count(GRAD) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSchemes has %d `%s` blocks, not 1' % (s.count(GRAD), GRAD))
    return s.replace(GRAD, 'gradSchemes { %s }' % grads)


def scalar_grad_arm(fx, name, div, grads, wrong_grads):
    a = rows.arm(name, 'gammaInt', None, [], [])
    a['internal'] = lm_scalar_start(fx)
    a['system'] = {'fvSchemes': lm_schemes(fx, div, grads)}
    a['wrong_system'] = {'fvSchemes': lm_schemes(fx, div, wrong_grads)}
    return a


NAMED = 'default Gauss linear; grad(ReThetat) cellLimited Gauss linear 1; grad(gammaInt) cellLimited Gauss linear 1;'
OTHERS = 'grad(p) Gauss linear; grad(U) Gauss linear; grad(k) Gauss linear; grad(omega) Gauss linear;'


def b_limited_scalar_grad(fx, base):
    """ReThetat's and gammaInt's gradients cellLimited under limitedLinear 1 and linearUpwind. Wrong: unlimited"""
    return [scalar_grad_arm(fx, 'named', LIMITED_LINEAR, NAMED, 'default Gauss linear;'),
            scalar_grad_arm(fx, 'pattern', LIMITED_LINEAR,
                            r'default Gauss linear; "grad\((ReThetat|gammaInt)\)" cellLimited Gauss linear 1;',
                            'default Gauss linear;'),
            scalar_grad_arm(fx, 'default', LIMITED_LINEAR, 'default cellLimited Gauss linear 1; ' + OTHERS,
                            'default Gauss linear; ' + OTHERS),
            # each alone at 0.9: at 0.5 the widened range clips no face of this start, OpenFOAM's fields identical
            scalar_grad_arm(fx, 'ReThetat_09', LIMITED_LINEAR,
                            'default Gauss linear; grad(ReThetat) cellLimited Gauss linear 0.9;', 'default Gauss linear;'),
            scalar_grad_arm(fx, 'gammaInt_09', LIMITED_LINEAR,
                            'default Gauss linear; grad(gammaInt) cellLimited Gauss linear 0.9;', 'default Gauss linear;'),
            scalar_grad_arm(fx, 'linearUpwind', LINEAR_UPWIND, 'default Gauss linear; limitedLM cellLimited Gauss linear 1;',
                            'default Gauss linear; limitedLM Gauss linear;')]


def b_limited_scalar_grad_skew(fx, base):
    """grad(ReThetat) and grad(gammaInt) cellLimited on the sheared channel, upwind. Wrong: unlimited"""
    return [scalar_grad_arm(fx, 'named', None, NAMED, 'default Gauss linear;')], {'geometry': 'skew'}


def b_scalar_grad_refused(fx, base):
    """limiters and bases this driver does not compute on ReThetat's and gammaInt's gradients: refused by name"""
    def arm(name, div, grads, said):
        a = rows.arm(name, 'ReThetat', None, [], [])
        a['internal'] = lm_scalar_start(fx)
        a['system'] = {'fvSchemes': lm_schemes(fx, div, 'default Gauss linear; ' + grads)}
        a['refused'] = said
        return a
    if fx['transient']:
        arms = [arm('gammaInt_faceLimited', None, 'grad(gammaInt) faceLimited Gauss linear 1;',
                    r"grad\(gammaInt\) resolves to `faceLimited Gauss linear 1`")]
    else:
        arms = [arm('ReThetat_cellMDLimited', LIMITED_LINEAR, 'grad(ReThetat) cellMDLimited Gauss linear 1;',
                    r"grad\(ReThetat\) resolves to `cellMDLimited Gauss linear 1`"),
                arm('gammaInt_faceLimited', LIMITED_LINEAR, 'grad(gammaInt) faceLimited Gauss linear 1;',
                    r"grad\(gammaInt\) resolves to `faceLimited Gauss linear 1`"),
                arm('ReThetat_pointLinear', LIMITED_LINEAR, 'grad(ReThetat) Gauss pointLinear;',
                    r"grad\(ReThetat\) resolves to `Gauss pointLinear`"),
                arm('linearUpwind_cellMDLimited', LINEAR_UPWIND, 'limitedLM cellMDLimited Gauss linear 1;',
                    r"linearUpwind's gradient `limitedLM` resolves to `cellMDLimited Gauss linear 1`")]
    return arms, {'geometry': 'skew'}


RELAX = 'relaxationFactors { equations { U 0.9; ".*" 0.9; } }\n'


def relax_arm(fx, name, equations):
    """lm_scalar_start's transition start, relaxationFactors' equations `equations`; wrong: the fixture's, all 0.9"""
    v = lm_system(fx)['fvSolution']
    if v.count(RELAX) != 1:
        raise SystemExit('rows_lm: the fixture\'s fvSolution has %d `%s`, not 1' % (v.count(RELAX), RELAX.strip()))
    a = rows.arm(name, 'gammaInt', None, [], [])
    a['internal'] = lm_scalar_start(fx)
    a['system'] = {'fvSolution': v.replace(RELAX, 'relaxationFactors { equations { %s } }\n' % equations)}
    a['wrong_system'] = {'fvSolution': v}
    return a


def b_lm_relaxation(fx, base):
    """ReThetat and gammaInt relaxed under their own names. Wrong: both at omega's factor"""
    return [relax_arm(fx, 'own', 'U 0.9; ".*" 0.9; ReThetat 0.5; gammaInt 0.6;'),
            relax_arm(fx, 'unnamed', 'U 0.9; "(k|omega)" 0.9;'),
            relax_arm(fx, 'default', 'U 0.9; k 0.9; omega 0.9; default 0.7;')]


V2_DIV = (r"`div\(phi,ReThetat\)` is `bounded limitedLinear 1`; the rebuilt kOmegaSSTLM transports ReThetat with "
          r"div\(phi,omega\)'s `bounded upwind`\.\n[\s\S]*`div\(phi,gammaInt\)` is `bounded limitedLinear 1`; the "
          r"rebuilt kOmegaSSTLM transports gammaInt with div\(phi,omega\)'s `bounded upwind`\.\n")


def b_scalar_div_scheme(fx, base):
    """div(phi,ReThetat) and div(phi,gammaInt) limitedLinear 1 beside an upwind omega. Wrong: both upwind. Refused under
    BRAE_SIMPLEFOAM_V2"""
    a = rows.arm('limitedLinear', 'gammaInt', None, [], [])
    a['internal'] = lm_scalar_start(fx)
    a['system'] = {'fvSchemes': lm_schemes(fx, LIMITED_LINEAR, 'default Gauss linear;')}
    a['wrong_system'] = {'fvSchemes': lm_system(fx)['fvSchemes']}
    a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', V2_DIV)
    return [a]




NU = 1e-5   # the incompressible fixture's nu (fixtures.py)


def coeffs_arm(fx, name, body, wrong_body='', tu=None, rt=None, developing_u=False):
    """lm_scalar_start's transition start, the RAS dictionary carrying `body`. Wrong: `wrong_body`, by default nothing,
    OpenFOAM's defaults. `tu`: k at that intensity, inlet and cells, omega at the fixture's mixing length; `rt`: omega
    at that RT = k/(nu omega) instead; `developing_u`: U starts as `developing`"""
    a = rows.arm(name, 'gammaInt', None, [], [])
    a['internal'] = lm_scalar_start(fx)
    a['constant'] = {'turbulenceProperties': rows_wfcoeff.turbulence_properties('kOmegaSSTLM', body)}
    a['wrong_constant'] = {'turbulenceProperties': rows_wfcoeff.turbulence_properties('kOmegaSSTLM', wrong_body)}
    if developing_u:
        a['internal']['U'] = developing(fx)
    if tu or rt:
        k, omega, epsilon = fixtures.turbulence_inlet(fx['fluid'])
        if tu:
            k = 1.5 * (tu * rows.u_speed(fx)) ** 2
            omega = k ** 0.5 / (0.09 ** 0.25 * 0.07 * fixtures.H)
        if rt:
            omega = k / (rt * NU)
        a['internal'].update(k='uniform %r' % k, omega='uniform %r' % omega)
        a['edits'] = [('k', 'inlet', 'type fixedValue; value uniform %r;' % k),
                      ('omega', 'inlet', 'type fixedValue; value uniform %r;' % omega)]
    return a


LM_COEFFS = 'kOmegaSSTLMCoeffs { %s }'


def b_gamma_int_coeffs(fx, base):
    """ca1, ca2, ce1 and ce2 each from kOmegaSSTLMCoeffs; ca1 and ca2 flat in RAS; ca1 in kOmegaSSTCoeffs, which
    kOmegaSSTLM never reads. Wrong: the defaults; for the last, ca1 from kOmegaSSTLMCoeffs"""
    return [coeffs_arm(fx, 'ca1', LM_COEFFS % 'ca1 1;'),
            coeffs_arm(fx, 'ca2', LM_COEFFS % 'ca2 0.12;', rt=2),
            coeffs_arm(fx, 'ce1', LM_COEFFS % 'ce1 1.5;'),
            coeffs_arm(fx, 'ce2', LM_COEFFS % 'ce2 25;'),
            coeffs_arm(fx, 'ce2_lowRT', LM_COEFFS % 'ce2 25;', rt=2),
            coeffs_arm(fx, 'flat', 'ca1 1; ca2 0.12;'),
            coeffs_arm(fx, 'sstDict', 'kOmegaSSTCoeffs { ca1 1; }', LM_COEFFS % 'ca1 1;')]


def b_re_thetat_coeffs(fx, base):
    """cThetat and sigmaThetat each from kOmegaSSTLMCoeffs, then both flat in RAS. Wrong: the defaults"""
    return [coeffs_arm(fx, 'cThetat', LM_COEFFS % 'cThetat 0.06;'),
            coeffs_arm(fx, 'sigmaThetat', LM_COEFFS % 'sigmaThetat 1;'),
            coeffs_arm(fx, 'flat', 'cThetat 0.06; sigmaThetat 1;')]


def b_lambda_err(fx, base):
    """lambdaErr 1e-2, then 1e-3, from kOmegaSSTLMCoeffs, at 1 % intensity from a developing start. Wrong: 1e-6"""
    return [coeffs_arm(fx, 'lambdaErr_1e-2', LM_COEFFS % 'lambdaErr 1e-2;', tu=0.01, developing_u=True),
            coeffs_arm(fx, 'lambdaErr_1e-3', LM_COEFFS % 'lambdaErr 1e-3;', tu=0.01, developing_u=True)]


def b_sst_coeffs(fx, base):
    """kOmegaSST's betaStar from kOmegaSSTLMCoeffs, then in kOmegaSSTCoeffs, which kOmegaSSTLM never reads. Wrong: the
    default; for the second, betaStar from kOmegaSSTLMCoeffs"""
    return [coeffs_arm(fx, 'betaStar', LM_COEFFS % 'betaStar 0.1;'),
            coeffs_arm(fx, 'sstDict', 'kOmegaSSTCoeffs { betaStar 0.1; }', LM_COEFFS % 'betaStar 0.1;')]

TYPES = {
    'kOmegaSSTLM-inlet': ('ras', under_lm(b_lm_inlet), 'simpleFoam pimpleFoam', False),
    'outletInlet-kStartLM': ('ras', under_lm(b_k_start_lm), 'simpleFoam pimpleFoam', False),
    'turbulentIntensityKineticEnergyInlet-LM': ('ras', under_lm(b_k_intensity_lm), 'simpleFoam pimpleFoam', False),
    'outletInlet-omegaSnGradLM': ('ras', under_lm(b_omega_sngrad_lm), 'simpleFoam pimpleFoam', False),
    'zeroGradient-inflowLM': ('ras', under_lm(b_inflow_zero_gradient_lm), 'pimpleFoam', False),
    'kOmegaSSTLM-solverEntries': ('ras', steps(under_lm(b_solver_entries), 3), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-solverEntryMissing': ('ras', under_lm(b_solver_entry_missing), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-solverRefused': ('ras', under_lm(b_solver_refused), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-limitedGradU': ('ras', under_lm(b_limited_grad_u), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-limitedScalarGrad': ('ras', steps(under_lm(b_limited_scalar_grad), 3), 'simpleFoam', False),
    'kOmegaSSTLM-limitedScalarGradSkew': ('ras', steps(under_lm(b_limited_scalar_grad_skew), 3),
                                          'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-scalarGradRefused': ('ras', under_lm(b_scalar_grad_refused), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-relaxation': ('ras', steps(under_lm(b_lm_relaxation), 3), 'simpleFoam', False),
    'kOmegaSSTLM-scalarDivScheme': ('ras', steps(under_lm(b_scalar_div_scheme), 3), 'simpleFoam', False),
    'kOmegaSSTLM-gammaIntCoeffs': ('ras', steps(under_lm(b_gamma_int_coeffs), 3), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-ReThetatCoeffs': ('ras', steps(under_lm(b_re_thetat_coeffs), 3), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-lambdaErr': ('ras', steps(under_lm(b_lambda_err), 3), 'simpleFoam pimpleFoam', False),
    'kOmegaSSTLM-sstCoeffs': ('ras', steps(under_lm(b_sst_coeffs), 3), 'simpleFoam pimpleFoam', False),
}
