"""fvSchemes keys as OpenFOAM v2412 looks them up (unit SCHEMEKEYS).

OpenFOAM finds a scheme by its name in a block's hash table first, which holds every keyword by its text, a quoted one
included (dictionarySearch.C:272-278, dictionary.C:684-693); then in the quoted keywords taken as patterns, the last one
written first (dictionarySearch.C:280-300); then the block's `default` unless it is `none` (schemesLookupDetail.C:76-89).
Each row writes one key form into the fixture's fvSchemes and gates brae against OpenFOAM run on the same file; the wrong
form is the scheme a lookup that missed the key would take.

  divQuotedU         the momentum key quoted, "div(phi,U)"; wrong: upwind in its place
  divRegexU          the momentum key a pattern, "div\\(phi,U\\)", under `default none`; wrong: upwind
  divRegexUDefault   the same pattern beside a `default` upwind entry; wrong: the pattern upwind
  divRegexTurb       "div\\(phi,(k|<second>)\\)" limitedLinear 1 for both closure fields; wrong: upwind
  divRegexTurbLiteral
                     that pattern, then a literal div(phi,k) upwind, which wins for k alone; wrong: the second field
                     upwind too
  divLiteralFirst    the literal div(phi,k) upwind first, the pattern after it: the literal still wins; wrong: k under
                     the pattern
  divTwoRegex        "div\\(phi,.*\\)" upwind, then the turbulence pattern limitedLinear 1, which wins; wrong: upwind
  divRegexSubst      the turbulence pattern's value written `$turbDiv`, an entry of the block; wrong: upwind
  gradQuotedU        "grad(U)" cellLimited Gauss linear 1 beside `default Gauss linear`; wrong: no grad(U) entry
  gradRegexU         "grad\\(U\\)" cellLimited Gauss linear 1; wrong: no grad(U) entry
  gradRegexLiteral   "grad\\((U|k|<second>)\\)" cellLimited Gauss linear 1, then a literal grad(U) Gauss linear;
                     wrong: the pattern for U too
  gradTwoRegex       "grad\\(.*\\)" Gauss linear, then "grad\\((U|k)\\)" cellLimited Gauss linear 1; wrong: the first
                     pattern for both
  gradRegexNone      gradSchemes `default none`, "grad\\(.*\\)" Gauss linear and "grad\\(U\\)" cellLimited Gauss linear 1;
                     wrong: the grad(U) entry left out
  reconQuoted        rhoCentralFoam's reconstruct(rho|U|T) entries quoted beside `default linear`; wrong: linear
  divDefaultU        interFoam's momentum entry left out, the block's default gives it; wrong: the default upwind
  divDefaultTurb     the closure entries left out, a default limitedLinear 1 gives them; wrong: the default upwind
  divQuotedTurb      the closure keys quoted, limitedLinear 1; wrong: upwind
  lapQuotedDefault   laplacianSchemes' default written "default"; wrong: uncorrected on the skew mesh, harmonic for
                     interFoam
  lapRegexNone       laplacianSchemes `default none` and one pattern for every laplacian; wrong: the pattern as
                     lapQuotedDefault's
  snGradQuoted       snGradSchemes default uncorrected beside a quoted "snGrad(U)" corrected (skew mesh); wrong: snGrad(U)
                     uncorrected
  interpQuotedDefault, interpRegexAll, interpRegexFlux, interpNamedFlux
                     a cubic interpolationSchemes entry given by "default", by ".*", by "flux\\(HbyA\\)" and by
                     flux(HbyA): refused by name, as brae interpolates linearly
  interpUnreached, interpUnreachedRegex
                     interpolate(HbyA) cubic, by name and by a pattern, beside `default linear`: a name the solver never
                     looks up, so run; wrong: the entry taken for flux(HbyA)
  interpRAU, interpRho, interpConsistent, interpDdtCorr
                     a cubic entry for pimpleFoam's interpolate((1|A(U))), rhoSimpleFoam's interpolate(rho), the SIMPLEC
                     interpolate(rAtU - rAU) and ddtCorr's dotInterpolate(S,U_0): refused by name
  interpDESFactor    kOmegaSSTDDES under DEShybrid, its blending factor's interpolate(DEShybrid:Factor) cubic: refused by
                     name
  snGradPRegex, snGradPLiteral
                     snGrad(p) uncorrected beside a corrected default, by a pattern and by name (skew mesh); wrong: the
                     entry corrected
  desDivRegex, desDivDefault
                     kOmegaSSTDDES's k and omega limitedLinear 1 by one pattern and by `default`; wrong: upwind
  turbDefaultLUmd, divDefaultLUmd
                     the closure's, and the momentum's, linearUpwind by `default`, naming a cellMDLimited gradient:
                     refused by name
  stressRegex, stressRegexNone
                     interFoam's explicit stress by its pattern: Gauss cubic refused by name, and Gauss linear under
                     `default none` run; wrong: the pattern Gauss cubic
  stressCubic        the explicit stress Gauss cubic, by name, by a pattern and by `default`: refused by name
  wallDistQuoted     wallDist's "method" keyword quoted, meshWave (skew mesh); wrong: exactDistance
  sigmaRegex, sigmaDefault
                     Maxwell's div(phi,sigma) Gauss vanAlbada by a pattern and by `default`; wrong: upwind
  sigmaLinear, maxwellDivCubic
                     div(phi,sigma) Gauss linear, and Maxwell's div(sigma) and div((nuM*grad(U))) Gauss cubic: refused by
                     name
  interpUStatic, interpBackwardEuler, interpDESUnused, interpPsiSubsonic, interpConsistentOff
                     a cubic entry for a name the case never reaches (static mesh, Euler, no DEShybrid, transonic no,
                     consistent no) beside `default linear`, so run; wrong: flux(HbyA) cubic
  interpDdtCorrCoeff, interpDdtCorrNames, interpDdtCorrCN
                     ddtCorr's dotInterpolate(S,U_0) under backward and CrankNicolson 0.9, their names for U's old
                     times, and CrankNicolson 0.5's and 1's by a pattern, cubic: refused by name
  interpDdtCorrAdjust, interpDdtCorrAny
                     backward under adjustTimeStep with a pattern for a changed step's names, and `ddtCorr any` with
                     dotInterpolate(S,U_0), cubic: refused by name
  interpDdtCorrOff, interpRhoRAUConsistent
                     ddtCorr's names under `ddtCorr no`, and rhoSimpleFoam's interpolate(rho*rAU) under `consistent
                     yes`, cubic: names OpenFOAM never reaches, so run; wrong: flux(HbyA) cubic
  stressSecondBlock, desSecondBlock
                     the explicit stress Gauss cubic, and DEShybrid with its factor's entry cubic, in a second
                     divSchemes block, which OpenFOAM merges: refused by name
  ddtSecondBlockDefault, ddtComment
                     pimpleFoam's ddt default backward in a second ddtSchemes block, and Euler under a commented-out
                     `default backward`; wrong: the first block's Euler, and backward
  ddtSecondBlockNamed
                     ddt(U) backward in a second ddtSchemes block beside the default Euler: refused by name
  ddtSecondBlockSteady
                     simpleFoam's closure under a default Euler that a second ddtSchemes block sets to steadyState;
                     wrong: Euler
  gradSecondBlock, gradSecondBlockLam
                     grad(U) leastSquares in a second gradSchemes block (skew mesh), simpleFoam and pimpleFoam; wrong:
                     the first block's Gauss linear
  desOverridden      a DEShybrid div(phi,U) that a second divSchemes block overrides, with its factor's entry cubic:
                     never read, so run; wrong: flux(HbyA) cubic
  cnRamp, cnBare, cnRange
                     CrankNicolson with a Function1 coefficient: refused by name; with none, and with 1.5: stopped as
                     OpenFOAM stops
  ddtCorrOffWords, ddtCorrLabel
                     PIMPLE `ddtCorr none` and `ddtCorr f`, Switch's off; `ddtCorr 2`, a label read as on; wrong:
                     ddtCorr on, and off
  nuTildaUnderK      kOmegaSST with a div(phi,nuTilda) linearUpwind entry beside k's upwind: only Spalart-Allmaras
                     looks it up (SpalartAllmarasBase.C:469), so k keeps upwind (kOmegaSSTBase.C:603); wrong: k
                     linearUpwind
  kUnderSpalartAllmaras
                     Spalart-Allmaras with the fixture's div(phi,k) made linearUpwind beside nuTilda's upwind: no k
                     equation reads it, so nuTilda keeps upwind; wrong: nuTilda linearUpwind
"""
import fixtures
import rows
import rows_norm


def schemes(fx):
    return fixtures.schemes(fx, None)


def sub(text, old, new):
    """text with old replaced by new, which must be there"""
    if old not in text:
        raise SystemExit('rows_schemekeys: %r is not in the fixture\'s fvSchemes' % old)
    return text.replace(old, new)


def momentum(fx):
    """the momentum convection's key and the fixture's entry for it"""
    s = schemes(fx)
    key = 'div(rhoPhi,U)' if fx['fluid'] == 'twoPhase' else 'div(phi,U)'
    line = next(l.strip() for l in s.splitlines() if l.strip().startswith(key + ' '))
    return key, line[len(key):].strip().rstrip(';')


def second(fx):
    return 'omega' if fx['closure'] == 'kOmegaSST' else 'epsilon'


def bounded(fx):
    """the closure entries' `bounded`, as the fixture writes them"""
    return 'bounded ' if fx['fluid'] in ('incompressible', 'compressible') else ''


def upwind_u(val):
    """the momentum entry with upwind in place of linearUpwind"""
    return sub(val, 'linearUpwind grad(U)', 'upwind')


def turb_lines(fx):
    """the fixture's two closure entries, as written"""
    b = bounded(fx)
    return '    div(phi,k) %sGauss upwind;\n    div(phi,%s) %sGauss upwind;\n' % (b, second(fx), b)


def turb_pattern(fx):
    return '"div\\(phi,(k|%s)\\)"' % second(fx)


def div_arm(name, fx, right, wrong):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': right}
    a['wrong_system'] = {'fvSchemes': wrong}
    return a


def b_div_quoted_u(fx, base):
    """the momentum key quoted: OpenFOAM finds it by its text and runs it, brae must run it. Wrong: upwind"""
    key, val = momentum(fx)
    s = schemes(fx)
    right = sub(s, '%s %s;' % (key, val), '"%s" %s;' % (key, val))
    wrong = sub(s, '%s %s;' % (key, val), '"%s" %s;' % (key, upwind_u(val)))
    return [div_arm('U_quoted', fx, right, wrong)]


def regex(key):
    return '"%s"' % key.replace('(', '\\(').replace(')', '\\)')


def b_div_regex_u(fx, base):
    """the momentum key a pattern under `default none`: OpenFOAM matches it and runs, brae must run it. Wrong: upwind"""
    key, val = momentum(fx)
    s = schemes(fx)
    right = sub(s, '%s %s;' % (key, val), '%s %s;' % (regex(key), val))
    wrong = sub(s, '%s %s;' % (key, val), '%s %s;' % (regex(key), upwind_u(val)))
    return [div_arm('U_regex', fx, right, wrong)]


def b_div_regex_u_default(fx, base):
    """the momentum pattern beside a `default` upwind entry: the pattern wins over the default. Wrong: the pattern
    upwind, which is what the default gives"""
    key, val = momentum(fx)
    s = sub(schemes(fx), 'default none;', 'default %s;' % upwind_u(momentum(fx)[1]))
    right = sub(s, '%s %s;' % (key, val), '%s %s;' % (regex(key), val))
    wrong = sub(s, '%s %s;' % (key, val), '%s %s;' % (regex(key), upwind_u(val)))
    return [div_arm('U_regexDefault', fx, right, wrong)]


def ll(fx):
    return '%sGauss limitedLinear 1' % bounded(fx)


def up(fx):
    return '%sGauss upwind' % bounded(fx)


def b_div_regex_turb(fx, base):
    """one pattern for both closure fields under `default none`. Wrong: upwind"""
    s = schemes(fx)
    right = sub(s, turb_lines(fx), '    %s %s;\n' % (turb_pattern(fx), ll(fx)))
    wrong = sub(s, turb_lines(fx), '    %s %s;\n' % (turb_pattern(fx), up(fx)))
    return [div_arm('turb_regex', fx, right, wrong)]


def b_div_regex_turb_literal(fx, base):
    """the closure pattern, then a literal div(phi,k), which wins for k alone. Wrong: the second field upwind too"""
    s = schemes(fx)
    right = sub(s, turb_lines(fx), '    %s %s;\n    div(phi,k) %s;\n' % (turb_pattern(fx), ll(fx), up(fx)))
    wrong = sub(s, turb_lines(fx), '    %s %s;\n    div(phi,k) %s;\n' % (turb_pattern(fx), up(fx), up(fx)))
    return [div_arm('turb_regexLiteral', fx, right, wrong)]


def b_div_literal_first(fx, base):
    """the literal div(phi,k) first, the closure pattern after it: the literal still wins for k. Wrong: k under the
    pattern, as a lookup taking the last statement written would"""
    s = schemes(fx)
    right = sub(s, turb_lines(fx), '    div(phi,k) %s;\n    %s %s;\n' % (up(fx), turb_pattern(fx), ll(fx)))
    wrong = sub(s, turb_lines(fx), '    div(phi,k) %s;\n    %s %s;\n' % (ll(fx), turb_pattern(fx), ll(fx)))
    return [div_arm('turb_literalFirst', fx, right, wrong)]


def b_div_two_regex(fx, base):
    """"div\\(phi,.*\\)" upwind, then the closure pattern limitedLinear 1: the later pattern is tried first and wins.
    Wrong: upwind"""
    s = schemes(fx)
    right = sub(s, turb_lines(fx), '    "div\\(phi,.*\\)" %s;\n    %s %s;\n' % (up(fx), turb_pattern(fx), ll(fx)))
    wrong = sub(s, turb_lines(fx), '    "div\\(phi,.*\\)" %s;\n    %s %s;\n' % (up(fx), turb_pattern(fx), up(fx)))
    return [div_arm('turb_twoRegex', fx, right, wrong)]


def b_div_regex_subst(fx, base):
    """the closure pattern's value written `$turbDiv`, an entry of the block. Wrong: upwind"""
    s = schemes(fx)
    right = sub(s, turb_lines(fx), '    turbDiv %s;\n    %s $turbDiv;\n' % (ll(fx), turb_pattern(fx)))
    wrong = sub(s, turb_lines(fx), '    turbDiv %s;\n    %s $turbDiv;\n' % (up(fx), turb_pattern(fx)))
    return [div_arm('turb_regexSubst', fx, right, wrong)]


GRAD = 'gradSchemes { default Gauss linear; }'


def grad_arm(name, fx, right, wrong):
    s = schemes(fx)
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': sub(s, GRAD, 'gradSchemes\n{\n%s}' % right)}
    a['wrong_system'] = {'fvSchemes': sub(s, GRAD, 'gradSchemes\n{\n%s}' % wrong)}
    return a


LIM = 'cellLimited Gauss linear 1'


def b_grad_quoted_u(fx, base):
    """"grad(U)" cellLimited beside `default Gauss linear`: found by its text. Wrong: no grad(U) entry"""
    return [grad_arm('gradU_quoted', fx, '    default Gauss linear;\n    "grad(U)" %s;\n' % LIM,
                     '    default Gauss linear;\n')]


def b_grad_regex_u(fx, base):
    """"grad\\(U\\)" cellLimited beside `default Gauss linear`. Wrong: no grad(U) entry"""
    return [grad_arm('gradU_regex', fx, '    default Gauss linear;\n    "grad\\(U\\)" %s;\n' % LIM,
                     '    default Gauss linear;\n')]


def b_grad_regex_literal(fx, base):
    """a cellLimited pattern for U and the closure fields, then a literal grad(U) Gauss linear, which wins for U.
    Wrong: the pattern for U too"""
    pat = '"grad\\((U|k|%s)\\)"' % second(fx)
    return [grad_arm('grad_regexLiteral', fx,
                     '    default Gauss linear;\n    %s %s;\n    grad(U) Gauss linear;\n' % (pat, LIM),
                     '    default Gauss linear;\n    %s %s;\n' % (pat, LIM))]


def b_grad_two_regex(fx, base):
    """"grad\\(.*\\)" Gauss linear, then "grad\\((U|k)\\)" cellLimited, which wins for U and k. Wrong: the first
    pattern for both"""
    return [grad_arm('grad_twoRegex', fx,
                     '    default Gauss linear;\n    "grad\\(.*\\)" Gauss linear;\n    "grad\\((U|k)\\)" %s;\n'
                     % LIM,
                     '    default Gauss linear;\n    "grad\\(.*\\)" Gauss linear;\n')]


def b_grad_regex_none(fx, base):
    """`default none` with "grad\\(.*\\)" Gauss linear and "grad\\(U\\)" cellLimited after it: every gradient has an
    entry, and OpenFOAM runs. Wrong: the grad(U) entry left out"""
    return [grad_arm('grad_regexNone', fx,
                     '    default none;\n    "grad\\(.*\\)" Gauss linear;\n    "grad\\(U\\)" %s;\n' % LIM,
                     '    default none;\n    "grad\\(.*\\)" Gauss linear;\n')]


def b_recon_quoted(fx, base):
    """rhoCentralFoam's three reconstruct entries quoted beside `default linear`: found by their text. Wrong: linear"""
    s = schemes(fx)
    old = '    reconstruct(rho) vanLeer;\n    reconstruct(U) vanLeerV;\n    reconstruct(T) vanLeer;\n'
    right = sub(s, old, '    "reconstruct(rho)" vanLeer;\n    "reconstruct(U)" vanLeerV;\n    "reconstruct(T)" vanLeer;\n')
    wrong = sub(s, old, '    "reconstruct(rho)" linear;\n    "reconstruct(U)" linear;\n    "reconstruct(T)" linear;\n')
    a = rows.arm('recon_quoted', 'U', None, [], [])
    a['system'] = {'fvSchemes': right}
    a['wrong_system'] = {'fvSchemes': wrong}
    return [a]


def arm(name, right, wrong):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': right}
    a['wrong_system'] = {'fvSchemes': wrong}
    return a


def b_div_default_u(fx, base):
    """the momentum entry left out, the block's default gives it. Wrong: the default upwind"""
    key, val = momentum(fx)
    s = sub(schemes(fx), '    %s %s;\n' % (key, val), '')
    return [arm('U_default', sub(s, 'default none;', 'default %s;' % val),
                sub(s, 'default none;', 'default %s;' % upwind_u(val)))]


def b_div_default_turb(fx, base):
    """the closure entries left out, a default limitedLinear 1 gives them. Wrong: the default upwind"""
    s = sub(schemes(fx), turb_lines(fx), '')
    return [arm('turb_default', sub(s, 'default none;', 'default %s;' % ll(fx)),
                sub(s, 'default none;', 'default %s;' % up(fx)))]


def b_div_quoted_turb(fx, base):
    """the closure keys quoted, limitedLinear 1. Wrong: upwind"""
    q = '    "div(phi,k)" %s;\n    "div(phi,%s)" %s;\n'
    s = schemes(fx)
    return [arm('turb_quoted', sub(s, turb_lines(fx), q % (ll(fx), second(fx), ll(fx))),
                sub(s, turb_lines(fx), q % (up(fx), second(fx), up(fx))))]


LAP = 'laplacianSchemes { default Gauss linear corrected; }'


def lap_wrong(fx):
    """the wrong form's laplacian and the mesh it shows on: uncorrected on the skew mesh; for interFoam, whose loops are
    held on the orthogonal mesh, the diffusivity interpolated harmonic"""
    if fx['fluid'] == 'twoPhase':
        return 'Gauss harmonic corrected', {}
    return 'Gauss linear uncorrected', {'geometry': 'skew'}


def b_lap_quoted_default(fx, base):
    """laplacianSchemes' default written "default", found by its text. Wrong: lap_wrong's"""
    s = schemes(fx)
    w, extra = lap_wrong(fx)
    return [arm('lap_quotedDefault', sub(s, LAP, 'laplacianSchemes { "default" Gauss linear corrected; }'),
                sub(s, LAP, 'laplacianSchemes { "default" %s; }' % w))], extra


def b_lap_regex_none(fx, base):
    """laplacianSchemes `default none` and one pattern for every laplacian. Wrong: the pattern lap_wrong's"""
    s = schemes(fx)
    w, extra = lap_wrong(fx)
    return [arm('lap_regexNone',
                sub(s, LAP, 'laplacianSchemes { default none; "laplacian\\(.*\\)" Gauss linear corrected; }'),
                sub(s, LAP, 'laplacianSchemes { default none; "laplacian\\(.*\\)" %s; }' % w))], extra


def b_sngrad_quoted(fx, base):
    """snGradSchemes default uncorrected beside a quoted "snGrad(U)" corrected (skew mesh). Wrong: snGrad(U) uncorrected"""
    s = schemes(fx)
    old = 'snGradSchemes { default corrected; }'
    return [arm('snGrad_quoted', sub(s, old, 'snGradSchemes { default uncorrected; "snGrad(U)" corrected; }'),
                sub(s, old, 'snGradSchemes { default uncorrected; "snGrad(U)" uncorrected; }'))], {'geometry': 'skew'}


INTERP = 'interpolationSchemes\n{\n    default linear;\n}'


def refusal(name, right, said):
    """a refusal arm: brae must stop at start-up and its log match `said`"""
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': right}
    a['refused'] = said
    return a


def interp(fx, body):
    return sub(schemes(fx), INTERP, 'interpolationSchemes\n{\n%s}' % body)


def b_interp_quoted_default(fx, base):
    """interpolationSchemes' default written "default", cubic: found by its text. OpenFOAM against the same file
    written linear: 4.8e-03 simpleFoam, 1.6e-03 pimpleFoam, 2.1e-04 rhoSimpleFoam. Refused by name"""
    return [refusal('interp_quotedDefault', interp(fx, '    "default" cubic;\n'),
                    r'interpolationSchemes `"default" cubic`')]


def b_interp_regex_all(fx, base):
    """`default linear` and the pattern ".*" cubic, which answers every name. OpenFOAM's response as
    interpQuotedDefault's. Refused by name"""
    return [refusal('interp_regexAll', interp(fx, '    default linear;\n    ".*" cubic;\n'),
                    r'interpolationSchemes `"\.\*" cubic`')]


def b_interp_regex_flux(fx, base):
    """`default linear` and "flux\\(HbyA\\)" cubic, which fvc::flux(HbyA) takes. OpenFOAM against the same file written
    linear: 1.5e-03 simpleFoam, 2.2e-03 pimpleFoam, 8.6e-05 rhoSimpleFoam. Refused by name"""
    return [refusal('interp_regexFlux', interp(fx, '    default linear;\n    "flux\\(HbyA\\)" cubic;\n'),
                    r'interpolationSchemes `"flux\\\(HbyA\\\)" cubic`')]


def b_interp_named_flux(fx, base):
    """`default linear` and flux(HbyA) cubic: OpenFOAM's response as interpRegexFlux's. Refused by name"""
    return [refusal('interp_namedFlux', interp(fx, '    default linear;\n    flux(HbyA) cubic;\n'),
                    r'interpolationSchemes `flux\(HbyA\) cubic`')]


def b_interp_unreached(fx, base):
    """interpolate(HbyA) cubic beside `default linear`: a name the solver never looks up (it takes flux(HbyA)), so
    OpenFOAM runs it as linear. Wrong: the entry taken for flux(HbyA)"""
    return [arm('interp_unreached', interp(fx, '    default linear;\n    interpolate(HbyA) cubic;\n'),
                interp(fx, '    default linear;\n    flux(HbyA) cubic;\n'))]


def b_interp_unreached_regex(fx, base):
    """the pattern "interpolate\\(HbyA\\)" cubic beside `default linear`: it matches no name the solver looks up. Wrong:
    the pattern "flux\\(HbyA\\)" cubic"""
    return [arm('interp_unreachedRegex', interp(fx, '    default linear;\n    "interpolate\\(HbyA\\)" cubic;\n'),
                interp(fx, '    default linear;\n    "flux\\(HbyA\\)" cubic;\n'))]


def interp_said(key):
    import re
    return r'interpolationSchemes `%s cubic` answers' % re.escape(key)


def b_interp_rau(fx, base):
    """interpolate((1|A(U))) cubic, the face rAU of pimpleFoam's ddtCorr term (pEqn.H:7). OpenFOAM against the same file
    without it: U 3.6e-06. Refused by name"""
    key = 'interpolate((1|A(U)))'
    return [refusal('interp_rAU', interp(fx, '    default linear;\n    %s cubic;\n' % key), interp_said(key))]


def b_interp_rho(fx, base):
    """interpolate(rho) cubic, the face density of rhoSimpleFoam's phiHbyA (pEqn.H:8). OpenFOAM against the same file
    without it: U 1.0e-03. Refused by name"""
    key = 'interpolate(rho)'
    return [refusal('interp_rho', interp(fx, '    default linear;\n    %s cubic;\n' % key), interp_said(key))]


def b_interp_consistent(fx, base):
    """the SIMPLEC flux's interpolate(rAtU - rAU) cubic, by the name OpenFOAM gives it (pEqn.H:14). OpenFOAM against the
    same file without it: U 2.9e-03. Refused by name"""
    key = 'interpolate(((1|((1|(1|A(U)))-H(1)))-(1|A(U))))'
    return [refusal('interp_consistent', interp(fx, '    default linear;\n    %s cubic;\n' % key), interp_said(key))]


def b_interp_ddtcorr(fx, base):
    """the pattern "dotInterpolate\\(S,.*\\)" cubic, which ddtCorr's dotInterpolate(S,U_0) takes (EulerDdtScheme.C:562).
    OpenFOAM against the same file without it: U 2.5e-03. Refused by name"""
    key = '"dotInterpolate\\(S,.*\\)"'
    return [refusal('interp_ddtCorr', interp(fx, '    default linear;\n    %s cubic;\n' % key), interp_said(key))]


def b_interp_des(fx, base):
    """kOmegaSSTDDES under DEShybrid with interpolate(DEShybrid:Factor) cubic, the blending factor's face value
    (DEShybrid.H:334). OpenFOAM against the same file without it: U 1.2e-02. Refused by name"""
    key = 'interpolate(DEShybrid:Factor)'
    s = sub(interp(fx, '    default linear;\n    %s cubic;\n' % key), 'div(phi,U) Gauss linearUpwind grad(U);',
            'div(phi,U) Gauss DEShybrid linear linearUpwind grad(U) delta 0.65 1 0.028 0 1 1;')
    a = refusal('interp_desFactor', s, interp_said(key))
    a['constant'] = {'turbulenceProperties': DDES}
    return [a], {'libs': ['turbulenceModelSchemes']}


SNGRAD = 'snGradSchemes { default corrected; }'


def b_sngrad_p_regex(fx, base):
    """snGradSchemes default corrected beside "snGrad\\(p\\)" uncorrected, which the SIMPLEC flux's fvc::snGrad(p) takes
    (skew mesh). Wrong: the pattern corrected"""
    s = schemes(fx)
    return [arm('snGradP_regex', sub(s, SNGRAD, 'snGradSchemes { default corrected; "snGrad\\(p\\)" uncorrected; }'),
                sub(s, SNGRAD, 'snGradSchemes { default corrected; "snGrad\\(p\\)" corrected; }'))], {'geometry': 'skew'}


def b_sngrad_p_literal(fx, base):
    """snGradSchemes default corrected beside snGrad(p) uncorrected (skew mesh). Wrong: snGrad(p) corrected"""
    s = schemes(fx)
    return [arm('snGradP_literal', sub(s, SNGRAD, 'snGradSchemes { default corrected; snGrad(p) uncorrected; }'),
                sub(s, SNGRAD, 'snGradSchemes { default corrected; snGrad(p) corrected; }'))], {'geometry': 'skew'}


DDES = (fixtures.header('dictionary', 'turbulenceProperties')
        + 'simulationType LES;\nLES { LESModel kOmegaSSTDDES; turbulence on; printCoeffs off; delta cubeRootVol;\n'
        '    cubeRootVolCoeffs { deltaCoeff 1; } }\n')


def des_arm(name, right, wrong):
    a = arm(name, right, wrong)
    a['constant'] = {'turbulenceProperties': DDES}
    return a


def b_des_div_regex(fx, base):
    """kOmegaSSTDDES with one pattern for k and omega, limitedLinear 1. Wrong: upwind"""
    s = schemes(fx)
    return [des_arm('des_turbRegex', sub(s, turb_lines(fx), '    %s %s;\n' % (turb_pattern(fx), ll(fx))),
                    sub(s, turb_lines(fx), '    %s %s;\n' % (turb_pattern(fx), up(fx))))]


def b_des_div_default(fx, base):
    """kOmegaSSTDDES with the closure entries left out and a default limitedLinear 1. Wrong: the default upwind"""
    s = sub(schemes(fx), turb_lines(fx), '')
    return [des_arm('des_turbDefault', sub(s, 'default none;', 'default %s;' % ll(fx)),
                    sub(s, 'default none;', 'default %s;' % up(fx)))]


MDLIMITED = 'gradSchemes { default Gauss linear; limited cellMDLimited Gauss linear 1; }'
MD_SAID = r'limited resolves to `cellMDLimited Gauss linear 1`'


def b_turb_default_lu_md(fx, base):
    """the closure entries left out and a default linearUpwind naming `limited`, a cellMDLimited entry this driver does
    not compute. OpenFOAM against `limited Gauss linear`: 1.0e-02 simpleFoam, 2.6e-03 pimpleFoam, 6.9e-03 rhoSimpleFoam.
    Refused by name, as the literal and pattern forms are"""
    s = sub(sub(schemes(fx), turb_lines(fx), ''), GRAD, MDLIMITED)
    return [refusal('turb_defaultLUmd', sub(s, 'default none;', 'default %sGauss linearUpwind limited;' % bounded(fx)),
                    MD_SAID)]


def b_div_default_lu_md(fx, base):
    """the momentum entry left out and a default linearUpwind naming `limited`, a cellMDLimited entry. Refused by name"""
    key, val = momentum(fx)
    s = sub(sub(schemes(fx), '    %s %s;\n' % (key, val), ''), GRAD, MDLIMITED)
    return [refusal('U_defaultLUmd', sub(s, 'default none;', 'default %s;' % sub(val, 'grad(U)', 'limited')), MD_SAID)]


STRESS_INTER = 'div(((rho*nuEff)*dev2(T(grad(U)))))'


def regex_all(key):
    """key as a pattern matching only itself"""
    import re
    return '"%s"' % re.escape(key).replace('\\,', ',')


def b_inter_stress_regex(fx, base):
    """interFoam's explicit stress given by its pattern, Gauss cubic, beside `default Gauss linear`. OpenFOAM against the
    pattern written Gauss linear: 5.5e-05. Refused by name"""
    s = sub(schemes(fx), 'default none;', 'default Gauss linear;')
    right = sub(s, '%s Gauss linear;' % STRESS_INTER, '%s Gauss cubic;' % regex_all(STRESS_INTER))
    return [refusal('stress_regex', right, r'viscous stress.s explicit half, `div\(\(\(rho\*nuEff\)\*dev2\(T\(grad\(U\)\)\)'
                                           r'\)\)`, the scheme `Gauss cubic`')]


def b_inter_stress_regex_none(fx, base):
    """interFoam's explicit stress given by its pattern alone, Gauss linear, under `default none`. Wrong: the pattern
    Gauss cubic"""
    s = schemes(fx)
    return [arm('stress_regexNone', sub(s, '%s Gauss linear;' % STRESS_INTER, '%s Gauss linear;' % regex_all(STRESS_INTER)),
                sub(s, '%s Gauss linear;' % STRESS_INTER, '%s Gauss cubic;' % regex_all(STRESS_INTER)))]


def stress_key(fx):
    return 'div(((rho*nuEff)*dev2(T(grad(U)))))' if fx['fluid'] == 'compressible' else 'div((nuEff*dev2(T(grad(U)))))'


STRESS_SAID = r'to `Gauss cubic` \(%s\)\. This driver forms the explicit viscous stress `Gauss linear`'


def b_stress_cubic(fx, base):
    """the explicit stress Gauss cubic: by its name, by a pattern, and by `default` with no entry of its own. OpenFOAM
    against Gauss linear: 5.8e-05 simpleFoam, 5.0e-05 pimpleFoam, 2.5e-06 rhoSimpleFoam. Refused by name"""
    import re
    key = stress_key(fx)
    s = schemes(fx)
    line = '    %s Gauss linear;\n' % key
    pat = regex_all(key)
    return [refusal('stress_cubic', sub(s, line, '    %s Gauss cubic;\n' % key), STRESS_SAID % re.escape(key)),
            refusal('stress_regexCubic', sub(s, line, '    %s Gauss cubic;\n' % pat), STRESS_SAID % re.escape(pat)),
            refusal('stress_defaultCubic', sub(sub(s, line, ''), 'default none;', 'default Gauss cubic;'),
                    STRESS_SAID % 'default')]


WALLDIST = 'wallDist { method meshWave; }'


def b_walldist_quoted(fx, base):
    """wallDist's method keyword quoted, "method" meshWave: found by its text (a LITERAL search, patchDistMethod.C:67-76),
    on the skew mesh. Wrong: "method" exactDistance"""
    s = schemes(fx)
    return [arm('wallDist_quoted', sub(s, WALLDIST, 'wallDist { "method" meshWave; }'),
                sub(s, WALLDIST, 'wallDist { "method" exactDistance; }'))], {'geometry': 'skew'}


MAXDIVS = ['div(sigma) Gauss linear', 'div((nu*dev2(T(grad(U))))) Gauss linear', 'div((nuM*grad(U))) Gauss linear']


def maxwell_extra(fx):
    zero = '(0 0 0 0 0 0)'
    grad0 = 'type zeroGradient;'
    sigma = dict(cls='volSymmTensorField', dims='[0 2 -2 0 0 0 0]', internal='uniform ' + zero, patches={
        'inlet': 'type fixedValue; value uniform %s;' % zero, 'outlet': grad0, 'top': grad0, 'bottom': grad0,
        'frontAndBack': 'type empty;'})
    tight = rows_norm.SMOOTH + ' ' + fixtures.TIGHT
    v = rows_norm.add_entries(fixtures.solution(fx, None), [('sigma', tight), ('sigmaFinal', tight)])
    return {'constant': {'turbulenceProperties': fixtures.header('dictionary', 'turbulenceProperties') + rows_norm.MAXWELL},
            'fields': {'sigma': sigma}, 'system': {'fvSolution': v}}


def maxwell(fx, sigma_line, others=None):
    return rows_norm.with_divs(fx, ([sigma_line] if sigma_line else []) + list(MAXDIVS if others is None else others))


def b_sigma_regex(fx, base):
    """Maxwell's div(phi,sigma) Gauss vanAlbada as the pattern "div\\(phi,sigma\\)" (Maxwell.C:227). OpenFOAM against
    the pattern upwind: sigma 2.2e-02. Wrong: the pattern upwind"""
    return [arm('sigma_regex', maxwell(fx, '"div\\(phi,sigma\\)" Gauss vanAlbada'),
                maxwell(fx, '"div\\(phi,sigma\\)" Gauss upwind'))], maxwell_extra(fx)


def b_sigma_default(fx, base):
    """no div(phi,sigma) entry, divSchemes `default Gauss vanAlbada`. OpenFOAM against the default upwind: sigma
    2.2e-02. Wrong: the default upwind"""
    s = maxwell(fx, None)
    return [arm('sigma_default', sub(s, 'default none;', 'default Gauss vanAlbada;'),
                sub(s, 'default none;', 'default Gauss upwind;'))], maxwell_extra(fx)


def b_sigma_linear(fx, base):
    """div(phi,sigma) Gauss linear, which the driver would run upwind. OpenFOAM against upwind: sigma 3.0e-02. Refused
    by name"""
    return [refusal('sigma_linear', maxwell(fx, 'div(phi,sigma) Gauss linear'),
                    r"div\(phi,sigma\) scheme 'linear' is not implemented")], maxwell_extra(fx)


def b_maxwell_div_cubic(fx, base):
    """Maxwell's div(sigma) and div((nuM*grad(U))) Gauss cubic (Maxwell.C:157-161). OpenFOAM against Gauss linear:
    sigma 2.6e-03 and p 7.2e-03. Refused by name"""
    import re
    sl = 'div(phi,sigma) Gauss vanAlbada'
    out = []
    for name, key in (('divSigma_cubic', 'div(sigma)'), ('divNuM_cubic', 'div((nuM*grad(U)))')):
        o = [x.replace('%s Gauss linear' % key, '%s Gauss cubic' % key) for x in MAXDIVS]
        out.append(refusal(name, maxwell(fx, sl, o), STRESS_SAID % re.escape(key)))
    return out, maxwell_extra(fx)


def unreached(name, fx, key):
    return [arm(name, interp(fx, '    default linear;\n    %s cubic;\n' % key),
                interp(fx, '    default linear;\n    flux(HbyA) cubic;\n'))]


def b_interp_u_static(fx, base):
    """interpolate(U) cubic on a static mesh, where pimpleFoam builds no Uf (createUfIfPresent.H:38). OpenFOAM against
    the wrong form: U 2.2e-03. Wrong: flux(HbyA) cubic"""
    return unreached('interp_UStatic', fx, 'interpolate(U)')


def b_interp_backward_euler(fx, base):
    """backward's ddtCorr name cubic under Euler, which names only dotInterpolate(S,U_0) (EulerDdtScheme.C:562). Wrong:
    flux(HbyA) cubic"""
    return unreached('interp_backwardEuler', fx, 'dotInterpolate(S,((2*U_0)-(0.5*U_0_0)))')


def b_interp_des_unused(fx, base):
    """interpolate(DEShybrid:Factor) cubic with no DEShybrid scheme. Wrong: flux(HbyA) cubic"""
    return unreached('interp_DESUnused', fx, 'interpolate(DEShybrid:Factor)')


def b_interp_psi_subsonic(fx, base):
    """interpolate(thermo:psi) cubic under `transonic no` (rhoSimpleFoam pEqn.H:14). OpenFOAM against the wrong form:
    U 8.6e-05. Wrong: flux(HbyA) cubic"""
    return unreached('interp_psiSubsonic', fx, 'interpolate(thermo:psi)')


def b_interp_consistent_off(fx, base):
    """the SIMPLEC name interpolate(rho*(rAtU - rAU)) cubic under `consistent no` (rhoSimpleFoam.C:78). Wrong:
    flux(HbyA) cubic"""
    return unreached('interp_consistentOff', fx, 'interpolate((rho*((1|((1|(1|A(U)))-H(1)))-(1|A(U)))))')


def ddt(s, scheme):
    return sub(s, 'ddtSchemes { default Euler; }', 'ddtSchemes { default %s; }' % scheme)


def interp_body(s, body):
    return sub(s, INTERP, 'interpolationSchemes\n{\n%s}' % body)


def cubic(s, key):
    return interp_body(s, '    default linear;\n    %s cubic;\n' % key)


U0 = 'dotInterpolate(S,U_0)'
U0_REGEX = '"dotInterpolate\\(S,U_0\\)"'


def b_interp_ddtcorr_coeff(fx, base):
    """ddtCorr's coupling coefficient interpolates U_0 under every ddt scheme (ddtScheme.C:322), cubic under backward
    and CrankNicolson 0.9 by a pattern, and under backward by name. OpenFOAM against the pattern linear: p 3.7e-04
    backward, 4.3e-04 CrankNicolson; the name against no entry: p 3.7e-04. Refused by name"""
    bw = ddt(schemes(fx), 'backward')
    cn = ddt(schemes(fx), 'CrankNicolson 0.9')
    return [refusal('ddtCorrCoeff_backwardRegex', cubic(bw, U0_REGEX), interp_said(U0_REGEX)),
            refusal('ddtCorrCoeff_cnRegex', cubic(cn, U0_REGEX), interp_said(U0_REGEX)),
            refusal('ddtCorrCoeff_backwardLiteral', cubic(bw, U0), interp_said(U0))]


BACKWARD_NAME = 'dotInterpolate(S,((2*U_0)-(0.5*U_0_0)))'
CN09_NAME = 'dotInterpolate(S,(((1.9|deltaT)*U_0)+(0.9*ddtCorrDdt0(U))))'


def b_interp_ddtcorr_names(fx, base):
    """ddtCorr's interpolation of U's old times under backward and CrankNicolson 0.9 at a fixed step, by name
    (backwardDdtScheme.C:767, CrankNicolsonDdtScheme.C:1312). OpenFOAM against no entry: p 2.9e-03 backward, 3.6e-03
    CrankNicolson. Refused by name"""
    return [refusal('ddtCorrNames_backward', cubic(ddt(schemes(fx), 'backward'), BACKWARD_NAME),
                    interp_said(BACKWARD_NAME)),
            refusal('ddtCorrNames_cn', cubic(ddt(schemes(fx), 'CrankNicolson 0.9'), CN09_NAME), interp_said(CN09_NAME))]


CN05_REGEX = '"dotInterpolate\\(S,.*0\\.5\\*ddtCorrDdt0.*"'
CN1_REGEX = '"dotInterpolate\\(S,.*\\+ddtCorrDdt0\\(U\\)\\)\\)"'


def b_interp_ddtcorr_cn(fx, base):
    """CrankNicolson 0.5 and 1, whose ddtCorr names carry their psi (CrankNicolsonDdtScheme.C:188-254), each with a
    pattern for its own name cubic. OpenFOAM against the pattern linear: p 2.8e-03 psi 0.5, 3.8e-03 psi 1. Refused by
    name"""
    return [refusal('ddtCorrCN_psi05', cubic(ddt(schemes(fx), 'CrankNicolson 0.5'), CN05_REGEX),
                    interp_said(CN05_REGEX)),
            refusal('ddtCorrCN_psi1', cubic(ddt(schemes(fx), 'CrankNicolson 1'), CN1_REGEX), interp_said(CN1_REGEX))]


ADJUST_REGEX = '"dotInterpolate\\(S,\\(\\([0-9]\\.[0-9]+\\*U_0\\).*"'


def adjust_control(fx):
    """the fixture's controlDict under adjustTimeStep at maxCo 2, which the step grows to by 1.2 a step from the
    fixture's Courant number of 0.8 (setDeltaT.H), written at its end time"""
    dt = fixtures.time_step(fx)
    c = fixtures.control_dict(fx, 20, [20], dt)
    c = sub(c, 'adjustTimeStep no;', 'adjustTimeStep yes;\nmaxCo 2;\nmaxDeltaT 1;')
    return sub(c, 'writeControl timeStep;\nwriteInterval 20;',
               'writeControl adjustableRunTime;\nwriteInterval %.10g;' % (20 * dt))


def b_interp_ddtcorr_adjust(fx, base):
    """backward under adjustTimeStep, whose ddtCorr coefficients follow the step (backwardDdtScheme.C:749-751), with a
    pattern for the names of a step that changed cubic. OpenFOAM against the pattern linear: p 5.9e-05. Refused by name"""
    a = refusal('ddtCorrAdjust_backward', cubic(ddt(schemes(fx), 'backward'), ADJUST_REGEX),
                r'interpolationSchemes `%s cubic` may answer one of ddtCorr' % re_escape(ADJUST_REGEX))
    a['system']['controlDict'] = adjust_control(fx)
    return [a]


def re_escape(key):
    import re
    return re.escape(key)


def pimple_with(fx, setting):
    v = fixtures.solution(fx, None)
    return sub(v, 'PIMPLE { nOuterCorrectors 1;', 'PIMPLE { %s nOuterCorrectors 1;' % setting)


def b_interp_ddtcorr_any(fx, base):
    """`ddtCorr any`, which Switch reads as on (Switch.C:46-51), with dotInterpolate(S,U_0) cubic. OpenFOAM against no
    entry: p 1.5e-03. Refused by name"""
    a = refusal('ddtCorrAny_coeff', cubic(schemes(fx), U0), interp_said(U0))
    a['system']['fvSolution'] = pimple_with(fx, 'ddtCorr any;')
    return [a]


def b_interp_ddtcorr_off(fx, base):
    """`ddtCorr no` with interpolate((1|A(U))) and dotInterpolate(S,U_0) cubic: names pEqn.H:5-8 never reaches, so run.
    Wrong: flux(HbyA) cubic"""
    right = interp(fx, '    default linear;\n    interpolate((1|A(U))) cubic;\n    dotInterpolate(S,U_0) cubic;\n')
    wrong = interp(fx, '    default linear;\n    flux(HbyA) cubic;\n')
    return [arm('interp_ddtCorrOff', right, wrong)], {'system': {'fvSolution': pimple_with(fx, 'ddtCorr no;')}}


def b_interp_rho_rau_consistent(fx, base):
    """rhoSimpleFoam under `consistent yes`, which takes pcEqn.H and never interpolates rho*rAU (rhoSimpleFoam.C:78-84),
    with interpolate((rho*(1|A(U)))) cubic: run. Wrong: flux(HbyA) cubic"""
    v = sub(fixtures.solution(fx, None), 'consistent no;', 'consistent yes;')
    return [arm('interp_rhoRAUConsistent', interp(fx, '    default linear;\n    interpolate((rho*(1|A(U)))) cubic;\n'),
                interp(fx, '    default linear;\n    flux(HbyA) cubic;\n'))], {'system': {'fvSolution': v}}


def b_stress_second_block(fx, base):
    """the explicit stress Gauss cubic in a second divSchemes block, which OpenFOAM merges over the first (entry.C:42,
    entryIO.C:348-351). OpenFOAM against Gauss linear there: p 5.8e-05 simpleFoam, p 5.0e-05 pimpleFoam, U 2.5e-06
    rhoSimpleFoam. Refused by name"""
    import re
    key = stress_key(fx)
    return [refusal('stress_secondBlock', fixtures.schemes(fx, 'divSchemes { %s Gauss cubic; }\n' % key),
                    STRESS_SAID % re.escape(key))]


DES_U = 'div(phi,U) Gauss DEShybrid linear linearUpwind grad(U) delta 0.65 1 0.028 0 1 1;'


def b_des_second_block(fx, base):
    """kOmegaSSTDDES with its DEShybrid div(phi,U) in a second divSchemes block and interpolate(DEShybrid:Factor) cubic.
    OpenFOAM against the same file without the factor's entry: p 1.4e-03. Refused by name"""
    key = 'interpolate(DEShybrid:Factor)'
    a = refusal('des_secondBlock', cubic(schemes(fx), key) + 'divSchemes { %s }\n' % DES_U, interp_said(key))
    a['constant'] = {'turbulenceProperties': DDES}
    return [a], {'libs': ['turbulenceModelSchemes']}


DDT = 'ddtSchemes { default Euler; }'


def b_ddt_second_block_default(fx, base):
    """a second ddtSchemes block naming default backward, which OpenFOAM merges over the first (entry.C:42,
    entryIO.C:348-351). OpenFOAM against the first block alone: p 8.0e-04. Wrong: Euler"""
    s = schemes(fx)
    return [arm('ddt_secondBlockDefault', s + 'ddtSchemes { default backward; }\n', s)]


def b_ddt_second_block_named(fx, base):
    """ddt(U) backward in a second ddtSchemes block beside the default Euler. OpenFOAM against Euler: p 8.0e-04.
    Refused by name, as the same entry in the first block is"""
    return [refusal('ddt_secondBlockNamed', schemes(fx) + 'ddtSchemes { ddt(U) backward; }\n',
                    r"fvSchemes ddtSchemes `ddt\(U\) backward`: a ddt term's own entry")]


def b_ddt_second_block_steady(fx, base):
    """a default Euler, which the closure's fvm::ddt takes on simpleFoam, then a second ddtSchemes block naming
    steadyState, which OpenFOAM merges over it. Wrong: Euler"""
    euler = sub(schemes(fx), 'ddtSchemes { default steadyState; }', 'ddtSchemes { default Euler; }')
    return [arm('ddt_secondBlockSteady', euler + 'ddtSchemes { default steadyState; }\n', euler)]


def b_ddt_comment(fx, base):
    """`// default backward;` above `default Euler;`: OpenFOAM runs Euler. OpenFOAM against backward: p 8.0e-04. Wrong:
    backward"""
    s = schemes(fx)
    return [arm('ddt_comment', sub(s, DDT, 'ddtSchemes\n{\n    // default backward;\n    default Euler;\n}'),
                sub(s, DDT, 'ddtSchemes { default backward; }'))]


def b_grad_second_block(fx, base):
    """a second gradSchemes block naming grad(U) leastSquares, which OpenFOAM merges over the first (skew mesh). OpenFOAM
    against the first block alone: p 8.9e-01 simpleFoam, p 9.9e-01 pimpleFoam. Wrong: Gauss linear"""
    s = schemes(fx)
    return [arm('grad_secondBlock', s + 'gradSchemes { grad(U) leastSquares; }\n', s)], {'geometry': 'skew'}


def b_des_overridden(fx, base):
    """kOmegaSSTDDES with a DEShybrid div(phi,U) that a second divSchemes block overrides with the fixture's entry, and
    interpolate(DEShybrid:Factor) cubic, which OpenFOAM then never reads. Wrong: flux(HbyA) cubic"""
    key, val = momentum(fx)
    line = '    %s %s;\n' % (key, val)
    second = 'divSchemes { %s }\n' % line.strip()
    right = sub(cubic(schemes(fx), 'interpolate(DEShybrid:Factor)'), line, '    %s\n' % DES_U) + second
    wrong = sub(cubic(schemes(fx), 'flux(HbyA)'), line, '    %s\n' % DES_U) + second
    return [des_arm('des_overridden', right, wrong)], {'libs': ['turbulenceModelSchemes']}


RAMP = ('ddtSchemes\n{\n    default CrankNicolson\n    ocCoeff\n    {\n        type scale;\n        scale linearRamp;\n'
        '        duration 0.04;\n        value 0.9;\n    };\n}')


def b_cn_ramp(fx, base):
    """CrankNicolson with a Function1 coefficient, a linear ramp to 0.9 (CrankNicolsonDdtScheme.C:317-322). OpenFOAM
    against CrankNicolson 1: p 1.7e-04. Refused by name"""
    return [refusal('cn_ramp', sub(schemes(fx), DDT, RAMP),
                    r'ddtSchemes\.default `CrankNicolson ocCoeff\.\.\.`: OpenFOAM reads a coefficient that is not a number')]


def cn_stop(name, scheme, pattern, what, fx):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSchemes': sub(schemes(fx), DDT, 'ddtSchemes { default %s; }' % scheme)}
    a['stop'] = (pattern, what)
    return a


def b_cn_bare(fx, base):
    """CrankNicolson with no coefficient, which OpenFOAM tries to read past the entry's end
    (CrankNicolsonDdtScheme.C:298)"""
    return [cn_stop('cn_bare', 'CrankNicolson', r'attempt to read beyond EOF', 'CrankNicolson without a coefficient', fx)]


def b_cn_range(fx, base):
    """CrankNicolson 1.5, outside [0, 1] (CrankNicolsonDdtScheme.C:303-309)"""
    return [cn_stop('cn_range', 'CrankNicolson 1.5', r'Off-centreing coefficient = 1\.5 should be >= 0 and <= 1',
                    'CrankNicolson psi outside [0, 1]', fx)]


def switch_arm(name, word, wrong, fx):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = {'fvSolution': pimple_with(fx, 'ddtCorr %s;' % word)}
    a['wrong_system'] = {'fvSolution': pimple_with(fx, 'ddtCorr %s;' % wrong)}
    return a


def b_ddtcorr_off_words(fx, base):
    """`ddtCorr none` and `ddtCorr f`, which Switch reads as off (Switch.C:87-137). OpenFOAM against ddtCorr on: p
    3.1e-03. Wrong: ddtCorr yes"""
    return [switch_arm('ddtCorr_none', 'none', 'yes', fx), switch_arm('ddtCorr_f', 'f', 'yes', fx)]


def b_ddtcorr_label(fx, base):
    """`ddtCorr 2`, a label Switch reads as on (Switch.C:233-236). Wrong: ddtCorr no"""
    return [switch_arm('ddtCorr_label', '2', 'no', fx)]


def b_nutilda_under_k(fx, base):
    """a div(phi,nuTilda) linearUpwind entry under kOmegaSST, which never looks it up. Wrong: k linearUpwind"""
    b = bounded(fx)
    s = schemes(fx)
    k = '    div(phi,k) %sGauss upwind;\n' % b
    right = sub(s, k, k + '    div(phi,nuTilda) %sGauss linearUpwind grad(nuTilda);\n' % b)
    wrong = sub(s, k, '    div(phi,k) %sGauss linearUpwind grad(k);\n' % b)
    return [arm('nuTilda_underK', right, wrong)]


def b_k_under_sa(fx, base):
    """Spalart-Allmaras with div(phi,k) linearUpwind, an entry no equation of the model reads. Wrong: nuTilda
    linearUpwind"""
    extra = rows_norm.sa_extra(fx)
    s = extra['system']['fvSchemes']
    k = '    div(phi,k) bounded Gauss upwind;\n'
    nt = '    div(phi,nuTilda) bounded Gauss upwind;\n'
    right = sub(s, k, '    div(phi,k) bounded Gauss linearUpwind grad(k);\n')
    wrong = sub(s, nt, '    div(phi,nuTilda) bounded Gauss linearUpwind grad(nuTilda);\n')
    a = arm('k_underSA', right, wrong)
    a['system']['fvSolution'] = sub(fixtures.solution(fx, None), '"(U|k|omega|epsilon)(|Final)"',
                                    '"(U|k|omega|epsilon|nuTilda)(|Final)"')
    a['edits'] = list(rows_norm.SA_WALLS)
    return [a], extra


# each row on the solvers whose lookup missed its form, measured on the stack's base
INCOMP = 'simpleFoam pimpleFoam rhoSimpleFoam'
ALL4 = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam'

TYPES = {
    'schemeKey-divQuotedU': ('any', b_div_quoted_u, 'interFoam', False),
    'schemeKey-divRegexU': ('any', b_div_regex_u, ALL4, False),
    'schemeKey-divRegexUDefault': ('any', b_div_regex_u_default, ALL4, False),
    'schemeKey-divDefaultU': ('any', b_div_default_u, 'interFoam', False),
    'schemeKey-divRegexTurb': ('ras', b_div_regex_turb, INCOMP, False),
    'schemeKey-divRegexTurbLiteral': ('ras', b_div_regex_turb_literal, INCOMP, False),
    'schemeKey-divLiteralFirst': ('ras', b_div_literal_first, INCOMP, False),
    'schemeKey-divTwoRegex': ('ras', b_div_two_regex, INCOMP, False),
    'schemeKey-divRegexSubst': ('ras', b_div_regex_subst, INCOMP, False),
    'schemeKey-divDefaultTurb': ('ras', b_div_default_turb, ALL4, False),
    'schemeKey-divQuotedTurb': ('ras', b_div_quoted_turb, 'rhoCentralFoam', False),
    'schemeKey-gradQuotedU': ('ras', b_grad_quoted_u, INCOMP, False),
    'schemeKey-gradRegexU': ('ras', b_grad_regex_u, ALL4, False),
    'schemeKey-gradRegexLiteral': ('ras', b_grad_regex_literal, ALL4, False),
    'schemeKey-gradTwoRegex': ('ras', b_grad_two_regex, ALL4, False),
    'schemeKey-gradRegexNone': ('ras', b_grad_regex_none, INCOMP, False),
    'schemeKey-lapQuotedDefault': ('any', b_lap_quoted_default, 'interFoam rhoCentralFoam', False),
    'schemeKey-lapRegexNone': ('any', b_lap_regex_none, 'interFoam', False),
    'schemeKey-snGradQuoted': ('any', b_sngrad_quoted, 'rhoCentralFoam', False),
    'schemeKey-reconQuoted': ('any', b_recon_quoted, 'rhoCentralFoam', False),
    'schemeKey-interpQuotedDefault': ('any', b_interp_quoted_default, INCOMP, False),
    'schemeKey-interpRegexAll': ('any', b_interp_regex_all, INCOMP, False),
    'schemeKey-interpRegexFlux': ('any', b_interp_regex_flux, INCOMP, False),
    'schemeKey-interpNamedFlux': ('any', b_interp_named_flux, INCOMP, False),
    'schemeKey-interpUnreached': ('any', b_interp_unreached, INCOMP, False),
    'schemeKey-interpUnreachedRegex': ('any', b_interp_unreached_regex, INCOMP, False),
    'schemeKey-interpRAU': ('any', b_interp_rau, 'pimpleFoam', False),
    'schemeKey-interpRho': ('any', b_interp_rho, 'rhoSimpleFoam', False),
    'schemeKey-interpConsistent': ('any', b_interp_consistent, 'simpleFoam', False),
    'schemeKey-interpDdtCorr': ('any', b_interp_ddtcorr, 'pimpleFoam', False),
    'schemeKey-interpDESFactor': ('ras', b_interp_des, 'pimpleFoam', False),
    'schemeKey-snGradPRegex': ('any', b_sngrad_p_regex, 'simpleFoam', False),
    'schemeKey-snGradPLiteral': ('any', b_sngrad_p_literal, 'simpleFoam', False),
    'schemeKey-desDivRegex': ('ras', b_des_div_regex, 'pimpleFoam', False),
    'schemeKey-desDivDefault': ('ras', b_des_div_default, 'pimpleFoam', False),
    'schemeKey-turbDefaultLUmd': ('ras', b_turb_default_lu_md, INCOMP, False),
    'schemeKey-divDefaultLUmd': ('ras', b_div_default_lu_md, INCOMP, False),
    'schemeKey-stressRegex': ('any', b_inter_stress_regex, 'interFoam', False),
    'schemeKey-stressRegexNone': ('any', b_inter_stress_regex_none, 'interFoam', False),
    'schemeKey-stressCubic': ('any', b_stress_cubic, INCOMP, False),
    'schemeKey-wallDistQuoted': ('ras', b_walldist_quoted, INCOMP, False),
    'schemeKey-sigmaRegex': ('lam', b_sigma_regex, 'pimpleFoam', False),
    'schemeKey-sigmaDefault': ('lam', b_sigma_default, 'pimpleFoam', False),
    'schemeKey-sigmaLinear': ('lam', b_sigma_linear, 'pimpleFoam', False),
    'schemeKey-maxwellDivCubic': ('lam', b_maxwell_div_cubic, 'pimpleFoam', False),
    'schemeKey-interpUStatic': ('any', b_interp_u_static, 'pimpleFoam', False),
    'schemeKey-interpBackwardEuler': ('any', b_interp_backward_euler, 'pimpleFoam', False),
    'schemeKey-interpDESUnused': ('any', b_interp_des_unused, 'pimpleFoam', False),
    'schemeKey-interpPsiSubsonic': ('any', b_interp_psi_subsonic, 'rhoSimpleFoam', False),
    'schemeKey-interpConsistentOff': ('any', b_interp_consistent_off, 'rhoSimpleFoam', False),
    'schemeKey-interpDdtCorrCoeff': ('lam', b_interp_ddtcorr_coeff, 'pimpleFoam', False),
    'schemeKey-interpDdtCorrNames': ('lam', b_interp_ddtcorr_names, 'pimpleFoam', False),
    'schemeKey-interpDdtCorrCN': ('lam', b_interp_ddtcorr_cn, 'pimpleFoam', False),
    'schemeKey-interpDdtCorrAdjust': ('lam', b_interp_ddtcorr_adjust, 'pimpleFoam', False),
    'schemeKey-interpDdtCorrAny': ('lam', b_interp_ddtcorr_any, 'pimpleFoam', False),
    'schemeKey-interpDdtCorrOff': ('any', b_interp_ddtcorr_off, 'pimpleFoam', False),
    'schemeKey-interpRhoRAUConsistent': ('any', b_interp_rho_rau_consistent, 'rhoSimpleFoam', False),
    'schemeKey-stressSecondBlock': ('any', b_stress_second_block, INCOMP, False),
    'schemeKey-desSecondBlock': ('any', b_des_second_block, 'pimpleFoam', False),
    'schemeKey-ddtSecondBlockDefault': ('lam', b_ddt_second_block_default, 'pimpleFoam', False),
    'schemeKey-ddtSecondBlockNamed': ('lam', b_ddt_second_block_named, 'pimpleFoam', False),
    'schemeKey-ddtSecondBlockSteady': ('ras', b_ddt_second_block_steady, 'simpleFoam', False),
    'schemeKey-ddtComment': ('lam', b_ddt_comment, 'pimpleFoam', False),
    'schemeKey-gradSecondBlock': ('any', b_grad_second_block, 'simpleFoam', False),
    'schemeKey-gradSecondBlockLam': ('lam', b_grad_second_block, 'pimpleFoam', False),
    'schemeKey-desOverridden': ('ras', b_des_overridden, 'pimpleFoam', False),
    'schemeKey-cnRamp': ('lam', b_cn_ramp, 'pimpleFoam', False),
    'schemeKey-cnBare': ('lam', b_cn_bare, 'pimpleFoam', False),
    'schemeKey-cnRange': ('lam', b_cn_range, 'pimpleFoam', False),
    'schemeKey-ddtCorrOffWords': ('lam', b_ddtcorr_off_words, 'pimpleFoam', False),
    'schemeKey-ddtCorrLabel': ('lam', b_ddtcorr_label, 'pimpleFoam', False),
    'schemeKey-nuTildaUnderK': ('ras', b_nutilda_under_k, INCOMP, False),
    'schemeKey-kUnderSpalartAllmaras': ('ras', b_k_under_sa, 'simpleFoam pimpleFoam', False),
}
