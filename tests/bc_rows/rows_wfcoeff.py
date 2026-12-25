"""The wall functions' own coefficients (unit WFCOEFF): Cmu, kappa, E and omegaWallFunction's beta1 written ON THE PATCH,
the model dictionaries' kappa and E that OpenFOAM never reads, and the k-epsilon family's coefficients written flat in
RAS{}. One variant row per (solver, type, what), each arm the patch's non-default coefficients on ONE wall (the
channel's top) and the defaults on the other (the floor), its wrong form the defaults on both walls: the form a port runs
that takes one model-wide value for every wall. interFoam's fixture has one wall (the floor under the water): the
coefficients go on it. rows.py reads TYPES here (unit_types).

Every behaviour cited is OpenFOAM v2412's: src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/
(WF below), src/atmosphericModels/derivedFvPatchFields/wallFunctions/ (ATM below).

THE COEFFICIENTS. Every wall function reads its own Cmu, kappa and E from its patch dictionary, defaults 0.09, 0.41 and
9.8, and its yPlusLam from them (WF wallFunction/wallFunctionCoefficients/wallFunctionCoefficients.C:38-52, :73-78):
nutkWallFunction (nutkWallFunctionFvPatchScalarField.C:43), the nutU family (nutUWallFunctionFvPatchScalarField.C:46),
epsilonWallFunction (:192-195), omegaWallFunction (:191-193, and its beta1, default 0.075, :408, in omegaVis = 6 nuw/(beta1
y^2), :222), the atm ones through their bases (ATM atmOmegaWallFunctionFvPatchScalarField.C:58-60). The values here are
0.085, 0.40, 9.0 and 0.07. kappa and E move yPlusLam too: 11.53 at the defaults, 11.63 at kappa 0.40 and E 9.0.

E WHERE ONLY yPlusLam READS IT. omegaWallFunction under stepwise, epsilonWallFunction under lowReCorrection and
kLowReWallFunction read E only through yPlusLam, the switch between their viscous and log forms. Those arms run the
viscous fixture of rows_wfvar (VISCOSITY: every wall face's k-based y+ between 1.3 and 7.5) with E 1.29, which puts
yPlusLam at 4.02 (4.27 at kappa 0.40), inside that range, so faces on both sides of the switch.

THE MODEL DICTIONARIES. kOmegaSSTBase reads alphaK1 .. F3 (kOmegaSSTBase.C:260-430), kEpsilon Cmu C1 C2 C3 sigmak
sigmaEps (kEpsilon.C:104-155), realizableKE A0 C2 sigmak sigmaEps (realizableKE.C:151-182), RNGkEpsilon Cmu C1 C2 C3
sigmak sigmaEps eta0 beta (RNGkEpsilon.C:104-171), each through getOrAddToDict on coeffDict_; a kappa or an E there is
read by nothing and is dead text, as any unknown key in that dictionary is. coeffDict_ is RAS.optionalSubDict(type +
"Coeffs") (RASModel.C:72): with no such sub-dictionary the coefficients are read from RAS{} itself.
"""
import fixtures
import rows
import rows_wfvar


WALL_COEFFS = 'Cmu 0.085; kappa 0.40; E 9.0;'
# nutUBlendedWallFunction's exponent (default 4) and nutURoughWallFunction's fixed-point controls (defaults 10 and 1e-4).
# MEASURED (local serial OpenFOAM v2412, 2026-12-18, premise against the defaults): n 3 1.399e-05 (simpleFoam), 1.829e-09
# (rhoCentralFoam), n 2 6.809e-04 (simpleFoam); maxIter 2 2.199e-06 (simpleFoam), maxIter 1 1.538e-02; tolerance 0.1
# 3.686e-09, 0.9 2.199e-06 (simpleFoam), 100 1.538e-02 (simpleFoam) and 4.192e-07 (rhoCentralFoam). The fixed point stops
# when |yp - yPlusLast|/yPlusLam is at most the tolerance (nutURoughWallFunctionFvPatchScalarField.C:174-177, :205-209):
# its first step from yPlusLam to the channel's y+ of hundreds or thousands is more than 100 yPlusLams, so the tolerance
# arm stops it after one step only when the tolerance is beyond that step, as maxIter 1 does
BLEND_N = 2
ROUGH_MAXITER = 1
ROUGH_TOL = 1e6
# E only through yPlusLam (the module's docstring)
E_LOW = 'E 1.29;'


def top_and_floor(fx, field, special, plain):
    """the coefficients' wall (the top; interFoam's only wall, its floor) and the other wall(s) with the plain entry"""
    walls = rows.walls(fx)
    out = [(field, walls[0] if fx['fluid'] != 'twoPhase' else walls[0], special)]
    for p in walls[1:]:
        out.append((field, p, plain))
    return out


def on_walls(fx, field, entry):
    return [(field, p, entry) for p in rows.walls(fx)]


def coeff_arm(name, field, special, plain, fx, extra_edits=()):
    """the special entry on the coefficients' wall, the plain one on the other; wrong: the plain one on every wall"""
    e = top_and_floor(fx, field, special, plain) + list(extra_edits)
    w = on_walls(fx, field, plain)
    return rows.arm(name, field, rows.walls(fx)[0], e, w)


# ---------------------------------------------------------------------------------------------------------------------
# omega

def b_omega_coeffs(fx, base):
    """omegaWallFunction with Cmu, kappa and beta1 on one wall (omegaWallFunctionFvPatchScalarField.C:191-193, :408), its
    default blender, binomial with n 2: omega0 = sqrt(omegaVis^2 + omegaLog^2), omegaVis = 6 nuw/(beta1 y^2), omegaLog =
    sqrt(k)/(Cmu25 kappa y) (:216-235, :271-284), and G from Cmu25 and kappa (:333-341). On the viscous fixture (the
    module's docstring) so that omegaVis, beta1's term, carries weight. Second arm: stepwise on both walls and E on one,
    which only yPlusLam reads (:240-255, :333). Wrong: the defaults on every wall"""
    plain = 'type omegaWallFunction; value uniform 1;'
    a = coeff_arm('omega_coeffs', 'omega', 'type omegaWallFunction; Cmu 0.085; kappa 0.40; beta1 0.07; value uniform 1;',
                  plain, fx)
    return [a], {'constant': rows_wfvar.viscous(fx)}


def b_omega_stepwise_e(fx, base):
    """omegaWallFunction under stepwise on both walls and E on one, which only yPlusLam reads: omegaVis below it, omegaLog
    and G above (omegaWallFunctionFvPatchScalarField.C:240-255, :333). Under stepwise the viscous fixture's wall faces sit
    at a k-based y+ of 0.4-2.3, below any yPlusLam E can give (its least is 1/kappa = 2.44, the fixed point's turning
    point), so this row runs the viscosity at STEP_MORE of that fixture's. Wrong: the defaults on every wall"""
    step = 'type omegaWallFunction; blending stepwise; value uniform 1;'
    b = coeff_arm('omega_stepwise_E', 'omega', 'type omegaWallFunction; blending stepwise; %s value uniform 1;' % E_LOW,
                  step, fx)
    return [b], {'constant': rows_wfvar.viscous(fx, STEP_MORE[fx['fluid']])}


# MEASURED (local serial OpenFOAM v2412, 2026-12-18, simpleFoam): premise 9.209e-01 at 0.3 and 9.630e-01 at 0.5 (k top)
STEP_MORE = {'incompressible': 0.5, 'compressible': 0.5, 'twoPhase': 0.25, 'supersonic': 0.2}


def b_atm_omega_coeffs(fx, base):
    """atmOmegaWallFunction with Cmu and kappa on one wall: omega = sqrt(k)/(Cmu25 kappa (y + z0)) and G from them (ATM
    atmOmegaWallFunctionFvPatchScalarField.C:58-100), z0 0.01 on both. Wrong: the defaults on every wall"""
    plain = 'type atmOmegaWallFunction; z0 uniform 0.01; value uniform 1;'
    return [coeff_arm('omega_coeffs', 'omega',
                      'type atmOmegaWallFunction; z0 uniform 0.01; Cmu 0.085; kappa 0.40; value uniform 1;', plain, fx)]


# ---------------------------------------------------------------------------------------------------------------------
# nut

def b_nut_coeffs(typ, keys, extra=''):
    def b(fx, base):
        """the nut wall function with its own coefficients on one wall; wrong: the defaults on every wall"""
        plain = 'type %s; %svalue uniform 0;' % (typ, extra)
        return [coeff_arm('nut_coeffs', 'nut', 'type %s; %s%s value uniform 0;' % (typ, extra, keys), plain, fx)]
    return b


def b_nutu_blended_n(fx, base):
    """nutUBlendedWallFunction with its kappa and E on one wall (nutUWallFunction's coefficients, through
    nutWallFunctionFvPatchScalarField.C:46), and, second arm, its binomial exponent n 3 (default 4,
    nutUBlendedWallFunctionFvPatchScalarField.C:115, :173). Wrong: the defaults on every wall"""
    plain = 'type nutUBlendedWallFunction; value uniform 0;'
    a = coeff_arm('nut_coeffs', 'nut', 'type nutUBlendedWallFunction; kappa 0.40; E 9.0; value uniform 0;', plain, fx)
    n = coeff_arm('nut_n', 'nut', 'type nutUBlendedWallFunction; n %g; value uniform 0;' % BLEND_N, plain, fx)
    # the supersonic channel's first cells sit far into the log layer, where the blend is the log value whatever n is: this
    # arm alone runs there at BLEND_THIN times the gas's viscosity (an arm's own constant/, row_gate.stage)
    if BLEND_THIN[fx['fluid']] is not None:
        n['constant'] = rows_wfvar.viscous(fx, BLEND_THIN[fx['fluid']]/rows_wfvar.VISCOSITY[fx['fluid']])
    return [a, n]


BLEND_THIN = {'incompressible': None, 'compressible': None, 'twoPhase': None, 'supersonic': 1000}


def b_nutk_rough_coeffs(fx, base):
    """nutkRoughWallFunction with Cmu, kappa and E on one wall (nutkRoughWallFunctionFvPatchScalarField.C:76-80 through
    nutkWallFunction's wallCoeffs_), Ks and Cs as rows_wf's row. Wrong: the defaults on every wall"""
    ks = 'Ks uniform %r; Cs uniform 0.5;' % rows_wf_roughness(fx)
    plain = 'type nutkRoughWallFunction; %s value uniform 0;' % ks
    return [coeff_arm('nut_coeffs', 'nut', 'type nutkRoughWallFunction; %s %s value uniform 0;' % (ks, WALL_COEFFS),
                      plain, fx)]


def rows_wf_roughness(fx):
    import rows_wf
    return rows_wf.roughness(fx)


# The velocity laws: their coefficients on every wall, and (arm nut_one_wall) on one wall alone, the other wall at the
# defaults, which the legacy drivers refused by name before they ran each face's own law (turbulence_setup.cuh selectNutWall)
def one_wall(arms, fx, special, plain):
    """the velocity law's own entries on one wall and the defaults on the other; interFoam's channel has one wall"""
    if len(rows.walls(fx)) > 1:
        arms.append(coeff_arm('nut_one_wall', 'nut', special, plain, fx))
    return arms


def b_nutu_rough_coeffs(fx, base):
    """nutURoughWallFunction on every wall with kappa and E (the log law and yPlusLam,
    nutURoughWallFunctionFvPatchScalarField.C:70-77, :112-182); second arm roughnessHeight 0, the smooth-wall branch
    (:191-212); third and fourth maxIter 2 and tolerance 0.1, the fixed point's own controls (:175-176), each alone.
    Wrong: the defaults (roughnessHeight as rows_wf's)"""
    ks = rows_wf_roughness(fx)
    rough = 'roughnessHeight %r; roughnessConstant 0.5; roughnessFactor 1;' % ks
    plain = on_walls(fx, 'nut', 'type nutURoughWallFunction; %s value uniform 0;' % rough)
    p = rows.walls(fx)[0]
    arms = [rows.arm('nut_coeffs', 'nut', p,
                     on_walls(fx, 'nut', 'type nutURoughWallFunction; %s kappa 0.40; E 9.0; value uniform 0;' % rough),
                     plain),
            rows.arm('nut_smooth', 'nut', p,
                     on_walls(fx, 'nut', 'type nutURoughWallFunction; roughnessHeight 0; roughnessConstant 0.5; '
                                         'roughnessFactor 1; value uniform 0;'), plain),
            rows.arm('nut_maxIter', 'nut', p,
                     on_walls(fx, 'nut', 'type nutURoughWallFunction; %s maxIter %d; value uniform 0;'
                                         % (rough, ROUGH_MAXITER)),
                     plain),
            rows.arm('nut_tolerance', 'nut', p,
                     on_walls(fx, 'nut', 'type nutURoughWallFunction; %s tolerance %g; value uniform 0;'
                                         % (rough, ROUGH_TOL)),
                     plain)]
    return one_wall(arms, fx, 'type nutURoughWallFunction; %s kappa 0.40; E 9.0; value uniform 0;' % rough,
                    'type nutURoughWallFunction; %s value uniform 0;' % rough)


def b_atm_nut_coeffs(fx, base):
    """atmNutWallFunction on every wall with Cmu, kappa and z0Min (ATM atmNutWallFunctionFvPatchScalarField.C:88-109,
    :165-172): uStarK = Cmu25 sqrt(k), uStarU from kappa, Edash = (y + z0)/(z0 + z0Min). Wrong: the defaults"""
    p = rows.walls(fx)[0]
    e = on_walls(fx, 'nut', 'type atmNutWallFunction; z0 uniform 0.01; Cmu 0.085; kappa 0.40; z0Min 0.001; '
                            'value uniform 0;')
    w = on_walls(fx, 'nut', 'type atmNutWallFunction; z0 uniform 0.01; value uniform 0;')
    return one_wall([rows.arm('nut_coeffs', 'nut', p, e, w)], fx,
                    'type atmNutWallFunction; z0 uniform 0.01; Cmu 0.085; kappa 0.40; z0Min 0.001; value uniform 0;',
                    'type atmNutWallFunction; z0 uniform 0.01; value uniform 0;')


def b_atm_nut_u_coeffs(fx, base):
    """atmNutUWallFunction on every wall with kappa: uStar = magUpn kappa/log(max(Edash, 1 + 1e-4)) (ATM
    atmNutUWallFunctionFvPatchScalarField.C:57-96). Wrong: the default"""
    p = rows.walls(fx)[0]
    e = on_walls(fx, 'nut', 'type atmNutUWallFunction; z0 uniform 0.01; kappa 0.40; value uniform 0;')
    w = on_walls(fx, 'nut', 'type atmNutUWallFunction; z0 uniform 0.01; value uniform 0;')
    return one_wall([rows.arm('nut_coeffs', 'nut', p, e, w)], fx,
                    'type atmNutUWallFunction; z0 uniform 0.01; kappa 0.40; value uniform 0;',
                    'type atmNutUWallFunction; z0 uniform 0.01; value uniform 0;')


def b_nutu_spalding_newton(fx, base):
    """nutUSpaldingWallFunction on every wall with maxIter 1, and with tolerance 0.5, each alone: the Newton iteration's
    own controls (nutUSpaldingWallFunctionFvPatchScalarField.C:145-196, defaults 10 and 0.01, :353-354). Wrong: the
    defaults"""
    p = rows.walls(fx)[0]
    w = on_walls(fx, 'nut', 'type nutUSpaldingWallFunction; value uniform 0;')
    return [rows.arm('nut_maxIter', 'nut', p,
                     on_walls(fx, 'nut', 'type nutUSpaldingWallFunction; maxIter 1; value uniform 0;'), w),
            rows.arm('nut_tolerance', 'nut', p,
                     on_walls(fx, 'nut', 'type nutUSpaldingWallFunction; tolerance 0.5; value uniform 0;'), w)]


# ---------------------------------------------------------------------------------------------------------------------
# epsilon and k

def b_eps_coeffs(typ, extra=''):
    def b(fx, base):
        """the epsilon wall function with Cmu and kappa on one wall: epsilonLog = Cmu75 k^1.5/(kappa y) and G from
        Cmu25 and kappa (epsilonWallFunctionFvPatchScalarField.C:192-233, :335-341). Wrong: the defaults on every
        wall"""
        plain = 'type %s; %svalue uniform 1;' % (typ, extra)
        return [coeff_arm('epsilon_coeffs', 'epsilon', 'type %s; %sCmu 0.085; kappa 0.40; value uniform 1;' % (typ, extra),
                          plain, fx)]
    return b


def b_eps_low_re_coeffs(typ, extra=''):
    def b(fx, base):
        """the epsilon wall function with lowReCorrection on every wall and E on one, which only yPlusLam reads, the
        switch to the viscous epsilon (epsilonWallFunctionFvPatchScalarField.C:240-247, :338), on the viscous fixture
        (the module's docstring); epsilonWallFunction's second arm its binomial exponent n 3 (default 2, :413) under
        binomial on every wall. Wrong: the defaults"""
        lr = 'type %s; %slowReCorrection true; ' % (typ, extra)
        arms = [coeff_arm('epsilon_lowRe_E', 'epsilon', lr + E_LOW + ' value uniform 1;', lr + 'value uniform 1;', fx)]
        if typ == 'epsilonWallFunction':
            bi = 'type epsilonWallFunction; blending binomial; '
            a = coeff_arm('epsilon_binomial_n3', 'epsilon', bi + 'n 3; value uniform 1;', bi + 'value uniform 1;', fx)
            if fx['app'] == 'simpleFoam':
                # BRAE_SIMPLEFOAM_V2's closures run the default blender only, and the factory refuses binomial by name
                a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', r"\(epsilonWallFunction\) sets `blending binomial` with n "
                                                            r"[0-9.]+; this driver's closures run the condition's default")
            arms.append(a)
        return arms, {'constant': rows_wfvar.viscous(fx, LOWRE_MORE[fx['fluid']])}
    return b


LOWRE_MORE = {'incompressible': 0.5, 'compressible': 0.5, 'twoPhase': 0.25, 'supersonic': 1}


def b_k_low_re_coeffs(fx, base):
    """kLowReWallFunction with its log-branch coefficients on one wall: kw = (Ck/kappa log(y+) + Bk) uTau^2, uTau = Cmu25
    sqrt(k) (kLowReWallFunctionFvPatchScalarField.C:163-187). The fixture's first cells sit above yPlusLam; the supersonic
    one runs at THIN times its viscosity. Wrong: the defaults on every wall"""
    k = rows.base_value(base, 'k', 'top')
    plain = 'type kLowReWallFunction; value %s;' % k
    a = coeff_arm('k_coeffs', 'k', 'type kLowReWallFunction; Cmu 0.085; kappa 0.40; Ck -0.40; Bk 8.0; value %s;' % k,
                  plain, fx)
    return thinner([a], fx)


# the fluid's viscosity times THIN[fluid] for the rows the plain fixture cannot tell from their wrong form (None: the
# fixture's own). MEASURED (local serial OpenFOAM v2412, 2026-12-18), rhoCentralFoam kLowReWallFunction k_coeffs: premise
# 0.000e+00 at the gas's own viscosity and at 0.1 of it, 9.208e-02 at 1000 times it and 5.508e-02 at 3000 times (k top);
# at 1000 each key alone: Cmu 2.689e-02, kappa 1.794e-02, Ck 2.770e-02, Bk 7.750e-02
THIN = {'incompressible': None, 'compressible': None, 'twoPhase': None, 'supersonic': 1000}


def thinner(arms, fx):
    f = THIN[fx['fluid']]
    if f is None:
        return arms
    return arms, {'constant': rows_wfvar.viscous(fx, f/rows_wfvar.VISCOSITY[fx['fluid']])}


def b_k_low_re_viscous(fx, base):
    """kLowReWallFunction with its viscous-branch coefficients on one wall, on the viscous fixture: below yPlusLam kw =
    2400/Ceps2^2 Cf uTau^2, Cf from C (kLowReWallFunctionFvPatchScalarField.C:178-184), and E, which moves yPlusLam among
    the faces (the module's docstring). Wrong: the defaults on every wall"""
    k = rows.base_value(base, 'k', 'top')
    plain = 'type kLowReWallFunction; value %s;' % k
    a = coeff_arm('k_viscous', 'k', 'type kLowReWallFunction; %s C 10; Ceps2 1.8; value %s;' % (E_LOW, k), plain, fx)
    return [a], {'constant': rows_wfvar.viscous(fx, KV_MORE[fx['fluid']])}


# interFoam's floor and the supersonic walls sit below yPlusLam = 4.02 on the viscous fixture, so E alone did not move
# OpenFOAM there (premise 0.000e+00 each, local serial OpenFOAM v2412, 2026-12-18): those two run less viscous. Each key
# alone then: interFoam E 1.329e+00, C 3.549e-01, Ceps2 1.001e-01; rhoCentralFoam E 3.524e-02, C 1.017e-01, Ceps2
# 3.004e-02
KV_MORE = {'incompressible': 1, 'compressible': 1, 'twoPhase': 0.25, 'supersonic': 0.2}


# ---------------------------------------------------------------------------------------------------------------------
# alphat

def b_alphat_jayatilleke_coeffs(fx, base):
    """compressible::alphatJayatillekeWallFunction with Prt, kappa and E on one wall
    (alphatJayatillekeWallFunctionFvPatchScalarField.C:179-181, used :220-324). Wrong: the defaults on every wall"""
    plain = 'type compressible::alphatJayatillekeWallFunction; value uniform 0;'
    special = 'type compressible::alphatJayatillekeWallFunction; Prt 0.9; kappa 0.40; E 9.0; value uniform 0;'
    if ALPHAT_HOT[fx['fluid']] is None:
        return [coeff_arm('alphat_coeffs', 'alphat', special, plain, fx)]
    # the supersonic channel's gas next to its 350 K walls is hotter than they are (the boundary layer's recovery
    # temperature), so its walls take heat: qDot < 0, alphatw = max(0, alphaEff - alphaw) = 0 on every face whatever the
    # coefficients (alphatJayatillekeWallFunctionFvPatchScalarField.C:265-324), and OpenFOAM's premise was 0. This arm runs
    # both walls at ALPHAT_HOT, the right and the wrong form alike, so the walls give heat
    hot = [('T', p, 'type fixedValue; value uniform %g;' % ALPHAT_HOT[fx['fluid']]) for p in rows.walls(fx)]
    return [rows.arm('alphat_coeffs', 'alphat', rows.walls(fx)[0], top_and_floor(fx, 'alphat', special, plain) + hot,
                     on_walls(fx, 'alphat', plain) + hot)]


ALPHAT_HOT = {'incompressible': None, 'compressible': None, 'twoPhase': None, 'supersonic': 900}


# ---------------------------------------------------------------------------------------------------------------------
# the model dictionaries

def turbulence_properties(model, body):
    return fixtures.header('dictionary', 'turbulenceProperties') + (
        'simulationType RAS;\nRAS { RASModel %s; turbulence on; printCoeffs off; %s }\n' % (model, body))


# the wrong form's two keys each alone on the walls against the defaults (local serial OpenFOAM v2412, 2026-12-18):
# kappa 0.3 3.707e-01 kEpsilon, 3.844e-01 realizableKE, 3.683e-01 RNGkEpsilon, 3.748e-01 kOmegaSST (simpleFoam), 3.499e-01
# (interFoam), 2.313e-01 (rhoCentralFoam); E 7 7.339e-02, 7.497e-02, 7.180e-02, 6.532e-02, 5.237e-03, 2.335e-02
def b_model_wall_coeffs(model, second):
    def b(fx, base):
        """the model's coefficient dictionary carrying kappa 0.3 and E 7, which OpenFOAM's model never reads (the module's
        docstring), the walls' conditions at their defaults. Wrong: kappa 0.3 and E 7 on every wall's nut and second
        field, what a port runs that takes the model dictionary's values as the wall functions'"""
        tp = turbulence_properties(model, '%sCoeffs { kappa 0.3; E 7; }' % model)
        w = []
        for p in rows.walls(fx):
            w.append(('nut', p, 'type nutkWallFunction; kappa 0.3; E 7; value uniform 0;'))
            w.append((second, p, 'type %sWallFunction; kappa 0.3; E 7; value uniform 1;' % second))
        return [rows.arm('model_kappa_E', 'nut', rows.walls(fx)[0], [], w)], {'constant': {'turbulenceProperties': tp}}
    return b


def b_model_beta1(fx, base):
    """kOmegaSSTCoeffs' beta1 0.09, the walls' omegaWallFunction at their own beta1, default 0.075: omegaVis = 6 nuw/(beta1
    y^2) takes the patch's (omegaWallFunctionFvPatchScalarField.C:222, :408), the model's reaches the omega equation alone.
    On the viscous fixture (the module's docstring) so that omegaVis carries weight. Wrong: beta1 0.09 on every wall too,
    what a port runs that hands the walls the model's beta1"""
    constant = rows_wfvar.viscous(fx)
    constant['turbulenceProperties'] = turbulence_properties('kOmegaSST', 'kOmegaSSTCoeffs { beta1 0.09; }')
    w = on_walls(fx, 'omega', 'type omegaWallFunction; beta1 0.09; value uniform 1;')
    return [rows.arm('model_beta1', 'omega', rows.walls(fx)[0], [], w)], {'constant': constant}


# each key alone against RAS{} without it (local serial OpenFOAM v2412, simpleFoam, 2026-12-18): kEpsilon Cmu 1.111e-01,
# C1 1.455e-03, C2 2.849e-02, sigmak 1.015e-02, sigmaEps 1.275e-02; realizableKE A0 1.092e-01, C2 3.963e-02, sigmak
# 1.054e-02, sigmaEps 1.780e-02; RNGkEpsilon Cmu 6.509e-02, C1 3.928e-04, C2 8.278e-03, sigmak 1.321e-02, sigmaEps
# 1.990e-02, eta0 1.561e-03, beta 4.344e-04. C3 moved nothing (3.977e-14 kEpsilon, 3.563e-14 RNGkEpsilon): it multiplies
# divU (kEpsilon.C:259), zero on the incompressible fixture, so it is not in the arm. The release figures
# below were measured with C3 0.1 / -0.3 still in it
FLAT = {
    'kEpsilon': 'Cmu 0.1; C1 1.5; C2 1.85; sigmak 1.1; sigmaEps 1.4;',
    'realizableKE': 'A0 4.5; C2 1.8; sigmak 1.1; sigmaEps 1.3;',
    'RNGkEpsilon': 'Cmu 0.09; C1 1.4; C2 1.7; sigmak 0.8; sigmaEps 0.8; eta0 4.0; beta 0.015;',
}


def b_flat_coeffs(model):
    def b(fx, base):
        """the model's coefficients written flat in RAS{}, no Coeffs sub-dictionary: RASModel.C:72's optionalSubDict
        reads them there. Wrong: RAS{} without them, the model's defaults"""
        right = turbulence_properties(model, FLAT[model])
        wrong = turbulence_properties(model, '')
        a = rows.arm('flat', 'epsilon', None, [], [])
        a['constant'] = {'turbulenceProperties': right}
        a['wrong_constant'] = {'turbulenceProperties': wrong}
        return [a]
    return b


def b_mixing_length_cmu_rke(fx, base):
    """turbulentMixingLengthDissipationRateInlet with Cmu 0.12 under realizableKE: the inlet takes the model's coeffDict
    Cmu when it has one, its own otherwise (turbulentMixingLengthDissipationRateInletFvPatchScalarField.C:149), and
    realizableKE's coeffDict has none (realizableKE.C:151-182). Wrong: the patch without Cmu, 0.09"""
    tp = turbulence_properties('realizableKE', '')
    e = [('epsilon', 'inlet', 'type turbulentMixingLengthDissipationRateInlet; mixingLength 0.05; Cmu 0.12; '
                              'value uniform 1;')]
    w = [('epsilon', 'inlet', 'type turbulentMixingLengthDissipationRateInlet; mixingLength 0.05; value uniform 1;')]
    a = rows.v2_turbulent_inlet(fx, rows.arm('epsilon_inlet', 'epsilon', 'inlet', e, w), 'epsilon',
                                'turbulentMixingLengthDissipationRateInlet')
    return [a], {'constant': {'turbulenceProperties': tp}}


# THE RELEASE BINARY ON THESE ROWS (develop f89a1ac1, the GH200 build, Arrhenius job 6890692; 6890483 before the arms
# were retuned): each arm's GATE, the largest relative L2 difference from OpenFOAM over every field and patch, where red,
# against the row bound 1e-8. "brae refused": the release stopped at start-up by name (interFoam's beta1 on its device
# arm, the legacy drivers' nutUBlendedWallFunction n and a second wall's own velocity-law entries, and the models the
# rows below no longer register on interFoam and rhoSimpleFoam). Every premise passed (> 1e-5).
#   RNGkEpsilonCoeffs-flat flat: red pimple 6.661e-02, rhoSimple 6.803e-02, simple 6.822e-02; brae refused: inter
#   RNGkEpsilonCoeffs-wallKappaE model_kappa_E: red pimple 3.172e-01, rhoSimple 3.574e-01, simple 3.588e-01; brae
#     refused: inter
#   atmEpsilonWallFunction-coeffs epsilon_coeffs: green inter pimple rhoSimple simple
#   atmEpsilonWallFunction-coeffsLowRe epsilon_lowRe_E: green inter pimple rhoSimple simple
#   atmNutUWallFunction-coeffs nut_coeffs: green inter pimple rhoCentral rhoSimple simple
#   atmNutWallFunction-coeffs nut_coeffs: green inter pimple rhoCentral rhoSimple simple
#   atmNutkWallFunction-coeffs nut_coeffs: red pimple 5.227e-02, rhoSimple 5.615e-02, simple 5.077e-02; green inter
#     rhoCentral
#   atmOmegaWallFunction-coeffs omega_coeffs: red inter 3.172e-02, pimple 3.268e-02, rhoCentral 3.095e-02, rhoSimple
#     3.021e-02, simple 2.990e-02
#   epsilonWallFunction-coeffs epsilon_coeffs: green inter pimple rhoSimple simple
#   epsilonWallFunction-coeffsLowRe epsilon_lowRe_E: green inter pimple rhoSimple simple
#   epsilonWallFunction-coeffsLowRe epsilon_binomial_n3: green inter pimple rhoSimple simple
#   kEpsilonCoeffs-flat flat: red pimple 1.000e-01, rhoSimple 1.000e-01, simple 1.000e-01; green inter
#   kEpsilonCoeffs-wallKappaE model_kappa_E: red pimple 3.057e-01, rhoSimple 3.502e-01, simple 3.527e-01; green inter
#   kLowReWallFunction-coeffs k_coeffs: green inter pimple rhoCentral rhoSimple simple
#   kLowReWallFunction-coeffsViscous k_viscous: green inter pimple rhoCentral rhoSimple simple
#   kOmegaSSTCoeffs-wallKappaE model_kappa_E: red inter 3.747e-01, pimple 4.102e-01, rhoCentral 3.678e-01, rhoSimple
#     4.057e-01, simple 4.020e-01
#   nutUBlendedWallFunction-coeffs nut_coeffs: red pimple 2.056e-02, rhoSimple 2.156e-02, simple 2.077e-02; green inter
#     rhoCentral
#   nutUBlendedWallFunction-coeffs nut_n: brae refused: pimple, rhoSimple, simple; green inter rhoCentral
#   nutURoughWallFunction-coeffs nut_coeffs: green inter pimple rhoCentral rhoSimple simple
#   nutURoughWallFunction-coeffs nut_smooth: green inter pimple rhoCentral rhoSimple simple
#   nutURoughWallFunction-coeffs nut_maxIter: green inter pimple rhoCentral rhoSimple simple
#   nutURoughWallFunction-coeffs nut_tolerance: green inter pimple rhoCentral rhoSimple simple
#   nutUSpaldingWallFunction-coeffs nut_coeffs: red pimple 1.840e-02, rhoSimple 2.194e-02, simple 2.092e-02; green inter
#     rhoCentral
#   nutUSpaldingWallFunction-newton nut_maxIter: green inter pimple rhoCentral rhoSimple simple
#   nutUSpaldingWallFunction-newton nut_tolerance: green inter pimple rhoCentral rhoSimple simple
#   nutUWallFunction-coeffs nut_coeffs: red pimple 2.057e-02, rhoSimple 2.156e-02, simple 2.077e-02; green inter
#     rhoCentral
#   nutkRoughWallFunction-coeffs nut_coeffs: green inter pimple rhoCentral rhoSimple simple
#   nutkWallFunction-coeffs nut_coeffs: red pimple 2.555e-02, rhoSimple 3.247e-02, simple 3.229e-02; green inter
#     rhoCentral
#   omegaWallFunction-coeffs omega_coeffs: red pimple 7.247e-02, rhoCentral 9.697e-02, rhoSimple 9.353e-02, simple
#     9.585e-02; brae refused: inter
#   omegaWallFunction-coeffsStepwise omega_stepwise_E: red inter 6.591e-01, pimple 9.476e-01, rhoCentral 8.997e-01,
#     rhoSimple 9.722e-01, simple 9.630e-01
#   realizableKECoeffs-flat flat: red pimple 1.259e-01, simple 1.303e-01; brae refused: inter, rhoSimple
#   realizableKECoeffs-wallKappaE model_kappa_E: red pimple 3.055e-01, simple 3.573e-01; brae refused: inter, rhoSimple
#   turbulentMixingLengthDissipationRateInlet-CmuRealizableKE epsilon_inlet: red pimple 2.344e-01, simple 2.343e-01;
#     brae refused: inter, rhoSimple
#   atmNutUWallFunction-coeffs nut_one_wall: brae refused: pimple, rhoSimple, simple; green rhoCentral
#   atmNutWallFunction-coeffs nut_one_wall: brae refused: pimple, rhoSimple, simple; green rhoCentral
#   nutURoughWallFunction-coeffs nut_one_wall: brae refused: pimple, rhoSimple, simple; green rhoCentral
#   compressible::alphatJayatillekeWallFunction-coeffs alphat_coeffs: green rhoCentral rhoSimple

ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
KE = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam'
# the drivers that run realizableKE and RNGkEpsilon: interFoam refuses both by name (its own model reader), rhoSimpleFoam
# realizableKE ("not rho-weighted"), both before any field is read (the release binary's message on these rows' first
# run); those rows belong to the models' own units. rhoSimpleFoam runs RNGkEpsilon. WITNESS: it was 6.6e-05 from OpenFOAM
# with the model at its defaults and the walls at theirs (GATE 6.588e-05 at nut's outlet on the wallKappaE row's right
# form, 7.013e-05 on the flat row, Arrhenius 6890918, 2026-12-18), kEpsilon's rows on that driver within 1e-8. Its C3
# defaulted to -0.33 where OpenFOAM v2412's is 0 (RNGkEpsilon.C:129-137); C3 multiplies divU in epsilon's SuSp (:287),
# where the flow is compressible: OpenFOAM's own RNGkEpsilon instrumented (tools/dumpRNGkEpsilon) reads C3 0 and divU up to
# 0.199 on the row's fixture, and OpenFOAM run with C3 -0.33 lands 6.588e-05 from its default run, brae's gap to the digit.
# On simpleFoam's and pimpleFoam's incompressible flow divU is the continuity error only: under
# BRAE_CONTROL_RNG_C3_DEFAULT=1 (C3 -0.33 again, turbulence_setup.cuh) their rows stay within 4e-11 while rhoSimpleFoam's
# go back to 6.588e-05 / 7.013e-05 (Arrhenius 6892032)
RKE = 'simpleFoam pimpleFoam'
RNG = 'simpleFoam pimpleFoam rhoSimpleFoam'
LEGACY = 'simpleFoam pimpleFoam rhoSimpleFoam'

# Restart on the rows whose coefficients brae carries through its own write: a writer that drops one restarts on the
# default (OpenFOAM writes each where it differs from its default, wallFunctionCoefficients.C:83-89,
# omegaWallFunctionFvPatchScalarField.C:438)
TYPES = {
    'omegaWallFunction-coeffs': ('ras', b_omega_coeffs, ALL, True),
    'omegaWallFunction-coeffsStepwise': ('ras', b_omega_stepwise_e, ALL, True),
    'atmOmegaWallFunction-coeffs': ('ras', b_atm_omega_coeffs, ALL, True),
    'nutkWallFunction-coeffs': ('ras', b_nut_coeffs('nutkWallFunction', WALL_COEFFS), ALL, True),
    'atmNutkWallFunction-coeffs': ('ras', b_nut_coeffs('atmNutkWallFunction', 'Cmu 0.085; kappa 0.40;',
                                                       'z0 uniform 0.01; '), ALL, True),
    'nutUWallFunction-coeffs': ('ras', b_nut_coeffs('nutUWallFunction', 'kappa 0.40; E 9.0;'), ALL, True),
    'nutUSpaldingWallFunction-coeffs': ('ras', b_nut_coeffs('nutUSpaldingWallFunction', 'kappa 0.40; E 9.0;'), ALL, True),
    'nutUBlendedWallFunction-coeffs': ('ras', b_nutu_blended_n, ALL, True),
    'nutkRoughWallFunction-coeffs': ('ras', b_nutk_rough_coeffs, ALL, False),
    'nutURoughWallFunction-coeffs': ('ras', b_nutu_rough_coeffs, ALL, False),
    'atmNutWallFunction-coeffs': ('ras', b_atm_nut_coeffs, ALL, False),
    'atmNutUWallFunction-coeffs': ('ras', b_atm_nut_u_coeffs, ALL, False),
    'nutUSpaldingWallFunction-newton': ('ras', b_nutu_spalding_newton, ALL, False),
    'epsilonWallFunction-coeffs': ('ke', b_eps_coeffs('epsilonWallFunction'), KE, False),
    'epsilonWallFunction-coeffsLowRe': ('ke', b_eps_low_re_coeffs('epsilonWallFunction'), KE, False),
    'atmEpsilonWallFunction-coeffs': ('ke', b_eps_coeffs('atmEpsilonWallFunction', 'z0 uniform 0.01; '), KE, False),
    'atmEpsilonWallFunction-coeffsLowRe': ('ke', b_eps_low_re_coeffs('atmEpsilonWallFunction', 'z0 uniform 0.01; '), KE,
                                           False),
    'kLowReWallFunction-coeffs': ('ras', b_k_low_re_coeffs, ALL, False),
    'kLowReWallFunction-coeffsViscous': ('ras', b_k_low_re_viscous, ALL, False),
    'compressible::alphatJayatillekeWallFunction-coeffs': ('ras', b_alphat_jayatilleke_coeffs,
                                                           'rhoSimpleFoam rhoCentralFoam', False),
    'kOmegaSSTCoeffs-wallKappaE': ('ras', b_model_wall_coeffs('kOmegaSST', 'omega'), ALL, False),
    'kOmegaSSTCoeffs-wallBeta1': ('ras', b_model_beta1, ALL, False),
    'kEpsilonCoeffs-wallKappaE': ('ke', b_model_wall_coeffs('kEpsilon', 'epsilon'), KE, False),
    'realizableKECoeffs-wallKappaE': ('ke', b_model_wall_coeffs('realizableKE', 'epsilon'), RKE, False),
    'RNGkEpsilonCoeffs-wallKappaE': ('ke', b_model_wall_coeffs('RNGkEpsilon', 'epsilon'), RNG, False),
    'kEpsilonCoeffs-flat': ('ke', b_flat_coeffs('kEpsilon'), KE, False),
    'realizableKECoeffs-flat': ('ke', b_flat_coeffs('realizableKE'), RKE, False),
    'RNGkEpsilonCoeffs-flat': ('ke', b_flat_coeffs('RNGkEpsilon'), RNG, False),
    'turbulentMixingLengthDissipationRateInlet-CmuRealizableKE': ('ke', b_mixing_length_cmu_rke, RKE, False),
}
