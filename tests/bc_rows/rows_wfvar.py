"""The wall functions' variants (Phase 2, VWALL): one variant row per (solver, type, key), each arm the key's non-default
value on the fixture's walls and its wrong form the same walls with the key left out (the condition's default), so that
the PREMISE asserts the variant matters on the fixture. rows.py reads TYPES here (unit_types).

Every behaviour cited is OpenFOAM v2412's: src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/
(WF below) and src/atmosphericModels/derivedFvPatchFields/wallFunctions/ (ATM below).

THE BLENDER (WF wallFunction/wallFunctionBlenders/wallFunctionBlenders.C:40-83): `blending`, one of stepwise, max,
binomial, exponential and tanh, and `n` (>= 0), the binomial exponent. Its default is the condition's: stepwise and n 4
for nutkWallFunction and nutUWallFunction (nutkWallFunctionFvPatchScalarField.C:216, nutUWallFunctionFvPatchScalarField
.C:259), stepwise and n 2 for epsilonWallFunction (epsilonWallFunctionFvPatchScalarField.C:413), binomial and n 2 for
omegaWallFunction (omegaWallFunctionFvPatchScalarField.C:405). Only those four classes' own calculation reads it (nutk
.C:88-165, nutU .C:78-155, epsilon .C:236-327, omega .C:236-342); the classes derived from them override that calculation
and never consult it (nutkRough, atmNutk, atmNut, atmNutU, atmEpsilon, atmOmega).

THE LOW-y+ FIXTURES. A blender is a choice between the viscous and the log-layer value, and the two differ only near the
sublayers' intersection yPlusLam = 11.53 (wallFunctionCoefficients.C:38-52). The y+ the blenders take is k-based,
Cmu^0.25 y sqrt(k_c)/nu_w (nutk .C:68-71; epsilon and omega the same), NOT the friction y+ OpenFOAM's yPlus function
object prints. The bc_rows channel's first cells sit at a friction y+ of 530-630 (simpleFoam, step 20), where every
blender gives the log value to a few parts in a million. These rows run the channel with the fluid's viscosity raised
(VISCOSITY, through constant/ alone, so the mesh, the steps and every condition stay the fixture's), which puts every
wall face below yPlusLam for the whole run, clear of the stepwise switch, so no move of an input by 1e-12 flips a face.
Measured on the wrong-form OpenFOAM case of every row, every written step, the wall-cell rows (local OpenFOAM v2412,
2026-12-16): simpleFoam 2.62-5.21 (7.31 with lowReCorrection's viscous epsilon), pimpleFoam 2.62-5.37 (7.49),
rhoSimpleFoam 2.70-5.33 (7.74), rhoCentralFoam 2.02-3.87, interFoam's floor 1.31-2.57. Below yPlusLam the stepwise
forms take the viscous value and the others blend in the log one; epsilonWallFunction's lowReCorrection, a viscous
epsilon and no wall production below yPlusLam (epsilonWallFunctionFvPatchScalarField.C:242, :338), acts on every face.

epsilon's max is not the log value only where epsilonVis > epsilonLog, i.e. y+ < 2 kappa/sqrt(Cmu) = 2.73 (epsilonVis =
2 k nu/y^2, epsilonLog = Cmu^0.75 k^1.5/(kappa y), .C:217-233): at the viscosity above, half the faces or fewer, and the
premise of max against stepwise (the log value on every face without lowReCorrection) fell to 0 in interFoam and
pimpleFoam with lowReCorrection on. The epsilon blending row runs the viscosity twice as high again (k-based y+
simpleFoam 1.31-4.92, pimpleFoam 1.31-4.98, rhoSimpleFoam 1.35-5.14, interFoam's floor 0.66-1.67), which the premises
below need.

max ON nutk AND nutU IS stepwise. Their max(nutVis, nutLog) (nutk .C:106-114, nutU .C:96-104) and their stepwise switch
at yPlusLam (:90-103, :80-93) are one function: yPlusLam is where nutLog = nutVis (nutLog(y+) = nu y+ kappa/log(E y+),
and yPlusLam = log(E yPlusLam)/kappa, to 1e-7 after calcYPlusLam's ten passes). No fixture can tell them apart, so its arm
takes binomial as the wrong form: the gate still holds brae's max at the bound.
"""
import re

import fixtures
import rows


# the factor on each fluid's viscosity (the module's docstring): nu for the incompressible fluid and interFoam's water,
# mu for the gases
VISCOSITY = {'incompressible': 200, 'compressible': 250, 'twoPhase': 80, 'supersonic': 10000}


def viscous(fx, more=1):
    """constant/ with the fluid's viscosity times VISCOSITY (and `more`): the one file that carries it, as fixtures writes
    it"""
    files = fixtures.constant_files(fx)
    fluid = fx['fluid']
    if fluid == 'incompressible':
        name, pattern = 'transportProperties', r'\nnu (\S+);'
    elif fluid == 'twoPhase':
        name, pattern = 'transportProperties', r'water \{ transportModel Newtonian; nu (\S+);'
    else:
        name, pattern = 'thermophysicalProperties', r'transport \{ mu (\S+);'
    text = files[name]
    m = re.search(pattern, text)
    value = float(m.group(1)) * VISCOSITY[fluid] * more
    return {name: text[:m.start(1)] + repr(value) + text[m.end(1):]}


def on_walls(fx, field, entry):
    return [(field, p, entry) for p in rows.walls(fx)]


# ---------------------------------------------------------------------------------------------------------------------
# blending: nutkWallFunction, nutUWallFunction, epsilonWallFunction, omegaWallFunction

def b_nut_blending(typ):
    def b(fx, base):
        """the nut wall function on every wall with each blender but its default, stepwise. Wrong: the same walls without
        `blending`. max is stepwise itself (the module's docstring): its wrong form is binomial"""
        plain = on_walls(fx, 'nut', 'type %s; value uniform 0;' % typ)
        arms = []
        for blender in ('binomial', 'exponential', 'tanh'):
            e = on_walls(fx, 'nut', 'type %s; blending %s; value uniform 0;' % (typ, blender))
            arms.append(rows.arm('nut_walls_' + blender, 'nut', rows.walls(fx)[0], e, plain))
        # binomial's own exponent, n, which only binomial reads (nutk .C:116-129)
        e = on_walls(fx, 'nut', 'type %s; blending binomial; n 2; value uniform 0;' % typ)
        w = on_walls(fx, 'nut', 'type %s; blending binomial; value uniform 0;' % typ)
        arms.append(rows.arm('nut_walls_binomial_n2', 'nut', rows.walls(fx)[0], e, w))
        e = on_walls(fx, 'nut', 'type %s; blending max; value uniform 0;' % typ)
        w = on_walls(fx, 'nut', 'type %s; blending binomial; value uniform 0;' % typ)
        arms.append(rows.arm('nut_walls_max', 'nut', rows.walls(fx)[0], e, w))
        return arms, {'constant': viscous(fx)}
    return b


def b_omega_blending(fx, base):
    """omegaWallFunction on every wall with each blender but its default, binomial with n 2: stepwise (the viscous omega
    and no G below yPlusLam, omegaWallFunctionFvPatchScalarField.C:238-256, :333), max, exponential and tanh, and binomial
    with n 3. Wrong: the same walls without `blending` (and `n`)"""
    p = rows.walls(fx)
    plain = on_walls(fx, 'omega', 'type omegaWallFunction; value uniform 1;')
    arms = []
    for blender in ('stepwise', 'max', 'exponential', 'tanh'):
        e = on_walls(fx, 'omega', 'type omegaWallFunction; blending %s; value uniform 1;' % blender)
        arms.append(rows.arm('omega_walls_' + blender, 'omega', p[0], e, plain))
    e = on_walls(fx, 'omega', 'type omegaWallFunction; blending binomial; n 3; value uniform 1;')
    arms.append(rows.arm('omega_walls_binomial_n3', 'omega', p[0], e, plain))
    return arms, {'constant': viscous(fx)}


def b_epsilon_blending(fx, base):
    """epsilonWallFunction on every wall with each blender but its default, stepwise: binomial (n 2 by default), max,
    exponential and tanh (epsilonWallFunctionFvPatchScalarField.C:236-327). Wrong: the same walls without `blending`.
    max(epsilonVis, epsilonLog) is the viscous value only below y+ = 2 kappa/sqrt(Cmu) = 2.73 (their ratio is 2.73/y+),
    and stepwise without lowReCorrection takes the log value there: the row runs the viscosity twice the other rows' (the
    module's docstring) so that a good share of the wall faces sit below 2.73"""
    p = rows.walls(fx)
    plain = on_walls(fx, 'epsilon', 'type epsilonWallFunction; value uniform 1;')
    arms = []
    for blender in ('binomial', 'max', 'exponential', 'tanh'):
        e = on_walls(fx, 'epsilon', 'type epsilonWallFunction; blending %s; value uniform 1;' % blender)
        arms.append(rows.arm('epsilon_walls_' + blender, 'epsilon', p[0], e, plain))
    return arms, {'constant': viscous(fx, 2)}


# ---------------------------------------------------------------------------------------------------------------------
# lowReCorrection: epsilonWallFunction and atmEpsilonWallFunction

def b_epsilon_low_re(fx, base):
    """epsilonWallFunction with lowReCorrection on every wall: below yPlusLam the viscous epsilon 2 k nuw/y^2 and no G
    (epsilonWallFunctionFvPatchScalarField.C:242-247, :338). Wrong: the same walls without it, the log value"""
    e = on_walls(fx, 'epsilon', 'type epsilonWallFunction; lowReCorrection true; value uniform 1;')
    w = on_walls(fx, 'epsilon', 'type epsilonWallFunction; value uniform 1;')
    # interFoam at the water's viscosity times 80, the other rows' factor, put an outlet face on inletOutlet's switch: OpenFOAM
    # against itself with the starting U moved by 1e-12 was 3.541e-03 (nut outlet) at step 20 (local OpenFOAM v2412,
    # 2026-12-16), the figure brae's gate showed (Arrhenius 6832774), the k and epsilon of the outlet cells three to five
    # rows up 11-15 % apart and the wall cells 1e-8. Times 100 (1.25 more): premise 1.504e-02, OpenFOAM against itself
    # 5.284e-13; times 120 (1.5 more), the nearby setting: premise 1.728e-02, OpenFOAM against itself 5.259e-13
    more = 1.25 if fx['fluid'] == 'twoPhase' else 1
    return [rows.arm('epsilon_walls_lowRe', 'epsilon', rows.walls(fx)[0], e, w)], {'constant': viscous(fx, more)}


def b_atm_epsilon_low_re(fx, base):
    """atmEpsilonWallFunction with lowReCorrection on every wall: below yPlusLam w 2 k nuw/(y + z0)^2 and no G (ATM
    atmEpsilonWallFunctionFvPatchScalarField.C:106-110). Wrong: the same walls without it"""
    e = on_walls(fx, 'epsilon', 'type atmEpsilonWallFunction; z0 uniform 0.01; lowReCorrection true; value uniform 1;')
    w = on_walls(fx, 'epsilon', 'type atmEpsilonWallFunction; z0 uniform 0.01; value uniform 1;')
    return [rows.arm('epsilon_walls_lowRe', 'epsilon', rows.walls(fx)[0], e, w)], {'constant': viscous(fx)}


# ---------------------------------------------------------------------------------------------------------------------
# boundNut: atmNutUWallFunction

def b_atm_nut_u_bound_nut(fx, base):
    """atmNutUWallFunction with boundNut false (its default is true, ATM atmNutUWallFunctionFvPatchScalarField.C:152) where
    the law's wall nut is negative: nut = magUpn kappa^2 y/log(Edash)^2 - nuw (:85-91), Edash = (y + z0)/(z0 + 1e-4), so
    with z0 1e-4 the law gives magUpn 1.4e-4 - nuw on the channel's first cells, below zero under the raised viscosity
    wherever magUpn is below 14 m/s (simpleFoam). max(nut, 0) is left out (:93-96). Wrong: the same walls without it,
    bounded at zero"""
    e = on_walls(fx, 'nut', 'type atmNutUWallFunction; z0 uniform 0.0001; boundNut false; value uniform 0;')
    w = on_walls(fx, 'nut', 'type atmNutUWallFunction; z0 uniform 0.0001; value uniform 0;')
    return [rows.arm('nut_walls_unbounded', 'nut', rows.walls(fx)[0], e, w)], {'constant': viscous(fx)}


# MEASURED with local serial OpenFOAM v2412 (row_gate.py --premise, 2026-12-16). The smallest PREMISE of each row over
# its arms and solvers: nutk blending 6.83e-04 (interFoam binomial; 7.07e-03 rhoCentralFoam, 1.47e-02 and above in the
# others), nutU blending 1.09e-02 (interFoam binomial), omega blending 1.46e-02 (interFoam binomial n 3), epsilon blending
# 3.98e-03 (simpleFoam max; pimpleFoam 4.48e-03, rhoSimpleFoam 7.22e-03, interFoam 2.10e-02), epsilon lowReCorrection
# 1.50e-02 (interFoam, at its own viscosity, b_epsilon_low_re; 22 and above in the others), atmEpsilon lowReCorrection
# 1.08e-02 (interFoam; 17 and above),
# atmNutU boundNut 0.81 (interFoam). OPENFOAM AGAINST ITSELF with the starting U moved by 1e-12 (relative), at the last
# step: 5.2e-14 (simpleFoam omega stepwise), 5.1e-14 (simpleFoam epsilon max), 9.0e-14 (pimpleFoam epsilon lowRe),
# 1.2e-13 (pimpleFoam atmNutU unbounded), 2.9e-13 (rhoSimpleFoam nutU exponential), 3.6e-13 (rhoSimpleFoam epsilon max),
# 8.1e-13 (interFoam nutk binomial), 9.3e-13 (interFoam omega stepwise), 5.2e-13 (interFoam atmEpsilon lowRe), 1.7e-12
# (rhoCentralFoam nutk tanh), 1.9e-12 (rhoCentralFoam omega tanh). A NEARBY SETTING, the viscosity 1.25 times higher:
# simpleFoam nutk premises 1.02e-02 to 2.83e-01, pimpleFoam epsilon 9.19e-03 to 6.13e-01, interFoam omega 1.07e-02 to
# 1.38 -- the premises move with the setting and none collapses: no arm sits on a lucky point
# ---------------------------------------------------------------------------------------------------------------------
# boundNut true: atmNutkWallFunction in rhoCentralFoam

def b_atm_nutk_bound_nut_sheared(fx, base):
    """rhoCentralFoam's atmNutkWallFunction with boundNut true where the law's wall nut is negative, max(nutw, 0)
    (ATM atmNutkWallFunctionFvPatchScalarField.C:101-104), z0 1e-300 read as 0 (the wall nut exactly -nu unbounded), in
    the stream sheared across the channel as the base row's nut_walls_unbounded arm runs it (rows.py b_atm_nutk, which
    carries the measurements). The other solvers gate the value in rows_fix3.py's atmNutkWallFunction-boundNut, on the
    uniform stream; in rhoCentralFoam that stream leaves OpenFOAM against itself 6.402e-09 apart at step 200 with the
    starting U moved by 1e-12 (local OpenFOAM v2412, 2026-12-16; premise 1.033e-03), too close to the bound to gate.
    Wrong: boundNut false, the default (:160)"""
    # MEASURED, sheared (local OpenFOAM v2412, 2026-12-16): premise 1.010e-03 (k top); OpenFOAM against itself with the
    # starting U moved by 1e-12, 1.056e-12 (p internal) at step 200
    walls_ = rows.walls(fx)
    bounded = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; boundNut true; value uniform 0;') for p in walls_]
    unbounded = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; boundNut false; value uniform 0;')
                 for p in walls_]
    a = rows.arm('nut_walls_bounded', 'nut', walls_[0], bounded, unbounded)
    rows_u = [rows.u_speed(fx) * (1 - 0.2 / 2 + 0.2 * (j + 0.5) / fixtures.NY) for j in range(fixtures.NY)]
    cells = fixtures.NX * fixtures.NY
    inflow = 'nonuniform List<vector> %d(%s)' % (fixtures.NY, ' '.join('(%r 0 0)' % u for u in rows_u))
    a['edits'] = bounded + [('U', 'inlet', 'type fixedValue; value %s;' % inflow)]
    a['wrong'] = unbounded + [('U', 'inlet', 'type fixedValue; value %s;' % inflow)]
    a['internal'] = {'U': 'nonuniform List<vector> %d(%s)' % (cells, ' '.join('(%r 0 0)' % rows_u[c // fixtures.NX]
                                                                               for c in range(cells)))}
    return [a]


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
KE = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam'

# Restart on every row: none of the keys is state, but each must survive brae's own write (OpenFOAM writes `blending` always
# and `n` under binomial, wallFunctionBlenders.C:88-96; lowReCorrection when true, epsilonWallFunctionFvPatchScalarField.C
# :357; boundNut when false, atmNutUWallFunctionFvPatchScalarField.C:107), and a writer that drops one restarts on the
# default
TYPES = {
    'nutkWallFunction-blending': ('ras', b_nut_blending('nutkWallFunction'), ALL, True),
    'nutUWallFunction-blending': ('ras', b_nut_blending('nutUWallFunction'), ALL, True),
    'omegaWallFunction-blending': ('ras', b_omega_blending, ALL, True),
    'epsilonWallFunction-blending': ('ke', b_epsilon_blending, KE, True),
    'epsilonWallFunction-lowReCorrection': ('ke', b_epsilon_low_re, KE, True),
    'atmEpsilonWallFunction-lowReCorrection': ('ke', b_atm_epsilon_low_re, KE, True),
    'atmNutUWallFunction-boundNut': ('ras', b_atm_nut_u_bound_nut, ALL, True),
    'atmNutkWallFunction-boundNut-sheared': ('ras', b_atm_nutk_bound_nut_sheared, 'rhoCentralFoam', True),
}
