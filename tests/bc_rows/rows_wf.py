"""The wall-function family (unit U06): one row per (solver, type) for the wall functions rows.py does not define, each
arm the condition on the fixture's walls and its nearest plausible wrong form (the user's decision D5, 2026-12-14).
rows.py reads TYPES here (unit_types); the wall functions rows.py already defines (nutUWallFunction,
nutUBlendedWallFunction, nutLowReWallFunction) take their further solvers in rows.py's own lists.

Every behaviour cited is OpenFOAM v2412's: src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/
for the nut and k families (WF below), src/atmosphericModels/derivedFvPatchFields/wallFunctions/ for the atm family
(ATM below), src/thermoTools/derivedFvPatchFields/wallFunctions/alphatWallFunctions/ for alphat.

A nut wall function goes on every wall, as a case that uses it does (rows.b_nut_wf: the incompressible and rhoSimpleFoam
drivers apply one nut wall function to every wall and refuse two different ones by name); so do the k, epsilon, omega
and alphat ones here, whose OpenFOAM classes act per patch (epsilon's and omega's through the master patch's
calculateTurbulenceFields, which visits every patch of the family).

THE FIXTURE'S FIRST CELLS. The wall cell's centre is 0.5/16/2 = 0.015625 m off the wall. At the inlet's k (fixtures.
turbulence_inlet) the friction velocity Cmu^0.25 sqrt(k) is 0.34 m/s in the incompressible channel (nu 1e-5), 0.67 in
rhoSimpleFoam's (nu ~1.55e-5), 0.0067 in interFoam's water (nu 1e-6) and 20 in rhoCentralFoam's (nu ~1.55e-5 at the
inlet's density); a roughness height below is chosen per fluid so that KsPlus = uStar Ks/nu lies in the transitional
regime, 2.25 < KsPlus < 90, where the roughness function is the pow/sin (nutk) or log/sin (nutU) form, the branch with
the most arithmetic in it.
"""
import math

import fixtures
import rows


# KsPlus ~ 30, 20, 13 and 25 at the inlet's k (the module's docstring)
ROUGHNESS = {'incompressible': 1e-3, 'compressible': 5e-4, 'twoPhase': 2e-3, 'supersonic': 2e-5}


def roughness(fx):
    return ROUGHNESS[fx['fluid']]


# ---------------------------------------------------------------------------------------------------------------------
# nut: the roughness wall functions

def b_nutk_rough(fx, base):
    """nutkRoughWallFunction on every wall, Ks and Cs per face (PatchField, mandatory: nutkRoughWallFunctionFvPatchScalar
    Field.C:179-180): nut = nuw*(yPlus*kappa/log(max(Edash*yPlus, 1 + 1e-4)) - 1), Edash = E/fnRough(KsPlus, Cs) where
    2.25 < KsPlus (:95-99, the roughness function :37-55), limited to [0.5, 2] times max(the patch's previous nut, nuw)
    (:101-114), so the wall nut carries its history: a restart arm. Wrong: nutkWallFunction, the roughness left out"""
    ks = roughness(fx)
    e = [('nut', p, 'type nutkRoughWallFunction; Ks uniform %r; Cs uniform 0.5; value uniform 0;' % ks)
         for p in rows.walls(fx)]
    w = [('nut', p, 'type nutkWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)]


def b_nutu_rough(fx, base):
    """nutURoughWallFunction on every wall: yPlus from the fixed-point iteration with the roughness term G
    (nutURoughWallFunctionFvPatchScalarField.C:112-182, KsPlus = yPlus*roughnessHeight/y*roughnessFactor), then
    nut = nuw*(yPlus^2/Re - 1) above yPlusLam (:70-77). roughnessHeight, roughnessConstant and roughnessFactor are
    mandatory (:277-279), maxIter 10 and tolerance 1e-4 their defaults (:280-281). Wrong: nutUWallFunction, the roughness
    left out"""
    ks = roughness(fx)
    e = [('nut', p, 'type nutURoughWallFunction; roughnessHeight %r; roughnessConstant 0.5; roughnessFactor 1; '
                    'value uniform 0;' % ks) for p in rows.walls(fx)]
    w = [('nut', p, 'type nutUWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)]


def b_nutu_spalding(fx, base):
    """nutUSpaldingWallFunction on every wall: uTau from Newton on Spalding's law, seeded with the patch's own nut
    (nutUSpaldingWallFunctionFvPatchScalarField.C:105-196), nut = max(0, uTau^2/(magGradU + ROOTVSMALL) - nuw)
    (:38-91). Wrong: nutUWallFunction, the log law's fixed point in place of Spalding's"""
    return rows.b_nut_wf('nutUSpaldingWallFunction', 'nutUWallFunction')(fx, base)


# ---------------------------------------------------------------------------------------------------------------------
# nut: the tabulated wall function and its table

def spalding_yplus(up, kappa=0.41, E=9.8):
    ku = kappa * up
    return up + (math.exp(ku) - 1 - ku - ku * ku / 2 - ku ** 3 / 6) / E


def uplus_table(log10):
    """a uniformInterpolationTable of u+ against log10(Re) (Re = U y/nu = u+ y+), from Spalding's law; written with
    and without the log10 switch (uniformInterpolationTable.C:67-74, :101-104)"""
    x0 = 0.0
    dx = 0.05
    n = 141
    data = []
    for i in range(n):
        re = 10 ** (x0 + i * dx)
        lo, hi = 0.0, 100.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid * spalding_yplus(mid) < re:
                lo = mid
            else:
                hi = mid
        data.append(0.5 * (lo + hi))
    body = 'x0 %r;\ndx %r;\nlog10 %s;\nbound true;\ndata %d (%s);\n' % (
        x0, dx, 'true' if log10 else 'false', n, ' '.join('%.17g' % v for v in data))
    return body


def b_nut_tabulated(fx, base):
    """nutTabulatedWallFunction on every wall: nut = max(0, sqr(magUp/(uPlus(magUp*y/nuw) + ROOTVSMALL))/(magGradU +
    ROOTVSMALL) - nuw), u+ from the patch's uPlusTable in constant/ by interpolateLog10 (nutUTabulatedWallFunction
    FvPatchScalarField.C:37-86). The table here is Spalding's law, Re from 1 to 1e7. Wrong: the same table read
    without its log10 switch (a second copy, `log10 false`), Re taken as the table's abscissa itself"""
    e = [('nut', p, 'type nutTabulatedWallFunction; uPlusTable uPlusSpalding; value uniform 0;')
         for p in rows.walls(fx)]
    w = [('nut', p, 'type nutTabulatedWallFunction; uPlusTable uPlusSpaldingLinear; value uniform 0;')
         for p in rows.walls(fx)]
    constant = {
        'uPlusSpalding': fixtures.header('dictionary', 'uPlusSpalding') + uplus_table(True),
        'uPlusSpaldingLinear': fixtures.header('dictionary', 'uPlusSpaldingLinear') + uplus_table(False),
    }
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)], {'constant': constant}


# ---------------------------------------------------------------------------------------------------------------------
# k: the low-Reynolds wall function

def b_k_low_re(fx, base):
    """kLowReWallFunction on every wall: kw = (Ck/kappa*log(yPlus) + Bk)*uTau^2 above yPlusLam, the viscous form below,
    max(kw, SMALL) (kLowReWallFunctionFvPatchScalarField.C:138-197), Ceps2 1.9, Ck -0.416, Bk 8.366 and C 11 by
    default (:91-102). The fixture's first cells sit above yPlusLam. Wrong: kqRWallFunction, the cell's k on the wall"""
    k = rows.base_value(base, 'k', 'top')
    e = [('k', p, 'type kLowReWallFunction; value %s;' % k) for p in rows.walls(fx)]
    w = [('k', p, 'type kqRWallFunction; value %s;' % k) for p in rows.walls(fx)]
    return [rows.arm('k_walls', 'k', rows.walls(fx)[0], e, w)]


# ---------------------------------------------------------------------------------------------------------------------
# the atmospheric wall functions (libatmosphericModels: rows.spec loads it for an atm type)

Z0 = 'z0 uniform 0.01;'


def b_atm_epsilon(fx, base):
    """atmEpsilonWallFunction on every wall: epsilonWallFunction's master/weights with the cell's epsilon and G from the
    roughness length, Cmu75 k^1.5/(kappa (y + z0)) (ATM atmEpsilonWallFunctionFvPatchScalarField.C:37-116), z0 a
    PatchFunction1 (:172). Wrong: epsilonWallFunction, z0 left out"""
    e = [('epsilon', p, 'type atmEpsilonWallFunction; %s value uniform 1;' % Z0) for p in rows.walls(fx)]
    w = [('epsilon', p, 'type epsilonWallFunction; value uniform 1;') for p in rows.walls(fx)]
    return [rows.arm('epsilon_walls', 'epsilon', rows.walls(fx)[0], e, w)]


def b_atm_omega(fx, base):
    """atmOmegaWallFunction on every wall: omegaWallFunction's master/weights with omega = sqrt(k)/(Cmu25 kappa (y + z0))
    and G from the roughness length (ATM atmOmegaWallFunctionFvPatchScalarField.C:37-101), z0 a PatchFunction1 (:155).
    Wrong: omegaWallFunction, z0 left out"""
    e = [('omega', p, 'type atmOmegaWallFunction; %s value uniform 1;' % Z0) for p in rows.walls(fx)]
    w = [('omega', p, 'type omegaWallFunction; value uniform 1;') for p in rows.walls(fx)]
    return [rows.arm('omega_walls', 'omega', rows.walls(fx)[0], e, w)]


def b_atm_nut(fx, base):
    """atmNutWallFunction on every wall: nut = max(uStarU*uStarK*y/max(magUp, SMALL) - nuw, 0), uStarU = magUp
    kappa/log(max(Edash, 1 + SMALL)), Edash = (y + z0)/(z0 + z0Min), uStarK = Cmu25 sqrt(k) (ATM
    atmNutWallFunctionFvPatchScalarField.C:88-109), z0Min SMALL by default (:165-172). Wrong: nutkWallFunction, the
    class it derives from, z0 left out"""
    e = [('nut', p, 'type atmNutWallFunction; %s value uniform 0;' % Z0) for p in rows.walls(fx)]
    w = [('nut', p, 'type nutkWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)]


def b_atm_nut_u(fx, base):
    """atmNutUWallFunction on every wall: nut = sqr(uStar)/max(magUpn, 1e-6)*y - nuw, uStar = magUpn kappa/log(max(Edash,
    1 + 1e-4)), Edash = (y + z0)/(z0 + 1e-4), magUpn the cell velocity's tangential part (ATM
    atmNutUWallFunctionFvPatchScalarField.C:57-96), max(nut, 0) under boundNut, true by default (:152). Wrong:
    nutUWallFunction, the smooth law in place of the roughness length's"""
    e = [('nut', p, 'type atmNutUWallFunction; %s value uniform 0;' % Z0) for p in rows.walls(fx)]
    w = [('nut', p, 'type nutUWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('nut_walls', 'nut', rows.walls(fx)[0], e, w)]


# ---------------------------------------------------------------------------------------------------------------------
# alphat

def b_alphat_jayatilleke(fx, base):
    """compressible::alphatJayatillekeWallFunction on every wall: the thermal wall function with Jayatilleke's P
    function (alphatJayatillekeWallFunctionFvPatchScalarField.C:220-324), Prt 0.85, kappa 0.41 and E 9.8 by default
    (:179-181). The fixture's walls are heated, so T carries the wall's alphat. Wrong: compressible::alphatWallFunction,
    alphat = mut/Prt"""
    e = [('alphat', p, 'type compressible::alphatJayatillekeWallFunction; value uniform 0;') for p in rows.walls(fx)]
    w = [('alphat', p, 'type compressible::alphatWallFunction; value uniform 0;') for p in rows.walls(fx)]
    return [rows.arm('alphat_walls', 'alphat', rows.walls(fx)[0], e, w)]


TYPES = {
    # Spalding's Newton starts from the patch's own nut (nutUSpaldingWallFunctionFvPatchScalarField.C:135, :145), so the
    # wall nut carries its history: a restart arm
    'nutUSpaldingWallFunction': ('ras', b_nutu_spalding, 'rhoSimpleFoam interFoam rhoCentralFoam', True),
    'nutkRoughWallFunction': ('ras', b_nutk_rough, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'nutURoughWallFunction': ('ras', b_nutu_rough, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'nutTabulatedWallFunction': ('ras', b_nut_tabulated, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                 False),
    'kLowReWallFunction': ('ras', b_k_low_re, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmEpsilonWallFunction': ('ke', b_atm_epsilon, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'atmOmegaWallFunction': ('ras', b_atm_omega, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmNutWallFunction': ('ras', b_atm_nut, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmNutUWallFunction': ('ras', b_atm_nut_u, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'compressible::alphatJayatillekeWallFunction': ('ras', b_alphat_jayatilleke, 'rhoSimpleFoam rhoCentralFoam', False),
}
