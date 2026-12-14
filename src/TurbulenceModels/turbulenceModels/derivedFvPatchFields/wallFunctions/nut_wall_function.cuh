#pragma once
// nutkWallFunction (OpenFOAM v2412, STEPWISE blender), turbulent viscosity nut at a wall.
//   yPlus = Cmu^0.25 * y * sqrt(k_nearWall) / nu       (y = near-wall distance)
//   nut   = (yPlus > yPlusLam) ? nu*yPlus*kappa/log(max(E*yPlus, 1+1e-4)) - nu : 0
// y is the near-wall distance (OF turbModel.y() = wallDist field), passed in by the caller.
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include <vector>

namespace brae {

// WHICH member of the family a patch carries. OpenFOAM keeps this on the nut PATCH FIELD and
// dispatches through the virtual calcNut() (nutWallFunctionFvPatchScalarField.C:182); brae reads the
// type at createFields, where the dictionary still has it, and carries this code. It lives here rather
// than in solver_controls.cuh so the turbulence closures can dispatch without pulling in a solver
// header -- and so the host closure, the device kernel and the legacy drivers cannot drift apart about
// what a case asked for. The integer values match wallProductionG0's existing `nutWall` codes.
// NutkRough is appended so the existing codes keep their values. The kOmegaSST closures carry it on both
// loops -- the host's correctNutField (kOmegaSST_cpp.cu) and the device's wallNutDispatchKernel (kOmegaSST.cu,
// through nutkRoughWallValue below); kEpsilon's reader refuses it before any closure is built.
// AtmNutk is appended the same way: the kOmegaSST closures carry it on both loops (atmNutkWallValue below).
enum class NutWall { Nutk = 0, Spalding = 1, Blended = 2, NutU = 3, LowRe = 4, NutkRough = 5, AtmNutk = 6 };

// Single source of truth for the OF nutkWallFunction value (the log-law wall viscosity, 0 in the viscous sublayer).
// Shared by the host nutkWallFunction below AND the device wall kernels (kEpsilon wallFnKernel/boundaryNutKernel,
// kOmegaSST wallOmegaG0Kernel) so the wall-nut physics has ONE definition, not four copies. BRAE_HD (__host__
// __device__) so it compiles identically on both; log/fmax resolve to CUDA's libdevice on the GPU and glibc on the
// host, and those are NOT the same function to the last bit: MEASURED on 2,000,000 arguments from
// nutkRoughWallFunction's own range, the device differs from glibc in log on 972, sin on 114,965 and pow on
// 491,803 (sm_121, CUDA 13.0). A device wall nut therefore carries a last-bit difference from the host's on some
// faces, whatever its operand order. yPlus = Cmu^0.25 * y * sqrt(k_nearWall) / nu (see yPlusWall).
BRAE_HD inline scalar nutkWallFunctionValue(scalar yPlus, scalar nu, scalar yplLam, scalar kappa, scalar E)
{
    return (yPlus > yplLam) ? (nu * yPlus * kappa / log(fmax(E * yPlus, scalar(1.0 + 1e-4))) - nu) : scalar(0.0);
}
BRAE_HD inline scalar yPlusWall(scalar Cmu25, scalar y, scalar kNearWall, scalar nu) { return Cmu25 * y * sqrt(kNearWall) / nu; }

// nutkRoughWallFunction's calcNut for ONE face (nutkRoughWallFunctionFvPatchScalarField.C:58-127), for the device
// wall kernel, transcribed line by line from the gated HOST nutkRoughWallFunction (nut_wall_function.cu) -- NOT
// built from yPlusWall or nutkWallFunctionValue: its yPlus rounds as (Cmu25*sqrt(k))*y/nu, it has no yPlusLam
// switch, and its max/min are Foam::max/min's comparisons, which fmax is not on a NaN. Cs*KsPlus is ONE rounded
// product before the branch, as the host computes it (its object code: fmul, then fadd); __dmul_rn keeps nvcc from
// fusing it into the add that follows (unpinned, 3 of 37,750 synthetic faces in the KsPlus >= 90 regime differ
// from the host; pinned, none). The pow/sin/log above are libdevice's (see nutkWallFunctionValue): against the host
// on 400,000 synthetic faces, 580 differ, 579 of them in the 2.25-90 regime, worst 1.5e-13 relative -- a
// cancellation in nu*(yPlus*kappa/log(m) - 1) scaling a last-bit difference. `nutPrev` is the patch's stored value
// as correctNut is entered -- the
// previous call's output, or the file's before the first -- which the limiter is relative to. `Cmu25` is
// sqrt(sqrt(Cmu)), pow025 (Scalar.H:368-371), as the host forms it.
BRAE_HD inline scalar nutkRoughWallValue(
    scalar Cmu25,
    scalar kNearWall,
    scalar y,
    scalar nu,
    scalar nutPrev,
    scalar Ks,
    scalar Cs,
    scalar kappa,
    scalar E)
{
    const scalar uStar = Cmu25*sqrt(kNearWall);
    const scalar yPlus = uStar*y/nu;
    const scalar KsPlus = uStar*Ks/nu;
    scalar Edash = E;
    if (scalar(2.25) < KsPlus)
    {
#ifdef __CUDA_ARCH__
        const scalar csk = __dmul_rn(Cs, KsPlus);
#else
        const scalar csk = Cs*KsPlus;
#endif
        const scalar fn = (KsPlus < scalar(90.0))
            ? pow((KsPlus - scalar(2.25))/scalar(87.75) + csk, sin(scalar(0.4258)*(log(KsPlus) - scalar(0.811))))
            : (scalar(1.0) + csk);
        Edash /= fn;
    }
    const scalar limiting = (nutPrev > nu) ? nutPrev : nu;
    const scalar a = Edash*yPlus;
    const scalar m = (a > scalar(1+1e-4)) ? a : scalar(1+1e-4);
    const scalar v = nu*(yPlus*kappa/log(m) - scalar(1));
    const scalar lo = (v < 2*limiting) ? v : 2*limiting;
    return (lo > scalar(0.5)*limiting) ? lo : scalar(0.5)*limiting;
}

// atmNutkWallFunction's calcNut for ONE face, line by line (atmNutkWallFunctionFvPatchScalarField.C:89-103): uStar,
// then yPlus = uStar*y/nu, Edash = (y + z0)/z0, nut = nu*(yPlus*kappa/log(max(Edash, 1 + 1e-4)) - 1), and with
// boundNut max(nut, 0). No yPlusLam switch and no blending: calcNut consults neither. Cmu25 is pow025(Cmu)
// (Scalar.H:368-371), sqrt(sqrt(Cmu)), the patch's own Cmu; max is Foam::max's comparison.
BRAE_HD inline scalar atmNutkWallValue(
    scalar Cmu25,
    scalar kNearWall,
    scalar y,
    scalar nu,
    scalar z0,
    scalar kappa,
    bool boundNut)
{
    const scalar uStar = Cmu25*sqrt(kNearWall);
    const scalar yPlus = uStar*y/nu;
    const scalar Edash = (y + z0)/z0;
    const scalar m = (Edash > scalar(1 + 1e-4)) ? Edash : scalar(1 + 1e-4);
    const scalar nutw = nu*(yPlus*kappa/log(m) - scalar(1));
    if (boundNut)
    {
        return (nutw > scalar(0)) ? nutw : scalar(0);
    }
    return nutw;
}

// atmNutkWallFunction (OpenFOAM atmosphericModels): atmospheric ROUGH-wall nut using surface roughness length z0.
// Same k-based friction velocity as nutk (yPlus = Cmu^0.25*sqrt(k)*y/nu) but the log uses the roughness blend
// Edash = (y+z0)/z0 instead of the smooth-wall E*yPlus, and there is no viscous-sublayer cut-off:
//   nut = nu*(yPlus*kappa/log(max(Edash, 1+1e-4)) - 1);  boundNut -> max(nut, 0)  (OF atmNutkWallFunction.C).
BRAE_HD inline scalar atmNutkWallFunctionValue(scalar yPlus, scalar y, scalar z0, scalar nu, scalar kappa, bool boundNut)
{
    // no floor on z0: OpenFOAM's has none (.C:96), and its z0 of 0 makes Edash infinite and the wall nut -nu
    const scalar Edash = (y + z0) / z0;
    const scalar nutw  = nu * (yPlus * kappa / log(fmax(Edash, scalar(1.0 + 1e-4))) - scalar(1.0));
    return boundNut ? fmax(nutw, scalar(0.0)) : nutw;
}
// atmNutkWallFunction on the k-based path's walls: whether the walls carry it (the nut patch TYPE), and the dictionary's z0
// and boundNut (atmNutkWallFunctionFvPatchScalarField.C:150-161). The law is selected by the type, not by z0 > 0: OpenFOAM
// reads a z0 within 1e-300 of zero as 0 (Scalar.C:104-109) and runs the law on it, Edash infinite and the wall nut -nu.
// On the bc_rows atmNutkWallFunction arm nut_walls_unbounded (z0 uniform 1e-300, OpenFOAM's 0) a selection by z0 > 0 runs
// nutkWallFunction's smooth law. CONTROL BRAE_CONTROL_ATM_SELECT_BY_Z0=1 (selectNutWall): by z0 > 0, as before
struct AtmNutkWall
{
    bool   on = false;
    scalar z0 = 0;
    bool   boundNut = false;
};

// Wall nut for the k-based family: atmNutkWallFunction (rough) on the walls that carry it, else nutkWallFunction (smooth
// log law)
BRAE_HD inline scalar kBasedWallNut(scalar yPlus, scalar y, AtmNutkWall atm, scalar nu, scalar yplLam, scalar kappa, scalar E)
{
    return atm.on ? atmNutkWallFunctionValue(yPlus, y, atm.z0, nu, kappa, atm.boundNut)
                  : nutkWallFunctionValue(yPlus, nu, yplLam, kappa, E);
}

// Velocity-based wall nut, SINGLE source of truth shared by the momentum wall kernels (spaldingNutKernel/
// blendedNutKernel) AND the near-wall production G0, so the wall shear and the k-production use the SAME nutw
// (exactly as OpenFOAM). magUp = |U_cell - U_wall|, magGradU = |snGrad U| = magUp*deltaCoeffs; nutSeed warm-starts
// the iteration (pass 0 for a cold start). BRAE_HD: identical on host + device.
//
// nutUSpaldingWallFunction, one face, OpenFOAM's calcUTau (nutUSpaldingWallFunctionFvPatchScalarField.C:105-180): Newton on
// Spalding's law from ut = sqrt((nutSeed + nu)*magGradU), nutSeed the patch's own nut as it stands (`nutw = *this`), while ut stays
// above ROOTVSMALL, a step moves uTau by more than `tolerance` of itself, and fewer than `iters` steps were taken. err is the last
// step's relative change (0 when the seed is not above ROOTVSMALL, as calcUTau leaves it). Expression for expression OpenFOAM's,
// sqr(kUu) taken first; ROOTVSMALL is doubleScalar.H's 1e-150
BRAE_HD inline scalar spaldingUTau(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed,
                                   scalar tolerance, int iters, scalar& err)
{
    const scalar rootVSmall = scalar(1e-150);
    err = scalar(0);
    scalar ut = sqrt((nutSeed + nu)*magGradU);
    if (!(rootVSmall < ut)) return scalar(0);
    int iter = 0;
    do
    {
        const scalar kUu = fmin(kappa*magUp/ut, scalar(50));
        const scalar fkUu = exp(kUu) - scalar(1) - kUu*(scalar(1) + scalar(0.5)*kUu);
        const scalar f = -ut*y/nu + magUp/ut + scalar(1.0)/E*(fkUu - scalar(1.0)/scalar(6.0)*kUu*(kUu*kUu));
        const scalar df = y/nu + magUp/(ut*ut) + scalar(1.0)/E*kUu*fkUu/ut;
        const scalar uTauNew = ut + f/df;
        err = fabs((ut - uTauNew)/ut);
        ut = uTauNew;
    }
    while (ut > rootVSmall && err > tolerance && ++iter < iters);
    return fmax(scalar(0), ut);
}

// nutUSpaldingWallFunction::calcNut, one face (nutUSpaldingWallFunctionFvPatchScalarField.C:52-90): nutw = max(0, uTau^2/(magGradU +
// ROOTVSMALL) - nu) with the patch's own `tolerance` and `maxIter` (OpenFOAM's defaults 0.01 and 10, .C:256-257), and, when the
// tolerance is not 0.01, the face KEEPS its seed if one step from it already moves uTau by less than the tolerance (.C:69-90).
// magUp = |U_cell - U_wall|, magGradU = |snGrad U|. SINGLE source of the law for the momentum wall kernels (spaldingNutKernel) and
// the host closure. brae stopped every Newton at 0.01 and 10 whatever the patch said, and had no keep branch: the official
// occDrivAerStaticMesh sets `tolerance 1e-9` on every car wall (brief 2026-11-11 #18, the execution audit). BRAE_HD: identical on
// host and device
BRAE_HD inline scalar spaldingNutValue(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed,
                                       scalar tolerance, int maxIter)
{
    scalar err = scalar(0);
    const scalar uTau = spaldingUTau(magUp, magGradU, y, nu, kappa, E, nutSeed, tolerance, maxIter, err);
    scalar nutw = fmax(scalar(0), uTau*uTau/(magGradU + scalar(1e-150)) - nu);
    if (tolerance != scalar(0.01))
    {
        scalar err1 = scalar(0);
        spaldingUTau(magUp, magGradU, y, nu, kappa, E, nutSeed, tolerance, 1, err1);
        if (err1 < tolerance) nutw = nutSeed;
    }
    return nutw;
}
// nutUWallFunction (OF nutUWallFunctionFvPatchScalarField, STEPWISE blender -- the default set by
// wallFunctionBlenders(dict, blenderType::STEPWISE, 4)).
//
// yPlus comes from a fixed-point iteration on the log law rather than a Newton solve for uTau:
//     kappaRe = kappa*magUp*y/nuw
//     yp <- (kappaRe + yp)/(1 + log(E*yp))     seeded at yPlusLam, tol 0.01/yPlusLam, at most 10 passes
// then
//     nutVis = nuw
//     nutLog = nuw*yPlus*kappa/log(max(E*yPlus, 1 + 1e-4))
//     nutw   = (yPlus > yPlusLam ? nutLog : nutVis) - nutVis
// The trailing subtraction is OF's `nutw -= nutVis`, so the viscous branch returns exactly 0 and the log
// branch returns the TURBULENT part only.
// yPlusLam: the fixed point of yPlusLam = log(E*yPlusLam)/kappa (OF wallFunctionCoefficients). One
// definition, shared by the nut wall functions and epsilonWallFunction's lowReCorrection branch.
scalar yPlusLam(scalar kappa, scalar E);

BRAE_HD inline scalar nutUWallValue(scalar magUp, scalar y, scalar nu, scalar kappa, scalar E, scalar yPlusLam)
{
    if (!(magUp > scalar(0)) || !(y > scalar(0)) || !(nu > scalar(0))) return scalar(0);
    const scalar kappaRe = kappa * magUp * y / nu;
    scalar yp = yPlusLam;
    const scalar ryPlusLam = scalar(1) / yPlusLam;
    for (int it = 0; it < 10; ++it)
    {
        const scalar last = yp;
        yp = (kappaRe + yp) / (scalar(1) + log(fmax(E * yp, scalar(1e-300))));
        if (fabs(ryPlusLam * (yp - last)) <= scalar(0.01)) break;
    }
    const scalar yPlus = fmax(scalar(0), yp);
    if (yPlus <= yPlusLam) return scalar(0);                       // viscous branch: nutVis - nutVis
    const scalar nutLog = nu * yPlus * kappa / log(fmax(E * yPlus, scalar(1) + scalar(1e-4)));
    return fmax(scalar(0), nutLog - nu);
}

// nutUBlendedWallFunction: binomial n=4 blend of viscous/log velocity scales (OF, 10 iters, tol 1e-3, under-relaxed).
BRAE_HD inline scalar blendedNutValue(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed)
{
    scalar ut = sqrt((nutSeed + nu) * magGradU);   // warm seed
    if (ut > scalar(1e-300) && magGradU > scalar(1e-300) && magUp > scalar(1e-300))
    {
        scalar err = scalar(1e30);
        for (int it = 0; it < 10 && err > scalar(1e-3); ++it)
        {
            const scalar yPlus   = fmax(y * ut / nu, scalar(1e-300));
            const scalar uTauVis = magUp / yPlus;
            const scalar uTauLog = kappa * magUp / log(fmax(E * yPlus, scalar(1.0 + 1e-4)));
            const scalar v2 = uTauVis * uTauVis, l2 = uTauLog * uTauLog;
            const scalar utNew = sqrt(sqrt(v2*v2 + l2*l2));   // (uTauVis^4 + uTauLog^4)^(1/4)
            err = fabs(ut - utNew) / (ut + scalar(1e-300));
            ut  = scalar(0.5) * (ut + utNew);
        }
    }
    const scalar uTau = fmax(scalar(0.0), ut);
    return fmax(scalar(0.0), uTau*uTau / (magGradU + scalar(1e-300)) - nu);
}

// Shared near-wall production for the kEpsilon and kOmegaSST wall functions: compute nutw + |grad(U)|_wall and
// RETURN this face's turbulence-production contribution. The term is IDENTICAL for both models (this enforces
// that by construction, the komega wall kernel used to carry a hand-copy); each caller then adds only its
// distinct eps0 / omega0 term.
//
// It used to atomicAdd straight into G0[c]. It returns instead, so the caller -- which now owns a whole cell
// and iterates that cell's wall faces in a fixed order -- accumulates in a register and writes once. Same
// arithmetic, no atomics, and the result no longer depends on face scheduling order.
// nutWall: 0 = nutkWallFunction (k-based), 1 = nutUSpalding, 2 = nutUBlended (velocity-based),
// 3 = nutUWallFunction, 4 = nutLowRe (exactly zero) -- MUST match the
// momentum wall-shear choice (ctl.nutWall) so the near-wall production uses the same nutw OpenFOAM does.
__device__ inline scalar wallProductionG0(
    int c,
    int wf,
    scalar y,
    scalar dc,
    scalar kc,
    scalar invNwC,
    const scalar* wux,
    const scalar* wuy,
    const scalar* wuz,
    const scalar* Ux,
    const scalar* Uy,
    const scalar* Uz,
    scalar nu,
    scalar yplLam,
    scalar Cmu25,
    scalar kappa,
    scalar E,
    AtmNutkWall atm,     // on -> atmNutkWallFunction (rough) for the k-based path; off -> nutkWallFunction (smooth)
    int nutWall)
{
    const scalar dux = (wux[wf]-Ux[c])*dc, duy = (wuy[wf]-Uy[c])*dc, duz = (wuz[wf]-Uz[c])*dc;
    const scalar magG = sqrt(dux*dux + duy*duy + duz*duz);   // |snGrad U| = magGradU
    scalar nutw;
    if (nutWall == 4)                                        // nutLowReWallFunction: calcNut() is Zero,
        nutw = scalar(0.0);                                  // unconditionally (OF .C:38-42)
    else if (nutWall == 0)                                   // k-based: nutk (smooth) or atmNutk (rough, atm.on)
        nutw = kBasedWallNut(yPlusWall(Cmu25, y, kc, nu), y, atm, nu, yplLam, kappa, E);
    else if (nutWall == 3)                                   // nutUWallFunction (log-law yPlus, stepwise)
    {
        const scalar magUp = magG / fmax(dc, scalar(1e-300));
        nutw = nutUWallValue(magUp, y, nu, kappa, E, yplLam);
    }
    else                                                     // velocity-based: magUp = |U_cell - U_wall| = magG/dc
    {
        const scalar magUp = magG / fmax(dc, scalar(1e-300));
        // OPEN (brief 2026-11-11 #18, defect D2): omegaWallFunction and epsilonWallFunction read the STORED wall nut here
        // (turbModel.nut(patchi)); this recompute from a zero seed is the public legacy closure's own, so it takes OpenFOAM's
        // default controls, not the patch's. Callers that pass the stored nut (nutwStored) never reach it
        nutw = (nutWall == 1) ? spaldingNutValue(magUp, magG, y, nu, kappa, E, scalar(0.0), scalar(0.01), 10)
                              : blendedNutValue (magUp, magG, y, nu, kappa, E, scalar(0.0));
    }
    return invNwC * (nutw + nu) * magG * Cmu25 * sqrt(kc) / (kappa * y);
}

std::vector<scalar> nutkWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    scalar nu,
    scalar Cmu = 0.09,
    scalar kappa = 0.41,
    scalar E = 9.8);

// PER-FACE nu. The incompressible lineage has one kinematic viscosity for the whole domain; the
// compressible one has mu(T)/rho, which differs face by face along a wall with a temperature gradient --
// and nutkWallFunction is written in terms of nu_w, the value AT the face, not a case constant. An
// overload rather than a changed signature so every existing caller keeps the scalar it already passes.
std::vector<scalar> nutkWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    const std::vector<scalar>& nuFace,
    scalar Cmu = 0.09,
    scalar kappa = 0.41,
    scalar E = 9.8);

// nutkRoughWallFunction::calcNut (nutkRoughWallFunctionFvPatchScalarField.C:58-127), HOST. NOT nutk with a
// modified E: it has no yPlusLam branch, it keeps the log law's `- 1` (the turbulent part only), and it is
// clamped to [0.5*L, 2*L] with L = max(the patch's PREVIOUS value, nuw) -- so it carries history, and the
// first call (validate) reads the case file's `value`. Every expression in OpenFOAM's order, which is not
// nutk's: yPlus is (uStar*y)/nuw with uStar = Cmu25*sqrt(k), where yPlusWall is ((Cmu25*y)*sqrt(k))/nu, and
// Cmu25 is pow025 = sqrt(sqrt(Cmu)) (Scalar.H:368-371). Ks and Cs are the patch's per-face fields.
std::vector<scalar> nutkRoughWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    const std::vector<scalar>& nuFace,
    const std::vector<scalar>& nutPrev,
    const std::vector<scalar>& Ks,
    const std::vector<scalar>& Cs,
    scalar Cmu,
    scalar kappa,
    scalar E);

} // namespace brae
