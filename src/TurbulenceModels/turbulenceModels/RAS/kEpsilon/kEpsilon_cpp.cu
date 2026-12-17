// _cpp REFERENCE implementation -- see kEpsilon_cpp.cuh for the OpenFOAM provenance and the wall note.
#include "kEpsilon_cpp.cuh"
#include "pbicg.cuh"
#include "bound_cpp.cuh"
#include "limitedSchemes_cpp.cuh"
#include "nut_wall_function.cuh"
#include "near_wall_dist.cuh"
#include "pbicgstab.cuh"
#include "cellLimitedGrad_cpp.cuh"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace brae {
namespace cpu {
namespace kEpsilonRef {

namespace {

// D() and the full right-hand side of an assembled system, in the SAME form tools/dumpKEpsilon writes for
// OpenFOAM's: the diagonal including the boundary internalCoeffs, and the source with boundaryCoeffs
// folded into their face cells.
void captureSystem(
    const FvScalarMatrix&       M,
    const std::vector<FvPatch>& patches,
    std::vector<scalar>&        D,
    std::vector<scalar>&        S,
    std::vector<scalar>*        up = nullptr,
    std::vector<scalar>*        lo = nullptr)
{
    if (up) *up = M.upper;
    if (lo) *lo = M.lower;
    D = M.diag;
    S = M.source;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
        for (label i = 0; i < patches[pi].size; ++i)
        {
            const label c = patches[pi].faceCells[i];
            D[c] += M.internalCoeffs[pi][i];
            // a coupled patch's boundaryCoeffs are interface coefficients, not a source
            if (!patches[pi].coupled) S[c] += M.boundaryCoeffs[pi][i];
        }
}

// The case's div(phi,k)/div(phi,epsilon) convection matrix. Same shape as kOmegaSST_cpp.cu's
// divWithScheme: limitedLinear is a WEIGHT change, not a correction, so it goes through fvm::div's
// weighted overload; the limiter's gradient is the field's own Gauss gradient, which is what
// OpenFOAM's limitedSurfaceInterpolationScheme builds when the case names no gradScheme for it. The
// flux handed in is the equation's own -- compressibly the MASS flux, exactly what kEpsilon.C:255/276
// convect by, and the limiter reads its sign only.
//
// linearUpwind is the other shape: upwind's weights (it derives from upwind), plus the scheme's explicit
// correction, which gaussConvectionScheme::fvmDiv adds as fvm += fvc::surfaceIntegrate(faceFlux*corr)
// (gaussConvectionScheme.C:112-115). It belongs IN this function rather than beside it because it is
// part of the same fvm::div object OpenFOAM returns -- a stage capture of "the convection matrix" that
// left it out would be a different matrix from OpenFOAM's div(phi,k).
FvScalarMatrix divWithScheme(
    const SurfaceScalarField&     phi,
    const GeometricField<scalar>& vf,
    bool                          limitedLinear,
    scalar                        limiterCoeff,
    scalar                        limGradK,      // cellLimited k of the case's grad(<field>), 0 => none
    const PrimitiveMesh&          m,
    const FvGeometry&             g,
    const std::vector<FvPatch>&   patches,
    bool                          linearUpwind = false,
    scalar                        luGradK      = 0.0,   // cellLimited k of the gradient linearUpwind NAMES
    // the base scheme of grad(<field>) for the limiter: leastSquares, or Gauss linear (see the kOmegaSST twin)
    bool                          limGradLeastSq = false)
{
    if (linearUpwind)
    {
        FvScalarMatrix M = fvm::div(phi.internal, phi.boundary, vf, m, patches);
        std::vector<std::vector<scalar>> vfb(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            vfb[pi] = vf.boundary[pi]->value();
        }
        // gradScheme_().grad(vf, gradSchemeName_) (linearUpwind.C:61-72): Gauss linear over the field's
        // own patch values, then the NAMED scheme's cellLimited limiter where it has one. The driver
        // refuses any other named gradient before this is reached.
        std::vector<vector> gradVf = fvc::gaussGrad(vf.internal, vfb, m, g, patches);
        if (luGradK > 0.0) cpu::cellLimitGrad(gradVf, vf.internal, vfb, luGradK, m, g, patches);
        // The caller SUBTRACTS what linearUpwindCorrection returns -- the sign note is in fvm.cuh. The
        // flux is the equation's own (compressibly the MASS flux), and it picks the upwind cell by
        // `faceFlux > 0` exactly as linearUpwind.C:74-79 does.
        std::vector<scalar> corr = fvm::linearUpwindCorrection<scalar, vector>(phi.internal, gradVf, m, g);
        fvm::addLinearUpwindCorrectionCoupled<scalar, vector>(corr, phi.boundary, gradVf, g, patches);
        for (label c = 0; c < m.nCells(); ++c) M.source[c] -= corr[c];
        return M;
    }
    if (!limitedLinear)
    {
        return fvm::div(phi.internal, phi.boundary, vf, m, patches);
    }
    std::vector<std::vector<scalar>> vfb(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        vfb[pi] = vf.boundary[pi]->value();
    }
    std::vector<vector> gradVf = limGradLeastSq ? fvc::leastSquaresGrad(vf.internal, vfb, m, g, patches)
                                                : fvc::gaussGrad(vf.internal, vfb, m, g, patches);
    // ...and the case's own limiter on that gradient. OpenFOAM resolves `grad(k)` through gradSchemes
    // like any other gradient (LimitedScheme.C:56-59), so a cellLimited entry limits the LIMITER's
    // gradient too. This took the raw Gauss gradient whatever the case said; the driver refuses a
    // gradient scheme brae does not compute, and passes the cellLimited coefficient through here.
    if (limGradK > 0.0) cpu::cellLimitGrad(gradVf, vf.internal, vfb, limGradK, m, g, patches);
    // ...and the SCHEME'S WEIGHTS ON EVERY COUPLED PATCH, which OpenFOAM takes from the same
    // surfaceScalarField's boundaryField (gaussConvectionScheme.C:105-108). Without them fvm::div
    // refuses a pair rather than giving it upwind's weight under the case's scheme name.
    const std::vector<std::vector<scalar>> pw =
        cpu::limitedSchemes::limitedLinearPatchWeights(phi.boundary, vf.internal, gradVf,
                                                       limiterCoeff, patches);
    return fvm::div(phi.internal, phi.boundary, vf,
                    cpu::limitedSchemes::limitedLinearWeights(phi.internal, vf, gradVf,
                                                              limiterCoeff, m, g),
                    m, patches, &pw);
}


// DkEff / DepsilonEff as OpenFOAM builds them: `nut_/sigma + nu()` is a volScalarField, so its BOUNDARY
// value comes from nut's OWN boundary, not from the adjacent cell. fvm::laplacian then takes that
// boundary value for the patch coefficients.
//
// brae's fvc::interpolate gives a surface field whose boundary is the CELL value, which is right for an
// extrapolatedCalculated field like rAU but wrong here: at pitzDaily's inlet OpenFOAM's nut_b is
// Cmu*k_b^2/eps_b = 8.5e-04 from the inlet's fixed k and epsilon, while the adjacent cell's nut is
// several times that. It is the same distinction the momentum path already makes with nuEffBnd -- the
// turbulence path simply never made it.
SurfaceScalarField effectiveDiffusivity(
    const std::vector<scalar>& nutCell,
    const std::vector<scalar>& nutBndFlatPerPatch,
    const GeometricField<scalar>& nutField,
    scalar sigma,
    scalar nu,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    // The compressible lineage multiplies the whole thing by rho and carries a nu that varies with T.
    // Null throughout is the incompressible reading and reproduces the previous arithmetic exactly.
    const std::vector<scalar>*              rho    = nullptr,
    const std::vector<std::vector<scalar>>* rhoBnd = nullptr,
    const std::vector<scalar>*              nuFld  = nullptr,
    const std::vector<std::vector<scalar>>* nuBnd  = nullptr,
    // OF's DkEff()/DepsilonEff(), i.e. WITHOUT the rho the compressible form multiplies in. Recorded for
    // comparison against the model's own, nothing more.
    std::vector<scalar>*                    DEffOut = nullptr)
{
    (void)nutBndFlatPerPatch;
    std::vector<scalar> D(nutCell.size());
    if (DEffOut) DEffOut->resize(nutCell.size());
    for (std::size_t c = 0; c < nutCell.size(); ++c)
    {
        const scalar nuc = nuFld ? (*nuFld)[c] : nu;
        if (DEffOut) (*DEffOut)[c] = nutCell[c] / sigma + nuc;
        D[c] = (nutCell[c] / sigma + nuc) * (rho ? (*rho)[c] : 1.0);
    }
    SurfaceScalarField sf = fvc::interpolate(D, m, g, patches);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (patches[pi].coupled)
        {
            // a coupled face keeps fvc::interpolate's value: DkEff's two CELLS, interpolated
            continue;
        }
        const std::vector<scalar>& nb = nutField.boundary[pi]->value();
        for (label i = 0; i < patches[pi].size; ++i)
        {
            const scalar nub = nuBnd ? (*nuBnd)[pi][i] : nu;
            sf.boundary[pi][i] = (nb[i] / sigma + nub) * (rhoBnd ? (*rhoBnd)[pi][i] : 1.0);
        }
    }
    return sf;
}

} // namespace

std::vector<scalar> GbyNu(const std::vector<tensor>& gradU)
{
    std::vector<scalar> out(gradU.size());
    for (std::size_t c = 0; c < gradU.size(); ++c)
    {
        const tensor& t = gradU[c];
        const scalar tr = t.xx + t.yy + t.zz;

        // devTwoSymm(t) = (t + t^T) - (2/3)*tr(t)*I
        const scalar d[9] =
        {
            2*t.xx - (2.0/3.0)*tr,
            t.xy + t.yx,
            t.xz + t.zx,
            t.yx + t.xy,
            2*t.yy - (2.0/3.0)*tr,
            t.yz + t.zy,
            t.zx + t.xz,
            t.zy + t.yz,
            2*t.zz - (2.0/3.0)*tr
        };
        const scalar gg[9] =
        {
            t.xx, t.xy, t.xz,
            t.yx, t.yy, t.yz,
            t.zx, t.zy, t.zz
        };

        scalar s = 0;
        for (int q = 0; q < 9; ++q)
        {
            s += gg[q] * d[q];
        }
        out[c] = s;
    }
    return out;
}


std::vector<scalar> correctNut(
    const std::vector<scalar>& k,
    const std::vector<scalar>& epsilon,
    const KEpsilonCoeffs& co)
{
    std::vector<scalar> out(k.size());
    for (std::size_t c = 0; c < k.size(); ++c)
    {
        out[c] = co.Cmu * k[c] * k[c] / epsilon[c];
    }
    return out;
}


void correct(
    const GeometricField<vector>& U,
    GeometricField<scalar>& k,
    GeometricField<scalar>& epsilon,
    GeometricField<scalar>& nutField,
    const SurfaceScalarField& phi,
    scalar nu,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    scalar relaxEps,
    scalar relaxK,
    scalar tol,
    scalar relTol,
    int maxIter,
    const KEpsilonCoeffs& co,
    KEResiduals* res,
    bool bounded,
    int dropTerm,
    const Compressible* comp,
    const cpu::fvOptions::OptionList* fvOpts,
    bool relaxEquationEps,
    bool relaxEquationK,
    bool constrainBeforeWall,
    bool   limitedLinear,
    scalar limiterCoeff,
    int    minIter,
    const NutWallSelection* nutSel,
    bool   linearUpwind,
    scalar luGradK,
    const LinearSolverChoice* which,
    const EqnSolveSetting* epsSolve,
    const EqnDivScheme* epsDiv,
    const EqnGradScheme* epsGrad)
{
    if (linearUpwind && limitedLinear)
        throw std::runtime_error(
            "kEpsilonRef::correct: linearUpwind and limitedLinear both requested for the turbulence "
            "convection -- a div entry names ONE scheme, so this is a caller defect, not a case.");
    const label nC = m.nCells();
    // The wall functions' Cmu/kappa/E are PER PATCH, from each field's own entry (WallFunctionCoeffs),
    // not the model's -- taken inside the patch loops below.
    std::vector<scalar>& nutF = nutField.internal;

    // fvc::grad(U) through the case's grad(U) scheme (kEpsilon.C:237): cellLimited where fvSchemes says so.
    std::vector<tensor> gradU = co.gradULeastSq ? fvc::leastSquaresGrad(U, m, g, patches)
                                               : fvc::gaussGrad(U, m, g, patches);
    if (co.gradULimitK > 0.0) cellLimitGrad(gradU, U, co.gradULimitK, m, g, patches);
    const std::vector<scalar> gByNu = GbyNu(gradU);
    // divU is the DILATATION, so it comes from the VOLUMETRIC flux -- which for the compressible lineage
    // is phi/interpolate(rho) and not the mass flux the div operator uses. `bounded` instead subtracts
    // the divergence of the EQUATION's own flux. In the incompressible lineage both are div(phi) and the
    // two lines below collapse to the one they replace.
    const SurfaceScalarField& phiVol = (comp && comp->phiByRho) ? *comp->phiByRho : phi;
    std::vector<scalar> divU;
    if (comp && comp->meshPhi)
    {
        // fvc::absolute(phi, U): phi + mesh.phi() on every face, the boundary included
        SurfaceScalarField phiAbs = phiVol;
        for (std::size_t f = 0; f < phiAbs.internal.size(); ++f)
        {
            phiAbs.internal[f] += comp->meshPhi->internal[f];
        }
        for (std::size_t pi = 0; pi < phiAbs.boundary.size(); ++pi)
        {
            for (std::size_t i = 0; i < phiAbs.boundary[pi].size(); ++i)
            {
                phiAbs.boundary[pi][i] += comp->meshPhi->boundary[pi][i];
            }
        }
        divU = fvc::div(phiAbs, m, g, patches);
    }
    else
    {
        divU = fvc::div(phiVol, m, g, patches);
    }
    const std::vector<scalar> divPhi =
        ((comp && comp->phiByRho) || (comp && comp->meshPhi)) ? fvc::div(phi, m, g, patches) : divU;

    // the flux inletOutlet and its relatives look up -- see Compressible::bcPhi
    const SurfaceScalarField& patchFlux = (comp && comp->bcPhi) ? *comp->bcPhi : phi;
    // EPSILON'S OWN CONVECTION SCHEME, resolved ONCE so the assembly, the `bounded` term and the stage
    // capture cannot read different answers. Absent it, epsilon's is k's -- which is what every caller
    // that still refuses a mismatch means.
    EqnDivScheme kDiv;
    kDiv.bounded = bounded;
    kDiv.limitedLinear = limitedLinear;
    kDiv.limiterCoeff = limiterCoeff;
    kDiv.linearUpwind = linearUpwind;
    kDiv.luGradK = luGradK;
    const EqnDivScheme eDiv = epsDiv ? *epsDiv : kDiv;
    // EPSILON'S OWN GRADIENT SCHEME. `co.gradKLeastSq`/`gradKLimitK` are k's; absent a second spec they
    // are epsilon's too, which is what every caller that still refuses a mismatch means.
    EqnGradScheme kGrad;
    kGrad.leastSquares = co.gradKLeastSq;
    kGrad.cellLimitK   = co.gradKLimitK;
    const EqnGradScheme eGrad = epsGrad ? *epsGrad : kGrad;

    // THE CASE'S LINEAR SOLVER, PER EQUATION. `fvMatrix::solve()` looks the dictionary up by FIELD name,
    // so `kFinal` and `epsilonFinal` may differ in every entry. `which`/`tol`/... are k's, as they always
    // were; `epsSolve` is epsilon's, and null means the caller has one setting for both.
    auto solveWith = [&](const FvScalarMatrix&      A,
                         std::vector<scalar>&       psi,
                         const LinearSolverChoice*  w,
                         scalar                     t,
                         scalar                     rt,
                         int                        mx,
                         int                        mn)
    {
        if (w && w->smoothSolver)
        {
            return smoothSolver(A, psi, m, patches, w->symmetric, t, rt, mx, mn, w->nSweeps);
        }
        if (w && w->pbicgDILU)
        {
            return pbicgDILU(A, psi, m, patches, t, rt, mx, mn);
        }
        return pbicgstab(A, psi, m, patches, t, rt, mx, mn);
    };
    auto solveScalar = [&](const FvScalarMatrix& A, std::vector<scalar>& psi)
    {
        return solveWith(A, psi, which, tol, relTol, maxIter, minIter);
    };
    // epsilon's. OpenFOAM solves epsilon FIRST and k second (kEpsilon.C:301 then :331), so this is the
    // first solve of the two, not the last.
    auto solveSecond = [&](const FvScalarMatrix& A, std::vector<scalar>& psi)
    {
        return epsSolve ? solveWith(A, psi, &epsSolve->which, epsSolve->tol, epsSolve->relTol,
                                    epsSolve->maxIter, epsSolve->minIter)
                        : solveWith(A, psi, which, tol, relTol, maxIter, minIter);
    };

    // alpha*rho on a cell: 1 in the incompressible lineage.
    auto rhoAt = [&](label c) { return (comp && comp->rho) ? (*comp->rho)[c] : scalar(1.0); };
    // fvm::ddt(alpha, rho, psi), EulerDdtScheme::fvmDdt: diag = rho*V/deltaT, source =
    // rho.oldTime()*psi.oldTime()*V/deltaT. psi.oldTime() is the field as this iteration started -- taken
    // HERE, before the wall function overwrites epsilon in its cells (those rows are pinned by setValues
    // afterwards, so what the source holds there is not seen by the solve). Zero under steadyState.
    // ...and under CrankNicolson the term is the scheme's own, added after the loops below with the
    // Euler line skipped; the caller keeps the old-old levels
    const bool cn = comp && comp->cn;
    if (cn)
    {
        if (!comp->cnDdt0Eps || !comp->cnDdt0K || !comp->epsOO || !comp->kOO
         || (comp->rho && !comp->rhoOO) || (comp->rhoOld && !comp->rhoOO))
            throw std::runtime_error(
                "brae kEpsilon: CrankNicolson needs the two ddt0 fields, k.oldTime().oldTime(), "
                "epsilon.oldTime().oldTime() and, with a density, rho.oldTime().oldTime(); the caller "
                "supplied fewer.");
        // A MOVING MESH takes the scheme's moving branch, fvmDdt(vf) under mesh().moving()
        // (CrankNicolsonDdtScheme.C:862-893): ddt0 weighted by V0 and V00, the source by V0. The density
        // forms' moving branches (:940-975, :1029-1065) are the same shape, but no case here reaches
        // them, so the variable lineage stays refused rather than run ungated.
        if (comp->V0 && !comp->V00)
            throw std::runtime_error(
                "brae kEpsilon: CrankNicolson's fvm::ddt on a moving mesh is the scheme's moving branch, "
                "which reads mesh().V00(); the caller supplied V0 alone.");
        if (comp->V0 && comp->rho)
            throw std::runtime_error(
                "brae kEpsilon: CrankNicolson's fvm::ddt(alpha, rho, psi) on a moving mesh under `density "
                "variable` (CrankNicolsonDdtScheme.C:1029-1065) is not gated; refused.");
    }
    const scalar rDeltaT = (comp && !cn) ? comp->rDeltaT : scalar(0);
    const std::vector<scalar> kOld   = (comp && comp->kOldIn)   ? *comp->kOldIn   : k.internal;
    std::vector<scalar> epsOld = (comp && comp->epsOldIn) ? *comp->epsOldIn : epsilon.internal;
    auto rhoOldAt = [&](label c) { return (comp && comp->rhoOld) ? (*comp->rhoOld)[c] : rhoAt(c); };

    std::vector<scalar> G(nC);
    for (label c = 0; c < nC; ++c)
    {
        G[c] = nutF[c] * gByNu[c];
    }

    if (res && res->captureStages)
    {
        res->gradU  = gradU;
        res->divU   = divU;
        res->divPhi = divPhi;
        res->gByNu  = gByNu;
        res->G      = G;     // BEFORE the wall replacement below, which is where OpenFOAM writes it too
    }

    // createAveragingWeights: count the adjacent faces that carry an epsilonWallFunction PATCH FIELD.
    // brae's boundary factory maps epsilonWallFunction to zeroGradient and applies the constraint here,
    // so the discriminator available at this level is the patch's own wall-ness together with epsilon's
    // BC category; patch type alone would also count a `wall` carrying a plain fixedValue epsilon.
    std::vector<label> nw(nC, 0);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!epsilon.boundary[pi]->isTurbulenceWallFunction()) continue;
        for (label i = 0; i < patches[pi].size; ++i)
        {
            ++nw[patches[pi].faceCells[i]];
        }
    }

    const std::vector<std::vector<scalar>> yWall = nearWallDist(m, g, patches);
    std::vector<scalar> eps0(nC, 0.0);
    std::vector<scalar> G0(nC, 0.0);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!epsilon.boundary[pi]->isTurbulenceWallFunction()) continue;

        const FvPatch& wp = patches[pi];
        const std::vector<scalar>& yw = yWall[pi];
        // nu AT THE WALL FACE. The incompressible lineage has one number for the whole domain; the
        // compressible one has mu(T)/rho, which differs face by face on a wall with a temperature
        // gradient -- and it is nu_w, not the cell's, that the wall function is written in terms of.
        auto nuAtFace = [&](label i)
        {
            return (comp && comp->nuBnd) ? (*comp->nuBnd)[pi][i] : nu;
        };
        std::vector<scalar> nuFace(wp.size);
        for (label i = 0; i < wp.size; ++i) nuFace[i] = nuAtFace(i);
        // THE STORED WALL nut, NOT A FRESH ONE. OpenFOAM's epsilon/omegaWallFunction::calculate takes
        // nutw = refCast<nutWallFunctionFvPatchScalarField>(turbModel.nut().boundaryField()[patchi])
        // and reads nutw[facei] -- the patch VALUES, last written by the previous correctNut() (or by
        // validate() at construction) from THAT call's k and nu_w. This recomputed nutkWallFunction from
        // the current k and nu_w instead: exact on a converged state (the closure gate feeds one, 1e-15)
        // and 5.4e-05 off at iteration 1 on rhoKE, where rho_b along the wall has moved since
        // construction -- OpenFOAM's stored value is uniform per wall there. That fed G0 in every wall
        // cell and left k 1e-06 off while p, T, U and the second scalar sat at 1e-12; on kOmegaSST it
        // compounded into a 1e-03 trajectory drift by iteration 10.
        const std::vector<scalar>& nutw = nutField.boundary[pi]->value();
        const std::vector<vector>& Uw = U.boundary[pi]->value();
        // epsilonWallFunction's OWN coefficients (wallCoeffs_, epsilonWallFunctionFvPatchScalarField.C:192-195).
        const WallFunctionCoeffs& wc = epsilon.boundary[pi]->wallCoeffs();
        const scalar Cmu25 = std::pow(wc.Cmu, 0.25);
        const scalar Cmu75 = std::pow(wc.Cmu, 0.75);
        const scalar kappa = wc.kappa;
        const scalar yPlusLam = wc.yPlusLam();

        for (label i = 0; i < wp.size; ++i)
        {
            const label c = wp.faceCells[i];
            const scalar w = 1.0 / static_cast<scalar>(nw[c]);
            const scalar kc = k.internal[c];
            const scalar magGradUw = mag((Uw[i] - U.internal[c]) * wp.deltaCoeffs[i]);

            // epsilonWallFunction, STEPWISE blender (its default: wallFunctionBlenders(dict,
            // blenderType::STEPWISE, 2)). Without lowReCorrection the log branch is taken on every face,
            // which is what this did unconditionally before.
            const scalar yPlus = Cmu25 * yw[i] * std::sqrt(kc) / nuAtFace(i);
            // THE PATCH'S OWN `lowReCorrection`, not one flag for every wall: OpenFOAM reads it from
            // each patch dictionary, so a case setting it on one wall and not another runs two
            // different branches. wc.lowRe < 0 means this driver has not filled it and the model-wide
            // flag is the answer -- see WallFunctionCoeffs::lowRe.
            const bool   lowRe = (wc.lowRe >= 0) ? (wc.lowRe != 0) : co.epsLowRe;
            const bool   resolved = lowRe && (yPlus < yPlusLam);
            // the patch's blender (epsilonWallFunctionFvPatchScalarField.C:236-327): stepwise, its default, as before; any
            // other blends the two values whatever lowReCorrection says
            if (wc.blend <= static_cast<int>(WallBlend::Stepwise))
            {
                eps0[c] += resolved ? w * 2.0 * kc * nuAtFace(i) / (yw[i] * yw[i])               // epsilonVis
                                    : w * Cmu75 * std::pow(kc, 1.5) / (kappa * yw[i]);           // epsilonLog
            }
            else
            {
                const scalar epsVis = 2.0*kc*nuAtFace(i)/(yw[i]*yw[i]);
                const scalar epsLog = Cmu75*std::pow(kc, 1.5)/(kappa*yw[i]);
                eps0[c] += w * wallBlendValue(wc.blend, wc.blendN, yPlus, epsVis, epsLog, scalar(0.001), scalar(1));
            }
            // ...and the production override is SKIPPED ENTIRELY on a lowReCorrection face at or below yPlusLam -- OF's
            // guard is `if (!lowReCorrection_ || (yPlus > yPlusLam))` (:338), whatever the blender, not a scaling
            if (!lowRe || yPlus > yPlusLam)
                G0[c] += w * (nutw[i] + nuAtFace(i)) * magGradUw * Cmu25 * std::sqrt(kc) / (kappa * yw[i]);
        }
    }

    std::vector<label> wallCells;
    std::vector<scalar> epsVals;
    for (label c = 0; c < nC; ++c)
    {
        if (nw[c] == 0) continue;
        G[c] = G0[c];
        epsilon.internal[c] = eps0[c];
        wallCells.push_back(c);
        epsVals.push_back(eps0[c]);
    }
    // The wall PATCH takes the fresh cell value here, as OpenFOAM's calculateTurbulenceFields does
    // (`epf == scalarField(epsilon0, epf.patch().faceCells())`, epsilonWallFunctionFvPatchScalarField.C:
    // 168-175) inside updateCoeffs, before the assembly: grad(epsilon) at the wall cells feeds the
    // corrected laplacian's deferred correction. The omega twin measured it on naca0012 (queue item 25).
    //
    // THE WALL-FUNCTION PATCHES AND NO OTHERS. That loop runs over the patches carrying cornerWeights_,
    // i.e. the epsilonWallFunction ones; the inlet and outlet keep the values their last evaluate left
    // them, and those are the values the assembly's gradients read. This was epsilon.evaluateBoundary()
    // -- every patch -- which re-derived the inletOutlet/turbulent-inlet values from the current cells.
    // Invisible under upwind convection; under `linearUpwind limited` the cellLimited gradient at the
    // outlet-layer cells reads those patch values in its max/min, and on squareBendLiq at iteration 2
    // the epsilon convection source was 9.0e-05 off OpenFOAM's in exactly the 68 outlet-layer cells,
    // epsilon 1.9e-06 after the solve; with only the wall patches updated, 1.3e-12.
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (epsilon.boundary[pi]->isTurbulenceWallFunction())
        {
            epsilon.boundary[pi]->evaluate(epsilon.internal);
        }
    }
    // a cold start's epsilon.oldTime(), created HERE -- see Compressible::epsOldCreated
    if (comp && comp->epsOldCreated)
    {
        epsOld = epsilon.internal;
        *comp->epsOldCreated = epsilon.internal;
        if (comp->epsOldBndCreated)
        {
            comp->epsOldBndCreated->resize(patches.size());
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                (*comp->epsOldBndCreated)[pi] = epsilon.boundary[pi]->value();
            }
        }
    }
    if (res) res->wallCells = static_cast<label>(wallCells.size());
    if (res && res->captureStages)
    {
        res->eps0  = eps0;
        res->G0    = G0;
        res->Gwall = G;      // AFTER the override -- the field the k equation actually transports
        res->isWallCell.assign(nC, 0);
        for (label c = 0; c < nC; ++c) res->isWallCell[c] = (nw[c] != 0) ? 1 : 0;
    }

    // epsilon equation
    {
        SurfaceScalarField Df =
            effectiveDiffusivity(nutF, {}, nutField, co.sigmaEps, nu, m, g, patches,
                                 comp ? comp->rho : nullptr, comp ? comp->rhoBnd : nullptr,
                                 comp ? comp->nu  : nullptr, comp ? comp->nuBnd  : nullptr,
                                 (res && res->captureStages) ? &res->DepsilonEff : nullptr);
        // The DIAGNOSTIC drop, applied to the assembled diffusivity rather than to the cell nut it is
        // built from. Zeroing `nutF` alone left the term standing: effectiveDiffusivity adds the LAMINAR
        // nu to every cell coefficient and reads the untouched nut BOUNDARY field for every patch face,
        // so the laplacian was still fully assembled and the sweep reported that dropping diffusion
        // barely moved the answer -- a diagnostic that could not name the term it was named after.
        if (dropTerm == 4)
        {
            std::fill(Df.internal.begin(), Df.internal.end(), 0.0);
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
                std::fill(Df.boundary[pi].begin(), Df.boundary[pi].end(), 0.0);
        }

        // fvMatrix's constructor calls psi.boundaryFieldRef().updateCoeffs() -- that is where OpenFOAM's
        // flux-conditional boundaries (inletOutlet, and the turbulentMixingLength/Intensity inlets derived
        // from it) read the flux and set their valueFraction. Without it every such patch keeps the
        // valueFraction it was seeded with and contributes nothing to the system, whatever value it
        // carries. The flux is the one this equation is convected by, which is the field the BC names.
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            // OF kEpsilon.C: epsilon_.boundaryFieldRef().updateCoeffs() immediately before the equation.
            // turbulentMixingLengthDissipationRateInlet reads k's CURRENT patch values there, and the
            // MODEL's Cmu: its :149 takes coeffDict().getOrDefault("Cmu", <patch Cmu>), and kEpsilon's
            // constructor has already written Cmu into that dict whether or not the case named one
            // (kEpsilon.C:102-108 getOrAddToDict; dimensionedType.C:389 adds the default). So the dict
            // always has it, and a patch `Cmu` entry is dead under this model.
            epsilon.boundary[pi]->updateTurbulentInlet({}, k.boundary[pi]->value(), co.Cmu, true);
            epsilon.boundary[pi]->updateFromFlux(patchFlux.boundary[pi]);
        }

        FvScalarMatrix M = divWithScheme(phi, epsilon, eDiv.limitedLinear, eDiv.limiterCoeff,
                                         eGrad.cellLimitK, m, g, patches, eDiv.linearUpwind, eDiv.luGradK,
                                         eGrad.leastSquares);
        if (res && res->captureStages)
        {
            captureSystem(M, patches, res->epsDivD, res->epsDivSrc, &res->epsDivUpper, &res->epsDivLower);
            // `bounded Gauss upwind` is ONE scheme: boundedConvectionScheme wraps the Gauss operator and
            // subtracts fvm::Sp(surfaceIntegrate(phi), vf). OpenFOAM's fvm::div returns the wrapped
            // matrix, so the capture has to include the bounded term to be the same object -- brae adds
            // it a few lines below, on the combined matrix.
            if (eDiv.bounded)
                for (label c = 0; c < nC; ++c) res->epsDivD[c] -= divPhi[c] * g.V()[c];
            res->gammaEpsFace = Df.internal;
        }
        {
            // `Gauss linear corrected` changes TWO things, and kOmegaSST in this same directory already
            // does both: the implicit face coefficient becomes gamma*nonOrthDeltaCoeffs*magSf, and the
            // non-orthogonal part enters as an explicit source. Assembling the orthogonal laplacian
            // instead is a silent scheme substitution -- the case asked for `corrected` -- and on this
            // near-orthogonal mesh it moved the off-diagonals by only 2.2e-06 while moving epsilon by
            // 6.5e-06, small enough to look like round-off and large enough not to be.
            FvScalarMatrix L = fvm::laplacian(Df, epsilon, m, g, patches, co.correctedLaplacian, co.nonOrthCoeffs);
            if (co.correctedLaplacian)
            {
                std::vector<std::vector<scalar>> vb(patches.size());
                for (std::size_t pi = 0; pi < patches.size(); ++pi) vb[pi] = epsilon.boundary[pi]->value();
                // correctedSnGrad's correction takes grad(epsilon)'s own scheme (correctedSnGrad.C:52-55).
                std::vector<vector> gradVf = eGrad.leastSquares ? fvc::leastSquaresGrad(epsilon.internal, vb, m, g, patches)
                                                             : fvc::gaussGrad(epsilon.internal, vb, m, g, patches);   // grad(epsilon)'s own scheme
                if (eGrad.cellLimitK > 0.0) cellLimitGrad(gradVf, epsilon.internal, vb, eGrad.cellLimitK, m, g, patches);
                const std::vector<scalar> corr = fvm::laplacianNonOrthSource<scalar, vector>(
                    Df, epsilon, gradVf, m, g, patches, co.snGradLimitCoeff);
                for (label c = 0; c < nC; ++c) L.source[c] -= corr[c];
            }
            if (res && res->captureStages) captureSystem(L, patches, res->epsLapD, res->epsLapSrc,
                                   &res->epsLapUpper, &res->epsLapLower);
            addEqual(M, L, -1.0);
        }

        for (label c = 0; c < nC; ++c)
        {
            const scalar V = g.V()[c];

            // == C1*GbyNu*Cmu*k
            if (dropTerm != 1) M.source[c] += co.C1 * rhoAt(c) * gByNu[c] * co.Cmu * k.internal[c] * V;

            // - SuSp(((2/3)*C1 - C3)*divU, epsilon)
            const scalar sp = (dropTerm == 2) ? 0.0 : ((2.0/3.0) * co.C1 - co.C3) * rhoAt(c) * divU[c];
            M.diag[c]   += V * std::fmax(sp, 0.0);
            M.source[c] -= V * std::fmin(sp, 0.0) * epsilon.internal[c];

            // - Sp(C2*epsilon/k, epsilon)
            if (dropTerm != 3) M.diag[c] += co.C2 * rhoAt(c) * epsilon.internal[c] / k.internal[c] * V;
            if (rDeltaT > 0.0)   // fvm::ddt(alpha, rho, epsilon_), kEpsilon.C:254
            {
                M.diag[c]   += rDeltaT * rhoAt(c) * V;
                M.source[c] += rDeltaT * rhoOldAt(c) * epsOld[c] * ((comp && comp->V0) ? (*comp->V0)[c] : V);
            }

            // `bounded`: - Sp(div(phi), epsilon). Vanishes where phi is conservative, so it cannot move
            // a converged state -- which is exactly why it needs its own measurement rather than being
            // assumed harmless.
            if (eDiv.bounded) M.diag[c] -= divPhi[c] * V;
        }

        // fvm::ddt(alpha, rho, epsilon_) under CrankNicolson: "ddt0(rho,epsilon)" is the equation's own
        if (cn)
        {
            fv::fvmDdt(*comp->cn, *comp->cnDdt0Eps, comp->rho, comp->rhoOld ? comp->rhoOld : comp->rho,
                       comp->rhoOO, epsOld, *comp->epsOO, g.V(), M,
                       comp->cnStaticControl ? nullptr : comp->V0,
                       comp->cnStaticControl ? nullptr : comp->V00,
                       comp->cnPatchEps);
        }
        // + fvOptions(alpha, rho, epsilon_), kEpsilon.C:258 -- the last term on the right. The density-
        // weighted lineage is the rho form of addSup, which the option refuses.
        if (fvOpts) cpu::fvOptions::addSup(*fvOpts, M, "epsilon", U.internal, g, comp ? comp->rho : nullptr);
        if (res && res->captureStages) captureSystem(M, patches, res->epsD0, res->epsSrc0);
        // kEpsilon.C:265-267 -- relax(), THEN fvOptions.constrain(), THEN boundaryManipulate(). These two
        // were the other way round here, and the difference is not the constrained cell itself: both
        // orders leave it at the fvOption's value, because setValues writes psi and OpenFOAM's
        // boundaryManipulate re-reads patchInternalField() after the option has written it. What differs
        // is the NEIGHBOURS. setValues does `source_[nei] -= coeff*value` and then zeroes that coeff
        // (fvMatrix.C:259-291), so only the FIRST setValues touching a cell transfers anything -- with
        // the wall first, a neighbour of a cell that is both wall-adjacent and fvOption-constrained
        // received -coeff*epsilon0 where OpenFOAM gives it -coeff*(the option's value).
        //
        // MEASURED, on OpenFOAM's own angledDuctExplicitFixedCoeff tutorial, by
        // tests/rho_angledduct_structural.sh: inverting these two lines moves epsilon by 2.146540e-01
        // and k by 2.288909e-18. That asymmetry is itself the confirmation -- kEpsilon.C:286-288 gives
        // the k equation no boundaryManipulate at all, so k CANNOT see this order, and it does not.
        //
        // The fixture is the tutorial's porosity block: fvOptions constrains k and epsilon on its 8000
        // cells while porosityWall (built from that block's own faces) carries an epsilonWallFunction,
        // so 1520 cells are BOTH wall-constrained and fvOption-constrained. That overlap is the only
        // place the order can act, because setValues transfers source_[nei] -= coeff*value and then
        // ZEROES that coeff -- so only the FIRST setValues touching a cell reaches its neighbours.
        //
        // An earlier version of this note said the discriminating fixture "does not exist yet". It did;
        // it was simply not under validation/, and saying it did not exist is what kept the number at
        // 2.1e-01 unmeasured for as long as it was.
        if (relaxEquationEps)
        {
            // epsilonWallFunction IS A fixedValue PATCH in OpenFOAM
            // (epsilonWallFunctionFvPatchScalarField.H:97-99), so when relax() runs its faces still
            // carry the laplacian's fixedValue coefficient ic = gamma_b*deltaCoeffs*magSf, and relax()
            // leaves max(|D0 + ic|, sumOff)/alpha - ic on the diagonal (fvMatrix.C relax():
            // += cmptMax(cmptMag(iCoeffs)), /= alpha, -= cmptMin(iCoeffs)). brae's factory maps the
            // patch to zeroGradient, so ic was 0 here and the diagonal came out D0/alpha. The rows
            // concerned are exactly the ones setValues pins next -- it zeroes these coefficients again
            // and writes source = value*D -- so the SOLUTION cannot see the difference. The diagonal
            // survives into normFactor, though: measured on interFoam's RAS/damBreak at relaxation
            // 0.7, epsilon agreed with OpenFOAM to 1e-13 while every one of its initial and final
            // residuals sat 1.1e-04 away, and k's -- kqRWallFunction IS zeroGradient -- at 1e-13.
            // A residual is what the stopping rule reads, so it decides where a solve stops. With a
            // factor of 1 the two expressions are equal, which is why no unrelaxed gate saw it.
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (!epsilon.boundary[pi]->isTurbulenceWallFunction()) continue;
                for (label i = 0; i < patches[pi].size; ++i)
                {
                    M.internalCoeffs[pi][i] +=
                        Df.boundary[pi][i] * patches[pi].deltaCoeffs[i] * patches[pi].magSf[i];
                }
            }
            relaxMatrix(M, epsilon, m, patches, relaxEps);
        }
        // THE WALL VALUE IS READ FROM THE FIELD, at the moment the wall pass runs -- OpenFOAM's
        // epsilonWallFunction::manipulateMatrix is
        // `matrix.setValues(patch().faceCells(), patchInternalField())`
        // (epsilonWallFunctionFvPatchScalarField.C:616). The note above already said so; the code
        // passed the FROZEN epsVals instead, and the two differ exactly where an fvOption has just
        // pinned the same cell, because setValues writes psi and the wall pass is supposed to read
        // that back. Measured on the tutorial's 8000-cell porous zone: OpenFOAM ends with 8000 cells
        // at the constrained 150 and this reference with 6480, the 1520 wall-adjacent ones left at the
        // wall value 320.618. With no fvOption in play the field still holds eps0 at every wall cell
        // (written above), so this reads exactly what epsVals held.
        auto wallValsNow = [&]()
        {
            std::vector<scalar> v(wallCells.size());
            for (std::size_t i = 0; i < wallCells.size(); ++i)
                v[i] = epsilon.internal[static_cast<std::size_t>(wallCells[i])];
            return v;
        };
        if (constrainBeforeWall)
        {
            if (fvOpts) cpu::fvOptions::constrain(*fvOpts, M, epsilon.internal, "epsilon", m, patches);
            setValues(M, epsilon.internal, m, patches, wallCells, wallValsNow());
        }
        else
        {
            // The order this reference used to have, kept ONLY so the difference can be measured.
            setValues(M, epsilon.internal, m, patches, wallCells, wallValsNow());
            if (fvOpts) cpu::fvOptions::constrain(*fvOpts, M, epsilon.internal, "epsilon", m, patches);
        }
        if (res)
        {
            // |b - A.psi| per cell, on the SAME assembled matrix the solve is about to use, before the
            // solve changes psi. Boundary coefficients are folded in exactly as fvMatrix::solve does.
            std::vector<scalar> diagC = M.diag;
            std::vector<scalar> b = M.source;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                for (label i = 0; i < patches[pi].size; ++i)
                {
                    const label c = patches[pi].faceCells[i];
                    diagC[c] += M.internalCoeffs[pi][i];
                    b[c]     += M.boundaryCoeffs[pi][i];
                }
            }
            std::vector<scalar> r(nC);
            for (label c = 0; c < nC; ++c)
            {
                r[c] = b[c] - diagC[c] * epsilon.internal[c];
            }
            const std::vector<label>& own = m.owner();
            const std::vector<label>& nei = m.neighbour();
            for (label f = 0; f < m.nInternalFaces(); ++f)
            {
                r[own[f]] -= M.upper[f] * epsilon.internal[nei[f]];
                r[nei[f]] -= M.lower[f] * epsilon.internal[own[f]];
            }
            for (label c = 0; c < nC; ++c)
            {
                r[c] = std::fabs(r[c]);
            }
            res->epsCellResidual = r;
        }
        if (res && res->captureStages)
        {
            captureSystem(M, patches, res->epsD, res->epsSrc, &res->epsUpper, &res->epsLower);
        }
        const SolverPerformance p = solveSecond(M, epsilon.internal);
        if (res)
        {
            res->epsilon = p.initialResidual;
            res->epsPerf = p;
        }

        // Foam::bound(epsilon_, epsilonMin_): a cell that solved NEGATIVE takes its neighbours'
        // average, not a floor. Inert under upwind convection, which does not produce one -- see
        // bound_cpp.cuh for where a floor is fatal.
        epsilon.evaluateBoundary();
        bound(epsilon, co.epsilonMin, m, g, patches, "epsilon");
    }

    // k equation
    {
        SurfaceScalarField Df =
            effectiveDiffusivity(nutF, {}, nutField, co.sigmaK, nu, m, g, patches,
                                 comp ? comp->rho : nullptr, comp ? comp->rhoBnd : nullptr,
                                 comp ? comp->nu  : nullptr, comp ? comp->nuBnd  : nullptr,
                                 (res && res->captureStages) ? &res->DkEff : nullptr);
        // The DIAGNOSTIC drop, applied to the assembled diffusivity rather than to the cell nut it is
        // built from. Zeroing `nutF` alone left the term standing: effectiveDiffusivity adds the LAMINAR
        // nu to every cell coefficient and reads the untouched nut BOUNDARY field for every patch face,
        // so the laplacian was still fully assembled and the sweep reported that dropping diffusion
        // barely moved the answer -- a diagnostic that could not name the term it was named after.
        if (dropTerm == 8)
        {
            std::fill(Df.internal.begin(), Df.internal.end(), 0.0);
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
                std::fill(Df.boundary[pi].begin(), Df.boundary[pi].end(), 0.0);
        }

        // fvMatrix's constructor calls psi.boundaryFieldRef().updateCoeffs() -- that is where OpenFOAM's
        // flux-conditional boundaries (inletOutlet, and the turbulentMixingLength/Intensity inlets derived
        // from it) read the flux and set their valueFraction. Without it every such patch keeps the
        // valueFraction it was seeded with and contributes nothing to the system, whatever value it
        // carries. The flux is the one this equation is convected by, which is the field the BC names.
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            // turbulentIntensityKineticEnergyInlet reads U's patch values (and no Cmu at all).
            k.boundary[pi]->updateTurbulentInlet(U.boundary[pi]->value(), {}, co.Cmu, true);
            k.boundary[pi]->updateFromFlux(patchFlux.boundary[pi]);
        }

        FvScalarMatrix M = divWithScheme(phi, k, limitedLinear, limiterCoeff, co.gradKLimitK,
                                         m, g, patches, linearUpwind, luGradK, co.gradKLeastSq);
        {
            // `Gauss linear corrected` changes TWO things, and kOmegaSST in this same directory already
            // does both: the implicit face coefficient becomes gamma*nonOrthDeltaCoeffs*magSf, and the
            // non-orthogonal part enters as an explicit source. Assembling the orthogonal laplacian
            // instead is a silent scheme substitution -- the case asked for `corrected` -- and on this
            // near-orthogonal mesh it moved the off-diagonals by only 2.2e-06 while moving epsilon by
            // 6.5e-06, small enough to look like round-off and large enough not to be.
            FvScalarMatrix L = fvm::laplacian(Df, k, m, g, patches, co.correctedLaplacian, co.nonOrthCoeffs);
            if (co.correctedLaplacian)
            {
                std::vector<std::vector<scalar>> vb(patches.size());
                for (std::size_t pi = 0; pi < patches.size(); ++pi) vb[pi] = k.boundary[pi]->value();
                std::vector<vector> gradVf = co.gradKLeastSq ? fvc::leastSquaresGrad(k.internal, vb, m, g, patches)
                                                             : fvc::gaussGrad(k.internal, vb, m, g, patches);   // grad(k)'s own scheme
                if (co.gradKLimitK > 0.0) cellLimitGrad(gradVf, k.internal, vb, co.gradKLimitK, m, g, patches);
                const std::vector<scalar> corr = fvm::laplacianNonOrthSource<scalar, vector>(
                    Df, k, gradVf, m, g, patches, co.snGradLimitCoeff);
                for (label c = 0; c < nC; ++c) L.source[c] -= corr[c];
            }
            addEqual(M, L, -1.0);
        }

        for (label c = 0; c < nC; ++c)
        {
            const scalar V = g.V()[c];

            // == G   (the wall-overridden value at wall cells)
            if (dropTerm != 5) M.source[c] += rhoAt(c) * G[c] * V;

            // - SuSp((2/3)*divU, k)
            const scalar sp = (dropTerm == 6) ? 0.0 : (2.0/3.0) * rhoAt(c) * divU[c];
            M.diag[c]   += V * std::fmax(sp, 0.0);
            M.source[c] -= V * std::fmin(sp, 0.0) * k.internal[c];

            // - Sp(alpha*rho*epsilon/k, k). The rho is NOT optional and its absence is not visible in
            // the incompressible lineage, where it is 1: here rho is ~0.38, so leaving it out made k's
            // destruction 2.6x too strong and k wrong across the whole field (3.3e-01 against OpenFOAM)
            // while epsilon -- solved first, and correctly rho-weighted -- looked far better.
            if (dropTerm != 7) M.diag[c] += rhoAt(c) * epsilon.internal[c] / k.internal[c] * V;
            if (rDeltaT > 0.0)   // fvm::ddt(alpha, rho, k_), kEpsilon.C:275
            {
                M.diag[c]   += rDeltaT * rhoAt(c) * V;
                M.source[c] += rDeltaT * rhoOldAt(c) * kOld[c] * ((comp && comp->V0) ? (*comp->V0)[c] : V);
            }

            if (bounded) M.diag[c] -= divPhi[c] * V;
        }

        // fvm::ddt(alpha, rho, k_) under CrankNicolson: "ddt0(rho,k)"
        if (cn)
        {
            fv::fvmDdt(*comp->cn, *comp->cnDdt0K, comp->rho, comp->rhoOld ? comp->rhoOld : comp->rho,
                       comp->rhoOO, kOld, *comp->kOO, g.V(), M,
                       comp->cnStaticControl ? nullptr : comp->V0,
                       comp->cnStaticControl ? nullptr : comp->V00,
                       comp->cnPatchK);
        }
        // + fvOptions(alpha, rho, k_), kEpsilon.C:279
        if (fvOpts) cpu::fvOptions::addSup(*fvOpts, M, "k", U.internal, g, comp ? comp->rho : nullptr);
        if (res && res->captureStages) captureSystem(M, patches, res->kD0, res->kSrc0);
        if (relaxEquationK) relaxMatrix(M, k, m, patches, relaxK);
        // fvOptions.constrain(kEqn), kEpsilon.C -- after relax(), as OpenFOAM has it.
        if (fvOpts) cpu::fvOptions::constrain(*fvOpts, M, k.internal, "k", m, patches);
        if (res && res->captureStages)
        {
            captureSystem(M, patches, res->kD, res->kSrc, &res->kUpper, &res->kLower);
        }
        const SolverPerformance p = solveScalar(M, k.internal);
        if (res)
        {
            res->k = p.initialResidual;
            res->kPerf = p;
        }

        k.evaluateBoundary();
        bound(k, co.kMin, m, g, patches, "k");   // Foam::bound(k_, kMin_)
    }

    // correctNut, boundary and EddyDiffusivity included -- ONE implementation, shared with
    // turbulence->validate() at construction (see correctNutField).
    correctNutField(k, epsilon, nutField, yWall, nu, patches, co, comp, nutSel);
}

void correctNutField(
    const GeometricField<scalar>&           k,
    const GeometricField<scalar>&           epsilon,
    GeometricField<scalar>&                 nutField,
    const std::vector<std::vector<scalar>>& yWall,
    scalar                                  nu,
    const std::vector<FvPatch>&             patches,
    const KEpsilonCoeffs&                   co,
    const Compressible*                     comp,
    const NutWallSelection*                 nutSel)
{
    const label nC = static_cast<label>(k.internal.size());
    std::vector<scalar>& nutF = nutField.internal;
    auto rhoAt = [&](label c) { return (comp && comp->rho) ? (*comp->rho)[c] : scalar(1); };
    //
    // OpenFOAM writes this as `nut_ = Cmu*sqr(k_)/epsilon_`, and that is a GeometricField assignment: it
    // sets the BOUNDARY field as well, from k and epsilon's own boundary values. A patch whose nut is
    // `calculated` therefore gets Cmu*k_b^2/eps_b every iteration -- it does NOT keep its initial value.
    // Only a patch carrying a nut wall function has that overwritten afterwards.
    //
    // brae used to set the internal field and the wall patches only, leaving everything else at whatever
    // was read from disk. On pitzDaily the walls carry nutkWallFunction so the gap never showed. On
    // simpleCar a trailing ".*" entry makes nut `calculated` on the walls, and brae held it at the
    // initial uniform 0 while OpenFOAM had 0.6 to 2.5 there -- a wall viscosity wrong by everything,
    // which is what a 50% different flow looks like.
    nutF = correctNut(k.internal, epsilon.internal, co);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (epsilon.boundary[pi]->isTurbulenceWallFunction())
        {
            // THE DISPATCH, at OpenFOAM's one place. Absent a selection every patch is nutk, which is
            // what this loop did unconditionally; with one, the patch's own type decides. The members
            // are genuinely different functions of different inputs, not variants of one -- nutk's
            // yPlus is k-based and never reads U at all (nutkWallFunctionFvPatchScalarField.C:71),
            // nutU's comes from a fixed-point iteration on the log law driven by |U_cell - U_wall|
            // (nutUWallFunctionFvPatchScalarField.C:55-59), and nutLowRe's calcNut() returns Zero
            // unconditionally (nutLowReWallFunctionFvPatchScalarField.C:38-42).
            const int kind = (nutSel && nutSel->kind && pi < nutSel->kind->size())
                           ? (*nutSel->kind)[pi]
                           : static_cast<int>(NutWall::Nutk);
            if (kind == static_cast<int>(NutWall::LowRe))
            {
                // calcNut() returns Zero, so the whole patch is zero. NOT "nutk on a resolved mesh":
                // nutk's k-based yPlus can exceed yPlusLam on a mesh that is resolved in friction
                // units, and take the log branch where OpenFOAM returns exactly 0.
                nutField.boundary[pi]->setValue(std::vector<scalar>(patches[pi].size, scalar(0)));
                continue;
            }
            if (kind == static_cast<int>(NutWall::NutU))
            {
                const WallFunctionCoeffs& nc = nutField.boundary[pi]->wallCoeffs();
                const std::vector<vector>& Uw = nutSel && nutSel->U
                                              ? nutSel->U->boundary[pi]->value()
                                              : std::vector<vector>();
                std::vector<scalar> nb(patches[pi].size, scalar(0));
                const scalar yplLam = nc.yPlusLam();
                for (label i = 0; i < patches[pi].size; ++i)
                {
                    const label c = patches[pi].faceCells[i];
                    // magUp = mag(Uw.patchInternalField() - Uw): the CELL value minus the wall's own,
                    // so a moving wall is honoured (nutUWallFunctionFvPatchScalarField.C).
                    const vector& Uc = nutSel->U->internal[c];
                    const vector  d  = i < static_cast<label>(Uw.size())
                                     ? vector{Uc.x - Uw[i].x, Uc.y - Uw[i].y, Uc.z - Uw[i].z}
                                     : Uc;
                    const scalar magUp = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                    const scalar nuF = (comp && comp->nuBnd) ? (*comp->nuBnd)[pi][i] : nu;
                    nb[i] = nutUWallBlendedValue(WallBlender{nc.blend, nc.blendN}, magUp, yWall[pi][i], nuF, nc.kappa,
                                                 nc.E, yplLam);
                }
                nutField.boundary[pi]->setValue(nb);
                continue;
            }
            nutField.boundary[pi]->setValue(
                [&]
                {
                    // Per-face nu here too. This is the nut BOUNDARY update after correctNut, and it was
                    // the one call site still reading the case-constant nu -- which the compressible
                    // lineage does not have. Passing the scalar there put a 0 into a divisor and the
                    // whole solve went non-finite inside the first iteration.
                    // nutkWallFunction's OWN coefficients: the NUT patch's entry, not epsilon's and
                    // not the model's (nutkWallFunctionFvPatchScalarField.C:43-46).
                    const WallFunctionCoeffs& nc = nutField.boundary[pi]->wallCoeffs();
                    // ...and its blender (nutkWallFunctionFvPatchScalarField.C:86-167)
                    const WallBlender blend{nc.blend, nc.blendN};
                    if (!(comp && comp->nuBnd))
                        return nutkWallFunction(patches[pi], yWall[pi], k.internal, nu,
                                                nc.Cmu, nc.kappa, nc.E, blend);
                    std::vector<scalar> nf(patches[pi].size);
                    for (label i = 0; i < patches[pi].size; ++i) nf[i] = (*comp->nuBnd)[pi][i];
                    return nutkWallFunction(patches[pi], yWall[pi], k.internal, nf,
                                            nc.Cmu, nc.kappa, nc.E, blend);
                }());
            continue;
        }

        // ...EXCEPT where the patch's operator= is empty: fixedValue (fixedValueFvPatchField.H:202-216)
        // and mixed (mixedFvPatchField.H:303-317) ignore a field assignment, so nut there is what
        // correctBoundaryConditions then evaluates -- a fixedValue keeps its own value, a mixed blends
        // with the new cell nut. MEASURED on RAS/mixerVesselAMI, whose gasInlet writes `nut fixedValue
        // 0`: brae put Cmu*k^2/epsilon = 1.29e-03 there where OpenFOAM keeps 0, and U was 2.7e-03 from
        // OpenFOAM after one step.
        // an inletOutlet nut (or a relative): OpenFOAM's correctBoundaryConditions evaluates it against the
        // cell nut just assigned, inflow faces taking the inletValue. MEASURED on RAS/waterChannel under
        // kOmegaSST with `outlet inletOutlet; inletValue 0.002`: skipped, nut 8.5e-04 from OpenFOAM after
        // ten steps and U 9.2e-07 (tests/interfoam_waterchannel_vs_openfoam.sh `nutOutlet`).
        // A COUPLED PATCH TAKES THE TWO CELLS, not Cmu*k_b^2/eps_b. correctNut() ends with
        // nut_.correctBoundaryConditions() (kEpsilon.C:45-46), and on a constraint patch that is
        // coupledFvPatchField::evaluate -- lerp(patchNeighbourField, patchInternalField, weights),
        // i.e. w*nut_own + (1 - w)*nut_nbr of the nut JUST ASSIGNED. It is not the same number as the
        // assignment's: Cmu*k_b^2/eps_b is a non-linear function of k and epsilon's own interpolated
        // patch values, and interpolate(Cmu*k^2/eps) is the interpolation of the result.
        if (patches[pi].coupled)
        {
            nutField.boundary[pi]->evaluate(nutF);
            continue;
        }
        if (nutField.boundary[pi]->isInletOutlet())
        {
            if (!comp || !comp->nutPhi || comp->nutPhi->boundary.size() <= pi)
            {
                throw std::runtime_error(
                    "brae kEpsilon: nut on patch `" + patches[pi].name + "` is flux-conditional (inletOutlet) and the "
                    "caller handed the closure no flux to decide inflow by (Compressible::nutPhi).");
            }
            nutField.boundary[pi]->updateFromFlux(comp->nutPhi->boundary[pi]);
            nutField.boundary[pi]->evaluate(nutF);
            continue;
        }
        if (nutField.boundary[pi]->fixesValue() && !nutField.boundary[pi]->assignable())
        {
            nutField.boundary[pi]->evaluate(nutF);
            continue;
        }
        const std::vector<scalar>& kb = k.boundary[pi]->value();
        const std::vector<scalar>& eb = epsilon.boundary[pi]->value();
        std::vector<scalar> nb(patches[pi].size);
        for (label i = 0; i < patches[pi].size; ++i)
        {
            nb[i] = co.Cmu * kb[i] * kb[i] / eb[i];
        }
        nutField.boundary[pi]->setValue(nb);
    }

    // EddyDiffusivity::correctNut -- alphat = rho*nut/Prt (EddyDiffusivity.C:36-38), unconditional and
    // whole-field, after nut's boundary values are in place. The momentum equation never asks for alphat;
    // the ENERGY equation does, through alphaEff = CpByCpv*(alpha + alphat), so it is produced here where
    // nut has just been corrected rather than derived again by the caller from a nut that may have moved.
    //
    // OUTSIDE the patch loop, and that is the whole point. This block used to sit inside the
    // `isTurbulenceWallFunction()` branch above, ahead of its `continue`, so it ran once per wall-function
    // patch and NOT AT ALL on a case carrying no such patch -- leaving the energy equation to run on
    // whatever alphat was read from disk, with nothing to catch it. OpenFOAM has no patch loop here.
    if (comp && comp->alphat)
    {
        comp->alphat->resize(nC);
        for (label c = 0; c < nC; ++c)
            (*comp->alphat)[c] = rhoAt(c) * nutF[c] / comp->Prt;
    }
}

} // namespace kEpsilonRef
} // namespace cpu
} // namespace brae
