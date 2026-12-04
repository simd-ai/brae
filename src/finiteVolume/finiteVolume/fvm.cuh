#pragma once
// brae::fvm, implicit finite-volume operators (templated on field type T = scalar/vector).
// Matrix coefficients (diag/upper/lower) are scalar; source and BC coupling coefficients are T.
//   laplacian(gamma, vf): orthogonal Gauss laplacian
//     upper=lower=deltaCoeffs*gamma*magSf; diag=negSumDiag;
//     internalCoeffs = gamma*magSf * gradientInternalCoeffs;  boundaryCoeffs = -gamma*magSf * gradientBoundaryCoeffs
//   div(phi, vf): Gauss upwind convection
//     w=pos0(phi); lower=-w*phi; upper=lower+phi; diag=negSumDiag;
//     internalCoeffs = phi_pf * valueInternalCoeffs;  boundaryCoeffs = -phi_pf * valueBoundaryCoeffs
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "ldu_matrix.cuh"
#include "fvc.cuh"   // SurfaceScalarField
#include <type_traits>
#include <vector>

namespace brae {
namespace fvm {

// CONTROL BRAE_CONTROL_LAPLACIAN_PRODUCT_ORDER=1: the internal faces' laplacian coefficient multiplied as (dc*gamma)*magSf,
// as before, where OpenFOAM multiplies dc*(gamma*magSf)
inline bool laplacianProductOrderControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_LAPLACIAN_PRODUCT_ORDER") != nullptr;
    return on;
}

// corrVec & grad(vf), the contraction OpenFOAM writes as `nonOrthCorrectionVectors() & interpolate(grad)`.
// scalar field -> grad is a vector -> result scalar; vector field -> grad is a tensor -> result vector.
inline scalar dotCorr(const vector& c, const vector& gradS)
{
    return c.x*gradS.x + c.y*gradS.y + c.z*gradS.z;
}
inline vector dotCorr(const vector& c, const tensor& gradV)
{
    // grad(U)_ij = d(U_j)/d(x_i) in OpenFOAM's convention, so the contraction is over the FIRST index.
    return { c.x*gradV.xx + c.y*gradV.yx + c.z*gradV.zx,
             c.x*gradV.xy + c.y*gradV.yy + c.z*gradV.zy,
             c.x*gradV.xz + c.y*gradV.yz + c.z*gradV.zz };
}

// THE BOUNDARY HALF of fvm::laplacian (below): every patch's internalCoeffs and boundaryCoeffs, written into M.
// Its own function so a caller that assembles the INTERIOR elsewhere -- the device loop's displacement
// equation (device_displacement_laplacian_assembly.cuh) -- takes the boundary from this same code and the two
// cannot drift apart. fvm::laplacian calls it; nothing in it reads the interior.
template <typename T>
void laplacianBoundaryCoeffs(
    FvMatrix<T>& M,
    const SurfaceScalarField& gammaf,
    const GeometricField<T>& vf,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    bool corrected,
    bool nonOrthCoeffs)
{
    const std::vector<scalar>& magSf = g.magSf();
    // Boundary coefficients take the patch field's OWN deltaCoeffs, not the corrected ones, even when
    // `corrected` is on. That is OpenFOAM's behaviour and not an omission: gaussLaplacianScheme.C branches
    // on pvf.coupled() and passes the corrected deltaCoeffs ONLY on the coupled side, calling the
    // argument-less gradientInternalCoeffs()/gradientBoundaryCoeffs() otherwise.
    //
    // THE COUPLED BRANCH (FvPatch::coupled, the OF-mirror cyclic): coupledFvPatchField's
    // gradientInternalCoeffs(dc) is -dc and gradientBoundaryCoeffs(dc) is +dc, with dc the SCHEME's
    // deltaCoeffs -- nonOrthDeltaCoeffs under `corrected`. So internalCoeffs = boundaryCoeffs =
    // -gamma*magSf*dc: the first goes on the diagonal and the second is the INTERFACE coefficient, which
    // Amul applies to the cell on the other side (result -= boundaryCoeffs*psi_nbr) and which is never a
    // source. The deferred non-orthogonal correction on a coupled face is the explicit half's
    // (laplacianNonOrthSource, laplacianCorrFluxCoupled).
    M.internalCoeffs.resize(patches.size());
    M.boundaryCoeffs.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        const std::vector<T> gIC = vf.boundary[pi]->gradientInternalCoeffs();
        const std::vector<T> gBC = vf.boundary[pi]->gradientBoundaryCoeffs();
        M.internalCoeffs[pi].resize(fp.size);
        M.boundaryCoeffs[pi].resize(fp.size);
        if (fp.coupled)
        {
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar pGamma = gammaf.boundary[pi][i] * magSf[fp.start + i];
                // the SCHEME's deltaCoeffs, which `uncorrected` shares with `corrected` -- see the
                // note on the interior choice above
                const scalar dcb = (corrected || nonOrthCoeffs) ? fp.nonOrthDeltaCoeffs[i]
                                                                : fp.deltaCoeffs[i];
                M.internalCoeffs[pi][i] = (-(pGamma * dcb)) * tUniform<T>(1);
                M.boundaryCoeffs[pi][i] = (-(pGamma * dcb)) * tUniform<T>(1);
            }
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const scalar pGamma = gammaf.boundary[pi][i] * magSf[fp.start + i];
            M.internalCoeffs[pi][i] =  pGamma * gIC[i];
            M.boundaryCoeffs[pi][i] = (-pGamma) * gBC[i];
        }
    }
}

// laplacian with a face-varying diffusivity gammaf (e.g. interpolate(rAU)) for the pEqn.
//
// `corrected` selects OpenFOAM's NON-ORTHOGONAL correction, and it changes TWO things, not one
// (gaussLaplacianScheme.C, correctedSnGrad.H:108-119):
//
//   implicit:  the face coefficient uses nonOrthDeltaCoeffs = 1/max(n.delta, 0.05|delta|)
//              instead of deltaCoeffs -- correctedSnGrad::deltaCoeffs() returns mesh.nonOrthDeltaCoeffs()
//   explicit:  source -= V * fvc::div( gamma*magSf * (corrVecs & interpolate(grad(vf))) )
//              with corrVecs = n - delta*nonOrthDeltaCoeffs, ZERO on boundary faces
//              (basicFvGeometryScheme.C:266 and makeNonOrthCorrectionVectors)
//
// Only the implicit half lives here; the explicit source is laplacianNonOrthSource() below, kept separate
// because it is a DEFERRED correction -- it uses the current vf and so must be rebuilt every iteration,
// while the matrix coefficients are geometry. Splitting them also lets each be compared against OpenFOAM
// on its own rather than as one number.
template <typename T>
FvMatrix<T> laplacian(
    const SurfaceScalarField& gammaf,
    const GeometricField<T>& vf,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    bool corrected,
    // `uncorrected` and `limited 0` TAKE nonOrthDeltaCoeffs WITHOUT the correction. OpenFOAM separates
    // the coefficient choice from whether the correction is added: correctedSnGrad and uncorrectedSnGrad
    // BOTH return nonOrthDeltaCoeffs (correctedSnGrad.H:108-114, uncorrectedSnGrad.H:113-119) and differ
    // only in corrected(); orthogonalSnGrad is the one that returns deltaCoeffs
    // (orthogonalSnGrad.H:113-119). With ONE flag this ran ORTHOGONAL under the name `uncorrected`, and
    // under `limited 0` as well, which no refusal covered. Appended LAST and defaulted false, so not one
    // of the 33 fvm::laplacian or 9 fvc::snGrad call sites moves. (Those two counts are measured, with
    // comments stripped, not estimated: an earlier revision of this comment said 96 and 32.)
    bool nonOrthCoeffs = false)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& dc    = (corrected || nonOrthCoeffs) ? g.nonOrthDeltaCoeffs()
                                                                    : g.deltaCoeffs();
    const std::vector<scalar>& magSf = g.magSf();

    FvMatrix<T> M;
    M.diag.assign(nC, 0.0);
    M.source.assign(nC, T{});
    M.upper.resize(nIf);
    M.lower.resize(nIf);
    for (label f = 0; f < nIf; ++f)
    {
        // OpenFOAM's order: gammaMagSf = gamma*magSf (gaussLaplacianSchemes.C:47-50), then upper = deltaCoeffs*gammaMagSf
        // (gaussLaplacianScheme.C:65). (dc*gamma)*magSf rounds otherwise on some faces: 589 of 3,665 of movingCone's
        // cellMotionUx coefficients one ulp off, enough to move its PCG's stopping iteration at 1e-14.
        // CONTROL BRAE_CONTROL_LAPLACIAN_PRODUCT_ORDER=1: (dc*gamma)*magSf, as before.
        const scalar gammaMagSf = gammaf.internal[f] * magSf[f];
        const scalar coeff = laplacianProductOrderControl() ? dc[f] * gammaf.internal[f] * magSf[f] : dc[f] * gammaMagSf;
        M.upper[f] = coeff;
        M.lower[f] = coeff;
        M.diag[own[f]] -= coeff;
        M.diag[nei[f]] -= coeff;
    }
    laplacianBoundaryCoeffs(M, gammaf, vf, g, patches, corrected, nonOrthCoeffs);
    return M;
}

// The non-orthogonal correction as a FACE FLUX -- OpenFOAM's faceFluxCorrection
// (gaussLaplacianScheme.C:186-199, where SfGammaCorr is identically zero because Sf is parallel to its
// own normal, leaving SfGammaSn*snGradCorrection):
//
//     ffc_f = gamma_f * magSf_f * (corrVecs_f & interpolate(grad(vf))_f)
//
// The per-cell source below is the DIVERGENCE of this, and is computed from it rather than alongside it,
// so the two cannot drift apart: fvm::laplacian puts ffc in the matrix's faceFluxCorrection and its
// divergence in the source, and fvMatrix::flux() adds ffc back. If those two were derived independently,
// `phi = phiHbyA - pEqn.flux()` would stop being conservative the moment one of them changed.
// |T| for the limiter, for both field types: `mag` is only declared for vector.
inline scalar magOf(scalar a) { return std::fabs(a); }
inline scalar magOf(const vector& a) { return mag(a); }

template <typename T, typename G>
std::vector<T> laplacianCorrFlux(
    const SurfaceScalarField& gammaf,
    const std::vector<G>& gradVf,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    // `limited <k> corrected` (OF limitedSnGrad): cap the non-orthogonal correction against the
    // ORTHOGONAL part of the same snGrad, per face,
    //     limiter = min( k*|orth| / ((1 - k)*|corr| + SMALL), 1 )
    // so a face whose correction dwarfs its orthogonal term cannot run away. k >= 1 is `corrected`
    // (the limiter is 1 everywhere, since the denominator collapses to SMALL) and k = 0 is
    // `uncorrected`; 0 here means "no limiter", which is the same thing as k >= 1.
    scalar limitCoeff = 0.0,
    const GeometricField<T>* vf = nullptr)
{
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<vector>& cv = g.nonOrthCorrectionVectors();
    const std::vector<scalar>& nodc = g.nonOrthDeltaCoeffs();
    const bool limited = (limitCoeff > 0.0 && limitCoeff < 1.0 && vf != nullptr);

    std::vector<T> ffc(nIf);
    for (label f = 0; f < nIf; ++f)
    {
        const G gf = w[f] * gradVf[own[f]] + (1.0 - w[f]) * gradVf[nei[f]];
        T corr = dotCorr(cv[f], gf);
        if (limited)
        {
            // The comparison is at SNGRAD level -- before gamma*magSf -- exactly as OpenFOAM forms it.
            const T orth = nodc[f] * (vf->internal[nei[f]] - vf->internal[own[f]]);
            const scalar lim =
                std::fmin(limitCoeff * magOf(orth)
                              / ((1.0 - limitCoeff) * magOf(corr) + 1e-15),
                          1.0);
            corr = lim * corr;
        }
        ffc[f] = (gammaf.internal[f] * magSf[f]) * corr;
    }
    return ffc;
}

// ...and on the faces of a COUPLED patch (FvPatch::coupled, the OF-mirror cyclic and cyclicAMI), where
// basicFvGeometryScheme makes the correction vectors nf - delta*nonOrthDeltaCoeffs rather than zero:
//
//     ffc_b = gamma_b * magSf_b * (corrVecs_b & (w*grad(P) + (1 - w)*patchNeighbourField(grad)))
//
// the linear interpolate of the gradient on a coupled patch. Under `limited` the orthogonal part the
// correction is capped against is coupledFvPatchField::snGrad(nonOrthDeltaCoeffs) = dc*(pnf - pif), the
// neighbour value the PATCH FIELD's (a jump included). Empty vectors on every uncoupled patch, whose
// correction vectors are zero.
template <typename T, typename G>
std::vector<std::vector<T>> laplacianCorrFluxCoupled(
    const SurfaceScalarField& gammaf,
    const std::vector<G>& gradVf,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    scalar limitCoeff,
    const GeometricField<T>& vf)
{
    const std::vector<scalar>& magSf = g.magSf();
    const bool limited = (limitCoeff > 0.0 && limitCoeff < 1.0);
    std::vector<std::vector<T>> ffc(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (!fp.coupled) continue;
        const std::vector<T> pnf = limited ? vf.boundary[pi]->patchNeighbourField(vf.internal) : std::vector<T>{};
        ffc[pi].resize(static_cast<std::size_t>(fp.size));
        for (label i = 0; i < fp.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            const label own = fp.faceCells[k];
            const G gf = fp.weights[k]*gradVf[own] + (1.0 - fp.weights[k])*patchNeighbourValue(fp, i, gradVf);
            T corr = dotCorr(fp.nonOrthCorrectionVectors[k], gf);
            if (limited)
            {
                const T orth = fp.nonOrthDeltaCoeffs[k]*(pnf[k] - vf.internal[own]);
                const scalar lim =
                    std::fmin(limitCoeff * magOf(orth)
                                  / ((1.0 - limitCoeff) * magOf(corr) + 1e-15),
                              1.0);
                corr = lim * corr;
            }
            ffc[pi][k] = (gammaf.boundary[pi][k] * magSf[fp.start + i]) * corr;
        }
    }
    return ffc;
}

// The EXPLICIT non-orthogonal correction, as an extensive per-cell source contribution:
//     V * fvc::div( gamma*magSf * (corrVecs & interpolate(grad(vf))) )
// which OpenFOAM SUBTRACTS from the laplacian's source (gaussLaplacianScheme.C). Returned rather than
// applied so the caller supplies the sign for its own equation, and so it can be compared on its own.
//
// Uncoupled boundary faces contribute nothing: OpenFOAM sets the correction vectors to zero there
// (makeNonOrthCorrectionVectors); a coupled patch's faces carry laplacianCorrFluxCoupled's flux onto
// their own cells, as fvc::div sums a boundary flux. The 1/V of fvc::div and the V of the extensive
// source cancel, so no volume factor appears below.
//
// G is the gradient's element type (vector for a scalar field, tensor for a vector field), taken as a
// second template parameter -- deriving it with std::conditional puts it in a non-deduced context and
// breaks overload resolution for every other laplacian call site.
template <typename T, typename G>
std::vector<T> laplacianNonOrthSource(
    const SurfaceScalarField& gammaf,
    const GeometricField<T>& vf,
    const std::vector<G>& gradVf,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    scalar limitCoeff = 0.0)   // `limited <k> corrected`; 0 = unlimited. See laplacianCorrFlux.
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<vector>& cv = g.nonOrthCorrectionVectors();

    std::vector<T> src(nC, T{});
    const std::vector<T> ffc = laplacianCorrFlux<T, G>(gammaf, gradVf, m, g, limitCoeff, &vf);
    for (label f = 0; f < nIf; ++f)
    {
        src[own[f]] += ffc[f];
        src[nei[f]] -= ffc[f];
    }
    const std::vector<std::vector<T>> ffcb = laplacianCorrFluxCoupled<T, G>(gammaf, gradVf, g, patches, limitCoeff, vf);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        for (std::size_t k = 0; k < ffcb[pi].size(); ++k)
        {
            src[patches[pi].faceCells[k]] += ffcb[pi][k];
        }
    }
    (void)w; (void)magSf; (void)cv;
    return src;
}

// Orthogonal (OpenFOAM `orthogonal`/`uncorrected`): the original 5-argument form, behaviour unchanged.
template <typename T>
FvMatrix<T> laplacian(
    const SurfaceScalarField& gammaf,
    const GeometricField<T>& vf,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    return laplacian<T>(gammaf, vf, m, g, patches, false);
}

template <typename T>
FvMatrix<T> laplacian(
    const GeometricField<T>& vf,
    scalar gamma,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& dc    = g.deltaCoeffs();
    const std::vector<scalar>& magSf = g.magSf();

    FvMatrix<T> M;
    M.diag.assign(nC, 0.0);
    M.source.assign(nC, T{});
    M.upper.resize(nIf);
    M.lower.resize(nIf);

    for (label f = 0; f < nIf; ++f)
    {
        // OpenFOAM's order, as above: fvm::laplacian(dimensionedScalar, vf) builds a uniform surface gamma, then gamma*magSf
        const scalar gammaMagSf = gamma * magSf[f];
        const scalar coeff = laplacianProductOrderControl() ? dc[f] * gamma * magSf[f] : dc[f] * gammaMagSf;
        M.upper[f] = coeff;
        M.lower[f] = coeff;
        M.diag[own[f]] -= coeff;
        M.diag[nei[f]] -= coeff;
    }

    M.internalCoeffs.resize(patches.size());
    M.boundaryCoeffs.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        const std::vector<T> gIC = vf.boundary[pi]->gradientInternalCoeffs();
        const std::vector<T> gBC = vf.boundary[pi]->gradientBoundaryCoeffs();
        M.internalCoeffs[pi].resize(fp.size);
        M.boundaryCoeffs[pi].resize(fp.size);
        if (fp.coupled)
        {
            // the uncorrected scheme: the patch's own deltaCoeffs, 1/|delta| across the pair
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar c = gamma * magSf[fp.start + i] * fp.deltaCoeffs[i];
                M.internalCoeffs[pi][i] = (-c) * tUniform<T>(1);
                M.boundaryCoeffs[pi][i] = (-c) * tUniform<T>(1);
            }
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const scalar pGamma = gamma * magSf[fp.start + i];
            M.internalCoeffs[pi][i] =  pGamma * gIC[i];
            M.boundaryCoeffs[pi][i] = (-pGamma) * gBC[i];
        }
    }
    return M;
}

// linearUpwind's DEFERRED CORRECTION, as an extensive per-cell contribution.
//
// provenance: linearUpwind.C (the `vector` specialisation, which is the one U takes) and
//             gaussConvectionScheme.C:112-115.
//   tests:    tests/test_device_laplacian_vs_host.cu, tests/test_device_cyclic_laplacian_vs_host.cu (the
//             laplacian's coefficients against the host reference, with and without a pair),
//             tests/test_peqn_cpp.cu and tests/test_rho_kepsilon_cpp.cu (div and ddt inside an
//             assembled equation). Every solver gate runs these operators; these are the ones that
//             compare the OPERATOR rather than the answer.
//
// linearUpwind derives from `upwind`, so its WEIGHTS are the upwind weights -- the matrix built by
// fvm::div above is already exactly right and does not change. The whole of the scheme is this explicit
// term, which OpenFOAM adds as
//
//     fvm += fvc::surfaceIntegrate(faceFlux*correction(vf));
//
// and fvMatrix::operator+=(DimensionedField) is `source() -= V*su` (fvMatrix.C:1855-1862), while
// V*surfaceIntegrate is the raw face sum. So the caller SUBTRACTS what this returns. That double
// negative is the easiest thing to get backwards here, which is why the sign lives in one place.
//
//     correction_f = (Cf_f - C_up) & grad(vf)_up,   up = owner if phi_f > 0 else neighbour
//
// BOUNDARY FACES CONTRIBUTE NOTHING on uncoupled patches: linearUpwind::correction initialises the
// surface field to Zero and fills only the `pSfCorr.coupled()` branch. That is not an omission to fix
// later -- it is the scheme. Coupled patches DO get a correction, and are refused elsewhere.
template <typename T, typename G>
std::vector<T> linearUpwindCorrection(
    const std::vector<scalar>& phiInternal,
    const std::vector<G>&      gradVf,
    const PrimitiveMesh&       m,
    const FvGeometry&          g)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<vector>& C  = g.C();
    const std::vector<vector>& Cf = g.Cf();

    std::vector<T> corr(nC, T{});
    for (label f = 0; f < nIf; ++f)
    {
        const scalar phi = phiInternal[f];
        const label  up  = (phi > 0.0) ? own[f] : nei[f];
        const vector d { Cf[f].x - C[up].x, Cf[f].y - C[up].y, Cf[f].z - C[up].z };
        const T      fc = phi * dotCorr(d, gradVf[up]);
        corr[own[f]] += fc;
        corr[nei[f]] -= fc;
    }
    return corr;
}

// gaussConvectionScheme::fvmDiv with the scheme's OWN weights, rather than upwind's:
//     lower = -weights*faceFlux;  upper = lower + faceFlux;  negSumDiag
// which is gaussConvectionScheme.C:29-31 verbatim. `upwind` is the special case weights = pos0(phi), and
// the plain overload below keeps that, so every existing call site is unchanged.
// ...and its COUPLED-PATCH half (linearUpwind.C, the pSfCorr.coupled() branch): the same upwind-cell
// extrapolation across a coupled face, taking the cell on the other side and ITS gradient where the
// flux enters,
//     phi > 0:  (Cf - C_own) & grad_own          else:  (Cf - delta - C_own) & grad_nbr
// where Cf - delta - C_own is the face seen from the neighbour cell. Added to what the function above
// returns, per cell, with the same sign: only the face's owner side is on this patch, and the other
// side adds its own from the paired patch.
template <typename T, typename G>
void addLinearUpwindCorrectionCoupled(
    std::vector<T>&                          corr,
    const std::vector<std::vector<scalar>>&  phiBoundary,
    const std::vector<G>&                    gradVf,
    const FvGeometry&                        g,
    const std::vector<FvPatch>&              patches)
{
    const std::vector<vector>& C = g.C();
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (!fp.coupled)
        {
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const scalar phi = phiBoundary[pi][i];
            const label own = fp.faceCells[i];
            const vector dOwn = fp.Cf[i] - C[own];
            const T fc = (phi > 0.0)
                       ? phi * dotCorr(dOwn, gradVf[own])
                       : phi * dotCorr(dOwn - fp.delta[i], patchNeighbourValue(fp, i, gradVf));
            corr[own] += fc;
        }
    }
}

template <typename T>
FvMatrix<T> div(
    const std::vector<scalar>& phiInternal,
    const std::vector<std::vector<scalar>>& phiBoundary,
    const GeometricField<T>& vf,
    const std::vector<scalar>& weights,
    const PrimitiveMesh& m,
    const std::vector<FvPatch>& patches,
    // THE SCHEME'S WEIGHTS ON EACH PATCH. OpenFOAM's weights are a surfaceScalarField and
    // gaussConvectionScheme::fvmDiv reads its boundaryField per patch (gaussConvectionScheme.C:105-108,
    // `const fvsPatchScalarField& pw = weights.boundaryField()[patchi]`), which a coupled patch fills
    // from its own two sides. `weights` above is the internal faces only, so a coupled patch needs this
    // as well; null (or an empty entry) means the caller has none, and a coupled patch is then refused
    // rather than given upwind's. Uncoupled patches ignore it -- their coefficients come from the
    // field's own valueInternalCoeffs/valueBoundaryCoeffs, which take no weight.
    const std::vector<std::vector<scalar>>* patchWeights = nullptr)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();

    FvMatrix<T> M;
    M.diag.assign(nC, 0.0);
    M.source.assign(nC, T{});
    M.upper.resize(nIf);
    M.lower.resize(nIf);
    for (label f = 0; f < nIf; ++f)
    {
        const scalar phi = phiInternal[f];
        M.lower[f] = -weights[f] * phi;
        M.upper[f] = M.lower[f] + phi;
        M.diag[own[f]] -= M.lower[f];
        M.diag[nei[f]] -= M.upper[f];
    }
    M.internalCoeffs.resize(patches.size());
    M.boundaryCoeffs.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        const std::vector<T> vIC = vf.boundary[pi]->valueInternalCoeffs();
        const std::vector<T> vBC = vf.boundary[pi]->valueBoundaryCoeffs();
        M.internalCoeffs[pi].resize(fp.size);
        M.boundaryCoeffs[pi].resize(fp.size);
        if (fp.coupled)
        {
            // coupledFvPatchField::valueInternalCoeffs(w) = w and valueBoundaryCoeffs(w) = 1 - w
            // (coupledFvPatchField.C:157-174), which fvmDiv multiplies by +patchFlux and -patchFlux.
            // The weight is the SCHEME's on this patch -- for upwind it is pos0(phi) and the overload
            // below knows it without being told; for a limited scheme it is the limiter evaluated with
            // the patch's own two sides, which only the caller can compute.
            if (!patchWeights || pi >= patchWeights->size()
                || (*patchWeights)[pi].size() != static_cast<std::size_t>(fp.size))
            {
                throw std::runtime_error(
                    "brae: fvm::div was given a scheme's INTERNAL face weights and no weights for the "
                    "coupled patch '" + fp.name + "'. OpenFOAM's weights are a surfaceScalarField and "
                    "its boundaryField is what a coupled patch takes (gaussConvectionScheme.C:105-108); "
                    "using upwind's there would run one scheme inside and another across the pair.");
            }
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar pf = phiBoundary[pi][i];
                const scalar w  = (*patchWeights)[pi][static_cast<std::size_t>(i)];
                M.internalCoeffs[pi][i] = (pf * w) * tUniform<T>(1);
                M.boundaryCoeffs[pi][i] = (-(pf * (scalar(1) - w))) * tUniform<T>(1);
            }
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const scalar pf = (pi < phiBoundary.size() && i < (label)phiBoundary[pi].size())
                            ? phiBoundary[pi][i] : 0.0;
            M.internalCoeffs[pi][i] =  pf * vIC[i];
            M.boundaryCoeffs[pi][i] = (-pf) * vBC[i];
        }
    }
    return M;
}

template <typename T>
FvMatrix<T> div(
    const std::vector<scalar>& phiInternal,
    const std::vector<std::vector<scalar>>& phiBoundary,
    const GeometricField<T>& vf,
    const PrimitiveMesh& m,
    const std::vector<FvPatch>& patches)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();

    FvMatrix<T> M;
    M.diag.assign(nC, 0.0);
    M.source.assign(nC, T{});
    M.upper.resize(nIf);
    M.lower.resize(nIf);

    for (label f = 0; f < nIf; ++f)
    {
        const scalar phi = phiInternal[f];
        const scalar w   = (phi >= 0.0) ? 1.0 : 0.0;
        M.lower[f] = -w * phi;
        M.upper[f] = M.lower[f] + phi;
        M.diag[own[f]] -= M.lower[f];
        M.diag[nei[f]] -= M.upper[f];
    }

    M.internalCoeffs.resize(patches.size());
    M.boundaryCoeffs.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        const std::vector<T> vIC = vf.boundary[pi]->valueInternalCoeffs();
        const std::vector<T> vBC = vf.boundary[pi]->valueBoundaryCoeffs();
        M.internalCoeffs[pi].resize(fp.size);
        M.boundaryCoeffs[pi].resize(fp.size);
        if (fp.coupled)
        {
            // gaussConvectionScheme::fvmDiv on a coupled patch: internalCoeffs = phi*w and
            // boundaryCoeffs = -phi*(1 - w), with upwind's w = pos0(phi) as on an internal face. The
            // second is the interface coefficient, applied to the cell on the other side.
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar pf = phiBoundary[pi][i];
                const scalar w = (pf >= 0.0) ? 1.0 : 0.0;
                M.internalCoeffs[pi][i] = (pf * w) * tUniform<T>(1);
                M.boundaryCoeffs[pi][i] = (-(pf * (scalar(1) - w))) * tUniform<T>(1);
            }
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const scalar pf = phiBoundary[pi][i];
            M.internalCoeffs[pi][i] =  pf * vIC[i];
            M.boundaryCoeffs[pi][i] = (-pf) * vBC[i];
        }
    }
    return M;
}

} // namespace fvm
} // namespace brae
