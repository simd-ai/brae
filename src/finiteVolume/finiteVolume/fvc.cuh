#pragma once
// brae::fvc, explicit finite-volume operators (mirrors OpenFOAM finiteVolume/fvc).
// Gauss linear gradient of a volScalarField -> volVectorField (internal field).
//   grad[c] = (1/V)[ sum_internal Sf*p_f (+own/-nei) + sum_boundary Sf_bf*p_bf ]
//   p_f = w*p_own + (1-w)*p_nei  (Gauss linear interpolation)
// The field's boundary must be evaluated first (p.evaluateBoundary()).
#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include <vector>

namespace brae {

// A surfaceScalarField (face flux): internal faces + per-patch boundary faces.
struct SurfaceScalarField {
    std::vector<scalar>              internal;   // nInternalFaces
    std::vector<std::vector<scalar>> boundary;   // [patch][face]
};

// ...and a surfaceVectorField, laid out the same way: Uf, the face velocity of a moving mesh
struct SurfaceVectorField {
    std::vector<vector>              internal;
    std::vector<std::vector<vector>> boundary;
};

namespace fvc {

std::vector<vector> gaussGrad(const GeometricField<scalar>& p,
                              const PrimitiveMesh& m,
                              const FvGeometry& g,
                              const std::vector<FvPatch>& patches);

// Array form, for a scalar field that is not a GeometricField. limitedLinear on a VECTOR needs
// fvc::grad(magSqr(U)) (LimitedScheme.C::calcLimiter with limitFuncs::magSqr), and magSqr(U) is a derived
// field with no patch objects of its own -- only values. Building a synthetic GeometricField for it would
// mean inventing boundary types it does not have.
std::vector<vector> gaussGrad(const std::vector<scalar>& internal,
                              const std::vector<std::vector<scalar>>& boundary,
                              const PrimitiveMesh& m,
                              const FvGeometry& g,
                              const std::vector<FvPatch>& patches);

// leastSquaresGrad: OpenFOAM's inverse-distance least-squares fit (leastSquaresGrad.C,
// leastSquaresVectors.C), NOT a Gauss sum. It is a genuinely different discretisation -- measured on
// validation/rhoLU at a developed state, swapping the limiter gradient from Gauss linear to this moves
// the assembled energy diagonal by 9.1e-03 -- so a case naming it must get it, not an approximation.
//
// Only the INTERNAL field is returned, as with gaussGrad. OpenFOAM ends calcGrad with
// lsGrad.correctBoundaryConditions() and gaussGrad::correctBoundaryConditions(vsf, lsGrad), which write
// the GRADIENT's own boundary field; brae's consumers (the limitedLinear/limitedLinearV limiters) read
// the gradient at owner and neighbour CELLS only, so those two corrections have nothing to act on here.
// A future consumer that needs grad on a patch face must add them.
std::vector<tensor> leastSquaresGrad(const std::vector<vector>& internal,
                                     const std::vector<std::vector<vector>>& boundary,
                                     const PrimitiveMesh& m,
                                     const FvGeometry& g,
                                     const std::vector<FvPatch>& patches);
std::vector<tensor> leastSquaresGrad(const GeometricField<vector>& U,
                                     const PrimitiveMesh& m,
                                     const FvGeometry& g,
                                     const std::vector<FvPatch>& patches);
std::vector<vector> leastSquaresGrad(const GeometricField<scalar>& p,
                                     const PrimitiveMesh& m,
                                     const FvGeometry& g,
                                     const std::vector<FvPatch>& patches);
std::vector<vector> leastSquaresGrad(const std::vector<scalar>& internal,
                                     const std::vector<std::vector<scalar>>& boundary,
                                     const PrimitiveMesh& m,
                                     const FvGeometry& g,
                                     const std::vector<FvPatch>& patches);

// A GRADIENT WANTED AT SOME CELLS ONLY. The interFoam alpha hooks need the normal on the patches' faces, which
// reads the cell gradient at the patches' face cells -- a ninth of RAS/electrostaticDeposition's mesh -- and a
// least-squares gradient with its cell limiter is LOCAL to a cell: its fit tensor, its sum and its limiter
// take the cell's own faces and the values across them, nothing of a neighbour's gradient.
// The subset is the cells and every internal face with one of them on either side, ascending, so that a face
// loop over `faces` reaches each listed cell's faces in the order the loop over the whole mesh does.
// leastSquaresGradAt (and cpu::cellLimitGradAt) run THE SAME FUNCTION BODY as the whole-mesh forms, handed the
// listed faces and cells in place of all of them: one transcription, not a second one that has to agree with
// the first. That is one body in the SOURCE -- the compiler is free to specialise it for the two call forms
// (gcc -O3 clones the limiter's pass on `at == nullptr`), so that the two give the same bits at a listed cell
// is HELD, not promised: by tests/test_grad_subset.cu, cell for cell, and by the driver's
// BRAE_CONTROL_NHAT_BOUNDARY_CHECK at every call. Everywhere else the arrays hold nothing meaningful.
struct GradSubset
{
    std::vector<label> cells;
    std::vector<label> faces;
    // sized to the mesh and KEPT between calls: a call clears the listed cells' entries, not the whole mesh's
    mutable std::vector<symmTensor> dd;
    mutable std::vector<symmTensor> invDd;
    mutable std::vector<vector> grad;
    mutable std::vector<scalar> maxVsf;
    mutable std::vector<scalar> minVsf;
    mutable std::vector<scalar> limiter;
    // gaussGradAt's: the listed cells' entries are the gradient, an unlisted neighbour's a partial sum
    mutable std::vector<tensor> gradU;
};
// the subset of `cells` (ascending, each once): its faces found
GradSubset gradSubset(
    const PrimitiveMesh& m,
    std::vector<label> cells);
// the scalar least-squares gradient at the subset's cells, left in at.grad
void leastSquaresGradAt(
    const std::vector<scalar>& internal,
    const std::vector<std::vector<scalar>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset& at);

// Gauss gradient of a volVectorField -> volTensorField (grad(U)_ij = sum Sf_i U_j / V).
//
// Array form, and the one that carries the implementation. A caller may need the gradient of U taken
// against PATCH VALUES OTHER than the ones the field currently holds: LimitedScheme's limiter is built
// from fvc::grad(lPhi) inside gaussConvectionScheme::fvmDiv (.C:84), which runs BEFORE the fvMatrix
// constructor that calls updateCoeffs (fvMatrix.C:396) -- so the limiter sees the boundary the previous
// iteration left, while every term after it sees the refreshed one.
std::vector<tensor> gaussGrad(const std::vector<vector>& internal,
                              const std::vector<std::vector<vector>>& boundary,
                              const PrimitiveMesh& m,
                              const FvGeometry& g,
                              const std::vector<FvPatch>& patches);

std::vector<tensor> gaussGrad(const GeometricField<vector>& U,
                              const PrimitiveMesh& m,
                              const FvGeometry& g,
                              const std::vector<FvPatch>& patches);

// ...with each coupled patch's neighbour half as the field's patch forms it (fvPatchField::patchNeighbourField):
// on a jump cyclic the cell across LESS the jump (jumpCyclicFvPatchField.C:93-130), which OpenFOAM's
// interpolate reads for fvc::grad(U): lerp(patchNeighbourField, patchInternalField, pLambda)
// (surfaceInterpolationScheme.C:284-293, through dotInterpolate at :317). The forms above take the cell across
// alone and cannot see a jump; a patch without one gives their bits.
std::vector<tensor> gaussGradCoupledJump(
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// ...and at a subset's cells, left in at.gradU: gaussGrad's own body over the subset's faces. A force integral
// reads the gradient at the walls' cells only, and the whole mesh's took most of a force sample on the boxy5
// UAV (4.94 M cells: 29 % of the run's host time with the forces sampled every iteration). Held to the whole
// mesh's bits by tests/test_grad_subset.cu.
void gaussGradAt(
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset& at);

// flux(U) = interpolate(U) & Sf  (linear interpolation, face-normal flux).
// Array form: for a vector field that is not a GeometricField (HbyA in pEqn.H, whose boundary values
// constrainHbyA partly takes from U). The GeometricField overload delegates to this one.
SurfaceScalarField flux(const std::vector<vector>& internal,
                        const std::vector<std::vector<vector>>& boundary,
                        const PrimitiveMesh& m, const FvGeometry& g,
                        const std::vector<FvPatch>& patches);

SurfaceScalarField flux(const GeometricField<vector>& U,
                        const PrimitiveMesh& m, const FvGeometry& g,
                        const std::vector<FvPatch>& patches);

// rhoFlux(rho, U) = interpolate(rho) * flux(U)  -- the MASS flux, kg/s, for the compressible solvers.
//
// Deliberately composed from interpolate() and flux() rather than fused into one loop. Both already
// reproduce OpenFOAM's linear face weights, and OF builds its compressible flux the same way
// (linearInterpolate(rho)*(linearInterpolate(U) & Sf)). Fusing would mean re-deriving those weights here,
// and any disagreement would surface much later as a fourth-digit mismatch in the pressure equation that
// looks like a p-equation bug rather than an interpolation one.
SurfaceScalarField rhoFlux(const std::vector<scalar>& rho,
                           const GeometricField<vector>& U,
                           const PrimitiveMesh& m, const FvGeometry& g,
                           const std::vector<FvPatch>& patches);

// fvc::snGrad(vf) -- the explicit surface-normal gradient, needed by SIMPLEC's phiHbyA correction.
//
// provenance: snGradScheme.C (snGrad(vf, deltaCoeffs)) and correctedSnGrad.C (the correction).
//   tests:    tests/test_divdevreff.cu, tests/test_fvc_reconstruct.cu, tests/rho_ueqn_vs_openfoam.sh --
//             the explicit operators against OpenFOAM's own; tests/test_peqn_cuda.cu and
//             tests/test_gpu_resident_turb.cu hold the device twins against them.
//
// `corrected` and `limitCoeff` come from snGradSchemes (fvcSnGrad.C:56-64 -> schemesLookup.C:249),
// NOT from the laplacian's entry. The two were one flag in brae until 2026-09-15.
//
//   internal:  dc[f]*(vf[nei] - vf[own]),  dc = nonOrthDeltaCoeffs when `corrected`, else deltaCoeffs
//              plus, when corrected, corrVecs[f] & interpolate(grad(vf))[f]
//   boundary:  pvf.snGrad() on UNCOUPLED patches -- the patch's OWN deltaCoeffs, NOT the corrected ones
//              (snGradScheme.C passes tdeltaCoeffs only in the pvf.coupled() branch), and no correction,
//              since the non-orthogonal correction vectors are zero there.
//
// The boundary value is assembled from the patch's gradient coefficients rather than from a separate
// snGrad() method: snGrad == gradientInternalCoeffs*psi_c + gradientBoundaryCoeffs by construction, so
// reusing them keeps this consistent with fvm::laplacian's boundary treatment by definition instead of
// by coincidence -- zeroGradient gives 0 from both, fixedValue gives dc*(value - psi_c) from both.
SurfaceScalarField snGrad(
    const GeometricField<scalar>& vf,
    const PrimitiveMesh&          m,
    const FvGeometry&             g,
    const std::vector<FvPatch>&   patches,
    bool                          corrected,
    // The correction takes grad(vf)'s OWN gradSchemes entry (correctedSnGrad.C:52-55, gradScheme::New(mesh,
    // mesh.gradScheme("grad(" + vf.name() + ')'))): leastSquares where the case resolves it so. This took
    // a hardcoded Gauss gradient; measured on sbMatched (SIMPLEC, transonic) with `grad(p) leastSquares`
    // against OpenFOAM at iteration 2: U 1.98e-09 with Gauss here, and the CUDA arm -- which takes the
    // case's gradient -- 5.7e-12 (tests/rho_gradp_lsq_simplec_vs_openfoam.sh).
    bool                          leastSquares = false,
    scalar                        cellLimitK   = 0.0,    // ...and its cellLimited coefficient, 0 = unlimited
    // `limited <psi>` in snGradSchemes (OF fv::limitedSnGrad): the same per-face cap fvm::laplacian's
    // own snGrad takes, min(psi*|orth|/((1 - psi)*|corr| + SMALL), 1). 0 = uncapped, as elsewhere.
    // The block's coefficient, NOT laplacianSchemes' -- these are two entries for two operators.
    scalar                        limitCoeff   = 0.0,
    // `uncorrected` and `limited 0` take nonOrthDeltaCoeffs WITHOUT the correction: OpenFOAM's
    // uncorrectedSnGrad returns nonOrthDeltaCoeffs with corrected() false (uncorrectedSnGrad.H:113-126),
    // and only orthogonalSnGrad returns deltaCoeffs. One flag ran orthogonal under both names.
    bool                          nonOrthCoeffs = false);

// fvc::interpolate of a vector field with its own patch values: linear on the internal faces, the
// patch value on a boundary face -- what createUfIfPresent.H and fvc::correctUf build Uf from.
SurfaceVectorField interpolate(
    const std::vector<vector>& cells,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// interpolate a volScalarField (cell array) to faces: linear internal; boundary = cell value
// (zeroGradient/extrapolated, as for rAU = 1/A()).
SurfaceScalarField interpolate(const std::vector<scalar>& vol,
                               const PrimitiveMesh& m, const FvGeometry& g,
                               const std::vector<FvPatch>& patches);

// div(phi) = surfaceIntegrate(phi) = (1/V)[ sum_internal phi (+own/-nei) + sum_boundary phi ].
std::vector<scalar> div(const SurfaceScalarField& phi,
                        const PrimitiveMesh& m, const FvGeometry& g,
                        const std::vector<FvPatch>& patches);

// fvc::surfaceIntegrate divides by mesh.Vsc(), NOT mesh.V() (fvcSurfaceIntegrate.C:77): on a moving
// mesh inside an alpha sub-cycle that is the volume interpolated to the sub-cycle's time. `Vsc` is
// that volume; the overload above is this one with g.V().
std::vector<scalar> div(
    const SurfaceScalarField& phi,
    const PrimitiveMesh& m,
    const std::vector<FvPatch>& patches,
    const std::vector<scalar>& Vsc);

// Boundary face gradient tensors of U (per patch), built from the cell gradient and corrected so
// the wall-normal component equals snGrad(U) (OpenFOAM gaussGrad::correctBoundaryConditions):
//   gradU_b = gradU_cell + n (x) ( snGrad(U) - n & gradU_cell ),  n = Sf/|Sf|.
std::vector<std::vector<tensor>> gradUBoundary(const GeometricField<vector>& U,
                                               const std::vector<tensor>& gradUcell,
                                               const PrimitiveMesh& m, const FvGeometry& g,
                                               const std::vector<FvPatch>& patches);

// fvc::div of a volTensorField (cell tensors + per-patch boundary face tensors) -> volVectorField:
//   div(T)[c] = (1/V)[ sum_internal (Sf & T_f)(+own/-nei) + sum_boundary (Sf & T_b) ],  linear interp.
std::vector<vector> div(const std::vector<tensor>& tCell,
                        const std::vector<std::vector<tensor>>& tBnd,
                        const PrimitiveMesh& m, const FvGeometry& g,
                        const std::vector<FvPatch>& patches);

} // namespace fvc
} // namespace brae
