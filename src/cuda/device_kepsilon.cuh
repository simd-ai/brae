#pragma once
// cf GPU offload (#3): k-epsilon turbulence physics on device. The production term GbyNu = gradU &&
// devTwoSymm(gradU) and the eddy viscosity nut = Cmu k^2/eps. The transport equations (eps/k) reuse the
// existing device assembly (div + laplacian, G4) + reaction terms + the scalar BiCGStab (G6); the wall
// functions + setValues constraint are the remaining wiring.
#include <cstdio>
#include <cstdlib>
#include <functional>

#include "cf_types.cuh"
#include "kepsilon_coeffs.cuh"
#include "device_buffer.cuh"
#include "device_ddt.cuh"          // ScalarDdt (transient turbulence ddt bundle)
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "near_wall_dist.cuh"
#include "komega_sst_coeffs.cuh"
#include "nut_wall_function.cuh"   // AtmNutkWall, the walls' atmNutkWallFunction entries
#include "spalart_coeffs.cuh"
#include "device_pcg.cuh"     // DeviceSolverPerf (turbulence solve report)
#include "grad_u_memo.cuh"   // GradUMemo, the memo described below (its own header so a caller can hold
                              // one without this header's DdtScheme)
#include <stdexcept>
#include <vector>
#include <string>

namespace brae {

struct DeviceAMI;     // cyclicAMI interface (scalar-transport coupling, optional)
struct DeviceCyclic;  // cyclic interface     (scalar-transport coupling, optional)

// OF-style turbulence residual reporting. Every turbulence scalar solve (k / epsilon / omega / nuTilda / ReThetat /
// gammaInt) appends its field name + solve perf here, in solve order, so the SIMPLE driver can print an
// "smoothSolver:  Solving for <field>, Initial residual = ..." block exactly like OpenFOAM. Cleared once per SIMPLE step.
struct ScalarSolveEntry
{
    std::string field;
    DeviceSolverPerf perf;
};
void clearTurbulenceReport();
const std::vector<ScalarSolveEntry>& turbulenceReport();

// What the last iteration's own equation can sustain for omega or epsilon, for the divergence detector
// (solvers/common/solution_health.cuh). 0: this closure sets none.
struct SecondFieldLimit
{
    scalar limit = 0.0;
};
SecondFieldLimit& secondFieldLimit();
scalar deviceFieldMax(const DeviceBuffer<scalar>& x);
// The largest value on a face that holds its own: fixedValue and the wall functions. A zeroGradient face only repeats a cell.
scalar deviceFixedFaceMax(const DeviceBoundary& db, const DeviceBuffer<scalar>& value);

// Foam::bound's message, for the fields whose guard fired this iteration. A store of its own rather than
// a field on ScalarSolveEntry: the OF-mirror closure reports its residuals through its own path and
// never fills turbStore, so a report hung off that entry reached one driver and silently not the other.
// Keyed by field name so a driver that prints per-field solve lines can interleave it exactly where
// OpenFOAM does, and one that prints a compact summary can emit them after it.
struct BoundingReport
{
    std::string field;
    scalar      minValue = 0;
    scalar      maxValue = 0;
    scalar      average  = 0;
};
void clearBoundingReports();
const std::vector<BoundingReport>& boundingReports();

// k-epsilon model coefficients (shared CPU/device definition).
// GbyNu = gradU && devTwoSymm(gradU), devTwoSymm(g) = g + g^T - (2/3)tr(g) I.  G = nut*GbyNu.
void deviceGbyNu(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                 const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                 DeviceBuffer<scalar>& gByNu, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr);

// THE grad(U) MEMO (item 65). OpenFOAM computes fvc::grad(U) once per U state when fvSolution caches it
// (gradScheme.C: the cached field is reused while the field's event number is unchanged); brae's V2
// iteration asked for it at four sites -- twice on the predictor's U, twice on the corrected U -- and
// computed it four times (12 gradKernel launches, ~4.7 ms of the composed flat plate's 60 ms/it). Every
// site evaluates U's boundary values through the same deviceBCValue on the same dbU, so at one U state
// the four are the same bits. This shares them: the Gauss gradient of each component and the boundary
// values it used, keyed on a FINGERPRINT of everything the computation reads that can move between
// sites -- the three internal fields and, per component, the boundary type, refValue, valueFraction and
// refGrad arrays -- so reuse never rests on knowing every place U is written. A hit hands back the same
// bits a fresh computation would; interface (cyclic/AMI) contributions are added by the caller on a
// copy, as before. BRAE_GRADU_MEMO=0 recomputes at every site (the identity arm); =stale never
// recomputes after the first (the gate's fail-proof: it must change the run).
// UbStored: U's STORED patch values, one buffer per component, for a caller that keeps them. OpenFOAM's
// fvc::grad(U) reads the stored values, and at a momentum ASSEMBLY those are the last evaluate's while
// dbU already carries the coefficients updateCoeffs has just moved -- re-deriving the value from dbU
// there evaluates a patch OpenFOAM has not. Null re-derives (deviceBCValue), which is the same number
// wherever the caller evaluates U's boundary before the call. The stored values are part of the
// fingerprint, so a stored call and a re-derived one never share a result.
// leastSquares: the gradient of the case's `grad(U)` entry when it resolves to leastSquares (leastSquaresGrad.C)
// rather than Gauss linear. Each scheme keeps its OWN memo -- its own buffers, fingerprint and hit flag, keyed on
// the mesh AND the scheme -- so a request is only ever answered by the scheme it asked for; the Gauss memo is the
// one every caller had before. No coupled interface is carried by the least-squares fit (the caller refuses).
const GradUMemo& deviceGradUShared(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                                   const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                                   const DeviceBuffer<scalar>* const* UbStored = nullptr,
                                   bool leastSquares = false);

// Hands the mesh's memos (both schemes') back to the pool until the next call re-takes and recomputes it: for a
// driver whose U moves between the phases that read the memo, so that no hit is lost (the steady simpleFoam step,
// after its turbulence phase).
void deviceGradUSharedRelease(const DeviceMesh& dm);

// gradU tensor (9*nC, OF convention column i = gaussGrad(U_i)) + GbyNu from a prebuilt gradU. Shared by k-eps
// (GbyNu) and kOmegaSST (which also needs gradU for S2 = 2 magSqr(symm(gradU))).
// leastSquares: the case's `grad(U)` resolves to leastSquares; the tensor is then the least-squares one from its
// own memo (deviceGradUShared), the same packing. Refused beside a cyclic or cyclicAMI pair, whose faces the
// least-squares fit of a vector does not carry.
void deviceGradU(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                 const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                 DeviceBuffer<scalar>& gradU, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr,
                 const DeviceBuffer<scalar>* const* UbStored = nullptr,
                 bool leastSquares = false);
void deviceGByNuFromGradU(const DeviceBuffer<scalar>& gradU, int nC, DeviceBuffer<scalar>& gByNu);
// The same 9*nC tensor from OpenFOAM's least-squares fit: leastSquaresGrad.C's calcGrad on a vector
// is lsGrad += ownLs*deltaVsf (an outer product), so column j is the SCALAR least-squares gradient of
// U_j and the three components are three deviceLeastSquaresGrad calls packed exactly as deviceGradU
// packs its Gauss ones. UbStored: the stored patch values when the caller holds them, else the
// boundary is evaluated from dbU. Coupled interfaces are not taken (the rho mirror refuses them).
void deviceLeastSquaresGradU(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                             const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                             DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>* const* UbStored = nullptr);
// OF grad(U) cellLimited Gauss linear <k> applied to a grad(U) TENSOR (per U-component minmod limiter). For the
// turbulence strain S2 + production, which OF computes from fvc::grad(U) = the (cellLimited) grad(U) scheme.
void deviceCellLimitGradU(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                          const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                          DeviceBuffer<scalar>& gradU, scalar kc,
                          const DeviceCyclic* cyc = nullptr, const DeviceAMI* ami = nullptr,
                          const DeviceBuffer<scalar>* const* UbStored = nullptr);

// nut = Cmu k^2 / eps.
void deviceNut(const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& eps, DeviceBuffer<scalar>& nut,
               const KEpsilonCoeffs& co = {});

// OF Foam::bound(vsf, lowerBound): where a cell falls below the floor, replace it with the bounded
// neighbour-average (fvc::average(max(vsf,floor))*pos0(-vsf)), NOT a hard clamp; floor elsewhere.
// Foam::bound's min/max/average over the field as it stands, and whether the guard fires -- computed
// BEFORE the clamp, as OpenFOAM does. Returns true when min < lowerBound, i.e. when OpenFOAM would
// print. One reduction and ONE mailbox read (the three values ride a single publish, so this costs what
// reading one scalar costs); measured at 306k it is ~50 us per field against a turbulence block of
// 12-15 ms. BRAE_BOUND_REPORT=0 skips it for a measurement run.
//
// THE MIN AND MAX INCLUDE THE BOUNDARY; THE AVERAGE DOES NOT. OpenFOAM's guard is min(vsf), and
// min/max on a GeometricField are UNARY_REDUCTION_FUNCTION_WITH_BOUNDARY (GeometricFieldFunctions.C:427)
// -- internal field AND every patch field. So a case whose cells are all above the bound but whose one
// patch face is below it still trips the guard and still prints. The `average:` in the same line is
// gAverage(vsf.primitiveField()) (FieldFunctions.C:647): the INTERNAL field only, arithmetic, not
// volume-weighted. Getting that asymmetry backwards changes both the number printed and whether it
// prints at all. xBnd is the evaluated patch values (deviceBCValue); null means no boundary to fold in.
bool deviceBoundingReport(
    const DeviceBuffer<scalar>& x,
    const DeviceBuffer<scalar>* xBnd,
    scalar                      lowerBound,
    scalar&                     minOut,
    scalar&                     maxOut,
    scalar&                     avgOut);

// `fieldName` and `db` are what makes this emit Foam::bound's message (bound.C:38-46). Both default to
// off so a caller that has neither stays silent rather than printing a line with the wrong name or a
// guard that misses a boundary-only trigger; a site left unwired is a missing diagnostic, not a wrong
// one. Pass the field's DeviceBoundary wherever the caller has it: OpenFOAM's guard mins over the patch
// values too, so without it the message is emitted on a narrower condition than OpenFOAM's.
void deviceBoundField(
    const DeviceMesh&     dm,
    DeviceBuffer<scalar>& x,
    scalar                floor,
    const char*           fieldName = nullptr,
    const DeviceBoundary* db = nullptr);

// Static wall geometry for the wall functions (nearWallDist y, wall-face cell/deltaCoeffs/velocity, 1/nWallFaces).
struct DeviceWallData
{
    int nWF = 0;
    // isWallCell: "this cell's epsilon/omega is FIXED by a wall function". Not the same question as
    // "does this cell touch a wall patch", and the difference is a cyclicACMI. Its non-overlap patch is
    // a wall of area (1-mask)*A, so a fully OPEN one is a wall face with no wall behind it, and OF does
    // not constrain its cell -- cyclicACMIFvPatchField::manipulateMatrix redirects to the non-overlap
    // patch with weights (1-mask), and epsilonWallFunction only constrains where weight > 1e-5.
    // See buildDeviceWallData for what counting them anyway cost.
    DeviceBuffer<label>  wfCell, isWallCell;
    // Wall-face gather grouped by cell -- see the note in buildWallData. nWC wall cells; wcCell[i] is the
    // mesh cell, and wcFace[wcStart[i] .. wcStart[i+1]) are its wall faces in ascending face index.
    int                  nWC = 0;
    DeviceBuffer<label>  wcCell, wcStart, wcFace;
    // ...and the weight itself, for the partially blocked faces in between: OF blends rather than
    // switches, G[c] = (1-w)*G[c] + w*G0[c] and the same for epsilon (epsilonWallFunction.C:592).
    DeviceBuffer<scalar> wallW;
    DeviceBuffer<scalar> wfY, wfDc;
    // the wall faces' velocity, U's patch value: a snapshot at the build, which is U's value at every later instant on a
    // wall that fixes it. On a wall whose U is a transform of its cells (slip, partialSlip, fixedNormalSlip) the value
    // moves with them, and refreshUw asks the closures to re-gather it from U's boundary before the wall functions read
    // it (deviceRefreshWallVelocity) -- hence mutable: the closures hold this struct const
    mutable DeviceBuffer<scalar> wfUwx, wfUwy, wfUwz;
    bool                 refreshUw = false;
    // 1/(the wall faces of a cell), the wall functions' corner weight. A cell array, read at the wall cells alone (the
    // wall-cell kernels' invNw[wcCell[i]]); under BRAE_MEMX_MESH_INVNW_WALLCELL (memory profile m5, or =1) one entry a
    // WALL CELL, invNw[i] for wcCell[i], and invNwByWallCell set: the same doubles, nWC of them where there were nCells
    // (128 MiB at 16.7 M cells)
    DeviceBuffer<scalar> invNw;
    bool                 invNwByWallCell = false;
    // epsilonWallFunction's OWN Cmu^0.25, Cmu^0.75, kappa, E and yPlusLam per WALL face (from the
    // epsilon patch's entry, WallFunctionCoeffs; item 16h-port). Empty -> the kernels use the
    // model-wide KEpsilonCoeffs values, which is what the legacy drivers still hand them.
    DeviceBuffer<scalar> wfCmu25, wfCmu75, wfKappa, wfE, wfYplLam;
    // ...and omegaWallFunction's own beta1 per wall face (omegaWallFunctionFvPatchScalarField.C:408, default 0.075; omegaVis
    // = 6 nuw/(beta1 y^2), :222), filled with the five above when the walls' second field is omega (fillOmegaWallCoeffs).
    // Empty -> the model's beta1, which is what the closure is handed
    DeviceBuffer<scalar> wfBeta1;
    // epsilonWallFunction's OWN `lowReCorrection` per wall face, 1 or 0. EMPTY means the driver
    // filling this struct still carries one flag for every wall, and the kernel falls back to the
    // scalar it is passed -- the same nullable convention as the five above.
    DeviceBuffer<scalar> wfLowRe;
    // each wall face's epsilon (omega) condition's blender and its binomial exponent (wallFunctionBlenders; WallBlend codes,
    // fillWallBlend). EMPTY when every wall runs its condition's default, and the kernels then run that default as before
    DeviceBuffer<label>  wfBlend;
    DeviceBuffer<scalar> wfBlendN;
    // atmEpsilonWallFunction / atmOmegaWallFunction per wall face: 1 where the face's epsilon (omega) patch is one, and its
    // z0. EMPTY when no wall face carries one, and the kernels then run the smooth wall functions on every face
    // (fillAtmWallZ0)
    DeviceBuffer<label>  wfAtm;
    DeviceBuffer<scalar> wfAtmZ0;
    // Per boundary face, in the boundary descriptors' order (coupled interfaces left out, as bndIsWall_): 1 on a wall-type patch,
    // where wallDist's y is 0 -- what kOmegaSSTBase::F1 evaluates on a wall face (deviceF1OnPatch)
    DeviceBuffer<label>  isWallFace;
    // Each wall face's place among those boundary faces, and how many there are: what a closure needs to read the STORED wall
    // nut out of the driver's boundary nut (deviceStoredWallNut). Made by the same walk as the wall faces and isWallFace, so
    // the three cannot drift apart
    DeviceBuffer<label>  wfBnd;
    label                nBndFaces = -1;
};
// A GATE'S CONTROL, deliberately wrong: BRAE_CONTROL_WALL_COEFFS_MODEL=1 hands the omega and nut wall functions the
// model-wide Cmu, kappa, E and beta1 on every wall face rather than each patch's own (the per-face arrays left unread), as
// brae ran them before. Said once per run
inline bool wallCoeffsModelControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_WALL_COEFFS_MODEL") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("  *** CONTROL MODE: the omega and nut wall functions take the model-wide Cmu, kappa, E and beta1 on every "
                    "wall, not their patch's own. This run is deliberately wrong. ***\n");
    }
    return on;
}

// fvm::SuSp(rho*s, x) splits on the sign of rho*s (fvmSup.C:268-270): where rho < 0 the kernels move rho*|s| across
// after the plain split, which keeps its rounding. CONTROL BRAE_CONTROL_SUSP_SPLIT_BEFORE_RHO=1: s's sign alone
inline bool suspSplitBeforeRhoControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_SUSP_SPLIT_BEFORE_RHO") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_SUSP_SPLIT_BEFORE_RHO INJECTED: k's, epsilon's and omega's SuSp terms "
                    "split on the sign before rho multiplies, not on the whole coefficient's; wrong where rho < 0\n");
    }
    return on;
}

// The predicate the wall set is built on, in one place so the DeviceWallData faces and the wall-face ->
// boundary-face map below cannot drift apart.
inline bool isTurbWallPatch(const std::vector<FvPatch>& fvp, std::size_t pi, const std::vector<char>& wfPatch)
{
    if (fvp[pi].type != "wall") return false;
    return wfPatch.empty() || (pi < wfPatch.size() && wfPatch[pi]);
}

// The wall velocity comes in per patch rather than from a GeometricField, because on a MOVING mesh the
// two can disagree: `movingWallVelocity` is assigned into the solver's device boundary after the move
// (setPatchVelocity), and the host field is not what the solver imposes. See refreshWallData.
// `wfPatch`, when non-empty, says which patches carry the turbulence wall function -- see
// DeviceSimpleControls::turbWallPatch and wallFunctionPatchMask below. A patch has to be BOTH a `wall`
// and named by its epsilon/omega BC, because that is the set OpenFOAM overrides: the wall function is a
// BC object on that field, so a `wall`-typed patch whose epsilon BC is plain zeroGradient gets nothing.
// Empty = fall back to the patch type alone, which is what the SA and LES paths want.
inline DeviceWallData buildDeviceWallData(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    const std::vector<std::vector<vector>>& wallU,
    const std::vector<char>& wfPatch = {},
    // the near-wall distance where the caller has it already (refreshDeviceInterTurbulenceGeometry, which
    // measures it once a move for this and for the faces' y); null measures it here
    const std::vector<std::vector<scalar>>* yGiven = nullptr)
{
    const std::vector<std::vector<scalar>> yOwn = yGiven ? std::vector<std::vector<scalar>>{}
                                                         : nearWallDist(m, g, fvp);
    const std::vector<std::vector<scalar>>& yW = yGiven ? *yGiven : yOwn;
    std::vector<label> wfCell;
    std::vector<scalar> wfY, wfDc, wux, wuy, wuz;
    std::vector<label> nw(m.nCells(), 0);
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        if (isTurbWallPatch(fvp, pi, wfPatch))
        {
            const std::vector<vector>& uv = wallU[pi];
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                const label c = fvp[pi].faceCells[i];
                wfCell.push_back(c);
                wfY.push_back(yW[pi][i]);
                wfDc.push_back(fvp[pi].deltaCoeffs[i]);
                wux.push_back(uv[i].x);
                wuy.push_back(uv[i].y);
                wuz.push_back(uv[i].z);
                ++nw[c];
            }
        }
    std::vector<scalar> invNw(m.nCells(), 0.0);
    std::vector<label> isW(m.nCells(), 0);
    for (label c = 0; c < m.nCells(); ++c)
        if (nw[c] > 0)
        {
            invNw[c] = 1.0 / nw[c];
            isW[c] = 1;
        }

    // WALL-CELL GATHER ADDRESSING (determinism).
    //
    // The wall kernels used to run one thread per wall FACE and atomicAdd the near-wall production into
    // G0[cell] and eps0/omega0[cell]. `invNw` is 1/(wall faces on this cell), so cells with more than one
    // wall face demonstrably exist -- and for those the summation order was whatever order the faces
    // happened to be scheduled in. It is a rare race (most wall cells have exactly one wall face), which
    // made it worse rather than better: two identical 1-iteration pitzDaily runs came out bit-identical
    // twice and 1 ULP apart on the third, on epsilon and nut only. The SIMPLE loop then amplified that
    // single ULP to 1.3e-3 by iteration 20.
    //
    // Grouping the wall faces by cell lets one thread own a cell and sum its faces in ascending face
    // index -- a fixed order -- then write once.
    std::vector<label> wcCell;
    for (label c = 0; c < m.nCells(); ++c) if (nw[c] > 0) wcCell.push_back(c);
    std::vector<label> cellSlot(m.nCells(), -1);
    for (std::size_t i = 0; i < wcCell.size(); ++i) cellSlot[wcCell[i]] = static_cast<label>(i);

    std::vector<label> wcStart(wcCell.size() + 1, 0);
    for (std::size_t f = 0; f < wfCell.size(); ++f) ++wcStart[cellSlot[wfCell[f]] + 1];
    for (std::size_t i = 0; i < wcCell.size(); ++i) wcStart[i+1] += wcStart[i];
    std::vector<label> wcFace(wfCell.size());
    {
        std::vector<label> at(wcStart.begin(), wcStart.end() - 1);
        for (std::size_t f = 0; f < wfCell.size(); ++f)
            wcFace[at[cellSlot[wfCell[f]]]++] = static_cast<label>(f);
    }
    // THE ACMI NON-OVERLAP WALL IS ONLY A WALL WHERE IT IS CLOSED.
    //
    // A cyclicACMI carries a coincident wall (its nonOverlapPatch) whose area is (1-mask)*A, so on the
    // covered part of the interface it is a `wall` patch with essentially zero area -- and brae counted
    // every one of its faces as a wall face. That put the near-wall epsilon on cells that are not near a
    // wall at all, and worse, deviceSolveScalarTransport zeroes the AMI off-diagonal for wall cells
    // (their value is fixed), so epsilon lost its interface coupling entirely.
    //
    // OF gates it: cyclicACMIFvPatchField::manipulateMatrix hands the non-overlap patch field a weight
    // of (1-mask) and epsilonWallFunction acts only where that exceeds tolerance_ = 1e-5, blending
    // rather than switching in between. The weight is exactly the patch's areaFraction, which brae
    // already has as scaled/raw |Sf| -- 1 on every ordinary wall, since rawMagSf falls back to magSf.
    //
    // Measured on pimpleFoam/RAS/oscillatingInletACMI2D, one step from OpenFOAM's own t=0.01: epsilon on
    // the channel's interface column was 8.20x OF's and the duct's covered band 4.09x, with the fully
    // blocked cells already correct to 3.9e-06 -- the giveaway that this was about which faces count as
    // wall, not about the wall function itself.
    constexpr scalar ACMI_WALL_TOL = 1e-5;   // OF epsilonWallFunctionFvPatchScalarField::tolerance_
    std::vector<scalar> wallW(m.nCells(), 0.0);
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        if (fvp[pi].type == "wall")
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                const label f = fvp[pi].start + i;
                const scalar raw = g.rawMagSf(f);
                const scalar frac = raw > scalar(0) ? g.magSf()[f]/raw : scalar(1);   // OF areaFraction()
                const label c = fvp[pi].faceCells[i];
                if (frac > wallW[c]) wallW[c] = frac;
            }
    for (label c = 0; c < m.nCells(); ++c)
        if (wallW[c] <= ACMI_WALL_TOL) isW[c] = 0;   // a wall face with no wall behind it
    DeviceWallData w;
    w.nWF = static_cast<int>(wfCell.size());
    w.nWC = static_cast<int>(wcCell.size());
    w.wcCell.copyFrom(wcCell);
    w.wcStart.copyFrom(wcStart);
    w.wcFace.copyFrom(wcFace);
    w.wfCell.copyFrom(wfCell);
    w.wfY.copyFrom(wfY);
    w.wfDc.copyFrom(wfDc);
    w.wfUwx.copyFrom(wux);
    w.wfUwy.copyFrom(wuy);
    w.wfUwz.copyFrom(wuz);
    // every reader of invNw indexes it by invNwByWallCell, so the form covers every case
    static const bool invNwByWallCell = memx::on("BRAE_MEMX_MESH_INVNW_WALLCELL");
    if (invNwByWallCell)
    {
        std::vector<scalar> invNwWc(wcCell.size());
        for (std::size_t i = 0; i < wcCell.size(); ++i)
        {
            invNwWc[i] = invNw[static_cast<std::size_t>(wcCell[i])];
        }
        w.invNw.copyFrom(invNwWc);
        w.invNwByWallCell = true;
    }
    else
    {
        w.invNw.copyFrom(invNw);
    }
    w.isWallCell.copyFrom(isW);
    w.wallW.copyFrom(wallW);
    {
        std::vector<label> wallFace;
        std::vector<label> wfBnd;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            if (isTurbWallPatch(fvp, pi, wfPatch))
                for (label i = 0; i < fvp[pi].size; ++i)
                    wfBnd.push_back(static_cast<label>(wallFace.size()) + i);
            wallFace.insert(wallFace.end(), static_cast<std::size_t>(fvp[pi].size), fvp[pi].type == "wall" ? 1 : 0);
        }
        w.isWallFace.copyFrom(wallFace);
        w.wfBnd.copyFrom(wfBnd);
        w.nBndFaces = static_cast<label>(wallFace.size());
        if (static_cast<int>(wfBnd.size()) != w.nWF)
            throw std::logic_error("buildDeviceWallData: " + std::to_string(wfBnd.size()) + " wall faces among the boundary faces, "
                                   + std::to_string(w.nWF) + " in the wall set (a wall patch that is a coupled interface?)");
    }
    return w;
}

// Convenience overload: take the wall velocities off a U field's boundary. This is the construction-time
// path, where the host field and the device boundary still agree.
inline DeviceWallData buildDeviceWallData(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    const GeometricField<vector>& U,
    const std::vector<char>& wfPatch = {})
{
    // A wall patch that holds its file `value` until its first update (startFromValue: uniformNormalFixedValue,
    // rotatingWallVelocity) gives the wall functions the value that update forms: OpenFOAM's wall functions read U's
    // patch value at the turbulence correction (omegaWallFunction's G from Uw.snGrad()), after the first momentum
    // assembly's updateCoeffs has set it (rotatingWallVelocityFvPatchVectorField.C:116-138). The file's value here held a
    // rotating wall at it for the whole run: k on the bc_rows wall 0.46 (simpleFoam) and 0.38 (pimpleFoam) off OpenFOAM
    // (Arrhenius 6703936).
    std::vector<std::vector<vector>> wallU(fvp.size());
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (fvp[pi].type != "wall")
        {
            continue;
        }
        const fvPatchField<vector>& pf = *U.boundary[pi];
        wallU[pi] = pf.startPending() ? pf.firstUpdateValues() : pf.value();
    }
    return buildDeviceWallData(m, g, fvp, wallU, wfPatch);
}

// Each epsilonWallFunction patch's OWN Cmu^0.25, Cmu^0.75, kappa, E and yPlusLam per wall face, in buildDeviceWallData's
// walk (the same isTurbWallPatch over fvp and wfPatch), from per-patch Cmu, kappa and E (DeviceSimpleControls::epsWall*).
// Empty lists leave the arrays empty, and the kernels then take the model-wide scalars. yPlusLam is
// wallFunctionCoefficients::yPlusLam: 10 passes of log(max(E y, 1))/kappa from 11.
// The same serves omegaWallFunction (atmOmegaWallFunction), whose patch also carries its own beta1: `beta1`, one entry per
// patch, fills wfBeta1 (empty leaves it empty, and the omega kernel then takes the model's).
inline void fillEpsilonWallCoeffs(
    DeviceWallData& w,
    const std::vector<FvPatch>& fvp,
    const std::vector<char>& wfPatch,
    const std::vector<scalar>& cmu,
    const std::vector<scalar>& kappa,
    const std::vector<scalar>& E,
    const std::vector<scalar>& beta1 = {})
{
    if (cmu.empty())
    {
        return;
    }
    if (cmu.size() != fvp.size() || kappa.size() != fvp.size() || E.size() != fvp.size()
        || (!beta1.empty() && beta1.size() != fvp.size()))
    {
        throw std::runtime_error("brae: fillEpsilonWallCoeffs: the per-patch coefficient lists do not match the patches");
    }
    std::vector<scalar> c25;
    std::vector<scalar> c75;
    std::vector<scalar> ka;
    std::vector<scalar> e;
    std::vector<scalar> ypl;
    std::vector<scalar> b1;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (!isTurbWallPatch(fvp, pi, wfPatch))
        {
            continue;
        }
        scalar yl = 11.0;
        for (int it = 0; it < 10; ++it)
        {
            yl = std::log(std::fmax(E[pi] * yl, scalar(1))) / kappa[pi];
        }
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            c25.push_back(std::pow(cmu[pi], 0.25));
            c75.push_back(std::pow(cmu[pi], 0.75));
            ka.push_back(kappa[pi]);
            e.push_back(E[pi]);
            ypl.push_back(yl);
            if (!beta1.empty())
            {
                b1.push_back(beta1[pi]);
            }
        }
    }
    if (static_cast<int>(c25.size()) != w.nWF)
    {
        throw std::runtime_error("brae: fillEpsilonWallCoeffs: " + std::to_string(c25.size()) + " wall faces against the "
                                 "wall data's " + std::to_string(w.nWF) + "; the two walks disagree on what a wall is");
    }
    if (c25.empty())
    {
        return;
    }
    w.wfCmu25.copyFrom(c25);
    w.wfCmu75.copyFrom(c75);
    w.wfKappa.copyFrom(ka);
    w.wfE.copyFrom(e);
    w.wfYplLam.copyFrom(ypl);
    if (!b1.empty())
    {
        w.wfBeta1.copyFrom(b1);
    }
}

// Each wall face's epsilon (omega) blender and its `lowReCorrection`, in buildDeviceWallData's walk (the same
// isTurbWallPatch over fvp and wfPatch), from each patch's condition: its blender (WallFunctionCoeffs::blend, blendN,
// which the factory resolved from the patch's dictionary, fv_patch_field.cuh resolveWallBlender; kind -1 on a condition
// that does not read one, atmEpsilon and atmOmega, which override calculate) and its lowRe. `omega` says which field the
// conditions are on, for the default: binomial with n 2 on omega, stepwise on epsilon. The blender arrays are filled only
// when some wall face runs a blender other than that default (otherwise they stay empty and the kernel runs that
// default); the lowRe array always, so each face's own switch decides and not the model-wide flag the kernel falls back
// to without it (on when any wall set it)
inline void fillWallBlend(
    DeviceWallData& w,
    const std::vector<FvPatch>& fvp,
    const std::vector<char>& wfPatch,
    bool omega,
    const std::vector<WallBlender>& blenders,
    const std::vector<char>& lowRes)
{
    w.wfBlend.resize(0);
    w.wfBlendN.resize(0);
    w.wfLowRe.resize(0);
    if (blenders.empty())
    {
        return;
    }
    if (blenders.size() != fvp.size() || lowRes.size() != fvp.size())
    {
        throw std::runtime_error("brae: fillWallBlend: the per-patch lists do not match the patches");
    }
    const WallBlender def = defaultWallBlender(omega ? "omegaWallFunction" : "epsilonWallFunction");
    bool anyBlend = false;
    std::vector<label> blend;
    std::vector<scalar> blendN;
    std::vector<scalar> lowRe;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (!isTurbWallPatch(fvp, pi, wfPatch))
        {
            continue;
        }
        const bool own = blenders[pi].kind >= 0;
        const int b = own ? blenders[pi].kind : def.kind;
        const scalar n = own ? blenders[pi].n : def.n;
        anyBlend = anyBlend || b != def.kind || (b == static_cast<int>(WallBlend::Binomial) && n != def.n);
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            blend.push_back(b);
            blendN.push_back(n);
            lowRe.push_back(lowRes[pi] > 0 ? scalar(1) : scalar(0));
        }
    }
    if (static_cast<int>(blend.size()) != w.nWF)
    {
        throw std::runtime_error("brae: fillWallBlend: " + std::to_string(blend.size()) + " wall faces against the wall "
                                 "data's " + std::to_string(w.nWF) + "; the two walks disagree on what a wall is");
    }
    if (anyBlend)
    {
        w.wfBlend.copyFrom(blend);
        w.wfBlendN.copyFrom(blendN);
    }
    if (!lowRe.empty())
    {
        w.wfLowRe.copyFrom(lowRe);
    }
}

// fillWallBlend's per-patch lists from the second field's conditions: each patch's blender and, on epsilon, its
// lowReCorrection (epsilonWallFunctionFvPatchScalarField.C:414, read by atmEpsilonWallFunction too)
inline void wallBlendLists(
    const GeometricField<scalar>& second,
    bool omega,
    std::vector<WallBlender>& blenders,
    std::vector<char>& lowRes)
{
    blenders.assign(second.boundary.size(), WallBlender{});
    lowRes.assign(second.boundary.size(), 0);
    for (std::size_t pi = 0; pi < second.boundary.size(); ++pi)
    {
        const WallFunctionCoeffs& wc = second.boundary[pi]->wallCoeffs();
        blenders[pi] = WallBlender{wc.blend, wc.blendN};
        lowRes[pi] = (!omega && second.boundary[pi]->isTurbulenceWallFunction() && wc.lowRe > 0) ? 1 : 0;
    }
}

// atmEpsilonWallFunction / atmOmegaWallFunction on the wall faces, in buildDeviceWallData's walk (the same isTurbWallPatch
// over fvp and wfPatch): z0PerPatch[pi] is the patch's per-face z0 where its epsilon (omega) condition is one of the two,
// empty otherwise. No such patch leaves the arrays empty.
inline void fillAtmWallZ0(
    DeviceWallData& w,
    const std::vector<FvPatch>& fvp,
    const std::vector<char>& wfPatch,
    const std::vector<std::vector<scalar>>& z0PerPatch)
{
    w.wfAtm.resize(0);
    w.wfAtmZ0.resize(0);
    if (z0PerPatch.empty())
    {
        return;
    }
    if (z0PerPatch.size() != fvp.size())
    {
        throw std::runtime_error("brae: fillAtmWallZ0: the per-patch z0 lists do not match the patches");
    }
    bool any = false;
    std::vector<label> on;
    std::vector<scalar> z0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (!isTurbWallPatch(fvp, pi, wfPatch))
        {
            continue;
        }
        const std::vector<scalar>& zp = z0PerPatch[pi];
        if (!zp.empty() && static_cast<label>(zp.size()) != fvp[pi].size)
        {
            throw std::runtime_error("brae: fillAtmWallZ0: patch " + fvp[pi].name + " carries "
                                     + std::to_string(zp.size()) + " z0 values for " + std::to_string(fvp[pi].size)
                                     + " faces");
        }
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            on.push_back(zp.empty() ? 0 : 1);
            z0.push_back(zp.empty() ? scalar(0) : zp[static_cast<std::size_t>(i)]);
            any = any || !zp.empty();
        }
    }
    if (static_cast<int>(on.size()) != w.nWF)
    {
        throw std::runtime_error("brae: fillAtmWallZ0: " + std::to_string(on.size()) + " wall faces against the wall data's "
                                 + std::to_string(w.nWF) + "; the two walks disagree on what a wall is");
    }
    if (!any)
    {
        return;
    }
    w.wfAtm.copyFrom(on);
    w.wfAtmZ0.copyFrom(z0);
}

// The slots of the wall faces' z0 (DeviceWallData::wfAtmZ0), in fillAtmWallZ0's walk: tables holds (patch index, table) for
// each atmEpsilon/atmOmega patch whose z0 is one
inline std::vector<AtmZ0Slot> atmWallZ0Slots(
    const std::vector<FvPatch>& fvp,
    const std::vector<char>& wfPatch,
    const std::vector<std::pair<std::size_t, Function1>>& tables)
{
    std::vector<AtmZ0Slot> out;
    label start = 0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (!isTurbWallPatch(fvp, pi, wfPatch))
        {
            continue;
        }
        for (const auto& t : tables)
        {
            if (t.first == pi)
            {
                AtmZ0Slot sl;
                sl.start = start;
                sl.count = fvp[pi].size;
                sl.fn = t.second;
                out.push_back(std::move(sl));
            }
        }
        start += fvp[pi].size;
    }
    return out;
}

// z0[start + i] = fn(t) on each slot's faces, and the same into a NutWallLawCase array's z0. CONTROL
// BRAE_CONTROL_ATM_Z0_FROZEN=1: nothing written, the table held at its value at the time the field was read (the frozen
// roughness). Deliberately wrong
void deviceApplyAtmZ0(
    DeviceBuffer<scalar>& z0,
    const std::vector<AtmZ0Slot>& slots,
    scalar t);
void deviceApplyAtmZ0(
    DeviceBuffer<NutWallLawCase>& law,
    const std::vector<AtmZ0Slot>& slots,
    scalar t);

// epsilonWallFunction near-wall values: eps0 = (1/nWall) Cmu^.75 k^1.5/(kappa y); G0 = (1/nWall)(nutw+nu)*
// |snGrad U|*Cmu^.25 sqrt(k)/(kappa y); nutw = nutkWallFunction. (eps0/G0 zeroed then scattered with atomics.)
void deviceWallEpsG0(const DeviceWallData& w, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& Ux,
                     const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz, scalar nu,
                     DeviceBuffer<scalar>& eps0, DeviceBuffer<scalar>& G0, const KEpsilonCoeffs& co = {}, int nutWall = 0,
                     AtmNutkWall atm = {},   // atmNutkWallFunction (rough) on the walls for the G0 wall nut, when on
                     const DeviceBuffer<scalar>* nuFace = nullptr,       // compressible: nu = mu_b/rho_b per WALL face
                     // The STORED wall nut in WALL-face order (the nut boundary as it entered correct()).
                     // OpenFOAM's epsilonWallFunction reads nutw[facei] from the nut patch field -- the
                     // value the previous correctNut() or validate() left there -- not a fresh
                     // nutkWallFunction of the current k and nu_w. Null keeps the recomputation.
                     const DeviceBuffer<scalar>* nutwStored = nullptr);
// (epsilonWallFunction's `lowReCorrection` rides on KEpsilonCoeffs::epsLowRe, so it reaches the kernel
//  without threading a flag through every caller.)

// add the eps / k reaction (Sp/Su) + SuSp(divU) terms to a matrix's diag/source (in place).
void deviceEpsReaction(const DeviceMesh& dm, const DeviceBuffer<scalar>& eps, const DeviceBuffer<scalar>& k,
                       const DeviceBuffer<scalar>& gByNu, const DeviceBuffer<scalar>& divU,
                       DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source, const KEpsilonCoeffs& co = {},
                       const DeviceBuffer<scalar>* rho = nullptr);   // compressible: alpha*rho on every RHS term
void deviceKReaction(const DeviceMesh& dm, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& eps,
                     const DeviceBuffer<scalar>& G, const DeviceBuffer<scalar>& divU,
                     DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source,
                     const DeviceBuffer<scalar>* rho = nullptr);   // compressible: alpha*rho on every RHS term
// realizableKE (OF RAS/realizableKE): variable Cmu (rCmu) + strain magnitude magS from the gradU tensor; nut =
// rCmu*k^2/eps; eps reaction = strain production C1*magS*eps - destruction C2*eps^2/(k+sqrt(nu*eps)). Cell-local
// (no halo), so the distributed kEps correct reuses them on its already-halo-consistent gradU tensor.
void deviceRealizableStrain(const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& k,
                            const DeviceBuffer<scalar>& eps, scalar A0, int nC,
                            DeviceBuffer<scalar>& rCmu, DeviceBuffer<scalar>& magS);
void deviceRealizableNut(const DeviceBuffer<scalar>& rCmu, const DeviceBuffer<scalar>& k,
                         const DeviceBuffer<scalar>& eps, DeviceBuffer<scalar>& nut);
// ...and on the 'calculated' patches calcMask marks: rCmu from the patch's own grad(U) (the cell's with the patch's snGrad as
// its normal component), k and epsilon, as the field arithmetic in correctNut gives it there
void deviceRealizableNutBoundary(const DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& kBnd,
                                 const DeviceBuffer<scalar>& eBnd, const DeviceBuffer<scalar>& gradU, int nC,
                                 const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                                 const DeviceBuffer<scalar>& Uz, const DeviceBuffer<label>& calcMask, scalar A0,
                                 DeviceBuffer<scalar>& nutBnd,
                                 const DeviceBuffer<scalar>* const* UbForSnGrad = nullptr);   // U's patch values to form
                                                                                         // the snGrad from, when all three
                                                                                         // are whole; else U's evaluate
void deviceEpsReactionRealizable(const DeviceMesh& dm, const DeviceBuffer<scalar>& eps, const DeviceBuffer<scalar>& k,
                                 const DeviceBuffer<scalar>& magS, scalar nu, scalar C2,
                                 DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source);
// kOmegaSSTLM (Langtry-Menter gamma-ReThetat transition) source-prep, exported for the distributed LM correct.
// Cell-local (gradU is the only halo-coupled input, provided by the caller). ReThetat/gammaInt are the two extra
// transport fields; deviceLMReDiff = sigmaThetat*(nut+nu); Prep fills the semi-implicit sp/su + Fth; GammaEff the
// effective intermittency (feeds the SST k-production modulation); AddReaction folds sp/su into a transport diag/src.
void deviceLMReDiff(const DeviceBuffer<scalar>& nut, scalar nu, DeviceBuffer<scalar>& D,
    const KOmegaSSTLMCoeffs& lm);
void deviceLMReThetatPrep(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, scalar nu,
    DeviceBuffer<scalar>& Fth, DeviceBuffer<scalar>& spR, DeviceBuffer<scalar>& suR,
    const KOmegaSSTLMCoeffs& lm);
void deviceLMGammaPrep(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, scalar nu,
    DeviceBuffer<scalar>& spG, DeviceBuffer<scalar>& suG, const KOmegaSSTLMCoeffs& lm);
void deviceLMGammaEff(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, const DeviceBuffer<scalar>& Fth,
    scalar nu, DeviceBuffer<scalar>& gammaIntEff);
void deviceLMAddReaction(const DeviceMesh& dm, const DeviceBuffer<scalar>& sp, const DeviceBuffer<scalar>& su,
    DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source);

// Boundary nut per face: wall faces -> nutkWallFunction(k[cell], y, nu); other faces -> nut[cell]. Gives the
// true wall eddy viscosity for the momentum boundary nuEff (vs the cell-value approximation).
// EACH BOUNDARY FACE'S nut WALL-FUNCTION COEFFICIENTS: its nut patch's own Cmu^0.25, kappa, E and yPlusLam, and
// nutUBlendedWallFunction's n, in the device boundary's face order (coupled interfaces left out). OpenFOAM's nut wall
// functions read them from their patch dictionary (nutWallFunctionFvPatchScalarField.C:46, wallFunctionCoefficients.C:73-78;
// nutUBlendedWallFunctionFvPatchScalarField.C:173), patch by patch. Empty buffers mean the scalars a wrapper is handed, one
// value for every wall. Built once at start-up by the driver (DeviceSimpleSolver), read per face by the kernels below
struct NutWallFaceCoeffs
{
    DeviceBuffer<scalar> Cmu25, kappa, E, yPlusLam, blendedN;
    bool filled(int n) const
    {
        return n > 0 && Cmu25.size() == static_cast<std::size_t>(n) && kappa.size() == static_cast<std::size_t>(n)
            && E.size() == static_cast<std::size_t>(n) && yPlusLam.size() == static_cast<std::size_t>(n);
    }
};

void deviceBoundaryNut(const DeviceBoundary& db, const DeviceBuffer<label>& isWall, const DeviceBuffer<scalar>& y,
                       const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& nut, scalar nu, DeviceBuffer<scalar>& nutBnd,
                       const KEpsilonCoeffs& co = {}, AtmNutkWall atm = {},   // atmNutkWallFunction on the walls, when on
                       const DeviceBuffer<scalar>* nuFace = nullptr,   // compressible: per-face nu = mu_b/rho_b
                       // kEpsilon: on a 'calculated' nut patch OF carries Cmu*k_b^2/eps_b, not the cell value.
                       const DeviceBuffer<label>*  calcMask = nullptr,
                       const DeviceBuffer<scalar>* kBnd = nullptr,
                       const DeviceBuffer<scalar>* epsBnd = nullptr,
                       // nutkWallFunction's blender on the walls (wallFunctionBlenders); kind -1 is its default, stepwise
                       WallBlender blend = {},
                       // each face's own coefficients (NutWallFaceCoeffs); null -> co's on every face
                       const NutWallFaceCoeffs* faceCo = nullptr);

// One transported scalar's stop rule, from that field's OWN fvSolution entry. OpenFOAM's lduMatrix::solver reads
// tolerance, relTol, maxIter and minIter from the dictionary of the field it solves (lduMatrixSolver.C:193-207;
// defaults 1e-6, 0, 1000 and 0), and kEpsilon.C:268/:288 and kOmegaSSTBase.C:593/:618 solve each equation of the
// pair on its own. brae solved k and epsilon/omega under ONE tolerance and relTol, the tighter of the two entries,
// and said nothing, and stopped every sweep in OpenFOAM's order at a literal 3000 whatever the entry's maxIter:
// staged at k 1e-13 beside omega 1e-15 (motorBike, 14.1 M cells), k ran to that cap at every solve.
struct ScalarStopRule
{
    scalar tol;
    scalar relTol;
    int maxIter;
    int minIter;
    // the entry's `norm none` (solver_norm.cuh): the solve's normFactor is 1
    bool noNorm = false;
};
// The cap every scalar transport solve took before each field's own maxIter was handed down, and minIter 0 beside
// it. Still taken by the solves whose maxIter and minIter no driver hands down yet -- the energy, Maxwell's sigma, a
// scalarTransport object, the V2 driver's pair -- each a known gap:
// OpenFOAM stops them at their own entry's maxIter, 1000 by default (lduMatrix.H:125).
constexpr int kUnreadEntryMaxIter = 3000;
// A scalar's solve as its own fvSolution entry gives it: the stop rule and, on the smoothSolver path, the smoother and
// its sweep count
struct ScalarSolveSettings
{
    ScalarStopRule stop;
    bool gs;
    bool gsSymmetric;
    int nSweeps;
};

// The cellLimited coefficients (0 = unlimited) of the gradients a two-equation closure takes of its own two scalars,
// each from its OWN fvSchemes entry. OpenFOAM looks up four: gradSchemes `grad(k)` and `grad(epsilon|omega)`, which
// kOmegaSST's CDkOmega (kOmegaSSTBase.C:557), the corrected laplacian (correctedSnGrad.C:52-55) and limitedLinear's
// limiter (LimitedScheme.C:56) take, and the gradient each div entry's linearUpwind NAMES (linearUpwind.C). One
// scalar used to carry all four, read as the linearUpwind one, so the other three ran unlimited whatever the case
// said. -1 is UNSET and the closures refuse it: a caller resolves the case's entries or does not call.
struct TurbScalarGradLimits
{
    scalar kField = -1.0;   // gradSchemes grad(k)
    scalar eField = -1.0;   // gradSchemes grad(epsilon) or grad(omega)
    scalar kLU    = -1.0;   // the gradient div(phi,k)'s linearUpwind names
    scalar eLU    = -1.0;   // the gradient div(phi,epsilon|omega)'s linearUpwind names
    // ...and the BASE scheme of each of the four, true where its entry resolves to leastSquares (leastSquaresGrad.C),
    // the coefficient above then limiting the least-squares gradient (cellLimitedGrad.C:86). uLeastSq is the closure's
    // own fvc::grad(U) (kEpsilon.C:237, kOmegaSSTBase.C:522), whose coefficient the closure takes separately. False is
    // Gauss linear, what every caller had before; no coupled interface is carried by the least-squares fit.
    bool kFieldLeastSq = false;
    bool eFieldLeastSq = false;
    bool kLULeastSq    = false;
    bool eLULeastSq    = false;
    bool uLeastSq      = false;
};

// BRAE_CONTROL_TURB_GRAD_UNLIMITED, a gate's CONTROL and deliberately wrong: the closures take grad(k) and
// grad(epsilon|omega) unlimited again, as before 2026-11-03. `cd` reverts CDkOmega alone, `eqn` the two
// equations' laplacian correction and limitedLinear limiter alone, any other value both. Announced once.
struct TurbGradControl
{
    bool cd  = false;
    bool eqn = false;
};
TurbGradControl turbGradControl();

// Refuses an unset TurbScalarGradLimits, naming the closure that was handed it.
void requireTurbGradLimits(const TurbScalarGradLimits& g, const char* closure);

// The full device kEpsilon::correct(): production -> wall functions/override -> eps eqn (with the wall
// setValues constraint) -> k eqn -> correctNut. Updates k/eps/nut in place. Mirrors the CPU correct().
// kStop and epsStop are k's and epsilon's own entries (ScalarStopRule).
// div(phi,k)/div(phi,epsilon) scheme: upwind by default; limitedLinear when limitedK/limitedEps set (twoByk* =
// 2/max(k_,SMALL) from the scheme coefficient). limitedLinear reduces to upwind at limiter=0 (bit-identical off).
void deviceKEpsilonCorrect(const DeviceMesh& dm, const DeviceWallData& wall, const DeviceBoundary& dbEps,
                           const DeviceBoundary& dbK, const DeviceVectorBoundary& dbU,
                           const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                           DeviceBuffer<scalar>& k, DeviceBuffer<scalar>& eps, DeviceBuffer<scalar>& nut,
                           const DeviceBuffer<scalar>& phiInt, const DeviceBuffer<scalar>& phiBnd,
                           scalar nu, scalar relaxEps, scalar relaxK, const ScalarStopRule& kStop,
                           const ScalarStopRule& epsStop, bool bounded = false,
                           bool boundedEps = false,   // div(phi,epsilon) `bounded` (bounded = div(phi,k)'s)
                           bool limitedK = false, bool limitedEps = false, scalar twoBykK = 2.0, scalar twoBykEps = 2.0,
                           const KEpsilonCoeffs& co = {}, int keCheckEvery = 1,
                           bool linearUpwindK = false, bool linearUpwindEps = false, bool nonOrth = false,
                           bool gsK = false, bool gsEps = false, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr,
                           int nutWall = 0,   // 0=nutk 1=nutUSpalding 2=nutUBlended: near-wall G0 uses the BC-chosen nutw
                           AtmNutkWall atm = {},   // atmNutkWallFunction (rough wall), when on
                           const ScalarDdt& kDdt = {}, const ScalarDdt& eDdt = {},
                            const DeviceBuffer<scalar>* rho = nullptr,          // compressible: alpha*rho weighting
                            const DeviceBuffer<scalar>* muLam = nullptr,        // compressible: laminar dynamic mu
                            const DeviceBuffer<scalar>* rhoBnd = nullptr,       // compressible: rho at boundary faces
                            const DeviceBuffer<scalar>* nuWallFace = nullptr,  // compressible: nu = mu_b/rho_b per wall face
                            const DeviceBuffer<scalar>* nutBnd = nullptr,      // nut at boundary faces -> patch diffusivity
                            const DeviceBuffer<scalar>* muBnd = nullptr,       // compressible: mu at boundary faces
                            // The case's grad(k)/grad(epsilon) and linearUpwind gradient limits, each its
                            // own entry; see TurbScalarGradLimits. Distinct from gradULimitK below.
                            const TurbScalarGradLimits& gradLim = TurbScalarGradLimits{},
                            // OF `grad(U)` cellLimited coefficient. kEpsilon::correct() builds its
                            // production from fvc::grad(U), which resolves that entry; leaving it
                            // unlimited makes the production term too large wherever the limiter bites.
                            scalar gradULimitK = 0.0,
                            // fvOptions scalarFixedValueConstraint on k / epsilon (OF eqn.setValues).
                            // Applied BEFORE the eps wall function, per kEpsilon.C:266-267.
                            const DeviceBuffer<label>*  fvoKMask = nullptr,
                            const DeviceBuffer<scalar>* fvoKVal  = nullptr,
                            const DeviceBuffer<label>*  fvoEMask = nullptr,
                            const DeviceBuffer<scalar>* fvoEVal  = nullptr,
                            // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1):
                            // smoothing sweeps between residual EVALUATIONS, so the stop test is
                            // consulted only on a multiple of it. Read from the TRANSPORTED field's own
                            // entry; meaningful only on the smoothSolver path. brae ran one sweep per
                            // evaluation whatever the case said -- validation/airFoil2D ships
                            // `nSweeps 2` on nuTilda and brae's counts were ODD where OpenFOAM's were
                            // even in all 50 of its solves.
                            int nSweeps = 1,
                            // WHICH GaussSeidel smoother the case named: true = symGaussSeidel
                            // (ascending then descending), false = GaussSeidel, whose sweep loop in
                            // GaussSeidelSmoother.C is the ascending walk ONLY. Different smoothers,
                            // so the same relTol stops in a different place.
                            bool gsSymmetric = true,
                            // laplacianSchemes `limited corrected <psi>` on k's and epsilon's non-orthogonal
                            // correction (deviceSolveScalarTransport's lapLimit); 1 is `corrected`.
                            scalar lapLimit = 1,
                            // k's and epsilon's patch values as their LAST EVALUATE left them, for the gradients
                            // the two equations take (limitedLinear's limiter, linearUpwind, the non-orthogonal
                            // correction): what fvc::grad reads in OpenFOAM, whose updateCoeffs moves refValue and
                            // valueFraction but not the stored value. Null keeps the closure's own: k's evaluated
                            // from its current coefficients, epsilon's at entry (ebvStored). A caller that updates
                            // the two boundaries before calling takes them first and passes them here.
                            const DeviceBuffer<scalar>* kBndStored = nullptr,
                            const DeviceBuffer<scalar>* epsBndStored = nullptr,
                            // OF's divU on a MOVING mesh, fvc::div(fvc::absolute(phi, U)) (kEpsilon.C, kOmegaSSTBase.C:517-519):
                            // the flux here is relative there, so the caller passes the absolute flux's divergence. Null
                            // on a static mesh: the convective flux's own, as before.
                            const DeviceBuffer<scalar>* divUAbsolute = nullptr);

// Closed device kOmegaSST::correct(): production (raw GbyNu0 + omega-wall G0 override) -> F1/F2/CDkOmega/S2 ->
// omega eqn (loose solve, omega-wall setValues) -> bound -> k eqn (loose solve) -> bound -> correctNut (Bradshaw
// limiter). y = precomputed cell wall distance (cellWallDist). All blocks reuse the C1-6 validated kernels +
// the shared deviceSolveScalarTransport scaffold. Updates k/omega/nut in place. Mirrors kOmegaSSTBase::correct().
// kStop and omegaStop are k's and omega's own entries (ScalarStopRule).
void deviceKOmegaSSTCorrect(const DeviceMesh& dm, const DeviceWallData& wall, const DeviceBoundary& dbOmega,
                            const DeviceBoundary& dbK, const DeviceVectorBoundary& dbU,
                            const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                            DeviceBuffer<scalar>& k, DeviceBuffer<scalar>& omega, DeviceBuffer<scalar>& nut,
                            const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& phiInt, const DeviceBuffer<scalar>& phiBnd,
                            scalar nu, scalar relaxOmega, scalar relaxK, const ScalarStopRule& kStop,
                            const ScalarStopRule& omegaStop, bool bounded = false,
                            bool boundedEps = false,   // div(phi,omega) `bounded` (bounded = div(phi,k)'s)
                            bool limitedK = false, bool limitedOmega = false, scalar twoBykK = 2.0, scalar twoBykOmega = 2.0,
                            const KOmegaSSTCoeffs& co = {}, int keCheckEvery = 1,
                            bool linearUpwindK = false, bool linearUpwindOmega = false, bool nonOrth = false, scalar gradULimitK = 0.0,
                            bool gsK = false, bool gsEps = false, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr,
                            const scalar* gammaIntEff = nullptr,   // kOmegaSSTLM transition: scales k Pk/epsilonByk
                            int nutWall = 0,   // 0=nutk 1=nutUSpalding 2=nutUBlended: near-wall G0 uses the BC-chosen nutw
                            AtmNutkWall atm = {},   // atmNutkWallFunction (rough wall), when on
                            const ScalarDdt& kDdt = {}, const ScalarDdt& sDdt = {},   // transient fvm::ddt(k)/ddt(omega)
                            bool des = false,   // kOmegaSSTDDES: DES limiter on the k destruction
                            bool iddes = false,   // kOmegaSSTIDDES: the improved (WMLES) length scale (needs hmax+hwn)
                            const DeviceBuffer<scalar>* hmax = nullptr,   // per-cell maxDeltaxyz (IDDES delta,
                                                                          // null -> DDES cubeRootVol
                            const DeviceBuffer<scalar>* hwn = nullptr,   // per-cell wall-normal spacing (IDDES delta 3rd term)
                            const DeviceBuffer<scalar>* rho = nullptr,   // compressible: rho-weight reactions + diffusivity
                            const DeviceBuffer<scalar>* muLam = nullptr,   // compressible: laminar DYNAMIC viscosity mu [Pa s]
                            const DeviceBuffer<scalar>* nuWallFace = nullptr,   // compressible: nu = mu_b/rho_b per WALL face
                            const DeviceBuffer<scalar>* rhoBnd = nullptr,   // compressible: rho at boundary faces (volumetric flux for divU)
                            const DeviceBuffer<scalar>* nutBnd = nullptr,   // nut at boundary faces -> patch diffusivity
                            const DeviceBuffer<scalar>* muBnd = nullptr,   // compressible: mu at boundary faces
                            // The case's grad(k)/grad(omega) and linearUpwind gradient limits, each its own
                            // entry; see TurbScalarGradLimits. Distinct from gradULimitK above, which limits
                            // grad(U) for the production term.
                            const TurbScalarGradLimits& gradLim = TurbScalarGradLimits{},
                            // fvOptions scalarFixedValueConstraint on k / epsilon (OF eqn.setValues).
                            // Applied BEFORE the eps wall function, per kEpsilon.C:266-267.
                            const DeviceBuffer<label>*  fvoKMask = nullptr,
                            const DeviceBuffer<scalar>* fvoKVal  = nullptr,
                            const DeviceBuffer<label>*  fvoEMask = nullptr,
                            const DeviceBuffer<scalar>* fvoEVal  = nullptr,
                            // The case's LES filter width (`delta maxDeltaxyz`); null keeps OF's
                            // cubeRootVol. Must match what the convection scheme uses.
                            const DeviceBuffer<scalar>* lesDelta = nullptr,
                            // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1):
                            // smoothing sweeps between residual EVALUATIONS, so the stop test is
                            // consulted only on a multiple of it. Read from the TRANSPORTED field's own
                            // entry; meaningful only on the smoothSolver path.
                            int nSweeps = 1,
                            // WHICH GaussSeidel smoother the case named: true = symGaussSeidel
                            // (ascending then descending), false = GaussSeidel, whose sweep loop in
                            // GaussSeidelSmoother.C is the ascending walk ONLY. Different smoothers,
                            // so the same relTol stops in a different place.
                            bool gsSymmetric = true,
                            // laplacianSchemes `limited corrected <psi>` on k's and omega's non-orthogonal
                            // correction (deviceSolveScalarTransport's lapLimit); 1 is `corrected`.
                            scalar lapLimit = 1,
                            // k's and omega's patch values as their LAST EVALUATE left them (kStored/epsStored of
                            // correctTurbulence), for what reads them in OpenFOAM after updateCoeffs has moved the
                            // coefficients and not the values: CDkOmega's two gradients, F1's patch half, and the
                            // two equations' limiters and non-orthogonal corrections. omegaWallFunction faces still
                            // take the wall cell's new value. Null keeps the closure's own: both evaluated from the
                            // coefficients as they stand at entry.
                            const DeviceBuffer<scalar>* kBndStored = nullptr,
                            const DeviceBuffer<scalar>* omegaBndStored = nullptr,
                            // Run where kEqn is constructed, after omega is solved: k's updateCoeffs, which OpenFOAM's
                            // fvMatrix constructor runs there (kOmegaSSTBase.C:600), so F1's patch half (:560) reads k's
                            // boundary as the last updateCoeffs left it. Null: the caller has updated k already.
                            const std::function<void()>* kUpdateAtKEqn = nullptr,
                            // OF's divU on a MOVING mesh, fvc::div(fvc::absolute(phi, U)) (kEpsilon.C, kOmegaSSTBase.C:517-519):
                            // the flux here is relative there, so the caller passes the absolute flux's divergence. Null
                            // on a static mesh: the convective flux's own, as before.
                            const DeviceBuffer<scalar>* divUAbsolute = nullptr,
                            // the cells of omega's fixedInternalValue patches, held in the omega equation at their values
                            // (kOmegaSSTBase.C:592 boundaryManipulate; fixedInternalValueCells). Null: none.
                            const DeviceBuffer<label>* omegaManipMask = nullptr);

// nuWall[i] = nuBnd[wfBndIdx[i]] -- OF nu(patchi) re-indexed from boundary-face into wall-face ordering.
// The wall functions' wall velocity re-gathered from U's boundary values at the current U, where the struct asks for it
// (DeviceWallData::refreshUw), before omegaWallFunction / epsilonWallFunction read their G0. OpenFOAM's reads
// mag(Uw.snGrad()) (omegaWallFunctionFvPatchScalarField.C:329, epsilonWallFunctionFvPatchScalarField.C:331), and a
// transform patch's snGrad is formed from the patch internal field at the call (partialSlipFvPatchField.C:143-157,
// fixedNormalSlipFvPatchField.C:136-145): the snapshot taken at the build put k on a partialSlip wall 3.7e-03 and on a
// fixedNormalSlip wall 2.5e-02 off OpenFOAM after 20 SIMPLE iterations (bc_rows simpleFoam, Arrhenius 6715562), and with
// the refresh every field 8.1e-12 and 9.6e-13 (6715930). CONTROL BRAE_CONTROL_WALL_U_SNAPSHOT=1: the snapshot, as
// before (the same k figures again, 6715934).
void deviceRefreshWallVelocity(
    const DeviceWallData& w,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz);

// CONTROL BRAE_CONTROL_WALL_U_UNREFRESHED=1: the build's wall velocity in the wall functions on a wall whose U is not a fixed
// value, and on every wall under rhoCentralFoam and simpleFoamV2
inline bool wallUUnrefreshedControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_WALL_U_UNREFRESHED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_WALL_U_UNREFRESHED INJECTED: the wall functions keep the build's wall velocity where "
                    "U is not a fixed value; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// Whether a `wall` patch's U is a transform of its cells (isSymmetry: slip, partialSlip, fixedNormalSlip), or a
// fixedShearStress whose value updateCoeffs re-forms from the cells and nuEff (fixedShearStressFvPatchVectorField.C:99-126):
// the walls whose velocity the snapshot does not hold. MEASURED with the snapshot on a fixedShearStress wall: U on the
// wall 2.9 (simpleFoam), 3.2 (pimpleFoam), 3.1 (rhoSimpleFoam) relative from OpenFOAM at step 20, the wall functions'
// G0 formed from the build's wall velocity (bc rows, Arrhenius 6794041)
inline bool wallVelocityMovesWithCells(
    const GeometricField<vector>& U,
    const std::vector<FvPatch>& fvp)
{
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        if (fvp[pi].type != "wall")
        {
            continue;
        }
        if (U.boundary[pi]->isSymmetry())
        {
            return true;
        }
        if (dynamic_cast<const FixedShearStressPatchField*>(U.boundary[pi].get()))
        {
            return true;
        }
        // a wall U that is not a fixed value (zeroGradient, fixedGradient, the mixed family) is evaluated from its cells, so
        // G0's snGrad moves with them: zeroGradient's is 0 (zeroGradientFvPatchField.H:136-139), not |U_c - U_0|
        const fvPatchField<vector>* pf = U.boundary[pi].get();
        if (!dynamic_cast<const NoSlipPatchField<vector>*>(pf) && !dynamic_cast<const FixedValuePatchField<vector>*>(pf)
            && !wallUUnrefreshedControl())
        {
            return true;
        }
    }
    return false;
}

void deviceGatherWallNu(const DeviceBuffer<label>& wfBndIdx, const DeviceBuffer<scalar>& nuBnd,
                        DeviceBuffer<scalar>& nuWall);

// The wall nut omegaWallFunction's and epsilonWallFunction's G0 read: the nut patch values the last correctNut (or validate)
// STORED (omegaWallFunctionFvPatchScalarField.C:199-200, `const scalarField& nutw = turbModel.nut(patchi)`), gathered from the
// driver's boundary nut into `out` in wall-face order; null where the wall set has no face. The legacy closures made it again
// from the current U and k instead (a Spalding Newton from zero at tolerance 0.01 whatever the patch said): on the official
// DrivAer's boundary conditions that put k 7.1e-02 from OpenFOAM after 3 iterations, 1.1e-03 with the stored value (brief #18,
// JUPITER 2836461). A closure handed no boundary nut, or one of another size, is refused rather than falling back to that.
// TEST CONTROL BRAE_CONTROL_G0_NUT_RECOMPUTED=1: the recomputed nut, as before
const DeviceBuffer<scalar>* deviceStoredWallNut(const DeviceWallData& wall, const DeviceBuffer<scalar>* nutBnd,
                                                DeviceBuffer<scalar>& out, const char* closure);

// kOmegaSSTLM (Langtry-Menter gamma-ReThetat transition) extra step: after the SST k/omega solve, transport ReThetat
// and gammaInt and update gammaIntEff (fed back into the SST k equation next iteration). See PORTING_KOMEGASSTLM.md.
void deviceKOmegaSSTLMCorrect(const DeviceMesh& dm, const DeviceVectorBoundary& dbU, const DeviceBoundary& dbReThetat,
                              const DeviceBoundary& dbGammaInt, const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                              const DeviceBuffer<scalar>& Uz, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega,
                              const DeviceBuffer<scalar>& nut, const DeviceBuffer<scalar>& y,
                              DeviceBuffer<scalar>& ReThetat, DeviceBuffer<scalar>& gammaInt, DeviceBuffer<scalar>& gammaIntEff,
                              const DeviceBuffer<scalar>& phiInt, const DeviceBuffer<scalar>& phiBnd, scalar nu,
                              const KOmegaSSTLMCoeffs& lm,   // the case's kOmegaSSTLMCoeffs
                              scalar relaxReThetat, scalar relaxGammaInt, scalar tol, scalar relTolKE, int keCheckEvery,
                              bool bounded, bool nonOrth,
                              bool gsEps = false, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr,
                              const ScalarDdt& reDdt = {}, const ScalarDdt& giDdt = {},   // transient fvm::ddt(ReThetat)/ddt(gammaInt)
                              // div(phi,ReThetat) / div(phi,gammaInt) scheme, from the case's fvSchemes.
                              bool limitedLinear = false, bool linearUpwind = false,
                              // WHICH GaussSeidel smoother the case named on the transported pair; see
                              // deviceKOmegaSSTCorrect. The two transition scalars ride the same entry.
                              bool gsSymmetric = true,
                              // laplacianSchemes `limited corrected <psi>` on ReThetat's and gammaInt's
                              // non-orthogonal correction (deviceSolveScalarTransport's lapLimit).
                              scalar lapLimit = 1,
                              // the case's `grad(U)` resolves to leastSquares: the model's fvc::grad(U)
                              // (kOmegaSSTLM.C:517) is then the least-squares tensor (deviceGradU). False is Gauss.
                              bool gradULeastSq = false,
                              // nut's patch values as correctNut left them, for DReThetatEff's and DgammaIntEff's
                              // patch values (kOmegaSSTLM.H:266-289); null takes the adjacent cells'
                              const DeviceBuffer<scalar>* nutBnd = nullptr,
                              // ReThetat's and gammaInt's own entries; null solves both on tol, relTolKE, gsEps and
                              // gsSymmetric above, one sweep at a time, capped at kUnreadEntryMaxIter
                              const ScalarSolveSettings* reThetatSolve = nullptr,
                              const ScalarSolveSettings* gammaIntSolve = nullptr,
                              // grad(U)'s cellLimited coefficient, which limits the model's fvc::grad(U); 0 is unlimited
                              scalar gradULimitK = 0.0,
                              // grad(ReThetat)'s and grad(gammaInt)'s, for limitedLinear's limiter and the corrected
                              // laplacian, then those of the gradients their linearUpwind names; 0 is unlimited
                              scalar reThetatGradLimitK = 0.0, scalar gammaIntGradLimitK = 0.0,
                              scalar reThetatLULimitK = 0.0, scalar gammaIntLULimitK = 0.0);

// Spalart-Allmaras (one-equation): solve the nuTilda transport (div - laplacian(DnuTildaEff) + Sp(destruction) ==
// production + Cb2 grad^2) via the shared scaffold, then nut = nuTilda*fv1. Mirrors SpalartAllmarasBase::correct()
// (incompressible, steady, ft2 off). dbNuTilda = the nuTilda boundary (freestream + fixedValue-0 wall). y = cell
// wall distance. nuTilda/nut updated in place. stop is nuTilda's own entry (ScalarStopRule).
void deviceSpalartAllmarasCorrect(const DeviceMesh& dm, const DeviceVectorBoundary& dbU, const DeviceBoundary& dbNuTilda,
                                  const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                                  DeviceBuffer<scalar>& nuTilda, DeviceBuffer<scalar>& nut, const DeviceBuffer<scalar>& y,
                                  const DeviceBuffer<scalar>& phiInt, const DeviceBuffer<scalar>& phiBnd,
                                  scalar nu, scalar relax, const ScalarStopRule& stop, bool bounded = false, bool limited = false,
                                  scalar twoByk = 2.0, const SpalartAllmarasCoeffs& co = {}, int checkEvery = 1,
                                  bool linearUpwind = false, bool nonOrth = false,
                                  bool gsK = false, DeviceAMI* ami = nullptr, DeviceCyclic* cyc = nullptr,
                                  const ScalarDdt& ntDdt = {},   // transient fvm::ddt(nuTilda)
                                  bool des = false,   // SpalartAllmarasDDES: DES length-scale limiter on the SA destruction
                                  bool iddes = false,   // SpalartAllmarasIDDES: use the improved (WMLES) length scale (needs hmax+hwn)
                                  const DeviceBuffer<scalar>* hmax = nullptr,   // per-cell maxDeltaxyz (IDDES delta); null -> DDES cubeRootVol
                                  const DeviceBuffer<scalar>* hwn = nullptr,   // per-cell wall-normal spacing (IDDES delta 3rd term)
                                  // The LES filter width the case selected (`delta maxDeltaxyz`); nullptr
                                  // keeps OF's default cubeRootVol. Must match what the momentum scheme uses.
                                  const DeviceBuffer<scalar>* lesDelta = nullptr,
                                  // The OUTWARD unit normal of the nearest wall face, packed 3 x nC (OF
                                  // wallDist::n()). Only ZDES2020 shielding reads it; nullptr (or the
                                  // wrong size) leaves the standard DDES fd in place.
                                  const DeviceBuffer<scalar>* wallN = nullptr,
                                  // OF `grad(U)` cellLimited coefficient. SpalartAllmarasBase::correct
                                  // builds Omega and Stilda from fvc::grad(U) (SpalartAllmarasBase.C:461,
                                  // Omega = sqrt(2)*mag(skew(gradU)) at :103), which resolves the case's
                                  // gradSchemes entry. There was no such parameter, so SA's Omega ran
                                  // unlimited on every driver: measured on windAroundBuildingsBox at
                                  // t=400, Omega peaks at 7.14e-01 unlimited against 3.24e-02 limited.
                                  scalar gradULimitK = 0.0,
                                  int nSweeps = 1,   // solvers/nuTilda/nSweeps; see deviceKEpsilonCorrect
                                  // WHICH GaussSeidel smoother the case named: true = symGaussSeidel
                                  // (ascending then descending), false = GaussSeidel, whose sweep loop in
                                  // GaussSeidelSmoother.C is the ascending walk ONLY. Different smoothers,
                                  // so the same relTol stops in a different place.
                                  bool gsSymmetric = true,
                                  // The case's grad(nuTilda) limiters (cellLimited coefficients, 0 = unlimited):
                                  // the one linearUpwind's div entry names, and gradSchemes `grad(nuTilda)` for
                                  // the non-orthogonal laplacian correction and limitedLinear's limiter
                                  // (deviceSolveScalarTransport's gradLimitK and fieldGradLimitK). Every caller
                                  // ran both unlimited before.
                                  scalar gradNuTildaLULimitK = 0.0,
                                  scalar gradNuTildaLapLimitK = 0.0,
                                  // true hands the shared grad(U) memo (deviceGradUShared) back to the pool as soon
                                  // as the model has its tensor. Only for a driver whose next reader of the memo is
                                  // a new U anyway: legacy simpleFoam's step(), which drops it after turbulence.
                                  // pimpleFoam's step and V2 keep it, and with it their next sites' hits.
                                  bool releaseGradUMemo = false,
                                  // laplacianSchemes `limited corrected <psi>` on nuTilda's non-orthogonal
                                  // correction (deviceSolveScalarTransport's lapLimit); 1 is `corrected`.
                                  scalar lapLimit = 1,
                                  // nuTilda's STORED patch values (what the last evaluate left), for a driver that
                                  // switches the inletOutlet coefficients before the call: the gradients, DnuTildaEff's
                                  // patch half and the transport's limiter read them (SpalartAllmarasBase.C:470-471).
                                  // null: evaluated from the coefficients, as before.
                                  const DeviceBuffer<scalar>* nuTildaBndStored = nullptr,
                                  // The BASE scheme of three of the gradients above, true where the case's entry
                                  // resolves to leastSquares (leastSquaresGrad.C), each limited after it as before:
                                  // grad(U) (SpalartAllmarasBase.C:461), the gradient div(phi,nuTilda)'s linearUpwind
                                  // names, and grad(nuTilda) -- the Cb2 term's (SpalartAllmarasBase.C:471), ZDES2020's
                                  // (SpalartAllmarasDDES.C:82), the non-orthogonal correction's and limitedLinear's
                                  // limiter's. False is Gauss linear, as before. No coupled interface is carried.
                                  bool gradULeastSq = false,
                                  bool gradNuTildaLULeastSq = false,
                                  bool gradNuTildaLeastSq = false);

// Standalone SA correctNut (nut = nuTilda*fv1(nuTilda)) for the solver startup validate().
void deviceNutSA(const DeviceBuffer<scalar>& nuTilda, scalar nu, scalar Cv1, DeviceBuffer<scalar>& nut);
// The same relation on BOUNDARY faces, which is what a `calculated` nut patch carries: OF's
// SpalartAllmaras::correctNut does `nut_ = nuTilda_*fv1`, a GeometricField assignment, so the patch value
// comes from nuTilda's patch value -- not from the file and not from the adjacent cell. nuFace supplies a
// per-face nu (mu/rho) on a compressible mesh; nullptr uses the uniform nu.
void deviceNutSABoundary(const DeviceBuffer<scalar>& nuTildaB, const DeviceBuffer<scalar>* nuFace,
                         scalar nu, scalar Cv1, DeviceBuffer<scalar>& nutB);
// ZDES2020 shielding fd from its eight input fields (unit-test/DES hook; the solver path builds the two
// gradients itself inside deviceSpalartAllmarasCorrect).
void deviceSAZdesFd(int nC, const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& gradU,
                    const DeviceBuffer<scalar>& nuTilda, scalar nu,
                    const DeviceBuffer<scalar>& wnx, const DeviceBuffer<scalar>& wny, const DeviceBuffer<scalar>& wnz,
                    const DeviceBuffer<scalar>& gnx, const DeviceBuffer<scalar>& gny, const DeviceBuffer<scalar>& gnz,
                    const DeviceBuffer<scalar>& gox, const DeviceBuffer<scalar>& goy, const DeviceBuffer<scalar>& goz,
                    const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& fd);
// SA-DDES length scale dTilda = y - fd*max(0, y - CDES*cubeRootVol(V)); fd = 1 - tanh((8 rd)^3). (Unit-test/DES hook.)
void deviceSADDESdTilda(int nC, const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& V,
    const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nuTilda, scalar nu,
    const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& dTilda);
// SA-IDDES length scale (Shur et al. 2008): dTilda = fdTilde*(1+fe)*y + (1-fdTilde)*CDES*Delta, Delta from hmax+hwn. (Unit-test/DES hook.)
void deviceSAIDDESdTilda(int nC, const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& hmax,
    const DeviceBuffer<scalar>& hwn, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nuTilda, scalar nu,
    const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& dTilda);
// Spalart-Allmaras source-prep, exported for the distributed SA correct. Cell-local (gradU + grad(nuTilda) supplied
// by the caller). Stilda/Fw/DEff/Reaction reuse the anon kernels; deviceSAReaction ACCUMULATES (+=) -> zero first.
void deviceSAStilda(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nuTilda,
    const DeviceBuffer<scalar>& y, scalar nu, const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& Stilda);
void deviceSAFw(const DeviceMesh& dm, const DeviceBuffer<scalar>& nuTilda, const DeviceBuffer<scalar>& Stilda,
    const DeviceBuffer<scalar>& y, const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& fw);
void deviceSAMagSqr(const DeviceMesh& dm, const DeviceBuffer<scalar>& gx, const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz, DeviceBuffer<scalar>& out);
void deviceSADEff(const DeviceMesh& dm, const DeviceBuffer<scalar>& nuTilda, scalar nu, scalar sigmaNut, DeviceBuffer<scalar>& D);
void deviceSAReaction(const DeviceMesh& dm, const DeviceBuffer<scalar>& nuTilda, const DeviceBuffer<scalar>& Stilda,
    const DeviceBuffer<scalar>& fw, const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& gradNt2,
    const SpalartAllmarasCoeffs& co, DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src);

// nutUSpaldingWallFunction boundary nut: wall faces -> Newton uTau from Spalding; other faces -> adjacent cell nut.
// y / isWall are per boundary face (nearWallDist y, wall mask); nutBnd is in/out (warm-started seed). nu+nutBnd at
// walls gives the SA wall shear (deep wall-function meshes, y+ >> 1).
// nutUWallFunction (STEPWISE blender, OF's default): nut from the log-law yPlus fixed-point iteration.
void deviceBoundaryNutU(const DeviceVectorBoundary& dbU, const DeviceBuffer<label>& isWall,
                        const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& Ux,
                        const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                        const DeviceBuffer<scalar>& nutCell, scalar nu, scalar kappa, scalar E,
                        DeviceBuffer<scalar>& nutBnd,
                        const DeviceBuffer<scalar>* nuFace = nullptr,
    const DeviceBuffer<scalar>* nutFile = nullptr,
    // nutUWallFunction's blender on the walls (wallFunctionBlenders); kind -1 is its default, stepwise
    WallBlender blend = {},
    // each face's own coefficients (NutWallFaceCoeffs); null -> kappa and E on every face
    const NutWallFaceCoeffs* faceCo = nullptr);

// nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction (law.kind): the wall faces' nut from nutWallLawValue, from
// |U_cell - U_wall| (atmNutU: its tangential part, on U's face normals), k in the wall cell (atmNut) and the face's y and nu;
// every other face as deviceBoundaryNutU leaves it (the patch's own nut, else the cell's) for nonWallNutPatches to finish
void deviceBoundaryNutLaw(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>&  isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& kCell,
    const DeviceBuffer<scalar>& nutCell,
    scalar                      nu,
    const NutWallLawCase&       law,
    DeviceBuffer<scalar>&       nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile,
    // each boundary face's own law (nutWallLawCaseOf: its patch's entries and coefficients); null -> `law` on every wall
    const DeviceBuffer<NutWallLawCase>* lawFace = nullptr);

// nutTabulatedWallFunction: the wall faces' nut from nutTabulatedValue, u+ read from the table (data, `table` its shape) at
// Re = |U_cell - U_wall| y/nu_w, |snGrad U| = |U_cell - U_wall| deltaCoeffs; every other face as deviceBoundaryNutLaw
// leaves it. A Re the table refuses stops the run as OpenFOAM's interpolateLog10 does (tableName names it).
void deviceBoundaryNutTabulated(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>&  isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nutCell,
    scalar                      nu,
    const UPlusTableCase&       table,
    const DeviceBuffer<scalar>& data,
    const std::string&          tableName,
    DeviceBuffer<scalar>&       nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile);

// nutUSpaldingWallFunction's Newton controls per boundary face, in DeviceBoundary order (every patch that is not a coupled
// interface): each Spalding patch's own `tolerance` and `maxIter` (NutUSpaldingPatchField, read from the case with OpenFOAM's
// defaults), OpenFOAM's defaults on every other face, which no Spalding evaluation reads. One builder for every driver
// correctNut's nut_.correctBoundaryConditions() on the boundary faces whose nut condition is not a wall function. Every model
// ends correctNut with `nut_ = <expression>; nut_.correctBoundaryConditions();` (kEpsilon.C:45-46, RNGkEpsilon.C:45-46,
// kOmegaSSTBase.C:123-124, SpalartAllmarasBase.C:166-167): the assignment hands each patch the expression's patch value, then
// each patch evaluates by its own type. Per boundary face, in DeviceBoundary order:
//   NutPatchUntouched    a wall function's face, left as the caller made it
//   NutPatchFixed        fixedValue: the patch's own value, ref
//   NutPatchCalculated   calculated: the expression's patch value, calc (left as it is when calc is null)
//   NutPatchCell         zeroGradient, slip, symmetry, symmetryPlane, wedge, empty: the face's cell
//   NutPatchInletOutlet  inletOutlet, freestream: valueFraction = neg(phi) (inletOutletFvPatchField.C:123,
//                        freestreamFvPatchField.C:182): ref (inletValue, freestreamValue) on an inflow face, the cell on an
//                        outflow one
//   NutPatchOutletInlet  outletInlet: valueFraction = pos0(phi) (outletInletFvPatchField.C:124): ref on an outflow face, the
//                        cell on an inflow one
enum NutPatchKind : label
{
    NutPatchUntouched = 0,
    NutPatchFixed = 1,
    NutPatchCalculated = 2,
    NutPatchCell = 3,
    NutPatchInletOutlet = 4,
    NutPatchOutletInlet = 5
};
void deviceNutPatchEvaluate(const DeviceBuffer<label>& kind,
                            const DeviceBuffer<scalar>& ref,
                            const DeviceBuffer<label>& faceCell,
                            const DeviceBuffer<scalar>& phiB,
                            const DeviceBuffer<scalar>& nutCell,
                            const DeviceBuffer<scalar>* calc,
                            DeviceBuffer<scalar>& nutBnd);
// kEpsilon's and RNGkEpsilon's expression on the boundary faces, Cmu k_b^2/epsilon_b (kEpsilon.C:45, RNGkEpsilon.C:45): the
// arithmetic of deviceBoundaryNut's calculated branch, the face's cell nut where epsilon_b is not positive
void deviceNutKEpsilonBoundary(const DeviceBuffer<scalar>& kB,
                               const DeviceBuffer<scalar>& epsB,
                               scalar Cmu,
                               const DeviceBuffer<label>& faceCell,
                               const DeviceBuffer<scalar>& nutCell,
                               DeviceBuffer<scalar>& nutB);

struct SpaldingFaceControls
{
    DeviceBuffer<scalar> tolerance;
    DeviceBuffer<label>  maxIter;
};
SpaldingFaceControls spaldingFaceControls(const GeometricField<scalar>& nut, const std::vector<FvPatch>& fvp);

void deviceBoundaryNutSpalding(const DeviceVectorBoundary& dbU, const DeviceBuffer<label>& isWall,
                               const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& Ux,
                               const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                               const DeviceBuffer<scalar>& nutCell, scalar nu, const SpalartAllmarasCoeffs& co,
                               DeviceBuffer<scalar>& nutBnd,
                               const SpaldingFaceControls& controls,   // the patches' own tolerance and maxIter
                               const DeviceBuffer<scalar>* nuFace = nullptr,
    const DeviceBuffer<scalar>* nutFile = nullptr,   // compressible: per-face nu = mu_b/rho_b
    // each face's own kappa and E (NutWallFaceCoeffs); null -> co's on every face
    const NutWallFaceCoeffs* faceCo = nullptr);

// nutUBlendedWallFunction wall nut (velocity-based binomial blend, n 4 by default); kappa/E explicit (any RAS model).
void deviceBoundaryNutBlended(const DeviceVectorBoundary& dbU, const DeviceBuffer<label>& isWall,
                              const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& Ux,
                              const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                              const DeviceBuffer<scalar>& nutCell, scalar nu, scalar kappa, scalar E,
                              DeviceBuffer<scalar>& nutBnd,
                              const DeviceBuffer<scalar>* nuFace = nullptr,
    const DeviceBuffer<scalar>* nutFile = nullptr,   // compressible: per-face nu = mu_b/rho_b
    // each face's own kappa, E and n (NutWallFaceCoeffs); null -> kappa, E and n 4 on every face
    const NutWallFaceCoeffs* faceCo = nullptr);

} // namespace brae
