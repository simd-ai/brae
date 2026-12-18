#pragma once
// The convection + diffusion half of ONE transported turbulence scalar, on the device.
//
// provenance:
//   openfoam: fvm::div(phi, vf) - fvm::laplacian(DEff, vf), as every RAS model's correct() writes it
//   brae:     src/TurbulenceModels/turbulenceModels/turbulenceModel/turbulence_transport.cu
//   tests:    tests/interfoam_sst_assembly_vs_openfoam.sh, tests/interfoam_kepsilon_assembly_vs_openfoam.sh
//             -- both hold the system THIS assembles against OpenFOAM's own at the first closure
//             call, with a `Gauss upwind` oracle as the control; and every other gate covering the
//             mirror device closures runs the same code
//
// This lived inside the kEpsilon device closure, in an anonymous namespace, taking a KEpsilonInput. It
// is not kEpsilon-specific: k, epsilon, omega, nuTilda and the Langtry-Menter pair all transport the
// same way and differ only in their DIFFUSIVITY and their SOURCE. Keeping one copy is what stops the
// closures drifting on the things that have bitten here before -- the `corrected` laplacian's explicit
// half, limitedLinear's weights, and the limiter's own gradient.
//
// What is NOT here is the diffusivity itself. kEpsilon's is nut/sigma + nu with a constant sigma; the
// SST's is a blended alpha(F1)*nut + nu. Each closure builds gammaFace/gammaBnd its own way and hands
// them in, so this function has no opinion about the model.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_cyclic.cuh"
#include <string>
#include <vector>   // TransportDump's sink takes a host column
#include "device_dilu.cuh"    // DeviceDilu -- the case's preconditioner for these solves
#include "device_colour_gauss_seidel.cuh"   // DeviceCellColouring -- the colour-order smoothSolver (FP-1)
#include "pEqn.cuh"               // PressureMatrix -- the assembled scalar object, shared not redefined

namespace brae {
namespace gpu {
namespace turbulence {

// An INSTRUMENT sink: when set, the assembly writes the objects it actually assembled with -- the
// limiter's weights, the gradient that built them, and the patch values that gradient read -- through
// the caller's own dump.
//
// WHY THE ASSEMBLY AND NOT BESIDE IT. The device closure dumped the weights by RECOMPUTING them next to
// this call, from CDkOmega's gradient. That dump cannot witness a disagreement between the gradient the
// limiter uses and the one the dump recomputes with, which is exactly the class of gap being chased
// (omega's weights differ from the host's on 357 of 79,800 faces while every input compared identical).
// A number read from the assembly's own buffers can.
//
// A function pointer and a void* rather than std::function: this header is included by every device
// closure, and the sink is the caller's stage dump, which knows its own file layout.
struct TransportDump
{
    void* ctx = nullptr;
    void (*scalars)(void* ctx, const char* name, const std::vector<scalar>& v) = nullptr;
};

// The case's schemes for this one field. Every member is read from the case, never defaulted into a
// substitution: a closure that leaves `limitedLinear` false when the case named it runs upwind under
// the case's own name, which is the defect this project keeps finding.
struct TransportScheme
{
    const DeviceBuffer<scalar>* phiInt = nullptr;   // the equation's own flux (compressibly, the MASS flux)
    const DeviceBuffer<scalar>* phiBnd = nullptr;

    // `Gauss limitedLinear <k>`: a WEIGHT change, so it replaces the upwind coefficients rather than
    // adding to the source. `limiterCoeff` is the RAW k the case wrote -- the conversion to
    // 2/max(k,SMALL) happens here, once, so no caller can hand the wrong currency.
    bool   limitedLinear   = false;
    scalar limiterCoeff    = 1.0;
    // cellLimited k of the case's grad(<field>), which limits the LIMITER's gradient
    // (LimitedScheme.C:56-59). Zero means unlimited.
    scalar limGradK        = 0.0;
    // The limiter gradient's SCHEME: leastSquares rather than Gauss linear (gradSchemes grad(<field>)).
    bool   limGradLeastSq  = false;

    // `Gauss linearUpwind <name>`: upwind's weights plus the explicit correction
    // fvc::surfaceIntegrate(faceFlux*correction) (gaussConvectionScheme.C:112-115), built over the
    // gradient the entry NAMES -- mesh.gradScheme(<name>), linearUpwind.C:61-68 -- which is Gauss linear
    // with `luGradK` its cellLimited coefficient (0 = unlimited); the driver refuses any other. The host
    // closures' divWithScheme is the oracle (stage H3.5); this is its device twin (H3.6).
    bool   linearUpwind    = false;
    scalar luGradK         = 0.0;

    // `corrected` is TWO changes and this makes both: the implicit coefficient takes
    // nonOrthDeltaCoeffs, and the non-orthogonal part enters as an explicit source. Implementing only
    // the implicit half moves the SOURCE while leaving the DIAGONAL exact, which no gate comparing D()
    // can see.
    bool   correctedLaplacian = false;
    bool   nonOrthCoeffs = false;   // nonOrthDeltaCoeffs without the correction -- inter_ueqn_cpp.cuh:181
    // The field's OWN grad scheme, which correctedSnGrad's correction takes (correctedSnGrad.C:52-55).
    // A DIFFERENT lookup from limGradK above, even though both come from gradSchemes.
    scalar gradFieldLimitK    = 0.0;
    // ...and that scheme's BASE: leastSquares rather than Gauss linear (gradSchemes grad(<field>), as
    // fvcGrad.C:149 resolves it and correctedSnGrad.C:52-55 takes it). The host closures' gradKLeastSq.
    bool   gradFieldLeastSq   = false;
    // `limited <psi> corrected`: caps the non-orthogonal correction per face. Zero => uncapped.
    scalar snGradLimitCoeff   = 0.0;
    // Stage-dump tag, e.g. "eps" or "k". When set AND BRAE_DUMP_STAGE is on, the laplacian's OWN system
    // is written as stage_<tag>LapD / <tag>LapSrc / <tag>LapDUpper / <tag>LapDLower -- the same four
    // observables tools/dumpKEpsilon writes from OpenFOAM's own fvm::laplacian, in the same convention
    // kEpsilon_cpp.cu::captureSystem uses (D += internalCoeffs, source += boundaryCoeffs, per boundary
    // face). It exists because the DEVICE arm had no way to show its assembled turbulence system at all:
    // every device-vs-host harness builds KEpsilonInput itself, so a defect in the WIRING between the
    // driver and the closure -- which is what the dropped snGradLimitCoeff was -- reached no gate.
    // Null by default and free when null.
    const char* stageTag      = nullptr;

    // A PERIODIC PAIR. k's and epsilon's equations are fvm::div - fvm::laplacian like the momentum's,
    // so across a pair they carry the SAME interface coefficient: -gamma_f*dc*magSf + phi*(1 - w),
    // which is what deviceCyclicAssembleMomentum builds (device_cyclic.cu's momKernel). `gammaCell`
    // is the diffusivity as a CELL field, because a coupled face takes fvc::interpolate's value --
    // the two CELLS interpolated -- and not a patch value (kEpsilon_cpp.cu:152-158). Null = a mesh
    // with no pair, which is every case this assembler ran on before.
    DeviceCyclic*               cyc        = nullptr;
    const DeviceBuffer<scalar>* gammaCell  = nullptr;
    // ...and the flux the equation CONVECTS with on the pair's own faces. It is not phiInt, which is
    // the internal-face array, and it is not always cyc->phi either: a compressible closure convects
    // with the mass flux. Required when `cyc` is set.
    const DeviceBuffer<scalar>* cycPhi     = nullptr;
    // The field's PATCH VALUES as the gradients below must read them, when they are not what a live
    // evaluate of `db` gives. OpenFOAM's gradients read the patch field's STORED values -- those of its
    // last evaluate, plus whatever updateCoeffs assigned since (epsilonWallFunction's
    // `epf == epsilon0`) -- while `db` carries the coefficients updateCoeffs has JUST refreshed for this
    // assembly. Null = evaluate `db` live, which is what every caller did before stage H3.5.
    const DeviceBuffer<scalar>* bndValues = nullptr;

    // Null by default and free when null (see TransportDump above).
    const TransportDump* dump = nullptr;
};

// The linear solve for ONE transported scalar: relax() -> fvOptions.constrain() -> setValues(wall), in
// OpenFOAM's order (kEpsilon.C:265-267), then the solver the CASE asked for. Every model's second half
// looks like this and differs only in whether it has a wall constraint.
struct SolveControls
{
    scalar tol      = 1e-10;
    scalar relTol   = 0.0;
    int    maxIter  = 1000;
    int    minIter  = 0;
    // The case's own smoothSolver, when it named one: OpenFOAM's sweep under OpenFOAM's stopping rule.
    int    nSweeps     = 1;
    bool   gsSymmetric = true;
    // ...otherwise BiCGStab with the preconditioner the shared policy resolved (turbPreconFor), and
    // the Neumann series' degree that policy derived from the case's relaxation factor.
    const DeviceDilu* precon = nullptr;
    int    polyDeg  = 0;
    // ...or OpenFOAM's PBiCG with that DILU (device_pbicg.cuh), when the case names it: a different
    // method from BiCGStab that stops at different iterates. `precon` must be set; refused otherwise.
    bool   pbicg    = false;
    // FP-1 (bench/rhoSimpleFoam/FASTPATH.md): when the case's smoothSolver is honoured (gs), sweep it in
    // COLOUR order through deviceColourGaussSeidelFused with one component over `colouring` -- the
    // momentum engine, the same stop rule, a different iterate after n sweeps, which the driver
    // announces per field. Off, or with no colouring, the sweep is OpenFOAM's own index order
    // (deviceSymGaussSeidel: the level-scheduled device loop on a mesh of enough cells a level, the CPU
    // smoother on a narrower one, for a coupled pair or under BRAE_GS_HOST_SMOOTHER=1; the path rule in
    // device_amg_gauss_seidel.cu).
    bool   gsColour = false;
    const DeviceCellColouring* colouring = nullptr;
};

// relax -> constrain -> wall setValues -> solve, writing the initial residual out. `wallMask`/`wallVal`
// null means the field has no wall constraint (kEpsilon.C:286-288 has no boundaryManipulate for k --
// kqRWallFunction is zeroGradient, and constraining k the way epsilon is constrained is a different
// equation). `dumpPrefix` empty disables the stage dump.
void solveScalarEqn(
    PressureMatrix&             M,
    DeviceBuffer<scalar>&       field,
    const DeviceMesh&           dm,
    bool                        relaxEquation,
    scalar                      alpha,
    const DeviceBuffer<label>*  fvoMask,
    const DeviceBuffer<scalar>* fvoVal,
    const DeviceBuffer<label>*  wallMask,
    const DeviceBuffer<scalar>* wallVal,
    const SolveControls&        sv,
    scalar&                     residualOut,
    const std::string&          dumpPrefix,
    bool gs,
    // the solve WHOLE -- initial residual, final residual, iteration count -- which is what OpenFOAM's
    // log prints and so what a solver-log gate compares. Null = not kept.
    DeviceSolverPerf* perfOut = nullptr,
    // A PERIODIC PAIR's off-diagonal, which deviceAmul applies as Apsi[own] += ifCoeff*psi[nbr]. The
    // assembly put its diagonal straight into M.diag, so the fold below adds nothing for it and the
    // solve would otherwise run a different operator from the matrix. Null = no pair.
    DeviceCyclic* cyc = nullptr,
    // boundaryManipulate's other patches (fvMatrix.C:1267-1276): the cells of the field's fixedInternalValue patches, held
    // at the field's own values after the wall constraint (fixedInternalValueFvPatchField.C:93-101). Null: none.
    const DeviceBuffer<label>* manipMask = nullptr);

// bnd[f] = field[bndCell[f]] on every boundary face `wfMask` marks, and nothing elsewhere: the one
// assignment the epsilon and omega wall functions make to their own patches inside updateCoeffs
// (`epf == scalarField(epsilon0, faceCells)`, epsilonWallFunctionFvPatchScalarField.C:168-175; the
// omega twin at omegaWallFunctionFvPatchScalarField.C:167-174). Shared by both closures so the two
// cannot drift on which faces it touches.
void wallFacesTakeCell(
    const DeviceMesh&           dm,
    const DeviceBuffer<label>&  wfMask,
    const DeviceBuffer<scalar>& field,
    DeviceBuffer<scalar>&       bnd);

// M = fvm::div(phi, field) - fvm::laplacian(gamma, field), with M's source zeroed and its boundary
// coefficients set. The caller adds the model's reaction terms afterwards.
void assembleScalarTransport(
    PressureMatrix&             M,
    const DeviceMesh&           dm,
    const DeviceBoundary&       db,
    const DeviceBuffer<scalar>& field,
    const DeviceBuffer<scalar>& gammaFace,   // DEff interpolated to internal faces
    const DeviceBuffer<scalar>& gammaBnd,    // ...and built from the patch values on boundary faces
    const TransportScheme&      sc);

} // namespace turbulence
} // namespace gpu
} // namespace brae
