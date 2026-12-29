// rhoTurbulenceHook.cu -- see the header for what this replaces and why it is shared.
#include "kOmegaSST.cuh"   // the MIRROR device SST, not the legacy deviceKOmegaSSTCorrect
#include "rhoTurbulenceHook.cuh"

#include "device_blas.cuh"        // deviceDivide, deviceCopy -- already gated, not re-written here
#include "device_kepsilon.cuh"    // deviceGatherWallNu: boundary-face -> wall-face ordering
#include "liquid_thermo.cuh"     // thermoMuOf -- the SAME accessor the host reference calls
#include "generalizedNewtonian.cuh"   // gpu::generalizedNewtonian::correctNu
#include <stdexcept>
#include <vector>

namespace brae {
namespace gpu {
namespace rhoSimple {

namespace {

constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// nu = mu(p,T)/rho, the LAMINAR kinematic viscosity. The host reference computes exactly this
// (rhoSimpleFoam_cpp.cu, nuLam/nuLamBnd) with the same thermoMuOf, so cells and boundary faces run one
// kernel -- and, since stage H3.6, a liquid's NSRDS mu(T) as well as a gas's Sutherland one, which is
// the only place the thermo enters a RAS closure. The rho guard is the boundary's: a boundary face of a
// patch brae pads rather than solves can carry rho 0, and dividing by it would put an inf into the
// closure's diffusivity.
__global__ void nuFromTKernel(
    int                        n,
    const scalar* __restrict__ p,
    const scalar* __restrict__ T,
    const scalar* __restrict__ rho,
    ThermoCoeffs               c,
    scalar* __restrict__       nu)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar r = rho[i];
    nu[i] = thermoMuOf(p[i], T[i], c) / (r > scalar(0) ? r : scalar(1));
}

// The face-wise divide and the wall-face gather are NOT here: deviceDivide (device_blas.cuh, out = a./b
// with 0 where b == 0 -- the same guard) and deviceGatherWallNu (device_kepsilon.cuh, nuWall[i] =
// nuBnd[idx[i]]) already exist and are already gated. A private copy of either would be a second
// implementation of arithmetic the tree has one of.

} // namespace

void correctTurbulence(
    RhoSolverFields&             f,
    const RhoDeviceFields&       dev,
    const DeviceMesh&            dm,
    DeviceVectorBoundary&        dbU,
    const ThermoCoeffs&          thermo,
    const TurbulenceHookOptions& opt,
    TurbulenceHookBuffers&       buf)
{
    const int nC  = static_cast<int>(f.rho.size());
    const int nBF = dm.nBndFaces;
    const int nIF = dm.nInternalFaces;
    if (nC == 0) return;

    // ---- nu, cells and boundary faces -----------------------------------------------------------
    if (static_cast<int>(buf.nuCell.size()) != nC)  buf.nuCell.resize(nC);
    if (static_cast<int>(buf.nuBnd.size()) != nBF)  buf.nuBnd.resize(nBF);
    nuFromTKernel<<<nBlocks(nC), TPB>>>(nC, f.p.data(), f.T.data(), f.rho.data(), thermo, buf.nuCell.data());
    cudaCheck(cudaGetLastError(), "rho turbulence hook: nu cells");
    if (nBF > 0)
    {
        nuFromTKernel<<<nBlocks(nBF), TPB>>>(nBF, f.pBnd.data(), f.TBnd.data(), f.rhoBnd.data(), thermo,
                                             buf.nuBnd.data());
        cudaCheck(cudaGetLastError(), "rho turbulence hook: nu boundary");
    }

    // ---- nu on the WALL faces, gathered ---------------------------------------------------------
    // The index map is uploaded ONCE: it is mesh topology and does not change between iterations.
    const int nWF = static_cast<int>(dev.wfFaceOfBnd.size());
    if (nWF > 0)
    {
        if (static_cast<int>(buf.wallFaceOfBnd.size()) != nWF) buf.wallFaceOfBnd.copyFrom(dev.wfFaceOfBnd);
        if (static_cast<int>(buf.nuWall.size()) != nWF)        buf.nuWall.resize(nWF);
        deviceGatherWallNu(buf.wallFaceOfBnd, buf.nuBnd, buf.nuWall);
    }

    // ---- phiByRho: compressibleTurbulenceModel::phi(), the VOLUMETRIC flux -----------------------
    // divU is a dilatation and must come from this, not from the mass flux the div operator uses --
    // they differ by rho, and using the mass flux there puts a density into a dilatation.
    if (static_cast<int>(buf.phiByRhoInt.size()) != nIF) buf.phiByRhoInt.resize(nIF);
    if (static_cast<int>(buf.phiByRhoBnd.size()) != nBF) buf.phiByRhoBnd.resize(nBF);
    if (nIF > 0)
    {
        deviceInterpolate(dm, f.rho, buf.rhoFace);   // fvc::interpolate(rho), internal faces
        deviceDivide(buf.phiByRhoInt, f.phiInt, buf.rhoFace);
    }
    if (nBF > 0)
    {
        // The PATCH rho, not an interpolated face value: effectiveFaceViscosity replaces the
        // interpolated boundary with the field's own boundary values, and the host reference divides
        // the boundary flux by exactly that (rhoSimpleFoam_cpp.cu, the phiByRho block).
        deviceDivide(buf.phiByRhoBnd, f.phiBnd, f.rhoBnd);
    }

    // ---- the entering wall viscosity, SNAPSHOT ---------------------------------------------------
    // nutBnd is also the output correct() overwrites; aliasing the two makes the closure read a value
    // it has already replaced partway through.
    if (f.nutBnd.size() > 0) deviceCopy(buf.nutBndIn, f.nutBnd);
    // ...and in WALL-face order, for the wall functions: OpenFOAM's G0 reads the STORED nut patch
    // value (nutw[facei]), which is this snapshot, not a recomputation from the current k and nu_w.
    if (nWF > 0 && buf.nutBndIn.size() > 0)
    {
        if (static_cast<int>(buf.nutWallIn.size()) != nWF) buf.nutWallIn.resize(nWF);
        deviceGatherWallNu(buf.wallFaceOfBnd, buf.nutBndIn, buf.nutWallIn);
    }

    // ---- the closure ------------------------------------------------------------------------------
    kEpsilonRAS::KEpsilonInput kin;
    kin.phiInt = &f.phiInt;              kin.phiBnd = &f.phiBnd;
    kin.phiByRhoInt = &buf.phiByRhoInt;  kin.phiByRhoBnd = &buf.phiByRhoBnd;
    kin.rhoCell = &f.rho;                kin.rhoBndFace = &f.rhoBnd;
    kin.nuCell = &buf.nuCell;            kin.nuBndFace = &buf.nuBnd;
    kin.nuWallFace = &buf.nuWall;
    kin.nutBndFace = &buf.nutBndIn;
    kin.nutWallFace = (nWF > 0) ? &buf.nutWallIn : nullptr;
    kin.wfBndMask = &dev.wfBndMask;      kin.wallYBndFace = &dev.wallYBndFace;
    kin.nutWfKindBnd  = &dev.nutWfKindBnd;
    kin.nutWfCmu25Bnd = &dev.nutWfCmu25Bnd;   kin.nutWfKappaBnd  = &dev.nutWfKappaBnd;
    kin.nutWfEBnd     = &dev.nutWfEBnd;       kin.nutWfYplLamBnd = &dev.nutWfYplLamBnd;
    // EXPLICITLY null, the walls' default blender: this path carries none (see the kOmegaSST input below)
    kin.nutWfBlendBnd  = nullptr;
    kin.nutWfBlendNBnd = nullptr;
    kin.Ux = &f.Ux; kin.Uy = &f.Uy; kin.Uz = &f.Uz;
    // Passing null here is NOT "no turbulent inlet" -- it is silently no turbulent inlet at all, on a
    // case whose 0/k asks for one.
    if (dev.hasTurbulentInlet)
    {
        kin.turbInletKMask   = &dev.turbInletKMask;
        kin.turbInletKInt    = &dev.turbInletKInt;
        kin.turbInletEpsMask = &dev.turbInletEpsMask;
        kin.turbInletEpsLen  = &dev.turbInletEpsLen;
    }
    kin.alphatWallMask = &dev.alphatWallMask;
    kin.alphatPrtFace  = &dev.alphatPrtFace;
    kin.co  = opt.co;
    kin.Prt = opt.Prt;
    kin.boundedK = kin.boundedEps = opt.bounded;
    kin.hasNonUpwindDivScheme = !opt.divSchemeUnsupported.empty();
    kin.divSchemeUnsupported  = opt.divSchemeUnsupported;
    kin.limitedLinear         = opt.limitedLinear;
    kin.limiterCoeff          = opt.limiterCoeff;
    kin.rDeltaT               = opt.rDeltaT;
    if (opt.rDeltaT > scalar(0))
    {
        if (f.rhoOld.size() != f.rho.size())
        {
            throw std::runtime_error(
                "rhoSimpleFoam (OF-mirror, CUDA): the closure's fvm::ddt under Euler needs rho.oldTime() "
                "and the step did not write RhoSolverFields::rhoOld (RhoStepInput::ddtEuler unset?).");
        }
        kin.rhoOldCell = &f.rhoOld;
    }
    kin.linearUpwind          = opt.linearUpwind;
    kin.luGradK               = opt.luGradK;
    kin.correctedLaplacian = opt.correctedLaplacian;
    // The cap the case asked for, which this hook used to drop on the floor. The driver parses
    // `laplacianSchemes { default Gauss linear limited 0.33; }` and stores it at opt.co.snGradLimitCoeff
    // (rhoSimpleFoamDriver.cu:322), but the device closure reads KEpsilonInput::snGradLimitCoeff
    // (kEpsilon.cu:680), which nothing assigned -- so it kept its 0.0 default, and 0 means UNCAPPED here.
    // Momentum, energy and pressure ran the capped correction while k and epsilon/omega ran the uncapped
    // one, under the case's own scheme name and without a notice. The host arm never had the gap
    // (rhoSimpleFoam_cpp.cu:1399). The SST branch below copies this member, so it is fixed by the same line.
    kin.snGradLimitCoeff   = opt.co.snGradLimitCoeff;
    kin.relaxEquationK   = opt.relaxEquationK;   kin.relaxK   = opt.relaxK;
    kin.relaxEquationEps = opt.relaxEquationEps; kin.relaxEps = opt.relaxEps;
    kin.tol = opt.tol; kin.relTol = opt.relTol; kin.maxIter = opt.maxIter; kin.minIter = opt.minIter;
    kin.gsK = opt.gsK; kin.gsEps = opt.gsEps; kin.gsSymmetric = opt.gsSymmetric; kin.nSweepsKE = opt.nSweepsKE;
    kin.gsColour = opt.gsColour; kin.colouring = opt.colouring;
    kin.precon     = opt.precon;
    kin.polyDeg    = opt.polyDegKE;
    kin.fvoKMask   = opt.fvoKMask;    kin.fvoKVal   = opt.fvoKVal;
    kin.fvoEpsMask = opt.fvoEpsMask;  kin.fvoEpsVal = opt.fvoEpsVal;

    if (opt.sst)
    {
        // The mirror's own SST closure -- NOT deviceKOmegaSSTCorrect, which is the legacy lineage and
        // disagrees with this arm's HOST reference on bound(), the nut boundary and the wall-function
        // family. kOmegaSST.cuh has the measurement.
        kOmegaSSTRAS::KOmegaSSTInput sstIn;
        // EXPLICITLY null, not left to the default: this driver reads ONE solver entry for both closure
        // equations and refuses a mismatch, so omega takes k's -- which is exactly what null means
        // (kOmegaSST.cuh's omegaSolve). Said here because a reader of two builders that fill different
        // subsets cannot tell "one entry by design" from "forgotten", and the defaults audit agrees.
        sstIn.omegaSolve = nullptr;
        sstIn.phiInt = kin.phiInt;   sstIn.phiBnd = kin.phiBnd;
        sstIn.phiByRhoInt = kin.phiByRhoInt;   sstIn.phiByRhoBnd = kin.phiByRhoBnd;
        sstIn.rhoCell = kin.rhoCell;           sstIn.rhoBndFace = kin.rhoBndFace;
        sstIn.nuCell  = kin.nuCell;            sstIn.nuBndFace  = kin.nuBndFace;
        sstIn.nuWallFace = kin.nuWallFace;     sstIn.nutBndFace = kin.nutBndFace;
        sstIn.nutWallFace = kin.nutWallFace;
        sstIn.wfBndMask    = kin.wfBndMask;    sstIn.wallYBndFace = kin.wallYBndFace;
        sstIn.f1OneMask    = &dev.f1OneMask;
        sstIn.f1SnGradFromCoeffs = dev.f1SnGradFromCoeffs;
        // The second-scalar mask encodes 1 = epsilon, 2 = omega, so the kEpsilon buffers serve both.
        sstIn.turbInletOmegaMask = kin.turbInletEpsMask;  sstIn.turbInletOmegaLen = kin.turbInletEpsLen;
        sstIn.turbInletKMask     = kin.turbInletKMask;    sstIn.turbInletKInt     = kin.turbInletKInt;
        // EXPLICITLY null, the walls' default blender (stepwise): this mirror path opens no WallFunctionScope naming
        // carriesWallBlending (BRAE_RHOSIMPLEFOAM_MIRROR returns in gpuRhoSimpleFoam.cu before the legacy driver's
        // scope), so resolveWallBlender (fv_patch_field.cuh) refuses any other blender by name when the field is read
        sstIn.nutWfBlendBnd = nullptr;
        sstIn.nutWfBlendNBnd = nullptr;
        sstIn.nutWfCmu25Bnd = kin.nutWfCmu25Bnd;  sstIn.nutWfKappaBnd = kin.nutWfKappaBnd;
        sstIn.nutWfEBnd     = kin.nutWfEBnd;      sstIn.nutWfYplLamBnd = kin.nutWfYplLamBnd;
        sstIn.nutWfKindBnd  = kin.nutWfKindBnd;   sstIn.nutCalcMask    = &dev.nutCalcMask;
        // EXPLICITLY null: this path's wall-nut kinds are nutk, nutU and nutLowRe alone (rhoCreateFields_cpp.cu refuses
        // every other nut wall function by name, nutTabulatedWallFunction among them), so no face is Tabulated and the
        // closure reads no u+ table
        sstIn.nutTable = nullptr;
        sstIn.nutTableData = nullptr;
        sstIn.nutTableName = std::string();
        sstIn.Ux = kin.Ux;  sstIn.Uy = kin.Uy;  sstIn.Uz = kin.Uz;
        sstIn.yCell = &dev.yCell;
        sstIn.alphatWallMask = kin.alphatWallMask;  sstIn.alphatPrtFace = kin.alphatPrtFace;
        sstIn.boundedK = kin.boundedK;   sstIn.boundedOmega = kin.boundedEps;
        sstIn.limitedLinear = kin.limitedLinear;  sstIn.limiterCoeff = kin.limiterCoeff;
        sstIn.rDeltaT = kin.rDeltaT;     sstIn.rhoOldCell = kin.rhoOldCell;
        sstIn.linearUpwind = kin.linearUpwind;  sstIn.luGradK = kin.luGradK;
        sstIn.correctedLaplacian = kin.correctedLaplacian;
        sstIn.snGradLimitCoeff   = kin.snGradLimitCoeff;
        sstIn.relaxEquationOmega = kin.relaxEquationEps;  sstIn.relaxOmega = kin.relaxEps;
        sstIn.relaxEquationK     = kin.relaxEquationK;    sstIn.relaxK     = kin.relaxK;
        sstIn.tol = kin.tol;  sstIn.relTol = kin.relTol;  sstIn.maxIter = kin.maxIter;  sstIn.minIter = kin.minIter;
        sstIn.precon = kin.precon;  sstIn.polyDeg = kin.polyDeg;
        sstIn.gsK = kin.gsK;  sstIn.gsOmega = kin.gsEps;  sstIn.gsSymmetric = kin.gsSymmetric;
        sstIn.nSweepsKE = kin.nSweepsKE;
        sstIn.gsColour = kin.gsColour;  sstIn.colouring = kin.colouring;
        sstIn.fvoKMask = kin.fvoKMask;  sstIn.fvoKVal = kin.fvoKVal;
        sstIn.fvoOmegaMask = kin.fvoEpsMask;  sstIn.fvoOmegaVal = kin.fvoEpsVal;
        sstIn.co  = opt.sstCo;
        sstIn.Prt = kin.Prt;
        sstIn.hasCoupledPatches   = kin.hasCoupledPatches;
        sstIn.hasUnportedFvOption = kin.hasUnportedFvOption;
        sstIn.hasNonUpwindDivScheme = kin.hasNonUpwindDivScheme;
        sstIn.hasNonWallTurbWallFunc = kin.hasNonWallTurbWallFunc;
        sstIn.fvOptionUnsupported   = kin.fvOptionUnsupported;
        sstIn.divSchemeUnsupported  = kin.divSchemeUnsupported;
        kOmegaSSTRAS::KOmegaSSTResiduals sres;
        kOmegaSSTRAS::correct(f.k, f.epsilon, f.nut, f.nutBnd, &f.alphat, &f.alphatBnd, sres, dm, dbU,
                              const_cast<DeviceBoundary&>(dev.dbK),
                              const_cast<DeviceBoundary&>(dev.dbEps),
                              const_cast<DeviceWallData&>(dev.wall), sstIn);
        // The driver's residualControl reads buf.stages, which only the kEpsilon closure writes. Left
        // discarded here, an SST case reported k and omega residuals of 0 every iteration and its
        // `residualControl { k 1e-6; omega 1e-6; }` passed VACUOUSLY -- the run could stop on turbulence
        // fields that were never checked.
        buf.stages.kResidual   = sres.k;
        buf.stages.epsResidual = sres.omega;
        return;
    }
    kEpsilonRAS::correct(f.k, f.epsilon, f.nut, f.nutBnd, &f.alphat, &f.alphatBnd,
                         buf.stages, dm, dbU,
                         const_cast<DeviceBoundary&>(dev.dbK),
                         const_cast<DeviceBoundary&>(dev.dbEps),
                         const_cast<DeviceWallData&>(dev.wall), kin);
}

void correctGeneralizedNewtonian(
    RhoSolverFields&                                 f,
    const DeviceMesh&                                dm,
    const DeviceVectorBoundary&                      dbU,
    const ThermoCoeffs&                              thermo,
    const cpu::generalizedNewtonian::PowerLawCoeffs& coeffs,
    scalar                                           gradULimitK,
    TurbulenceHookBuffers&                           buf)
{
    const int nC  = static_cast<int>(f.rho.size());
    const int nBF = dm.nBndFaces;
    if (nC == 0) return;
    if (static_cast<int>(buf.nuCell.size()) != nC) buf.nuCell.resize(nC);
    if (static_cast<int>(buf.nuBnd.size()) != nBF) buf.nuBnd.resize(nBF);
    nuFromTKernel<<<nBlocks(nC), TPB>>>(nC, f.p.data(), f.T.data(), f.rho.data(), thermo, buf.nuCell.data());
    cudaCheck(cudaGetLastError(), "rho generalizedNewtonian: nu0 cells");
    if (nBF > 0)
    {
        nuFromTKernel<<<nBlocks(nBF), TPB>>>(nBF, f.pBnd.data(), f.TBnd.data(), f.rhoBnd.data(), thermo,
                                             buf.nuBnd.data());
        cudaCheck(cudaGetLastError(), "rho generalizedNewtonian: nu0 boundary");
    }
    const DeviceBuffer<scalar>* ub[3] = {&f.UxBnd, &f.UyBnd, &f.UzBnd};
    generalizedNewtonian::correctNu(dm, dbU, f.Ux, f.Uy, f.Uz, ub, gradULimitK, buf.nuCell, buf.nuBnd, coeffs,
                                    f.gnNu, f.gnNuBnd);
}


} // namespace rhoSimple
} // namespace gpu
} // namespace brae
