// compressibleRAS.cu -- OpenFOAM's compressible RAS kOmegaSST layers on the device (see the header).
#include "compressibleRAS.cuh"

#include "device_blas.cuh"
#include "device_komega_sst.cuh"
#include "kEpsilon.cuh"   // kEpsilonRAS::alphatBoundary

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>

namespace brae {
namespace gpu {
namespace compressibleRAS {

namespace {

constexpr int kTPB = 256;
inline int blocksFor(int n) { return (n + kTPB - 1)/kTPB; }

// CompressibleTurbulenceModel::muEff() = mut() + mu(), mut() = rho*nut: two field operations, each rounded
__global__ void muEffKernel(int n, const scalar* __restrict__ rho, const scalar* __restrict__ nut,
                            const scalar* __restrict__ mu, scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __dmul_rn(rho[i], nut[i]) + mu[i];
}

// nu() = mu/rho
__global__ void nuKernel(int n, const scalar* __restrict__ mu, const scalar* __restrict__ rho, scalar* __restrict__ nu)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) nu[i] = mu[i]/rho[i];
}

// a constraint patch's evaluate on a scalar: the face cell's value (basicSymmetry: (pif + transform(pif))/2 = pif;
// wedge: transform(pif) = pif)
__global__ void constraintKernel(int nB, const label* __restrict__ mask, const label* __restrict__ cell,
                                 const scalar* __restrict__ nut, const scalar* __restrict__ alphat,
                                 scalar* __restrict__ nutB, scalar* __restrict__ alphatB)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB || !mask[k]) return;
    nutB[k] = nut[cell[k]];
    alphatB[k] = alphat[cell[k]];
}

// extrapolatedCalculated on nut: nut_.correctBoundaryConditions() at correctNut sets the face cell's value
// (extrapolatedCalculatedFvPatchField.C:100-113, extrapolateInternal)
__global__ void nutExtrapKernel(int nB, const label* __restrict__ mask, const label* __restrict__ cell,
                                const scalar* __restrict__ nut, scalar* __restrict__ nutB)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB || !mask[k]) return;
    nutB[k] = nut[cell[k]];
}

// alphat's thermal conditions on their faces (alphatThermalFaceValue, the law both drivers run), from alphat's patch value
// as it stands: the update lags its own value (qDot and alphaEff(patchi) read it)
__global__ void thermalAlphatKernel(
    int nB,
    const label* __restrict__ kind,
    const AlphatJayatillekeCase* __restrict__ jay,
    const scalar* __restrict__ convL,
    const label* __restrict__ cell,
    const scalar* __restrict__ yW,
    const scalar* __restrict__ dcU,
    const scalar* __restrict__ k,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    const scalar* __restrict__ rhoB,
    const scalar* __restrict__ muB,
    const scalar* __restrict__ nuB,
    const scalar* __restrict__ nutB,
    const scalar* __restrict__ alphaB,
    const scalar* __restrict__ CpByCpvB,
    const scalar* __restrict__ CpB,
    const scalar* __restrict__ heSnGradB,
    int control,
    scalar* __restrict__ alphatB)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nB || !kind[i]) return;
    const int c = cell[i];
    alphatB[i] = alphatThermalFaceValue(
        kind[i],
        jay[i],
        convL[i],
        Ux[c],
        Uy[c],
        Uz[c],
        Ubx[i],
        Uby[i],
        Ubz[i],
        dcU[i],
        yW[i],
        k[c],
        rhoB[i],
        muB[i],
        nuB[i],
        nutB[i],
        alphaB[i],
        CpByCpvB[i],
        CpB[i],
        heSnGradB[i],
        alphatB[i],
        control);
}

// CONTROL BRAE_CONTROL_RCF_F1_SNGRAD_STORED=1: F1's patch half takes k's and omega's stored-value snGrad, as before
bool f1SnGradStored()
{
    static const bool on = std::getenv("BRAE_CONTROL_RCF_F1_SNGRAD_STORED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_RCF_F1_SNGRAD_STORED INJECTED: F1's patch half reads the stored value's "
                    "snGrad; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// CONTROL BRAE_CONTROL_RCF_VALIDATE_GRADU_EVALUATED=1: validate's grad(U) on U's evaluated patch values, as before
bool validateGradUEvaluated()
{
    static const bool on = std::getenv("BRAE_CONTROL_RCF_VALIDATE_GRADU_EVALUATED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_RCF_VALIDATE_GRADU_EVALUATED INJECTED: validate's grad(U) reads U's "
                    "evaluated patch values; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

} // namespace

// alphat_.correctBoundaryConditions() at the end of EddyDiffusivity::correctNut (EddyDiffusivity.C:37-40) on the thermal
// conditions: compressible::alphatJayatillekeWallFunction (alphatJayatillekeWallFunctionFvPatchScalarField.C:220-324) and
// convectiveHeatTransfer (convectiveHeatTransferFvPatchScalarField.C:106-158). CONTROLS, deliberately wrong:
// BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION=1 runs alphatWallFunction's rho_w*nut_w/Prt there;
// BRAE_CONTROL_CONVECTIVE_HTC_FROZEN=1 holds convectiveHeatTransfer at the file's value
void KOmegaSST::thermalAlphatPatches(const Flow& f, const DeviceVectorBoundary& dbU)
{
    if (!nB_ || !c_.anyAlphatThermal) return;
    if (!f.alphaB || !f.CpByCpvB || !f.CpB || !f.heSnGradB || !f.rhoB || !f.muB
        || static_cast<int>(f.alphaB->size()) != nB_ || static_cast<int>(f.CpByCpvB->size()) != nB_
        || static_cast<int>(f.CpB->size()) != nB_ || static_cast<int>(f.heSnGradB->size()) != nB_)
    {
        throw std::runtime_error("brae: alphat's thermal conditions read the thermo on the patch faces (alpha, CpByCpv, Cp "
                                 "and he's snGrad), one per boundary face; the solver supplied fewer.");
    }
    static const bool jayCtl = std::getenv("BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION") != nullptr;
    static const bool convCtl = std::getenv("BRAE_CONTROL_CONVECTIVE_HTC_FROZEN") != nullptr;
    static bool said = false;
    if ((jayCtl || convCtl) && !said)
    {
        std::printf("  *** CONTROL MODE: alphat's %s. This run is deliberately wrong. ***\n",
                    jayCtl ? "Jayatilleke wall function runs as alphatWallFunction"
                           : "convectiveHeatTransfer holds its file value");
        said = true;
    }
    DeviceBuffer<scalar> uBx, uBy, uBz;
    deviceBCValue(dbU.comp[0], *in_.Ux, uBx);
    deviceBCValue(dbU.comp[1], *in_.Uy, uBy);
    deviceBCValue(dbU.comp[2], *in_.Uz, uBz);
    thermalAlphatKernel<<<blocksFor(nB_), kTPB>>>(nB_,
                                                  alphatThermal_.data(),
                                                  alphatJay_.data(),
                                                  alphatConvL_.data(),
                                                  bCell_.data(),
                                                  yBnd_.data(),
                                                  dbU.comp[0].deltaCoeffs.data(),
                                                  k_.data(),
                                                  in_.Ux->data(),
                                                  in_.Uy->data(),
                                                  in_.Uz->data(),
                                                  uBx.data(),
                                                  uBy.data(),
                                                  uBz.data(),
                                                  f.rhoB->data(),
                                                  f.muB->data(),
                                                  nuB_.data(),
                                                  nutB_.data(),
                                                  f.alphaB->data(),
                                                  f.CpByCpvB->data(),
                                                  f.CpB->data(),
                                                  f.heSnGradB->data(),
                                                  jayCtl ? alphatThermalControlJayatillekeAsWallFunction
                                                         : (convCtl ? alphatThermalControlConvectiveFrozen
                                                                    : alphatThermalControlNone),
                                                  alphatB_.data());
    cudaCheck(cudaGetLastError(), "compressible RAS: alphat thermal conditions");
}

// kOmegaSSTBase::correctNut's nut_.correctBoundaryConditions() on the two nut conditions the shared closure does not
// evaluate, then EddyDiffusivity::correctNut's alphat_ = rho*nut/Prt (EddyDiffusivity.C:38) on their faces, which the
// closure assigned from the nut it held there before: alphat's boundary reads the nut boundary just corrected
void KOmegaSST::correctNutPatches(const DeviceVectorBoundary& dbU)
{
    if (!nB_ || !(c_.anyNutExtrap || c_.anyNutTab)) return;
    if (c_.anyNutExtrap)
    {
        nutExtrapKernel<<<blocksFor(nB_), kTPB>>>(nB_, nutExtrap_.data(), bCell_.data(), nut_.data(), nutB_.data());
        cudaCheck(cudaGetLastError(), "compressible RAS: nut extrapolatedCalculated");
    }
    if (c_.anyNutTab)
    {
        // nutUTabulatedWallFunction::calcNut (nutUTabulatedWallFunctionFvPatchScalarField.C:37-68): u+ from the table at
        // Re = magUp*y/nuw, nuw = nu(patchi) = mu_b/rho_b. CONTROL BRAE_CONTROL_NUT_TABULATED_SHIFTED=1: the table's
        // abscissa one interval late (x0 + dx) -- deliberately wrong (the variable DeviceSimpleSolver reads)
        static const bool tableShifted = std::getenv("BRAE_CONTROL_NUT_TABULATED_SHIFTED") != nullptr;
        UPlusTableCase table = c_.nutTable;
        if (tableShifted)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: nutTabulatedWallFunction reads its table one interval early. This run is "
                            "deliberately wrong. ***\n");
                said = true;
            }
            table.x0 = table.x0 + table.dx;
        }
        deviceCopy(nutBKeep_, nutB_);
        deviceBoundaryNutTabulated(dbU,
                                   nutTab_,
                                   yBnd_,
                                   *in_.Ux,
                                   *in_.Uy,
                                   *in_.Uz,
                                   nut_,
                                   scalar(0),
                                   table,
                                   nutTableData_,
                                   c_.nutTableName,
                                   nutB_,
                                   &nuB_,
                                   &nutBKeep_);
    }
    if (nutPostAlphat_.size() && in_.rhoBndFace)
    {
        gpu::kEpsilonRAS::alphatBoundary(alphatB_, nB_, nutPostAlphat_, *in_.rhoBndFace, nutB_, alphatPrt_);
    }
}

void KOmegaSST::constrainPatches()
{
    if (!nB_) return;
    constraintKernel<<<blocksFor(nB_), kTPB>>>(nB_, constraint_.data(), bCell_.data(), nut_.data(), alphat_.data(),
                                               nutB_.data(), alphatB_.data());
    cudaCheck(cudaGetLastError(), "compressible RAS: constraint patches");
}

KOmegaSST::KOmegaSST(const brae::compressibleRAS::Case& c, const PrimitiveMesh& m, const FvGeometry& g,
                     const std::vector<FvPatch>& patches, const GeometricField<vector>& U, const DeviceMesh& dm)
    : c_(c), dm_(dm), nC_(static_cast<int>(m.nCells())), nB_(static_cast<int>(c.kB.size()))
{
    k_.copyFrom(c.k.internal);
    omega_.copyFrom(c.omega.internal);
    nut_.copyFrom(c.nut.internal);
    nutB_.copyFrom(c.nutB);
    alphat_.copyFrom(c.alphat.internal);
    alphatB_.copyFrom(c.alphatB);
    // the closure's boundaries take the stored-value seed (DeviceBoundary::ioStored): an inletOutlet k or omega patch
    // holds its file `value` until its first flux switch, as OpenFOAM's construction leaves it
    dbK_ = buildDeviceBoundary(c.k, patches, g, /*storedIoSeed=*/true);
    dbOmega_ = buildDeviceBoundary(c.omega, patches, g, /*storedIoSeed=*/true);
    // F1's patch half takes an inletOutlet face's snGrad from its coefficients (mixedFvPatchField.C:255-262), an
    // atmBoundaryLayerInlet face's at its constructor's valueFraction 1 until the first switch
    if (!f1SnGradStored())
    {
        seedConstructedFixedFresh(dbK_, c.k, patches);
        seedConstructedFixedFresh(dbOmega_, c.omega, patches);
        in_.f1SnGradFromCoeffs = true;
    }
    wall_ = buildDeviceWallData(m, g, patches, U, c.wfPatch);
    wfMask_.copyFrom(c.wfMask);
    wall_.refreshUw = !wallUUnrefreshedControl() && wallVelocityMovesWithCells(U, patches);
    {
        const std::vector<label> fiv = fixedInternalValueCells<scalar>(c.omega.boundary, patches, m.nCells());
        if (!fiv.empty())
        {
            omegaFivMask_.copyFrom(fiv);
        }
    }
    // the turbulent inlets, built as rhoSimpleFoam's device arm builds them (rhoCreateFields.cu): the patch says which
    // kind it is (TurbulentInletPatchField::Kind: 0 intensity k, 2 mixing-length omega) and its coefficient, and the
    // closure updates them where OpenFOAM's updateCoeffs runs, at each equation's fvMatrix construction
    // (turbulentIntensityKineticEnergyInletFvPatchScalarField.C:129-146,
    // turbulentMixingLengthFrequencyInletFvPatchScalarField.C:120-152; kOmegaSST.cu)
    {
        std::vector<label>  km(static_cast<std::size_t>(nB_), 0);
        std::vector<label>  wm(static_cast<std::size_t>(nB_), 0);
        std::vector<scalar> ki(static_cast<std::size_t>(nB_), scalar(0));
        std::vector<scalar> wl(static_cast<std::size_t>(nB_), scalar(0));
        bool any = false;
        label bi = 0;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const int kk = c.k.boundary[pi]->turbulentInletKind();
            const int wk = c.omega.boundary[pi]->turbulentInletKind();
            const scalar kc = c.k.boundary[pi]->turbulentInletCoefficient();
            const scalar wc = c.omega.boundary[pi]->turbulentInletCoefficient();
            for (label i = 0; i < patches[pi].size && bi < nB_; ++i, ++bi)
            {
                if (kk == 0)
                {
                    km[static_cast<std::size_t>(bi)] = 1;
                    ki[static_cast<std::size_t>(bi)] = kc;
                    any = true;
                }
                if (wk == 2)
                {
                    wm[static_cast<std::size_t>(bi)] = wk;
                    wl[static_cast<std::size_t>(bi)] = wc;
                    any = true;
                }
            }
        }
        // CONTROL BRAE_CONTROL_RCF_TURB_INLET_FROZEN=1: no masks, so both inlets hold their file `value`
        if (any && std::getenv("BRAE_CONTROL_RCF_TURB_INLET_FROZEN") == nullptr)
        {
            turbInletKMask_.copyFrom(km);
            turbInletKInt_.copyFrom(ki);
            turbInletOmegaMask_.copyFrom(wm);
            turbInletOmegaLen_.copyFrom(wl);
            in_.turbInletKMask = &turbInletKMask_;
            in_.turbInletKInt = &turbInletKInt_;
            in_.turbInletOmegaMask = &turbInletOmegaMask_;
            in_.turbInletOmegaLen = &turbInletOmegaLen_;
        }
    }
    // copiedFixedValue on k, copied from nut's patch values as correct() is entered, the last correctNut's (nut changes
    // only at correctNut, after the k equation, kOmegaSSTBase.C:598-622)
    if (c.anyCopiedK)
    {
        copiedKMask_.copyFrom(c.copiedK);
        in_.copiedKMask = &copiedKMask_;
        in_.copiedKSource = &nutBIn_;
    }
    // kLowReWallFunction on k, set in the k equation's construction from k's cells and nu(patchi) = mu_b/rho_b
    // (kLowReWallFunctionFvPatchScalarField.C:138-197; in_.nuBndFace, fill())
    if (c.anyKLowRe)
    {
        kLowReMask_.copyFrom(c.kLowReMask);
        kLowReCo_.copyFrom(c.kLowReCo);
        kLowReY_.copyFrom(c.kLowReY);
        in_.kLowReMask = &kLowReMask_;
        in_.kLowReCo = &kLowReCo_;
        in_.kLowReY = &kLowReY_;
    }
    // atmOmegaWallFunction: each wall face's z0 into the wall data the omega wall treatment reads. CONTROL
    // BRAE_CONTROL_ATM_WALL_SMOOTH=1: no z0, so the smooth wall function runs there -- deliberately wrong (the variable
    // DeviceSimpleSolver and interFoam read)
    if (!c.atmOmegaZ0.empty())
    {
        static const bool atmSmooth = std::getenv("BRAE_CONTROL_ATM_WALL_SMOOTH") != nullptr;
        if (atmSmooth)
        {
            std::printf("  *** CONTROL MODE: the atmospheric wall functions run without z0. This run is deliberately "
                        "wrong. ***\n");
        }
        fillAtmWallZ0(wall_, patches, c.wfPatch, atmSmooth ? std::vector<std::vector<scalar>>{} : c.atmOmegaZ0);
        atmWallZ0Slots_ = atmSmooth ? std::vector<AtmZ0Slot>{} : atmWallZ0Slots(patches, c.wfPatch, c.atmOmegaZ0Time);
    }
    // each omega wall's blender onto the wall data the omega wall treatment reads per face (fillWallBlend,
    // omegaWallFunctionFvPatchScalarField.C:236-342)
    {
        std::vector<WallBlender> blenders;
        std::vector<char> lowRes;
        wallBlendLists(c.omega, true, blenders, lowRes);
        fillWallBlend(wall_, patches, c.wfPatch, true, blenders, lowRes);
    }
    // ...and each omega wall's own Cmu, kappa, E and beta1 (omegaWallFunctionFvPatchScalarField.C:191-193, :408; the atm one
    // through that base), per wall face: the omega wall treatment took the model's kappa and E (from kOmegaSSTCoeffs, which
    // OpenFOAM never reads there), Cmu 0.09 and the model's beta1 on every wall. See tests/bc_rows/rows_wfcoeff.py
    {
        std::vector<scalar> cmu;
        std::vector<scalar> kappa;
        std::vector<scalar> E;
        std::vector<scalar> beta1;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const WallFunctionCoeffs& wc = c.omega.boundary[pi]->wallCoeffs();
            cmu.push_back(wc.Cmu);
            kappa.push_back(wc.kappa);
            E.push_back(wc.E);
            beta1.push_back(wc.beta1);
        }
        fillEpsilonWallCoeffs(wall_, patches, c.wfPatch, cmu, kappa, E, beta1);
    }
    // extrapolatedCalculated and nutTabulatedWallFunction on nut (correctNutPatches)
    if (c.anyNutExtrap || c.anyNutTab)
    {
        std::vector<label> post(c.nutExtrap.size(), 0);
        bool anyPost = false;
        for (std::size_t k = 0; k < post.size(); ++k)
        {
            post[k] = ((c.nutExtrap[k] || c.nutTab[k]) && c.alphatMask[k]) ? 1 : 0;
            anyPost = anyPost || post[k];
        }
        if (anyPost)
        {
            nutPostAlphat_.copyFrom(post);
        }
    }
    if (c.anyNutExtrap)
    {
        nutExtrap_.copyFrom(c.nutExtrap);
    }
    if (c.anyAlphatThermal)
    {
        alphatThermal_.copyFrom(c.alphatThermal);
        alphatJay_.copyFrom(c.alphatJay);
        alphatConvL_.copyFrom(c.alphatConvL);
    }
    if (c.anyNutTab)
    {
        nutTab_.copyFrom(c.nutTab);
        nutTableData_.copyFrom(c.nutTableData);
    }
    f1One_.copyFrom(c.f1One);
    nutCalc_.copyFrom(c.nutCalc);
    nutKind_.copyFrom(c.nutKind);
    if (c.anyAtmNutk)
    {
        atmZ0_.copyFrom(c.atmZ0);
        atmBoundNut_.copyFrom(c.atmBoundNut);
    }
    atmNutkZ0Slots_ = c.atmNutkZ0Slots;
    nutLawZ0Slots_ = c.nutLawZ0Slots;
    if (c.anyNutLaw)
    {
        nutLaw_.copyFrom(c.nutLaw);
    }
    if (c.anyNutBlend)
    {
        nutBlend_.copyFrom(c.nutBlend);
        nutBlendN_.copyFrom(c.nutBlendN);
    }
    if (c.anyRough)
    {
        roughKs_.copyFrom(c.roughKs);
        roughCs_.copyFrom(c.roughCs);
        roughCmu25_.copyFrom(c.roughCmu25);
    }
    alphatMask_.copyFrom(c.alphatMask);
    yCell_.copyFrom(c.yCell);
    yBnd_.copyFrom(c.yBnd);
    nutCmu25_.copyFrom(c.nutCmu25);
    nutKappa_.copyFrom(c.nutKappa);
    nutE_.copyFrom(c.nutE);
    nutYplLam_.copyFrom(c.nutYplLam);
    alphatPrt_.copyFrom(c.alphatPrt);
    constraint_.copyFrom(c.constraintFace);
    bCell_.copyFrom(c.bCell);
    // wall-face order -> boundary face, as buildDeviceWallData decided it
    if (wall_.wfBnd.size()) wfBnd_.copyFrom(wall_.wfBnd.host());

    // the parts of the closure's input fixed for the run
    in_.co = c.co;
    in_.Prt = c.Prt;
    in_.boundedK = in_.boundedOmega = c.kDiv.bounded;
    in_.limitedLinear = c.kDiv.limitedLinear;
    in_.limiterCoeff = c.kDiv.limiterCoeff;
    in_.linearUpwind = c.kDiv.linearUpwind;
    // the gradient each equation's linearUpwind names, its cellLimited coefficient (compressibleRAS_cpp.cu divScheme):
    // left at 0 the correction ran on an unlimited Gauss gradient whatever the entry said
    in_.luGradK = c.kDiv.luGradK;
    omegaDiv_.bounded = c.omegaDiv.bounded;
    omegaDiv_.limitedLinear = c.omegaDiv.limitedLinear;
    omegaDiv_.limiterCoeff = c.omegaDiv.limiterCoeff;
    omegaDiv_.linearUpwind = c.omegaDiv.linearUpwind;
    omegaDiv_.luGradK = c.omegaDiv.luGradK;
    // kOmegaSSTBase::correct's omegaEqn.relax() and kEqn.relax() (kOmegaSSTBase.C:590, :616), never read before: the
    // closure's solveScalarEqn applies fvMatrix::relax(alpha) where the case names a factor (Case::relaxK)
    in_.relaxEquationK = c.relaxK;
    in_.relaxK = c.relaxKFactor;
    in_.relaxEquationOmega = c.relaxOmega;
    in_.relaxOmega = c.relaxOmegaFactor;
    in_.omegaDiv = &omegaDiv_;
    in_.omegaGrad = &omegaGrad_;
    in_.correctedLaplacian = c.correctedLaplacian;
    in_.tol = c.kSolve.tol;
    in_.relTol = c.kSolve.relTol;
    in_.maxIter = c.kSolve.maxIter;
    in_.minIter = c.kSolve.minIter;
    in_.gsK = in_.gsOmega = true;
    in_.gsSymmetric = c.kSolve.symmetric;
    in_.nSweepsKE = c.kSolve.nSweeps;
    svOmega_.tol = c.omegaSolve.tol;
    svOmega_.relTol = c.omegaSolve.relTol;
    svOmega_.maxIter = c.omegaSolve.maxIter;
    svOmega_.minIter = c.omegaSolve.minIter;
    svOmega_.nSweeps = c.omegaSolve.nSweeps;
    svOmega_.gsSymmetric = c.omegaSolve.symmetric;
    in_.omegaSolve = &svOmega_;
    in_.wfBndMask = &wfMask_;
    in_.wallYBndFace = &yBnd_;
    in_.omegaManipMask = omegaFivMask_.size() ? &omegaFivMask_ : nullptr;
    in_.f1OneMask = &f1One_;
    in_.nutCalcMask = &nutCalc_;
    in_.nutWfKindBnd = &nutKind_;
    in_.nutWfAtmZ0Bnd = c.anyAtmNutk ? &atmZ0_ : nullptr;
    in_.nutWfAtmBoundNutBnd = c.anyAtmNutk ? &atmBoundNut_ : nullptr;
    in_.nutWfLawBnd = c.anyNutLaw ? &nutLaw_ : nullptr;
    in_.nutWfBlendBnd = c.anyNutBlend ? &nutBlend_ : nullptr;
    in_.nutWfBlendNBnd = c.anyNutBlend ? &nutBlendN_ : nullptr;
    in_.nutWfKsBnd = c.anyRough ? &roughKs_ : nullptr;
    in_.nutWfCsBnd = c.anyRough ? &roughCs_ : nullptr;
    in_.nutWfRoughCmu25Bnd = c.anyRough ? &roughCmu25_ : nullptr;
    in_.nutWfCmu25Bnd = &nutCmu25_;
    in_.nutWfKappaBnd = &nutKappa_;
    in_.nutWfEBnd = &nutE_;
    in_.nutWfYplLamBnd = &nutYplLam_;
    in_.alphatWallMask = &alphatMask_;
    in_.alphatPrtFace = &alphatPrt_;
    in_.yCell = &yCell_;
}

void KOmegaSST::fill(const Flow& f)
{
    in_.phiInt = f.phiInt;
    in_.phiBnd = f.phiBnd;
    // phi() = phi/fvc::interpolate(rho): the internal faces by the linear interpolate, the patches by rho's own patch
    // values (the interpolate's boundary is the field's)
    // (validate() has no flux yet: correctNut reads none)
    if (f.phiInt && dm_.nInternalFaces)
    {
        deviceInterpolate(dm_, *f.rho, rhoF_);
        if (f.controlPhiUndivided) deviceCopy(phiByRhoI_, *f.phiInt);
        else deviceDivide(phiByRhoI_, *f.phiInt, rhoF_);
    }
    if (f.phiBnd && nB_)
    {
        if (f.controlPhiUndivided) deviceCopy(phiByRhoB_, *f.phiBnd);
        else deviceDivide(phiByRhoB_, *f.phiBnd, *f.rhoB);
    }
    in_.phiByRhoInt = &phiByRhoI_;
    in_.phiByRhoBnd = &phiByRhoB_;
    in_.rhoCell = f.rho;
    in_.rhoBndFace = f.rhoB;
    in_.rhoOldCell = f.rhoOld;
    in_.rDeltaT = f.rDeltaT;
    in_.rDeltaTCells = f.rDeltaTCells;
    // nu() = mu/rho, cells, patch faces, wall faces
    nuC_.resize(nC_);
    nuKernel<<<blocksFor(nC_), kTPB>>>(nC_, f.mu->data(), f.rho->data(), nuC_.data());
    if (nB_)
    {
        nuB_.resize(nB_);
        nuKernel<<<blocksFor(nB_), kTPB>>>(nB_, f.muB->data(), f.rhoB->data(), nuB_.data());
    }
    cudaCheck(cudaGetLastError(), "compressible RAS: nu");
    in_.nuCell = &nuC_;
    in_.nuBndFace = &nuB_;
    const int nW = static_cast<int>(wfBnd_.size());
    if (nW > 0)
    {
        deviceGatherWallNu(wfBnd_, nuB_, nuW_);
        in_.nuWallFace = &nuW_;
    }
    // the wall nut as the call is entered (the wall functions' G0 reads it; correct() overwrites nutB)
    if (nB_) deviceCopy(nutBIn_, nutB_);
    in_.nutBndFace = &nutBIn_;
    if (nW > 0)
    {
        deviceGatherWallNu(wfBnd_, nutBIn_, nutWIn_);
        in_.nutWallFace = &nutWIn_;
    }
    in_.Ux = f.Ux;
    in_.Uy = f.Uy;
    in_.Uz = f.Uz;
}

void KOmegaSST::validate(const Flow& f, const DeviceVectorBoundary& dbU)
{
    fill(f);
    // correctNut() = correctNut(2*magSqr(symm(fvc::grad(U)))) (kOmegaSSTBase.C)
    // ...its grad(U) on U's stored patch values (gaussGrad.C:100), which an initABL-false atmBoundaryLayerInletVelocity
    // keeps at its file value until :232's U.correctBoundaryConditions()
    DeviceBuffer<scalar> gradU, S2;
    const DeviceBuffer<scalar>* ub[3] = {f.UxB, f.UyB, f.UzB};
    const bool stored = f.UxB && f.UyB && f.UzB && !validateGradUEvaluated();
    deviceGradU(dm_, dbU, *f.Ux, *f.Uy, *f.Uz, gradU, nullptr, nullptr, stored ? ub : nullptr);
    deviceS2(gradU, nC_, S2);
    gpu::kOmegaSSTRAS::correctNut(k_, omega_, nut_, nutB_, &alphat_, &alphatB_, S2, gradU, dm_, dbU, dbK_, dbOmega_, in_);
    correctNutPatches(dbU);
    thermalAlphatPatches(f, dbU);
    constrainPatches();
}

void KOmegaSST::muEff(const DeviceBuffer<scalar>& rho, const DeviceBuffer<scalar>& rhoB, const DeviceBuffer<scalar>& mu,
                      const DeviceBuffer<scalar>& muB, DeviceBuffer<scalar>& muEffC, DeviceBuffer<scalar>& muEffB) const
{
    muEffC.resize(nC_);
    muEffKernel<<<blocksFor(nC_), kTPB>>>(nC_, rho.data(), nut_.data(), mu.data(), muEffC.data());
    if (nB_)
    {
        muEffB.resize(nB_);
        muEffKernel<<<blocksFor(nB_), kTPB>>>(nB_, rhoB.data(), nutB_.data(), muB.data(), muEffB.data());
    }
    cudaCheck(cudaGetLastError(), "compressible RAS: muEff");
}

void KOmegaSST::correct(const Flow& f, const DeviceVectorBoundary& dbU)
{
    // a z0 table of time at the step's time, before the wall update and correctNut read it
    // (atmOmegaWallFunctionFvPatchScalarField.C:66-67, atmNutkWallFunctionFvPatchScalarField.C:71-72)
    if (!atmWallZ0Slots_.empty() || !atmNutkZ0Slots_.empty() || !nutLawZ0Slots_.empty())
    {
        if (std::isnan(f.time))
        {
            throw std::runtime_error("brae: compressibleRAS: a z0 table of time needs the step's time, which the caller did "
                                     "not supply.");
        }
        deviceApplyAtmZ0(wall_.wfAtmZ0, atmWallZ0Slots_, f.time);
        deviceApplyAtmZ0(atmZ0_, atmNutkZ0Slots_, f.time);
        deviceApplyAtmZ0(nutLaw_, nutLawZ0Slots_, f.time);
    }
    fill(f);
    gpu::kOmegaSSTRAS::correct(k_, omega_, nut_, nutB_, &alphat_, &alphatB_, res_, dm_, dbU, dbK_, dbOmega_, wall_, in_);
    correctNutPatches(dbU);
    thermalAlphatPatches(f, dbU);
    constrainPatches();
}

void KOmegaSST::kB(DeviceBuffer<scalar>& out) const { deviceBCValue(dbK_, k_, out); }
void KOmegaSST::omegaB(DeviceBuffer<scalar>& out) const { deviceBCValue(dbOmega_, omega_, out); }

} // namespace compressibleRAS
} // namespace gpu
} // namespace brae
