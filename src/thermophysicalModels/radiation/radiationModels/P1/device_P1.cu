#include "device_P1.cuh"

#include "device_blas.cuh"
#include "device_ldu.cuh"
#include "liquid_thermo.cuh"
#include "patch_entry_lookup.cuh"

#include <stdexcept>

namespace brae {
namespace radiation {

namespace {

constexpr int kTPB = 256;

int blocksOf(int n)
{
    return (n + kTPB - 1)/kTPB;
}

// MarshakRadiation::updateCoeffs and MarshakRadiationFixedTemperature::updateCoeffs (MarshakRadiationFvPatchScalarField.C:
// 121-165, MarshakRadiationFixedTemperatureFvPatchScalarField.C:136-170): refValue = 4 sigma pow4(T), valueFraction =
// 1/(1 + gamma deltaCoeffs/Ep), refGrad 0. The same expressions as updateMarshakCoeffs (radiationP1_cpp.cu).
__global__ void marshakK(
    int nB,
    const label* __restrict__ kind,
    const scalar* __restrict__ Tb,
    const scalar* __restrict__ Trad,
    const scalar* __restrict__ dcB,
    const scalar* __restrict__ Ep,
    scalar gamma,
    scalar fourSigma,
    scalar* __restrict__ refValue,
    scalar* __restrict__ valueFraction)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nB)
    {
        return;
    }
    const label k = kind[i];
    if (k != DeviceP1::faceMarshak && k != DeviceP1::faceMarshakFixedTemperature)
    {
        return;
    }
    const scalar Tp = (k == DeviceP1::faceMarshak) ? Tb[i] : Trad[i];
    const scalar T2 = Tp*Tp;
    refValue[i] = fourSigma*(T2*T2);
    valueFraction[i] = 1.0/(1.0 + gamma*dcB[i]/Ep[i]);
}

// fvmLaplacianUncorrected's off-diagonal (gaussLaplacianScheme.C:48-85): upper = deltaCoeffs*gammaMagSf, gammaMagSf the
// interpolate of a uniform gammaRad (lambda*(g - g) + g = g exactly) times magSf
__global__ void upperK(
    int nIf,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ magSf,
    scalar gamma,
    scalar* __restrict__ upper)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf)
    {
        return;
    }
    const scalar gammaMagSf = gamma*magSf[f];
    upper[f] = dc[f]*gammaMagSf;
}

// the corrected laplacian's face flux gammaMagSf*(nonOrthCorrectionVectors & linear dotInterpolate(grad(G)))
// (correctedSnGrad.C:52-66, surfaceInterpolationScheme.C:270), as assembleGEqn forms it
__global__ void corrFluxK(
    int nIf,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    scalar gamma,
    scalar* __restrict__ flux)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf)
    {
        return;
    }
    const label P = own[f];
    const label N = nei[f];
    const scalar fx = w[f]*(gx[P] - gx[N]) + gx[N];
    const scalar fy = w[f]*(gy[P] - gy[N]) + gy[N];
    const scalar fz = w[f]*(gz[P] - gz[N]) + gz[N];
    const scalar corr = cvx[f]*fx + cvy[f]*fy + cvz[f]*fz;
    const scalar gammaMagSf = gamma*magSf[f];
    flux[f] = gammaMagSf*corr;
}

// the G equation's diagonal and source per cell, in OpenFOAM's order: negSumDiag over the cell's faces in face order
// (lduMatrix::negSumDiag); the correction's -V*div (gaussLaplacianSchemes.C); -fvm::Sp(a, G)'s -V*a; == rhs's +V*rhs
// (P1.C:224-231); then the solve's addBoundaryDiag and addBoundarySource in patch order (fvMatrixSolve.C), with the
// laplacian's internalCoeffs = pGamma*gradientInternalCoeffs and boundaryCoeffs = -pGamma*gradientBoundaryCoeffs
// (gaussLaplacianScheme.C:72-82): fixedValue -deltaCoeffs and deltaCoeffs*value, mixed -valueFraction*deltaCoeffs and
// valueFraction*deltaCoeffs*refValue + (1 - valueFraction)*refGrad (mixedFvPatchField.C), refGrad 0
__global__ void diagSourceK(
    int nC,
    const label* __restrict__ ownerStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const scalar* __restrict__ upper,
    const label* __restrict__ bndCellStart,
    const label* __restrict__ bndPerm,
    const label* __restrict__ bndGFace,
    const scalar* __restrict__ magSfAll,
    const label* __restrict__ kind,
    const scalar* __restrict__ dcB,
    const scalar* __restrict__ refValue,
    const scalar* __restrict__ valueFraction,
    const scalar* __restrict__ Gb,
    const scalar* __restrict__ V,
    const scalar* __restrict__ T,
    const scalar* __restrict__ corrDiv,
    scalar gamma,
    scalar a,
    scalar e,
    scalar E,
    scalar sigma,
    scalar* __restrict__ diag,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC)
    {
        return;
    }
    scalar d = 0;
    int fo = ownerStart[c];
    const int foEnd = ownerStart[c + 1];
    int kn = losortStart[c];
    const int knEnd = losortStart[c + 1];
    while (fo < foEnd || kn < knEnd)
    {
        if ((kn >= knEnd) || (fo < foEnd && fo < losort[kn]))
        {
            d -= upper[fo];
            ++fo;
        }
        else
        {
            d -= upper[losort[kn]];
            ++kn;
        }
    }
    scalar s = 0;
    if (corrDiv)
    {
        s -= V[c]*corrDiv[c];
    }
    d -= V[c]*a;
    const scalar T2 = T[c]*T[c];
    const scalar rhs = (-4.0)*((e*sigma)*(T2*T2)) - E;
    s += V[c]*rhs;
    for (int j = bndCellStart[c]; j < bndCellStart[c + 1]; ++j)
    {
        const label i = bndPerm[j];
        const label k = kind[i];
        if (k == DeviceP1::faceSkip || k == DeviceP1::faceZeroGradient)
        {
            continue;
        }
        const scalar pGamma = gamma*magSfAll[bndGFace[i]];
        scalar gIC = 0;
        scalar gBC = 0;
        if (k == DeviceP1::faceFixedValue)
        {
            gIC = -dcB[i];
            gBC = dcB[i]*Gb[i];
        }
        else
        {
            const scalar vf = valueFraction[i];
            gIC = -(vf*dcB[i]);
            gBC = (vf*dcB[i])*refValue[i] + (1.0 - vf)*scalar(0);
        }
        d += pGamma*gIC;
        s += (-pGamma)*gBC;
    }
    diag[c] = d;
    source[c] = s;
}

// G.correctBoundaryConditions() after the solve, then qr_b = -gamma_b*snGrad(G)_b on every uncoupled patch (P1.C:234-246):
// fixedValue keeps its value, snGrad deltaCoeffs*(G_b - G_c); zeroGradient G_b = G_c, snGrad 0; mixed G_b =
// lerp(G_c + refGrad/deltaCoeffs, refValue, valueFraction) and snGrad lerp(refGrad, (refValue - G_c)*deltaCoeffs,
// valueFraction) (mixedFvPatchField.C:221-263, lerp(a, b, t) = (1 - t)*a + t*b)
__global__ void evaluateK(
    int nB,
    const label* __restrict__ kind,
    const label* __restrict__ bndCell,
    const scalar* __restrict__ G,
    const scalar* __restrict__ dcB,
    const scalar* __restrict__ refValue,
    const scalar* __restrict__ valueFraction,
    scalar gamma,
    scalar* __restrict__ Gb,
    scalar* __restrict__ qrB)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nB)
    {
        return;
    }
    const label k = kind[i];
    if (k == DeviceP1::faceSkip)
    {
        return;
    }
    const scalar Gc = G[bndCell[i]];
    scalar sn = 0;
    if (k == DeviceP1::faceZeroGradient)
    {
        Gb[i] = Gc;
    }
    else if (k == DeviceP1::faceFixedValue)
    {
        sn = dcB[i]*(Gb[i] - Gc);
    }
    else
    {
        const scalar vf = valueFraction[i];
        const scalar ref = refValue[i];
        Gb[i] = (1.0 - vf)*(Gc + scalar(0)/dcB[i]) + vf*ref;
        sn = (1.0 - vf)*scalar(0) + vf*((ref - Gc)*dcB[i]);
    }
    qrB[i] = (-gamma)*sn;
}

// the EEqn minus Sh (radiationModel.C:247-262), as radiation::Sh (radiationP1_cpp.cu) forms Sh
__global__ void subtractShK(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ T,
    const scalar* __restrict__ he,
    const scalar* __restrict__ p,
    const scalar* __restrict__ G,
    ThermoCoeffs thermo,
    scalar Rp,
    scalar a,
    scalar E,
    scalar* __restrict__ diag,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC)
    {
        return;
    }
    const scalar Tc = T[c];
    const scalar T3 = Tc*(Tc*Tc);
    const scalar Cpv = thermoCpvOf(p[c], Tc, thermo);
    const scalar sp = ((4.0*Rp)*T3)/Cpv;
    const scalar ShDiag = -(V[c]*sp);
    const scalar ru = a*G[c] - E;
    const scalar explicitPart = (Rp*T3)*(Tc - (4.0*he[c])/Cpv);
    scalar ShSource = -(V[c]*ru);
    ShSource += V[c]*explicitPart;
    diag[c] -= ShDiag;
    source[c] -= ShSource;
}

} // namespace

DeviceP1::DeviceP1(
    const P1Model& host,
    const FieldData<scalar>& Gfd,
    const PrimitiveMesh& m,
    const std::vector<FvPatch>& patches,
    const DeviceMesh& dm)
{
    nC_ = dm.nCells;
    nIf_ = dm.nInternalFaces;
    nB_ = dm.nBndFaces;
    solverFreq_ = host.props.solverFreq;
    firstIter_ = host.firstIter;
    aValue_ = scalar(0) + host.props.absorptivity;
    eValue_ = scalar(0) + host.props.emissivity;
    EValue_ = scalar(0) + host.props.E;
    sigmaEff_ = host.props.constantScatter ? host.props.scatterSigma*(3.0 - host.props.scatterC) : scalar(0);
    // gammaRad = 1.0/(3.0*a_ + sigmaEff + a0), a0 = ROOTVSMALL (P1.C:215-222)
    gamma_ = 1.0/((3.0*aValue_ + sigmaEff_) + 1.0e-150);
    sigma_ = stefanBoltzmann();
    numerics_ = host.numerics;
    if (numerics_.solver != "PCG" || numerics_.preconditioner != "DIC")
    {
        throw std::runtime_error("brae: solvers/G names `" + numerics_.solver
                                 + (numerics_.solver == "smoothSolver" ? " " + numerics_.smoother : std::string())
                                 + "`; rhoSimpleFoam's device P1 solves G with PCG and DIC (deviceDICPCG), the solver "
                                   "of every stock P1 case. Refused.");
    }
    if (static_cast<int>(m.nCells()) != nC_)
    {
        throw std::runtime_error("brae: the device P1's mesh and the host model's differ in cells.");
    }
    std::vector<label> kind;
    std::vector<scalar> dcB;
    std::vector<scalar> Ep;
    std::vector<scalar> Trad;
    std::vector<scalar> Gb;
    std::vector<scalar> qrB;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        if (p.coupled)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is coupled; rhoSimpleFoam's P1 solves G on uncoupled "
                                     "patches only. Refused.");
        }
        const std::size_t n = static_cast<std::size_t>(p.size);
        const std::vector<scalar>& value = host.G.boundary[pi]->value();
        const std::vector<scalar>& qrValue = host.qrBoundary[pi];
        label k = faceSkip;
        scalar EpPatch = 1;
        if (p.type == "empty")
        {
            k = faceSkip;
        }
        else
        {
            const PatchFieldData<scalar>* e = findPatchEntry(Gfd.boundary, p);
            const std::string type = e ? e->type : std::string();
            if (type == "MarshakRadiation" || type == "MarshakRadiationFixedTemperature")
            {
                k = (type == "MarshakRadiation") ? faceMarshak : faceMarshakFixedTemperature;
                // Ep = emissivity/(2.0*(scalar(2) - emissivity)) (MarshakRadiationFvPatchScalarField.C:150-152), the
                // boundaryRadiationProperties emissivity of the patch (lookup: one scalar)
                const scalar emissivity = boundaryEmissivity(host.boundaryProps, pi, p.name);
                EpPatch = emissivity/(2.0*(scalar(2) - emissivity));
            }
            else if (type == "fixedValue")
            {
                k = faceFixedValue;
            }
            else if (type == "zeroGradient")
            {
                k = faceZeroGradient;
            }
            else
            {
                throw std::runtime_error("brae: G's patch '" + p.name + "' is `" + type + "`; rhoSimpleFoam's device P1 "
                                         "takes MarshakRadiation, MarshakRadiationFixedTemperature, fixedValue and "
                                         "zeroGradient on G. Refused.");
            }
        }
        const std::vector<scalar>* tr = nullptr;
        if (k == faceMarshakFixedTemperature)
        {
            tr = &host.marshak[pi].Trad;
            if (tr->size() != n)
            {
                throw std::runtime_error("brae: G's patch '" + p.name + "': Trad has the wrong size.");
            }
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            kind.push_back(k);
            dcB.push_back(p.deltaCoeffs.size() == n ? p.deltaCoeffs[i] : scalar(1));
            Ep.push_back(EpPatch);
            Trad.push_back(tr ? (*tr)[i] : scalar(0));
            Gb.push_back(value.size() == n ? value[i] : scalar(0));
            qrB.push_back(qrValue.size() == n ? qrValue[i] : scalar(0));
        }
    }
    if (static_cast<int>(kind.size()) != nB_)
    {
        throw std::runtime_error("brae: the device P1's patches give " + std::to_string(kind.size())
                                 + " boundary faces where the device mesh has " + std::to_string(nB_) + ".");
    }
    kind_ = DeviceBuffer<label>(kind);
    dcB_ = DeviceBuffer<scalar>(dcB);
    Ep_ = DeviceBuffer<scalar>(Ep);
    Trad_ = DeviceBuffer<scalar>(Trad);
    Gb_ = DeviceBuffer<scalar>(Gb);
    qrB_ = DeviceBuffer<scalar>(qrB);
    zeroB_ = DeviceBuffer<scalar>(std::vector<scalar>(static_cast<std::size_t>(nB_), scalar(0)));
    refValue_ = DeviceBuffer<scalar>(Gb);
    valueFraction_ = DeviceBuffer<scalar>(std::vector<scalar>(static_cast<std::size_t>(nB_), scalar(1)));
    G_ = DeviceBuffer<scalar>(host.G.internal);
    qrCells_ = host.qr;
    diag_.resize(static_cast<std::size_t>(nC_));
    source_.resize(static_cast<std::size_t>(nC_));
    upper_.resize(static_cast<std::size_t>(nIf_));
    dic_ = buildDeviceDilu(m.owner(), m.neighbour(), m.nCells());
}

bool DeviceP1::correct(
    long timeIndex,
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& T,
    const DeviceBuffer<scalar>& Tb)
{
    if (firstIter_ || (timeIndex % solverFreq_ == 0))
    {
        calculate(dm, T, Tb);
        firstIter_ = false;
        return true;
    }
    return false;
}

void DeviceP1::calculate(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& T,
    const DeviceBuffer<scalar>& Tb)
{
    aNow_ = aValue_;
    calculated_ = true;
    // fvMatrix's constructor updates G's patches first (fvMatrix.C:395-399)
    if (nB_)
    {
        marshakK<<<blocksOf(nB_), kTPB>>>(
            nB_,
            kind_.data(),
            Tb.data(),
            Trad_.data(),
            dcB_.data(),
            Ep_.data(),
            gamma_,
            4.0*sigma_,
            refValue_.data(),
            valueFraction_.data());
        cudaCheck(cudaGetLastError(), "P1 Marshak coefficients");
    }
    // corrected and uncorrected take nonOrthDeltaCoeffs, orthogonal deltaCoeffs (the snGrad scheme's deltaCoeffs)
    upperK<<<blocksOf(nIf_), kTPB>>>(
        nIf_,
        deviceMeshDeltaCoeffs(dm, numerics_.nonOrthCoeffs, "the P1 radiation's G laplacian"),
        dm.magSf.data(),
        gamma_,
        upper_.data());
    cudaCheck(cudaGetLastError(), "P1 laplacian coefficients");
    const scalar* corrDiv = nullptr;
    if (numerics_.corrected)
    {
        // grad(G) on G's patch values as they stand (the last evaluate), as fvc::grad reads them inside the assembly
        deviceGaussGrad(dm, G_, Gb_, gx_, gy_, gz_);
        corrFlux_.resize(static_cast<std::size_t>(nIf_));
        corrFluxK<<<blocksOf(nIf_), kTPB>>>(
            nIf_,
            dm.owner.data(),
            dm.nei.data(),
            dm.w.data(),
            dm.magSf.data(),
            dm.corrVecX.data(),
            dm.corrVecY.data(),
            dm.corrVecZ.data(),
            gx_.data(),
            gy_.data(),
            gz_.data(),
            gamma_,
            corrFlux_.data());
        cudaCheck(cudaGetLastError(), "P1 laplacian correction");
        // the uncorrected patches' correction vectors are zero, so the boundary fluxes are
        deviceDiv(dm, corrFlux_, zeroB_, corrDiv_);
        corrDiv = corrDiv_.data();
    }
    diagSourceK<<<blocksOf(nC_), kTPB>>>(
        nC_,
        dm.ownerStart.data(),
        dm.losort.data(),
        dm.losortStart.data(),
        upper_.data(),
        dm.bndCellStart.data(),
        dm.bndPerm.data(),
        dm.bndGFace.data(),
        dm.magSf.data(),
        kind_.data(),
        dcB_.data(),
        refValue_.data(),
        valueFraction_.data(),
        Gb_.data(),
        dm.V.data(),
        T.data(),
        corrDiv,
        gamma_,
        aValue_,
        eValue_,
        EValue_,
        sigma_,
        diag_.data(),
        source_.data());
    cudaCheck(cudaGetLastError(), "P1 G equation");
    // solve(GEqn) with solvers/G: PCG, DIC (fvMatrixSolve.C, PCG.C); a symmetric matrix, lower is upper
    const DeviceLduView A = deviceLduView(dm, diag_, upper_, upper_);
    const scalar nf = deviceNormFactor(A, G_, source_, deviceOnes(nC_));
    perf_ = deviceDICPCG(A, source_, G_, nf, numerics_.tolerance, numerics_.relTol, numerics_.maxIter,
                         numerics_.minIter, dic_);
    if (nB_)
    {
        evaluateK<<<blocksOf(nB_), kTPB>>>(
            nB_,
            kind_.data(),
            dm.bndCell.data(),
            G_.data(),
            dcB_.data(),
            refValue_.data(),
            valueFraction_.data(),
            gamma_,
            Gb_.data(),
            qrB_.data());
        cudaCheck(cudaGetLastError(), "P1 G patches and qr");
    }
}

void DeviceP1::subtractSh(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& T,
    const DeviceBuffer<scalar>& he,
    const DeviceBuffer<scalar>& p,
    const ThermoCoeffs& thermo,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source) const
{
    // Rp = 4.0*eCont*sigma (P1.C:250-258), Ru = aCont*G - ECont (P1.C:261-269)
    const scalar Rp = (4.0*eValue_)*sigma_;
    subtractShK<<<blocksOf(nC_), kTPB>>>(
        nC_,
        dm.V.data(),
        T.data(),
        he.data(),
        p.data(),
        G_.data(),
        thermo,
        Rp,
        aValue_,
        EValue_,
        diag.data(),
        source.data());
    cudaCheck(cudaGetLastError(), "P1 Sh");
}

std::vector<scalar> DeviceP1::GCells() const
{
    return G_.host();
}

std::vector<scalar> DeviceP1::GPatchValues() const
{
    return Gb_.host();
}

std::vector<scalar> DeviceP1::qrPatchValues() const
{
    return qrB_.host();
}

} // namespace radiation
} // namespace brae
