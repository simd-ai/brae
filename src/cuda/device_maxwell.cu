// Maxwell viscoelastic laminar model -- the device kernels. See device_maxwell.cuh for the equations.
#include "device_maxwell.cuh"
#include "device_divdevreff.cuh"   // deviceBoundaryGradU / deviceTensorDivSource (shared with the stress path)

namespace brae {

namespace {
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// P = twoSymm(sigma & gradU) - nuM*rLambda*twoSymm(gradU).
//
// gradU is packed q = 3i + j = d(U_j)/d(x_i), so as a matrix G[i][j] = gradU[(3i+j)*nC + c] -- the same
// convention the rest of brae uses. (sigma & gradU)_ij = S_ik G_kj, and twoSymm(T) = T + T^T, so
//     P_ij = S_ik G_kj + S_jk G_ki - nuM*rLambda*(G_ij + G_ji)
// which is symmetric, hence six components rather than nine.
__global__
void maxwellPKernel(
    int nC,
    const scalar* __restrict__ sxx, const scalar* __restrict__ sxy, const scalar* __restrict__ sxz,
    const scalar* __restrict__ syy, const scalar* __restrict__ syz, const scalar* __restrict__ szz,
    const scalar* __restrict__ gradU,
    scalar nuM, scalar rLambda,
    scalar* __restrict__ pxx, scalar* __restrict__ pxy, scalar* __restrict__ pxz,
    scalar* __restrict__ pyy, scalar* __restrict__ pyz, scalar* __restrict__ pzz)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar G[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) G[i][j] = gradU[(3*i + j)*nC + c];

    const scalar S[3][3] = {{sxx[c], sxy[c], sxz[c]},
                            {sxy[c], syy[c], syz[c]},
                            {sxz[c], syz[c], szz[c]}};

    scalar SG[3][3];                                   // (sigma & gradU)_ij = S_ik G_kj
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            scalar s = 0;
            for (int k = 0; k < 3; ++k) s += S[i][k]*G[k][j];
            SG[i][j] = s;
        }

    const scalar a = nuM*rLambda;
    auto P = [&](int i, int j) { return SG[i][j] + SG[j][i] - a*(G[i][j] + G[j][i]); };

    pxx[c] = P(0,0);
    pxy[c] = P(0,1);
    pxz[c] = P(0,2);
    pyy[c] = P(1,1);
    pyz[c] = P(1,2);
    pzz[c] = P(2,2);
}

// diag += V*rLambda (fvm::Sp), source += V*P. Same V-weighted convention as every other reaction here.
__global__
void maxwellReactionKernel(int nC, const scalar* __restrict__ V, scalar rLambda,
                           const scalar* __restrict__ P,
                           scalar* __restrict__ diag, scalar* __restrict__ source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    diag[c]   += V[c]*rLambda;
    source[c] += V[c]*P[c];
}

// Expand the six stored components into the packed 9-component layout the tensor-divergence kernel
// takes. Cheap, and it keeps ONE divergence implementation rather than a symmetric copy of it.
__global__
void symmExpandKernel(int n,
                      const scalar* __restrict__ sxx, const scalar* __restrict__ sxy, const scalar* __restrict__ sxz,
                      const scalar* __restrict__ syy, const scalar* __restrict__ syz, const scalar* __restrict__ szz,
                      scalar* __restrict__ T)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T[0*n + i] = sxx[i];  T[1*n + i] = sxy[i];  T[2*n + i] = sxz[i];
    T[3*n + i] = sxy[i];  T[4*n + i] = syy[i];  T[5*n + i] = syz[i];
    T[6*n + i] = sxz[i];  T[7*n + i] = syz[i];  T[8*n + i] = szz[i];
}

__global__
void scaleTensorKernel(int n9, const scalar* __restrict__ in, scalar s, scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n9) out[i] = s*in[i];
}

// OF magSqr(symmTensor): the off-diagonals appear twice in the full tensor, so they count twice.
__global__
void symmMagSqrKernel(int nC,
                      const scalar* __restrict__ sxx, const scalar* __restrict__ sxy, const scalar* __restrict__ sxz,
                      const scalar* __restrict__ syy, const scalar* __restrict__ syz, const scalar* __restrict__ szz,
                      scalar* __restrict__ out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    out[c] = sxx[c]*sxx[c] + syy[c]*syy[c] + szz[c]*szz[c]
           + scalar(2)*(sxy[c]*sxy[c] + sxz[c]*sxz[c] + syz[c]*syz[c]);
}

__global__
void symmTraceKernel(int n,
                     const scalar* __restrict__ sxx,
                     const scalar* __restrict__ syy,
                     const scalar* __restrict__ szz,
                     scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // SymmTensorI.H tr(): xx + yy + zz, in that order
    out[i] = sxx[i] + syy[i] + szz[i];
}

// basicSymmetryFvPatchField::evaluate (basicSymmetryFvPatchField.C:99-116) and symmetryPlaneFvPatchField's
// (symmetryPlaneFvPatchField.C:134-151) on a symmTensor: (iF + transform(I - 2 nn, iF))/2, the cell value averaged
// with its mirror image, in transform.H's expression for a SymmTensor. Per component it is NOT the cell value: on a
// plane of normal y the xy and yz components are zero.
__global__
void symmTensorMirrorKernel(int nB,
                            const label* __restrict__ fc,
                            const label* __restrict__ mask,
                            const scalar* __restrict__ nrm,
                            int nC,
                            const scalar* __restrict__ sxx,
                            const scalar* __restrict__ sxy,
                            const scalar* __restrict__ sxz,
                            const scalar* __restrict__ syy,
                            const scalar* __restrict__ syz,
                            const scalar* __restrict__ szz,
                            scalar* __restrict__ bxx,
                            scalar* __restrict__ bxy,
                            scalar* __restrict__ bxz,
                            scalar* __restrict__ byy,
                            scalar* __restrict__ byz,
                            scalar* __restrict__ bzz)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!mask[bi]) return;
    const int c = fc[bi];
    const scalar nx = nrm[3*bi + 0];
    const scalar ny = nrm[3*bi + 1];
    const scalar nz = nrm[3*bi + 2];
    // I - 2.0*sqr(nHat)
    const scalar txx = scalar(1) - 2.0*(nx*nx);
    const scalar txy = -(2.0*(nx*ny));
    const scalar txz = -(2.0*(nx*nz));
    const scalar tyx = -(2.0*(ny*nx));
    const scalar tyy = scalar(1) - 2.0*(ny*ny);
    const scalar tyz = -(2.0*(ny*nz));
    const scalar tzx = -(2.0*(nz*nx));
    const scalar tzy = -(2.0*(nz*ny));
    const scalar tzz = scalar(1) - 2.0*(nz*nz);
    const scalar Sxx = sxx[c];
    const scalar Sxy = sxy[c];
    const scalar Sxz = sxz[c];
    const scalar Syy = syy[c];
    const scalar Syz = syz[c];
    const scalar Szz = szz[c];
    const scalar ax = txx*Sxx + txy*Sxy + txz*Sxz;
    const scalar ay = txx*Sxy + txy*Syy + txz*Syz;
    const scalar az = txx*Sxz + txy*Syz + txz*Szz;
    const scalar by = tyx*Sxx + tyy*Sxy + tyz*Sxz;
    const scalar bY = tyx*Sxy + tyy*Syy + tyz*Syz;
    const scalar bz = tyx*Sxz + tyy*Syz + tyz*Szz;
    const scalar cx = tzx*Sxx + tzy*Sxy + tzz*Sxz;
    const scalar cy = tzx*Sxy + tzy*Syy + tzz*Syz;
    const scalar cz = tzx*Sxz + tzy*Syz + tzz*Szz;
    const scalar Txx = ax*txx + ay*txy + az*txz;
    const scalar Txy = ax*tyx + ay*tyy + az*tyz;
    const scalar Txz = ax*tzx + ay*tzy + az*tzz;
    const scalar Tyy = by*tyx + bY*tyy + bz*tyz;
    const scalar Tyz = by*tzx + bY*tzy + bz*tzz;
    const scalar Tzz = cx*tzx + cy*tzy + cz*tzz;
    bxx[bi] = (Sxx + Txx)/2.0;
    bxy[bi] = (Sxy + Txy)/2.0;
    bxz[bi] = (Sxz + Txz)/2.0;
    byy[bi] = (Syy + Tyy)/2.0;
    byz[bi] = (Syz + Tyz)/2.0;
    bzz[bi] = (Szz + Tzz)/2.0;
}
} // namespace

void deviceMaxwellP(int nC, const DeviceBuffer<scalar>* sigma, const DeviceBuffer<scalar>& gradU,
                    scalar nuM, scalar rLambda, DeviceBuffer<scalar>* P)
{
    for (int k = 0; k < 6; ++k) P[k].resize(static_cast<std::size_t>(nC));
    maxwellPKernel<<<nBlocks(nC), TPB>>>(nC,
                                         sigma[0].data(), sigma[1].data(), sigma[2].data(),
                                         sigma[3].data(), sigma[4].data(), sigma[5].data(),
                                         gradU.data(), nuM, rLambda,
                                         P[0].data(), P[1].data(), P[2].data(),
                                         P[3].data(), P[4].data(), P[5].data());
    cudaCheck(cudaGetLastError(), "maxwellP");
}

void deviceMaxwellReaction(const DeviceBuffer<scalar>& V, scalar rLambda, const DeviceBuffer<scalar>& Pc,
                           DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source)
{
    const int nC = static_cast<int>(V.size());
    maxwellReactionKernel<<<nBlocks(nC), TPB>>>(nC, V.data(), rLambda, Pc.data(), diag.data(), source.data());
    cudaCheck(cudaGetLastError(), "maxwellReaction");
}

void deviceDivSymmTensor(const DeviceMesh& dm,
                         const DeviceBuffer<scalar>* sigCell, const DeviceBuffer<scalar>* sigBnd,
                         DeviceBuffer<scalar>& outX, DeviceBuffer<scalar>& outY, DeviceBuffer<scalar>& outZ)
{
    const int nC = dm.nCells, nB = dm.nBndFaces;
    DeviceBuffer<scalar> Tc(static_cast<std::size_t>(9)*nC), Tb(static_cast<std::size_t>(9)*nB);
    symmExpandKernel<<<nBlocks(nC), TPB>>>(nC, sigCell[0].data(), sigCell[1].data(), sigCell[2].data(),
                                           sigCell[3].data(), sigCell[4].data(), sigCell[5].data(), Tc.data());
    cudaCheck(cudaGetLastError(), "symmExpand cells");
    if (nB)
    {
        symmExpandKernel<<<nBlocks(nB), TPB>>>(nB, sigBnd[0].data(), sigBnd[1].data(), sigBnd[2].data(),
                                               sigBnd[3].data(), sigBnd[4].data(), sigBnd[5].data(), Tb.data());
        cudaCheck(cudaGetLastError(), "symmExpand boundary");
    }
    deviceTensorDivSource(dm, Tc, Tb, outX, outY, outZ);
}

void deviceDivNuMGradU(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                       const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                       const DeviceBuffer<scalar>& gradU, scalar nuM,
                       DeviceBuffer<scalar>& outX, DeviceBuffer<scalar>& outY, DeviceBuffer<scalar>& outZ)
{
    const int nC = dm.nCells, nB = dm.nBndFaces;
    DeviceBuffer<scalar> gradB;
    deviceBoundaryGradU(dm, dbU, Ux, Uy, Uz, gradU, gradB);
    DeviceBuffer<scalar> Tc(static_cast<std::size_t>(9)*nC), Tb(static_cast<std::size_t>(9)*nB);
    scaleTensorKernel<<<nBlocks(9*nC), TPB>>>(9*nC, gradU.data(), nuM, Tc.data());
    cudaCheck(cudaGetLastError(), "scale nuM gradU cells");
    if (nB)
    {
        scaleTensorKernel<<<nBlocks(9*nB), TPB>>>(9*nB, gradB.data(), nuM, Tb.data());
        cudaCheck(cudaGetLastError(), "scale nuM gradU boundary");
    }
    deviceTensorDivSource(dm, Tc, Tb, outX, outY, outZ);
}

void deviceSymmMagSqr(int nC, const DeviceBuffer<scalar>* sigma, DeviceBuffer<scalar>& out)
{
    out.resize(static_cast<std::size_t>(nC));
    symmMagSqrKernel<<<nBlocks(nC), TPB>>>(nC, sigma[0].data(), sigma[1].data(), sigma[2].data(),
                                           sigma[3].data(), sigma[4].data(), sigma[5].data(), out.data());
    cudaCheck(cudaGetLastError(), "symmMagSqr");
}

void deviceSymmTrace(const DeviceBuffer<scalar>* sigma, DeviceBuffer<scalar>& out)
{
    const int n = static_cast<int>(sigma[0].size());
    out.resize(static_cast<std::size_t>(n));
    if (n == 0) return;
    symmTraceKernel<<<nBlocks(n), TPB>>>(n, sigma[0].data(), sigma[3].data(), sigma[5].data(), out.data());
    cudaCheck(cudaGetLastError(), "symmTrace");
}

void deviceSymmTensorSymmetryValues(const DeviceMesh& dm,
                                    const DeviceBoundary& geom,
                                    const DeviceBuffer<scalar>* sigma,
                                    DeviceBuffer<scalar>* sBnd)
{
    const int nB = dm.nBndFaces;
    if (nB == 0) return;
    if (!geom.gradSymMask.size()) return;   // no symmetry or symmetryPlane patch on this mesh
    symmTensorMirrorKernel<<<nBlocks(nB), TPB>>>(nB,
                                                 dm.bndCell.data(),
                                                 geom.gradSymMask.data(),
                                                 geom.gradSymN.data(),
                                                 dm.nCells,
                                                 sigma[0].data(),
                                                 sigma[1].data(),
                                                 sigma[2].data(),
                                                 sigma[3].data(),
                                                 sigma[4].data(),
                                                 sigma[5].data(),
                                                 sBnd[0].data(),
                                                 sBnd[1].data(),
                                                 sBnd[2].data(),
                                                 sBnd[3].data(),
                                                 sBnd[4].data(),
                                                 sBnd[5].data());
    cudaCheck(cudaGetLastError(), "symmTensor symmetry values");
}

} // namespace brae
