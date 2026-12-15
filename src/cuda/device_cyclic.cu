// cf GPU offload, cyclic (periodic) interface kernels. See device_cyclic.cuh. Both sides of each periodic
// pair are stored with their OWN outward Sf and own flux, so the coupling/continuity are symmetric and
// conservative automatically (the N-side flux = -the O-side flux; the N-side weight = 1 - the O-side weight).
// Sign convention matches device_fvm.cu: off-diagonal ifCoeff is added in Amul as Apsi[own]+=ifCoeff*psi[nbr];
// diag[own] -= ifCoeff (Laplacian) / += max(phi,0) (upwind convection).
#include "device_cyclic.cuh"
#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {
namespace {
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// A scalar's gradient in the neighbour cell, in the owner's frame. OpenFOAM interpolates grad(f) across a coupled face
// from patchNeighbourField() (surfaceInterpolationScheme.C:284-291), and a gradient's patch field on a cyclic is the
// cyclic's own (fvPatchFieldNew.C:57-63), whose patchNeighbourField turns the vector by forwardT
// (cyclicFvPatchField.C). fT is null on a pair that is not rotational.
__device__ __forceinline__ void cyclicNbrGradient(
    const CyclicNbr& nbr,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ fT,
    int n,
    int j,
    scalar& x,
    scalar& y,
    scalar& z)
{
    const scalar a = cyclicNbrValue(nbr, gx, j);
    const scalar b = cyclicNbrValue(nbr, gy, j);
    const scalar c = cyclicNbrValue(nbr, gz, j);
    if (!fT)
    {
        x = a;
        y = b;
        z = c;
        return;
    }
    x = fT[0*n + j]*a + fT[1*n + j]*b + fT[2*n + j]*c;
    y = fT[3*n + j]*a + fT[4*n + j]*b + fT[5*n + j]*c;
    z = fT[6*n + j]*a + fT[7*n + j]*b + fT[8*n + j]*c;
}

// The turn a scalar's neighbour gradient takes across this pair, or null. On the sector translated by a solid-body
// motion (tests/pimple_moving_cyclic_vs_openfoam.sh, tsec), whose transform OpenFOAM recomputes from the fixed
// rotation centre so that the pair's non-orthogonal correction vectors are not zero, brae's p was 1.9e-4 from
// OpenFOAM's with the gradient unturned (Arrhenius 6261614). CONTROL BRAE_CONTROL_ROTATIONAL_PAIR_GRAD_UNROTATED=1:
// unturned everywhere, as before; =transport: unturned only in a transported scalar's laplacian correction
// (deviceCyclicAddLapCorr's scalar form), the pressure's turned.
const scalar* scalarGradientTurn(
    const DeviceCyclic& cyc,
    bool transported = false)
{
    static const char* control = std::getenv("BRAE_CONTROL_ROTATIONAL_PAIR_GRAD_UNROTATED");
    static const bool unturnedAll = control != nullptr && std::string(control) != "transport";
    static const bool unturnedTransported = control != nullptr && std::string(control) == "transport";
    if (!cyc.rotational || unturnedAll || (transported && unturnedTransported))
    {
        return nullptr;
    }
    return cyc.fT.data();
}


__global__
void laplKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    scalar* __restrict__ ifCoeff,
    scalar* __restrict__ diag,
    int addToDiag,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const scalar gf = w[j] * gamma[own[j]] + (1.0 - w[j]) * cyclicNbrValue(nbr, gamma, j);   // gamma interpolated to the face
    const scalar c = gf * dc[j] * magSf[j];
    ifCoeff[j] = c;
    if (addToDiag) atomicAdd(&diag[own[j]], -c);
}


__global__
void convKernel(
    int n,
    const label* __restrict__ own,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ wsch,   // div-scheme face weight; null = upwind (pos0(phi))
    scalar* __restrict__ ifCoeff,
    scalar* __restrict__ diag,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const scalar p = phi[j];
    // Same split as momKernel: the div scheme's weight, upwind when none is given.
    // upwind's weight is OpenFOAM's pos0(phi) -- (phi >= 0), not (phi > 0). The host's coupled branch
    // spells it `(pf >= 0.0)` (fvm.cuh, the fp.coupled branch of fvm::div); the two differ on a face
    // whose flux is exactly zero, where pos0 takes the OWN cell and `>` takes the neighbour's.
    const scalar ws = wsch ? wsch[j] : ((p >= 0.0) ? scalar(1) : scalar(0));
    ifCoeff[j] += p * (1.0 - ws);                       // off-diag += phi*(1-w)
    atomicAdd(&diag[own[j]], p * ws);                   // diag    += phi*w
}


__global__
void momKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ nu,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ wsch,   // div-scheme face weight; null = upwind (pos0(phi))
    scalar* __restrict__ ifCoeff,
    scalar* __restrict__ diag,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const scalar nf = w[j] * nu[own[j]] + (1.0 - w[j]) * cyclicNbrValue(nbr, nu, j);
    const scalar lap = nf * dc[j] * magSf[j];           // diffusion magnitude (>0)
    const scalar p = phi[j];
    // The convective split is the DIV SCHEME's, not always upwind -- see amiMomKernel for the
    // OpenFOAM derivation. wsch == null is upwind (pos0(phi)) and reproduces the previous
    // min(phi,0)/max(phi,0) form exactly.
    // upwind's weight is OpenFOAM's pos0(phi) -- (phi >= 0), not (phi > 0). The host's coupled branch
    // spells it `(pf >= 0.0)` (fvm.cuh, the fp.coupled branch of fvm::div); the two differ on a face
    // whose flux is exactly zero, where pos0 takes the OWN cell and `>` takes the neighbour's.
    const scalar ws = wsch ? wsch[j] : ((p >= 0.0) ? scalar(1) : scalar(0));
    ifCoeff[j] = -lap + p * (1.0 - ws);                 // off-diag: -laplacian + phi*(1-w)
    atomicAdd(&diag[own[j]], lap + p * ws);             // diag: +laplacian + phi*w
}


__global__
void addHKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifCoeff,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ V,
    scalar* __restrict__ H,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    atomicAdd(&H[own[j]], -ifCoeff[j] * cyclicNbrValue(nbr, psi, j) / V[own[j]]);
}


__global__
void offSumKernel(
    int n,
    const label* __restrict__ own,
    const scalar* __restrict__ ifCoeff,
    scalar* __restrict__ sumOff,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    atomicAdd(&sumOff[own[j]], fabs(ifCoeff[j]));
}


__global__
void fluxKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ Hx,
    const scalar* __restrict__ Hy,
    const scalar* __restrict__ Hz,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    scalar* __restrict__ phi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const label o = own[j];
    const scalar wj = w[j], wn = 1.0 - wj;
    const scalar fx = wj * Hx[o] + wn * cyclicNbrValue(nbr, Hx, j), fy = wj * Hy[o] + wn * cyclicNbrValue(nbr, Hy, j), fz = wj * Hz[o] + wn * cyclicNbrValue(nbr, Hz, j);
    phi[j] = fx * Sfx[j] + fy * Sfy[j] + fz * Sfz[j];
}


__global__
void divAddKernel(
    int n,
    const label* __restrict__ own,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ V,
    scalar* __restrict__ div,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    atomicAdd(&div[own[j]], phi[j] / V[own[j]]);   // deviceDiv returns the volume-normalized divergence (Sum phi / V)
}


// fvMatrix::flux() on a coupled face is internalCoeffs*pif - boundaryCoeffs*pnf (fvMatrix.C:1483-1512),
// and the laplacian gives that pair the SAME coefficient (fvm.cuh, the fp.coupled branch), so it reduces
// to ifCoeff*(p_nbr - p_own). Written once here because two callers need it: the corrector, which
// subtracts it from the pair's flux, and the velocity correction, which needs the value itself.
__device__ __forceinline__ scalar cyclicPFlux(
    scalar ifCoeff,
    scalar pNbr,
    scalar pOwn)
{
    return ifCoeff * (pNbr - pOwn);
}

__global__
void fluxCorrKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifCoeff,
    const scalar* __restrict__ jump,        // already signed; null = no jump on this pair
    const scalar* __restrict__ p,
    scalar* __restrict__ phi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const scalar pnf = jump ? (cyclicNbrValue(nbr, p, j) - jump[j]) : cyclicNbrValue(nbr, p, j);
    phi[j] -= cyclicPFlux(ifCoeff[j], pnf, p[own[j]]);   // snGrad(p) flux: -coeff*(pnf - p_own)
}


__global__
void fluxOfPKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifCoeff,
    const scalar* __restrict__ jump,        // already signed; null = no jump on this pair
    const scalar* __restrict__ p,
    scalar* __restrict__ out)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    // fvMatrix::flux() reads patchNeighbourField(), which on a jump cyclic is the cell across LESS
    // the jump (jumpCyclicFvPatchField.C:94-125). Unlike updateInterfaceMatrix there is no "only on
    // the original field" test here: flux() is always the field's own.
    const scalar pnf = jump ? (cyclicNbrValue(nbr, p, j) - jump[j]) : cyclicNbrValue(nbr, p, j);
    out[j] = cyclicPFlux(ifCoeff[j], pnf, p[own[j]]);
}


__global__
void cycTensorDivKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ sigmaC,
    int nC,
    const scalar* __restrict__ fT,
    int rotational,
    scalar* __restrict__ dX,
    scalar* __restrict__ dY,
    scalar* __restrict__ dZ,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const int o = own[j];
    const scalar wf = w[j], sx = Sfx[j], sy = Sfy[j], sz = Sfz[j];
    // neighbour stress tensor; for ROTATIONAL cyclic a rank-2 tensor transforms as sigma' = R*sigma*R^T (NOT the
    // vector rotation) before interpolation to the face, else the cyclic divDevReff injects a spurious stress.
    scalar sn[9];
    for (int q = 0; q < 9; ++q)
        sn[q] = cyclicNbrValue(nbr, sigmaC + q*nC, j);
    if (rotational)
    {
        scalar R[9];
        for (int q = 0; q < 9; ++q)
            R[q] = fT[q*n + j];
        scalar M[9];   // M = R*sigma
        for (int i = 0; i < 3; ++i)
            for (int l = 0; l < 3; ++l)
            {
                scalar s = 0;
                for (int k = 0; k < 3; ++k)
                    s += R[3*i+k]*sn[3*k+l];
                M[3*i+l] = s;
            }
        scalar sr[9];   // sigma' = M*R^T : sr[i][jj] = sum_l M[i][l]*R[jj][l]
        for (int i = 0; i < 3; ++i)
            for (int jj = 0; jj < 3; ++jj)
            {
                scalar s = 0;
                for (int l = 0; l < 3; ++l)
                    s += M[3*i+l]*R[3*jj+l];
                sr[3*i+jj] = s;
            }
        for (int q = 0; q < 9; ++q)
            sn[q] = sr[q];
    }
    scalar d[3];
    for (int jc = 0; jc < 3; ++jc)   // sigma_face = w*sigma[own] + (1-w)*sigma'[nbr]
    {
        const scalar s0 = wf*sigmaC[(0*3+jc)*nC+o] + (1.0-wf)*sn[0*3+jc];
        const scalar s1 = wf*sigmaC[(1*3+jc)*nC+o] + (1.0-wf)*sn[1*3+jc];
        const scalar s2 = wf*sigmaC[(2*3+jc)*nC+o] + (1.0-wf)*sn[2*3+jc];
        d[jc] = sx*s0 + sy*s1 + sz*s2;
    }
    // raw sum (= V*fvc::div), like tensorDivKernel
    atomicAdd(&dX[o], d[0]);
    atomicAdd(&dY[o], d[1]);
    atomicAdd(&dZ[o], d[2]);
}


__global__
void gradAddKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ jump,        // already signed; null = no jump on this pair
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ V,
    scalar* __restrict__ gx,
    scalar* __restrict__ gy,
    scalar* __restrict__ gz,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const label o = own[j];
    // fvc::grad interpolates the patch's own value, and on a jump cyclic the neighbour half of that
    // interpolation is the cell across LESS the jump (jumpCyclicFvPatchField::patchNeighbourField)
    const scalar pnf = jump ? (cyclicNbrValue(nbr, psi, j) - jump[j]) : cyclicNbrValue(nbr, psi, j);
    const scalar fv = (w[j] * psi[o] + (1.0 - w[j]) * pnf) / V[o];
    atomicAdd(&gx[o], Sfx[j] * fv);
    atomicAdd(&gy[o], Sfy[j] * fv);
    atomicAdd(&gz[o], Sfz[j] * fv);
}


// rotational helpers. forwardT packed (3*i+j)*n + face ; (forwardT.v)[i] = sum_k fT[(3i+k)n+j]*v_k
__device__ __forceinline__
void rotNbr(const scalar* fT, int n, int j, scalar vx, scalar vy, scalar vz,
            scalar& rx, scalar& ry, scalar& rz)
{
    rx = fT[(0*3+0)*n+j]*vx + fT[(0*3+1)*n+j]*vy + fT[(0*3+2)*n+j]*vz;
    ry = fT[(1*3+0)*n+j]*vx + fT[(1*3+1)*n+j]*vy + fT[(1*3+2)*n+j]*vz;
    rz = fT[(2*3+0)*n+j]*vx + fT[(2*3+1)*n+j]*vy + fT[(2*3+2)*n+j]*vz;
}


__global__
void scaleImplicitKernel(
    int n,
    const scalar* __restrict__ ifc,
    const scalar* __restrict__ fT,
    scalar* __restrict__ ic0,
    scalar* __restrict__ ic1,
    scalar* __restrict__ ic2)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    ic0[j] = ifc[j] * fT[(0*3+0)*n+j];   // * forwardT[0][0]
    ic1[j] = ifc[j] * fT[(1*3+1)*n+j];   // * forwardT[1][1]
    ic2[j] = ifc[j] * fT[(2*3+2)*n+j];   // * forwardT[2][2]
}


__global__
void fluxRotKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ Hx,
    const scalar* __restrict__ Hy,
    const scalar* __restrict__ Hz,
    const scalar* __restrict__ fT,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    scalar* __restrict__ phi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const label o = own[j];
    const scalar wj = w[j], wn = 1.0 - wj;
    scalar rx, ry, rz;
    rotNbr(fT, n, j, cyclicNbrValue(nbr, Hx, j), cyclicNbrValue(nbr, Hy, j), cyclicNbrValue(nbr, Hz, j), rx, ry, rz);
    const scalar fx = wj*Hx[o] + wn*rx, fy = wj*Hy[o] + wn*ry, fz = wj*Hz[o] + wn*rz;
    phi[j] = fx*Sfx[j] + fy*Sfy[j] + fz*Sfz[j];
}


__global__
void addHRotKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifc,
    const scalar* __restrict__ fT,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ V,
    scalar* __restrict__ Hx,
    scalar* __restrict__ Hy,
    scalar* __restrict__ Hz,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const label o = own[j];
    scalar rx, ry, rz;
    rotNbr(fT, n, j, cyclicNbrValue(nbr, Ux, j), cyclicNbrValue(nbr, Uy, j), cyclicNbrValue(nbr, Uz, j), rx, ry, rz);
    const scalar c = ifc[j] / V[o];
    atomicAdd(&Hx[o], -c*rx);
    atomicAdd(&Hy[o], -c*ry);
    atomicAdd(&Hz[o], -c*rz);
}


__global__
void gradRotKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ fT,
    int comp,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ V,
    scalar* __restrict__ gx,
    scalar* __restrict__ gy,
    scalar* __restrict__ gz,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const label o = own[j];
    scalar rx, ry, rz;
    rotNbr(fT, n, j, cyclicNbrValue(nbr, Ux, j), cyclicNbrValue(nbr, Uy, j), cyclicNbrValue(nbr, Uz, j), rx, ry, rz);
    const scalar uOwn = (comp==0)?Ux[o]:(comp==1)?Uy[o]:Uz[o];
    const scalar uNbrR = (comp==0)?rx:(comp==1)?ry:rz;            // (forwardT.U[nbr])[comp]
    const scalar fv = (w[j]*uOwn + (1.0-w[j])*uNbrR) / V[o];
    atomicAdd(&gx[o], Sfx[j]*fv);
    atomicAdd(&gy[o], Sfy[j]*fv);
    atomicAdd(&gz[o], Sfz[j]*fv);
}


__global__
void deferredRotKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifc,
    const scalar* __restrict__ fT,
    int comp,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    scalar* __restrict__ src,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const label o = own[j];
    scalar rx, ry, rz;
    rotNbr(fT, n, j, cyclicNbrValue(nbr, Ux, j), cyclicNbrValue(nbr, Uy, j), cyclicNbrValue(nbr, Uz, j), rx, ry, rz);
    const scalar uNbrComp = (comp==0)?cyclicNbrValue(nbr, Ux, j):(comp==1)?cyclicNbrValue(nbr, Uy, j):cyclicNbrValue(nbr, Uz, j);
    const scalar diag     = fT[(3*comp+comp)*n+j];               // forwardT[comp][comp]
    const scalar rComp    = (comp==0)?rx:(comp==1)?ry:rz;        // (forwardT.U[nbr])[comp]
    atomicAdd(&src[o], -ifc[j] * (rComp - diag*uNbrComp));       // -ifc*(full - diag) mixing
}


__global__
void addHDiagKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ ifcC,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ V,
    scalar* __restrict__ H,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    atomicAdd(&H[own[j]], -ifcC[j] * cyclicNbrValue(nbr, psi, j) / V[own[j]]);   // diag cyclic off-diag (ifCoeffC[comp])
}
} // namespace


namespace {
__global__
void zeroOnAmiKernel(
    int n,
    const label* __restrict__ isAmi,
    scalar* __restrict__ f)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    if (isAmi[j])
    {
        f[j] = 0;
    }
}
} // namespace

namespace {
__global__
void cycLapCorrFluxKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ jump,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ fT,
    scalar limitCoeff,
    scalar* __restrict__ ffc)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const int o = own[j];
    const scalar wf = w[j];
    const scalar wn = 1.0 - wf;
    scalar gnx;
    scalar gny;
    scalar gnz;
    cyclicNbrGradient(nbr, gx, gy, gz, fT, n, j, gnx, gny, gnz);
    const scalar gfx = wf*gx[o] + wn*gnx;
    const scalar gfy = wf*gy[o] + wn*gny;
    const scalar gfz = wf*gz[o] + wn*gnz;
    scalar corr = cvx[j]*gfx + cvy[j]*gfy + cvz[j]*gfz;
    if (limitCoeff > 0.0 && limitCoeff < 1.0)
    {
        const scalar pnf = jump ? (cyclicNbrValue(nbr, psi, j) - jump[j]) : cyclicNbrValue(nbr, psi, j);
        const scalar orth = dc[j]*(pnf - psi[o]);
        const scalar lim = fmin(limitCoeff*fabs(orth)/((1.0 - limitCoeff)*fabs(corr) + 1e-15), 1.0);
        corr = lim*corr;
    }
    const scalar gammaf = wf*gamma[o] + wn*cyclicNbrValue(nbr, gamma, j);
    ffc[j] = (gammaf*magSf[j])*corr;
}

__global__
void cycLapCorrFluxVecKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ U0,
    const scalar* __restrict__ U1,
    const scalar* __restrict__ U2,
    const scalar* __restrict__ gx0,
    const scalar* __restrict__ gy0,
    const scalar* __restrict__ gz0,
    const scalar* __restrict__ gx1,
    const scalar* __restrict__ gy1,
    const scalar* __restrict__ gz1,
    const scalar* __restrict__ gx2,
    const scalar* __restrict__ gy2,
    const scalar* __restrict__ gz2,
    scalar limitCoeff,
    scalar* __restrict__ ffc0,
    scalar* __restrict__ ffc1,
    scalar* __restrict__ ffc2)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const int o = own[j];
    const scalar wf = w[j];
    const scalar wn = 1.0 - wf;
    const scalar* U[3] = {U0, U1, U2};
    const scalar* gx[3] = {gx0, gx1, gx2};
    const scalar* gy[3] = {gy0, gy1, gy2};
    const scalar* gz[3] = {gz0, gz1, gz2};
    scalar corr[3];
    for (int k = 0; k < 3; ++k)
    {
        const scalar gfx = wf*gx[k][o] + wn*cyclicNbrValue(nbr, gx[k], j);
        const scalar gfy = wf*gy[k][o] + wn*cyclicNbrValue(nbr, gy[k], j);
        const scalar gfz = wf*gz[k][o] + wn*cyclicNbrValue(nbr, gz[k], j);
        corr[k] = cvx[j]*gfx + cvy[j]*gfy + cvz[j]*gfz;
    }
    if (limitCoeff > 0.0 && limitCoeff < 1.0)
    {
        scalar orth[3];
        for (int k = 0; k < 3; ++k)
        {
            orth[k] = dc[j]*(cyclicNbrValue(nbr, U[k], j) - U[k][o]);
        }
        const scalar magOrth = sqrt(orth[0]*orth[0] + orth[1]*orth[1] + orth[2]*orth[2]);
        const scalar magCorr = sqrt(corr[0]*corr[0] + corr[1]*corr[1] + corr[2]*corr[2]);
        const scalar lim = fmin(limitCoeff*magOrth/((1.0 - limitCoeff)*magCorr + 1e-15), 1.0);
        for (int k = 0; k < 3; ++k)
        {
            corr[k] = lim*corr[k];
        }
    }
    const scalar gammaf = wf*gamma[o] + wn*cyclicNbrValue(nbr, gamma, j);
    const scalar gm = gammaf*magSf[j];
    ffc0[j] = gm*corr[0];
    ffc1[j] = gm*corr[1];
    ffc2[j] = gm*corr[2];
}

__global__
void addToOwnerKernel(
    int n,
    const label* __restrict__ own,
    const scalar* __restrict__ f,
    scalar sign,
    scalar* __restrict__ cell,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    atomicAdd(&cell[own[j]], sign*f[j]);
}
__global__
void cycSnGradKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ fT,
    int corrected,
    scalar limitCoeff,
    scalar* __restrict__ out)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    const int o = own[j];
    scalar v = dc[j]*(cyclicNbrValue(nbr, psi, j) - psi[o]);
    if (corrected)
    {
        const scalar wf = w[j];
        const scalar wn = 1.0 - wf;
        scalar gnx;
        scalar gny;
        scalar gnz;
        cyclicNbrGradient(nbr, gx, gy, gz, fT, n, j, gnx, gny, gnz);
        const scalar gfx = wf*gx[o] + wn*gnx;
        const scalar gfy = wf*gy[o] + wn*gny;
        const scalar gfz = wf*gz[o] + wn*gnz;
        scalar corr = cvx[j]*gfx + cvy[j]*gfy + cvz[j]*gfz;
        if (limitCoeff > 0.0 && limitCoeff < 1.0)
        {
            corr *= fmin(limitCoeff*fabs(v)/((1.0 - limitCoeff)*fabs(corr) + 1e-15), 1.0);
        }
        v += corr;
    }
    out[j] = v;
}
} // namespace

void deviceCyclicSnGrad(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    bool                        corrected,
    scalar                      limitCoeff,
    bool                        nonOrthCoeffs,
    DeviceBuffer<scalar>&       out)
{
    out.resize(static_cast<std::size_t>(cyc.n));
    if (cyc.n == 0) return;
    const DeviceBuffer<scalar>& dc = (corrected || nonOrthCoeffs) ? cyc.deltaCoeffs : cyc.orthDeltaCoeffs;
    cycSnGradKernel<<<nBlocks(cyc.n), TPB>>>(
        cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(), dc.data(), cyc.corrVecX.data(),
        cyc.corrVecY.data(), cyc.corrVecZ.data(), psi.data(), corrected ? gx.data() : nullptr,
        corrected ? gy.data() : nullptr, corrected ? gz.data() : nullptr, corrected ? scalarGradientTurn(cyc) : nullptr,
        corrected ? 1 : 0, limitCoeff,
        out.data());
    cudaCheck(cudaGetLastError(), "cyclicSnGrad");
}

void deviceCyclicLapCorrFlux(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& gammaCell,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    scalar                      limitCoeff,
    const DeviceBuffer<scalar>* jump,
    DeviceBuffer<scalar>&       ffcIf)
{
    ffcIf.resize(static_cast<std::size_t>(cyc.n));
    if (cyc.n == 0) return;
    cycLapCorrFluxKernel<<<nBlocks(cyc.n), TPB>>>(
        cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(), cyc.weights.data(), cyc.magSf.data(),
        cyc.deltaCoeffs.data(), cyc.corrVecX.data(), cyc.corrVecY.data(), cyc.corrVecZ.data(),
        psi.data(), (jump && static_cast<int>(jump->size()) == cyc.n) ? jump->data() : nullptr,
        gx.data(), gy.data(), gz.data(), scalarGradientTurn(cyc), limitCoeff, ffcIf.data());
    cudaCheck(cudaGetLastError(), "cyclicLapCorrFlux");
}

void deviceCyclicLapCorrFluxVec(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& gammaCell,
    const DeviceBuffer<scalar>* U[3],
    const DeviceBuffer<scalar>* gx,
    const DeviceBuffer<scalar>* gy,
    const DeviceBuffer<scalar>* gz,
    scalar                      limitCoeff,
    DeviceBuffer<scalar>*       ffcIf)
{
    for (int k = 0; k < 3; ++k)
    {
        ffcIf[k].resize(static_cast<std::size_t>(cyc.n));
    }
    if (cyc.n == 0) return;
    if (cyc.rotational)
    {
        throw std::runtime_error(
            "brae device cyclic: the non-orthogonal correction of a vector across a ROTATIONAL pair "
            "needs the neighbour's gradient rotated, and this form does not rotate it.");
    }
    cycLapCorrFluxVecKernel<<<nBlocks(cyc.n), TPB>>>(
        cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(), cyc.weights.data(), cyc.magSf.data(),
        cyc.deltaCoeffs.data(), cyc.corrVecX.data(), cyc.corrVecY.data(), cyc.corrVecZ.data(),
        U[0]->data(), U[1]->data(), U[2]->data(),
        gx[0].data(), gy[0].data(), gz[0].data(), gx[1].data(), gy[1].data(), gz[1].data(),
        gx[2].data(), gy[2].data(), gz[2].data(), limitCoeff,
        ffcIf[0].data(), ffcIf[1].data(), ffcIf[2].data());
    cudaCheck(cudaGetLastError(), "cyclicLapCorrFluxVec");
}

void deviceCyclicAddToOwner(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& faceField,
    scalar                      sign,
    DeviceBuffer<scalar>&       cell)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        addToOwnerKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), faceField.data(), sign, cell.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicAddToOwner");
}

void deviceCyclicZeroOnAmi(
    const DeviceCyclic& cyc,
    DeviceBuffer<scalar>& faceField)
{
    if (!cyc.stencil || cyc.n == 0) return;
    zeroOnAmiKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.stIsAmi.data(), faceField.data());
    cudaCheck(cudaGetLastError(), "cyclicZeroOnAmi");
}


void deviceCyclicAssembleLaplacian(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& gammaCell,
    DeviceBuffer<scalar>& diag,
    bool addToDiag,
    bool corrected)
{
    if (cyc.n == 0) return;
    // the host's own choice (fvm.cuh:104-113): nonOrthDeltaCoeffs when corrected, deltaCoeffs when not
    const scalar* dc = (corrected || cyc.orthDeltaCoeffs.size() != cyc.deltaCoeffs.size())
                     ? cyc.deltaCoeffs.data() : cyc.orthDeltaCoeffs.data();
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        laplKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(),
            dc, cyc.weights.data(), cyc.magSf.data(), cyc.ifCoeff.data(), diag.data(), addToDiag ? 1 : 0,
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicLapl");
}


void deviceCyclicAddConvection(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& phiIf,
    DeviceBuffer<scalar>& diag,
    const DeviceBuffer<scalar>* wsch)
{
    if (cyc.n == 0) return;
    if (static_cast<label>(phiIf.size()) != cyc.n)
    {
        throw std::runtime_error(
            "brae device cyclic: the pair's upwind convection needs the convecting flux, one value a pair face ("
            + std::to_string(cyc.n) + "); the caller handed " + std::to_string(phiIf.size()) + ".");
    }
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        convKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), phiIf.data(),
            (wsch && (label)wsch->size() == cyc.n) ? wsch->data() : nullptr,
            cyc.ifCoeff.data(), diag.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicConv");
}


void deviceCyclicAssembleMomentum(DeviceCyclic& cyc, const DeviceBuffer<scalar>& nuEffCell, DeviceBuffer<scalar>& diag,
                                  const DeviceBuffer<scalar>* wsch,
                                  bool corrected,
                                  const DeviceBuffer<scalar>* convFlux)
{
    if (cyc.n == 0) return;
    // the diffusion half's own choice, as the laplacian entry point above makes it
    const scalar* dc = (corrected || cyc.orthDeltaCoeffs.size() != cyc.deltaCoeffs.size())
                     ? cyc.deltaCoeffs.data() : cyc.orthDeltaCoeffs.data();
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        momKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), nuEffCell.data(),
            dc, cyc.weights.data(), cyc.magSf.data(),
            (convFlux && static_cast<int>(convFlux->size()) == cyc.n) ? convFlux->data() : cyc.phi.data(),
            (wsch && (label)wsch->size() == cyc.n) ? wsch->data() : nullptr,
            cyc.ifCoeff.data(), diag.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicMom");
}


void deviceCyclicAddH(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& H,
    const DeviceBuffer<scalar>* coeff)
{
    if (cyc.n == 0) return;
    const scalar* c = (coeff && static_cast<int>(coeff->size()) == cyc.n) ? coeff->data()
                                                                         : cyc.ifCoeff.data();
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        addHKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), c,
            psi.data(), V.data(), H.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicAddH");
}


void deviceCyclicOffDiagSum(const DeviceCyclic& cyc, DeviceBuffer<scalar>& sumOff)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        offSumKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.ifCoeff.data(), sumOff.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicOffSum");
}


void deviceCyclicFluxTo(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Hx,
    const DeviceBuffer<scalar>& Hy,
    const DeviceBuffer<scalar>& Hz,
    DeviceBuffer<scalar>& out)
{
    if (cyc.n == 0) { out.resize(0); return; }
    out.resize(static_cast<std::size_t>(cyc.n));
    fluxKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
        Hx.data(), Hy.data(), Hz.data(), cyc.Sfx.data(), cyc.Sfy.data(), cyc.Sfz.data(), out.data());
    cudaCheck(cudaGetLastError(), "cyclicFlux");
}


void deviceCyclicFlux(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Hx,
    const DeviceBuffer<scalar>& Hy,
    const DeviceBuffer<scalar>& Hz)
{
    deviceCyclicFluxTo(cyc, Hx, Hy, Hz, cyc.phi);
}


void deviceCyclicAddDivFlux(const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& phi, const DeviceBuffer<scalar>& V, DeviceBuffer<scalar>& div)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        divAddKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), phi.data(), V.data(), div.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicDiv");
}


void deviceCyclicAddDiv(const DeviceCyclic& cyc, const DeviceBuffer<scalar>& V, DeviceBuffer<scalar>& div)
{
    deviceCyclicAddDivFlux(cyc, cyc.phi, V, div);
}


namespace {
// out = a/b, face by face: the pair's mass flux over its face rho
__global__
void cyclicQuotientKernel(
    int n,
    const scalar* __restrict__ a,
    const scalar* __restrict__ b,
    scalar* __restrict__ out)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    out[j] = a[j] / b[j];
}
}   // namespace


void deviceCyclicAddDivVolumetric(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& rho,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& div)
{
    if (cyc.n == 0) return;
    DeviceBuffer<scalar> rhoF;
    deviceCyclicFaceValue(cyc, rho, rhoF);
    DeviceBuffer<scalar> phiVol;
    phiVol.resize(cyc.n);
    cyclicQuotientKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.phi.data(), rhoF.data(), phiVol.data());
    cudaCheck(cudaGetLastError(), "cyclicDivVolumetric");
    deviceCyclicAddDivFlux(cyc, phiVol, V, div);
}




namespace {
__global__
void cycZeroWallKernel(int n, const label* __restrict__ own, const label* __restrict__ isW, scalar* __restrict__ ifc)
{
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j<n && isW[own[j]]) ifc[j]=0.0;
}
} // namespace


// epsilon setValues: a wall cell's eps is fixed (eps0); zero the cyclic interface off-diagonal for wall-cell owners.
void deviceCyclicZeroWallIfCoeff(DeviceCyclic& cyc, const DeviceBuffer<label>& isWallCell)
{
    if (cyc.n == 0) return;
    cycZeroWallKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), isWallCell.data(), cyc.ifCoeff.data());
    cudaCheck(cudaGetLastError(), "cyclicZeroWall");
}


void deviceCyclicCorrectFlux(DeviceCyclic& cyc, const DeviceBuffer<scalar>& p,
                             const DeviceBuffer<scalar>* jump)
{
    if (cyc.n == 0) return;
    const scalar* j = (jump && static_cast<int>(jump->size()) == cyc.n) ? jump->data() : nullptr;
    fluxCorrKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.ifCoeff.data(),
        j, p.data(), cyc.phi.data());
    cudaCheck(cudaGetLastError(), "cyclicFluxCorr");
}


void deviceCyclicPressureFlux(const DeviceCyclic& cyc, const DeviceBuffer<scalar>& p,
                              DeviceBuffer<scalar>& out,
                              const DeviceBuffer<scalar>* jump)
{
    out.resize(static_cast<std::size_t>(cyc.n));
    if (cyc.n == 0) return;
    const scalar* j = (jump && static_cast<int>(jump->size()) == cyc.n) ? jump->data() : nullptr;
    fluxOfPKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(),
        cyc.ifCoeff.data(), j, p.data(), out.data());
    cudaCheck(cudaGetLastError(), "cyclicPressureFlux");
}


namespace {
// face value of a CELL field on a cyclic face: w*psi[own] + (1-w)*psi[nbr] -- fvc::interpolate on a
// coupled patch, the 1:1 counterpart of deviceAmiFaceValue.
__global__
void cyclicFaceValueKernel(int n, const label* __restrict__ own, CyclicNbr nbr,
                           const scalar* __restrict__ w, const scalar* __restrict__ cell,
                           scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = w[i]*cell[own[i]] + (scalar(1) - w[i])*cyclicNbrValue(nbr, cell, i);
}
}   // namespace

namespace {
// The RAW periodic-neighbour value per cyclic face -- OF's patchNeighbourField(), not a face
// interpolation. cellLimitedGrad needs it to fold the coupled neighbour into a cell's min/max range.
// Rotational: the neighbour vector is rotated by forwardT first, so component `comp` mixes all three.
__global__
void cyclicNbrValueKernel(int n, CyclicNbr nbr, const scalar* __restrict__ cell,
                          const scalar* __restrict__ c0, const scalar* __restrict__ c1,
                          const scalar* __restrict__ c2, const scalar* __restrict__ fT,
                          int rotational, int comp, scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!rotational) { out[i] = cyclicNbrValue(nbr, cell, i); return; }
    out[i] = fT[(3*comp+0)*n + i]*cyclicNbrValue(nbr, c0, i) + fT[(3*comp+1)*n + i]*cyclicNbrValue(nbr, c1, i) + fT[(3*comp+2)*n + i]*cyclicNbrValue(nbr, c2, i);
}
}   // namespace

void deviceCyclicNbrValue(const DeviceCyclic& cyc, const DeviceBuffer<scalar>& cell,
                          const DeviceBuffer<scalar>& c0, const DeviceBuffer<scalar>& c1,
                          const DeviceBuffer<scalar>& c2, int comp, DeviceBuffer<scalar>& out)
{
    out.resize(cyc.n);
    if (cyc.n == 0) return;
    const bool rot = cyc.rotational && c0.size() && c1.size() && c2.size();
    cyclicNbrValueKernel<<<nBlocks(cyc.n),TPB>>>(cyc.n, cyc.nbr(), cell.data(),
        rot ? c0.data() : nullptr, rot ? c1.data() : nullptr, rot ? c2.data() : nullptr,
        cyc.rotational ? cyc.fT.data() : nullptr, cyc.rotational ? 1 : 0, comp, out.data());
    cudaCheck(cudaGetLastError(), "cyclicNbrValue");
}


void deviceCyclicFaceValue(const DeviceCyclic& cyc, const DeviceBuffer<scalar>& cell, DeviceBuffer<scalar>& out)
{
    out.resize(cyc.n);
    if (cyc.n == 0) return;
    cyclicFaceValueKernel<<<nBlocks(cyc.n),TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(),
                                                  cyc.weights.data(), cell.data(), out.data());
    cudaCheck(cudaGetLastError(), "cyclicFaceValue");
}


namespace {
// face value of a CELL vector on a cyclic face: w*U[own] + (1-w)*(forwardT & U[nbr]), fvc::interpolate on a coupled patch,
// whose patchNeighbourField turns the neighbour's vector on a rotational pair (cyclicFvPatchField.C:131-160)
__global__
void cyclicVectorFaceValueKernel(int n, const label* __restrict__ own, CyclicNbr nbr, const scalar* __restrict__ w,
                                 const scalar* __restrict__ c0, const scalar* __restrict__ c1,
                                 const scalar* __restrict__ c2, const scalar* __restrict__ fT,
                                 scalar* __restrict__ o0, scalar* __restrict__ o1, scalar* __restrict__ o2)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar v0 = cyclicNbrValue(nbr, c0, i);
    const scalar v1 = cyclicNbrValue(nbr, c1, i);
    const scalar v2 = cyclicNbrValue(nbr, c2, i);
    const scalar wi = w[i];
    const label o = own[i];
    o0[i] = wi*c0[o] + (scalar(1) - wi)*(fT[0*n + i]*v0 + fT[1*n + i]*v1 + fT[2*n + i]*v2);
    o1[i] = wi*c1[o] + (scalar(1) - wi)*(fT[3*n + i]*v0 + fT[4*n + i]*v1 + fT[5*n + i]*v2);
    o2[i] = wi*c2[o] + (scalar(1) - wi)*(fT[6*n + i]*v0 + fT[7*n + i]*v1 + fT[8*n + i]*v2);
}
}   // namespace


void deviceCyclicVectorFaceValue(const DeviceCyclic& cyc, const DeviceBuffer<scalar>& c0, const DeviceBuffer<scalar>& c1,
                                 const DeviceBuffer<scalar>& c2, DeviceBuffer<scalar>& o0, DeviceBuffer<scalar>& o1,
                                 DeviceBuffer<scalar>& o2)
{
    if (!cyc.rotational)
    {
        deviceCyclicFaceValue(cyc, c0, o0);
        deviceCyclicFaceValue(cyc, c1, o1);
        deviceCyclicFaceValue(cyc, c2, o2);
        return;
    }
    o0.resize(cyc.n);
    o1.resize(cyc.n);
    o2.resize(cyc.n);
    if (cyc.n == 0) return;
    cyclicVectorFaceValueKernel<<<nBlocks(cyc.n),TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
                                                        c0.data(), c1.data(), c2.data(), cyc.fT.data(),
                                                        o0.data(), o1.data(), o2.data());
    cudaCheck(cudaGetLastError(), "cyclicVectorFaceValue");
}


void deviceCyclicAddGrad(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& gx,
    DeviceBuffer<scalar>& gy,
    DeviceBuffer<scalar>& gz,
    const DeviceBuffer<scalar>* jump)
{
    if (cyc.n == 0) return;
    const scalar* j = (jump && static_cast<int>(jump->size()) == cyc.n) ? jump->data() : nullptr;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        gradAddKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
            psi.data(), j, cyc.Sfx.data(), cyc.Sfy.data(), cyc.Sfz.data(), V.data(), gx.data(), gy.data(), gz.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicGrad");
}


void deviceCyclicScaleImplicit(DeviceCyclic& cyc)
{
    if (cyc.n == 0) return;
    scaleImplicitKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ifCoeff.data(), cyc.fT.data(),
        cyc.ifCoeffC[0].data(), cyc.ifCoeffC[1].data(), cyc.ifCoeffC[2].data());
    cudaCheck(cudaGetLastError(), "cyclicScaleImplicit");
}


void deviceCyclicFluxRotTo(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Hx,
    const DeviceBuffer<scalar>& Hy,
    const DeviceBuffer<scalar>& Hz,
    DeviceBuffer<scalar>& out)
{
    if (cyc.n == 0) { out.resize(0); return; }
    out.resize(static_cast<std::size_t>(cyc.n));
    fluxRotKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
        Hx.data(), Hy.data(), Hz.data(), cyc.fT.data(), cyc.Sfx.data(), cyc.Sfy.data(), cyc.Sfz.data(), out.data());
    cudaCheck(cudaGetLastError(), "cyclicFluxRot");
}


void deviceCyclicFluxRot(
    DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Hx,
    const DeviceBuffer<scalar>& Hy,
    const DeviceBuffer<scalar>& Hz)
{
    if (cyc.n == 0) return;
    deviceCyclicFluxRotTo(cyc, Hx, Hy, Hz, cyc.phi);
}


void deviceCyclicAddHRot(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& Hx,
    DeviceBuffer<scalar>& Hy,
    DeviceBuffer<scalar>& Hz)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        addHRotKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.ifCoeff.data(),
            cyc.fT.data(), Ux.data(), Uy.data(), Uz.data(), V.data(), Hx.data(), Hy.data(), Hz.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicAddHRot");
}


void deviceCyclicAddGradRot(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    int comp,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& gx,
    DeviceBuffer<scalar>& gy,
    DeviceBuffer<scalar>& gz)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        gradRotKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
            cyc.fT.data(), comp, Ux.data(), Uy.data(), Uz.data(), cyc.Sfx.data(), cyc.Sfy.data(), cyc.Sfz.data(),
            V.data(), gx.data(), gy.data(), gz.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicGradRot");
}


void deviceCyclicAddDeferredRot(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    int comp,
    DeviceBuffer<scalar>& src)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        deferredRotKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.ifCoeff.data(),
            cyc.fT.data(), comp, Ux.data(), Uy.data(), Uz.data(), src.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicDeferredRot");
}


void deviceCyclicAddHDiag(
    const DeviceCyclic& cyc,
    int comp,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& V,
    DeviceBuffer<scalar>& H)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        addHDiagKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.ifCoeffC[comp].data(),
            psi.data(), V.data(), H.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicAddHDiag");
}


__global__
void cycLinUpwindKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ gx0,
    const scalar* __restrict__ gy0,
    const scalar* __restrict__ gz0,
    const scalar* __restrict__ gx1,
    const scalar* __restrict__ gy1,
    const scalar* __restrict__ gz1,
    const scalar* __restrict__ gx2,
    const scalar* __restrict__ gy2,
    const scalar* __restrict__ gz2,
    const scalar* __restrict__ dox,
    const scalar* __restrict__ doy,
    const scalar* __restrict__ doz,
    const scalar* __restrict__ dnx,
    const scalar* __restrict__ dny,
    const scalar* __restrict__ dnz,
    const scalar* __restrict__ fT,
    int rotational,
    int comp,
    scalar* __restrict__ corr,
    const label* __restrict__ ownerRank,
    int ownerPass,
    const scalar* __restrict__ scale)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const int o = own[j];
    const scalar pf = phi[j];
    scalar lu;
    if (pf >= 0)   // own is upwind: grad(U_comp)[own] . dOwn  (no rotation)
    {
        const scalar* gx = (comp==0)?gx0:(comp==1)?gx1:gx2;
        const scalar* gy = (comp==0)?gy0:(comp==1)?gy1:gy2;
        const scalar* gz = (comp==0)?gz0:(comp==1)?gz1:gz2;
        lu = gx[o]*dox[j] + gy[o]*doy[j] + gz[o]*doz[j];
    }
    else   // nbr is upwind: forwardT . (gradU[nbr] . dNbr), take comp
    {
        const scalar rl0 = cyclicNbrValue(nbr, gx0, j)*dnx[j] + cyclicNbrValue(nbr, gy0, j)*dny[j] + cyclicNbrValue(nbr, gz0, j)*dnz[j];   // grad(U_l)[nbr] . dNbr (nbr frame)
        const scalar rl1 = cyclicNbrValue(nbr, gx1, j)*dnx[j] + cyclicNbrValue(nbr, gy1, j)*dny[j] + cyclicNbrValue(nbr, gz1, j)*dnz[j];
        const scalar rl2 = cyclicNbrValue(nbr, gx2, j)*dnx[j] + cyclicNbrValue(nbr, gy2, j)*dny[j] + cyclicNbrValue(nbr, gz2, j)*dnz[j];
        lu = rotational ? (fT[(3*comp+0)*n+j]*rl0 + fT[(3*comp+1)*n+j]*rl1 + fT[(3*comp+2)*n+j]*rl2)
                        : ((comp==0)?rl0:(comp==1)?rl1:rl2);
    }
    // a blend's share of the correction, face by face (DEShybrid's bf*correction(), DEShybrid.H), applied to the face
    // value before the flux multiplies it, as gaussConvectionScheme forms faceFlux*correction
    const scalar c = scale ? pf * (scale[j] * lu) : pf * lu;
    atomicAdd(&corr[o], c);                             // own is the "+" side (mirrors the internal owner pass)
}


void deviceCyclicAddLinUpwindCorr(
    const DeviceCyclic& cyc,
    int comp,
    const DeviceBuffer<scalar>* gUx,
    const DeviceBuffer<scalar>* gUy,
    const DeviceBuffer<scalar>* gUz,
    DeviceBuffer<scalar>& corr,
    const DeviceBuffer<scalar>* flux,
    const DeviceBuffer<scalar>* faceScale)
{
    if (cyc.n == 0) return;
    if (faceScale && static_cast<int>(faceScale->size()) != cyc.n)
    {
        throw std::logic_error("brae: a cyclic linearUpwind correction's face scale has "
                               + std::to_string(faceScale->size()) + " entries for " + std::to_string(cyc.n)
                               + " faces");
    }
    // THE EQUATION'S OWN FLUX, not the volumetric one this interface happens to carry. interFoam's
    // momentum is div(rhoPhi,U), so its deferred correction is weighted by the SAME rhoPhi the matrix
    // was assembled with (MomentumInput::cycConvFlux); an incompressible driver passes nothing and
    // takes cyc.phi, which is what it assembled with.
    const scalar* f = (flux && static_cast<int>(flux->size()) == cyc.n) ? flux->data()
                                                                       : cyc.phi.data();
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycLinUpwindKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), f,
            gUx[0].data(), gUy[0].data(), gUz[0].data(), gUx[1].data(), gUy[1].data(), gUz[1].data(),
            gUx[2].data(), gUy[2].data(), gUz[2].data(),
            cyc.dOwnX.data(), cyc.dOwnY.data(), cyc.dOwnZ.data(), cyc.dNbrX.data(), cyc.dNbrY.data(), cyc.dNbrZ.data(),
            cyc.rotational ? cyc.fT.data() : nullptr, cyc.rotational ? 1 : 0, comp, corr.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass), faceScale ? faceScale->data() : nullptr);
    }
    cudaCheck(cudaGetLastError(), "cyclicLinUpwind");
}

// SCALAR overload -- see the AMI one. comp = 0, rotation off, one gradient in all three slots.
void deviceCyclicAddLinUpwindCorr(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    DeviceBuffer<scalar>& corr)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycLinUpwindKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.phi.data(),
            gx.data(), gy.data(), gz.data(), gx.data(), gy.data(), gz.data(), gx.data(), gy.data(), gz.data(),
            cyc.dOwnX.data(), cyc.dOwnY.data(), cyc.dOwnZ.data(), cyc.dNbrX.data(), cyc.dNbrY.data(), cyc.dNbrZ.data(),
            nullptr, 0, 0, corr.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass), nullptr);
    }
    cudaCheck(cudaGetLastError(), "cyclicLinUpwindScalar");
}


__global__
void cycLapCorrKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ nu,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ gx0,
    const scalar* __restrict__ gy0,
    const scalar* __restrict__ gz0,
    const scalar* __restrict__ gx1,
    const scalar* __restrict__ gy1,
    const scalar* __restrict__ gz1,
    const scalar* __restrict__ gx2,
    const scalar* __restrict__ gy2,
    const scalar* __restrict__ gz2,
    const scalar* __restrict__ fT,
    int rotational,
    int comp,
    scalar* __restrict__ src,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const int o = own[j];
    const scalar wf = w[j], wn = 1.0 - wf;
    const scalar* gxc = (comp==0)?gx0:(comp==1)?gx1:gx2;
    const scalar* gyc = (comp==0)?gy0:(comp==1)?gy1:gy2;
    const scalar* gzc = (comp==0)?gz0:(comp==1)?gz1:gz2;
    scalar gnx, gny, gnz;                              // grad(U_comp)[nbr] in the OWN frame (rotated)
    if (rotational)                                    // grad((R.U)_comp) = (R . gradU[nbr] . R^T)[comp][:]
    {
        const scalar G[9] = { cyclicNbrValue(nbr, gx0, j),cyclicNbrValue(nbr, gy0, j),cyclicNbrValue(nbr, gz0, j), cyclicNbrValue(nbr, gx1, j),cyclicNbrValue(nbr, gy1, j),cyclicNbrValue(nbr, gz1, j), cyclicNbrValue(nbr, gx2, j),cyclicNbrValue(nbr, gy2, j),cyclicNbrValue(nbr, gz2, j) };
        scalar R[9];
        for (int q = 0; q < 9; ++q)
            R[q] = fT[q*n + j];
        scalar gn[3];
        for (int jj = 0; jj < 3; ++jj)
        {
            scalar s = 0;
            for (int i = 0; i < 3; ++i)
                for (int k = 0; k < 3; ++k)
                    s += R[3*comp+i]*G[3*i+k]*R[3*jj+k];
            gn[jj] = s;
        }
        gnx = gn[0]; gny = gn[1]; gnz = gn[2];
    }
    else { gnx = cyclicNbrValue(nbr, gxc, j); gny = cyclicNbrValue(nbr, gyc, j); gnz = cyclicNbrValue(nbr, gzc, j); }
    const scalar gfx = wf*gxc[o] + wn*gnx, gfy = wf*gyc[o] + wn*gny, gfz = wf*gzc[o] + wn*gnz;
    const scalar gammaf = wf*nu[o] + wn*cyclicNbrValue(nbr, nu, j);
    const scalar ffc = gammaf * magSf[j] * (cvx[j]*gfx + cvy[j]*gfy + cvz[j]*gfz);
    atomicAdd(&src[o], -ffc);                          // owner contribution (gather: src[c] -= ffc for owned faces)
}


void deviceCyclicAddLapCorr(
    const DeviceCyclic& cyc,
    int comp,
    const DeviceBuffer<scalar>& gammaCell,
    const DeviceBuffer<scalar>* gUx,
    const DeviceBuffer<scalar>* gUy,
    const DeviceBuffer<scalar>* gUz,
    DeviceBuffer<scalar>& corr)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycLapCorrKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(),
            cyc.weights.data(), cyc.magSf.data(), cyc.corrVecX.data(), cyc.corrVecY.data(), cyc.corrVecZ.data(),
            gUx[0].data(), gUy[0].data(), gUz[0].data(), gUx[1].data(), gUy[1].data(), gUz[1].data(),
            gUx[2].data(), gUy[2].data(), gUz[2].data(),
            cyc.rotational ? cyc.fT.data() : nullptr, cyc.rotational ? 1 : 0, comp, corr.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicLapCorr");
}

__global__
void cycLapCorrScalarKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ fT,
    scalar* __restrict__ bp,
    scalar* __restrict__ ffcOut,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    // one of its owner's faces a launch, in face order (DeviceCyclic::ifRank)
    if (ownerRank && ownerRank[j] != ownerPass) return;

    const int o = own[j];
    const scalar wf = w[j], wn = 1.0 - wf;
    scalar gnx;
    scalar gny;
    scalar gnz;
    cyclicNbrGradient(nbr, gx, gy, gz, fT, n, j, gnx, gny, gnz);
    const scalar gfx = wf*gx[o]+wn*gnx, gfy = wf*gy[o]+wn*gny, gfz = wf*gz[o]+wn*gnz;   // grad(p)_face (scalar)
    const scalar gammaf = wf*gamma[o] + wn*cyclicNbrValue(nbr, gamma, j);                                            // rAtU_face
    const scalar ffc = gammaf * magSf[j] * (cvx[j]*gfx + cvy[j]*gfy + cvz[j]*gfz);
    if (ffcOut)
    {
        ffcOut[j] = ffc;                                // for the post-solve flux correction (cyc.phi -= ffc)
    }
    atomicAdd(&bp[o], -ffc);                            // -V*div(ffc): owner contribution to the pressure source
}


void deviceCyclicLapCorrP(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& gammaCell,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    DeviceBuffer<scalar>& bp,
    DeviceBuffer<scalar>& ffcOut)
{
    if (cyc.n == 0) return;
    ffcOut.resize(cyc.n);
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycLapCorrScalarKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(),
            cyc.weights.data(), cyc.magSf.data(), cyc.corrVecX.data(), cyc.corrVecY.data(), cyc.corrVecZ.data(),
            gx.data(), gy.data(), gz.data(), scalarGradientTurn(cyc), bp.data(), ffcOut.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicLapCorrP");
}

void deviceCyclicAddLapCorr(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& gammaCell,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    DeviceBuffer<scalar>& corr)
{
    if (cyc.n == 0) return;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycLapCorrScalarKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), gammaCell.data(),
            cyc.weights.data(), cyc.magSf.data(), cyc.corrVecX.data(), cyc.corrVecY.data(), cyc.corrVecZ.data(),
            gx.data(), gy.data(), gz.data(), scalarGradientTurn(cyc, true), corr.data(), nullptr,
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicLapCorrScalar");
}


void deviceCyclicAddTensorDiv(
    const DeviceCyclic& cyc,
    const DeviceBuffer<scalar>& sigmaC,
    int nC,
    DeviceBuffer<scalar>& srcX,
    DeviceBuffer<scalar>& srcY,
    DeviceBuffer<scalar>& srcZ)
{
    if (cyc.n == 0) return;
    const scalar* fT = cyc.rotational ? cyc.fT.data() : nullptr;
    for (int ownerPass = 0; ownerPass < cyc.ownerPasses(); ++ownerPass)
    {
        cycTensorDivKernel<<<nBlocks(cyc.n), TPB>>>(cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
            cyc.Sfx.data(), cyc.Sfy.data(), cyc.Sfz.data(), sigmaC.data(), nC, fT, cyc.rotational ? 1 : 0,
            srcX.data(), srcY.data(), srcZ.data(),
            cyc.ownerRank(), cyc.ownerPass(ownerPass));
    }
    cudaCheck(cudaGetLastError(), "cyclicTensorDiv");
}

} // namespace brae

namespace brae {
namespace {

// The TVD limiter at a cyclic face. Identical arithmetic to amiLimitedVWeightKernel -- OF's
// LimitedScheme::calcLimiter does not distinguish the two, it just asks the patch for its weights,
// its delta and its neighbour field -- with the AMI stencil collapsed to the single matched face.
__global__
void cycLimitedVWeightKernel(
    int n,
    int nC,
    const label*  __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ cd,
    const scalar* __restrict__ dX,
    const scalar* __restrict__ dY,
    const scalar* __restrict__ dZ,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ U0,
    const scalar* __restrict__ U1,
    const scalar* __restrict__ U2,
    const scalar* __restrict__ g,         // packed grad(U): g[q*nC + c], q = 3i+j = d(U_j)/d(x_i)
    const scalar* __restrict__ fT,
    int                        rotational,
    scalar                     twoByk,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int o = own[i];
    const scalar p = phi[i];

    scalar uN[3] = { cyclicNbrValue(nbr, U0, i), cyclicNbrValue(nbr, U1, i), cyclicNbrValue(nbr, U2, i) };
    scalar gN[9];
    for (int q = 0; q < 9; ++q) gN[q] = cyclicNbrValue(nbr, g + q*nC, i);
    if (rotational)
    {
        scalar R[9];
        for (int q = 0; q < 9; ++q) R[q] = fT[q*n + i];
        const scalar rv[3] = { R[0]*uN[0] + R[1]*uN[1] + R[2]*uN[2],
                               R[3]*uN[0] + R[4]*uN[1] + R[5]*uN[2],
                               R[6]*uN[0] + R[7]*uN[1] + R[8]*uN[2] };
        uN[0] = rv[0]; uN[1] = rv[1]; uN[2] = rv[2];
        scalar t[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                scalar sum = 0;
                for (int x = 0; x < 3; ++x)
                    for (int y = 0; y < 3; ++y)
                        sum += R[3*r + x] * gN[3*x + y] * R[3*c + y];   // R G R^T
                t[3*r + c] = sum;
            }
        for (int q = 0; q < 9; ++q) gN[q] = t[q];
    }

    const scalar dx = dX[i], dy = dY[i], dz = dZ[i];
    const scalar gf0 = uN[0] - U0[o], gf1 = uN[1] - U1[o], gf2 = uN[2] - U2[o];
    const scalar gradf = gf0*gf0 + gf1*gf1 + gf2*gf2;

    scalar G[9];
    if (p > 0.0) for (int q = 0; q < 9; ++q) G[q] = g[q*nC + o];
    else         for (int q = 0; q < 9; ++q) G[q] = gN[q];

    const scalar dg0 = dx*G[0] + dy*G[3] + dz*G[6];   // (d & gradc)_j = d_i * gradc_ij
    const scalar dg1 = dx*G[1] + dy*G[4] + dz*G[7];
    const scalar dg2 = dx*G[2] + dy*G[5] + dz*G[8];
    const scalar gradcf = gf0*dg0 + gf1*dg1 + gf2*dg2;

    scalar r;
    if (fabs(gradcf) >= 1000.0 * fabs(gradf))
        r = 2.0 * 1000.0 * ((gradcf >= 0.0) ? 1.0 : -1.0) * ((gradf >= 0.0) ? 1.0 : -1.0) - 1.0;
    else
        r = 2.0 * (gradcf / gradf) - 1.0;
    scalar limiter = twoByk * r;
    limiter = (limiter < 0.0) ? 0.0 : (limiter > 1.0 ? 1.0 : limiter);
    out[i] = limiter * cd[i] + (1.0 - limiter) * ((p >= 0.0) ? 1.0 : 0.0);
}


__global__
void cycLimitedWeightKernel(
    int n,
    const label*  __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ cd,
    const scalar* __restrict__ dX,
    const scalar* __restrict__ dY,
    const scalar* __restrict__ dZ,
    const scalar* __restrict__ phi,
    const scalar* __restrict__ f,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ fT,
    int                        rotational,
    scalar                     twoByk,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int o = own[i];
    const scalar p = phi[i];

    scalar gNx = cyclicNbrValue(nbr, gx, i), gNy = cyclicNbrValue(nbr, gy, i), gNz = cyclicNbrValue(nbr, gz, i);
    if (rotational)
    {
        scalar R[9];
        for (int q = 0; q < 9; ++q) R[q] = fT[q*n + i];
        const scalar rx = R[0]*gNx + R[1]*gNy + R[2]*gNz;
        const scalar ry = R[3]*gNx + R[4]*gNy + R[5]*gNz;
        const scalar rz = R[6]*gNx + R[7]*gNy + R[8]*gNz;
        gNx = rx; gNy = ry; gNz = rz;
    }

    const scalar dx = dX[i], dy = dY[i], dz = dZ[i];
    const scalar gradf = cyclicNbrValue(nbr, f, i) - f[o];                  // a scalar is not transformed across the interface
    const scalar gcx = (p > 0.0) ? gx[o] : gNx;
    const scalar gcy = (p > 0.0) ? gy[o] : gNy;
    const scalar gcz = (p > 0.0) ? gz[o] : gNz;
    const scalar gradcf = dx*gcx + dy*gcy + dz*gcz;

    scalar r;
    if (fabs(gradcf) >= 1000.0 * fabs(gradf))
        r = 2.0 * 1000.0 * ((gradcf >= 0.0) ? 1.0 : -1.0) * ((gradf >= 0.0) ? 1.0 : -1.0) - 1.0;
    else
        r = 2.0 * (gradcf / gradf) - 1.0;
    scalar limiter;
    if (twoByk > 0.0)
    {
        limiter = twoByk * r;
        limiter = (limiter < 0.0) ? 0.0 : (limiter > 1.0 ? 1.0 : limiter);
    }
    else
    {
        limiter = r * (r + 1.0) / (r*r + 1.0);        // vanAlbada
    }
    out[i] = limiter * cd[i] + (1.0 - limiter) * ((p >= 0.0) ? 1.0 : 0.0);
}

} // namespace


void deviceCyclicLimitedVWeights(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& gradU,
    const int                   nC,
    const scalar                twoByk,
    DeviceBuffer<scalar>&       out)
{
    if (!cyc.n) return;
    out.resize(cyc.n);
    cycLimitedVWeightKernel<<<nBlocks(cyc.n), TPB>>>(
        cyc.n, nC, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
        cyc.dX.data(), cyc.dY.data(), cyc.dZ.data(), cyc.phi.data(),
        Ux.data(), Uy.data(), Uz.data(), gradU.data(),
        cyc.rotational ? cyc.fT.data() : nullptr, cyc.rotational ? 1 : 0, twoByk, out.data());
    cudaCheck(cudaGetLastError(), "cycLimitedVWeight");
}


void deviceCyclicLimitedWeights(
    const DeviceCyclic&         cyc,
    const DeviceBuffer<scalar>& f,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    const scalar                twoByk,
    DeviceBuffer<scalar>&       out)
{
    if (!cyc.n) return;
    out.resize(cyc.n);
    cycLimitedWeightKernel<<<nBlocks(cyc.n), TPB>>>(
        cyc.n, cyc.ownCell.data(), cyc.nbr(), cyc.weights.data(),
        cyc.dX.data(), cyc.dY.data(), cyc.dZ.data(), cyc.phi.data(),
        f.data(), gx.data(), gy.data(), gz.data(),
        cyc.rotational ? cyc.fT.data() : nullptr, cyc.rotational ? 1 : 0, twoByk, out.data());
    cudaCheck(cudaGetLastError(), "cycLimitedWeight");
}

} // namespace brae
