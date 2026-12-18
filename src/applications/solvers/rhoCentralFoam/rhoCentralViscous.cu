// rhoCentralViscous.cu -- see the header. Every expression is rhoCentralFoam.C's; a product OpenFOAM stores in a field
// before summing it is rounded on its own (__dmul_rn), never fused into the sum.
#include "rhoCentralViscous.cuh"
#include "inter_phase_time.cuh"   // BRAE_INTER_PHASE_TIME (off by default)
#include <optional>
#include "rhoCentralPatchUpdate.cuh"

#include "device_amg.cuh"
#include "device_blas.cuh"
#include "device_ddt.cuh"
#include "device_divdevreff.cuh"
#include "device_pcg.cuh"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace brae {
namespace gpu {
namespace rhoCentral {

using namespace brae::rhoCentral;

namespace {

constexpr int kTPB = 256;
inline int blocksFor(int n) { return (n + kTPB - 1)/kTPB; }

void copyD2D(DeviceBuffer<scalar>& dst, const DeviceBuffer<scalar>& src)
{
    dst.resize(src.size());
    if (src.size())
        cudaCheck(cudaMemcpyAsync(dst.data(), src.data(), src.size()*sizeof(scalar), cudaMemcpyDeviceToDevice,
                                  cudaStreamPerThread), "viscous copy");
}
void copySlice(DeviceBuffer<scalar>& dst, int slot, int n, const DeviceBuffer<scalar>& src)
{
    if (n)
        cudaCheck(cudaMemcpyAsync(dst.data() + static_cast<std::size_t>(slot)*n, src.data(), n*sizeof(scalar),
                                  cudaMemcpyDeviceToDevice, cudaStreamPerThread), "grad(U) slice");
}

__global__ void negateKernel(int n, const scalar* __restrict__ a, scalar* __restrict__ b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) b[i] = -a[i];
}
__global__ void scaleKernel(int n, scalar s, const scalar* __restrict__ a, scalar* __restrict__ b)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) b[i] = s*a[i];   // gammaMagSf = gamma_f*magSf, gamma_f = linear interpolate(const) = const
}
// useImplicit's faces out of e's boundary coefficients before the fold (solveE)
__global__
void implicitOutEKernel(
    int nB,
    const label* __restrict__ out,
    scalar* __restrict__ iC,
    scalar* __restrict__ bC)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB || !out[k]) return;
    iC[k] = 0;
    bC[k] = 0;
}

// fvm::ddt - fvc::ddt (already in diag and source) minus fvm::laplacian: diag -= lap.diag (lduMatrix::operator-=),
// source -= lap.source (the corrected scheme's explicit part, when the mesh has one), then - fvc::div(tauMC):
// source += V*div (fvMatrix's operator- of a field)
__global__ void finishMatrixKernel(int n, const scalar* __restrict__ diagD, const scalar* __restrict__ lapDiag,
                                   const scalar* __restrict__ lapCorr, const scalar* __restrict__ V,
                                   const scalar* __restrict__ divT, scalar* __restrict__ diagM,
                                   scalar* __restrict__ src)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    if (diagM) diagM[c] = diagD[c] - lapDiag[c];
    scalar s = src[c];
    if (lapCorr) s = s - lapCorr[c];
    if (divT) s = s + __dmul_rn(V[c], divT[c]);
    src[c] = s;
}

// sutherland (milestone H) or janaf (milestone I): mu(T) and thermo.alphahe(T) at cells or faces, as
// hePsiThermo::calculate evaluates them
// Tg: the T CpByCpv() reads when it is not alpha_'s (milestone I: alphahe() = CpByCpv()*alpha_, the first evaluated
// at the call on the T the patches hold then, alpha_ at the last thermo.correct())
// alphat (RAS, milestone J): alphaEff = thermo.alphaEff(alphat) = CpByCpv*(alpha + alphat) (heThermo.C:869-876)
__global__ void sutherlandKernel(int n, GasCoeffs gas, const scalar* __restrict__ T, scalar* __restrict__ mu,
                                 scalar* __restrict__ negMu, scalar* __restrict__ alpha, scalar* __restrict__ negAlpha,
                                 const scalar* __restrict__ Tg = nullptr, const scalar* __restrict__ alphat = nullptr)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mu)
    {
        const scalar m = gasMu(T[i], gas);
        mu[i] = m;
        if (negMu) negMu[i] = -m;
    }
    if (alpha)
    {
        const scalar g = gasGamma(scalar(0), Tg ? Tg[i] : T[i], gas);
        const scalar a = alphat ? g*(gasAlphah(T[i], gas) + alphat[i])
                       : (Tg ? g*gasAlphah(T[i], gas) : gasSutherlandAlphahe(T[i], gas));
        alpha[i] = a;
        if (negAlpha) negAlpha[i] = -a;
    }
}
// fvc::interpolate (linear): lambda*(vf[own] - vf[nei]) + vf[nei] (surfaceInterpolationScheme.C interpolate)
__global__ void linearInterpKernel(int nIf, const label* __restrict__ own, const label* __restrict__ nei,
                                   const scalar* __restrict__ w, const scalar* __restrict__ vf, scalar* __restrict__ out)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    const scalar n = vf[nei[f]];
    out[f] = __dmul_rn(w[f], vf[own[f]] - n) + n;
}
__global__ void timesMagSfKernel(int n, const scalar* __restrict__ g, const scalar* __restrict__ magSf,
                                 scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[i]*magSf[i];   // gammaMagSf = interpolate(gamma)*magSf
}

__global__ void rhoTimesKernel(int n, const scalar* __restrict__ rho, const scalar* __restrict__ u,
                               scalar* __restrict__ out)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < n) out[c] = rho[c]*u[c];   // rhoU = rho*U
}

// fvc::snGrad(U) on the patch faces, the patch fields' snGrad(): fixedValue (and inletOutlet on inflow, mixed with
// valueFraction 1) deltaCoeffs*(U_b - U_c); zeroGradient (inletOutlet on outflow) 0; symmetryPlane, symmetry and slip
// (basicSymmetryFvPatchField.C snGrad) (transform(I - 2 n n, U_c) - U_c)*(deltaCoeffs/2). Empty faces: 0.
// A zeroGradient or fixedGradient U face (type 0; inletOutlet on outflow too): snGrad() is the gradient itself
// (fixedGradientFvPatchField.H:204-207; zeroGradient's Zero), the face's refGrad -- 0 but on a fixedGradient U.
__global__ void snGradPatchKernel(int nB, const label* __restrict__ isEmpty, const int* __restrict__ kind,
                                  const tensor* __restrict__ R, const tensor* __restrict__ cellT,
                                  const label* __restrict__ bCell,
                                  const scalar* __restrict__ dc, const label* __restrict__ t0,
                                  const label* __restrict__ t1, const label* __restrict__ t2,
                                  const scalar* __restrict__ Ux, const scalar* __restrict__ Uy,
                                  const scalar* __restrict__ Uz, const scalar* __restrict__ UxB,
                                  const scalar* __restrict__ UyB, const scalar* __restrict__ UzB,
                                  scalar* __restrict__ sx, scalar* __restrict__ sy, scalar* __restrict__ sz,
                                  const scalar* __restrict__ g0, const scalar* __restrict__ g1,
                                  const scalar* __restrict__ g2)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    if (isEmpty[k])
    {
        sx[k] = sy[k] = sz[k] = 0;
        return;
    }
    const label c = bCell[k];
    const vector u{Ux[c], Uy[c], Uz[c]};
    if (kind[k] == transformMirror)
    {
        const tensor& r = R[k];
        const vector m{r.xx*u.x + r.xy*u.y + r.xz*u.z, r.yx*u.x + r.yy*u.y + r.yz*u.z,
                       r.zx*u.x + r.zy*u.y + r.zz*u.z};
        const scalar h = dc[k]/2.0;
        sx[k] = (m.x - u.x)*h;
        sy[k] = (m.y - u.y)*h;
        sz[k] = (m.z - u.z)*h;
        return;
    }
    if (kind[k] == transformRotate)   // wedgeFvPatchField.C:121-129: (transform(cellT, pif) - pif)*(0.5*deltaCoeffs)
    {
        const tensor& r = cellT[k];
        const vector m{r.xx*u.x + r.xy*u.y + r.xz*u.z, r.yx*u.x + r.yy*u.y + r.yz*u.z,
                       r.zx*u.x + r.zy*u.y + r.zz*u.z};
        const scalar h = 0.5*dc[k];
        sx[k] = (m.x - u.x)*h;
        sy[k] = (m.y - u.y)*h;
        sz[k] = (m.z - u.z)*h;
        return;
    }
    // fixedValue: (U_b - U_c)*deltaCoeffs. A mixed U face here is maxwellSlipU's partialSlip (milestone I, the only
    // mixed U face rhoCentralFoam has): its snGrad is (lerp(transform(I - n n, pif), refValue, vf) - pif)*deltaCoeffs,
    // the evaluated U_b's (partialSlipFvPatchField.C:142-157, snGrad)
    // A plain mixed U face is mixedFvPatchField's snGrad, vf*(refValue - pif)*deltaCoeffs + (1 - vf)*refGrad, the same
    // number as the evaluated U_b's (U_b - pif)*deltaCoeffs to round-off
    sx[k] = (t0[k] == 1 || t0[k] == 5) ? dc[k]*(UxB[k] - u.x) : (g0 ? g0[k] : scalar(0));
    sy[k] = (t1[k] == 1 || t1[k] == 5) ? dc[k]*(UyB[k] - u.y) : (g1 ? g1[k] : scalar(0));
    sz[k] = (t2[k] == 1 || t2[k] == 5) ? dc[k]*(UzB[k] - u.z) : (g2 ? g2[k] : scalar(0));
}

// sigmaDotU on one face: (muf*magSf*snGrad(U) + Sf & tauMC_f) & aU. muf*magSf and each product are fields of
// their own in OpenFOAM, rounded alone; the inner product is Vector's operator& (one expression).
__device__ __forceinline__ scalar sigmaFace(scalar muMagSf, scalar s0, scalar s1, scalar s2, const scalar* d,
                                           scalar a0, scalar a1, scalar a2)
{
    scalar v0 = __dmul_rn(muMagSf, s0), v1 = __dmul_rn(muMagSf, s1), v2 = __dmul_rn(muMagSf, s2);
    if (d)
    {
        v0 = v0 + d[0];
        v1 = v1 + d[1];
        v2 = v2 + d[2];
    }
    return v0*a0 + v1*a1 + v2*a2;
}
__global__ void sigmaInternalKernel(int nIf, scalar mu, const scalar* __restrict__ muF, const scalar* __restrict__ magSf,
                                    const scalar* __restrict__ s0, const scalar* __restrict__ s1,
                                    const scalar* __restrict__ s2, const scalar* __restrict__ d0,
                                    const scalar* __restrict__ d1, const scalar* __restrict__ d2,
                                    const scalar* __restrict__ a0, const scalar* __restrict__ a1,
                                    const scalar* __restrict__ a2, scalar* __restrict__ out)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    scalar d[3];
    if (d0) { d[0] = d0[f]; d[1] = d1[f]; d[2] = d2[f]; }
    out[f] = sigmaFace(__dmul_rn(muF ? muF[f] : mu, magSf[f]), s0[f], s1[f], s2[f], d0 ? d : nullptr, a0[f], a1[f], a2[f]);
}
__global__ void sigmaPatchKernel(int nB, scalar mu, const scalar* __restrict__ muB, const label* __restrict__ isEmpty,
                                 const label* __restrict__ gface, const scalar* __restrict__ magSf,
                                 const scalar* __restrict__ s0, const scalar* __restrict__ s1,
                                 const scalar* __restrict__ s2, const scalar* __restrict__ d0,
                                 const scalar* __restrict__ d1, const scalar* __restrict__ d2,
                                 const scalar* __restrict__ a0, const scalar* __restrict__ a1,
                                 const scalar* __restrict__ a2, scalar* __restrict__ out)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    if (isEmpty[k]) { out[k] = 0; return; }
    scalar d[3];
    if (d0) { d[0] = d0[k]; d[1] = d1[k]; d[2] = d2[k]; }
    out[k] = sigmaFace(__dmul_rn(muB ? muB[k] : mu, magSf[gface[k]]), s0[k], s1[k], s2[k], d0 ? d : nullptr, a0[k], a1[k],
                       a2[k]);
}

// e's patch coefficients for - fvm::laplacian(alphaEff, e), from T's patch fields (heThermo's heBoundaryTypes):
// a T face holding a value (fixedValue; inletOutlet on inflow) is fixedEnergy (mixedEnergy, valueFraction 1):
// gradientInternalCoeffs -deltaCoeffs, gradientBoundaryCoeffs deltaCoeffs*e_b; a zeroGradient T face (inletOutlet on
// outflow) is gradientEnergy (mixedEnergy, valueFraction 0) whose gradient Cpv*snGrad(Tw) + dc*(he(Tw) - he(Tw)) is 0;
// a transform T (symmetryPlane, symmetry, slip) keeps its type, and transformFvPatchField<scalar> has no gradient
// coefficients (transformFvPatchFields.C:53-58). The matrix's = -(laplacian's): pGn = -alphaEff*magSf.
// eGrad (null when no T face has a gradient): gradientEnergy's gradient on a T face of type 0 (zeroGradient,
// fixedGradient), gradientInternalCoeffs 0 and gradientBoundaryCoeffs the gradient (fixedGradientFvPatchField.C); and
// mixedEnergy's refGrad on a type-5 face, the (1 - vf)*refGrad of mixedFvPatchField::gradientBoundaryCoeffs.
__global__ void energyPatchCoeffsKernel(int nB, scalar negAlpha, const scalar* __restrict__ negAlphaB,
                                        const label* __restrict__ isEmpty,
                                        const int* __restrict__ Tconstraint, const label* __restrict__ Ttype,
                                        const scalar* __restrict__ magSf, const scalar* __restrict__ dc,
                                        const scalar* __restrict__ eB, scalar* __restrict__ iC,
                                        scalar* __restrict__ bC, const scalar* __restrict__ vfT,
                                        const scalar* __restrict__ eRef, const scalar* __restrict__ eGrad)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    // mixedEnergy (milestone I, smoluchowskiJumpT's T; a plain mixed T): valueFraction T's, refValue he(p_b, refValue),
    // refGrad Cpv*Tw.refGrad() (0 on smoluchowskiJumpT); gradientInternalCoeffs -vf*deltaCoeffs, gradientBoundaryCoeffs
    // vf*deltaCoeffs*refValue + (1 - vf)*refGrad (mixedFvPatchField.C), each product rounded alone
    if (eRef && !isEmpty[k] && !Tconstraint[k] && Ttype[k] == 5)
    {
        const scalar pGn = (negAlphaB ? negAlphaB[k] : negAlpha)*magSf[k];
        const scalar w = vfT[k]*dc[k];
        iC[k] = pGn*(-w);
        if (eGrad)
            bC[k] = -pGn*(__dmul_rn(w, eRef[k]) + __dmul_rn(1.0 - vfT[k], eGrad[k]));
        else
            bC[k] = -pGn*(w*eRef[k]);
        return;
    }
    if (eGrad && !isEmpty[k] && !Tconstraint[k] && Ttype[k] == 0)
    {
        const scalar pGn = (negAlphaB ? negAlphaB[k] : negAlpha)*magSf[k];
        iC[k] = 0;
        bC[k] = -pGn*eGrad[k];
        return;
    }
    if (isEmpty[k] || Tconstraint[k] || Ttype[k] != 1)
    {
        iC[k] = 0;
        bC[k] = 0;
        return;
    }
    const scalar pGn = (negAlphaB ? negAlphaB[k] : negAlpha)*magSf[k];
    iC[k] = pGn*(-dc[k]);
    bC[k] = -pGn*(dc[k]*eB[k]);
}

// the step's viscous fluxes into the domain through the patches, times deltaT (diagnostics; atomics). For a matrix
// M = ddt - laplacian the laplacian's patch flux into the cell is internalCoeffs_lap*psi_c - boundaryCoeffs_lap
// = bC_M - iC_M*psi_c.
__global__ void viscousInflowKernel(int nB, scalar deltaT, const label* __restrict__ isEmpty,
                                    const label* __restrict__ bCell, int v0, int v1, int v2,
                                    const scalar* __restrict__ iC0, const scalar* __restrict__ bC0,
                                    const scalar* __restrict__ iC1, const scalar* __restrict__ bC1,
                                    const scalar* __restrict__ iC2, const scalar* __restrict__ bC2,
                                    const scalar* __restrict__ Ux, const scalar* __restrict__ Uy,
                                    const scalar* __restrict__ Uz, const scalar* __restrict__ dT0,
                                    const scalar* __restrict__ dT1, const scalar* __restrict__ dT2,
                                    const scalar* __restrict__ sigmaB, const scalar* __restrict__ iCe,
                                    const scalar* __restrict__ bCe, const scalar* __restrict__ e,
                                    double* __restrict__ inflow)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB || isEmpty[k]) return;
    const label c = bCell[k];
    double m0 = 0, m1 = 0, m2 = 0;
    if (v0) m0 += bC0[k] - iC0[k]*Ux[c];
    if (v1) m1 += bC1[k] - iC1[k]*Uy[c];
    if (v2) m2 += bC2[k] - iC2[k]*Uz[c];
    if (dT0) { m0 += dT0[k]; m1 += dT1[k]; m2 += dT2[k]; }
    double en = bCe[k] - iCe[k]*e[c];
    if (sigmaB) en += sigmaB[k];
    atomicAdd(&inflow[0], deltaT*m0);
    atomicAdd(&inflow[1], deltaT*m1);
    atomicAdd(&inflow[2], deltaT*m2);
    atomicAdd(&inflow[3], deltaT*en);
}

// the identity's pieces: rho V (x - x_p) on the cells, rho V |x| (its scale), and (bC - iC x_c) (+ Sf & tauMC_b) on the
// non-empty patch faces
__global__ void identityCellsKernel(int n, const scalar* __restrict__ rho, const scalar* __restrict__ V,
                                    const scalar* __restrict__ x, const scalar* __restrict__ xp,
                                    const scalar* __restrict__ s0, const scalar* __restrict__ s1,
                                    const scalar* __restrict__ s2, scalar* __restrict__ d, scalar* __restrict__ m)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const scalar rv = rho[c]*V[c];
    d[c] = rv*(x[c] - xp[c]);
    // the scale: rho V |U| for a momentum component (a component near zero is no scale), rho V |e| for energy
    m[c] = s1 ? rv*sqrt(s0[c]*s0[c] + s1[c]*s1[c] + s2[c]*s2[c]) : rv*fabs(s0[c]);
}
__global__ void identityPatchKernel(int nB, const label* __restrict__ isEmpty, const label* __restrict__ bCell,
                                    const scalar* __restrict__ iC, const scalar* __restrict__ bC,
                                    const scalar* __restrict__ x, const scalar* __restrict__ tauB,
                                    scalar* __restrict__ f)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    if (isEmpty[k]) { f[k] = 0; return; }
    scalar v = bC[k] - iC[k]*x[bCell[k]];
    if (tauB) v += tauB[k];
    f[k] = v;
}

// A COUPLED PAIR'S FACES (a translational cyclic's, both sides, each its own face). OpenFOAM's coupled patch reads the
// cell across the pair wherever these operators meet it, never the stored patch value: interpolate and dotInterpolate
// are lerp(patchNeighbourField, patchInternalField, w) (surfaceInterpolationScheme.C:273-299, Scalar.H:326-329), snGrad
// deltaCoeffs*(patchNeighbourField - patchInternalField) (coupledFvPatchField.C:112-121), the laplacian's coefficients
// the gradient coefficients -+deltaCoeffs (coupledFvPatchField.C:179-213).

// fvm::laplacian(gamma, psi) on the pair (gaussLaplacianScheme.C, fvmLaplacianUncorrected's coupled branch):
// pGamma = interpolate(gamma)*magSf, internalCoeffs = -pGamma*dc, boundaryCoeffs = -pGamma*dc. The corrector's matrix
// is ddt - laplacian: diag[own] += pGamma*dc (fvMatrix::addBoundaryDiag), and the interface coefficient pGamma*dc that
// GaussSeidel adds as bPrime[own] += coeff*psi[nbr] (GaussSeidelSmoother.C:117-138) and Amul subtracts; brae's matrix
// view holds it negated (DeviceLduView::cycCoeff, A psi[own] += cycCoeff*psi[nbr]). gammaC null: gamma on every cell
__global__ void pairLaplacianKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gammaC,
    scalar gamma,
    const scalar* __restrict__ w,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ magSf,
    scalar* __restrict__ diag,
    scalar* __restrict__ negCoeff,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) return;
    if (ownerRank && ownerRank[j] != ownerPass) return;   // a cell's faces in face order (DeviceCyclic::ifRank)
    const scalar t = w[j];
    const scalar gO = gammaC ? gammaC[own[j]] : gamma;
    const scalar gN = gammaC ? cyclicNbrValue(nbr, gammaC, j) : gamma;
    const scalar gf = __dmul_rn(1.0 - t, gN) + __dmul_rn(t, gO);
    const scalar c = __dmul_rn(__dmul_rn(gf, magSf[j]), dc[j]);
    negCoeff[j] = -c;
    atomicAdd(&diag[own[j]], c);
}

// a vector jump cyclic's jump in U's implicit solve: fvMatrix::solveSegregated adds the coupled patches' boundary source
// bouCoeffs*patchNeighbourField(), U_nbr - jump (fvMatrixSolve.C:155, fvMatrix.C:205-216), then takes the interface's
// bouCoeffs*U_nbr off it again (fvMatrixSolve.C:186-213), whose vector specialisation never applies the jump
// (jumpCyclicFvPatchFields.C:100-159): the source keeps -bouCoeffs*jump. negCoeff the pair's -bouCoeffs
// (pairLaplacianKernel), jump signed per face of the pair
__global__ void pairJumpSourceKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ negCoeff,
    const scalar* __restrict__ jump,
    const scalar* __restrict__ x,
    scalar* __restrict__ b,
    const label* __restrict__ ownerRank,
    int ownerPass)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) return;
    if (ownerRank && ownerRank[j] != ownerPass) return;   // a cell's faces in face order (DeviceCyclic::ifRank)
    const scalar c = -negCoeff[j];
    const scalar xn = cyclicNbrValue(nbr, x, j);
    const label o = own[j];
    b[o] = b[o] + c*(xn - jump[j]);
    b[o] = b[o] - c*xn;
}

// Sf & lerp(T_nbr, T_own, w) on the pair's faces, T packed [q*nC + c] (dotInterpSfKernel's layout and products)
__global__ void pairSfDotTensorKernel(
    int n,
    int nC,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ T,
    scalar* __restrict__ fx,
    scalar* __restrict__ fy,
    scalar* __restrict__ fz)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) return;
    const label P = own[j];
    const scalar l = w[j];
    const scalar onet = 1.0 - l;
    scalar t[9];
    for (int q = 0; q < 9; ++q)
    {
        t[q] = __dmul_rn(onet, cyclicNbrValue(nbr, T + q*nC, j)) + __dmul_rn(l, T[q*nC + P]);   // VectorSpace lerp
    }
    const scalar sx = Sfx[j], sy = Sfy[j], sz = Sfz[j];
    fx[j] = __dmul_rn(sx, t[0]) + __dmul_rn(sy, t[3]) + __dmul_rn(sz, t[6]);
    fy[j] = __dmul_rn(sx, t[1]) + __dmul_rn(sy, t[4]) + __dmul_rn(sz, t[7]);
    fz[j] = __dmul_rn(sx, t[2]) + __dmul_rn(sy, t[5]) + __dmul_rn(sz, t[8]);
}

// surfaceIntegrate's coupled patches (fvcSurfaceIntegrate.C:63-75): each pair face's value to its own cell, over V.
// Added to the div the other faces gave, already over V
__global__ void pairDivAddKernel(
    int nC,
    const label* __restrict__ cStart,
    const label* __restrict__ cPerm,
    const scalar* __restrict__ f,
    const scalar* __restrict__ V,
    scalar* __restrict__ d)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const int q0 = cStart[c], q1 = cStart[c + 1];
    if (q0 == q1) return;
    scalar s = 0;
    for (int q = q0; q < q1; ++q) s += f[cPerm[q]];
    d[c] = d[c] + s/V[c];
}

// the corrected scheme's explicit part on a pair face, correctedSnGrad's fullGradCorrection (correctedSnGrad.C:56-80):
// nonOrthCorrectionVectors & linear interpolate(grad(psi)), the interpolate on the pair lerp(grad_nbr, grad_own, w)
__device__ __forceinline__ scalar pairGradCorrection(
    const CyclicNbr& nbr,
    int j,
    int o,
    scalar t,
    scalar cx,
    scalar cy,
    scalar cz,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz)
{
    const scalar onet = 1.0 - t;
    const scalar fx = __dmul_rn(onet, cyclicNbrValue(nbr, gx, j)) + __dmul_rn(t, gx[o]);
    const scalar fy = __dmul_rn(onet, cyclicNbrValue(nbr, gy, j)) + __dmul_rn(t, gy[o]);
    const scalar fz = __dmul_rn(onet, cyclicNbrValue(nbr, gz, j)) + __dmul_rn(t, gz[o]);
    return cx*fx + cy*fy + cz*fz;
}

struct PairGrads   // grad(U_k) (or grad(e) in slot 0) on the cells, the pair's terms in them
{
    const scalar* x[3];
    const scalar* y[3];
    const scalar* z[3];
};

// - fvm::laplacian's explicit part on the pair's faces (gaussLaplacianSchemes.C:35-90: fvm.source() -=
// V*fvc::div(gammaMagSf*correction(vf))): gammaMagSf*(corrVec & lerp(grad)) a face, its sum over the owner's pair faces
// taken off the owner as the other faces' are (lapCorr_, pairSumSubtractKernel)
__global__ void pairCorrFluxKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ gammaC,
    scalar gamma,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    scalar* __restrict__ out)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) return;
    const label o = own[j];
    const scalar t = w[j];
    const scalar gO = gammaC ? gammaC[o] : gamma;
    const scalar gN = gammaC ? cyclicNbrValue(nbr, gammaC, j) : gamma;
    const scalar gms = __dmul_rn(__dmul_rn(1.0 - t, gN) + __dmul_rn(t, gO), magSf[j]);
    out[j] = __dmul_rn(gms, pairGradCorrection(nbr, j, o, t, cvx[j], cvy[j], cvz[j], gx, gy, gz));
}

// sigmaDotU on the pair's faces: (interpolate(muEff)*magSf*snGrad(U) + Sf & tauMC_f) & (a_pos*U_pos + a_neg*U_neg),
// rhoCentralFoam.C:246-253; snGrad the coupled patch's dc*(U_nbr - U_own) (coupledFvPatchField.C:112-121) plus, on a
// non-orthogonal pair (G set), correctedSnGrad's correction; muEff's interpolate the lerp of the cells
__global__ void pairSigmaKernel(
    int n,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    const scalar* __restrict__ muC,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    PairGrads G,
    bool corrected,
    const scalar* __restrict__ d0,
    const scalar* __restrict__ d1,
    const scalar* __restrict__ d2,
    const scalar* __restrict__ a0,
    const scalar* __restrict__ a1,
    const scalar* __restrict__ a2,
    const scalar* __restrict__ jx,
    const scalar* __restrict__ jy,
    const scalar* __restrict__ jz,
    scalar* __restrict__ out)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n) return;
    const label o = own[j];
    const scalar t = w[j];
    const scalar muf = __dmul_rn(1.0 - t, cyclicNbrValue(nbr, muC, j)) + __dmul_rn(t, muC[o]);
    const scalar* U[3] = {Ux, Uy, Uz};
    const scalar* J[3] = {jx, jy, jz};
    scalar sn[3];
    for (int k = 0; k < 3; ++k)
    {
        // a swirlFanVelocity pair's neighbour value is U_nbr - jump (jumpCyclicFvPatchField::patchNeighbourField)
        const scalar pnf = J[k] ? cyclicNbrValue(nbr, U[k], j) - J[k][j] : cyclicNbrValue(nbr, U[k], j);
        sn[k] = dc[j]*(pnf - U[k][o]);
        if (corrected) sn[k] = sn[k] + pairGradCorrection(nbr, j, o, t, cvx[j], cvy[j], cvz[j], G.x[k], G.y[k], G.z[k]);
    }
    scalar d[3];
    if (d0)
    {
        d[0] = d0[j];
        d[1] = d1[j];
        d[2] = d2[j];
    }
    out[j] = sigmaFace(__dmul_rn(muf, magSf[j]), sn[0], sn[1], sn[2], d0 ? d : nullptr, a0[j], a1[j], a2[j]);
}

// a per-face flux of the pair taken off each face's own cell, unscaled: lapCorr_ holds -V*fvc::div(ffc), the owner's
// faces subtracted (lapCorrGatherKernel, device_fvm.cu:441-470), and a pair face's flux leaves its owner. Added with
// the other sign it moved U at the AMI row's inlet corner by -1.95 times OpenFOAM's own correction there (job 6806748;
// fvc::div(gammaMagSf*correction(U)) dumped from OpenFOAM's solver at step 1)
__global__ void pairSumSubtractKernel(
    int nC,
    const label* __restrict__ cStart,
    const label* __restrict__ cPerm,
    const scalar* __restrict__ f,
    scalar* __restrict__ d)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const int q0 = cStart[c];
    const int q1 = cStart[c + 1];
    if (q0 == q1) return;
    scalar s = 0;
    for (int q = q0; q < q1; ++q)
    {
        s += f[cPerm[q]];
    }
    d[c] = d[c] - s;
}

} // namespace

// gaussGrad's coupled patches (gaussGrad.C:80-105): Sf*lerp(psi_nbr, psi_own, w) of each pair face to its own cell, the
// shared pair term (added over V, after the other faces' sum)
void ViscousCorrectors::addPairGrad(int nFields, const DeviceBuffer<scalar>* const* vol, DeviceBuffer<scalar>* gx,
                                    DeviceBuffer<scalar>* gy, DeviceBuffer<scalar>* gz, const DeviceBuffer<scalar>* jump)
{
    if (!pair_) return;
    for (int i = 0; i < nFields; ++i) deviceCyclicAddGrad(*pair_, *vol[i], dm_.V, gx[i], gy[i], gz[i], jump);
}

void ViscousCorrectors::addPairGradU(const DeviceBuffer<scalar>* const* vol)
{
    for (int i = 0; i < 3; ++i)
    {
        addPairGrad(1, &vol[i], &gx_[i], &gy_[i], &gz_[i], uJump_[i]);
    }
}

// THE FAIL-PROOF BRAE_CONTROL_RCF_PAIR_NO_DIFFUSION=1: the laplacians' pair coefficients dropped, the pair's faces an
// adiabatic, shear-free wall to U's and e's implicit correctors
void ViscousCorrectors::addPairLaplacian(const DeviceBuffer<scalar>* gammaC, scalar gamma, DeviceBuffer<scalar>& diag,
                                         DeviceBuffer<scalar>& negCoeff)
{
    if (!pair_) return;
    static const bool noDiffusion = std::getenv("BRAE_CONTROL_RCF_PAIR_NO_DIFFUSION") != nullptr;
    negCoeff.resize(pair_->n);
    if (noDiffusion)
    {
        cudaCheck(cudaMemsetAsync(negCoeff.data(), 0, pair_->n*sizeof(scalar), cudaStreamPerThread), "pair laplacian");
        return;
    }
    for (int pass = 0; pass < pair_->ownerPasses(); ++pass)
        pairLaplacianKernel<<<blocksFor(pair_->n), kTPB>>>(pair_->n, pair_->ownCell.data(), pair_->nbr(),
                                                           gammaC ? gammaC->data() : nullptr, gamma,
                                                           pair_->weights.data(), pair_->deltaCoeffs.data(),
                                                           pair_->magSf.data(), diag.data(), negCoeff.data(),
                                                           pair_->ownerRank(), pair_->ownerPass(pass));
    cudaCheck(cudaGetLastError(), "pair laplacian");
}

void ViscousCorrectors::addPairDiv(const DeviceBuffer<scalar>& faceValues, DeviceBuffer<scalar>& div)
{
    if (!pair_) return;
    pairDivAddKernel<<<blocksFor(nC_), kTPB>>>(nC_, pair_->ifCellStart.data(), pair_->ifPerm.data(), faceValues.data(),
                                               dm_.V.data(), div.data());
    cudaCheck(cudaGetLastError(), "pair div");
}

void ViscousCorrectors::addPairCorr(const DeviceBuffer<scalar>* gammaC, scalar gamma, const DeviceBuffer<scalar>& gx,
                                    const DeviceBuffer<scalar>& gy, const DeviceBuffer<scalar>& gz,
                                    DeviceBuffer<scalar>& lapCorr)
{
    if (!pair_ || !pairNonOrth_) return;
    pairFfc_.resize(pair_->n);
    pairCorrFluxKernel<<<blocksFor(pair_->n), kTPB>>>(pair_->n, pair_->ownCell.data(), pair_->nbr(),
                                                      gammaC ? gammaC->data() : nullptr, gamma, pair_->weights.data(),
                                                      pair_->magSf.data(), pair_->corrVecX.data(),
                                                      pair_->corrVecY.data(), pair_->corrVecZ.data(), gx.data(),
                                                      gy.data(), gz.data(), pairFfc_.data());
    pairSumSubtractKernel<<<blocksFor(nC_), kTPB>>>(nC_, pair_->ifCellStart.data(), pair_->ifPerm.data(),
                                                    pairFfc_.data(), lapCorr.data());
    cudaCheck(cudaGetLastError(), "pair laplacian correction");
}

// a laplacian of a cell-varying gamma (sutherland): gamma_f = linear interpolate (OpenFOAM's form), gammaMagSf =
// gamma_f*magSf, upper = nonOrthDeltaCoeffs*gammaMagSf, diag = negSumDiag; the corrector's off-diagonal -upper
void ViscousCorrectors::rebuildLaplacian(const DeviceBuffer<scalar>& gammaC, DeviceBuffer<scalar>& diag,
                                         DeviceBuffer<scalar>& negUpper, DeviceBuffer<scalar>& gammaF)
{
    gammaF.resize(nIF_);
    gms_.resize(nIF_);
    negUpper.resize(nIF_);
    if (nIF_)
    {
        linearInterpKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, dm_.owner.data(), dm_.nei.data(), dm_.w.data(),
                                                      gammaC.data(), gammaF.data());
        timesMagSfKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, gammaF.data(), dm_.magSf.data(), gms_.data());
        cudaCheck(cudaGetLastError(), "gammaMagSf");
    }
    deviceLaplacianGammaMagSf(dm_, gms_, diag, upper_, /*nonOrth=*/true);
    if (nIF_)
    {
        negateKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, upper_.data(), negUpper.data());
        cudaCheck(cudaGetLastError(), "-upper");
    }
}

void ViscousCorrectors::account(int k, const DeviceLduView& A, const DeviceBuffer<scalar>& x,
                                const DeviceBuffer<scalar>& b, const DeviceBuffer<scalar>& rho,
                                const DeviceBuffer<scalar>& iC, const DeviceBuffer<scalar>& bC,
                                const DeviceBuffer<scalar>* tauB, scalar rDeltaT, const DeviceBuffer<scalar>* const* sc)
{
    if (static_cast<int>(accPending_.size()) == kAccountLog) foldAccount();
    if (accLog_.size() != static_cast<std::size_t>(5*kAccountLog)) accLog_.resize(5*kAccountLog);
    scalar* slot = accLog_.data() + 5*accPending_.size();
    deviceResidual(A, x, b, res_);
    deviceDotInto(res_, ones_, slot);        // R = sum(b - A x)
    deviceSumMagInto(res_, slot + 1);        // sum|b - A x|
    idC_.resize(nC_);
    DeviceBuffer<scalar>& m = idM_;
    m.resize(nC_);
    identityCellsKernel<<<blocksFor(nC_), kTPB>>>(nC_, rho.data(), dm_.V.data(), x.data(), xp_[k].data(),
                                                  sc[0]->data(), sc[1] ? sc[1]->data() : nullptr,
                                                  sc[2] ? sc[2]->data() : nullptr, idC_.data(), m.data());
    cudaCheck(cudaGetLastError(), "identity cells");
    deviceDotInto(idC_, ones_, slot + 2);    // lhs
    deviceDotInto(m, ones_, slot + 3);       // scale
    if (nB_)
    {
        idB_.resize(nB_);
        identityPatchKernel<<<blocksFor(nB_), kTPB>>>(nB_, dm_.bndIsEmpty.data(), bCell_.data(), iC.data(), bC.data(),
                                                      x.data(), tauB ? tauB->data() : nullptr, idB_.data());
        cudaCheck(cudaGetLastError(), "identity patches");
        deviceDotInto(idB_, onesB_, slot + 4);   // bnd
    }
    else
    {
        cudaCheck(cudaMemsetAsync(slot + 4, 0, sizeof(scalar)), "identity patches (none)");
    }
    accPending_.emplace_back(k, rDeltaT);
}

void ViscousCorrectors::foldAccount() const
{
    if (accPending_.empty()) return;
    std::vector<scalar> v(5*accPending_.size());
    cudaCheck(cudaMemcpy(v.data(), accLog_.data(), v.size()*sizeof(scalar), cudaMemcpyDeviceToHost), "account log");
    for (std::size_t i = 0; i < accPending_.size(); ++i)
    {
        const int k = accPending_[i].first;
        const scalar rDeltaT = accPending_[i].second;
        const double R = v[5*i];
        solveRes_[k] += R/rDeltaT;
        solveResL1_[k] += v[5*i + 1]/rDeltaT;
        const double lhs = v[5*i + 2];
        const double scale = v[5*i + 3];
        const double bnd = v[5*i + 4];
        const double err = std::fabs(lhs - (bnd - R)/rDeltaT)/(scale > 0 ? scale : 1.0);
        if (err > identityMax_[k]) identityMax_[k] = err;
    }
    accPending_.clear();
}

ViscousCorrectors::ViscousCorrectors(const Case& cs, const DeviceMesh& dm, int control, const DeviceCyclic* pair)
    : pair_(pair), cs_(cs), dm_(dm), control_(control), nC_(cs.nC), nIF_(cs.nIF), nB_(cs.nB)
{
    for (int k = 0; k < 3; ++k) valid_[k] = cs.sd.valid(k);
    // the pair reaches U's and e's Gauss-Seidel sweeps through the host smoother's interface (hostSweep: the coupled
    // term on the right-hand side at the top of each sweep, GaussSeidelSmoother.C:117-138), which a coupled matrix
    // takes by default. The device sweep (BRAE_GS_HOST_SMOOTHER=0, deviceSymGaussSeidelSweepExact) carries no
    // interface, so that arm is refused
    if (pair_ && !deviceGaussSeidelUsesHostSmoother(/*coupled=*/true))
        throw std::runtime_error("brae rhoCentralFoam: a coupled pair with BRAE_GS_HOST_SMOOTHER=0. The device "
                                 "Gauss-Seidel sweep carries no pair interface; the host smoother (the default for a "
                                 "coupled pair) does.");
    mu_ = cs.gas.mu;
    alphaEff_ = gasAlphaEff(cs.gas);
    // the wedge faces' cellT = faceT & faceT (wedgePolyPatch.C:127-128), for their snGrad (milestone H)
    {
        std::vector<tensor> ct(cs.bUR.size(), tensor{1, 0, 0, 0, 1, 0, 0, 0, 1});
        for (std::size_t k = 0; k < cs.bUR.size(); ++k)
            if (cs.bUTransform[k] == transformRotate)
            {
                const tensor& a = cs.bUR[k];
                ct[k] = tensor{a.xx*a.xx + a.xy*a.yx + a.xz*a.zx, a.xx*a.xy + a.xy*a.yy + a.xz*a.zy,
                               a.xx*a.xz + a.xy*a.yz + a.xz*a.zz, a.yx*a.xx + a.yy*a.yx + a.yz*a.zx,
                               a.yx*a.xy + a.yy*a.yy + a.yz*a.zy, a.yx*a.xz + a.yy*a.yz + a.yz*a.zz,
                               a.zx*a.xx + a.zy*a.yx + a.zz*a.zx, a.zx*a.xy + a.zy*a.yy + a.zz*a.zy,
                               a.zx*a.xz + a.zy*a.yz + a.zz*a.zz};
                wedge_ = true;
            }
        cellT_.copyFrom(ct);
    }
    // per-cell transport fields: sutherland's mu(T), or janaf's CpByCpv(T) in alphahe (milestone I)
    sutherland_ = cs.gas.sutherland != 0 || cs.gas.janaf != 0 || cs.ras;   // RAS: muEff and alphaEff vary per cell
    geometry();
    gradU_.resize(9*static_cast<std::size_t>(nC_));
    for (int k = 0; k < 3; ++k)
    {
        U0_[k].resize(nC_);
        src_[k].resize(nC_);
    }
    {
        std::vector<int> tc(nB_);
        for (label k = 0; k < nB_; ++k) tc[k] = cs.bTseedOwn[k] ? 1 : 0;
        Tconstraint_.copyFrom(tc);
    }
    uKind_.copyFrom(cs.bUTransform);
    uR_.copyFrom(cs.bUR);
    bCell_.copyFrom(cs.bCell);
    // useImplicit on turbulentTemperatureRadCoupledMixed (ThermalPatch::useImplicit, thermal_patch_fields.cuh has
    // OpenFOAM's chain): on this single-region solver the assembly adds no face, so the patch's faces leave e's boundary
    // diagonal and source at its solve (fvScalarMatrix.C:189-214, fvMatrix.C:122-221); the corrector has no relax.
    // MEASURED, local OpenFOAM v2412 on the bc_rows rcf fixture at step 200: 1.736e-02 from useImplicit false with both
    // sides implicit (p internal), 3.179e-02 with the master alone (T on the master).
    // CONTROL BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF=1: the faces kept in the matrix, useImplicit false's form
    {
        static const bool implicitOff = std::getenv("BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF") != nullptr;
        std::vector<label> out(static_cast<std::size_t>(nB_), 0);
        bool any = false;
        for (const auto& tp : cs.thermal)
        {
            if (!tp.useImplicit || implicitOff)
            {
                continue;
            }
            if (tp.bndOffset < 0 || tp.bndOffset + tp.nFaces > nB_)
            {
                throw std::runtime_error("brae rhoCentralFoam: T patch '" + tp.name + "' useImplicit: its faces ["
                                         + std::to_string(tp.bndOffset) + ", "
                                         + std::to_string(tp.bndOffset + tp.nFaces) + ") are not among the "
                                         + std::to_string(nB_) + " boundary faces.");
            }
            any = true;
            for (label i = 0; i < tp.nFaces; ++i)
            {
                out[static_cast<std::size_t>(tp.bndOffset + i)] = 1;
            }
        }
        // ...beside a coupled pair: OpenFOAM's assembled solve re-creates the pair's interface on the assembly
        // (fvMatrix.C:477-552), a jump cyclic's jump not carried over, which this port does not carry and no gate holds
        if (any && pair_)
        {
            throw std::runtime_error("brae rhoCentralFoam: a T patch sets useImplicit on a mesh with a coupled pair: "
                                     "OpenFOAM's assembled e solve re-creates the pair's interface on the assembly "
                                     "(fvMatrix.C:477-552), which this port does not carry; refused.");
        }
        if (any)
        {
            implicitOutE_.copyFrom(out);
        }
    }
    cudaCheck(cudaDeviceSynchronize(), "viscous setup");
}

// what the correctors hold of the geometry: the non-orthogonal switch (any correction vector not zero) and, for a
// constant mu, the laplacians' face coefficients mu*magSf through the shared operator. The constructor runs it; a moving
// mesh (milestone K) runs it again after every move (geometryChanged), as OpenFOAM rebuilds the laplacian on the
// moved geometry
void ViscousCorrectors::geometry()
{
    nonOrth_ = false;
    // the corrected schemes' explicit parts are exactly zero where every nonOrthCorrectionVector is: then skipped
    {
        const std::vector<scalar> cx = dm_.corrVecX.host(), cy = dm_.corrVecY.host(), cz = dm_.corrVecZ.host();
        for (std::size_t f = 0; f < cx.size() && !nonOrth_; ++f)
            nonOrth_ = (cx[f] != 0 || cy[f] != 0 || cz[f] != 0);
    }
    // ...and on the pair's own faces (an AMI side's delta is not its face normal where the two sides are faceted
    // differently): their explicit parts are formed there too (pairCorrFluxKernel, pairSigmaKernel)
    pairNonOrth_ = false;
    if (pair_)
    {
        const std::vector<scalar> cx = pair_->corrVecX.host(), cy = pair_->corrVecY.host(), cz = pair_->corrVecZ.host();
        for (std::size_t j = 0; j < cx.size() && !pairNonOrth_; ++j)
            pairNonOrth_ = (cx[j] != 0 || cy[j] != 0 || cz[j] != 0);
        nonOrth_ = nonOrth_ || pairNonOrth_;
    }
    muC_.copyFrom(std::vector<scalar>(nC_, mu_));
    muB_.copyFrom(std::vector<scalar>(nB_, mu_));
    muF_.copyFrom(std::vector<scalar>(nIF_, mu_));
    alphaF_.copyFrom(std::vector<scalar>(nIF_, alphaEff_));
    negMuB_.copyFrom(std::vector<scalar>(nB_, -mu_));
    negAlphaB_.copyFrom(std::vector<scalar>(nB_, -alphaEff_));
    if (sutherland_)
    {
        alphaC_.resize(nC_);
        alphaB_.resize(nB_);
    }
    ones_.copyFrom(std::vector<scalar>(nC_, 1.0));
    onesB_.copyFrom(std::vector<scalar>(nB_, 1.0));
    // the two laplacians' matrices (gaussLaplacianScheme: gammaMagSf = interpolate(gamma)*magSf, upper =
    // nonOrthDeltaCoeffs*gammaMagSf, diag = negSumDiag), and the corrector matrices' off-diagonal -upper
    DeviceBuffer<scalar> gms, upper;
    gms.resize(nIF_);
    for (int pass = 0; pass < 2; ++pass)
    {
        const scalar g = pass ? alphaEff_ : mu_;
        if (nIF_)
        {
            scaleKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, g, dm_.magSf.data(), gms.data());
            cudaCheck(cudaGetLastError(), "gammaMagSf");
        }
        DeviceBuffer<scalar>& d = pass ? lapDiagE_ : lapDiagU_;
        DeviceBuffer<scalar>& nu = pass ? negUpperE_ : negUpperU_;
        deviceLaplacianGammaMagSf(dm_, gms, d, upper, /*nonOrth=*/true);
        nu.resize(nIF_);
        if (nIF_)
        {
            negateKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, upper.data(), nu.data());
            cudaCheck(cudaGetLastError(), "-upper");
        }
    }
}

void ViscousCorrectors::geometryChanged()
{
    geometry();
}

void ViscousCorrectors::beginStep(const DeviceFields& F, const DeviceVectorBoundary& dbU)
{
    copyD2D(rho0_, F.rho);
    copyD2D(U0_[0], F.Ux);
    copyD2D(U0_[1], F.Uy);
    copyD2D(U0_[2], F.Uz);
    copyD2D(e0_, F.e);

    if (sutherland_)   // muEff = thermo.mu() as the last thermo.correct() left it: mu(T) of the T the step starts from
    {
        sutherlandKernel<<<blocksFor(nC_), kTPB>>>(nC_, cs_.gas, F.T.data(), muC_.data(), nullptr, nullptr, nullptr);
        if (nB_)
            sutherlandKernel<<<blocksFor(nB_), kTPB>>>(nB_, cs_.gas, F.TB.data(), muB_.data(), negMuB_.data(), nullptr,
                                                        nullptr);
        cudaCheck(cudaGetLastError(), "sutherland mu");
        // RAS (milestone J): :220's muEff = turbulence->muEff() = rho*nut + mu, on rho as the step starts and the nut
        // the last correct() left
        if (turb_ && control_ != controlRasLaminarMuEff)
        {
            turb_->muEff(F.rho, F.rhoB, muC_, muB_, muC_, muB_);
            if (nB_) negateKernel<<<blocksFor(nB_), kTPB>>>(nB_, muB_.data(), negMuB_.data());
            cudaCheck(cudaGetLastError(), "RAS muEff");
        }
        rebuildLaplacian(muC_, lapDiagU_, negUpperU_, muF_);
    }
    // :220-221, tauMC = muEff*dev2(T(fvc::grad(U))): Gauss linear, packed [(d*3 + i)*nC + c] = d_d U_i, the patch
    // faces by gaussGrad::correctBoundaryConditions on U's stored patch values
    const DeviceBuffer<scalar>* vol[3] = {&F.Ux, &F.Uy, &F.Uz};
    const DeviceBuffer<scalar>* bv[3] = {&F.UxB, &F.UyB, &F.UzB};
    deviceGaussGradFused(dm_, 3, vol, bv, gx_, gy_, gz_);
    addPairGradU(vol);
    for (int i = 0; i < 3; ++i)
    {
        copySlice(gradU_, 0*3 + i, nC_, gx_[i]);
        copySlice(gradU_, 1*3 + i, nC_, gy_[i]);
        copySlice(gradU_, 2*3 + i, nC_, gz_[i]);
    }
    deviceBoundaryGradU(dm_, dbU, F.Ux, F.Uy, F.Uz, gradU_, gradB_, bv);
    deviceScaledDev2T(nC_, gradU_, muC_, tauC_);
    deviceScaledDev2T(nB_, gradB_, muB_, tauB_);
    formTauFluxes();
}

// The opening baffles moved the areas of their walls and pairs at :232 (rhoCentralStep.cu, updateActiveBaffles), after
// :221's tauMC and before the two reads of it that take the mesh's Sf: fvc::div(tauMC) at :241 and
// fvc::dotInterpolate(mesh.Sf(), tauMC) at :252. tauMC is kept; its face field is formed again on the new areas
void ViscousCorrectors::areasChanged()
{
    formTauFluxes();
}

void ViscousCorrectors::formTauFluxes()
{
    // fvc::div(tauMC) (Gauss linear: surfaceIntegrate(dotInterpolate(Sf, tauMC))) and sigmaDotU's Sf & tauMC_f: the
    // same face field, from the same tauMC
    deviceDotInterpolateSf(dm_, tauC_, tauB_, dTau_, dTauB_);
    for (int k = 0; k < 3; ++k) deviceDiv(dm_, dTau_[k], dTauB_[k], divTau_[k]);
    if (pair_)   // the pair's faces: Sf & lerp(tauMC_nbr, tauMC_own, w), into fvc::div(tauMC) and kept for sigmaDotU
    {
        for (int k = 0; k < 3; ++k) tauPair_[k].resize(pair_->n);
        pairSfDotTensorKernel<<<blocksFor(pair_->n), kTPB>>>(pair_->n, nC_, pair_->ownCell.data(), pair_->nbr(),
                                                             pair_->weights.data(), pair_->Sfx.data(),
                                                             pair_->Sfy.data(), pair_->Sfz.data(), tauC_.data(),
                                                             tauPair_[0].data(), tauPair_[1].data(),
                                                             tauPair_[2].data());
        cudaCheck(cudaGetLastError(), "Sf & tauMC on the pair");
        for (int k = 0; k < 3; ++k) addPairDiv(tauPair_[k], divTau_[k]);
    }
}

// thermo.mu(), cells and patch faces: mu(T) of the T the fields hold (hePsiThermo::calculate)
void ViscousCorrectors::laminarMu(const DeviceFields& F, DeviceBuffer<scalar>& muC, DeviceBuffer<scalar>& muB) const
{
    muC.resize(nC_);
    sutherlandKernel<<<blocksFor(nC_), kTPB>>>(nC_, cs_.gas, F.T.data(), muC.data(), nullptr, nullptr, nullptr);
    if (nB_)
    {
        muB.resize(nB_);
        sutherlandKernel<<<blocksFor(nB_), kTPB>>>(nB_, cs_.gas, F.TB.data(), muB.data(), nullptr, nullptr, nullptr);
    }
    cudaCheck(cudaGetLastError(), "laminar mu");
}

void ViscousCorrectors::solveU(DeviceFields& F, DeviceVectorBoundary& dbU, scalar rDeltaT, StepReport& rep,
                               const DeviceBuffer<scalar>* rDT)
{
    DeviceBuffer<scalar>* U[3] = {&F.Ux, &F.Uy, &F.Uz};
    // symmetryPlane/symmetry/slip coefficients from U as it stands (basicSymmetry's gradientBoundaryCoeffs read the
    // patch-internal field when the matrix is built)
    deviceUpdateSymmetry(dbU, F.Ux, F.Uy, F.Uz);
    if (wedge_) deviceUpdateWedge(dbU, F.Ux, F.Uy, F.Uz);   // wedgeFvPatchField's coefficients from U as it stands
    if (nonOrth_)   // the corrected scheme's explicit part needs grad(U_k) of this U
    {
        const DeviceBuffer<scalar>* vol[3] = {&F.Ux, &F.Uy, &F.Uz};
        const DeviceBuffer<scalar>* bv[3] = {&F.UxB, &F.UyB, &F.UzB};
        deviceGaussGradFused(dm_, 3, vol, bv, gx_, gy_, gz_);
        addPairGradU(vol);
    }
    const bool tau = (control_ != controlNoTauMC);
    GSFusedComponent comps[3];
    int solved[3], n = 0;
    for (int k = 0; k < 3; ++k)
    {
        if (!valid_[k]) continue;   // fvMatrixSolve.C: components an empty direction knocks out are not solved
        if (rDT)   // localEuler (milestone I): the per-cell rDeltaT of setRDeltaT.H
        {
            deviceLocalEulerFvmDdtRho(*rDT, F.rho, rho0_, U0_[k], dm_.V, diagD_, src_[k]);
            deviceLocalEulerFvcDdtRhoSub(*rDT, F.rho, *U[k], rho0_, U0_[k], dm_.V, src_[k]);
        }
        else
        {
            if (V0_)   // a moving mesh (milestone K): the old-time terms on V0
            {
                deviceEulerFvmDdtRhoMoving(rDeltaT, F.rho, rho0_, U0_[k], dm_.V, *V0_, diagD_, src_[k]);
                deviceEulerFvcDdtRhoSubMoving(rDeltaT, F.rho, *U[k], rho0_, U0_[k], dm_.V, *V0_, src_[k]);
            }
            else
            {
                deviceEulerFvmDdtRho(rDeltaT, F.rho, rho0_, U0_[k], dm_.V, diagD_, src_[k]);
                deviceEulerFvcDdtRhoSub(rDeltaT, F.rho, *U[k], rho0_, U0_[k], dm_.V, src_[k]);
            }
        }
        const scalar* corr = nullptr;
        if (nonOrth_)
        {
            deviceLaplacianCorrFlux(dm_, muF_, gx_[k], gy_[k], gz_[k], ffc_);
            deviceFaceDivSource(dm_, ffc_, lapCorr_);
            addPairCorr(&muC_, mu_, gx_[k], gy_[k], gz_[k], lapCorr_);
            corr = lapCorr_.data();
        }
        diagM_.resize(nC_);
        finishMatrixKernel<<<blocksFor(nC_), kTPB>>>(nC_, diagD_.data(), lapDiagU_.data(), corr, dm_.V.data(),
                                                     tau ? divTau_[k].data() : nullptr, diagM_.data(),
                                                     src_[k].data());
        cudaCheck(cudaGetLastError(), "U corrector matrix");
        deviceBCLaplacianCoeffsFace(dbU.comp[k], negMuB_, iC_[k], bC_[k]);
        if (wedge_) deviceWedgeLaplacianBC(dbU, k, negMuB_, F.Ux, F.Uy, F.Uz, bC_[k]);
        deviceFold(dm_, diagM_, src_[k], iC_[k], bC_[k], diagC_[k], b_[k]);
        if (pair_)   // the pair's coefficients, one gamma (muEff) for the three components: cycU_ the same each time
        {
            addPairLaplacian(&muC_, mu_, diagC_[k], cycU_);
            if (uJump_[k])   // a swirlFanVelocity pair: its jump in the source, not in the interface
            {
                for (int pass = 0; pass < pair_->ownerPasses(); ++pass)
                    pairJumpSourceKernel<<<blocksFor(pair_->n), kTPB>>>(pair_->n, pair_->ownCell.data(), pair_->nbr(),
                                                                        cycU_.data(), uJump_[k]->data(),
                                                                        U[k]->data(), b_[k].data(),
                                                                        pair_->ownerRank(), pair_->ownerPass(pass));
                cudaCheck(cudaGetLastError(), "U's jump in the pair's source");
            }
            A_[k] = deviceLduViewPair(dm_, diagC_[k], negUpperU_, negUpperU_, *pair_, nullptr, &cycU_);
        }
        else
        {
            A_[k] = deviceLduView(dm_, diagC_[k], negUpperU_, negUpperU_);
        }
        deviceNormFactorInto(A_[k], *U[k], b_[k], ones_, dnf_[k]);
        comps[n] = {&A_[k], &b_[k], U[k], 1.0, dnf_[k].data()};
        solved[n++] = k;
    }
    DeviceSolverPerf perf[3];
    const SmoothSolveControls& c = cs_.solveU;
    for (int i = 0; i < n; ++i) copyD2D(xp_[solved[i]], *U[solved[i]]);   // U before the solve, for the identity
    std::optional<interPhase::Nested> ph;
    ph.emplace("U solve: smoothSolver (fused GaussSeidel)");
    if (n) deviceSymGaussSeidelFused(n, comps, c.tolerance, c.relTol, c.maxIter, c.minIter, c.nSweeps, c.symmetric, perf);
    ph.reset();
    ph.emplace("U solve: the remainder and identity (diag)");
    // the run's unconserved remainder deltaT*sum(b - A x), unsigned, and the identity: a time-accurate account, not
    // kept under LTS, where every cell has its own deltaT and the run is a pseudo-time march (milestone I)
    for (int i = 0; i < n && !rDT; ++i)
    {
        const DeviceBuffer<scalar>* sc[3] = {&F.Ux, &F.Uy, &F.Uz};
        account(solved[i], A_[solved[i]], *U[solved[i]], b_[solved[i]], F.rho, iC_[solved[i]], bC_[solved[i]],
                tau ? &dTauB_[solved[i]] : nullptr, rDeltaT, sc);
    }
    ph.reset();
    for (int i = 0; i < n && rep.nSolves < 6; ++i)
    {
        SolveLine& l = rep.solves[rep.nSolves++];
        const char* nm[3] = {"Ux", "Uy", "Uz"};
        std::strncpy(l.field, nm[solved[i]], sizeof(l.field) - 1);
        l.initialResidual = perf[i].initialResidual;
        l.finalResidual = perf[i].finalResidual;
        l.nIterations = perf[i].nIterations;
    }
    // :243 rhoU = rho*U (the cells; the patches are the caller's, with U's)
    DeviceBuffer<scalar>* rU[3] = {&F.rhoUx, &F.rhoUy, &F.rhoUz};
    for (int k = 0; k < 3; ++k)
    {
        rhoTimesKernel<<<blocksFor(nC_), kTPB>>>(nC_, F.rho.data(), U[k]->data(), rU[k]->data());
        cudaCheck(cudaGetLastError(), "rhoU = rho*U");
    }
}

const DeviceBuffer<scalar>& ViscousCorrectors::divSigmaDotU(const DeviceFields& F, const DeviceVectorBoundary& dbU,
                                                            const DeviceFluxes& X)
{
    const DeviceBuffer<scalar>* U[3] = {&F.Ux, &F.Uy, &F.Uz};
    if (nonOrth_)   // correctedSnGrad's explicit part needs grad(U_k) of the corrected U
    {
        const DeviceBuffer<scalar>* bv[3] = {&F.UxB, &F.UyB, &F.UzB};
        deviceGaussGradFused(dm_, 3, U, bv, gx_, gy_, gz_);
        addPairGradU(U);
    }
    for (int k = 0; k < 3; ++k)
        deviceSnGradInternal(dm_, *U[k], snG_[k], /*nonOrth=*/true, nonOrth_ ? &gx_[k] : nullptr,
                             nonOrth_ ? &gy_[k] : nullptr, nonOrth_ ? &gz_[k] : nullptr);
    for (int k = 0; k < 3; ++k) snGB_[k].resize(nB_);
    if (nB_)
    {
        snGradPatchKernel<<<blocksFor(nB_), kTPB>>>(nB_, dm_.bndIsEmpty.data(), uKind_.data(), uR_.data(), cellT_.data(),
                                                    bCell_.data(), dbU.comp[0].deltaCoeffs.data(),
                                                    dbU.comp[0].bcType.data(), dbU.comp[1].bcType.data(),
                                                    dbU.comp[2].bcType.data(), F.Ux.data(), F.Uy.data(),
                                                    F.Uz.data(), F.UxB.data(), F.UyB.data(), F.UzB.data(),
                                                    snGB_[0].data(), snGB_[1].data(), snGB_[2].data(),
                                                    dbU.comp[0].refGrad.size() ? dbU.comp[0].refGrad.data() : nullptr,
                                                    dbU.comp[1].refGrad.size() ? dbU.comp[1].refGrad.data() : nullptr,
                                                    dbU.comp[2].refGrad.size() ? dbU.comp[2].refGrad.data() : nullptr);
        cudaCheck(cudaGetLastError(), "snGrad(U) patches");
    }
    const bool tau = (control_ != controlNoTauMC);
    sigma_.resize(nIF_);
    sigmaB_.resize(nB_);
    if (nIF_)
    {
        sigmaInternalKernel<<<blocksFor(nIF_), kTPB>>>(nIF_, mu_, sutherland_ ? muF_.data() : nullptr, dm_.magSf.data(),
                                                       snG_[0].data(), snG_[1].data(),
                                                       snG_[2].data(), tau ? dTau_[0].data() : nullptr,
                                                       tau ? dTau_[1].data() : nullptr, tau ? dTau_[2].data() : nullptr,
                                                       X.aUx.data(), X.aUy.data(), X.aUz.data(), sigma_.data());
        cudaCheck(cudaGetLastError(), "sigmaDotU");
    }
    if (nB_)
    {
        sigmaPatchKernel<<<blocksFor(nB_), kTPB>>>(nB_, mu_, sutherland_ ? muB_.data() : nullptr, dm_.bndIsEmpty.data(),
                                                   dm_.bndGFace.data(),
                                                   dm_.magSf.data(), snGB_[0].data(), snGB_[1].data(),
                                                   snGB_[2].data(), tau ? dTauB_[0].data() : nullptr,
                                                   tau ? dTauB_[1].data() : nullptr, tau ? dTauB_[2].data() : nullptr,
                                                   X.aUxB.data(), X.aUyB.data(), X.aUzB.data(), sigmaB_.data());
        cudaCheck(cudaGetLastError(), "sigmaDotU patches");
    }
    deviceDiv(dm_, sigma_, sigmaB_, divSigma_);
    if (pair_)
    {
        sigmaPair_.resize(pair_->n);
        PairGrads G{{gx_[0].data(), gx_[1].data(), gx_[2].data()}, {gy_[0].data(), gy_[1].data(), gy_[2].data()},
                    {gz_[0].data(), gz_[1].data(), gz_[2].data()}};
        pairSigmaKernel<<<blocksFor(pair_->n), kTPB>>>(pair_->n, pair_->ownCell.data(), pair_->nbr(),
                                                       pair_->weights.data(), pair_->deltaCoeffs.data(),
                                                       pair_->magSf.data(), pair_->corrVecX.data(),
                                                       pair_->corrVecY.data(), pair_->corrVecZ.data(), muC_.data(),
                                                       F.Ux.data(), F.Uy.data(), F.Uz.data(), G, pairNonOrth_,
                                                       tau ? tauPair_[0].data() : nullptr,
                                                       tau ? tauPair_[1].data() : nullptr,
                                                       tau ? tauPair_[2].data() : nullptr, X.aUxC.data(),
                                                       X.aUyC.data(), X.aUzC.data(),
                                                       uJump_[0] ? uJump_[0]->data() : nullptr,
                                                       uJump_[1] ? uJump_[1]->data() : nullptr,
                                                       uJump_[2] ? uJump_[2]->data() : nullptr, sigmaPair_.data());
        cudaCheck(cudaGetLastError(), "sigmaDotU on the pair");
        addPairDiv(sigmaPair_, divSigma_);
    }
    return divSigma_;
}

void ViscousCorrectors::solveE(DeviceFields& F, const DeviceBoundary& dbT, scalar rDeltaT, StepReport& rep,
                               const DeviceBuffer<scalar>* rDT)
{
    if (sutherland_)   // alphaEff = thermo.alphahe() after the first thermo.correct() of the step (:266)
    {
        const bool at = turb_ && control_ != controlRasNoAlphat;
        sutherlandKernel<<<blocksFor(nC_), kTPB>>>(nC_, cs_.gas, F.T.data(), nullptr, nullptr, alphaC_.data(), nullptr,
                                                   nullptr, at ? turb_->alphat().data() : nullptr);
        if (nB_)
            sutherlandKernel<<<blocksFor(nB_), kTPB>>>(nB_, cs_.gas, F.TB.data(), nullptr, nullptr, alphaB_.data(),
                                                        negAlphaB_.data(), TbGamma_ ? TbGamma_->data() : nullptr,
                                                        at ? turb_->alphatB().data() : nullptr);
        cudaCheck(cudaGetLastError(), "sutherland alphahe");
        rebuildLaplacian(alphaC_, lapDiagE_, negUpperE_, alphaF_);
    }
    if (rDT)   // localEuler (milestone I)
    {
        deviceLocalEulerFvmDdtRho(*rDT, F.rho, rho0_, e0_, dm_.V, diagD_, srcE_);
        deviceLocalEulerFvcDdtRhoSub(*rDT, F.rho, F.e, rho0_, e0_, dm_.V, srcE_);
    }
    else
    {
        if (V0_)   // a moving mesh (milestone K)
        {
            deviceEulerFvmDdtRhoMoving(rDeltaT, F.rho, rho0_, e0_, dm_.V, *V0_, diagD_, srcE_);
            deviceEulerFvcDdtRhoSubMoving(rDeltaT, F.rho, F.e, rho0_, e0_, dm_.V, *V0_, srcE_);
        }
        else
        {
            deviceEulerFvmDdtRho(rDeltaT, F.rho, rho0_, e0_, dm_.V, diagD_, srcE_);
            deviceEulerFvcDdtRhoSub(rDeltaT, F.rho, F.e, rho0_, e0_, dm_.V, srcE_);
        }
    }
    const scalar* corr = nullptr;
    if (nonOrth_)
    {
        const DeviceBuffer<scalar>* vol[1] = {&F.e};
        const DeviceBuffer<scalar>* bv[1] = {&F.eB};
        deviceGaussGradFused(dm_, 1, vol, bv, &ge_[0], &ge_[1], &ge_[2]);
        addPairGrad(1, vol, &ge_[0], &ge_[1], &ge_[2], eJump_);
        deviceLaplacianCorrFlux(dm_, alphaF_, ge_[0], ge_[1], ge_[2], ffc_);
        deviceFaceDivSource(dm_, ffc_, lapCorr_);
        addPairCorr(sutherland_ ? &alphaC_ : nullptr, alphaEff_, ge_[0], ge_[1], ge_[2], lapCorr_);
        corr = lapCorr_.data();
    }
    diagE_.resize(nC_);
    finishMatrixKernel<<<blocksFor(nC_), kTPB>>>(nC_, diagD_.data(), lapDiagE_.data(), corr, dm_.V.data(), nullptr,
                                                 diagE_.data(), srcE_.data());
    cudaCheck(cudaGetLastError(), "e corrector matrix");
    iCe_.resize(nB_);
    bCe_.resize(nB_);
    if (nB_)
    {
        energyPatchCoeffsKernel<<<blocksFor(nB_), kTPB>>>(nB_, -alphaEff_, sutherland_ ? negAlphaB_.data() : nullptr,
                                                          dm_.bndIsEmpty.data(), Tconstraint_.data(),
                                                          dbT.bcType.data(), dbT.magSf.data(), dbT.deltaCoeffs.data(),
                                                          F.eB.data(), iCe_.data(), bCe_.data(),
                                                          dbT.valueFraction.size() ? dbT.valueFraction.data() : nullptr,
                                                          eRef_ ? eRef_->data() : nullptr,
                                                          eGrad_ ? eGrad_->data() : nullptr);
        cudaCheck(cudaGetLastError(), "e patch coefficients");
    }
    // useImplicit's faces out of the diagonal and source the fold adds, as addBoundaryDiag and addBoundarySource leave
    // them (the constructor has why); account() and boundaryInflow() then read the matrix the solve had
    if (implicitOutE_.size())
    {
        implicitOutEKernel<<<blocksFor(nB_), kTPB>>>(
            nB_,
            implicitOutE_.data(),
            iCe_.data(),
            bCe_.data());
        cudaCheck(cudaGetLastError(), "useImplicit faces out of e");
    }
    deviceFold(dm_, diagE_, srcE_, iCe_, bCe_, diagCE_, bE_);
    if (pair_)
    {
        addPairLaplacian(sutherland_ ? &alphaC_ : nullptr, alphaEff_, diagCE_, cycE_);
        // e's energyJump: subtracted from the neighbour where the operand is e itself (DeviceLduView::cycJump)
        AE_ = deviceLduViewPair(dm_, diagCE_, negUpperE_, negUpperE_, *pair_, eJump_ ? eJump_->data() : nullptr,
                                &cycE_);
    }
    else
    {
        AE_ = deviceLduView(dm_, diagCE_, negUpperE_, negUpperE_);
    }
    deviceNormFactorInto(AE_, F.e, bE_, ones_, dnfE_);
    GSFusedComponent comp{&AE_, &bE_, &F.e, 1.0, dnfE_.data()};
    DeviceSolverPerf perf;
    const SmoothSolveControls& c = cs_.solveE;
    copyD2D(xp_[3], F.e);
    deviceSymGaussSeidelFused(1, &comp, c.tolerance, c.relTol, c.maxIter, c.minIter, c.nSweeps, c.symmetric, &perf);
    if (!rDT)
    {
        const DeviceBuffer<scalar>* sc[3] = {&F.e, nullptr, nullptr};
        account(3, AE_, F.e, bE_, F.rho, iCe_, bCe_, nullptr, rDeltaT, sc);
    }
    if (rep.nSolves < 6)
    {
        SolveLine& l = rep.solves[rep.nSolves++];
        std::strncpy(l.field, "e", sizeof(l.field) - 1);
        l.initialResidual = perf.initialResidual;
        l.finalResidual = perf.finalResidual;
        l.nIterations = perf.nIterations;
    }
}

void ViscousCorrectors::boundaryInflow(const DeviceFields& F, scalar deltaT, DeviceBuffer<double>& inflow)
{
    if (!nB_) return;
    const bool tau = (control_ != controlNoTauMC);
    const bool sig = (control_ != controlNoSigmaDotU);
    auto p = [&](int k, const DeviceBuffer<scalar>* a) { return valid_[k] ? a[k].data() : nullptr; };
    viscousInflowKernel<<<blocksFor(nB_), kTPB>>>(nB_, deltaT, dm_.bndIsEmpty.data(), bCell_.data(), valid_[0],
                                                  valid_[1], valid_[2], p(0, iC_), p(0, bC_), p(1, iC_), p(1, bC_),
                                                  p(2, iC_), p(2, bC_), F.Ux.data(), F.Uy.data(), F.Uz.data(),
                                                  tau ? dTauB_[0].data() : nullptr, tau ? dTauB_[1].data() : nullptr,
                                                  tau ? dTauB_[2].data() : nullptr, sig ? sigmaB_.data() : nullptr,
                                                  iCe_.data(), bCe_.data(), F.e.data(), inflow.data());
    cudaCheck(cudaGetLastError(), "viscous inflow");
}

} // namespace rhoCentral
} // namespace gpu
} // namespace brae
