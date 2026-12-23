// cf GPU offload -- per-iteration flow BC value updates (updateCoeffs): the BC state that changes with the flux/
// velocity each SIMPLE iteration -- inletOutlet/outletInlet, mixed freestream, pressureInletOutletVelocity,
// slip/symmetry, totalPressure, and the HbyA constraints at slip/mixed faces. Split from device_boundary.cu
// (the BC matrix/flux contributions are in device_boundary_assembly.cu). Shared decls: device_boundary.cuh.
#include "device_boundary.cuh"
#include "device_blas.cuh"   // deviceDotInto / deviceSumMagInto: FP-9 keeps the inlet reduction on the device
#include "device_mesh.cuh"   // DeviceMesh: deviceRefreshBoundaryGeometry
#include <map>
#include <cstdio>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>
#include <cuda_runtime.h>

namespace brae {

namespace {
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }


// inletOutlet/outletInlet updateCoeffs: valueFraction is BINARY from the flux sign. inletOutlet -> inflow
// (phi<0) = fixedValue; outletInlet (freestreamPressure) -> the OPPOSITE: outflow (phi>=0) = fixedValue.
__global__
void ioUpdateKernel(
    int n,
    const label* __restrict__ ioMask,
    const label* __restrict__ oioMask,
    const scalar* __restrict__ phiB,
    label* __restrict__ bcType,
    label* __restrict__ ioFresh)   // cleared here: from now on the coefficients are the last evaluate
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (ioMask[i])       bcType[i] = (phiB[i] <  0.0) ? 1 : 0;            // inflow = fixedValue(inletValue)
    else if (oioMask[i]) bcType[i] = (phiB[i] >= 0.0) ? 1 : 0;            // outflow = fixedValue(outletValue)
    else return;
    if (ioFresh) ioFresh[i] = 0;
}


// fv_patch.cu's patch deltaCoeffs on the moved mesh: nHat = Sf/magSf by division, then 1/|dot(Cf - C, nHat)| summed
// left to right, the host's order, with the products and sums rounded one by one (no contraction into an fma)
__global__
void boundaryGeometryKernel(
    int n,
    int nIf,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ magSfAll,
    const scalar* __restrict__ dBndX,
    const scalar* __restrict__ dBndY,
    const scalar* __restrict__ dBndZ,
    scalar* __restrict__ deltaCoeffs,
    scalar* __restrict__ magSf)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int f = nIf + i;
    const scalar m = magSfAll[f];
    const scalar nx = Sfx[f]/m;
    const scalar ny = Sfy[f]/m;
    const scalar nz = Sfz[f]/m;
    const scalar nd = __dadd_rn(__dadd_rn(__dmul_rn(dBndX[i], nx), __dmul_rn(dBndY[i], ny)), __dmul_rn(dBndZ[i], nz));
    deltaCoeffs[i] = 1.0/fabs(nd);
    magSf[i] = m;
}


// mixed freestream updateCoeffs: vf = 0.5 -/+ 0.5*(U.n)/|U|. The normal flux U.n = phi_b/|Sf| is exact; |U| is the
// LOCAL adjacent-cell speed (OF uses the patch |U|; the cell value ~= it and avoids the vf circularity). Using the
// freestream |Uinf| instead is fine at a true far field but mis-scales an outlet whose speed != |Uinf|. Continuous
// in the flow angle (not a binary switch); at grazing faces (phi~0) vf->0.5 (the Robin midpoint OF uses).
__global__
void mixedUpdateKernel(
    int n,
    const label* __restrict__ maskU,
    const label* __restrict__ maskP,
    const label* __restrict__ fc,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ rhoBnd,   // compressible: phiB is a MASS flux, so U.n = phiB/(rho_b*|Sf|)
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ub0,     // EVALUATED patch velocity (OF's `Up`), not the cell value
    const scalar* __restrict__ Ub1,
    const scalar* __restrict__ Ub2,
    const scalar* __restrict__ nx,      // unit face normal
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ vfU0,
    scalar* __restrict__ vfU1,
    scalar* __restrict__ vfU2,
    scalar* __restrict__ vfP,
    int doU,
    int doP,
    int upAverage,
    label* __restrict__ zeroUpFace)   // the lowest face whose patch velocity is zero, n when none (see the wrapper)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const bool mu = maskU[i] && doU, mp = maskP[i] && doP;
    if (!mu && !mp) return;
    // OF, exactly:
    //   freestreamVelocity  valueFraction = 0.5 - 0.5*(Up & nf)/mag(Up)   (…VelocityFvPatchVectorField.C:106)
    //   freestreamPressure  valueFraction = 0.5 + 0.5*(Up & nf)/mag(Up)   (…PressureFvPatchScalarField.C:119)
    // where Up is the PATCH velocity -- the same vector in both the dot product and the magnitude, so the
    // ratio is a genuine direction cosine in [-1,1].
    //
    // brae previously formed it from mixed quantities: the normal component came from the face FLUX and
    // the magnitude from the ADJACENT CELL speed. Those disagree wherever the patch and cell velocities
    // differ, so the ratio was not a cosine, needed clamping to stay in range, and drifted from OF's
    // continuous Robin blend at exactly the angles the blend exists to handle.
    const scalar ubx = Ub0[i], uby = Ub1[i], ubz = Ub2[i];
    const scalar mUb = sqrt(ubx*ubx + uby*uby + ubz*ubz);
    // OpenFOAM divides by mag(Up) with no guard (both lines above): a face whose patch velocity is zero has no
    // valueFraction, so it is reported for the wrapper to refuse. The velocity under OpenFOAM-13's average has its own
    // fallback, below.
    if (mUb == 0.0 && (mp || !upAverage))
    {
        atomicMin(zeroUpFace, i);
    }
    scalar ct = (ubx*nx[i] + uby*ny[i] + ubz*nz[i]) / fmax(mUb, 1e-30);
    ct = fmin(fmax(ct, -1.0), 1.0);   // |cos| <= 1 analytically; the clamp is only against roundoff now
    if (mu)   // velocity sign
    {
        scalar vfu = 0.5 - 0.5 * ct;
        // OpenFOAM-13's freestreamVelocity takes Up = 0.5*(patchInternalField() + *this) and falls back to 0.5
        // where |Up| <= vSmall (OpenFOAM-13 freestreamVelocityFvPatchVectorField.C); its freestreamPressure
        // keeps the patch value alone, as v2412's both do.
        if (upAverage)
        {
            const int c = fc[i];
            const scalar ax = 0.5 * (Ux[c] + ubx), ay = 0.5 * (Uy[c] + uby), az = 0.5 * (Uz[c] + ubz);
            const scalar mA = sqrt(ax*ax + ay*ay + az*az);
            vfu = (mA > 1e-300) ? 0.5 - 0.5 * (ax*nx[i] + ay*ny[i] + az*nz[i]) / mA : 0.5;
        }
        vfU0[i] = vfu;
        vfU1[i] = vfu;
        vfU2[i] = vfu;
    }
    if (mp) vfP[i] = 0.5 + 0.5 * ct;                                                              // pressure sign
}


// pressureInletOutletVelocity updateCoeffs (directionMixed,
// pressureInletOutletVelocityFvPatchVectorField.C:170-184): per piov face, from the flux sign. Outflow
// (phi >= 0): valueFraction 0, every component zeroGradient (bcType 0). Inflow (phi < 0): valueFraction
// = I - nn, and the transform coefficients OpenFOAM derives
// from it -- transformFvPatchField.C:95-135 with snGradTransformDiag_k = sqrt|vf_kk| = sqrt(1 - n_k^2)
// (directionMixedFvPatchField.C:180-200): valueIC 1 - d_k, gradIC -dc*d_k, value n(n.U_cell) -- are the
// mixed (cat 5) kernels' with
//     vf_k  = d_k
//     ref_k = (value_k - (1 - d_k)*U_c[k]) / d_k
// so that the blend vf*ref + (1 - vf)*U_c reproduces the value exactly; the same construction the wedge
// uses. A component with d_k = 0 (the normal axis of an axis-aligned face) is pure zeroGradient and is
// typed 0 rather than divided by zero.
//
// This kernel used to type every inflow component fixedValue at n(n.U_cell): the normal component then
// entered the momentum matrix as an explicit, lagged copy of the cell where OpenFOAM couples it as
// zeroGradient, and the tangential ones as fixedValue 0 by accident of the same rule. With the patch
// VALUES already OpenFOAM's, rhoTP at t=1 read device U 2.3e-01 relL2 against OpenFOAM before this.
__device__ __forceinline__
void piovComponent(
    scalar  d,
    scalar  value,
    scalar  uc,
    label*  ty,
    scalar* vf,
    scalar* ref)
{
    if (d > scalar(0))
    {
        *ty  = 5;
        *vf  = d;
        *ref = (value - (scalar(1) - d) * uc) / d;
    }
    else
    {
        *ty  = 0;
        *vf  = scalar(0);
        *ref = scalar(0);
    }
}

__global__
void piovUpdateKernel(
    int n,
    const label* __restrict__ piov,
    const label* __restrict__ fc,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    label* __restrict__ ty0,
    label* __restrict__ ty1,
    label* __restrict__ ty2,
    scalar* __restrict__ vf0,
    scalar* __restrict__ vf1,
    scalar* __restrict__ vf2,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    int     directionMixed,
    // the patch's refValue per face, or null where no patch carries a tangentialVelocity
    const scalar* __restrict__ rvx,
    const scalar* __restrict__ rvy,
    const scalar* __restrict__ rvz)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !piov[i]) return;

    if (piov[i] >= 2 && rvx)
    {
        // fixedNormalInletOutletVelocity (piovMask 2, or 3 with fixTangentialInflow), its updateCoeffs and evaluate
        // (fixedNormalInletOutletVelocityFvPatchVectorField.C:155-176): valueFraction n n, the normal component fixed
        // to n (n & refValue) and the tangential ones the cell's -- fixedNormalSlip's descriptor -- and with
        // fixTangentialInflow on an inflow face valueFraction I, every component fixed to refValue -- partialSlip's at
        // fraction 1. Both through transformSlipComponents, as the slip faces' update forms them.
        const int c = fc[i];
        // piovMask 4: the fail-proof's every-face fixedValue (FixedNormalInletOutletVelocityPatchField::fixEveryComponent)
        const bool fixAll = piov[i] == 4 || (piov[i] == 3 && phiB[i] < 0.0);
        const scalar v = fixAll ? scalar(1) : scalar(0);
        const scalar un = fixAll ? scalar(0) : nx[i]*rvx[i] + ny[i]*rvy[i] + nz[i]*rvz[i];
        scalar vfk[3];
        scalar refk[3];
        scalar valk[3];
        transformSlipComponents(
            nx[i],
            ny[i],
            nz[i],
            Ux[c],
            Uy[c],
            Uz[c],
            v,
            rvx[i],
            rvy[i],
            rvz[i],
            un,
            vfk,
            refk,
            valk);
        ty0[i] = 5;
        ty1[i] = 5;
        ty2[i] = 5;
        vf0[i] = vfk[0];
        vf1[i] = vfk[1];
        vf2[i] = vfk[2];
        r0[i] = refk[0];
        r1[i] = refk[1];
        r2[i] = refk[2];
        return;
    }

    if (phiB[i] >= 0.0)   // outflow -> zeroGradient on every component
    {
        ty0[i] = ty1[i] = ty2[i] = 0;
        vf0[i] = vf1[i] = vf2[i] = scalar(0);
        return;
    }
    const int c = fc[i];
    const scalar Un = nx[i] * Ux[c] + ny[i] * Uy[c] + nz[i] * Uz[c];         // n . U_cell
    if (!directionMixed)
    {
        // The typing this kernel had before item 19: every inflow component fixedValue at n(n.U_cell).
        // Kept for the FROZEN incompressible driver (device_simple_foam.cu), whose flux and matrix
        // machinery grew up around it: with the directionMixed typing below, validation/piov moved
        // from U 1.1459e-04 / p 1.0915e-03 against OpenFOAM's converged answer to 1.4911e-03 / 1.2878e-02
        // (bisected 2026-09-03 with the host class held new: the kernel alone), while the rhoSimpleFoam
        // mirror, which re-evaluates the patch where OpenFOAM does, went to 1e-12 with it. The mirror
        // asks for the directionMixed form explicitly; the legacy call site does not.
        ty0[i] = ty1[i] = ty2[i] = 1;
        vf0[i] = vf1[i] = vf2[i] = scalar(1);
        r0[i] = nx[i] * Un;
        r1[i] = ny[i] * Un;
        r2[i] = nz[i] * Un;
        return;
    }
    const scalar dx = sqrt(fmax(scalar(0), scalar(1) - nx[i] * nx[i]));
    const scalar dy = sqrt(fmax(scalar(0), scalar(1) - ny[i] * ny[i]));
    const scalar dz = sqrt(fmax(scalar(0), scalar(1) - nz[i] * nz[i]));
    if (rvx)
    {
        // WITH A refValue: directionMixed's evaluate term for term, (vf & refValue) + ((I - vf) & U_cell)
        // with vf = I - n n, written as the host's inflowValueWithRef writes it (fv_patch_field.cuh) so the
        // two arms round alike. The COEFFICIENTS depend on vf alone and are the ones below.
        const scalar one = scalar(1);
        const scalar vxx = one * (one - nx[i] * nx[i]);
        const scalar vxy = one * (-(nx[i] * ny[i]));
        const scalar vxz = one * (-(nx[i] * nz[i]));
        const scalar vyy = one * (one - ny[i] * ny[i]);
        const scalar vyz = one * (-(ny[i] * nz[i]));
        const scalar vzz = one * (one - nz[i] * nz[i]);
        const scalar ixx = one - vxx;
        const scalar ixy = -vxy;
        const scalar ixz = -vxz;
        const scalar iyy = one - vyy;
        const scalar iyz = -vyz;
        const scalar izz = one - vzz;
        const scalar ax = vxx * rvx[i] + vxy * rvy[i] + vxz * rvz[i];
        const scalar ay = vxy * rvx[i] + vyy * rvy[i] + vyz * rvz[i];
        const scalar az = vxz * rvx[i] + vyz * rvy[i] + vzz * rvz[i];
        const scalar bx = ixx * Ux[c] + ixy * Uy[c] + ixz * Uz[c];
        const scalar by = ixy * Ux[c] + iyy * Uy[c] + iyz * Uz[c];
        const scalar bz = ixz * Ux[c] + iyz * Uy[c] + izz * Uz[c];
        piovComponent(dx, ax + bx, Ux[c], &ty0[i], &vf0[i], &r0[i]);
        piovComponent(dy, ay + by, Uy[c], &ty1[i], &vf1[i], &r1[i]);
        piovComponent(dz, az + bz, Uz[c], &ty2[i], &vf2[i], &r2[i]);
        return;
    }
    piovComponent(dx, nx[i] * Un, Ux[c], &ty0[i], &vf0[i], &r0[i]);
    piovComponent(dy, ny[i] * Un, Uy[c], &ty1[i], &vf1[i], &r1[i]);
    piovComponent(dz, nz[i] * Un, Uz[c], &ty2[i], &vf2[i], &r2[i]);
}


// slip/symmetry updateCoeffs (OF basicSymmetry, general normal): per symMask face, per component k set the mixed
// valueFraction vf_k = |n_k| and ref_k = U_c[k] - sign(n_k)*(n.U_c). The cat-5 kernels then give valueIC_k = 1-|n_k|,
// gradIC_k = -dc*|n_k|, value = U_c - n(n.U_c), OF's symmetry coeffs. sign(0)=0 -> tangential (n_k=0) is zeroGradient.
__global__
void symUpdateKernel(
    int n,
    const label* __restrict__ sym,
    const label* __restrict__ fc,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    scalar* __restrict__ vf0,
    scalar* __restrict__ vf1,
    scalar* __restrict__ vf2,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    const scalar* __restrict__ slipV,
    const scalar* __restrict__ slipRx,
    const scalar* __restrict__ slipRy,
    const scalar* __restrict__ slipRz,
    const scalar* __restrict__ slipUn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sym[i]) return;

    const int c = fc[i];
    // partialSlip / fixedNormalSlip (symMask 2): their descriptor from the cell velocity (device_boundary.cuh)
    if (sym[i] == 2 && slipV)
    {
        scalar f[3];
        scalar r[3];
        scalar v[3];
        transformSlipComponents(nx[i], ny[i], nz[i], Ux[c], Uy[c], Uz[c], slipV[i], slipRx[i], slipRy[i], slipRz[i],
                                slipUn[i], f, r, v);
        vf0[i] = f[0];
        vf1[i] = f[1];
        vf2[i] = f[2];
        r0[i] = r[0];
        r1[i] = r[1];
        r2[i] = r[2];
        return;
    }
    const scalar nU = nx[i] * Ux[c] + ny[i] * Uy[c] + nz[i] * Uz[c];               // n . U_cell
    const scalar sgx = (nx[i] > 0) - (nx[i] < 0), sgy = (ny[i] > 0) - (ny[i] < 0), sgz = (nz[i] > 0) - (nz[i] < 0);
    vf0[i] = fabs(nx[i]);
    vf1[i] = fabs(ny[i]);
    vf2[i] = fabs(nz[i]);
    r0[i] = Ux[c] - sgx * nU;
    r1[i] = Uy[c] - sgy * nU;
    r2[i] = Uz[c] - sgz * nU;
}


// constrainHbyA at slip/symmetry faces: the wall flux must be 0 (no penetration), so HbyA_b = HbyA_c - n(n.HbyA_c)
// (tangential projection) -> phiHbyA_b = HbyA_b.Sf = |Sf|(HbyA_b.n) = 0. The cat-5 deviceBCValue blends `ref` (built
// from U, not HbyA), which is NOT the HbyA projection on an angled wall, so override it here. (Axis-aligned already
// gets 0 from ref_normal=0, so this is a no-op there.)
__global__
void symHbyAKernel(
    int n,
    const label* __restrict__ sym,
    const label* __restrict__ fc,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ Hx,
    const scalar* __restrict__ Hy,
    const scalar* __restrict__ Hz,
    scalar* __restrict__ hxb,
    scalar* __restrict__ hyb,
    scalar* __restrict__ hzb,
    const scalar* __restrict__ slipV,
    const scalar* __restrict__ slipRx,
    const scalar* __restrict__ slipRy,
    const scalar* __restrict__ slipRz,
    const scalar* __restrict__ slipUn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !sym[i]) return;

    const int c = fc[i];
    // partialSlip / fixedNormalSlip (symMask 2): U_b itself, whose normal part v*(n & R) + un carries the wall flux
    // (constrainHbyA on a non-assignable patch); the caller hands U's cells here, as for symmetry
    if (sym[i] == 2 && slipV)
    {
        scalar f[3];
        scalar r[3];
        scalar v[3];
        transformSlipComponents(nx[i], ny[i], nz[i], Hx[c], Hy[c], Hz[c], slipV[i], slipRx[i], slipRy[i], slipRz[i],
                                slipUn[i], f, r, v);
        hxb[i] = v[0];
        hyb[i] = v[1];
        hzb[i] = v[2];
        return;
    }
    const scalar nH = nx[i] * Hx[c] + ny[i] * Hy[c] + nz[i] * Hz[c];
    hxb[i] = Hx[c] - nx[i] * nH;
    hyb[i] = Hy[c] - ny[i] * nH;
    hzb[i] = Hz[c] - nz[i] * nH;
}


// at mixed faces, overwrite the HbyA boundary value with the U boundary value (constrainHbyA at fixesValue patches).
__global__
void selectMixedKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ ux,
    const scalar* __restrict__ uy,
    const scalar* __restrict__ uz,
    scalar* __restrict__ hx,
    scalar* __restrict__ hy,
    scalar* __restrict__ hz)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && mask[i]) { hx[i] = ux[i]; hy[i] = uy[i]; hz[i] = uz[i]; }
}


// at inletOutlet faces, put back the zero-gradient (extrapolated) HbyA -- see deviceExtrapolateIOHbyA.
__global__
void selectIOKernel(
    int n,
    const label* __restrict__ ioMask,
    const scalar* __restrict__ ex,
    const scalar* __restrict__ ey,
    const scalar* __restrict__ ez,
    scalar* __restrict__ hx,
    scalar* __restrict__ hy,
    scalar* __restrict__ hz)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ioMask[i]) { hx[i] = ex[i]; hy[i] = ey[i]; hz[i] = ez[i]; }
}


// totalPressure (OF totalPressureFvPatchScalarField::updateCoeffs). OF branches on the DIMENSIONS of p:
//
//   kinematic p (incompressible):  p = p0 - 0.5*neg(phi)*magSqr(U)
//   absolute p, psi "none":        p = p0 - 0.5*RHO*neg(phi)*magSqr(U)      <- rhoBnd supplies the rho
//
// The rho factor is not optional on a compressible case: it is the difference between a dynamic head in
// m2/s2 and one in Pa. Passing rhoBnd = null gives the incompressible form, bit-identical to before.
// (OF's third branch, the high-speed isentropic form with a named psi and gamma, is NOT implemented --
// readThermoCoeffs-style refusal happens at load rather than silently running the low-speed form.)
__global__
void tpUpdateKernel(
    int n,
    const label* __restrict__ tpMask,
    const scalar* __restrict__ p0,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ Uxb,
    const scalar* __restrict__ Uyb,
    const scalar* __restrict__ Uzb,
    const scalar* __restrict__ rhoBnd,   // compressible: rho at the face; null -> kinematic (incompressible)
    scalar* __restrict__ refValue)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !tpMask[i]) return;

    const scalar u2 = Uxb[i]*Uxb[i] + Uyb[i]*Uyb[i] + Uzb[i]*Uzb[i];
    const scalar rw = rhoBnd ? rhoBnd[i] : scalar(1);
    refValue[i] = p0[i] - 0.5 * rw * (phiB[i] < 0.0 ? 1.0 : 0.0) * u2;   // neg(phi)=inflow -> static = total - dynamic head
}

__global__
void tpRelaxKernel(
    int n,
    const label* __restrict__ tpMask,
    const scalar* __restrict__ prevIter,
    scalar alpha,
    scalar* __restrict__ refValue)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !tpMask[i]) return;

    // GeometricField::relax: prevIter + alpha*(value - prevIter), the same order of operations
    refValue[i] = prevIter[i] + alpha * (refValue[i] - prevIter[i]);
}
} // namespace


// flowRateInletVelocity, massFlowRate form (OF flowRateInletVelocityFvPatchVectorField::updateValues,
// extrapolateProfile false):  avgU = -flowRate/gSum(rho*magSf);  U_b = avgU*n.
//
// avgU is a single patch-wide scalar, computed by the caller as -mdot/dot(rhoBnd, maskedMagSf) -- the
// mask makes that dot product exactly OF's gSum over this patch. Faces outside the patch have mask 0
// and are left untouched.
__global__
void frUpdateKernel(
    int n,
    const scalar* __restrict__ mask,
    scalar avgU,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ refX,
    scalar* __restrict__ refY,
    scalar* __restrict__ refZ,
    // The patch VALUE, where the caller keeps one. flowRateInletVelocity::updateValues ends with
    // `operator==(avgU*n)` (flowRateInletVelocityFvPatchVectorField.C:194-196), and fvPatchField's
    // operator== is Field::operator=, an outright assignment of the value -- not a refValue that some
    // later evaluate turns into one. Writing only the coefficient side leaves every consumer that reads
    // the STORED boundary value differentiating against the file's seed. See deviceUpdateFlowRateInlet.
    scalar* __restrict__ valX,
    scalar* __restrict__ valY,
    scalar* __restrict__ valZ)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mask[i] <= scalar(0)) return;
    refX[i] = avgU * nx[i];
    refY[i] = avgU * ny[i];
    refZ[i] = avgU * nz[i];
    if (valX) { valX[i] = refX[i]; valY[i] = refY[i]; valZ[i] = refZ[i]; }
}

// FP-9: THE SAME UPDATE WITH avgU ON THE DEVICE.
//
// avgU is -flowRate/gSum(rho*magSf), and the sum is a reduction. Reading it to the host to pass it as
// a kernel argument costs a blocking copy per inlet patch per iteration -- measured on squareBend as
// one gap of 463 us between the reduction and this kernel, with the GPU idle across it. Nothing here
// needs the number on the host: the reduction writes a device scalar, a one-thread kernel turns it
// into avgU, and this kernel reads it. Slot 1 carries the validity the host path's `continue` expresses
// (DeviceSimpleSolver's flow-rate update, `sumRhoA <= 0`): a non-positive sum leaves the patch untouched
// rather than writing zeros into it. That guard is brae's own: OpenFOAM divides by the sum as it is
// (flowRateInletVelocityFvPatchVectorField.C:195).
__global__
void frAvgUKernel(scalar mdot, const scalar* __restrict__ sum, scalar* __restrict__ out)
{
    if (threadIdx.x || blockIdx.x) return;
    const scalar s = *sum;
    out[0] = (s > scalar(0)) ? (-mdot / s) : scalar(0);
    out[1] = (s > scalar(0)) ? scalar(1) : scalar(0);
}

__global__
void frUpdateDevKernel(
    int n,
    const scalar* __restrict__ mask,
    const scalar* __restrict__ avgU,      // [0] the value, [1] non-zero when the sum was positive
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ refX,
    scalar* __restrict__ refY,
    scalar* __restrict__ refZ,
    scalar* __restrict__ valX,
    scalar* __restrict__ valY,
    scalar* __restrict__ valZ)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mask[i] <= scalar(0) || avgU[1] == scalar(0)) return;
    const scalar a = avgU[0];
    refX[i] = a * nx[i];
    refY[i] = a * ny[i];
    refZ[i] = a * nz[i];
    if (valX) { valX[i] = refX[i]; valY[i] = refY[i]; valZ[i] = refZ[i]; }
}


void deviceUpdateFlowRateInletDev(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& maskMagSf,
    scalar mdot,
    bool isMass,
    const DeviceBuffer<scalar>& rhoBnd,
    const DeviceBuffer<scalar>& nx,
    const DeviceBuffer<scalar>& ny,
    const DeviceBuffer<scalar>& nz,
    DeviceBuffer<scalar>* UxBnd,
    DeviceBuffer<scalar>* UyBnd,
    DeviceBuffer<scalar>* UzBnd)
{
    const int n = dbU.comp[0].n;
    if (n == 0) return;
    // Per patch, kept: the two scalars this needs on the device, and the reduction's own slot.
    static auto& cache = *new std::map<const void*, DeviceBuffer<scalar>>();
    DeviceBuffer<scalar>& w = cache[static_cast<const void*>(&maskMagSf)];
    w.resize(3);                                   // [0] sum, [1] avgU, [2] valid
    if (isMass) deviceDotInto(rhoBnd, maskMagSf, w.data());
    else        deviceSumMagInto(maskMagSf, w.data());
    frAvgUKernel<<<1, 32>>>(mdot, w.data(), w.data() + 1);
    cudaCheck(cudaGetLastError(), "frAvgU");
    const bool haveVal = UxBnd && UyBnd && UzBnd
                      && static_cast<int>(UxBnd->size()) == n
                      && static_cast<int>(UyBnd->size()) == n
                      && static_cast<int>(UzBnd->size()) == n;
    if (n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    frUpdateDevKernel<<<nBlocks(n), TPB>>>(n, maskMagSf.data(), w.data() + 1, nx.data(), ny.data(), nz.data(),
                                           dbU.comp[0].refValue.data(),
                                           dbU.comp[1].refValue.data(),
                                           dbU.comp[2].refValue.data(),
                                           haveVal ? UxBnd->data() : nullptr,
                                           haveVal ? UyBnd->data() : nullptr,
                                           haveVal ? UzBnd->data() : nullptr);
    cudaCheck(cudaGetLastError(), "frUpdateDev");
}


void deviceUpdateFlowRateInlet(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& maskMagSf,
    scalar avgU,
    const DeviceBuffer<scalar>& nx,
    const DeviceBuffer<scalar>& ny,
    const DeviceBuffer<scalar>& nz,
    DeviceBuffer<scalar>* UxBnd,
    DeviceBuffer<scalar>* UyBnd,
    DeviceBuffer<scalar>* UzBnd)
{
    const int n = dbU.comp[0].n;
    if (n == 0) return;
    // All three or none: a caller that kept one stale component inside one gradient would be worse than
    // a caller that kept all three, because the error would not even be a velocity.
    const bool haveVal = UxBnd && UyBnd && UzBnd
                      && static_cast<int>(UxBnd->size()) == n
                      && static_cast<int>(UyBnd->size()) == n
                      && static_cast<int>(UzBnd->size()) == n;
    frUpdateKernel<<<nBlocks(n), TPB>>>(n, maskMagSf.data(), avgU, nx.data(), ny.data(), nz.data(),
                                        dbU.comp[0].refValue.data(),
                                        dbU.comp[1].refValue.data(),
                                        dbU.comp[2].refValue.data(),
                                        haveVal ? UxBnd->data() : nullptr,
                                        haveVal ? UyBnd->data() : nullptr,
                                        haveVal ? UzBnd->data() : nullptr);
    cudaCheck(cudaGetLastError(), "frUpdate");
}

void deviceRefreshBoundaryGeometry(
    DeviceBoundary& db,
    const DeviceMesh& dm)
{
    if (db.n == 0) return;
    if (db.n != dm.nBndFaces
     || static_cast<int>(db.deltaCoeffs.size()) != db.n
     || static_cast<int>(db.magSf.size()) != db.n)
    {
        throw std::runtime_error(
            "brae: a device boundary holds " + std::to_string(db.n) + " faces and the device mesh "
            + std::to_string(dm.nBndFaces) + " boundary slots; the descriptor was not built on this mesh, so its "
            "geometry cannot follow the move.");
    }
    boundaryGeometryKernel<<<nBlocks(db.n), TPB>>>(db.n, dm.nInternalFaces, dm.Sfx.data(), dm.Sfy.data(),
                                                   dm.Sfz.data(), dm.magSf.data(), dm.dBndX.data(), dm.dBndY.data(),
                                                   dm.dBndZ.data(), db.deltaCoeffs.data(), db.magSf.data());
    cudaCheck(cudaGetLastError(), "boundaryGeometry");
}

void deviceUpdateInletOutlet(DeviceBoundary& db, const DeviceBuffer<scalar>& phiBnd)
{
    if (db.n == 0) return;
    ioUpdateKernel<<<nBlocks(db.n), TPB>>>(db.n, db.ioMask.data(), db.oioMask.data(), phiBnd.data(), db.bcType.data(),
                                           db.ioFresh.size() ? db.ioFresh.data() : nullptr);
    cudaCheck(cudaGetLastError(), "ioUpdate");
}


// WHICH `Up` freestreamVelocity takes. OpenFOAM v2412, the version brae ports, takes the patch's stored value
// (`const Field<vector>& Up = *this`, freestreamVelocityFvPatchVectorField.C:105); OpenFOAM-13 takes the mean
// of it and the adjacent cells (`0.5*(patchInternalField() + *this)`), a different boundary condition under the
// same name. A case written for OpenFOAM-13 and run under v2412's, as the boxy5 UAV staged by name, is another
// problem: OpenFOAM v2412 itself DIVERGED on it (-np 13: off OpenFOAM-13's lift by iteration 300, negative by
// 400), and brae with v2412's form diverged too (turbulence blow-up at iteration 327, colour order, H100).
// BRAE_FREESTREAM_VELOCITY_UP=average runs OpenFOAM-13's, and says so; `stored`, or unset, runs v2412's.
// Anything else is refused.
bool freestreamVelocityUpAverage()
{
    static const bool on = []()
    {
        const char* e = std::getenv("BRAE_FREESTREAM_VELOCITY_UP");
        const std::string v = e ? e : "";
        if (v.empty() || v == "stored") return false;
        if (v == "average")
        {
            std::fprintf(stderr, "brae NOTICE [approximated] freestreamVelocity Up: OpenFOAM-13's form, "
                                 "0.5*(patchInternalField() + *this) (BRAE_FREESTREAM_VELOCITY_UP=average); "
                                 "OpenFOAM v2412 takes the patch value alone\n");
            return true;
        }
        throw std::runtime_error("brae: BRAE_FREESTREAM_VELOCITY_UP='" + v + "' names no form of freestreamVelocity's "
                                 "Up. Accepted: `stored` (OpenFOAM v2412's *this, the default) or `average` "
                                 "(OpenFOAM-13's 0.5*(patchInternalField() + *this)).");
    }();
    return on;
}

void deviceUpdateMixedFreestream(
    DeviceVectorBoundary& dbU,
    DeviceBoundary& dbP,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>* rhoBnd,
    int which,
    const DeviceBuffer<scalar>* UbX,
    const DeviceBuffer<scalar>* UbY,
    const DeviceBuffer<scalar>* UbZ)
{
    const int n = dbP.n;
    if (n == 0) return;
    // OF's `Up` is the patch field's STORED value -- `const Field<vector>& Up = *this` -- the one its last
    // evaluate wrote. When the caller carries that (the rhoSimpleFoam mirror does, as f.UxBnd/UyBnd/UzBnd),
    // it is used verbatim. Re-evaluating here instead reads the cells AS THEY STAND NOW, which is the same
    // number only while they have not moved since that evaluate; on aerofoilNACA0012's farfield the two
    // differ by up to 8.1e-04, which enters gaussGrad's boundary sum and moves grad(U) in the inlet layer.
    const bool stored = UbX && UbY && UbZ
                     && UbX->size() == static_cast<std::size_t>(n)
                     && UbY->size() == static_cast<std::size_t>(n)
                     && UbZ->size() == static_cast<std::size_t>(n);
    DeviceBuffer<scalar> ub0, ub1, ub2;
    if (!stored)
    {
        deviceBCValue(dbU.comp[0], Ux, ub0);
        deviceBCValue(dbU.comp[1], Uy, ub1);
        deviceBCValue(dbU.comp[2], Uz, ub2);
    }
    const scalar* pub0 = stored ? UbX->data() : ub0.data();
    const scalar* pub1 = stored ? UbY->data() : ub1.data();
    const scalar* pub2 = stored ? UbZ->data() : ub2.data();
    if (n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    // only the freestream family's faces: a plain mixed keeps the valueFraction its dictionary gave (DeviceBoundary::freestreamMask)
    if (dbU.comp[0].freestreamMask.size() != static_cast<std::size_t>(n) || dbP.freestreamMask.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("brae: deviceUpdateMixedFreestream was handed a boundary built without its freestream mask");
    // OpenFOAM's freestreamVelocity and freestreamPressure divide by mag(Up) unguarded
    // (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119): where the patch
    // velocity is zero OpenFOAM's valueFraction is 0/0, NaN unless its floating-point trap stops the run. brae kept
    // 0.5 there, a blend OpenFOAM never forms, so the face is refused by name instead. MEASURED: OpenFOAM v2412 on the
    // bc_rows simpleFoam/freestreamVelocity fixture with the patch's value (0 0 0) runs on to Ux initial residual nan at
    // iteration 1 on an aarch64 host, whose trap does not fire. CONTROL BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF=1: the 0.5,
    // as before.
    static const bool zeroUpHalf = std::getenv("BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF") != nullptr;
    DeviceBuffer<label> zeroUpFace;
    zeroUpFace.copyFrom(std::vector<label>(1, static_cast<label>(n)));
    mixedUpdateKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].freestreamMask.data(), dbP.freestreamMask.data(), dbP.faceCell.data(),
                                           phiBnd.data(), dbP.magSf.data(),
                                           (rhoBnd && rhoBnd->size() == static_cast<std::size_t>(n)) ? rhoBnd->data() : nullptr,
                                           Ux.data(), Uy.data(), Uz.data(),
                                           pub0, pub1, pub2,
                                           dbU.nx.data(), dbU.ny.data(), dbU.nz.data(),
                                           dbU.comp[0].valueFraction.data(), dbU.comp[1].valueFraction.data(),
                                           dbU.comp[2].valueFraction.data(), dbP.valueFraction.data(),
                                           (which & 1) ? 1 : 0, (which & 2) ? 1 : 0,
                                           freestreamVelocityUpAverage() ? 1 : 0,
                                           zeroUpFace.data());
    cudaCheck(cudaGetLastError(), "mixedUpdate");
    const label firstZero = zeroUpFace.host()[0];
    if (firstZero < static_cast<label>(n) && !zeroUpHalf)
    {
        throw std::runtime_error(
            "brae: freestreamVelocity/freestreamPressure: the patch velocity is zero on a freestream face (boundary face "
            + std::to_string(firstZero) + "). OpenFOAM's valueFraction there is 0.5 -/+ 0.5*(Up & nf)/mag(Up) with "
            "mag(Up) = 0 (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119), "
            "which it does not guard; refused rather than taking 0.5.");
    }
}


void deviceUpdatePressureInletOutletVelocity(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    bool directionMixed)
{
    const int n = dbU.n;
    if (n == 0) return;
    const bool withRef = dbU.piovRef[0].size() == static_cast<std::size_t>(n);
    if (withRef && !directionMixed)
    {
        throw std::runtime_error(
            "brae: a pressureInletOutletVelocity patch carries a `tangentialVelocity` and this driver types "
            "its inflow fixedValue at n*(n.U_cell); only the directionMixed form carries the refValue.");
    }
    piovUpdateKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].piovMask.data(), dbU.comp[0].faceCell.data(), phiBnd.data(),
                                          dbU.nx.data(), dbU.ny.data(), dbU.nz.data(), Ux.data(), Uy.data(), Uz.data(),
                                          dbU.comp[0].bcType.data(), dbU.comp[1].bcType.data(), dbU.comp[2].bcType.data(),
                                          dbU.comp[0].valueFraction.data(), dbU.comp[1].valueFraction.data(),
                                          dbU.comp[2].valueFraction.data(),
                                          dbU.comp[0].refValue.data(), dbU.comp[1].refValue.data(), dbU.comp[2].refValue.data(),
                                          directionMixed ? 1 : 0,
                                          withRef ? dbU.piovRef[0].data() : nullptr,
                                          withRef ? dbU.piovRef[1].data() : nullptr,
                                          withRef ? dbU.piovRef[2].data() : nullptr);
    cudaCheck(cudaGetLastError(), "piovUpdate");
}


// wedge updateCoeffs (OF wedgeFvPatchField<vector>::evaluate). The mixed slot already holds the
// valueFraction d_k = 0.5*(1 - cellT_kk), which is pure geometry; what changes each step is the value,
//     target_k = (faceT & U_cell)_k
// and the mixed blend d*ref + (1-d)*U_c reproduces it with
//     ref_k = (target_k - (1 - d_k)*U_c[k]) / d_k .
// d_k is exactly zero on the AXIS component -- the rotation leaves it alone -- and there the blend is
// already pure zeroGradient, which equals target_k, so ref_k is multiplied by zero and left at zero
// rather than divided by it.
__global__
void wedgeUpdateKernel(
    int n,
    const label* __restrict__ wdg,
    const label* __restrict__ fc,
    const scalar* __restrict__ T,     // 9*n, row-major faceT per face
    const scalar* __restrict__ vf0, const scalar* __restrict__ vf1, const scalar* __restrict__ vf2,
    const scalar* __restrict__ Ux, const scalar* __restrict__ Uy, const scalar* __restrict__ Uz,
    scalar* __restrict__ r0, scalar* __restrict__ r1, scalar* __restrict__ r2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !wdg[i]) return;

    const int c = fc[i];
    const scalar u[3] = { Ux[c], Uy[c], Uz[c] };
    const scalar d[3] = { vf0[i], vf1[i], vf2[i] };
    scalar* r[3] = { r0 + i, r1 + i, r2 + i };
    for (int k = 0; k < 3; ++k)
    {
        const scalar tgt = T[9*i + 3*k + 0]*u[0] + T[9*i + 3*k + 1]*u[1] + T[9*i + 3*k + 2]*u[2];
        // ref = u + (tgt - u)/d, NOT (tgt - (1 - d)u)/d. They are the same algebraically and not at all
        // the same in floating point: d = 0.5*(1 - cos 2th) is ~1.9e-3 for OpenFOAM's recommended 2.5 deg
        // wedge, so the second form divides the difference of two nearly equal numbers by 2e-3 and
        // amplifies the cancellation ~500x. The rotation increment (tgt - u) is small and exact, so this
        // form carries no cancellation at all. Measured on movingCone: the spurious flux through the
        // wedge planes fell from 3.7e-10 to OpenFOAM's own 1e-11 level.
        *r[k] = (d[k] > scalar(1e-30)) ? (u[k] + (tgt - u[k]) / d[k]) : u[k];
    }
}

void deviceUpdateWedge(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& Ux,
                       const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz)
{
    const int n = dbU.n;
    if (n == 0 || dbU.comp[0].wedgeMask.size() == 0) return;
    wedgeUpdateKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].wedgeMask.data(), dbU.comp[0].faceCell.data(),
                                           dbU.comp[0].wedgeT.data(),
                                           dbU.comp[0].valueFraction.data(), dbU.comp[1].valueFraction.data(),
                                           dbU.comp[2].valueFraction.data(),
                                           Ux.data(), Uy.data(), Uz.data(),
                                           dbU.comp[0].refValue.data(), dbU.comp[1].refValue.data(),
                                           dbU.comp[2].refValue.data());
    cudaCheck(cudaGetLastError(), "updateWedge");
}


namespace {
// The wedge value of ANY vector field is that field's own rotated cell value -- not a blend against a
// refValue derived from some other field. OF gets this for free: fvMatrix::H() is constructed with psi's
// BC types, so H carries wedge patches and H.correctBoundaryConditions() rotates H itself; rAU's wedge is
// the SCALAR wedge (= zeroGradient), so HbyA_b = rAU_c*(faceT & H_c) = faceT & HbyA_c, and its flux
// through the wedge plane is then identically zero. Evaluating HbyA through U's refValue instead leaves a
// residual (faceT & U_c) - (faceT & HbyA_c) on every wedge face, which on movingCone's 3800 of them was a
// net leak the pressure equation answered with a fictitious inflow at the open end.
__global__
void wedgeFaceValueKernel(
    int n,
    const label* __restrict__ wdg,
    const label* __restrict__ fc,
    const scalar* __restrict__ T,     // 9*n, row-major faceT per face
    const scalar* __restrict__ fx, const scalar* __restrict__ fy, const scalar* __restrict__ fz,
    scalar* __restrict__ bx, scalar* __restrict__ by, scalar* __restrict__ bz)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !wdg[i]) return;

    const int c = fc[i];
    const scalar v[3] = { fx[c], fy[c], fz[c] };
    scalar* b[3] = { bx + i, by + i, bz + i };
    for (int k = 0; k < 3; ++k)
        *b[k] = T[9*i + 3*k + 0]*v[0] + T[9*i + 3*k + 1]*v[1] + T[9*i + 3*k + 2]*v[2];
}
} // namespace

void deviceWedgeFaceValue(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& fx,
    const DeviceBuffer<scalar>& fy,
    const DeviceBuffer<scalar>& fz,
    DeviceBuffer<scalar>& bx,
    DeviceBuffer<scalar>& by,
    DeviceBuffer<scalar>& bz)
{
    const int n = dbU.n;
    if (n == 0 || dbU.comp[0].wedgeMask.size() == 0) return;
    wedgeFaceValueKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].wedgeMask.data(), dbU.comp[0].faceCell.data(),
                                              dbU.comp[0].wedgeT.data(), fx.data(), fy.data(), fz.data(),
                                              bx.data(), by.data(), bz.data());
    cudaCheck(cudaGetLastError(), "wedgeFaceValue");
}


namespace {
// THE WEDGE'S gradientBoundaryCoeffs, which the mixed slot cannot carry. A wedge is emulated here as a
// mixed condition with ONE refValue, chosen by deviceUpdateWedge to reproduce OpenFOAM's VALUE,
// transform(faceT, pif). OpenFOAM's gradient coefficients come from a DIFFERENT expression
// (transformFvPatchField.C:95-136, wedgeFvPatchField.C snGrad):
//     gradientInternalCoeffs = -deltaCoeffs*d,                 d_k = 0.5*(1 - cellT_kk)
//     gradientBoundaryCoeffs = snGrad - gradientInternalCoeffs*pif
//                            = 0.5*deltaCoeffs*((cellT & pif)_k - cellT_kk*pif_k)
// with cellT = faceT & faceT (wedgePolyPatch.C:128). The mixed slot's explicit half, vf*ref*dc, is
// dc*((faceT & pif)_k - (1 - d_k)*pif_k) instead -- the two agree to first order in the wedge angle
// and differ at second, in the components the rotation mixes. The implicit half is already OpenFOAM's.
// This overwrites a laplacian's boundaryCoeffs on the wedge faces with OpenFOAM's, component k:
//     bC = -gamma*magSf*gradientBoundaryCoeffs_k
__global__
void wedgeLaplacianBCKernel(
    int n,
    int k,
    const label* __restrict__ wdg,
    const label* __restrict__ fc,
    const scalar* __restrict__ T,     // 9*n, row-major faceT per face
    const scalar* __restrict__ dc,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ gammaFace,
    const scalar* __restrict__ fx, const scalar* __restrict__ fy, const scalar* __restrict__ fz,
    scalar* __restrict__ bC)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !wdg[i]) return;

    const int c = fc[i];
    const scalar v[3] = { fx[c], fy[c], fz[c] };
    const scalar* F = T + 9*i;
    // row k of cellT = faceT & faceT
    scalar cTk[3];
    for (int j = 0; j < 3; ++j)
        cTk[j] = F[3*k + 0]*F[0*3 + j] + F[3*k + 1]*F[1*3 + j] + F[3*k + 2]*F[2*3 + j];
    const scalar rot = cTk[0]*v[0] + cTk[1]*v[1] + cTk[2]*v[2];
    const scalar gradBC = (scalar(0.5)*dc[i])*(rot - cTk[k]*v[k]);
    bC[i] = -(gammaFace[i]*magSf[i])*gradBC;
}
} // namespace

void deviceWedgeLaplacianBC(
    const DeviceVectorBoundary& dbU,
    int k,
    const DeviceBuffer<scalar>& gammaFace,
    const DeviceBuffer<scalar>& fx,
    const DeviceBuffer<scalar>& fy,
    const DeviceBuffer<scalar>& fz,
    DeviceBuffer<scalar>& bC)
{
    const int n = dbU.n;
    if (n == 0 || dbU.comp[0].wedgeMask.size() == 0) return;
    const DeviceBoundary& b = dbU.comp[k];
    wedgeLaplacianBCKernel<<<nBlocks(n), TPB>>>(n, k, dbU.comp[0].wedgeMask.data(), b.faceCell.data(),
                                                dbU.comp[0].wedgeT.data(), b.deltaCoeffs.data(),
                                                b.magSf.data(), gammaFace.data(),
                                                fx.data(), fy.data(), fz.data(), bC.data());
    cudaCheck(cudaGetLastError(), "wedgeLaplacianBC");
}


namespace {
// OF correctUphiBCs: phi_b = U_b & Sf on every patch whose U field FIXES its value. `adjustable` is the
// adjustPhi mask, which is already !fixesValue() over the same face order -- so the faces to overwrite
// are exactly the zeros. Kept as its own kernel rather than folded into the flux computation: the
// unmasked faces must keep the flux the Sf&Uf remap just gave them.
__global__
void selectFixedFluxKernel(int n, const label* __restrict__ adjustable,
                           const scalar* __restrict__ phiFixed, scalar* __restrict__ phiB)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || adjustable[i]) return;
    phiB[i] = phiFixed[i];
}
} // namespace

void deviceSelectFixedFlux(const DeviceBuffer<label>& adjustable,
                           const DeviceBuffer<scalar>& phiFixed,
                           DeviceBuffer<scalar>& phiB)
{
    const int n = static_cast<int>(phiB.size());
    if (n == 0 || static_cast<int>(adjustable.size()) != n || static_cast<int>(phiFixed.size()) != n) return;
    selectFixedFluxKernel<<<nBlocks(n), TPB>>>(n, adjustable.data(), phiFixed.data(), phiB.data());
    cudaCheck(cudaGetLastError(), "selectFixedFlux");
}


// a partialSlip / fixedNormalSlip array, or null where the boundary carries none (a symMask 2 face then updates as
// symmetry: the control BRAE_CONTROL_SLIP_TRANSFORM_AS_SYMMETRY)
static const scalar* slipOrNull(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& b)
{
    return static_cast<int>(b.size()) == dbU.n && dbU.n > 0 ? b.data() : nullptr;
}


void deviceUpdateSymmetry(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz)
{
    const int n = dbU.n;
    if (n == 0) return;
    symUpdateKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].symMask.data(), dbU.comp[0].faceCell.data(),
                                         dbU.nx.data(), dbU.ny.data(), dbU.nz.data(), Ux.data(), Uy.data(), Uz.data(),
                                         dbU.comp[0].valueFraction.data(), dbU.comp[1].valueFraction.data(), dbU.comp[2].valueFraction.data(),
                                         dbU.comp[0].refValue.data(), dbU.comp[1].refValue.data(), dbU.comp[2].refValue.data(),
                                         slipOrNull(dbU, dbU.slipFraction), slipOrNull(dbU, dbU.slipRef[0]),
                                         slipOrNull(dbU, dbU.slipRef[1]), slipOrNull(dbU, dbU.slipRef[2]),
                                         slipOrNull(dbU, dbU.slipNormalSpeed));
    cudaCheck(cudaGetLastError(), "symUpdate");
}


void deviceConstrainSymmetryHbyA(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Hx,
    const DeviceBuffer<scalar>& Hy,
    const DeviceBuffer<scalar>& Hz,
    DeviceBuffer<scalar>& hbx,
    DeviceBuffer<scalar>& hby,
    DeviceBuffer<scalar>& hbz)
{
    const int n = dbU.n;
    if (n == 0) return;
    symHbyAKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].symMask.data(), dbU.comp[0].faceCell.data(),
                                       dbU.nx.data(), dbU.ny.data(), dbU.nz.data(), Hx.data(), Hy.data(), Hz.data(),
                                       hbx.data(), hby.data(), hbz.data(),
                                       slipOrNull(dbU, dbU.slipFraction), slipOrNull(dbU, dbU.slipRef[0]),
                                       slipOrNull(dbU, dbU.slipRef[1]), slipOrNull(dbU, dbU.slipRef[2]),
                                       slipOrNull(dbU, dbU.slipNormalSpeed));
    cudaCheck(cudaGetLastError(), "constrainSymmetryHbyA");
}


void deviceExtrapolateIOHbyA(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& extx,
    const DeviceBuffer<scalar>& exty,
    const DeviceBuffer<scalar>& extz,
    DeviceBuffer<scalar>& hbx,
    DeviceBuffer<scalar>& hby,
    DeviceBuffer<scalar>& hbz)
{
    const int n = dbU.n;
    if (n == 0) return;
    selectIOKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].ioMask.data(), extx.data(), exty.data(), extz.data(),
                                        hbx.data(), hby.data(), hbz.data());
    cudaCheck(cudaGetLastError(), "extrapolateIOHbyA");
}


void deviceSelectPiovHbyA(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& cellx,
    const DeviceBuffer<scalar>& celly,
    const DeviceBuffer<scalar>& cellz,
    DeviceBuffer<scalar>& hbx,
    DeviceBuffer<scalar>& hby,
    DeviceBuffer<scalar>& hbz)
{
    const int n = dbU.n;
    if (n == 0)
    {
        return;
    }
    selectIOKernel<<<nBlocks(n), TPB>>>(
        n,
        dbU.comp[0].piovMask.data(),
        cellx.data(),
        celly.data(),
        cellz.data(),
        hbx.data(),
        hby.data(),
        hbz.data());
    cudaCheck(cudaGetLastError(), "selectPiovHbyA");
}


__global__
void storedFreestreamValuesKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ s0,
    const scalar* __restrict__ s1,
    const scalar* __restrict__ s2,
    scalar* __restrict__ u0,
    scalar* __restrict__ u1,
    scalar* __restrict__ u2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    u0[i] = s0[i];
    u1[i] = s1[i];
    u2[i] = s2[i];
}

void deviceStoredInletOutletValues(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>* const* UbIo,
    DeviceBuffer<scalar>* ub)
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    for (int k = 0; k < 3; ++k)
    {
        if (UbIo[k]->size() != static_cast<std::size_t>(n) || ub[k].size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: deviceStoredInletOutletValues was handed boundary arrays of the wrong size");
        }
    }
    storedFreestreamValuesKernel<<<nBlocks(n), TPB>>>(n,
                                                      dbU.comp[0].ioMask.data(),
                                                      UbIo[0]->data(),
                                                      UbIo[1]->data(),
                                                      UbIo[2]->data(),
                                                      ub[0].data(),
                                                      ub[1].data(),
                                                      ub[2].data());
    cudaCheck(cudaGetLastError(), "storedInletOutletValues");
}

// advectiveFvPatchField::updateCoeffs (advectiveFvPatchField.C:171-319) on U's advective faces, in its own arithmetic
// order: w = max(phi_b/|Sf|, 0) (:195, advectionSpeed :151-166 for a volumetric phi), alpha = w*deltaT*deltaCoeffs
// (:198), then refValue and valueFraction by the scheme the field's name looks up (:204-312). `Foam::max` of two scalars
// is a comparison, so a -0 speed takes the 0. lInf is per face (its patch's, -GREAT without one). A face whose mask is 2
// is acousticWaveTransmissive's: its speed the constant advectiveSpeed (acousticWaveTransmissiveFvPatchField.C:103-107),
// the flux unread.
__global__
void advectiveUpdateKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ cSpeed,
    const scalar* __restrict__ phiBnd,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ deltaCoeffs,
    const scalar* __restrict__ o0,
    const scalar* __restrict__ o1,
    const scalar* __restrict__ o2,
    const scalar* __restrict__ oo0,
    const scalar* __restrict__ oo1,
    const scalar* __restrict__ oo2,
    scalar deltaT,
    int backward,
    const scalar* __restrict__ lInf,
    const scalar* __restrict__ f0,
    const scalar* __restrict__ f1,
    const scalar* __restrict__ f2,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    scalar* __restrict__ v0,
    scalar* __restrict__ v1,
    scalar* __restrict__ v2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i])
    {
        return;
    }
    const scalar speed = (mask[i] == 2) ? cSpeed[i] : phiBnd[i]/magSf[i];
    const scalar w = (speed > scalar(0)) ? speed : scalar(0);
    const scalar alpha = w*deltaT*deltaCoeffs[i];
    const scalar o[3] = {o0[i], o1[i], o2[i]};
    scalar ref[3];
    scalar vf;
    if (lInf[i] > 0)
    {
        const scalar k = w*deltaT/lInf[i];
        const scalar fInf[3] = {f0[i], f1[i], f2[i]};
        if (backward)
        {
            const scalar oo[3] = {oo0[i], oo1[i], oo2[i]};
            for (int c = 0; c < 3; ++c)
            {
                ref[c] = (2.0*o[c] - 0.5*oo[c] + k*fInf[c])/(1.5 + k);
            }
            vf = (1.5 + k)/(1.5 + alpha + k);
        }
        else
        {
            for (int c = 0; c < 3; ++c)
            {
                ref[c] = (o[c] + k*fInf[c])/(1.0 + k);
            }
            vf = (1.0 + k)/(1.0 + alpha + k);
        }
    }
    else
    {
        if (backward)
        {
            const scalar oo[3] = {oo0[i], oo1[i], oo2[i]};
            for (int c = 0; c < 3; ++c)
            {
                ref[c] = (2.0*o[c] - 0.5*oo[c])/1.5;
            }
            vf = 1.5/(1.5 + alpha);
        }
        else
        {
            for (int c = 0; c < 3; ++c)
            {
                ref[c] = o[c];
            }
            vf = 1.0/(1.0 + alpha);
        }
    }
    r0[i] = ref[0];
    r1[i] = ref[1];
    r2[i] = ref[2];
    v0[i] = vf;
    v1[i] = vf;
    v2[i] = vf;
}

void deviceUpdateAdvective(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& cSpeed,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>* const* Uold,
    const DeviceBuffer<scalar>* const* Uold2,
    scalar deltaT,
    bool backward,
    const DeviceBuffer<scalar>& lInf,
    const DeviceBuffer<scalar>* const* fieldInf)
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(n);
    bool sized = mask.size() == un && cSpeed.size() == un && phiBnd.size() == un && lInf.size() == un;
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && Uold[k]->size() == un && fieldInf[k]->size() == un;
        sized = sized && dbU.comp[k].refValue.size() == un && dbU.comp[k].valueFraction.size() == un;
        if (backward)
        {
            sized = sized && Uold2 && Uold2[k]->size() == un;
        }
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceUpdateAdvective was handed boundary arrays of the wrong size");
    }
    advectiveUpdateKernel<<<nBlocks(n), TPB>>>(n,
                                               mask.data(),
                                               cSpeed.data(),
                                               phiBnd.data(),
                                               dbU.comp[0].magSf.data(),
                                               dbU.comp[0].deltaCoeffs.data(),
                                               Uold[0]->data(),
                                               Uold[1]->data(),
                                               Uold[2]->data(),
                                               backward ? Uold2[0]->data() : nullptr,
                                               backward ? Uold2[1]->data() : nullptr,
                                               backward ? Uold2[2]->data() : nullptr,
                                               deltaT,
                                               backward ? 1 : 0,
                                               lInf.data(),
                                               fieldInf[0]->data(),
                                               fieldInf[1]->data(),
                                               fieldInf[2]->data(),
                                               dbU.comp[0].refValue.data(),
                                               dbU.comp[1].refValue.data(),
                                               dbU.comp[2].refValue.data(),
                                               dbU.comp[0].valueFraction.data(),
                                               dbU.comp[1].valueFraction.data(),
                                               dbU.comp[2].valueFraction.data());
    cudaCheck(cudaGetLastError(), "advectiveUpdate");
}

// pressurePermeableAlphaInletOutletVelocityFvPatchVectorField::updateCoeffs, alpha `none` (.C:127-176): refValue
// (phip/magSf)*n for a volumetric flux (:138-141), (phip/(rhop*magSf))*n for a mass flux (:142-147), valueFraction
// neg(phip) (:158), which is strict (phi < 0). The same value on every component.
__global__
void permeableAlphaPiovKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ phiBnd,
    const scalar* __restrict__ rhoBnd,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    scalar* __restrict__ v0,
    scalar* __restrict__ v1,
    scalar* __restrict__ v2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // mask 2 is a pressureInletOutletParSlipVelocity face, which parSlipPiovKernel below updates
    if (i >= n || mask[i] != 1)
    {
        return;
    }
    const scalar ph = phiBnd[i];
    const scalar un = rhoBnd ? ph/(rhoBnd[i]*magSf[i]) : ph/magSf[i];
    r0[i] = un*nx[i];
    r1[i] = un*ny[i];
    r2[i] = un*nz[i];
    const scalar vf = (ph < scalar(0)) ? scalar(1) : scalar(0);
    v0[i] = vf;
    v1[i] = vf;
    v2[i] = vf;
}

void deviceUpdatePermeableAlphaPiov(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& nx,
    const DeviceBuffer<scalar>& ny,
    const DeviceBuffer<scalar>& nz,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>* rhoBnd)
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(n);
    bool sized = mask.size() == un && phiBnd.size() == un && nx.size() == un && ny.size() == un && nz.size() == un;
    sized = sized && (!rhoBnd || rhoBnd->size() == un) && dbU.comp[0].magSf.size() == un;
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && dbU.comp[k].refValue.size() == un && dbU.comp[k].valueFraction.size() == un;
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceUpdatePermeableAlphaPiov was handed boundary arrays of the wrong size");
    }
    permeableAlphaPiovKernel<<<nBlocks(n), TPB>>>(n,
                                                  mask.data(),
                                                  phiBnd.data(),
                                                  rhoBnd ? rhoBnd->data() : nullptr,
                                                  dbU.comp[0].magSf.data(),
                                                  nx.data(),
                                                  ny.data(),
                                                  nz.data(),
                                                  dbU.comp[0].refValue.data(),
                                                  dbU.comp[1].refValue.data(),
                                                  dbU.comp[2].refValue.data(),
                                                  dbU.comp[0].valueFraction.data(),
                                                  dbU.comp[1].valueFraction.data(),
                                                  dbU.comp[2].valueFraction.data());
    cudaCheck(cudaGetLastError(), "permeableAlphaPiovUpdate");
}

// pressureInletOutletParSlipVelocityFvPatchVectorField::updateCoeffs (.C:117-156) on the faces where mask is 2: the cell's
// velocity less its normal component (:130-131), plus the flux's normal velocity, n*phip/magSf for a volumetric flux
// (:133-136) or n*phip/(rhop*magSf) for a mass flux (:137-142), in that order of operations; valueFraction neg(phip)
// (:153), strict. No evaluate follows (:155, mixed's updateCoeffs): the stored value moves at the next one.
__global__
void parSlipPiovKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ phiBnd,
    const scalar* __restrict__ rhoBnd,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ cx,
    const scalar* __restrict__ cy,
    const scalar* __restrict__ cz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    scalar* __restrict__ v0,
    scalar* __restrict__ v1,
    scalar* __restrict__ v2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mask[i] != 2)
    {
        return;
    }
    const scalar ph = phiBnd[i];
    const scalar fx = nx[i];
    const scalar fy = ny[i];
    const scalar fz = nz[i];
    scalar tx = scalar(0);
    scalar ty = scalar(0);
    scalar tz = scalar(0);
    if (cx)
    {
        const scalar ux = cx[i];
        const scalar uy = cy[i];
        const scalar uz = cz[i];
        const scalar un = ux*fx + uy*fy + uz*fz;
        tx = ux - fx*un;
        ty = uy - fy*un;
        tz = uz - fz*un;
    }
    const scalar d = rhoBnd ? rhoBnd[i]*magSf[i] : magSf[i];
    r0[i] = tx + (fx*ph)/d;
    r1[i] = ty + (fy*ph)/d;
    r2[i] = tz + (fz*ph)/d;
    const scalar vf = (ph < scalar(0)) ? scalar(1) : scalar(0);
    v0[i] = vf;
    v1[i] = vf;
    v2[i] = vf;
}

void deviceUpdateParSlipPiov(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& nx,
    const DeviceBuffer<scalar>& ny,
    const DeviceBuffer<scalar>& nz,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>* rhoBnd,
    const DeviceBuffer<scalar>* cells)
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(n);
    bool sized = mask.size() == un && phiBnd.size() == un && nx.size() == un && ny.size() == un && nz.size() == un;
    sized = sized && (!rhoBnd || rhoBnd->size() == un) && dbU.comp[0].magSf.size() == un;
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && dbU.comp[k].refValue.size() == un && dbU.comp[k].valueFraction.size() == un;
        sized = sized && (!cells || cells[k].size() == un);
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceUpdateParSlipPiov was handed boundary arrays of the wrong size");
    }
    parSlipPiovKernel<<<nBlocks(n), TPB>>>(n,
                                           mask.data(),
                                           phiBnd.data(),
                                           rhoBnd ? rhoBnd->data() : nullptr,
                                           dbU.comp[0].magSf.data(),
                                           nx.data(),
                                           ny.data(),
                                           nz.data(),
                                           cells ? cells[0].data() : nullptr,
                                           cells ? cells[1].data() : nullptr,
                                           cells ? cells[2].data() : nullptr,
                                           dbU.comp[0].refValue.data(),
                                           dbU.comp[1].refValue.data(),
                                           dbU.comp[2].refValue.data(),
                                           dbU.comp[0].valueFraction.data(),
                                           dbU.comp[1].valueFraction.data(),
                                           dbU.comp[2].valueFraction.data());
    cudaCheck(cudaGetLastError(), "parSlipPiovUpdate");
}

// The pressure-driven velocity inlets' updateCoeffs, face by face, in each class's own arithmetic:
//   kinds 1, 2, 5: n*phip/magS, n*phip/(rhop*magS) under a mass flux (pressureInletVelocityFvPatchVectorField.C:117-127,
//                  pressureNormalInletOutletVelocityFvPatchVectorField.C:127-137)
//   kinds 3, 4:    inletDir*phip/ndmagS, inletDir*phip/(rhop*ndmagS), ndmagS = (n & inletDir)*magSf
//                  (pressureDirectedInletVelocityFvPatchVectorField.C:146-158, ...InletOutlet...C:154-166)
//   valueFraction 1 (the fixedValue kinds 1-3) or neg(phip), strict (kinds 4, 5: .C:170 and :140)
__global__
void pressureFluxVelocityKernel(
    int n,
    const label* __restrict__ kind,
    const scalar* __restrict__ phiBnd,
    const scalar* __restrict__ rhoBnd,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ dx,
    const scalar* __restrict__ dy,
    const scalar* __restrict__ dz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2,
    scalar* __restrict__ v0,
    scalar* __restrict__ v1,
    scalar* __restrict__ v2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || kind[i] == 0)
    {
        return;
    }
    const label k = kind[i];
    const scalar ph = phiBnd[i];
    const bool directed = (k == 3 || k == 4);
    const scalar ax = directed ? dx[i] : nx[i];
    const scalar ay = directed ? dy[i] : ny[i];
    const scalar az = directed ? dz[i] : nz[i];
    scalar den = directed ? (nx[i]*dx[i] + ny[i]*dy[i] + nz[i]*dz[i])*magSf[i] : magSf[i];
    if (rhoBnd)
    {
        den = rhoBnd[i]*den;
    }
    r0[i] = (ax*ph)/den;
    r1[i] = (ay*ph)/den;
    r2[i] = (az*ph)/den;
    const scalar vf = (k == 4 || k == 5) ? ((ph < scalar(0)) ? scalar(1) : scalar(0)) : scalar(1);
    v0[i] = vf;
    v1[i] = vf;
    v2[i] = vf;
}

// pressureInletUniformVelocityFvPatchVectorField.C:105: nf*gSum(Sf & U_b)/gSum(magSf), one thread a patch, its faces
// summed in face order as gSum sums them on one process. Sf is n*magSf: the boundary layout keeps no Sf, and the product
// differs from the mesh's in the last bit.
__global__
void pressureFluxUniformKernel(
    int nPatches,
    const label* __restrict__ start,
    const label* __restrict__ count,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nPatches)
    {
        return;
    }
    scalar flux = 0;
    scalar area = 0;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        const scalar ms = magSf[i];
        flux += (nx[i]*ms)*r0[i] + (ny[i]*ms)*r1[i] + (nz[i]*ms)*r2[i];
        area += ms;
    }
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        r0[i] = (nx[i]*flux)/area;
        r1[i] = (ny[i]*flux)/area;
        r2[i] = (nz[i]*flux)/area;
    }
}

void deviceUpdatePressureFluxVelocity(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& kind,
    const DeviceBuffer<scalar> (&n)[3],
    const DeviceBuffer<scalar> (&dir)[3],
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>* rhoBnd,
    const DeviceBuffer<label>& uniformStart,
    const DeviceBuffer<label>& uniformCount)
{
    const int nf = dbU.comp[0].n;
    if (nf == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(nf);
    bool sized = kind.size() == un && phiBnd.size() == un && dbU.comp[0].magSf.size() == un;
    sized = sized && (!rhoBnd || rhoBnd->size() == un) && uniformStart.size() == uniformCount.size();
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && n[k].size() == un && dir[k].size() == un;
        sized = sized && dbU.comp[k].refValue.size() == un && dbU.comp[k].valueFraction.size() == un;
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceUpdatePressureFluxVelocity was handed boundary arrays of the wrong size");
    }
    pressureFluxVelocityKernel<<<nBlocks(nf), TPB>>>(nf,
                                                     kind.data(),
                                                     phiBnd.data(),
                                                     rhoBnd ? rhoBnd->data() : nullptr,
                                                     dbU.comp[0].magSf.data(),
                                                     n[0].data(),
                                                     n[1].data(),
                                                     n[2].data(),
                                                     dir[0].data(),
                                                     dir[1].data(),
                                                     dir[2].data(),
                                                     dbU.comp[0].refValue.data(),
                                                     dbU.comp[1].refValue.data(),
                                                     dbU.comp[2].refValue.data(),
                                                     dbU.comp[0].valueFraction.data(),
                                                     dbU.comp[1].valueFraction.data(),
                                                     dbU.comp[2].valueFraction.data());
    cudaCheck(cudaGetLastError(), "pressureFluxVelocityUpdate");
    const int np = static_cast<int>(uniformStart.size());
    if (np > 0)
    {
        pressureFluxUniformKernel<<<nBlocks(np), TPB>>>(np,
                                                        uniformStart.data(),
                                                        uniformCount.data(),
                                                        dbU.comp[0].magSf.data(),
                                                        n[0].data(),
                                                        n[1].data(),
                                                        n[2].data(),
                                                        dbU.comp[0].refValue.data(),
                                                        dbU.comp[1].refValue.data(),
                                                        dbU.comp[2].refValue.data());
        cudaCheck(cudaGetLastError(), "pressureFluxUniformUpdate");
    }
}

// One thread a patch, its faces in order: gSum's order on one rank. `matchedPass` selects the matched outlets (inStart
// >= 0), which run after the others so that an inlet they read is already this update's.
__global__
void scaledProfileVelocityKernel(
    int nPatches,
    bool matchedPass,
    const label* __restrict__ start,
    const label* __restrict__ count,
    const scalar* __restrict__ sign,
    const scalar* __restrict__ rate,
    const label* __restrict__ mass,
    const scalar* __restrict__ rhoFallback,
    const label* __restrict__ inStart,
    const label* __restrict__ inCount,
    const scalar* __restrict__ rhoBnd,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nPatches || (inStart[p] >= 0) != matchedPass)
    {
        return;
    }
    const bool m = mass[p] != 0;
    // the matched outlet's rate: -gSum(rho_in*(Sf & U_in)) (matchedFlowRateOutletVelocityFvPatchVectorField.C:166)
    scalar Q = rate[p];
    if (inStart[p] >= 0)
    {
        Q = 0;
        for (label j = 0; j < inCount[p]; ++j)
        {
            const label i = inStart[p] + j;
            const scalar rho = m ? rhoBnd[i] : scalar(1);
            const scalar ms = magSf[i];
            Q -= rho*((nx[i]*ms)*r0[i] + (ny[i]*ms)*r1[i] + (nz[i]*ms)*r2[i]);
        }
    }
    const scalar s = sign[p];
    scalar estimated = 0;
    scalar rhoArea = 0;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        const label c = faceCell[i];
        const scalar un = nx[i]*Ux[c] + ny[i]*Uy[c] + nz[i]*Uz[c];
        const scalar nUp = s > 0 ? fmax(un, scalar(0)) : fmin(un, scalar(0));
        const scalar rho = m ? (rhoBnd ? rhoBnd[i] : rhoFallback[p]) : scalar(1);
        estimated += rho*(magSf[i]*nUp);
        rhoArea += rho*magSf[i];
    }
    estimated = s*estimated;
    const bool scale = estimated > scalar(0.5)*Q;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        const label c = faceCell[i];
        const scalar un = nx[i]*Ux[c] + ny[i]*Uy[c] + nz[i]*Uz[c];
        scalar nUp = s > 0 ? fmax(un, scalar(0)) : fmin(un, scalar(0));
        if (scale)
        {
            nUp *= (fabs(Q)/fabs(estimated));
        }
        else
        {
            nUp += s*((Q - estimated)/rhoArea);
        }
        r0[i] = (Ux[c] - un*nx[i]) + nUp*nx[i];
        r1[i] = (Uy[c] - un*ny[i]) + nUp*ny[i];
        r2[i] = (Uz[c] - un*nz[i]) + nUp*nz[i];
    }
}

void deviceUpdateScaledProfileVelocity(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& start,
    const DeviceBuffer<label>& count,
    const DeviceBuffer<scalar>& sign,
    const DeviceBuffer<scalar>& rate,
    const DeviceBuffer<label>& mass,
    const DeviceBuffer<scalar>& rhoFallback,
    const DeviceBuffer<label>& inStart,
    const DeviceBuffer<label>& inCount,
    const DeviceBuffer<scalar> (&n)[3],
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>* rhoBnd)
{
    const int np = static_cast<int>(start.size());
    const int nf = dbU.comp[0].n;
    if (np == 0 || nf == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(nf);
    bool sized = count.size() == start.size() && sign.size() == start.size() && rate.size() == start.size()
              && mass.size() == start.size() && rhoFallback.size() == start.size() && inStart.size() == start.size()
              && inCount.size() == start.size() && dbU.comp[0].magSf.size() == un && dbU.comp[0].faceCell.size() == un
              && (!rhoBnd || rhoBnd->size() == un);
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && n[k].size() == un && dbU.comp[k].refValue.size() == un;
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceUpdateScaledProfileVelocity was handed boundary arrays of the wrong size");
    }
    for (bool matchedPass : {false, true})
    {
        scaledProfileVelocityKernel<<<nBlocks(np), TPB>>>(np,
                                                          matchedPass,
                                                          start.data(),
                                                          count.data(),
                                                          sign.data(),
                                                          rate.data(),
                                                          mass.data(),
                                                          rhoFallback.data(),
                                                          inStart.data(),
                                                          inCount.data(),
                                                          rhoBnd ? rhoBnd->data() : nullptr,
                                                          dbU.comp[0].faceCell.data(),
                                                          dbU.comp[0].magSf.data(),
                                                          n[0].data(),
                                                          n[1].data(),
                                                          n[2].data(),
                                                          Ux.data(),
                                                          Uy.data(),
                                                          Uz.data(),
                                                          dbU.comp[0].refValue.data(),
                                                          dbU.comp[1].refValue.data(),
                                                          dbU.comp[2].refValue.data());
        cudaCheck(cudaGetLastError(), "scaledProfileVelocityUpdate");
    }
}

__global__
void storeRefValuesKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ r0,
    const scalar* __restrict__ r1,
    const scalar* __restrict__ r2,
    scalar* __restrict__ s0,
    scalar* __restrict__ s1,
    scalar* __restrict__ s2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mask[i] == 0)
    {
        return;
    }
    s0[i] = r0[i];
    s1[i] = r1[i];
    s2[i] = r2[i];
}

void deviceStoreRefValues(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    DeviceBuffer<scalar> (&stored)[3])
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(n);
    bool sized = mask.size() == un;
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && stored[k].size() == un && dbU.comp[k].refValue.size() == un;
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceStoreRefValues was handed boundary arrays of the wrong size");
    }
    storeRefValuesKernel<<<nBlocks(n), TPB>>>(n,
                                              mask.data(),
                                              dbU.comp[0].refValue.data(),
                                              dbU.comp[1].refValue.data(),
                                              dbU.comp[2].refValue.data(),
                                              stored[0].data(),
                                              stored[1].data(),
                                              stored[2].data());
    cudaCheck(cudaGetLastError(), "storeRefValues");
}

__global__
void refValuesOverRhoKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ a0,
    const scalar* __restrict__ a1,
    const scalar* __restrict__ a2,
    const scalar* __restrict__ b0,
    const scalar* __restrict__ b1,
    const scalar* __restrict__ b2,
    const scalar* __restrict__ rho,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || mask[i] == 0)
    {
        return;
    }
    r0[i] = a0[i] + b0[i]/rho[i];
    r1[i] = a1[i] + b1[i]/rho[i];
    r2[i] = a2[i] + b2[i]/rho[i];
}

void deviceSetRefValuesOverRho(
    DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar> (&a)[3],
    const DeviceBuffer<scalar> (&b)[3],
    const DeviceBuffer<scalar>& rho)
{
    const int n = dbU.comp[0].n;
    if (n == 0)
    {
        return;
    }
    const std::size_t un = static_cast<std::size_t>(n);
    bool sized = mask.size() == un && rho.size() == un;
    for (int k = 0; k < 3; ++k)
    {
        sized = sized && a[k].size() == un && b[k].size() == un && dbU.comp[k].refValue.size() == un;
    }
    if (!sized)
    {
        throw std::runtime_error("brae: deviceSetRefValuesOverRho was handed boundary arrays of the wrong size");
    }
    refValuesOverRhoKernel<<<nBlocks(n), TPB>>>(n,
                                                mask.data(),
                                                a[0].data(),
                                                a[1].data(),
                                                a[2].data(),
                                                b[0].data(),
                                                b[1].data(),
                                                b[2].data(),
                                                rho.data(),
                                                dbU.comp[0].refValue.data(),
                                                dbU.comp[1].refValue.data(),
                                                dbU.comp[2].refValue.data());
    cudaCheck(cudaGetLastError(), "refValuesOverRho");
}

// the stored values (what the last evaluate left) over the faces of a mask, as the two families above take theirs
void deviceStoredMaskedValues(
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>* const* stored,
    DeviceBuffer<scalar>* ub)
{
    const int n = static_cast<int>(mask.size());
    if (n == 0)
    {
        return;
    }
    for (int k = 0; k < 3; ++k)
    {
        if (stored[k]->size() != static_cast<std::size_t>(n) || ub[k].size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: deviceStoredMaskedValues was handed boundary arrays of the wrong size");
        }
    }
    storedFreestreamValuesKernel<<<nBlocks(n), TPB>>>(n,
                                                      mask.data(),
                                                      stored[0]->data(),
                                                      stored[1]->data(),
                                                      stored[2]->data(),
                                                      ub[0].data(),
                                                      ub[1].data(),
                                                      ub[2].data());
    cudaCheck(cudaGetLastError(), "storedMaskedValues");
}

void deviceStoredFreestreamValues(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>* const* UbStored,
    DeviceBuffer<scalar>* ub)
{
    const int n = dbU.comp[0].n;
    if (n == 0) return;
    for (int k = 0; k < 3; ++k)
    {
        if (UbStored[k]->size() != static_cast<std::size_t>(n) || ub[k].size() != static_cast<std::size_t>(n))
            throw std::runtime_error("brae: deviceStoredFreestreamValues was handed boundary arrays of the wrong size");
    }
    storedFreestreamValuesKernel<<<nBlocks(n), TPB>>>(n,
                                                      dbU.comp[0].mixedMask.data(),
                                                      UbStored[0]->data(),
                                                      UbStored[1]->data(),
                                                      UbStored[2]->data(),
                                                      ub[0].data(),
                                                      ub[1].data(),
                                                      ub[2].data());
    cudaCheck(cudaGetLastError(), "storedFreestreamValues");
}

__global__
void storedFreestreamScalarKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ s,
    scalar* __restrict__ u)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    u[i] = s[i];
}

void deviceStoredFreestreamValues(
    const DeviceBoundary& dbP,
    const DeviceBuffer<scalar>& pbStored,
    DeviceBuffer<scalar>& pb)
{
    const int n = dbP.n;
    if (n == 0) return;
    if (pbStored.size() != static_cast<std::size_t>(n) || pb.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("brae: deviceStoredFreestreamValues (p) was handed boundary arrays of the wrong size");
    storedFreestreamScalarKernel<<<nBlocks(n), TPB>>>(n, dbP.mixedMask.data(), pbStored.data(), pb.data());
    cudaCheck(cudaGetLastError(), "storedFreestreamScalar");
}

void deviceConstrainMixedHbyA(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& hbx,
    DeviceBuffer<scalar>& hby,
    DeviceBuffer<scalar>& hbz)
{
    const int n = dbU.n;
    if (n == 0) return;
    DeviceBuffer<scalar> ubx, uby, ubz;   // U_b = mixed boundary value of U (uses dbU vf); deviceBCValue in device_boundary_assembly.cu
    deviceBCValue(dbU.comp[0], Ux, ubx);
    deviceBCValue(dbU.comp[1], Uy, uby);
    deviceBCValue(dbU.comp[2], Uz, ubz);
    selectMixedKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].mixedMask.data(), ubx.data(), uby.data(), ubz.data(),
                                           hbx.data(), hby.data(), hbz.data());
    cudaCheck(cudaGetLastError(), "constrainMixedHbyA");
}


namespace {
// patchInternalField for EVERY boundary face: out[i] = cellField[faceCell[i]]. OF's
// fvPatchField::patchInternalField(). Small (nBndFaces), so a caller can pull it to the host and do a
// patch-wide reduction there without moving the whole cell field.
__global__
void gatherPatchInternalKernel(int n, const label* __restrict__ faceCell,
                               const scalar* __restrict__ cellField, scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cellField[faceCell[i]];
}
}   // namespace

void deviceGatherPatchInternal(const DeviceBoundary& db, const DeviceBuffer<scalar>& cellField,
                               DeviceBuffer<scalar>& out)
{
    out.resize(db.n);
    if (db.n == 0) return;
    gatherPatchInternalKernel<<<nBlocks(db.n), TPB>>>(db.n, db.faceCell.data(), cellField.data(), out.data());
    cudaCheck(cudaGetLastError(), "gatherPatchInternal");
}


void deviceRelaxTotalPressure(
    DeviceBoundary& db,
    const DeviceBuffer<scalar>& prevIter,
    scalar alpha)
{
    if (db.n == 0 || prevIter.size() != static_cast<std::size_t>(db.n)) return;
    tpRelaxKernel<<<nBlocks(db.n), TPB>>>(db.n, db.tpMask.data(), prevIter.data(), alpha, db.refValue.data());
}

void deviceUpdateTotalPressure(
    DeviceBoundary& db,
    const DeviceBuffer<scalar>& phiB,
    const DeviceBuffer<scalar>& Uxb,
    const DeviceBuffer<scalar>& Uyb,
    const DeviceBuffer<scalar>& Uzb,
    const DeviceBuffer<scalar>* rhoBnd)
{
    if (db.n == 0) return;
    tpUpdateKernel<<<nBlocks(db.n), TPB>>>(db.n, db.tpMask.data(), db.p0.data(), phiB.data(), Uxb.data(),
                                           Uyb.data(), Uzb.data(),
                                           (rhoBnd && rhoBnd->size() == static_cast<std::size_t>(db.n)) ? rhoBnd->data() : nullptr,
                                           db.refValue.data());
    cudaCheck(cudaGetLastError(), "tpUpdate");
}


// ---- deviceScatterRuns: arrays of one staged block to their places, run by run, in one launch ----------------
namespace {
constexpr int SCATTER_MAX_ARRAYS = 12;
template<class T>
struct ScatterArrays
{
    int n = 0;
    T* to[SCATTER_MAX_ARRAYS] = {};
    int from[SCATTER_MAX_ARRAYS] = {};
};
// thread i takes compact entry i of every array: its run is the first whose end is past it
template<class T>
__global__
void scatterRunsKernel(
    int nh,
    int nRuns,
    const label* __restrict__ runEnd,
    const label* __restrict__ runAt,
    const T* __restrict__ stage,
    ScatterArrays<T> a,
    int reversed)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nh) return;
    int lo = 0;
    int hi = nRuns - 1;
    while (lo < hi)
    {
        const int mid = (lo + hi)/2;
        if (i < runEnd[mid])
        {
            hi = mid;
        }
        else
        {
            lo = mid + 1;
        }
    }
    const label begin = (lo == 0) ? 0 : runEnd[lo - 1];
    const label at = runAt[lo] + (i - begin);
    const int src = reversed ? (nh - 1 - i) : i;
    for (int k = 0; k < a.n; ++k)
    {
        a.to[k][at] = stage[static_cast<std::size_t>(a.from[k])*nh + src];
    }
}
// the runs as two device arrays, kept while the runs are the same ones: a hook asks with its mesh's runs at
// every call
struct RunsTable
{
    std::vector<label> endH;
    std::vector<label> atH;
    DeviceBuffer<label> end;
    DeviceBuffer<label> at;
};
template<class T>
void scatterRuns(
    const DeviceBuffer<T>& stage,
    std::size_t nh,
    const std::vector<DeviceBoundaryRange>& runs,
    const std::vector<DeviceBuffer<T>*>& to,
    const std::vector<int>& from)
{
    if (nh == 0 || to.empty()) return;
    if (to.size() != from.size() || to.size() > static_cast<std::size_t>(SCATTER_MAX_ARRAYS))
    {
        throw std::runtime_error("brae: deviceScatterRuns takes one source an array and at most twelve arrays.");
    }
    std::vector<label> endH;
    std::vector<label> atH;
    std::size_t total = 0;
    for (const DeviceBoundaryRange& r : runs)
    {
        for (const DeviceBuffer<T>* b : to)
        {
            if (r.at + r.n > b->size())
            {
                throw std::runtime_error("brae: deviceScatterRuns: a run past the end of the buffer it fills.");
            }
        }
        total += r.n;
        endH.push_back(static_cast<label>(total));
        atH.push_back(static_cast<label>(r.at));
    }
    int most = 0;
    for (const int f : from)
    {
        most = std::max(most, f);
    }
    if (total != nh || stage.size() < (static_cast<std::size_t>(most) + 1)*nh)
    {
        throw std::runtime_error("brae: deviceScatterRuns: the staged block is not the runs' size.");
    }
    static const bool byCopies = std::getenv("BRAE_CONTROL_SCATTER_RUNS_BY_COPIES") != nullptr;
    if (byCopies)
    {
        for (std::size_t k = 0; k < to.size(); ++k)
        {
            std::size_t at = static_cast<std::size_t>(from[k])*nh;
            for (const DeviceBoundaryRange& r : runs)
            {
                cudaCheck(cudaMemcpyAsync(to[k]->data() + r.at, stage.data() + at, r.n*sizeof(T),
                                          cudaMemcpyDeviceToDevice, cudaStreamPerThread), "deviceScatterRuns");
                at += r.n;
            }
        }
        return;
    }
    static const bool reversed = std::getenv("BRAE_CONTROL_SCATTER_RUNS_REVERSED") != nullptr;
    static bool said = false;
    if (!said)
    {
        said = true;
        std::printf("  boundary arrays: a staged block's arrays go to their patches in one launch; "
                    "BRAE_CONTROL_SCATTER_RUNS_BY_COPIES=1 copies each array run by run\n");
        if (reversed)
        {
            std::printf("  *** CONTROL MODE: the staged entries land in reverse order. This run is deliberately "
                        "wrong. ***\n");
        }
    }
    static auto& table = *new RunsTable();
    if (table.endH != endH || table.atH != atH)
    {
        table.end.copyFrom(endH);
        table.at.copyFrom(atH);
        table.endH = endH;
        table.atH = atH;
    }
    ScatterArrays<T> a;
    a.n = static_cast<int>(to.size());
    for (std::size_t k = 0; k < to.size(); ++k)
    {
        a.to[k] = to[k]->data();
        a.from[k] = from[k];
    }
    const int n = static_cast<int>(nh);
    if (n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    scatterRunsKernel<T><<<nBlocks(n), TPB, 0, cudaStreamPerThread>>>(
        n,
        static_cast<int>(runs.size()),
        table.end.data(),
        table.at.data(),
        stage.data(),
        a,
        reversed ? 1 : 0);
    cudaCheck(cudaGetLastError(), "deviceScatterRuns");
}
}   // namespace

void deviceScatterRuns(
    const DeviceBuffer<scalar>& stage,
    std::size_t nh,
    const std::vector<DeviceBoundaryRange>& runs,
    const std::vector<DeviceBuffer<scalar>*>& to,
    const std::vector<int>& from)
{
    scatterRuns<scalar>(stage, nh, runs, to, from);
}

void deviceScatterRuns(
    const DeviceBuffer<label>& stage,
    std::size_t nh,
    const std::vector<DeviceBoundaryRange>& runs,
    const std::vector<DeviceBuffer<label>*>& to,
    const std::vector<int>& from)
{
    scatterRuns<label>(stage, nh, runs, to, from);
}

} // namespace brae

namespace brae {
namespace {

// turbulentIntensityKineticEnergyInlet: refValue = 1.5*I^2*|Up|^2, from the CURRENT boundary U.
__global__
void tkeInletKernel(
    int n,
    const label* __restrict__ mask,
    const scalar* __restrict__ intensity,
    const scalar* __restrict__ ux,
    const scalar* __restrict__ uy,
    const scalar* __restrict__ uz,
    scalar* __restrict__ kRef)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    const scalar u2 = ux[i]*ux[i] + uy[i]*uy[i] + uz[i]*uz[i];
    kRef[i] = scalar(1.5) * intensity[i] * intensity[i] * u2;
}

// turbulentMixingLength{DissipationRate,Frequency}Inlet, from the CURRENT boundary k.
//   epsilon: (Cmu^0.75/L)*k^1.5      omega: sqrt(k)/(Cmu^0.25*L)
__global__
void mixingLengthInletKernel(
    int n,
    const label* __restrict__ mask,      // 1 = epsilon, 2 = omega
    const scalar* __restrict__ len,
    const scalar* __restrict__ kRef,
    scalar Cmu75,
    scalar Cmu25,
    scalar* __restrict__ sRef,
    // each face's own Cmu (TurbulentInletMasks::mlCmu) for the dissipation inlet; null -> Cmu75 on every face
    const scalar* __restrict__ cmuFace)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    const scalar kb = fmax(kRef[i], scalar(0));
    const scalar c75 = (cmuFace && mask[i] == 1) ? pow(cmuFace[i], scalar(0.75)) : Cmu75;
    sRef[i] = (mask[i] == 1) ? c75 * pow(kb, scalar(1.5)) / len[i]
                             : sqrt(kb) / (Cmu25 * len[i]);
}

}   // namespace

// OF re-evaluates both of these in updateCoeffs EVERY outer iteration, so they track the solution. brae
// evaluated them once on the host at set-up. That is exact for a fixedValue U inlet (Up never moves) and
// wrong for flowRateInletVelocity, where Up is rebuilt each iteration from the live boundary density: the
// set-up value uses the SEED density (rhoInlet, or 1.0 when absent), so on angledDuct the frozen inlet |U|
// is ~1.19x too large and k_inlet lands ~41% high, epsilon ~67% high.
void deviceUpdateTurbulentInletK(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& intensity,
    DeviceBoundary& dbK)
{
    const int n = dbK.n;
    if (!n || !mask.size()) return;
    tkeInletKernel<<<nBlocks(n), TPB>>>(n, mask.data(), intensity.data(),
                                        dbU.comp[0].refValue.data(), dbU.comp[1].refValue.data(),
                                        dbU.comp[2].refValue.data(), dbK.refValue.data());
    cudaCheck(cudaGetLastError(), "tkeInlet");
}

void deviceUpdateTurbulentInletSecond(
    const DeviceBoundary& dbK,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& len,
    scalar Cmu,
    DeviceBoundary& dbSecond,
    const DeviceBuffer<scalar>* cmuFace)
{
    const int n = dbSecond.n;
    if (!n || !mask.size()) return;
    mixingLengthInletKernel<<<nBlocks(n), TPB>>>(n, mask.data(), len.data(), dbK.refValue.data(),
                                                 pow(Cmu, scalar(0.75)), pow(Cmu, scalar(0.25)),
                                                 dbSecond.refValue.data(),
                                                 cmuFace ? cmuFace->data() : nullptr);
    cudaCheck(cudaGetLastError(), "mixingLengthInlet");
}

void deviceUpdateTurbulentInletK(
    const DeviceBuffer<scalar>& Ubx,
    const DeviceBuffer<scalar>& Uby,
    const DeviceBuffer<scalar>& Ubz,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& intensity,
    DeviceBoundary& dbK)
{
    const int n = dbK.n;
    if (!n || !mask.size()) return;
    if (Ubx.size() != static_cast<std::size_t>(n) || Uby.size() != static_cast<std::size_t>(n)
        || Ubz.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("brae: turbulentIntensityKineticEnergyInlet was handed U patch values of the wrong size");
    tkeInletKernel<<<nBlocks(n), TPB>>>(n, mask.data(), intensity.data(), Ubx.data(), Uby.data(), Ubz.data(),
                                        dbK.refValue.data());
    cudaCheck(cudaGetLastError(), "tkeInlet (patch values)");
}

void deviceUpdateTurbulentInletSecond(
    const DeviceBuffer<scalar>& kb,
    const DeviceBuffer<label>& mask,
    const DeviceBuffer<scalar>& len,
    scalar Cmu,
    DeviceBoundary& dbSecond,
    const DeviceBuffer<scalar>* cmuFace)
{
    const int n = dbSecond.n;
    if (!n || !mask.size()) return;
    if (kb.size() != static_cast<std::size_t>(n))
        throw std::runtime_error("brae: a turbulentMixingLength inlet was handed k patch values of the wrong size");
    mixingLengthInletKernel<<<nBlocks(n), TPB>>>(n, mask.data(), len.data(), kb.data(),
                                                 pow(Cmu, scalar(0.75)), pow(Cmu, scalar(0.25)),
                                                 dbSecond.refValue.data(),
                                                 cmuFace ? cmuFace->data() : nullptr);
    cudaCheck(cudaGetLastError(), "mixingLengthInlet (patch values)");
}

// ---- compressible inflow/outflow boundaries (milestone H; see device_boundary.cuh) ------------------------------------
namespace {
constexpr int kTPBn = 256;
inline int blocksN(int n) { return (n + kTPBn - 1)/kTPBn; }

// 0.5*psi*gM1ByG*neg(phi)*magSqr(U), each field product rounded alone; without the gM1ByG factor when `factor` is false,
// totalPressure's form for gamma <= 1 (totalPressureFvPatchScalarField.C:183-200)
__device__ __forceinline__ scalar totalHead(scalar psi, scalar gM1ByG, bool factor, scalar phi, scalar ux, scalar uy,
                                            scalar uz)
{
    const scalar ng = (phi < 0) ? scalar(1) : scalar(0);   // Foam::neg
    const scalar m = ux*ux + uy*uy + uz*uz;               // magSqr
    scalar t = __dmul_rn(scalar(0.5), psi);
    if (factor) t = __dmul_rn(t, gM1ByG);
    t = __dmul_rn(t, ng);
    return __dmul_rn(t, m);
}
__global__ void totalPressurePsiKernel(int n, const label* __restrict__ faces, const scalar* __restrict__ p0,
                                       const scalar* __restrict__ gamma, const scalar* __restrict__ phi,
                                       const scalar* __restrict__ ux, const scalar* __restrict__ uy,
                                       const scalar* __restrict__ uz, const scalar* __restrict__ psi,
                                       scalar* __restrict__ ref)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    const scalar g = gamma[i];
    if (g > 1)
    {
        const scalar gM1ByG = (g - 1)/g;
        ref[k] = p0[i]/pow(scalar(1.0) + totalHead(psi[k], gM1ByG, true, phi[k], ux[k], uy[k], uz[k]),
                           scalar(1.0)/gM1ByG);
    }
    else
        ref[k] = p0[i]/(scalar(1.0) + totalHead(psi[k], scalar(0), false, phi[k], ux[k], uy[k], uz[k]));
}
__global__ void totalTemperatureKernel(int n, const label* __restrict__ faces, const scalar* __restrict__ T0,
                                       const scalar* __restrict__ gamma, const scalar* __restrict__ phi,
                                       const scalar* __restrict__ ux, const scalar* __restrict__ uy,
                                       const scalar* __restrict__ uz, const scalar* __restrict__ psi,
                                       scalar* __restrict__ ref)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    const scalar g = gamma[i];
    // totalTemperatureFvPatchScalarField.C:162-166: the factor (gamma - 1)/gamma for every gamma. This passed it through
    // totalPressure's marker, so a gamma of 1 or below ran without it: T0/(1 + 0.5 psi neg(phi) |U|^2) where OpenFOAM
    // has T0 at gamma 1
    const scalar gM1ByG = (g - scalar(1.0))/g;
    ref[k] = T0[i]/(scalar(1.0) + totalHead(psi[k], gM1ByG, true, phi[k], ux[k], uy[k], uz[k]));
}
// the advective family's updateCoeffs (advectiveFvPatchField.C:171-319, Euler's form) on each face of `faces`, its
// advectionSpeed() by the face's kind: 0 waveTransmissive, phi_b/rho_b then /|Sf|, plus sqrt(gamma/psi_b)
// (waveTransmissiveFvPatchField.C:119-137); 1 advective, phi_b/(rho_b*|Sf|) (advectiveFvPatchField.C:161, the product
// formed first), phi_b/|Sf| for a volume flux (:165); 2 acousticWaveTransmissive, its constant advectiveSpeed
// (acousticWaveTransmissiveFvPatchField.C:106). zeroGradient: the control's valueFraction 0 on every face
__global__ void waveTransmissiveKernel(int n, const label* __restrict__ faces, const scalar* __restrict__ fieldInf,
                                       const scalar* __restrict__ lInf, const scalar* __restrict__ gamma,
                                       const label* __restrict__ kind, const scalar* __restrict__ speed,
                                       const scalar* __restrict__ fOld, const scalar* __restrict__ phi,
                                       const scalar* __restrict__ rho, const scalar* __restrict__ psi,
                                       const scalar* __restrict__ magSf, const scalar* __restrict__ dc,
                                       scalar deltaT, int phiIsMass, int zeroGradient, scalar* __restrict__ ref,
                                       scalar* __restrict__ vf)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    if (zeroGradient)
    {
        ref[k] = fOld[k];
        vf[k] = scalar(0);
        return;
    }
    scalar adv;                                                // advectionSpeed()
    if (kind[i] == 2)
    {
        adv = speed[i];
    }
    else if (kind[i] == 1)
    {
        adv = phiIsMass ? phi[k]/__dmul_rn(rho[k], magSf[k]) : phi[k]/magSf[k];
    }
    else
    {
        scalar ph = phi[k];
        if (phiIsMass) ph = ph/rho[k];
        adv = ph/magSf[k] + sqrt(gamma[i]/psi[k]);
    }
    const scalar w = (adv > 0) ? adv : scalar(0);              // max(advectionSpeed, 0)
    const scalar alpha = __dmul_rn(__dmul_rn(w, deltaT), dc[k]);
    if (lInf[i] > 0)
    {
        const scalar kk = __dmul_rn(w, deltaT)/lInf[i];
        ref[k] = (fOld[k] + __dmul_rn(kk, fieldInf[i]))/(scalar(1.0) + kk);
        vf[k] = (scalar(1.0) + kk)/((scalar(1.0) + alpha) + kk);
    }
    else
    {
        ref[k] = fOld[k];
        vf[k] = scalar(1.0)/(scalar(1.0) + alpha);
    }
}
} // namespace

void deviceUpdateTotalPressurePsi(DeviceBoundary& db, const DeviceBuffer<label>& faces, const DeviceBuffer<scalar>& p0,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<scalar>& phiB,
                                  const DeviceBuffer<scalar>& Uxb, const DeviceBuffer<scalar>& Uyb,
                                  const DeviceBuffer<scalar>& Uzb, const DeviceBuffer<scalar>& psiB)
{
    const int n = static_cast<int>(faces.size());
    if (!n) return;
    totalPressurePsiKernel<<<blocksN(n), kTPBn>>>(n, faces.data(), p0.data(), gamma.data(), phiB.data(), Uxb.data(),
                                                  Uyb.data(), Uzb.data(), psiB.data(), db.refValue.data());
    cudaCheck(cudaGetLastError(), "totalPressure (psi)");
}

void deviceUpdateTotalTemperature(DeviceBoundary& db, const DeviceBuffer<label>& faces, const DeviceBuffer<scalar>& T0,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<scalar>& phiB,
                                  const DeviceBuffer<scalar>& Uxb, const DeviceBuffer<scalar>& Uyb,
                                  const DeviceBuffer<scalar>& Uzb, const DeviceBuffer<scalar>& psiB)
{
    const int n = static_cast<int>(faces.size());
    if (!n) return;
    totalTemperatureKernel<<<blocksN(n), kTPBn>>>(n, faces.data(), T0.data(), gamma.data(), phiB.data(), Uxb.data(),
                                                  Uyb.data(), Uzb.data(), psiB.data(), db.refValue.data());
    cudaCheck(cudaGetLastError(), "totalTemperature");
}

void deviceUpdateWaveTransmissive(DeviceBoundary& db, const DeviceBuffer<label>& faces,
                                  const DeviceBuffer<scalar>& fieldInf, const DeviceBuffer<scalar>& lInf,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<label>& kind,
                                  const DeviceBuffer<scalar>& speed, const DeviceBuffer<scalar>& fOldB,
                                  const DeviceBuffer<scalar>& phiB, const DeviceBuffer<scalar>& rhoB,
                                  const DeviceBuffer<scalar>& psiB, scalar deltaT, bool phiIsMass, bool zeroGradient)
{
    const int n = static_cast<int>(faces.size());
    if (!n) return;
    if (kind.size() != faces.size() || speed.size() != faces.size())
        throw std::runtime_error("brae: deviceUpdateWaveTransmissive was handed per-face arrays of the wrong size");
    waveTransmissiveKernel<<<blocksN(n), kTPBn>>>(n, faces.data(), fieldInf.data(), lInf.data(), gamma.data(),
                                                  kind.data(), speed.data(), fOldB.data(), phiB.data(), rhoB.data(),
                                                  psiB.data(), db.magSf.data(), db.deltaCoeffs.data(), deltaT,
                                                  phiIsMass ? 1 : 0, zeroGradient ? 1 : 0, db.refValue.data(),
                                                  db.valueFraction.data());
    cudaCheck(cudaGetLastError(), "waveTransmissive");
}

}   // namespace brae
