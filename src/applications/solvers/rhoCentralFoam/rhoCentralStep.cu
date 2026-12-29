// rhoCentralStep.cu -- the device arm. See the header; the arithmetic is the host arm's (rhoCentralStep_cpp.cu).
//
// Per step:
//   centralFluxes (rhoCentralFlux.cu)                 rhoCentralFoam.C:102-210
//   cellKernel   fvc::div gathered in OpenFOAM's face order, then the four cell stages   :222-286
//   deviceUpdateInletOutlet on U, T, p                 :195's phi decides each inletOutlet face (shared, milestone D)
//   deviceBCValue on U (x3)                            :232 U.correctBoundaryConditions (shared DeviceBoundary)
//   deviceBCValue on T with the cells' old T           :265 Tw.evaluate() inside the energy BCs
//   patchKernel  transformPatchU, updatePatchFace      :232 on the transform faces, :233, 265-271
//   deviceBCValue on p                                 :287
//   rhoBKernel   rho_b = psi_b*p_b                     :288
//   courantKernel                                       centralCourantNo.H, kept on the device
#include "rhoCentralStep.cuh"
#include "rhoCentralCellUpdate.cuh"
#include "rhoCentralFlux.cuh"
#include "rhoCentralPatchUpdate.cuh"
#include "rhoCentralViscous.cuh"
#include "rhoCentralSlipBCs.cuh"
#include "rhoCentralMappedBCs.cuh"   // the mapped family on U and the heat-addition inlet on T

#include "device_boundary.cuh"
#include "device_blas.cuh"            // deviceGatherIndexed: the thermal conditions' cells
#include "device_fvc_smooth.cuh"      // fvc::smooth for LTS (milestone I)
#include "fvc_smooth_cpp.cuh"         // ...and the host wave, its oracle
#include "dynamic_motion_solver_fv_mesh_cpp.cuh"   // mesh.update() (milestone K)
#include "face_cpp.cuh"                // face::centre (movingWallVelocity)
#include "primitive_patch_cpp.cuh"    // CellFaces
#include "inter_phase_time.cuh"        // BRAE_INTER_PHASE_TIME (off by default)
#include "turbulent_inlet_draws_cpp.cuh"   // the synthetic-turbulence inlets on U, drawn at :232
#include "coded_bc_device.cuh"         // DeviceCodedPatch: codedFixedValue and codedMixed on U and p
#include "active_baffle_velocity_cpp.cuh"   // the opening baffles' update (updateActiveBaffles)
#include "device_cyclic.cuh"           // refreshDeviceCyclicAreas: the pair's areas after the baffles' split

#include <cuda_runtime.h>
#include <optional>
#include <string>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace brae {
namespace gpu {
namespace rhoCentral {

using namespace brae::rhoCentral;

namespace {

constexpr int kTPB = 256;
inline int blocksFor(int n) { return (n + kTPB - 1)/kTPB; }
constexpr int kReportWindow = 256;

struct CellState
{
    scalar *rho, *rhoUx, *rhoUy, *rhoUz, *rhoE, *e, *T, *Told, *p, *psi, *Ux, *Uy, *Uz;
};
struct FluxesIn
{
    const scalar *phi, *phiUx, *phiUy, *phiUz, *phiEp, *amaxSf;
    const scalar *phiB, *phiUxB, *phiUyB, *phiUzB, *phiEpB, *amaxSfB;
    // a coupled pair's faces (DeviceFluxes::phiC...), each its owner's alone, and DeviceCyclic's per-cell map of them
    // (ifCellStart/ifPerm, face order); null on a mesh without a pair
    const scalar *phiC = nullptr, *phiUxC = nullptr, *phiUyC = nullptr, *phiUzC = nullptr, *phiEpC = nullptr;
    const scalar *amaxSfC = nullptr;
    const label *cStart = nullptr, *cPerm = nullptr;
};

// fvc::div (surfaceIntegrate, fvcSurfaceIntegrate.C:45-78) gathered in OpenFOAM's scatter order -- owner (+) and
// neighbour (-) faces merged by face index, then the non-empty patch faces (sums only: no product to round)
struct DivGather
{
    scalar d0, d1, d2, d3, d4, sa;
};
__device__ __forceinline__ DivGather gatherDiv(int c, const label* __restrict__ ownerStart,
                                               const label* __restrict__ losort, const label* __restrict__ losortStart,
                                               const label* __restrict__ bndCellStart, const label* __restrict__ bndPerm,
                                               const label* __restrict__ bndIsEmpty, const FluxesIn& Fx)
{
    scalar d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, sa = 0;
    int fo = ownerStart[c];
    const int foEnd = ownerStart[c + 1];
    int kn = losortStart[c];
    const int knEnd = losortStart[c + 1];
    while (fo < foEnd || kn < knEnd)
    {
        if ((kn >= knEnd) || (fo < foEnd && fo < losort[kn]))
        {
            d0 += Fx.phi[fo];
            d1 += Fx.phiUx[fo];
            d2 += Fx.phiUy[fo];
            d3 += Fx.phiUz[fo];
            d4 += Fx.phiEp[fo];
            sa += Fx.amaxSf[fo];
            ++fo;
        }
        else
        {
            const int f = losort[kn];
            d0 -= Fx.phi[f];
            d1 -= Fx.phiUx[f];
            d2 -= Fx.phiUy[f];
            d3 -= Fx.phiUz[f];
            d4 -= Fx.phiEp[f];
            sa += Fx.amaxSf[f];
            ++kn;
        }
    }
    for (int q = bndCellStart[c]; q < bndCellStart[c + 1]; ++q)
    {
        const int k = bndPerm[q];
        if (bndIsEmpty[k]) continue;
        d0 += Fx.phiB[k];
        d1 += Fx.phiUxB[k];
        d2 += Fx.phiUyB[k];
        d3 += Fx.phiUzB[k];
        d4 += Fx.phiEpB[k];
        sa += Fx.amaxSfB[k];
    }
    // a coupled patch's faces are patch faces to surfaceIntegrate (fvcSurfaceIntegrate.C:63-75 loops every patch):
    // each side's face adds its own flux to its own cell, and the other side's face is the other cell's
    if (Fx.cStart)
        for (int q = Fx.cStart[c]; q < Fx.cStart[c + 1]; ++q)
        {
            const int j = Fx.cPerm[q];
            d0 += Fx.phiC[j];
            d1 += Fx.phiUxC[j];
            d2 += Fx.phiUyC[j];
            d3 += Fx.phiUzC[j];
            d4 += Fx.phiEpC[j];
            sa += Fx.amaxSfC[j];
        }
    return DivGather{d0, d1, d2, d3, d4, sa};
}

// fvc::div (surfaceIntegrate, fvcSurfaceIntegrate.C:45-78) gathered in OpenFOAM's scatter order -- owner (+) and
// neighbour (-) faces merged by face index, then the non-empty patch faces, then / V -- and the cell's update.
// surfaceSum(amaxSf) for the Courant number rides along (+ on both sides, fvcSurfaceIntegrate.C:165-166).
// kMoving (milestone K): a moving mesh's instantiation, its stages on V0; the static one is the kernel as it was, so a
// static mesh's arithmetic is the same to the bit
template <bool kMoving>
__global__ void cellKernel(int nC, int slot, scalar rDeltaT0, int v0, int v1, int v2, GasCoeffs gas,
                           const label* __restrict__ ownerStart, const label* __restrict__ losort,
                           const label* __restrict__ losortStart, const label* __restrict__ bndCellStart,
                           const label* __restrict__ bndPerm, const label* __restrict__ bndIsEmpty,
                           const scalar* __restrict__ V, FluxesIn Fx, CellState S,
                           scalar* __restrict__ coCell, int* __restrict__ status, const scalar* __restrict__ rDT,
                           const scalar* __restrict__ V0)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar rDeltaT = rDT ? rDT[c] : rDeltaT0;   // localEuler: the cell's own (milestone I)
    const DivGather g = gatherDiv(c, ownerStart, losort, losortStart, bndCellStart, bndPerm, bndIsEmpty, Fx);
    scalar d0 = g.d0, d1 = g.d1, d2 = g.d2, d3 = g.d3, d4 = g.d4;
    const scalar sa = g.sa;
    const scalar Vc = V[c];
    coCell[c] = sa;
    d0 /= Vc;
    d1 /= Vc;
    d2 /= Vc;
    d3 /= Vc;
    d4 /= Vc;

    // the four stages of rhoCentralCellUpdate.cuh, back to back
    const scalar Told = S.T[c];
    // the moving mesh's old volume (milestone K) in its own stage functions: a static mesh keeps the stages it had,
    // expression for expression (one shared V0c = Vc changed nvcc's multiply-add contraction there)
    MomentumNew m;
    EnergyNew en;
    if constexpr (kMoving)
    {
        m = momentumStageMoving(rDeltaT, Vc, V0[c], d0, d1, d2, d3, v0, v1, v2, S.rho[c], S.rhoUx[c], S.rhoUy[c],
                                S.rhoUz[c]);
        en = energyStageMoving(rDeltaT, Vc, V0[c], d4, S.rhoE[c], m.rho, m.Ux, m.Uy, m.Uz);
    }
    else
    {
        (void)V0;
        m = momentumStage(rDeltaT, Vc, d0, d1, d2, d3, v0, v1, v2, S.rho[c], S.rhoUx[c], S.rhoUy[c], S.rhoUz[c]);
        en = energyStage(rDeltaT, Vc, d4, S.rhoE[c], m.rho, m.Ux, m.Uy, m.Uz);
    }
    const ThermoNew th = thermoStage(en.e, S.p[c], Told, gas);
    const scalar p = pressureStage(m.rho, th.psi);
    S.rho[c] = m.rho;
    S.rhoUx[c] = m.rhoUx;
    S.rhoUy[c] = m.rhoUy;
    S.rhoUz[c] = m.rhoUz;
    S.Ux[c] = m.Ux;
    S.Uy[c] = m.Uy;
    S.Uz[c] = m.Uz;
    S.rhoE[c] = en.rhoE;
    S.e[c] = en.e;
    S.Told[c] = Told;
    S.T[c] = th.T;
    S.psi[c] = th.psi;
    S.p[c] = p;
    const int st = th.status | physicalStatus(m.rho, p, th.T, en.e);
    if (st) atomicOr(&status[slot], st);
}

struct PatchState
{
    scalar *rho, *rhoUx, *rhoUy, *rhoUz, *rhoE, *e, *T, *psi, *Ux, *Uy, *Uz;
    const scalar *p, *TbEval;
};
// the cells' new rho and U, and each face's transform (rhoCentralPatchUpdate.cuh; Case::bUTransform and friends)
struct PatchTransforms
{
    const scalar *rhoC, *UxC, *UyC, *UzC;
    const int* kind;
    const tensor* R;
    const char *rhoConstraint, *TseedOwn;
};

// gradientEnergy's evaluate (fixedGradientFvPatchField::evaluate on e): e_b = e_P + gradient/deltaCoeffs, with
// gradient = Cpv(p_b, Tw)*Tw.snGrad() + deltaCoeffs*(he(p_b, Tw) - he(p_b, Tw)) (gradientEnergyFvPatchScalarField.C:
// 111-116). Tw.snGrad() is a fixedGradient T's gradient (fixedGradientFvPatchField.H:204-207), 0 on a zeroGradient T;
// the two he are one mixture's same arithmetic under pureMixture, so their difference is exactly 0. A zeroGradient T
// keeps e_b = e_P to the bit (e_P + 0/deltaCoeffs).
__device__ __forceinline__
scalar gradientEnergyFace(
    scalar eCell,
    scalar pB,
    scalar Tw,
    scalar gradT,
    scalar dc,
    const GasCoeffs& gas)
{
    const scalar g = __dmul_rn(gasCv(pB, Tw, gas), gradT) + __dmul_rn(dc, scalar(0));
    return eCell + g/dc;
}

// mixedEnergy's evaluate on a face whose T does not fix its value (externalWallHeatFluxTemperature, its fixesValue()
// false, externalWallHeatFluxTemperatureFvPatchScalarField.H:255-258): e_b = lerp(e_P + refGrad/deltaCoeffs, refValue,
// valueFraction) (mixedFvPatchField.C:239-247; lerp = (1 - t)a + tb, Scalar.H:326-329) with refValue = he(p_b,
// Tw.refValue) and refGrad = Cpv(p_b, Tw)*Tw.refGrad() + deltaCoeffs*(he(p_b, Tw) - he(p_b, Tw)) (mixedEnergyFvPatch
// ScalarField.C:118-129), the two he one mixture's same arithmetic, so their difference exactly 0. thermo.correct() then
// inverts T_b from it (hePsiThermo.C:97-137), as for a zeroGradient T
__device__ __forceinline__
scalar mixedEnergyFace(
    scalar eCell,
    scalar pB,
    scalar Tw,
    scalar vf,
    scalar TrefValue,
    scalar refGradT,
    scalar dc,
    const GasCoeffs& gas)
{
    const scalar eRef = gasEs(pB, TrefValue, gas);
    const scalar g = __dmul_rn(gasCv(pB, Tw, gas), refGradT) + __dmul_rn(dc, scalar(0));
    return (scalar(1) - vf)*(eCell + g/dc) + vf*eRef;
}

// ioCount: the inletOutlet diagnostic, over the faces where U, p or T is inletOutlet -- [0] the face-steps whose phi was
// negative (inflow), [1] all of them. gradT and dcT (null when no T patch is fixedGradient): T's refGrad and deltaCoeffs,
// for gradientEnergy's e_b on a face whose T does not fix its value
__global__ void patchKernel(int nB, int slot, GasCoeffs gas, int ctrl, const label* __restrict__ bCell,
                            const int* __restrict__ TfixesValue, const scalar* __restrict__ eCell, PatchState B,
                            PatchTransforms X, int* __restrict__ status, const scalar* __restrict__ phiB,
                            const char* __restrict__ ioFace, unsigned long long* __restrict__ ioCount,
                            const scalar* __restrict__ gradT, const scalar* __restrict__ dcT,
                            const char* __restrict__ freeMixedT, const scalar* __restrict__ vfT,
                            const scalar* __restrict__ refValueT, const scalar* __restrict__ refGradT)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    const label c = bCell[k];
    if (ioCount && ioFace[k])   // counted once a step: the viscous step updates the patches twice (:265-271, :280)
    {
        atomicAdd(&ioCount[1], 1ull);
        if (phiB[k] < 0) atomicAdd(&ioCount[0], 1ull);
    }
    if (X.kind[k])   // U.correctBoundaryConditions() on a transform face (:232)
    {
        const vector Ub = transformPatchU(X.kind[k], X.R[k], vector{X.UxC[c], X.UyC[c], X.UzC[c]}, ctrl);
        B.Ux[k] = Ub.x;
        B.Uy[k] = Ub.y;
        B.Uz[k] = Ub.z;
    }
    const scalar Tseed = X.TseedOwn[k] ? B.T[k] : B.TbEval[k];
    scalar eP = (gradT && !TfixesValue[k] && !X.TseedOwn[k])
              ? gradientEnergyFace(eCell[c], B.p[k], B.TbEval[k], gradT[k], dcT[k], gas)
              : eCell[c];
    if (freeMixedT && freeMixedT[k])
    {
        eP = mixedEnergyFace(eCell[c], B.p[k], B.TbEval[k], vfT[k], refValueT[k], refGradT[k], dcT[k], gas);
    }
    const PatchNew b = updatePatchFace(TfixesValue[k], patchRhoMid(X.rhoConstraint[k], X.rhoC[c], B.rho[k], ctrl),
                                       B.Ux[k], B.Uy[k], B.Uz[k], eP, Tseed, B.p[k], gas);
    B.rhoUx[k] = b.rhoUx;
    B.rhoUy[k] = b.rhoUy;
    B.rhoUz[k] = b.rhoUz;
    B.e[k] = b.e;
    B.T[k] = b.T;
    B.psi[k] = b.psi;
    B.rhoE[k] = b.rhoE;
    if (b.status) atomicOr(&status[slot], b.status);
}

// fixedEnergy::updateCoeffs on a totalTemperature face at the e matrix's construction (milestone H): Tw.evaluate() has
// just re-evaluated T_b (refValue), and he_b = thermo.he(p_b, T_b). Nothing else moves: T_b's own slot, psi_b and alpha_b
// keep the first thermo.correct()'s until the correct after the solve.
__global__ void fixedEnergyFaceKernel(int n, const label* __restrict__ faces, GasCoeffs gas,
                                      const scalar* __restrict__ Tref, const scalar* __restrict__ pB,
                                      scalar* __restrict__ eB)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    eB[k] = gasEs(pB[k], Tref[k], gas);
}

// fixedMean's and fixedMeanOutletInlet's faces at the e matrix's construction: fixedEnergy's operator==(he(p_b, T_b))
// on a fixedMean face (fixedEnergyFvPatchScalarField.C:95-112), and on a fixedMeanOutletInlet face mixedEnergy's refValue
// he(p_b, Tw.refValue) (mixedEnergyFvPatchScalarField.C:103-131), which the e corrector takes where the face is fixed
// (bcType 1, outflow); an inflow face's valueFraction is 0, its refGrad Cpv*0 + deltaCoeffs*(he(p_b, T_b) - he(p_b, T_b,
// faceCells)) = 0 under this solver's one gas, and its he_b stays :265's
// The thermo on the patch faces that alphat's thermal conditions read through the compressible RAS closure
// (alphat_wall_function.cuh): alpha_ = alphah(T_b) as hePsiThermo::calculate leaves it, CpByCpv(p_b, T_b) and Cp(p_b, T_b)
// (heThermo.C:628-644, :880-898), and he's snGrad, deltaCoeffs*(he_b - he_c) (fvPatchField::snGrad on a patch that fixes
// T, fixedEnergy; the closure is handed it only where T's patch fixes the value)
__global__ void patchThermoKernel(
    int n,
    GasCoeffs gas,
    const label* __restrict__ cell,
    const scalar* __restrict__ TB,
    const scalar* __restrict__ pB,
    const scalar* __restrict__ eB,
    const scalar* __restrict__ e,
    const scalar* __restrict__ dc,
    scalar* __restrict__ alphaB,
    scalar* __restrict__ CpByCpvB,
    scalar* __restrict__ CpB,
    scalar* __restrict__ heSnGradB)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    alphaB[i] = gasAlphah(TB[i], gas);
    CpByCpvB[i] = gasGamma(pB[i], TB[i], gas);
    CpB[i] = gasCp(pB[i], TB[i], gas);
    heSnGradB[i] = dc[i]*(eB[i] - e[cell[i]]);
}

__global__ void fixedMeanEnergyFaceKernel(
    int n,
    const label* __restrict__ faces,
    GasCoeffs gas,
    const label* __restrict__ bcType,
    const scalar* __restrict__ Tref,
    const scalar* __restrict__ pB,
    scalar* __restrict__ eB)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    if (bcType[k] != 1) return;
    eB[k] = gasEs(pB[k], Tref[k], gas);
}

// e's patch coefficients at the e matrix's construction (rhoCentralFoam.C:273-277), where gradientEnergy's and
// mixedEnergy's updateCoeffs run Tw.evaluate() on the cells' T of the first thermo.correct() (Tw here) with p_b still the
// step before's: on a face whose T is not a transform, eGrad = Cpv(p_b, Tw)*Tw.snGrad() (a zeroGradient or fixedGradient
// T's gradient, gradientEnergyFvPatchScalarField.C:111-116) or Cpv(p_b, Tw)*Tw.refGrad() (a mixed T,
// mixedEnergyFvPatchScalarField.C:122-128), the deltaCoeffs*(he - he) term exactly 0 under pureMixture; and on a mixed T
// face eRef = he(p_b, Tw.refValue()) (:121). refGradT is T's refGrad: a fixedGradient's gradient, a mixed's refGrad, 0
// elsewhere.
__global__
void energyBoundaryKernel(
    int nB,
    GasCoeffs gas,
    const label* __restrict__ Ttype,
    const char* __restrict__ TseedOwn,
    const scalar* __restrict__ pB,
    const scalar* __restrict__ Tw,
    const scalar* __restrict__ refGradT,
    const scalar* __restrict__ refValueT,
    scalar* __restrict__ eGrad,
    scalar* __restrict__ eRef)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    if (TseedOwn[k])
    {
        eGrad[k] = 0;
        eRef[k] = 0;
        return;
    }
    eGrad[k] = __dmul_rn(gasCv(pB[k], Tw[k], gas), refGradT[k]) + scalar(0);
    eRef[k] = (Ttype[k] == 5) ? gasEs(pB[k], refValueT[k], gas) : scalar(0);
}

// the control inletOutletInverted: the switch fed -phi
__global__ void negateKernel(int n, const scalar* __restrict__ a, scalar* __restrict__ b)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k < n) b[k] = -a[k];
}

// permeableAlphaPressureInletOutletVelocity (`alpha none`) at :232's U.correctBoundaryConditions(): refValue
// (phi/(rho_b*magSf))*n on this step's mass flux and valueFraction neg(phi), the same on every component
// (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:140-158). rho_b is :288's of the step before (rho is
// `calculated`, so :224's solve leaves its patches). The host arm's updatePermeableAlphaVelocity is the same arithmetic.
// rhoDropped: the control BRAE_CONTROL_PERMEABLE_RHO_DROPPED, the mass flux taken as a volumetric one (phi/magSf).
__global__
void permeableVelocityKernel(
    int n,
    const label* __restrict__ faces,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ rhoB,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    int rhoDropped,
    scalar* __restrict__ vf0,
    scalar* __restrict__ vf1,
    scalar* __restrict__ vf2,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n)
    {
        return;
    }
    const label k = faces[i];
    const scalar un = rhoDropped ? phiB[k]/magSf[k] : phiB[k]/(rhoB[k]*magSf[k]);
    const scalar f = (phiB[k] < scalar(0)) ? scalar(1) : scalar(0);
    vf0[k] = f;
    vf1[k] = f;
    vf2[k] = f;
    r0[k] = nx[k]*un;
    r1[k] = ny[k]*un;
    r2[k] = nz[k]*un;
}

// rho.boundaryFieldRef() == psi.boundaryField()*p.boundaryField(), rhoCentralFoam.C:288
__global__ void rhoBKernel(int nB, const scalar* __restrict__ psiB, const scalar* __restrict__ pB,
                           scalar* __restrict__ rhoB)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB) return;
    rhoB[k] = psiB[k]*pB[k];
}

// centralCourantNo.H: CoNum = 0.5*gMax(sumAmaxSf/V)*dt, meanCoNum = 0.5*(gSum(sumAmaxSf)/gSum(V))*dt
// ---- local time stepping (milestone I), setRDeltaT.H -------------------------------------------------------------
// fvc::surfaceSum(amaxSf), the gather the cell kernels make too (its sa), ahead of them: rDeltaT needs it first
__global__ void surfaceSumKernel(int nC, const label* __restrict__ ownerStart, const label* __restrict__ losort,
                                 const label* __restrict__ losortStart, const label* __restrict__ bndCellStart,
                                 const label* __restrict__ bndPerm, const label* __restrict__ bndIsEmpty, FluxesIn Fx,
                                 scalar* __restrict__ sa)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    sa[c] = gatherDiv(c, ownerStart, losort, losortStart, bndCellStart, bndPerm, bndIsEmpty, Fx).sa;
}
// setRDeltaT.H:14-19: max(1/maxDeltaT, surfaceSum(amaxSf)/((2*maxCo)*V)) -- (2*maxCo)*V is a field first, then the
// quotient; max(s, x) is (s > x) ? s : x
__global__ void rDeltaTKernel(int nC, scalar rMaxDeltaT, scalar twoMaxCo, const scalar* __restrict__ sa,
                              const scalar* __restrict__ V, scalar* __restrict__ rDT)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar x = sa[c]/__dmul_rn(twoMaxCo, V[c]);
    rDT[c] = (rMaxDeltaT > x) ? rMaxDeltaT : x;
}

__global__ void courantKernel(int nC, const scalar* __restrict__ sumA, const scalar* __restrict__ V,
                              double* __restrict__ out)
{
    __shared__ double smax[1024], ssum[1024], sv[1024];
    const int t = threadIdx.x;
    double mx = -1e300, sa = 0, svol = 0;
    for (int i = t; i < nC; i += blockDim.x)
    {
        const double r = sumA[i]/V[i];
        mx = (r > mx) ? r : mx;
        sa += sumA[i];
        svol += V[i];
    }
    smax[t] = mx;
    ssum[t] = sa;
    sv[t] = svol;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1)
    {
        if (t < s)
        {
            smax[t] = (smax[t + s] > smax[t]) ? smax[t + s] : smax[t];
            ssum[t] += ssum[t + s];
            sv[t] += sv[t + s];
        }
        __syncthreads();
    }
    if (t == 0)
    {
        out[0] = smax[0];
        out[1] = ssum[0];
        out[2] = sv[0];
    }
}

// ---- the viscous step's cell kernels (milestone G): the fused cellKernel's stages, split where the correctors go -----
// totalPressure's rho form (milestone K, movingCone's `left`: psi none), totalPressureFvPatchScalarField.C:
// p0 - 0.5*rho_b*neg(phi_b)*magSqr(U_b), each field product rounded alone; the psi form's faces are left as they are
__global__ void totalPressureRhoKernel(int n, const label* __restrict__ faces, const char* __restrict__ rhoForm,
                                       const scalar* __restrict__ p0, const scalar* __restrict__ phi,
                                       const scalar* __restrict__ ux, const scalar* __restrict__ uy,
                                       const scalar* __restrict__ uz, const scalar* __restrict__ rho,
                                       scalar* __restrict__ ref)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n || !rhoForm[i]) return;
    const label k = faces[i];
    const scalar ng = (phi[k] < 0) ? scalar(1) : scalar(0);   // Foam::neg
    const scalar m = ux[k]*ux[k] + uy[k]*uy[k] + uz[k]*uz[k];   // magSqr
    const scalar t = __dmul_rn(__dmul_rn(__dmul_rn(scalar(0.5), rho[k]), ng), m);
    ref[k] = p0[i] - t;
}

// a total-pressure face naming `U rhoU`: rhoU's patch value, rho_b*U_b per component (rhoCentralFoam.C:233's
// rho.boundaryField()*U.boundaryField()), in place of U_b
__global__ void totalPressureRhoUKernel(int n, const label* __restrict__ faces, const char* __restrict__ named,
                                        const scalar* __restrict__ rho, scalar* __restrict__ ux,
                                        scalar* __restrict__ uy, scalar* __restrict__ uz)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n || !named[i]) return;
    const label k = faces[i];
    ux[k] = rho[k]*ux[k];
    uy[k] = rho[k]*uy[k];
    uz[k] = rho[k]*uz[k];
}

// uniformDensityHydrostaticPressure's updateCoeffs (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142): the
// formula's values on its faces, formed once on the host (rhoCentralControls.cu) on a static mesh
__global__
void scatterValuesKernel(
    int n,
    const label* __restrict__ faces,
    const scalar* __restrict__ values,
    scalar* __restrict__ ref)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    ref[faces[i]] = values[i];
}

// energyJump's updateCoeffs on the owner side of a T jump (energyJumpFvPatchScalarField.C:102-126), face i of the owner
// at place face[i] of the pair, its partner on the other side at twin[i]: T's patch evaluated first (Tbp.evaluate(),
// coupledFvPatchField.C:134-150 on jumpCyclicFvPatchField.C:93-129's neighbour value, lerp(T_nbr - jump, T_own, w)),
// then e's jump he(p_b, T_b + jump) - he(p_b, T_b), p_b p's cyclic patch value lerp(p_nbr, p_own, w), which its last
// evaluate left on the same cells. The other side's jump is the owner's negated (jumpCyclicFvPatchField.C:104-108).
// energyJumpAMI's is the same on the owner (energyJumpAMIFvPatchScalarField.C:95-128), the neighbour value the AMI's
// weighted sum (jumpCyclicAMIFvPatchField.C:96-133, cyclicNbrValue: a cyclic's face one slot of weight 1, its cell to
// the bit); its other side has no twin (twin -1) and takes the owner's interpolated (amiJumpSpreadKernel)
__global__
void energyJumpKernel(
    int n,
    const label* __restrict__ face,
    const label* __restrict__ twin,
    const label* __restrict__ own,
    CyclicNbr nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ tJump,
    const scalar* __restrict__ T,
    const scalar* __restrict__ p,
    GasCoeffs gas,
    scalar* __restrict__ eJump)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label j = face[i];
    const scalar t = w[j];
    const scalar jT = tJump[i];
    const scalar Tb = (1 - t)*(cyclicNbrValue(nbr, T, j) - jT) + t*T[own[j]];
    const scalar pb = (1 - t)*cyclicNbrValue(nbr, p, j) + t*p[own[j]];
    const scalar je = gasEs(pb, Tb + jT, gas) - gasEs(pb, Tb, gas);
    eJump[j] = je;
    if (twin[i] >= 0)
    {
        eJump[twin[i]] = -je;
    }
}

// a jump cyclicAMI's other side: its jump() the owner's AMI-interpolated onto each of its faces, the weighted sum from
// zero in slot order (fixedJumpAMIFvPatchField.C:115-131, AMIInterpolation's weightedSum), negated in its
// patchNeighbourField (jumpCyclicAMIFvPatchField.C:126-132). Face q of that side at place to[q] of the pair, its slots
// off[q] .. off[q + 1] of (the owner face's place, weight). After energyJumpKernel, which set the owner's
__global__
void amiJumpSpreadKernel(
    int n,
    const label* __restrict__ to,
    const label* __restrict__ off,
    const label* __restrict__ from,
    const scalar* __restrict__ w,
    scalar* __restrict__ eJump)
{
    const int q = blockIdx.x*blockDim.x + threadIdx.x;
    if (q >= n) return;
    scalar v = 0;
    for (label k = off[q]; k < off[q + 1]; ++k)
    {
        v += w[k]*eJump[from[k]];
    }
    eJump[to[q]] = -v;
}

// a fan's and a porousBafflePressure's inputs on the owner faces of their pairs, face i at place face[i] of the pair:
// phi_b, the face's own mass flux as the coupled face kernel formed it (rhoCentralFoam.C:195), and rho_b, rho's cyclic
// patch value as the density solve's correctBoundaryConditions left it (:224, fvScalarMatrix.C:319), coupledFvPatchField::
// evaluate's lerp(rho_nbr, rho_own, w) (coupledFvPatchField.C:134-150, Scalar.H:326-329) on the cells' new rho. out holds
// (phi_b, rho_b) a face
__global__
void jumpFluxInputsKernel(
    int n,
    const label* __restrict__ face,
    const label* __restrict__ own,
    const label* __restrict__ nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ phiC,
    const scalar* __restrict__ rho,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label j = face[i];
    const scalar t = w[j];
    out[2*i] = phiC[j];
    out[2*i + 1] = (1 - t)*rho[nbr[j]] + t*rho[own[j]];
}

// fan on p across a cyclic (Case::pairFans): on the owner faces at places face[i] of the pair, phi_b and rho_b as
// jumpFluxInputsKernel gathers them, and the face's two cells' p (p's patch values at :287 are formed from them,
// coupledFvPatchField.C:134-150). out holds (phi_b, rho_b, p_own, p_nbr) a face
__global__
void pairFanInputsKernel(
    int n,
    const label* __restrict__ face,
    const label* __restrict__ own,
    const label* __restrict__ nbr,
    const scalar* __restrict__ w,
    const scalar* __restrict__ phiC,
    const scalar* __restrict__ rho,
    const scalar* __restrict__ p,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label j = face[i];
    const scalar t = w[j];
    out[4*i] = phiC[j];
    out[4*i + 1] = (1 - t)*rho[nbr[j]] + t*rho[own[j]];
    out[4*i + 2] = p[own[j]];
    out[4*i + 3] = p[nbr[j]];
}

// rotatingTotalPressure's Up = U_b + rotation on its faces (rotatingTotalPressureFvPatchScalarField.C:115-119), into
// copies of U's patch values the total-pressure kernels read
__global__
void addRotationKernel(
    int n,
    const label* __restrict__ faces,
    const scalar* __restrict__ rx,
    const scalar* __restrict__ ry,
    const scalar* __restrict__ rz,
    scalar* __restrict__ ux,
    scalar* __restrict__ uy,
    scalar* __restrict__ uz)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = faces[i];
    ux[k] = ux[k] + rx[i];
    uy[k] = uy[k] + ry[i];
    uz[k] = uz[k] + rz[i];
}

// flowRateInletVelocity's mass form, updateValues(rhop) (flowRateInletVelocityFvPatchVectorField.C:194-195, called from
// :215-220): avgU = -flowRate/gSum(rho_b*magSf), the value avgU*n. One thread a patch, its faces summed in face order
// (gSum on one process), as FlowRateInletVelocityPatchField::updateFromDensity sums them on the host. asVolumetric (the
// fail-proof's form): rho_b taken as one, the volumetric divisor gSum(magSf)
__global__
void flowRateMassKernel(
    int nPatches,
    int asVolumetric,
    const label* __restrict__ start,
    const label* __restrict__ count,
    const scalar* __restrict__ rate,
    const scalar* __restrict__ rhoB,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    scalar* __restrict__ r0,
    scalar* __restrict__ r1,
    scalar* __restrict__ r2)
{
    const int p = blockIdx.x*blockDim.x + threadIdx.x;
    if (p >= nPatches) return;
    scalar sumRhoA = 0;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        sumRhoA += (asVolumetric ? scalar(1) : rhoB[i])*magSf[i];
    }
    const scalar avgU = -rate[p]/sumRhoA;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        r0[i] = avgU*nx[i];
        r1[i] = avgU*ny[i];
        r2[i] = avgU*nz[i];
    }
}

// fixedMean's updateCoeffs (fixedMeanFvPatchField.C:99-127): the cells' values psi, their area-weighted mean m =
// gSum(magSf*psi)/gSum(magSf), then psi*(|mean|/|m|) where |mean| > SMALL and |m| > 0.5*|mean|, else psi + (mean - m),
// into refValue. One thread a patch, its faces summed in face order (gSum on one process)
__global__
void fixedMeanKernel(
    int nPatches,
    const label* __restrict__ start,
    const label* __restrict__ count,
    const scalar* __restrict__ target,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ cells,
    scalar* __restrict__ ref)
{
    const int p = blockIdx.x*blockDim.x + threadIdx.x;
    if (p >= nPatches) return;
    scalar sA = 0;
    scalar sV = 0;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        sV += magSf[i]*cells[faceCell[i]];
        sA += magSf[i];
    }
    const scalar m = sV/sA;
    const scalar t = target[p];
    const bool scaleIt = fabs(t) > scalar(1e-15) && fabs(m) > scalar(0.5)*fabs(t);
    const scalar factor = fabs(t)/fabs(m);
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        const scalar psi = cells[faceCell[i]];
        ref[i] = scaleIt ? psi*factor : psi + (t - m);
    }
}

// fluxCorrectedVelocity's evaluate on the faces of mask (fluxCorrectedVelocityFvPatchVectorField.C:94-121): zeroGradient's
// value, the cells', then U_b - n*(n & U_b) + n*phi/(rho_b*magSf), rhoCentralFoam's phi being a mass flux (.C:111-115), in
// OpenFOAM's operation order. Written to the faces' stored values, which deviceBCValue returns while ioFresh is set
// (device_boundary_assembly.cu, bcValueKernel). zeroGradientOnly: the control's form, the cells' values alone
__global__ void fluxCorrectedVelocityKernel(
    int n,
    const label* __restrict__ mask,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ rhoB,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    int zeroGradientOnly,
    scalar* __restrict__ sx,
    scalar* __restrict__ sy,
    scalar* __restrict__ sz)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n || !mask[i]) return;
    const label c = faceCell[i];
    const scalar cx = Ux[c];
    const scalar cy = Uy[c];
    const scalar cz = Uz[c];
    if (zeroGradientOnly)
    {
        sx[i] = cx;
        sy[i] = cy;
        sz[i] = cz;
        return;
    }
    const scalar n0 = nx[i];
    const scalar n1 = ny[i];
    const scalar n2 = nz[i];
    const scalar un = __dadd_rn(__dadd_rn(__dmul_rn(n0, cx), __dmul_rn(n1, cy)), __dmul_rn(n2, cz));
    const scalar den = __dmul_rn(rhoB[i], magSf[i]);
    const scalar p = phiB[i];
    sx[i] = __dadd_rn(__dsub_rn(cx, __dmul_rn(n0, un)), __ddiv_rn(__dmul_rn(n0, p), den));
    sy[i] = __dadd_rn(__dsub_rn(cy, __dmul_rn(n1, un)), __ddiv_rn(__dmul_rn(n1, p), den));
    sz[i] = __dadd_rn(__dsub_rn(cz, __dmul_rn(n2, un)), __ddiv_rn(__dmul_rn(n2, p), den));
}

// fanPressure's volumetric flow rate, gSum(phi_b/rho_b) on its patch (fanPressureFvPatchScalarField.C:167-171, a mass
// flux): one thread a patch, its faces summed in face order (gSum on one process)
__global__
void fanFlowRateKernel(
    int nPatches,
    const label* __restrict__ start,
    const label* __restrict__ count,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ rhoB,
    scalar* __restrict__ q)
{
    const int p = blockIdx.x*blockDim.x + threadIdx.x;
    if (p >= nPatches) return;
    scalar sum = 0;
    for (label j = 0; j < count[p]; ++j)
    {
        const label i = start[p] + j;
        sum += phiB[i]/rhoB[i];
    }
    q[p] = sum;
}

// :222-232, the explicit rho and rhoU and U = rhoU/rho; keeps div(phiEp) (over V) for the energy stage and T as the
// step starts (Tw.evaluate()'s and the e -> T inversion's seed)
__global__ void momentumKernel(int nC, scalar rDeltaT0, int v0, int v1, int v2, const label* __restrict__ ownerStart,
                               const label* __restrict__ losort, const label* __restrict__ losortStart,
                               const label* __restrict__ bndCellStart, const label* __restrict__ bndPerm,
                               const label* __restrict__ bndIsEmpty, const scalar* __restrict__ V, FluxesIn Fx,
                               CellState S, scalar* __restrict__ coCell, scalar* __restrict__ divPhiEp,
                               const scalar* __restrict__ rDT, const scalar* __restrict__ V0)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar rDeltaT = rDT ? rDT[c] : rDeltaT0;
    const DivGather g = gatherDiv(c, ownerStart, losort, losortStart, bndCellStart, bndPerm, bndIsEmpty, Fx);
    scalar d0 = g.d0, d1 = g.d1, d2 = g.d2, d3 = g.d3, d4 = g.d4;
    const scalar Vc = V[c];
    coCell[c] = g.sa;
    d0 /= Vc;
    d1 /= Vc;
    d2 /= Vc;
    d3 /= Vc;
    d4 /= Vc;
    divPhiEp[c] = d4;
    S.Told[c] = S.T[c];
    const MomentumNew m = V0 ? momentumStageMoving(rDeltaT, Vc, V0[c], d0, d1, d2, d3, v0, v1, v2, S.rho[c], S.rhoUx[c],
                                                   S.rhoUy[c], S.rhoUz[c])
                             : momentumStage(rDeltaT, Vc, d0, d1, d2, d3, v0, v1, v2, S.rho[c], S.rhoUx[c], S.rhoUy[c],
                                             S.rhoUz[c]);
    S.rho[c] = m.rho;
    S.rhoUx[c] = m.rhoUx;
    S.rhoUy[c] = m.rhoUy;
    S.rhoUz[c] = m.rhoUz;
    S.Ux[c] = m.Ux;
    S.Uy[c] = m.Uy;
    S.Uz[c] = m.Uz;
}
// :258-266, rhoE explicit with - fvc::div(sigmaDotU) (dS; null under the control noSigmaDotU: the inviscid stage),
// e = rhoE/rho - 0.5*magSqr(U) on the corrected U, thermo.correct()'s cell half on the old p
__global__ void energyKernel(int nC, int slot, scalar rDeltaT0, GasCoeffs gas, const scalar* __restrict__ V,
                             const scalar* __restrict__ divPhiEp, const scalar* __restrict__ dS, CellState S,
                             int* __restrict__ status, const scalar* __restrict__ rDT, const scalar* __restrict__ V0)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar rDeltaT = rDT ? rDT[c] : rDeltaT0;
    const scalar Vc = V[c];
    EnergyNew en;
    if (V0)   // a moving mesh (milestone K)
        en = dS ? energyStageViscousMoving(rDeltaT, Vc, V0[c], divPhiEp[c], dS[c], S.rhoE[c], S.rho[c], S.Ux[c], S.Uy[c],
                                           S.Uz[c])
                : energyStageMoving(rDeltaT, Vc, V0[c], divPhiEp[c], S.rhoE[c], S.rho[c], S.Ux[c], S.Uy[c], S.Uz[c]);
    else
        en = dS ? energyStageViscous(rDeltaT, Vc, divPhiEp[c], dS[c], S.rhoE[c], S.rho[c], S.Ux[c], S.Uy[c], S.Uz[c])
                : energyStage(rDeltaT, Vc, divPhiEp[c], S.rhoE[c], S.rho[c], S.Ux[c], S.Uy[c], S.Uz[c]);
    const ThermoNew th = thermoStage(en.e, S.p[c], S.Told[c], gas);
    S.rhoE[c] = en.rhoE;
    S.e[c] = en.e;
    S.T[c] = th.T;
    S.psi[c] = th.psi;
    if (th.status) atomicOr(&status[slot], th.status);
}
// :278-288 after the e corrector: thermo.correct()'s cell half (seeded with the T the first one left), rhoE =
// rho*(e + 0.5*magSqr(U)), p = rho/psi
__global__ void thermoPressureKernel(int nC, int slot, GasCoeffs gas, CellState S, int* __restrict__ status)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar e = S.e[c];
    const ThermoNew th = thermoStage(e, S.p[c], S.T[c], gas);
    const scalar rho = S.rho[c];
    const scalar Ux = S.Ux[c], Uy = S.Uy[c], Uz = S.Uz[c];
    S.rhoE[c] = rho*(e + 0.5*(Ux*Ux + Uy*Uy + Uz*Uz));
    S.T[c] = th.T;
    S.psi[c] = th.psi;
    const scalar p = pressureStage(rho, th.psi);
    S.p[c] = p;
    const int st = th.status | physicalStatus(rho, p, th.T, e);
    if (st) atomicOr(&status[slot], st);
}
// U.correctBoundaryConditions() on the transform faces (the rest is deviceBCValue's)
__global__ void uTransformKernel(int nB, int ctrl, const label* __restrict__ bCell, const int* __restrict__ kind,
                                 const tensor* __restrict__ R, const scalar* __restrict__ Ux,
                                 const scalar* __restrict__ Uy, const scalar* __restrict__ Uz,
                                 scalar* __restrict__ UxB, scalar* __restrict__ UyB, scalar* __restrict__ UzB)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nB || !kind[k]) return;
    const label c = bCell[k];
    const vector Ub = transformPatchU(kind[k], R[k], vector{Ux[c], Uy[c], Uz[c]}, ctrl);
    UxB[k] = Ub.x;
    UyB[k] = Ub.y;
    UzB[k] = Ub.z;
}

void upCmpt(DeviceBuffer<scalar>& d, const std::vector<vector>& h, int j)
{
    std::vector<scalar> t(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) t[i] = (j == 0) ? h[i].x : (j == 1) ? h[i].y : h[i].z;
    d.copyFrom(t);
}

void downCmpt(const DeviceBuffer<scalar>& d, std::vector<vector>& h, int j)
{
    const std::vector<scalar> t = d.host();
    h.resize(t.size());
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        if (j == 0) h[i].x = t[i];
        else if (j == 1) h[i].y = t[i];
        else h[i].z = t[i];
    }
}


class DeviceArm final : public Arm
{
public:
    DeviceArm(const Case& cs, const State& s0, PatchFields& pf, int control) : cs_(cs), control_(control)
    {
        // the device memory the arm holds: what brae's device pool took from the driver to build it (every DeviceBuffer
        // goes through it). Not cudaMemGetInfo's free memory: on the GB10's unified memory that moves with every host
        // allocation: it read 0 and 303 MiB on wedge15Ma5 refined to 307,200 and 76,800 cells, which the pool puts at
        // 898.5 and 224.6 MiB.
        const std::size_t pool0 = brae::detail::devicePool().mallocBytes() - brae::detail::devicePool().freedBytes();
        const int nC = cs.nC, nB = cs.nB;
        dm_ = buildDeviceMesh(cs.m, cs.g, cs.patches);
        if (dm_.nBndFaces != cs.nB || dm_.nInternalFaces != cs.nIF)
            throw std::runtime_error("brae rhoCentralFoam: the device mesh's face layout is not the case's.");
        // a coupled pair's faces (Case::pCoupled): both sides, each its own face, its weights, delta and delta
        // coefficients those of cyclicFvPatch (cyclicFvPatch.C:45-92) or cyclicAMIFvPatch -- Case::pairs, through the
        // shared pair builder (an AMI side's faces its stencil, DeviceCyclic::stencil)
        if (cs.coupled)
        {
            cyc_ = buildDeviceCyclic(cs.pairs, cs.g, cs.patches);
            label nPair = 0;
            for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
                if (cs.coupledPatch(pi)) nPair += cs.patches[pi].size;
            if (cyc_.n != nPair)
                throw std::runtime_error("brae rhoCentralFoam: the coupled pair holds " + std::to_string(cyc_.n)
                                         + " faces and the case's coupled patches " + std::to_string(nPair) + ".");
            if (!cs.tJumps.empty())
                setupEnergyJumps(pf);
            if (!cs.pairFans.empty() || !cs.swirls.empty())
                setupSwirlFans(pf);
        }

        DeviceFields& F = F_;
        F.rho.copyFrom(s0.rho);
        upCmpt(F.rhoUx, s0.rhoU, 0);
        upCmpt(F.rhoUy, s0.rhoU, 1);
        upCmpt(F.rhoUz, s0.rhoU, 2);
        F.rhoE.copyFrom(s0.rhoE);
        F.e.copyFrom(s0.e);
        F.T.copyFrom(s0.T);
        F.p.copyFrom(s0.p);
        F.psi.copyFrom(s0.psi);
        upCmpt(F.Ux, s0.U, 0);
        upCmpt(F.Uy, s0.U, 1);
        upCmpt(F.Uz, s0.U, 2);
        F.rhoB.copyFrom(s0.rhoB);
        upCmpt(F.rhoUxB, s0.rhoUB, 0);
        upCmpt(F.rhoUyB, s0.rhoUB, 1);
        upCmpt(F.rhoUzB, s0.rhoUB, 2);
        F.rhoEB.copyFrom(s0.rhoEB);
        F.eB.copyFrom(s0.eB);
        F.TB.copyFrom(s0.TB);
        F.pB.copyFrom(s0.pB);
        F.psiB.copyFrom(s0.psiB);
        upCmpt(F.UxB, s0.UB, 0);
        upCmpt(F.UyB, s0.UB, 1);
        upCmpt(F.UzB, s0.UB, 2);
        X_.allocate(nC, cs.nIF, nB);

        // the patch fields, through brae's device boundary (the same flat layout: no coupled patch is accepted)
        dbU_ = buildDeviceVectorBoundary(pf.U, cs.patches, cs.g, false, nullptr, false);
        // U's inletOutlet faces start with the switch OFF: OpenFOAM's dictionary constructor sets valueFraction 0
        // (inletOutletFvPatchField.C) and nothing updates U's patches before :218's fvc::grad(U), whose patch
        // correction takes the mixed snGrad, refGrad = 0 there. The shared builder seeds the face fixedValue(inletValue)
        // because its other callers switch before any read; here tauMC is the one read that comes first (milestone H,
        // measured on LadenburgJet60psi's outlet: 3.96e-06 m/s in the 20 outlet cells at step one, 0 with this).
        // atmBoundaryLayerInletVelocity's faces start ON (valueFraction 1, atmBoundaryLayerInletVelocityFvPatchVectorField
        // .C:55-79): the builder's seed is its constructor's state. CONTROL BRAE_CONTROL_RCF_ABL_STARTS_OFF=1: off, as
        // plain inletOutlet's
        static const bool ablStartsOff = std::getenv("BRAE_CONTROL_RCF_ABL_STARTS_OFF") != nullptr;
        if (cs.ioU)
            for (int c = 0; c < 3; ++c)
            {
                std::vector<label> ty = dbU_.comp[c].bcType.host();
                const std::vector<label> io = dbU_.comp[c].ioMask.host();   // U's own inletOutlet faces
                for (label k = 0; k < nB; ++k)
                    if (io[k] && (ablStartsOff || !cs.bIoStartsOn[static_cast<std::size_t>(k)])) ty[k] = 0;
                dbU_.comp[c].bcType.copyFrom(ty);
            }
        // ...and a uniformFixedGradient U with a `value` starts with its gradient ZERO: its dictionary constructor takes
        // fixedGradientFvPatchField(p, iF), gradient_ Zero (uniformFixedGradientFvPatchField.C:66, fixedGradientFvPatchField
        // .C:68-76), and only its first updateCoeffs, inside :232's U.correctBoundaryConditions(), sets uniformGradient
        // (:131-151). :218's fvc::grad(U) for tauMC reads it first, through gaussGrad's patch correction (snGrad() =
        // gradient_). MEASURED on the bc_rows supersonic channel (U_outlet arm, mu 0.5): with the file's value held and the
        // gradient from the start, every field 1e-6 from OpenFOAM at step one and U 2.5e-08 at step 200. The faces take
        // their gradient back where :232 runs (switchInletOutlet). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: neither
        // the value nor the gradient held (rhoCentralCreateFields_cpp.cu).
        static const bool heldEvaluated = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (!heldEvaluated)
        {
            label k0 = 0;
            for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
            {
                if (cs.coupledPatch(pi)) continue;   // no flat face (Case::pCoupled)
                const fvPatchField<vector>& b = *pf.U.boundary[pi];
                const label n = cs.patches[pi].size;
                if (b.keepsFileValue() && dynamic_cast<const FixedGradientPatchField<vector>*>(&b) != nullptr)
                {
                    for (label i = 0; i < n; ++i)
                    {
                        heldGradFaces_.push_back(k0 + i);
                    }
                }
                k0 += n;
            }
            for (int c = 0; c < 3; ++c)
            {
                if (dbU_.comp[c].refGrad.size() != static_cast<std::size_t>(nB))
                {
                    heldGradFaces_.clear();
                }
            }
            if (!heldGradFaces_.empty())
            {
                for (int c = 0; c < 3; ++c)
                {
                    heldGrad_[c] = dbU_.comp[c].refGrad.host();
                    std::vector<scalar> zeroed = heldGrad_[c];
                    for (const label k : heldGradFaces_)
                    {
                        zeroed[static_cast<std::size_t>(k)] = 0;
                    }
                    dbU_.comp[c].refGrad.copyFrom(zeroed);
                }
            }
        }
        dbP_ = buildDeviceBoundary(pf.p, cs.patches, cs.g);
        dbT_ = buildDeviceBoundary(pf.T, cs.patches, cs.g);
        // the freestream family's valueFraction as OpenFOAM's dictionary constructors set it, 1 on freestreamVelocity
        // (freestreamVelocityFvPatchVectorField.C:55) and 0 on freestreamPressure (freestreamPressureFvPatchScalar
        // Field.C:61), before any update: step one's fvc::grad(U) (:221) takes U's mixed snGrad with it. Measured on the
        // row fixture (Arrhenius 6708149): with 0.5, p 2.4e-05 off OpenFOAM's after 200 steps. The shared factory seeds
        // them so too now (fv_patch_field.cuh); its control BRAE_CONTROL_FREESTREAM_SEED_HALF=1 (freestreamSeedHalf) leaves
        // 0.5 here too
        if ((cs.fsU || cs.fsP) && !freestreamSeedHalf())
        {
            const std::vector<label> fsU = dbU_.comp[0].freestreamMask.host();
            for (int c = 0; c < 3; ++c)
            {
                std::vector<scalar> vf = dbU_.comp[c].valueFraction.host();
                for (label k = 0; k < nB; ++k)
                    if (fsU[static_cast<std::size_t>(k)]) vf[static_cast<std::size_t>(k)] = 1;
                dbU_.comp[c].valueFraction.copyFrom(vf);
            }
            const std::vector<label> fsP = dbP_.freestreamMask.host();
            std::vector<scalar> vfP = dbP_.valueFraction.host();
            for (label k = 0; k < nB; ++k)
                if (fsP[static_cast<std::size_t>(k)]) vfP[static_cast<std::size_t>(k)] = 0;
            dbP_.valueFraction.copyFrom(vfP);
        }
        if (dbP_.n != nB || dbT_.n != nB || dbU_.comp[0].n != nB)
            throw std::runtime_error("brae rhoCentralFoam: the device boundary's face layout is not the case's.");
        {
            std::vector<int> fx(nB);
            for (label k = 0; k < nB; ++k) fx[k] = pf.T.boundary[cs.bPatch[k]]->fixesValue() ? 1 : 0;
            TfixesValue_.copyFrom(fx);
        }
        if (cs.nozzleBoundaries())   // milestone H: the nozzle boundaries' faces, references and controls
        {
            tpFaces_.copyFrom(cs.tpFaces);
            tpP0_.copyFrom(cs.tpP0);
            tpGamma_.copyFrom(cs.tpGamma);
            tpRho_.copyFrom(cs.tpRho);
            for (char r : cs.tpRho) tpRhoAny_ = tpRhoAny_ || r;
            tpRhoU_.copyFrom(cs.tpRhoU);
            for (char r : cs.tpRhoU) tpRhoUAny_ = tpRhoUAny_ || r;
            ttFaces_.copyFrom(cs.ttFaces);
            ttT0_.copyFrom(cs.ttT0);
            ttGamma_.copyFrom(cs.ttGamma);
            wtFaces_.copyFrom(cs.wtFaces);
            wtFieldInf_.copyFrom(cs.wtFieldInf);
            std::vector<scalar> li = cs.wtLInf;
            // CONTROL BRAE_CONTROL_ADVECTIVE_LINF_IGNORED=1: no relaxation towards fieldInf, as waveNoRelax, under the
            // variable pimpleFoam's and interFoam's advective patches read
            static const bool lInfIgnored = std::getenv("BRAE_CONTROL_ADVECTIVE_LINF_IGNORED") != nullptr;
            if (control_ == controlWaveNoRelax || lInfIgnored) for (scalar& v : li) v = -1;
            wtLInf_.copyFrom(li);
            wtGamma_.copyFrom(cs.wtGamma);
            wtKind_.copyFrom(cs.wtKind);
            wtSpeed_.copyFrom(cs.wtSpeed);
            if (!cs.wtFaces.empty())   // waveTransmissive is advective's MIXED face: bcType 5, refGrad 0
            {
                std::vector<label> ty = dbP_.bcType.host();
                for (label k : cs.wtFaces) ty[k] = 5;
                dbP_.bcType.copyFrom(ty);
                pBold_.resize(nB);
            }
            zeroB_.copyFrom(std::vector<scalar>(nB, 0.0));
            phiInv_.resize(nB);
        }
        if (!cs.uhFaces.empty())   // uniformDensityHydrostaticPressure on p
        {
            uhFaces_.copyFrom(cs.uhFaces);
            uhValue_.copyFrom(cs.uhValue);
        }
        if (!cs.permFaces.empty())   // permeableAlphaPressureInletOutletVelocity on U
        {
            permFaces_.copyFrom(cs.permFaces);
        }
        pfState_ = cs.pfState;   // syringePressure and plenumPressure on p, their state advanced here
        // supersonicFreestream on U: its faces' cells, patch after patch (updateSupersonicFreestreamU)
        {
            std::vector<label> cells;
            for (const Case::SsfPatch& e : cs.ssfU)
            {
                cells.insert(cells.end(), e.faceCells.begin(), e.faceCells.end());
            }
            if (!cells.empty())
            {
                ssfCells_.copyFrom(cells);
            }
        }
        // the thermal conditions on T (updateThermalPatches): the mixed four on mixed faces, inletOutletTotalTemperature on
        // inletOutlet ones, and every face's cell for the gather of the cells' T
        if (!cs.thermal.empty())
        {
            const std::vector<label> ty = dbT_.bcType.host();
            const std::vector<label> io = dbT_.ioMask.size() == static_cast<std::size_t>(nB) ? dbT_.ioMask.host()
                                                                                          : std::vector<label>(nB, 0);
            std::vector<label> cells;
            for (const ThermalPatch& tp : cs.thermal)
            {
                const bool ioKind = tp.kind == ThermalPatchKind::inletOutletTotalTemperature;
                for (label i = 0; i < tp.nFaces; ++i)
                {
                    const std::size_t k = static_cast<std::size_t>(tp.bndOffset + i);
                    if (ioKind ? !io[k] : ty[k] != 5)
                        throw std::runtime_error("brae rhoCentralFoam: T patch '" + tp.name + "' (" + tp.type + "): a "
                                                 "face the device boundary does not hold as the condition's base type.");
                    cells.push_back(cs.bCell[k]);
                }
            }
            if (cs.Tmixed && (dbT_.valueFraction.size() != static_cast<std::size_t>(nB)
                              || dbT_.refGrad.size() != static_cast<std::size_t>(nB)))
                throw std::runtime_error("brae rhoCentralFoam: T's mixed faces carry no valueFraction or refGrad on the "
                                         "device boundary.");
            thermal_ = cs.thermal;
            // ...and, after every patch's own, each coupled condition's neighbour's face cells in the neighbour patch's
            // face order, which its face map (nbrMap, nearestPatchFace) reads them by (resolveThermalPairs)
            for (ThermalPatch& tp : thermal_)
            {
                if (!isCoupledThermalKind(tp.kind))
                {
                    continue;
                }
                if (tp.nbrThermal < 0
                    || static_cast<std::size_t>(tp.nbrThermal) >= thermal_.size()
                    || tp.nbrOffset + tp.nbrFaces > nB
                    || tp.nbrMap.size() != static_cast<std::size_t>(tp.nFaces))
                {
                    throw std::runtime_error("brae rhoCentralFoam: T patch '" + tp.name + "' (" + tp.type + "): the "
                                             "pair it samples was not resolved before the thermal conditions were bound.");
                }
                for (const label j : tp.nbrMap)
                {
                    if (j < 0 || j >= tp.nbrFaces)
                    {
                        throw std::runtime_error("brae rhoCentralFoam: T patch '" + tp.name + "' (" + tp.type + "): its "
                                                 "face map points outside the neighbour patch.");
                    }
                }
                tp.nbrCellOff = static_cast<label>(cells.size());
                for (label j = 0; j < tp.nbrFaces; ++j)
                {
                    cells.push_back(cs.bCell[static_cast<std::size_t>(tp.nbrOffset + j)]);
                }
            }
            thermalCells_.copyFrom(cells);
            // externalWallHeatFluxTemperature's faces: T does not fix its value there (TfixesValue_ 0, from the
            // factory's patch), and e_b is mixedEnergy's blend (patchKernel, mixedEnergyFace)
            std::vector<char> free(static_cast<std::size_t>(nB), 0);
            bool anyFree = false;
            for (const ThermalPatch& tp : cs.thermal)
            {
                const bool external = tp.kind == ThermalPatchKind::externalPower
                                   || tp.kind == ThermalPatchKind::externalFlux
                                   || tp.kind == ThermalPatchKind::externalCoefficient;
                for (label i = 0; i < tp.nFaces && external; ++i)
                {
                    const std::size_t k = static_cast<std::size_t>(tp.bndOffset + i);
                    if (pf.T.boundary[cs.bPatch[k]]->fixesValue())
                        throw std::runtime_error("brae rhoCentralFoam: T patch '" + tp.name + "' (" + tp.type + ") fixes "
                                                 "its value here; OpenFOAM's does not.");
                    free[k] = 1;
                    anyFree = true;
                }
            }
            if (anyFree)
            {
                thermalFree_.copyFrom(free);
            }
        }
        bCell_.copyFrom(cs.bCell);
        pf_ = &pf;
        setupFluxDrivenU(pf);
        // the mapped family on U and outletMappedUniformInletHeatAddition on T (rhoCentralMappedBCs.cuh): their sampling
        // resolved once on the mesh as read (a moving mesh is refused, rhoCentralControls.cu)
        {
            auto mp = std::make_unique<MappedPatches>(cs, pf, dbU_, dbT_);
            if (mp->onU() || mp->onT())
            {
                mapped_ = std::move(mp);
            }
        }
        setupGenericU(pf);
        setupActiveBaffles(pf);
        if (!cs.fmT.empty())
        {
            std::vector<label> st;
            std::vector<label> ct;
            std::vector<scalar> mean;
            std::vector<label> faces;
            for (const Case::FixedMeanT& f : cs.fmT)
            {
                st.push_back(f.offset);
                ct.push_back(f.n);
                mean.push_back(f.mean);
                for (label i = 0; i < f.n; ++i)
                {
                    faces.push_back(f.offset + i);
                }
            }
            fmStart_.copyFrom(st);
            fmCount_.copyFrom(ct);
            fmMean_.copyFrom(mean);
            fmFaces_.copyFrom(faces);
        }
        if (!cs.tTables.empty())
        {
            std::vector<label> faces;
            for (const Case::TTable& tt : cs.tTables)
            {
                for (label i = 0; i < tt.n; ++i)
                {
                    faces.push_back(tt.offset + i);
                }
            }
            tTableFaces_.copyFrom(faces);
        }
        // the synthetic-turbulence inlets on U, drawn at :232 (applyTurbulentInlets). Their generators are built on the
        // patch as it is; a moving mesh moves it, which is not ported
        if (cs.turbulentInletU)
        {
            turbInlets_ = TurbulentInletDraws(cs.m, cs.g, cs.patches, pf.U);
            if (cs.motion)
                throw std::runtime_error("brae rhoCentralFoam: U patch(es) " + turbInlets_.names(cs.patches) + " draw a "
                                         "synthetic-turbulence inlet, built once on the patch as it is; on a moving mesh "
                                         "that is not ported. Refusing rather than drawing on the start's geometry.");
        }
        setupCodedPatches();
        if (cs.motion)   // milestone K
        {
            // createFields.H:90, phi = fvc::flux(rhoU): what U.correctBoundaryConditions() switches on at the first
            // mesh.update(), before the first step's flux exists -- on the patches, rhoU_b & Sf_b
            std::vector<scalar> pb(nB, 0.0);
            for (label k = 0; k < nB; ++k)
            {
                if (cs.bEmpty[k]) continue;
                const vector S = cs.g.Sf()[static_cast<std::size_t>(cs.nIF + k)];
                const vector& rU = s0.rhoUB[static_cast<std::size_t>(k)];
                pb[k] = rU.x*S.x + rU.y*S.y + rU.z*S.z;
            }
            X_.phiB.copyFrom(pb);
            for (int c = 0; c < 3; ++c) refUhost_[c] = dbU_.comp[c].refValue.host();
        }
        uTransform_.copyFrom(cs.bUTransform);
        uR_.copyFrom(cs.bUR);
        rhoConstraint_.copyFrom(cs.bRhoConstraint);
        TseedOwn_.copyFrom(cs.bTseedOwn);
        ioFace_.copyFrom(cs.bInletOutlet);
        ioCount_.copyFrom(std::vector<unsigned long long>(2, 0ull));
        if (control_ == controlInletOutletInverted || control_ == controlLaggedPhi) phiCtrl_.resize(nB);
        Told_.resize(nC);
        TbEval_.resize(nB);
        coCell_.resize(nC);
        status_.copyFrom(std::vector<int>(kReportWindow, 0));
        courant_.copyFrom(std::vector<double>(3*kReportWindow, 0.0));
        // pinned, so flush() reads a window back with two async copies and one synchronisation: under adjustTimeStep
        // it runs every step
        cudaCheck(cudaMallocHost(&hostCourant_, 3*kReportWindow*sizeof(double)), "pinned courant");
        cudaCheck(cudaMallocHost(&hostStatus_, kReportWindow*sizeof(int)), "pinned status");
        outflow_.copyFrom(std::vector<double>(10, 0.0));   // the run's totals, then this step's sums
        if (cs.viscous)
        {
            vis_ = std::make_unique<ViscousCorrectors>(cs, dm_, control_, pair());
            if (eJump_.size())
                vis_->setPairEnergyJump(&eJump_);
            if (!swirls_.empty())
                vis_->setPairVelocityJump(&uJump_[0], &uJump_[1], &uJump_[2]);
            divPhiEp_.resize(nC);
            visIn_.copyFrom(std::vector<double>(4, 0.0));
        }
        // the rarefied-gas walls (milestone I): their descriptors, and partialSlip's coefficients from the written
        // refValue and valueFraction on the U the run starts from (the step's first fvc::grad(U) reads them)
        // RAS (milestone J): compressible::turbulenceModel::New(rho, U, phi, thermo), then turbulence->validate()
        // (rhoCentralFoam.C:71) -- correctNut() on the fields as read, with the thermo's mu as constructed
        if (pf.ras && vis_)
        {
            turb_ = std::make_unique<gpu::compressibleRAS::KOmegaSST>(*pf.ras, cs.m, cs.g, cs.patches, pf.U, dm_);
            vis_->setTurbulence(turb_.get());
            vis_->laminarMu(F_, muLamC_, muLamB_);
            gpu::compressibleRAS::Flow fv;   // correctNut reads no flux and no ddt (tools/default_audit_allow.txt)
            fv.rho = &F_.rho;
            fv.rhoB = &F_.rhoB;
            fv.Ux = &F_.Ux;
            fv.Uy = &F_.Uy;
            fv.Uz = &F_.Uz;
            fv.UxB = &F_.UxB;
            fv.UyB = &F_.UyB;
            fv.UzB = &F_.UzB;
            fv.mu = &muLamC_;
            fv.muB = &muLamB_;
            // alphat's thermal conditions read he's snGrad as deltaCoeffs*(he_b - he_c), fvPatchField::snGrad, which is
            // the T condition's own only where it fixes the value (fixedEnergy)
            if (turb_->needsPatchThermo())
            {
                const std::vector<int> fx = TfixesValue_.host();
                for (label k = 0; k < cs.nB; ++k)
                {
                    if (pf.ras->alphatThermal[static_cast<std::size_t>(k)] == 1 && !fx[static_cast<std::size_t>(k)])
                    {
                        throw std::runtime_error("brae rhoCentralFoam: alphat patch '" + cs.patches[cs.bPatch[k]].name
                                                 + "' is compressible::alphatJayatillekeWallFunction and T's condition there "
                                                 "does not fix the value; its heat flux reads he's snGrad, which the closure "
                                                 "forms as deltaCoeffs*(he_b - he_c).");
                    }
                }
            }
            patchThermo(fv);
            turb_->validate(fv, dbU_);
            // BRAE_RAS_DUMP_VALIDATE=<file>: a diagnostic, off by default -- nut and alphat after validate(), cells
            // then patch faces, one value a line (compared against OpenFOAM's own validate(), which it never writes)
            if (const char* dump = std::getenv("BRAE_RAS_DUMP_VALIDATE"))
            {
                std::vector<scalar> a, b, c2, d;
                turb_->nut().copyTo(a);
                turb_->nutB().copyTo(b);
                turb_->alphat().copyTo(c2);
                turb_->alphatB().copyTo(d);
                if (std::FILE* fp = std::fopen(dump, "w"))
                {
                    for (const auto* v : {&a, &b, &c2, &d})
                    {
                        std::fprintf(fp, "%zu\n", v->size());
                        for (scalar x : *v) std::fprintf(fp, "%.17g\n", x);
                    }
                    std::fclose(fp);
                }
            }
        }
        if (cs.slipWalls())
        {
            slip_ = std::make_unique<SlipWalls>(cs, dm_, dbU_, dbT_, control_);
            slip_->emulate(dbU_, F_.Ux, F_.Uy, F_.Uz);
            if (slip_->smoluchowski()) vis_->setMixedEnergyRef(&slip_->eRef());
        }
        // a fixedGradient or plain mixed T (gradientEnergy, mixedEnergy on e): the e corrector's gradient and, for a mixed
        // T, its refValue, formed at every e matrix's construction (stepViscous). A mixed T beside smoluchowskiJumpT is
        // refused (rhoCentralControls.cu)
        if (vis_ && (cs.Tgradient || cs.Tmixed))
        {
            TwMat_.resize(nB);
            eGradE_.resize(nB);
            eRefE_.resize(nB);
            vis_->setEnergyGradient(&eGradE_);
            if (cs.Tmixed) vis_->setMixedEnergyRef(&eRefE_);
        }
        cudaCheck(cudaDeviceSynchronize(), "rhoCentralFoam upload");
        bytes_ = brae::detail::devicePool().mallocBytes() - brae::detail::devicePool().freedBytes() - pool0;
    }

    void step(scalar deltaT) override
    {
        if (pending_ >= kReportWindow)
            throw std::logic_error("brae rhoCentralFoam: device step with a full report window; flush() first.");
        stepDeltaT_ = deltaT;
        // ++runTime (rhoCentralFoam.C:93): a new time index; the opening baffles move their fraction once in each
        ++abTimeIndex_;
        gatherBaffleP();
        if (vis_)
        {
            stepViscous(deltaT);
            return;
        }
        const Case& cs = cs_;
        DeviceFields& F = F_;
        const int nC = cs.nC, nB = cs.nB;
        keepOldPressureBoundary();

        centralFluxes(dm_, cs, control_, F, X_, outflow_.data(), deltaT, meshPhiI(), meshPhiB(), pair(), eJump());

        const FluxesIn Fx = fluxesIn();
        const CellState S{F.rho.data(), F.rhoUx.data(), F.rhoUy.data(), F.rhoUz.data(), F.rhoE.data(), F.e.data(),
                          F.T.data(), Told_.data(), F.p.data(), F.psi.data(), F.Ux.data(), F.Uy.data(), F.Uz.data()};
        const scalar* rDT = cs.lts ? setRDeltaT(Fx) : nullptr;   // :186-190, after centralCourantNo.H's amaxSf
        // :265's e.correctBoundaryConditions(): energyJump's update on the cells' T and p as they stand there, before
        // thermo.correct() and p = rho/psi, which the fused cell update below makes. The jump the next step's fluxes
        // read; this step's have been formed
        updateEnergyJump(F.T);
        if (V0())   // milestone K
            cellKernel<true><<<blocksFor(nC), kTPB>>>(nC, pending_, 1.0/deltaT, cs.sd.valid(0), cs.sd.valid(1),
                                                cs.sd.valid(2), cs.gas, dm_.ownerStart.data(), dm_.losort.data(),
                                                dm_.losortStart.data(), dm_.bndCellStart.data(), dm_.bndPerm.data(),
                                                dm_.bndIsEmpty.data(), dm_.V.data(), Fx, S, coCell_.data(),
                                                status_.data(), rDT, V0());
        else
            cellKernel<false><<<blocksFor(nC), kTPB>>>(nC, pending_, 1.0/deltaT, cs.sd.valid(0), cs.sd.valid(1),
                                                cs.sd.valid(2), cs.gas, dm_.ownerStart.data(), dm_.losort.data(),
                                                dm_.losortStart.data(), dm_.bndCellStart.data(), dm_.bndPerm.data(),
                                                dm_.bndIsEmpty.data(), dm_.V.data(), Fx, S, coCell_.data(),
                                                status_.data(), rDT, V0());
        cudaCheck(cudaGetLastError(), "rhoCentral cells");

        if (nB)
        {
            switchInletOutlet();
            // :232, the opening baffles' update: nothing later in this step reads the areas it moves (sigmaDotU is zero
            // inviscid), the next step's fluxes do
            updateActiveBaffles(deltaT);
            refreshSlipDescriptors();
            codedEvaluate(true);                        // :232, the coded U patches' evaluate
            evaluateFluxCorrectedU();                   // :232, fluxCorrectedVelocity's evaluate
            deviceBCValue(dbU_.comp[0], F.Ux, F.UxB);   // :232
            deviceBCValue(dbU_.comp[1], F.Uy, F.UyB);
            deviceBCValue(dbU_.comp[2], F.Uz, F.UzB);
            // :265, Tw.evaluate() on the cells' old T, before thermo.correct() (the control: on the new)
            updateTTables();
            updateFixedMeanT(control_ == controlInletOutletNewT ? F.T : Told_);
            updateTotalTemperature();
            updateHeatAddition();
            updateThermalPatches(control_ == controlInletOutletNewT ? F.T : Told_, deltaT, false);
            deviceBCValue(dbT_, control_ == controlInletOutletNewT ? F.T : Told_, TbEval_);
            const PatchState B{F.rhoB.data(), F.rhoUxB.data(), F.rhoUyB.data(), F.rhoUzB.data(), F.rhoEB.data(),
                               F.eB.data(), F.TB.data(), F.psiB.data(), F.UxB.data(), F.UyB.data(), F.UzB.data(),
                               F.pB.data(), TbEval_.data()};
            const PatchTransforms X{F.rho.data(), F.Ux.data(), F.Uy.data(), F.Uz.data(), uTransform_.data(),
                                    uR_.data(), rhoConstraint_.data(), TseedOwn_.data()};
            patchKernel<<<blocksFor(nB), kTPB>>>(nB, pending_, cs.gas, control_, bCell_.data(), TfixesValue_.data(),
                                                 F.e.data(), B, X, status_.data(), X_.phiB.data(), ioFace_.data(),
                                                 ioCount_.data(), gradT(), dbT_.deltaCoeffs.data(), freeMixedT(), vfT(),
                                                 dbT_.refValue.data(), refGradT());
            cudaCheck(cudaGetLastError(), "rhoCentral patches");
            updatePressureBoundaries(deltaT);
            if (cs.fsP) updateFreestream(2);           // freestreamPressure's updateCoeffs, on U's patch values
            deviceBCValue(dbP_, F.p, F.pB);             // :287
            rhoBKernel<<<blocksFor(nB), kTPB>>>(nB, F.psiB.data(), F.pB.data(), F.rhoB.data());   // :288
            cudaCheck(cudaGetLastError(), "rhoCentral rho_b");
        }
        courantKernel<<<1, 1024>>>(nC, coCell_.data(), dm_.V.data(), courant_.data() + 3*pending_);
        cudaCheck(cudaGetLastError(), "rhoCentral courant");
        deltaT_[pending_] = deltaT;
        ++pending_;
    }

    // fvc::smooth(rDeltaT, coeff) (setRDeltaT.H): the host wave (cpu::fvc::smooth, the oracle) or the device wave
    // (deviceSmooth), the same cells to the bit (tests/interfoam_write/identity/wave_device.sh). Neither is faster on
    // every mesh -- on biconic25-55Run35 (32k cells) the host's is 7.8 ms and the device's 15.4 ms a call, on RAS/
    // DTCHull (846k) the host's 430 ms -- so the first call runs both, from the same field, refuses unless they agree
    // bit for bit, and keeps the faster. BRAE_RCF_SMOOTH=host or =device chooses one and skips the first call's check.
    void smoothRDeltaT()
    {
        const Case& cs = cs_;
        const scalar coeff = cs.rDeltaTSmoothingCoeff;
        if (smoothArm_ == SmoothArm::undecided)
        {
            const char* env = std::getenv("BRAE_RCF_SMOOTH");
            const std::string want = env ? env : "";
            if (want == "host") smoothArm_ = SmoothArm::host;
            else if (want == "device") smoothArm_ = SmoothArm::device;
            else
            {
                std::vector<scalar> d = rDThost_;
                const auto h0 = std::chrono::steady_clock::now();
                cpu::fvc::smooth(rDThost_, coeff, cs.m, cs.patches, &ltsCells_);
                const auto h1 = std::chrono::steady_clock::now();
                deviceSmooth(d, coeff, cs.m, cs.patches, ltsCells_, ltsWave_);
                const auto d1 = std::chrono::steady_clock::now();
                if (d.size() != rDThost_.size()
                 || std::memcmp(d.data(), rDThost_.data(), d.size()*sizeof(scalar)) != 0)
                    throw std::runtime_error("brae rhoCentralFoam: fvc::smooth's host and device waves gave different "
                                             "rDeltaT on the first step; they must agree to the bit (set "
                                             "BRAE_RCF_SMOOTH=host to run the oracle alone).");
                const double th = std::chrono::duration<double>(h1 - h0).count();
                const double td = std::chrono::duration<double>(d1 - h1).count();
                smoothArm_ = th <= td ? SmoothArm::host : SmoothArm::device;
                std::fprintf(stderr, "brae rhoCentralFoam: fvc::smooth: the host wave (%.3f ms) and the device wave "
                             "(%.3f ms) agree to the bit on the first call; the %s's is kept\n", 1e3*th, 1e3*td,
                             smoothArm_ == SmoothArm::host ? "host" : "device");
                return;
            }
        }
        if (smoothArm_ == SmoothArm::host)
        {
            interPhase::Nested t("fvc::smooth: the wave (host)");
            cpu::fvc::smooth(rDThost_, coeff, cs.m, cs.patches, &ltsCells_);
        }
        else
            deviceSmooth(rDThost_, coeff, cs.m, cs.patches, ltsCells_, ltsWave_);
    }
    enum class SmoothArm { undecided, host, device };
    PackedUpload up_;   // mesh.update()'s uploads, one transfer each (milestone K)
    SmoothArm smoothArm_ = SmoothArm::undecided;

    // ---- setRDeltaT.H (milestone I): after centralCourantNo.H, before ++runTime and the solves ----------------------
    // rDeltaT = max(1/maxDeltaT, surfaceSum(amaxSf)/((2*maxCo)*V)); rDeltaT.correctBoundaryConditions() (its patches are
    // extrapolatedCalculated or constraints: nothing reads them in the step); fvc::smooth(rDeltaT, coeff), the
    // FaceCellWave in its own order (device_fvc_smooth.cuh, to the bit of the host oracle); "Flow time scale min/max"
    // = gMin/gMax(1/rDeltaT). maxCo and maxDeltaT are controlDict's (readTimeControls.H), deltaT is not.
    const scalar* setRDeltaT(const FluxesIn& Fx)
    {
        const Case& cs = cs_;
        const int nC = cs.nC;
        if (ltsCells_.start.empty())
        {
            ltsCells_ = cellFaces(cs.m);
            rDT_.resize(nC);
            sa_.resize(nC);
            rDThost_.resize(static_cast<std::size_t>(nC));
        }
        surfaceSumKernel<<<blocksFor(nC), kTPB>>>(nC, dm_.ownerStart.data(), dm_.losort.data(), dm_.losortStart.data(),
                                                  dm_.bndCellStart.data(), dm_.bndPerm.data(), dm_.bndIsEmpty.data(),
                                                  Fx, sa_.data());
        const TimeControls& tc = cs.timeControls;
        rDeltaTKernel<<<blocksFor(nC), kTPB>>>(nC, 1/tc.maxDeltaT, 2*tc.maxCo, sa_.data(), dm_.V.data(), rDT_.data());
        cudaCheck(cudaGetLastError(), "rhoCentral rDeltaT");
        rDT_.copyTo(rDThost_);
        if (control_ != controlLtsUnsmoothed) smoothRDeltaT();
        scalar mn = 0, mx = 0;
        for (std::size_t c = 0; c < rDThost_.size(); ++c)
        {
            const scalar t = 1/rDThost_[c];
            if (c == 0 || t < mn) mn = t;
            if (c == 0 || t > mx) mx = t;
        }
        flowMin_[pending_] = mn;
        flowMax_[pending_] = mx;
        rDT_.copyFrom(rDThost_);
        return rDT_.data();
    }
    // the RAS model's fields (AUTO_WRITE: k, omega, nut, alphat), cells and patch values
    bool turbulenceFields(TurbulenceOut& o) const override
    {
        if (!turb_) return false;
        turb_->k().copyTo(o.k);
        turb_->omega().copyTo(o.omega);
        turb_->nut().copyTo(o.nut);
        turb_->nutB().copyTo(o.nutB);
        turb_->alphat().copyTo(o.alphat);
        turb_->alphatB().copyTo(o.alphatB);
        DeviceBuffer<scalar> b;
        turb_->kB(b);
        b.copyTo(o.kB);
        turb_->omegaB(b);
        b.copyTo(o.omegaB);
        return true;
    }
    // the rDeltaT the last step used, as setRDeltaT.H left it (written at write times: AUTO_WRITE)
    const std::vector<scalar>* rDeltaT() const override { return cs_.lts ? &rDThost_ : nullptr; }
    bool maxwellSlipState(std::vector<vector>& refValue, std::vector<scalar>& valueFraction) const override
    {
        if (!slip_ || !slip_->maxwell()) return false;
        slip_->maxwellState(refValue, valueFraction);
        return true;
    }

    // ---- the nozzle boundaries (milestone H), where OpenFOAM's updateCoeffs runs -----------------------------------
    // waveTransmissive reads p.oldTime().boundaryField(): the patch values as the step starts
    void keepOldPressureBoundary()
    {
        keepOutletMachOld();
        if (cs_.wtFaces.empty()) return;
        cudaCheck(cudaMemcpyAsync(pBold_.data(), F_.pB.data(), cs_.nB*sizeof(scalar), cudaMemcpyDeviceToDevice,
                                  cudaStreamPerThread), "p_b old");
    }
    // the flux the total conditions switch on (the control nozzleFlowInverted: -phi), the velocity whose dynamic head
    // they take (the control noDynamicHead: none)
    const DeviceBuffer<scalar>& nozzlePhi()
    {
        if (control_ != controlNozzleFlowInverted) return X_.phiB;
        negateKernel<<<blocksFor(cs_.nB), kTPB>>>(cs_.nB, X_.phiB.data(), phiInv_.data());
        cudaCheck(cudaGetLastError(), "rhoCentral -phi (nozzle)");
        return phiInv_;
    }
    // The thermal conditions' updateCoeffs (thermal_patch_fields.cuh) where rhoCentralFoam runs them: mixedEnergy's and
    // inletOutlet's Tw.evaluate() inside :265's e.correctBoundaryConditions(), on the cells' T the step started from, and
    // again at the e matrix's construction (fvMatrix's constructor updates e's patches, :273-277), on the cells' T of the
    // first thermo.correct(); each time on T_b, phi, U_b and psi_b as they stand there. kappaEff(patchi) =
    // Cp (alpha_b + alphat_b) and alphaEff(patchi) = CpByCpv (alpha_b + alphat_b) (heThermo.C:847-864, :882-899) with
    // constTransport's alpha = mu/Pr (constTransportI.H) and a laminar alphat 0, the one form rhoCentralControls.cu lets
    // through. The coefficients go to T's faces in T: energyBoundaryKernel forms e's from them (mixedEnergyFvPatchScalar
    // Field.C:118-129), and at the matrix's construction an inletOutletTotalTemperature face on inflow, a fixed value
    // there, takes e_b = he(p_b, T_b) at its new reference, as fixedEnergy's updateCoeffs gives (fixedEnergyFvPatchScalar
    // Field.C:105-109). On the host: a patch's faces are few.
    // CONTROL BRAE_CONTROL_THERMAL_PATCHES_FROZEN=1: the coefficients the patches were built with, never updated
    void updateThermalPatches(const DeviceBuffer<scalar>& Tcells, scalar deltaT, bool atMatrix)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_THERMAL_PATCHES_FROZEN") != nullptr;
        if (thermal_.empty() || frozen)
        {
            return;
        }
        const GasCoeffs& g = cs_.gas;
        DeviceFields& F = F_;
        const std::vector<scalar> Tb = F.TB.host();
        const std::vector<scalar> phi = X_.phiB.host();
        const std::vector<scalar> ux = F.UxB.host();
        const std::vector<scalar> uy = F.UyB.host();
        const std::vector<scalar> uz = F.UzB.host();
        const std::vector<scalar> psi = F.psiB.host();
        const std::vector<scalar> dc = dbT_.deltaCoeffs.host();
        const std::vector<scalar> magSf = dbT_.magSf.host();
        DeviceBuffer<scalar> gathered;
        deviceGatherIndexed(Tcells, thermalCells_, gathered);
        const std::vector<scalar> TcAll = gathered.host();
        std::vector<scalar> refValue = dbT_.refValue.host();
        std::vector<scalar> vf;
        std::vector<scalar> refGrad;
        if (cs_.Tmixed)
        {
            vf = dbT_.valueFraction.host();
            refGrad = dbT_.refGrad.host();
        }
        const scalar alpha = g.mu*g.rPr;
        const scalar CpByCpv = gasGamma(g);
        // kappaMethod lookup of a registered field (checkThermalKappaLookup's names), and thermalInertia's thermo, every
        // boundary face's value as the registry holds it at this update (rhoCentralFoam.C):
        // - p and rho: as :287 and :288 of the step before left them (the start's at the first step), which neither :265
        //   nor :266 moves (F.pB, F.rhoB);
        // - rho_0: rho.oldTime(), stored at :224's fvm::ddt(rho) as rho stood (GeometricField.C:945-975), the same values,
        //   rho's patches being calculated, which the density solve leaves;
        // - thermo:psi: as the last thermo.correct() left it (F.psiB: the step before's at :265, :266's at the e matrix);
        // - thermo:mu, thermo:alpha and muEff: constTransport's mu and alphah = mu rPr (constTransportI.H:101-108), the
        //   only transport this port runs these conditions with, and the laminar muEff = mu + 0 (:220);
        // - rPsi and c: :107 and :135's 1/psi and sqrt(Cp/Cv rPsi) at the step's top (X_.rPsiB, X_.cB);
        // - e (unit VFUE): he's patch values. :264's assignment does not reach a mixedEnergy or fixedEnergy patch
        //   (GeometricField.C:1390 assigns patch by patch; mixedFvPatchField.H:303-305, fixedValueFvPatchField.H:202-204
        //   ignore it), and :265's e.correctBoundaryConditions() evaluates the patches one after the other
        //   (GeometricBoundaryField.C:584-587), each mixedEnergy's Tw.evaluate() -- the update that reads kappa --
        //   before its own assignment (mixedEnergyFvPatchScalarField.C:118, mixedFvPatchField.C:232-249). So at :265 a
        //   patch not yet evaluated in the pass, the updating patch itself included, holds what it last held: F.eB as
        //   the step before left it, HE(p_b, T_b) of the last thermo.correct() where T fixes its value
        //   (hePsiThermo.C:106-119; every mixed T, mixedFvPatchField.H:197) and the last evaluate where it does not
        //   (externalWallHeatFluxTemperatureFvPatchScalarField.H:255-258); a neighbour evaluated earlier in the pass
        //   holds that evaluate (mixedEnergyEvaluated below). At the e matrix's construction e's updateCoeffs moves
        //   no mixedEnergy value, so every patch holds what :265-266 left (F.eB);
        // - rhoE (unit VFUE): calculated patches (createFields.H:53-64), which the explicit solve at :257 leaves; :267
        //   sets them, and :281 on a viscous case. At :265 F.rhoEB as the step before left it (the start's at the first
        //   step), at the e matrix :267's;
        // - rhoE_0 (unit VFUE): rhoE.oldTime(), stored at :257's fvm::ddt(rhoE) with rhoE as the step began, patches
        //   included (GeometricField.C:904-918, :923-940 `*field0Ptr_ == *this`; created as that copy at the first
        //   step, :945-975), and nothing stores it again within the step: F.rhoEB at :265, kept (rhoE0B_) for the e
        //   matrix. CONTROL BRAE_CONTROL_RCF_KAPPA_LOOKUP_RHOE0_CURRENT=1: rhoE's values at the e matrix (the copy not
        //   kept). CONTROL BRAE_CONTROL_RCF_KAPPA_LOOKUP_ENERGY_AT_265=1: e and rhoE at the e matrix as :265 read them
        //   (the update between them missed).
        static const bool rhoE0Current = std::getenv("BRAE_CONTROL_RCF_KAPPA_LOOKUP_RHOE0_CURRENT") != nullptr;
        static const bool energyAt265 = std::getenv("BRAE_CONTROL_RCF_KAPPA_LOOKUP_ENERGY_AT_265") != nullptr;
        bool needP = false;
        bool anyInertia = false;
        for (const ThermalPatch& tp : thermal_)
        {
            needP = needP || tp.thermalInertia;
            anyInertia = anyInertia || tp.thermalInertia;
        }
        const std::vector<scalar> pB = needP ? F.pB.host() : std::vector<scalar>();
        std::map<std::string, std::vector<scalar>> lookedUp;
        auto lookupValues = [&](const std::string& name) -> const std::vector<scalar>&
        {
            auto hit = lookedUp.find(name);
            if (hit != lookedUp.end())
            {
                return hit->second;
            }
            std::vector<scalar> v;
            if (name == "p")
            {
                v = F.pB.host();
            }
            else if (name == "rho" || name == "rho_0")
            {
                v = F.rhoB.host();
            }
            else if (name == "thermo:psi")
            {
                v = psi;
            }
            else if (name == "thermo:mu" || name == "muEff")
            {
                v.assign(psi.size(), g.mu);
            }
            else if (name == "thermo:alpha")
            {
                v.assign(psi.size(), alpha);
            }
            else if (name == "rPsi")
            {
                v = X_.rPsiB.host();
            }
            else if (name == "c")
            {
                v = X_.cB.host();
            }
            else if (name == "e" || name == "rhoE")
            {
                v = name == "e" ? F.eB.host() : F.rhoEB.host();
                if (energyAt265)
                {
                    std::vector<scalar>& kept = name == "e" ? eB265_ : rhoEB265_;
                    if (!atMatrix)
                    {
                        kept = v;
                    }
                    v = kept;
                }
            }
            else if (name == "rhoE_0")
            {
                if (!atMatrix)
                {
                    rhoE0B_ = F.rhoEB.host();
                }
                v = (atMatrix && rhoE0Current) ? F.rhoEB.host() : rhoE0B_;
            }
            else
            {
                throw std::logic_error("brae rhoCentralFoam: kappaMethod lookup of `" + name + "` passed the start-up "
                                       "check unhandled.");
            }
            if (v.size() != psi.size())
            {
                throw std::runtime_error("brae rhoCentralFoam: kappaMethod lookup of `" + name + "` found no patch values "
                                         "on every boundary face.");
            }
            return lookedUp.emplace(name, std::move(v)).first->second;
        };
        // thermalInertia's Cp(p_b, T_b) and psiThermo::rho(patchi) = p_b psi_b (psiThermo.C:156-159) on every face, at T_b
        // as the patch stands when the condition reads it
        auto CpAt = [&](std::size_t f, scalar T)
        {
            return gasCp(pB[f], T, g);
        };
        auto rhoThermoAt = [&](std::size_t f)
        {
            return pB[f]*psi[f];
        };
        bool ioMoved = false;
        std::size_t cellOff = 0;
        // each coupled patch's T as its evaluate in this pass leaves it, for a later patch of its pair to read
        std::vector<std::vector<scalar>> evaluated(thermal_.size());
        // T as it stands at patch k of this pass: F.TB with the patches already evaluated in it
        auto standingT = [&](std::size_t k)
        {
            std::vector<scalar> t = Tb;
            for (std::size_t j = 0; j < k; ++j)
            {
                const std::size_t o = static_cast<std::size_t>(thermal_[j].bndOffset);
                for (std::size_t i = 0; i < evaluated[j].size(); ++i)
                {
                    t[o + i] = evaluated[j][i];
                }
            }
            return t;
        };
        // kappaMethod lookup of e on a neighbour evaluated earlier in :265's pass (unit VFUE): its e_b is mixedEnergy's
        // evaluate there, lerp(e_P + refGrad/deltaCoeffs, refValue, valueFraction) (mixedFvPatchField.C:232-249; lerp =
        // (1 - t)a + tb, Scalar.H:326-329) on the coefficients its update has just set (mixedEnergyFvPatchScalarField.C:
        // 118-129): refValue he(p_b, Tw.refValue), refGrad Cpv(p_b, Tw) Tw.refGrad + deltaCoeffs (he(p_b, Tw) - he(p_b, Tw,
        // faceCells)), the two he one pureMixture's same arithmetic and so exactly 0 apart, with Tw the T_b its
        // Tw.evaluate() just left (evaluated), p_b the step before's (:287) and e_P :264's cells, which nothing moves
        // before :266. The face cells' e patch after patch as Tcells' are gathered (thermalCells_), once a pass
        std::vector<scalar> eCellsAll;
        std::vector<scalar> pBAll;
        auto mixedEnergyEvaluated = [&](std::size_t j)
        {
            const ThermalPatch& nb = thermal_[j];
            const std::size_t o = static_cast<std::size_t>(nb.bndOffset);
            const std::size_t n = static_cast<std::size_t>(nb.nFaces);
            if (vf.size() != Tb.size() || refGrad.size() != Tb.size() || evaluated[j].size() != n)
            {
                throw std::logic_error("brae rhoCentralFoam: kappaMethod lookup of `e` on patch '" + nb.name + "' found "
                                       "its mixedEnergy coefficients unset in :265's pass.");
            }
            if (eCellsAll.empty())
            {
                DeviceBuffer<scalar> eGathered;
                deviceGatherIndexed(F.e, thermalCells_, eGathered);
                eCellsAll = eGathered.host();
                pBAll = F.pB.host();
            }
            std::size_t cOff = 0;
            for (std::size_t m = 0; m < j; ++m)
            {
                cOff += static_cast<std::size_t>(thermal_[m].nFaces);
            }
            std::vector<scalar> eb(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const std::size_t f = o + i;
                const scalar Tw = evaluated[j][i];
                const scalar eRef = gasEs(pBAll[f], refValue[f], g);
                const scalar eGrad = gasCv(pBAll[f], Tw, g)*refGrad[f] + dc[f]*scalar(0);
                eb[i] = (scalar(1) - vf[f])*(eCellsAll[cOff + i] + eGrad/dc[f]) + vf[f]*eRef;
            }
            return eb;
        };
        for (std::size_t k = 0; k < thermal_.size(); ++k)
        {
            ThermalPatch& tp = thermal_[k];
            const std::size_t off = static_cast<std::size_t>(tp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(tp.nFaces);
            const std::vector<scalar> aEff(n, CpByCpv*(alpha + scalar(0)));
            const std::size_t ownCellOff = cellOff;
            ThermalPatchInputs in;
            in.Tb = Tb.data() + off;
            in.Tc = TcAll.data() + cellOff;
            in.alphaEff = aEff.data();
            in.Cp = gasCp(g);
            in.CpByCpv = CpByCpv;
            in.phi = phi.data() + off;
            in.Ux = ux.data() + off;
            in.Uy = uy.data() + off;
            in.Uz = uz.data() + off;
            in.psi = psi.data() + off;
            in.deltaCoeffs = dc.data() + off;
            in.magSf = magSf.data() + off;
            in.deltaT = deltaT;
            in.timeIndex = pfIndex_;
            cellOff += n;
            if (tp.kappaMethod == ThermalKappaMethod::lookupField)
            {
                in.kappaB = lookupValues(tp.kappaName).data() + off;
            }
            // thermalInertia: T.oldTime() (:631) as OpenFOAM keeps it (GeometricField.C:945-975). The first condition to
            // ask creates T_0 as T stands and leaves T's time index where its constructor put it; a later ask in a new time
            // index stores T as it stands again and takes that index; one within it reads the copy (:904-919). T is
            // touched non-const only at thermo.correct() (hePsiThermo.C:198-214, the same store rule), at :266 and :280. So
            // at :265 each side reads its own Tp, and at the e matrix's construction the copy of :265 (the first step:
            // created at the master, stored again at the slave with the master evaluated) or of :266, where one side alone
            // asked at :265 of the first step. A restart has no T_0 to read (readOldTimeIfPresent, :130-166): created
            // NO_WRITE (:949-958) and given no old level of its own, it is never written (:935-938). CONTROL
            // BRAE_CONTROL_THERMAL_INERTIA_TPOLD_CURRENT=1: each side's own Tp at every update (unit VFUT)
            std::vector<scalar> CpB;
            std::vector<scalar> rhoThermoB;
            if (tp.thermalInertia)
            {
                static const bool current = std::getenv("BRAE_CONTROL_THERMAL_INERTIA_TPOLD_CURRENT") != nullptr;
                if (!tOldCreated_)
                {
                    tOldB_ = standingT(k);
                    tOldCreated_ = true;
                }
                else if (tOldIndex_ != pfIndex_)
                {
                    tOldB_ = standingT(k);
                    tOldIndex_ = pfIndex_;
                }
                in.TpOld = current ? Tb.data() + off : tOldB_.data() + off;
                CpB.resize(n);
                rhoThermoB.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    CpB[i] = CpAt(off + i, Tb[off + i]);
                    rhoThermoB[i] = rhoThermoAt(off + i);
                }
                in.CpB = CpB.data();
                in.rhoThermoB = rhoThermoB.data();
            }
            // the coupled conditions read the other patch of their pair, mapped face by face (mappedPatchBase::
            // distribute): its face cells' T (patchInternalField, here the cells this update runs on), its alphaEff and
            // deltaCoeffs (its kappa(), KDelta; alphaEff the laminar constant above on every face), and its T on the
            // patch (thermalBaffle1D's nbrTp, thermalBaffle1DFvPatchScalarField.C:378-380). That last is the neighbour's
            // evaluate in THIS pass where the neighbour comes first in patch order: e's patches update one after the
            // other, at :265 (GeometricBoundaryField::evaluate) and at the matrix's construction (fvMatrix.C:396,
            // GeometricBoundaryField::updateCoeffs), and mixedEnergy's update evaluates T's patch before the next patch
            // runs (mixedEnergyFvPatchScalarField.C:118); otherwise it is the T_b the neighbour's last evaluate left
            // (F.TB: the previous pass's, the file's value before the first). CONTROLS:
            // BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE=1 reads this side's own values in place of the neighbour's (the
            // sampling's fail-proof); BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION=1 reads the neighbour's T_b
            // as its last evaluate left it whatever the order
            std::vector<scalar> TcNbr;
            std::vector<scalar> aNbr;
            std::vector<scalar> dcNbr;
            std::vector<scalar> TbNbr;
            std::vector<scalar> kappaBNbr;
            std::vector<scalar> CpNbr;
            std::vector<scalar> rhoThermoNbr;
            if (isCoupledThermalKind(tp.kind))
            {
                static const bool ownSide = std::getenv("BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE") != nullptr;
                static const bool lastIteration =
                    std::getenv("BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION") != nullptr;
                const std::size_t nk = static_cast<std::size_t>(tp.nbrThermal);
                const std::size_t noff = static_cast<std::size_t>(tp.nbrOffset);
                const std::size_t nn = static_cast<std::size_t>(tp.nbrFaces);
                const bool fresh = nk < k && !lastIteration && evaluated[nk].size() == nn;
                // the neighbour's looked-up field on its own patch (nbrField.kappa(nbrField)), and thermalInertia's
                // neighbour Cp(p_b, T_b) at its T_b as it stands and rho (:583-596)
                const ThermalPatch& nbr = thermal_[nk];
                const bool nbrLookup = nbr.kappaMethod == ThermalKappaMethod::lookupField;
                const std::vector<scalar>* kN = nbrLookup ? &lookupValues(nbr.kappaName) : nullptr;
                // ...but e on a neighbour evaluated earlier in :265's pass: that evaluate (mixedEnergyEvaluated). At the
                // e matrix the neighbour's e_b is what :265-266 left, whatever the order. CONTROL
                // BRAE_CONTROL_RCF_KAPPA_LOOKUP_E_NEIGHBOUR_UNEVALUATED=1: F.eB, as if the neighbour came later (unit
                // VFUE)
                static const bool eUnevaluated =
                    std::getenv("BRAE_CONTROL_RCF_KAPPA_LOOKUP_E_NEIGHBOUR_UNEVALUATED") != nullptr;
                const bool eFresh = nbrLookup && nbr.kappaName == "e" && !atMatrix && nk < k && !ownSide
                                 && !eUnevaluated;
                std::vector<scalar> eNbrEvaluated;
                if (eFresh)
                {
                    eNbrEvaluated = mixedEnergyEvaluated(nk);
                }
                TcNbr.resize(n);
                aNbr.resize(n);
                dcNbr.resize(n);
                TbNbr.resize(n);
                kappaBNbr.resize(nbrLookup ? n : 0);
                CpNbr.resize(tp.thermalInertia ? n : 0);
                rhoThermoNbr.resize(tp.thermalInertia ? n : 0);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(tp.nbrMap[i]);
                    const scalar TbN = fresh ? evaluated[nk][j] : Tb[noff + j];
                    TcNbr[i] = ownSide ? TcAll[ownCellOff + i] : TcAll[static_cast<std::size_t>(tp.nbrCellOff) + j];
                    aNbr[i] = CpByCpv*(alpha + scalar(0));
                    dcNbr[i] = ownSide ? dc[off + i] : dc[noff + j];
                    TbNbr[i] = ownSide ? Tb[off + i] : TbN;
                    const std::size_t f = ownSide ? off + i : noff + j;
                    if (nbrLookup)
                    {
                        kappaBNbr[i] = eFresh ? eNbrEvaluated[j] : (*kN)[f];
                    }
                    if (tp.thermalInertia)
                    {
                        CpNbr[i] = CpAt(f, TbNbr[i]);
                        rhoThermoNbr[i] = rhoThermoAt(f);
                    }
                }
                in.nbr = &thermal_[nk];
                in.TcNbr = TcNbr.data();
                in.alphaEffNbr = aNbr.data();
                in.deltaCoeffsNbr = dcNbr.data();
                in.TbNbr = TbNbr.data();
                in.kappaBNbr = nbrLookup ? kappaBNbr.data() : nullptr;
                if (tp.thermalInertia)
                {
                    in.CpNbr = CpNbr.data();
                    in.rhoThermoNbr = rhoThermoNbr.data();
                }
            }
            ThermalPatchCoeffs c;
            thermalPatchCoeffs(tp, in, c);
            if (isCoupledThermalKind(tp.kind))
            {
                evaluated[k] = thermalEvaluate(c, in, n);
            }
            const bool ioKind = tp.kind == ThermalPatchKind::inletOutletTotalTemperature;
            for (std::size_t i = 0; i < n; ++i)
            {
                refValue[off + i] = c.refValue[i];
                if (!ioKind)
                {
                    vf[off + i] = c.valueFraction[i];
                    refGrad[off + i] = c.refGrad[i];
                }
            }
            ioMoved = ioMoved || ioKind;
        }
        // :266's thermo.correct() touches T non-const before it moves T_b: an old time created at :265 within the
        // constructor's time index is stored there as T then stands, every patch of the pass evaluated
        if (anyInertia && !atMatrix && tOldCreated_ && tOldIndex_ != pfIndex_)
        {
            tOldB_ = standingT(thermal_.size());
            tOldIndex_ = pfIndex_;
        }
        dbT_.refValue.copyFrom(refValue);
        if (cs_.Tmixed)
        {
            dbT_.valueFraction.copyFrom(vf);
            dbT_.refGrad.copyFrom(refGrad);
        }
        if (atMatrix && ioMoved)
        {
            const std::vector<label> ty = dbT_.bcType.host();
            const std::vector<scalar> pB = F.pB.host();
            std::vector<scalar> eB = F.eB.host();
            for (const ThermalPatch& tp : thermal_)
            {
                if (tp.kind != ThermalPatchKind::inletOutletTotalTemperature)
                {
                    continue;
                }
                for (label i = 0; i < tp.nFaces; ++i)
                {
                    const std::size_t k = static_cast<std::size_t>(tp.bndOffset + i);
                    if (ty[k] == 1)
                    {
                        eB[k] = gasEs(pB[k], refValue[k], g);
                    }
                }
            }
            F.eB.copyFrom(eB);
        }
    }
    // fixedMean on T (Case::fmT): fixedEnergy's updateCoeffs runs Tw.evaluate() (fixedEnergyFvPatchScalarField.C:
    // 95-112), and fixedMean's updateCoeffs takes T's cells as they stand there: at :265 the cells' T the step started from,
    // at the e matrix's construction those of the first thermo.correct(). Its fail-proof, BRAE_CONTROL_RCF_FIXED_MEAN_FROZEN
    // =1, holds the patch at its file value (fixedValue's form)
    void updateFixedMeanT(const DeviceBuffer<scalar>& Tcells)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_RCF_FIXED_MEAN_FROZEN") != nullptr;
        if (cs_.fmT.empty() || frozen)
        {
            return;
        }
        const int np = static_cast<int>(cs_.fmT.size());
        fixedMeanKernel<<<blocksFor(np), kTPB>>>(
            np,
            fmStart_.data(),
            fmCount_.data(),
            fmMean_.data(),
            dbT_.faceCell.data(),
            dbT_.magSf.data(),
            Tcells.data(),
            dbT_.refValue.data());
        cudaCheck(cudaGetLastError(), "fixedMean (T)");
    }

    // uniformFixedValue's T tables (Case::tTables): the first updateCoeffs of a step is Tw.evaluate() inside :265's
    // e.correctBoundaryConditions(), operator==(table(runTime.timeOutputValue())) (uniformFixedValueFvPatchField.C:
    // 171-182); the e matrix's construction evaluates it again at the same time, the same value. Its fail-proof,
    // BRAE_CONTROL_RCF_T_TABLE_FROZEN=1, holds the patch at its start value
    void updateTTables()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_RCF_T_TABLE_FROZEN") != nullptr;
        if (cs_.tTables.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> v;
        for (const Case::TTable& tt : cs_.tTables)
        {
            const scalar value = tt.fn.value(time_);
            for (label i = 0; i < tt.n; ++i)
            {
                v.push_back(value);
            }
        }
        tTableValues_.copyFrom(v);
        const int n = static_cast<int>(v.size());
        scatterValuesKernel<<<blocksFor(n), kTPB>>>(
            n,
            tTableFaces_.data(),
            tTableValues_.data(),
            dbT_.refValue.data());
        cudaCheck(cudaGetLastError(), "uniformFixedValue (T table)");
    }

    // fixedJump and uniformJump on T across a cyclic, fixedJumpAMI and uniformJumpAMI across a cyclicAMI
    // (Case::tJumps): each owner face's place in the pair (DeviceCyclic lays the sides out in Case::pairs' order, each in
    // face order) and its partner's, face i of a cyclic meeting face i of its neighbour; a cyclicAMI's other side has no
    // partner face but a stencil over the owner's (jNbr*_). e's jump starts at zero, as energyJump's and energyJumpAMI's
    // construction leaves it (the (p, iF) constructors' jump_(p.size(), Zero), fixedJumpFvPatchField.C and
    // fixedJumpAMIFvPatchField.C:32-41; heThermo's init sets values only, heThermo.C:58-95), and T's jump at its file's on
    // a fixedJump(AMI), at zero on a uniformJump(AMI) until its first update (uniformJumpFvPatchField.C:59-83,
    // uniformJumpAMIFvPatchField.C:59-79). A fan's and a porousBafflePressure's start at zero too, at a restart as well:
    // their dictionary constructors hand needValue = false to fixedJump, which then reads no `jump`
    // (fanFvPatchField.C:82, porousBafflePressureFvPatchField.C:60, fixedJumpFvPatchField.C:83-91); their laws are T's
    // placeholders' (the factory's FanCurve and JumpCyclicSpec)
    void setupEnergyJumps(const PatchFields& pf)
    {
        const Case& cs = cs_;
        std::vector<label> offset(cs.patches.size(), -1);
        label o = 0;
        for (const CyclicInterface& c : cs.pairs)
        {
            offset[static_cast<std::size_t>(c.patch)] = o;
            o += static_cast<label>(c.faceCells.size());
        }
        jFaceHost_.clear();
        jTwinHost_.clear();
        std::vector<label> nbrTo, nbrOff{0}, nbrFrom;
        std::vector<scalar> nbrW;
        for (const Case::TJump& J : cs.tJumps)
        {
            const label n = cs.patches[J.patch].size;
            for (label i = 0; i < n; ++i)
            {
                jFaceHost_.push_back(offset[J.patch] + i);
                jTwinHost_.push_back(J.ami ? label(-1) : offset[J.nbrPatch] + i);
            }
            if (!J.ami)
            {
                continue;
            }
            const label m = cs.patches[J.nbrPatch].size;
            for (label q = 0; q < m; ++q)
            {
                nbrTo.push_back(offset[J.nbrPatch] + q);
                const std::size_t r = static_cast<std::size_t>(q);
                for (label k = J.nbrOff[r]; k < J.nbrOff[r + 1]; ++k)
                {
                    nbrFrom.push_back(offset[J.patch] + J.nbrFace[static_cast<std::size_t>(k)]);
                    nbrW.push_back(J.nbrW[static_cast<std::size_t>(k)]);
                }
                nbrOff.push_back(static_cast<label>(nbrFrom.size()));
            }
        }
        jFace_.copyFrom(jFaceHost_);
        jTwin_.copyFrom(jTwinHost_);
        jNbrN_ = static_cast<int>(nbrTo.size());
        if (jNbrN_)
        {
            jNbrTo_.copyFrom(nbrTo);
            jNbrOff_.copyFrom(nbrOff);
            jNbrFrom_.copyFrom(nbrFrom);
            jNbrW_.copyFrom(nbrW);
        }
        // the fan and porousBafflePressure jumps: each one's law and the place of its first owner face among the
        // jumps' faces, and those faces' places in the pair, which jumpFluxInputsKernel gathers phi and rho_b on
        fluxJumps_.clear();
        std::vector<label> fluxFaces;
        std::size_t first = 0;
        for (std::size_t t = 0; t < cs.tJumps.size(); ++t)
        {
            const Case::TJump& J = cs.tJumps[t];
            const std::size_t n = static_cast<std::size_t>(cs.patches[J.patch].size);
            if (J.fan || J.porous)
            {
                const fvPatchField<scalar>& b = *pf.T.boundary[J.patch];
                FluxJump f;
                f.tJump = t;
                f.first = first;
                f.input = fluxFaces.size();
                if (J.fan)
                {
                    if (!b.fanCurve())
                        throw std::runtime_error("brae rhoCentralFoam: T patch '" + cs.patches[J.patch].name + "' is a "
                                                 "fan whose patch field carries no fan curve.");
                    f.curve = *b.fanCurve();
                }
                else
                {
                    if (!b.jumpSpec() || b.jumpSpec()->kind != JumpCyclicSpec::Kind::Porous)
                        throw std::runtime_error("brae rhoCentralFoam: T patch '" + cs.patches[J.patch].name + "' is a "
                                                 "porousBafflePressure whose patch field carries no porous spec.");
                    f.spec = *b.jumpSpec();
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    fluxFaces.push_back(jFaceHost_[first + i]);
                }
                fluxJumps_.push_back(std::move(f));
            }
            first += n;
        }
        if (!fluxFaces.empty())
        {
            fluxFace_.copyFrom(fluxFaces);
            fluxIn_.resize(2*fluxFaces.size());
        }
        tJumpPair_.assign(static_cast<std::size_t>(cyc_.n), 0);
        std::vector<scalar> jT;
        for (const Case::TJump& J : cs.tJumps)
        {
            const std::size_t n = static_cast<std::size_t>(cs.patches[J.patch].size);
            for (std::size_t i = 0; i < n; ++i)
            {
                jT.push_back((J.uniform || J.fan || J.porous) ? scalar(0) : J.jump[i]);
            }
        }
        setTJumpPair(jT);
        eJump_.copyFrom(std::vector<scalar>(static_cast<std::size_t>(cyc_.n), 0));
    }

    // T's signed jump on every face of the pair from the owners' jT (jFaceHost_'s order): the owner's +jT, a cyclic
    // partner's -jT (jumpCyclicFvPatchField.C:104-108), a cyclicAMI's other side the owner's interpolated and negated
    // (fixedJumpAMIFvPatchField.C:115-131, jumpCyclicAMIFvPatchField.C:126-132), summed as amiJumpSpreadKernel sums e's
    void setTJumpPair(const std::vector<scalar>& jT)
    {
        const Case& cs = cs_;
        std::vector<label> offset(cs.patches.size(), -1);
        label o = 0;
        for (const CyclicInterface& c : cs.pairs)
        {
            offset[static_cast<std::size_t>(c.patch)] = o;
            o += static_cast<label>(c.faceCells.size());
        }
        std::size_t k0 = 0;
        for (const Case::TJump& J : cs.tJumps)
        {
            const std::size_t n = static_cast<std::size_t>(cs.patches[J.patch].size);
            for (std::size_t i = 0; i < n; ++i)
            {
                tJumpPair_[static_cast<std::size_t>(jFaceHost_[k0 + i])] = jT[k0 + i];
                if (!J.ami)
                {
                    tJumpPair_[static_cast<std::size_t>(jTwinHost_[k0 + i])] = -jT[k0 + i];
                }
            }
            if (J.ami)
            {
                const std::size_t m = static_cast<std::size_t>(cs.patches[J.nbrPatch].size);
                for (std::size_t q = 0; q < m; ++q)
                {
                    scalar v = 0;
                    for (label k = J.nbrOff[q]; k < J.nbrOff[q + 1]; ++k)
                    {
                        const std::size_t s = static_cast<std::size_t>(k);
                        const std::size_t from = k0 + static_cast<std::size_t>(J.nbrFace[s]);
                        v += J.nbrW[s]*jT[from];
                    }
                    tJumpPair_[static_cast<std::size_t>(offset[J.nbrPatch]) + q] = -v;
                }
            }
            k0 += n;
        }
    }

    // energyJump::updateCoeffs (and energyJumpAMI's) on every T jump, on the cells' T given: at
    // e.correctBoundaryConditions() (:265, the cells' T before thermo.correct()) and at the e matrix's construction (:273,
    // after it). T's own jump first: held on a fixedJump(AMI), jumpTable at runTime's value on a uniformJump(AMI)
    // (uniformJumpFvPatchField.C:111-125, uniformJumpAMIFvPatchField.C:107-121, run by Tbp.evaluate() inside the energy
    // jump's update). Its fail-proof, BRAE_CONTROL_RCF_JUMP_IGNORED=1, leaves e's jump at zero: the pair run as the plain
    // cyclic (cyclicAMI), the form the row's wrong arm writes
    void updateEnergyJump(const DeviceBuffer<scalar>& T)
    {
        const Case& cs = cs_;
        if (jFaceHost_.empty())
        {
            return;
        }
        std::vector<scalar> jT;
        jT.reserve(jFaceHost_.size());
        for (const Case::TJump& J : cs.tJumps)
        {
            const label n = cs.patches[J.patch].size;
            const scalar u = J.uniform ? J.table.value(time_) : scalar(0);
            // a fan's and a porousBafflePressure's faces are filled from the flux below (updateFluxJumps)
            const bool held = !J.uniform && !J.fan && !J.porous;
            for (label i = 0; i < n; ++i)
            {
                jT.push_back(held ? J.jump[static_cast<std::size_t>(i)] : u);
            }
        }
        updateFluxJumps(jT);
        setTJumpPair(jT);
        static const bool ignored = std::getenv("BRAE_CONTROL_RCF_JUMP_IGNORED") != nullptr;
        if (ignored)
        {
            return;
        }
        jT_.copyFrom(jT);
        const int n = static_cast<int>(jT.size());
        energyJumpKernel<<<blocksFor(n), kTPB>>>(
            n,
            jFace_.data(),
            jTwin_.data(),
            cyc_.ownCell.data(),
            cyc_.nbr(),
            cyc_.weights.data(),
            jT_.data(),
            T.data(),
            F_.p.data(),
            cs.gas,
            eJump_.data());
        cudaCheck(cudaGetLastError(), "energyJump");
        if (jNbrN_)
        {
            amiJumpSpreadKernel<<<blocksFor(jNbrN_), kTPB>>>(
                jNbrN_,
                jNbrTo_.data(),
                jNbrOff_.data(),
                jNbrFrom_.data(),
                jNbrW_.data(),
                eJump_.data());
            cudaCheck(cudaGetLastError(), "energyJumpAMI (the other side)");
        }
    }
    const DeviceBuffer<scalar>* eJump() const { return eJump_.size() ? &eJump_ : nullptr; }

    // fan's and porousBafflePressure's updateCoeffs on the owner side, which energyJump's Tbp.evaluate() runs
    // (energyJumpFvPatchScalarField.C:117-118): on this step's phi (rhoCentralFoam.C:195) and rho's patch value after
    // the density solve (:224), gathered by jumpFluxInputsKernel, the jump into jT at its faces' places. The fan's law is
    // the factory's curve (FanCurve::jump, fanFvPatchFields.C:54-158), handed phi_p/rho_p as rhoSimpleFoam's
    // computeFanJump hands it, whose max(., 0) is max(phi_p, 0)/rho_p to the bit for rho_p > 0 (:54-64); the porous
    // baffle's the shared porousBafflePressureJump
    // with nu_p = mu/rho_p (CompressibleTurbulenceModel.H:127-131, constTransport's mu) and no factor of rho, T not being
    // a pressure (porousBafflePressureFvPatchField.C:174-180). On the host: a baffle's faces are few, and the curve is a
    // Function1. Fail-proofs, one per condition: BRAE_CONTROL_RCF_FAN_JUMP_FROZEN=1 and
    // BRAE_CONTROL_RCF_POROUS_JUMP_FROZEN=1 hold the jump of the first update for the run, the law never formed again
    void updateFluxJumps(std::vector<scalar>& jT)
    {
        if (fluxJumps_.empty())
        {
            return;
        }
        const Case& cs = cs_;
        const int nIn = static_cast<int>(fluxIn_.size()/2);
        jumpFluxInputsKernel<<<blocksFor(nIn), kTPB>>>(
            nIn,
            fluxFace_.data(),
            cyc_.ownCell.data(),
            cyc_.nbrCell.data(),
            cyc_.weights.data(),
            X_.phiC.data(),
            F_.rho.data(),
            fluxIn_.data());
        cudaCheck(cudaGetLastError(), "fan and porousBafflePressure inputs");
        const std::vector<scalar> in = fluxIn_.host();
        static const bool fanFrozen = std::getenv("BRAE_CONTROL_RCF_FAN_JUMP_FROZEN") != nullptr;
        static const bool porousFrozen = std::getenv("BRAE_CONTROL_RCF_POROUS_JUMP_FROZEN") != nullptr;
        for (FluxJump& f : fluxJumps_)
        {
            const Case::TJump& J = cs.tJumps[f.tJump];
            const FvPatch& p = cs.patches[J.patch];
            const std::size_t n = static_cast<std::size_t>(p.size);
            const bool frozen = J.fan ? fanFrozen : porousFrozen;
            if (!frozen || f.held.empty())
            {
                std::vector<scalar> phip(n);
                std::vector<scalar> rhop(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    phip[i] = in[2*(f.input + i)];
                    rhop[i] = in[2*(f.input + i) + 1];
                }
                if (J.fan)
                {
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        phip[i] /= rhop[i];
                    }
                    // mode nonDimensional reads rpm and dm at db().time().timeOutputValue() (fanFvPatchFields.C:125-126),
                    // this step's time at both :265 and :277 (unit VFUT)
                    f.curve.setTime(time_);
                    f.held = f.curve.jump(p, phip);
                }
                else
                {
                    std::vector<scalar> nup(n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        nup[i] = cs.gas.mu/rhop[i];
                    }
                    f.held = porousBafflePressureJump(f.spec, p, phip, rhop, nup, true, false);
                }
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                jT[f.first + i] = f.held[i];
            }
        }
    }

    // fan on p and swirlFanVelocity on U across a cyclic (Case::pairFans, Case::swirls): each fan's curve (p's patch
    // field's), its owner faces' places in the pair and their twins', both sides' weights, and p's patch values on the
    // pair as the file gave them, which stand until the first :287 (fanFvPatchField.C:123-126, readValueEntry). Each
    // swirl's spec (U's patch field's), the geometry calcFanJump reads (swirlFanVelocityFvPatchField.C:60-69), its fan,
    // and its jump as the owner's file gave it (fixedJumpFvPatchField.C:83-91): grad(U) at the first :221 reads it.
    // CONTROL BRAE_CONTROL_SWIRL_JUMP_IGNORED=1: the jump never formed, the file's held throughout (the swirl row's
    // fail-proof)
    void setupSwirlFans(const PatchFields& pf)
    {
        const Case& cs = cs_;
        std::vector<label> offset(cs.patches.size(), -1);
        std::vector<const CyclicInterface*> byPatch(cs.patches.size(), nullptr);
        label o = 0;
        for (const CyclicInterface& c : cs.pairs)
        {
            offset[static_cast<std::size_t>(c.patch)] = o;
            byPatch[static_cast<std::size_t>(c.patch)] = &c;
            o += static_cast<label>(c.faceCells.size());
        }
        std::vector<label> fanFaces;
        for (const Case::PairFan& f : cs.pairFans)
        {
            const fvPatchField<scalar>& b = *pf.p.boundary[f.patch];
            if (!b.fanCurve())
                throw std::runtime_error("brae rhoCentralFoam: p patch '" + cs.patches[f.patch].name + "' is a fan "
                                         "whose patch field carries no fan curve.");
            PairFanState st;
            st.patch = f.patch;
            st.curve = *b.fanCurve();
            st.input = fanFaces.size();
            const std::size_t n = static_cast<std::size_t>(cs.patches[f.patch].size);
            const CyclicInterface& co = *byPatch[static_cast<std::size_t>(f.patch)];
            const CyclicInterface& cn = *byPatch[static_cast<std::size_t>(f.nbrPatch)];
            st.ownW = co.weights;
            st.nbrW = cn.weights;
            for (std::size_t i = 0; i < n; ++i)
            {
                fanFaces.push_back(offset[f.patch] + static_cast<label>(i));
            }
            st.pOwn = f.valueOwn;
            st.pNbr = f.valueNbr;
            st.jump.assign(n, scalar(0));
            pairFans_.push_back(std::move(st));
        }
        if (!fanFaces.empty())
        {
            pfFace_.copyFrom(fanFaces);
            pfIn_.resize(4*fanFaces.size());
        }
        std::vector<label> swirlFaces;
        for (const Case::SwirlFan& w : cs.swirls)
        {
            const fvPatchField<vector>& b = *pf.U.boundary[w.patch];
            if (!b.swirlFanSpec())
                throw std::runtime_error("brae rhoCentralFoam: U patch '" + cs.patches[w.patch].name + "' is a "
                                         "swirlFanVelocity whose patch field carries no spec.");
            SwirlState st;
            st.patch = w.patch;
            st.spec = *b.swirlFanSpec();
            swirlFanGeometry(st.spec, cs.patches[w.patch], st.tanDir, st.rMag);
            for (std::size_t k = 0; k < pairFans_.size(); ++k)
            {
                if (pairFans_[k].patch == w.patch)
                {
                    st.fan = k;
                }
            }
            if (st.fan == std::size_t(-1))
                throw std::runtime_error("brae rhoCentralFoam: U patch '" + cs.patches[w.patch].name + "' is a "
                                         "swirlFanVelocity with no fan on p across its pair.");
            const std::size_t n = static_cast<std::size_t>(cs.patches[w.patch].size);
            st.input = swirlFaces.size();
            for (std::size_t i = 0; i < n; ++i)
            {
                st.place.push_back(offset[w.patch] + static_cast<label>(i));
                st.twin.push_back(offset[w.nbrPatch] + static_cast<label>(i));
                swirlFaces.push_back(offset[w.patch] + static_cast<label>(i));
            }
            st.jump = st.spec.fileJump;
            swirls_.push_back(std::move(st));
        }
        if (!swirlFaces.empty())
        {
            swFace_.copyFrom(swirlFaces);
            swIn_.resize(2*swirlFaces.size());
            uploadSwirlJump();
            if (std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr)
            {
                std::printf("  *** CONTROL MODE (BRAE_CONTROL_SWIRL_JUMP_IGNORED): swirlFanVelocity's jump is never "
                            "formed, the file's held. This run is deliberately wrong. ***\n");
            }
        }
    }

    // U's signed jump on every face of the pair, component by component: the owner's +jump, its twin's -jump
    // (jumpCyclicFvPatchField.C:104-108), zero off a swirl
    void uploadSwirlJump()
    {
        std::vector<scalar> j[3];
        for (int k = 0; k < 3; ++k)
        {
            j[k].assign(static_cast<std::size_t>(cyc_.n), scalar(0));
        }
        for (const SwirlState& st : swirls_)
        {
            for (std::size_t i = 0; i < st.place.size(); ++i)
            {
                const std::size_t a = static_cast<std::size_t>(st.place[i]);
                const std::size_t b = static_cast<std::size_t>(st.twin[i]);
                const vector& J = st.jump[i];
                j[0][a] = J.x;
                j[1][a] = J.y;
                j[2][a] = J.z;
                j[0][b] = -J.x;
                j[1][b] = -J.y;
                j[2][b] = -J.z;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            uJump_[k].copyFrom(j[k]);
        }
    }

    // :232, U.correctBoundaryConditions(): swirlFanVelocity's calcFanJump on the owner (swirlFanVelocityFvPatchField.C:
    // 37-119, the shared swirlFanJump) on p's patch values on the pair as the last :287 left them (the file's before
    // it) and, phi being a mass flux, rho's owner patch value after the density solve (:224), the lerp of the cells'
    // new rho (jumpFluxInputsKernel). The U matrix's construction and its solve's correctBoundaryConditions() (:237-240)
    // run it again on the same p_b and rho_b, so the same jump: grad(U), the U solve and snGrad(U) read it from here to
    // the next :232 (the next step's :221 included). The U solve reads it through its boundary source, bouCoeffs*
    // (U_nbr - jump), less the interface's bouCoeffs*U_nbr (fvMatrixSolve.C:155-213): the vector jump cyclic's
    // interface applies no jump (jumpCyclicFvPatchFields.C:100-159), its operand being the solver's copy
    void updateSwirlJump()
    {
        if (swirls_.empty())
        {
            return;
        }
        static const bool ignored = std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr;
        if (ignored)
        {
            return;
        }
        const int nIn = static_cast<int>(swIn_.size()/2);
        jumpFluxInputsKernel<<<blocksFor(nIn), kTPB>>>(
            nIn,
            swFace_.data(),
            cyc_.ownCell.data(),
            cyc_.nbrCell.data(),
            cyc_.weights.data(),
            X_.phiC.data(),
            F_.rho.data(),
            swIn_.data());
        cudaCheck(cudaGetLastError(), "swirlFanVelocity inputs");
        const std::vector<scalar> in = swIn_.host();
        for (SwirlState& st : swirls_)
        {
            const std::size_t n = st.place.size();
            std::vector<scalar> rhoB(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                rhoB[i] = in[2*(st.input + i) + 1];
            }
            const PairFanState& f = pairFans_[st.fan];
            st.jump = swirlFanJump(st.spec, time_, f.pOwn, f.pNbr, st.tanDir, st.rMag, &rhoB);
        }
        uploadSwirlJump();
    }

    // :287, p.correctBoundaryConditions() on a fan pair: the fan's calcFanJump on the owner (fanFvPatchFields.C:45-161)
    // on this step's phi (:195) and rho's patch value after the density solve (:224), the law FanCurve::jump as on T
    // (updateFluxJumps), then each side's coupledFvPatchField::evaluate, w*p_own + (1 - w)*patchNeighbourField
    // (coupledFvPatchField.C:134-150) with the neighbour less the side's jump, +jump on the owner and -jump on its
    // partner (jumpCyclicFvPatchField.C:93-129). The values swirlFanVelocity's deltaP reads at the next :232 and p's
    // written patch; nothing else reads them (p enters the fluxes through its cells, :101-112)
    void updatePairFanPressure()
    {
        if (pairFans_.empty())
        {
            return;
        }
        const Case& cs = cs_;
        const int nIn = static_cast<int>(pfIn_.size()/4);
        pairFanInputsKernel<<<blocksFor(nIn), kTPB>>>(
            nIn,
            pfFace_.data(),
            cyc_.ownCell.data(),
            cyc_.nbrCell.data(),
            cyc_.weights.data(),
            X_.phiC.data(),
            F_.rho.data(),
            F_.p.data(),
            pfIn_.data());
        cudaCheck(cudaGetLastError(), "fan on p inputs");
        const std::vector<scalar> in = pfIn_.host();
        for (PairFanState& f : pairFans_)
        {
            const FvPatch& p = cs.patches[f.patch];
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> phip(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                phip[i] = in[4*(f.input + i)]/in[4*(f.input + i) + 1];
            }
            // mode nonDimensional: rpm and dm at this step's time (fanFvPatchFields.C:125-126), unit VFUT
            f.curve.setTime(time_);
            f.jump = f.curve.jump(p, phip);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar po = in[4*(f.input + i) + 2];
                const scalar pn = in[4*(f.input + i) + 3];
                const scalar J = f.jump[i];
                f.pOwn[i] = f.ownW[i]*po + (1 - f.ownW[i])*(pn - J);
                f.pNbr[i] = f.nbrW[i]*pn + (1 - f.nbrW[i])*(po + J);
            }
        }
    }

    // totalTemperature: Tw.evaluate() inside e.correctBoundaryConditions() -- this step's phi, U_b, the psi_b as it is
    void updateTotalTemperature()
    {
        if (cs_.ttFaces.empty()) return;
        const bool head = (control_ != controlNoDynamicHead);
        deviceUpdateTotalTemperature(dbT_, ttFaces_, ttT0_, ttGamma_, nozzlePhi(), head ? F_.UxB : zeroB_,
                                     head ? F_.UyB : zeroB_, head ? F_.UzB : zeroB_, F_.psiB);
    }
    // :287 p.correctBoundaryConditions(): totalPressure on this step's phi, U_b and the corrected psi_b;
    // waveTransmissive on p_b.oldTime, phi/rho_b (rho_b not yet updated, :288) and psi_b
    // The coded patches (Case::codedPatches): one DeviceCodedPatch each, on the device boundary's own coefficients,
    // the redirect starting from them as the field file built them
    CodedCoeffs codedCoeffs(bool onU)
    {
        CodedCoeffs c;
        for (int k = 0; k < (onU ? 3 : 1); ++k)
        {
            DeviceBoundary& b = onU ? dbU_.comp[k] : dbP_;
            c.ref[k] = &b.refValue;
            c.grad[k] = &b.refGrad;
            c.frac[k] = &b.valueFraction;
        }
        return c;
    }
    void setupCodedPatches()
    {
        const Case& cs = cs_;
        if (cs.codedPatches.empty())
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(cs.nB);
        std::vector<scalar> cf[3];
        for (int j = 0; j < 3; ++j)
        {
            cf[j].resize(nB);
        }
        for (std::size_t k = 0; k < nB; ++k)
        {
            const vector& x = cs.g.Cf()[static_cast<std::size_t>(cs.nIF) + k];
            cf[0][k] = x.x;
            cf[1][k] = x.y;
            cf[2][k] = x.z;
        }
        for (int j = 0; j < 3; ++j)
        {
            bCf_[j].copyFrom(cf[j]);
        }
        for (const Case::CodedPatch& cp : cs.codedPatches)
        {
            const CodedCoeffs own = codedCoeffs(cp.onU);
            for (int k = 0; k < (cp.onU ? 3 : 1); ++k)
            {
                const bool fits = own.ref[k]->size() == nB
                               && (!cp.spec.mixed || (own.grad[k]->size() == nB && own.frac[k]->size() == nB));
                if (!fits)
                {
                    throw std::runtime_error("brae rhoCentralFoam: the coded patch '" + cp.spec.patch + "' has no "
                                             "refValue, refGradient or valueFraction on the device boundary to set.");
                }
            }
            auto& list = cp.onU ? codedU_ : codedP_;
            list.push_back(std::make_unique<DeviceCodedPatch>(cp.spec,
                                                              cp.onU,
                                                              static_cast<int>(cp.first),
                                                              static_cast<int>(cp.count),
                                                              own));
        }
        std::printf("coded conditions: %zu on U, %zu on p, compiled for the device\n", codedU_.size(), codedP_.size());
    }
    CodedLaunchInputs codedInputs(bool onU) const
    {
        CodedLaunchInputs in;
        in.time = time_;
        in.deltaT = stepDeltaT_;
        for (int j = 0; j < 3; ++j)
        {
            in.Cf[j] = &bCf_[j];
        }
        if (onU)
        {
            in.cells[0] = &F_.Ux;
            in.cells[1] = &F_.Uy;
            in.cells[2] = &F_.Uz;
        }
        else
        {
            in.cells[0] = &F_.p;
        }
        in.faceCell = &bCell_;
        return in;
    }
    // CONTROL BRAE_CONTROL_RCF_CODED_FROZEN=1: the coded patches never updated, held at the state the field file built
    // them with -- what the shared factory ran before this port, and why rhoCentralFoam refused the types
    static bool codedFrozen()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_RCF_CODED_FROZEN") != nullptr;
        return frozen;
    }
    // a coded patch's updateCoeffs, and its evaluate (coded_bc_device.cuh): on U where `onU`, else on p
    void codedUpdate(bool onU)
    {
        if (codedFrozen())
        {
            return;
        }
        for (const std::unique_ptr<DeviceCodedPatch>& c : (onU ? codedU_ : codedP_))
        {
            c->update(codedInputs(onU), codedCoeffs(onU), false);
        }
    }
    void codedEvaluate(bool onU)
    {
        if (codedFrozen())
        {
            return;
        }
        for (const std::unique_ptr<DeviceCodedPatch>& c : (onU ? codedU_ : codedP_))
        {
            c->evaluate(codedInputs(onU), codedCoeffs(onU), false);
        }
    }
    // exprFixedValue's and exprMixed's updateCoeffs on p (Case::exprPatches), at :287's p.correctBoundaryConditions(),
    // the one update of p in a step: the expressions at this step's time, on the host (a patch's faces are few), into
    // the device boundary's refValue and, for exprMixed, refGrad and valueFraction (exprFixedValueFvPatchField.C:
    // 187-223, exprMixedFvPatchField.C:285-383). CONTROL BRAE_CONTROL_RCF_EXPR_FROZEN=1: never evaluated, the patches
    // held at the field file's state
    void evaluateExpressions()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_RCF_EXPR_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        for (const Case::ExprPatch& e : cs_.exprPatches)
        {
            const ExprPatchState st = evaluateExprPatch(e.plan, time_, stepDeltaT_, e.count);
            auto put = [&](DeviceBuffer<scalar>& to,
                           const std::vector<scalar>& v)
            {
                const std::size_t off = static_cast<std::size_t>(e.first);
                if (v.empty())
                {
                    return;
                }
                if (off + v.size() > to.size())
                {
                    throw std::runtime_error("brae rhoCentralFoam: the expression patch '" + e.spec.patch + "' does not "
                                             "fit p's device boundary.");
                }
                cudaCheck(cudaMemcpy(to.data() + off,
                                     v.data(),
                                     v.size() * sizeof(scalar),
                                     cudaMemcpyHostToDevice),
                          "expression patch H2D");
            };
            put(dbP_.refValue, st.refValue);
            if (e.spec.mixed)
            {
                put(dbP_.refGrad, st.refGrad);
                put(dbP_.valueFraction, st.valueFraction);
            }
        }
    }
    // codedMixed's and exprMixed's state for the writer: refValue, refGradient, valueFraction and source per patch
    // (mixedStateWriteEntry), as the last update left them on the device boundary
    std::map<std::string, std::string> mixedStateEntries(
        const std::string& field,
        int precision) const override
    {
        std::map<std::string, std::string> out;
        // externalWallHeatFluxTemperature's on T, as its last update left it (thermalPatchCoeffs), which a restart's
        // constructor reads back and its relaxation lerps from (externalWallHeatFluxTemperatureFvPatchScalarField.C
        // :532-535, :151-162)
        if (field == "T")
        {
            for (const ThermalPatch& tp : thermal_)
            {
                const bool ewhf = tp.kind == ThermalPatchKind::externalPower
                               || tp.kind == ThermalPatchKind::externalFlux
                               || tp.kind == ThermalPatchKind::externalCoefficient;
                if (ewhf && !tp.mixedRefValue.empty())
                {
                    out[tp.name] = mixedStateWriteEntry<scalar>(tp.mixedRefValue,
                                                                tp.mixedRefGrad,
                                                                tp.mixedValueFraction,
                                                                1,
                                                                precision);
                }
            }
            return out;
        }
        const bool onU = field == "U";
        if (!onU && field != "p")
        {
            return out;
        }
        auto slice = [&](const DeviceBuffer<scalar>& b,
                         label first,
                         label count)
        {
            std::vector<scalar> all;
            b.copyTo(all);
            return std::vector<scalar>(all.begin() + first, all.begin() + first + count);
        };
        auto entry = [&](const std::string& patch,
                         label first,
                         label count)
        {
            if (onU)
            {
                std::vector<scalar> ref;
                std::vector<scalar> grad;
                std::vector<scalar> sl[2][3];
                for (int k = 0; k < 3; ++k)
                {
                    sl[0][k] = slice(dbU_.comp[k].refValue, first, count);
                    sl[1][k] = slice(dbU_.comp[k].refGrad, first, count);
                }
                for (label i = 0; i < count; ++i)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        ref.push_back(sl[0][k][static_cast<std::size_t>(i)]);
                        grad.push_back(sl[1][k][static_cast<std::size_t>(i)]);
                    }
                }
                out[patch] = mixedStateWriteEntry<vector>(ref,
                                                          grad,
                                                          slice(dbU_.comp[0].valueFraction, first, count),
                                                          3,
                                                          precision);
            }
            else
            {
                out[patch] = mixedStateWriteEntry<scalar>(slice(dbP_.refValue, first, count),
                                                          slice(dbP_.refGrad, first, count),
                                                          slice(dbP_.valueFraction, first, count),
                                                          1,
                                                          precision);
            }
        };
        for (const Case::CodedPatch& c : cs_.codedPatches)
        {
            if (c.spec.mixed && c.onU == onU)
            {
                entry(c.spec.patch, c.first, c.count);
            }
        }
        for (const Case::ExprPatch& e : cs_.exprPatches)
        {
            if (e.spec.mixed && !onU)
            {
                entry(e.spec.patch, e.first, e.count);
            }
        }
        // ...and the mapped mixed pair's, as the last update left them (mappedMixedFvPatchField.C:234-239 writes them)
        if (onU && mapped_)
        {
            for (const MappedPatches::Span& m : mapped_->mixedSpans())
            {
                entry(m.name, m.first, m.count);
            }
        }
        if (onU)
        {
            genericUEntries(precision, out);
        }
        return out;
    }
    void setTime(scalar time) override
    {
        // a new time is a new time index, which syringePressure's and plenumPressure's updates roll their old state on
        if (time != pfTime_)
        {
            ++pfIndex_;
            pfTime_ = time;
        }
        time_ = time;
    }
    std::map<std::string, std::string> pressureFamilyEntries(int precision) const override
    {
        std::map<std::string, std::string> out;
        for (const Case::PfState& e : pfState_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            if (e.syringe)
            {
                os << "        ams             " << e.sy.ams << ";\n";
            }
            else
            {
                os << "        plenumDensity   " << e.pl.plenumDensity << ";\n";
                os << "        plenumTemperature " << e.pl.plenumTemperature << ";\n";
            }
            out[e.name] = os.str();
        }
        return out;
    }
    // syringePressure's and plenumPressure's updateCoeffs at :287's p.correctBoundaryConditions(): the state advanced on
    // phi as the step formed it, a mass flux (syringePressureFvPatchScalarField.C:208-213, sum(phip); plenumPressure
    // FvPatchScalarField.C:235-243, -gSum(phip)), and the faces' values from it; the plenum reads U's patch values as
    // :232 left them and the face's own value (*this). On the host: a patch's faces are few and the update is a sum.
    // CONTROL BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN=1: the values the patches start from, held
    void updatePressureFamilyState(scalar deltaT)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if (pfState_.empty() || frozen)
        {
            return;
        }
        const std::vector<scalar> phi = X_.phiB.host();
        std::vector<scalar> rv = dbP_.refValue.host();
        const std::vector<scalar> ux = F_.UxB.host();
        const std::vector<scalar> uy = F_.UyB.host();
        const std::vector<scalar> uz = F_.UzB.host();
        for (Case::PfState& e : pfState_)
        {
            scalar sum = 0;
            for (label i = 0; i < e.count; ++i)
            {
                sum += phi[static_cast<std::size_t>(e.first + i)];
            }
            if (e.syringe)
            {
                const scalar ps = e.sy.update(pfIndex_, time_, deltaT, sum);
                for (label i = 0; i < e.count; ++i)
                {
                    rv[static_cast<std::size_t>(e.first + i)] = ps;
                }
                continue;
            }
            const scalar plenumPressure = e.pl.advance(pfIndex_, deltaT, -sum);
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.first + i);
                rv[f] = e.pl.faceValue(plenumPressure, vector{ux[f], uy[f], uz[f]}, rv[f], phi[f]);
            }
        }
        dbP_.refValue.copyFrom(rv);
    }
    // outletMachNumberPressure's old levels as the step starts (mach_number_patch_fields.cuh). p.oldTime() is created by
    // the first update, :287's, as a copy of p as it stands -- its patch values the step before's, or the start's -- and
    // from the next step on stored by :286's p.ref() before anything changes them (GeometricField.C:904-980): the patch
    // values as the step starts, in every step. U.oldTime() is stored by :229's U.ref() from the process's second step on,
    // U as the step before left it; in the first it is created where it is first asked for, the viscous U solve's ddt
    // after :232's evaluate (keepOutletMachUOld), or :287's update itself on an inviscid case
    void keepOutletMachOld()
    {
        if (cs_.ompP.empty())
        {
            return;
        }
        ompPOld_ = F_.pB.host();
        ompUOld_.clear();
        if (ompStepped_)
        {
            ompUOld_ = hostUb();
        }
    }
    void keepOutletMachUOld()
    {
        if (cs_.ompP.empty() || !ompUOld_.empty())
        {
            return;
        }
        ompUOld_ = hostUb();
    }
    std::vector<vector> hostUb() const
    {
        const std::vector<scalar> x = F_.UxB.host();
        const std::vector<scalar> y = F_.UyB.host();
        const std::vector<scalar> z = F_.UzB.host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }
    // outletMachNumberPressure's updateCoeffs at :287's p.correctBoundaryConditions() (outletMachNumberPressureFvPatch
    // ScalarField.C:142-242): p.oldTime()'s and U.oldTime()'s patch values (keepOutletMachOld), U's as the U solve's evaluate
    // left them, the registered rho's (psi_b*p_b of the step before, :288), and thermo.gamma()'s, Cp/(Cp - R) at T_b as the
    // last thermo.correct() left it (gasGamma). CONTROLS BRAE_CONTROL_OUTLET_MACH_FROZEN=1: the file's value held;
    // BRAE_CONTROL_OUTLET_MACH_UOLD_CURRENT=1: U's old level taken as its patch values now
    void updateOutletMach()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_OUTLET_MACH_FROZEN") != nullptr;
        static const bool uOldCurrent = std::getenv("BRAE_CONTROL_OUTLET_MACH_UOLD_CURRENT") != nullptr;
        if (cs_.ompP.empty() || frozen)
        {
            return;
        }
        const std::vector<vector> Ub = hostUb();
        if (ompUOld_.empty() || uOldCurrent)
        {
            ompUOld_ = Ub;
        }
        const std::vector<scalar> rho = F_.rhoB.host();
        const std::vector<scalar> Tb = F_.TB.host();
        std::vector<scalar> rv = dbP_.refValue.host();
        for (const Case::OmpPatch& e : cs_.ompP)
        {
            const std::size_t s = static_cast<std::size_t>(e.first);
            const std::size_t n = static_cast<std::size_t>(e.count);
            std::vector<scalar> gamma(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                gamma[i] = gasGamma(ompPOld_[s + i], Tb[s + i], cs_.gas);
            }
            const std::vector<scalar> pbNew = outletMachNumberPressure(
                e.c,
                "brae rhoCentralFoam: p patch '" + e.name + "': ",
                std::vector<scalar>(ompPOld_.begin() + s, ompPOld_.begin() + s + n),
                std::vector<vector>(Ub.begin() + s, Ub.begin() + s + n),
                std::vector<vector>(ompUOld_.begin() + s, ompUOld_.begin() + s + n),
                gamma,
                std::vector<scalar>(rho.begin() + s, rho.begin() + s + n),
                e.magSf);
            for (std::size_t i = 0; i < n; ++i)
            {
                rv[s + i] = pbNew[i];
            }
        }
        dbP_.refValue.copyFrom(rv);
        ompStepped_ = true;
    }
    // supersonicFreestream's updateCoeffs at :232's U.correctBoundaryConditions() (supersonicFreestreamFvPatchVectorField.C:
    // 155-285): the cells' U as :229-231 left them, p's, thermo:psi's and T's patch values as the step before left them.
    // The viscous U matrix's construction runs it again on the same cells and patch values, the same refValue and
    // valueFraction. CONTROL BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN=1: the constructor's refValue (the file's value) and
    // valueFraction 1 held
    void updateSupersonicFreestreamU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN") != nullptr;
        if (cs_.ssfU.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> Uc[3];
        const DeviceBuffer<scalar>* cellsU[3] = {&F_.Ux, &F_.Uy, &F_.Uz};
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(*cellsU[k], ssfCells_, gathered);
            Uc[k] = gathered.host();
        }
        const std::vector<scalar> pB = F_.pB.host();
        const std::vector<scalar> psiB = F_.psiB.host();
        const std::vector<scalar> TB = F_.TB.host();
        std::vector<scalar> ref[3];
        std::vector<scalar> vfk[3];
        for (int k = 0; k < 3; ++k)
        {
            ref[k] = dbU_.comp[k].refValue.host();
            vfk[k] = dbU_.comp[k].valueFraction.host();
        }
        std::size_t cellOff = 0;
        for (const Case::SsfPatch& e : cs_.ssfU)
        {
            const std::size_t s = static_cast<std::size_t>(e.first);
            const std::size_t n = static_cast<std::size_t>(e.count);
            std::vector<vector> U(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                U[i] = vector{Uc[0][cellOff + i], Uc[1][cellOff + i], Uc[2][cellOff + i]};
            }
            cellOff += n;
            std::vector<vector> Up;
            std::vector<scalar> vf;
            supersonicFreestream(e.c,
                                 "brae rhoCentralFoam: U patch '" + e.name + "': ",
                                 U,
                                 e.nf,
                                 std::vector<scalar>(pB.begin() + s, pB.begin() + s + n),
                                 std::vector<scalar>(psiB.begin() + s, psiB.begin() + s + n),
                                 std::vector<scalar>(TB.begin() + s, TB.begin() + s + n),
                                 Up,
                                 vf);
            for (std::size_t i = 0; i < n; ++i)
            {
                ref[0][s + i] = Up[i].x;
                ref[1][s + i] = Up[i].y;
                ref[2][s + i] = Up[i].z;
                for (int k = 0; k < 3; ++k)
                {
                    vfk[k][s + i] = vf[i];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(ref[k]);
            dbU_.comp[k].valueFraction.copyFrom(vfk[k]);
        }
    }
    // fanPressure's updateCoeffs at :287's p.correctBoundaryConditions() (fanPressureFvPatchScalarField.C:148-220): the
    // patch's volumetric flow rate dir*gSum(phi_b/rho_b) on rhoCentralFoam's mass flux phi (:195) and the registered rho's
    // patch values (psi_b*p_b of the step before, :288), then totalPressure on p0 - dir*fanCurve(max(Q, 0)); the curve a
    // table, linear between its points and clamped outside them (Function1's default outOfBounds). The shared control
    // BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED=1, read here: p0 never shifted, totalPressure at the file's p0
    void updateFanPressure()
    {
        static const bool unshifted = std::getenv("BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED") != nullptr;
        if (cs_.tpFans.empty() || unshifted)
        {
            return;
        }
        const int np = static_cast<int>(cs_.tpFans.size());
        if (fanStart_.size() != static_cast<std::size_t>(np))
        {
            std::vector<label> st;
            std::vector<label> ct;
            std::vector<label> slots;
            for (const Case::TpFan& f : cs_.tpFans)
            {
                st.push_back(f.bndStart);
                ct.push_back(f.count);
                for (label i = 0; i < f.count; ++i)
                {
                    slots.push_back(f.first + i);
                }
            }
            fanStart_.copyFrom(st);
            fanCount_.copyFrom(ct);
            fanSlots_.copyFrom(slots);
            fanQ_.resize(static_cast<std::size_t>(np));
        }
        fanFlowRateKernel<<<blocksFor(np), kTPB>>>(
            np,
            fanStart_.data(),
            fanCount_.data(),
            X_.phiB.data(),
            F_.rhoB.data(),
            fanQ_.data());
        cudaCheck(cudaGetLastError(), "fanPressure flow rate");
        const std::vector<scalar> q = fanQ_.host();
        std::vector<scalar> p0;
        for (std::size_t k = 0; k < cs_.tpFans.size(); ++k)
        {
            const Case::TpFan& f = cs_.tpFans[k];
            // nonDimensional (fanPressureFvPatchScalarField.C:184-212): the rate scaled before the curve, the rise after
            // it, rpm and dm at this time (FanNonDimensional), unit VTP
            scalar volFlowRate = f.dir*q[k];
            scalar rpm = 0;
            scalar meanDiam = 0;
            const bool scaled = f.nonDimensional && !FanNonDimensional::unscaled();
            if (scaled)
            {
                rpm = f.nd.rpm.value(time_);
                meanDiam = f.nd.dm.value(time_);
                volFlowRate = 120.0*volFlowRate/FanNonDimensional::stabilised(rpm, meanDiam);
            }
            scalar pdFan = f.curve.value(std::max(volFlowRate, scalar(0)));
            if (scaled)
            {
                pdFan = FanNonDimensional::rise(pdFan, rpm, meanDiam);
            }
            for (label i = 0; i < f.count; ++i)
            {
                p0.push_back(cs_.tpP0[static_cast<std::size_t>(f.first + i)] - f.dir*pdFan);
            }
        }
        fanP0_.copyFrom(p0);
        const int n = static_cast<int>(p0.size());
        scatterValuesKernel<<<blocksFor(n), kTPB>>>(
            n,
            fanSlots_.data(),
            fanP0_.data(),
            tpP0_.data());
        cudaCheck(cudaGetLastError(), "fanPressure p0");
    }

    // U11 on the total pressures: uniformTotalPressure's p0 at this time into tpP0_ (uniformTotalPressureFvPatchScalar
    // Field.C:151), and rotatingTotalPressure's Up = U_b + om ^ (Cf - axisHat*(axisHat & Cf)) into upB_ (rotatingTotal
    // PressureFvPatchScalarField.C:101-122); false when no face rotates, and the kernels read U's patch values as before.
    // CONTROLS BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN=1: p0 at its file value; BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_
    // NO_ROTATION=1: U_b alone
    bool updateTotalPressureFamily()
    {
        static const bool p0Frozen = std::getenv("BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN") != nullptr;
        static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION") != nullptr;
        if (!cs_.tpTimed.empty() && !p0Frozen)
        {
            std::vector<scalar> p0 = cs_.tpP0;
            for (const Case::TpTimed& e : cs_.tpTimed)
            {
                const scalar v = e.p0.value(time_);
                for (label i = 0; i < e.count; ++i)
                {
                    p0[static_cast<std::size_t>(e.first + i)] = v;
                }
            }
            tpP0_.copyFrom(p0);
        }
        updateFanPressure();
        // a patch naming `U rhoU` reads the registered rhoU's patch values (totalPressureFvPatchScalarField.C:233),
        // which rhoCentralFoam keeps at rho_b*U_b: set after U's boundary update (rhoCentralFoam.C:232-233) and again by
        // `rhoU = rho*U` after the viscous solve (:243), rho's patch values untouched until after p's update (:288). Formed here
        // on the device, U's elsewhere; rotatingTotalPressure adds its rotation to it below (rotatingTotalPressureFvPatch
        // ScalarField.C:115-121). CONTROL BRAE_CONTROL_TOTAL_PRESSURE_U_NAME_IGNORED=1: U read, the name dropped
        static const bool uNameIgnored = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_U_NAME_IGNORED") != nullptr;
        const bool rhoU = tpRhoUAny_ && !uNameIgnored;
        if (rhoU)
        {
            const std::size_t nB = F_.UxB.size();
            DeviceBuffer<scalar>* up[3] = {&upB_[0], &upB_[1], &upB_[2]};
            const DeviceBuffer<scalar>* ub[3] = {&F_.UxB, &F_.UyB, &F_.UzB};
            for (int c = 0; c < 3; ++c)
            {
                up[c]->resize(nB);
                cudaCheck(cudaMemcpy(up[c]->data(), ub[c]->data(), nB*sizeof(scalar), cudaMemcpyDeviceToDevice),
                          "totalPressure U_b");
            }
            const int n = static_cast<int>(cs_.tpFaces.size());
            totalPressureRhoUKernel<<<blocksFor(n), kTPB>>>(
                n,
                tpFaces_.data(),
                tpRhoU_.data(),
                F_.rhoB.data(),
                upB_[0].data(),
                upB_[1].data(),
                upB_[2].data());
            cudaCheck(cudaGetLastError(), "totalPressure, U rhoU");
        }
        if (cs_.tpRotating.empty() || noRotation)
        {
            return rhoU;
        }
        std::vector<label> faces;
        std::vector<scalar> rx;
        std::vector<scalar> ry;
        std::vector<scalar> rz;
        for (const Case::TpRotating& e : cs_.tpRotating)
        {
            const std::vector<vector> rot = RotatingTotalPressurePatchField::rotationVelocity(
                e.Cf,
                static_cast<label>(e.Cf.size()),
                e.omega.value(time_));
            for (std::size_t i = 0; i < rot.size(); ++i)
            {
                faces.push_back(cs_.tpFaces[static_cast<std::size_t>(e.first) + i]);
                rx.push_back(rot[i].x);
                ry.push_back(rot[i].y);
                rz.push_back(rot[i].z);
            }
        }
        const std::size_t nB = F_.UxB.size();
        DeviceBuffer<scalar>* up[3] = {&upB_[0], &upB_[1], &upB_[2]};
        const DeviceBuffer<scalar>* ub[3] = {&F_.UxB, &F_.UyB, &F_.UzB};
        for (int c = 0; c < 3 && !rhoU; ++c)
        {
            up[c]->resize(nB);
            cudaCheck(cudaMemcpy(up[c]->data(), ub[c]->data(), nB*sizeof(scalar), cudaMemcpyDeviceToDevice),
                      "rotatingTotalPressure U_b");
        }
        rotFaces_.copyFrom(faces);
        rotX_.copyFrom(rx);
        rotY_.copyFrom(ry);
        rotZ_.copyFrom(rz);
        const int n = static_cast<int>(faces.size());
        addRotationKernel<<<blocksFor(n), kTPB>>>(
            n,
            rotFaces_.data(),
            rotX_.data(),
            rotY_.data(),
            rotZ_.data(),
            upB_[0].data(),
            upB_[1].data(),
            upB_[2].data());
        cudaCheck(cudaGetLastError(), "rotatingTotalPressure");
        return true;
    }
    void updatePressureBoundaries(scalar deltaT)
    {
        if (!cs_.tpFaces.empty())
        {
            const bool head = (control_ != controlNoDynamicHead);
            const bool rotating = updateTotalPressureFamily();
            const DeviceBuffer<scalar>& upX = head ? (rotating ? upB_[0] : F_.UxB) : zeroB_;
            const DeviceBuffer<scalar>& upY = head ? (rotating ? upB_[1] : F_.UyB) : zeroB_;
            const DeviceBuffer<scalar>& upZ = head ? (rotating ? upB_[2] : F_.UzB) : zeroB_;
            deviceUpdateTotalPressurePsi(dbP_, tpFaces_, tpP0_, tpGamma_, nozzlePhi(), upX, upY, upZ, F_.psiB);
            if (tpRhoAny_)   // the rho form's faces (milestone K), on rho's patch values as they stand
            {
                const int n = static_cast<int>(cs_.tpFaces.size());
                totalPressureRhoKernel<<<blocksFor(n), kTPB>>>(n, tpFaces_.data(), tpRho_.data(), tpP0_.data(),
                                                               nozzlePhi().data(), upX.data(), upY.data(), upZ.data(),
                                                               F_.rhoB.data(), dbP_.refValue.data());
                cudaCheck(cudaGetLastError(), "totalPressure, rho form");
            }
        }
        // CONTROL BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT=1: valueFraction 0 on the family's faces, zeroGradient (the rows'
        // wrong form), under the variable pimpleFoam's and interFoam's advective patches read
        static const bool advZeroGradient = std::getenv("BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT") != nullptr;
        if (!cs_.wtFaces.empty())
            deviceUpdateWaveTransmissive(dbP_, wtFaces_, wtFieldInf_, wtLInf_, wtGamma_, wtKind_, wtSpeed_, pBold_,
                                         X_.phiB, F_.rhoB, F_.psiB, deltaT, control_ != controlWaveVolumeFlux,
                                         advZeroGradient);
        updatePressureFamilyState(deltaT);
        updateOutletMach();
        // uniformDensityHydrostaticPressure: its formula from the first update on, the file's value standing until then
        if (!cs_.uhFaces.empty())
        {
            const int n = static_cast<int>(cs_.uhFaces.size());
            scatterValuesKernel<<<blocksFor(n), kTPB>>>(
                n,
                uhFaces_.data(),
                uhValue_.data(),
                dbP_.refValue.data());
            cudaCheck(cudaGetLastError(), "uniformDensityHydrostaticPressure");
        }
        // the coded and expression p patches' evaluate in :287's p.correctBoundaryConditions(): their updateCoeffs
        // where not updated(), then the value (fvPatchField.C:336-345)
        codedEvaluate(false);
        evaluateExpressions();
    }

    // the freestream family's valueFraction (deviceUpdateMixedFreestream, the shared update): which 1 freestreamVelocity
    // on U, 2 freestreamPressure on p; Up the patch velocity as the boundary buffers hold it now
    void updateFreestream(int which)
    {
        deviceUpdateMixedFreestream(
            dbU_,
            dbP_,
            X_.phiB,
            F_.Ux,
            F_.Uy,
            F_.Uz,
            nullptr,
            which,
            &F_.UxB,
            &F_.UyB,
            &F_.UzB);
    }

    // flowRateInletVelocity (the volumetric form): OpenFOAM keeps the file's `value` until the first updateCoeffs, which
    // U.correctBoundaryConditions() at :232 runs, and then sets -n*Q/gSum(magSf) (flowRateInletVelocity
    // FvPatchVectorField.C:195-196, through :208-210 updateValues(one{})); with a constant rate on a static mesh (the
    // others refused, rhoCentralControls.cu) every later update gives the same value. The host patch field's
    // updateFromDensity is that arithmetic; its values become the faces' refValue.
    void applyFlowRateInlets()
    {
        const Case& cs = cs_;
        std::vector<scalar> ref[3];
        for (int c = 0; c < 3; ++c) ref[c] = dbU_.comp[c].refValue.host();
        label k0 = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            if (cs.coupledPatch(pi)) continue;   // no flat face (Case::pCoupled)
            fvPatchField<vector>& b = *pf_->U.boundary[pi];
            const label n = cs.patches[pi].size;
            if (b.isFlowRateInlet() && !b.flowRateIsMass())
            {
                b.updateFromDensity(std::vector<scalar>{});
                const std::vector<vector> v = b.value();
                for (label i = 0; i < n; ++i)
                {
                    ref[0][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].x;
                    ref[1][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].y;
                    ref[2][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].z;
                }
            }
            k0 += n;
        }
        for (int c = 0; c < 3; ++c) dbU_.comp[c].refValue.copyFrom(ref[c]);
        frDone_ = true;
    }

    // U's conditions whose updateCoeffs read rhoCentralFoam's mass flux phi (:195), the registered rho's patch values or
    // U's cells (rhoCentralControls.cu, isFluxDrivenU), and the flow-rate inlet's mass form, on the flat boundary layout:
    // the arrays DeviceSimpleSolver builds for the same classes (device_simple_foam.cu), for the same shared updates
    void setupFluxDrivenU(const PatchFields& pf)
    {
        const Case& cs = cs_;
        const std::vector<FvPatch>& fvp = cs.patches;
        std::vector<label> pfKind;
        std::vector<label> psMask;
        std::vector<label> swMask;
        std::vector<label> slipFaces;
        std::vector<scalar> nk[3];
        std::vector<scalar> dk[3];
        std::vector<scalar> tk[3];
        std::vector<scalar> wk[3];
        std::vector<label> uStart;
        std::vector<label> uCount;
        std::vector<label> frmStart;
        std::vector<label> frmCount;
        std::vector<scalar> frmRate;
        std::vector<label> spStart;
        std::vector<label> spCount;
        std::vector<scalar> spSign;
        std::vector<scalar> spRate;
        std::vector<label> spMass;
        std::vector<scalar> spRhoFallback;
        std::vector<label> spInStart;
        std::vector<label> spInCount;
        std::vector<label> offsetOf(fvp.size(), 0);
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            offsetOf[pi] = off;
            if (cs_.coupledPatch(pi)) continue;   // no flat face (Case::pCoupled)
            off += fvp[pi].size;
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (cs_.coupledPatch(pi)) continue;
            const fvPatchField<vector>* b = pf.U.boundary[pi].get();
            const label n = fvp[pi].size;
            const auto* pfv = dynamic_cast<const PressureFluxVelocityPatchField*>(b);
            const auto* ps = dynamic_cast<const PressureInletOutletParSlipVelocityPatchField*>(b);
            const auto* gi = dynamic_cast<const GeometricInletVelocityPatchField*>(b);
            const auto* sp = dynamic_cast<const ScaledProfileVelocityPatchField*>(b);
            const bool swirl = gi && gi->kind() == GeometricInletKind::SwirlFlowRate;
            const bool slip = b->slipFractionPtr() && b->slipReferencePtr() && b->slipNormalSpeedPtr() && b->isSymmetry();
            std::vector<vector> tang;
            std::vector<vector> normal;
            if (swirl)
            {
                gi->swirlFlowRateTerms(tang, normal);
            }
            for (label i = 0; i < n; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(i);
                pfKind.push_back(pfv ? static_cast<label>(pfv->kind()) : 0);
                psMask.push_back(ps ? 2 : 0);
                swMask.push_back(swirl ? 1 : 0);
                const vector nf = fvp[pi].nf[f];
                const vector d = (pfv && !pfv->direction().empty()) ? pfv->direction()[f] : vector{0, 0, 0};
                const vector t = swirl ? tang[f] : vector{0, 0, 0};
                const vector w = swirl ? normal[f] : vector{0, 0, 0};
                const scalar nv[3] = {nf.x, nf.y, nf.z};
                const scalar dv[3] = {d.x, d.y, d.z};
                const scalar tv[3] = {t.x, t.y, t.z};
                const scalar wv[3] = {w.x, w.y, w.z};
                for (int c = 0; c < 3; ++c)
                {
                    nk[c].push_back(nv[c]);
                    dk[c].push_back(dv[c]);
                    tk[c].push_back(tv[c]);
                    wk[c].push_back(wv[c]);
                }
                if (slip)
                {
                    slipFaces.push_back(offsetOf[pi] + i);
                }
            }
            if (pfv && pfv->kind() == PressureFluxKind::InletUniform && n > 0)
            {
                uStart.push_back(offsetOf[pi]);
                uCount.push_back(n);
            }
            hasPfU_ = hasPfU_ || (pfv && n > 0);
            hasPsU_ = hasPsU_ || (ps && n > 0);
            hasSwU_ = hasSwU_ || (swirl && n > 0);
            // flowRateInletVelocity's mass form: its rate a constant (flowRateValue refuses any other by name)
            if (b->isFlowRateInlet() && b->flowRateIsMass() && n > 0)
            {
                frmStart.push_back(offsetOf[pi]);
                frmCount.push_back(n);
                frmRate.push_back(b->flowRateValue());
            }
            if (sp && n > 0)
            {
                label inStart = -1;
                label inCount = 0;
                if (sp->kind() == ScaledProfileKind::MatchedOutlet)
                {
                    std::size_t qi = fvp.size();
                    for (std::size_t q = 0; q < fvp.size(); ++q)
                    {
                        if (fvp[q].name == sp->inletPatch())
                        {
                            qi = q;
                        }
                    }
                    if (qi == fvp.size() || fvp[qi].type == "empty")
                    {
                        throw std::runtime_error("brae rhoCentralFoam: matchedFlowRateOutletVelocity on patch "
                                                 + fvp[pi].name + " names inletPatch '" + sp->inletPatch() + "', which "
                                                 "is not a patch of this mesh (OpenFOAM stops on a missing one, "
                                                 "matchedFlowRateOutletVelocityFvPatchVectorField.C:196-204).");
                    }
                    // the rate is read off the inlet's patch values (.C:126-185), which the device boundary holds as
                    // refValue on a fixedValue face, or a mixed one of valueFraction 1, only
                    const int cat = pf.U.boundary[qi]->bcCategory();
                    const bool readable = cat == 1 || cat == 9
                                       || dynamic_cast<const ScaledProfileVelocityPatchField*>(pf.U.boundary[qi].get());
                    if (!readable)
                    {
                        throw std::runtime_error("brae rhoCentralFoam: matchedFlowRateOutletVelocity on patch "
                                                 + fvp[pi].name + " matches inletPatch '" + sp->inletPatch() + "', "
                                                 "whose condition keeps its value where this solver does not read it; "
                                                 "brae matches a fixedValue-family inlet only.");
                    }
                    inStart = offsetOf[qi];
                    inCount = fvp[qi].size;
                }
                spStart.push_back(offsetOf[pi]);
                spCount.push_back(n);
                spSign.push_back(sp->sign());
                spRate.push_back(sp->rate());
                spMass.push_back(sp->mass() ? 1 : 0);
                spRhoFallback.push_back(sp->rhoFallback());
                spInStart.push_back(inStart);
                spInCount.push_back(inCount);
            }
        }
        hasSpU_ = !spStart.empty();
        hasFrMassU_ = !frmStart.empty();
        hasSlipU_ = !slipFaces.empty();
        if (!(hasPfU_ || hasPsU_ || hasSwU_ || hasSpU_ || hasFrMassU_))
        {
            return;
        }
        for (int c = 0; c < 3; ++c)
        {
            fdN_[c].copyFrom(nk[c]);
        }
        if (hasPfU_)
        {
            pfKindU_.copyFrom(pfKind);
            for (int c = 0; c < 3; ++c)
            {
                pfDir_[c].copyFrom(dk[c]);
            }
            pfUniformStart_.copyFrom(uStart);
            pfUniformCount_.copyFrom(uCount);
        }
        if (hasPsU_)
        {
            psMaskU_.copyFrom(psMask);
        }
        if (hasSwU_)
        {
            swMaskU_.copyFrom(swMask);
            for (int c = 0; c < 3; ++c)
            {
                swTang_[c].copyFrom(tk[c]);
                swNormal_[c].copyFrom(wk[c]);
            }
        }
        if (hasFrMassU_)
        {
            frmStart_.copyFrom(frmStart);
            frmCount_.copyFrom(frmCount);
            frmRate_.copyFrom(frmRate);
        }
        if (hasSpU_)
        {
            spStart_.copyFrom(spStart);
            spCount_.copyFrom(spCount);
            spSign_.copyFrom(spSign);
            spRate_.copyFrom(spRate);
            spMass_.copyFrom(spMass);
            spRhoFallback_.copyFrom(spRhoFallback);
            spInStart_.copyFrom(spInStart);
            spInCount_.copyFrom(spInCount);
        }
    }

    // The updateCoeffs of U's flux-driven conditions inside :232's U.correctBoundaryConditions(), each on rhoCentralFoam's
    // mass flux phi (:195), the registered rho's patch values -- psi_b*p_b of the step before (:288; nothing between :224
    // and :232 assigns them) -- and U's cells as :229-231 left them:
    //   pressureInletVelocity and its family  n*phi/(rho_b magSf), inletDir*phi/(rho_b (n & inletDir) magSf), valueFraction 1
    //                   or neg(phi), pressureInletUniformVelocity's patch mean (pressureInletVelocityFvPatchVectorField.C:
    //                   112-127, pressureDirectedInletVelocity...C:144-158, pressureDirectedInletOutletVelocity...C:155-182,
    //                   pressureNormalInletOutletVelocity...C:124-149, pressureInletUniformVelocity...C:94-104)
    //   pressureInletOutletParSlipVelocity    (I - n n) & U_c + n*phi/(rho_b magSf), valueFraction neg(phi) (.C:117-156)
    //   the flow-rate outlets and the extrapolated inlet  the cells' profile scaled or shifted to the rate, a mass rate
    //                   weighted by rho_b (flowRateOutletVelocityFvPatchVectorField.C:144-222, matchedFlowRateOutlet
    //                   Velocity...C:126-235, flowRateInletVelocity...C:153-191), the matched outlets after the others
    //   flowRateInletVelocity's mass form     -flowRate/gSum(rho_b magSf) n (.C:194-195, :215-220)
    //   swirlFlowRateInletVelocity            (axis ^ omega (Cf - origin)) + n avgU/rho_b, avgU = -flowRate/gSum(magSf)
    //                   (swirlFlowRateInletVelocityFvPatchVectorField.C:145-198): the mass branch, phi being a mass flux
    // The U matrix's construction updates them again (fvMatrix's constructor, psi.boundaryFieldRef().updateCoeffs()) on the
    // same phi, rho_b and cells, which gives the same values: not repeated. On a patch face rhoCentralFoam's phi is
    // rho_b (U_b & Sf) (both directed states are the patch value), so pressureInletVelocity's update returns U_b's normal
    // part: with the update frozen its row stays at 2.4e-13 (the file's value is normal), where the directed, uniform and
    // inlet-outlet forms move (3.4e-01, 2.0e-01, 1.2e-01, 3.1e-01; Arrhenius 6792650). The geometric inlets
    // (cylindricalInletVelocity, swirlInletVelocity) are the factory's constant formed values from :232 on (rhoCentralCreateFields_cpp.cu holds the
    // file's value until then). Each control is the shared update's own, read here where this solver runs it:
    // BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN=1, BRAE_CONTROL_PARSLIP_NO_TANGENTIAL=1, BRAE_CONTROL_SCALED_PROFILE_U_FROZEN=1,
    // BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC=1, and BRAE_CONTROL_RCF_FLOW_RATE_MASS_AS_VOLUMETRIC=1 (the mass inlet's rate
    // divided by gSum(magSf), the volumetric form's divisor). Its value is formed at every :232: on the row fixture rho_b
    // at the inlet does not move (p and T fixed there), so a value formed once and held measured the same (Arrhenius
    // 6792650, 7.1e-14), and the per-step update is OpenFOAM's order, not a witnessed difference there
    void updateFluxDrivenU()
    {
        static const bool pfFrozen = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN") != nullptr;
        static const bool noTangential = std::getenv("BRAE_CONTROL_PARSLIP_NO_TANGENTIAL") != nullptr;
        static const bool spFrozen = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_FROZEN") != nullptr;
        static const bool swVolumetric = std::getenv("BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC") != nullptr;
        static const bool frMassVolumetric = std::getenv("BRAE_CONTROL_RCF_FLOW_RATE_MASS_AS_VOLUMETRIC") != nullptr;
        // the mass flow-rate inlets first: a matched outlet reads its inlet's patch values as they stand
        // (matchedFlowRateOutletVelocityFvPatchVectorField.C:126-185)
        if (hasFrMassU_)
        {
            const int np = static_cast<int>(frmStart_.size());
            flowRateMassKernel<<<blocksFor(np), kTPB>>>(
                np,
                frMassVolumetric ? 1 : 0,
                frmStart_.data(),
                frmCount_.data(),
                frmRate_.data(),
                F_.rhoB.data(),
                dbU_.comp[0].magSf.data(),
                dbU_.nx.data(),
                dbU_.ny.data(),
                dbU_.nz.data(),
                dbU_.comp[0].refValue.data(),
                dbU_.comp[1].refValue.data(),
                dbU_.comp[2].refValue.data());
            cudaCheck(cudaGetLastError(), "flowRateInletVelocity (mass)");
        }
        if (hasPfU_ && !pfFrozen)
        {
            deviceUpdatePressureFluxVelocity(
                dbU_,
                pfKindU_,
                fdN_,
                pfDir_,
                X_.phiB,
                &F_.rhoB,
                pfUniformStart_,
                pfUniformCount_);
        }
        if (hasPsU_)
        {
            if (!noTangential)
            {
                deviceGatherPatchInternal(dbU_.comp[0], F_.Ux, psCells_[0]);
                deviceGatherPatchInternal(dbU_.comp[1], F_.Uy, psCells_[1]);
                deviceGatherPatchInternal(dbU_.comp[2], F_.Uz, psCells_[2]);
            }
            deviceUpdateParSlipPiov(
                dbU_,
                psMaskU_,
                fdN_[0],
                fdN_[1],
                fdN_[2],
                X_.phiB,
                &F_.rhoB,
                noTangential ? nullptr : psCells_);
        }
        if (hasSpU_ && !spFrozen)
        {
            deviceUpdateScaledProfileVelocity(
                dbU_,
                spStart_,
                spCount_,
                spSign_,
                spRate_,
                spMass_,
                spRhoFallback_,
                spInStart_,
                spInCount_,
                fdN_,
                F_.Ux,
                F_.Uy,
                F_.Uz,
                &F_.rhoB);
        }
        if (hasSwU_ && !swVolumetric)
        {
            deviceSetRefValuesOverRho(dbU_, swMaskU_, swTang_, swNormal_, F_.rhoB);
        }
    }

    // fixedShearStress, fluxCorrectedVelocity and pressurePIDControlInletVelocity on U (rhoCentralControls.cu,
    // isGenericUpdateU), on the flat boundary layout: each patch's faces and what its update reads, and the PID
    // controller's state as its dictionary constructor leaves it (pressurePIDControlInletVelocityFvPatchVectorField.C:
    // 125-150): Q the flux of the value read, error and errorIntegral read (BRAE_CONTROL_PID_RESTART_STATE_UNREAD=1 in the
    // factory: left at zero), the old ones zero, the time index the construction's. A PID zone face on the boundary is
    // refused by name: faceZoneAverage takes it from the patch values of a master face (...Templates.C:58-66), which this
    // port does not form. fluxCorrectedVelocity's faces keep their value in the boundary's stored slot (ioStored, ioFresh
    // held set), seeded with the zeroGradient constructor's, the cells' (.C:68-78)
    void setupGenericU(const PatchFields& pf)
    {
        const Case& cs = cs_;
        const std::vector<FvPatch>& fvp = cs.patches;
        std::vector<label> fcFaces;
        std::vector<label> zoneCells;
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const fvPatchField<vector>* b = pf.U.boundary[pi].get();
            const label n = fvp[pi].size;
            const auto* fss = dynamic_cast<const FixedShearStressPatchField*>(b);
            const auto* fc = dynamic_cast<const FluxCorrectedVelocityPatchField*>(b);
            const auto* pid = dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(b);
            for (label i = 0; i < n; ++i)
            {
                fcFaces.push_back(fc ? 1 : 0);
            }
            hasFcU_ = hasFcU_ || (fc && n > 0);
            if (fss && n > 0)
            {
                FssPatch e;
                e.name = fvp[pi].name;
                e.start = off;
                e.count = n;
                e.tau0 = fss->tau0();
                fssU_.push_back(e);
            }
            if (pid && n > 0)
            {
                const std::string who = "brae rhoCentralFoam: U patch '" + fvp[pi].name
                                      + "' (pressurePIDControlInletVelocity): ";
                PidPatch e;
                e.name = fvp[pi].name;
                e.start = off;
                e.count = n;
                e.c = pid->controls();
                const std::vector<vector>& v = pid->value();
                scalar q = 0;
                for (label i = 0; i < n; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(fvp[pi].start + i);
                    const vector sf = cs.g.Sf()[f];
                    e.nf.push_back(fvp[pi].nf[static_cast<std::size_t>(i)]);
                    e.Sf.push_back(sf);
                    e.magSf.push_back(cs.g.magSf()[f]);
                    const vector& u = v[static_cast<std::size_t>(i)];
                    q += u.x*sf.x + u.y*sf.y + u.z*sf.z;
                }
                e.Q = -q;
                e.error = e.c.error;
                e.errorIntegral = e.c.errorIntegral;
                e.timeIndex = pfIndex_;
                const auto zone = [&](
                    const std::vector<label>& labels,
                    const std::string& zoneName) -> std::vector<PidZoneFace>
                {
                    std::vector<PidZoneFace> out;
                    for (const label f : labels)
                    {
                        if (f < 0 || f >= cs.m.nFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' names face " + std::to_string(f)
                                                     + ", which the mesh does not have.");
                        }
                        if (f >= cs.m.nInternalFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' holds boundary face "
                                                     + std::to_string(f) + "; brae averages a zone's internal faces "
                                                     "only.");
                        }
                        const std::size_t q = static_cast<std::size_t>(f);
                        PidZoneFace z;
                        z.own = static_cast<label>(zoneCells.size());
                        zoneCells.push_back(cs.m.owner()[q]);
                        z.nei = static_cast<label>(zoneCells.size());
                        zoneCells.push_back(cs.m.neighbour()[q]);
                        z.w = cs.g.weights()[q];
                        z.da = cs.g.magSf()[q];
                        z.cf = cs.g.Cf()[q];
                        out.push_back(z);
                    }
                    return out;
                };
                e.up = zone(e.c.upstreamFaces, e.c.upstream);
                e.down = zone(e.c.downstreamFaces, e.c.downstream);
                pidU_.push_back(std::move(e));
            }
            off += n;
        }
        if (!pidU_.empty())
        {
            pidCells_.copyFrom(zoneCells);
        }
        if (!fssU_.empty())
        {
            fssDeltaCoeffs_ = dbU_.comp[0].deltaCoeffs.host();
        }
        if (!hasFcU_)
        {
            return;
        }
        fcMaskU_.copyFrom(fcFaces);
        const DeviceBuffer<scalar>* start[3] = {&F_.UxB, &F_.UyB, &F_.UzB};
        for (int k = 0; k < 3; ++k)
        {
            DeviceBoundary& db = dbU_.comp[k];
            const std::size_t nb = static_cast<std::size_t>(db.n);
            if (fcFaces.size() != nb || db.ioStored.size() != nb || db.ioFresh.size() != nb)
            {
                throw std::runtime_error("brae rhoCentralFoam: a fluxCorrectedVelocity U patch does not span U's device "
                                         "boundary.");
            }
            std::vector<scalar> st = db.ioStored.host();
            std::vector<label> fr = db.ioFresh.host();
            const std::vector<scalar> v = start[k]->host();
            for (std::size_t i = 0; i < nb; ++i)
            {
                if (!fcFaces[i])
                {
                    continue;
                }
                if (fr[i])
                {
                    throw std::runtime_error("brae rhoCentralFoam: a fluxCorrectedVelocity U face already holds a stored "
                                             "value.");
                }
                st[i] = v[i];
                fr[i] = 1;
            }
            db.ioStored.copyFrom(st);
            db.ioFresh.copyFrom(fr);
        }
    }

    // fluxCorrectedVelocity's evaluate on U (fluxCorrectedVelocityFvPatchVectorField.C:94-121), from U's cells as they
    // stand, :195's mass flux phi and the registered rho's patch values, psi_b*p_b of :288 (nothing between assigns them):
    // at :232's U.correctBoundaryConditions() and at the viscous solve's (fvMatrix::solve), before each evaluate of U's
    // boundary. Its updateCoeffs is zeroGradient's, a no-op, and its snGrad and matrix coefficients are zeroGradient's
    // (the faces' bcType 0). CONTROL BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT=1: zeroGradient's value alone, the normal
    // component left the cells' (the rows' wrong form)
    void evaluateFluxCorrectedU()
    {
        if (!hasFcU_)
        {
            return;
        }
        static const bool zeroGradientOnly = std::getenv("BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT") != nullptr;
        const int n = dbU_.comp[0].n;
        fluxCorrectedVelocityKernel<<<blocksFor(n), kTPB>>>(
            n,
            fcMaskU_.data(),
            dbU_.comp[0].faceCell.data(),
            dbU_.nx.data(),
            dbU_.ny.data(),
            dbU_.nz.data(),
            dbU_.comp[0].magSf.data(),
            X_.phiB.data(),
            F_.rhoB.data(),
            F_.Ux.data(),
            F_.Uy.data(),
            F_.Uz.data(),
            zeroGradientOnly ? 1 : 0,
            dbU_.comp[0].ioStored.data(),
            dbU_.comp[1].ioStored.data(),
            dbU_.comp[2].ioStored.data());
        cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity U");
    }

    // fixedShearStress's updateCoeffs on U (fixedShearStressFvPatchVectorField.C:99-126): nuEff_b the compressible model's
    // nuEff(patchi), nut_b + mu_b/rho_b under RAS (RASModel.H:250-253) and mu_b/rho_b laminar (laminarModel.C:228-234,
    // CompressibleTurbulenceModel.H:127-131) -- mu_b the thermo's on T_b, nut_b the last correctNut's, rho_b :288's --
    // the cells as they stand, ry the patch's deltaCoeffs, and
    //     U_b = tauHat*(tauHat & (tau0*(1/(ry*nuEff)) + U_c)),   tauHat = tau0/(mag(tau0) + ROOTVSMALL)
    // into refValue (operator==, a fixedValue). CONTROL BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN=1: the patch held at its
    // construction's value, the cells' (the rows' control)
    void updateFixedShearStressU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN") != nullptr;
        if (fssU_.empty() || frozen)
        {
            return;
        }
        if (!vis_)
        {
            throw std::runtime_error("brae rhoCentralFoam: a fixedShearStress U patch on an inviscid case reached the "
                                     "device arm (rhoCentralControls.cu refuses it).");
        }
        std::vector<scalar> c[3];
        std::vector<scalar> rv[3];
        const DeviceBuffer<scalar>* cells[3] = {&F_.Ux, &F_.Uy, &F_.Uz};
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> pin;
            deviceGatherPatchInternal(dbU_.comp[k], *cells[k], pin);
            c[k] = pin.host();
            rv[k] = dbU_.comp[k].refValue.host();
        }
        vis_->laminarMu(F_, fssMuC_, fssMuB_);
        const std::vector<scalar> muB = fssMuB_.host();
        const std::vector<scalar> rhoB = F_.rhoB.host();
        std::vector<scalar> nutB;
        if (turb_)
        {
            nutB = turb_->nutB().host();
        }
        const scalar rootVSmall = 1.0e-150;   // ROOTVSMALL, double precision
        for (const FssPatch& e : fssU_)
        {
            const vector tau0 = e.tau0;
            const scalar magTau0 = std::sqrt(tau0.x*tau0.x + tau0.y*tau0.y + tau0.z*tau0.z);
            const scalar d = magTau0 + rootVSmall;
            const vector tauHat{tau0.x/d, tau0.y/d, tau0.z/d};
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                const scalar nu = muB[q]/rhoB[q];
                const scalar nuEff = turb_ ? nutB[q] + nu : nu;
                const scalar sc = 1.0/(fssDeltaCoeffs_[q]*nuEff);
                const vector t{tau0.x*sc + c[0][q], tau0.y*sc + c[1][q], tau0.z*sc + c[2][q]};
                const scalar th = tauHat.x*t.x + tauHat.y*t.y + tauHat.z*t.z;
                rv[0][q] = tauHat.x*th;
                rv[1][q] = tauHat.y*th;
                rv[2][q] = tauHat.z*th;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
    }

    // pressurePIDControlInletVelocity's updateCoeffs on U (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332),
    // with p's cells as they stand (:284's of the step before) and the registered rho's patch values:
    //   a new time index first rolls Q, error and errorIntegral into their old values (.C:228-234);
    //   rho = gSum(rho_b*magSf)/gSum(magSf), phi being a mass flux (.C:240-247);
    //   Q = -gSum(U_b & Sf) of the value before this update (.C:258-260);
    //   the zones' area and area-weighted centre and linearInterpolate(p), lambda*(p_P - p_N) + p_N (...Templates.C:34-75,
    //   surfaceInterpolationScheme.C), whence L, L/A and the measured drop (.C:262-283);
    //   QTarget and QMeasured on the step's deltaT (.C:299-313, transient: rhoCentralFoam's ddt scheme is never
    //   steadyState), the errors (.C:316-318), and U_b = -nf*(QTarget + P*error + I*errorIntegral + D*errorDifferential)/A
    //   (.C:321-329), into refValue (operator==, a fixedValue).
    // CONTROL BRAE_CONTROL_PID_CONTROL_FROZEN=1: the patch held at its file value (the rows' wrong form)
    void updatePIDControlU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PID_CONTROL_FROZEN") != nullptr;
        if (pidU_.empty() || frozen)
        {
            return;
        }
        deviceGatherIndexed(F_.p, pidCells_, pidCellP_);
        const std::vector<scalar> pc = pidCellP_.host();
        const std::vector<scalar> rhoB = F_.rhoB.host();
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const scalar vSmall = 1.0e-300;   // VSMALL, double precision
        for (PidPatch& e : pidU_)
        {
            if (e.timeIndex != pfIndex_)
            {
                e.timeIndex = pfIndex_;
                e.oldQ = e.Q;
                e.oldError = e.error;
                e.oldErrorIntegral = e.errorIntegral;
            }
            scalar rhoSum = 0;
            scalar areaSum = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rhoSum += rhoB[f]*e.magSf[j];
                areaSum += e.magSf[j];
            }
            const scalar rho = rhoSum/areaSum;
            scalar patchA = 0;
            scalar q = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                patchA += e.magSf[j];
                q += rv[0][f]*e.Sf[j].x + rv[1][f]*e.Sf[j].y + rv[2][f]*e.Sf[j].z;
            }
            e.Q = -q;
            const auto average = [&](
                const std::vector<PidZoneFace>& zf,
                scalar& area,
                vector& xAvg,
                scalar& pAvg)
            {
                area = 0;
                xAvg = vector{0, 0, 0};
                pAvg = 0;
                for (const PidZoneFace& z : zf)
                {
                    const scalar pN = pc[static_cast<std::size_t>(z.nei)];
                    const scalar pf = z.w*(pc[static_cast<std::size_t>(z.own)] - pN) + pN;
                    area += z.da;
                    xAvg = vector{xAvg.x + z.da*z.cf.x, xAvg.y + z.da*z.cf.y, xAvg.z + z.da*z.cf.z};
                    pAvg += z.da*pf;
                }
                const scalar div = area + vSmall;
                xAvg = vector{xAvg.x/div, xAvg.y/div, xAvg.z/div};
                pAvg /= div;
            };
            scalar Aa = 0;
            scalar Ab = 0;
            vector xa{0, 0, 0};
            vector xb{0, 0, 0};
            scalar pa = 0;
            scalar pb = 0;
            average(e.up, Aa, xa, pa);
            average(e.down, Ab, xb, pb);
            const vector dx{xa.x - xb.x, xa.y - xb.y, xa.z - xb.z};
            const scalar L = std::sqrt(dx.x*dx.x + dx.y*dx.y + dx.z*dx.z);
            const scalar LbyALinear = L/(Aa - Ab)*std::log(Aa/Ab);
            const scalar LbyAStep = L/2*(1/Aa + 1/Ab);
            const scalar LbyA = (1 - e.c.shapeFactor)*LbyALinear + e.c.shapeFactor*LbyAStep;
            const scalar deltaP = pa - pb;
            const scalar a = (1/(Ab*Ab) - 1/(Aa*Aa))/(2*rho);
            const scalar b = LbyA/stepDeltaT_;
            const scalar cc = -LbyA/stepDeltaT_*e.oldQ;
            const scalar QTarget = (-b + std::sqrt(b*b - 4*a*(cc - e.c.deltaP)))/(2*a);
            const scalar QMeasured = (-b + std::sqrt(b*b - 4*a*(cc - deltaP)))/(2*a);
            e.error = QTarget - QMeasured;
            e.errorIntegral = e.oldErrorIntegral + 0.5*(e.error + e.oldError);
            const scalar errorDifferential = e.oldError - e.error;
            const scalar sv = QTarget + e.c.P*e.error + e.c.I*e.errorIntegral + e.c.D*errorDifferential;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rv[0][f] = (-e.nf[j].x*sv)/patchA;
                rv[1][f] = (-e.nf[j].y*sv)/patchA;
                rv[2][f] = (-e.nf[j].z*sv)/patchA;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
    }

    // fixedShearStress's tau and the PID controller's entries and state, which their write() emits before the value
    // (fixedShearStressFvPatchVectorField.C:129-134, pressurePIDControlInletVelocityFvPatchVectorField.C:351-367): a
    // restart's dictionary constructor reads error and errorIntegral back (.C:146-147)
    void genericUEntries(
        int precision,
        std::map<std::string, std::string>& out) const
    {
        const auto key = [](const std::string& k) -> std::string
        {
            std::string s = "        " + k;
            if (s.size() < 24)
            {
                s.resize(24, ' ');
            }
            else
            {
                s += ' ';
            }
            return s;
        };
        for (const FssPatch& e : fssU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("tau") << "(" << e.tau0.x << " " << e.tau0.y << " " << e.tau0.z << ");\n";
            out[e.name] += os.str();
        }
        for (const PidPatch& e : pidU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("deltaP") << e.c.deltaP << ";\n";
            os << key("upstream") << e.c.upstream << ";\n";
            os << key("downstream") << e.c.downstream << ";\n";
            os << key("shapeFactor") << e.c.shapeFactor << ";\n";
            if (e.c.pName != "p")
            {
                os << key("p") << e.c.pName << ";\n";
            }
            if (e.c.rhoName != "none")
            {
                os << key("rho") << e.c.rhoName << ";\n";
            }
            os << key("P") << e.c.P << ";\n";
            os << key("I") << e.c.I << ";\n";
            os << key("D") << e.c.D << ";\n";
            os << key("error") << e.error << ";\n";
            os << key("errorIntegral") << e.errorIntegral << ";\n";
            out[e.name] += os.str();
        }
        // ...and the opening baffles' entries with the open fraction the last update left
        // (activeBaffleVelocityFvPatchVectorField.C:292-302,
        // activePressureForceBaffleVelocityFvPatchVectorField.C:370-383), which a restart's dictionary constructor
        // reads back (.C:106, :104)
        for (const activeBaffle::Baffle& b : baffles_)
        {
            out[b.name] += activeBaffle::writeEntries(b, precision, key);
        }
    }

    // The opening baffles on U (active_baffle_velocity_cpp.cuh): each one's pair and its starting areas, the dictionary
    // constructor's p.Sf() and the pair's (activeBaffleVelocityFvPatchVectorField.C:96-105,
    // activePressureForceBaffleVelocityFvPatchVectorField.C:115-124) -- the mesh's areas as read, on a restart too,
    // which writes none -- the cells whose p its update reads, and its wall's first face on the flat boundary layout
    // (Case::bPatch; a coupled patch holds none, so a flat index is not a mesh face's offset). rhoCentralControls.cu
    // refuses what this does not carry (a moving mesh, LTS, RAS, a cyclicACMI, another p or T condition on the wall).
    void setupActiveBaffles(const PatchFields& pf)
    {
        const Case& cs = cs_;
        baffles_ = activeBaffle::collect(cs.patches, cs.g, pf.U, cs.pairs);
        if (baffles_.empty())
        {
            return;
        }
        std::vector<label> cells;
        for (const activeBaffle::Baffle& b : baffles_)
        {
            abSideStart_.push_back(cells.size());
            const std::vector<label> side = activeBaffle::sideCells(b, cs.patches);
            cells.insert(cells.end(), side.begin(), side.end());
            label first = 0;
            while (first < cs.nB && cs.bPatch[static_cast<std::size_t>(first)] != static_cast<int>(b.wall))
            {
                ++first;
            }
            const label n = cs.patches[static_cast<std::size_t>(b.wall)].size;
            if (first + n > cs.nB)
            {
                throw std::runtime_error("brae rhoCentralFoam: U patch '" + b.name + "' (" + b.type + "): its wall's "
                                         "faces are not among the flat boundary faces.");
            }
            abWallFlat_.push_back(first);
            std::printf("  %s on %s: the open fraction moved at :232 of each time step and the areas of the wall and "
                        "of the pair %s/%s split by it (the device geometry refreshed in place)\n",
                        b.type.c_str(),
                        b.name.c_str(),
                        cs.patches[static_cast<std::size_t>(b.cyclic)].name.c_str(),
                        cs.patches[static_cast<std::size_t>(b.nbr)].name.c_str());
        }
        abSideCells_.copyFrom(cells);
        abG_ = cs.g;
    }

    // p at the cells the baffles' updates read, as the step starts: the registered p, which :284-286 of the step before
    // set to rho/psi (the file's at the first step) and nothing changes before :232. The inviscid step's fused cell
    // update writes this step's p before it reaches :232, so the values are taken here
    void gatherBaffleP()
    {
        if (baffles_.empty())
        {
            return;
        }
        deviceGatherIndexed(F_.p, abSideCells_, abSideP_);
    }

    // The opening baffles' updateCoeffs, at :232's U.correctBoundaryConditions(): the first update of U's patches in a
    // step (rhoCentralFoam.C:101-221 read U's patch values and update none: the directed interpolates, fvc::grad(U)),
    // and once a time index (curTimeIndex_, activeBaffleVelocityFvPatchVectorField.C:222,
    // activePressureForceBaffleVelocityFvPatchVectorField.C:250). The fraction moves by the shared law
    // (activeBaffle::update) on the p gatherBaffleP took, and the areas of the wall and the pair are split by it into
    // the mesh's own (activeBaffleVelocityFvPatchVectorField.C:266-283: the wall through its polyPatch slice of
    // faceAreas, the pair through its fvPatch Sf, slices of the list fvMesh::Sf() is sliced from,
    // fvMeshGeometry.C:54-69, and each magSf set to mag(Sf)), so every later read of the mesh's Sf and magSf sees them.
    // This arm holds them in abG_ and refreshes them in place in
    //   the device mesh's Sf and magSf on the walls' faces: the central fluxes, the gradients, sigmaDotU's patch faces;
    //   U's, p's and T's boundary magSf, and U's normals, Sf/|Sf| of the new area (fvPatch::nf): the correctors'
    //   laplacian patch coefficients;
    //   the pair's Sf and magSf (refreshDeviceCyclicAreas): its fluxes, gradient terms, laplacian and sigmaDotU terms;
    //   Sf & tauMC and fvc::div(tauMC), which the viscous correctors formed at :221 and OpenFOAM forms at :241 and :252
    //   (ViscousCorrectors::areasChanged).
    // Read on the new areas in the step: the U corrector, sigmaDotU and the e corrector (viscous; inviscid, nothing:
    // its fluxes are formed and sigmaDotU is zero), then the next step's fluxes, gradients and Courant number. What
    // stays: the cell volumes and centres, the weights, delta coefficients and correction vectors (a static mesh never
    // recomputes them, and a rescale keeps each face's direction), and the correctors' internal-face laplacian (no
    // internal face moves). At the first step, and the first after a restart, the fluxes read the mesh's own areas, the
    // wall's and the pair's whole, as OpenFOAM's do.
    // CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN=1: the fraction held where it starts, the areas split by it
    // (the rows' wrong form, maxOpenFractionDelta 0). CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED=1: the fraction
    // moves and the areas stay the mesh's own.
    void updateActiveBaffles(scalar deltaT)
    {
        if (baffles_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN") != nullptr;
        static const bool unscaled = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED") != nullptr;
        const Case& cs = cs_;
        const std::vector<scalar> ps = abSideP_.host();
        bool moved = false;
        for (std::size_t k = 0; k < baffles_.size(); ++k)
        {
            const bool now = activeBaffle::update(baffles_[k],
                                                  abTimeIndex_,
                                                  deltaT,
                                                  ps.data() + abSideStart_[k],
                                                  cs.patches,
                                                  frozen);
            moved = moved || now;
        }
        if (!moved || unscaled)
        {
            return;
        }
        for (const activeBaffle::Baffle& b : baffles_)
        {
            activeBaffle::setAreas(b, cs.patches, abG_);
        }
        const auto put = [](
            DeviceBuffer<scalar>& d,
            std::size_t offset,
            const std::vector<scalar>& v)
        {
            if (v.empty()) return;
            if (offset + v.size() > d.size())
            {
                throw std::runtime_error("brae rhoCentralFoam: an opening baffle's areas fall outside a device array "
                                         "they refresh.");
            }
            cudaCheck(cudaMemcpy(d.data() + offset, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice),
                      "active baffle areas");
        };
        for (std::size_t k = 0; k < baffles_.size(); ++k)
        {
            const FvPatch& W = cs.patches[static_cast<std::size_t>(baffles_[k].wall)];
            const std::size_t n = static_cast<std::size_t>(W.size);
            std::vector<scalar> sx(n), sy(n), sz(n), ms(n), nx(n), ny(n), nz(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(W.start) + i;
                const vector sf = abG_.Sf()[f];
                const scalar mg = abG_.magSf()[f];
                sx[i] = sf.x;
                sy[i] = sf.y;
                sz[i] = sf.z;
                ms[i] = mg;
                // deviceBoundaryGeometry's normal, Sf/magSf by division (fvPatch::nf)
                nx[i] = mg > 0 ? sf.x/mg : 0.0;
                ny[i] = mg > 0 ? sf.y/mg : 0.0;
                nz[i] = mg > 0 ? sf.z/mg : 0.0;
            }
            const std::size_t bnd = static_cast<std::size_t>(abWallFlat_[k]);
            const std::size_t all = static_cast<std::size_t>(cs.nIF) + bnd;
            put(dm_.Sfx, all, sx);
            put(dm_.Sfy, all, sy);
            put(dm_.Sfz, all, sz);
            put(dm_.magSf, all, ms);
            for (int c = 0; c < 3; ++c)
            {
                put(dbU_.comp[c].magSf, bnd, ms);
            }
            put(dbU_.nx, bnd, nx);
            put(dbU_.ny, bnd, ny);
            put(dbU_.nz, bnd, nz);
            put(dbP_.magSf, bnd, ms);
            put(dbT_.magSf, bnd, ms);
        }
        if (cyc_.n)
        {
            refreshDeviceCyclicAreas(cyc_, cs.pairs, abG_, cs.patches);
        }
        if (vis_)
        {
            vis_->areasChanged();
        }
    }

    // partialSlip's and fixedNormalSlip's descriptor (the shared boundary's symMask-2 faces, transformSlipComponents) from
    // U's cells as they stand: their evaluate reads patchInternalField() at every call (partialSlipFvPatchField.C:160-184,
    // fixedNormalSlipFvPatchField.C:148-168), so the per-component blend is rebuilt before each deviceBCValue; the U
    // matrix's coefficients take the same refresh in solveU (deviceUpdateSymmetry there). The symmetry faces it also
    // touches take their value from transformPatchU after it. The shared control BRAE_CONTROL_SLIP_TRANSFORM_AS_SYMMETRY=1
    // (device_boundary.cuh) leaves the slip data off the device, so these faces update as symmetry
    void refreshSlipDescriptors()
    {
        if (!hasSlipU_) return;
        deviceUpdateSymmetry(dbU_, F_.Ux, F_.Uy, F_.Uz);
    }

    // the synthetic-turbulence inlets' updateCoeffs inside :232's U.correctBoundaryConditions(), the first update of U's
    // patches in a time index: each draws the index's value (turbulentDFSEMInletFvPatchVectorField.C:873-984,
    // turbulentDigitalFilterInletFvPatchField.C:376-403, turbulentInletFvPatchField.C:149-189) on the step's deltaT, and
    // the value becomes the faces' refValue (fixedValue faces, so the evaluate that follows sets U_b to it). The index is
    // setTime's (a new time is a new index). CONTROL BRAE_CONTROL_RCF_TURBULENT_INLET_ONCE=1: the first index throughout,
    // so each draws once and holds that value
    void applyTurbulentInlets()
    {
        static const bool once = std::getenv("BRAE_CONTROL_RCF_TURBULENT_INLET_ONCE") != nullptr;
        if (once && turbInletsDrawn_)
        {
            return;
        }
        turbInletsDrawn_ = true;
        const Case& cs = cs_;
        turbInlets_.update(pf_->U, pfIndex_, stepDeltaT_, cs.timeControls.adjustTimeStep);
        std::vector<scalar> ref[3];
        for (int c = 0; c < 3; ++c) ref[c] = dbU_.comp[c].refValue.host();
        label k0 = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            if (cs.coupledPatch(pi)) continue;   // no flat face (Case::pCoupled)
            const label n = cs.patches[pi].size;
            if (turbInlets_.draws(pi))
            {
                const std::vector<vector>& v = pf_->U.boundary[pi]->value();
                for (label i = 0; i < n; ++i)
                {
                    ref[0][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].x;
                    ref[1][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].y;
                    ref[2][static_cast<std::size_t>(k0 + i)] = v[static_cast<std::size_t>(i)].z;
                }
            }
            k0 += n;
        }
        for (int c = 0; c < 3; ++c) dbU_.comp[c].refValue.copyFrom(ref[c]);
    }

    // :195's phi decides every inletOutlet face of U, T and p before its evaluation (inletOutletFvPatchField::
    // updateCoeffs); the controls feed the switch another flux
    void switchInletOutlet()
    {
        const Case& cs = cs_;
        const int nB = cs.nB;
        // the mapped family's updateCoeffs inside :232's U.correctBoundaryConditions() (rhoCentralMappedBCs.cuh), first:
        // the internal-value pair writes U's cells there, which the updates of the patches after it read, and
        // mappedVelocityFlux writes phi on its faces, which T's and p's inletOutlet switch on below
        if (mapped_ && mapped_->onU())
        {
            mapped_->updateU(false, F_, X_.phiB, dbU_, time_);
        }
        if (cs.frU && !frDone_) applyFlowRateInlets();
        if (cs.turbulentInletU) applyTurbulentInlets();
        updateFluxDrivenU();
        // fixedShearStress's and the PID inlet's updateCoeffs inside :232's U.correctBoundaryConditions()
        updateFixedShearStressU();
        updatePIDControlU();
        // a held uniformFixedGradient's first updateCoeffs (above dbU_'s build)
        if (!heldGradFaces_.empty())
        {
            for (int c = 0; c < 3; ++c)
            {
                dbU_.comp[c].refGrad.copyFrom(heldGrad_[c]);
            }
            heldGradFaces_.clear();
        }
        // freestreamVelocity's updateCoeffs inside U.correctBoundaryConditions() at :232: Up is the patch's own value as
        // its last evaluate left it (freestreamVelocityFvPatchVectorField.C:104-106), held in the boundary buffers
        if (cs.fsU) updateFreestream(1);
        updateSupersonicFreestreamU();
        // pressureInletOutletVelocity (milestone K): U.correctBoundaryConditions() at :232 updates it on this step's phi
        // (directionMixed, valueFraction neg(phi)*(I - nn)), on the cells' U as the explicit update left it
        if (cs.piovU && control_ != controlMotionPiovStatic)
            deviceUpdatePressureInletOutletVelocity(dbU_, X_.phiB, F_.Ux, F_.Uy, F_.Uz, true);
        if (!cs.permFaces.empty())
        {
            updatePermeableAlphaVelocity();
        }
        if (!(cs.ioU || cs.ioP || cs.ioT)) return;
        const DeviceBuffer<scalar>* phiSwitch = &X_.phiB;
        const cudaStream_t q = cudaStreamPerThread;
        if (control_ == controlInletOutletInverted)
        {
            negateKernel<<<blocksFor(nB), kTPB>>>(nB, X_.phiB.data(), phiCtrl_.data());
            cudaCheck(cudaGetLastError(), "rhoCentral -phi");
            phiSwitch = &phiCtrl_;
        }
        else if (control_ == controlLaggedPhi)
        {
            if (!lagPrimed_)   // the first step has no step before: its own
                cudaCheck(cudaMemcpyAsync(phiCtrl_.data(), X_.phiB.data(), nB*sizeof(scalar),
                                          cudaMemcpyDeviceToDevice, q), "lagged phi");
            lagPrimed_ = true;
            phiSwitch = &phiCtrl_;
        }
        if (cs.ioU) deviceUpdateInletOutlet(dbU_, *phiSwitch);
        if (cs.ioT) deviceUpdateInletOutlet(dbT_, *phiSwitch);
        if (cs.ioP) deviceUpdateInletOutlet(dbP_, *phiSwitch);
        if (control_ == controlLaggedPhi)   // what the next step will switch on
            cudaCheck(cudaMemcpyAsync(phiCtrl_.data(), X_.phiB.data(), nB*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, q), "lagged phi");
    }

    // outletMappedUniformInletHeatAddition's updateCoeffs inside fixedEnergy's Tw.evaluate(): at :265 on the outlet's T_b
    // as the step before's last thermo.correct() left it, at the e matrix's construction as the first one (:266) did
    // (rhoCentralMappedBCs.cuh); its refValue on T's descriptor
    void updateHeatAddition()
    {
        if (!mapped_ || !mapped_->onT()) return;
        mapped_->updateT(F_, X_.phiB, dbT_, cs_.gas);
    }

    // permeableAlphaPressureInletOutletVelocity's updateCoeffs at :232 (permeableVelocityKernel)
    void updatePermeableAlphaVelocity()
    {
        static const bool rhoDropped = std::getenv("BRAE_CONTROL_PERMEABLE_RHO_DROPPED") != nullptr;
        const int n = static_cast<int>(cs_.permFaces.size());
        permeableVelocityKernel<<<blocksFor(n), kTPB>>>(n,
                                                        permFaces_.data(),
                                                        X_.phiB.data(),
                                                        F_.rhoB.data(),
                                                        dbU_.comp[0].magSf.data(),
                                                        dbU_.nx.data(),
                                                        dbU_.ny.data(),
                                                        dbU_.nz.data(),
                                                        rhoDropped ? 1 : 0,
                                                        dbU_.comp[0].valueFraction.data(),
                                                        dbU_.comp[1].valueFraction.data(),
                                                        dbU_.comp[2].valueFraction.data(),
                                                        dbU_.comp[0].refValue.data(),
                                                        dbU_.comp[1].refValue.data(),
                                                        dbU_.comp[2].refValue.data());
        cudaCheck(cudaGetLastError(), "rhoCentral permeableAlphaPressureInletOutletVelocity");
    }

    // U.correctBoundaryConditions(): the shared boundary's faces, then the transform faces from the cells
    // update: maxwellSlipU's updateCoeffs runs first (U.correctBoundaryConditions() at :232); after the U solve the
    // patch is updated() and only evaluates (milestone I)
    void evaluateU(bool update = false)
    {
        const int nB = cs_.nB;
        if (!nB) return;
        DeviceFields& F = F_;
        if (slip_ && slip_->maxwell())
        {
            if (update) slip_->updateMaxwell(F.T, F.TB, F.rhoB, F.psiB, vis_->tauB());
            slip_->emulate(dbU_, F.Ux, F.Uy, F.Uz);
        }
        refreshSlipDescriptors();
        evaluateFluxCorrectedU();
        deviceBCValue(dbU_.comp[0], F.Ux, F.UxB);
        deviceBCValue(dbU_.comp[1], F.Uy, F.UyB);
        deviceBCValue(dbU_.comp[2], F.Uz, F.UzB);
        uTransformKernel<<<blocksFor(nB), kTPB>>>(nB, control_, bCell_.data(), uTransform_.data(), uR_.data(),
                                                  F.Ux.data(), F.Uy.data(), F.Uz.data(), F.UxB.data(), F.UyB.data(),
                                                  F.UzB.data());
        cudaCheck(cudaGetLastError(), "rhoCentral U transform faces");
        if (slip_) slip_->evaluate(F.Ux, F.Uy, F.Uz, F.UxB, F.UyB, F.UzB);
    }

    // e.correctBoundaryConditions() (Tw.evaluate() on the cells' T given), thermo.correct()'s patch half, rhoU_b and
    // rhoE_b: what the inviscid step does after its cell kernel
    // totalT: Tw.evaluate() runs (e.correctBoundaryConditions() with e's patches not yet updated). After the e solve
    // it does not: the matrix's construction left them updated(), so the solve's correctBoundaryConditions() only
    // evaluates (fvPatchField::evaluate), and T_b stays the construction's.
    void patchUpdate(const DeviceBuffer<scalar>& Tcells, bool totalT = true, bool countInletOutlet = true)
    {
        const int nB = cs_.nB;
        if (!nB) return;
        DeviceFields& F = F_;
        if (totalT)
        {
            updateTTables();
            updateFixedMeanT(Tcells);
            updateTotalTemperature();
            updateHeatAddition();
        }
        // smoluchowskiJumpT: mixedEnergy's updateCoeffs -> Tw.evaluate() at :265 on mu_b, rho_b, psi_b as they stand;
        // after the e solve T_b stays what the matrix's construction evaluated (milestone I)
        if (slip_ && totalT) slip_->updateSmoluchowski(F.TB, F.rhoB, F.psiB, F.pB, dbT_);
        deviceBCValue(dbT_, Tcells, TbEval_);
        if (slip_ && !totalT) slip_->restoreTb(TbEval_);
        const PatchState B{F.rhoB.data(), F.rhoUxB.data(), F.rhoUyB.data(), F.rhoUzB.data(), F.rhoEB.data(),
                           F.eB.data(), F.TB.data(), F.psiB.data(), F.UxB.data(), F.UyB.data(), F.UzB.data(),
                           F.pB.data(), TbEval_.data()};
        const PatchTransforms X{F.rho.data(), F.Ux.data(), F.Uy.data(), F.Uz.data(), uTransform_.data(),
                                uR_.data(), rhoConstraint_.data(), TseedOwn_.data()};
        patchKernel<<<blocksFor(nB), kTPB>>>(nB, pending_, cs_.gas, control_, bCell_.data(), TfixesValue_.data(),
                                             F.e.data(), B, X, status_.data(), X_.phiB.data(), ioFace_.data(),
                                             countInletOutlet ? ioCount_.data() : nullptr, gradT(),
                                             dbT_.deltaCoeffs.data(), freeMixedT(), vfT(), dbT_.refValue.data(),
                                             refGradT());
        cudaCheck(cudaGetLastError(), "rhoCentral patches");
    }

    // the thermo on the patch faces, for alphat's thermal conditions (patchThermoKernel); nothing when alphat has none
    void patchThermo(gpu::compressibleRAS::Flow& fl)
    {
        if (!turb_ || !turb_->needsPatchThermo() || cs_.nB == 0)
        {
            return;
        }
        const int n = static_cast<int>(cs_.nB);
        patchAlpha_.resize(n);
        patchCpByCpv_.resize(n);
        patchCp_.resize(n);
        patchHeSnGrad_.resize(n);
        patchThermoKernel<<<blocksFor(n), kTPB>>>(n,
                                                  cs_.gas,
                                                  bCell_.data(),
                                                  F_.TB.data(),
                                                  F_.pB.data(),
                                                  F_.eB.data(),
                                                  F_.e.data(),
                                                  dbT_.deltaCoeffs.data(),
                                                  patchAlpha_.data(),
                                                  patchCpByCpv_.data(),
                                                  patchCp_.data(),
                                                  patchHeSnGrad_.data());
        cudaCheck(cudaGetLastError(), "rhoCentral patch thermo");
        fl.alphaB = &patchAlpha_;
        fl.CpByCpvB = &patchCpByCpv_;
        fl.CpB = &patchCp_;
        fl.heSnGradB = &patchHeSnGrad_;
    }

    // the viscous step (milestone G): rhoCentralFoam.C:102-288 with the correctors, see rhoCentralViscous.cuh
    // turbulence->correct() (rhoCentralFoam.C:290): on this step's rho, U, the central mass flux phi (:195) and the
    // thermo's mu of the last thermo.correct(); fvm::ddt(rho, k|omega) on rho.oldTime(), the rho the step started
    // from, with the case's ddt scheme; its omega and k solve lines in the step's report
    void correctTurbulence(scalar rDeltaT, StepReport& rep)
    {
        DeviceFields& F = F_;
        vis_->laminarMu(F, muLamC_, muLamB_);
        gpu::compressibleRAS::Flow fl;
        fl.rho = &F.rho;
        fl.rhoB = &F.rhoB;
        fl.rhoOld = &vis_->rhoOld();
        fl.Ux = &F.Ux;
        fl.Uy = &F.Uy;
        fl.Uz = &F.Uz;
        fl.mu = &muLamC_;
        fl.muB = &muLamB_;
        fl.phiInt = &X_.phi;
        fl.phiBnd = &X_.phiB;
        fl.rDeltaT = rDeltaT;
        fl.rDeltaTCells = cs_.lts ? &rDT_ : nullptr;
        fl.controlPhiUndivided = (control_ == controlRasPhiUndivided);
        // the step's time, at which a z0 table of time is evaluated
        fl.time = time_;
        patchThermo(fl);
        turb_->correct(fl, dbU_);
        const auto& r = turb_->residuals();
        const DeviceSolverPerf* perf[2] = {&r.omegaPerf, &r.kPerf};
        const char* nm[2] = {"omega", "k"};   // kOmegaSSTBase::correct solves omega, then k
        for (int j = 0; j < 2 && rep.nSolves < 6; ++j)
        {
            SolveLine& l = rep.solves[rep.nSolves++];
            std::strncpy(l.field, nm[j], sizeof(l.field) - 1);
            l.initialResidual = perf[j]->initialResidual;
            l.finalResidual = perf[j]->finalResidual;
            l.nIterations = perf[j]->nIterations;
        }
    }

    void stepViscous(scalar deltaT)
    {
        const Case& cs = cs_;
        DeviceFields& F = F_;
        const int nC = cs.nC, nB = cs.nB;
        const scalar rDeltaT = 1.0/deltaT;
        StepReport& rep = solveRep_[pending_];
        rep = StepReport{};
        keepOldPressureBoundary();

        std::optional<interPhase::Nested> ph;
        ph.emplace("step: fluxes, beginStep");
        centralFluxes(dm_, cs, control_, F, X_, outflow_.data(), deltaT, meshPhiI(), meshPhiB(), pair(),
                      eJump());                                                                         // :102-210
        vis_->beginStep(F, dbU_);                                            // :220-221, the old fields
        const FluxesIn Fx = fluxesIn();
        const CellState S{F.rho.data(), F.rhoUx.data(), F.rhoUy.data(), F.rhoUz.data(), F.rhoE.data(), F.e.data(),
                          F.T.data(), Told_.data(), F.p.data(), F.psi.data(), F.Ux.data(), F.Uy.data(), F.Uz.data()};
        ph.reset();
        ph.emplace("step: setRDeltaT.H, momentum, U's BCs");
        const scalar* rDT = cs.lts ? setRDeltaT(Fx) : nullptr;   // :186-190 (milestone I)
        momentumKernel<<<blocksFor(nC), kTPB>>>(nC, rDeltaT, cs.sd.valid(0), cs.sd.valid(1), cs.sd.valid(2),
                                                dm_.ownerStart.data(), dm_.losort.data(), dm_.losortStart.data(),
                                                dm_.bndCellStart.data(), dm_.bndPerm.data(), dm_.bndIsEmpty.data(),
                                                dm_.V.data(), Fx, S, coCell_.data(), divPhiEp_.data(), rDT, V0());
        cudaCheck(cudaGetLastError(), "rhoCentral momentum");
        if (nB) switchInletOutlet();
        // :232, the opening baffles' update, after :221's tauMC and before the U corrector reads the areas it moves
        updateActiveBaffles(deltaT);
        codedEvaluate(true);                                                  // :232, the coded U patches' evaluate
        evaluateU(true);                                                      // :232
        updateSwirlJump();                                                    // :232, swirlFanVelocity's jump
        keepOutletMachUOld();                                                 // the U solve's ddt creates U's old level
        if (turb_ && control_ == controlRasCorrectFirst) correctTurbulence(rDeltaT, rep);   // the control
        ph.reset();
        ph.emplace("step: solve U (assembly, smoothSolver)");
        // the U matrix's construction updates U's patches again (fvMatrix's constructor, psi.boundaryFieldRef().
        // updateCoeffs()): the mapped family first, in patch order before the others' as at :232 (the internal-value
        // pair's write is the solve's U*); freestreamVelocity's valueFraction from the patch values :232 left
        if (mapped_ && mapped_->onU())
        {
            mapped_->updateU(true, F, X_.phiB, dbU_, time_);
        }
        if (cs.fsU) updateFreestream(1);
        // ...and a coded U patch's updateCoeffs (codedFixedValueFvPatchField.C:277-296, codedMixedFvPatchField.C:272-291)
        codedUpdate(true);
        // ...and fixedShearStress's and the PID inlet's: the same time index, cells, p and rho_b as :232, so the same
        // values; the PID's Q becomes the flux of :232's value, the next step's oldQ (.C:228-234, :258-260)
        updateFixedShearStressU();
        updatePIDControlU();
        vis_->solveU(F, dbU_, rDeltaT, rep, cs.lts ? &rDT_ : nullptr);        // :234-244
        ph.reset();
        ph.emplace("step: energy explicit, T's BCs");
        codedEvaluate(true);                                                  // the solve's U.correctBC, coded patches
        evaluateU();                                                          // fvMatrix::solve's U.correctBC
        const DeviceBuffer<scalar>& dS = vis_->divSigmaDotU(F, dbU_, X_);     // :246-253
        energyKernel<<<blocksFor(nC), kTPB>>>(nC, pending_, rDeltaT, cs.gas, dm_.V.data(), divPhiEp_.data(),
                                              control_ == controlNoSigmaDotU ? nullptr : dS.data(), S,
                                              status_.data(), rDT, V0());     // :258-266
        cudaCheck(cudaGetLastError(), "rhoCentral energy");
        updateThermalPatches(control_ == controlInletOutletNewT ? F.T : Told_, deltaT, false);   // inside :265
        patchUpdate(control_ == controlInletOutletNewT ? F.T : Told_);        // :265-271
        // fvMatrix's constructor updates e's patches (fixedEnergy::updateCoeffs -> Tw.evaluate()) on the psi_b the first
        // thermo.correct() left: a totalTemperature face's T_b moves, and its he_b with it
        if (!cs.ttFaces.empty() && control_ != controlTotalTemperatureOnce)
        {
            updateTotalTemperature();
            const int n = static_cast<int>(cs.ttFaces.size());
            fixedEnergyFaceKernel<<<blocksFor(n), kTPB>>>(n, ttFaces_.data(), cs.gas, dbT_.refValue.data(), F.pB.data(),
                                                          F.eB.data());
            cudaCheck(cudaGetLastError(), "fixedEnergy (totalTemperature)");
        }
        // fixedMean on T at the e matrix's construction: fixedEnergy's Tw.evaluate() on the cells' T of the first
        // thermo.correct(), and he_b = he(p_b, T_b) on its faces (fixedEnergyFvPatchScalarField.C:95-112); and
        // fixedMeanOutletInlet's, mixedEnergy's Tw.evaluate() on the same cells, the refValue he(p_b, Tw.refValue) on its
        // fixed (outflow) faces (mixedEnergyFvPatchScalarField.C:103-131)
        if (!cs.fmT.empty())
        {
            updateFixedMeanT(F.T);
            const int n = static_cast<int>(fmFaces_.size());
            fixedMeanEnergyFaceKernel<<<blocksFor(n), kTPB>>>(
                n,
                fmFaces_.data(),
                cs.gas,
                dbT_.bcType.data(),
                dbT_.refValue.data(),
                F.pB.data(),
                F.eB.data());
            cudaCheck(cudaGetLastError(), "fixedEnergy (fixedMean)");
        }
        // outletMappedUniformInletHeatAddition at the e matrix's construction: fixedEnergy's Tw.evaluate() on the outlet's
        // T_b the first thermo.correct() left, and he_b = he(p_b, T_b) on its faces (fixedEnergyFvPatchScalarField.C:95-112)
        if (mapped_ && mapped_->onT())
        {
            updateHeatAddition();
            const int n = static_cast<int>(mapped_->heatFaces().size());
            fixedEnergyFaceKernel<<<blocksFor(n), kTPB>>>(
                n,
                mapped_->heatFaces().data(),
                cs.gas,
                dbT_.refValue.data(),
                F.pB.data(),
                F.eB.data());
            cudaCheck(cudaGetLastError(), "fixedEnergy (outletMappedUniformInletHeatAddition)");
        }
        // smoluchowskiJumpT at the e matrix's construction (mixedEnergy::updateCoeffs): the valueFraction on the psi_b
        // and mu(T_b) the first thermo.correct() left, T_b evaluated on the cells' new T and kept (milestone I)
        if (slip_ && slip_->smoluchowski())
        {
            slip_->updateSmoluchowski(F.TB, F.rhoB, F.psiB, F.pB, dbT_);
            deviceBCValue(dbT_, F.T, TbEval_);
            slip_->keepTb(TbEval_);
        }
        // the thermal conditions' second update, at the e matrix's construction (lumpedMassWallTemperature's once a time
        // index: its wall temperature moved at :265)
        updateThermalPatches(F.T, deltaT, true);
        // gradientEnergy's gradient and mixedEnergy's refValue and refGrad at the e matrix's construction: Tw evaluated
        // on the cells' T of the first thermo.correct(), p_b the step before's
        if (cs.Tgradient || cs.Tmixed)
        {
            deviceBCValue(dbT_, F.T, TwMat_);
            energyBoundaryKernel<<<blocksFor(nB), kTPB>>>(nB, cs.gas, dbT_.bcType.data(), TseedOwn_.data(), F.pB.data(),
                                                          TwMat_.data(), dbT_.refGrad.data(), dbT_.refValue.data(),
                                                          eGradE_.data(), eRefE_.data());
            cudaCheck(cudaGetLastError(), "gradientEnergy and mixedEnergy coefficients");
        }
        // e's matrix: its construction's updateCoeffs ran Tw.evaluate() on every T patch (fixed-, gradient- and
        // mixedEnergy alike), on the cells' T of the first thermo.correct(), BEFORE turbulence->alphaEff() was called
        // -- the order OpenFOAM's build evaluates `fvm::ddt(rho, e) - fvc::ddt(rho, e) - fvm::laplacian(alphaEff, e)`
        // in, MEASURED (biconic25-55Run35, one step: e's initial residual 4.4e-7 off with CpByCpv on the old T_b,
        // 3e-14 with it on these). alphahe() = CpByCpv()*alpha_: CpByCpv's patch values read these T_b, alpha_'s
        // the thermo.correct()'s. Only a T-dependent CpByCpv (janaf) can tell the two apart (milestone I).
        if (cs.gas.janaf && nB && control_ != controlAlphaheOldT)
        {
            deviceBCValue(dbT_, F.T, TbGamma_);
            if (slip_) slip_->restoreTb(TbGamma_);
            vis_->setAlphaheGammaT(&TbGamma_);
        }
        ph.reset();
        ph.emplace("step: solve e (assembly, smoothSolver)");
        // energyJump at the e matrix's construction, on the cells' T of the first thermo.correct(): the jump e's
        // interface and gradient read here, its solve's e.correctBoundaryConditions() and the next step's fluxes. Its
        // update at :265 is not made on this path: nothing reads it before this one replaces it (the stored e_b and
        // T_b of a coupled patch reach no cell)
        updateEnergyJump(F.T);
        vis_->solveE(F, dbT_, rDeltaT, rep, cs.lts ? &rDT_ : nullptr);        // :273-277
        ph.reset();
        ph.emplace("step: thermo, p's BCs, turbulence, Courant");
        patchUpdate(F.T, false, false);                                       // the solve's e.correctBC, :278-280
        thermoPressureKernel<<<blocksFor(nC), kTPB>>>(nC, pending_, cs.gas, S, status_.data());   // :278-286
        cudaCheck(cudaGetLastError(), "rhoCentral thermo, p");
        if (nB)
        {
            updatePressureBoundaries(deltaT);
            if (cs.fsP) updateFreestream(2);   // freestreamPressure's updateCoeffs, on U's patch values after the U solve
            deviceBCValue(dbP_, F.p, F.pB);                                   // :287
            rhoBKernel<<<blocksFor(nB), kTPB>>>(nB, F.psiB.data(), F.pB.data(), F.rhoB.data());   // :288
            cudaCheck(cudaGetLastError(), "rhoCentral rho_b");
        }
        updatePairFanPressure();                                              // :287, a fan pair's p_b
        // turbulence->correct() (:290): after p, p_b and rho_b, on this step's rho, U, the central mass flux phi
        // (:195) and the thermo's mu of the last thermo.correct()
        if (turb_ && control_ != controlRasCorrectFirst) correctTurbulence(rDeltaT, rep);
        courantKernel<<<1, 1024>>>(nC, coCell_.data(), dm_.V.data(), courant_.data() + 3*pending_);
        cudaCheck(cudaGetLastError(), "rhoCentral courant");
        vis_->boundaryInflow(F, deltaT, visIn_);
        ph.reset();
        deltaT_[pending_] = deltaT;
        ++pending_;
    }

    std::vector<StepReport> flush() override
    {
        std::vector<StepReport> out(pending_);
        if (!pending_) return out;
        const double* co = hostCourant_;
        const int* st = hostStatus_;
        const cudaStream_t q = cudaStreamPerThread;   // the stream the kernels run on (--default-stream per-thread)
        cudaCheck(cudaMemcpyAsync(hostCourant_, courant_.data(), 3*pending_*sizeof(double), cudaMemcpyDeviceToHost, q),
                  "courant D2H");
        cudaCheck(cudaMemcpyAsync(hostStatus_, status_.data(), pending_*sizeof(int), cudaMemcpyDeviceToHost, q),
                  "status D2H");
        cudaCheck(cudaMemsetAsync(status_.data(), 0, pending_*sizeof(int), q), "status reset");
        cudaCheck(cudaStreamSynchronize(q), "reports");
        for (int i = 0; i < pending_; ++i)
        {
            if (cs_.nIF)
            {
                out[i].CoNum = 0.5*co[3*i]*deltaT_[i];
                out[i].meanCoNum = 0.5*(co[3*i + 1]/co[3*i + 2])*deltaT_[i];
            }
            out[i].status = st[i];
            out[i].flowMin = flowMin_[i];
            out[i].flowMax = flowMax_[i];
            out[i].nSolves = solveRep_[i].nSolves;
            for (int j = 0; j < solveRep_[i].nSolves; ++j) out[i].solves[j] = solveRep_[i].solves[j];
        }
        pending_ = 0;
        return out;
    }
    int pending() const override { return pending_; }
    int window() const override { return kReportWindow; }

    void download(State& s) override
    {
        const DeviceFields& F = F_;
        s.rho = F.rho.host();
        downCmpt(F.rhoUx, s.rhoU, 0);
        downCmpt(F.rhoUy, s.rhoU, 1);
        downCmpt(F.rhoUz, s.rhoU, 2);
        s.rhoE = F.rhoE.host();
        s.e = F.e.host();
        s.T = F.T.host();
        s.p = F.p.host();
        s.psi = F.psi.host();
        downCmpt(F.Ux, s.U, 0);
        downCmpt(F.Uy, s.U, 1);
        downCmpt(F.Uz, s.U, 2);
        s.rhoB = F.rhoB.host();
        downCmpt(F.rhoUxB, s.rhoUB, 0);
        downCmpt(F.rhoUyB, s.rhoUB, 1);
        downCmpt(F.rhoUzB, s.rhoUB, 2);
        s.rhoEB = F.rhoEB.host();
        s.eB = F.eB.host();
        s.TB = F.TB.host();
        s.pB = F.pB.host();
        s.psiB = F.psiB.host();
        downCmpt(F.UxB, s.UB, 0);
        downCmpt(F.UyB, s.UB, 1);
        downCmpt(F.UzB, s.UB, 2);
        s.eJumpPair = eJump_.size() ? eJump_.host() : std::vector<scalar>{};
        s.tJumpPair = tJumpPair_;
        s.swirlJump.clear();
        s.swirlSpec.clear();
        for (const SwirlState& st : swirls_)
        {
            s.swirlJump.push_back(st.jump);
            s.swirlSpec.push_back(st.spec);
        }
        s.fanJumpP.clear();
        s.fanPOwn.clear();
        s.fanPNbr.clear();
        for (const PairFanState& f : pairFans_)
        {
            s.fanJumpP.push_back(f.jump);
            s.fanPOwn.push_back(f.pOwn);
            s.fanPNbr.push_back(f.pNbr);
        }
    }

    void boundaryOutflow(scalar& mass, vector& mom, scalar& energy) const override
    {
        const std::vector<double> r = outflow_.host();
        mass = r[0];
        mom = vector{r[1], r[2], r[3]};
        energy = r[4];
        if (vis_)   // the viscous fluxes through the patches, into the domain: out of it is their negative
        {
            const std::vector<double> v = visIn_.host();
            mom = vector{mom.x - v[0], mom.y - v[1], mom.z - v[2]};
            energy -= v[3];
        }
    }

    void inletOutletInflow(long long& inflow, long long& faceSteps) const override
    {
        const std::vector<unsigned long long> r = ioCount_.host();
        inflow = static_cast<long long>(r[0]);
        faceSteps = static_cast<long long>(r[1]);
    }

    std::size_t deviceBytes() const override { return bytes_; }

    void solveResidualL1(vector& mom, scalar& energy) const override
    {
        double r[4] = {0, 0, 0, 0};
        if (vis_) vis_->solveResidualL1(r);
        mom = vector{r[0], r[1], r[2]};
        energy = r[3];
    }
    void solveIdentity(vector& mom, scalar& energy) const override
    {
        double r[4] = {0, 0, 0, 0};
        if (vis_) vis_->solveIdentity(r);
        mom = vector{r[0], r[1], r[2]};
        energy = r[3];
    }

    void solveResidual(vector& mom, scalar& energy) const override
    {
        double r[4] = {0, 0, 0, 0};
        if (vis_) vis_->solveResidual(r);
        mom = vector{r[0], r[1], r[2]};
        energy = r[3];
    }

    ~DeviceArm() override
    {
        cudaFreeHost(hostCourant_);
        cudaFreeHost(hostStatus_);
    }
    // mesh.update() (rhoCentralFoam.C:96, after ++runTime): dynamicMotionSolverFvMesh::update -- the motion on the
    // host (brae's shared DynamicMotionSolverFvMesh: newPoints, V0, oldPoints, meshPhi, the geometry and the patches in
    // place) -- then what the arm holds of the geometry, then U.correctBoundaryConditions() as update() ends.
    // Returns the motion solver's solve for the log line.
    SolverPerformance moveMesh(scalar time, scalar deltaT, label timeIndex) override
    {
        const Case& cs = cs_;
        DynamicMotionSolverFvMesh& mo = *cs.motion;
        std::optional<interPhase::Nested> ph;
        ph.emplace("motion: DynamicMotionSolverFvMesh::update");
        mo.update(time, deltaT, timeIndex);
        moved_ = mo.moving();
        ph.reset();
        ph.emplace("motion: refreshDeviceMeshGeometry");
        // the device mesh's areas, volumes, centres, weights and deltaCoeffs; the boundaries' own areas and deltaCoeffs
        // (and the normals pressureInletOutletVelocity and a symmetry gradient read), from the same builders
        refreshDeviceMeshGeometryInPlace(dm_, cs.m, cs.g, cs.patches, &up_);   // the buffers kept: no cache keys on them
        ph.reset();
        ph.emplace("motion: boundaries' geometry rebuilt");
        // the arrays a fresh build of U's, p's and T's boundaries would give (deviceBoundaryGeometry: the builders'
        // layout and arithmetic), copied over theirs; the scalar boundaries carry no gradSymN
        {
            const DeviceBoundaryGeometryHost bg = deviceBoundaryGeometry(cs.patches, cs.g);
            for (int c = 0; c < 3; ++c)
            {
                up_.add(dbU_.comp[c].deltaCoeffs, bg.dc);
                up_.add(dbU_.comp[c].magSf, bg.ms);
                up_.add(dbU_.comp[c].gradSymN, bg.gsn);
            }
            up_.add(dbU_.nx, bg.nrm[0]);
            up_.add(dbU_.ny, bg.nrm[1]);
            up_.add(dbU_.nz, bg.nrm[2]);
            for (DeviceBoundary* d : {&dbP_, &dbT_})
            {
                up_.add(d->deltaCoeffs, bg.dc);
                up_.add(d->magSf, bg.ms);
            }
            up_.flush();
        }
        ph.reset();
        ph.emplace("motion: V0, meshPhi up");
        // V0 (fvMesh::V0, stored before the move) and meshPhi, flat over the boundary in patch order (zero on empty)
        V0d_.copyFrom(mo.V0());
        meshPhiId_.copyFrom(mo.meshPhi().internal);
        std::vector<scalar> mb(static_cast<std::size_t>(cs.nB), 0.0);
        for (label k = 0; k < cs.nB; ++k)
        {
            if (cs.bEmpty[k]) continue;
            const int pi = cs.bPatch[k];
            const label i = cs.nIF + k - cs.patches[static_cast<std::size_t>(pi)].start;
            mb[static_cast<std::size_t>(k)] = mo.meshPhi().boundary[static_cast<std::size_t>(pi)][static_cast<std::size_t>(i)];
        }
        meshPhiBd_.copyFrom(mb);
        ph.reset();
        ph.emplace("motion: viscous geometry");
        if (vis_)
        {
            vis_->setMovingV0(control_ == controlMotionDdtStatic ? nullptr : &V0d_);
            vis_->geometryChanged();
        }
        ph.reset();
        ph.emplace("motion: movingWallVelocity, U's BCs, gcl");
        movingWallVelocity(deltaT, mb);
        // U.correctBoundaryConditions() (dynamicMotionSolverFvMesh.C, update): every U patch's updateCoeffs on the phi
        // that exists now -- the last step's, or createFields' fvc::flux(rhoU) before the first -- then evaluate
        if (cs.piovU && control_ != controlMotionPiovStatic)
            deviceUpdatePressureInletOutletVelocity(dbU_, X_.phiB, F_.Ux, F_.Uy, F_.Uz, true);
        if (cs.ioU) deviceUpdateInletOutlet(dbU_, X_.phiB);
        evaluateU();
        gcl(deltaT, mo);
        return mo.velocityComponent() ? mo.velocityComponent()->lastSolve() : SolverPerformance{};
    }
    scalar gclMax() const override { return gclMax_; }

    DeviceArm(const DeviceArm&) = delete;
    DeviceArm& operator=(const DeviceArm&) = delete;

private:
    // movingWallVelocityFvPatchVectorField::Uwall(): Up = (face::centre(points) - face::centre(oldPoints))/deltaT,
    // Un = meshPhi_b/(magSf + VSMALL), Uwall = Up + n*(Un - (n & Up)), each field operation its own loop (no product
    // contracted into a sum); written into the fixedValue faces' refValue (the patch is a fixedValue whose value the
    // mesh motion sets: updateCoeffs assigns it when mesh.moving())
    void movingWallVelocity(scalar deltaT, const std::vector<scalar>& meshPhiFlat)
    {
        const Case& cs = cs_;
        const DynamicMotionSolverFvMesh& mo = *cs.motion;
        const std::size_t n = cs.mwFaces.size();
        if (!n) return;
        std::vector<vector> Up(n), nf(n), ns(n);
        std::vector<scalar> Un(n), d(n);
        for (std::size_t j = 0; j < n; ++j)
        {
            const label f = cs.nIF + cs.mwFaces[j];
            const vector nc = faceCentreOfPoints(cs.m, f, cs.m.points());
            const vector oc = faceCentreOfPoints(cs.m, f, mo.oldPoints());
            const vector dc{nc.x - oc.x, nc.y - oc.y, nc.z - oc.z};
            Up[j] = vector{dc.x/deltaT, dc.y/deltaT, dc.z/deltaT};
            const vector S = cs.g.Sf()[static_cast<std::size_t>(f)];
            const scalar a = cs.g.magSf()[static_cast<std::size_t>(f)];
            nf[j] = vector{S.x/a, S.y/a, S.z/a};
            const scalar den = a + 1.0e-300;   // magSf + VSMALL
            Un[j] = meshPhiFlat[static_cast<std::size_t>(cs.mwFaces[j])]/den;
        }
        for (std::size_t j = 0; j < n; ++j)   // Un - (n & Up)
        {
            const scalar nUp = nf[j].x*Up[j].x + nf[j].y*Up[j].y + nf[j].z*Up[j].z;
            d[j] = Un[j] - nUp;
        }
        for (std::size_t j = 0; j < n; ++j)   // n*(...)
        {
            volatile scalar x = nf[j].x*d[j], y = nf[j].y*d[j], z = nf[j].z*d[j];
            ns[j] = vector{x, y, z};
        }
        for (std::size_t j = 0; j < n; ++j)   // Up + ...
        {
            const vector w{Up[j].x + ns[j].x, Up[j].y + ns[j].y, Up[j].z + ns[j].z};
            const std::size_t k = static_cast<std::size_t>(cs.mwFaces[j]);
            if (control_ == controlMotionWallStatic)   // the control: the wall's velocity left at zero
            {
                refUhost_[0][k] = refUhost_[1][k] = refUhost_[2][k] = 0;
                continue;
            }
            refUhost_[0][k] = w.x;
            refUhost_[1][k] = w.y;
            refUhost_[2][k] = w.z;
        }
        for (int c = 0; c < 3; ++c) dbU_.comp[c].refValue.copyFrom(refUhost_[c]);
    }

    // the discrete space-conservation law the swept volumes make: V - V0 = deltaT*sum(meshPhi) per cell (a diagnostic)
    void gcl(scalar deltaT, const DynamicMotionSolverFvMesh& mo)
    {
        const Case& cs = cs_;
        const std::vector<scalar>& V = cs.g.V();
        const std::vector<scalar>& V0 = mo.V0();
        std::vector<scalar> s(static_cast<std::size_t>(cs.nC), 0.0);
        const std::vector<label>& own = cs.m.owner();
        const std::vector<label>& nei = cs.m.neighbour();
        for (label f = 0; f < cs.nIF; ++f)
        {
            s[static_cast<std::size_t>(own[f])] += mo.meshPhi().internal[static_cast<std::size_t>(f)];
            s[static_cast<std::size_t>(nei[f])] -= mo.meshPhi().internal[static_cast<std::size_t>(f)];
        }
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            const FvPatch& p = cs.patches[pi];
            if (p.type == "empty") continue;
            for (label i = 0; i < p.size; ++i)
                s[static_cast<std::size_t>(p.faceCells[static_cast<std::size_t>(i)])] +=
                    mo.meshPhi().boundary[pi][static_cast<std::size_t>(i)];
        }
        for (label c = 0; c < cs.nC; ++c)
        {
            const std::size_t i = static_cast<std::size_t>(c);
            const scalar r = std::fabs(V[i] - V0[i] - deltaT*s[i])/V[i];
            if (r > gclMax_) gclMax_ = r;
        }
    }

    const Case& cs_;
    int control_;
    DeviceMesh dm_;
    DeviceCyclic cyc_;   // the coupled pair's faces (empty without one)
    // T's jumps across the pair (setupEnergyJumps): the owner faces' places and their partners', T's jump on the owner
    // faces at the last update, and e's and T's signed jumps on every face of the pair (zero off a jump)
    std::vector<label> jFaceHost_, jTwinHost_;
    // ...and a cyclicAMI jump's other side: its faces' places, and their stencils over the owner faces' places
    int jNbrN_ = 0;
    DeviceBuffer<label> jNbrTo_, jNbrOff_, jNbrFrom_;
    DeviceBuffer<scalar> jNbrW_;
    DeviceBuffer<label> jFace_, jTwin_;
    DeviceBuffer<scalar> jT_, eJump_;
    std::vector<scalar> tJumpPair_;
    // a fan or porousBafflePressure on T (Case::TJump::fan, porous): its TJump, the place of its first owner face among
    // the jumps' faces (jT's order) and among the gathered inputs, its law, and the jump of its last update; the
    // inputs' faces in the pair and the gathered phi_b, rho_b (updateFluxJumps)
    struct FluxJump
    {
        std::size_t tJump = 0;
        std::size_t first = 0;
        std::size_t input = 0;
        FanCurve curve;
        JumpCyclicSpec spec;
        std::vector<scalar> held;
    };
    std::vector<FluxJump> fluxJumps_;
    DeviceBuffer<label> fluxFace_;
    DeviceBuffer<scalar> fluxIn_;
    // fan on p across a cyclic (Case::pairFans, setupSwirlFans): its owner patch, curve, the place of its first face
    // among the gathered inputs, both sides' weights, p's patch values on both sides and the owner's jump of the last
    // :287; the inputs' faces in the pair and the gathered (phi_b, rho_b, p_own, p_nbr)
    struct PairFanState
    {
        label patch = -1;
        FanCurve curve;
        std::size_t input = 0;
        std::vector<scalar> ownW;
        std::vector<scalar> nbrW;
        std::vector<scalar> pOwn;
        std::vector<scalar> pNbr;
        std::vector<scalar> jump;
    };
    std::vector<PairFanState> pairFans_;
    DeviceBuffer<label> pfFace_;
    DeviceBuffer<scalar> pfIn_;
    // swirlFanVelocity on U across a cyclic (Case::swirls): its owner patch, spec, geometry, fan (pairFans_), the
    // places of its owner faces and of their twins in the pair, the place of its first face among the gathered inputs,
    // and the owner's jump of the last :232 (the file's before it); U's signed jump on the pair, a component each
    struct SwirlState
    {
        label patch = -1;
        SwirlFanSpec spec;
        std::vector<vector> tanDir;
        std::vector<scalar> rMag;
        std::size_t fan = std::size_t(-1);
        std::vector<label> place;
        std::vector<label> twin;
        std::size_t input = 0;
        std::vector<vector> jump;
    };
    std::vector<SwirlState> swirls_;
    DeviceBuffer<label> swFace_;
    DeviceBuffer<scalar> swIn_;
    DeviceBuffer<scalar> uJump_[3];
    DeviceFields F_;
    DeviceFluxes X_;
    const DeviceCyclic* pair() const { return cyc_.n ? &cyc_ : nullptr; }
    // the step's face fluxes as the div gathers read them, the pair's faces with them
    FluxesIn fluxesIn() const
    {
        FluxesIn Fx{X_.phi.data(), X_.phiUx.data(), X_.phiUy.data(), X_.phiUz.data(), X_.phiEp.data(),
                    X_.amaxSf.data(), X_.phiB.data(), X_.phiUxB.data(), X_.phiUyB.data(), X_.phiUzB.data(),
                    X_.phiEpB.data(), X_.amaxSfB.data()};
        if (cyc_.n)
        {
            Fx.phiC = X_.phiC.data();
            Fx.phiUxC = X_.phiUxC.data();
            Fx.phiUyC = X_.phiUyC.data();
            Fx.phiUzC = X_.phiUzC.data();
            Fx.phiEpC = X_.phiEpC.data();
            Fx.amaxSfC = X_.amaxSfC.data();
            Fx.cStart = cyc_.ifCellStart.data();
            Fx.cPerm = cyc_.ifPerm.data();
        }
        return Fx;
    }
    DeviceVectorBoundary dbU_;
    DeviceBoundary dbP_, dbT_;
    DeviceBuffer<int> TfixesValue_;
    DeviceBuffer<label> bCell_;
    DeviceBuffer<int> uTransform_;
    DeviceBuffer<tensor> uR_;
    DeviceBuffer<char> rhoConstraint_, TseedOwn_, ioFace_;
    DeviceBuffer<unsigned long long> ioCount_;
    DeviceBuffer<scalar> phiCtrl_;   // the controls' switch flux: -phi, or the step before's phi
    bool lagPrimed_ = false;
    bool frDone_ = false;   // flowRateInletVelocity's value set (the first :232)
    // U's flux-driven conditions (setupFluxDrivenU, updateFluxDrivenU): the faces' normals, the pressure-driven inlets'
    // kind and inletDirection, pressureInletUniformVelocity's patches, pressureInletOutletParSlipVelocity's mask and
    // gathered cells, swirlFlowRateInletVelocity's two terms, the mass flow-rate inlets' patches and rates, the
    // scaled-profile patches; whether a partialSlip or fixedNormalSlip face is there (refreshSlipDescriptors)
    bool hasPfU_ = false, hasPsU_ = false, hasSwU_ = false, hasSpU_ = false, hasFrMassU_ = false, hasSlipU_ = false;
    DeviceBuffer<label> fanStart_, fanCount_, fanSlots_;   // fanPressure's patches and their tpP0_ slots
    DeviceBuffer<scalar> fanQ_, fanP0_;                     // ...their flow rates and shifted p0, this update
    DeviceBuffer<label> fmStart_, fmCount_, fmFaces_;   // fixedMean's T patches and faces (updateFixedMeanT)
    DeviceBuffer<scalar> fmMean_;                       // ...and their means
    DeviceBuffer<label> tTableFaces_;      // uniformFixedValue's T-table faces (updateTTables)
    DeviceBuffer<scalar> tTableValues_;    // ...and the table's value on each, this step
    DeviceBuffer<scalar> fdN_[3];
    DeviceBuffer<label> pfKindU_;
    DeviceBuffer<scalar> pfDir_[3];
    DeviceBuffer<label> pfUniformStart_, pfUniformCount_;
    DeviceBuffer<label> psMaskU_;
    DeviceBuffer<scalar> psCells_[3];
    DeviceBuffer<label> swMaskU_;
    DeviceBuffer<scalar> swTang_[3], swNormal_[3];
    DeviceBuffer<label> frmStart_, frmCount_;
    DeviceBuffer<scalar> frmRate_;
    DeviceBuffer<label> spStart_, spCount_, spMass_, spInStart_, spInCount_;
    DeviceBuffer<scalar> spSign_, spRate_, spRhoFallback_;
    // the faces of a held uniformFixedGradient U and the gradient they take at the first :232 (empty once taken)
    std::vector<label> heldGradFaces_;
    std::vector<scalar> heldGrad_[3];
    DeviceBuffer<scalar> Told_, TbEval_, coCell_;
    std::unique_ptr<ViscousCorrectors> vis_;   // mu > 0 (milestone G)
    std::unique_ptr<SlipWalls> slip_;          // maxwellSlipU and smoluchowskiJumpT (milestone I)
    std::unique_ptr<MappedPatches> mapped_;    // the mapped family on U, the heat-addition inlet on T
    std::unique_ptr<gpu::compressibleRAS::KOmegaSST> turb_;   // RAS (milestone J)
    // the moving mesh (milestone K): the host fields the boundaries are rebuilt from, V0 and meshPhi as the kernels
    // read them (null until the mesh has moved: polyMesh::moving()), the movingWallVelocity faces' host values, and the
    // discrete space-conservation residual of every step
    PatchFields* pf_ = nullptr;
    DeviceBuffer<scalar> V0d_, meshPhiId_, meshPhiBd_;
    std::vector<scalar> refUhost_[3];
    bool moved_ = false;
    scalar gclMax_ = 0;
    const scalar* V0() const { return moved_ && control_ != controlMotionDdtStatic ? V0d_.data() : nullptr; }
    const scalar* meshPhiI() const
    {
        return moved_ && cs_.nIF && control_ != controlMotionFluxAbsolute ? meshPhiId_.data() : nullptr;
    }
    const scalar* meshPhiB() const
    {
        return moved_ && cs_.nB && control_ != controlMotionFluxAbsolute ? meshPhiBd_.data() : nullptr;
    }
    DeviceBuffer<scalar> muLamC_, muLamB_;
    // the thermo on the patch faces for alphat's thermal conditions (patchThermo)
    DeviceBuffer<scalar> patchAlpha_, patchCpByCpv_, patchCp_, patchHeSnGrad_;
    DeviceBuffer<scalar> TbGamma_;
    // gradientEnergy and mixedEnergy on e (a fixedGradient or plain mixed T): Tw at the e matrix's construction, the
    // gradient (or refGrad) and the mixed refValue it forms there
    DeviceBuffer<scalar> TwMat_, eGradE_, eRefE_;
    // T's refGrad, for gradientEnergy's e_b in the patch update: null when no T patch is fixedGradient
    const scalar* gradT() const { return cs_.Tgradient ? dbT_.refGrad.data() : nullptr; }
    // the mixed T faces that do not fix their value (externalWallHeatFluxTemperature): null when there are none, and
    // T's valueFraction, refValue and refGrad for their mixedEnergy e_b in the patch update
    const char* freeMixedT() const { return thermalFree_.size() ? thermalFree_.data() : nullptr; }
    const scalar* vfT() const { return thermalFree_.size() ? dbT_.valueFraction.data() : nullptr; }
    const scalar* refGradT() const { return thermalFree_.size() ? dbT_.refGrad.data() : nullptr; }
    DeviceBuffer<label> tpFaces_, ttFaces_, wtFaces_;   // the nozzle boundaries (milestone H)
    DeviceBuffer<label> wtKind_;                         // the advective family's speed form per wtFaces face
    DeviceBuffer<scalar> wtSpeed_;                       // acousticWaveTransmissive's advectiveSpeed per wtFaces face
    DeviceBuffer<char> tpRho_;                          // totalPressure's rho-form faces (milestone K)
    scalar time_ = 0;                                   // runTime's value this step (setTime)
    // T.oldTime()'s patch values, which thermalInertia reads (updateThermalPatches): whether T_0 exists, T's time index
    // as a store last left it (0 the constructor's, pfIndex_ a step's), and the values on every boundary face
    bool tOldCreated_ = false;
    long tOldIndex_ = 0;
    std::vector<scalar> tOldB_;
    // rhoE.oldTime()'s patch values, which kappaMethod lookup of rhoE_0 reads (updateThermalPatches): rhoE_b as the step
    // began, kept from :265 for the e matrix (unit VFUE); and e_b and rhoE_b as :265 read them, for the control
    // BRAE_CONTROL_RCF_KAPPA_LOOKUP_ENERGY_AT_265 alone
    std::vector<scalar> rhoE0B_;
    std::vector<scalar> eB265_;
    std::vector<scalar> rhoEB265_;
    scalar stepDeltaT_ = 0;                             // runTime's deltaTValue this step (step): the coded and
                                                        // expression patches and the synthetic inlets read it
    // codedFixedValue and codedMixed on U and on p (Case::codedPatches): their snippets and redirects; the boundary
    // faces' centres the snippets read (patch().Cf())
    std::vector<std::unique_ptr<DeviceCodedPatch>> codedU_, codedP_;
    DeviceBuffer<scalar> bCf_[3];
    DeviceBuffer<scalar> upB_[3];                       // U_b plus rotatingTotalPressure's rotation (U11)
    DeviceBuffer<label> rotFaces_;
    DeviceBuffer<scalar> rotX_, rotY_, rotZ_;
    DeviceBuffer<label> uhFaces_;                       // uniformDensityHydrostaticPressure's faces on p
    DeviceBuffer<label> permFaces_;                     // permeableAlphaPressureInletOutletVelocity's faces on U
    DeviceBuffer<scalar> uhValue_;                      // ...and its formula's values
    std::vector<Case::PfState> pfState_;                // syringePressure's and plenumPressure's state on p
    std::vector<scalar> ompPOld_;                       // outletMachNumberPressure: p's old level on every face
    std::vector<vector> ompUOld_;                       // ...and U's (empty until its first step creates it)
    bool ompStepped_ = false;                           // ...and whether a step of this process has updated it
    DeviceBuffer<label> ssfCells_;                      // supersonicFreestream's faces' cells, patch after patch
    std::vector<ThermalPatch> thermal_;                 // T's thermal conditions, lumpedMassWallTemperature's state
    DeviceBuffer<label> thermalCells_;                  // ...and their faces' cells, patch after patch
    DeviceBuffer<char> thermalFree_;                    // 1 on the faces whose T does not fix its value (nB, or empty)
    scalar pfTime_ = -std::numeric_limits<scalar>::max();
    long pfIndex_ = 0;
    // fixedShearStress, fluxCorrectedVelocity and pressurePIDControlInletVelocity on U (setupGenericU)
    struct FssPatch
    {
        std::string name;
        label start = 0;
        label count = 0;
        vector tau0{0, 0, 0};
    };
    // a PID zone face: its owner and neighbour as indices into pidCells_' gather, its weight, area and centre
    struct PidZoneFace
    {
        label own = 0;
        label nei = 0;
        scalar w = 0;
        scalar da = 0;
        vector cf{0, 0, 0};
    };
    struct PidPatch
    {
        std::string name;
        label start = 0;
        label count = 0;
        PressurePIDControlInletVelocityPatchField::Controls c;
        std::vector<vector> nf;
        std::vector<vector> Sf;
        std::vector<scalar> magSf;
        std::vector<PidZoneFace> up;
        std::vector<PidZoneFace> down;
        scalar Q = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        scalar oldQ = 0;
        scalar oldError = 0;
        scalar oldErrorIntegral = 0;
        long timeIndex = 0;
    };
    std::vector<FssPatch> fssU_;
    std::vector<scalar> fssDeltaCoeffs_;
    DeviceBuffer<scalar> fssMuC_, fssMuB_;
    std::vector<PidPatch> pidU_;
    DeviceBuffer<label> pidCells_;
    DeviceBuffer<scalar> pidCellP_;
    DeviceBuffer<label> fcMaskU_;
    bool hasFcU_ = false;
    TurbulentInletDraws turbInlets_;                    // the synthetic-turbulence inlets on U (applyTurbulentInlets)
    bool turbInletsDrawn_ = false;
    bool tpRhoAny_ = false;
    DeviceBuffer<char> tpRhoU_;                         // totalPressure's faces naming `U rhoU`
    bool tpRhoUAny_ = false;
    DeviceBuffer<scalar> tpP0_, tpGamma_, ttT0_, ttGamma_, wtFieldInf_, wtLInf_, wtGamma_, pBold_, zeroB_, phiInv_;
    DeviceBuffer<scalar> divPhiEp_;
    DeviceBuffer<double> visIn_;
    StepReport solveRep_[kReportWindow];
    // LTS (milestone I): the per-cell rDeltaT, its host copy for fvc::smooth's wave and the flow time scales
    DeviceBuffer<scalar> rDT_, sa_;
    std::vector<scalar> rDThost_;
    CellFaces ltsCells_;
    DeviceSmoothWave ltsWave_;
    scalar flowMin_[kReportWindow] = {};
    scalar flowMax_[kReportWindow] = {};
    DeviceBuffer<int> status_;
    DeviceBuffer<double> courant_, outflow_;
    scalar deltaT_[kReportWindow] = {};
    double* hostCourant_ = nullptr;
    int* hostStatus_ = nullptr;   // each pending step's deltaT, which its Courant numbers are scaled by
    int pending_ = 0;
    std::size_t bytes_ = 0;
    // activeBaffleVelocity and activePressureForceBaffleVelocity on U (setupActiveBaffles, updateActiveBaffles): each
    // baffle's state and starting areas, the cells whose p an update reads (both sides of each pair, in order,
    // abSideStart_ the first of each baffle's) and p there as the step starts, this arm's copy of the face areas the
    // updates move (abG_, the case's g), each wall's first flat boundary face, and the step's time index
    std::vector<activeBaffle::Baffle> baffles_;
    std::vector<std::size_t> abSideStart_;
    DeviceBuffer<label> abSideCells_;
    DeviceBuffer<scalar> abSideP_;
    FvGeometry abG_;
    std::vector<label> abWallFlat_;
    long abTimeIndex_ = 0;
};

} // namespace

std::unique_ptr<Arm> makeDeviceArm(const Case& cs, const State& s0, PatchFields& pf, int control)
{
    return std::make_unique<DeviceArm>(cs, s0, pf, control);
}

} // namespace rhoCentral
} // namespace gpu
} // namespace brae
