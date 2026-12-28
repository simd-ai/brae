// cf GPU offload: k-omega SST blending (F1/F2), cross-diffusion (CDkOmega), strain (S2), and the coefficient
// blend. Pointwise per-cell kernels mirroring kOmegaSSTBase.C (v2412). See the header for the formulas.
#include "device_komega_sst.cuh"
#include "device_kepsilon.cuh"   // DeviceWallData (shared wall geometry)
#include "nut_wall_function.cuh" // nutkWallFunctionValue / yPlusWall (shared wall-nut physics, "G0 IDENTICAL to eps WF")
#include "device_scalar_transport.cuh"  // deviceSolveScalarTransport scaffold + depsKernel/overrideKernel + nBlocks/TPB
#include "device_ldu.cuh"
#include "device_pcg.cuh"
#include "device_simple.cuh"
#include "device_blas.cuh"
#include "device_ami.cuh"
#include "device_cyclic.cuh"
#include "device_interface.cuh"
#include "device_amg.cuh"
#include "stage_dump.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace brae {

namespace {
// TPB/nBlocks now come from device_scalar_transport.cuh (shared with device_kepsilon.cu / device_spalart.cu).
inline scalar yPlusLamHost(scalar kappa, scalar E) { scalar y = 11.0; for (int i = 0; i < 10; ++i) y = std::log(std::fmax(E*y, 1.0)) / kappa; return y; }


__global__
void s2Kernel(int nC, const scalar* __restrict__ gradU, scalar* __restrict__ S2)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q * nC + c];
    scalar s = 0.0;   // magSqr(symm(gradU)) = sum_ab symm_ab^2
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
        {
            const scalar sab = 0.5 * (t[a*3+b] + t[b*3+a]);
            s += sab * sab;
        }
    S2[c] = 2.0 * s;
}


__global__
void cdKernel(
    int nC,
    const scalar* __restrict__ gKx,
    const scalar* __restrict__ gKy,
    const scalar* __restrict__ gKz,
    const scalar* __restrict__ gOx,
    const scalar* __restrict__ gOy,
    const scalar* __restrict__ gOz,
    const scalar* __restrict__ om,
    scalar twoA2,
    scalar* __restrict__ CD)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    const scalar dot = gKx[c]*gOx[c] + gKy[c]*gOy[c] + gKz[c]*gOz[c];   // grad k . grad omega
    CD[c] = twoA2 * dot / om[c];
}


__global__
void f1Kernel(
    int nC,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ y,
    const scalar* __restrict__ CD,
    scalar nu,
    scalar betaStar,
    scalar alphaOmega2,
    int lm,
    scalar* __restrict__ F1,
    const scalar* __restrict__ nuCell)   // compressible: per-cell nu = mu/rho (nullptr -> the scalar nu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    // The SST blending needs the LAMINAR kinematic viscosity. Incompressible cases have one value for the
    // whole field, so it arrives as a scalar; compressible mu is T-dependent, so nu = mu/rho varies per
    // cell and must arrive as a buffer. nullptr -> the scalar -> bit-identical incompressible behaviour.
    const scalar nuc = nuCell ? nuCell[c] : nu;

    const scalar kk = k[c], w = om[c], yy = y[c];
    const scalar CDplus = fmax(CD[c], (scalar)1.0e-10);
    const scalar a  = (1.0 / betaStar) * sqrt(kk) / (w * yy);
    const scalar b  = 500.0 * nuc / (yy * yy * w);
    const scalar cc = (4.0 * alphaOmega2) * kk / (CDplus * yy * yy);
    const scalar arg1 = fmin(fmin(fmax(a, b), cc), (scalar)10.0);
    const scalar a2 = arg1 * arg1;   // pow4(arg1) = (arg1^2)^2
    scalar f1 = tanh(a2 * a2);
    // kOmegaSSTLM override (OF kOmegaSSTLM.C:42-52): F1 = max(F1, F3), F3 = exp(-(Ry/120)^8), Ry = y*sqrt(k)/nu.
    // Forces F1->1 in the near-wall transitional band (Ry<120) -> keeps the model in k-omega inner mode + suppresses
    // the (F1-1)*CDkOmega cross-diffusion source there. Only for the LM path (base kOmegaSST has no F3).
    if (lm)
    {
        const scalar Ry = yy * sqrt(kk) / nuc;
        const scalar r = Ry / 120.0;
        const scalar r2 = r * r, r4 = r2 * r2;
        f1 = fmax(f1, exp(-(r4 * r4)));
    }
    F1[c] = f1;
}


__global__
void f2Kernel(
    int nC,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ y,
    scalar nu,
    scalar betaStar,
    scalar* __restrict__ F2,
    const scalar* __restrict__ nuCell)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar nuc = nuCell ? nuCell[c] : nu;

    const scalar kk = k[c], w = om[c], yy = y[c];
    const scalar a = (2.0 / betaStar) * sqrt(kk) / (w * yy);
    const scalar b = 500.0 * nuc / (yy * yy * w);
    const scalar arg2 = fmin(fmax(a, b), (scalar)100.0);
    F2[c] = tanh(arg2 * arg2);   // sqr(arg2)
}


__global__
void blendKernel(int nC, const scalar* __restrict__ F1, scalar psi1, scalar psi2, scalar* __restrict__ out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) out[c] = F1[c] * (psi1 - psi2) + psi2;
}


// correctNut: nut = a1*k / max(a1*omega, b1*F2*sqrt(S2))
__global__
void nutSSTKernel(
    int nC,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ F2,
    const scalar* __restrict__ S2,
    scalar a1,
    scalar b1,
    scalar* __restrict__ nut)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    const scalar denom = fmax(a1 * om[c], b1 * F2[c] * sqrt(S2[c]));
    nut[c] = a1 * k[c] / denom;
}


// Pk = min(G, c1*betaStar*k*omega)
__global__
void pkKernel(
    int nC,
    const scalar* __restrict__ G,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    scalar c1betaStar,
    scalar* __restrict__ Pk)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    Pk[c] = fmin(G[c], c1betaStar * k[c] * om[c]);
}


// GbyNu = min(GbyNu0, (c1/a1)*betaStar*omega*max(a1*omega, b1*F2*sqrt(S2)))
__global__
void gbyNuLimitKernel(
    int nC,
    const scalar* __restrict__ GbyNu0,
    const scalar* __restrict__ om,
    const scalar* __restrict__ F2,
    const scalar* __restrict__ S2,
    scalar a1,
    scalar b1,
    scalar c1,
    scalar betaStar,
    scalar* __restrict__ GbyNu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    const scalar denom = fmax(a1 * om[c], b1 * F2[c] * sqrt(S2[c]));
    GbyNu[c] = fmin(GbyNu0[c], (c1 / a1) * betaStar * om[c] * denom);
}


// D = (F1*(alpha1-alpha2)+alpha2)*nut + nu
__global__
void dEffKernel(
    int nC,
    const scalar* __restrict__ F1,
    const scalar* __restrict__ nut,
    scalar alpha1,
    scalar alpha2,
    scalar nu,
    scalar* __restrict__ D)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    D[c] = (F1[c] * (alpha1 - alpha2) + alpha2) * nut[c] + nu;
}


// omega reaction: diag += V*(max(sp1,0) + beta*omega + max(sp2,0));
//                 source += V*gamma*GbyNu0lim - V*min(sp1,0)*omega - V*min(sp2,0)*omega
//   sp1 = (2/3)*gamma*divU   (SuSp),   beta*omega (Sp),   sp2 = (F1-1)*CDkOmega/omega   (SuSp)
__global__
void omegaReactionKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ beta,
    const scalar* __restrict__ GbyNu0,
    const scalar* __restrict__ F1,
    const scalar* __restrict__ CD,
    const scalar* __restrict__ om,
    const scalar* __restrict__ divU,
    scalar* __restrict__ diag,
    scalar* __restrict__ source,
    const scalar* __restrict__ rho,   // compressible: every term rho-weighted (nullptr -> incompressible)
    int splitBeforeRho)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    // OF kOmegaSSTBase.C omega equation: the production, both SuSp terms and the beta*omega Sp are all
    // alpha*rho*(...). Same treatment as the k sink -- the flux already carries rho and the diffusivity is
    // scaled by the caller, so only the reaction pair is left. nullptr -> 1.0 -> bit-identical.
    const scalar rw = rho ? rho[c] : scalar(1);
    const scalar rs = splitBeforeRho ? scalar(1) : rw;
    const scalar sp1 = (2.0/3.0) * gamma[c] * divU[c];
    const scalar sp2 = (F1[c] - 1.0) * CD[c] / om[c];
    diag[c]   += rw * V[c] * (fmax(sp1, 0.0) + beta[c]*om[c] + fmax(sp2, 0.0));
    source[c] += rw * (V[c] * gamma[c]*GbyNu0[c] - V[c]*fmin(sp1, 0.0)*om[c] - V[c]*fmin(sp2, 0.0)*om[c]);
    if (rs < 0)   // fvm::SuSp(rho*s) splits on rho*s: where rho < 0 the parts swap (device_kepsilon.cuh)
    {
        diag[c]   -= rw * V[c] * (fabs(sp1) + fabs(sp2));
        source[c] -= rw * V[c] * (fabs(sp1) + fabs(sp2)) * om[c];
    }
}


// k reaction: diag += V*(betaStar*omega + max(sp,0)); source += V*Pk(G) - V*min(sp,0)*k;  sp=(2/3)divU;
//             Pk = min(G, c1*betaStar*k*omega).  (k-eps kReaction with eps/k->betaStar*omega, G->Pk(G).)
__global__
void kReactionSSTKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ G,
    const scalar* __restrict__ divU,
    scalar betaStar,
    scalar c1betaStar,
    const scalar* __restrict__ gammaIntEff,
    scalar* __restrict__ diag,
    scalar* __restrict__ source,
    const scalar* __restrict__ FDES,   // kOmegaSST-DDES: k-dissipation *= FDES (nullptr -> 1 -> plain RANS)
    const scalar* __restrict__ rho,    // compressible: every term is rho-weighted (nullptr -> 1 -> incompressible)
    int splitBeforeRho)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    // OF's compressible k equation is the incompressible one with rho on every term:
    //   fvm::div(alphaRhoPhi,k) - fvm::laplacian(alpha*rho*DkEff,k) == alpha*rho*Pk - fvm::Sp(alpha*rho*epsilonByk,k)
    // The flux already carries rho (phase 2) and the diffusivity is scaled by the caller, so all that is
    // left here is the production/sink pair. nullptr -> 1.0 -> bit-identical incompressible behaviour.
    const scalar rw = rho ? rho[c] : scalar(1);
    const scalar rs = splitBeforeRho ? scalar(1) : rw;
    const scalar sp = (2.0/3.0) * divU[c];
    // kOmegaSSTLM transition: Pk *= gammaIntEff, epsilonByk (= betaStar*omega) *= clamp(gammaIntEff, 0.1, 1).
    // gammaIntEff == nullptr (plain kOmegaSST) -> geff = 1 -> bit-identical (clamp(1,0.1,1)=1).
    const scalar geff = gammaIntEff ? gammaIntEff[c] : 1.0;
    // kOmegaSST-DDES: the DES limiter FDES>=1 enhances the k destruction (beta*k*omega -> beta*k*omega*FDES) so the
    // modelled length scale collapses to the LES scale in detached regions. FDES==nullptr (RANS) -> factor 1 -> unchanged.
    const scalar fdes = FDES ? FDES[c] : scalar(1);
    const scalar Pk = geff * fmin(G[c], c1betaStar * k[c] * om[c]);
    diag[c]   += rw * V[c] * (fdes * fmin(fmax(geff, 0.1), 1.0) * betaStar * om[c] + fmax(sp, 0.0));
    source[c] += rw * (V[c] * Pk - V[c] * fmin(sp, 0.0) * k[c]);
    if (rs < 0)   // fvm::SuSp(rho*s) splits on rho*s: where rho < 0 the parts swap (device_kepsilon.cuh)
    {
        diag[c]   -= rw * V[c] * fabs(sp);
        source[c] -= rw * V[c] * fabs(sp) * k[c];
    }
}

// kOmegaSST-DDES DES factor: FDES = max( (Lt/(CDES*Delta))*(1 - F2), 1 ), Lt = sqrt(k)/(betaStar*omega) (RANS length),
// Delta = cubeRootVol = V^(1/3), CDES = F1*CDES1 + (1-F1)*CDES2 (SST-blended), F2 = the DDES shielding (RANS in the
// boundary layer where F2->1 -> FDES=1; LES in free shear where F2->0). Matches OF kOmegaSSTDDES.
__global__
void kOmegaSSTDESfactorKernel(
    int nC, const scalar* __restrict__ k, const scalar* __restrict__ om, const scalar* __restrict__ V,
    const scalar* __restrict__ F1, const scalar* __restrict__ F2, scalar betaStar, scalar CDES1, scalar CDES2,
    const scalar* __restrict__ dOpt, scalar* __restrict__ FDES)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar delta = dOpt ? dOpt[c] : cbrt(V[c]);
    const scalar Lt = sqrt(fmax(k[c], scalar(0))) / fmax(betaStar * om[c], 1e-300);
    const scalar CDES = F1[c]*CDES1 + (scalar(1) - F1[c])*CDES2;
    FDES[c] = fmax((Lt / fmax(CDES*delta, 1e-300)) * (scalar(1) - F2[c]), scalar(1));
}

// kOmegaSSTDES and kOmegaSSTDDES as OpenFOAM v2412 builds the k equation's destruction: sqrt(k)/dTilda (epsilonByk,
// kOmegaSSTDES.C), handed to kReactionSSTKernel as FDES = lRAS/dTilda, since betaStar omega FDES is then sqrt(k)/dTilda.
//   lRAS = sqrt(k)/(betaStar omega), lLES = CDES delta, CDES = blend(F1, CDESkom, CDESkeps) = F1 (CDESkom - CDESkeps) + CDESkeps
//   DES   dTilda = min(lLES, lRAS)                                                    (kOmegaSSTDES.C dTilda)
//   DDES  dTilda = max(lRAS - fd max(lRAS - lLES, 0), SMALL), fd = 1 - tanh((Cd1 r)^Cd2)  (kOmegaSSTDDES.C:42-47, 90-102),
//         r = min(nuEff/(max(|grad U|, SMALL) (kappa y)^2), 10)                         (kOmegaSSTDES.C:60-70)
// omega is the one the omega equation has just solved (kEqn is assembled after it, kOmegaSSTBase.C:600); F1, grad U and nut
// are the step's, as kOmegaSSTBase::correct holds them then.
__global__
void kOmegaSSTDESdTildaKernel(
    int nC,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ V,
    const scalar* __restrict__ F1,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ nut,
    const scalar* __restrict__ y,
    scalar nu,
    KOmegaSSTCoeffs co,
    const scalar* __restrict__ dOpt,
    scalar* __restrict__ FDES)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar small = 1e-15;                                       // OpenFOAM's SMALL (double)
    const scalar delta = dOpt ? dOpt[c] : cbrt(V[c]);
    const scalar lRAS = sqrt(k[c]) / (co.betaStar * om[c]);
    const scalar CDES = F1[c] * (co.CDESkom - co.CDESkeps) + co.CDESkeps;
    const scalar lLES = CDES * delta;
    scalar dTilda;
    if (co.desShielded)
    {
        scalar g2 = 0;
        for (int q = 0; q < 9; ++q)
        {
            const scalar gq = gradU[q * nC + c];
            g2 += gq * gq;
        }
        const scalar ky = co.desKappa * y[c];
        const scalar r = fmin((nut[c] + nu) / (fmax(sqrt(g2), small) * (ky * ky)), scalar(10));
        const scalar fd = scalar(1) - tanh(pow(co.Cd1 * r, co.Cd2));
        dTilda = fmax(lRAS - fd * fmax(lRAS - lLES, scalar(0)), small);
    }
    else
    {
        dTilda = fmin(lLES, lRAS);
    }
    FDES[c] = lRAS / dTilda;
}

// BRAE_CONTROL_SST_IDDES_OLD_COEFFS's IDDES factor, the one brae ran before: CDES1/CDES2, Cdt2 3 and fe always on, from
// the omega before its solve. Production runs kOmegaSSTIDDESdTildaKernel below.
__global__
void kOmegaSSTIDDESfactorKernel(
    int nC, const scalar* __restrict__ k, const scalar* __restrict__ om, const scalar* __restrict__ F1,
    const scalar* __restrict__ gradU, const scalar* __restrict__ nut, const scalar* __restrict__ y,
    const scalar* __restrict__ hmax, const scalar* __restrict__ hwn, scalar nu, KOmegaSSTCoeffs co, scalar* __restrict__ FDES)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar g2 = 0;
    for (int q = 0; q < 9; ++q) { const scalar gk = gradU[q*nC + c]; g2 += gk*gk; }
    const scalar magGradU = fmax(sqrt(g2), scalar(1e-300));           // |gradU| = sqrt(0.5(S^2+Omega^2))
    const scalar lRAS = sqrt(fmax(k[c], scalar(0))) / fmax(co.betaStar*om[c], scalar(1e-300));   // RANS length (Lt)
    const scalar CDES = F1[c]*co.CDES1 + (scalar(1) - F1[c])*co.CDES2;
    const scalar hm = fmax(hmax[c], scalar(1e-300));
    const scalar delta = fmin(fmax(fmax(co.Cw*y[c], co.Cw*hm), hwn[c]), hm);   // IDDES delta = min(max(max(Cw*y,Cw*hmax),hwn), hmax)
    const scalar lLES = CDES*delta;
    // the DES model's kappa, from its coefficient dictionary (kOmegaSSTDES.C:202-206, used in rd at kOmegaSSTIDDES.C:69),
    // not the walls'
    const scalar kd2 = fmax(co.desKappa*co.desKappa*y[c]*y[c], scalar(1e-300));
    const scalar rdt = fmin(nut[c] / (magGradU*kd2), scalar(10));     // turbulent rd (SST nut)
    const scalar rdl = fmin(nu     / (magGradU*kd2), scalar(10));     // laminar rd (nu)
    const scalar adt = co.Cdt1*rdt;   const scalar fdt = scalar(1) - tanh(adt*adt*adt);
    const scalar al  = co.Cl*co.Cl*rdl; const scalar al2 = al*al, al4 = al2*al2, al8 = al4*al4;
    const scalar fl  = tanh(al8*al2);
    const scalar at  = co.Ct*co.Ct*rdt; const scalar ft = tanh(at*at*at);
    const scalar fe2 = scalar(1) - fmax(ft, fl);
    const scalar alpha = scalar(0.25) - y[c]/hm;
    const scalar fB  = fmin(scalar(2)*exp(scalar(-9)*alpha*alpha), scalar(1));
    const scalar fdTilde = fmax(scalar(1) - fdt, fB);
    const scalar fe1 = (alpha >= scalar(0)) ? scalar(2)*exp(scalar(-11.09)*alpha*alpha)
                                            : scalar(2)*exp(scalar(-9.0)*alpha*alpha);
    const scalar fe  = fmax(fe1 - scalar(1), scalar(0)) * fe2;
    const scalar lIDDES = fmax(fdTilde*(scalar(1) + fe)*lRAS + (scalar(1) - fdTilde)*lLES, scalar(1e-300));
    FDES[c] = lRAS / lIDDES;                                          // beta*k*omega scaling (== k^(3/2)/lIDDES)
}


// kOmegaSSTIDDES's epsilonByk = sqrt(k)/dTilda (kOmegaSSTDES.C:125-134, kOmegaSSTIDDES.C:93-130), handed over as FDES = lRAS/dTilda;
// alpha (:54-58), ft, fl, fdt (:61-88), r (kOmegaSSTDES.C:59-74), delta as IDDESDelta (IDDESDelta.C:111-124)
__global__
void kOmegaSSTIDDESdTildaKernel(
    int nC, const scalar* __restrict__ k, const scalar* __restrict__ om, const scalar* __restrict__ F1,
    const scalar* __restrict__ gradU, const scalar* __restrict__ nut, const scalar* __restrict__ y,
    const scalar* __restrict__ hmax, const scalar* __restrict__ hwn, scalar nu, KOmegaSSTCoeffs co, scalar* __restrict__ FDES)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar small = 1e-15;                                       // OpenFOAM's SMALL (double)
    scalar g2 = 0;
    for (int q = 0; q < 9; ++q)
    {
        const scalar gq = gradU[q * nC + c];
        g2 += gq * gq;
    }
    const scalar magGradU = sqrt(g2);
    const scalar lRAS = sqrt(k[c]) / (co.betaStar * om[c]);
    const scalar CDES = F1[c] * (co.CDESkom - co.CDESkeps) + co.CDESkeps;
    const scalar hm = hmax[c];
    const scalar delta = fmin(fmax(fmax(co.Cw * y[c], co.Cw * hm), hwn[c]), hm);
    const scalar lLES = CDES * delta;
    const scalar ky = co.desKappa * y[c];
    const scalar rDen = fmax(magGradU, small) * (ky * ky);
    const scalar rdt = fmin(nut[c] / rDen, scalar(10));
    const scalar rdl = fmin(nu / rDen, scalar(10));
    const scalar alpha = fmax(scalar(0.25) - y[c] / hm, scalar(-5));
    const scalar expTerm = exp(alpha * alpha);
    const scalar fB = fmin(scalar(2) * pow(expTerm, scalar(-9)), scalar(1));
    const scalar fdt = scalar(1) - tanh(pow(co.Cdt1 * rdt, co.Cdt2));
    const scalar fdTilda = fmax(scalar(1) - fdt, fB);
    scalar dTilda;
    if (co.iddesFe)
    {
        const scalar fe1 = scalar(2) * pow(expTerm, (alpha >= scalar(0)) ? scalar(-11.09) : scalar(-9));
        const scalar at = co.Ct * co.Ct * rdt;
        const scalar ft = tanh(at * at * at);
        const scalar fl = tanh(pow(co.Cl * co.Cl * rdl, scalar(10)));
        const scalar fe = fmax(fe1 - scalar(1), scalar(0)) * (scalar(1) - fmax(ft, fl));
        dTilda = fmax(fdTilda * (scalar(1) + fe) * lRAS + (scalar(1) - fdTilda) * lLES, small);
    }
    else
    {
        dTilda = fmax((scalar(1) - fdTilda) * lLES + fdTilda * lRAS, small);
    }
    FDES[c] = lRAS / dTilda;
}

// omega wall function (BINOMIAL n=2 default): omega0 = sqrt(omegaVis^2 + omegaLog^2), scattered to wall cells
// with cornerWeight invNw. G0 IDENTICAL to the epsilon wall function. Clone of device_kepsilon wallFnKernel.
__global__
void wallOmegaG0Kernel(
    int nWC,
    const label* __restrict__ wcCell,
    const label* __restrict__ wcStart,
    const label* __restrict__ wcFace,
    const scalar* __restrict__ wfY,
    const scalar* __restrict__ wfDc,
    const scalar* __restrict__ wux,
    const scalar* __restrict__ wuy,
    const scalar* __restrict__ wuz,
    const scalar* __restrict__ invNw,
    bool invNwByWallCell,   // invNw holds one entry a wall cell (DeviceWallData::invNwByWallCell), not one a cell
    const scalar* __restrict__ k,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    scalar nu,
    scalar yplLamD,
    scalar Cmu25D,
    scalar kappaD,
    scalar ED,
    AtmNutkWall atm,
    scalar beta1D,
    int nutWall,
    scalar* __restrict__ omega0,
    scalar* __restrict__ G0,
    const scalar* __restrict__ nuFace,   // compressible: per-wall-face nu, null -> the scalar nu
    const scalar* __restrict__ nutwStored,   // the STORED wall nut, wall-face order; null -> recompute
    // atmOmegaWallFunction per wall face and its z0 (DeviceWallData::wfAtm, wfAtmZ0); null -> none
    const label*  __restrict__ wfAtm,
    const scalar* __restrict__ wfAtmZ0,
    // the face's blender and its binomial exponent (DeviceWallData::wfBlend, wfBlendN); null -> binomial with n 2 on every
    // face, omegaWallFunction's default
    const label*  __restrict__ wfBlend,
    const scalar* __restrict__ wfBlendN,
    // the face's omega condition's OWN Cmu^0.25, kappa, E, yPlusLam and beta1 (DeviceWallData::wfCmu25 .. wfBeta1,
    // fillOmegaWallCoeffs); null -> the scalars above, one value for every wall
    const scalar* __restrict__ wfCmu25,
    const scalar* __restrict__ wfKappa,
    const scalar* __restrict__ wfE,
    const scalar* __restrict__ wfYplLam,
    const scalar* __restrict__ wfBeta1)
{
    // One thread per wall CELL, fixed face order, single write -- the kEpsilon twin. See buildDeviceWallData.
    const int wc = blockIdx.x * blockDim.x + threadIdx.x;
    if (wc >= nWC) return;

    const int c = wcCell[wc];
    const scalar kc = k[c], iN = invNw[invNwByWallCell ? wc : c];
    scalar g0 = 0.0, w0 = 0.0;
    for (label j = wcStart[wc]; j < wcStart[wc+1]; ++j)
    {
        const label wf = wcFace[j];
        const scalar y = wfY[wf], dc = wfDc[wf];
        // OF omegaWallFunction and the near-wall G0 both read turbulenceModel::nu(patchi). Under Sutherland
        // with a hot wall that is several times the freestream value, so the scalar fallback is only for the
        // constant-property incompressible case.
        const scalar nuw = nuFace ? nuFace[wf] : nu;
        // the face's own coefficients: omegaWallFunction takes Cmu25, kappa and yPlusLam from its patch's wallCoeffs_ and
        // beta1 from its patch dictionary (omegaWallFunctionFvPatchScalarField.C:191-193, :408), and atmOmegaWallFunction
        // the same through that base (atmOmegaWallFunctionFvPatchScalarField.C:58-60)
        const scalar Cmu25  = wfCmu25  ? wfCmu25[wf]  : Cmu25D;
        const scalar kappa  = wfKappa  ? wfKappa[wf]  : kappaD;
        const scalar E      = wfE      ? wfE[wf]      : ED;
        const scalar yplLam = wfYplLam ? wfYplLam[wf] : yplLamD;
        const scalar beta1  = wfBeta1  ? wfBeta1[wf]  : beta1D;
        if (wfAtm && wfAtm[wf])
        {
            // atmOmegaWallFunction's calculate (atmOmegaWallFunctionFvPatchScalarField.C:84-100): the roughness length in
            // both terms, G from the stored wall nut (the host refuses a call without it)
            const scalar gx = (wux[wf] - Ux[c]) * dc;
            const scalar gy = (wuy[wf] - Uy[c]) * dc;
            const scalar gz = (wuz[wf] - Uz[c]) * dc;
            scalar oc = scalar(0);
            scalar gc = scalar(0);
            atmOmegaWallFace(iN,
                             kc,
                             y,
                             wfAtmZ0[wf],
                             nuw,
                             nutwStored[wf],
                             sqrt(gx*gx + gy*gy + gz*gz),
                             Cmu25,
                             kappa,
                             oc,
                             gc);
            w0 += oc;
            g0 += gc;
            continue;
        }
        // the face's blender (omegaWallFunctionFvPatchScalarField.C:236-326) and its y+ (:208-214). G is added on every face
        // but under stepwise, where only above yPlusLam (:333)
        const int    blend = wfBlend ? wfBlend[wf] : static_cast<int>(WallBlend::Binomial);
        const scalar yPlus = yPlusWall(Cmu25, y, kc, nuw);
        const bool   addG = blend != static_cast<int>(WallBlend::Stepwise) || yPlus > yplLam;
        if (addG && nutwStored)
        {
            // G0 = w*(nutw + nuw)*|snGrad U|*Cmu25*sqrt(k)/(kappa*y) with nutw the STORED patch value,
            // as omegaWallFunctionFvPatchScalarField::calculate reads it (.C:199-200, used at :335-340).
            // The recomputed form below is exact only when k and nu_w have not moved since that value
            // was written -- and in rhoSimpleFoam p and h are solved BEFORE turbulence.correct(), so
            // nu_w = mu*R*T_w/p_w has always moved. The kEpsilon twin carries the same branch.
            const scalar gx = (wux[wf] - Ux[c]) * dc, gy = (wuy[wf] - Uy[c]) * dc, gz = (wuz[wf] - Uz[c]) * dc;
            const scalar magGradUw = sqrt(gx*gx + gy*gy + gz*gz);
            g0 += iN * (nutwStored[wf] + nuw) * magGradUw * Cmu25 * sqrt(kc) / (kappa * y);
        }
        else if (addG)
            g0 += wallProductionG0(c, wf, y, dc, kc, iN, wux, wuy, wuz, Ux, Uy, Uz, nuw,
                                   yplLam, Cmu25, kappa, E, atm, nutWall);
        // beta1*(y*y), as OpenFOAM's sqr() makes it -- see the host twin for the measurement
        const scalar omegaVis = 6.0 * nuw / (beta1 * (y * y));
        const scalar omegaLog = sqrt(kc) / (Cmu25 * kappa * y);
        if (blend == static_cast<int>(WallBlend::Binomial) && (!wfBlendN || wfBlendN[wf] == scalar(2)))
        {
            w0 += iN * sqrt(omegaVis*omegaVis + omegaLog*omegaLog);   // BINOMIAL n=2 (distinct omega wall value)
        }
        else if (blend == static_cast<int>(WallBlend::Stepwise))
        {
            w0 += iN * ((yPlus > yplLam) ? omegaLog : omegaVis);
        }
        else
        {
            w0 += iN * wallBlendValue(blend, wfBlendN[wf], yPlus, omegaVis, omegaLog, scalar(0.01), scalar(5));
        }
    }
    G0[c]     = g0;
    omega0[c] = w0;
}
} // namespace


void deviceS2(const DeviceBuffer<scalar>& gradU, int nC, DeviceBuffer<scalar>& S2)
{
    S2.resize(nC);
    s2Kernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), S2.data());
    cudaCheck(cudaGetLastError(), "S2");
}


void deviceCDkOmega(
    const DeviceBuffer<scalar>& gKx,
    const DeviceBuffer<scalar>& gKy,
    const DeviceBuffer<scalar>& gKz,
    const DeviceBuffer<scalar>& gOx,
    const DeviceBuffer<scalar>& gOy,
    const DeviceBuffer<scalar>& gOz,
    const DeviceBuffer<scalar>& omega,
    scalar alphaOmega2,
    DeviceBuffer<scalar>& CD)
{
    const int nC = static_cast<int>(omega.size());
    CD.resize(nC);
    cdKernel<<<nBlocks(nC), TPB>>>(nC, gKx.data(), gKy.data(), gKz.data(), gOx.data(), gOy.data(), gOz.data(),
                                   omega.data(), 2.0 * alphaOmega2, CD.data());
    cudaCheck(cudaGetLastError(), "CDkOmega");
}


void deviceF1(
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& CD,
    scalar nu,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& F1,
    bool lm,
    const DeviceBuffer<scalar>* nuCell)   // compressible per-cell nu = mu/rho; nullptr -> the scalar nu
{
    const int nC = static_cast<int>(k.size());
    F1.resize(nC);
    f1Kernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), y.data(), CD.data(), nu, co.betaStar, co.alphaOmega2, lm ? 1 : 0, F1.data(),
                                   nuCell ? nuCell->data() : nullptr);
    cudaCheck(cudaGetLastError(), "F1");
}


void deviceF2(
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& y,
    scalar nu,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& F2,
    const DeviceBuffer<scalar>* nuCell)   // compressible per-cell nu = mu/rho; nullptr -> the scalar nu
{
    const int nC = static_cast<int>(k.size());
    F2.resize(nC);
    f2Kernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), y.data(), nu, co.betaStar, F2.data(),
                                   nuCell ? nuCell->data() : nullptr);
    cudaCheck(cudaGetLastError(), "F2");
}


void deviceBlend(const DeviceBuffer<scalar>& F1, scalar psi1, scalar psi2, DeviceBuffer<scalar>& out)
{
    const int nC = static_cast<int>(F1.size());
    out.resize(nC);
    blendKernel<<<nBlocks(nC), TPB>>>(nC, F1.data(), psi1, psi2, out.data());
    cudaCheck(cudaGetLastError(), "blend");
}


void deviceNutSST(
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& F2,
    const DeviceBuffer<scalar>& S2,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& nut)
{
    const int nC = static_cast<int>(k.size());
    nut.resize(nC);
    nutSSTKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), F2.data(), S2.data(), co.a1, co.b1, nut.data());
    cudaCheck(cudaGetLastError(), "nutSST");
}


void devicePk(
    const DeviceBuffer<scalar>& G,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& Pk)
{
    const int nC = static_cast<int>(k.size());
    Pk.resize(nC);
    pkKernel<<<nBlocks(nC), TPB>>>(nC, G.data(), k.data(), omega.data(), co.c1 * co.betaStar, Pk.data());
    cudaCheck(cudaGetLastError(), "Pk");
}


void deviceGbyNuLimit(
    const DeviceBuffer<scalar>& GbyNu0,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& F2,
    const DeviceBuffer<scalar>& S2,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& GbyNu)
{
    const int nC = static_cast<int>(omega.size());
    GbyNu.resize(nC);
    gbyNuLimitKernel<<<nBlocks(nC), TPB>>>(nC, GbyNu0.data(), omega.data(), F2.data(), S2.data(),
                                           co.a1, co.b1, co.c1, co.betaStar, GbyNu.data());
    cudaCheck(cudaGetLastError(), "GbyNuLimit");
}


void deviceDEff(
    const DeviceBuffer<scalar>& F1,
    const DeviceBuffer<scalar>& nut,
    scalar alpha1,
    scalar alpha2,
    scalar nu,
    DeviceBuffer<scalar>& D)
{
    const int nC = static_cast<int>(F1.size());
    D.resize(nC);
    dEffKernel<<<nBlocks(nC), TPB>>>(nC, F1.data(), nut.data(), alpha1, alpha2, nu, D.data());
    cudaCheck(cudaGetLastError(), "DEff");
}


void deviceOmegaReaction(
    const DeviceBuffer<scalar>& V,
    const DeviceBuffer<scalar>& gamma,
    const DeviceBuffer<scalar>& beta,
    const DeviceBuffer<scalar>& GbyNu0lim,
    const DeviceBuffer<scalar>& F1,
    const DeviceBuffer<scalar>& CD,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& divU,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source,
    const DeviceBuffer<scalar>* rho)   // compressible rho weighting; nullptr -> incompressible (unchanged)
{
    const int nC = static_cast<int>(V.size());
    omegaReactionKernel<<<nBlocks(nC), TPB>>>(nC, V.data(), gamma.data(), beta.data(), GbyNu0lim.data(), F1.data(),
                                              CD.data(), omega.data(), divU.data(), diag.data(), source.data(),
                                              rho ? rho->data() : nullptr, suspSplitBeforeRhoControl() ? 1 : 0);
    cudaCheck(cudaGetLastError(), "omegaReaction");
}


// nuWall[i] = nuBnd[wfBndIdx[i]] -- the same OF nu(patchi) the nut wall functions read, re-indexed into the
// wall-face ordering that DeviceWallData (and therefore omegaWallFunction and the near-wall G0) uses.
__global__
void gatherWallNuK(
    int n,
    const label* __restrict__ idx,
    const scalar* __restrict__ nuBnd,
    scalar* __restrict__ nuWall)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    nuWall[i] = nuBnd[idx[i]];
}

void deviceGatherWallNu(
    const DeviceBuffer<label>& wfBndIdx,
    const DeviceBuffer<scalar>& nuBnd,
    DeviceBuffer<scalar>& nuWall)
{
    const int n = static_cast<int>(wfBndIdx.size());
    if (n == 0 || nuBnd.size() == 0) return;
    nuWall.resize(n);
    gatherWallNuK<<<nBlocks(n), TPB>>>(n, wfBndIdx.data(), nuBnd.data(), nuWall.data());
    cudaCheck(cudaGetLastError(), "gatherWallNu");
}

void deviceRefreshWallVelocity(
    const DeviceWallData& w,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz)
{
    static const bool snapshot = std::getenv("BRAE_CONTROL_WALL_U_SNAPSHOT") != nullptr;
    if (!w.refreshUw || w.nWF == 0 || snapshot)
    {
        return;
    }
    if (static_cast<int>(w.wfBnd.size()) != w.nWF)
    {
        throw std::runtime_error("brae: deviceRefreshWallVelocity: the wall faces' boundary indices are not built.");
    }
    for (int k = 0; k < 3; ++k)
    {
        const DeviceBuffer<scalar>& Uk = (k == 0) ? Ux : (k == 1) ? Uy : Uz;
        DeviceBuffer<scalar>& out = (k == 0) ? w.wfUwx : (k == 1) ? w.wfUwy : w.wfUwz;
        DeviceBuffer<scalar> ub;
        deviceBCValue(dbU.comp[k], Uk, ub);
        deviceGatherWallNu(w.wfBnd, ub, out);
    }
}

const DeviceBuffer<scalar>* deviceStoredWallNut(
    const DeviceWallData& wall,
    const DeviceBuffer<scalar>* nutBnd,
    DeviceBuffer<scalar>& out,
    const char* closure)
{
    if (wall.nWF == 0) return nullptr;
    static const bool recomputed = std::getenv("BRAE_CONTROL_G0_NUT_RECOMPUTED") != nullptr;
    if (recomputed)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::fprintf(stderr, "brae: CONTROL BRAE_CONTROL_G0_NUT_RECOMPUTED INJECTED: the wall functions' G0 makes the wall nut "
                                 "again from the current U and k\n");
        }
        return nullptr;
    }
    if (!nutBnd || static_cast<label>(nutBnd->size()) != wall.nBndFaces || static_cast<int>(wall.wfBnd.size()) != wall.nWF)
        throw std::runtime_error(std::string("brae: ") + closure + ": the wall functions' G0 reads the stored wall nut (the nut "
                                 "patch values the last correctNut left), and the closure was handed "
                                 + (nutBnd ? std::to_string(nutBnd->size()) + " boundary nut values for "
                                             + std::to_string(wall.nBndFaces) + " boundary faces"
                                           : std::string("none"))
                                 + "; refused rather than make the wall nut again");
    deviceGatherWallNu(wall.wfBnd, *nutBnd, out);
    return &out;
}

// out[i] = cell[faceCell[i]] -- plain adjacent-cell extrapolation for a boundary face.
__global__
void gatherCellToFaceK(
    int n,
    const label* __restrict__ fc,
    const scalar* __restrict__ cellVal,
    scalar* __restrict__ faceVal)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    faceVal[i] = cellVal[fc[i]];
}

// nut at boundary FACES for the SST, evaluated the way OF fills it rather than extrapolated from the cell.
//
// OF sets nut by field assignment (kOmegaSSTBase::correctNut):
//     nut_ = a1*k/max(a1*omega, b1*F23*sqrt(S2));   nut_.correctBoundaryConditions();
// so a 'calculated' patch carries that expression evaluated on the BOUNDARY k, omega, F23 and S2 --
// correctBoundaryConditions() leaves such a patch alone. F23 = F2 unless the F3 option is on.
//
//     F2   = tanh(arg2^2),  arg2 = max(2 sqrt(k)/(betaStar omega y), 500 nu/(y^2 omega))
//     S2   = 2 magSqr(symm(gradU)),  gradU at the face = gradC + n (x) (snGrad - n & gradC)
//
// The boundary gradient is the same expression device_divdevreff.cu's gradBKernel uses (OF gaussGrad::
// correctBoundaryConditions), reproduced here so the SST does not depend on the stress module's layout.
__global__
void sstNutBoundaryK(
    int nB,
    const label* __restrict__ fc,
    const scalar* __restrict__ kBnd,
    const scalar* __restrict__ omBnd,
    const scalar* __restrict__ yCell,   // CELL wall distance. NOT the boundary bndY_, which brae stores as
                                        // 0 on every non-wall face -- and non-wall faces are exactly the
                                        // ones this evaluates. OF's y()[patchi] on a calculated patch is
                                        // the adjacent cell's wallDist, which is what this indexes.
    const scalar* __restrict__ nuB,      // per-face nu (compressible); null -> the scalar nu
    scalar nu,
    const scalar* __restrict__ gradU,    // CELL gradient (9 x nC)
    int nC,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ uxb,
    const scalar* __restrict__ uyb,
    const scalar* __restrict__ uzb,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ dc,
    const label*  __restrict__ calcMask, // 1 where the nut BC is 'calculated'
    scalar a1,
    scalar b1,
    scalar betaStar,
    const scalar* __restrict__ nutCell,
    scalar* __restrict__ nutBnd)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    const int c = fc[bi];
    if (!calcMask || !calcMask[bi]) return;          // wall/zeroGradient patches keep what the caller set

    const scalar kb = kBnd[bi], ob = omBnd[bi], y = yCell[c];
    const scalar nuf = nuB ? nuB[bi] : nu;
    if (!(ob > scalar(0)) || !(y > scalar(0))) { nutBnd[bi] = nutCell[c]; return; }

    // boundary gradU, then S2
    scalar gc[9];
    for (int q = 0; q < 9; ++q) gc[q] = gradU[q*nC + c];
    const scalar nv[3] = { nx[bi], ny[bi], nz[bi] };
    const scalar sn[3] = { (uxb[bi]-Ux[c])*dc[bi], (uyb[bi]-Uy[c])*dc[bi], (uzb[bi]-Uz[c])*dc[bi] };
    scalar ngc[3];
    for (int j = 0; j < 3; ++j)
        ngc[j] = nv[0]*gc[0*3+j] + nv[1]*gc[1*3+j] + nv[2]*gc[2*3+j];
    scalar gb[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            gb[i*3+j] = gc[i*3+j] + nv[i]*(sn[j] - ngc[j]);
    scalar ss = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
        {
            const scalar sab = 0.5*(gb[a*3+b] + gb[b*3+a]);
            ss += sab*sab;
        }
    const scalar S2 = 2.0*ss;

    const scalar arg2 = fmax(2.0*sqrt(fmax(kb, scalar(0)))/(betaStar*ob*y), 500.0*nuf/(y*y*ob));
    const scalar F2   = tanh(arg2*arg2);
    nutBnd[bi] = a1*kb / fmax(a1*ob, b1*F2*sqrt(fmax(S2, scalar(0))));
}

// F1 on a boundary face as kOmegaSSTBase::F1 evaluates its expression on a patch (kOmegaSSTBase.C:72-93): k's and omega's patch
// values, y's (the cell's off a wall, wallDist's y being zeroGradient there; 0 on a wall, where min(..., 10) gives tanh(10^4) = 1)
// and CDkOmega's from the patch values of fvc::grad(k) and fvc::grad(omega): the cell's gradient with its normal part replaced by
// the patch's snGrad (gaussGrad::correctBoundaryConditions), the snGrad of the valueFraction in force (an inletOutlet's inflow
// face (ref - cell)*dc, its outflow 0; a fixed value (value - cell)*dc; zeroGradient 0). A coupled face (type 8) keeps its cell's.
// An inletOutlet face no updateCoeffs has reached yet (ioFresh) has its constructor's coefficients, valueFraction 0 and refGrad 0
// (inletOutletFvPatchField.C and the turbulentIntensityKineticEnergyInlet and turbulentMixingLength*Inlet constructors), so its
// snGrad is 0 whatever its stored value: k's on the first iteration, whose updateCoeffs runs where kEqn is constructed, after F1.
// It read (refValue - k_c)*dc there. MEASURED on the gate's S2 (validation/rhoTI, k 0.1 on the inlet as read against 9.375 in
// the cells, iteration 1): F1 on the inlet faces 2.4e-16 to 2.0e-07 where OpenFOAM's is 0.017 to 1, and the k and omega
// diagonals 4.5e-04 and 3.8e-04 off OpenFOAM in the inlet column through the faces' blended diffusivities (Arrhenius 6301685).
// CONTROL BRAE_CONTROL_SST_F1_FRESH_SNGRAD=1: the coefficients' snGrad on a fresh face, as before.
//
// THE DEFAULT SINCE BRIEF #15. It was an experiment (BRAE_SST_F1_PATCH, off), and the production path took the adjacent cell's F1
// on every boundary face, so the laplacians' boundary diffusivities of k and omega were another blend: restarted on a 3-D duct
// (simple_sst_start_vs_openfoam) k 1.55e-06, omega 7.51e-06 and nut 3.32e-05 from OpenFOAM, on pitzDailySST with
// occDrivAerStaticMesh's numerics after 5 tight iterations k 2.6e-04 and omega 11 (of 1,900) at worst, each at round-off on the
// face (k 9.8e-12, omega 2.8e-07 of 29,000). BRAE_CONTROL_SST_F1_CELL=1, a gate's CONTROL, restores the cell's value.
__global__
void f1FaceK(
    int nB,
    const label* __restrict__ fc,
    const label* __restrict__ typeK,
    const label* __restrict__ typeO,
    const label* __restrict__ ioK,
    const label* __restrict__ ioO,
    const label* __restrict__ oioK,
    const label* __restrict__ oioO,
    const label* __restrict__ freshK,
    const label* __restrict__ freshO,
    const scalar* __restrict__ refK,
    const scalar* __restrict__ refO,
    const scalar* __restrict__ kb,
    const scalar* __restrict__ ob,
    const label* __restrict__ wallFace,
    const scalar* __restrict__ yCell,
    const scalar* __restrict__ kc,
    const scalar* __restrict__ oc,
    const scalar* __restrict__ gkx,
    const scalar* __restrict__ gky,
    const scalar* __restrict__ gkz,
    const scalar* __restrict__ gox,
    const scalar* __restrict__ goy,
    const scalar* __restrict__ goz,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ dc,
    scalar nu,
    const scalar* __restrict__ nuFace,
    scalar betaStar,
    scalar alphaOmega2,
    int lm,
    scalar* __restrict__ F1b)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB || typeK[bi] == 8)
    {
        return;
    }
    const int c = fc[bi];
    // a fresh face whose constructor fixed it (2) has the refValue's snGrad
    const bool zeroK = typeK[bi] == 0 || (freshK && freshK[bi] == 1);
    const bool zeroO = typeO[bi] == 0 || (freshO && freshO[bi] == 1);
    // an outletInlet face's too: valueFraction (refValue - cell) dc, not its stored value (mixedFvPatchField.C:255-262,
    // outletInletFvPatchField.C:124)
    const bool refKf = (ioK && ioK[bi]) || (oioK && oioK[bi]);
    const bool refOf = (ioO && ioO[bi]) || (oioO && oioO[bi]);
    const scalar snK = zeroK ? scalar(0) : ((refKf ? refK[bi] : kb[bi]) - kc[c]) * dc[bi];
    const scalar snO = zeroO ? scalar(0) : ((refOf ? refO[bi] : ob[bi]) - oc[c]) * dc[bi];
    const scalar nK = nx[bi]*gkx[c] + ny[bi]*gky[c] + nz[bi]*gkz[c];
    const scalar nO = nx[bi]*gox[c] + ny[bi]*goy[c] + nz[bi]*goz[c];
    const scalar kbx = gkx[c] + nx[bi]*(snK - nK);
    const scalar kby = gky[c] + ny[bi]*(snK - nK);
    const scalar kbz = gkz[c] + nz[bi]*(snK - nK);
    const scalar obx = gox[c] + nx[bi]*(snO - nO);
    const scalar oby = goy[c] + ny[bi]*(snO - nO);
    const scalar obz = goz[c] + nz[bi]*(snO - nO);
    const scalar kk = kb[bi];
    const scalar w = ob[bi];
    const scalar yy = wallFace[bi] ? scalar(0) : yCell[c];
    const scalar twoA2 = 2.0 * alphaOmega2;
    const scalar dot = kbx*obx + kby*oby + kbz*obz;
    const scalar CD = twoA2 * dot / w;
    const scalar CDplus = fmax(CD, (scalar)1.0e-10);
    const scalar a  = (1.0 / betaStar) * sqrt(kk) / (w * yy);
    const scalar nuf = nuFace ? nuFace[bi] : nu;   // compressible: this->mu()/this->rho_ on the face
    const scalar b  = 500.0 * nuf / (yy * yy * w);
    const scalar cc = (4.0 * alphaOmega2) * kk / (CDplus * yy * yy);
    const scalar arg1 = fmin(fmin(fmax(a, b), cc), (scalar)10.0);
    const scalar a2 = arg1 * arg1;
    scalar f1 = tanh(a2 * a2);
    if (lm)
    {
        // kOmegaSSTLM's F1 = max(F1, F3) on the patch too, F3 from y's, k's and nu's patch values (kOmegaSSTLM.C:42-52)
        const scalar r = yy * sqrt(kk) / nuf / 120.0;
        const scalar r2 = r * r, r4 = r2 * r2;
        f1 = fmax(f1, exp(-(r4 * r4)));
    }
    F1b[bi] = f1;
}

void deviceF1OnPatch(
    const DeviceBoundary& dbK,
    const DeviceBoundary& dbOmega,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& kBnd,
    const DeviceBuffer<scalar>& omegaBnd,
    const DeviceBuffer<scalar>& yCell,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& gkx,
    const DeviceBuffer<scalar>& gky,
    const DeviceBuffer<scalar>& gkz,
    const DeviceBuffer<scalar>& gox,
    const DeviceBuffer<scalar>& goy,
    const DeviceBuffer<scalar>& goz,
    const DeviceBuffer<scalar>& F1,
    scalar nu,
    const KOmegaSSTCoeffs& co,
    const DeviceBuffer<label>& wallFace,
    DeviceBuffer<scalar>& F1b,
    const DeviceBuffer<scalar>* nuFace,
    bool lm)
{
    static const bool cellF1 = std::getenv("BRAE_CONTROL_SST_F1_CELL") != nullptr;
    static bool said = false;
    if (cellF1 && !said)
    {
        std::printf("brae: CONTROL sst-f1-cell INJECTED: F1 on the boundary faces is the adjacent cell's\n");
        said = true;
    }
    const int nB = static_cast<int>(F1b.size());
    if (cellF1 || nB == 0) return;
    if (wallFace.size() != F1b.size())
    {
        throw std::runtime_error("brae: kOmegaSST's F1 on the boundary faces has " + std::to_string(wallFace.size())
                                 + " wall-face flags for " + std::to_string(nB) + " faces");
    }
    if (nuFace && nuFace->size() != F1b.size())
    {
        throw std::runtime_error("brae: kOmegaSST's F1 on the boundary faces has " + std::to_string(nuFace->size())
                                 + " face viscosities for " + std::to_string(nB) + " faces");
    }
    static const bool freshSnGrad = std::getenv("BRAE_CONTROL_SST_F1_FRESH_SNGRAD") != nullptr;
    const label* freshK = (!freshSnGrad && dbK.ioFresh.size() == F1b.size()) ? dbK.ioFresh.data() : nullptr;
    const label* freshO = (!freshSnGrad && dbOmega.ioFresh.size() == F1b.size()) ? dbOmega.ioFresh.data() : nullptr;
    // CONTROL BRAE_CONTROL_SST_F1_OUTLETINLET_STORED=1: reads an outletInlet face's stored value instead
    static const bool oiStored = std::getenv("BRAE_CONTROL_SST_F1_OUTLETINLET_STORED") != nullptr;
    static bool saidOi = false;
    if (oiStored && !saidOi)
    {
        saidOi = true;
        std::printf("CONTROL BRAE_CONTROL_SST_F1_OUTLETINLET_STORED INJECTED: F1's patch half reads an outletInlet face's "
                    "stored value; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    const label* oioK = (!oiStored && dbK.oioMask.size() == F1b.size()) ? dbK.oioMask.data() : nullptr;
    const label* oioO = (!oiStored && dbOmega.oioMask.size() == F1b.size()) ? dbOmega.oioMask.data() : nullptr;
    f1FaceK<<<nBlocks(nB), TPB>>>(nB, dbOmega.faceCell.data(), dbK.bcType.data(), dbOmega.bcType.data(),
                                  dbK.ioMask.size() ? dbK.ioMask.data() : nullptr, dbOmega.ioMask.size() ? dbOmega.ioMask.data() : nullptr,
                                  oioK, oioO,
                                  freshK,
                                  freshO,
                                  dbK.refValue.data(), dbOmega.refValue.data(), kBnd.data(), omegaBnd.data(), wallFace.data(),
                                  yCell.data(), k.data(), omega.data(), gkx.data(), gky.data(), gkz.data(), gox.data(), goy.data(),
                                  goz.data(), dbU.nx.data(), dbU.ny.data(), dbU.nz.data(), dbOmega.deltaCoeffs.data(), nu,
                                  nuFace ? nuFace->data() : nullptr,
                                  co.betaStar, co.alphaOmega2, lm ? 1 : 0, F1b.data());
    cudaCheck(cudaGetLastError(), "F1 on the boundary faces");
}

void deviceSSTNutBoundary(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& kBnd,
    const DeviceBuffer<scalar>& omBnd,
    const DeviceBuffer<scalar>& yCell,
    const DeviceBuffer<scalar>* nuB,
    scalar nu,
    const DeviceBuffer<scalar>& gradU,
    int nC,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<label>& calcMask,
    const KOmegaSSTCoeffs& co,
    const DeviceBuffer<scalar>& nutCell,
    DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>* const* UbAsRead)
{
    const int nB = dbU.comp[0].n;
    if (nB == 0 || nutBnd.size() != static_cast<std::size_t>(nB)) return;
    bool asRead = UbAsRead != nullptr;
    for (int k = 0; asRead && k < 3; ++k)
    {
        asRead = UbAsRead[k] && UbAsRead[k]->size() == static_cast<std::size_t>(nB);
    }
    DeviceBuffer<scalar> uxb, uyb, uzb;
    if (asRead)
    {
        deviceCopy(uxb, *UbAsRead[0]);
        deviceCopy(uyb, *UbAsRead[1]);
        deviceCopy(uzb, *UbAsRead[2]);
    }
    else
    {
        deviceBCValue(dbU.comp[0], Ux, uxb);
        deviceBCValue(dbU.comp[1], Uy, uyb);
        deviceBCValue(dbU.comp[2], Uz, uzb);
    }
    sstNutBoundaryK<<<nBlocks(nB), TPB>>>(nB, dbU.comp[0].faceCell.data(), kBnd.data(), omBnd.data(),
                                          yCell.data(), nuB ? nuB->data() : nullptr, nu,
                                          gradU.data(), nC, dbU.nx.data(), dbU.ny.data(), dbU.nz.data(),
                                          uxb.data(), uyb.data(), uzb.data(), Ux.data(), Uy.data(), Uz.data(),
                                          dbU.comp[0].deltaCoeffs.data(), calcMask.data(),
                                          co.a1, co.b1, co.betaStar, nutCell.data(), nutBnd.data());
    cudaCheck(cudaGetLastError(), "sstNutBoundary");
}

void deviceWallOmegaG0(
    const DeviceWallData& w,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    scalar nu,
    DeviceBuffer<scalar>& omega0,
    DeviceBuffer<scalar>& G0,
    const KOmegaSSTCoeffs& co,
    int nutWall,
    AtmNutkWall atm,
    const DeviceBuffer<scalar>* nuFace,   // compressible: nu = mu_b/rho_b per WALL face (OF nu(patchi))
    const DeviceBuffer<scalar>* nutwStored)   // the STORED wall nut, wall-face order; null -> recompute
{
    const int nC = static_cast<int>(k.size());
    omega0.resize(nC); G0.resize(nC);
    cudaCheck(cudaMemsetAsync(omega0.data(), 0, nC*sizeof(scalar), cudaStreamPerThread), "omega0 zero");
    cudaCheck(cudaMemsetAsync(G0.data(),     0, nC*sizeof(scalar), cudaStreamPerThread), "G0 zero");
    // THE WALL FUNCTION'S Cmu, not the model's betaStar: omegaWallFunction takes Cmu25 = pow025(wallCoeffs_.Cmu())
    // (omegaWallFunctionFvPatchScalarField.C:191), the patch's coefficient, default 0.09 (wallFunctionCoefficients.C:73), as
    // KOmegaSSTCoeffs::CmuWall says and the mirror does (kOmegaSST_cpp.cu:506). Equal at the defaults; with betaStar changed
    // the wall cells' omega and G move. See tests/pimple_tjunction_sst_vs_openfoam.sh for the measurement. CONTROL
    // BRAE_CONTROL_SST_WALL_CMU_BETASTAR=1: betaStar, as before.
    static const bool wallCmuBetaStar = std::getenv("BRAE_CONTROL_SST_WALL_CMU_BETASTAR") != nullptr;
    const scalar Cmu25 = std::pow(wallCmuBetaStar ? co.betaStar : co.CmuWall, 0.25);
    const scalar yplLam = yPlusLamHost(co.kappa, co.E);
    // EACH WALL'S OWN COEFFICIENTS, per wall face, where the driver filled them (fillOmegaWallCoeffs on the default simpleFoam,
    // pimpleFoam and rhoSimpleFoam path, the interFoam and rhoCentralFoam closures' builds): omegaWallFunction takes Cmu25,
    // kappa and yPlusLam from its patch's wallCoeffs_ and beta1 from its patch dictionary (omegaWallFunctionFvPatchScalarField
    // .C:191-193, :408). The kernel took the model-wide scalars above on every face, so a patch's own (stock atmFlatTerrain's
    // kappa 0.4) ran at 0.41. See tests/bc_rows/rows_wfcoeff.py for the measurement. CONTROL BRAE_CONTROL_WALL_COEFFS_MODEL=1
    // (wallCoeffsModelControl): the scalars on every face, as before
    const bool perFace = !wallCoeffsModelControl() && w.wfCmu25.size() == static_cast<std::size_t>(w.nWF)
                      && w.wfKappa.size() == static_cast<std::size_t>(w.nWF) && w.wfE.size() == static_cast<std::size_t>(w.nWF)
                      && w.wfYplLam.size() == static_cast<std::size_t>(w.nWF) && w.nWF > 0;
    if (w.wfAtm.size() && !(nutwStored && nutwStored->size()))
    {
        throw std::runtime_error("brae: atmOmegaWallFunction forms G from the stored wall nut "
                                 "(atmOmegaWallFunctionFvPatchScalarField.C:48-49), and the closure was handed none");
    }
    if (w.nWC > 0)
        wallOmegaG0Kernel<<<nBlocks(w.nWC), TPB>>>(w.nWC, w.wcCell.data(), w.wcStart.data(), w.wcFace.data(),
                                                   w.wfY.data(), w.wfDc.data(), w.wfUwx.data(),
                                                   w.wfUwy.data(), w.wfUwz.data(), w.invNw.data(), w.invNwByWallCell, k.data(), Ux.data(),
                                                   Uy.data(), Uz.data(), nu, yplLam, Cmu25, co.kappa, co.E, atm, co.beta1,
                                                   nutWall, omega0.data(), G0.data(),
                                                   (nuFace && nuFace->size()) ? nuFace->data() : nullptr,
                                                   (nutwStored && nutwStored->size()) ? nutwStored->data() : nullptr,
                                                   w.wfAtm.size() ? w.wfAtm.data() : nullptr,
                                                   w.wfAtmZ0.size() ? w.wfAtmZ0.data() : nullptr,
                                                   w.wfBlend.size() ? w.wfBlend.data() : nullptr,
                                                   w.wfBlendN.size() ? w.wfBlendN.data() : nullptr,
                                                   (perFace && !wallCmuBetaStar) ? w.wfCmu25.data() : nullptr,
                                                   perFace ? w.wfKappa.data() : nullptr,
                                                   perFace ? w.wfE.data() : nullptr,
                                                   perFace ? w.wfYplLam.data() : nullptr,
                                                   (perFace && w.wfBeta1.size()) ? w.wfBeta1.data() : nullptr);
    cudaCheck(cudaGetLastError(), "wallOmegaG0");
}


void deviceKReactionSST(
    const DeviceBuffer<scalar>& V,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& G,
    const DeviceBuffer<scalar>& divU,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source,
    const scalar* gammaIntEff,
    const DeviceBuffer<scalar>* FDES,   // kOmegaSST-DDES DES factor per cell; nullptr -> plain RANS (unchanged)
    const DeviceBuffer<scalar>* rho)    // compressible rho weighting; nullptr -> incompressible (unchanged)
{
    const int nC = static_cast<int>(V.size());
    kReactionSSTKernel<<<nBlocks(nC), TPB>>>(nC, V.data(), k.data(), omega.data(), G.data(), divU.data(),
                                             co.betaStar, co.c1 * co.betaStar, gammaIntEff, diag.data(), source.data(),
                                             FDES ? FDES->data() : nullptr,
                                             rho ? rho->data() : nullptr, suspSplitBeforeRhoControl() ? 1 : 0);
    cudaCheck(cudaGetLastError(), "kReactionSST");
}

// Exported kOmegaSST-DDES DES-factor wrapper (single-GPU + unit-test hook): FDES from k/omega, cubeRootVol(V), F1, F2.
void deviceKOmegaSSTDESfactor(int nC, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& V, const DeviceBuffer<scalar>& F1, const DeviceBuffer<scalar>& F2,
    const KOmegaSSTCoeffs& co, DeviceBuffer<scalar>& FDES, const DeviceBuffer<scalar>* lesDelta)
{
    FDES.resize(nC);
    kOmegaSSTDESfactorKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), V.data(), F1.data(), F2.data(),
                                                   co.betaStar, co.CDES1, co.CDES2,
                                                   (lesDelta && lesDelta->size()) ? lesDelta->data() : nullptr,
                                                   FDES.data());
    cudaCheck(cudaGetLastError(), "kOmegaSSTDESfactor");
}

// kOmegaSSTDES / kOmegaSSTDDES: FDES = lRAS/dTilda as OpenFOAM's epsilonByk makes it (kOmegaSSTDESdTildaKernel above).
void deviceKOmegaSSTDESdTildaFactor(
    int nC,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& V,
    const DeviceBuffer<scalar>& F1,
    const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& y,
    scalar nu,
    const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& FDES,
    const DeviceBuffer<scalar>* lesDelta)
{
    FDES.resize(nC);
    kOmegaSSTDESdTildaKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), V.data(), F1.data(), gradU.data(), nut.data(),
                                                   y.data(), nu, co, (lesDelta && lesDelta->size()) ? lesDelta->data() : nullptr,
                                                   FDES.data());
    cudaCheck(cudaGetLastError(), "kOmegaSSTDESdTilda");
}

// BRAE_CONTROL_SST_IDDES_OLD_COEFFS's factor (kOmegaSSTIDDESfactorKernel above)
void deviceKOmegaSSTIDDESfactor(int nC, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& F1, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& hmax, const DeviceBuffer<scalar>& hwn, scalar nu,
    const KOmegaSSTCoeffs& co, DeviceBuffer<scalar>& FDES)
{
    FDES.resize(nC);
    kOmegaSSTIDDESfactorKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), F1.data(), gradU.data(),
        nut.data(), y.data(), hmax.data(), hwn.data(), nu, co, FDES.data());
    cudaCheck(cudaGetLastError(), "kOmegaSSTIDDESfactor");
}

// kOmegaSSTIDDES: FDES = lRAS/dTilda as OpenFOAM's epsilonByk makes it (kOmegaSSTIDDESdTildaKernel above)
void deviceKOmegaSSTIDDESdTildaFactor(int nC, const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& F1, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& y, const DeviceBuffer<scalar>& hmax, const DeviceBuffer<scalar>& hwn, scalar nu,
    const KOmegaSSTCoeffs& co, DeviceBuffer<scalar>& FDES)
{
    FDES.resize(nC);
    kOmegaSSTIDDESdTildaKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), omega.data(), F1.data(), gradU.data(),
        nut.data(), y.data(), hmax.data(), hwn.data(), nu, co, FDES.data());
    cudaCheck(cudaGetLastError(), "kOmegaSSTIDDESdTilda");
}


// ---- kOmegaSST + Langtry-Menter transition (moved from device_kepsilon.cu; uses the SST helpers above + the scaffold) ----

// S2 (nut) and the production GbyNu0. When grad(U) is `cellLimited Gauss linear <k>` (motorBike), that gradient is
// LIMITED, else on skewed cells the unlimited strain is huge and the SST nut limiter max(a1*omega, b1*F2*sqrt(S2))
// wrongly fires. Apply the per-component minmod limiter to the gradU TENSOR:
// limiter_j scales gradU[j],[3+j],[6+j] (= dU_j/dx_i, i=0..2). Reuses deviceCellLimitGrad (the momentum limiter).
void deviceCellLimitGradU(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& gradU,
    scalar kc,
    const DeviceCyclic* cyc,
    const DeviceAMI* ami,
    const DeviceBuffer<scalar>* const* UbStored)
{
    const int nC = dm.nCells;
    const DeviceBuffer<scalar>* U[3] = {&Ux, &Uy, &Uz};
    // The AMI-interpolated (and rotated) neighbour velocity, once for all three components.
    DeviceBuffer<scalar> amiNbr[3];
    if (ami && ami->n > 0)
    {
        if (ami->rotational) deviceAmiInterpolateVec(*ami, Ux, Uy, Uz, amiNbr[0], amiNbr[1], amiNbr[2]);
        else for (int j = 0; j < 3; ++j) deviceAmiInterpolate(*ami, *U[j], amiNbr[j]);
    }
    for (int j = 0; j < 3; ++j)
    {
        DeviceBuffer<scalar> gx(nC), gy(nC), gz(nC);
        cudaMemcpyAsync(gx.data(), gradU.data()+(std::size_t)j*nC,     nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        cudaMemcpyAsync(gy.data(), gradU.data()+(std::size_t)(3+j)*nC, nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        cudaMemcpyAsync(gz.data(), gradU.data()+(std::size_t)(6+j)*nC, nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        DeviceBuffer<scalar> ubv;
        if (UbStored) deviceCopy(ubv, *UbStored[j]);
        else deviceBCValue(dbU.comp[j], *U[j], ubv);
        // The coupled patches join the limiter's range, exactly as in the momentum predictor -- an
        // interface cell limited as if the interface were not there is the defect this whole path
        // turned on. See CellLimitInterface.
        CellLimitInterface ifs[2];
        int nIfs = 0;
        DeviceBuffer<scalar> cycNbr;
        if (cyc && cyc->n > 0)
        {
            deviceCyclicNbrValue(*cyc, *U[j], Ux, Uy, Uz, j, cycNbr);
            // ...less a jump on U (swirlFanVelocity): the range reads patchNeighbourField (cellLimitedGrad.C:132-134,
            // jumpCyclicFvPatchField.C:95-128)
            if (cyc->uJumpCmpt(j))
            {
                deviceAxpy(scalar(-1), *cyc->uJumpCmpt(j), cycNbr);
            }
            ifs[nIfs++] = { cyc->n, cyc->ownCell.data(), cycNbr.data(),
                            cyc->dOwnX.data(), cyc->dOwnY.data(), cyc->dOwnZ.data() };
        }
        if (ami && ami->n > 0)
            ifs[nIfs++] = { ami->n, ami->ownCell.data(), amiNbr[j].data(),
                            ami->dOwnX.data(), ami->dOwnY.data(), ami->dOwnZ.data() };
        deviceCellLimitGrad(dm, *U[j], ubv, gx, gy, gz, kc, ifs, nIfs);
        cudaMemcpyAsync(gradU.data()+(std::size_t)j*nC,     gx.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        cudaMemcpyAsync(gradU.data()+(std::size_t)(3+j)*nC, gy.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        cudaMemcpyAsync(gradU.data()+(std::size_t)(6+j)*nC, gz.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    }
    cudaCheck(cudaGetLastError(), "cellLimitGradUTensor");
}




// Elementwise a/b. Used for nu = mu/rho (cells) and for phi/interpolate(rho) (faces), which are the two
// places the SST has to undo a rho weighting that the rest of the compressible solver applies.
__global__
void nuFromMuRhoK(
    int n,
    const scalar* __restrict__ mu,
    const scalar* __restrict__ rho,
    scalar* __restrict__ nuOut)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    nuOut[i] = mu[i] / rho[i];
}

// Compressible diffusivity for the k/omega equations.
//
// OF wants alpha*rho*DEff(F1) where DEff = alphaBlend*nut + nu (kinematic). Rather than re-derive that,
// deviceDEff is called with nu = 0 to get alphaBlend*nut, then scaled by rho and offset by the laminar
// DYNAMIC viscosity: rho*alphaBlend*nut + mu = alphaBlend*mut + mu, which is the same expression. Doing
// it this way means the SST blending itself is untouched and cannot drift from the incompressible path.
static void scaleDEffCompressible(
    const DeviceBuffer<scalar>& rho,
    const DeviceBuffer<scalar>& muLam,
    DeviceBuffer<scalar>& D)
{
    const int nC = static_cast<int>(D.size());
    DeviceBuffer<scalar> t;
    deviceHadamard(t, rho, D);
    deviceCopy(D, t);
    deviceAxpy(1.0, muLam, D);
    (void)nC;
}

void deviceKOmegaSSTCorrect(
    const DeviceMesh& dm,
    const DeviceWallData& wall,
    const DeviceBoundary& dbOmega,
    const DeviceBoundary& dbK,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& k,
    DeviceBuffer<scalar>& omega,
    DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& phiBnd,
    scalar nu,
    scalar relaxOmega,
    scalar relaxK,
    const ScalarStopRule& kStop,
    const ScalarStopRule& omegaStop,
    bool bounded,
    bool boundedEps,   // div(phi,epsilon|omega) `bounded`; `bounded` above is div(phi,k)'s
    bool limitedK,
    bool limitedOmega,
    scalar twoBykK,
    scalar twoBykOmega,
    const KOmegaSSTCoeffs& co,
    int keCheckEvery,
    bool linearUpwindK,
    bool linearUpwindOmega,
    bool nonOrth,
    scalar gradULimitK,
    bool gsK,
    bool gsEps,
    DeviceAMI* ami,
    DeviceCyclic* cyc,
    const scalar* gammaIntEff,
    int nutWall,
    AtmNutkWall atm,
    const ScalarDdt& kDdt,
    const ScalarDdt& sDdt,
    bool des,
    bool iddes,
    const DeviceBuffer<scalar>* hmax,
    const DeviceBuffer<scalar>* hwn,
    const DeviceBuffer<scalar>* rho,     // compressible: rho-weight the reactions and the diffusivity
    const DeviceBuffer<scalar>* muLam,   // compressible: laminar DYNAMIC viscosity mu [Pa s]
    const DeviceBuffer<scalar>* nuWallFace,   // compressible: nu = mu_b/rho_b per WALL face (OF nu(patchi))
    const DeviceBuffer<scalar>* rhoBnd,    // compressible: rho at boundary faces, for the volumetric flux
    const DeviceBuffer<scalar>* nutBnd,    // nut at boundary FACES -> DkEff/DomegaEff(patchi), as OF's laplacian uses
    const DeviceBuffer<scalar>* muBnd,
    const TurbScalarGradLimits& gradLim,
    const DeviceBuffer<label>*  fvoKMask,
    const DeviceBuffer<scalar>* fvoKVal,
    const DeviceBuffer<label>*  fvoEMask,
    const DeviceBuffer<scalar>* fvoEVal,     // compressible: mu at boundary faces (the +mu of rho*D+mu)
    const DeviceBuffer<scalar>* lesDelta,    // case `delta` (maxDeltaxyz); null = OF's cubeRootVol
    int nSweeps,                             // solvers/<field>/nSweeps; see the declaration
    bool gsSymmetric,
    scalar lapLimit,                         // see the declaration
    const DeviceBuffer<scalar>* kBndStored,
    const DeviceBuffer<scalar>* omegaBndStored,
    const std::function<void()>* kUpdateAtKEqn,
    const DeviceBuffer<scalar>* divUAbsolute,
    const DeviceBuffer<label>* omegaManipMask)
{
    requireTurbGradLimits(gradLim, "deviceKOmegaSSTCorrect");
    const int nC = dm.nCells;
    // BRAE_MEMX_TURB_RELEASE: each temporary back to the pool at its last read; not while a stage dump may read one later
    static const bool releaseAsked = memxTurbOn("BRAE_MEMX_TURB_RELEASE",
                                                "the kOmegaSST and kEpsilon closures' temporaries go back to the pool at "
                                                "their last read, before the solves");
    const bool rel = releaseAsked && !stageDumpActive();
    // production (raw GbyNu0) + G = nut*GbyNu0, divU, S2 (shared gradU = OF tgradU = grad(U) scheme).
    DeviceBuffer<scalar> gradU;
    deviceGradU(dm, dbU, Ux, Uy, Uz, gradU, ami, cyc, nullptr, gradLim.uLeastSq);   // interface-aware grad(U), the case's base scheme
    if (gradULimitK > 0.0) deviceCellLimitGradU(dm, dbU, Ux, Uy, Uz, gradU, gradULimitK, cyc, ami);   // grad(U) cellLimited (OF)
    DeviceBuffer<scalar> GbyNu0;
    deviceGByNuFromGradU(gradU, nC, GbyNu0);
    DeviceBuffer<scalar> G;
    deviceHadamard(G, nut, GbyNu0);
    // TWO divergences, because OF uses two different fluxes here and they only coincide at constant rho:
    //
    //   divPhi -- div of the flux the convection term carries (the MASS flux when compressible). This is
    //             what "bounded" subtracts: boundedConvectionScheme::fvmDiv is
    //             scheme.fvmDiv(faceFlux,vf) - fvm::Sp(fvc::surfaceIntegrate(faceFlux), vf).
    //   divU   -- div of the VOLUMETRIC flux, phi/interpolate(rho). This is the dilatation in the k and
    //             omega reactions: kOmegaSSTBase.C builds it from compressibleTurbulenceModel::phi(),
    //             which is phi_/fvc::interpolate(rho_) whenever phi_ is not already volumetric.
    //
    // Feeding the mass-flux divergence to the reactions makes the (2/3)divU term wrong by a factor of rho
    // wherever density varies -- invisible in an isothermal case, ~1% in k at a hot wall.
    DeviceBuffer<scalar> divPhi;
    deviceDiv(dm, phiInt, phiBnd, divPhi);
    if (ami && ami->n) interfaceAddDiv(*ami, dm.V, divPhi);
    if (cyc && cyc->n) interfaceAddDiv(*cyc, dm.V, divPhi);

    DeviceBuffer<scalar> divU;
    if (rho && rhoBnd && rhoBnd->size())
    {
        DeviceBuffer<scalar> rhoF;
        deviceInterpolate(dm, *rho, rhoF);
        const int nIf = dm.nInternalFaces;
        DeviceBuffer<scalar> phiVolInt;
        phiVolInt.resize(nIf);
        nuFromMuRhoK<<<nBlocks(nIf), TPB>>>(nIf, phiInt.data(), rhoF.data(), phiVolInt.data());
        cudaCheck(cudaGetLastError(), "phiVolInt");
        const int nB = static_cast<int>(phiBnd.size());
        DeviceBuffer<scalar> phiVolBnd;
        phiVolBnd.resize(nB);
        if (nB > 0) nuFromMuRhoK<<<nBlocks(nB), TPB>>>(nB, phiBnd.data(), rhoBnd->data(), phiVolBnd.data());
        cudaCheck(cudaGetLastError(), "phiVolBnd");
        deviceDiv(dm, phiVolInt, phiVolBnd, divU);
        // ...and the pair's faces, whose flux is the MASS flux too (interfaceAddDivVolumetric)
        if (ami && ami->n) interfaceAddDivVolumetric(*ami, *rho, dm.V, divU);
        if (cyc && cyc->n) interfaceAddDivVolumetric(*cyc, *rho, dm.V, divU);
    }
    else if (divUAbsolute)
    {
        deviceCopy(divU, *divUAbsolute);   // a moving mesh: the absolute flux's (see the declaration)
    }
    else
    {
        deviceCopy(divU, divPhi);   // incompressible: the two fluxes are the same field, bit-identical
    }
    if (divUAbsolute && rho && rhoBnd && rhoBnd->size())
    {
        throw std::runtime_error("brae: deviceKOmegaSSTCorrect: an absolute divU on a compressible mesh (no compressible solver moves its mesh)");
    }
    DeviceBuffer<scalar> S2;
    deviceS2(gradU, nC, S2);

    // omega's patches as the last evaluate left them. updateCoeffs below writes the wall cells and nothing evaluates after it, so
    // grad(omega) in CDkOmega reads the OLD value on a zeroGradient or symmetry face beside a wall cell and the new one on the wall
    // function's own (the mirror's omegaBndLast, kOmegaSST.cu). MEASURED (JUPITER job 2647231, 10,112 cells): CDkOmega 10.58 in
    // OpenFOAM and 5.40 here at a wall cell with a symmetry face, then k 3.05e-09 and omega 5.98e-11 after one iteration, which a
    // 30-iteration history took to Ux 1.5e-03. BRAE_CONTROL_SST_OMEGA_LIVE=1 reads the new cell on every face.
    // A caller that moved omega's coefficients before calling (pimpleStep's flux switch and mixing-length inlet) hands the
    // values from before that in omegaBndStored; evaluated here they would be the new coefficients'.
    const bool omegaStoredGiven = omegaBndStored && omegaBndStored->size() == static_cast<std::size_t>(dbOmega.n);
    const bool kStoredGiven = kBndStored && kBndStored->size() == static_cast<std::size_t>(dbK.n);
    DeviceBuffer<scalar> obvStored;
    if (omegaStoredGiven)
    {
        deviceCopy(obvStored, *omegaBndStored);
    }
    else
    {
        deviceBCValue(dbOmega, omega, obvStored);
    }
    // omega wall function FIRST (OF updateCoeffs before CDkOmega): omega0/G0, override omega & G at wall cells, so
    // grad(omega)/CDkOmega/F1/F2 and the reaction all see the wall-corrected omega (matches kOmegaSSTBase::correct).
    DeviceBuffer<scalar> omega0, G0;
    DeviceBuffer<scalar> nutwStored;
    deviceRefreshWallVelocity(wall, dbU, Ux, Uy, Uz);
    deviceWallOmegaG0(wall, k, Ux, Uy, Uz, nu, omega0, G0, co, nutWall, atm, nuWallFace,
                      deviceStoredWallNut(wall, nutBnd, nutwStored, "kOmegaSST"));
    overrideKernel<<<nBlocks(nC), TPB>>>(nC, wall.isWallCell.data(), G0.data(), omega0.data(), G.data(), omega.data(),
                                          wall.wallW.size() ? wall.wallW.data() : nullptr);
    if (rel)
    {
        G0.release();
        nutwStored.release();
    }

    // CDkOmega from grad(k), grad(omega); F1, F2.
    //
    // EACH GRADIENT THROUGH ITS OWN gradSchemes ENTRY: CDkOmega is (2*alphaOmega2)*(fvc::grad(k_) & fvc::grad(omega_))/omega_
    // (kOmegaSSTBase.C:557) and fvc::grad resolves grad(k) and grad(omega) by name, falling back to `default`. These were plain
    // Gauss linear whatever the case said. MEASURED on the coarse motorBike, cold, every solve tight (Arrhenius job 4860833):
    // with `grad(k) cellLimited Gauss linear 1; grad(omega) cellLimited Gauss linear 1;` brae's fields were bit-identical to
    // the case without them, while OpenFOAM's omega moved 3.4e-02 and k 6.1e-03 at iteration 1; without the entries the two
    // codes agree to 1.9e-13. cellLimitedGrad then evaluates the gradient's patch values from the LIMITED cell gradient
    // (cellLimitedGrad.C, correctBoundaryConditions after limitGradient), which is what F1's patch half reads below.
    // ...AND ACROSS A COUPLED PAIR: fvc::grad interpolates a cyclic's or AMI's face from the two sides' cells, as any coupled
    // patch's (surfaceInterpolationScheme.C, `coupled()`), and cellLimitedGrad folds the neighbour into the limiter's range.
    // These two gradients stopped at the pair, so a cell beside it summed its other faces alone: a uniform field read a
    // gradient of order value/h, CDkOmega came out large, F1 fell to ~0 and omega took a source the case does not have. On
    // pimpleFoam/RAS/rotatingFanInRoom omega in the cells beside the cyclicAMI was 0.165 after one step where OpenFOAM's is
    // 0.100, with k 1e-05 off (its source is capped), whatever the convection scheme, the outer correctors or the stored
    // patch values (Arrhenius 5970782, 5970876). The scalar transport's gradient has carried the pair since its own fix
    // (device_scalar_transport.cuh, interfaceAddGrad). CONTROL BRAE_CONTROL_SST_CD_UNCOUPLED=1: the pair left out, as before.
    static const bool cdUncoupled = std::getenv("BRAE_CONTROL_SST_CD_UNCOUPLED") != nullptr;
    const bool cdCyc = !cdUncoupled && cyc && cyc->n > 0;
    const bool cdAmi = !cdUncoupled && ami && ami->n > 0;
    // the limiter's range across the pair: the neighbour's (AMI-interpolated) cell value, a scalar not being transformed
    auto cdInterfaces = [&](const DeviceBuffer<scalar>& f, DeviceBuffer<scalar>& cycNbr, DeviceBuffer<scalar>& amiNbr,
                            CellLimitInterface* ifs) -> int
    {
        int n = 0;
        DeviceBuffer<scalar> empty;
        if (cdCyc)
        {
            deviceCyclicNbrValue(*cyc, f, empty, empty, empty, 0, cycNbr);
            ifs[n++] = { cyc->n, cyc->ownCell.data(), cycNbr.data(), cyc->dOwnX.data(), cyc->dOwnY.data(), cyc->dOwnZ.data() };
        }
        if (cdAmi)
        {
            deviceAmiInterpolate(*ami, f, amiNbr);
            ifs[n++] = { ami->n, ami->ownCell.data(), amiNbr.data(), ami->dOwnX.data(), ami->dOwnY.data(), ami->dOwnZ.data() };
        }
        return n;
    };
    const scalar kCdLimit = turbGradControl().cd ? scalar(0) : gradLim.kField;
    const scalar oCdLimit = turbGradControl().cd ? scalar(0) : gradLim.eField;
    DeviceBuffer<scalar> kbv;
    if (kStoredGiven)
    {
        deviceCopy(kbv, *kBndStored);
    }
    else
    {
        deviceBCValue(dbK, k, kbv);
    }
    // CDkOmega's fvc::grad(k) and fvc::grad(omega) (kOmegaSSTBase.C:557) under their own entries: leastSquares where it
    // resolves so (leastSquaresGrad.C), the cellLimited pass below then limiting it; the fit carries no coupled face
    if ((gradLim.kFieldLeastSq || gradLim.eFieldLeastSq) && ((cyc && cyc->n > 0) || (ami && ami->n > 0)))
    {
        throw std::runtime_error("brae: kOmegaSST's grad(k) or grad(omega) resolves to `leastSquares` on a mesh with a cyclic "
                                 "or cyclicAMI interface, which the least-squares fit does not carry here.");
    }
    DeviceBuffer<scalar> kgx, kgy, kgz;
    if (gradLim.kFieldLeastSq)
    {
        deviceLeastSquaresGrad(dm, k, kbv, kgx, kgy, kgz);
    }
    else
    {
        deviceGaussGrad(dm, k, kbv, kgx, kgy, kgz);
    }
    if (cdCyc) interfaceAddGrad(*cyc, k, dm.V, kgx, kgy, kgz);
    if (cdAmi) interfaceAddGrad(*ami, k, dm.V, kgx, kgy, kgz);
    if (kCdLimit > scalar(0))
    {
        CellLimitInterface ifs[2];
        DeviceBuffer<scalar> cycNbr, amiNbr;
        const int nIfs = cdInterfaces(k, cycNbr, amiNbr, ifs);
        deviceCellLimitGrad(dm, k, kbv, kgx, kgy, kgz, kCdLimit, nIfs ? ifs : nullptr, nIfs);
    }
    DeviceBuffer<scalar> obv;
    deviceBCValue(dbOmega, omega, obv);
    static const bool omegaLive = std::getenv("BRAE_CONTROL_SST_OMEGA_LIVE") != nullptr;
    if (!omegaLive) deviceBCKeepStored(dbOmega, obvStored, obv);
    if (rel)
    {
        obvStored.release();
    }
    DeviceBuffer<scalar> ogx, ogy, ogz;
    if (gradLim.eFieldLeastSq)
    {
        deviceLeastSquaresGrad(dm, omega, obv, ogx, ogy, ogz);
    }
    else
    {
        deviceGaussGrad(dm, omega, obv, ogx, ogy, ogz);
    }
    if (cdCyc) interfaceAddGrad(*cyc, omega, dm.V, ogx, ogy, ogz);
    if (cdAmi) interfaceAddGrad(*ami, omega, dm.V, ogx, ogy, ogz);
    if (oCdLimit > scalar(0))
    {
        CellLimitInterface ifs[2];
        DeviceBuffer<scalar> cycNbr, amiNbr;
        const int nIfs = cdInterfaces(omega, cycNbr, amiNbr, ifs);
        deviceCellLimitGrad(dm, omega, obv, ogx, ogy, ogz, oCdLimit, nIfs ? ifs : nullptr, nIfs);
    }
    if (stageDumpActive() && stageDumpFirstOnly("sstGradKOmega"))
    {
        stageDump3("stage_sstGradKfield", kgx, kgy, kgz);
        stageDump3("stage_sstGradOmega", ogx, ogy, ogz);
    }
    DeviceBuffer<scalar> CD;
    deviceCDkOmega(kgx, kgy, kgz, ogx, ogy, ogz, omega, co.alphaOmega2, CD);
    DeviceBuffer<scalar> F1;
    // F1/F2 blend on the KINEMATIC laminar viscosity, the diffusivity wants the DYNAMIC one. Only mu is
    // passed in; nu = mu/rho is derived here so the two can never drift apart at the call site.
    DeviceBuffer<scalar> nuCellBuf;
    const DeviceBuffer<scalar>* nuCell = nullptr;
    if (rho && muLam)
    {
        const int nCk = static_cast<int>(muLam->size());
        nuCellBuf.resize(nCk);
        nuFromMuRhoK<<<nBlocks(nCk), TPB>>>(nCk, muLam->data(), rho->data(), nuCellBuf.data());
        cudaCheck(cudaGetLastError(), "nuFromMuRho");
        nuCell = &nuCellBuf;
    }
    deviceF1(k, omega, y, CD, nu, co, F1, gammaIntEff != nullptr, nuCell);   // LM: F1=max(F1,F3) near-wall override
    DeviceBuffer<scalar> F2;
    deviceF2(k, omega, y, nu, co, F2, nuCell);
    // FDES = lRAS/dTilda scales the k destruction below; it stays empty without DES (plain kOmegaSST)
    DeviceBuffer<scalar> FDES;
    // kOmegaSSTDES and kOmegaSSTDDES take OpenFOAM's dTilda after the omega solve (below, before the k equation). CONTROL
    // BRAE_CONTROL_DES_F2_SHIELDING=1: the factor this closure computed before, max(lRAS/(CDES delta) (1 - F2), 1) from the
    // omega before its solve -- a shielding OpenFOAM's kOmegaSSTDDES does not have; see tests/pimple_des_step_vs_openfoam.sh
    static const bool desF2Shielding = std::getenv("BRAE_CONTROL_DES_F2_SHIELDING") != nullptr;
    if (des && iddes && !(hmax && hwn))
        throw std::runtime_error("brae: kOmegaSSTIDDES's closure was handed no hmax or hwn; refusing to run the DES length scale");
    const bool iddesHere = des && iddes && hmax && hwn;
    const bool iddesOld = iddesHere && sstIddesOldCoeffs();
    if (des)
    {
        if (iddesOld)   // the control's IDDES length scale, from the omega before its solve
            deviceKOmegaSSTIDDESfactor(nC, k, omega, F1, gradU, nut, y, *hmax, *hwn, nu, co, FDES);
        else if (desF2Shielding && !iddesHere)
            deviceKOmegaSSTDESfactor(nC, k, omega, dm.V, F1, F2, co, FDES, lesDelta);
    }

    // blends, limited production-by-nu, DomegaEff.
    DeviceBuffer<scalar> gamma;
    deviceBlend(F1, co.gamma1, co.gamma2, gamma);
    DeviceBuffer<scalar> beta;
    deviceBlend(F1, co.beta1,  co.beta2,  beta);
    // the DES family's GbyNu is GbyNu0, unlimited (kOmegaSSTDES.C:154-163, kOmegaSSTDDES.C:124-133)
    // CONTROL BRAE_CONTROL_DES_GBYNU_LIMITED=1: kOmegaSSTBase's limit (kOmegaSSTBase.C:183-196) under DES too
    static const bool desGbyNuLimited = std::getenv("BRAE_CONTROL_DES_GBYNU_LIMITED") != nullptr;
    const bool gbyNuLimited = !des || desGbyNuLimited || iddesOld;
    DeviceBuffer<scalar> GbyNu0lim;
    if (gbyNuLimited) deviceGbyNuLimit(GbyNu0, omega, F2, S2, co, GbyNu0lim);
    const DeviceBuffer<scalar>& GbyNuOmega = gbyNuLimited ? GbyNu0lim : GbyNu0;
    // F2 is computed again for correctNut, from the solved fields; GbyNu0 is the omega equation's own under the DES family
    if (rel)
    {
        if (gbyNuLimited)
        {
            GbyNu0.release();
        }
        F2.release();
    }
    DeviceBuffer<scalar> DomegaEff;
    deviceDEff(F1, nut, co.alphaOmega1, co.alphaOmega2, rho ? scalar(0) : nu, DomegaEff);
    if (rho && muLam) scaleDEffCompressible(*rho, *muLam, DomegaEff);

    // omega equation (loose solve) with the near-wall setValues constraint (omega0)
    // OF's laplacian(alpha*rho*DomegaEff, omega) uses the PATCH diffusivity, DomegaEff(patchi) =
    // alphaOmega(F1_b)*nut_b + nu_b -- not the adjacent cell's. Same correction that took kEpsilon from
    // 5e-3 to 1e-13. F1 is taken at the adjacent cell: OF evaluates alphaOmega(F1) as a volScalarField
    // whose boundary is F1's boundary, and F1 is a calculated field, so its patch value is the assigned
    // expression; using the cell F1 is an approximation ONLY in the blend factor, not in nut_b itself.
    DeviceBuffer<scalar> DomB, DkB;
    if (nutBnd && nutBnd->size())
    {
        const int nB = static_cast<int>(nutBnd->size());
        // F1 extrapolated from the adjacent cell. NOT deviceBCValue(dbOmega, F1, ...) -- that applies
        // OMEGA's boundary conditions to F1, so a fixedValue omega inlet returns omega's refValue (400)
        // where F1 must lie in [0,1]. Measured: that made omega 100x worse (3.1e-5 -> 3.2e-3).
        DeviceBuffer<scalar> F1b;
        F1b.resize(nB);
        gatherCellToFaceK<<<nBlocks(nB), TPB>>>(nB, dbOmega.faceCell.data(), F1.data(), F1b.data());
        cudaCheck(cudaGetLastError(), "F1b");
        // kOmegaSST (DES, DDES, IDDES and kOmegaSSTLM with it), incompressible and compressible. The
        // compressible closure took the cell's F1 on every boundary face: F1's 500 nu/(y^2 omega) is this->mu()/this->rho_ there,
        // mu_b/rho_b per face, which the kernel took as one scalar. The rhoSimpleFoam mirror's closure measured what that costs
        // (kOmegaSST_cpp.cuh, F1Boundary): on rhoSST's inlet OpenFOAM's patch F1 0.5220 against the cells' 0.5291, the seed of a
        // residual from iteration 2. CONTROL BRAE_CONTROL_SST_F1_CELL=1: the cell's F1, as before.
        DeviceBuffer<scalar> nuFace;
        if (rho && !gammaIntEff)
        {
            if (!rhoBnd || !muBnd || rhoBnd->size() != F1b.size() || muBnd->size() != F1b.size())
            {
                throw std::runtime_error(
                    "brae: the compressible kOmegaSST closure needs rho and mu on every boundary face for F1's patch value "
                    "(kOmegaSSTBase.C F1, this->mu()/this->rho_), and was given none");
            }
            nuFace.resize(nB);
            nuFromMuRhoK<<<nBlocks(nB), TPB>>>(nB, muBnd->data(), rhoBnd->data(), nuFace.data());
            cudaCheck(cudaGetLastError(), "nu on the boundary faces");
        }
        deviceF1OnPatch(dbK, dbOmega, dbU, kbv, obv, y, k, omega, kgx, kgy, kgz, ogx, ogy, ogz, F1, nu, co, wall.isWallFace, F1b,
                        rho ? &nuFace : nullptr, gammaIntEff != nullptr);
        if (stageDumpActive() && stageDumpFirstOnly("sstF1b"))
        {
            stageDump("stage_sstF1", F1);
            stageDump("stage_sstF1b", F1b);
            stageDump("stage_sstCD", CD);
        }
        DomB.resize(nB); DkB.resize(nB);
        deviceDEff(F1b, *nutBnd, co.alphaOmega1, co.alphaOmega2, rho ? scalar(0) : nu, DomB);
        deviceDEff(F1b, *nutBnd, co.alphaK1,     co.alphaK2,     rho ? scalar(0) : nu, DkB);
        if (rho && rhoBnd && muBnd && muBnd->size())
        {
            scaleDEffCompressible(*rhoBnd, *muBnd, DomB);
            scaleDEffCompressible(*rhoBnd, *muBnd, DkB);
        }
    }
    // CDkOmega and F1's patch half were the gradients' last readers; grad(U)'s is the DES length scale after the omega
    // solve, where it takes one
    const bool desAfterOmega = (des && !iddesHere && !desF2Shielding) || (iddesHere && !iddesOld);
    if (rel)
    {
        for (DeviceBuffer<scalar>* g : {&kgx, &kgy, &kgz, &ogx, &ogy, &ogz})
        {
            g->release();
        }
        if (!kStoredGiven)
        {
            kbv.release();
        }
        if (!desAfterOmega)
        {
            gradU.release();
        }
    }
    // linearUpwind.C:94 grads vf.component(cmpt), whose patches are copies of the stored values, and correctedSnGrad.C:52 reads vf's:
    // the wall cells above changed and nothing evaluated, so this gradient reads what CDkOmega's did. MEASURED (pitzDailySST cold, tight,
    // job 4844884): a live zeroGradient outlet at the wall corner put the outlet column 0.18% out in iteration 1, U and p still 1e-13.
    static const bool gradLive = std::getenv("BRAE_CONTROL_TURB_GRAD_LIVE") != nullptr;
    const bool luStored = !gradLive && !omegaLive;
    // omega's own equation sets what it can reach: solvers/common/solution_health.cuh.
    secondFieldLimit().limit = std::max(deviceFixedFaceMax(dbOmega, obv), std::sqrt(std::max(co.gamma1 / co.beta1, co.gamma2 / co.beta2) * deviceFieldMax(S2)));
    // grad(k) and grad(omega) as the two equations take them: the corrected laplacian's non-orthogonal correction
    // (correctedSnGrad.C:52-55) and limitedLinear's limiter (LimitedScheme.C:56). Both ran unlimited; the linearUpwind
    // each div entry names is its own slot, and omega's used to be k's.
    const scalar kEqnGradLimit = turbGradControl().eqn ? scalar(0) : gradLim.kField;
    const scalar oEqnGradLimit = turbGradControl().eqn ? scalar(0) : gradLim.eField;
    deviceSolveScalarTransport(dm, dbOmega, omega, "omega", DomegaEff, phiInt, phiBnd, divPhi, boundedEps, limitedOmega, linearUpwindOmega, nonOrth, twoBykOmega,
                               relaxOmega, omegaStop, keCheckEvery, gsEps,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){ deviceOmegaReaction(dm.V, gamma, beta, GbyNuOmega, F1, CD, omega, divU, diag, src, rho); },
                               &wall, &omega0, ami, cyc, sDdt, DomB.size() ? &DomB : nullptr, gradLim.eLU,
                               true, fvoEMask, fvoEVal,
                               // limField/limGrad* null (a scalar builds its own limiter), precon null
                               // (Jacobi), then nSweeps -- the case's own smoothSolver sweep count.
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, nSweeps, gsSymmetric,
                               /*boundFloor*/co.omegaMin, oEqnGradLimit, luStored ? &obv : nullptr, lapLimit,
                               /*fieldGrad*/nullptr, nullptr, nullptr, gradLim.eLULeastSq, gradLim.eFieldLeastSq,
                               omegaManipMask);

    // deviceSolveScalarTransport just bound omega, as it binds every transported field here: a second bound would find
    // nothing below the floor and forget bound.C:59's patch half (deviceBoundCap).

    if (rel)
    {
        for (DeviceBuffer<scalar>* b : {&gamma, &beta, &GbyNu0lim, &DomegaEff, &DomB, &CD, &omega0, &obv})
        {
            b->release();
        }
    }

    // kOmegaSSTDES / kOmegaSSTDDES: kEqn's epsilonByk = sqrt(k)/dTilda, from the omega just solved (kOmegaSSTBase.C:600)
    if (des && !iddesHere && !desF2Shielding)
        deviceKOmegaSSTDESdTildaFactor(nC, k, omega, dm.V, F1, gradU, nut, y, nu, co, FDES, lesDelta);
    if (iddesHere && !iddesOld)
        deviceKOmegaSSTIDDESdTildaFactor(nC, k, omega, F1, gradU, nut, y, *hmax, *hwn, nu, co, FDES);
    if (rel)
    {
        gradU.release();
    }

    // k's updateCoeffs, where kEqn's fvMatrix constructor runs it (kOmegaSSTBase.C:600), after F1's patch half and the omega
    // equation read k's boundary as the last updateCoeffs left it
    if (kUpdateAtKEqn && *kUpdateAtKEqn)
    {
        (*kUpdateAtKEqn)();
        // ...which may have moved the stored values themselves: a fixedValue kind's updateCoeffs assigns its patch value,
        // and kEqn's gradients read it (the driver's kUpdate writes those faces into kBndStored; the rest are as taken)
        if (kStoredGiven)
        {
            deviceCopy(kbv, *kBndStored);
        }
    }

    // k equation (loose solve)
    DeviceBuffer<scalar> DkEff;
    // CONTROL BRAE_CONTROL_TURB_RELEASE_EARLY=1: F1 released before its last read
    static const bool releaseEarly = std::getenv("BRAE_CONTROL_TURB_RELEASE_EARLY") != nullptr;
    if (rel && releaseEarly)
    {
        F1.release();
    }
    deviceDEff(F1, nut, co.alphaK1, co.alphaK2, rho ? scalar(0) : nu, DkEff);
    if (rho && muLam) scaleDEffCompressible(*rho, *muLam, DkEff);
    if (rel)
    {
        F1.release();
    }
    deviceSolveScalarTransport(dm, dbK, k, "k", DkEff, phiInt, phiBnd, divPhi, bounded, limitedK, linearUpwindK, nonOrth, twoBykK,
                               relaxK, kStop, keCheckEvery, gsK,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){ deviceKReactionSST(dm.V, k, omega, G, divU, co, diag, src, gammaIntEff, des ? &FDES : nullptr, rho); },
                               nullptr, nullptr, ami, cyc, kDdt, DkB.size() ? &DkB : nullptr, gradLim.kLU,
                               true, fvoKMask, fvoKVal,
                               // limField/limGrad* null (a scalar builds its own limiter), precon null
                               // (Jacobi), then nSweeps -- the case's own smoothSolver sweep count.
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, nSweeps, gsSymmetric,
                               /*boundFloor*/co.kMin, kEqnGradLimit, kStoredGiven ? &kbv : nullptr, lapLimit,
                               /*fieldGrad*/nullptr, nullptr, nullptr, gradLim.kLULeastSq, gradLim.kFieldLeastSq);

    // correctNut (Bradshaw): nut = a1*k / max(a1*omega, b1*F2*sqrt(S2)).
    //
    // F2 is RECOMPUTED here from the just-solved, just-bounded k and omega. OF's correctNut is
    //     nut_ = a1_*k_/max(a1_*omega_, b1_*F23()*sqrt(S2));            (kOmegaSSTBase.C:123)
    // where F23() is a FRESH call, so F2 is evaluated with the post-solve fields; only S2 is the stale
    // pre-solve one, and OF passes that in deliberately as an argument.
    //
    // brae used the F2 computed above (line ~974) from the PRE-solve k/omega, pairing a stale F2 with
    // post-solve k and omega. F2 is a function of BOTH fields, so that is a one-iteration lag in the
    // k<->omega coupling: in the shear-limited branch nut = a1*k/(b1*F2*sqrt(S2)) is directly
    // proportional to 1/F2, and the resulting nut feeds G and DkEff/DomegaEff on the next iteration --
    // a lagged feedback loop between the two equations.
    //
    // Invisible at convergence (F2_stale == F2_fresh there), so neither the converged-field gates nor a
    // one-iteration-from-developed-state reproducer can see it. It only bites in the transient, which is
    // exactly the regime a second-order convection scheme sharpens: pitzDaily kOmegaSST with
    // linearUpwind on BOTH k and omega converged to 5e-5 and then went unstable, while either scalar
    // alone was fine -- the signature of a coupling term, not of either equation.
    deviceF2(k, omega, y, nu, co, F2, nuCell);
    deviceNutSST(k, omega, F2, S2, co, nut);
}


// kOmegaSSTLM (Langtry-Menter gamma-ReThetat transition); its constants are the case's (KOmegaSSTLMCoeffs).
namespace {
// OpenFOAM's SMALL (doubleScalar.H: 1.0e-15), which is what kOmegaSSTLM's deltaU_ and deltaMin are built
// from -- NOT VSMALL (1e-300) and not an arbitrary tiny number. Us appears SQUARED in a denominator and
// delta sits under y in y/delta, so the value of the floor is part of the model where the flow stagnates.
constexpr scalar LM_SMALL = 1.0e-15;
// A hang guard, not the model: OpenFOAM iterates lambda without a cap.
constexpr int LM_LAMBDA_HARD_CAP = 1000;
}

// DReThetatEff = sigmaThetat*(nut + nu)  (NOT nut/sigma + nu, depsKernel can't express this).
__global__
void lmReDiffKernel(int nC, const scalar* __restrict__ nut, scalar sigma, scalar nu, scalar* __restrict__ D)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) D[c] = sigma*(nut[c] + nu);
}


// diag += V*sp ; source += V*su  (apply a precomputed semi-implicit reaction).
__global__
void lmAddReactionKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ sp,
    const scalar* __restrict__ su,
    scalar* __restrict__ diag,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    diag[c] += V[c] * sp[c];
    source[c] += V[c] * su[c];
}


// per-cell strain helpers from the OF-convention gradU tensor (t[i*3+j] = dU_j/dx_i).
__device__ __forceinline__
void lmStrain(const scalar* t, scalar ux, scalar uy, scalar uz, scalar deltaU,
              scalar& S, scalar& Omega, scalar& Us, scalar& dUsds)
{
    scalar symSq = 0.0, skSq = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const scalar sy = 0.5*(t[i*3+j]+t[j*3+i]), sk = 0.5*(t[i*3+j]-t[j*3+i]);
            symSq += sy*sy;
            skSq += sk*sk;
        }
    S = sqrt(2.0*symSq);
    Omega = sqrt(2.0*skSq);
    Us = fmax(sqrt(ux*ux+uy*uy+uz*uz), deltaU);
    const scalar Uv[3] = {ux, uy, uz};
    scalar num = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            num += Uv[i]*Uv[j]*t[i*3+j];
    dUsds = num/(Us*Us);
}


// Fthetat (OF kOmegaSSTLM::Fthetat), uses the lagged gammaInt; reused by both the ReThetat source and gammaSep.
__device__ __forceinline__
scalar lmFthetat(scalar S, scalar Omega, scalar Us, scalar nu, scalar y, scalar om,
                 scalar ReThetat, scalar gammaInt, scalar ce2)
{
    const scalar delta = fmax(375.0*Omega*nu*ReThetat*y/(Us*Us), LM_SMALL);
    const scalar ReOmega = y*y*om/nu;
    const scalar Fwake = exp(-(ReOmega/1e5)*(ReOmega/1e5));
    scalar ywd = y/delta; ywd *= ywd; ywd *= ywd;   // (y/delta)^4
    const scalar invCe2 = 1.0/ce2, b = (gammaInt - invCe2)/(1.0 - invCe2);
    return fmin(fmax(Fwake*exp(-ywd), 1.0 - b*b), 1.0);
}


// ReThetac(ReThetat) and Flength(ReThetat) empirical correlations (OF).
__device__ __forceinline__
scalar lmReThetac(scalar R)
{
    return (R <= 1870.0) ? R - 396.035e-2 + 120.656e-4*R - 868.230e-6*R*R + 696.506e-9*R*R*R - 174.105e-12*R*R*R*R
                         : R - 593.11 - 0.482*(R - 1870.0);
}


__device__ __forceinline__
scalar lmFlength(scalar R, scalar y, scalar om, scalar nu)
{
    scalar Fl;
    if (R < 400.0)       Fl = 398.189e-1 - 119.270e-4*R - 132.567e-6*R*R;
    else if (R < 596.0)  Fl = 263.404 - 123.939e-2*R + 194.548e-5*R*R - 101.695e-8*R*R*R;
    else if (R < 1200.0) Fl = 0.5 - 3e-4*(R - 596.0);
    else                 Fl = 0.3188;
    const scalar fs = y*y*om/(200.0*nu);
    const scalar Fsub = exp(-(fs*fs));
    return Fl*(1.0 - Fsub) + 40.0*Fsub;
}


// ReThetat reaction prep: ReThetat0 Newton loop + Pthetat; outputs sp=Pthetat, su=Pthetat*ReThetat0, and Fthetat.
__global__
void lmReThetatPrepKernel(
    int nC,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ y,
    const scalar* __restrict__ ReThetat,
    const scalar* __restrict__ gammaInt,
    scalar nu,
    scalar cThetat,
    scalar ce2,
    scalar deltaU,
    scalar lambdaErr,
    scalar* __restrict__ Fth,
    scalar* __restrict__ sp,
    scalar* __restrict__ su,
    int* __restrict__ maxIterOut)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q*nC+c];
    scalar S, Omega, Us, dUsds;
    lmStrain(t, Ux[c], Uy[c], Uz[c], deltaU, S, Omega, Us, dUsds);
    const scalar kc = k[c], nuc = nu, yc = y[c], omc = om[c], ret = ReThetat[c], gi = gammaInt[c];
    const scalar Tu = fmax(100.0*sqrt((2.0/3.0)*kc)/Us, 0.027);
    scalar lambda = 0.0, thetat = 0.0;
    int iter = 0;
    for (;;)
    {
        const scalar lam0 = lambda;
        scalar Fl;
        if (Tu <= 1.3)
        {
            Fl = (dUsds <= 0.0) ? 1.0 - (-12.986*lambda - 123.66*lambda*lambda - 405.689*lambda*lambda*lambda)*exp(-pow(Tu/1.5, 1.5))
                                : 1.0 + 0.275*(1.0 - exp(-35.0*lambda))*exp(-Tu/0.5);
            thetat = (1173.51 - 589.428*Tu + 0.2196/(Tu*Tu))*Fl*nuc/Us;
        }
        else
        {
            Fl = (dUsds <= 0.0) ? 1.0 - (-12.986*lambda - 123.66*lambda*lambda - 405.689*lambda*lambda*lambda)*exp(-pow(Tu/1.5, 1.5))
                                : 1.0 + 0.275*(1.0 - exp(-35.0*lambda))*exp(-2.0*Tu);
            thetat = 331.50*pow(Tu - 0.5658, -0.671)*Fl*nuc/Us;
        }
        lambda = fmin(fmax(thetat*thetat/nuc*dUsds, -0.1), 0.1);
        ++iter;
        // OpenFOAM's loop is `do { ... } while (lambdaErr > lambdaErr_)` with NO cap -- maxLambdaIter is
        // only the threshold past which it WARNS. Stopping at maxLambdaIter would return a lambda that
        // has not met the case's own lambdaErr, which is a different correlation, silently. So the cap
        // here is a hang guard set far above any converging cell, and the count is reported so the host
        // can warn exactly where OpenFOAM warns and refuse where OpenFOAM would spin.
        if (fabs(lambda - lam0) <= lambdaErr || iter >= LM_LAMBDA_HARD_CAP) break;
    }
    if (maxIterOut) atomicMax(maxIterOut, iter);
    const scalar ReThetat0 = fmax(thetat*Us/nuc, 20.0);
    const scalar Fthetat = lmFthetat(S, Omega, Us, nuc, yc, omc, ret, gi, ce2);
    Fth[c] = Fthetat;
    const scalar Pthetat = (cThetat/(500.0*nuc/(Us*Us)))*(1.0 - Fthetat);   // cThetat/t, t=500*nu/Us^2
    sp[c] = Pthetat;
    su[c] = Pthetat*ReThetat0;
}


// gammaInt reaction prep: Pgamma, Egamma -> sp=ce1*Pgamma+ce2*Egamma, su=Pgamma+Egamma.
__global__
void lmGammaPrepKernel(
    int nC,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ y,
    const scalar* __restrict__ ReThetat,
    const scalar* __restrict__ gammaInt,
    scalar nu,
    scalar ca1,
    scalar ca2,
    scalar ce1,
    scalar ce2,
    scalar deltaU,
    scalar* __restrict__ sp,
    scalar* __restrict__ su)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q*nC+c];
    scalar S, Omega, Us, dUsds;
    lmStrain(t, Ux[c], Uy[c], Uz[c], deltaU, S, Omega, Us, dUsds);
    const scalar kc = k[c], omc = om[c], yc = y[c], gi = gammaInt[c];
    const scalar ReThetac = lmReThetac(ReThetat[c]);
    const scalar Rev = yc*yc*S/nu, RT = kc/(nu*omc);
    const scalar Fonset1 = Rev/(2.193*ReThetac);
    const scalar Fonset2 = fmin(fmax(Fonset1, Fonset1*Fonset1*Fonset1*Fonset1), 2.0);
    const scalar Fonset3 = fmax(1.0 - (RT/2.5)*(RT/2.5)*(RT/2.5), 0.0);
    const scalar Fonset = fmax(Fonset2 - Fonset3, 0.0);
    const scalar Fturb = exp(-(0.25*RT)*(0.25*RT)*(0.25*RT)*(0.25*RT));
    const scalar Pgamma = ca1*lmFlength(ReThetat[c], yc, omc, nu)*S*sqrt(gi*Fonset);
    const scalar Egamma = ca2*Omega*Fturb*gi;
    sp[c] = ce1*Pgamma + ce2*Egamma;
    su[c] = Pgamma + Egamma;
}


// gammaIntEff = max(gammaInt, gammaSep); gammaSep = min(2*max(Rev/(3.235*ReThetac)-1,0)*Freattach, 2)*Fthetat.
__global__
void lmGammaEffKernel(
    int nC,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ k,
    const scalar* __restrict__ om,
    const scalar* __restrict__ y,
    const scalar* __restrict__ ReThetat,
    const scalar* __restrict__ gammaInt,
    const scalar* __restrict__ Fth,
    scalar nu,
    scalar deltaU,
    scalar* __restrict__ gammaIntEff)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q*nC+c];
    scalar S, Omega, Us, dUsds;
    lmStrain(t, Ux[c], Uy[c], Uz[c], deltaU, S, Omega, Us, dUsds);
    const scalar ReThetac = lmReThetac(ReThetat[c]);
    const scalar Rev = y[c]*y[c]*S/nu, RT = k[c]/(nu*om[c]);
    const scalar Freattach = exp(-(RT/20.0)*(RT/20.0)*(RT/20.0)*(RT/20.0));
    const scalar gammaSep = fmin(2.0*fmax(Rev/(3.235*ReThetac) - 1.0, 0.0)*Freattach, 2.0)*Fth[c];
    gammaIntEff[c] = fmax(gammaInt[c], gammaSep);
}



// The lambda fixed point is the one part of this model that ITERATES per cell, and OpenFOAM neither caps
// it nor stops on it -- it warns past maxLambdaIter and carries on. Reproducing that on a GPU needs a
// hang guard, so the kernel caps at LM_LAMBDA_HARD_CAP and reports the worst count: past maxLambdaIter
// brae warns exactly where OpenFOAM warns, and at the hard cap it REFUSES, because a lambda that never
// met the case's own lambdaErr is a different correlation and silently returning it is the substitution
// this port exists to eliminate.
void lmLaunchReThetatPrep(
    int nC, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, scalar nu,
    const KOmegaSSTLMCoeffs& lm,
    DeviceBuffer<scalar>& Fth, DeviceBuffer<scalar>& spR, DeviceBuffer<scalar>& suR)
{
    Fth.resize(nC); spR.resize(nC); suR.resize(nC);
    DeviceBuffer<label> worst;
    worst.copyFrom(std::vector<label>(1, 0));
    lmReThetatPrepKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), Ux.data(), Uy.data(), Uz.data(),
        k.data(), omega.data(), y.data(), ReThetat.data(), gammaInt.data(), nu,
        lm.cThetat, lm.ce2, LM_SMALL, lm.lambdaErr,
        Fth.data(), spR.data(), suR.data(), worst.data());
    cudaCheck(cudaGetLastError(), "lmReThetatPrep");
    const label used = worst.host()[0];
    if (used >= LM_LAMBDA_HARD_CAP)
        throw std::runtime_error(
            "brae: kOmegaSSTLM's lambda iteration did not reach lambdaErr in "
            + std::to_string(LM_LAMBDA_HARD_CAP) + " iterations. OpenFOAM iterates this loop without a "
            "cap, so returning the partly-converged lambda would run a different ReThetat0 correlation "
            "than the case asks for. Refusing rather than substituting it.");
    if (used > lm.maxLambdaIter)
    {
        static int warned = 0;
        if (!warned++)
            std::fprintf(stderr, "brae WARNING: kOmegaSSTLM lambda iterations (%d) exceed maxLambdaIter "
                                 "(%d)\n", (int)used, lm.maxLambdaIter);
    }
}

void deviceKOmegaSSTLMCorrect(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBoundary& dbReThetat,
    const DeviceBoundary& dbGammaInt,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    const DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& y,
    DeviceBuffer<scalar>& ReThetat,
    DeviceBuffer<scalar>& gammaInt,
    DeviceBuffer<scalar>& gammaIntEff,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& phiBnd,
    scalar nu,
    const KOmegaSSTLMCoeffs& lm,
    scalar relaxReThetat,
    scalar relaxGammaInt,
    scalar tol,
    scalar relTolKE,
    int keCheckEvery,
    bool bounded,
    bool nonOrth,
    bool gsEps,
    DeviceAMI* ami,
    DeviceCyclic* cyc,
    const ScalarDdt& reDdt,
    const ScalarDdt& giDdt,
    // div(phi,ReThetat) and div(phi,gammaInt). T3A asks for `bounded Gauss linearUpwind grad` on both,
    // which is a DIFFERENT matrix from upwind -- upwind's, plus a deferred gradient correction on the
    // source. Running upwind under the case's own scheme name was worth a factor of 12 on the _cpp
    // reference's end-to-end error, so it is threaded through rather than assumed.
    bool limitedLinear,
    bool linearUpwind,
    bool gsSymmetric,
    scalar lapLimit,
    bool gradULeastSq,
    const DeviceBuffer<scalar>* nutBnd,
    const ScalarSolveSettings* reThetatSolve,
    const ScalarSolveSettings* gammaIntSolve,
    scalar gradULimitK,
    scalar reThetatGradLimitK,
    scalar gammaIntGradLimitK,
    scalar reThetatLULimitK,
    scalar gammaIntLULimitK)
{
    const int nC = dm.nCells;
    // a caller that hands no entry: the pair's tolerance and relTol, capped at kUnreadEntryMaxIter. The colour rule
    // does not take this model.
    const ScalarSolveSettings pairSolve{ScalarStopRule{tol, relTolKE, kUnreadEntryMaxIter, 0}, gsEps, gsSymmetric, 1};
    const ScalarSolveSettings& reS = reThetatSolve ? *reThetatSolve : pairSolve;
    const ScalarSolveSettings& giS = gammaIntSolve ? *gammaIntSolve : pairSolve;
    DeviceBuffer<scalar> gradU;
    deviceGradU(dm, dbU, Ux, Uy, Uz, gradU, ami, cyc, nullptr, gradULeastSq);   // kOmegaSSTLM.C:517, the case's base scheme
    // ...and its limiter. CONTROL BRAE_CONTROL_LM_GRADU_UNLIMITED=1: the transition sources on an unlimited grad(U)
    static const bool gradUUnlimited = std::getenv("BRAE_CONTROL_LM_GRADU_UNLIMITED") != nullptr;
    if (gradUUnlimited)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("CONTROL BRAE_CONTROL_LM_GRADU_UNLIMITED INJECTED: kOmegaSSTLM's transition sources take an "
                        "unlimited grad(U); this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
    }
    if (gradULimitK > 0.0 && !gradUUnlimited) deviceCellLimitGradU(dm, dbU, Ux, Uy, Uz, gradU, gradULimitK, cyc, ami);
    DeviceBuffer<scalar> divU;
    deviceDiv(dm, phiInt, phiBnd, divU);
    if (ami && ami->n) interfaceAddDiv(*ami, dm.V, divU);
    if (cyc && cyc->n) interfaceAddDiv(*cyc, dm.V, divU);

    // ReThetat: DReThetatEff = sigmaThetat*(nut+nu); reaction = Pthetat*ReThetat0 - Sp(Pthetat). Fthetat stored for gammaSep.
    DeviceBuffer<scalar> Fth, spR, suR;
    lmLaunchReThetatPrep(nC, gradU, Ux, Uy, Uz, k, omega, y, ReThetat, gammaInt, nu, lm, Fth, spR, suR);
    DeviceBuffer<scalar> DRe(nC);
    lmReDiffKernel<<<nBlocks(nC), TPB>>>(nC, nut.data(), lm.sigmaThetat, nu, DRe.data());   // sigmaThetat*(nut+nu)
    // the two diffusivities' patch values from nut's (fvmLaplacian takes gamma's boundaryField); CONTROL
    // BRAE_CONTROL_LM_BOUNDARY_D_CELL=1: the adjacent cells'
    static const bool dCell = std::getenv("BRAE_CONTROL_LM_BOUNDARY_D_CELL") != nullptr;
    if (dCell)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("CONTROL BRAE_CONTROL_LM_BOUNDARY_D_CELL INJECTED: ReThetat's and gammaInt's boundary diffusivity is "
                        "the adjacent cell's; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
    }
    DeviceBuffer<scalar> DReB, DgIB;
    if (nutBnd && !dCell)
    {
        if (nutBnd->size() != static_cast<std::size_t>(dbReThetat.n) || dbGammaInt.n != dbReThetat.n)
        {
            throw std::runtime_error("brae: kOmegaSSTLM was handed " + std::to_string(nutBnd->size())
                                     + " boundary nut values for " + std::to_string(dbReThetat.n) + " boundary faces");
        }
        const int nB = dbReThetat.n;
        DReB.resize(nB);
        DgIB.resize(nB);
        lmReDiffKernel<<<nBlocks(nB), TPB>>>(nB, nutBnd->data(), lm.sigmaThetat, nu, DReB.data());
        depsKernel<<<nBlocks(nB), TPB>>>(nB, nutBnd->data(), 1.0, nu, DgIB.data());
        cudaCheck(cudaGetLastError(), "kOmegaSSTLM boundary diffusivities");
    }
    deviceSolveScalarTransport(dm, dbReThetat, ReThetat, "ReThetat", DRe, phiInt, phiBnd, divU, bounded, limitedLinear, linearUpwind, nonOrth, 2.0,
                               relaxReThetat, reS.stop, keCheckEvery, reS.gs,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){ lmAddReactionKernel<<<nBlocks(nC), TPB>>>(nC, dm.V.data(), spR.data(), suR.data(), diag.data(), src.data()); },
                               nullptr, nullptr, ami, cyc, reDdt, DReB.size() ? &DReB : nullptr, reThetatLULimitK,
                               /*bound*/true, /*fvoMask*/nullptr, /*fvoVal*/nullptr,
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, reS.nSweeps, reS.gsSymmetric,
                               /*boundFloor*/scalar(0.0), reThetatGradLimitK, /*storedBnd*/nullptr, lapLimit);

    // gammaInt: DgammaIntEff = nut+nu; reaction = Pgamma+Egamma - Sp(ce1*Pgamma+ce2*Egamma).
    DeviceBuffer<scalar> spG(nC), suG(nC);
    lmGammaPrepKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), Ux.data(), Uy.data(), Uz.data(), k.data(), omega.data(),
        y.data(), ReThetat.data(), gammaInt.data(), nu, lm.ca1, lm.ca2, lm.ce1, lm.ce2, LM_SMALL, spG.data(), suG.data());
    cudaCheck(cudaGetLastError(), "lmGammaPrep");
    DeviceBuffer<scalar> DgI(nC);
    depsKernel<<<nBlocks(nC), TPB>>>(nC, nut.data(), 1.0, nu, DgI.data());   // nut/1 + nu
    deviceSolveScalarTransport(dm, dbGammaInt, gammaInt, "gammaInt", DgI, phiInt, phiBnd, divU, bounded, limitedLinear, linearUpwind, nonOrth, 2.0,
                               relaxGammaInt, giS.stop, keCheckEvery, giS.gs,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){ lmAddReactionKernel<<<nBlocks(nC), TPB>>>(nC, dm.V.data(), spG.data(), suG.data(), diag.data(), src.data()); },
                               nullptr, nullptr, ami, cyc, giDdt, DgIB.size() ? &DgIB : nullptr, gammaIntLULimitK,
                               /*bound*/true, /*fvoMask*/nullptr, /*fvoVal*/nullptr,
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, giS.nSweeps, giS.gsSymmetric,
                               /*boundFloor*/scalar(0.0), gammaIntGradLimitK, /*storedBnd*/nullptr, lapLimit);
    gammaIntEff.resize(nC);
    lmGammaEffKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), Ux.data(), Uy.data(), Uz.data(), k.data(), omega.data(),
        y.data(), ReThetat.data(), gammaInt.data(), Fth.data(), nu, LM_SMALL, gammaIntEff.data());
    cudaCheck(cudaGetLastError(), "lmGammaEff");
}

// ---- Exported LM (kOmegaSSTLM transition) source-prep wrappers ----------------------------------------------
// The transition kernels are cell-local (only gradU needs the halo, which the DISTRIBUTED SST correct
// already builds). These thin wrappers expose them so parallelDeviceKOmegaSSTLMCorrect can reuse the exact same
// physics + coefficients, feeding the distributed scalar-transport core -- the realizableKE pattern, two equations.
void deviceLMReDiff(const DeviceBuffer<scalar>& nut, scalar nu, DeviceBuffer<scalar>& D, const KOmegaSSTLMCoeffs& lm)
{
    const int nC = static_cast<int>(nut.size()); D.resize(nC);
    lmReDiffKernel<<<nBlocks(nC), TPB>>>(nC, nut.data(), lm.sigmaThetat, nu, D.data());   // sigmaThetat*(nut+nu)
    cudaCheck(cudaGetLastError(), "deviceLMReDiff");
}
void deviceLMReThetatPrep(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, scalar nu,
    DeviceBuffer<scalar>& Fth, DeviceBuffer<scalar>& spR, DeviceBuffer<scalar>& suR, const KOmegaSSTLMCoeffs& lm)
{
    const int nC = dm.nCells;
    lmLaunchReThetatPrep(nC, gradU, Ux, Uy, Uz, k, omega, y, ReThetat, gammaInt, nu, lm, Fth, spR, suR);
}
void deviceLMGammaPrep(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, scalar nu,
    DeviceBuffer<scalar>& spG, DeviceBuffer<scalar>& suG, const KOmegaSSTLMCoeffs& lm)
{
    const int nC = dm.nCells; spG.resize(nC); suG.resize(nC);
    lmGammaPrepKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), Ux.data(), Uy.data(), Uz.data(), k.data(), omega.data(),
        y.data(), ReThetat.data(), gammaInt.data(), nu, lm.ca1, lm.ca2, lm.ce1, lm.ce2, LM_SMALL, spG.data(), suG.data());
    cudaCheck(cudaGetLastError(), "deviceLMGammaPrep");
}
void deviceLMGammaEff(const DeviceMesh& dm, const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& ReThetat, const DeviceBuffer<scalar>& gammaInt, const DeviceBuffer<scalar>& Fth,
    scalar nu, DeviceBuffer<scalar>& gammaIntEff)
{
    const int nC = dm.nCells; gammaIntEff.resize(nC);
    lmGammaEffKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), Ux.data(), Uy.data(), Uz.data(), k.data(), omega.data(),
        y.data(), ReThetat.data(), gammaInt.data(), Fth.data(), nu, LM_SMALL, gammaIntEff.data());
    cudaCheck(cudaGetLastError(), "deviceLMGammaEff");
}
void deviceLMAddReaction(const DeviceMesh& dm, const DeviceBuffer<scalar>& sp, const DeviceBuffer<scalar>& su,
    DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source)
{
    lmAddReactionKernel<<<nBlocks(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), sp.data(), su.data(), diag.data(), source.data());
    cudaCheck(cudaGetLastError(), "deviceLMAddReaction");
}

} // namespace brae

namespace brae {

// ---- FP-2 fusions (bench/rhoSimpleFoam/FASTPATH.md, 2026-09-12) --------------------------------------
// The closure launched one kernel per elementwise step; on the 16k-cell aerofoil that was ~130 launches
// of physics per iteration behind ~4 us of gap each. These fuse the chains that share a loop. Every
// expression below is TEXT-IDENTICAL to the kernel it replaces (s2Kernel, gByNuKernel, hadamardKernel,
// cdKernel, f1Kernel, f2Kernel, blendKernel, gbyNuLimitKernel, dEffKernel, axpyKernel), so nvcc contracts
// the same multiply-adds; where a chain crossed a kernel boundary (a stored product read back by the
// next kernel) the intermediate is pinned with __dmul_rn so no new contraction can form. Bit-identical
// on the SST stage dumps, the residual lines and the written fields (5 iterations, aerofoilNACA0012),
// which is what lets the old kernels stay as the reference the fused ones are held against.

// s2Kernel + gByNuKernel + hadamard(G = nut*GbyNu0), one read of the tensor.
__global__
void sstProductionKernel(int nC, const scalar* __restrict__ gradU, const scalar* __restrict__ nut,
                         scalar* __restrict__ S2, scalar* __restrict__ GbyNu0, scalar* __restrict__ G)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q * nC + c];
    {
        scalar s = 0.0;   // magSqr(symm(gradU)) = sum_ab symm_ab^2
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
            {
                const scalar sab = 0.5 * (t[a*3+b] + t[b*3+a]);
                s += sab * sab;
            }
        S2[c] = 2.0 * s;
    }
    const scalar t23 = (2.0 / 3.0) * (t[0] + t[4] + t[8]);
    scalar gg = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const scalar dts = t[i*3+j] + t[j*3+i] - ((i == j) ? t23 : 0.0);   // devTwoSymm
            gg += t[i*3+j] * dts;                                              // doubleDot
        }
    GbyNu0[c] = gg;
    G[c] = __dmul_rn(nut[c], gg);   // hadamardKernel: out = a*b, a lone product
}

// cdKernel + f1Kernel + f2Kernel: F1 reads the CD this thread just formed.
__global__
void sstCdF1F2Kernel(
    int nC,
    const scalar* __restrict__ gKx, const scalar* __restrict__ gKy, const scalar* __restrict__ gKz,
    const scalar* __restrict__ gOx, const scalar* __restrict__ gOy, const scalar* __restrict__ gOz,
    const scalar* __restrict__ k, const scalar* __restrict__ om, const scalar* __restrict__ y,
    scalar twoA2, scalar nu, scalar betaStar, scalar alphaOmega2, int lm,
    const scalar* __restrict__ nuCell,
    scalar* __restrict__ CD, scalar* __restrict__ F1, scalar* __restrict__ F2)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar dot = gKx[c]*gOx[c] + gKy[c]*gOy[c] + gKz[c]*gOz[c];   // grad k . grad omega
    const scalar cdv = twoA2 * dot / om[c];
    CD[c] = cdv;
    const scalar nuc = nuCell ? nuCell[c] : nu;
    const scalar kk = k[c], w = om[c], yy = y[c];
    {
        const scalar CDplus = fmax(cdv, (scalar)1.0e-10);
        const scalar a  = (1.0 / betaStar) * sqrt(kk) / (w * yy);
        const scalar b  = 500.0 * nuc / (yy * yy * w);
        const scalar cc = (4.0 * alphaOmega2) * kk / (CDplus * yy * yy);
        const scalar arg1 = fmin(fmin(fmax(a, b), cc), (scalar)10.0);
        const scalar a2 = arg1 * arg1;   // pow4(arg1) = (arg1^2)^2
        scalar f1 = tanh(a2 * a2);
        if (lm)
        {
            const scalar Ry = yy * sqrt(kk) / nuc;
            const scalar r = Ry / 120.0;
            const scalar r2 = r * r, r4 = r2 * r2;
            f1 = fmax(f1, exp(-(r4 * r4)));
        }
        F1[c] = f1;
    }
    {
        const scalar a = (2.0 / betaStar) * sqrt(kk) / (w * yy);
        const scalar b = 500.0 * nuc / (yy * yy * w);
        const scalar arg2 = fmin(fmax(a, b), (scalar)100.0);
        F2[c] = tanh(arg2 * arg2);   // sqr(arg2)
    }
}

// blendKernel (gamma) + blendKernel (beta) + gbyNuLimitKernel.
__global__
void sstBlendLimitKernel(
    int nC,
    const scalar* __restrict__ F1, const scalar* __restrict__ F2, const scalar* __restrict__ S2,
    const scalar* __restrict__ GbyNu0, const scalar* __restrict__ om,
    scalar gamma1, scalar gamma2, scalar beta1, scalar beta2,
    scalar a1, scalar b1, scalar c1, scalar betaStar,
    scalar* __restrict__ gamma, scalar* __restrict__ beta, scalar* __restrict__ GbyNu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    gamma[c] = F1[c] * (gamma1 - gamma2) + gamma2;
    beta[c]  = F1[c] * (beta1 - beta2) + beta2;
    const scalar denom = fmax(a1 * om[c], b1 * F2[c] * sqrt(S2[c]));
    GbyNu[c] = fmin(GbyNu0[c], (c1 / a1) * betaStar * om[c] * denom);
}

// dEffKernel(nu = 0) + hadamard(D *= rho) + hadamard(mu = nu*rho) + axpy(1.0, mu, D): the compressible
// effective diffusivity, cells or boundary faces.
__global__
void dEffRhoKernel(
    int n,
    const scalar* __restrict__ F1, const scalar* __restrict__ nut,
    scalar alpha1, scalar alpha2, scalar nu,
    const scalar* __restrict__ rho, const scalar* __restrict__ nuField,
    scalar* __restrict__ D)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    scalar d = (F1[c] * (alpha1 - alpha2) + alpha2) * nut[c] + nu;   // dEffKernel, nu = 0 at run time
    d = __dmul_rn(d, rho[c]);                                        // hadamardKernel: D = D*rho
    const scalar mu = __dmul_rn(nuField[c], rho[c]);                 // hadamardKernel: mu = nu*rho
    d += scalar(1.0) * mu;                                           // axpyKernel: y += a*x, a = 1
    D[c] = d;
}

void deviceSstProduction(const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nut, int nC,
                         DeviceBuffer<scalar>& S2, DeviceBuffer<scalar>& GbyNu0, DeviceBuffer<scalar>& G)
{
    S2.resize(nC); GbyNu0.resize(nC); G.resize(nC);
    sstProductionKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), nut.data(), S2.data(), GbyNu0.data(), G.data());
    cudaCheck(cudaGetLastError(), "sstProduction");
}

void deviceSstCdF1F2(
    const DeviceBuffer<scalar>& gKx, const DeviceBuffer<scalar>& gKy, const DeviceBuffer<scalar>& gKz,
    const DeviceBuffer<scalar>& gOx, const DeviceBuffer<scalar>& gOy, const DeviceBuffer<scalar>& gOz,
    const DeviceBuffer<scalar>& k, const DeviceBuffer<scalar>& omega, const DeviceBuffer<scalar>& y,
    scalar nu, const KOmegaSSTCoeffs& co, bool lm, const DeviceBuffer<scalar>* nuCell,
    DeviceBuffer<scalar>& CD, DeviceBuffer<scalar>& F1, DeviceBuffer<scalar>& F2)
{
    const int nC = static_cast<int>(omega.size());
    CD.resize(nC); F1.resize(nC); F2.resize(nC);
    sstCdF1F2Kernel<<<nBlocks(nC), TPB>>>(nC, gKx.data(), gKy.data(), gKz.data(), gOx.data(), gOy.data(), gOz.data(),
                                          k.data(), omega.data(), y.data(), 2.0 * co.alphaOmega2, nu, co.betaStar,
                                          co.alphaOmega2, lm ? 1 : 0, nuCell ? nuCell->data() : nullptr,
                                          CD.data(), F1.data(), F2.data());
    cudaCheck(cudaGetLastError(), "sstCdF1F2");
}

void deviceSstBlendLimit(
    const DeviceBuffer<scalar>& F1, const DeviceBuffer<scalar>& F2, const DeviceBuffer<scalar>& S2,
    const DeviceBuffer<scalar>& GbyNu0, const DeviceBuffer<scalar>& omega, const KOmegaSSTCoeffs& co,
    DeviceBuffer<scalar>& gamma, DeviceBuffer<scalar>& beta, DeviceBuffer<scalar>& GbyNu)
{
    const int nC = static_cast<int>(omega.size());
    gamma.resize(nC); beta.resize(nC); GbyNu.resize(nC);
    sstBlendLimitKernel<<<nBlocks(nC), TPB>>>(nC, F1.data(), F2.data(), S2.data(), GbyNu0.data(), omega.data(),
                                              co.gamma1, co.gamma2, co.beta1, co.beta2, co.a1, co.b1, co.c1, co.betaStar,
                                              gamma.data(), beta.data(), GbyNu.data());
    cudaCheck(cudaGetLastError(), "sstBlendLimit");
}

void deviceDEffRho(
    const DeviceBuffer<scalar>& F1, const DeviceBuffer<scalar>& nut, scalar alpha1, scalar alpha2,
    const DeviceBuffer<scalar>& rho, const DeviceBuffer<scalar>& nuField, DeviceBuffer<scalar>& D)
{
    const int n = static_cast<int>(F1.size());
    D.resize(n);
    dEffRhoKernel<<<nBlocks(n), TPB>>>(n, F1.data(), nut.data(), alpha1, alpha2, scalar(0),
                                       rho.data(), nuField.data(), D.data());
    cudaCheck(cudaGetLastError(), "dEffRho");
}

}   // namespace brae
