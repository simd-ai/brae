// cf GPU offload: k-epsilon production + eddy viscosity. gradU is the OF-convention tensor (column i =
// gaussGrad(U_i), as in divDevReff); GbyNu = sum_ij g_ij*(g_ij + g_ji - (2/3)tr d_ij).
#include <cmath>           // fmin/fmax: folding the boundary into min/max
#include "device_kepsilon.cuh"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <map>
#include "device_komega_sst.cuh"
#include "device_scalar_transport.cuh"  // generic scalar-transport scaffold (deviceSolveScalarTransport)
#include "spalart_coeffs.cuh"
#include "device_ldu.cuh"
#include "device_pcg.cuh"
#include "device_simple.cuh"
#include "device_blas.cuh"
#include "device_ami.cuh"        // cyclicAMI scalar-transport interface coupling
#include "device_cyclic.cuh"     // cyclic scalar-transport interface coupling
#include "device_interface.cuh"  // interface<Op>() overloads dispatching to the cyclic/AMI backends
#include "device_amg.cuh"        // deviceSymGaussSeidel (scalar smoothSolver, for stiff low-Re k/omega)
#include "nut_wall_function.cuh" // nutkWallFunctionValue / yPlusWall (shared wall-nut physics, BRAE_HD)
#include "foam_dict.cuh"         // isCoupledInterfaceType: the DeviceBoundary order (spaldingFaceControls)
#include <stdexcept>
#include "kEpsilon.cuh"          // gpu::kEpsilonRAS::boundField: Foam::bound, one implementation
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace brae {

// OF-style turbulence residual report (see device_kepsilon.cuh). Single-threaded per solve; the SIMPLE driver
// clears it before turbulence->correct() and reads it after, to print the "Solving for k/omega/..." lines.
void clearTurbulenceReport() { turbStore().clear(); }
void clearBoundingReports() { boundStore().clear(); }
const std::vector<BoundingReport>& boundingReports() { return boundStore(); }
const std::vector<ScalarSolveEntry>& turbulenceReport() { return turbStore(); }

SecondFieldLimit& secondFieldLimit()
{
    static SecondFieldLimit l;
    return l;
}

namespace {
__global__ void fixedFaceValueKernel(
    int                        n,
    const label*  __restrict__ type,
    const label*  __restrict__ wallFunction,
    const scalar* __restrict__ value,
    scalar*       __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (type[i] == 1 || wallFunction[i]) ? value[i] : scalar(0);
}
}   // namespace

scalar deviceFieldMax(const DeviceBuffer<scalar>& x)
{
    if (x.size() == 0) return scalar(0);
    DeviceBuffer<scalar> mmm(3);
    deviceMinMaxMeanInto(x, mmm.data());
    scalar v = 0.0;
    DeviceReadValue r;
    r.dSrc = mmm.data() + 1;
    r.hDst = &v;
    r.isInt = false;
    deviceReadValues(&r, 1);
    return v;
}

scalar deviceFixedFaceMax(const DeviceBoundary& db, const DeviceBuffer<scalar>& value)
{
    if (db.n == 0) return scalar(0);
    DeviceBuffer<scalar> out;
    out.resize(static_cast<std::size_t>(db.n));
    fixedFaceValueKernel<<<nBlocks(db.n), TPB>>>(db.n, db.bcType.data(), db.wallFunctionMask.data(), value.data(), out.data());
    cudaCheck(cudaGetLastError(), "fixedFaceValue");
    return deviceFieldMax(out);
}

namespace {
inline scalar yPlusLamHost(scalar kappa, scalar E) { scalar y = 11.0; for (int i = 0; i < 10; ++i) y = std::log(std::fmax(E * y, 1.0)) / kappa; return y; }


__global__
void gByNuKernel(int nC, const scalar* __restrict__ gradU, scalar* __restrict__ gByNu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q * nC + c];

    const scalar t23 = (2.0 / 3.0) * (t[0] + t[4] + t[8]);
    scalar gg = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const scalar dts = t[i*3+j] + t[j*3+i] - ((i == j) ? t23 : 0.0);   // devTwoSymm
            gg += t[i*3+j] * dts;                                              // doubleDot
        }
    gByNu[c] = gg;
}


__global__
void nutKernel(int nC, const scalar* __restrict__ k, const scalar* __restrict__ eps, scalar Cmu, scalar* __restrict__ nut)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) nut[c] = Cmu * k[c] * k[c] / eps[c];
}


// realizableKE rCmu (variable Cmu) + magS from the gradU tensor. S=devSymm(gradU); S2=2*magSqr(S); magS=sqrt(S2);
// W=2sqrt2*tr(S^3)/(magS*S2); phis=acos(clamp(sqrt6*W,[-1,1]))/3; As=sqrt6*cos(phis); Us=sqrt(S2/2+magSqr(skew));
// rCmu=1/(A0 + As*Us*k/eps).  (OF realizableKE::rCmu, gradU_ij = t[i*3+j] = dU_j/dx_i.)
__global__
void rkeStrainKernel(
    int nC,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ k,
    const scalar* __restrict__ eps,
    scalar A0,
    scalar small,
    scalar* __restrict__ rCmu,
    scalar* __restrict__ magS)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar t[9];
    for (int q = 0; q < 9; ++q)
        t[q] = gradU[q * nC + c];

    const scalar third = (t[0] + t[4] + t[8]) / 3.0;
    scalar S[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            S[i*3+j] = 0.5*(t[i*3+j] + t[j*3+i]) - ((i==j) ? third : 0.0);

    scalar magSqrS = 0.0, skSq = 0.0, tr3 = 0.0;
    for (int q = 0; q < 9; ++q)
        magSqrS += S[q]*S[q];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const scalar sk = 0.5*(t[i*3+j]-t[j*3+i]);
            skSq += sk*sk;
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int m = 0; m < 3; ++m)
                tr3 += S[i*3+j]*S[j*3+m]*S[m*3+i];

    const scalar S2 = 2.0*magSqrS, mS = sqrt(S2);
    // realizableKE.C:53-59: W = 2*sqrt(2)*((S&S)&&S)/(magS*S2 + SMALL), and SMALL is 1e-15 in this (double)
    // build (doubleScalar.H:62). The kernel had 1e-37, the float build's VSMALL, where the host reference has
    // 1e-15: wherever magS*S2 is below about 8 the sum differs in its last bit, and at a strain of 1e-5 /s the
    // quotient by a factor of two (tests/test_device_realizable_strain.cu). `small` is the caller's.
    scalar arg = sqrt(6.0) * (2.0*sqrt(2.0)*tr3 / (mS*S2 + small));
    arg = fmin(fmax(arg, -1.0), 1.0);
    const scalar As = sqrt(6.0)*cos((1.0/3.0)*acos(arg));
    const scalar Us = sqrt(0.5*S2 + skSq);
    rCmu[c] = 1.0/(A0 + As*Us*k[c]/eps[c]);
    magS[c] = mS;
}


__global__
void rkeNutKernel(
    int nC,
    const scalar* __restrict__ rCmu,
    const scalar* __restrict__ k,
    const scalar* __restrict__ eps,
    scalar* __restrict__ nut)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) nut[c] = rCmu[c] * k[c] * k[c] / eps[c];
}


// realizableKE eps reaction: production C1*magS*eps (explicit), destruction fvm::Sp(C2*eps/(k+sqrt(nu*eps)),eps).
// C1 = max(eta/(5+eta), 0.43), eta = magS*k/eps. No divU term (unlike standard kEpsilon).
__global__
void rkeEpsReactionKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ eps,
    const scalar* __restrict__ k,
    const scalar* __restrict__ magS,
    scalar nu,
    scalar C2,
    scalar* __restrict__ diag,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    const scalar e = eps[c], kc = k[c], mS = magS[c];
    const scalar eta = mS * kc / e;
    const scalar C1 = fmax(eta/(5.0 + eta), 0.43);
    diag[c]   += V[c] * (C2 * e / (kc + sqrt(fmax(nu*e, 0.0))));   // destruction Sp
    source[c] += V[c] * (C1 * mS * e);                            // production
}


__global__
void wallFnKernel(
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
    scalar Cmu75D,
    scalar kappaD,
    scalar ED,
    AtmNutkWall atm,
    int nutWall,
    bool   lowReCorrection,
    scalar* __restrict__ eps0,
    scalar* __restrict__ G0,
    const scalar* __restrict__ nuFace,   // compressible: per-wall-face nu, null -> the scalar nu
    const scalar* __restrict__ nutwStored,   // the STORED wall nut, wall-face order; null -> recompute
    // epsilonWallFunction's OWN coefficients per wall face (DeviceWallData::wf*); null -> the scalars
    const scalar* __restrict__ wfCmu25,
    const scalar* __restrict__ wfCmu75,
    const scalar* __restrict__ wfKappa,
    const scalar* __restrict__ wfE,
    const scalar* __restrict__ wfYplLam,
    // the PATCH's own lowReCorrection per wall face; null -> the scalar `lowReCorrection` above,
    // which is one flag for every wall
    const scalar* __restrict__ wfLowRe,
    // atmEpsilonWallFunction per wall face and its z0 (DeviceWallData::wfAtm, wfAtmZ0); null -> none
    const label*  __restrict__ wfAtm,
    const scalar* __restrict__ wfAtmZ0,
    // the face's blender and its binomial exponent (DeviceWallData::wfBlend, wfBlendN); null -> stepwise on every face,
    // epsilonWallFunction's default
    const label*  __restrict__ wfBlend,
    const scalar* __restrict__ wfBlendN)
{
    // One thread per wall CELL, summing that cell's wall faces in ascending face index and writing once.
    // The per-face form needed atomicAdd here, and a cell with more than one wall face then depended on
    // scheduling order -- rare, intermittent, and amplified by the SIMPLE loop. See buildDeviceWallData.
    const int wc = blockIdx.x * blockDim.x + threadIdx.x;
    if (wc >= nWC) return;

    const int c = wcCell[wc];
    const scalar kc = k[c], iN = invNw[invNwByWallCell ? wc : c];
    scalar g0 = 0.0, e0 = 0.0;
    for (label j = wcStart[wc]; j < wcStart[wc+1]; ++j)
    {
        const label wf = wcFace[j];
        const scalar y = wfY[wf], dc = wfDc[wf];
        // OF epsilonWallFunction reads turbulenceModel::nu(patchi) = mu_b/rho_b, a per-FACE field. The
        // scalar fallback is only right for constant-property incompressible flow.
        const scalar nuw = nuFace ? nuFace[wf] : nu;
        const scalar Cmu25  = wfCmu25  ? wfCmu25[wf]  : Cmu25D;
        const scalar Cmu75  = wfCmu75  ? wfCmu75[wf]  : Cmu75D;
        const scalar kappa  = wfKappa  ? wfKappa[wf]  : kappaD;
        const scalar E      = wfE      ? wfE[wf]      : ED;
        const scalar yplLam = wfYplLam ? wfYplLam[wf] : yplLamD;
        const bool   lowRe  = wfLowRe  ? (wfLowRe[wf] != scalar(0)) : lowReCorrection;
        // epsilonWallFunction, STEPWISE blender (its default). `lowReCorrection` switches a face whose
        // y+ is below yPlusLam to the VISCOUS epsilon and drops its wall production ENTIRELY --
        // epsilonWallFunctionFvPatchScalarField.C:242 and :338, where the G guard is
        // `if (!lowReCorrection_ || (yPlus > yPlusLam))`. Mirrors kEpsilon_cpp's reference branch.
        if (wfAtm && wfAtm[wf])
        {
            // atmEpsilonWallFunction's calculate (atmEpsilonWallFunctionFvPatchScalarField.C:86-115): the roughness length
            // in both terms, G from the stored wall nut (the host refuses a call without it)
            const scalar gx = (wux[wf] - Ux[c]) * dc;
            const scalar gy = (wuy[wf] - Uy[c]) * dc;
            const scalar gz = (wuz[wf] - Uz[c]) * dc;
            scalar ec = scalar(0);
            scalar gc = scalar(0);
            atmEpsilonWallFace(iN,
                               kc,
                               y,
                               wfAtmZ0[wf],
                               nuw,
                               nutwStored[wf],
                               sqrt(gx*gx + gy*gy + gz*gz),
                               Cmu25,
                               Cmu75,
                               kappa,
                               yplLam,
                               lowRe,
                               ec,
                               gc);
            e0 += ec;
            g0 += gc;
            continue;
        }
        const scalar yPlus = Cmu25 * y * sqrt(kc) / nuw;
        const bool   resolved = lowRe && (yPlus < yplLam);
        // G on every face but a lowReCorrection one at or below yPlusLam, whatever the blender (:338)
        if (!lowRe || yPlus > yplLam)
        {
            if (nutwStored)
            {
                // G0 = w*(nutw + nuw)*|snGrad U|*Cmu25*sqrt(k)/(kappa*y) with nutw the STORED patch value,
                // as epsilonWallFunctionFvPatchScalarField::calculate reads it (nutw[facei]); the
                // recomputed form below is exact only when k and nu_w have not moved since the value
                // was stored -- see the header.
                const scalar gx = (wux[wf] - Ux[c]) * dc, gy = (wuy[wf] - Uy[c]) * dc, gz = (wuz[wf] - Uz[c]) * dc;
                const scalar magGradUw = sqrt(gx*gx + gy*gy + gz*gz);
                g0 += iN * (nutwStored[wf] + nuw) * magGradUw * Cmu25 * sqrt(kc) / (kappa * y);
            }
            else
                g0 += wallProductionG0(c, wf, y, dc, kc, iN, wux, wuy, wuz, Ux, Uy, Uz, nuw,
                                       yplLam, Cmu25, kappa, E, atm, nutWall);
        }
        // the face's blender (epsilonWallFunctionFvPatchScalarField.C:236-327): stepwise, its default, as before; any other
        // blends epsilonVis = 2 k nu_w/y^2 and epsilonLog = Cmu75 k^1.5/(kappa y) (:216-232) whatever lowReCorrection says
        const int blend = wfBlend ? wfBlend[wf] : static_cast<int>(WallBlend::Stepwise);
        if (blend == static_cast<int>(WallBlend::Stepwise))
        {
            e0 += resolved ? iN * 2.0 * kc * nuw / (y * y)                 // epsilonVis
                           : iN * Cmu75 * pow(kc, 1.5) / (kappa * y);      // epsilonLog
        }
        else
        {
            const scalar epsVis = 2.0*kc*nuw/(y*y);
            const scalar epsLog = Cmu75*pow(kc, 1.5)/(kappa*y);
            e0 += iN * wallBlendValue(blend, wfBlendN[wf], yPlus, epsVis, epsLog, scalar(0.001), scalar(1));
        }
    }
    G0[c]   = g0;
    eps0[c] = e0;
}


// boundary nut per face: wall -> nutkWallFunction(k[cell], y, nu); else -> nut[cell] (calculated/extrapolated).
__global__
void boundaryNutKernel(
    int n,
    const label* __restrict__ fc,
    const label* __restrict__ isWall,
    const scalar* __restrict__ y,
    const scalar* __restrict__ k,
    const scalar* __restrict__ nut,
    scalar nu,
    scalar yplLam,
    scalar Cmu25,
    scalar kappa,
    scalar E,
    AtmNutkWall atm,     // on -> atmNutkWallFunction (rough); off -> nutkWallFunction (smooth)
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ nuFace,   // compressible: per-face nu = mu_b/rho_b, null -> the scalar nu
    const label*  __restrict__ calcMask, // 1 where the nut BC is 'calculated' -> evaluate, not extrapolate
    const scalar* __restrict__ kBnd,     // boundary k and epsilon for that evaluation
    const scalar* __restrict__ epsBnd,
    scalar Cmu,
    WallBlender blend,   // nutkWallFunction's blender on the walls (DeviceSimpleControls::nutBlend); kind -1: stepwise
    // the face's nut patch's own Cmu^0.25, kappa, E and yPlusLam (NutWallFaceCoeffs); null -> the scalars above
    const scalar* __restrict__ fCmu25,
    const scalar* __restrict__ fKappa,
    const scalar* __restrict__ fE,
    const scalar* __restrict__ fYplLam)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int c = fc[i];
    const scalar nuw = nuFace ? nuFace[i] : nu;
    if (isWall[i])
    {
        // the face's own coefficients: nutkWallFunction's wallCoeffs_ (nutkWallFunctionFvPatchScalarField.C:43), and
        // atmNutkWallFunction's through that base (atmNutkWallFunctionFvPatchScalarField.C:61-63)
        const scalar Cmu25F  = fCmu25  ? fCmu25[i]  : Cmu25;
        const scalar kappaF  = fKappa  ? fKappa[i]  : kappa;
        const scalar EF      = fE      ? fE[i]      : E;
        const scalar yplLamF = fYplLam ? fYplLam[i] : yplLam;
        // atmNutkWallFunction overrides calcNut and never consults its blender (atmNutkWallFunctionFvPatchScalarField.C:
        // 44-107); nutkWallFunction blends (nutkWallFunctionFvPatchScalarField.C:86-167)
        const scalar yPlus = yPlusWall(Cmu25F, y[i], k[c], nuw);
        // the face's own z0 where the driver hands them per boundary face (a nonuniform list, a table of time)
        AtmNutkWall atmF = atm;
        if (atm.z0Bnd)
        {
            atmF.z0 = atm.z0Bnd[i];
        }
        nutBnd[i] = atm.on ? kBasedWallNut(yPlus, y[i], atmF, nuw, yplLamF, kappaF, EF)
                           : nutkWallBlendedValue(blend, yPlus, nuw, yplLamF, kappaF, EF);
    }
    else if (calcMask && calcMask[i] && kBnd && epsBnd)
    {
        // OF sets nut by FIELD ASSIGNMENT (nut_ = Cmu*sqr(k_)/epsilon_), which fills the boundary from the
        // BOUNDARY k and epsilon; correctBoundaryConditions() then leaves a 'calculated' patch alone. So a
        // calculated patch carries Cmu*k_b^2/eps_b, NOT the adjacent cell value. At a fixed-k/eps inlet the
        // two differ by more than 12x, and extrapolating there changes nuEff on the inlet faces -- which
        // moves the momentum and pressure and shows up as a few 1e-3 in the converged k/epsilon.
        // A zeroGradient nut patch DOES take the cell value, which is why this is masked per patch.
        const scalar eb = epsBnd[i];
        nutBnd[i] = (eb > scalar(0)) ? Cmu * kBnd[i] * kBnd[i] / eb : nut[c];
    }
    else
    {
        nutBnd[i] = nut[c];
    }
}


__global__
void epsReactionKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ eps,
    const scalar* __restrict__ k,
    const scalar* __restrict__ gByNu,
    const scalar* __restrict__ divU,
    scalar C1,
    scalar C2,
    scalar C3,
    scalar Cmu,
    int    rng,           // RNGkEpsilon: production coefficient (C1 - R) instead of C1
    scalar eta0,
    scalar beta,
    scalar* __restrict__ diag,
    scalar* __restrict__ source,
    const scalar* __restrict__ rho,   // compressible: OF weights EVERY RHS term by alpha*rho
    int splitBeforeRho)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    // OF kEpsilon.C epsilon equation:
    //   == C1*alpha*rho*GbyNu*Cmu*k - fvm::SuSp(((2/3)C1 - C3)*alpha*rho*divU, eps)
    //      - fvm::Sp(C2*alpha*rho*eps/k, eps)
    const scalar rw = rho ? rho[c] : scalar(1);
    const scalar rs = splitBeforeRho ? scalar(1) : rw;
    const scalar sp = ((2.0/3.0) * C1 - C3) * divU[c];   // OF SuSp(((2/3)C1 - C3)*divU, eps)
    // RNGkEpsilon.C: the G production alone carries (C1 - R). gByNu IS OF's S2 (= dev(twoSymm(gradU)) &&
    // gradU, the same contraction G/nut is built from), so eta needs nothing the standard path does not
    // already compute. The SuSp term above keeps the plain C1, exactly as OF writes it.
    scalar C1p = C1;
    if (rng)
    {
        const scalar eta = sqrt(fabs(gByNu[c])) * k[c] / eps[c];
        const scalar R   = (eta * (scalar(1) - eta / eta0)) / (beta * eta * eta * eta + scalar(1));
        C1p = C1 - R;
    }
    diag[c]   += rw * V[c] * (C2 * eps[c] / k[c] + fmax(sp, 0.0));
    source[c] += rw * (V[c] * (C1p * Cmu * k[c] * gByNu[c]) - V[c] * fmin(sp, 0.0) * eps[c]);
    if (rs < 0)   // fvm::SuSp(rho*s) splits on rho*s: where rho < 0 the parts swap (device_kepsilon.cuh)
    {
        diag[c]   -= rw * V[c] * fabs(sp);
        source[c] -= rw * V[c] * fabs(sp) * eps[c];
    }
}


__global__
void kReactionKernel(
    int nC,
    const scalar* __restrict__ V,
    const scalar* __restrict__ k,
    const scalar* __restrict__ eps,
    const scalar* __restrict__ G,
    const scalar* __restrict__ divU,
    scalar* __restrict__ diag,
    scalar* __restrict__ source,
    const scalar* __restrict__ rho,   // compressible: alpha*rho on every RHS term
    int splitBeforeRho)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    // OF kEpsilon.C k equation:
    //   == alpha*rho*G - fvm::SuSp((2/3)*alpha*rho*divU, k) - fvm::Sp(alpha*rho*eps/k, k)
    const scalar rw = rho ? rho[c] : scalar(1);
    const scalar rs = splitBeforeRho ? scalar(1) : rw;
    const scalar sp = (2.0/3.0) * divU[c];
    diag[c]   += rw * V[c] * (eps[c] / k[c] + fmax(sp, 0.0));
    source[c] += rw * (V[c] * G[c] - V[c] * fmin(sp, 0.0) * k[c]);
    if (rs < 0)   // fvm::SuSp(rho*s) splits on rho*s: where rho < 0 the parts swap (device_kepsilon.cuh)
    {
        diag[c]   -= rw * V[c] * fabs(sp);
        source[c] -= rw * V[c] * fabs(sp) * k[c];
    }
}




// OF Foam::bound(): negative cells -> fvc::average(max(field,floor)) (local face-neighbour avg), positive cells ->
// max(field,floor). Prevents nut=Cmu k^2/eps blowing up when limitedLinear overshoots eps<0 (vs clamping to floor).
__global__
void boundClampKernel(int nC, scalar floor, const scalar* __restrict__ x, scalar* __restrict__ cl)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) cl[c] = fmax(x[c], floor);
}


__global__
void boundAvgGatherKernel(
    int nC,
    const label* __restrict__ ownerStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const label* __restrict__ bndCellStart,
    const scalar* __restrict__ faceInterp,
    const scalar* __restrict__ cl,
    scalar* __restrict__ avg)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar s = 0.0;
    int nf = 0;
    for (int f = ownerStart[c]; f < ownerStart[c + 1]; ++f) { s += faceInterp[f]; ++nf; }             // c is owner
    for (int k = losortStart[c]; k < losortStart[c + 1]; ++k) { s += faceInterp[losort[k]]; ++nf; }    // c is neighbour
    const int nb = bndCellStart[c + 1] - bndCellStart[c];                                              // boundary faces (zeroGradient = cell value)
    s += cl[c] * nb;
    nf += nb;
    avg[c] = (nf > 0) ? s / nf : cl[c];
}


__global__
void boundApplyKernel(int nC, scalar floor, const scalar* __restrict__ avg, scalar* __restrict__ x)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    x[c] = (x[c] <= 0.0) ? avg[c] : fmax(x[c], floor);   // OF: max(max(vsf, avg*pos0(-vsf)), floor)
}


} // namespace


// Build the OF-convention gradU tensor (9*nC, column i = gaussGrad(U_i)). Shared by GbyNu (k-eps) and S2 (SST).
namespace
{
// The fingerprint: a position-salted integer hash of each word of every array the computation reads,
// summed per block in shared memory and once per block into one accumulator. Integer sums are
// associative, so the result does not depend on the order the blocks arrive in. ONE launch covers all
// the arrays (a descriptor list), and the decision is taken ON THE DEVICE by a one-thread kernel that
// raises a flag the value and gradient kernels test on entry -- no host read, so the launch queue
// never drains. The first version read the fingerprint back and synchronised at every request; on T3A
// that cost 4-5 ms per outer iteration, more than the gradients it saved.
constexpr int FP_MAX = 32;   // 3 U components + V + magSf + 6 arrays per component boundary + 3 stored, with room to spare
struct FpList
{
    int n = 0;
    const void* ptr[FP_MAX] = {};
    int len[FP_MAX] = {};
    int isLabel[FP_MAX] = {};
    int start[FP_MAX + 1] = {};      // prefix over len: the virtual index space
};
__device__ __forceinline__ unsigned long long fpMix(unsigned long long v, unsigned long long i, unsigned long long salt)
{
    unsigned long long h = v ^ (salt * 0x9E3779B97F4A7C15ULL) ^ ((i + 1ULL) * 0xD6E8FEB86659FD93ULL);
    h ^= h >> 31;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return h;
}
__global__ void fpAllK(FpList L, int total, unsigned long long* __restrict__ acc)
{
    __shared__ unsigned long long sh[256];
    const int g = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned long long h = 0ULL;
    if (g < total)
    {
        int a = 0;
        while (a + 1 < L.n && g >= L.start[a + 1]) ++a;
        const int i = g - L.start[a];
        unsigned long long v;
        if (L.isLabel[a]) v = (unsigned long long)(long long)static_cast<const label*>(L.ptr[a])[i];
        else              v = *reinterpret_cast<const unsigned long long*>(static_cast<const scalar*>(L.ptr[a]) + i);
        h = fpMix(v, (unsigned long long)i, (unsigned long long)(a + 1));
    }
    sh[threadIdx.x] = h;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc, sh[0]);
}
// mode 1: hit when the fingerprint is the stored one; mode 2 (stale, the gate's fail-proof): hit whenever
// a gradient exists. Counts the outcomes for BRAE_GRADU_MEMO_STATS.
__global__ void fpDecideK(const unsigned long long* __restrict__ acc, unsigned long long* __restrict__ stored,
                          int* __restrict__ valid, int* __restrict__ hit, int mode,
                          unsigned long long* __restrict__ nHit, unsigned long long* __restrict__ nMiss)
{
    if (threadIdx.x || blockIdx.x) return;
    const bool h = (*valid != 0) && (mode == 2 || *acc == *stored);
    *hit = h ? 1 : 0;
    *stored = *acc;
    *valid = 1;
    if (h) ++(*nHit); else ++(*nMiss);
}
// the memos, one a mesh and a scheme (deviceGradUShared has why the key is the mesh). The scheme is in the key, not
// in the fingerprint: a Gauss and a leastSquares request on one U state would otherwise overwrite each other's
// stored fingerprint and buffers, and a hit on either must be the bits of the scheme it asked for.
std::map<std::pair<const void*, bool>, GradUMemo>& gradUMemos()
{
    static auto& cache = *new std::map<std::pair<const void*, bool>, GradUMemo>();
    return cache;
}
int gradUMemoMode()
{
    static const int mode = []()
    {
        const char* e = std::getenv("BRAE_GRADU_MEMO");
        if (!e) return 1;
        const std::string v(e);
        if (v == "0") return 0;
        if (v == "stale") return 2;
        return 1;
    }();
    return mode;
}
}   // namespace

const GradUMemo& deviceGradUShared(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>* const* UbStored,
    bool leastSquares)
{
    // Keyed on the MESH, never on the field. What makes a reuse legal is the device fingerprint below,
    // not the key; and the legacy driver hands this a U whose address MOVES every outer iteration, so a
    // key on Ux.data() added an entry per iteration -- nine gradient buffers plus the boundary values,
    // 28 MiB per iteration on the 209,825-cell flat plate, 17.8 GiB of device memory by iteration 596
    // (item 76, the device twin of item 75). dm.owner is the mesh's own addressing and lives as long as
    // the mesh; the device pool can hand a freed mesh's block back, so the entry is rebuilt whenever the
    // cell count disagrees and the fingerprint carries V to witness the rest.
    auto& cache = gradUMemos();
    GradUMemo& m = cache[std::make_pair(static_cast<const void*>(dm.owner.data()), leastSquares)];
    cacheStat("gradu-memo", cache.size());
    const int nC = dm.nCells;
    const DeviceBuffer<scalar>* Uc[3] = { &Ux, &Uy, &Uz };
    // the caller's STORED patch values stand in for deviceBCValue only when all three are whole
    bool useStored = UbStored != nullptr;
    for (int k = 0; useStored && k < 3; ++k)
    {
        useStored = UbStored[k] && UbStored[k]->size() == static_cast<std::size_t>(dm.nBndFaces);
    }
    const int mode = gradUMemoMode();
    static bool announced = false;
    if (!announced && mode != 0)
    {
        announced = true;
        std::printf("  grad(U): shared across the sites of an iteration that see the same U (fingerprinted inputs); BRAE_GRADU_MEMO=0 recomputes at every site\n");
    }
    const int* skip = nullptr;
    if (mode != 0)
    {
        if (m.nC != nC)
        {
            // a new mesh (or the first call): the device state starts invalid
            m.dev.resize(6);                       // acc, stored, valid, hit, nHit, nMiss (as 64-bit words)
            cudaMemsetAsync(m.dev.data(), 0, 6*sizeof(unsigned long long), cudaStreamPerThread);
            m.nC = nC;
        }
        unsigned long long* w = m.dev.data();
        unsigned long long* acc = w;
        unsigned long long* stored = w + 1;
        int* valid = reinterpret_cast<int*>(w + 2);
        int* hit   = reinterpret_cast<int*>(w + 3);
        FpList L;
        bool full = false;
        auto add = [&](const void* p, int n, int isLabel)
        {
            if (!p || n <= 0) return;
            if (L.n >= FP_MAX) { full = true; return; }   // an input left out of the fingerprint is a
            L.ptr[L.n] = p; L.len[L.n] = n; L.isLabel[L.n] = isLabel;   // STALE HIT; the memo stands down
            L.start[L.n + 1] = L.start[L.n] + n;                        // instead (recomputing is the
            ++L.n;                                                      // reference behaviour)
        };
        for (int k = 0; k < 3; ++k) add(Uc[k]->data(), nC, 0);
        // The memo now spans outer iterations on every driver (it is keyed on the mesh), so the geometry
        // has to be in the fingerprint: a mesh move changes gaussGrad without touching U, and V is the
        // cheapest witness of OF's primitiveMesh::clearGeom.
        add(dm.V.data(), nC, 0);
        // ...and the BOUNDARY FACE AREAS, which V does not witness: a cyclicACMI whose scale moves
        // hands area between the pair and its non-overlap patches at a step's rescale, and on a
        // coincident baffle the face cells' volumes come out bitwise unchanged (the host gate's header
        // says so). gaussGrad's boundary half is Sf (x) U_b, so the gradient moves while U, V and every
        // boundary coefficient below stay put -- a stale hit on exactly the step the baffle opens.
        // One component's array: the three share their geometry.
        if (dbU.comp[0].n > 0 && dbU.comp[0].magSf.size())
        {
            add(dbU.comp[0].magSf.data(), dbU.comp[0].n, 0);
        }
        for (int k = 0; k < 3; ++k)
        {
            const DeviceBoundary& db = dbU.comp[k];
            if (db.n <= 0) continue;
            add(db.bcType.data(), db.n, 1);
            if (db.refValue.size())      add(db.refValue.data(), db.n, 0);
            if (db.valueFraction.size()) add(db.valueFraction.data(), db.n, 0);
            if (db.refGrad.size())       add(db.refGrad.data(), db.n, 0);
            // ...and the stored value a face returns while ioFresh is set (bcValueKernel), which fluxCorrectedVelocity
            // re-forms at every evaluate with the cells and every coefficient above unchanged: left out, a gradient taken
            // between the cells' correction and that evaluate is handed back after it
            if (db.ioFresh.size() == static_cast<std::size_t>(db.n))
            {
                add(db.ioFresh.data(), db.n, 1);
                if (db.ioStored.size() == static_cast<std::size_t>(db.n))
                {
                    add(db.ioStored.data(), db.n, 0);
                }
            }
        }
        // ...and the STORED patch values where they are what the gradient reads, so that a stored
        // call never returns the bits a re-derived one left. NOT DISCRIMINATED by the gate that
        // brought the stored values here (laminar/damBreakPermeable reads the same digits without
        // this entry): wherever the two values differ, the coefficients above differ as well.
        for (int k = 0; useStored && k < 3; ++k)
        {
            add(UbStored[k]->data(), dm.nBndFaces, 0);
        }
        const int total = L.start[L.n];
        if (!full)
        {
            cudaMemsetAsync(acc, 0, sizeof(unsigned long long), cudaStreamPerThread);
            fpAllK<<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(L, total, acc);
            fpDecideK<<<1, 1, 0, cudaStreamPerThread>>>(acc, stored, valid, hit, mode, w + 4, w + 5);
            skip = hit;
        }
        if (std::getenv("BRAE_GRADU_MEMO_STATS"))
        {
            unsigned long long cnt[2];
            cudaMemcpy(cnt, w + 4, 2*sizeof(unsigned long long), cudaMemcpyDeviceToHost);   // stats mode only: a sync
            m.reused = cnt[0];
            m.computed = cnt[1];
            static unsigned long long lastPrint = 0;
            if (cnt[0] + cnt[1] >= lastPrint + 50)
            {
                lastPrint = cnt[0] + cnt[1];
                std::printf("  grad(U) memo: %llu computed, %llu reused\n", m.computed, m.reused);
            }
        }
    }
    // the value and gradient kernels run as before; on a hit each returns at entry and the memo's
    // buffers keep the bits the last computation left there
    for (int k = 0; k < 3; ++k)
    {
        if (useStored)
        {
            // on a hit these are the bits already there: the fingerprint covers them
            deviceCopy(m.ub[k], *UbStored[k]);
        }
        else
        {
            deviceBCValue(dbU.comp[k], *Uc[k], m.ub[k], skip);
        }
    }
    // ONE pass for the three components: the gradient kernel re-reads the whole mesh addressing and
    // geometry per launch and the field it differentiates is a small part of that traffic, so three
    // launches move it three times. Profiled at 305,760 cells: gradKernel was 16 launches and 4.5 ms
    // of a 30 ms GPU-busy iteration, the largest assembly item after the matrix-vector product.
    // Bit-identical per field (tests/test_grad_fused.cu holds the fused kernel to three separate
    // deviceGaussGrad calls by memcmp), and `skip` behaves exactly as it did per launch.
    {
        const DeviceBuffer<scalar>* vol[3] = {Uc[0], Uc[1], Uc[2]};
        const DeviceBuffer<scalar>* bv[3]  = {&m.ub[0], &m.ub[1], &m.ub[2]};
        // leastSquaresGrad.C:88-133 on each component, the fit vectors' sum over the same faces with the same
        // boundary values; its own memo, so `skip` is this scheme's hit
        if (leastSquares)
        {
            deviceLeastSquaresGradFused(dm, 3, vol, bv, m.gx, m.gy, m.gz, skip);
        }
        else
        {
            deviceGaussGradFused(dm, 3, vol, bv, m.gx, m.gy, m.gz, skip);
        }
    }
    m.valid = true;
    return m;
}

void deviceGradUSharedRelease(const DeviceMesh& dm)
{
    // every buffer's block goes back to the pool as the empty memo is moved over it; the next call finds a cell
    // count of 0, starts the device state invalid and computes -- where a hit returns the bits that computation
    // would give
    auto& cache = gradUMemos();
    for (const bool leastSquares : {false, true})
    {
        const auto it = cache.find(std::make_pair(static_cast<const void*>(dm.owner.data()), leastSquares));
        if (it != cache.end()) it->second = GradUMemo();
    }
}

void deviceGradU(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& gradU,
    DeviceAMI* ami,
    DeviceCyclic* cyc,
    const DeviceBuffer<scalar>* const* UbStored,
    bool leastSquares)
{
    const int nC = dm.nCells;
    const DeviceBuffer<scalar>* Uc[3] = { &Ux, &Uy, &Uz };
    // leastSquaresGrad.C:108-119 folds a coupled patch's neighbour value through the coupled fit vector, and for a
    // vector across a rotational pair that value is transformed; neither is in deviceLeastSquaresGradFused
    if (leastSquares && ((ami && ami->n) || (cyc && cyc->n)))
    {
        throw std::runtime_error("brae: grad(U) resolves to `leastSquares` on a mesh with a cyclic or cyclicAMI interface, "
                                 "which the least-squares fit of a vector does not carry here.");
    }
    gradU.resize(static_cast<std::size_t>(9) * nC);
    const GradUMemo& memo = deviceGradUShared(dm, dbU, Ux, Uy, Uz, UbStored, leastSquares);

    // interface (cyclic/cyclicAMI) face contribution to grad(U): without it the gradient at interface cells is
    // ONE-SIDED -> wrong turbulence production G=nut*(gradU&&devTwoSymm(gradU)) there (the divDevReff x-invariance
    // bug, in the production term). For a ROTATIONAL interface the neighbour vector rotates (forwardT).
    DeviceBuffer<scalar> amiURot[3];
    if (ami && ami->n && ami->rotational) deviceAmiInterpolateVec(*ami, Ux, Uy, Uz, amiURot[0], amiURot[1], amiURot[2]);
    const bool hasIfc = (ami && ami->n) || (cyc && cyc->n);
    for (int i = 0; i < 3; ++i)
    {
        const DeviceBuffer<scalar>* gx = &memo.gx[i];
        const DeviceBuffer<scalar>* gy = &memo.gy[i];
        const DeviceBuffer<scalar>* gz = &memo.gz[i];
        DeviceBuffer<scalar> cx, cy, cz;
        if (hasIfc)
        {
            // the interface terms are added on a COPY: the memo holds the plain Gauss gradient every site shares
            deviceCopy(cx, memo.gx[i]);
            deviceCopy(cy, memo.gy[i]);
            deviceCopy(cz, memo.gz[i]);
            if (ami && ami->n) { if (ami->rotational) deviceAmiAddGradRot(*ami, *Uc[i], amiURot[i], dm.V, cx, cy, cz);
                                 else interfaceAddGrad(*ami, *Uc[i], dm.V, cx, cy, cz); }
            // a jump on U (swirlFanVelocity) is subtracted from the neighbour half of the face value, as
            // jumpCyclicFvPatchField::patchNeighbourField does (jumpCyclicFvPatchField.C:95-128)
            if (cyc && cyc->n) { if (cyc->rotational) deviceCyclicAddGradRot(*cyc, Ux, Uy, Uz, i, dm.V, cx, cy, cz);
                                 else deviceCyclicAddGrad(*cyc, *Uc[i], dm.V, cx, cy, cz, cyc->uJumpCmpt(i)); }
            gx = &cx; gy = &cy; gz = &cz;
        }
        // async D2D on the per-thread stream (ordered before the consumer kernel): a plain cudaMemcpy here would
        // drain the GPU pipeline every turbulence iteration.
        cudaCheck(cudaMemcpyAsync(gradU.data() + (0*3+i)*nC, gx->data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "gradU g");
        cudaCheck(cudaMemcpyAsync(gradU.data() + (1*3+i)*nC, gy->data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "gradU g");
        cudaCheck(cudaMemcpyAsync(gradU.data() + (2*3+i)*nC, gz->data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "gradU g");
    }
}


void deviceLeastSquaresGradU(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>* const* UbStored)
{
    const int nC = dm.nCells;
    const DeviceBuffer<scalar>* Uc[3] = { &Ux, &Uy, &Uz };
    gradU.resize(static_cast<std::size_t>(9) * nC);
    // FP-3: the three components in ONE fused fit written straight into the tensor's slices. This was
    // three single-field fits, nine device-to-device copies and three cudaStreamSynchronize -- one per
    // component, guarding temporaries that died at the end of each loop turn -- so the closure drained
    // the GPU three times per gradient. Nothing here needs a sync: the boundary values live to the end
    // of the function and the fit writes gradU itself.
    DeviceBuffer<scalar> bval[3];
    const scalar* vol[3];
    const scalar* bv[3];
    scalar* gx[3];
    scalar* gy[3];
    scalar* gz[3];
    for (int i = 0; i < 3; ++i)
    {
        if (UbStored && UbStored[i] && UbStored[i]->size() == static_cast<std::size_t>(dm.nBndFaces))
            deviceCopy(bval[i], *UbStored[i]);
        else
            deviceBCValue(dbU.comp[i], *Uc[i], bval[i]);
        vol[i] = Uc[i]->data();
        bv[i]  = bval[i].data();
        gx[i]  = gradU.data() + (0*3+i)*nC;
        gy[i]  = gradU.data() + (1*3+i)*nC;
        gz[i]  = gradU.data() + (2*3+i)*nC;
    }
    deviceLeastSquaresGradFusedRaw(dm, 3, vol, bv, gx, gy, gz);
}
void deviceGByNuFromGradU(const DeviceBuffer<scalar>& gradU, int nC, DeviceBuffer<scalar>& gByNu)
{
    gByNu.resize(nC);
    gByNuKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), gByNu.data());
    cudaCheck(cudaGetLastError(), "gByNu");
}


void deviceGbyNu(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& gByNu,
    DeviceAMI* ami,
    DeviceCyclic* cyc)
{
    DeviceBuffer<scalar> gradU;
    deviceGradU(dm, dbU, Ux, Uy, Uz, gradU, ami, cyc);
    deviceGByNuFromGradU(gradU, dm.nCells, gByNu);
}


void deviceNut(
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& eps,
    DeviceBuffer<scalar>& nut,
    const KEpsilonCoeffs& co)
{
    const int nC = static_cast<int>(k.size());
    nut.resize(nC);
    nutKernel<<<nBlocks(nC), TPB>>>(nC, k.data(), eps.data(), co.Cmu, nut.data());
    cudaCheck(cudaGetLastError(), "nut");
}


// realizableKE: rCmu + magS from gradU, nut = rCmu*k^2/eps, eps reaction (strain production + k+sqrt(nu*eps) destruction).
void deviceRealizableStrain(
    const DeviceBuffer<scalar>& gradU,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& eps,
    scalar A0,
    int nC,
    DeviceBuffer<scalar>& rCmu,
    DeviceBuffer<scalar>& magS)
{
    rCmu.resize(nC);
    magS.resize(nC);
    // BRAE_CONTROL_RKE_SMALL_FLOAT=1: a gate's CONTROL, deliberately wrong -- 1e-37 for SMALL, as before
    static const bool floatSmall = std::getenv("BRAE_CONTROL_RKE_SMALL_FLOAT") != nullptr;
    static bool said = false;
    if (floatSmall && !said)
    {
        said = true;
        std::printf("  *** CONTROL MODE: realizableKE's rCmu adds 1e-37 where OpenFOAM adds SMALL (1e-15). This run "
                    "is deliberately wrong. ***\n");
    }
    rkeStrainKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), k.data(), eps.data(), A0,
                                          floatSmall ? scalar(1.0e-37) : scalar(1.0e-15), rCmu.data(),
                                          magS.data());
    cudaCheck(cudaGetLastError(), "rkeStrain");
}


// realizableKE's nut on a 'calculated' patch: nut_ = rCmu(gradU, S2, magS)*sqr(k_)/epsilon_ is field arithmetic, so the patch
// takes it from the patch values -- fvc::grad(U)'s boundary value (the cell's, its normal component replaced by the patch's
// snGrad, gaussGrad::correctBoundaryConditions), S2 and magS from it, and the patch's k and epsilon (realizableKE.C:46-71, 83).
// Wall and other patches keep what the caller set.
__global__
void rkeNutBoundaryK(
    int nB,
    const label* __restrict__ fc,
    const scalar* __restrict__ kBnd,
    const scalar* __restrict__ eBnd,
    const scalar* __restrict__ gradU,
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
    const label*  __restrict__ calcMask,
    scalar A0,
    scalar small,
    scalar* __restrict__ nutBnd)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB || !calcMask || !calcMask[bi])
    {
        return;
    }
    const int c = fc[bi];
    scalar gc[9];
    for (int q = 0; q < 9; ++q)
    {
        gc[q] = gradU[q*nC + c];
    }
    const scalar nv[3] = { nx[bi], ny[bi], nz[bi] };
    const scalar sn[3] = { (uxb[bi] - Ux[c])*dc[bi], (uyb[bi] - Uy[c])*dc[bi], (uzb[bi] - Uz[c])*dc[bi] };
    scalar ngc[3];
    for (int j = 0; j < 3; ++j)
    {
        ngc[j] = nv[0]*gc[0*3 + j] + nv[1]*gc[1*3 + j] + nv[2]*gc[2*3 + j];
    }
    scalar t[9];
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            t[i*3 + j] = gc[i*3 + j] + nv[i]*(sn[j] - ngc[j]);
        }
    }
    // rkeStrainKernel's arithmetic on the patch gradient
    const scalar third = (t[0] + t[4] + t[8]) / 3.0;
    scalar S[9];
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            S[i*3 + j] = 0.5*(t[i*3 + j] + t[j*3 + i]) - ((i == j) ? third : 0.0);
        }
    }
    scalar magSqrS = 0.0;
    scalar skSq = 0.0;
    scalar tr3 = 0.0;
    for (int q = 0; q < 9; ++q)
    {
        magSqrS += S[q]*S[q];
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const scalar sk = 0.5*(t[i*3 + j] - t[j*3 + i]);
            skSq += sk*sk;
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            for (int m = 0; m < 3; ++m)
            {
                tr3 += S[i*3 + j]*S[j*3 + m]*S[m*3 + i];
            }
        }
    }
    const scalar S2 = 2.0*magSqrS;
    const scalar mS = sqrt(S2);
    scalar arg = sqrt(6.0) * (2.0*sqrt(2.0)*tr3 / (mS*S2 + small));
    arg = fmin(fmax(arg, -1.0), 1.0);
    const scalar As = sqrt(6.0)*cos((1.0/3.0)*acos(arg));
    const scalar Us = sqrt(0.5*S2 + skSq);
    const scalar kb = kBnd[bi];
    const scalar eb = eBnd[bi];
    const scalar rc = 1.0/(A0 + As*Us*kb/eb);
    nutBnd[bi] = rc*kb*kb/eb;
}

void deviceRealizableNutBoundary(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& kBnd,
    const DeviceBuffer<scalar>& eBnd,
    const DeviceBuffer<scalar>& gradU,
    int nC,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<label>& calcMask,
    scalar A0,
    DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>* const* UbForSnGrad)
{
    const int nB = dbU.comp[0].n;
    if (nB == 0 || nutBnd.size() != static_cast<std::size_t>(nB))
    {
        return;
    }
    bool given = UbForSnGrad != nullptr;
    for (int k = 0; given && k < 3; ++k)
    {
        given = UbForSnGrad[k] && UbForSnGrad[k]->size() == static_cast<std::size_t>(nB);
    }
    DeviceBuffer<scalar> uxb, uyb, uzb;
    if (given)
    {
        deviceCopy(uxb, *UbForSnGrad[0]);
        deviceCopy(uyb, *UbForSnGrad[1]);
        deviceCopy(uzb, *UbForSnGrad[2]);
    }
    else
    {
        deviceBCValue(dbU.comp[0], Ux, uxb);
        deviceBCValue(dbU.comp[1], Uy, uyb);
        deviceBCValue(dbU.comp[2], Uz, uzb);
    }
    rkeNutBoundaryK<<<nBlocks(nB), TPB>>>(nB, dbU.comp[0].faceCell.data(), kBnd.data(), eBnd.data(), gradU.data(), nC,
                                          dbU.nx.data(), dbU.ny.data(), dbU.nz.data(), uxb.data(), uyb.data(), uzb.data(),
                                          Ux.data(), Uy.data(), Uz.data(), dbU.comp[0].deltaCoeffs.data(), calcMask.data(),
                                          A0, scalar(1.0e-15), nutBnd.data());
    cudaCheck(cudaGetLastError(), "rkeNutBoundary");
}

void deviceRealizableNut(
    const DeviceBuffer<scalar>& rCmu,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& eps,
    DeviceBuffer<scalar>& nut)
{
    const int nC = static_cast<int>(k.size());
    nut.resize(nC);
    rkeNutKernel<<<nBlocks(nC), TPB>>>(nC, rCmu.data(), k.data(), eps.data(), nut.data());
    cudaCheck(cudaGetLastError(), "rkeNut");
}


void deviceEpsReactionRealizable(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& eps,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& magS,
    scalar nu,
    scalar C2,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source)
{
    rkeEpsReactionKernel<<<nBlocks(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), eps.data(), k.data(), magS.data(),
                                                      nu, C2, diag.data(), source.data());
    cudaCheck(cudaGetLastError(), "rkeEpsReaction");
}


// OF Foam::bound(field, floor): negative cells -> fvc::average(max(field,floor)); positive -> max(field,floor).
// Foam::bound's guard and its three numbers, over the field as it stands. OpenFOAM computes min(vsf)
// unconditionally (bound.C:38) because it IS the guard, so this is not an optional extra: the branch
// needs it either way. min, max and the arithmetic mean over the INTERNAL field only -- gAverage there
// is over primitiveField(), not the boundary and not volume-weighted.
bool deviceBoundingReport(
    const DeviceBuffer<scalar>& x,
    const DeviceBuffer<scalar>* xBnd,
    scalar                      lowerBound,
    scalar&                     minOut,
    scalar&                     maxOut,
    scalar&                     avgOut)
{
    static const bool on = [](){ const char* e = std::getenv("BRAE_BOUND_REPORT"); return !(e && std::atoi(e) == 0); }();
    if (!on || x.size() == 0) return false;
    DeviceBuffer<scalar> mmm(3);
    deviceMinMaxMeanInto(x, mmm.data());
    const bool haveBnd = xBnd && xBnd->size() > 0;
    DeviceBuffer<scalar> bmm;
    if (haveBnd)
    {
        bmm.resize(3);
        deviceMinMaxMeanInto(*xBnd, bmm.data());   // its mean is discarded: gAverage is internal-only
    }
    // ONE mailbox publish and ONE wait for the whole group (device_blas.cuh, DEVICE_READ_MAX_VALUES = 8),
    // so folding the boundary in costs a second reduction but not a second queue drain.
    scalar bMin = 0;
    scalar bMax = 0;
    scalar bAvg = 0;
    DeviceReadValue v[6];
    int n = 0;
    v[n].dSrc = mmm.data();     v[n].hDst = &minOut; v[n].isInt = false; ++n;
    v[n].dSrc = mmm.data() + 1; v[n].hDst = &maxOut; v[n].isInt = false; ++n;
    v[n].dSrc = mmm.data() + 2; v[n].hDst = &avgOut; v[n].isInt = false; ++n;
    if (haveBnd)
    {
        v[n].dSrc = bmm.data();     v[n].hDst = &bMin; v[n].isInt = false; ++n;
        v[n].dSrc = bmm.data() + 1; v[n].hDst = &bMax; v[n].isInt = false; ++n;
        v[n].dSrc = bmm.data() + 2; v[n].hDst = &bAvg; v[n].isInt = false; ++n;
    }
    deviceReadValues(v, n);
    if (haveBnd)
    {
        minOut = std::fmin(minOut, bMin);
        maxOut = std::fmax(maxOut, bMax);
    }
    (void)bAvg;                                    // read only to keep the group contiguous; see above
    return minOut < lowerBound;                    // bound.C:40, a STRICT less-than
}


void deviceBoundField(
    const DeviceMesh&     dm,
    DeviceBuffer<scalar>& x,
    scalar                floor,
    const char*           fieldName,
    const DeviceBoundary* db)
{
    // fvc::average(max(field, floor)) takes the mesh's face areas and the patches' values (bound.C:50, fvcAverage.C), as the
    // mirror closure's boundField does. MEASURED: the unweighted mean of faces below, with the cell's value on the boundary,
    // gave bounded cells 12.02 and 0.44 where OpenFOAM gave 31.58 and 6.46 (JUPITER job 2638365, pitzDailyTurb, epsilon at -41).
    static const bool unweighted = std::getenv("BRAE_CONTROL_BOUND_UNWEIGHTED") != nullptr;
    if (!unweighted)
    {
        if (!db) throw std::runtime_error("deviceBoundField: fvc::average reads the patch values, and no boundary was given");
        gpu::kEpsilonRAS::boundField(x, dm, *db, floor, fieldName);
        return;
    }
    // BEFORE the clamp, as OpenFOAM does (bound.C:42 precedes bound.C:48).
    if (fieldName)
    {
        DeviceBuffer<scalar> bvalReport;
        if (db && db->n) deviceBCValue(*db, x, bvalReport);
        scalar bMin = 0;
        scalar bMax = 0;
        scalar bAvg = 0;
        if (deviceBoundingReport(x, (db && db->n) ? &bvalReport : nullptr, floor, bMin, bMax, bAvg))
        {
            boundStore().push_back({fieldName, bMin, bMax, bAvg});
        }
    }
    const int nC = dm.nCells;
    DeviceBuffer<scalar> cl(static_cast<std::size_t>(nC));
    boundClampKernel<<<nBlocks(nC), TPB>>>(nC, floor, x.data(), cl.data());
    DeviceBuffer<scalar> fi;
    deviceInterpolate(dm, cl, fi);   // linearInterpolate(max(field,floor))
    DeviceBuffer<scalar> avg(static_cast<std::size_t>(nC));
    boundAvgGatherKernel<<<nBlocks(nC), TPB>>>(nC, dm.ownerStart.data(), dm.losort.data(), dm.losortStart.data(),
                                               dm.bndCellStart.data(), fi.data(), cl.data(), avg.data());
    boundApplyKernel<<<nBlocks(nC), TPB>>>(nC, floor, avg.data(), x.data());
    cudaCheck(cudaGetLastError(), "boundField");
}


void deviceWallEpsG0(
    const DeviceWallData& w,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    scalar nu,
    DeviceBuffer<scalar>& eps0,
    DeviceBuffer<scalar>& G0,
    const KEpsilonCoeffs& co,
    int nutWall,
    AtmNutkWall atm,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutwStored)   // see the header
{
    const int nC = static_cast<int>(k.size());
    eps0.resize(nC);
    G0.resize(nC);   // zero on-device (memsetAsync) instead of a host-vector alloc + H2D every iter
    cudaCheck(cudaMemsetAsync(eps0.data(), 0, nC*sizeof(scalar), cudaStreamPerThread), "eps0 zero");
    cudaCheck(cudaMemsetAsync(G0.data(),   0, nC*sizeof(scalar), cudaStreamPerThread), "G0 zero");
    // The WALL FUNCTIONS' Cmu, not the model's (wallCoeffs_.Cmu() in OpenFOAM, default 0.09).
    const scalar Cmu25 = std::pow(co.CmuWall, 0.25), Cmu75 = std::pow(co.CmuWall, 0.75), yplLam = yPlusLamHost(co.kappa, co.E);
    if (w.wfAtm.size() && !(nutwStored && nutwStored->size()))
    {
        throw std::runtime_error("brae: atmEpsilonWallFunction forms G from the stored wall nut "
                                 "(atmEpsilonWallFunctionFvPatchScalarField.C:48-49), and the closure was handed none");
    }
    if (w.nWC > 0)
        wallFnKernel<<<nBlocks(w.nWC), TPB>>>(w.nWC, w.wcCell.data(), w.wcStart.data(), w.wcFace.data(),
                                              w.wfY.data(), w.wfDc.data(), w.wfUwx.data(),
                                              w.wfUwy.data(), w.wfUwz.data(), w.invNw.data(), w.invNwByWallCell, k.data(), Ux.data(), Uy.data(),
                                              Uz.data(), nu, yplLam, Cmu25, Cmu75, co.kappa, co.E, atm, nutWall, co.epsLowRe, eps0.data(), G0.data(),
                                              (nuFace && nuFace->size()) ? nuFace->data() : nullptr,
                                              (nutwStored && nutwStored->size()) ? nutwStored->data() : nullptr,
                                              w.wfCmu25.size()  ? w.wfCmu25.data()  : nullptr,
                                              w.wfCmu75.size()  ? w.wfCmu75.data()  : nullptr,
                                              w.wfKappa.size()  ? w.wfKappa.data()  : nullptr,
                                              w.wfE.size()      ? w.wfE.data()      : nullptr,
                                              w.wfYplLam.size() ? w.wfYplLam.data() : nullptr,
                                              w.wfLowRe.size()  ? w.wfLowRe.data()  : nullptr,
                                              w.wfAtm.size()    ? w.wfAtm.data()    : nullptr,
                                              w.wfAtmZ0.size()  ? w.wfAtmZ0.data()  : nullptr,
                                              w.wfBlend.size()  ? w.wfBlend.data()  : nullptr,
                                              w.wfBlendN.size() ? w.wfBlendN.data() : nullptr);
    cudaCheck(cudaGetLastError(), "wallFn");
}


void deviceEpsReaction(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& eps,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& gByNu,
    const DeviceBuffer<scalar>& divU,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source,
    const KEpsilonCoeffs& co,
    const DeviceBuffer<scalar>* rho)
{
    epsReactionKernel<<<nBlocks(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), eps.data(), k.data(), gByNu.data(), divU.data(),
                                                   co.C1, co.C2, co.C3, co.Cmu,
                                                   co.rng ? 1 : 0, co.eta0, co.beta,
                                                   diag.data(), source.data(),
                                                   rho ? rho->data() : nullptr, suspSplitBeforeRhoControl() ? 1 : 0);
    cudaCheck(cudaGetLastError(), "epsReaction");
}


void deviceKReaction(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& eps,
    const DeviceBuffer<scalar>& G,
    const DeviceBuffer<scalar>& divU,
    DeviceBuffer<scalar>& diag,
    DeviceBuffer<scalar>& source,
    const DeviceBuffer<scalar>* rho)
{
    kReactionKernel<<<nBlocks(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), k.data(), eps.data(), G.data(), divU.data(),
                                                 diag.data(), source.data(), rho ? rho->data() : nullptr,
                                                 suspSplitBeforeRhoControl() ? 1 : 0);
    cudaCheck(cudaGetLastError(), "kReaction");
}


__global__
void atmZ0FillKernel(
    int n,
    scalar v,
    scalar* __restrict__ z0)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    z0[i] = v;
}


__global__
void atmZ0LawFillKernel(
    int n,
    scalar v,
    NutWallLawCase* __restrict__ law)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    law[i].z0 = v;
}


static bool atmZ0FrozenControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_ATM_Z0_FROZEN") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("  *** CONTROL MODE: a table-of-time z0 holds its value at the time the field was read. This run is "
                    "deliberately wrong. ***\n");
    }
    return on;
}


void deviceApplyAtmZ0(
    DeviceBuffer<scalar>& z0,
    const std::vector<AtmZ0Slot>& slots,
    scalar t)
{
    if (slots.empty() || atmZ0FrozenControl())
    {
        return;
    }
    for (const AtmZ0Slot& sl : slots)
    {
        if (sl.start < 0 || static_cast<std::size_t>(sl.start + sl.count) > z0.size())
        {
            throw std::runtime_error("brae: deviceApplyAtmZ0: a table-of-time z0's faces fall outside the device z0 array.");
        }
        if (sl.count == 0)
        {
            continue;
        }
        atmZ0FillKernel<<<nBlocks(sl.count), TPB>>>(sl.count, sl.fn.value(t), z0.data() + sl.start);
    }
    cudaCheck(cudaGetLastError(), "atmZ0Fill");
}


void deviceApplyAtmZ0(
    DeviceBuffer<NutWallLawCase>& law,
    const std::vector<AtmZ0Slot>& slots,
    scalar t)
{
    if (slots.empty() || atmZ0FrozenControl())
    {
        return;
    }
    for (const AtmZ0Slot& sl : slots)
    {
        if (sl.start < 0 || static_cast<std::size_t>(sl.start + sl.count) > law.size())
        {
            throw std::runtime_error("brae: deviceApplyAtmZ0: a table-of-time z0's faces fall outside the device wall laws.");
        }
        if (sl.count == 0)
        {
            continue;
        }
        atmZ0LawFillKernel<<<nBlocks(sl.count), TPB>>>(sl.count, sl.fn.value(t), law.data() + sl.start);
    }
    cudaCheck(cudaGetLastError(), "atmZ0LawFill");
}


void deviceBoundaryNut(
    const DeviceBoundary& db,
    const DeviceBuffer<label>& isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& nut,
    scalar nu,
    DeviceBuffer<scalar>& nutBnd,
    const KEpsilonCoeffs& co,
    AtmNutkWall atm,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<label>*  calcMask,
    const DeviceBuffer<scalar>* kBnd,
    const DeviceBuffer<scalar>* epsBnd,
    WallBlender blend,
    const NutWallFaceCoeffs* faceCo)
{
    // OF turbulenceModel::nu(patchi) = mu(patchi)/rho.boundaryField()[patchi] -- a per-FACE kinematic
    // viscosity. Constant-property incompressible flow makes that a single number, which is why the scalar
    // argument exists; compressible flow does not, so nuFace overrides it when supplied.
    nutBnd.resize(db.n);
    if (db.n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    const scalar Cmu25 = std::pow(co.Cmu, 0.25), yplLam = yPlusLamHost(co.kappa, co.E);
    const bool perFace = faceCo && faceCo->filled(db.n) && !wallCoeffsModelControl();
    boundaryNutKernel<<<nBlocks(db.n), TPB>>>(db.n, db.faceCell.data(), isWall.data(), y.data(), k.data(), nut.data(),
                                              nu, yplLam, Cmu25, co.kappa, co.E, atm, nutBnd.data(),
                                              nuFace ? nuFace->data() : nullptr,
                                              calcMask ? calcMask->data() : nullptr,
                                              kBnd ? kBnd->data() : nullptr,
                                              epsBnd ? epsBnd->data() : nullptr,
                                              co.Cmu,
                                              blend,
                                              perFace ? faceCo->Cmu25.data() : nullptr,
                                              perFace ? faceCo->kappa.data() : nullptr,
                                              perFace ? faceCo->E.data() : nullptr,
                                              perFace ? faceCo->yPlusLam.data() : nullptr);
    cudaCheck(cudaGetLastError(), "boundaryNut");
}




// out = a/b, face by face. Turns the compressible MASS flux back into the volumetric one the turbulence
// dilatation term needs (OF compressibleTurbulenceModel::phi()).
__global__
void divideFaceK(
    int n,
    const scalar* __restrict__ a,
    const scalar* __restrict__ b,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] / b[i];
}

// D <- rho*D + mu. OF's laplacian is alpha*rho*DEff with DEff kinematic, so the compressible coefficient
// is rho*(nut/sigma) + mu. D comes in built with nu = 0 so only the turbulent part is scaled.
static void scaleDEffCompressibleKE(
    const DeviceBuffer<scalar>& rho,
    const DeviceBuffer<scalar>& muLam,
    DeviceBuffer<scalar>& D)
{
    DeviceBuffer<scalar> t;
    deviceHadamard(t, rho, D);
    deviceCopy(D, t);
    deviceAxpy(1.0, muLam, D);
}

TurbGradControl turbGradControl()
{
    static const TurbGradControl c = []()
    {
        TurbGradControl t;
        const char* e = std::getenv("BRAE_CONTROL_TURB_GRAD_UNLIMITED");
        if (!e || !*e) return t;
        const std::string v(e);
        t.cd  = (v != "eqn");
        t.eqn = (v != "cd");
        std::fprintf(stderr, "brae CONTROL: BRAE_CONTROL_TURB_GRAD_UNLIMITED=%s -- the legacy closures take grad(k) and "
                     "grad(epsilon|omega) unlimited in%s%s, whatever the case's gradSchemes say\n",
                     e, t.cd ? " CDkOmega" : "", t.eqn ? " the laplacian correction and limitedLinear's limiter" : "");
        return t;
    }();
    return c;
}

void requireTurbGradLimits(const TurbScalarGradLimits& g, const char* closure)
{
    if (g.kField < 0.0 || g.eField < 0.0 || g.kLU < 0.0 || g.eLU < 0.0)
        throw std::runtime_error(std::string("brae: ") + closure + " was handed an unset TurbScalarGradLimits. The "
                                 "caller resolves the case's grad(k), grad(epsilon|omega) and linearUpwind gradient "
                                 "entries; a default here would run them unlimited under the case's name.");
}

void deviceKEpsilonCorrect(
    const DeviceMesh& dm,
    const DeviceWallData& wall,
    const DeviceBoundary& dbEps,
    const DeviceBoundary& dbK,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar>& k,
    DeviceBuffer<scalar>& eps,
    DeviceBuffer<scalar>& nut,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& phiBnd,
    scalar nu,
    scalar relaxEps,
    scalar relaxK,
    const ScalarStopRule& kStop,
    const ScalarStopRule& epsStop,
    bool bounded,
    bool boundedEps,   // div(phi,epsilon|omega) `bounded`; `bounded` above is div(phi,k)'s
    bool limitedK,
    bool limitedEps,
    scalar twoBykK,
    scalar twoBykEps,
    const KEpsilonCoeffs& co,
    int keCheckEvery,
    bool linearUpwindK,
    bool linearUpwindEps,
    bool nonOrth,
    bool gsK,
    bool gsEps,
    DeviceAMI* ami,
    DeviceCyclic* cyc,
    int nutWall,
    AtmNutkWall atm,
    const ScalarDdt& kDdt,
    const ScalarDdt& eDdt,
    const DeviceBuffer<scalar>* rho,          // compressible: alpha*rho on every RHS term + the diffusivity
    const DeviceBuffer<scalar>* muLam,        // compressible: laminar DYNAMIC viscosity mu [Pa s]
    const DeviceBuffer<scalar>* rhoBnd,       // compressible: rho at boundary faces (volumetric flux for divU)
    const DeviceBuffer<scalar>* nuWallFace,   // compressible: nu = mu_b/rho_b per WALL face (OF nu(patchi))
    const DeviceBuffer<scalar>* nutBnd,       // nut at boundary FACES -> DkEff/DepsEff(patchi), as OF's laplacian uses
    const DeviceBuffer<scalar>* muBnd,
    const TurbScalarGradLimits& gradLim,
    scalar gradULimitK,
                            const DeviceBuffer<label>*  fvoKMask,
                            const DeviceBuffer<scalar>* fvoKVal,
                            const DeviceBuffer<label>*  fvoEMask,
                            const DeviceBuffer<scalar>* fvoEVal,       // compressible: mu at boundary faces (the +mu of rho*D+mu)
                            int nSweeps,                              // solvers/<field>/nSweeps; see the declaration
                            bool gsSymmetric,
                             scalar lapLimit,   // see the declaration
                            const DeviceBuffer<scalar>* kBndStored,
                            const DeviceBuffer<scalar>* epsBndStored,
                            const DeviceBuffer<scalar>* divUAbsolute)
{
    requireTurbGradLimits(gradLim, "deviceKEpsilonCorrect");
    // grad(k) and grad(epsilon) as the two equations take them: the corrected laplacian's non-orthogonal
    // correction and limitedLinear's limiter (deviceSolveScalarTransport's fieldGradLimitK). Both ran unlimited.
    const scalar kEqnGradLimit = turbGradControl().eqn ? scalar(0) : gradLim.kField;
    const scalar eEqnGradLimit = turbGradControl().eqn ? scalar(0) : gradLim.eField;
    const int nC = dm.nCells;
    // BRAE_MEMX_TURB_RELEASE: each temporary back to the pool at its last read; not while a stage dump may read one later
    static const bool releaseAsked = memxTurbOn("BRAE_MEMX_TURB_RELEASE",
                                                "the kOmegaSST and kEpsilon closures' temporaries go back to the pool at "
                                                "their last read, before the solves");
    const bool rel = releaseAsked && !stageDumpActive();
    // production + divU, wall functions + near-wall override.
    DeviceBuffer<scalar> gByNu, rCmu, magS;
    // realizableKE: the correct's grad(U), kept for correctNut below
    DeviceBuffer<scalar> gradURealizable;
    // THE NAMED grad(U) SCHEME. OF's kEpsilon::correct() opens with `tmp<volTensorField> tgradU =
    // fvc::grad(U)`, which resolves gradSchemes `grad(U)` -- `cellLimited Gauss linear 1` on any case
    // that says so. kOmegaSST's brae path has honoured that for a long time; kEpsilon's never did, and
    // an UNLIMITED production gradient is larger exactly where the limiter would have bitten. Measured
    // on pimpleFoam/RAS/oscillatingInletACMI2D, step 1: GbyNu peaked at 1.9e+04 against OpenFOAM's
    // 3.6e+03 in the inlet channel, a factor of 5 on the production term itself.
    // ...and its base scheme: a leastSquares grad(U) takes this branch too, deviceGbyNu below being Gauss
    if (co.realizable || gradULimitK > scalar(0) || gradLim.uLeastSq)
    {
        DeviceBuffer<scalar> gradU;
        deviceGradU(dm, dbU, Ux, Uy, Uz, gradU, ami, cyc, nullptr, gradLim.uLeastSq);
        if (gradULimitK > scalar(0)) deviceCellLimitGradU(dm, dbU, Ux, Uy, Uz, gradU, gradULimitK, cyc, ami);
        deviceGByNuFromGradU(gradU, nC, gByNu);
        if (co.realizable)
        {
            deviceRealizableStrain(gradU, k, eps, co.A0, nC, rCmu, magS);
            deviceCopy(gradURealizable, gradU);
        }
    }
    else deviceGbyNu(dm, dbU, Ux, Uy, Uz, gByNu, ami, cyc);   // interface-aware grad(U) for production
    DeviceBuffer<scalar> G;
    deviceHadamard(G, nut, gByNu);
    // BRAE_DUMP_TERMS: GbyNu and its factors, before the wall override. Production is C1*Cmu*k*GbyNu,
    // and the term dump showed it collapsing two orders in one iteration while k held -- so GbyNu is the
    // suspect and it has to be looked at directly rather than inferred from the product.
    if (const char* td = std::getenv("BRAE_DUMP_TERMS"))
    {
        static int gCall = 0;
        const int gi = gCall++;
        std::error_code gec; std::filesystem::create_directories(td, gec);
        char gfn[512]; std::snprintf(gfn, sizeof gfn, "%s/gbynu_%04d", td, gi);
        std::ofstream go(gfn); go.precision(10);
        const std::vector<scalar> hG = gByNu.host(), hK = k.host(), hE = eps.host(), hN = nut.host();
        // The full gradU tensor too: GbyNu is a contraction, so a low value can mean either a small
        // gradient or a gradient that is nearly antisymmetric (pure rotation contracts to ~0 legitimately).
        // Only the components separate those two.
        DeviceBuffer<scalar> gradUd;
        deviceGradU(dm, dbU, Ux, Uy, Uz, gradUd, ami, cyc, nullptr, gradLim.uLeastSq);
        if (gradULimitK > scalar(0)) deviceCellLimitGradU(dm, dbU, Ux, Uy, Uz, gradUd, gradULimitK, cyc, ami);
        const std::vector<scalar> hT = gradUd.host();
        go << "# cell gByNu k eps nut g0..g8 (OF-convention gradU, column i = grad(U_i))\n";
        for (int c = 0; c < nC; ++c)
        {
            go << c << ' ' << hG[c] << ' ' << hK[c] << ' ' << hE[c] << ' ' << hN[c];
            for (int q = 0; q < 9; ++q) go << ' ' << hT[q*nC + c];   // 9*nC, component-major
            go << '\n';
        }
    }
    // TWO divergences, as in the SST. "bounded" subtracts div of the flux the CONVECTION carries (the
    // MASS flux when compressible); the reactions' dilatation term is div of the VOLUMETRIC flux, which
    // OF builds from compressibleTurbulenceModel::phi() = phi/fvc::interpolate(rho). Equal at constant
    // rho, so incompressible is bit-identical.
    DeviceBuffer<scalar> divPhi;
    deviceDiv(dm, phiInt, phiBnd, divPhi);
    if (ami && ami->n) interfaceAddDiv(*ami, dm.V, divPhi);   // interface flux into div(phi) (bounded term)
    if (cyc && cyc->n) interfaceAddDiv(*cyc, dm.V, divPhi);
    DeviceBuffer<scalar> divU;
    if (rho && rhoBnd && rhoBnd->size())
    {
        DeviceBuffer<scalar> rhoF;
        deviceInterpolate(dm, *rho, rhoF);
        const int nIf = dm.nInternalFaces;
        DeviceBuffer<scalar> pvI(static_cast<std::size_t>(nIf));
        divideFaceK<<<nBlocks(nIf), TPB>>>(nIf, phiInt.data(), rhoF.data(), pvI.data());
        const int nB = static_cast<int>(phiBnd.size());
        DeviceBuffer<scalar> pvB(static_cast<std::size_t>(nB));
        if (nB > 0) divideFaceK<<<nBlocks(nB), TPB>>>(nB, phiBnd.data(), rhoBnd->data(), pvB.data());
        cudaCheck(cudaGetLastError(), "keVolFlux");
        deviceDiv(dm, pvI, pvB, divU);
        // ...and the pair's faces, whose flux is the MASS flux too (interfaceAddDivVolumetric)
        if (ami && ami->n) interfaceAddDivVolumetric(*ami, *rho, dm.V, divU);
        if (cyc && cyc->n) interfaceAddDivVolumetric(*cyc, *rho, dm.V, divU);
    }
    else if (divUAbsolute) deviceCopy(divU, *divUAbsolute);   // a moving mesh: the absolute flux's (see the declaration)
    else deviceCopy(divU, divPhi);
    if (divUAbsolute && rho && rhoBnd && rhoBnd->size())
    {
        throw std::runtime_error("brae: deviceKEpsilonCorrect: an absolute divU on a compressible mesh (no compressible solver moves its mesh)");
    }
    DeviceBuffer<scalar> eps0, G0;
    DeviceBuffer<scalar> nutwStored;
    deviceRefreshWallVelocity(wall, dbU, Ux, Uy, Uz);
    deviceWallEpsG0(wall, k, Ux, Uy, Uz, nu, eps0, G0, co, nutWall, atm, nuWallFace,
                    deviceStoredWallNut(wall, nutBnd, nutwStored, "kEpsilon"));
    // BRAE_DUMP_TERMS: the wall-function inputs, BEFORE the override rewrites eps/eps0. eps0 is the raw
    // near-wall value invNw*Cmu^.75*k^1.5/(kappa*y), so a disagreement with OF here is one of invNw
    // (the corner weighting, 1/nWallFaces), y, or k -- and the three are separable only side by side.
    if (const char* wd = std::getenv("BRAE_DUMP_TERMS"))
    {
        static int wCall = 0;
        const int wi = wCall++;
        std::error_code wec; std::filesystem::create_directories(wd, wec);
        char wfn[512]; std::snprintf(wfn, sizeof wfn, "%s/wall_%04d", wd, wi);
        std::ofstream wo(wfn); wo.precision(10);
        const std::vector<scalar> hE0 = eps0.host(), hG0 = G0.host(), hW = wall.wallW.size() ? wall.wallW.host() : std::vector<scalar>(nC, 1.0);
        std::vector<scalar> hInv = wall.invNw.host();
        const std::vector<scalar> hE = eps.host(), hK = k.host();
        const std::vector<label>  hIs = wall.isWallCell.host();
        if (wall.invNwByWallCell)
        {
            // one entry a wall cell: spread back over the cells for the dump's per-cell columns
            const std::vector<label> hWc = wall.wcCell.host();
            std::vector<scalar> byCell(static_cast<std::size_t>(nC), scalar(0));
            for (std::size_t i = 0; i < hWc.size(); ++i)
            {
                byCell[static_cast<std::size_t>(hWc[i])] = hInv[i];
            }
            hInv = std::move(byCell);
        }
        wo << "# cell isWall wallW invNw eps0 G0 epsIn k\n";
        for (int c = 0; c < nC; ++c)
            wo << c << ' ' << (int)hIs[c] << ' ' << hW[c] << ' ' << hInv[c] << ' '
               << hE0[c] << ' ' << hG0[c] << ' ' << hE[c] << ' ' << hK[c] << '\n';
    }
    // epsilon's patches as the last evaluate left them: updateCoeffs below writes the wall cells and nothing evaluates after it, so the
    // equation's gradient reads the old value on a zeroGradient face beside a wall cell, as deviceKOmegaSSTCorrect's obv has why.
    DeviceBuffer<scalar> ebvStored;
    if (epsBndStored && epsBndStored->size() == static_cast<std::size_t>(dbEps.n))
        deviceCopy(ebvStored, *epsBndStored);
    else
        deviceBCValue(dbEps, eps, ebvStored);
    overrideKernel<<<nBlocks(nC), TPB>>>(nC, wall.isWallCell.data(), G0.data(), eps0.data(), G.data(), eps.data(),
                                          wall.wallW.size() ? wall.wallW.data() : nullptr);
    DeviceBuffer<scalar> ebv;
    deviceBCValue(dbEps, eps, ebv);
    deviceBCKeepStored(dbEps, ebvStored, ebv);
    if (rel)
    {
        G0.release();
        nutwStored.release();
        ebvStored.release();
    }
    static const bool gradLive = std::getenv("BRAE_CONTROL_TURB_GRAD_LIVE") != nullptr;
    // epsilon's own equation sets what it can reach, C1 G = C2 epsilon: solvers/common/solution_health.cuh. None for the realizable closure,
    // whose production is not G.
    secondFieldLimit().limit = co.realizable ? scalar(0) : std::max(deviceFixedFaceMax(dbEps, ebv), (co.C1 / co.C2) * deviceFieldMax(G));

    // epsilon equation (loose solve) with the near-wall setValues constraint
    // DepsilonEff = nut/sigmaEps + nu. OF's laplacian is alpha*rho*DepsilonEff, so compressible wants
    // rho*(nut/sigmaEps) + mu -- build it kinematic with nu=0 then scale, exactly as the SST does.
    DeviceBuffer<scalar> Deps(static_cast<std::size_t>(nC));
    depsKernel<<<nBlocks(nC), TPB>>>(nC, nut.data(), co.sigmaEps, (rho ? scalar(0) : nu), Deps.data());
    if (rho && muLam) scaleDEffCompressibleKE(*rho, *muLam, Deps);
    // OF's laplacian(DepsilonEff, epsilon) uses the PATCH diffusivity, DepsilonEff(patchi) = nut_b/sigmaEps
    // + nu_b -- not the adjacent cell's. Identical wherever nut_b happens to equal nut_cell, which is why
    // this only shows up once nut_b is evaluated correctly (see the boundaryNut 'calculated' branch).
    DeviceBuffer<scalar> DepsB, DkB;
    if (nutBnd && nutBnd->size())
    {
        const int nB = static_cast<int>(nutBnd->size());
        DepsB.resize(nB); DkB.resize(nB);
        depsKernel<<<nBlocks(nB), TPB>>>(nB, nutBnd->data(), co.sigmaEps, (rho ? scalar(0) : nu), DepsB.data());
        depsKernel<<<nBlocks(nB), TPB>>>(nB, nutBnd->data(), co.sigmaK,   (rho ? scalar(0) : nu), DkB.data());
        cudaCheck(cudaGetLastError(), "DEffBnd");
        if (rho && rhoBnd && muBnd && muBnd->size())
        {
            scaleDEffCompressibleKE(*rhoBnd, *muBnd, DepsB);
            scaleDEffCompressibleKE(*rhoBnd, *muBnd, DkB);
        }
    }
    // CONTROL BRAE_CONTROL_TURB_RELEASE_EARLY=1: the production released before the epsilon equation reads it
    static const bool releaseEarly = std::getenv("BRAE_CONTROL_TURB_RELEASE_EARLY") != nullptr;
    if (rel && releaseEarly)
    {
        gByNu.release();
    }
    deviceSolveScalarTransport(dm, dbEps, eps, "epsilon", Deps, phiInt, phiBnd, divPhi, boundedEps, limitedEps, linearUpwindEps, nonOrth, twoBykEps,
                               relaxEps, epsStop, keCheckEvery, gsEps,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){
                                   if (co.realizable) deviceEpsReactionRealizable(dm, eps, k, magS, nu, co.C2, diag, src);
                                   else               deviceEpsReaction(dm, eps, k, gByNu, divU, diag, src, co, rho); },
                               &wall, &eps0, ami, cyc, eDdt, DepsB.size() ? &DepsB : nullptr, gradLim.eLU,
                               true, fvoEMask, fvoEVal,
                               // limField/limGrad* null (a scalar builds its own limiter), precon null
                               // (Jacobi), then nSweeps -- the case's own smoothSolver sweep count.
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, nSweeps, gsSymmetric,
                               /*boundFloor*/co.epsilonMin, eEqnGradLimit, gradLive ? nullptr : &ebv, lapLimit,
                               /*fieldGrad*/nullptr, nullptr, nullptr, gradLim.eLULeastSq, gradLim.eFieldLeastSq);
    // the epsilon equation's own terms; the realizable closure's correctNut takes a fresh strain
    if (rel)
    {
        for (DeviceBuffer<scalar>* b : {&Deps, &DepsB, &eps0, &ebv, &gByNu, &magS})
        {
            b->release();
        }
    }

    // k equation (loose solve)
    DeviceBuffer<scalar> Dk(static_cast<std::size_t>(nC));
    depsKernel<<<nBlocks(nC), TPB>>>(nC, nut.data(), co.sigmaK, (rho ? scalar(0) : nu), Dk.data());
    if (rho && muLam) scaleDEffCompressibleKE(*rho, *muLam, Dk);
    deviceSolveScalarTransport(dm, dbK, k, "k", Dk, phiInt, phiBnd, divPhi, bounded, limitedK, linearUpwindK, nonOrth, twoBykK,
                               relaxK, kStop, keCheckEvery, gsK,
                               [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src){ deviceKReaction(dm, k, eps, G, divU, diag, src, rho); },
                               nullptr, nullptr, ami, cyc, kDdt, DkB.size() ? &DkB : nullptr, gradLim.kLU,
                               true, fvoKMask, fvoKVal,
                               // limField/limGrad* null (a scalar builds its own limiter), precon null
                               // (Jacobi), then nSweeps -- the case's own smoothSolver sweep count.
                               /*limField*/nullptr, /*limGradX*/nullptr, /*limGradY*/nullptr,
                               /*limGradZ*/nullptr, /*precon*/nullptr, nSweeps, gsSymmetric,
                               /*boundFloor*/co.kMin, kEqnGradLimit,
                               (kBndStored && kBndStored->size() == static_cast<std::size_t>(dbK.n)) ? kBndStored : nullptr,
                               lapLimit,
                               /*fieldGrad*/nullptr, nullptr, nullptr, gradLim.kLULeastSq, gradLim.kFieldLeastSq);

    // correctNut (cell): nut = Cmu k^2 / eps (realizableKE: rCmu k^2 / eps with the variable Cmu).
    // realizableKE's rCmu is 1/(A0 + As*Us*k/epsilon) evaluated INSIDE correctNut(gradU, S2, magS), with the k and epsilon
    // just solved and the correct's own grad(U) (realizableKE.C:71, 83, 331); the one taken above, for the production, held
    // the old k and epsilon. MEASURED on validation/pipeCyclicAMI (realizableKE): brae restarted after five iterations
    // against its continuous run, one iteration on, k 8.3e-02 and p 3.6e-01; kEpsilon and laminar bit-identical (Arrhenius
    // 6098402). The host reference (realizableKE_cpp.cu) does it this way. CONTROL BRAE_CONTROL_REALIZABLE_STALE_RCMU=1: the
    // production's rCmu, as before.
    if (co.realizable)
    {
        static const bool staleRCmu = std::getenv("BRAE_CONTROL_REALIZABLE_STALE_RCMU") != nullptr;
        if (!staleRCmu && gradURealizable.size())
        {
            DeviceBuffer<scalar> magSNow;
            deviceRealizableStrain(gradURealizable, k, eps, co.A0, nC, rCmu, magSNow);
        }
        deviceRealizableNut(rCmu, k, eps, nut);
    }
    else
    {
        deviceNut(k, eps, nut, co);
    }
}


// OF kOmegaSSTBase::correct/correctNut use tgradU = fvc::grad(U) = the named grad(U) scheme for BOTH the strain


namespace {
// The first evaluation's Newton seed of an iterative wall function (nutUSpalding, nutUBlended): OpenFOAM's calcUTau starts from
// ut = sqrt((nutw + nuw) magGradU) with nutw = *this, the patch's own values, which on the first evaluation are the ones read
// from the case's nut file (nutUSpaldingWallFunctionFvPatchScalarField.C:135-145, nutUBlended...C:95-102). brae started from
// zero: from a developed start (snappyHexMesh's Ahmed body, SpalartAllmaras, OpenFOAM's iteration 150) its 10 Newton steps
// from the laminar estimate stopped at 7.3e-6 on wall faces where OpenFOAM's are 7.8e-4, and U was 7.9e-2 from OpenFOAM's in
// the wall cells after one iteration (Arrhenius job 5067080). A file holding zeros, as a cold start's, seeds zero as before.
// CONTROL BRAE_CONTROL_WALL_NUT_ZERO_SEED=1: the zero seed, as before
void wallNutFirstSeed(
    DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>* nutFile,
    int n,
    const char* what)
{
    static const bool zeroSeed = std::getenv("BRAE_CONTROL_WALL_NUT_ZERO_SEED") != nullptr;
    if (nutFile && static_cast<int>(nutFile->size()) == n && !zeroSeed)
        cudaCheck(cudaMemcpyAsync(nutBnd.data(), nutFile->data(), n * sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                  what);
    else
        cudaCheck(cudaMemsetAsync(nutBnd.data(), 0, n * sizeof(scalar), cudaStreamPerThread), what);
}
}  // namespace

namespace {  // wall-function nut kernels (spaldingNut/blendedNut), used by deviceBoundaryNut* below
// |U_cell - U_wall| at boundary face i of cell c. OpenFOAM's velocity wall functions take the wall cell's velocity relative to
// the wall, mag(Uw.patchInternalField() - Uw), and |snGrad(U)| from the same difference (nutUSpaldingWallFunction
// FvPatchScalarField.C:52-53, 126-127; nutUBlendedWallFunction, nutUWallFunction alike). These kernels took |U_cell|, a wall
// at rest: on movingCone's moving wall SpalartAllmaras' nut was 4 to 12 times OpenFOAM's (Arrhenius 6227903). A wall at
// rest has U_b = 0 exactly, so its faces are unchanged bit for bit.
__device__ inline scalar magRelativeToWall(
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    int c,
    int i)
{
    const scalar dx = Ubx ? Ux[c] - Ubx[i] : Ux[c];
    const scalar dy = Uby ? Uy[c] - Uby[i] : Uy[c];
    const scalar dz = Ubz ? Uz[c] - Ubz[i] : Uz[c];
    return sqrt(dx*dx + dy*dy + dz*dz);
}

// U's patch values, the wall's velocity the kernels above subtract. CONTROL BRAE_CONTROL_WALL_FUNCTION_WALL_AT_REST=1: none,
// so every wall is taken at rest, as before.
bool wallVelocity(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    DeviceBuffer<scalar> (&ub)[3])
{
    static const bool atRest = std::getenv("BRAE_CONTROL_WALL_FUNCTION_WALL_AT_REST") != nullptr;
    if (atRest)
    {
        return false;
    }
    deviceBCValue(dbU.comp[0], Ux, ub[0]);
    deviceBCValue(dbU.comp[1], Uy, ub[1]);
    deviceBCValue(dbU.comp[2], Uz, ub[2]);
    return true;
}
// nutUSpaldingWallFunction: wall faces -> Newton uTau from Spalding's law, nut = max(0, uTau^2/magGradU - nu).
// magUp = |U_cell - U_wall|, magGradU = |snGrad U| = magUp*deltaCoeffs; y = near-wall distance. U_wall is U's patch value
// (wallVelocity), null for a wall at rest.
// Warm-started from the previous wall nut (nutBnd in/out, OpenFOAM's `nutw = *this`), under each face's patch's own tolerance and
// maxIter (spaldingNutValue)
__global__
void spaldingNutKernel(
    int n,
    const label* __restrict__ fc,
    const label* __restrict__ isWall,
    const scalar* __restrict__ y,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,   // U's patch values (wallVelocity), null: a wall at rest
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    const scalar* __restrict__ nutCell,
    scalar nu,
    scalar kappa,
    scalar E,
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ tolerance,   // the face's patch's own Newton controls (SpaldingFaceControls)
    const label* __restrict__ maxIter,
    const scalar* __restrict__ nuFace,   // compressible: per-face nu = mu_b/rho_b, null -> the scalar nu
    const scalar* __restrict__ nutFile,  // the patch's OWN nut boundaryField, null -> extrapolate
    // the face's nut patch's own kappa and E (NutWallFaceCoeffs; nutWallFunctionFvPatchScalarField.C:46); null -> the scalars
    const scalar* __restrict__ fKappa,
    const scalar* __restrict__ fE)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int c = fc[i];
    // OF evaluates nut on a non-wall patch from that patch's OWN boundaryField; extrapolating the
    // adjacent cell is 607x wrong at a `calculated` inlet (see rhosimplefoam-ground-truth-port.md).
    if (!isWall[i]) { nutBnd[i] = nutFile ? nutFile[i] : nutCell[c]; return; }
    const scalar magUp = magRelativeToWall(Ux, Uy, Uz, Ubx, Uby, Ubz, c, i);
    const scalar magGradU = magUp * dc[i];
    const scalar nuw = nuFace ? nuFace[i] : nu;
    const scalar kappaF = fKappa ? fKappa[i] : kappa;
    const scalar EF = fE ? fE[i] : E;
    nutBnd[i] = spaldingNutValue(magUp, magGradU, y[i], nuw, kappaF, EF, nutBnd[i], tolerance[i], static_cast<int>(maxIter[i]));
}


// nutUBlendedWallFunction (OpenFOAM v2412): wall faces -> uTau from the binomial blend of the viscous and
// log velocity scales, nut = max(0, uTau^2/magGradU - nu). uTau = (uTauVis^n + uTauLog^n)^(1/n), n=4:
//   yPlus = y*uTau/nu ; uTauVis = magUp/yPlus ; uTauLog = kappa*magUp/log(max(E*yPlus, 1+1e-4)).
// 10 iters, tol 1e-3, under-relaxed uTau update (ut = 0.5*(ut+utNew)), warm-started like the Spalding kernel.
// magGradU is |snGrad U| = |U_cell - U_wall|*deltaCoeffs, as in spaldingNutKernel; magUp is the TANGENTIAL part of
// U_cell - U_wall: OpenFOAM removes the normal component before the law (nutUBlendedWallFunctionFvPatchScalarField.C:88-89,
// `Up -= n*(n & Up)`), where nutUSpalding and nutU take the whole difference. brae took the whole difference here too: in a
// cavity's corner cells, where the flow turns into the wall, the wall nut was 0.319 where OpenFOAM's is 0.283, and 0.0370 for
// 0.00465 (pisoFoam/RAS/cavity under kEpsilon, Arrhenius 6228076). CONTROL BRAE_CONTROL_BLENDED_NORMAL_KEPT=1: nx is passed
// null and the whole difference is taken, as before.
__global__
void blendedNutKernel(
    int n,
    const label* __restrict__ fc,
    const label* __restrict__ isWall,
    const scalar* __restrict__ y,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,   // U's patch values (wallVelocity), null: a wall at rest
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    const scalar* __restrict__ nx,    // the faces' unit normals; null: the control, the whole difference
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ nutCell,
    scalar nu,
    scalar kappa,
    scalar E,
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ nuFace,   // compressible: per-face nu = mu_b/rho_b, null -> the scalar nu
    const scalar* __restrict__ nutFile,  // the patch's OWN nut boundaryField, null -> extrapolate
    // the face's nut patch's own kappa, E and n (NutWallFaceCoeffs); null -> the scalars and n 4
    const scalar* __restrict__ fKappa,
    const scalar* __restrict__ fE,
    const scalar* __restrict__ fN)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int c = fc[i];
    // OF evaluates nut on a non-wall patch from that patch's OWN boundaryField; extrapolating the
    // adjacent cell is 607x wrong at a `calculated` inlet (see rhosimplefoam-ground-truth-port.md).
    if (!isWall[i]) { nutBnd[i] = nutFile ? nutFile[i] : nutCell[c]; return; }
    const scalar kappaF = fKappa ? fKappa[i] : kappa;
    const scalar EF = fE ? fE[i] : E;
    const scalar magGradU = magRelativeToWall(Ux, Uy, Uz, Ubx, Uby, Ubz, c, i) * dc[i];
    scalar magUp = magGradU / dc[i];
    if (nx)
    {
        scalar upx = Ubx ? Ux[c] - Ubx[i] : Ux[c];
        scalar upy = Uby ? Uy[c] - Uby[i] : Uy[c];
        scalar upz = Ubz ? Uz[c] - Ubz[i] : Uz[c];
        const scalar un = nx[i] * upx + ny[i] * upy + nz[i] * upz;
        upx -= nx[i] * un;
        upy -= ny[i] * un;
        upz -= nz[i] * un;
        magUp = sqrt(upx * upx + upy * upy + upz * upz);
    }
    const scalar nuw = nuFace ? nuFace[i] : nu;
    // the patch's own exponent n (nutUBlendedWallFunctionFvPatchScalarField.C:115, :173): its default 4 keeps the form this
    // kernel has always run (and G0 shares, nut_wall_function.cuh); another takes calcUTau's pow form, as the interFoam and
    // rhoCentralFoam closures run it (nutUBlendedWallValue)
    if (fN && fN[i] != scalar(4))
    {
        nutBnd[i] = nutUBlendedWallValue(magUp, magGradU, y[i], nuw, kappaF, EF, fN[i], nutBnd[i]);
        return;
    }
    nutBnd[i] = blendedNutValue(magUp, magGradU, y[i], nuw, kappaF, EF, nutBnd[i]);   // shared with G0 (nut_wall_function.cuh)
}
} // namespace


SpaldingFaceControls spaldingFaceControls(const GeometricField<scalar>& nut, const std::vector<FvPatch>& fvp)
{
    std::vector<scalar> tol;
    std::vector<label> its;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        const bool spalding = pi < nut.boundary.size() && nut.boundary[pi] && nut.boundary[pi]->isNutUSpalding();
        const scalar t = spalding ? nut.boundary[pi]->nutUTolerance() : scalar(0.01);
        const label m = spalding ? nut.boundary[pi]->nutUMaxIter() : label(10);
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            tol.push_back(t);
            its.push_back(m);
        }
    }
    SpaldingFaceControls out;
    out.tolerance.copyFrom(tol);
    out.maxIter.copyFrom(its);
    return out;
}

void deviceBoundaryNutSpalding(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nutCell,
    scalar nu,
    const SpalartAllmarasCoeffs& co,
    DeviceBuffer<scalar>& nutBnd,
    const SpaldingFaceControls& controls,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile,
    const NutWallFaceCoeffs* faceCo)
{
    // OF turbulenceModel::nu(patchi) = mu(patchi)/rho.boundaryField()[patchi] -- a per-FACE kinematic
    // viscosity. Constant-property incompressible flow makes that a single number, which is why the scalar
    // argument exists; compressible flow does not, so nuFace overrides it when supplied.

    const int n = dbU.comp[0].n;
    if (static_cast<int>(nutBnd.size()) != n)   // first call: OpenFOAM's seed (warm-starts thereafter)
    {
        nutBnd.resize(n);
        wallNutFirstSeed(nutBnd, nutFile, n, "spalding init");
    }
    if (n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    if (static_cast<int>(controls.tolerance.size()) != n || static_cast<int>(controls.maxIter.size()) != n)
        throw std::logic_error("deviceBoundaryNutSpalding: " + std::to_string(controls.tolerance.size()) + " faces' Newton controls for "
                               + std::to_string(n) + " boundary faces (spaldingFaceControls)");
    const bool perFace = faceCo && faceCo->filled(n) && !wallCoeffsModelControl();
    DeviceBuffer<scalar> ub[3];
    const bool moving = wallVelocity(dbU, Ux, Uy, Uz, ub);
    spaldingNutKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].faceCell.data(), isWall.data(), y.data(),
                                           dbU.comp[0].deltaCoeffs.data(), Ux.data(), Uy.data(), Uz.data(),
                                           moving ? ub[0].data() : nullptr, moving ? ub[1].data() : nullptr,
                                           moving ? ub[2].data() : nullptr,
                                           nutCell.data(), nu, co.kappa, co.E, nutBnd.data(),
                                           controls.tolerance.data(), controls.maxIter.data(),
                                           nuFace ? nuFace->data() : nullptr,
                                           nutFile ? nutFile->data() : nullptr,
                                           perFace ? faceCo->kappa.data() : nullptr,
                                           perFace ? faceCo->E.data() : nullptr);
    cudaCheck(cudaGetLastError(), "spaldingNut");
}


// nutUBlendedWallFunction wall nut (velocity-based binomial blend). kappa/E passed explicitly so it works
// on ANY RAS model (kEpsilon/kOmegaSST/SA), honouring the 0/nut BC type rather than the model.
void deviceBoundaryNutBlended(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nutCell,
    scalar nu,
    scalar kappa,
    scalar E,
    DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile,
    const NutWallFaceCoeffs* faceCo)
{
    // OF turbulenceModel::nu(patchi) = mu(patchi)/rho.boundaryField()[patchi] -- a per-FACE kinematic
    // viscosity. Constant-property incompressible flow makes that a single number, which is why the scalar
    // argument exists; compressible flow does not, so nuFace overrides it when supplied.

    const int n = dbU.comp[0].n;
    if (static_cast<int>(nutBnd.size()) != n)   // first call: OpenFOAM's seed (warm-starts thereafter)
    {
        nutBnd.resize(n);
        wallNutFirstSeed(nutBnd, nutFile, n, "blended init");
    }
    const bool perFace = faceCo && faceCo->filled(n) && !wallCoeffsModelControl();
    // the exponent n is the patch's own condition, not a coefficient the control reverts
    const bool perFaceN = faceCo && faceCo->blendedN.size() == static_cast<std::size_t>(n) && n > 0;
    if (n == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    DeviceBuffer<scalar> ub[3];
    const bool moving = wallVelocity(dbU, Ux, Uy, Uz, ub);
    static const bool normalKept = std::getenv("BRAE_CONTROL_BLENDED_NORMAL_KEPT") != nullptr;
    if (!normalKept && (static_cast<int>(dbU.nx.size()) != n || static_cast<int>(dbU.ny.size()) != n
                        || static_cast<int>(dbU.nz.size()) != n))
    {
        throw std::runtime_error("brae: nutUBlendedWallFunction: U's boundary carries " + std::to_string(dbU.nx.size())
                                 + " face normals for " + std::to_string(n) + " faces; the law takes the tangential "
                                 "velocity (nutUBlendedWallFunctionFvPatchScalarField.C:88-89)");
    }
    blendedNutKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].faceCell.data(), isWall.data(), y.data(),
                                          dbU.comp[0].deltaCoeffs.data(), Ux.data(), Uy.data(), Uz.data(),
                                          moving ? ub[0].data() : nullptr, moving ? ub[1].data() : nullptr,
                                          moving ? ub[2].data() : nullptr,
                                          normalKept ? nullptr : dbU.nx.data(),
                                          normalKept ? nullptr : dbU.ny.data(),
                                          normalKept ? nullptr : dbU.nz.data(),
                                          nutCell.data(), nu, kappa, E, nutBnd.data(),
                                          nuFace ? nuFace->data() : nullptr,
                                          nutFile ? nutFile->data() : nullptr,
                                          perFace ? faceCo->kappa.data() : nullptr,
                                          perFace ? faceCo->E.data() : nullptr,
                                          perFaceN ? faceCo->blendedN.data() : nullptr);
    cudaCheck(cudaGetLastError(), "blendedNut");
}


} // namespace brae

namespace brae {
namespace {
// nutUWallFunction boundary nut: log-law yPlus, STEPWISE blend (OF's default). Shares the wall-face
// geometry and the |U_cell - U_wall| convention with the Spalding/Blended kernels above.
__global__
void nutUWallKernel(
    int n, const label* __restrict__ fc, const label* __restrict__ isWall,
    const scalar* __restrict__ y, const scalar* __restrict__ dc,
    const scalar* __restrict__ Ux, const scalar* __restrict__ Uy, const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx, const scalar* __restrict__ Uby, const scalar* __restrict__ Ubz,
    const scalar* __restrict__ nutCell,
    scalar nu,
    scalar kappa,
    scalar E,
    scalar yPlusLam,
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ nuFace,
    const scalar* __restrict__ nutFile,
    WallBlender blend,   // the walls' blender (nutUWallFunctionFvPatchScalarField.C:76-157); kind -1: stepwise
    // the face's nut patch's own kappa, E and yPlusLam (NutWallFaceCoeffs; nutUWallFunctionFvPatchScalarField.C:46); null ->
    // the scalars
    const scalar* __restrict__ fKappa,
    const scalar* __restrict__ fE,
    const scalar* __restrict__ fYplLam)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = fc[i];
    // OF evaluates nut on a non-wall patch from that patch's OWN boundaryField; extrapolating the
    // adjacent cell is 607x wrong at a `calculated` inlet (see rhosimplefoam-ground-truth-port.md).
    if (!isWall[i]) { nutBnd[i] = nutFile ? nutFile[i] : nutCell[c]; return; }
    const scalar magUp = magRelativeToWall(Ux, Uy, Uz, Ubx, Uby, Ubz, c, i);
    const scalar nuw = nuFace ? nuFace[i] : nu;
    const scalar kappaF = fKappa ? fKappa[i] : kappa;
    const scalar EF = fE ? fE[i] : E;
    const scalar yplLamF = fYplLam ? fYplLam[i] : yPlusLam;
    nutBnd[i] = nutUWallBlendedValue(blend, magUp, y[i], nuw, kappaF, EF, yplLamF);
    (void)dc;
}
}   // namespace

void deviceBoundaryNutU(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>& isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nutCell,
    scalar nu, scalar kappa, scalar E,
    DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile,
    WallBlender blend,
    const NutWallFaceCoeffs* faceCo)
{
    const int n = dbU.comp[0].n;
    if (!n) return;
    if (static_cast<int>(nutBnd.size()) != n) nutBnd.resize(n);
    const bool perFace = faceCo && faceCo->filled(n) && !wallCoeffsModelControl();
    DeviceBuffer<scalar> ub[3];
    const bool moving = wallVelocity(dbU, Ux, Uy, Uz, ub);
    nutUWallKernel<<<nBlocks(n), TPB>>>(n, dbU.comp[0].faceCell.data(), isWall.data(), y.data(),
                                        dbU.comp[0].deltaCoeffs.data(), Ux.data(), Uy.data(), Uz.data(),
                                        moving ? ub[0].data() : nullptr, moving ? ub[1].data() : nullptr,
                                        moving ? ub[2].data() : nullptr,
                                        nutCell.data(), nu, kappa, E, yPlusLamHost(kappa, E), nutBnd.data(),
                                        nuFace ? nuFace->data() : nullptr,
                                        nutFile ? nutFile->data() : nullptr,
                                        blend,
                                        perFace ? faceCo->kappa.data() : nullptr,
                                        perFace ? faceCo->E.data() : nullptr,
                                        perFace ? faceCo->yPlusLam.data() : nullptr);
    cudaCheck(cudaGetLastError(), "nutUWall");
}

namespace {
// deviceBoundaryNutLaw's faces; the non-wall faces as nutUWallKernel leaves them
__global__
void nutWallLawKernel(
    int n,
    const label* __restrict__ fc,
    const label* __restrict__ isWall,
    const scalar* __restrict__ y,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    const scalar* __restrict__ nx,
    const scalar* __restrict__ ny,
    const scalar* __restrict__ nz,
    const scalar* __restrict__ kCell,
    const scalar* __restrict__ nutCell,
    scalar nu,
    NutWallLawCase law,
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ nuFace,
    const scalar* __restrict__ nutFile,
    const NutWallLawCase* __restrict__ lawFace)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = fc[i];
    if (!isWall[i])
    {
        nutBnd[i] = nutFile ? nutFile[i] : nutCell[c];
        return;
    }
    const scalar upx = Ubx ? Ux[c] - Ubx[i] : Ux[c];
    const scalar upy = Uby ? Uy[c] - Uby[i] : Uy[c];
    const scalar upz = Ubz ? Uz[c] - Ubz[i] : Uz[c];
    const scalar nuw = nuFace ? nuFace[i] : nu;
    nutBnd[i] = nutWallLawValue(lawFace ? lawFace[i] : law, upx, upy, upz, nx[i], ny[i], nz[i], kCell[c], y[i], nuw);
}
}   // namespace

void deviceBoundaryNutLaw(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>&  isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& kCell,
    const DeviceBuffer<scalar>& nutCell,
    scalar                      nu,
    const NutWallLawCase&       law,
    DeviceBuffer<scalar>&       nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile,
    const DeviceBuffer<NutWallLawCase>* lawFace)
{
    const int n = dbU.comp[0].n;
    if (!n) return;
    const bool perFace = lawFace && lawFace->size() == static_cast<std::size_t>(n) && !wallCoeffsModelControl();
    if (static_cast<int>(nutBnd.size()) != n) nutBnd.resize(n);
    if (static_cast<int>(dbU.nx.size()) != n || static_cast<int>(dbU.ny.size()) != n
        || static_cast<int>(dbU.nz.size()) != n)
    {
        throw std::runtime_error("brae: the nutURough/atmNut/atmNutU wall nut: U's boundary carries "
                                 + std::to_string(dbU.nx.size()) + " face normals for " + std::to_string(n) + " faces");
    }
    DeviceBuffer<scalar> ub[3];
    const bool moving = wallVelocity(dbU, Ux, Uy, Uz, ub);
    nutWallLawKernel<<<nBlocks(n), TPB>>>(n,
                                          dbU.comp[0].faceCell.data(),
                                          isWall.data(),
                                          y.data(),
                                          Ux.data(),
                                          Uy.data(),
                                          Uz.data(),
                                          moving ? ub[0].data() : nullptr,
                                          moving ? ub[1].data() : nullptr,
                                          moving ? ub[2].data() : nullptr,
                                          dbU.nx.data(),
                                          dbU.ny.data(),
                                          dbU.nz.data(),
                                          kCell.data(),
                                          nutCell.data(),
                                          nu,
                                          law,
                                          nutBnd.data(),
                                          nuFace ? nuFace->data() : nullptr,
                                          nutFile ? nutFile->data() : nullptr,
                                          perFace ? lawFace->data() : nullptr);
    cudaCheck(cudaGetLastError(), "nutWallLaw");
}

namespace {
// deviceBoundaryNutTabulated's faces; the largest fault code any face raised in *fault (0: none)
__global__
void nutTabulatedKernel(
    int n,
    const label* __restrict__ fc,
    const label* __restrict__ isWall,
    const scalar* __restrict__ y,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ Ubx,
    const scalar* __restrict__ Uby,
    const scalar* __restrict__ Ubz,
    const scalar* __restrict__ nutCell,
    scalar nu,
    UPlusTableCase table,
    const scalar* __restrict__ data,
    scalar* __restrict__ nutBnd,
    const scalar* __restrict__ nuFace,
    const scalar* __restrict__ nutFile,
    int* __restrict__ fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = fc[i];
    if (!isWall[i])
    {
        nutBnd[i] = nutFile ? nutFile[i] : nutCell[c];
        return;
    }
    const scalar magUp = magRelativeToWall(Ux, Uy, Uz, Ubx, Uby, Ubz, c, i);
    const scalar nuw = nuFace ? nuFace[i] : nu;
    int f = 0;
    nutBnd[i] = nutTabulatedValue(table, data, magUp, magUp * dc[i], y[i], nuw, f);
    if (f)
    {
        atomicMax(fault, f);
    }
}
}   // namespace

void deviceBoundaryNutTabulated(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<label>&  isWall,
    const DeviceBuffer<scalar>& y,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nutCell,
    scalar                      nu,
    const UPlusTableCase&       table,
    const DeviceBuffer<scalar>& data,
    const std::string&          tableName,
    DeviceBuffer<scalar>&       nutBnd,
    const DeviceBuffer<scalar>* nuFace,
    const DeviceBuffer<scalar>* nutFile)
{
    const int n = dbU.comp[0].n;
    if (!n) return;
    if (static_cast<int>(nutBnd.size()) != n) nutBnd.resize(n);
    if (static_cast<int>(data.size()) != table.n || table.n < 2)
    {
        throw std::runtime_error("brae: nutTabulatedWallFunction's table " + tableName + " holds "
                                 + std::to_string(data.size()) + " values on the device for " + std::to_string(table.n));
    }
    DeviceBuffer<scalar> ub[3];
    const bool moving = wallVelocity(dbU, Ux, Uy, Uz, ub);
    DeviceBuffer<int> fault(1);
    cudaCheck(cudaMemsetAsync(fault.data(), 0, sizeof(int), cudaStreamPerThread), "nutTabulated fault");
    nutTabulatedKernel<<<nBlocks(n), TPB>>>(n,
                                            dbU.comp[0].faceCell.data(),
                                            isWall.data(),
                                            y.data(),
                                            dbU.comp[0].deltaCoeffs.data(),
                                            Ux.data(),
                                            Uy.data(),
                                            Uz.data(),
                                            moving ? ub[0].data() : nullptr,
                                            moving ? ub[1].data() : nullptr,
                                            moving ? ub[2].data() : nullptr,
                                            nutCell.data(),
                                            nu,
                                            table,
                                            data.data(),
                                            nutBnd.data(),
                                            nuFace ? nuFace->data() : nullptr,
                                            nutFile ? nutFile->data() : nullptr,
                                            fault.data());
    cudaCheck(cudaGetLastError(), "nutTabulated");
    const int f = fault.host()[0];
    if (f == uPlusTableNotPositive)
    {
        throw std::runtime_error("brae: nutTabulatedWallFunction, table " + tableName + ": Supplied value must be greater "
                                 "than 0 when in log10 mode (uniformInterpolationTable.C:205-210, where OpenFOAM stops)");
    }
    if (f == uPlusTablePastEnd)
    {
        throw std::runtime_error("brae: nutTabulatedWallFunction, table " + tableName + ": the Reynolds number reaches the "
                                 "table's last value, where OpenFOAM's interpolate reads the entry past the table's end "
                                 "(uniformInterpolationTable.C:173-175, interval n - 1; `bound true` clamps to xMax - "
                                 "SMALL*dx, which rounds back to xMax). Refusing rather than invent that value; extend "
                                 "the table.");
    }
    if (f == uPlusTableBelow || f == uPlusTableAbove)
    {
        throw std::runtime_error("brae: nutTabulatedWallFunction, table " + tableName + ": Supplied value is "
                                 + std::string(f == uPlusTableBelow ? "less than minimum" : "greater than maximum")
                                 + " table value (uniformInterpolationTable.C:155-170, where OpenFOAM stops; the table "
                                 "has no `bound true`)");
    }
}

namespace {
// correctNut's nut_.correctBoundaryConditions() on a face whose nut condition is not a wall function: see deviceNutPatchEvaluate
__global__
void nutPatchEvaluateKernel(
    int n,
    const label* __restrict__ kind,
    const scalar* __restrict__ ref,
    const label* __restrict__ fc,
    const scalar* __restrict__ phiB,
    const scalar* __restrict__ nutCell,
    const scalar* __restrict__ calc,
    scalar* __restrict__ nutBnd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label k = kind[i];
    if (k == NutPatchFixed)
    {
        nutBnd[i] = ref[i];
    }
    else if (k == NutPatchCalculated)
    {
        if (calc) nutBnd[i] = calc[i];
    }
    else if (k == NutPatchCell)
    {
        nutBnd[i] = nutCell[fc[i]];
    }
    else if (k == NutPatchInletOutlet)
    {
        // valueFraction = neg(phi): 1 on an inflow face only, 0 on a face whose flux is zero
        nutBnd[i] = (phiB[i] < scalar(0)) ? ref[i] : nutCell[fc[i]];
    }
    else if (k == NutPatchOutletInlet)
    {
        // valueFraction = pos0(phi): 1 on an outflow face and on a face whose flux is zero
        nutBnd[i] = (phiB[i] >= scalar(0)) ? ref[i] : nutCell[fc[i]];
    }
}

// Cmu k_b^2/epsilon_b, in boundaryNutKernel's own arithmetic, so that a face both evaluate holds the same bits
__global__
void nutKEpsilonBoundaryKernel(
    int n,
    const scalar* __restrict__ kB,
    const scalar* __restrict__ epsB,
    scalar Cmu,
    const label* __restrict__ fc,
    const scalar* __restrict__ nutCell,
    scalar* __restrict__ nutB)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar eb = epsB[i];
    nutB[i] = (eb > scalar(0)) ? Cmu * kB[i] * kB[i] / eb : nutCell[fc[i]];
}
}  // namespace

void deviceNutPatchEvaluate(
    const DeviceBuffer<label>& kind,
    const DeviceBuffer<scalar>& ref,
    const DeviceBuffer<label>& faceCell,
    const DeviceBuffer<scalar>& phiB,
    const DeviceBuffer<scalar>& nutCell,
    const DeviceBuffer<scalar>* calc,
    DeviceBuffer<scalar>& nutBnd)
{
    const int n = static_cast<int>(kind.size());
    if (!n) return;
    if (static_cast<int>(nutBnd.size()) != n || static_cast<int>(ref.size()) != n || static_cast<int>(faceCell.size()) != n
        || static_cast<int>(phiB.size()) != n || (calc && static_cast<int>(calc->size()) != n))
        throw std::runtime_error("deviceNutPatchEvaluate: the boundary arrays differ in size");
    nutPatchEvaluateKernel<<<nBlocks(n), TPB>>>(n, kind.data(), ref.data(), faceCell.data(), phiB.data(), nutCell.data(),
                                                calc ? calc->data() : nullptr, nutBnd.data());
    cudaCheck(cudaGetLastError(), "nutPatchEvaluate");
}

void deviceNutKEpsilonBoundary(
    const DeviceBuffer<scalar>& kB,
    const DeviceBuffer<scalar>& epsB,
    scalar Cmu,
    const DeviceBuffer<label>& faceCell,
    const DeviceBuffer<scalar>& nutCell,
    DeviceBuffer<scalar>& nutB)
{
    const int n = static_cast<int>(kB.size());
    if (!n) return;
    if (static_cast<int>(nutB.size()) != n) nutB.resize(n);
    nutKEpsilonBoundaryKernel<<<nBlocks(n), TPB>>>(n, kB.data(), epsB.data(), Cmu, faceCell.data(), nutCell.data(), nutB.data());
    cudaCheck(cudaGetLastError(), "nutKEpsilonBoundary");
}

}   // namespace brae
