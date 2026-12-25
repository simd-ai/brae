// cf GPU offload: explicit divDevReff stress source. Tensors packed component-major (i*3+j)*n + cell.
#include "device_divdevreff.cuh"
#include "device_kepsilon.cuh"   // deviceCellLimitGradU (the named grad(U) scheme)
#include "stage_dump.cuh"   // sigma comparison against OF (ACMI trace)
#include "device_blas.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace brae {

namespace {
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// cellLimitedGrad's range takes the patch values its base gradient took (cellLimitedGrad.C:145-155).
// CONTROL BRAE_CONTROL_DIVDEVREFF_LIMITER_EVALUATE=1: the limiter evaluates U's patches instead
const DeviceBuffer<scalar>* const* limiterPatchValues(const DeviceBuffer<scalar>* const* UbStored, int nB)
{
    static const bool evaluate = std::getenv("BRAE_CONTROL_DIVDEVREFF_LIMITER_EVALUATE") != nullptr;
    for (int i = 0; i < 3; ++i)
    {
        if (!UbStored || !UbStored[i] || UbStored[i]->size() != static_cast<std::size_t>(nB))
        {
            return nullptr;
        }
    }
    if (evaluate)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::fprintf(stderr, "brae: CONTROL BRAE_CONTROL_DIVDEVREFF_LIMITER_EVALUATE INJECTED: the stress term's "
                                 "grad(U) limiter evaluates U's patch values\n");
        }
        return nullptr;
    }
    return UbStored;
}


// sigma = nuEff * dev2(transpose(gradU)) per cell. T(gradU)_ij = g[j][i]; dev2 subtracts (2/3)tr on diag.
__global__
void sigmaKernel(
    int n,
    const scalar* __restrict__ gradU,
    const scalar* __restrict__ nu,
    scalar* __restrict__ sigma)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;

    scalar g[9];
    for (int q = 0; q < 9; ++q)
        g[q] = gradU[q * n + c];

    const scalar tr = g[0] + g[4] + g[8];
    const scalar ne = nu[c];

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const scalar T = g[j * 3 + i];   // transpose
            const scalar d = (i == j) ? (2.0 / 3.0) * tr : 0.0;
            sigma[(i * 3 + j) * n + c] = ne * (T - d);
        }
}


// One component's boundary coefficients, as the patch classes carry them. Passed by value so the kernel
// can ask each component separately: a directionMixed patch (pressureInletOutletVelocity) fixes one
// direction and leaves another free, so its valueFraction is per COMPONENT.
struct BndSnGradView
{
    const label*  type;
    const scalar* vf;
    const scalar* ref;
    const scalar* rgr;   // may be null: no fixedGradient face on this component
    // 1 on an inletOutlet / outletInlet face: a MIXED patch whose valueFraction the device keeps as the
    // type code itself (1 = inflow fixed at the inletValue, 0 = outflow zeroGradient) -- see the kernel
    const label*  io;
    const label*  oio;
};

// boundary gradient: gradB = gradC + n (x) (snGrad - n & gradC), OF gaussGrad::correctBoundaryConditions.
//
// snGrad IS THE PATCH'S OWN, not (U_b - U_cell)*deltaCoeffs. That inline formula is only
// fvPatchField::snGrad -- the BASE class's -- and OF overrides it on the classes that matter here:
// zeroGradient returns exactly zero (its .H), fixedGradient the prescribed gradient (its .H), and mixed
// lerp(refGrad, (refValue - pif)*deltaCoeffs, valueFraction) using the CURRENT valueFraction while
// value() still carries the blend of the previous one. The host reference made the same mistake and it
// cost naca0012 3.0e-07 on div(dev2(T(grad(U)))) -- see fv_patch_field.cuh's snGrad (queue item 25).
//
// The device's type codes carry the class: 0 = extrapolated, which is zeroGradient when refGrad is zero
// and fixedGradient when it is not -- so snGrad = refGrad serves both, exactly as OF's two overrides do.
// 1/2 (fixedValue/calculated) keep the base formula, which is what OF uses for them. 5 is mixed. 8 is
// COUPLED, and OF's correction skips coupled patches outright (`if (!coupled())`), so the face keeps the
// extrapolated cell gradient.
__global__
void gradBKernel(
    int nB,
    const label* __restrict__ fc,
    const label* __restrict__ bndGFace,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const scalar* __restrict__ gradU,
    int nC,
    const scalar* __restrict__ uxb,
    const scalar* __restrict__ uyb,
    const scalar* __restrict__ uzb,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ dc,
    BndSnGradView bx,
    BndSnGradView by,
    BndSnGradView bz,
    const label* __restrict__ wedgeMask,   // 1 on a wedge face; null when the mesh has none
    const scalar* __restrict__ wedgeT,     // that face's faceT, 9 per face, row-major
    const label* __restrict__ gradSymMask, // 1 on a symmetry / symmetryPlane MESH patch face; null = none
    const scalar* __restrict__ gradSymN,   // that face's mirror normal, 3 per face
    scalar* __restrict__ gradB)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;

    const int c = fc[bi], f = bndGFace[bi];

    scalar nx = Sfx[f], ny = Sfy[f], nz = Sfz[f];
    const scalar mag = sqrt(nx * nx + ny * ny + nz * nz);
    nx /= mag;
    ny /= mag;
    nz /= mag;

    scalar gc[9];
    for (int q = 0; q < 9; ++q)
        gc[q] = gradU[q * nC + c];

    // THE GRADIENT FIELD'S OWN PATCH VALUE ON A WEDGE, before the normal correction -- the host's
    // boundaryGradU (fvc.cu:637-672) and OpenFOAM's: gaussGrad builds grad(U) with
    // extrapolatedCalculated patches, but fvPatchField::New puts a constraint patch's own type in
    // their place (fvPatchFieldNew.C) and calcGrad ends in gGrad.correctBoundaryConditions()
    // (gaussGrad.C:106), so on a WEDGE the value is transform(faceT, cell gradient) = faceT & G &
    // faceT^T and not the cell gradient. The host measured what leaving it out costs on
    // LES/nozzleFlow2D, where every cell touches both wedge planes: HbyA 2e-06 out in every cell at
    // step two. This kernel left it out, and read the same: |U| 3.6e-06 from the host arm at step
    // two on that case's laminar twin, with step one exact because U starts at rest.
    const bool wedge = wedgeMask && wedgeMask[bi];
    if (wedge)
    {
        // the host's transformTensor, in its loop order: AB = T & G, then R = AB & T^T
        const scalar* T = wedgeT + 9*bi;
        scalar AB[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                AB[i*3+j] = T[i*3+0]*gc[0*3+j] + T[i*3+1]*gc[1*3+j] + T[i*3+2]*gc[2*3+j];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                gc[i*3+j] = AB[i*3+0]*T[j*3+0] + AB[i*3+1]*T[j*3+1] + AB[i*3+2]*T[j*3+2];
    }

    else if (gradSymMask && gradSymMask[bi])
    {
        // ...and on a SYMMETRY PLANE the gradient's patch value is the cell gradient averaged with its
        // mirror image, (G + R G R^T)/2 with R = I - 2 nn -- the host's symmetryValue (fvc.cu:589-601),
        // in its expressions and its loop order. The normal correction below then replaces the normal
        // row; what the mirror adds is the tangential rows' NORMAL column, dU_n/dt, zeroed. The host
        // measured what leaving it out costs on RAS/damBreakLeakage, whose cyclicACMI hands its closed
        // area to two symmetry patches: HbyA 3% out beside the baffle on the opening step.
        const scalar mx = gradSymN[3*bi + 0], my = gradSymN[3*bi + 1], mz = gradSymN[3*bi + 2];
        const scalar R[9] = { scalar(1) - 2.0*(mx*mx), scalar(0) - 2.0*(mx*my), scalar(0) - 2.0*(mx*mz),
                              scalar(0) - 2.0*(my*mx), scalar(1) - 2.0*(my*my), scalar(0) - 2.0*(my*mz),
                              scalar(0) - 2.0*(mz*mx), scalar(0) - 2.0*(mz*my), scalar(1) - 2.0*(mz*mz) };
        scalar AB[9], T[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                AB[i*3+j] = R[i*3+0]*gc[0*3+j] + R[i*3+1]*gc[1*3+j] + R[i*3+2]*gc[2*3+j];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                T[i*3+j] = AB[i*3+0]*R[j*3+0] + AB[i*3+1]*R[j*3+1] + AB[i*3+2]*R[j*3+2];
        for (int q = 0; q < 9; ++q)
            gc[q] = (gc[q] + T[q])/2.0;
    }

    // A coupled face keeps the extrapolated cell gradient: OF's correction runs only on !coupled().
    if (bx.type[bi] == 8)
    {
        for (int q = 0; q < 9; ++q) gradB[q * nB + bi] = gc[q];
        return;
    }

    const scalar nv[3] = { nx, ny, nz };
    const scalar ub[3] = { uxb[bi], uyb[bi], uzb[bi] };
    const scalar uc[3] = { Ux[c], Uy[c], Uz[c] };
    const BndSnGradView bv[3] = { bx, by, bz };
    scalar sn[3];
    for (int k = 0; k < 3; ++k)
    {
        const label t = bv[k].type[bi];
        const scalar rg = bv[k].rgr ? bv[k].rgr[bi] : scalar(0);
        // inletOutlet and outletInlet ARE mixed patches (inletOutletFvPatchField.H derives from
        // mixedFvPatchField), so their snGrad is the mixed one with the switch as the valueFraction and
        // refGrad zero: vf*(inletValue - pif)*deltaCoeffs. The type code the io switch writes IS that
        // valueFraction, and the base formula (ub - uc)*dc below gives the same number only while the
        // stored value was blended with the CURRENT switch. It was not on the one corrector where
        // OpenFOAM's patch is still updated() and keeps the assembly's valueFraction: with one pressure
        // corrector that lagged value is the step's last, and at the next assembly the switch has moved
        // where the value has not. MEASURED on RAS/waterChannel with an inletOutlet atmosphere and
        // nCorrectors 1, laminar: HbyA.z 6.7e-07 in the atmosphere cells at step 2 (1e-12 elsewhere),
        // U 6.2e-09 against OpenFOAM, 7.8e-14 at step 1; the SST run of the same case 1.3e-07.
        const bool io = (bv[k].io && bv[k].io[bi]) || (bv[k].oio && bv[k].oio[bi]);
        if (io)                 sn[k] = scalar(t) * (bv[k].ref[bi] - uc[k]) * dc[bi];      // mixed, vf = the switch
        else if (t == 1 || t == 2) sn[k] = (ub[k] - uc[k]) * dc[bi];                       // fvPatchField
        else if (t == 5)        sn[k] = bv[k].vf[bi] * (bv[k].ref[bi] - uc[k]) * dc[bi]     // mixed
                                      + (scalar(1) - bv[k].vf[bi]) * rg;
        else                    sn[k] = rg;                       // zeroGradient (0) / fixedGradient
    }
    if (wedge)
    {
        // wedgeFvPatchField::snGrad is NOT the mixed slot's vf*(ref - uc)*dc. That form carries the
        // VALUE's rotation, faceT, where OpenFOAM's snGrad takes cellT = faceT & faceT
        // (wedgePolyPatch.C:128) and HALF the deltaCoeffs:
        //     snGrad = (cellT & pif - pif)*0.5*deltaCoeffs
        // The two agree to first order in the wedge angle and differ at second.
        const scalar* T = wedgeT + 9*bi;
        scalar cT[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cT[i*3+j] = T[i*3+0]*T[0*3+j] + T[i*3+1]*T[1*3+j] + T[i*3+2]*T[2*3+j];
        for (int k = 0; k < 3; ++k)
        {
            const scalar rot = cT[k*3+0]*uc[0] + cT[k*3+1]*uc[1] + cT[k*3+2]*uc[2];
            sn[k] = (rot - uc[k]) * (scalar(0.5)*dc[bi]);
        }
    }

    // (n & gradC)_j = sum_i n_i gc[i][j]
    scalar ngc[3];
    for (int j = 0; j < 3; ++j)
        ngc[j] = nv[0]*gc[0*3+j] + nv[1]*gc[1*3+j] + nv[2]*gc[2*3+j];

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            gradB[(i*3+j)*nB + bi] = gc[i*3+j] + nv[i] * (sn[j] - ngc[j]);
}

inline BndSnGradView snGradView(const DeviceBoundary& db)
{
    BndSnGradView v{};
    v.type = db.bcType.data();
    v.vf   = db.valueFraction.data();
    v.ref  = db.refValue.data();
    v.rgr  = db.refGrad.size() ? db.refGrad.data() : nullptr;
    v.io   = db.ioMask.size() ? db.ioMask.data() : nullptr;
    v.oio  = db.oioMask.size() ? db.oioMask.data() : nullptr;
    return v;
}


// tensor divergence gathered per cell: divSig_j = (1/V)[ sum_faces (Sf & sigma_face)_j ].
__global__
void tensorDivKernel(
    int nC,
    const label* __restrict__ ownerStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const scalar* __restrict__ w,
    const scalar* __restrict__ Sfx,
    const scalar* __restrict__ Sfy,
    const scalar* __restrict__ Sfz,
    const label* __restrict__ bndCellStart,
    const label* __restrict__ bndPerm,
    const label* __restrict__ bndGFace,
    const label* __restrict__ bndIsEmpty,
    const scalar* __restrict__ sigmaC,
    const scalar* __restrict__ sigmaB,
    int nB,
    const scalar* __restrict__ V,
    scalar* __restrict__ dX,
    scalar* __restrict__ dY,
    scalar* __restrict__ dZ)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;

    scalar d[3] = { 0, 0, 0 };

    // The host reference's fvc::div(tensor) (fvc.cu), face for face and rounding for rounding:
    //  - the internal faces in FACE order, a cell's owned (+) and neighboured (-) faces interleaved, as the
    //    host's scatter reaches them -- this took every owned face and then every neighboured one -- then
    //    the boundary faces in patch order;
    //  - the contraction g++ makes of it (objdump -dl of the host object): the face value
    //    fma(w, own, (1-w)*nei), and Sf & T as fma(Sz, T_zj, fma(Sx, T_xj, Sy*T_yj)) -- the y product
    //    rounded -- on internal and boundary faces alike; the accumulations plain adds.
    // MEASURED on mixerVessel2D's mesh with a smooth U (scratch parity harness, the host's sigma in):
    // 38-58 per cent of cells off the host's sum in the last bit per component before, 0 after.
    int fo = ownerStart[c];
    const int u1 = ownerStart[c + 1];
    int kn = losortStart[c];
    const int l1 = losortStart[c + 1];
    while (fo < u1 || kn < l1)
    {
        const int fl = (kn < l1) ? losort[kn] : 0x7fffffff;
        const bool owned = (fo < u1 && fo < fl);
        const int fi = owned ? fo : fl;
        const int o = own[fi], n2 = nei[fi];
        const scalar wf = w[fi];
        const scalar wn = 1.0 - wf;
        const scalar sx = Sfx[fi], sy = Sfy[fi], sz = Sfz[fi];
        for (int j = 0; j < 3; ++j)
        {
            const scalar s0 = fma(wf, sigmaC[(0*3+j)*nC+o], wn*sigmaC[(0*3+j)*nC+n2]);
            const scalar s1 = fma(wf, sigmaC[(1*3+j)*nC+o], wn*sigmaC[(1*3+j)*nC+n2]);
            const scalar s2 = fma(wf, sigmaC[(2*3+j)*nC+o], wn*sigmaC[(2*3+j)*nC+n2]);
            const scalar r = fma(sz, s2, fma(sx, s0, sy*s1));
            if (owned) d[j] += r;
            else       d[j] -= r;
        }
        if (owned) ++fo;
        else       ++kn;
    }

    // boundary faces (+): sigma_b at the boundary face (empty patches excluded, as in CPU fvc::div)
    for (int k = bndCellStart[c]; k < bndCellStart[c + 1]; ++k)
    {
        const int bi = bndPerm[k];
        if (bndIsEmpty[bi]) continue;
        const int f = bndGFace[bi];
        const scalar sx = Sfx[f], sy = Sfy[f], sz = Sfz[f];
        for (int j = 0; j < 3; ++j)
            d[j] += fma(sz, sigmaB[(2*3+j)*nB+bi], fma(sx, sigmaB[(0*3+j)*nB+bi], sy*sigmaB[(1*3+j)*nB+bi]));
    }

    // the RAW sum. The legacy momentum order takes it as the source directly; the /V and *V do NOT cancel
    // in floating point, and interFoam's order forms the host's fl(sum/V)*V from it (UEqn.cu,
    // addStressAsHostKernel).
    dX[c] = d[0];
    dY[c] = d[1];
    dZ[c] = d[2];
}
} // namespace


// The two pieces of the stress path the MAXWELL model needs, exported so it does not have to
// re-implement them: the gaussGrad-corrected BOUNDARY gradient, and the tensor divergence itself
// (V*fvc::div(T), the source convention brae's momentum assembly uses). Both are the same kernels
// divDevReff runs; sharing them is what keeps `div(nuM*grad(U))` consistent with
// `div(nu*dev2(T(grad(U))))` down to the boundary treatment.
void deviceBoundaryGradU(const DeviceMesh& dm, const DeviceVectorBoundary& dbU,
                         const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                         const DeviceBuffer<scalar>& gradU, DeviceBuffer<scalar>& gradB,
                         const DeviceBuffer<scalar>* const* UbStored)
{
    const int nC = dm.nCells, nB = dm.nBndFaces;
    DeviceBuffer<scalar> uxb, uyb, uzb;
    DeviceBuffer<scalar>* ub[3] = {&uxb, &uyb, &uzb};
    const DeviceBuffer<scalar>* Uc[3] = {&Ux, &Uy, &Uz};
    // The same choice deviceDivDevReff makes for its own gradB: the value the patch HOLDS when the
    // caller keeps one, since that is what OF's fvc::grad(U) reads (see the header).
    for (int i = 0; i < 3; ++i)
    {
        if (UbStored && UbStored[i] && UbStored[i]->size() == static_cast<std::size_t>(nB))
            deviceCopy(*ub[i], *UbStored[i]);
        else
            deviceBCValue(dbU.comp[i], *Uc[i], *ub[i]);
    }
    gradB.resize(static_cast<std::size_t>(9) * nB);
    if (nB == 0) return;   // a rank with no physical boundary face (deviceBCValue)
    gradBKernel<<<nBlocks(nB), TPB>>>(nB, dm.bndCell.data(), dm.bndGFace.data(), dm.Sfx.data(), dm.Sfy.data(), dm.Sfz.data(),
                                      gradU.data(), nC, uxb.data(), uyb.data(), uzb.data(), Ux.data(), Uy.data(), Uz.data(),
                                      dbU.comp[0].deltaCoeffs.data(),
                                      snGradView(dbU.comp[0]), snGradView(dbU.comp[1]), snGradView(dbU.comp[2]),
                                      dbU.comp[0].wedgeMask.size() ? dbU.comp[0].wedgeMask.data() : nullptr,
                                      dbU.comp[0].wedgeT.size() ? dbU.comp[0].wedgeT.data() : nullptr,
                                      dbU.comp[0].gradSymMask.size() ? dbU.comp[0].gradSymMask.data() : nullptr,
                                      dbU.comp[0].gradSymN.size() ? dbU.comp[0].gradSymN.data() : nullptr,
                                      gradB.data());
    cudaCheck(cudaGetLastError(), "boundaryGradU");
}

void deviceTensorDivSource(const DeviceMesh& dm,
                           const DeviceBuffer<scalar>& Tcell, const DeviceBuffer<scalar>& Tbnd,
                           DeviceBuffer<scalar>& srcX, DeviceBuffer<scalar>& srcY, DeviceBuffer<scalar>& srcZ,
                           const DeviceCyclic* cyc, const DeviceAMI* ami)
{
    const int nC = dm.nCells, nB = dm.nBndFaces;
    srcX.resize(nC);
    srcY.resize(nC);
    srcZ.resize(nC);
    tensorDivKernel<<<nBlocks(nC), TPB>>>(nC, dm.ownerStart.data(), dm.losort.data(), dm.losortStart.data(), dm.owner.data(),
                                          dm.nei.data(), dm.w.data(), dm.Sfx.data(), dm.Sfy.data(), dm.Sfz.data(),
                                          dm.bndCellStart.data(), dm.bndPerm.data(), dm.bndGFace.data(), dm.bndIsEmpty.data(),
                                          Tcell.data(), Tbnd.data(), nB, dm.V.data(), srcX.data(), srcY.data(), srcZ.data());
    cudaCheck(cudaGetLastError(), "tensorDivSource");
    if (cyc) interfaceAddTensorDiv(*cyc, Tcell, nC, srcX, srcY, srcZ);
    if (ami) interfaceAddTensorDiv(*ami, Tcell, nC, srcX, srcY, srcZ);
}


namespace {
// FP-10: the stress term's temporaries persist too, for the reason the momentum assembly's do
// (rhoUEqn.cu). This function is called from inside that assembly, so its buffers have to be stable
// before the phase can be captured: capturing with pool temporaries dies on the first replay with an
// illegal memory access, which is how this was found.
struct DevReffWorkspace
{
    DeviceBuffer<scalar> gradU;
    DeviceBuffer<scalar> sigmaC;
    DeviceBuffer<scalar> gradB;
    DeviceBuffer<scalar> sigmaB;
    DeviceBuffer<scalar> amiUNx;
    DeviceBuffer<scalar> amiUNy;
    DeviceBuffer<scalar> amiUNz;
    DeviceBuffer<scalar> bvals[3];    // also the boundary values the snGrad half reads
    DeviceBuffer<scalar> gxs[3];
    DeviceBuffer<scalar> gys[3];
    DeviceBuffer<scalar> gzs[3];
};
DevReffWorkspace& devReffWorkspace(const DeviceMesh& dm)
{
    static auto& cache = *new std::map<const void*, DevReffWorkspace>();
    return cache[dm.owner.data()];
}
}   // namespace

void deviceDivDevReffRelease(const DeviceMesh& dm)
{
    // every buffer's block goes back to the pool as the empty workspace is moved over it
    devReffWorkspace(dm) = DevReffWorkspace();
}

void deviceDivDevReff(
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<scalar>& nuCell,
    const DeviceBuffer<scalar>& nuBnd,
    DeviceBuffer<scalar>& srcX,
    DeviceBuffer<scalar>& srcY,
    DeviceBuffer<scalar>& srcZ,
    const DeviceCyclic* cyc,
    const DeviceAMI* ami,
    const DeviceProcStress* proc,
    const DeviceBuffer<scalar>* const* UbStored,
    scalar gradULimitK,
    bool gradULeastSq,
    const DeviceBuffer<scalar>* gradUGiven,
    const DeviceBuffer<scalar>* gradBGiven,
    DeviceBuffer<scalar>* gradUHeld,
    bool gradUHeldFormed)
{
    const int nC = dm.nCells, nB = dm.nBndFaces;
    const DeviceBuffer<scalar>* Uc[3] = { &Ux, &Uy, &Uz };
    if (gradULeastSq && (cyc || ami || proc))
        throw std::runtime_error("deviceDivDevReff: grad(U) leastSquares is not computed across a coupled interface.");
    const bool given = (gradUGiven != nullptr);
    if ((gradUGiven == nullptr) != (gradBGiven == nullptr))
        throw std::runtime_error(
            "deviceDivDevReff: a given grad(U) needs its cells AND the boundary gaussGrad corrected when it was "
            "formed; the caller gave one without the other.");
    if (given && (cyc || ami || proc || gradULimitK > scalar(0) || gradULeastSq
               || gradUGiven->size() != static_cast<std::size_t>(9) * nC
               || gradBGiven->size() != static_cast<std::size_t>(9) * nB))
        throw std::runtime_error(
            "deviceDivDevReff: a given grad(U) is carried on an uncoupled mesh with an unlimited Gauss grad(U) only, "
            "9 values per cell and per boundary face.");
    const bool held = gradUHeld != nullptr;
    const bool heldFormed = held && gradUHeldFormed;
    if (held && (given || proc))
    {
        throw std::runtime_error("deviceDivDevReff: a held grad(U) is not carried beside a given grad(U) or a processor "
                                 "interface.");
    }
    if (heldFormed && gradUHeld->size() != static_cast<std::size_t>(9) * nC)
    {
        throw std::runtime_error("deviceDivDevReff: the held grad(U) taken as formed holds " + std::to_string(gradUHeld->size())
                                 + " values, not 9 per cell.");
    }

    // gradU (packed 9*nC): row i = gaussGrad(U_i).
    DevReffWorkspace& ws = devReffWorkspace(dm);       // FP-10: persistent temporaries, see above
    DeviceBuffer<scalar>& gradU = held ? *gradUHeld : ws.gradU;
    gradU.resize(static_cast<std::size_t>(9) * nC);
    // The boundary values ARE the per-component buffers below: this used to hold three more and take
    // ownership of them with std::move, which swapped their device pointers every call -- the one
    // thing a captured graph cannot survive. Aliasing them costs nothing and reads the same values.
    DeviceBuffer<scalar>& uxb = ws.bvals[0];
    DeviceBuffer<scalar>& uyb = ws.bvals[1];
    DeviceBuffer<scalar>& uzb = ws.bvals[2];

    // rotational AMI: the gradU neighbour is the ROTATED AMI-interpolated U (forwardT.interp), precompute it.
    DeviceBuffer<scalar>& amiUNx = ws.amiUNx;
    DeviceBuffer<scalar>& amiUNy = ws.amiUNy;
    DeviceBuffer<scalar>& amiUNz = ws.amiUNz;
    if (ami && ami->rotational && !heldFormed)
        deviceAmiInterpolateVec(*ami, Ux, Uy, Uz, amiUNx, amiUNy, amiUNz);
    DeviceBuffer<scalar>* amiUN[3] = { &amiUNx, &amiUNy, &amiUNz };

    // gaussGrad(U_i) = (dUi/dx, dUi/dy, dUi/dz) = COLUMN i of G (OF convention G_ij = dU_j/dx_i, via outer(Sf,U)).
    //
    // The three boundary values are built FIRST, in the same per-component order and with the same halo
    // exchange (whose receive buffer one component reuses from the next, so the exchanges must stay
    // sequential), and the three gradients then come from ONE fused launch. The gradient kernel re-reads
    // the whole mesh addressing and geometry per launch while the field it differentiates is a small
    // part of that traffic, so three launches moved it three times: measured at 305,760 cells, three
    // separate calls cost 864 us against the fused one's 389. Bit-identical per component
    // (tests/test_grad_fused.cu holds the fused kernel to three separate deviceGaussGrad calls by
    // memcmp). The per-component work AFTER the gradient -- the cyclic and AMI contributions, which
    // OpenFOAM adds to the base Gauss gradient before any limiting -- is unchanged and still per i.
    // the given field (the registry's grad(U)) in place of forming one -- see the header
    if (given)
    {
        deviceCopy(gradU, *gradUGiven);
    }
    else
    {
        DeviceBuffer<scalar>* bvals = ws.bvals;
        for (int i = 0; i < 3; ++i)
        {
            // U's boundary as OF's fvc::grad(U) reads it: the STORED value when the caller keeps one, and a
            // re-derivation only when it does not. The two agree only while the caller evaluates U's boundary
            // before every assembly, which OpenFOAM does not -- see the header (queue items 25, 30).
            if (UbStored && UbStored[i] && UbStored[i]->size() == static_cast<std::size_t>(nB))
                deviceCopy(bvals[i], *UbStored[i]);
            else
                deviceBCValue(dbU.comp[i], *Uc[i], bvals[i]);
            if (proc)   // processor faces are bcType 8: deviceBCValue leaves them, the halo supplies the value
            {
                proc->halo->exchange(Uc[i]->data());
                proc->halo->scatterBoundaryValues(Uc[i]->data(), *proc->weights, *proc->procStart, bvals[i].data());
                proc->halo->waitExchange();   // recv buffer is reused by the next component -- see device_halo.cuh
            }
        }
        DeviceBuffer<scalar>* gxs = ws.gxs;
        DeviceBuffer<scalar>* gys = ws.gys;
        DeviceBuffer<scalar>* gzs = ws.gzs;
        // a held tensor is formed in its own blocks, so the nine component fields and their copies are not made
        DeviceBuffer<scalar> hxs[3];
        DeviceBuffer<scalar> hys[3];
        DeviceBuffer<scalar> hzs[3];
        if (held && !heldFormed)
        {
            static const char* const as[9] = {"held grad(U) xx", "held grad(U) xy", "held grad(U) xz",
                                              "held grad(U) yx", "held grad(U) yy", "held grad(U) yz",
                                              "held grad(U) zx", "held grad(U) zy", "held grad(U) zz"};
            for (int i = 0; i < 3; ++i)
            {
                hxs[i] = DeviceBuffer<scalar>::borrow(gradU, static_cast<std::size_t>(0 * 3 + i) * nC, nC, as[0 * 3 + i]);
                hys[i] = DeviceBuffer<scalar>::borrow(gradU, static_cast<std::size_t>(1 * 3 + i) * nC, nC, as[1 * 3 + i]);
                hzs[i] = DeviceBuffer<scalar>::borrow(gradU, static_cast<std::size_t>(2 * 3 + i) * nC, nC, as[2 * 3 + i]);
            }
            gxs = hxs;
            gys = hys;
            gzs = hzs;
        }
        // fvc::grad(U) through the case's grad(U) entry (linearViscousStress.C's divDevRhoReff takes
        // dev2(T(fvc::grad(U)))): leastSquares where it resolves so, the host's gradULeastSq.
        if (!heldFormed)
        {
            const DeviceBuffer<scalar>* vol[3] = {Uc[0], Uc[1], Uc[2]};
            const DeviceBuffer<scalar>* bv[3]  = {&bvals[0], &bvals[1], &bvals[2]};
            if (gradULeastSq) deviceLeastSquaresGradFused(dm, 3, vol, bv, gxs, gys, gzs);   // FP-3: one launch
            else              deviceGaussGradFused(dm, 3, vol, bv, gxs, gys, gzs);
        }
        for (int i = 0; i < 3 && !heldFormed; ++i)
        {
            DeviceBuffer<scalar>& bval = bvals[i];
            DeviceBuffer<scalar>& gx = gxs[i];
            DeviceBuffer<scalar>& gy = gys[i];
            DeviceBuffer<scalar>& gz = gzs[i];

            if (cyc)   // + cyclic faces in gradU (periodic consistency)
            {
                if (cyc->rotational) deviceCyclicAddGradRot(*cyc, Ux, Uy, Uz, i, dm.V, gx, gy, gz);   // neighbour rotated
                else deviceCyclicAddGrad(*cyc, *Uc[i], dm.V, gx, gy, gz, cyc->uJumpCmpt(i));   // less a jump on U
            }
            if (ami)
            {
                if (ami->rotational) deviceAmiAddGradRot(*ami, *Uc[i], *amiUN[i], dm.V, gx, gy, gz);   // neighbour rotated
                else interfaceAddGrad(*ami, *Uc[i], dm.V, gx, gy, gz);
            }

            // ASYNC on the per-thread stream, ordered before the consumer, as deviceGradU and
            // deviceLeastSquaresGradU do it. These were BLOCKING copies -- nine per momentum assembly, each
            // draining the queue and leaving the host to refill it, inside a phase measured at 59% GPU-busy
            // -- and a blocking copy is also what makes this function impossible to capture into a graph,
            // which is where FP-10's row is headed. Same bytes, same order, same bits.
            if (held)
            {
                continue;
            }
            cudaCheck(cudaMemcpyAsync(gradU.data() + (0*3+i)*nC, gx.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "ddr g");
            cudaCheck(cudaMemcpyAsync(gradU.data() + (1*3+i)*nC, gy.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "ddr g");
            cudaCheck(cudaMemcpyAsync(gradU.data() + (2*3+i)*nC, gz.data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "ddr g");
        }

        // ...then LIMIT it, if the case named a limited grad(U). OF applies cellLimitedGrad to the base
        // Gauss gradient AFTER the coupled-patch contributions are in, which is exactly here.
        if (gradULimitK > scalar(0) && !heldFormed)
        {
            deviceCellLimitGradU(dm, dbU, Ux, Uy, Uz, gradU, gradULimitK, cyc, ami, limiterPatchValues(UbStored, nB));
        }
    }

    // sigma cell
    DeviceBuffer<scalar>& sigmaC = ws.sigmaC;
    sigmaC.resize(static_cast<std::size_t>(9) * nC);
    sigmaKernel<<<nBlocks(nC), TPB>>>(nC, gradU.data(), nuCell.data(), sigmaC.data());
    cudaCheck(cudaGetLastError(), "ddr sigmaC");

    // boundary gradient + sigma boundary
    DeviceBuffer<scalar>& gradB = ws.gradB;
    gradB.resize(static_cast<std::size_t>(9) * nB);
    // ...the given field's boundary, as gaussGrad corrected it when the field was formed
    if (given)
    {
        deviceCopy(gradB, *gradBGiven);
    }
    else if (nB > 0)   // a rank with no physical boundary face (deviceBCValue)
    {
        gradBKernel<<<nBlocks(nB), TPB>>>(nB, dm.bndCell.data(), dm.bndGFace.data(), dm.Sfx.data(), dm.Sfy.data(), dm.Sfz.data(),
                                          gradU.data(), nC, uxb.data(), uyb.data(), uzb.data(), Ux.data(), Uy.data(), Uz.data(),
                                          /* bnd deltaCoeffs */ dbU.comp[0].deltaCoeffs.data(),
                                          snGradView(dbU.comp[0]), snGradView(dbU.comp[1]), snGradView(dbU.comp[2]),
                                          dbU.comp[0].wedgeMask.size() ? dbU.comp[0].wedgeMask.data() : nullptr,
                                          dbU.comp[0].wedgeT.size() ? dbU.comp[0].wedgeT.data() : nullptr,
                                          dbU.comp[0].gradSymMask.size() ? dbU.comp[0].gradSymMask.data() : nullptr,
                                          dbU.comp[0].gradSymN.size() ? dbU.comp[0].gradSymN.data() : nullptr,
                                          gradB.data());
        cudaCheck(cudaGetLastError(), "ddr gradB");
    }
    DeviceBuffer<scalar>& sigmaB = ws.sigmaB;
    sigmaB.resize(static_cast<std::size_t>(9) * nB);
    if (nB > 0) sigmaKernel<<<nBlocks(nB), TPB>>>(nB, gradB.data(), nuBnd.data(), sigmaB.data());
    cudaCheck(cudaGetLastError(), "ddr sigmaB");

    // Processor faces: OVERWRITE the sigmaB just computed from dev2(T(gradB)). A cut face is interior to the
    // global mesh, so its stress is the INTERPOLATED cell sigma (host parallelDivDevReff reads it from
    // distributeFromCells<tensor>(sigC, P)), not a boundary-gradient stress. Doing this per tensor component
    // keeps the exchange on the existing scalar halo. The zero is required: scatterBoundaryValues atomicAdds.
    if (proc)
    {
        for (int q = 0; q < 9; ++q)
        {
            for (int i = 0; i < proc->halo->nInterfaces(); ++i)
            {
                const std::size_t n = proc->halo->size(i);
                if (n == 0) continue;
                cudaCheck(
                    cudaMemsetAsync(
                        sigmaB.data() + static_cast<std::size_t>(q) * nB + (*proc->procStart)[i],
                        0,
                        n * sizeof(scalar),
                        cudaStreamPerThread),
                    "ddr sigmaB proc zero");
            }
            const scalar* sigC_q = sigmaC.data() + static_cast<std::size_t>(q) * nC;
            proc->halo->exchange(sigC_q);
            proc->halo->scatterBoundaryValues(sigC_q, *proc->weights, *proc->procStart,
                                              sigmaB.data() + static_cast<std::size_t>(q) * nB);
            proc->halo->waitExchange();   // the next component reuses the recv buffer
        }
    }

    if (stageDumpActive() && stageDumpFirstOnly("ddrSigma"))
    {   // sigma = nuEff*dev2(T(grad(U))) per cell, the input to the tensor divergence. Packed 9*nC,
        // [q*nC + c] with q = 3*row + col, so it can be compared against OF's volTensorField directly.
        stageDump("stage_ddr_sigma", sigmaC);
    }
    // tensor divergence (= V*fvc::div)
    srcX.resize(nC);
    srcY.resize(nC);
    srcZ.resize(nC);
    tensorDivKernel<<<nBlocks(nC), TPB>>>(nC, dm.ownerStart.data(), dm.losort.data(), dm.losortStart.data(), dm.owner.data(),
                                          dm.nei.data(), dm.w.data(), dm.Sfx.data(), dm.Sfy.data(), dm.Sfz.data(),
                                          dm.bndCellStart.data(), dm.bndPerm.data(), dm.bndGFace.data(), dm.bndIsEmpty.data(),
                                          sigmaC.data(), sigmaB.data(), nB, dm.V.data(), srcX.data(), srcY.data(), srcZ.data());
    cudaCheck(cudaGetLastError(), "ddr tensorDiv");
    if (cyc) interfaceAddTensorDiv(*cyc, sigmaC, nC, srcX, srcY, srcZ);   // + cyclic-face stress flux (V*fvc::div)
    if (ami) interfaceAddTensorDiv(*ami, sigmaC, nC, srcX, srcY, srcZ);      // + AMI-face stress flux
}

namespace
{
__global__
void bitsDifferKernel(
    std::size_t n,
    const scalar* __restrict__ a,
    const scalar* __restrict__ b,
    unsigned long long* __restrict__ count)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (__double_as_longlong(a[i]) != __double_as_longlong(b[i])) atomicAdd(count, 1ULL);
}
}   // namespace

unsigned long long deviceBitsDiffer(
    const scalar* a,
    const scalar* b,
    std::size_t n)
{
    if (n == 0) return 0;
    DeviceBuffer<unsigned long long> count(std::vector<unsigned long long>{0ULL});
    bitsDifferKernel<<<static_cast<unsigned>((n + TPB - 1) / TPB), TPB, 0, cudaStreamPerThread>>>(n, a, b, count.data());
    cudaCheck(cudaGetLastError(), "bits differ");
    cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "bits differ");
    return count.host()[0];
}

void deviceScaledDev2T(int n, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& nu,
                       DeviceBuffer<scalar>& sigma)
{
    sigma.resize(9*static_cast<std::size_t>(n));
    if (n == 0) return;
    sigmaKernel<<<nBlocks(n), TPB>>>(n, gradU.data(), nu.data(), sigma.data());
    cudaCheck(cudaGetLastError(), "nu*dev2(T(gradU))");
}

} // namespace brae
