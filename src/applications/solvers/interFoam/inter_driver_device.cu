// runInterFoamDevice -- the same interFoam time loop, on the GPU.
//
// See inter_driver_cpp.cuh for why the hooks live here rather than in the gate. Everything this calls
// is separately landed and separately gated; what this file owns is the wiring, and that wiring is
// what tests/test_device_inter_dambreak_alpha.cu measures against the host driver on damBreak.
#include "turbulent_inlet_draws_cpp.cuh"
#include "inter_phase_time.cuh"
#include "inter_driver_cpp.cuh"
#include "inter_set_rdeltat_cpp.cuh"
#include "device_fvc_smooth.cuh"
#include "device_inter_pcorr_solve.cuh"
#include "device_displacement_laplacian_assembly.cuh"
#include "device_fv_geometry.cuh"
#include "device_patch_wave.cuh"
#include "device_swept_volumes.cuh"
#include <limits>
#include <filesystem>
#include <map>
#include <cstring>
#include <optional>
#include <set>
#include "inter_amr_cpp.cuh"
#include "inter_correct_phi_cpp.cuh"
#include "inter_case_cpp.cuh"
#include "interface_compression_cpp.cuh"
#include "inter_uniform_fixed_value_cpp.cuh"
#include "inter_coded_bc_cpp.cuh"
#include "inter_peqn_cpp.cuh"
#include "inter_fan_pressure_cpp.cuh"   // setFanPressureTime
#include "inter_freestream_cpp.cuh"
#include "inter_velocity_updates_cpp.cuh"
#include "active_baffle_velocity_cpp.cuh"
#include "inter_mapped_cpp.cuh"
#include "inter_fixed_mean_cpp.cuh"
#include "inter_ueqn_cpp.cuh"
#include "interface_properties_cpp.cuh"
#include "two_phase_mixture_cpp.cuh"
#include "solution_directions.cuh"
#include "fvm.cuh"
#include "fvc.cuh"
#include "brae_notice.cuh"
#include "device_inter_step.cuh"
#include "device_inter_turbulence.cuh"
#include "device_blas.cuh"
#include "device_alpha_courant.cuh"
#include "time_controls.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_kepsilon.cuh"   // deviceGradU, for the body's shear
#include "forces_device.cuh"
#include "pool_steps.cuh"   // the host heap trim; BRAE_POOL_STATS: the pool census
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

namespace {

// EVERY ONE OF THESE FEEDS A DEVICE BOUNDARY ARRAY, and the device mesh keeps a COUPLED patch out of
// its boundary gather entirely (device_mesh.cuh:41-44): its Sf layout is [internal | non-cyclic
// boundary] and its bndCell list matches. Flattening every patch here makes each array longer than the
// device's boundary-face count, which is how a periodic mesh first failed -- the alpha pre-solve
// refused its coefficients by size, and the momentum assembly refused rho and nuEff the same way.
std::vector<scalar> flattenPatches(const std::vector<std::vector<scalar>>& b,
                                   const std::vector<FvPatch>& fvp)
{
    std::vector<scalar> v;
    for (std::size_t pi = 0; pi < b.size(); ++pi)
    {
        if (pi < fvp.size() && isCoupledInterfaceType(fvp[pi].type)) continue;
        v.insert(v.end(), b[pi].begin(), b[pi].end());
    }
    return v;
}

// A SURFACE VECTOR FIELD onto the device, component by component: the internal faces into `into[k]`
// and the boundary faces into `intoB[k]`, in the device's layout (a coupled patch's faces are in
// neither array -- see flattenPatches). Uf's two old levels are the only surface vector fields this
// loop uploads, and fvcDdtUfCorr reads both.
void uploadSurfaceVector(
    const SurfaceVectorField& f,
    const std::vector<FvPatch>& fvp,
    DeviceBuffer<scalar>* into,
    DeviceBuffer<scalar>* intoB)
{
    std::vector<scalar> c[3], b[3];
    for (const vector& v : f.internal)
    {
        c[0].push_back(v.x); c[1].push_back(v.y); c[2].push_back(v.z);
    }
    for (std::size_t pi = 0; pi < fvp.size() && pi < f.boundary.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        for (const vector& v : f.boundary[pi])
        {
            b[0].push_back(v.x); b[1].push_back(v.y); b[2].push_back(v.z);
        }
    }
    for (int k = 0; k < 3; ++k)
    {
        into[k].copyFrom(c[k]);
        intoB[k].copyFrom(b[k]);
    }
}

std::vector<scalar> patchValues(const GeometricField<scalar>& f, const std::vector<FvPatch>& fvp)
{
    std::vector<scalar> v;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        const std::vector<scalar>& b = f.boundary[pi]->value();
        v.insert(v.end(), b.begin(), b.end());
    }
    return v;
}

// x, y and z of every cell side by side, as the host's vectors hold them: one block for one copy down
__global__
void interleaveVectorKernel(
    int n,
    const scalar* __restrict__ x,
    const scalar* __restrict__ y,
    const scalar* __restrict__ z,
    scalar* __restrict__ xyz)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    xyz[3*i] = x[i];
    xyz[3*i + 1] = y[i];
    xyz[3*i + 2] = z[i];
}

// a mapped internal-value patch's write into U's cells (InterMappedU::Writes): the cells are distinct within one write,
// so no two threads meet
__global__
void scatterCellVectorKernel(
    int n,
    const label* __restrict__ cells,
    const scalar* __restrict__ xyz,
    scalar* __restrict__ x,
    scalar* __restrict__ y,
    scalar* __restrict__ z)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label c = cells[i];
    x[c] = xyz[3*i];
    y[c] = xyz[3*i + 1];
    z[c] = xyz[3*i + 2];
}

// AN `empty` PATCH'S ENTRIES ARE ITS CELLS' VALUES (EmptyPatchField::evaluate): written here for every such
// boundary face, three components at once, into arrays in the device mesh's boundary numbering. The device's
// own form of what the momentum hook built on the host and uploaded at every call.
__global__
void mirrorEmptyFacesKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    const label* __restrict__ bndCell,
    const scalar* __restrict__ ux,
    const scalar* __restrict__ uy,
    const scalar* __restrict__ uz,
    scalar* __restrict__ ox,
    scalar* __restrict__ oy,
    scalar* __restrict__ oz)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    const label c = bndCell[b];
    ox[b] = ux[c];
    oy[b] = uy[c];
    oz[b] = uz[c];
}

// ...and a SCALAR's (p_rgh's stored patch values, for the corrected laplacian's gradient)
__global__
void mirrorEmptyScalarKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    const label* __restrict__ bndCell,
    const scalar* __restrict__ v,
    scalar* __restrict__ o,
    int mirror)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    // `mirror` 0 is a gate's CONTROL: the entry is zeroed, not taken from the cell
    o[b] = mirror ? v[bndCell[b]] : scalar(0);
}

// THE LAPLACIAN'S PATCH COEFFICIENTS ON AN `empty` PATCH, which has none: the two zeros the host's own products
// give there -- gamma*magSf times a zero gradient coefficient, and (-gamma*magSf) times one, which is MINUS zero.
// `wrong` non-zero is a gate's CONTROL and writes it in their place.
__global__
void emptyPressureCoeffsKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    scalar* __restrict__ iC,
    scalar* __restrict__ bC,
    scalar wrong)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    iC[b] = (wrong != scalar(0)) ? wrong : scalar(0);
    bC[b] = (wrong != scalar(0)) ? wrong : -scalar(0);
}

// AN `empty` PATCH'S ENTRIES OF A BOUNDARY ARRAY THE ALPHA AND FORCES HOOKS HAND THE DEVICE, written here in place
// of a host loop and an upload: one constant a face -- the zero the host's own arithmetic gives there (the snGrad
// of zero gradient coefficients; the boundary normal of a patch the stencil leaves out). A gate's CONTROL hands 1.
__global__
void emptyFacesSetKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    scalar value,
    scalar* __restrict__ o)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    o[b] = value;
}

// ...and the surface-tension flux's: (sigma*K of the face's cell) times that zero snGrad, the host's own product,
// whose zero carries the curvature's sign. `times` is the zero, handed in so that no compiler folds the product
// away; a gate's CONTROL hands 1.
__global__
void emptyFacesCellTimesKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    const label* __restrict__ bndCell,
    const scalar* __restrict__ c,
    scalar factor,
    scalar times,
    scalar* __restrict__ o)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    const scalar scaled = factor*c[bndCell[b]];
    o[b] = scaled*times;
}

// ...and fvm::div's two patch coefficients of alpha there: the host's own products of the face's flux with
// EmptyPatchField's coefficients, which are the base's 1 and 0 -- flux*1 and (-flux)*0, a zero that carries the
// flux's sign reversed. `one` and `zero` are handed in so that nothing folds the products away. `wrong` non-zero
// is a gate's CONTROL and is written in their place.
__global__
void emptyFacesDivCoeffsKernel(
    int nB,
    const label* __restrict__ bndIsEmpty,
    const scalar* __restrict__ flux,
    scalar one,
    scalar zero,
    scalar wrong,
    scalar* __restrict__ iC,
    scalar* __restrict__ bC)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    if (!bndIsEmpty[b]) return;
    const scalar minusFlux = -flux[b];
    iC[b] = (wrong != scalar(0)) ? wrong : flux[b]*one;
    bC[b] = (wrong != scalar(0)) ? wrong : minusFlux*zero;
}

// calculateNHatBoundary's first half on the device: each boundary cell's sum over its internal faces of
// Sf*interpolate(alpha), added on the owner side and subtracted on the neighbour's, in ascending face order --
// the host loop's terms and order (interface_properties_cpp.cu), so the host's second half
// (finishNHatBoundary) continues from it. MEASURED on RAS/DTCHull (68,113 boundary cells): 3.2 ms a call on
// the host, four calls a step.
__global__ void nHatStencilInternalKernel(
    int nStencil,
    const label* cells,
    const label* start,
    const label* faces,
    const label* own,
    const label* nei,
    const scalar* w,
    const scalar* Sfx,
    const scalar* Sfy,
    const scalar* Sfz,
    const scalar* alpha,
    bool ownerSideOnly,
    scalar* accx,
    scalar* accy,
    scalar* accz)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nStencil) return;
    const label cell = cells[k];
    vector acc{0, 0, 0};
    for (label j = start[k]; j < start[k + 1]; ++j)
    {
        const label f = faces[j];
        const label o = own[f];
        const scalar P = alpha[o];
        const scalar N = alpha[nei[f]];
        const scalar pf = w[f]*(P - N) + N;
        const vector Sfssf = vector{Sfx[f], Sfy[f], Sfz[f]}*pf;
        if (o == cell)
        {
            acc += Sfssf;
        }
        else if (!ownerSideOnly)
        {
            acc = acc - Sfssf;
        }
    }
    accx[k] = acc.x;
    accy[k] = acc.y;
    accz[k] = acc.z;
}

// out = s*in: sigma*K, the cell field the surface tension's face value is interpolated from
__global__
void scaledCopyKernel(
    int n,
    scalar s,
    const scalar* __restrict__ in,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = s*in[i];
}

// out = a*b, face for face: the surface-tension flux on a pair's faces
__global__
void faceProductKernel(
    int n,
    const scalar* __restrict__ a,
    const scalar* __restrict__ b,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i]*b[i];
}

// fvc::snGrad's INTERNAL faces on the device, the host's arithmetic term for term (fvc.cu): the orthogonal
// part dc*(N - P), and under `corrected` the correction vector dotted with grad interpolated w*P + (1 - w)*N,
// capped by `limited <psi>`. The patch faces are the host's (snGradBoundary), which needs no gradient.
__global__ void snGradInternalKernel(
    int nIf,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const scalar* __restrict__ dcf,
    const scalar* __restrict__ v,
    const scalar* __restrict__ w,
    const scalar* __restrict__ gx,
    const scalar* __restrict__ gy,
    const scalar* __restrict__ gz,
    const scalar* __restrict__ cvx,
    const scalar* __restrict__ cvy,
    const scalar* __restrict__ cvz,
    int corrected,
    scalar limitCoeff,
    scalar* __restrict__ out)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    const label o = own[f];
    const label n = nei[f];
    scalar s = dcf[f]*(v[n] - v[o]);
    if (corrected)
    {
        const scalar wf = w[f];
        const scalar gfx = wf*gx[o] + (scalar(1) - wf)*gx[n];
        const scalar gfy = wf*gy[o] + (scalar(1) - wf)*gy[n];
        const scalar gfz = wf*gz[o] + (scalar(1) - wf)*gz[n];
        scalar corr = cvx[f]*gfx + cvy[f]*gfy + cvz[f]*gfz;
        if (limitCoeff > scalar(0) && limitCoeff < scalar(1))
        {
            corr *= fmin(limitCoeff*fabs(s)/((scalar(1) - limitCoeff)*fabs(corr) + scalar(1e-15)), scalar(1));
        }
        s += corr;
    }
    out[f] = s;
}

// surfaceTensionForce()'s internal faces: interpolate(sigma*K) -- fvc::interpolate(std::vector), w*P + (1 - w)*N
// -- times snGrad(alpha1), which `stf` holds on entry
__global__ void surfaceTensionInternalKernel(
    int nIf,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const scalar* __restrict__ w,
    const scalar* __restrict__ K,
    scalar sigma,
    scalar* __restrict__ stf)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    const scalar sKo = sigma*K[own[f]];
    const scalar sKn = sigma*K[nei[f]];
    const scalar sKf = w[f]*sKo + (scalar(1) - w[f])*sKn;
    stf[f] = sKf*stf[f];
}

// fvc::snGrad's PATCH faces for an uncoupled patch, from the patch field's gradient coefficients and its face
// cells -- the host's branch, alone (fvc.cu); flattened in the device's boundary order (no coupled patch)
// `skipCoupled`: a coupled patch's faces are left out -- the device's boundary numbering, which holds none
std::vector<scalar> snGradBoundary(
    const GeometricField<scalar>& vf,
    const std::vector<FvPatch>& fvp,
    bool skipCoupled = false,
    // an `empty` patch's faces left out as well: the caller's kernel writes their zero
    bool skipEmpty = false)
{
    std::vector<scalar> out;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        const FvPatch& fp = fvp[pi];
        if (skipCoupled && isCoupledInterfaceType(fp.type)) continue;
        if (skipEmpty && fp.type == "empty") continue;
        const std::vector<scalar> gIC = vf.boundary[pi]->gradientInternalCoeffs();
        const std::vector<scalar> gBC = vf.boundary[pi]->gradientBoundaryCoeffs();
        for (label i = 0; i < fp.size; ++i)
        {
            out.push_back(gIC[static_cast<std::size_t>(i)]*vf.internal[static_cast<std::size_t>(fp.faceCells[i])]
                        + gBC[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

std::vector<scalar> fullFace(const SurfaceScalarField& f, const std::vector<FvPatch>& fvp)
{
    std::vector<scalar> v(f.internal);
    for (std::size_t pi = 0; pi < fvp.size() && pi < f.boundary.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;   // the device's Sf layout, see above
        v.insert(v.end(), f.boundary[pi].begin(), f.boundary[pi].end());
    }
    return v;
}

// ...and the halves fullFace drops: a surface field's values ON THE PERIODIC PAIR, in the order
// buildDeviceCyclic lays the pair out -- the cyclics in the order buildCyclicInterfaces returns them,
// each patch's faces in patch order. That is the order every DeviceCyclic array is in, so an array
// built here indexes face for face with cyc.magSf and cyc.Sf.
std::vector<scalar> coupledFace(
    const SurfaceScalarField& f,
    const std::vector<CyclicInterface>& cyclics)
{
    std::vector<scalar> v;
    for (const CyclicInterface& c : cyclics)
    {
        const std::size_t pi = static_cast<std::size_t>(c.patch);
        for (std::size_t i = 0; i < c.faceCells.size(); ++i)
        {
            v.push_back(pi < f.boundary.size() && i < f.boundary[pi].size()
                        ? f.boundary[pi][i] : scalar(0));
        }
    }
    return v;
}

// OpenFOAM's directionMixed evaluate for the flux-conditional velocity patches. evaluateBoundary()
// alone does not resolve them, and their matrix coefficients are built from the value it leaves --
// see the note in pressureCorrector, and tools/dumpInterFoam for OpenFOAM's own numbers.
void updateVelocityPatches(GeometricField<vector>& U, const std::vector<FvPatch>& fvp)
{
    updateVelocityPatchesFromCells(U, fvp);
}

// swirlFanVelocity on U (SwirlFanCoupledPatchField), on this loop: each pair's owner and neighbour patches, their runs in
// the DeviceCyclic's face order (coupledFace's), the geometry calcFanJump reads (swirlFanGeometry), and p_rgh's file
// `value` on the two sides, which the pair holds until p_rgh's first evaluate (InterFields::prghJumpStartValues).
struct InterSwirlPair
{
    std::size_t ownPatch = 0;
    std::size_t nbrPatch = 0;
    label ownOff = 0;
    label nbrOff = 0;
    label n = 0;
    const SwirlFanSpec* spec = nullptr;
    std::vector<vector> tanDir;
    std::vector<scalar> rMag;
    std::vector<scalar> pOwnStart;
    std::vector<scalar> pNbrStart;
};

std::vector<InterSwirlPair> buildInterSwirlPairs(
    const InterFields& f,
    const std::vector<CyclicInterface>& cyclics,
    const DeviceCyclic& cyc,
    const std::vector<FvPatch>& fvp)
{
    std::vector<InterSwirlPair> out;
    std::vector<label> start(fvp.size(), -1);
    std::vector<const CyclicInterface*> byPatch(fvp.size(), nullptr);
    label off = 0;
    for (const CyclicInterface& c : cyclics)
    {
        start[static_cast<std::size_t>(c.patch)] = off;
        byPatch[static_cast<std::size_t>(c.patch)] = &c;
        off += static_cast<label>(c.faceCells.size());
    }
    // a swirlFanVelocity patch the coupling never reached is SwirlFanPlaceholderPatchField: refused, not run as a wall
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (f.U.boundary[pi]->swirlFanSpec() && !byPatch[pi])
        {
            throw std::runtime_error("brae interFoam: U patch `" + fvp[pi].name + "` is a swirlFanVelocity and is not one "
                                     "side of a coupled cyclic pair on this loop's device interface. Refused.");
        }
    }
    const SolutionDirections sd = solutionDirections(fvp);
    for (const CyclicInterface& c : cyclics)
    {
        const std::size_t pi = static_cast<std::size_t>(c.patch);
        const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
        const SwirlFanSpec* here = f.U.boundary[pi]->swirlFanSpec();
        const SwirlFanSpec* there = f.U.boundary[ni]->swirlFanSpec();
        if ((here == nullptr) != (there == nullptr))
        {
            throw std::runtime_error(
                "brae interFoam: U patch `" + fvp[here ? pi : ni].name + "` is a swirlFanVelocity and its cyclic neighbour `"
                + fvp[here ? ni : pi].name + "` is not. The other side reads the owner's jump through its own class "
                "(fixedJumpFvPatchField.C:156-170 refCasts the neighbour); refused rather than apply it to one side.");
        }
        // the OWNER side, cyclicPolyPatch::owner(): index() < neighbPatchID()
        if (!here || c.patch > c.nbrPatch)
        {
            continue;
        }
        const std::string who = "brae interFoam: swirlFanVelocity on U patch `" + fvp[pi].name + "`";
        const CyclicInterface* nc = byPatch[ni];
        if (!nc || nc->faceCells.size() != c.faceCells.size() || c.ami || !c.amiOffsets.empty() || cyc.stencil)
        {
            throw std::runtime_error(who + ": the pair is not a one-to-one cyclic on a mesh without a cyclicAMI, and this "
                                     "loop carries a jump on U across such a pair only. Refused.");
        }
        if (!c.translational || cyc.rotational)
        {
            throw std::runtime_error(who + " sits on a rotational cyclic, whose neighbour velocity turns "
                                     "(transform(forwardT, ...) in jumpCyclicFvPatchField.C:110-118); the jump on U is "
                                     "carried across a translational pair only. Refused.");
        }
        // the field calcFanJump reads by name (patch().lookupPatchField, swirlFanVelocityFvPatchField.C:43-53). interFoam
        // registers both: p_rgh, the solved one, whose pair carries the fan's jump; and p, assigned p_rgh + rho*gh on
        // every patch after the correctors (pEqn.H), which this loop does not hold on the pair
        if (here->pName != "p_rgh")
        {
            throw std::runtime_error(who + " names `p " + here->pName + "`; this loop reads p_rgh's pair values for it, "
                                     "and interFoam's `p` on the pair (p_rgh + rho*gh, assigned after the correctors) is "
                                     "not carried. Refused.");
        }
        // interFoam's phi is volumetric: no division by rho (swirlFanVelocityFvPatchField.C:55-58)
        if (here->phiName != "phi")
        {
            throw std::runtime_error(who + " names `phi " + here->phiName + "`; this solver's volumetric flux is `phi`, "
                                     "the only one ported here.");
        }
        if (f.meshIsDynamic)
        {
            throw std::runtime_error(who + " on a dynamic mesh: calcFanJump reads the patch's face centres and normals as "
                                     "they move (swirlFanVelocityFvPatchField.C:60-69), and this loop forms its direction "
                                     "once. Refused.");
        }
        InterSwirlPair s;
        s.ownPatch = pi;
        s.nbrPatch = ni;
        s.ownOff = start[pi];
        s.nbrOff = start[ni];
        s.n = static_cast<label>(c.faceCells.size());
        s.spec = here;
        swirlFanGeometry(*here, fvp[pi], s.tanDir, s.rMag);
        // THE JUMP REACHES grad(U) AND U's PATCH VALUE HERE, NOT THE MOMENTUM SOURCES: OpenFOAM's H takes the
        // neighbour less the jump (fvMatrix::addBoundarySource, fvMatrix.C:176-220) and zeroes a component U is not
        // solved in (fvMatrix.C:1363-1378). This loop's H does not carry it, so the swirl has to lie along a 2-D mesh's
        // empty direction; the bound is round-off on a unit vector
        for (label i = 0; i < s.n; ++i)
        {
            const vector& t = s.tanDir[static_cast<std::size_t>(i)];
            const scalar cmpt[3] = {t.x, t.y, t.z};
            for (int k = 0; k < 3; ++k)
            {
                if (sd.valid(k) && std::abs(cmpt[k]) > scalar(1e-12))
                {
                    throw std::runtime_error(
                        who + ": its swirl has a component along a direction U is solved in (face " + std::to_string(i)
                        + ", component " + std::to_string(k) + ", " + std::to_string(cmpt[k]) + " of the unit direction). "
                        "That component reaches H's boundary source (fvMatrix::addBoundarySource, fvMatrix.C:176-220), "
                        "which this loop does not carry; only a swirl along a 2-D mesh's empty direction is ported. "
                        "Refused.");
                }
            }
        }
        for (const auto& e : f.prghJumpStartValues)
        {
            if (static_cast<std::size_t>(e.first) == pi)
            {
                s.pOwnStart = e.second;
            }
            if (static_cast<std::size_t>(e.first) == ni)
            {
                s.pNbrStart = e.second;
            }
        }
        out.push_back(std::move(s));
    }
    return out;
}

// the pairs' jumps into the device pair's per-face U jump, the owner's run +J and the neighbour's -J (the sign
// jumpCyclicFvPatchField::patchNeighbourField gives the non-owner, jumpCyclicFvPatchField.C:95-128)
void uploadInterSwirlJump(
    const std::vector<InterSwirlPair>& pairs,
    const std::vector<std::vector<vector>>& jumps,
    DeviceCyclic& cyc)
{
    std::vector<scalar> h[3];
    for (int k = 0; k < 3; ++k)
    {
        h[k].assign(static_cast<std::size_t>(cyc.n), scalar(0));
    }
    for (std::size_t p = 0; p < pairs.size(); ++p)
    {
        const InterSwirlPair& s = pairs[p];
        for (label i = 0; i < s.n; ++i)
        {
            const vector& J = jumps[p][static_cast<std::size_t>(i)];
            const scalar c[3] = {J.x, J.y, J.z};
            for (int k = 0; k < 3; ++k)
            {
                h[k][static_cast<std::size_t>(s.ownOff + i)] = c[k];
                h[k][static_cast<std::size_t>(s.nbrOff + i)] = -c[k];
            }
        }
    }
    for (int k = 0; k < 3; ++k)
    {
        cyc.uJump[k].copyFrom(h[k]);
    }
}

// calcFanJump at one of U's updateCoeffs: every U hook call, the momentum assembly's and every
// U.correctBoundaryConditions()'s, updated() or not -- the class's updateCoeffs never sets the flag
// (swirlFanVelocityFvPatchField.C:242-250), so its evaluate always runs it -- from p_rgh's pair values as they stand
// (the file's until p_rgh's first evaluate), at the step's time. Handed to both host patches (setOwnerJump; the other
// side negates) and to the device pair. CONTROL BRAE_CONTROL_SWIRL_JUMP_IGNORED=1: never formed, the file's held.
void formInterSwirlJump(
    const std::vector<InterSwirlPair>& pairs,
    bool pStartPending,
    scalar t,
    InterFields& f,
    DeviceCyclic& cyc)
{
    static const bool ignored = std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr;
    if (pairs.empty() || ignored)
    {
        return;
    }
    std::vector<std::vector<vector>> jumps;
    for (const InterSwirlPair& s : pairs)
    {
        const bool fromFile = pStartPending && !s.pOwnStart.empty() && !s.pNbrStart.empty();
        const std::vector<scalar>& po = fromFile ? s.pOwnStart : f.p_rgh.boundary[s.ownPatch]->value();
        const std::vector<scalar>& pn = fromFile ? s.pNbrStart : f.p_rgh.boundary[s.nbrPatch]->value();
        jumps.push_back(swirlFanJump(*s.spec, t, po, pn, s.tanDir, s.rMag));
        f.U.boundary[s.ownPatch]->setOwnerJump(jumps.back());
        f.U.boundary[s.nbrPatch]->setOwnerJump(jumps.back());
    }
    uploadInterSwirlJump(pairs, jumps, cyc);
}

// The body's faces for the device's load (deviceInterBodyLoad), kept across moves: the selection is rebuilt only when
// the body's patches or the boundary change, and its patch values live in boundary-sized buffers whose body slots are
// rewritten at every move.
struct InterBodyLoadFaces
{
    DeviceForceFaces faces;
    std::vector<label> patches;
    int nBnd = -1;
    std::vector<long long> slot;
    DeviceBuffer<scalar> p;
    DeviceBuffer<scalar> rho;
    DeviceBuffer<scalar> nu;
    DeviceBuffer<scalar> nuEff;
};

// bodyForces (forces.cuh) as one reduction on the device: the pressure p_rgh + rho*ghf at the body's faces, the face's
// own rho, nuEff = nut + nu with the closure's patch nut where it lives on the device, grad(U) by Gauss linear on the
// device's U, and forces.C's twelve sums a patch (deviceForcePatchSums). The patches are added in the order given, as
// bodyForces adds them; inside a patch the device's fixed tree replaces the host's running sum, a rounding unit of
// the patch's sum apart.
ForceResult deviceInterBodyLoad(
    InterBodyLoadFaces&           s,
    const std::vector<label>&     bodyPatches,
    const vector&                 CofR,
    scalar                        pRef,
    scalar                        rhoRefP,
    scalar                        rhoViscous,
    const InterFields&            f,
    const std::vector<FvPatch>&   fvp,
    const DeviceMesh&             dm,
    const DeviceVectorBoundary&   dbU,
    const DeviceBuffer<scalar>&   Ux,
    const DeviceBuffer<scalar>&   Uy,
    const DeviceBuffer<scalar>&   Uz,
    DeviceCyclic*                 cyc,
    const DeviceBuffer<scalar>*   nutBnd)
{
    // grad(U) is taken with the one-to-one pairs (DeviceCyclic) and nothing else: an AMI's weighted stencil is not in it
    for (const FvPatch& q : fvp)
    {
        if (q.type == "cyclicAMI" || q.type == "cyclicACMI")
        {
            throw std::runtime_error(
                "brae interFoam (device): a moving body's load on a mesh with a " + q.type + " patch (`" + q.name
                + "`): the device's grad(U) for the body's shear does not carry an AMI interface.");
        }
    }
    if (s.nBnd != dm.nBndFaces || s.patches != bodyPatches)
    {
        s.slot.assign(fvp.size(), -1);
        long long off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            s.slot[pi] = off;
            off += fvp[pi].size;
        }
        if (off != dm.nBndFaces)
        {
            throw std::logic_error("deviceInterBodyLoad: the patches' faces do not make the device's boundary");
        }
        std::vector<label> bnd;
        s.faces.patchOffset.assign(1, 0);
        for (const label pi : bodyPatches)
        {
            const std::size_t k = static_cast<std::size_t>(pi);
            if (s.slot[k] < 0)
            {
                throw std::runtime_error("brae interFoam (device): the body's patch `" + fvp[k].name
                                         + "` is a coupled interface");
            }
            for (label i = 0; i < fvp[k].size; ++i)
            {
                bnd.push_back(static_cast<label>(s.slot[k] + i));
            }
            s.faces.patchOffset.push_back(static_cast<int>(bnd.size()));
        }
        s.faces.nFaces = static_cast<int>(bnd.size());
        s.faces.bnd.copyFrom(bnd);
        const std::vector<scalar> zero(static_cast<std::size_t>(dm.nBndFaces), scalar(0));
        s.p.copyFrom(zero);
        s.rho.copyFrom(zero);
        s.nu.copyFrom(zero);
        s.nBnd = dm.nBndFaces;
        s.patches = bodyPatches;
    }
    // BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1: the selection's Sf and Cf kept from the first move, where the mesh moves
    // under them -- the gate's control, deliberately wrong
    static const bool geometryStale = std::getenv("BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE") != nullptr;
    if (!geometryStale || s.faces.Sf.size() != static_cast<std::size_t>(3)*s.faces.nFaces)
    {
        deviceForceFacesGeometry(s.faces, dm);
    }
    else
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  *** CONTROL MODE: the body's load keeps the face geometry of its first move. This run is "
                        "deliberately wrong. ***\n");
        }
    }
    // the host's patch values on the body's faces: `p == p_rgh + rho*gh` at the face centres (pEqn.H), the live
    // mixture density, and nu (+ nut when the closure is the host's), each in its patch's run of the boundary slots
    std::vector<scalar> hp;
    std::vector<scalar> hr;
    std::vector<scalar> hn;
    for (const label pi : bodyPatches)
    {
        const std::size_t k = static_cast<std::size_t>(pi);
        const std::size_t n = static_cast<std::size_t>(fvp[k].size);
        const std::vector<scalar>& prghB = f.p_rgh.boundary[k]->value();
        const std::vector<scalar>& rb = f.rhoBnd[k];
        const std::vector<scalar>& gb = f.ghfBoundary[k];
        const std::vector<scalar>& nb = f.nuBnd[k];
        if (prghB.size() != n || rb.size() != n || gb.size() != n || nb.size() != n)
        {
            throw std::logic_error("deviceInterBodyLoad: a patch value list of the body is not the patch's size");
        }
        hp.resize(n);
        hr.resize(n);
        hn.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            hp[i] = prghB[i] + rb[i]*gb[i];
            hr[i] = rb[i];
            hn[i] = nb[i];
        }
        if (!nutBnd && f.turbulence.on)
        {
            const std::vector<scalar>& tb = f.turbulence.nut.boundary[k]->value();
            for (std::size_t i = 0; i < n; ++i)
            {
                hn[i] = tb[i] + nb[i];
            }
        }
        const std::size_t at = static_cast<std::size_t>(s.slot[k]);
        cudaCheck(cudaMemcpyAsync(s.p.data() + at, hp.data(), n*sizeof(scalar), cudaMemcpyHostToDevice,
                                  cudaStreamPerThread), "the body's p up");
        cudaCheck(cudaMemcpyAsync(s.rho.data() + at, hr.data(), n*sizeof(scalar), cudaMemcpyHostToDevice,
                                  cudaStreamPerThread), "the body's rho up");
        cudaCheck(cudaMemcpyAsync(s.nu.data() + at, hn.data(), n*sizeof(scalar), cudaMemcpyHostToDevice,
                                  cudaStreamPerThread), "the body's nu up");
        // the host vectors are reused by the next patch: the copies must have left them
        cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "the body's patch values up");
    }
    // eddyViscosity::nuEff = nut + nu at each face (interNuEff), the closure's patch nut as its last correctNut left it
    deviceCopy(s.nuEff, s.nu);
    if (nutBnd)
    {
        if (nutBnd->size() != static_cast<std::size_t>(dm.nBndFaces))
        {
            throw std::logic_error("deviceInterBodyLoad: the closure's patch nut is not the device's boundary");
        }
        deviceAxpy(scalar(1), *nutBnd, s.nuEff);
    }
    DeviceBuffer<scalar> gradU;
    deviceGradU(dm, dbU, Ux, Uy, Uz, gradU, nullptr, cyc);
    DeviceBuffer<scalar> UB[3];
    deviceBCValue(dbU.comp[0], Ux, UB[0]);
    deviceBCValue(dbU.comp[1], Uy, UB[1]);
    deviceBCValue(dbU.comp[2], Uz, UB[2]);
    DeviceForceFields fl;
    fl.faceCellB = dm.bndCell.data();
    fl.dcB = dbU.comp[0].deltaCoeffs.data();
    fl.pB = s.p.data();
    for (int k = 0; k < 3; ++k)
    {
        fl.UB[k] = UB[k].data();
    }
    fl.U[0] = Ux.data();
    fl.U[1] = Uy.data();
    fl.U[2] = Uz.data();
    fl.gradU = gradU.data();
    fl.nCells = dm.nCells;
    fl.nuEffB = s.nuEff.data();
    // rhoViscous > 0: forces::rho(patchi) is the case's rhoInf, uniform; else the face's own density
    fl.rhoB = rhoViscous > scalar(0) ? nullptr : s.rho.data();
    fl.rhoV = rhoViscous;
    fl.rhoP = rhoRefP;
    fl.pRef = pRef;
    fl.origin = CofR;
    const std::vector<double> sums = deviceForcePatchSums(s.faces, fl);
    ForceResult R;
    for (std::size_t q = 0; q < bodyPatches.size(); ++q)
    {
        const double* o = sums.data() + 12*q;
        R.pressure = R.pressure + vector{o[0], o[1], o[2]};
        R.viscous = R.viscous + vector{o[3], o[4], o[5]};
        R.momentP = R.momentP + vector{o[6], o[7], o[8]};
        R.momentV = R.momentV + vector{o[9], o[10], o[11]};
    }
    return R;
}

}   // namespace


RunReport runInterFoamDevice(
    const std::string& caseDir,
    const std::string& startDir,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    label nSteps,
    bool verbose,
    InterFields* fieldsOut,
    scalar endTime,
    DeviceInterStepTaps* tapsOut,
    const MutableMesh* mutableMesh,
    InterWriter* writer)
{
    // the pressure hierarchy's small-mesh rule (device_amg.cu, amgMergeFor): two coarsening passes a level on a
    // fine grid of 10,000 cells or fewer
    amgMergeSmallMeshes(10000);
    InterFields f = buildInterFields(caseDir, startDir, m, g, fvp);
    // the coded and expression conditions on U and p_rgh (inter_coded_bc_cpp.cuh), updated in the hooks below. A moving
    // mesh is refused: mesh.update() moves the face centres the snippet reads and evaluates U's patches at the motion's
    // instant, where this port runs no update
    if (f.dynamicMesh && (!f.codedU.empty() || !f.codedPrgh.empty() || !f.exprPrgh.empty()))
    {
        throw std::runtime_error(
            "brae interFoam (device): codedFixedValue, codedMixed, exprFixedValue or exprMixed on a moving mesh. "
            "mesh.update() moves the face centres a snippet reads and evaluates U's patches at the motion's instant "
            "(interFoam.C:112-147, correctUphiBCs.C:40-58), where this port does not run the condition's update.");
    }
    InterCodedConditions coded(f, fvp, g);
    if (writer)
    {
        registerUnwritten(*writer, f, fvp);
        // CrankNicolson's state on a moving mesh is written from the HOST loop's own objects (the ddt0
        // fields' patch values, the old levels' stored patch values); this loop keeps the cells on the
        // device and no patch half, so it names the files rather than reach its first write without them
        // ...KEPT NOW: the patch half of each ddt0 field is advanced on the device beside its cells
        // (DeviceCnDdt0PatchOperands) and comes down at a write time. BRAE_CONTROL_DEVICE_CN_WRITE_REFUSED=1
        // puts the refusal back.
        if (writer->writesCrankNicolson() && std::getenv("BRAE_CONTROL_DEVICE_CN_WRITE_REFUSED") != nullptr)
        {
            writer->refuseAtFirstWrite(
                "ddt0(rho,U), ddtCorrDdt0(U), ddtCorrDdt0(Uf), meshPhiCN_0, U_0, V0",
                "CrankNicolson's state on a moving mesh, which the device loop does not keep in its written form");
        }
    }
    // LOCAL TIME STEPPING. setRDeltaT.H runs on the HOST (inter_set_rdeltat_cpp: the smoothing is a
    // FaceCellWave) from this loop's fields, and each consumer -- the alpha pre-solve and CMULES,
    // fvm::ddt(rho, U), ddtCorr, kOmegaSST's two fvm::ddts -- reads the uploaded field. The gate's control
    // switches consumers off by name (readLtsScalarControl), on this loop as on the host's. kEpsilon and LES
    // under localEuler are refused where the case is read, for both loops.
    const std::set<std::string> ltsScalar = readLtsScalarControl();
    // GATE CONTROLS for outletPhaseMeanVelocity, never set by a solver, the host loop's two: FROZEN never
    // updates it, NOLAG updates it in the still-updated first corrector too. Both make the answer WRONG.
    const bool opmvFrozen = std::getenv("BRAE_CONTROL_OPMV_FROZEN") != nullptr;
    const bool opmvIgnoreLag = std::getenv("BRAE_CONTROL_OPMV_NOLAG") != nullptr;
    if (opmvFrozen)
        std::printf("  *** CONTROL MODE: outletPhaseMeanVelocity is never updated. This run is deliberately "
                    "wrong. ***\n");
    if (opmvIgnoreLag)
        std::printf("  *** CONTROL MODE: outletPhaseMeanVelocity is updated in the lagged first corrector. "
                    "This run is deliberately wrong. ***\n");
    // fvSolution's `cache { grad(U); }`: this loop reuses the closure's grad(U) at the next UEqn as the host
    // loop does (DeviceGradUCache, device_inter_step.cuh) -- uploaded from the host's validate() at the start,
    // re-formed after each kOmegaSST correct, bypassed while the mesh changes. On a motion-solver mesh, changing()
    // from its first update on, gradScheme bypasses the registry at every step (RAS/electrostaticDeposition,
    // interfoam_moving_vs_openfoam `esd`). REFUSED: a refining mesh (the host loop's own refusal), and on a STATIC
    // mesh, where the cache is live, a limited or least-squares grad(U) or a coupled pair -- the cached field is
    // formed unlimited Gauss on an uncoupled mesh here, and the assembly's sites skip what it was formed without.
    if (f.gradUCache.on && f.amr && f.amr->active)
        throw std::runtime_error(
            "brae interFoam: fvSolution caches grad(U) on a refining mesh. OpenFOAM bypasses and deletes the "
            "cached field on the steps the mesh changes (gradScheme.C:132-142) and reuses it on the others; "
            "that is not ported.");
    if (f.gradUCache.on && !f.dynamicMesh && (f.gradULimitK > 0 || f.gradULeastSq))
        throw std::runtime_error(
            "brae interFoam (device): fvSolution caches grad(U) and gradSchemes' grad(U) is limited or least-squares. "
            "The device loop caches an unlimited Gauss grad(U) only; the host loop carries the rest. Run without "
            "-device.");
    // GATE CONTROL, the host loop's, never set by a solver: every grad(U) formed afresh -- OpenFOAM's UNCACHED
    // answer. WRONG where the case caches it.
    const bool gradUUncached = std::getenv("BRAE_CONTROL_GRADU_UNCACHED") != nullptr;
    if (gradUUncached)
        std::printf("  *** CONTROL MODE: fvSolution's cached grad(U) is formed afresh at every site. This run is "
                    "deliberately wrong. ***\n");
    // ...and two that isolate the DEVICE-formed half, which only steps 2 onward read: STALE never re-forms it after
    // the closure (every step reuses validate()'s), BND_LIVE takes the cached cells but rebuilds the dev2 term's
    // boundary at the assembly from the patches as they stand then. Both WRONG.
    const bool gradUStale = std::getenv("BRAE_CONTROL_GRADU_STALE") != nullptr;
    if (gradUStale)
        std::printf("  *** CONTROL MODE: the cached grad(U) is never re-formed after the closure. This run is "
                    "deliberately wrong. ***\n");
    // ...and two for the mesh update on a moving mesh, each half of the defect the guard below removed:
    // MOVE_EVERY_OUTER runs this loop's move block at every outer corrector whatever moveMeshOuterCorrectors says
    // (the host stage still returns early there, so what runs is the refresh -- the host phi it did not rewrite
    // copied over the device's under correctPhi); V0_FROM_V takes V0 from the volumes as they stand before each
    // update instead of the mesh's once-per-step store. Both WRONG, together the old behaviour.
    const bool moveEveryOuter = std::getenv("BRAE_CONTROL_DEVICE_MOVE_EVERY_OUTER") != nullptr;
    if (moveEveryOuter)
        std::printf("  *** CONTROL MODE: the mesh update runs at every outer corrector. This run is "
                    "deliberately wrong. ***\n");
    const bool v0FromV = std::getenv("BRAE_CONTROL_DEVICE_V0_FROM_V") != nullptr;
    if (v0FromV)
        std::printf("  *** CONTROL MODE: V0 is re-taken from the volumes before every mesh update. This run is "
                    "deliberately wrong. ***\n");
    const bool gradUBndLive = std::getenv("BRAE_CONTROL_GRADU_BND_LIVE") != nullptr;
    if (gradUBndLive)
        std::printf("  *** CONTROL MODE: the cached grad(U)'s boundary is rebuilt at the assembly. This run is "
                    "deliberately wrong. ***\n");
    // THE PAIR, built here and not at the device-mesh stage, because the hooks below fill its share of
    // the surface fields and they are defined before the DeviceCyclic is.
    // ...INCLUDING a cyclicACMI the caller has coupled as a coincident pair (cpu::cyclicACMI::setup):
    // on the mask-scaled areas it IS a cyclic, with one difference this loop has to honour -- MULES
    // does not sync its limiter across it (CyclicInterface::ami).
    // ...AND a cyclicAMI the caller has coupled (cpu::cyclicAMIFvPatch::setup): its faces meet their
    // neighbours through the AMI's weighted stencil, which the DeviceCyclic carries beside the pair
    // (CyclicNbr) so every kernel reads the neighbour the host's patchNeighbourValue does.
    // NOT const: a moving mesh re-couples its cyclicAMI pairs and this list is rebuilt from them, in place,
    // so the hooks that hold a reference to it read the moved pair.
    std::vector<CyclicInterface> cyclics =
        buildCyclicInterfaces(m, g, fvp, /*includeCoupledACMI=*/true, /*includeCoupledAMI=*/true);
    // ...ANY coupled patch -- a cyclic, a cyclicACMI or a cyclicAMI pair alike: the cached field is formed without
    // the pair's contribution and the dev2 term's given boundary has no pair half
    for (std::size_t pi = 0; pi < fvp.size() && f.gradUCache.on && !f.dynamicMesh; ++pi)
    {
        if (fvp[pi].coupled)
            throw std::runtime_error(
                "brae interFoam (device): fvSolution caches grad(U) on a mesh with the coupled patch `" + fvp[pi].name
                + "`. The device loop caches grad(U) on an uncoupled mesh only; the host loop carries the pair. Run "
                "without -device.");
    }
    // A COUPLED PATCH THAT IS NOT IN THAT LIST WOULD BE IN NOTHING: the device mesh and every boundary
    // flatten skip the coupled types (device_mesh.cuh:41-44), so its faces would be neither boundary
    // nor interface, silently. A cyclicAMI coupled by a harness is the live case; refused by name.
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (!fvp[pi].coupled) continue;
        bool carried = false;
        for (const CyclicInterface& c : cyclics)
        {
            carried = carried || static_cast<std::size_t>(c.patch) == pi;
        }
        if (!carried)
        {
            throw std::runtime_error(
                "brae interFoam -device: patch `" + fvp[pi].name + "` of type `" + fvp[pi].type +
                "` is coupled and this loop carries no interface for it -- it couples a translational "
                "`cyclic` and a coincident `cyclicACMI`. Its faces would be in no operator at all. "
                "Run without -device.");
        }
    }
    // THE NON-CONFORMING AMI RULE. A cyclicAMI or cyclicPeriodicAMI side whose faces meet more than one face of the
    // other (amiSideNonConforming, the legacy simpleFoam driver's test) makes the pressure operator not self-adjoint.
    // The default path's pressure solves -- p_rgh's (deviceInterPressureStep) and pcorr's (DevicePcorrSolver) -- then
    // keep their starting field, and one the AMG-PCG ends at maxIter short of both stopping tests (amgPcgStalled) is
    // redone from it with Jacobi-BiCGStab, simpleFoam's solver there, and says so. A REDO, NOT SIMPLEFOAM'S SWITCH:
    // how far the operator is from self-adjoint decides whether a conjugate gradient converges, and the face count does
    // not measure it. MEASURED on OpenFOAM's own assembled p_rgh operator (lduMatrix::Amul of every unit vector; the
    // LDU part symmetric in both), tests/bc_rows' fixtures:
    //   interFoam/cyclicPeriodicAMI (16 faces against 12, shifted along the cut, a dam break crossing it):
    //     ||A - A^T||/||A|| 1.2e-02 to 1.6e-02 over the first three steps, the worst pair's entries 3.3e-04 apart on
    //     3.7e-04. OpenFOAM's PCG ran to its 5,000 iterations at every solve (no preconditioner: stalled between
    //     1e-07 and 1e-03; DIC: a NaN at step 4) where its PBiCGStab takes 14 to 26; the pair made conforming read
    //     2.9e-17 and PCG converged in 278 to 724. brae's AMG-PCG converged at step 3's first corrector in 27 and
    //     ran to 5,000 at its second, 1.13e-05 from 1.70e-04 (Arrhenius 6796695); the gate failed at 4.2e-06.
    //   interFoam/cyclicAMI (16 faces against 12, graded): 2.0e-03 to 3.2e-03 over its 20 steps, the worst pair's
    //     entries 7.2e-05 apart on 1.4e-04; OpenFOAM's PCG converged at every solve in 30 to 59 iterations, as
    //     brae's AMG-PCG does (the row at 7.4e-10). Switched to BiCGStab as simpleFoam switches, the row read
    //     8.9e-05 (Arrhenius 6799278).
    //   RAS/mixerVesselAMI's pair (baffles, rotating) does not conform either, and its AMG-PCG converges
    //     (tests/interfoam_write/amg_pcg/coupled_pair_in_hierarchy.sh, pcorr_across_pair.sh).
    // ASSESSED ON THE START MESH AND AGAIN AT EVERY AMI REBUILD (the user's decision of 2026-12-18). It was decided
    // once, on the start mesh, as simpleFoam decides it in its constructor; but a pair that moves -- RAS/mixerVesselAMI's,
    // any rotating or sliding AMI -- conforms at one position and not at the next, and one that conformed at the start
    // then had no redo after any move. The driver assesses again where it rebuilds the pair on the moved mesh (`cyclics`,
    // in the step loop), pcorr at its own solve (DevicePcorrSolver::reassess: the mesh update's pcorr comes before that
    // rebuild), and the run records how many solves took each path and why (AmiPressurePaths), printed at its end; each
    // redo prints its own figures, the BiCGStab's final residual and the true one recomputed from the matrix, which the
    // redo is held to (deviceJacobiBiCGStabTrue). MEASURED (Arrhenius 6894616, tests/interfoam_write/amg_pcg/
    // ami_conformity_changes.sh): a rotor annulus faceted as its stator, conforming as meshed and turned 4 degrees a
    // step, with the start's assessment kept (the control below) blew up -- Co 1.1e+12 and alpha not finite at 0.09;
    // reassessed, the AMG-PCG left 47 of 60 p_rgh solves and 16 of 21 pcorr solves short across the turned pair, and
    // every one was redone.
    // Not under BRAE_PRESSURE_CASE_SOLVER=1, which runs the case's own entry.
    // CONTROL BRAE_CONTROL_AMI_NONCONFORMING_PCG=1: no redo; what the AMG-PCG left stands, as before.
    // CONTROL BRAE_CONTROL_AMI_CONFORMITY_ONCE=1: the start mesh's assessment kept for the whole run, as before.
    std::string nonConformingAmi;
    const bool amiRuleOn = std::getenv("BRAE_PRESSURE_CASE_SOLVER") == nullptr
                        && std::getenv("BRAE_CONTROL_AMI_NONCONFORMING_PCG") == nullptr;
    static const bool amiConformityOnce = std::getenv("BRAE_CONTROL_AMI_CONFORMITY_ONCE") != nullptr;
    bool amiPair = false;
    for (const CyclicInterface& c : cyclics)
    {
        amiPair = amiPair || (c.ami && !c.amiOffsets.empty());
    }
    if (std::getenv("BRAE_PRESSURE_CASE_SOLVER") == nullptr)
    {
        const label at = firstNonConformingAmi(cyclics);
        if (at >= 0)
        {
            nonConformingAmi = fvp[static_cast<std::size_t>(cyclics[static_cast<std::size_t>(at)].patch)].name;
        }
        if (!nonConformingAmi.empty() && std::getenv("BRAE_CONTROL_AMI_NONCONFORMING_PCG") != nullptr)
        {
            std::printf("  *** CONTROL BRAE_CONTROL_AMI_NONCONFORMING_PCG: a pressure solve the AMG-PCG leaves short "
                        "across the non-conforming AMI patch `%s` is not redone. This run is deliberately wrong. ***\n",
                        nonConformingAmi.c_str());
            nonConformingAmi.clear();
        }
    }
    if (amiPair && amiRuleOn)
    {
        AmiPressurePaths& paths = amiPressurePaths();
        ++paths.assessments;
        if (!nonConformingAmi.empty()) ++paths.nonConforming;
        const std::string found = nonConformingAmi.empty()
                                ? std::string("every side conforms")
                                : "`" + nonConformingAmi + "` does not conform";
        std::printf("  p_rgh and pcorr across the AMI pair: brae's AMG-PCG, and a solve it leaves short across a side that "
                    "does not conform (a face meets more than one face of the other side) redone with Jacobi-BiCGStab; "
                    "conformity assessed on the start mesh%s: %s\n",
                    amiConformityOnce ? " only (CONTROL BRAE_CONTROL_AMI_CONFORMITY_ONCE: kept for the whole run, as "
                                        "before. This run is deliberately wrong)"
                                      : " and at every AMI rebuild",
                    found.c_str());
    }
    // stf and snGrad(rho) on the pair, refilled by the interfaceForces hook every step; ghf is the
    // mesh's and is built once, below.
    DeviceBuffer<scalar> dStfIf, dSnRhoIf, dGhfIf;
    // ...and snGrad(p_rgh) on the pair, for the momentum predictor's force (the same hook, the same call)
    DeviceBuffer<scalar> dSnPrghIf;
    // the device's pair, for the hooks: they are defined before it is built, and read it through this
    const DeviceCyclic* cycForHooks = nullptr;
    // ...and swirlFanVelocity's pairs on U, whose jump the U hook forms into that pair (formInterSwirlJump); the pair
    // reads p_rgh's file `value` until the pressure hook's first evaluate clears swirlPStartPending
    DeviceCyclic* swirlCyc = nullptr;
    std::vector<InterSwirlPair> swirlPairs;
    bool swirlPStartPending = true;
    // ...and the device's p_rgh, likewise
    const DeviceBuffer<scalar>* prghForHooks = nullptr;
    // ...and its p, which pressurePIDControlInletVelocity's updateCoeffs reads (inter_velocity_updates_cpp.cuh)
    const DeviceBuffer<scalar>* pForHooks = nullptr;
    // the opening baffles' update on U (activeBaffleVelocity, activePressureForceBaffleVelocity), which the forces hook
    // makes at its top; set once the device's geometry exists (interBaffleUpdate, below)
    std::function<void()> baffleUpdate;
    // The pair's flux, for the HOST fields the hooks read. cyc.phi is the device's copy and the only
    // current one; a condition that looks phi up on a coupled patch -- porousBafflePressure computes
    // its jump from it -- reads f.phi.boundary there, which the unflatten deliberately does not touch
    // (that array has no coupled patch in it). Set once the DeviceCyclic exists.
    const DeviceBuffer<scalar>* cycPhiForHost = nullptr;
    // ...and nHatf on the pair, which outlives the step: the first corrector's phir reads the normal
    // the LAST mixture.correct() left, and without MULESCorr that is the previous TIME STEP's.
    DeviceBuffer<scalar> dNHIf;
    // FIRST among the device refusals: the model is what a reader of the message has to change, and
    // every refusal below is about the loop around it
    // (kOmegaSST runs on this loop now: device_inter_turbulence.cu's SST branch hands the closure
    // rhoSimpleFoam gates what the host's SST branch hands its reference. Gated against OpenFOAM on
    // RAS/waterChannel.)
    // LES kEqn runs on this loop (device_les_keqn.cu, a transcription of les_kEqn_cpp.cu), with the
    // filter width taken once from the host's LESdelta::compute. It was refused twice: first because
    // the closure was host-only, then -- the equation ported -- because LES/nozzleFlow2D read U
    // 1.7e-01 from OpenFOAM after ONE step with alpha exact. That was not the closure: the case is a
    // WEDGE, and this loop never refreshed the wedge's refValue (device_inter_step.cu says what that
    // cost and why a field at rest hides it).
    //
    // A MOVING mesh is still refused: LESdelta is a MeshObject in OpenFOAM and moves with the mesh,
    // and the device closure takes the width once.
    // ...AND A MOVING MESH IS CARRIED NOW. LESModel::correct() calls delta_().correct() first
    // (LESModel.C:251) and cubeRootVolDelta::correct() recomputes the width whenever the mesh is
    // changing (cubeRootVolDelta.C:128-134); the move branch of this loop re-runs the host's
    // LESdelta::compute and re-uploads what it produced, beside the wall distances.
    // EVERY CLOSURE ON THIS LOOP CROSSES A PAIR NOW. kEpsilon carried one; kOmegaSST and LES kEqn
    // refused, because k's equation is fvm::div - fvm::laplacian like the momentum's and across a
    // pair it needs the interface's off-diagonal in the matrix AND in the solve, the pair's own flux
    // in both divergences, its cells' grad(U), and the diffusivity there as the two CELLS
    // interpolated. All five are transcribed from the kEpsilon closure into KOmegaSSTInput::cyc and
    // LESkEqn::Input::cyc, and gated on validation/interFoamCyclic (`sst` and `les`), each against
    // its own walled control.
    // ...and so is a RAS closure on a mesh that moves. The host closure takes the moved mesh's old
    // volumes for fvm::ddt and the mesh flux for the convection's relative phi
    // (InterTurbulenceStepInput::V0, meshPhi; gated on waves/waveMakerPiston `pistonSST`, host arm);
    // the device closure's input has neither, and the instrument that runs the host closure inside
    // this loop is not handed them either -- both would run the ddt on the current volumes and
    // convect with the absolute flux, with nothing saying so. Found by an audit of hand-built control
    // structs (fields set at one construction site and not another), not by a case: no runnable
    // tutorial moves its mesh under a RAS closure on the device without an AMI, which is refused
    // separately. Refused until V0 and meshPhi are ported into the device closure and gated.
    // THE THIRD TERM WAS THE WALL DISTANCE, and it is ported now: the loop's move branch re-runs the
    // host block's moveInterTurbulence and re-uploads what moved with it -- wallDist::New(mesh).y()
    // for F1 and F2, nearWallDist for the wall functions, and DeviceWallData's own y/deltaCoeffs/wall
    // velocity (refreshDeviceInterTurbulenceGeometry). MEASURED on waves/waveMakerPiston `pistonSST`,
    // thirty steps of 0.01: the device arm went from alpha 4.2494e-08, p_rgh 4.2660e-08, U 1.7353e-05
    // to the host's own floor. Each of the three terms is load-bearing on its own -- V for V0 reads
    // 1.8155e-05, a relative divU 4.4704e-05, and the stale wall distance is the fail-proof the gate
    // carries. What is still refused is a moving mesh under LES kEqn (the filter width moves with the
    // volumes and the LES closure does not refresh it) and one carrying a coupled pair or an AMI,
    // both by name below.


    // fvOptions: the device loop applies explicitPorositySource/DarcyForchheimer on U and THE MANGROVE
    // PAIR -- multiphaseMangrovesSource on U, multiphaseMangrovesTurbulenceModel on k and epsilon under
    // kEpsilon (the case reader has already refused it under any other closure). Each other type is
    // refused BY ITS OWN NAME rather than by a blanket notice: the constraints and the rest are
    // host-only and gated there.
    for (const fvOptions::Option& o : f.fvOptions.options)
    {
        if (!o.active) continue;
        const bool darcy = o.unsupported.empty()
                        && (o.type == "explicitPorositySource")
                        && !o.fixedCoeff;
        if (darcy) continue;
        if (o.unsupported.empty() && o.mangroves == fvOptions::Option::Mangroves::source) continue;
        // ...and the turbulence option on EITHER lineage: the uniform one takes addSup(eqn),
        // -Sp(coeff), and the density-weighted one addSup(rho, eqn), -Sp(rho*coeff)
        // (fvOptionListTemplates.C:283-289 picks between them). Both arms carry both now, gated by the
        // `mangrove` and `densityVariable` profiles of tests/interfoam_mangrove_vs_openfoam.sh.
        if (o.unsupported.empty() && o.mangroves == fvOptions::Option::Mangroves::turbulence) continue;
        throw std::runtime_error(
            "brae interFoam (device): fvOptions has an active option `" + o.name + "` (" + o.type
            + "). The device loop applies explicitPorositySource/DarcyForchheimer and the mangrove pair "
            "only; the host loop carries this one. Refused rather than run the case without it.");
    }
    // THE PAIR RUNS ON THE DEVICE. validation/interFoamCyclic, ten steps of 2e-3, against real
    // OpenFOAM: alpha 4.2e-11, p_rgh 1.98e-11 relative of 1.6e+03, U 5.7e-11 relative -- and the same
    // three against brae's own host loop. FIVE THINGS HAD TO CARRY THE PAIR, and every one of them is
    // identically zero at the first step of a case at rest, which is why only a multi-step fixture
    // could see them: the host<->device boundary-array layout (ten flatten sites), the momentum
    // matrix's OWN interface coefficient in fvMatrix::H(), the Gauss-Seidel smoother applying the
    // interface to its right-hand side every sweep, fvc::ddtCorr, and divDevReff's grad(U) and its
    // stress flux.

    // A JUMP ON THE PAIR runs here. It reaches the device everywhere OpenFOAM applies one -- the
    // neighbour value is psi[nbr] - jump in fvMatrix::flux(), in fvc::grad and in the matrix product,
    // the last ONLY when the operand is the solution field ("only apply jump to original field",
    // jumpCyclicFvPatchField.C:169-177, so never a Krylov search direction) -- it is rebuilt at every
    // assembly by the pressureCoeffs hook from that assembly's flux, and the pair's flux is pushed
    // back to the host field the jump is computed from. MEASURED on validation/interFoamCyclic's
    // `jump` profile, ten steps against brae's own host loop: alpha 1.1e-12, p_rgh 3.8e-08 of
    // 1.7e+03, U 4.7e-11. With the jump absent the device lands on the PLAIN-CYCLIC answer, alpha
    // 4.9e-02 and U 45%, which is what that profile's control measures.

    // THE ISOTROPIC AND SHEAR COMPRESSION TERMS (icAlpha, scAlpha) are refused by the case reader, for both
    // loops: this loop's own refusal said the host loop carries them, and it does not (inter_case_cpp.cu).

    // A variableHeightFlowRateInletVelocity is rebuilt by the U-boundary hook now, from the phase
    // fraction on its patch, as the host driver rebuilds it (inter_driver_cpp.cu:722-735).
    // THE PERMEABLE-WALL PAIR runs here too: both halves are host patches, told the flux and the phase
    // field's patch values by pushFlux at every hook, the pressure half rebuilt inside the pressure
    // hook's constrainPressure, and the velocity half kept off the new flux in the one corrector
    // OpenFOAM keeps it off (DeviceInterStepHooks::updateUBoundary) -- AND ON A MOVING MESH, where it was
    // refused as unmeasured: the pressure half reads phi as it stands at constrainPressure, and on a
    // moving mesh that must be the RELATIVE flux (pEqn.H:70 made it so, and the post-move CorrectPhi block
    // ends in makeRelative), which is what pushFlux hands it here. MEASURED on
    // tests/interfoam_moving_vs_openfoam.sh `mixerPermeable` (testTubeMixer with the pair on its walls):
    // device alpha 3.9e-15, p_rgh 3.4e-14, U 4.5e-11 from OpenFOAM, the host's own level; handed the
    // ABSOLUTE flux instead, U 9.0e-04.
    // `grad(U) cellLimited` RUNS on this loop, and what the refusal here hid was not the momentum:
    // the shared assembler limits divDevReff's dev2 gradient through deviceCellLimitGradU, WITH the
    // pair (device_komega_sst.cu:838-846). What was actually wrong sat in the TURBULENCE closure --
    // KOmegaSSTInput carries the grad(U) limiter twice and this loop filled only the coeffs half, so
    // the production ran unlimited (nut 4.1315e-01). Gated on validation/interFoamCyclic `sstLimU`,
    // both arms, with grad(U), grad(k) and grad(omega) all cellLimited on a corrected laplacian.
    // What is still refused, at its own site, is the V-scheme reconstruction's limiter, which takes
    // no interface list (UEqn.cu).
    // ddtCorr's BOUNDARY HALF is on the device now: deviceDdtCorr already computed it (and already
    // zeroed it wherever U fixes a value, as fvcDdtPhiCoeff does), and the pressure step adds it to
    // phiHbyA with interpolate(rho*rAU)'s patch value, as the host does (inter_peqn_cpp.cu:531-573).
    // Gated on RAS/weirOverflow, whose outlet is a zeroGradient U.
    // A flowRateInletVelocity is REBUILT at every momentum assembly, and the U-boundary hook below does
    // that now, from the mixture's boundary rho, as the host driver does. What is still refused is a rate
    // that is a Function1 of time, which this driver takes as one number for the whole run -- the patch
    // itself throws on that (flowRateValue) -- and the variableHeight form, which reads the phase field.

    // A MESH THAT MOVES. The motion solve itself is a host operation on both arms -- OpenFOAM's
    // motion solver is a Laplacian on the point field, and brae has one host implementation of it --
    // so the device loop moves the mesh exactly as the host loop does (inter_driver_cpp.cu's
    // Stage::meshUpdate) and then refreshes the buffers it had uploaded from the geometry.
    // AN ADAPTIVE MESH IS A HOST CAPABILITY AND THIS ARM REFUSES IT BY NAME. buildInterFields is shared
    // with the host loop, and the moment it stopped handing an adaptive case to the motion factory (so the
    // host could carry a topology change) THIS loop started running such a case as if it were static.
    // MEASURED: tests/interfoam_refusals.sh's `device_mesh_dynamic` arm caught it -- "expected refused
    // naming `dynamicRefineFvMesh`, got runs". A capability claimed where it is not implemented is the
    // defect this project keeps finding; the refusal lives here, beside the loop that lacks it.
    // THIS LOOP NOW RE-UPLOADS THE MESH. The refusal that stood here said "this loop uploads the mesh
    // once and has no path that re-uploads it", which was true until the branch below `if (dyn)` was
    // written; the refusals gate's `device_refine_runs` arm holds it (the bare dictionary that
    // `device_mesh_dynamic` staged is one OpenFOAM itself stops on, now `mesh_dynamicRefine_device`), and every refusal an
    // adaptive case still has -- turbulence, a motion solver, MRF, fvOptions, CrankNicolson, a pressure
    // reference, `correctPhi no`, a coupled patch -- is raised by the SHARED case build and the shared
    // adapter (inter_case_cpp.cu, inter_amr_cpp.cu), so it fires on this arm without a copy here. The
    // list has shrunk twice since: fvOptions are RE-SELECTED through a change and MRF's face lists are
    // REBUILT, both on this arm too (buildPorosity and buildMrf are re-run inside the branch below), so
    // what an adaptive case still has refused is turbulence, a motion solver, `correctPhi no`, a CN
    // restart directory and a coupled patch.

    DynamicMotionSolverFvMesh* dyn = f.dynamicMesh.get();
    // the synthetic-turbulence inlets on U (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet), drawn once a
    // time index at U's first updateCoeffs of the step, the momentum assembly (turbulent_inlet_draws_cpp.cuh). On a
    // moving or adapting mesh the patch the box or the eddies were built on moves: not ported, refused by name
    TurbulentInletDraws turbulentInlets(m, g, fvp, f.U);
    if (!turbulentInlets.empty() && (dyn || (f.amr && f.amr->active)))
    {
        throw std::runtime_error("brae interFoam: U patch(es) " + turbulentInlets.names(fvp) + " draw a synthetic-"
                                 "turbulence inlet, built once on the patch as it is; on a moving or adapting mesh that "
                                 "is not ported. Refusing rather than drawing on the start's geometry.");
    }
    // the mapped family on U (inter_mapped_cpp.cuh), its sampling resolved once on the mesh as read; a moving or refining
    // mesh is refused where U is read (inter_case_cpp.cu). The internal-value pair writes U's cells from the U hook, which
    // is handed them as const: mappedUCells holds the step's own buffers, set where they are made, and the hook checks
    // it was handed those
    InterMappedU mappedU(m, g, fvp, f.U);
    DeviceBuffer<scalar>* mappedUCells[3] = {nullptr, nullptr, nullptr};
    // ...and its write at the FIRST assembly of a run reaches U's old-time level too: U.oldTime() does not exist yet
    // there (Euler writes no U_0), the fvMatrix constructor's updateCoeffs writes the cells (fvMatrix.C:396 through
    // boundaryFieldRef, whose storeOldTimes stores nothing without an old level, GeometricField.C:904-918), and fvm::ddt
    // then creates the old level as a copy of U as it stands (EulerDdtScheme.C:437-470, GeometricField.C:945-976). With a
    // U_0 in the start directory (readOldTimeIfPresent, GeometricField.C:130) storeOldTimes takes the old level before the
    // write. MEASURED on tests/bc_rows' interFoam fixture, mappedFixedPushedInternalValue sampling the outlet's values
    // (value (0 0 0) at the start, the cells (0.2 0 0)): U 2.9e-03 from OpenFOAM at step 20 with the old level taken
    // before the write (Arrhenius 6805685). The schemes with an old-old level (CrankNicolson, backward) create and rotate
    // it on other terms, which is not ported: refused. CONTROL BRAE_CONTROL_MAPPED_OLD_BEFORE_WRITE=1: the old level taken
    // before the write, as before
    DeviceBuffer<scalar>* mappedUOld[3] = {nullptr, nullptr, nullptr};
    bool mappedFirstAssemblyDone = false;
    const bool mappedUOldRead = std::filesystem::exists(startDir + "/U_0")
                             || std::filesystem::exists(startDir + "/U_0.gz");
    if (mappedU.writesCells() && f.ddtU != DdtScheme::Euler && f.ddtU != DdtScheme::localEuler)
    {
        throw std::runtime_error("brae interFoam: U patch(es) " + mappedU.names(fvp) + ": a mapped internal-value U "
                                 "patch writes U's cells at the first assembly, before OpenFOAM creates U's old-time "
                                 "levels; under a ddt scheme with an old-old level (CrankNicolson, backward) how those "
                                 "levels take the write is not ported. Refused.");
    }
    // THE MOTION SOLVER'S WALL DISTANCE ON THE GPU: displacementLaplacian's inverseDistance diffusivity asks for a
    // patch distance at every step, and its FaceCellWave runs on the device in the host's order
    // (devicePatchWave), bit for bit. MEASURED on waveMakerPiston refined to 896,000 cells: 804 ms a step with
    // the host wave. BRAE_CONTROL_PATCH_WAVE_HOST=1 keeps the host wave -- the identity gate's other arm.
    // WHICH OF THE TWO RUNS IS DECIDED BY THE FRONT'S MEAN WIDTH, cells over sweeps, once the first call has
    // counted its sweeps. The GPU wave pays for a sweep whatever the front holds -- a chain of dependent loads
    // and a barrier -- and the host's pays for a cell, which the 896,000-cell number above no longer describes:
    // it was taken before the host's cell lists were kept between calls. MEASURED 2026-10-06, the diffusivity's
    // row in ms a step, GPU wave / host wave: waveMakerSolitary (14,250 cells, 38 a sweep) 7.8 / 0.6;
    // waveMakerFlap (56,000, 140) 12.3 / 2.9; the same refined to 224,000 (280) 35.8 / 12.2 and to 896,000 (560)
    // 123.7 / 53.3; the 3-D waveMakerMultiPaddleFlap (448,000, 2,240) 29.0 / 33.5. So a front under 2,000 cells
    // takes the host wave from the second call on: the number sits just under the one width where the GPU wave
    // was the faster, and nothing between 560 and 2,240 was measured. BRAE_PATCH_WAVE_MIN_FRONT sets it; 0
    // keeps the GPU wave, which is what its own gates run.
    DevicePatchWave motionWave;
    CellFaces motionWaveCells;
    bool motionWaveCellsBuilt = false;
    bool motionWaveOnHost = false;
    static const label motionWaveMinFront = std::getenv("BRAE_PATCH_WAVE_MIN_FRONT")
        ? static_cast<label>(std::max(0L, std::atol(std::getenv("BRAE_PATCH_WAVE_MIN_FRONT"))))
        : label(2000);
    if (dyn && dyn->hasDisplacementSolver() && std::getenv("BRAE_CONTROL_PATCH_WAVE_HOST") == nullptr)
    {
        dyn->setPatchWaveRunner(
            [&motionWave, &motionWaveCells, &motionWaveCellsBuilt, &motionWaveOnHost](
                const PrimitiveMesh& mesh,
                const FvGeometry& geo,
                const std::vector<label>& seedFaces,
                std::vector<scalar>& cellDistSqr,
                std::vector<scalar>& boundaryDistSqr)
            {
                if (motionWaveOnHost) return false;
                // the displacement solver's topology is fixed once it is attached
                const bool first = !motionWaveCellsBuilt;
                if (first)
                {
                    motionWaveCells = cellFaces(mesh);
                    motionWaveCellsBuilt = true;
                    std::printf("  wall distance: the motion solver's wave runs on the GPU in the host's order; "
                                "BRAE_CONTROL_PATCH_WAVE_HOST=1 runs the host wave\n");
                }
                devicePatchWave(mesh, geo, motionWaveCells, seedFaces, motionWave, cellDistSqr, boundaryDistSqr);
                const label front = mesh.nCells()/std::max(label(1), motionWave.sweeps);
                if (first && front < motionWaveMinFront)
                {
                    motionWaveOnHost = true;
                    std::printf("  wall distance: the motion solver's wave runs on the host from its next call: "
                                "%ld sweeps over %ld cells is a front of %ld, under the %ld from which the GPU "
                                "wave is the faster; BRAE_PATCH_WAVE_MIN_FRONT=0 keeps the GPU wave\n",
                                static_cast<long>(motionWave.sweeps), static_cast<long>(mesh.nCells()),
                                static_cast<long>(front), static_cast<long>(motionWaveMinFront));
                }
                return true;
            });
    }
    // THE CLOSURE'S WALL DISTANCE ON THE GPU. kOmegaSST's y is a wallDist that OpenFOAM recomputes at every mesh
    // move, and the wave behind it is the one the motion solver's diffusivity runs: FaceCellWave<wallPoint> from
    // the wall faces. moveInterTurbulence now takes that wave from the device (devicePatchWave), for either of
    // its two forms -- the closure's own wallDist (cellWallDist) or the motion solver's (patchWave) -- and its
    // near-wall correction keeps its topology between calls (CellWallDistCache). The device copy of the
    // addressing is rebuilt when the mesh's owner or neighbour list differs from the one it was made from.
    // MEASURED on DTCHullMovingCoarse (108,833 cells, kOmegaSST): the host's wave 27 ms a call and its
    // correction 46. BRAE_CONTROL_TURBULENCE_WAVE_HOST=1 runs the host's wave -- the identity gate's other arm.
    DevicePatchWave turbWave;
    CellFaces turbWaveCells;
    std::vector<label> turbWaveOwn;
    std::vector<label> turbWaveNei;
    PatchWaveRunner turbWaveRunner;
    if (std::getenv("BRAE_CONTROL_TURBULENCE_WAVE_HOST") == nullptr)
    {
        turbWaveRunner =
            [&turbWave, &turbWaveCells, &turbWaveOwn, &turbWaveNei](
                const PrimitiveMesh& mesh,
                const FvGeometry& geo,
                const std::vector<label>& seedFaces,
                std::vector<scalar>& cellDistSqr,
                std::vector<scalar>& boundaryDistSqr)
            {
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("  wall distance: the turbulence closure's wave runs on the GPU after each mesh "
                                "move or change; BRAE_CONTROL_TURBULENCE_WAVE_HOST=1 runs the host wave\n");
                }
                if (turbWaveOwn != mesh.owner() || turbWaveNei != mesh.neighbour())
                {
                    turbWaveOwn = mesh.owner();
                    turbWaveNei = mesh.neighbour();
                    turbWaveCells = cellFaces(mesh);
                    turbWave.built = false;
                }
                devicePatchWave(mesh, geo, turbWaveCells, seedFaces, turbWave, cellDistSqr, boundaryDistSqr);
                return true;
            };
    }
    // THE MESH FLUX OF EVERY MOVE ON THE GPU: each face's swept volume over the step (face::sweptVol), the
    // host's face loop term for term and fused product for fused product (deviceSweptVolumes), for any motion
    // solver -- the points before and after go up, meshPhi comes back. MEASURED on waveMakerPiston refined to
    // 896,000 cells: the host's loop 97 ms a step, this 8.8. BRAE_CONTROL_SWEPT_VOLUME_HOST=1 keeps the host's
    // loop -- the identity gate's other arm.
    DeviceSweptVolumes sweptVolumes;
    if (dyn && std::getenv("BRAE_CONTROL_SWEPT_VOLUME_HOST") == nullptr)
    {
        dyn->setSweptVolumeRunner(
            [&sweptVolumes](
                const PrimitiveMesh& mesh,
                const std::vector<FvPatch>& patches,
                const std::vector<vector>& oldPoints,
                const std::vector<vector>& newPoints,
                scalar rdt,
                unsigned long long topology,
                SurfaceScalarField& meshPhi)
            {
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("  mesh flux: the swept volumes of each move are computed on the GPU, the host's "
                                "arithmetic; BRAE_CONTROL_SWEPT_VOLUME_HOST=1 runs the host's face loop\n");
                }
                deviceSweptVolumes(mesh, patches, oldPoints, newPoints, rdt, topology, sweptVolumes, meshPhi);
            });
    }
    // THE MOVED MESH'S GEOMETRY ON THE GPU: face centres and areas, cell centres and volumes, the interpolation
    // factors -- FvGeometry::build, each cell folding its faces in the host's order and every fused product the
    // host's (deviceFvGeometry). The points go up, the nine arrays come down into the host's geometry, which the
    // host stages after the move still read, and stay on the device. MEASURED on waveMakerPiston refined to
    // 896,000 cells: the host's build 87 ms a step, this 13.7. BRAE_CONTROL_GEOMETRY_HOST=1 keeps the host's
    // build -- the identity gate's other arm.
    DeviceFvGeometry deviceGeometry;
    if (dyn && std::getenv("BRAE_CONTROL_GEOMETRY_HOST") == nullptr)
    {
        dyn->setGeometryRunner(
            [&deviceGeometry](
                const PrimitiveMesh& mesh,
                unsigned long long topology,
                FvGeometry& geo)
            {
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("  mesh geometry: after each move it is built on the GPU, the host's arithmetic; "
                                "BRAE_CONTROL_GEOMETRY_HOST=1 builds it on the host\n");
                }
                deviceFvGeometry(mesh, topology, deviceGeometry, geo);
            });
    }
    // ...and taken back when this loop ends: the runner holds this function's buffers, and the fields (with the
    // mesh motion in them) can be handed on to the caller
    struct RunnerReset
    {
        DynamicMotionSolverFvMesh* dyn;
        ~RunnerReset()
        {
            if (dyn)
            {
                dyn->setPatchWaveRunner(PatchWaveRunner());
                dyn->setDisplacementAssemblyRunner(DisplacementAssemblyRunner());
                dyn->setSweptVolumeRunner(SweptVolumeRunner());
                dyn->setGeometryRunner(GeometryRunner());
            }
        }
    } runnerReset{dyn};
    // A MESH THAT REFINES AND MOVES (laminar/oscillatingBox) runs on the HOST arm: the change first, then
    // the move, points0 carried through the change (inter_driver_cpp.cu's meshUpdate stage). This loop's
    // two branches -- the topology re-upload and the motion refresh -- are an if/else-if, so it would take
    // the motion and never refine. Refused by name until they are composed in OpenFOAM's order.
    // ...COMPOSED NOW, in that order (the outer corrector's refineAndMove). BRAE_CONTROL_DEVICE_REFINE_MOVE_REFUSED=1
    // puts the refusal back.
    if (dyn && f.amr && f.amr->active && std::getenv("BRAE_CONTROL_DEVICE_REFINE_MOVE_REFUSED") != nullptr)
        throw std::runtime_error(
            "brae interFoam (device): the mesh refines AND a motion solver moves it. The host arm runs it "
            "(the change, then the move); this loop's topology and motion branches are not yet composed in "
            "that order. Run without -device.");
    // A cyclicACMI PAIR WHOSE `scale` MOVES WITH TIME is rescaled at every step, in place, on the
    // caller's mutable objects -- the host loop's guards, transcribed (inter_driver_cpp.cu:256-302),
    // because the rescale point this loop carries is the one that loop gates and no other.
    cpu::cyclicACMI::Interfaces* acmi = mutableMesh ? mutableMesh->acmi : nullptr;
    {
        bool hasACMI = false;
        for (const FvPatch& q : fvp)
        {
            hasACMI = hasACMI || q.type == "cyclicACMI";
        }
        if (hasACMI && (!acmi || acmi->empty()))
        {
            throw std::runtime_error(
                "brae interFoam -device: the mesh has a cyclicACMI pair and the caller handed the driver "
                "no ACMI state. Couple it with cpu::cyclicACMI::setup and pass the result through "
                "MutableMesh.");
        }
        if (acmi && acmi->scaled())
        {
            if (mutableMesh->m != &m || mutableMesh->g != &g || mutableMesh->patches != &fvp)
            {
                throw std::runtime_error(
                    "brae interFoam -device: MutableMesh names different objects from the mesh, geometry "
                    "and patches the fields were built against; the cyclicACMI rescale would move a copy.");
            }
            if (dyn)
            {
                throw std::runtime_error(
                    "brae interFoam -device: the case scales a cyclicACMI interface AND moves its mesh. "
                    "OpenFOAM then re-runs the AMI and rescales the mesh flux in "
                    "cyclicACMIFvPatch::movePoints; that is not ported.");
            }
            // WHERE IN THE STEP the rescale lands is part of the answer (cyclic_acmi_cpp.cuh): after
            // alphaEqn.H forms phic and before the pre-solve. That point is gated for the pre-solving
            // path with no isotropic or shear compression and one alpha sub-cycle; each of the others
            // moves OpenFOAM's first interpolation across the pair, and none is gated on either arm.
            if (!f.alphaCtl.MULESCorr || f.alphaCtl.icAlpha != scalar(0) || f.alphaCtl.scAlpha != scalar(0)
             || f.alphaCtl.nAlphaSubCycles != 1)
            {
                throw std::runtime_error(
                    "brae interFoam -device: the case scales a cyclicACMI interface with time, and the "
                    "step's rescale point is ported for `MULESCorr yes`, icAlpha 0, scAlpha 0 and "
                    "nAlphaSubCycles 1 only; this case sets MULESCorr "
                    + std::string(f.alphaCtl.MULESCorr ? "yes" : "no") + ", icAlpha "
                    + std::to_string((double)f.alphaCtl.icAlpha) + ", scAlpha "
                    + std::to_string((double)f.alphaCtl.scAlpha) + ", nAlphaSubCycles "
                    + std::to_string((long)f.alphaCtl.nAlphaSubCycles) + ".");
            }
        }
    }
    if (dyn)
    {
        // THIS LOOP MOVES A MESH, and it agrees with the host arm when both run the SAME linear
        // solver: sloshingTank2D, one step, every solve pinned at 1e-14 --
        //
        //     same solver (PCG+DIC on both):  p_rgh 1.2107e-08 of 5.2780e+06, phi 3.4e-12, |U| 3.2e-12
        //     end to end, shipped binary:     host max|U| 10.32, div(phi) 4.814e-11
        //                                     device       10.32,            4.278e-11
        //
        // The case's own GAMG SOLVER runs here: the hierarchy is the mesh's, shared with the motion
        // solve and with pcorr, and it is rebuilt on every move -- OpenFOAM's GAMGAgglomeration is a
        // MeshObject whose movePoints sets requireUpdate_ and whose next New builds it again
        // (GAMGAgglomeration.C:311-330, :498-516). The smoother is checked below, where a static-mesh
        // case's is.
        //
        // The GAMG PRECONDITIONER runs here as well (devicePcgGamgSolve). It was refused on a moving
        // mesh while this loop substituted Jacobi-BiCGStab for it, because the substitute did not
        // reach the tolerance it was given: measured on sloshingTank2D, p_rgh 2.5406e+05 of
        // 5.2780e+06 against the host, worst |div(phi)| 3.274e-01 against 9.173e-07. With the
        // preconditioner itself there is nothing left to substitute.

        // A COUPLED PAIR ON A MOVING MESH is not ported: buildDeviceCyclic lays the interface out from
        // the geometry, and every hook in this loop holds a pointer into that layout, so rebuilding it
        // mid-run would leave them addressing the old one. Refused by name rather than run on a pair
        // whose geometry has moved out from under it.
        // ...A cyclicAMI PAIR IS CARRIED NOW: the layout is the pair's faces and owner cells, which a
        // move keeps, and refreshDeviceCyclicAfterMove rewrites the geometry and the stencil into the
        // same DeviceBuffer objects. A plain cyclic or a cyclicACMI under a move is still refused: its
        // rebuild goes through a different branch of buildCyclicInterfaces and nothing has gated it.
        for (const FvPatch& q : fvp)
        {
            if (q.coupled && q.type != "cyclicAMI")
            {
                throw std::runtime_error(
                    "brae interFoam -device: the case moves its mesh AND carries the coupled patch `"
                    + q.name + "`. The pair's device interface is built from the geometry once and the "
                    "step's hooks hold pointers into it; this loop does not rebuild it after a move. "
                    "Run without -device.");
            }
        }
        // A BODY THE FLUID MOVES (rigidBodyMeshMotion). The motion is a host stage on either arm, and it
        // takes the pressure and the shear on the body's patches from InterFields' own arrays AS THEY
        // STAND when the mesh is moved (the `forces` object looks the fields up, rigidBodyMeshMotion.C:
        // 299-307). This loop's hooks keep p_rgh (cells and patches, after every pressure solve), rho's
        // patch values and the mixture's nu on the host; what they do NOT keep is the closure's nut,
        // which lives in device buffers, and U's cells after the last corrector. Both are brought down
        // right before the mesh update -- see the stage.
        // kEpsilon UNDER CrankNicolson ON A MOVING MESH: the scheme's moving branch weights ddt0 by V0 and
        // V00 (CrankNicolsonDdtScheme.C:862-893). The host closure carries it (RAS/floatingObject); the
        // device kEpsilon carries the Euler form alone and would stop at its first call, so the case is
        // named here, before the first step.
        // ...CARRIED NOW: deviceCnFvmDdt takes V0 and V00 and the closure hands them on
        // (KEpsilonInput::V00). BRAE_CONTROL_DEVICE_CN_CLOSURE_REFUSED=1 puts the refusal back.
        if (f.turbulence.on && f.turbulence.model == cpu::interFoam::InterRasModel::KEpsilon
            && f.ddtU == DdtScheme::CrankNicolson
            && std::getenv("BRAE_CONTROL_DEVICE_CN_CLOSURE_REFUSED") != nullptr)
        {
            throw std::runtime_error(
                "brae interFoam -device: the case moves its mesh under CrankNicolson with a kEpsilon closure. "
                "CrankNicolson's fvm::ddt on a moving mesh is the scheme's moving branch (V0 and V00 weights), "
                "which the device kEpsilon does not carry. Run without -device.");
        }
        if (!mutableMesh || !mutableMesh->m || !mutableMesh->g || !mutableMesh->patches)
        {
            throw std::runtime_error(
                "brae interFoam -device: the case moves its mesh (" + dyn->motionType() + ") and the "
                "caller handed the driver a mesh it may not move. Pass the same mesh, geometry and "
                "patches through MutableMesh; the fields hold references to those patches and must "
                "see every move.");
        }
        if (mutableMesh->m != &m || mutableMesh->g != &g || mutableMesh->patches != &fvp)
        {
            throw std::runtime_error(
                "brae interFoam -device: MutableMesh names different objects from the mesh, geometry "
                "and patches the fields were built against. Moving a copy would leave every field on "
                "the old mesh.");
        }
        // WHAT IS NOT PORTED YET, refused by name rather than run on a stale interface. A moving AMI
        // has to re-run the overlap and re-upload it (the legacy simpleFoam driver does both in
        // DeviceSimpleSolver::moveMesh); this loop refreshes the mesh geometry and the pair, not an
        // AMI's weights.
        for (const FvPatch& q : fvp)
        {
            if (q.type == "cyclicACMI")
            {
                throw std::runtime_error(
                    "brae interFoam -device: the case moves its mesh AND carries the patch `" + q.name
                    + "` of type `" + q.type + "`. A moving AMI's weights are a function of the moved "
                      "geometry and this loop does not recompute them; it would interpolate across "
                      "faces that have moved away. Run without -device.");
            }
        }
        dyn->attach(*mutableMesh->m, *mutableMesh->g, *mutableMesh->patches);
        // OpenFOAM writes the sixDoF solver's motionScale at the solver's construction; the blend exists from here
        if (writer && dyn->sixDoF())
        {
            writer->writeMotionScale(*dyn->sixDoF());
        }
    }
    // THE NON-ORTHOGONAL CORRECTION IS ON THE DEVICE NOW, module by module and each transcribed from the
    // host: the pressure laplacian's loop and its face-flux correction (device_inter_pressure_step.cu),
    // the viscous laplacian (the shared assembler, handed the case's flags in device_inter_step.cu), the
    // three snGrads above, CorrectPhi's pcorr (host operators, cpc.correctedLaplacian) and the closure's
    // k and epsilon (DeviceInterTurbulence). Gated end to end on laminar/damBreak `sheared`.
    // A CASE THAT NEEDS A PRESSURE REFERENCE RUNS ON THE DEVICE: setReference pins the cell at its
    // CURRENT p_rgh (pEqn.H:47), the level shift of p rebuilds p_rgh from it (pEqn.H:74-83), and
    // adjustPhi (pEqn.H:21-26) is the pressure step's adjustPhi hook -- the host's own function, below.
    // It was refused here wherever a U patch could leave adjustPhi something to weigh -- damBreak with a
    // fixedFluxPressure atmosphere among them, which OpenFOAM itself aborts at step one's third corrector
    // (tests/interfoam_refusals.sh `closed_abort_device`) -- and silently skipped on every other closed
    // case, the balance test OpenFOAM stops on (adjustPhi.C:108) included.
    // NOT CONST: a topology change moves all four, and the branch that takes one re-reads them from the
    // mesh. Ten sites below index device arrays with them, and a cached count is how the host arm's own
    // Courant number came out at half OpenFOAM's (inter_driver_cpp.cu's nCAtStart note).
    label nC = m.nCells(), nIf = m.nInternalFaces();
    label nFaces = static_cast<label>(g.magSf().size());
    label nBf = 0;
    for (const FvPatch& q : fvp) nBf += q.size;

    // nOuterCorrectors IS the loop below now, transcribed from the host's runTimeStep
    // (inter_solve_cpp.cu:111-131). frozenFlow is not: pimple.frozenFlow() makes OpenFOAM `continue`
    // past the momentum, the pressure AND the turbulence corrector, and this loop has no such branch.
    // frozenFlow RUNS on this arm now: DeviceInterStepControls::frozenFlow returns out of
    // deviceInterStep after the alpha equation and the interface properties, and the turbulence
    // corrector below is guarded by the same flag -- the three things OpenFOAM's `continue` skips.

    // ...AND A VELOCITY CONDITION THAT NAMES A FLUX OTHER THAN phi. p_rgh's and alpha's conditions are
    // evaluated on the host, which hands each the flux its `phi` entry names (namedPatchFlux, through
    // pushFlux below) -- U's included, since U's patches are evaluated on the host by the updateUBoundary
    // hook. U's inletOutlet and pressureInletOutletVelocity switches that run ON THE DEVICE read the flux
    // each patch names too: rhoPhi where it says `phi rhoPhi;`, per face (DeviceInterStepControls::
    // uFluxIsRhoPhi). This case was REFUSED at U 2.6e-07 from the host, and the cause was not the switch:
    // namesRhoPhi (below) asked p_rgh and alpha only, so with U ALONE naming rhoPhi the host's rhoPhi was
    // never refreshed from the device and the host-evaluated U read the run's starting mass flux.
    // MEASURED on tests/interfoam_dambreak_vs_openfoam.sh `rhophiU`: device U 8.5e-12 from OpenFOAM, and
    // 4.8e-05 with U left out of namesRhoPhi. Any other name is refused by name.
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        const std::string& name = f.U.boundary[pi]->fluxName();
        if (name == "phi" || name == "rhoPhi") continue;
        throw std::runtime_error(
            "brae interFoam (device): U's patch `" + fvp[pi].name + "` names the flux `" + name
            + "` in its `phi` entry; the device loop's velocity switches read phi or rhoPhi.");
    }

    // THE MESH'S GAMG HIERARCHY, one for the whole run, as OpenFOAM keeps one GAMGAgglomeration per
    // mesh and every GAMG solve shares it -- the motion solver's, pcorr's and p_rgh's. It is built by
    // the FIRST of them, from ITS entry's nCellsInCoarsestLevel, and a mesh move sends it un-built
    // (dynamic_motion_solver_fv_mesh_cpp.cu, GAMGAgglomeration::movePoints).
    GamgAgglomerationCache meshAgglomeration;

    // initCorrectPhi.H, on the host and before anything is uploaded -- see runInterFoam. A GAMG pcorr
    // SOLVER builds the hierarchy even at rest (the GAMGSolver constructor builds it before the first
    // residual), and OpenFOAM's p_rgh GAMG then reuses that one.
    std::vector<LinearSolveRecord> initPcorrSolves;
    // THE PRESSURE RULE for pcorr: it is solved by the AMG-PCG on the GPU (DevicePcorrSolver), at the start and
    // at every mesh update, unless BRAE_PRESSURE_CASE_SOLVER asks for the case's own -- as every test does
    // one hierarchy build a changed mesh, shared by pcorr's solve and p_rgh's (AmgHierarchyMemo)
    AmgHierarchyMemo amgHierarchyMemo;
    DevicePcorrSolver pcorrSolver;
    pcorrSolver.caseDir = caseDir;
    pcorrSolver.amgMemo = &amgHierarchyMemo;
    // ...and a solve it leaves short across a non-conforming AMI redone in Jacobi-BiCGStab (the rule above), the
    // conformity the patches' at each solve
    pcorrSolver.nonConformingAmi = nonConformingAmi;
    pcorrSolver.reassess = amiPair && amiRuleOn && !amiConformityOnce;
    // a mesh that moves and does not refine keeps its topology, so pcorr's hierarchy is built once: the case
    // for its smoothed-aggregation hierarchy (DevicePcorrSolver::fixedTopology)
    pcorrSolver.fixedTopology = dyn != nullptr && !(f.amr && f.amr->active);
    auto withDevicePcorr = [&](CorrectPhiControls c)
    {
        if (std::getenv("BRAE_PRESSURE_CASE_SOLVER") == nullptr)
        {
            c.amgPcgSolve = [&pcorrSolver](
                const std::string& asked,
                const FvScalarMatrix& M,
                std::vector<scalar>& psi,
                const PrimitiveMesh& mesh,
                const FvGeometry& geo,
                const std::vector<FvPatch>& patches,
                scalar tol,
                scalar relTol,
                int maxIter,
                int minIter,
                SolverPerformance& perf)
            {
                return pcorrSolver.solve(asked, M, psi, mesh, geo, patches, tol, relTol, maxIter, minIter, perf);
            };
            // ...and the whole pass where there is one pass: the system assembled on the GPU too
            // (DevicePcorrSolver::correct). BRAE_CONTROL_PCORR_ASSEMBLY_HOST=1 leaves the host to assemble it
            // and upload it, as before.
            static const bool assemblyHost = std::getenv("BRAE_CONTROL_PCORR_ASSEMBLY_HOST") != nullptr;
            if (!assemblyHost)
            {
                c.devicePass = [&pcorrSolver, &deviceGeometry](
                    const std::string& asked,
                    const SurfaceScalarField& rAUf,
                    SurfaceScalarField& phi,
                    const GeometricField<scalar>& pcorr,
                    bool needReference,
                    bool nonOrthDeltaCoeffs,
                    const PrimitiveMesh& mesh,
                    const FvGeometry& geo,
                    const std::vector<FvPatch>& patches,
                    scalar tol,
                    scalar relTol,
                    int maxIter,
                    int minIter,
                    SolverPerformance& perf,
                    const FvScalarMatrix* hostMatrix)
                {
                    const bool taken = pcorrSolver.correct(
                        asked,
                        rAUf,
                        phi,
                        pcorr,
                        needReference,
                        nonOrthDeltaCoeffs,
                        mesh,
                        geo,
                        patches,
                        &deviceGeometry,
                        tol,
                        relTol,
                        maxIter,
                        minIter,
                        perf,
                        hostMatrix);
                    static bool said = false;
                    if (taken && !said)
                    {
                        said = true;
                        std::printf("  pcorr: its equation is assembled on the GPU and its flux taken from phi "
                                    "there; BRAE_CONTROL_PCORR_ASSEMBLY_HOST=1 assembles it on the host\n");
                    }
                    return taken;
                };
            }
        }
        return c;
    };
    {
        // the same controls the host driver and the mesh update take, grad(pcorr)'s entry included
        const CorrectPhiControls cpc = withDevicePcorr(correctPhiControlsOf(f, meshAgglomeration));
        const SurfaceScalarField one = unitFaceField(m, fvp);
        // initCorrectPhi.H's rAUf: `fvc::interpolate(rAU())` under `correctPhi` (correctPhi.H:6) and a
        // literal 1 only in the `else` branch (initCorrectPhi.H:28). See the host loop for the
        // measurement -- a restart's rAU is the file's, and passing 1 there is 2.5e-04 of p_rgh.
        const SurfaceScalarField rAUfStart = f.correctPhi ? fvc::interpolate(f.rAU, m, g, fvp) : one;
        CorrectPhiInput cin;
        cin.rAUf = &rAUfStart;
        // a restart's meshPhi makes the mesh moving from the start: see startMeshPhi
        SurfaceScalarField startPhiMesh;
        cin.meshChanging = startMeshPhi(f, dyn, startDir, m, g, fvp, startPhiMesh);
        if (cin.meshChanging)
        {
            cin.meshPhi = &startPhiMesh;
        }
        cin.rhoPhi = &f.rhoPhi;
        cin.solveLog = &initPcorrSolves;
        correctPhi(f.U, f.phi, f.p_rgh, cin, cpc, m, g, fvp);
        pushFluxToPatches(f, fvp);
        // ...and continuityErrs.H after it, in both of initCorrectPhi.H's branches (correctPhi.H:11 and
        // initCorrectPhi.H:31): the cumulative error OpenFOAM writes starts with this term, at the
        // deltaT runTime holds before setInitialDeltaT. Without it RAS/waterChannel's 0.3 wrote
        // -0.0023482777840429 where OpenFOAM writes -0.0023482774955524, 2.885e-10 apart -- exactly
        // this line's `global` in OpenFOAM's log.
        if (writer)
        {
            writer->addContinuityError(f.deltaT, fvc::div(f.phi, m, g, fvp), g.V());
        }
        // (a pcorr GAMG with a different nCellsInCoarsestLevel from p_rgh's was refused here while
        // the device built a hierarchy of its own. It shares the run's now, so the first solve's
        // entry decides it and the second entry's number is never read -- which is what OpenFOAM
        // does, and what the `both` profile of tests/interfoam_gamg_vs_openfoam.sh holds.)
    }

    DeviceMesh dm = buildDeviceMesh(m, g, fvp);
    // how many times dm's GEOMETRY has been made: a build or a refresh after a move. What a cache of
    // geometry-derived boundary arrays keys on where it leaves the empty patches' faces out of its own key
    // (the momentum hook's device boundary).
    unsigned long long meshGeometryEpoch = 1;
    // THE MOTION SOLVER'S EQUATION ON THE GPU: the interior of displacementLaplacian's laplacian -- the face
    // coefficients and the diagonal, grad(cellDisplacement), the non-orthogonal correction and its per-cell sum
    // -- is assembled on the device mesh, each cell folding its faces in the host's order and every fused
    // product the host's (deviceDisplacementAssembly), bit for bit. The geometry it reads is dm's, which this
    // loop refreshes from the host's after every move, so it is the mesh the host assembly would read. The
    // patches' coefficients and the solve stay with the motion solver: cellDisplacement keeps the case's own
    // solver. MEASURED on waveMakerPiston refined to 896,000 cells: the host's matrix, gradient and correction
    // are 94 ms a step, the device's 5.3. BRAE_CONTROL_MOTION_ASSEMBLY_HOST=1 assembles on the host -- the
    // identity gate's other arm. Taken back with the wave runner when this loop ends.
    DeviceDisplacementAssembly motionAssembly;
    bool motionAssemblySaid = false;
    if (dyn && dyn->hasDisplacementSolver() && std::getenv("BRAE_CONTROL_MOTION_ASSEMBLY_HOST") == nullptr)
    {
        dyn->setDisplacementAssemblyRunner(
            [&dm, &motionAssembly, &motionAssemblySaid](
                const std::vector<FvPatch>& patches,
                const std::vector<scalar>& gamma,
                const std::vector<vector>& D,
                const std::vector<std::vector<vector>>& boundary,
                std::vector<scalar>& upper,
                std::vector<scalar>& diag,
                std::vector<vector>& corr)
            {
                if (!motionAssemblySaid)
                {
                    motionAssemblySaid = true;
                    std::printf("  mesh motion: the displacement equation's interior is assembled on the GPU in "
                                "the host's order; BRAE_CONTROL_MOTION_ASSEMBLY_HOST=1 assembles it on the host\n");
                }
                deviceDisplacementAssembly(dm, patches, gamma, D, boundary, motionAssembly, upper, diag, corr);
            });
    }

    // the masks the device needs that the mesh does not carry. IN A LAMBDA because a topology change
    // re-runs it: they are per boundary FACE, and hexRef8 splits boundary faces within their patch.
    std::vector<int> aFixes, aFlag, takeU, uFixes, uNamesRhoPhi;
    const auto buildBoundaryMasks = [&]()
    {
        aFixes.clear(); aFlag.clear(); takeU.clear(); uFixes.clear(); uNamesRhoPhi.clear();
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            // EVERY DEVICE BOUNDARY ARRAY IS [non-coupled patches, in patch order] (device_mesh.cuh:41-44).
            // A loop over all of fvp here makes the mask longer than the device's boundary-face count and
            // shifts every patch after the pair onto the wrong faces.
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const int fx = f.alpha1.boundary[pi]->fixesValue() ? 1 : 0;
            const int fl = (fvp[pi].type == "empty") ? 1 : ((fvp[pi].type == "wedge") ? 2 : 0);
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                aFixes.push_back(fx);
                aFlag.push_back(fl);
                // constrainHbyA.C:56-67: U's value where U is not assignable, but HbyA's own on a
                // fixedFluxExtrapolatedPressure p_rgh patch
                takeU.push_back(constrainHbyATakesU(*f.U.boundary[pi], *f.p_rgh.boundary[pi]) ? 1 : 0);
                uFixes.push_back(f.U.boundary[pi]->fixesValue() ? 1 : 0);
                uNamesRhoPhi.push_back(f.U.boundary[pi]->fluxName() == "rhoPhi" ? 1 : 0);
            }
        }
    };
    buildBoundaryMasks();
    DeviceBuffer<int> dAFixes(aFixes), dAFlag(aFlag), dTakeU(takeU), dUFixes(uFixes), dUNamesRhoPhi(uNamesRhoPhi);
    // ...and whether any U patch names rhoPhi at all, which is what selects the named switch flux
    const bool uNamesRhoPhiAny =
        std::find(uNamesRhoPhi.begin(), uNamesRhoPhi.end(), 1) != uNamesRhoPhi.end();
    // the flux U's switches read at the two driver-level sites, from the HOST fields: the named one per
    // patch, as the step builds it on the device (DeviceInterStepControls::uFluxIsRhoPhi). phi's own
    // device array is passed through untouched when no patch names rhoPhi.
    const auto uSwitchFlux = [&](const DeviceBuffer<scalar>& phiB) -> DeviceBuffer<scalar>
    {
        std::vector<scalar> v;
        if (!uNamesRhoPhiAny || f.rhoPhi.boundary.size() != fvp.size())
        {
            phiB.copyTo(v);
            return DeviceBuffer<scalar>(v);
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::vector<scalar>& src = (f.U.boundary[pi]->fluxName() == "rhoPhi")
                                           ? f.rhoPhi.boundary[pi] : f.phi.boundary[pi];
            v.insert(v.end(), src.begin(), src.end());
        }
        return DeviceBuffer<scalar>(v);
    };
    // ...and one of them is NOT a property of the patch but of the face and the instant. alpha's
    // variableHeightFlowRate is a MIXED condition whose rebuild() sets valueFraction to 1 on an INFLOW
    // face and 0 on the rest (fv_patch_field.cuh: `if (!(phi < -SMALL)) continue`), so a mask taken once
    // from fixesValue() answers per patch a question OpenFOAM asks per face per update, and MULES limits
    // with it. Refreshed wherever alpha's boundary is re-evaluated, from the patch's OWN valueFraction,
    // and left alone for every other condition.
    // ...BUT THAT IS NOT THE QUESTION MULES ASKS. MULESTemplates.C:337 tests `psiPf.fixesValue()`, a property of
    // the PATCH, and mixedFvPatchField::fixesValue() is `return true` (mixedFvPatchField.H:197) whatever the
    // valueFraction -- so every face of a variableHeightFlowRate patch joins the extrema, the outflow ones
    // included, as the host's mules_cpp.cu has them. The per-face mask dropped the outflow faces. MEASURED on
    // RAS/electrostaticDeposition, two steps, device against OpenFOAM: U 1.7e-05 with the per-face mask, where
    // OpenFOAM against itself at one more digit of tolerance moves 2.8e-06 and the host arm reads 1.8e-07.
    // BRAE_CONTROL_DEVICE_ALPHA_FIXES_PER_FACE=1 puts the per-face mask back -- the gate's control.
    bool hasPerFaceAlphaFixes = false;
    if (std::getenv("BRAE_CONTROL_DEVICE_ALPHA_FIXES_PER_FACE") != nullptr)
    {
        std::printf("  *** CONTROL MODE: alpha's fixesValue mask on a variableHeightFlowRate patch is taken per face. "
                    "This run is deliberately wrong. ***\n");
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.alpha1.boundary[pi]->isVariableHeightFlowRate()) hasPerFaceAlphaFixes = true;
        }
    }
    auto refreshAlphaFixes = [&]()
    {
        if (!hasPerFaceAlphaFixes) return;
        std::vector<int> fx;
        fx.reserve(aFixes.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::vector<scalar>* vf = f.alpha1.boundary[pi]->isVariableHeightFlowRate()
                                          ? f.alpha1.boundary[pi]->valueFractionPtr() : nullptr;
            const int patchFx = f.alpha1.boundary[pi]->fixesValue() ? 1 : 0;
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                fx.push_back(vf && static_cast<std::size_t>(i) < vf->size()
                             ? ((*vf)[static_cast<std::size_t>(i)] > scalar(0.5) ? 1 : 0)
                             : patchFx);
            }
        }
        dAFixes.copyFrom(fx);
    };

    // THE BOUNDARY FLUX, declared above the hooks because they read it. OpenFOAM's flux-conditional
    // patches look phi up whenever they update; brae's are told, and the device path holds the only
    // current copy. See pushFluxToPatches for what not telling them cost on capillaryRise.
    DeviceBuffer<scalar> dPhiB(flattenPatches(f.phi.boundary, fvp));
    // rhoPhi, which the alpha step writes. Declared HERE because pushFlux reads its boundary: a
    // condition may name `phi rhoPhi;` (three tutorials' totalPressure top does), and the device holds
    // the only current copy. Empty until the first alpha step, when the host's -- built at rest by
    // buildInterFields -- is the field.
    DeviceBuffer<scalar> dRpI, dRpB;
    // localEuler's per-cell rDeltaT, uploaded each step from the host setRDeltaT, and ddtCorr's face field
    // interpolate(rDeltaT) beside it; empty otherwise
    DeviceBuffer<scalar> dRDeltaT, dRDeltaTfI, dRDeltaTfB;
    // fvSolution's cached grad(U) on this loop -- see DeviceGradUCache
    DeviceGradUCache dGradUCache;
    // ...U's among them. U's patches are EVALUATED on the host too (the updateUBoundary hook), told their
    // flux by pushFlux -- and with U the only one naming rhoPhi, this used to leave the host's rhoPhi at the
    // value it started the run with: MEASURED on laminar/damBreak with U alone naming it, device U 2.6e-07
    // from the host, which the refusal of this case recorded and attributed to the device's switch.
    bool namesRhoPhi = false;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (f.p_rgh.boundary[pi]->fluxName() == "rhoPhi" || f.alpha1.boundary[pi]->fluxName() == "rhoPhi"
         || f.U.boundary[pi]->fluxName() == "rhoPhi")
        {
            namesRhoPhi = true;
        }
    }
    // EVERY PATCH'S FACES COME DOWN, AN EMPTY ONE'S TOO, and into a fresh vector. Two cheaper forms were TRIED
    // 2026-10-05 and are NOT TAKEN -- pushFlux runs this seven times a step, and on a 2-D mesh the array is mostly
    // the empty patches' faces (320,000 of laminar/waves/streamFunction's 324,160; 0.7 + 0.6 ms a step in the
    // alpha and U hooks):
    //   * leaving an empty patch's list as it stands (the two rows 0.7 + 0.6 -> 0.1 + 0.0 ms). NOT EXACT. Those
    //     lists ARE read -- fvm::div's boundary coefficients under MULESCorr, the host closure, a dynamic mesh's
    //     next update: with NaN written into them alpha, p and U were NaN on RAS/damBreakPorousBaffle and on
    //     laminar/waves/waveMakerPiston -- and the device does not hold zeros there: -8.0e-42 on the wave maker's
    //     `front` (the mesh flux's rounding), 4.2e-37 on laminar/capillaryRise's with its empty patch put first.
    //     A list that is left is neither unread nor equal. What would make it so is no reader taking an empty
    //     face at all, as OpenFOAM has none: a change of every such reader, held to OpenFOAM, not a copy saved.
    //   * a vector kept between calls in place of the fresh one (exact, the same bytes): 0.8 + 0.6 -> 0.6 + 0.5
    //     ms in the two rows, the step 37.2-37.3 -> 36.6-37.2 over three pairs -- inside the step's own spread.
    //
    // THE FLUX PUSH BRINGS DOWN THE PATCHES THAT ARE NOT `empty`, RUN BY RUN (2026-10-06), which is the first of
    // the two forms above made exact: the three readers of an empty patch's list are given what they read.
    //   * alpha's divCoeffs hook takes the flux of every face from the DEVICE (H.alpha.divCoeffs), not from the
    //     host's copy;
    //   * the host closure and a dynamic mesh's update are handed a WHOLE push (the two calls say so), as is the
    //     end-of-run report.
    // An empty patch's host list is then whatever the last whole push left, and nothing reads it: held by
    // BRAE_CONTROL_FLUX_EMPTY_POISON=1, which writes NaN into those lists after every push by runs
    // (tests/interfoam_write/identity/flux_empty_by_runs.sh; a census of the 42 tutorials with it).
    //   BRAE_CONTROL_FLUX_EMPTY_FROM_HOST=1: every push whole, as before
    //   BRAE_CONTROL_FLUX_DIVCOEFFS_FROM_HOST_COPY=1: a gate's CONTROL, deliberately wrong -- divCoeffs takes
    //     the host's copy while the pushes go by runs
    //   BRAE_CONTROL_FLUX_DYNAMIC_PUSH_BY_RUNS=1: another -- a dynamic mesh's push goes by runs too
    static const bool fluxEmptyFromHost = std::getenv("BRAE_CONTROL_FLUX_EMPTY_FROM_HOST") != nullptr;
    static const bool fluxEmptyPoison = std::getenv("BRAE_CONTROL_FLUX_EMPTY_POISON") != nullptr;
    static const bool fluxDivFromHostCopy = std::getenv("BRAE_CONTROL_FLUX_DIVCOEFFS_FROM_HOST_COPY") != nullptr;
    static const bool fluxDynamicByRuns = std::getenv("BRAE_CONTROL_FLUX_DYNAMIC_PUSH_BY_RUNS") != nullptr;
    if (fluxDivFromHostCopy || fluxDynamicByRuns)
    {
        std::printf("  *** CONTROL MODE: a reader of an empty patch's flux takes the host's stale copy (%s). This run "
                    "is deliberately wrong. ***\n", fluxDivFromHostCopy ? "alpha's divCoeffs" : "a dynamic mesh");
    }
    auto unflatten = [&](
        const DeviceBuffer<scalar>& d,
        std::vector<std::vector<scalar>>& out,
        bool whole = true,
        bool poisonEmpty = false)
    {
        out.resize(fvp.size());
        if (!whole)
        {
            // one blocking copy a run of neighbouring patches that are not empty (a copy costs its call, not
            // its bytes: pressureHostRuns' rule), sliced into the patches' own lists
            std::size_t at = 0;
            std::size_t runAt = 0;
            std::vector<std::size_t> runPatches;
            std::vector<scalar> run;
            const auto flush = [&]()
            {
                std::size_t n = 0;
                for (const std::size_t pi : runPatches)
                {
                    n += static_cast<std::size_t>(fvp[pi].size);
                }
                if (n == 0) return;
                run.resize(n);
                cudaCheck(cudaMemcpy(run.data(), d.data() + runAt, n*sizeof(scalar), cudaMemcpyDeviceToHost),
                          "the flux's patches, a run");
                std::size_t off = 0;
                for (const std::size_t pi : runPatches)
                {
                    const std::size_t np = static_cast<std::size_t>(fvp[pi].size);
                    out[pi].assign(run.begin() + off, run.begin() + off + np);
                    off += np;
                }
                runPatches.clear();
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (fvp[pi].type == "empty")
                {
                    flush();
                    // sized, and otherwise as it stands: no reader takes it (the poison says so)
                    if (out[pi].size() != n || poisonEmpty)
                    {
                        out[pi].assign(n, poisonEmpty ? std::numeric_limits<scalar>::quiet_NaN() : scalar(0));
                    }
                }
                else if (n > 0)
                {
                    if (runPatches.empty())
                    {
                        runAt = at;
                    }
                    runPatches.push_back(pi);
                }
                at += n;
            }
            flush();
            return;
        }
        std::vector<scalar> flat;
        d.copyTo(flat);
        // ...and a coupled patch is NOT in the array, so its entry keeps whatever the host holds and
        // the offset does not advance over it. Walking every patch here reads the faces of the next
        // patch and runs off the end at the last.
        std::size_t off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            out[pi].assign(flat.begin() + off, flat.begin() + off + n);
            off += n;
        }
    };
    auto pushFlux = [&](
        bool uCoefficientsKept = false,
        bool whole = false)
    {
        const bool everyFace = whole || fluxEmptyFromHost;
        static bool saidRuns = false;
        if (!saidRuns)
        {
            saidRuns = true;
            std::printf(fluxEmptyFromHost
                ? "  flux push%s: every boundary face comes down to the host (BRAE_CONTROL_FLUX_EMPTY_FROM_HOST)\n"
                : "  flux push%s: the patches that are not empty come down to the host, run by run; "
                  "BRAE_CONTROL_FLUX_EMPTY_FROM_HOST=1 brings every face\n",
                (fluxEmptyPoison && !fluxEmptyFromHost) ? " [an empty patch's host list POISONED with NaN]" : "");
        }
        unflatten(dPhiB, f.phi.boundary, everyFace, fluxEmptyPoison);
        // ...and the PAIR's own faces, which that array does not carry. Without this a
        // porousBafflePressure computes its jump from a flux that is still zero: measured on the
        // gate's `jump` profile, max|jump| 0 at every assembly and the device running the
        // plain-cyclic answer (alpha 4.9e-02 from the host, exactly the control's distance).
        if (cycPhiForHost && !cyclics.empty())
        {
            std::vector<scalar> pif;
            cycPhiForHost->copyTo(pif);
            std::size_t off = 0;
            for (const CyclicInterface& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t n = c.faceCells.size();
                if (pi < f.phi.boundary.size() && off + n <= pif.size())
                {
                    f.phi.boundary[pi].assign(pif.begin() + off, pif.begin() + off + n);
                }
                off += n;
            }
        }
        if (namesRhoPhi && dRpB.size() == dPhiB.size())
        {
            unflatten(dRpB, f.rhoPhi.boundary, everyFace, fluxEmptyPoison);
        }
        pushFluxToPatches(f, fvp, uCoefficientsKept);
    };

    // U's FLUX-CONDITIONAL PATCHES ON A MOVING MESH, told the ABSOLUTE flux the pressure step handed back
    // before it made phi relative (C.phiAbsBndOut). No-op on a mesh that does not move, where the two are
    // one flux, and for a condition that names rhoPhi. BRAE_CONTROL_DEVICE_U_PATCH_RELATIVE=1 leaves them on
    // the relative flux -- the gate's control.
    DeviceBuffer<scalar>* phiAbsBndForU = nullptr;
    const bool uPatchRelativeControl = std::getenv("BRAE_CONTROL_DEVICE_U_PATCH_RELATIVE") != nullptr;
    if (uPatchRelativeControl)
    {
        std::printf("  *** CONTROL MODE: U's patches read the RELATIVE flux after the pressure corrector on a moving "
                    "mesh. This run is deliberately wrong. ***\n");
    }
    auto tellUAbsoluteFlux = [&](bool uCoefficientsKept)
    {
        if (!phiAbsBndForU || uPatchRelativeControl) return;
        std::vector<scalar> flat;
        phiAbsBndForU->copyTo(flat);
        std::size_t off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (off + n > flat.size()) return;
            // the same patches pushFluxToPatches tells: a still-updated() patch keeps the flux its assembly
            // read unless its updateCoeffs evaluates. MEASURED on the permeable tube mixer (no predictor),
            // telling every patch here: device U 2.8e-03 from OpenFOAM, 4.1e-11 with this test.
            const bool tellU = !uCoefficientsKept || f.U.boundary[pi]->updateCoeffsEvaluates();
            if (tellU && f.U.boundary[pi]->fluxName() != "rhoPhi")
            {
                f.U.boundary[pi]->updateFromFlux(std::vector<scalar>(flat.begin() + off, flat.begin() + off + n));
            }
            off += n;
        }
    };

    // THE WAVE CONDITIONS' CLOCK: OpenFOAM's time and time index for the step being taken, which the
    // hooks need and the loop below sets before each step. See inter_waves_cpp.cuh.
    scalar stepTime = 0;
    scalar stepDeltaT = 0;
    label stepIndex = 0;
    // the device pool's counters as the time loop starts (set at the first step; reported at the end)
    double poolSecondsAtLoop = 0;
    std::size_t poolMallocsAtLoop = 0;
    std::size_t poolBytesAtLoop = 0;
    std::size_t poolHeldAtLoop = 0;
    bool poolAtLoopSet = false;

    // TURBULENCE. The closure is the device's (device_inter_turbulence.cuh). BRAE_INTER_HOST_CLOSURE=1
    // puts the HOST reference in its place inside the same device loop -- the mixed build the closure
    // was wired against, kept because it is the one comparison that says whether a disagreement is the
    // closure's or the loop's. It is a gate's instrument, not a mode, and it says so every run.
    const bool hostClosure = f.turbulence.on && std::getenv("BRAE_INTER_HOST_CLOSURE") != nullptr;
    const bool deviceClosure = f.turbulence.on && !hostClosure;
    if (hostClosure)
    {
        std::printf("  *** BRAE_INTER_HOST_CLOSURE: the device loop is running the HOST kEpsilon. ***\n");
    }
    // (an inletOutlet nut runs on this loop now: deviceCorrectInterTurbulence evaluates it against the
    // flux after the closure, where the host closure does. Gated on RAS/damBreak `nutAtmosphere`.)
    DeviceInterTurbulence dTurb = deviceClosure
        ? buildDeviceInterTurbulence(f.turbulence, f.U, m, g, fvp)
        : DeviceInterTurbulence();
    // what the closure reads after the step, kept by the interfaceForces hook: rho's patch values as
    // the device step blended them, and the mixture's nu on cells and patches
    std::vector<std::vector<scalar>> stepRhoBnd;
    DeviceBuffer<scalar> dStepRhoBnd, dStepNu, dStepNuBnd;

    // THE BOUNDARY NORMAL the alpha hooks hand the device: calculateK's boundary half alone where that
    // reproduces it (interfaceProps::calculateNHatBoundary), the whole calculateK otherwise. MEASURED on
    // RAS/DTCHull (845,536 cells): calculateK 37 ms a call and four calls a step, for a boundary normal; with
    // this the alpha step is 112 ms a step against 310, every written file byte-identical. NOT ALWAYS TO THE
    // BIT: on capillaryRise (contact angle, 8000 cells) the boundary cells' gradient differs from the full
    // pass's by one ulp in a few cells -- the compiler fuses the multiply-adds of the two loops differently on
    // this aarch64 build -- and the written fields by 2.3e-16 at most.
    // The stencil is the mesh's addressing's, rebuilt when buildDeviceMesh stamps a new addressingId.
    // BRAE_CONTROL_NHAT_FULL=1 takes the whole calculateK every time -- the identity check's other arm.
    interfaceProps::NHatBoundaryStencil nHatStencil;
    unsigned long long nHatStencilId = 0;
    bool nHatStencilBuilt = false;
    const bool nHatFull = std::getenv("BRAE_CONTROL_NHAT_FULL") != nullptr;
    // ...and its first half, each boundary cell's internal-face sum, on the GPU from the hook's own device alpha
    // (nHatStencilInternalKernel), the host taking it from there. BRAE_CONTROL_NHAT_HOST_GRADIENT=1 forms it on
    // the host -- the identity check's other arm.
    const bool nHatHostGradient = std::getenv("BRAE_CONTROL_NHAT_HOST_GRADIENT") != nullptr;
    // BRAE_CONTROL_NHAT_DEVICE_OWNER_ONLY=1 drops the neighbour side's terms in the kernel -- the identity
    // check's control, which has to show the comparison sees the GPU half
    const bool nHatOwnerOnly = std::getenv("BRAE_CONTROL_NHAT_DEVICE_OWNER_ONLY") != nullptr;
    // AN `empty` PATCH IS LEFT OUT of the stencil and takes zeros (NHatBoundaryStencil::skipEmpty): OpenFOAM has
    // no faces there, and what reads the boundary normal on the device skips them or multiplies them by a zero
    // flux. On a 2-D mesh the stencil was every cell. BRAE_CONTROL_NHAT_EMPTY_CELLS=1 keeps them in, as before
    // -- the identity gate's other arm.
    const bool nHatEmptyCells = std::getenv("BRAE_CONTROL_NHAT_EMPTY_CELLS") != nullptr;
    DeviceBuffer<label> dStCells;
    DeviceBuffer<label> dStStart;
    DeviceBuffer<label> dStFaces;
    // the three components in one buffer, so they come down in ONE copy: three blocking copies were 1.5 ms a
    // call, most of it each copy's wait (RAS/DTCHull)
    DeviceBuffer<scalar> dStAcc;
    auto nHatStencilCurrent = [&]()
    {
        if (nHatFull || (nHatStencilBuilt && nHatStencilId == dm.addressingId)) return;
        nHatStencil = interfaceProps::nHatBoundaryStencil(m, fvp, !nHatEmptyCells);
        nHatStencilId = dm.addressingId;
        nHatStencilBuilt = true;
        dStCells.copyFrom(nHatStencil.cells);
        dStStart.copyFrom(nHatStencil.start);
        dStFaces.copyFrom(nHatStencil.faces);
    };
    auto boundaryNHat = [&](SurfaceScalarField& nHb, const DeviceBuffer<scalar>& aDev)
    {
        // a moving contact angle's U and time for this pass: the host's U is the last corrector's (each U hook brings
        // it down), and the alpha hooks run inside a step, on its clock
        tellContactAngles(f, fvp, stepTime);
        nHatStencilCurrent();
        if (!nHatFull && interfaceProps::nHatBoundaryOnlyApplies(f.interface, false, nHatStencil))
        {
            static bool announced = false;
            if (!announced)
            {
                announced = true;
                std::printf("  nHat: the alpha hooks take the boundary normal from the boundary's own cells%s "
                            "(%zu of %ld); BRAE_CONTROL_NHAT_FULL=1 takes calculateK whole\n",
                            nHatEmptyCells ? "" : ", an empty patch's left out",
                            nHatStencil.cells.size(), (long)m.nCells());
            }
            if (nHatHostGradient)
            {
                interfaceProps::calculateNHatBoundary(f.alpha1, f.interface, m, g, fvp, nHatStencil, nHb);
                return;
            }
            const int nSt = static_cast<int>(nHatStencil.cells.size());
            dStAcc.resize(3*static_cast<std::size_t>(nSt));
            if (nSt > 0)
            {
                nHatStencilInternalKernel<<<(nSt + 255)/256, 256>>>(
                    nSt,
                    dStCells.data(),
                    dStStart.data(),
                    dStFaces.data(),
                    dm.owner.data(),
                    dm.nei.data(),
                    dm.w.data(),
                    dm.Sfx.data(),
                    dm.Sfy.data(),
                    dm.Sfz.data(),
                    aDev.data(),
                    nHatOwnerOnly,
                    dStAcc.data(),
                    dStAcc.data() + nSt,
                    dStAcc.data() + 2*static_cast<std::size_t>(nSt));
                cudaCheck(cudaGetLastError(), "nHatStencilInternalKernel");
            }
            std::vector<scalar> a3;
            dStAcc.copyTo(a3);
            std::vector<vector> acc(static_cast<std::size_t>(nSt));
            for (std::size_t k = 0; k < acc.size(); ++k)
            {
                acc[k] = vector{a3[k], a3[k + acc.size()], a3[k + 2*acc.size()]};
            }
            interfaceProps::finishNHatBoundary(f.alpha1, f.interface, g, fvp, nHatStencil, acc, nHb);
            // BRAE_CONTROL_NHAT_BOUNDARY_CHECK=1: calculateK whole as well, and every patch face's normal
            // compared -- the identity check for a mesh whose runs do not reproduce (a coupled pair's products
            // sum atomically), where two runs cannot be compared file for file. BIT FOR BIT where the host formed
            // the gradient (BRAE_CONTROL_NHAT_HOST_GRADIENT=1): the same arithmetic in the same order. Where the
            // kernel formed it, within 6e-7 of the largest normal on the boundary: the kernel's sums and the
            // host's differ in the last bit of a term, which is all there is of the gradient of a uniform alpha,
            // and nHat divides it by deltaN. MEASURED on RAS/mixerVesselAMI over two steps: the widest gap
            // 3.3e-12 of a largest normal 5.3e-05 (6.2e-08 of it); the bound is a decade above. With the patch
            // faces' terms left out the first face caught is 5.0e-09 off, with the neighbour side's 1.8e-09.
            static const bool boundaryCheck = std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr;
            if (boundaryCheck)
            {
                SurfaceScalarField whole;
                std::vector<scalar> Kwhole;
                interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, whole, Kwhole);
                scalar largest = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].type == "empty") continue;
                    for (const scalar v : whole.boundary[pi])
                    {
                        largest = std::max(largest, std::abs(v));
                    }
                }
                const scalar allowed = nHatHostGradient ? scalar(0) : scalar(6e-7)*largest;
                static scalar worst = -1;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].type == "empty") continue;
                    for (std::size_t i = 0; i < whole.boundary[pi].size(); ++i)
                    {
                        const scalar gap = std::abs(nHb.boundary[pi][i] - whole.boundary[pi][i]);
                        if (gap > worst && largest > 0)
                        {
                            worst = gap;
                            std::printf("  nHat boundary check: the widest gap so far %.3e of a largest normal "
                                        "%.3e (patch %s)\n", gap, largest, fvp[pi].name.c_str());
                        }
                        if (gap <= allowed) continue;
                        char buf[320];
                        std::snprintf(buf, sizeof(buf),
                                      "brae interFoam: BRAE_CONTROL_NHAT_BOUNDARY_CHECK: the boundary normal of "
                                      "patch %s, face %zu is %.17g from the boundary's own cells and %.17g from "
                                      "calculateK whole (allowed %.3e).", fvp[pi].name.c_str(), i,
                                      nHb.boundary[pi][i], whole.boundary[pi][i], allowed);
                        throw std::runtime_error(buf);
                    }
                }
            }
            return;
        }
        // NOT A CASE THE GAUSS BOUNDARY-ONLY FORM REPRODUCES: a leastSquares or cellLimited `nHat` (RAS/
        // electrostaticDeposition's `default cellLimited leastSquares 1`, the one shipped tutorial), or a
        // stencil a pair leaves unusable. The hook took calculateK WHOLE there, for a boundary normal: the
        // least-squares fit and its limiter over every cell, the gradient at every face, the internal faces'
        // normal and the curvature. Two forms replace it, each calculateK's patch normal to the bit:
        //   * A LEAST-SQUARES nHat ON A USABLE STENCIL: the fit and the limiter at the patches' face cells
        //     alone (calculateNHatBoundaryOfSubsetGradient) -- they are local to a cell, and the functions
        //     that take the subset are the whole-mesh functions' own loops;
        //   * ANYTHING ELSE: the whole mesh's cell gradient and calculateK's boundary half
        //     (calculateNHatBoundaryOfWholeGradient), without what lies between and after.
        // MEASURED 2026-10-05 on RAS/electrostaticDeposition (54,390 cells, 6,642 patch faces, six calls a
        // step), a call: calculateK whole 3.65 ms; the whole gradient and the boundary half 2.85 (the fit
        // tensor 0.85, the fit 0.73, the limiter 1.22, the boundary half 0.04).
        //   BRAE_CONTROL_NHAT_FULL=1: calculateK whole, as before
        //   BRAE_CONTROL_NHAT_WHOLE_GRADIENT=1: the second form where the first would apply
        //   BRAE_CONTROL_NHAT_BOUNDARY_CHECK=1: calculateK whole as well, and every patch face's normal compared,
        //     bitwise, with a count of the compared normals that were not zero (refused with a contact angle,
        //     whose curvature pass would then be made twice)
        //   BRAE_CONTROL_NHAT_SUBSET_SHORT=1: a gate's CONTROL, deliberately wrong: every other face of the
        //     subset is left out of the first form (one face would do where alpha varies across it, and changes
        //     nothing where it does not: the last face of the list, tried first, passed)
        //   BRAE_CONTROL_NHAT_WHOLE_GRADIENT_STALE=1: another: the second form hands back the normal of its
        //     first call at every later one
        static const bool wholeCheck = std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr;
        static const bool wholeGradient = std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT") != nullptr;
        static const bool wholeStale = std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT_STALE") != nullptr;
        static const bool subsetShort = std::getenv("BRAE_CONTROL_NHAT_SUBSET_SHORT") != nullptr;
        if (nHatFull)
        {
            static bool announcedFull = false;
            if (!announcedFull)
            {
                announcedFull = true;
                std::printf("  nHat: the alpha hooks take calculateK whole (BRAE_CONTROL_NHAT_FULL)\n");
            }
            std::vector<scalar> Kb;
            interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, nHb, Kb);
            return;
        }
        const bool atSubset = !wholeGradient && interfaceProps::nHatBoundaryOfSubsetApplies(f.interface, nHatStencil);
        static int announcedForm = -1;
        if (announcedForm != (atSubset ? 1 : 0))
        {
            announcedForm = atSubset ? 1 : 0;
            if (atSubset)
            {
                std::printf("  nHat: the alpha hooks take the boundary normal from a least-squares gradient at "
                            "the boundary's own cells (%zu of %ld, %zu faces); BRAE_CONTROL_NHAT_WHOLE_GRADIENT=1 "
                            "takes the whole mesh's gradient, BRAE_CONTROL_NHAT_FULL=1 calculateK whole\n",
                            nHatStencil.subset.cells.size(), (long)m.nCells(), nHatStencil.subset.faces.size());
            }
            else
            {
                std::printf("  nHat: the alpha hooks take the boundary normal from the whole mesh's gradient, "
                            "without the internal faces' normal or the curvature; BRAE_CONTROL_NHAT_FULL=1 takes "
                            "calculateK whole\n");
            }
            if (atSubset && subsetShort)
            {
                std::printf("  *** CONTROL MODE: every other face of the boundary cells' subset is left out of "
                            "the gradient. This run is deliberately wrong. ***\n");
            }
            if (!atSubset && wholeStale)
            {
                std::printf("  *** CONTROL MODE: the boundary normal handed back is the first call's. This run "
                            "is deliberately wrong. ***\n");
            }
        }
        if (atSubset)
        {
            static unsigned long long shortened = 0;
            if (subsetShort && shortened != nHatStencilId && !nHatStencil.subset.faces.empty())
            {
                shortened = nHatStencilId;
                std::vector<label> kept;
                for (std::size_t k = 0; k < nHatStencil.subset.faces.size(); k += 2)
                {
                    kept.push_back(nHatStencil.subset.faces[k]);
                }
                nHatStencil.subset.faces = kept;
            }
            interfaceProps::calculateNHatBoundaryOfSubsetGradient(f.alpha1, f.interface, m, g, fvp, nHatStencil,
                                                                  nHb);
        }
        else
        {
            static SurfaceScalarField firstNormal;
            if (wholeStale && firstNormal.boundary.size() == fvp.size())
            {
                nHb = firstNormal;
            }
            else
            {
                interfaceProps::calculateNHatBoundaryOfWholeGradient(f.alpha1, f.interface, m, g, fvp, nHb);
                if (wholeStale)
                {
                    firstNormal = nHb;
                }
            }
        }
        if (!wholeCheck) return;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.alpha1.boundary[pi]->contactAngleTheta0() < scalar(0)) continue;
            throw std::runtime_error(
                "brae interFoam (device): BRAE_CONTROL_NHAT_BOUNDARY_CHECK on a case whose nHat is not Gauss "
                "linear and whose patch `" + fvp[pi].name + "` is a contact angle: the check would make that "
                "patch's curvature pass twice.");
        }
        SurfaceScalarField whole;
        std::vector<scalar> Kwhole;
        interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, whole, Kwhole);
        std::size_t faces = 0;
        std::size_t nonZero = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            // an `empty` patch the stencil leaves out takes zeros, by design (NHatBoundaryStencil::skipEmpty)
            if (atSubset && nHatStencil.skipEmpty && fvp[pi].type == "empty") continue;
            // a normal that is zero holds a sign and nothing of the gradient: said, so that a fixture whose
            // patches have no normal gradient is seen for what it is
            for (const scalar v : whole.boundary[pi])
            {
                nonZero += v != scalar(0) ? 1 : 0;
            }
            if (whole.boundary[pi].size() == nHb.boundary[pi].size()
             && (whole.boundary[pi].empty()
              || std::memcmp(whole.boundary[pi].data(), nHb.boundary[pi].data(),
                             whole.boundary[pi].size()*sizeof(scalar)) == 0))
            {
                faces += whole.boundary[pi].size();
                continue;
            }
            std::size_t at = 0;
            while (at < whole.boundary[pi].size() && at < nHb.boundary[pi].size()
                && std::memcmp(&whole.boundary[pi][at], &nHb.boundary[pi][at], sizeof(scalar)) == 0)
            {
                ++at;
            }
            char buf[400];
            std::snprintf(buf, sizeof(buf),
                          "brae interFoam (device): BRAE_CONTROL_NHAT_BOUNDARY_CHECK: the boundary normal of "
                          "patch %s, face %zu of %zu is %.17g from %s and %.17g from calculateK whole.",
                          fvp[pi].name.c_str(), at, whole.boundary[pi].size(),
                          at < nHb.boundary[pi].size() ? (double)nHb.boundary[pi][at] : 0.0,
                          atSubset ? "the gradient at the boundary's cells" : "the whole gradient alone",
                          at < whole.boundary[pi].size() ? (double)whole.boundary[pi][at] : 0.0);
            throw std::runtime_error(buf);
        }
        static long checked = 0;
        static std::size_t mostNonZero = 0;
        ++checked;
        if (checked <= 10 || checked % 1000 == 0 || nonZero > mostNonZero)
        {
            mostNonZero = nonZero > mostNonZero ? nonZero : mostNonZero;
            std::printf("  nHat %s check: %ld calls, each %zu patch faces' normal calculateK's, bitwise; at most "
                        "%zu of them not zero\n", atSubset ? "boundary-cells gradient" : "whole-gradient",
                        checked, faces, mostNonZero);
        }
    };

    // THE ALPHA AND FORCES HOOKS LEAVE AN `empty` PATCH'S ENTRIES ON THE GPU (2026-10-06), as the momentum and
    // pressure hooks do. brae's empty patch has faces -- two a cell on a 2-D mesh, 320,000 of
    // laminar/waves/streamFunction's 324,160 boundary faces -- and at every call the hooks evaluated alpha
    // there, built the mixture's boundary, a zero normal, a zero snGrad and a zero flux on them on the host and
    // uploaded all of it. Now the host works on the other patches and uploads those run by run, and an empty
    // face's entry is written by a kernel with what the host's own arithmetic gave there: alpha's and nu's are
    // the cell's (EmptyPatchField::evaluate; the mixture's nu of the cell's alpha), the normal's and the two
    // snGrads' a zero, the surface-tension flux's (sigma*K of the cell) times that zero.
    // A RELAXED CORRECTOR (MULESCorr with more than one: damBreak and its kin) IS IN, since 2026-10-06. The
    // relaxation ASSIGNS each patch 0.5*(its evaluate on the post-MULES cells) + 0.5*(alpha10's value); on an
    // empty patch both are the cell's, and 0.5*a + 0.5*b is one rounding of an exact sum whichever way the
    // products are fused, so the entry is the relaxed cell's -- mirrored like any other, and held bitwise by
    // the check. alpha's divergence coefficients (the MULESCorr pre-solve's) go the same way: the other
    // patches' up by runs, an empty face's by a kernel from the device's flux.
    // NOT where the host's whole lists are read: the host closure, a CrankNicolson writer's kept patches, a
    // boundary normal taken from anything but the Gauss stencil with its empty patches left out,
    // BRAE_CONTROL_FORCES_CHECK, and a field on an empty patch that is not the empty class.
    // AND NOT ON A SMALL MESH: an upload by runs and a kernel are more device calls than the one upload they
    // replace, and a few thousand empty faces cost the host less than that. MEASURED 2026-10-06, ms a step with
    // the entries kept on the GPU / built on the host, damBreak and its refinements: 2,268 cells (4,536 empty
    // faces) 6.7 / 6.4, damBreakLeakage at that size 16.4 / 15.3; 9,072 cells 8.7 / 9.1; 36,288 cells 17.6 /
    // 18.7; 580,608 cells 213 / 233. So the entries stay on the GPU from 16,000 empty faces up
    // (BRAE_HOOKS_EMPTY_MIN_FACES sets the number; the gates on small fixtures set 0).
    //   BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST=1: as before -- the identity gate's other arm
    //   BRAE_CONTROL_HOOKS_EMPTY_CHECK=1: the host builds every array whole as before as well, and one bit's
    //     difference from what the device holds stops the run and names the array and the face -- the gate's
    //     oracle, which the written files cannot be (most of these entries are multiplied by zero)
    //   BRAE_CONTROL_HOOKS_EMPTY_WRONG=<alpha|alphaRelaxed|divCoeffs|normal|flux|snGradRho|nu|snGradPrgh>: a
    //     gate's CONTROL, deliberately wrong -- that array's kernel writes 1 on the empty faces
    //   BRAE_CONTROL_HOOKS_EMPTY_POISON=1: NaN into the host's lists the hooks no longer fill (alpha's patch
    //     values, the mixture's boundary and rho's kept patch values on an empty patch): no reader takes them
    struct HooksEmptyPlan
    {
        std::vector<DeviceBoundaryRange> ranges;
        std::size_t nBndAll = 0;
        std::size_t nHostFaces = 0;
        bool kept = false;
    };
    static const bool hooksEmptyFromHost = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST") != nullptr;
    static const bool hooksEmptyCheck = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_CHECK") != nullptr;
    static const bool hooksEmptyPoison = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_POISON") != nullptr;
    static const std::string hooksEmptyWrong =
        std::getenv("BRAE_CONTROL_HOOKS_EMPTY_WRONG") ? std::getenv("BRAE_CONTROL_HOOKS_EMPTY_WRONG") : "";
    if (!hooksEmptyWrong.empty())
    {
        std::printf("  *** CONTROL MODE: the empty faces' entries of `%s` are written as 1. This run is deliberately "
                    "wrong. ***\n", hooksEmptyWrong.c_str());
    }
    const bool hooksEmptyNever = hooksEmptyFromHost || hostClosure
                              || (writer && writer->writesCrankNicolson())
                              || nHatFull || nHatEmptyCells
                              || std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr
                              || std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT") != nullptr
                              || std::getenv("BRAE_CONTROL_FORCES_CHECK") != nullptr;
    static const std::size_t hooksEmptyMinFaces = std::getenv("BRAE_HOOKS_EMPTY_MIN_FACES")
        ? static_cast<std::size_t>(std::max(0L, std::atol(std::getenv("BRAE_HOOKS_EMPTY_MIN_FACES"))))
        : std::size_t(16000);
    const auto notEmptyPatch = [&](std::size_t pi)
    {
        return fvp[pi].type != "empty";
    };
    const auto emptyPatch = [&](std::size_t pi)
    {
        return fvp[pi].type == "empty";
    };
    auto hooksEmptyPlan = [&]()
    {
        HooksEmptyPlan plan;
        plan.ranges = deviceNonEmptyBoundaryRanges(fvp, plan.nBndAll);
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            plan.nHostFaces += r.n;
        }
        if (hooksEmptyNever || plan.nHostFaces == plan.nBndAll
         || plan.nBndAll != static_cast<std::size_t>(dm.nBndFaces)
         || plan.nBndAll - plan.nHostFaces < hooksEmptyMinFaces)
        {
            return plan;
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (fvp[pi].type != "empty") continue;
            if (!dynamic_cast<const EmptyPatchField<scalar>*>(f.alpha1.boundary[pi].get())
             || !dynamic_cast<const EmptyPatchField<scalar>*>(f.p_rgh.boundary[pi].get()))
            {
                return plan;
            }
        }
        nHatStencilCurrent();
        plan.kept = interfaceProps::nHatBoundaryOnlyApplies(f.interface, false, nHatStencil);
        static bool said = false;
        if (plan.kept && !said)
        {
            said = true;
            std::printf("  hooks%s%s: an empty patch's entries of alpha, the mixture, the normal and the forces' "
                        "face arrays stay on the GPU (%zu of %zu boundary faces); "
                        "BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST=1 builds them on the host\n",
                        hooksEmptyCheck ? " [CHECKED against the host's whole build, bitwise]" : "",
                        (hooksEmptyPoison && !hooksEmptyCheck) ? " [the host's lists there POISONED with NaN]" : "",
                        plan.nBndAll - plan.nHostFaces, plan.nBndAll);
        }
        return plan;
    };
    DeviceBuffer<scalar> hooksStage;
    // the patches that are not empty, packed in patch order...
    const auto packLists = [&](const std::vector<std::vector<scalar>>& b)
    {
        std::vector<scalar> v;
        for (std::size_t pi = 0; pi < fvp.size() && pi < b.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
            v.insert(v.end(), b[pi].begin(), b[pi].end());
        }
        return v;
    };
    const auto packValues = [&](const GeometricField<scalar>& vf)
    {
        std::vector<scalar> v;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
            const std::vector<scalar>& b = vf.boundary[pi]->value();
            v.insert(v.end(), b.begin(), b.end());
        }
        return v;
    };
    // ...and up into `to`, an array's boundary part: one copy to the stage, then a device copy a run (a copy
    // from the host costs its call, not its bytes)
    auto runsUp = [&](
        scalar* to,
        const std::vector<scalar>& packed,
        const HooksEmptyPlan& plan,
        const char* what)
    {
        if (packed.size() != plan.nHostFaces)
        {
            throw std::runtime_error(std::string("brae interFoam: ") + what + " has "
                                     + std::to_string(packed.size()) + " entries on the patches that are not "
                                     "empty, which hold " + std::to_string(plan.nHostFaces) + " faces.");
        }
        if (packed.empty()) return;
        hooksStage.copyFrom(packed);
        std::size_t from = 0;
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            cudaCheck(cudaMemcpyAsync(to + r.at, hooksStage.data() + from, r.n*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), what);
            from += r.n;
        }
        cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), what);
    };
    // the empty faces' entries: a constant, the face's cell, or (factor * the cell's value) times a zero
    const auto emptySet = [&](
        scalar* o,
        scalar value,
        const char* name)
    {
        const int nB = dm.nBndFaces;
        emptyFacesSetKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            hooksEmptyWrong == name ? scalar(1) : value,
            o);
        cudaCheck(cudaGetLastError(), "emptyFacesSet");
    };
    const auto emptyMirror = [&](
        scalar* o,
        const DeviceBuffer<scalar>& cells,
        const char* name)
    {
        if (hooksEmptyWrong == name)
        {
            emptySet(o, scalar(1), name);
            return;
        }
        const int nB = dm.nBndFaces;
        mirrorEmptyScalarKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            dm.bndCell.data(),
            cells.data(),
            o,
            1);
        cudaCheck(cudaGetLastError(), "mirrorEmptyScalar");
    };
    const auto emptyCellTimesZero = [&](
        scalar* o,
        const DeviceBuffer<scalar>& cells,
        scalar factor,
        const char* name)
    {
        const int nB = dm.nBndFaces;
        emptyFacesCellTimesKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            dm.bndCell.data(),
            cells.data(),
            factor,
            hooksEmptyWrong == name ? scalar(1) : scalar(0),
            o);
        cudaCheck(cudaGetLastError(), "emptyFacesCellTimes");
    };
    // BRAE_CONTROL_HOOKS_EMPTY_CHECK: `d` from `offset` on is the host's whole build `want`, bit for bit
    const auto hooksHeld = [&](
        const char* what,
        const DeviceBuffer<scalar>& d,
        std::size_t offset,
        const std::vector<scalar>& want)
    {
        const std::vector<scalar> got = d.host();
        const bool sized = got.size() == offset + want.size();
        if (sized && (want.empty()
                   || std::memcmp(got.data() + offset, want.data(), want.size()*sizeof(scalar)) == 0))
        {
            static std::map<std::string, long> calls;
            const long n = ++calls[what];
            long decade = 1;
            while (decade*10 <= n)
            {
                decade *= 10;
            }
            if (n == decade)
            {
                std::printf("  hooks empty check: %s, %zu boundary faces the host's whole build, bitwise "
                            "(%ld calls)\n", what, want.size(), n);
            }
            return;
        }
        std::size_t at = 0;
        while (sized && at < want.size() && std::memcmp(&got[offset + at], &want[at], sizeof(scalar)) == 0)
        {
            ++at;
        }
        char line[320];
        std::snprintf(line, sizeof(line), "brae interFoam: BRAE_CONTROL_HOOKS_EMPTY_CHECK: %s, boundary face %zu "
                      "of %zu (the device holds %zu): the device holds %.17g, the host builds %.17g.", what, at,
                      want.size(), got.size() - (sized ? offset : 0),
                      (sized && at < want.size()) ? got[offset + at] : 0.0, at < want.size() ? want[at] : 0.0);
        throw std::runtime_error(line);
    };
    const auto poisonEmptyLists = [&](std::vector<std::vector<scalar>>& b)
    {
        for (std::size_t pi = 0; pi < fvp.size() && pi < b.size(); ++pi)
        {
            if (fvp[pi].type != "empty") continue;
            b[pi].assign(b[pi].size(), std::numeric_limits<scalar>::quiet_NaN());
        }
    };
    // alpha's patch values onto the device, three ways:
    //   evaluated  the caller's OpenFOAM statement evaluates the patches: the host's evaluate here, and an empty
    //              face's entry mirrored from `cells`, the device's alpha the host has just taken
    //   stored     nothing is evaluated: the stored values go up, and an empty face's entry is the one the last
    //              mirroring call left (`cells` null)
    //   relaxed    the caller has made the relaxed corrector's evaluate and assignment (relaxBoundary): the values
    //              go up, and an empty face's entry is mirrored from `cells`, the RELAXED cells
    enum class AlphaUp
    {
        evaluated,
        stored,
        relaxed
    };
    auto alphaBoundaryUp = [&](
        const HooksEmptyPlan& ep,
        AlphaUp how,
        const DeviceBuffer<scalar>* cells,
        DeviceBuffer<scalar>& aBnd)
    {
        const bool evaluates = how == AlphaUp::evaluated;
        if (!ep.kept)
        {
            if (evaluates)
            {
                f.alpha1.evaluateBoundary();
            }
            aBnd.copyFrom(patchValues(f.alpha1, fvp));
            return;
        }
        if (evaluates && hooksEmptyCheck)
        {
            f.alpha1.evaluateBoundary();
        }
        else if (evaluates)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        if (cells)
        {
            aBnd.resize(ep.nBndAll);
        }
        else if (aBnd.size() != ep.nBndAll)
        {
            throw std::runtime_error("brae interFoam: alpha's stored patch values are asked for a device array "
                                     "that holds no empty face's entry yet.");
        }
        runsUp(aBnd.data(), packValues(f.alpha1), ep, "alpha's patch values");
        if (cells)
        {
            emptyMirror(aBnd.data(), *cells, how == AlphaUp::relaxed ? "alphaRelaxed" : "alpha");
        }
        if (hooksEmptyCheck)
        {
            const char* what = how == AlphaUp::evaluated ? "alpha's patch values, evaluated"
                             : how == AlphaUp::stored ? "alpha's patch values, stored"
                             : "alpha's patch values, relaxed";
            hooksHeld(what, aBnd, 0, patchValues(f.alpha1, fvp));
        }
        else if (hooksEmptyPoison)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].type != "empty") continue;
                f.alpha1.boundary[pi]->setValue(std::vector<scalar>(
                    static_cast<std::size_t>(fvp[pi].size), std::numeric_limits<scalar>::quiet_NaN()));
            }
        }
    };
    auto mixtureBoundary = [&](const HooksEmptyPlan& ep)
    {
        const bool leftOut = ep.kept && !hooksEmptyCheck;
        updateMixtureBoundary(f, fvp, leftOut ? MixturePatches::notEmpty : MixturePatches::all);
        if (leftOut && hooksEmptyPoison)
        {
            poisonEmptyLists(f.rhoBnd);
            poisonEmptyLists(f.muBnd);
            poisonEmptyLists(f.nuBnd);
        }
    };
    auto normalUp = [&](
        const HooksEmptyPlan& ep,
        const SurfaceScalarField& nHb,
        DeviceBuffer<scalar>& nBnd)
    {
        if (!ep.kept)
        {
            nBnd.copyFrom(flattenPatches(nHb.boundary, fvp));
            return;
        }
        nBnd.resize(ep.nBndAll);
        runsUp(nBnd.data(), packLists(nHb.boundary), ep, "the boundary normal");
        emptySet(nBnd.data(), scalar(0), "normal");
        if (hooksEmptyCheck)
        {
            hooksHeld("the boundary normal", nBnd, 0, flattenPatches(nHb.boundary, fvp));
        }
    };
    // the host's lists the hooks left for an empty patch, made what a whole build holds: alpha's values from
    // the cells the last hook took, the mixture's boundary from those
    auto hooksHostWhole = [&]()
    {
        f.alpha1.evaluateBoundaryWhere(emptyPatch);
        updateMixtureBoundary(f, fvp, MixturePatches::emptyOnly);
    };

    // the hooks: every one is per-patch host work, and nothing else
    DeviceInterStepHooks H;
    H.alpha.updateBoundary =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd, DeviceBuffer<scalar>& nBnd)
    {
        interPhase::Nested timed("hook alpha.updateBoundary");
        std::optional<interPhase::Nested> part;
        part.emplace("alpha hook: the flux to the patches");
        pushFlux();
        part.emplace("alpha hook: alpha down, the patches evaluated, their values up");
        a.copyTo(f.alpha1.internal);
        const HooksEmptyPlan ep = hooksEmptyPlan();
        alphaBoundaryUp(ep, AlphaUp::evaluated, &a, aBnd);
        part.emplace("alpha hook: the mixture's boundary and alpha's fixes");
        // The boundary viscosity from alpha's patch values as they stand HERE, before the curvature
        // pass below rewrites the contact-angle gradient: mixture.correct() is calcNu() and THEN
        // interfaceProperties::correct(). The last call of a step is the one UEqn reads. See the host
        // driver's mixtureCorrect stage for the measurement.
        mixtureBoundary(ep);
        refreshAlphaFixes();
        part.emplace("alpha hook: the boundary normal");
        SurfaceScalarField nHb;
        boundaryNHat(nHb, a);
        part.emplace("alpha hook: the normal up");
        normalUp(ep, nHb, nBnd);
        part.reset();
    };
    H.alpha.refreshBoundary =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd)
    {
        interPhase::Nested timed("hook alpha.refreshBoundary");
        pushFlux();
        a.copyTo(f.alpha1.internal);
        alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::evaluated, &a, aBnd);
    };
    // ...and the top of the alpha step, which evaluates nothing: the host field's patch values as the
    // last evaluate left them (every evaluate of this loop goes through f.alpha1, so they are current)
    if (std::getenv("BRAE_CONTROL_DEVICE_ALPHA_TOP_EVALUATE") == nullptr)
    {
        H.alpha.storedBoundary = [&](DeviceBuffer<scalar>& aBnd)
        {
            interPhase::Nested timed("hook alpha.storedBoundary");
            alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::stored, nullptr, aBnd);
        };
    }
    else
    {
        std::printf("  *** CONTROL MODE: alpha's boundary is evaluated at the top of the alpha step. This run "
                    "is deliberately wrong. ***\n");
    }
    // A RELAXED CORRECTOR'S BOUNDARY, as the host corrector takes it (alpha_eqn_cpp.cu): MULES's own
    // evaluate on the cells it left, then the relaxation's assignment through each patch's operator=.
    // f.alpha1's patch values on entry are alpha10's -- the last mixture.correct() left them, contact
    // angle included, and `volScalarField alpha10("alpha10", alpha1)` (VoF/alphaEqn.H:181) copies
    // exactly that.
    H.alpha.relaxBoundary =
        [&](const DeviceBuffer<scalar>& postMules, const DeviceBuffer<scalar>& relaxed,
            DeviceBuffer<scalar>& aBnd)
    {
        interPhase::Nested timed("hook alpha.relaxBoundary");
        pushFlux();
        // (an empty patch kept on the GPU takes no part on the host: no alpha10 is copied for it, it is not
        // evaluated, relaxAlphaBoundary leaves it, and its entry is the relaxed cells' -- hooksEmptyPlan)
        const HooksEmptyPlan ep = hooksEmptyPlan();
        const bool leftOut = ep.kept && !hooksEmptyCheck;
        std::vector<std::vector<scalar>> alpha10B(f.alpha1.boundary.size());
        for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
        {
            if (leftOut && fvp[pi].type == "empty") continue;
            alpha10B[pi] = f.alpha1.boundary[pi]->value();
        }
        postMules.copyTo(f.alpha1.internal);
        if (leftOut)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        else
        {
            f.alpha1.evaluateBoundary();
        }
        relaxed.copyTo(f.alpha1.internal);
        cpu::interFoam::relaxAlphaBoundary(f.alpha1, alpha10B);
        alphaBoundaryUp(ep, AlphaUp::relaxed, &relaxed, aBnd);
    };
    // ...and updateBoundary's mixture.correct() WITHOUT its evaluate, which would overwrite that
    // assignment with the relaxed cells' evaluate
    H.alpha.mixtureCorrect =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd, DeviceBuffer<scalar>& nBnd)
    {
        interPhase::Nested timed("hook alpha.mixtureCorrect");
        pushFlux();
        a.copyTo(f.alpha1.internal);
        const HooksEmptyPlan ep = hooksEmptyPlan();
        alphaBoundaryUp(ep, AlphaUp::stored, nullptr, aBnd);
        mixtureBoundary(ep);
        refreshAlphaFixes();
        SurfaceScalarField nHb;
        boundaryNHat(nHb, a);
        normalUp(ep, nHb, nBnd);
    };
    // ...and all that is left of that hook where the pass after the sub-cycle is left out
    // (DeviceInterAlphaHooks::mixtureRepeatLeftOut): its flux push, of which the only NEWER inputs than the
    // last corrector's had are alpha's patch values as that corrector's evaluate left them and, where a p_rgh
    // or U patch names rhoPhi, the boundary of rhoPhi the sub-cycle has just summed -- there the push is made
    // whole, as the hook's first statement was
    H.alpha.mixtureRepeatLeftOut = [&]()
    {
        interPhase::Nested timed("hook alpha.mixtureRepeatLeftOut");
        if (namesRhoPhi)
        {
            pushFlux();
            return;
        }
        pushAlphaToPatches(f, fvp);
    };
    // ...and what those hooks write on the host, for the check that the pass repeats: the two fluxes' patches,
    // every alpha patch's value, reference, valueFraction and gradient, the mixture's boundary, and what the
    // flux push tells p_rgh's and U's patches (their reference and valueFraction are what a told flux or a
    // told alpha moves)
    H.alpha.mixtureHostState = [&]()
    {
        std::vector<scalar> s;
        auto add = [&](const std::vector<scalar>& v)
        {
            s.insert(s.end(), v.begin(), v.end());
        };
        auto addVectors = [&](const std::vector<vector>& v)
        {
            for (const vector& u : v)
            {
                s.push_back(u.x);
                s.push_back(u.y);
                s.push_back(u.z);
            }
        };
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (pi < f.phi.boundary.size())
            {
                add(f.phi.boundary[pi]);
            }
            if (pi < f.rhoPhi.boundary.size())
            {
                add(f.rhoPhi.boundary[pi]);
            }
            const fvPatchField<scalar>& ap = *f.alpha1.boundary[pi];
            add(ap.value());
            add(ap.refValues());
            if (const std::vector<scalar>* vf = ap.valueFractionPtr())
            {
                add(*vf);
            }
            if (const std::vector<scalar>* rg = ap.refGradPtr())
            {
                add(*rg);
            }
            if (pi < f.rhoBnd.size() && pi < f.muBnd.size() && pi < f.nuBnd.size())
            {
                add(f.rhoBnd[pi]);
                add(f.muBnd[pi]);
                add(f.nuBnd[pi]);
            }
            const fvPatchField<scalar>& pp = *f.p_rgh.boundary[pi];
            add(pp.refValues());
            if (const std::vector<scalar>* vf = pp.valueFractionPtr())
            {
                add(*vf);
            }
            const fvPatchField<vector>& up = *f.U.boundary[pi];
            addVectors(up.refValues());
            if (const std::vector<scalar>* vf = up.valueFractionPtr())
            {
                add(*vf);
            }
        }
        add(f.alpha1.internal);
        return s;
    };
    if (f.waves.any)
    {
        H.alpha.updateModelledBoundary =
            [&](int subCycle, const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd)
        {
            // waveAlpha's updateCoeffs at the SUB-CYCLE's clock. The model reads alpha's and U's cell
            // values: alpha's are the device's, and f.U's are the last updateUBoundary's.
            interPhase::Nested timed("hook alpha.updateModelledBoundary");
            a.copyTo(f.alpha1.internal);
            const SubCycleClock clock = subCycleClock(stepTime, stepDeltaT, stepIndex,
                                                      f.alphaCtl.nAlphaSubCycles, subCycle);
            updateWaveAlpha(f.waves, f.alpha1, f.U, clock.t, clock.timeIndex, m, g, fvp);
            alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::evaluated, &a, aBnd);
        };
    }
    if (dyn)
    {
        // fvMesh::Vsc() and Vsc0() at this sub-cycle's clock, from the SAME call the host loop makes
        // (inter_driver_cpp.cu:514-532). On a mesh whose cells change volume these are not V: the
        // deforming-mesh tutorial reads alpha 1.8e-02 and U 5.8e-02 against the host arm with V in
        // their place, after five steps.
        H.alpha.subCycleVolumes =
            [&](int subCycle, DeviceBuffer<scalar>& Vsc, DeviceBuffer<scalar>& Vsc0)
        {
            SubCycleTimeState ts;
            ts.subCycling = f.alphaCtl.nAlphaSubCycles > 1;
            const SubCycleClock clock = subCycleClock(stepTime, stepDeltaT, stepIndex,
                                                      f.alphaCtl.nAlphaSubCycles, subCycle);
            ts.value   = clock.t;
            ts.deltaT  = stepDeltaT / static_cast<scalar>(f.alphaCtl.nAlphaSubCycles);
            ts.value0  = stepTime;
            ts.deltaT0 = stepDeltaT;
            Vsc.copyFrom(dyn->Vsc(ts));
            Vsc0.copyFrom(dyn->Vsc0(ts));
        };
    }
    // (the flux of the patches that are not empty, as the divergence hook last brought it down: kept between
    // calls so that an empty patch's list is sized once)
    std::vector<std::vector<scalar>> divFluxBnd;
    H.alpha.divCoeffs =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC,
            const DeviceBuffer<scalar>* phiCNBnd)
    {
        interPhase::Nested timed("hook alpha.divCoeffs");
        a.copyTo(f.alpha1.internal);
        // (the coefficients below are the patches' own and read no patch value; the device's array is not this
        // hook's to write, so an empty patch kept on the GPU is not evaluated here either)
        const HooksEmptyPlan ep = hooksEmptyPlan();
        if (ep.kept && !hooksEmptyCheck)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        else
        {
            f.alpha1.evaluateBoundary();
        }
        // ...and the fvMatrix constructor's updateCoeffs (fvMatrix.C:396), which an interfaceCompression patch
        // remembers: the pre-solve's correctBoundaryConditions (the next alpha.updateBoundary) keeps the value
        // from these cells. Its value here is unchanged -- the evaluate above has just taken the same cells.
        updateInterfaceCompression(f.alpha1);
        // ...and fixedMean's and fixedMeanOutletInlet's, which remember it the same way (inter_fixed_mean_cpp.cuh)
        updateFixedMeanAlpha(f.alpha1);
        // fvm::div's PATCH coefficients alone (fvm.cuh, the uncoupled branch): the patch flux times the field's
        // valueInternal/BoundaryCoeffs, for the uncoupled patches in the device's boundary order -- every one of
        // them, or the ones that are not empty
        const auto patchCoeffs = [&](
            const std::vector<std::vector<scalar>>& flux,
            bool skipEmpty,
            std::vector<scalar>& i2,
            std::vector<scalar>& b2)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                if (skipEmpty && fvp[pi].type == "empty") continue;
                if (pi >= flux.size() || flux[pi].size() != static_cast<std::size_t>(fvp[pi].size))
                {
                    throw std::runtime_error("brae: the alpha divergence hook has no flux on patch '" + fvp[pi].name
                                             + "' of its size; fvm::div's patch coefficients are that flux's");
                }
                const std::vector<scalar> vIC = f.alpha1.boundary[pi]->valueInternalCoeffs();
                const std::vector<scalar> vBC = f.alpha1.boundary[pi]->valueBoundaryCoeffs();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const scalar pf = flux[pi][static_cast<std::size_t>(i)];
                    i2.push_back(pf * vIC[static_cast<std::size_t>(i)]);
                    b2.push_back((-pf) * vBC[static_cast<std::size_t>(i)]);
                }
            }
        };
        static const bool fluxDivCheck = std::getenv("BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK") != nullptr;
        // WITH AN EMPTY PATCH'S ENTRIES KEPT ON THE GPU (hooksEmptyPlan): the other patches' flux comes down run
        // by run, their coefficients go up run by run, and an empty face's two are written by a kernel from the
        // device's own flux. Every face's flux came down, was multiplied here by push_back and went up: MEASURED
        // on damBreak refined to 580,608 cells (1,161,216 of its boundary faces empty), 6.3 ms a call.
        if (ep.kept && !fluxEmptyFromHost && !fluxDivFromHostCopy && !fluxDivCheck)
        {
            const DeviceBuffer<scalar>& fluxDev = phiCNBnd ? *phiCNBnd : dPhiB;
            unflatten(fluxDev, divFluxBnd, false);
            std::vector<scalar> i2;
            std::vector<scalar> b2;
            i2.reserve(ep.nHostFaces);
            b2.reserve(ep.nHostFaces);
            patchCoeffs(divFluxBnd, true, i2, b2);
            iC.resize(ep.nBndAll);
            bC.resize(ep.nBndAll);
            runsUp(iC.data(), i2, ep, "alpha's divergence coefficients");
            runsUp(bC.data(), b2, ep, "alpha's divergence coefficients");
            const int nB = dm.nBndFaces;
            emptyFacesDivCoeffsKernel<<<(nB + 255)/256, 256>>>(
                nB,
                dm.bndIsEmpty.data(),
                fluxDev.data(),
                scalar(1),
                scalar(0),
                hooksEmptyWrong == "divCoeffs" ? scalar(1) : scalar(0),
                iC.data(),
                bC.data());
            cudaCheck(cudaGetLastError(), "emptyFacesDivCoeffs");
            if (hooksEmptyCheck)
            {
                std::vector<std::vector<scalar>> whole(fvp.size());
                unflatten(fluxDev, whole);
                std::vector<scalar> i2Whole;
                std::vector<scalar> b2Whole;
                patchCoeffs(whole, false, i2Whole, b2Whole);
                hooksHeld("alpha's divergence coefficients, the diagonal's", iC, 0, i2Whole);
                hooksHeld("alpha's divergence coefficients, the source's", bC, 0, b2Whole);
            }
            return;
        }
        // the flux the coefficients are built from: phiCN's patch values under CrankNicolson (a
        // coupled patch keeps the host's -- the device array holds none, and the pre-solve adds the
        // pair's coefficients itself), phi's otherwise
        // ...and EVERY FACE'S, AN EMPTY ONE'S TOO, FROM THE DEVICE: the loop below multiplies an empty face's
        // flux by its patch's coefficients as any other's (EmptyPatchField's are the base's), and the host's
        // copy of an empty patch's flux is stale once the pushes go by runs (pushFlux). The other patches' are
        // the device's as last pushed either way.
        //   BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK=1: the host's copy, pushed whole, is taken as well and compared
        //     with the device's, bitwise, on every face
        std::vector<std::vector<scalar>> fluxBnd = f.phi.boundary;
        if (phiCNBnd)
        {
            unflatten(*phiCNBnd, fluxBnd);
        }
        else if (!fluxEmptyFromHost && !fluxDivFromHostCopy)
        {
            unflatten(dPhiB, fluxBnd);
        }
        if (fluxDivCheck && !phiCNBnd)
        {
            pushFlux(false, true);
            static long compared = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& h = f.phi.boundary[pi];
                const std::vector<scalar>& d = fluxBnd[pi];
                if (h.size() != d.size()
                 || (!h.empty() && std::memcmp(h.data(), d.data(), h.size()*sizeof(scalar)) != 0))
                {
                    throw std::runtime_error(
                        "brae interFoam: BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK: the flux alpha's divergence hook "
                        "takes from the device is not the host's whole push on patch `" + fvp[pi].name + "`.");
                }
                compared += static_cast<long>(h.size());
            }
            static long calls = 0;
            static scalar largestOnEmpty = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].type != "empty") continue;
                for (const scalar v : fluxBnd[pi])
                {
                    largestOnEmpty = std::max(largestOnEmpty, std::abs(v));
                }
            }
            ++calls;
            long decade = 1;
            while (decade*10 <= calls)
            {
                decade *= 10;
            }
            if (calls == decade)
            {
                std::printf("  flux divCoeffs check: %ld calls, %ld faces' flux the host's whole push, bitwise; the "
                            "largest on an empty face %.3e\n", calls, compared, (double)largestOnEmpty);
            }
        }
        // Nothing here reads the internal faces, so the whole-mesh assembly this was is not built -- MEASURED on
        // RAS/DTCHull: 9.9 ms a call with it.
        // The device's boundary arrays hold the UNCOUPLED patches only, as its mesh does
        // (device_mesh.cuh:41-44): a coupled patch's coefficients are the interface's, and the alpha
        // pre-solve adds those itself from the pair. Flattening every patch here made the array longer
        // than the device's boundary-face count and the pre-solve refused it by size.
        std::vector<scalar> i2;
        std::vector<scalar> b2;
        patchCoeffs(fluxBnd, false, i2, b2);
        iC.copyFrom(i2);
        bC.copyFrom(b2);
    };
    // which device boundary object updateUBoundary last built whole, and on which addressing
    const DeviceVectorBoundary* uBoundaryBuiltIn = nullptr;
    DeviceVectorBoundaryShape uBoundaryBuiltShape;
    unsigned long long uBoundaryBuiltEpoch = 0;
    unsigned long long uBoundaryBuiltAddressing = 0;
    // AN `empty` PATCH'S ENTRIES STAY ON THE GPU. brae's empty patch mirrors its cells, the kernels read its
    // entries, and on a 2-D mesh the two empty patches hold two faces a cell: the hook built their key, their
    // state and their values on the host and uploaded them at every call. Now the key leaves them out (they
    // change only with the mesh: meshGeometryEpoch and the addressing say when), the state refresh and the
    // values go up for the other patches only, run by run, and the empty faces are mirrored from the device's
    // own U by a kernel at the calls where the host patch evaluates -- every call but the assembly's, where
    // OpenFOAM's patches keep their stored values and so do these. MEASURED on waveMakerPiston refined to
    // 896,000 cells, ms a step: the key 29, the state refresh 58 and the values 22 before.
    // BRAE_CONTROL_U_EMPTY_FROM_HOST=1 builds and uploads them on the host as before -- the identity gate's
    // other arm; BRAE_CONTROL_U_EMPTY_NO_MIRROR=1 skips the kernel -- its control.
    const bool uEmptyFromHost = std::getenv("BRAE_CONTROL_U_EMPTY_FROM_HOST") != nullptr;
    const bool uEmptyNoMirror = std::getenv("BRAE_CONTROL_U_EMPTY_NO_MIRROR") != nullptr;
    // where the patches that are not empty sit in the boundary's numbering, and whether the empty faces stay on
    // the device: when there are any and the boundary is in the device mesh's numbering. One reading, for the
    // hook and for whoever builds the boundary whole outside it.
    struct UBoundaryPlan
    {
        std::vector<DeviceBoundaryRange> ranges;
        std::size_t nBndAll = 0;
        std::size_t nHostFaces = 0;
        bool emptyOnDevice = false;
    };
    auto uBoundaryPlan = [&]()
    {
        UBoundaryPlan plan;
        plan.ranges = deviceNonEmptyBoundaryRanges(fvp, plan.nBndAll);
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            plan.nHostFaces += r.n;
        }
        plan.emptyOnDevice = !uEmptyFromHost && plan.nHostFaces < plan.nBndAll
                          && plan.nBndAll == static_cast<std::size_t>(dm.nBndFaces);
        return plan;
    };
    // A WHOLE BUILD MADE OUTSIDE THE HOOK IS THE HOOK'S. After a mesh move (and after a refinement) this loop
    // builds U's device boundary whole from the new geometry -- and the momentum hook, at its first call after
    // it, found its key changed and built the same boundary whole again, from the same geometry and the same
    // patches. The first build is now recorded as the hook's (its key, the geometry count, the addressing), and
    // the hook refreshes the state on it, which is all that can have moved in between. MEASURED on
    // waveMakerPiston refined to 896,000 cells: each whole build 44 ms, two a step.
    // BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK=1 leaves the build unrecorded, as before -- the identity gate's
    // other arm.
    const bool uRebuiltInHook = std::getenv("BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK") != nullptr;
    // BRAE_CONTROL_U_BOUNDARY_OLD_GEOMETRY=1 is the gate's CONTROL, deliberately wrong: after a mesh move the
    // boundary is NOT built again and is recorded as if it had been, so the hook keeps the old mesh's patch
    // deltas, areas and normals -- what would happen if the record were ever made for a boundary that is not
    // the moved mesh's.
    const bool uOldGeometry = std::getenv("BRAE_CONTROL_U_BOUNDARY_OLD_GEOMETRY") != nullptr;
    if (uOldGeometry)
    {
        std::printf("  *** CONTROL MODE: U's device boundary keeps the geometry it had before each mesh move. "
                    "This run is deliberately wrong. ***\n");
    }
    auto recordUBoundaryBuilt = [&](DeviceVectorBoundary& db)
    {
        if (uRebuiltInHook) return;
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  U boundary: the one built whole after a mesh change is the momentum hook's too; "
                        "BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK=1 builds it again there\n");
        }
        uBoundaryBuiltIn = &db;
        uBoundaryBuiltShape = deviceVectorBoundaryShape(f.U, fvp, g, uBoundaryPlan().emptyOnDevice);
        uBoundaryBuiltEpoch = meshGeometryEpoch;
        uBoundaryBuiltAddressing = dm.addressingId;
    };
    // BRAE_CONTROL_U_EMPTY_CHECK=1: at every call the host builds every face's state and values as it used to,
    // and one bit's difference from what the device now holds stops the run and names the entry -- the gate's
    // oracle. The WRITTEN FILES cannot be it: the kernels multiply an empty face's entries by zero, so a run
    // with the mirror skipped writes the same bytes (measured on weirOverflow, waveMakerPiston, capillaryRise).
    const bool uEmptyCheck = std::getenv("BRAE_CONTROL_U_EMPTY_CHECK") != nullptr;
    DeviceBuffer<scalar> uValuesStage;
    // U DOWN TO THE HOST AS ONE BLOCK. The hook brought the three components down in three copies into three
    // new vectors and then walked the cells to write the host's vectors; the device now lays x, y and z of a
    // cell side by side (interleaveVectorKernel) and one copy lands in the host field's own storage.
    // MEASURED 2026-10-06, the row in ms a step: streamFunction (160,000 cells) 0.8 -> 0.3, stokesII 0.2 -> 0.1.
    // BRAE_CONTROL_U_DOWN_BY_COMPONENT=1 is the three copies and the walk -- the identity gate's other arm.
    static_assert(sizeof(vector) == 3*sizeof(scalar), "a vector is three scalars side by side");
    const bool uDownByComponent = std::getenv("BRAE_CONTROL_U_DOWN_BY_COMPONENT") != nullptr;
    DeviceBuffer<scalar> uDownStage;
    auto uDown = [&](
        const DeviceBuffer<scalar>& ux,
        const DeviceBuffer<scalar>& uy,
        const DeviceBuffer<scalar>& uz)
    {
        if (uDownByComponent || f.U.internal.size() != static_cast<std::size_t>(nC))
        {
            std::vector<scalar> x, y, z;
            ux.copyTo(x);
            uy.copyTo(y);
            uz.copyTo(z);
            f.U.internal.resize(static_cast<std::size_t>(nC));
            for (label c = 0; c < nC; ++c)
            {
                f.U.internal[c] = vector{x[c], y[c], z[c]};
            }
            return;
        }
        uDownStage.resize(3*static_cast<std::size_t>(nC));
        interleaveVectorKernel<<<(nC + 255)/256, 256, 0, cudaStreamPerThread>>>(
            nC,
            ux.data(),
            uy.data(),
            uz.data(),
            uDownStage.data());
        cudaCheck(cudaGetLastError(), "interleaveVectorKernel");
        cudaCheck(cudaMemcpy(f.U.internal.data(), uDownStage.data(), 3*static_cast<std::size_t>(nC)*sizeof(scalar),
                             cudaMemcpyDeviceToHost), "U down to the host field");
    };
    // THE HOST LEAVES U'S EMPTY PATCHES WHERE THE DEVICE MIRRORS THEM. EmptyPatchField::evaluate copies each
    // face's cell, two faces a cell on a 2-D mesh, and the hook evaluated them at two of its three calls a step
    // for values the device boundary no longer takes from the host. So the hook evaluates the other patches
    // only (evaluateBoundaryWhere) and marks the host's copies stale; a reader of them calls uEmptyCurrent
    // first, which evaluates them from the host's cells as they stand: the whole build of the device boundary,
    // the whole values out, U.oldTime's host snapshot at a refinement and the closure's grad(U) cache.
    // MEASURED 2026-10-06, the evaluate's row in ms a step: streamFunction 0.7 -> 0.1; with the one block down,
    // the step 24.8 -> 23.4 there, stokesV 10.2 -> 9.8, stokesI 8.4 -> 8.1, stokesII 7.1 -> 6.8. The poison
    // found no reader that does not ask: 42 tutorials without a write and 42 with one every ten steps (118
    // directories, none holding a NaN).
    // BRAE_CONTROL_U_EMPTY_HOST_EVALUATES=1 evaluates them at every call, as before -- the identity gate's
    // other arm (the bitwise check does too: it compares with what the host builds).
    // BRAE_CONTROL_U_EMPTY_POISON=1 writes NaN over the copies the hook leaves, so that a reader that does not
    // ask first carries it into the run -- how the list above was drawn up, and the gate's proof of it.
    const bool uEmptyHostEvaluates = std::getenv("BRAE_CONTROL_U_EMPTY_HOST_EVALUATES") != nullptr;
    const bool uEmptyPoison = std::getenv("BRAE_CONTROL_U_EMPTY_POISON") != nullptr;
    // BRAE_CONTROL_U_EMPTY_NOT_ASKED=1 is the poison's CONTROL, deliberately wrong: uEmptyCurrent does nothing
    const bool uEmptyNotAsked = std::getenv("BRAE_CONTROL_U_EMPTY_NOT_ASKED") != nullptr;
    bool uEmptyStale = false;
    auto uEmptyCurrent = [&]()
    {
        if (!uEmptyStale || uEmptyNotAsked) return;
        f.U.evaluateBoundaryWhere(emptyPatch);
        uEmptyStale = false;
    };
    // the mesh the last evaluated call mirrored the empty patches' values on (see the hook's values out)
    unsigned long long uMirroredOnAddressing = 0;
    bool uMirroredOnce = false;
    auto sameOnDevice = [](
        const char* what,
        int k,
        const DeviceBuffer<scalar>& d,
        const std::vector<scalar>& h)
    {
        std::vector<scalar> got;
        d.copyTo(got);
        if (got.size() == h.size() && (h.empty() || std::memcmp(got.data(), h.data(), h.size()*sizeof(scalar)) == 0))
        {
            return;
        }
        std::size_t at = 0;
        while (at < got.size() && at < h.size() && std::memcmp(&got[at], &h[at], sizeof(scalar)) == 0)
        {
            ++at;
        }
        char line[200];
        std::snprintf(line, sizeof(line), "%s, component %d, boundary face %zu of %zu (host %zu): the device holds "
                      "%.17g, the host builds %.17g", what, k, at, got.size(), h.size(),
                      at < got.size() ? got[at] : 0.0, at < h.size() ? h[at] : 0.0);
        throw std::runtime_error(std::string("brae interFoam: U's boundary kept on the GPU is not the host's: ")
                                 + line);
    };
    // fixedShearStress, fluxCorrectedVelocity, pressureInletOutletParSlipVelocity and pressurePIDControlInletVelocity on
    // U (inter_velocity_updates_cpp.cuh). fluxCorrectedVelocity's value is the flux's normal velocity where its
    // coefficients are zeroGradient's, and the device closure takes U's patch values for its grad(U) from those
    // coefficients (deviceBCValue on dbU) where OpenFOAM's closure reads the stored value: refused under it
    const bool velocityShear = hasFixedShearStress(f.U);
    const bool velocityPid = hasPidControl(f.U);
    if (deviceClosure)
    {
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (dynamic_cast<const FluxCorrectedVelocityPatchField*>(f.U.boundary[pi].get()))
            {
                throw std::runtime_error(
                    "brae interFoam: U patch `" + fvp[pi].name + "` is fluxCorrectedVelocity under a turbulence model. "
                    "Its value (fluxCorrectedVelocityFvPatchVectorField.C:94-121) is not what its zeroGradient "
                    "coefficients give, and the device closure's grad(U) takes U's patch values from those "
                    "coefficients; not ported.");
            }
        }
    }
    if (velocityPid)
    {
        startPidControl(f.U, m, g, fvp, static_cast<long>(f.startTimeIndex));
    }
    // p's cells as OpenFOAM's registered p stands at each U update: pEqn.H runs U.correctBoundaryConditions() BEFORE
    // `p == p_rgh + rho*gh`, where the device step has formed the corrector's p before this hook, so the controller reads
    // the p the hook's PREVIOUS call saw -- createFields' p at the first (createFields.H, p_rgh + rho*gh)
    std::vector<scalar> pidP = velocityPid ? f.p : std::vector<scalar>();
    // nuEff on U's patches, the momentum transport's nuEff(patchi): nut_b + the mixture's nu_b
    // (incompressibleTwoPhaseMixture.H:151-154), the device closure's nut where it runs
    auto velocityNuEff = [&]() -> std::vector<std::vector<scalar>>
    {
        std::vector<std::vector<scalar>> nuEffB;
        if (deviceClosure)
        {
            std::vector<std::vector<scalar>> nutB;
            unflatten(dTurb.nutBnd, nutB);
            nuEffB = f.nuBnd;
            for (std::size_t pi = 0; pi < nuEffB.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
                for (std::size_t i = 0; i < nuEffB[pi].size(); ++i)
                {
                    nuEffB[pi][i] = nutB[pi][i] + f.nuBnd[pi][i];
                }
            }
            return nuEffB;
        }
        std::vector<scalar> nuEff;
        interNuEff(f.turbulence, f.nu, f.nuBnd, nuEff, nuEffB);
        return nuEffB;
    };
    H.updateUBoundary =
        [&](const DeviceBuffer<scalar>& ux, const DeviceBuffer<scalar>& uy,
            const DeviceBuffer<scalar>& uz, DeviceVectorBoundary& db, DeviceBuffer<scalar>* ubOut,
            DeviceUBoundaryCall call)
    {
        interPhase::Nested timed("hook updateUBoundary");
        std::optional<interPhase::Nested> part;
        // the valueFraction a sampled inletOutlet patch holds before this call's flux reaches it, which pEqn.H's
        // assignment blended with (InterMappedU::noteFractions)
        mappedU.noteFractions(f.U);
        part.emplace("U hook: the flux to the patches");
        // p_rgh's and alpha's patches take the new flux at every call; U's do not at the one call
        // where OpenFOAM's are still updated() -- see DeviceUBoundaryCall
        pushFlux(call == DeviceUBoundaryCall::evaluateStillUpdated);
        // ...and on a MOVING mesh U's patches read the ABSOLUTE flux at the corrector's
        // correctBoundaryConditions (pEqn.H:61, ahead of makeRelative at :69) -- see tellUAbsoluteFlux
        // -- and where the patches are still updated(), only the classes pushFlux itself tells there
        if (call == DeviceUBoundaryCall::evaluate || call == DeviceUBoundaryCall::evaluateStillUpdated)
        {
            tellUAbsoluteFlux(call == DeviceUBoundaryCall::evaluateStillUpdated);
        }
        part.emplace("U hook: U down to the host field");
        uDown(ux, uy, uz);
        // swirlFanVelocity's updateCoeffs, at every call (formInterSwirlJump), before the evaluate below reads the jump
        if (swirlCyc && !swirlPairs.empty())
        {
            formInterSwirlJump(swirlPairs, swirlPStartPending, stepTime, f, *swirlCyc);
        }
        part.emplace("U hook: the patches' updates and evaluate");
        // where the patches that are not empty sit in the boundary's numbering; the empty faces stay on the
        // device when there are any and the boundary is in the device mesh's numbering
        const UBoundaryPlan plan = uBoundaryPlan();
        const bool emptyLeft = plan.emptyOnDevice && !uEmptyCheck && !uEmptyHostEvaluates;
        // waveVelocity's updateCoeffs, at the STEP's clock: the first call of a step is UEqn's, where
        // the model -- last updated inside the alpha sub-cycles -- updates again from the alpha they
        // left (f.alpha1 is the alpha hooks' last copy) and the U the step started on. Every later
        // call of the step is the same time index and re-assigns the same values.
        updateWaveVelocity(f.waves, f.alpha1, f.U, stepTime, stepIndex, m, g, fvp);
        // the synthetic-turbulence inlets' updateCoeffs, at the step's clock: the first call of a step is UEqn's, where
        // each draws for the new index (turbulentDigitalFilterInletFvPatchField.C:376-403,
        // turbulentDFSEMInletFvPatchVectorField.C:873-984, turbulentInletFvPatchField.C:149-189); every later call of the
        // step finds the index drawn. CONTROL BRAE_CONTROL_INTER_TURBULENT_INLET_ONCE=1: the first step's index throughout,
        // so each draws once and holds that value
        if (!turbulentInlets.empty())
        {
            static const bool inletOnce = std::getenv("BRAE_CONTROL_INTER_TURBULENT_INLET_ONCE") != nullptr;
            turbulentInlets.update(f.U, static_cast<long>(f.startTimeIndex) + (inletOnce ? 1 : static_cast<long>(stepIndex)),
                                   stepDeltaT, !f.lts && f.timeCtl.base.adjustTimeStep);
        }
        // THE ASSEMBLY IS NOT AN EVALUATE. At the momentum assembly OpenFOAM's patches update their
        // coefficients and keep their STORED values, which is what the host loop does at the same
        // point (inter_driver_cpp.cu:602-611: the wave model, then the classes whose updateCoeffs
        // ends in evaluate(), and nothing else). Evaluating here is the same value bit for bit while
        // nothing a patch reads has moved since the last corrector's evaluate -- and the phase
        // fraction HAS, on a permeable wall: MEASURED on damBreakPermeable's staged wet wall, at the
        // step where the first face goes dry (81 of 140), U 1.3e-03 and p_rgh 1.5e-01 from the host
        // loop in that one step, from 2e-13 the step before.
        // outletPhaseMeanVelocity's updateCoeffs, from the phase field's stored patch values and U's face
        // cells as they stand (outletPhaseMeanVelocityFvPatchVectorField.C:130-163), at the host loop's
        // instants: the assembly, and each pressure corrector's correctBoundaryConditions BEFORE its
        // evaluate -- but not where the patch is still updated(): the first corrector of a pass with no
        // predictor (PressureStepInput::uPatchesUpdatedAtEntry) and the predictor solve's own evaluate.
        const bool opmvNow = call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate
                          || (call == DeviceUBoundaryCall::evaluateStillUpdated && opmvIgnoreLag);
        if (opmvNow && !opmvFrozen)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!f.U.boundary[pi]->isOutletPhaseMeanVelocity()) continue;
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is an outletPhaseMeanVelocity naming "
                        "`alpha " + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `"
                        + f.alphaName + "`. OpenFOAM looks the named field up and stops without it.");
                f.U.boundary[pi]->updatePhaseMean(f.alpha1.boundary[pi]->value(), f.U.internal, g.Sf(), g.magSf());
            }
        }
        // a freestreamVelocity's updateCoeffs: at the assembly and wherever the patch is no longer updated(),
        // from the value the last evaluate left on it, before this call's evaluate (inter_freestream_cpp.cuh)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateFreestreamValueFraction(f.U.boundary, f.U, fvp);
        }
        // the flow-rate outlets' and the extrapolated flowRateInletVelocity's updateCoeffs, from U's face cells as they
        // stand, at the instants outletPhaseMeanVelocity's runs: not where the patch is still updated()
        // (ScaledProfileVelocityPatchField, updateScaledProfilePatches)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateScaledProfilePatches(f.U, f.rhoBnd, fvp);
        }
        // advective's and acousticWaveTransmissive's updateCoeffs (advectiveFvPatchField.C:171-319): refValue and
        // valueFraction from the step's old-time patch values and the flux pushFlux has just handed them, at the
        // momentum assembly (the fvMatrix constructor) and at each corrector's U.correctBoundaryConditions() that finds
        // the patch no longer updated() -- not at the one that still is (evaluateStillUpdated), whose evaluate blends with
        // the assembly's coefficients
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateAdvectivePatches(f.U, stepDeltaT);
        }
        // fixedShearStress's, pressureInletOutletParSlipVelocity's and pressurePIDControlInletVelocity's updateCoeffs at
        // the same instants, on U's cells since uDown and the flux pushFlux has just brought down
        // (inter_velocity_updates_cpp.cuh)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            if (velocityShear)
            {
                updateFixedShearStress(f.U, velocityNuEff(), fvp);
            }
            updateParSlip(f.U, f.phi.boundary, g, fvp);
            if (velocityPid)
            {
                updatePidControl(f.U, m, g, fvp, pidP, static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex),
                                 stepDeltaT);
            }
        }
        if (velocityPid && pForHooks && pForHooks->size() == static_cast<std::size_t>(m.nCells()))
        {
            pForHooks->copyTo(pidP);
        }
        // the mapped family's updateCoeffs (inter_mapped_cpp.cuh) at the same instants, in the boundary's order, on U's
        // cells since uDown and the flux pushFlux has just brought down; the internal-value pair's cells and
        // mappedVelocityFlux's flux go to the device here, before anything of the step reads them
        if (!mappedU.empty() && (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate))
        {
            mappedU.setTime(stepTime);
            // rho as the interfaceForces hook brought it down this outer corrector (device_inter_step.cu calls it before
            // the assembly's boundary update)
            mappedU.setWeightCells(&f.rho);
            const InterMappedU::Writes w = mappedU.update(
                call == DeviceUBoundaryCall::assembly,
                static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex),
                f.U,
                f.phi.boundary);
            if (!w.cells.empty())
            {
                if (mappedUCells[0] != &ux || mappedUCells[1] != &uy || mappedUCells[2] != &uz)
                {
                    throw std::runtime_error("brae interFoam: a mapped internal-value U patch writes U's cells, and the "
                                             "U hook was handed buffers that are not the step's own.");
                }
                // each cell once, with the host's value after every write (the last face, then the last patch, wins
                // as OpenFOAM's assignments in order leave it)
                std::vector<label> cells(w.cells);
                std::sort(cells.begin(), cells.end());
                cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
                std::vector<scalar> xyz;
                for (const label c : cells)
                {
                    const vector& v = f.U.internal[static_cast<std::size_t>(c)];
                    xyz.push_back(v.x);
                    xyz.push_back(v.y);
                    xyz.push_back(v.z);
                }
                DeviceBuffer<label> dc(cells);
                DeviceBuffer<scalar> dv(xyz);
                const int nw = static_cast<int>(cells.size());
                // the cells, and at the run's first assembly the old level OpenFOAM creates after the write (see
                // mappedUOld where it is declared)
                static const bool oldBefore = std::getenv("BRAE_CONTROL_MAPPED_OLD_BEFORE_WRITE") != nullptr;
                const bool toOld = call == DeviceUBoundaryCall::assembly && !mappedFirstAssemblyDone && !mappedUOldRead
                                && !oldBefore;
                if (toOld && (!mappedUOld[0] || mappedUOld[0]->size() != mappedUCells[0]->size()))
                {
                    throw std::runtime_error("brae interFoam: a mapped internal-value U patch's first write has no old-time "
                                             "level of U's size to reach.");
                }
                for (int level = 0; level < (toOld ? 2 : 1); ++level)
                {
                    DeviceBuffer<scalar>* const* to = level == 0 ? mappedUCells : mappedUOld;
                    scatterCellVectorKernel<<<(nw + 255)/256, 256, 0, cudaStreamPerThread>>>(
                        nw,
                        dc.data(),
                        dv.data(),
                        to[0]->data(),
                        to[1]->data(),
                        to[2]->data());
                    cudaCheck(cudaGetLastError(), "scatterCellVectorKernel");
                }
                cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "mapped internal-value write");
            }
            if (call == DeviceUBoundaryCall::assembly)
            {
                mappedFirstAssemblyDone = true;
            }
            for (const auto& q : w.phi)
            {
                // dPhiB holds the non-coupled patches in order (flattenPatches)
                std::size_t off = 0;
                for (std::size_t pi = 0; pi < q.first; ++pi)
                {
                    if (!isCoupledInterfaceType(fvp[pi].type))
                    {
                        off += static_cast<std::size_t>(fvp[pi].size);
                    }
                }
                if (off + q.second.size() > dPhiB.size())
                {
                    throw std::runtime_error("brae interFoam: mappedVelocityFlux's flux runs past phi's boundary array.");
                }
                cudaCheck(cudaMemcpy(dPhiB.data() + off, q.second.data(), q.second.size()*sizeof(scalar),
                                     cudaMemcpyHostToDevice),
                          "mappedVelocityFlux's flux");
            }
        }
        // the coded U patches (inter_coded_bc_cpp.cuh): their updateCoeffs at the momentum assembly (fvMatrix.C:396),
        // their evaluate at every U.correctBoundaryConditions() -- the one where OpenFOAM's are still updated() included,
        // which the redirect's flags carry -- on U's cells as f.U.internal holds them since uDown
        if (call == DeviceUBoundaryCall::assembly)
        {
            coded.uAssembly(stepTime, stepDeltaT);
        }
        else
        {
            coded.uEvaluate(stepTime, stepDeltaT);
        }
        // pEqn.H's `U = HbyA + ...` on a patch still updated() from the assembly, where a fixedValue class that
        // overrides operator= keeps the assigned value through the evaluate (fvPatchField::assignFromCellsWhileUpdated):
        // the cells' velocity, which f.U.internal holds since uDown
        if (call == DeviceUBoundaryCall::evaluateStillUpdated)
        {
            assignPatchesFromCellsWhileUpdated(f.U, fvp);
        }
        if (call != DeviceUBoundaryCall::assembly)
        {
            if (emptyLeft)
            {
                f.U.evaluateBoundaryWhere(notEmptyPatch);
                uEmptyStale = true;
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("  U boundary:%s the host does not evaluate an empty patch the GPU mirrors; "
                                "BRAE_CONTROL_U_EMPTY_HOST_EVALUATES=1 evaluates it at every call\n",
                                uEmptyPoison ? " [its host values POISONED with NaN]" : "");
                }
                if (uEmptyPoison)
                {
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (!emptyPatch(pi)) continue;
                        f.U.boundary[pi]->setValue(std::vector<vector>(
                            static_cast<std::size_t>(fvp[pi].size),
                            vector{std::numeric_limits<scalar>::quiet_NaN(),
                                   std::numeric_limits<scalar>::quiet_NaN(),
                                   std::numeric_limits<scalar>::quiet_NaN()}));
                    }
                }
            }
            else
            {
                f.U.evaluateBoundary();
                uEmptyStale = false;
            }
            // fluxCorrectedVelocity's evaluate past its zeroGradient one, at every U.correctBoundaryConditions()
            evaluateFluxCorrected(f.U, f.phi.boundary, g, fvp);
        }
        updateVelocityPatches(f.U, fvp);
        // U.boundaryFieldRef().updateCoeffs() for a flowRateInletVelocity, which the fvMatrix constructor
        // runs at every momentum assembly (fvMatrix.C:396): the rate at THIS time and, for a
        // massFlowRate, the field named `rho` on the patch, which in interFoam is the mixture's
        // (flowRateInletVelocity...C:201-237). The host driver does exactly this
        // (inter_driver_cpp.cu:715-720) and f.rhoBnd is the same blended boundary rho the device step
        // wrote; without it the inlet keeps the file's `value`, which on RAS/angledDuct is (0 0 0).
        // a uniformFixedValue over a time table the same way (inter_uniform_fixed_value_cpp.cuh), as the host
        // driver does at the same point
        updateUniformFixedValueTables(f.U, stepTime);
        // ...and a timeVaryingMappedFixedValue, its first mapped value or its boundaryData table at this time
        updateTimeVaryingMappedU(f.U, stepTime);
        // ...and the time uniformTotalPressure's p0 and rotatingTotalPressure's omega read at this step's pressure
        // assemblies (uniformTotalPressureFvPatchScalarField.C:151, rotatingTotalPressureFvPatchScalarField.C:108), and
        // the deltaT syringePressure and plenumPressure integrate their state over
        setPressureFamilyClock(f.p_rgh.boundary, stepTime, stepDeltaT);
        // ...and fanPressure's, which reads rpm and dm at it when nonDimensional
        interFoam::setFanPressureTime(f.p_rgh.boundary, stepTime);
        // ...and a condition still holding the file's `value` (buildInterFields' startFromValue) forms its own at the
        // first call, the assembly, as the host loop does there; every later call finds none pending. Not one held to the
        // first evaluate (startHeldToEvaluate: its updateCoeffs moves only its coefficients; this call's evaluate, or the
        // first corrector's, replaces its value)
        f.U.evaluateBoundaryWhere([&](std::size_t pi)
        {
            return f.U.boundary[pi]->startPending() && !f.U.boundary[pi]->startHeldToEvaluate();
        });
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.U.boundary[pi]->isFlowRateInlet())
            {
                f.U.boundary[pi]->updateFromDensity(f.rhoBnd[pi], stepTime);
            }
            // ...and a variableHeightFlowRateInletVelocity rebuilds itself there too, from the STORED
            // values of the phase field it names on this patch
            // (variableHeightFlowRateInletVelocityFvPatchVectorField.C:103-139), which is what the host
            // driver does at the same point (inter_driver_cpp.cu:722-735). f.alpha1's patch values are
            // the alpha hooks' last, which is the step's own alpha.
            if (f.U.boundary[pi]->isVariableHeightFlowRateInlet())
            {
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                {
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is a "
                        "variableHeightFlowRateInletVelocity naming `alpha "
                        + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `"
                        + f.alphaName + "`. OpenFOAM looks the named field up and stops without it.");
                }
                f.U.boundary[pi]->updateFromAlphaPatch(f.alpha1.boundary[pi]->value(), stepTime);
            }
            // ...and an interstitialInletVelocity, inletVelocity over the phase field it names, its stored values on
            // this patch (interstitialInletVelocityFvPatchVectorField.C:131-142), as the host driver does there
            if (f.U.boundary[pi]->isInterstitialInletVelocity())
            {
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                {
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is an interstitialInletVelocity naming `alpha "
                        + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `" + f.alphaName
                        + "`. OpenFOAM looks the named field up and stops without it.");
                }
                f.U.boundary[pi]->updateFromAlphaPatch(f.alpha1.boundary[pi]->value(), stepTime);
            }
        }
        // MRF.correctBoundaryVelocity(U), UEqn.H:1, where the host driver has it
        // (inter_driver_cpp.cu:741-745): it overwrites U's values on the INCLUDED patches with the frame
        // velocity Omega x (Cf - origin) (MRFZone.C:499-526), so it has to run on the HOST field the
        // snapshot below is taken from -- once dbU exists the values are already copied. This is the
        // same precondition rhoSimpleFoam's device arm states (rhoUEqn.cuh:72-75).
        if (!f.mrfZones.empty())
        {
            MRF::correctBoundaryVelocity(f.U, f.mrfZones, fvp);
        }
        // The boundary the last FULL build left in this same object keeps its geometry and masks, and only the
        // patches' state is built and uploaded (refreshDeviceVectorBoundaryState) -- where everything the other
        // arrays are built from is unchanged (deviceVectorBoundaryShape: a mesh that moves, or a cyclicACMI whose
        // open fraction moves, changes it and is rebuilt). MEASURED on RAS/DTCHull: the full build 16 ms a call,
        // three calls a step; the hook 76 ms a step before, 32 after. BRAE_CONTROL_U_BOUNDARY_FULL=1 builds it
        // whole every call -- the identity check's other arm; BRAE_CONTROL_U_BOUNDARY_STALE=1 skips the refresh --
        // its control.
        static const bool uBoundaryFull = std::getenv("BRAE_CONTROL_U_BOUNDARY_FULL") != nullptr;
        static const bool uBoundaryStale = std::getenv("BRAE_CONTROL_U_BOUNDARY_STALE") != nullptr;
        part.emplace("U hook: the device boundary's key");
        const std::vector<DeviceBoundaryRange>& ranges = plan.ranges;
        const std::size_t nBndAll = plan.nBndAll;
        const std::size_t nHostFaces = plan.nHostFaces;
        const bool emptyOnDevice = plan.emptyOnDevice;
        if (emptyOnDevice)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::printf("  U boundary: an empty patch's entries stay on the GPU, mirrored from its cells "
                            "(%zu of %zu boundary faces are the host's); BRAE_CONTROL_U_EMPTY_FROM_HOST=1 builds "
                            "and uploads them all\n", nHostFaces, nBndAll);
            }
        }
        const bool evaluated = call != DeviceUBoundaryCall::assembly;
        auto mirrorEmpty = [&](
            DeviceBuffer<scalar>& ox,
            DeviceBuffer<scalar>& oy,
            DeviceBuffer<scalar>& oz)
        {
            if (uEmptyNoMirror) return;
            const int nB = dm.nBndFaces;
            mirrorEmptyFacesKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                dm.bndCell.data(),
                ux.data(),
                uy.data(),
                uz.data(),
                ox.data(),
                oy.data(),
                oz.data());
            cudaCheck(cudaGetLastError(), "mirrorEmptyFacesKernel");
        };
        {
            // the key first, which is cheap: equal keys give equal non-state arrays (deviceVectorBoundaryShape),
            // so only the state is built; otherwise everything is, and checked against the last full build
            DeviceVectorBoundaryShape shape = deviceVectorBoundaryShape(f.U, fvp, g, emptyOnDevice);
            const bool sameShape = !uBoundaryFull && uBoundaryBuiltIn == &db && shape == uBoundaryBuiltShape
                                && uBoundaryBuiltEpoch == meshGeometryEpoch
                                && uBoundaryBuiltAddressing == dm.addressingId;
            if (sameShape)
            {
                part.emplace("U hook: the device boundary's state refreshed");
                if (!uBoundaryStale && emptyOnDevice)
                {
                    refreshDeviceVectorBoundaryState(
                        db,
                        deviceVectorBoundaryArrays(f.U, fvp, g, false, true, true),
                        &ranges);
                    if (evaluated)
                    {
                        mirrorEmpty(db.comp[0].refValue, db.comp[1].refValue, db.comp[2].refValue);
                    }
                    if (uEmptyCheck)
                    {
                        const DeviceVectorBoundaryHost all = deviceVectorBoundaryArrays(f.U, fvp, g, false, true);
                        for (int k = 0; k < 3; ++k)
                        {
                            sameOnDevice("refValue", k, db.comp[k].refValue, all.ref[k]);
                            sameOnDevice("valueFraction", k, db.comp[k].valueFraction, all.vf[k]);
                            sameOnDevice("refGrad", k, db.comp[k].refGrad, all.rg[k]);
                            sameOnDevice("the stored inletOutlet value", k, db.comp[k].ioStored, all.iost[k]);
                        }
                    }
                }
                else if (!uBoundaryStale)
                {
                    refreshDeviceVectorBoundaryState(db, deviceVectorBoundaryArrays(f.U, fvp, g, false, true));
                }
            }
            else
            {
                part.emplace("U hook: the device boundary built whole");
                uEmptyCurrent();
                db = uploadDeviceVectorBoundary(deviceVectorBoundaryArrays(f.U, fvp, g, false), nullptr, false);
                uBoundaryBuiltIn = &db;
                uBoundaryBuiltShape = std::move(shape);
                uBoundaryBuiltEpoch = meshGeometryEpoch;
                uBoundaryBuiltAddressing = dm.addressingId;
            }
        }
        part.reset();
        if (!ubOut) return;
        part.emplace("U hook: the patch values out");
        // AN `empty` PATCH'S ENTRIES ARE READ ON THE DEVICE, here and in the state arrays above: MEASURED with NaN
        // written over them, RAS/weirOverflow stops in its second step. brae's empty patch mirrors its cells
        // and the kernels' terms there vanish or cancel, so they have to stay current -- on the device, from the
        // device's own U (mirrorEmptyFacesKernel), where the buffers are already this step's.
        // AT THE ASSEMBLY THE VALUES ARE THE STORED ONES, and an empty patch's stored values are its cells' at the
        // last evaluate -- which are its cells' now where nothing has moved U since: the step's `ub` is new at
        // every step, so the assembly call uploaded every boundary face's value, 324,160 of them on
        // streamFunction for 4,160 that are not the mirror. So it mirrors too, on the faces the last evaluated
        // call mirrored on; the first call of a run and the first after the faces change go up whole, as before.
        // MEASURED 2026-10-06: the values out 1.2 -> 0.2 ms a step on streamFunction, the step 26.2 -> 24.8; the
        // bitwise check below passes at every call of all 42 tutorials (runs/bench/readers/census_u_hook).
        // BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE=1 uploads them whole at every assembly -- the identity gate's
        // other arm; the check below is the oracle at this call as at the others, and
        // BRAE_CONTROL_U_EMPTY_ASSEMBLY_STALE=1 its control here: the assembly's mirror is skipped, so the new
        // buffer's empty entries are whatever the pool handed over.
        static const bool assemblyWhole = std::getenv("BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE") != nullptr;
        static const bool assemblyStale = std::getenv("BRAE_CONTROL_U_EMPTY_ASSEMBLY_STALE") != nullptr;
        const bool mirrorsAtAssembly = !evaluated && !assemblyWhole && uMirroredOnce
                                    && uMirroredOnAddressing == dm.addressingId;
        if (emptyOnDevice && !evaluated && mirrorsAtAssembly)
        {
            for (int k = 0; k < 3; ++k)
            {
                ubOut[k].resize(nBndAll);
            }
        }
        if (emptyOnDevice && (evaluated || mirrorsAtAssembly) && ubOut[0].size() == nBndAll
         && ubOut[1].size() == nBndAll && ubOut[2].size() == nBndAll)
        {
            if (evaluated)
            {
                uMirroredOnAddressing = dm.addressingId;
                uMirroredOnce = true;
            }
            std::vector<scalar> pack(3*nHostFaces);
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
                for (const vector& u : f.U.boundary[pi]->value())
                {
                    pack[at] = u.x;
                    pack[nHostFaces + at] = u.y;
                    pack[2*nHostFaces + at] = u.z;
                    ++at;
                }
            }
            if (at != nHostFaces)
            {
                throw std::runtime_error("brae interFoam: U's patches do not hold a value a face.");
            }
            if (nHostFaces > 0)
            {
                uValuesStage.copyFrom(pack);
            }
            deviceScatterRuns(uValuesStage, nHostFaces, ranges, {&ubOut[0], &ubOut[1], &ubOut[2]}, {0, 1, 2});
            if (evaluated || !assemblyStale)
            {
                mirrorEmpty(ubOut[0], ubOut[1], ubOut[2]);
            }
            if (!evaluated)
            {
                static bool saidAssembly = false;
                if (!saidAssembly)
                {
                    saidAssembly = true;
                    std::printf("  U boundary: at the momentum assembly an empty patch's stored values are mirrored "
                                "on the GPU too, and only the other patches' go up; "
                                "BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE=1 uploads every face's\n");
                    if (assemblyStale)
                    {
                        std::printf("  *** CONTROL MODE: the assembly's mirror is skipped. This run is "
                                    "deliberately wrong. ***\n");
                    }
                }
            }
            if (uEmptyCheck)
            {
                std::vector<scalar> all[3];
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    for (const vector& u : f.U.boundary[pi]->value())
                    {
                        all[0].push_back(u.x);
                        all[1].push_back(u.y);
                        all[2].push_back(u.z);
                    }
                }
                for (int k = 0; k < 3; ++k)
                {
                    sameOnDevice(evaluated ? "the patch values" : "the stored patch values at the assembly", k,
                                 ubOut[k], all[k]);
                }
            }
            part.reset();
            return;
        }
        uEmptyCurrent();
        std::vector<scalar> bx, by, bz;
        std::size_t nOut = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!isCoupledInterfaceType(fvp[pi].type)) nOut += static_cast<std::size_t>(fvp[pi].size);
        }
        bx.reserve(nOut);
        by.reserve(nOut);
        bz.reserve(nOut);
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            for (const vector& u : f.U.boundary[pi]->value())
            {
                bx.push_back(u.x);
                by.push_back(u.y);
                bz.push_back(u.z);
            }
        }
        ubOut[0].copyFrom(bx);
        ubOut[1].copyFrom(by);
        ubOut[2].copyFrom(bz);
        part.reset();
    };
    H.interfaceForces =
        [&](const DeviceBuffer<scalar>& a, const DeviceBuffer<scalar>& Kd,
            const DeviceBuffer<scalar>& rd, const DeviceBuffer<scalar>& rhoBd,
            DeviceBuffer<scalar>& stf, DeviceBuffer<scalar>& snRho,
            DeviceBuffer<scalar>& nuC, DeviceBuffer<scalar>& nuB, DeviceBuffer<scalar>& snP)
    {
        interPhase::Nested timed("hook interfaceForces");
        // ...and NOT alpha's boundary: alphaEqnSubCycle.H evaluates alpha nowhere after the sub-cycle,
        // and the alpha step's last hook left f.alpha1's patch values as OpenFOAM's stand -- after a
        // relaxed corrector that is an ASSIGNMENT, which an evaluate here overwrote (the host driver
        // dropped the same line, inter_driver_cpp.cu's alphaSubCycle stage). MEASURED on
        // RAS/electrostaticDeposition at step two: 240 variableHeightFlowRate faces 5.1256e-10 from the
        // value OpenFOAM wrote, exactly on its owner cell.
        // THE OPENING BAFFLES' UPDATE, here: UEqn.H's first term, fvm::ddt(rho, U), constructs U's fvMatrix, whose
        // constructor runs U's updateCoeffs (fvMatrix.C:396) and so moves the areas -- after the alpha step and
        // mixture.correct() (interFoam.C), which read the last step's, and before surfaceTensionForce(), snGrad(rho) and
        // snGrad(p_rgh), whose corrected snGrad reads the gradient and so the new ones. This hook forms those three.
        if (baffleUpdate)
        {
            baffleUpdate();
        }
        std::optional<interPhase::Nested> forcesPart;
        forcesPart.emplace("forces hook: alpha, K and rho down");
        a.copyTo(f.alpha1.internal);
        Kd.copyTo(f.K);
        rd.copyTo(f.rho);
        forcesPart.reset();
        // THE FACE LOOPS ON THE DEVICE where no pair is in them: the internal faces of the surface-tension
        // flux and of snGrad(rho) by the kernels above, the patch faces by the host's own branch. MEASURED on
        // RAS/DTCHull (845,536 cells): this hook 57 ms a step on the host, of which snGrad(rho) and its upload
        // 25, snGrad(alpha) 12 and the flux's product and upload 11. BRAE_CONTROL_FORCES_HOST=1 keeps the host's
        // whole -- the identity check's other arm.
        // ...AND WHERE ONE IS (2026-10-05): the gradient takes the pair's terms (deviceGradOf's cyc), the patch
        // faces the host forms are the uncoupled ones, and the pair's own faces are the device's -- snGrad
        // across the pair (deviceCyclicSnGrad) and sigma*K interpolated on its weights. A coupled mesh took the
        // host's whole: MEASURED on RAS/mixerVesselAMI (894,950 cells), snGrad(alpha) 33.8 and snGrad(rho) 39.0
        // ms a step. BRAE_CONTROL_FORCES_PAIR_HOST=1 keeps a coupled mesh on the host, as before.
        static const bool forcesPairHost = std::getenv("BRAE_CONTROL_FORCES_PAIR_HOST") != nullptr;
        // ...not where a correction's gradient is cell-limited: the limiter's range across a pair is the
        // caller's to supply (deviceGradOf), and this hook does not
        const bool limitedAcrossPair = f.snGradScheme.corrected
                                    && (f.gradAlpha1.cellLimitK > scalar(0) || f.gradRho.cellLimitK > scalar(0));
        const bool pairOnDevice = !cyclics.empty() && cycForHooks != nullptr && !forcesPairHost
                               && !limitedAcrossPair;
        const bool forcesOnDevice = (cyclics.empty() || pairOnDevice)
                                 && std::getenv("BRAE_CONTROL_FORCES_HOST") == nullptr;
        // BRAE_CONTROL_FORCES_NO_CORRECTION=1 drops the non-orthogonal correction from the device's face loop --
        // the identity gate's control, which has to show the comparison can fail
        static const bool forcesNoCorrection = std::getenv("BRAE_CONTROL_FORCES_NO_CORRECTION") != nullptr;
        const bool snCorrD = f.snGradScheme.corrected;
        const scalar snLimD = f.snGradScheme.limitCoeff;
        const bool snNonOrthD = f.snGradScheme.nonOrthCoeffs;
        const int blocksIf = (nIf + 255)/256;
        auto deviceSnGradInternal = [&](
            const DeviceBuffer<scalar>& v,
            const DeviceBuffer<scalar>& bval,
            const GradChoice& gradChoice,
            DeviceBuffer<scalar>& gx,
            DeviceBuffer<scalar>& gy,
            DeviceBuffer<scalar>& gz,
            DeviceBuffer<scalar>& out)
        {
            out.resize(static_cast<std::size_t>(nIf));
            if (snCorrD)
            {
                deviceGradOf(dm, v, bval, gradChoice.leastSquares, gradChoice.cellLimitK, gx, gy, gz,
                             pairOnDevice ? cycForHooks : nullptr);
                // a Gauss gradient's terms on the pair's faces are the caller's to add (deviceGradOf hands the
                // pair to the least-squares scheme alone), as the alpha step adds them
                if (pairOnDevice && !gradChoice.leastSquares)
                {
                    deviceCyclicAddGrad(*cycForHooks, v, dm.V, gx, gy, gz);
                }
            }
            const DeviceBuffer<scalar>& dcf = (snCorrD || snNonOrthD) ? dm.nonOrthDc : dm.dc;
            snGradInternalKernel<<<blocksIf, 256>>>(
                nIf, dm.owner.data(), dm.nei.data(), dcf.data(), v.data(), dm.w.data(),
                snCorrD ? gx.data() : nullptr, snCorrD ? gy.data() : nullptr, snCorrD ? gz.data() : nullptr,
                dm.corrVecX.data(), dm.corrVecY.data(), dm.corrVecZ.data(),
                (snCorrD && !forcesNoCorrection) ? 1 : 0, snLimD, out.data());
            cudaCheck(cudaGetLastError(), "snGradInternal");
        };
        auto appendBoundary = [&](DeviceBuffer<scalar>& full, const DeviceBuffer<scalar>& internal,
                                  const std::vector<scalar>& bnd)
        {
            full.resize(static_cast<std::size_t>(nIf) + bnd.size());
            cudaCheck(cudaMemcpyAsync(full.data(), internal.data(), static_cast<std::size_t>(nIf)*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), "forces internal copy");
            if (!bnd.empty())
            {
                cudaCheck(cudaMemcpyAsync(full.data() + nIf, bnd.data(), bnd.size()*sizeof(scalar),
                                          cudaMemcpyHostToDevice, cudaStreamPerThread), "forces boundary copy");
                cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "forces boundary sync");
            }
        };
        // ...and with an empty patch's entries kept on the GPU (hooksEmptyPlan): the other patches' run by run,
        // the caller's kernel after it
        const HooksEmptyPlan ep = hooksEmptyPlan();
        auto appendBoundaryRuns = [&](
            DeviceBuffer<scalar>& full,
            const DeviceBuffer<scalar>& internal,
            const std::vector<scalar>& packed,
            const char* what)
        {
            full.resize(static_cast<std::size_t>(nIf) + ep.nBndAll);
            cudaCheck(cudaMemcpyAsync(full.data(), internal.data(), static_cast<std::size_t>(nIf)*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), "forces internal copy");
            runsUp(full.data() + nIf, packed, ep, what);
        };
        // a scalar's patch values for a corrected snGrad's gradient, the one reader (deviceSnGradInternal)
        auto valuesForGradient = [&](
            const GeometricField<scalar>& vf,
            const DeviceBuffer<scalar>& cells,
            const char* name,
            DeviceBuffer<scalar>& bval)
        {
            if (!ep.kept)
            {
                bval.copyFrom(patchValues(vf, fvp));
                return;
            }
            if (!snCorrD) return;
            bval.resize(ep.nBndAll);
            runsUp(bval.data(), packValues(vf), ep, "a field's patch values for its gradient");
            emptyMirror(bval.data(), cells, name);
        };
        // BRAE_CONTROL_FORCES_CHECK=1: the host's whole as well, and every face compared -- internal, patch and
        // pair. Within a bound relative to each field's largest value: the device's sums differ from the host's
        // in a last bit, and a coupled mesh's runs cannot be compared file for file.
        static const bool forcesCheck = std::getenv("BRAE_CONTROL_FORCES_CHECK") != nullptr;
        // `floor`: an absolute allowance beside the relative one. A pair's snGrad is dc*(pnf - p_own) with pnf a
        // weighted sum over the other side; where the field is uniform that is the sum's rounding and nothing
        // else, the same size on the host and on the device and not the same number -- MEASURED on
        // RAS/mixerVesselAMI's first step, snGrad(p_rgh) on the pair -8.4e-09 for -2.1e-08 with p_rgh at rest.
        // pairFloor(field) is eight rounding units of the field's largest value times the pair's largest dc.
        const auto pairFloor = [&](const std::vector<scalar>& cells)
        {
            scalar largest = 0;
            for (const scalar v : cells)
            {
                largest = std::max(largest, std::abs(v));
            }
            scalar dcMax = 0;
            for (const FvPatch& q : fvp)
            {
                if (!q.coupled) continue;
                for (const scalar d : q.nonOrthDeltaCoeffs)
                {
                    dcMax = std::max(dcMax, std::abs(d));
                }
            }
            return scalar(8)*std::numeric_limits<scalar>::epsilon()*largest*dcMax;
        };
        const auto held = [](
            const char* what,
            const DeviceBuffer<scalar>& have,
            const std::vector<scalar>& want,
            scalar floor = scalar(0))
        {
            const std::vector<scalar> h = have.host();
            if (h.size() != want.size())
            {
                throw std::runtime_error(std::string("brae interFoam: BRAE_CONTROL_FORCES_CHECK: ") + what
                                         + " has " + std::to_string(h.size()) + " faces on the device and "
                                         + std::to_string(want.size()) + " on the host.");
            }
            scalar largest = 0;
            scalar widest = 0;
            std::size_t at = 0;
            for (std::size_t i = 0; i < want.size(); ++i)
            {
                largest = std::max(largest, std::abs(want[i]));
                if (std::abs(h[i] - want[i]) > widest)
                {
                    widest = std::abs(h[i] - want[i]);
                    at = i;
                }
            }
            static std::map<std::string, scalar> seen;
            const scalar ratio = largest > 0 ? widest/largest : scalar(0);
            if (ratio > seen[what])
            {
                seen[what] = ratio;
                std::printf("  forces check: %s, the widest gap so far %.3e of its largest %.3e\n", what,
                            widest, largest);
            }
            // MEASURED on RAS/mixerVesselAMI over two steps, the widest gap of each as a part of its
            // largest value: the flux 5.3e-17, snGrad(rho) 1.1e-16, the flux on the pair 1.9e-14,
            // snGrad(rho) on the pair 2.7e-13. The bound is a decade above the widest of the four. With
            // the correction dropped from the device's face loops the flux is 2.2e-01 off.
            if (widest > scalar(3e-12)*largest + floor)
            {
                char buf[300];
                std::snprintf(buf, sizeof(buf),
                              "brae interFoam: BRAE_CONTROL_FORCES_CHECK: %s, face %zu is %.17g on the "
                              "device and %.17g on the host (largest %.3e).", what, at, h[at], want[at],
                              largest);
                throw std::runtime_error(buf);
            }
        };
        if (forcesOnDevice)
        {
            // surfaceTensionForce() = interpolate(sigma*K)*snGrad(alpha1)
            forcesPart.emplace("forces hook (device): the surface-tension flux");
            DeviceBuffer<scalar> alphaBval;
            valuesForGradient(f.alpha1, a, "alpha", alphaBval);
            DeviceBuffer<scalar> stfInternal;
            DeviceBuffer<scalar> gAx;
            DeviceBuffer<scalar> gAy;
            DeviceBuffer<scalar> gAz;
            deviceSnGradInternal(a, alphaBval, f.gradAlpha1, gAx, gAy, gAz, stfInternal);
            surfaceTensionInternalKernel<<<blocksIf, 256>>>(
                nIf, dm.owner.data(), dm.nei.data(), dm.w.data(), Kd.data(), f.interface.sigma, stfInternal.data());
            cudaCheck(cudaGetLastError(), "surfaceTensionInternal");
            const auto stfBoundary = [&](bool skipEmpty)
            {
                const std::vector<scalar> snAB = snGradBoundary(f.alpha1, fvp, true, skipEmpty);
                std::vector<scalar> stfB(snAB.size());
                std::size_t k = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    if (skipEmpty && fvp[pi].type == "empty") continue;
                    for (label i = 0; i < fvp[pi].size; ++i, ++k)
                    {
                        const scalar sKb = f.interface.sigma*f.K[static_cast<std::size_t>(fvp[pi].faceCells[i])];
                        stfB[k] = sKb*snAB[k];
                    }
                }
                return stfB;
            };
            if (ep.kept)
            {
                appendBoundaryRuns(stf, stfInternal, stfBoundary(true), "the surface-tension flux");
                emptyCellTimesZero(stf.data() + nIf, Kd, f.interface.sigma, "flux");
                if (hooksEmptyCheck)
                {
                    hooksHeld("the surface-tension flux's patch faces", stf, static_cast<std::size_t>(nIf),
                              stfBoundary(false));
                }
            }
            else
            {
                appendBoundary(stf, stfInternal, stfBoundary(false));
            }
            if (pairOnDevice)
            {
                // ...and on the pair's faces: interpolate(sigma*K) on the pair's weights times snGrad(alpha)
                // across it, what fvc::interpolate and fvc::snGrad fill a coupled patch with
                const int nPairFaces = cycForHooks->n;
                DeviceBuffer<scalar> sKd(static_cast<std::size_t>(m.nCells()));
                scaledCopyKernel<<<(m.nCells() + 255)/256, 256>>>(m.nCells(), f.interface.sigma, Kd.data(),
                                                                  sKd.data());
                cudaCheck(cudaGetLastError(), "sigma*K");
                DeviceBuffer<scalar> sKfPair;
                deviceCyclicFaceValue(*cycForHooks, sKd, sKfPair);
                DeviceBuffer<scalar> snAPair;
                deviceCyclicSnGrad(*cycForHooks, a, gAx, gAy, gAz, snCorrD && !forcesNoCorrection, snLimD,
                                   snNonOrthD, snAPair);
                dStfIf.resize(static_cast<std::size_t>(nPairFaces));
                if (nPairFaces > 0)
                {
                    faceProductKernel<<<(nPairFaces + 255)/256, 256>>>(nPairFaces, sKfPair.data(), snAPair.data(),
                                                                      dStfIf.data());
                    cudaCheck(cudaGetLastError(), "the pair's surface-tension flux");
                }
            }

            // rho's CALCULATED patch values, from the device's own blend -- see the host branch below, whose
            // walk this is: the device's boundary array has no coupled patch in it, and a coupled patch's rho is
            // its two cells interpolated
            forcesPart.emplace("forces hook (device): snGrad(rho)");
            // ...straight into the list the closure and the writer read after the step, the patches that are
            // not empty run by run where an empty patch's entries stay on the GPU: its list keeps its size and
            // is read by nobody (the poison says so)
            const bool rhoByRuns = ep.kept && !hooksEmptyCheck;
            unflatten(rhoBd, stepRhoBnd, !rhoByRuns, hooksEmptyPoison);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const FvPatch& q = fvp[pi];
                if (!isCoupledInterfaceType(q.type)) continue;
                stepRhoBnd[pi].resize(static_cast<std::size_t>(q.size));
                for (label i = 0; i < q.size; ++i)
                {
                    stepRhoBnd[pi][static_cast<std::size_t>(i)] = coupledLinear(q, i, f.rho);
                }
            }
            if (deviceClosure)
            {
                deviceCopy(dStepRhoBnd, rhoBd);
            }
            const GeometricField<scalar> rhoF = rhoWithPatchValues(f.rho, stepRhoBnd, fvp, !rhoByRuns);
            DeviceBuffer<scalar> snRhoInternal;
            DeviceBuffer<scalar> gRx;
            DeviceBuffer<scalar> gRy;
            DeviceBuffer<scalar> gRz;
            deviceSnGradInternal(rd, rhoBd, f.gradRho, gRx, gRy, gRz, snRhoInternal);
            if (ep.kept)
            {
                appendBoundaryRuns(snRho, snRhoInternal, snGradBoundary(rhoF, fvp, true, true), "snGrad(rho)");
                emptySet(snRho.data() + nIf, scalar(0), "snGradRho");
                if (hooksEmptyCheck)
                {
                    hooksHeld("snGrad(rho)'s patch faces", snRho, static_cast<std::size_t>(nIf),
                              snGradBoundary(rhoF, fvp, true));
                }
            }
            else
            {
                appendBoundary(snRho, snRhoInternal, snGradBoundary(rhoF, fvp, true));
            }
            if (pairOnDevice)
            {
                deviceCyclicSnGrad(*cycForHooks, rd, gRx, gRy, gRz, snCorrD && !forcesNoCorrection, snLimD,
                                   snNonOrthD, dSnRhoIf);
            }
            if (forcesCheck)
            {
                forcesPart.emplace("forces hook: BRAE_CONTROL_FORCES_CHECK");
                std::vector<scalar> sK;
                interfaceProps::sigmaK(f.K, f.interface.sigma, sK);
                const SurfaceScalarField sKf = fvc::interpolate(sK, m, g, fvp);
                const SurfaceScalarField snA = fvc::snGrad(f.alpha1, m, g, fvp, snCorrD,
                                                           f.gradAlpha1.leastSquares, f.gradAlpha1.cellLimitK,
                                                           snLimD, snNonOrthD);
                SurfaceScalarField t;
                t.internal.resize(static_cast<std::size_t>(nIf));
                for (label i = 0; i < nIf; ++i)
                {
                    t.internal[i] = sKf.internal[i]*snA.internal[i];
                }
                t.boundary.resize(fvp.size());
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        t.boundary[pi].push_back(sKf.boundary[pi][i]*snA.boundary[pi][i]);
                    }
                }
                const SurfaceScalarField snRhoF = fvc::snGrad(rhoF, m, g, fvp, snCorrD, f.gradRho.leastSquares,
                                                              f.gradRho.cellLimitK, snLimD, snNonOrthD);
                held("the surface-tension flux", stf, fullFace(t, fvp));
                held("snGrad(rho)", snRho, fullFace(snRhoF, fvp));
                if (pairOnDevice)
                {
                    held("the surface-tension flux on the pair", dStfIf, coupledFace(t, cyclics));
                    held("snGrad(rho) on the pair", dSnRhoIf, coupledFace(snRhoF, cyclics), pairFloor(f.rho));
                }
            }
        }
        else
        {
            // surfaceTensionForce() = interpolate(sigma*K)*snGrad(alpha1), boundary INCLUDED -- at a
            // contact-angle wall that boundary term is the contact angle's only route into the equations.
            forcesPart.emplace("forces hook (host): interpolate(sigma*K)");
            std::vector<scalar> sK;
            interfaceProps::sigmaK(f.K, f.interface.sigma, sK);
            const SurfaceScalarField sKf = fvc::interpolate(sK, m, g, fvp);
            // ...under the case's snGradSchemes, each correction through that field's own gradSchemes entry,
            // as the host driver takes them (inter_driver_cpp.cu, the UEqn stage). This read `false` -- the
            // orthogonal form -- whatever the case said; the mesh refusal below kept that from being a
            // silent substitution, and the three calls here are what lifts it.
            const bool snCorr = f.snGradScheme.corrected;
            const scalar snLim = f.snGradScheme.limitCoeff;
            // ...and WHICH delta coefficients: `uncorrected` and `limited 0` take nonOrthDeltaCoeffs
            // without the correction (uncorrectedSnGrad.H:113-119), which `orthogonal` does not
            const bool snNonOrth = f.snGradScheme.nonOrthCoeffs;
            // (the host's gradient reads every patch's value: an empty patch's, left to the GPU, first)
            if (ep.kept && !hooksEmptyCheck)
            {
                hooksHostWhole();
            }
            forcesPart.emplace("forces hook (host): snGrad(alpha), its gradient with it");
            const SurfaceScalarField snA = fvc::snGrad(f.alpha1, m, g, fvp, snCorr,
                                                       f.gradAlpha1.leastSquares, f.gradAlpha1.cellLimitK, snLim,
                                                       snNonOrth);
            forcesPart.emplace("forces hook (host): the surface-tension flux and its upload");
            SurfaceScalarField t;
            t.internal.resize(static_cast<std::size_t>(nIf));
            for (label i = 0; i < nIf; ++i) t.internal[i] = sKf.internal[i]*snA.internal[i];
            t.boundary.resize(fvp.size());
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                for (label i = 0; i < fvp[pi].size; ++i)
                    t.boundary[pi].push_back(sKf.boundary[pi][i]*snA.boundary[pi][i]);
            stf.copyFrom(fullFace(t, fvp));
            // ...and its half ON THE PAIR, which fullFace drops because the device's boundary arrays
            // exclude coupled patches. fvc::interpolate and fvc::snGrad both fill a coupled patch above,
            // so this is the same number the host reference reads there.
            if (!cyclics.empty()) dStfIf.copyFrom(coupledFace(t, cyclics));

            // rho's CALCULATED patch values, from the device's own blend (which carries alpha2's
            // one-pass-older patch values) -- not a zeroGradient copy. See rhoWithPatchValues.
            forcesPart.emplace("forces hook (host): rho's patch values");
            std::vector<scalar> rbFlat;
            rhoBd.copyTo(rbFlat);
            std::vector<std::vector<scalar>> rb(fvp.size());
            {
                // THE DEVICE'S BOUNDARY ARRAY HAS NO COUPLED PATCHES IN IT (device_mesh.cuh:41-44), so
                // walking every patch here reads the wrong faces for every patch after the first coupled
                // one and past the end of the array at the last. MEASURED on validation/interFoamCyclic,
                // where it put rho's wall values on the pair: p_rgh's shape 2.4e+02 of 1.6e+03 away from
                // the host at the FIRST step, with alpha still identical; damBreak, which has no pair,
                // read 5.3e-12 at the same point. A coupled patch's rho is its own two cells interpolated,
                // which is what its patch field returns and what rhoWithPatchValues builds there.
                std::size_t off = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    const FvPatch& q = fvp[pi];
                    const std::size_t n = static_cast<std::size_t>(q.size);
                    if (isCoupledInterfaceType(q.type))
                    {
                        rb[pi].resize(n);
                        for (label i = 0; i < q.size; ++i)
                        {
                            rb[pi][static_cast<std::size_t>(i)] = coupledLinear(q, i, f.rho);
                        }
                        continue;
                    }
                    rb[pi].assign(rbFlat.begin() + off, rbFlat.begin() + off + n);
                    off += n;
                }
            }
            // ...kept: the closure reads rho's patch values after the step, and these are the device's
            stepRhoBnd = rb;
            if (deviceClosure)
            {
                deviceCopy(dStepRhoBnd, rhoBd);
            }
            forcesPart.emplace("forces hook (host): snGrad(rho), its gradient with it, and the upload");
            const GeometricField<scalar> rhoF = rhoWithPatchValues(f.rho, rb, fvp);
            const SurfaceScalarField snRhoF = fvc::snGrad(rhoF, m, g, fvp, snCorr, f.gradRho.leastSquares,
                                                          f.gradRho.cellLimitK, snLim, snNonOrth);
            snRho.copyFrom(fullFace(snRhoF, fvp));
            if (!cyclics.empty()) dSnRhoIf.copyFrom(coupledFace(snRhoF, cyclics));
        }

        // the mixture's own nu. NOTE mixtureNu's second argument is mu, not alpha2.
        forcesPart.emplace("forces hook: the mixture's mu and nu, the pair's share, nu up");
        cpu::twoPhase::mixtureMu(f.alpha1.internal, f.mixture.phases, f.mu);
        cpu::twoPhase::mixtureNu(f.alpha1.internal, f.mu, f.mixture.phases, f.nu);
        // ...and the COUPLED patches' share of the mixture boundary, which is the two CELLS'
        // interpolated (updateMixtureBoundary's coupled branch, inter_case_cpp.cu:141-163) and so is
        // only as current as f.rho, f.mu and f.nu -- which this hook has just rebuilt. The alpha hook
        // ran updateMixtureBoundary one stage earlier, on the PREVIOUS step's cell fields, and its
        // ordering there is deliberate: a contact-angle wall must be blended before the curvature
        // pass moves alpha's patch value. So only the pair is refreshed here, where the host's single
        // call already has current cells (inter_driver_cpp.cu:552).
        //
        // MEASURED on validation/interFoamCyclic's `jump` profile, where porousBafflePressure reads
        // exactly these patch values: without this the device's nu and rho on the pair stayed at their
        // step-one values (nu 7.90e-06 against the host's 1.08e-06 at step two), the jump came out 1%
        // wrong on its largest face, and U was 3.8e-03 from the host by step ten.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!fvp[pi].coupled) continue;
            const std::size_t n = f.rhoBnd.size() > pi ? f.rhoBnd[pi].size() : 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label k = static_cast<label>(i);
                f.rhoBnd[pi][i] = coupledLinear(fvp[pi], k, f.rho);
                f.muBnd[pi][i]  = coupledLinear(fvp[pi], k, f.mu);
                f.nuBnd[pi][i]  = coupledLinear(fvp[pi], k, f.nu);
            }
        }
        // f.nuBnd is the alpha hook's, taken BEFORE its curvature pass. Rebuilding it here would read
        // alpha's patch values one contact-angle pass too late.
        // nuEff = nut + nu: the mixture's nu alone on a laminar case. nut is the closure's, as the
        // LAST step's correct() left it -- or validate()'s, or the case file's, at the first.
        // ...its patch values the other patches' alone where an empty patch's entries stay on the GPU, and an
        // empty face's the cell's nu just uploaded: the mixture's boundary there was nu of the cell's alpha
        const auto nuBoundaryUp = [&](const std::vector<std::vector<scalar>>& lists)
        {
            if (!ep.kept)
            {
                nuB.copyFrom(flattenPatches(lists, fvp));
                return;
            }
            nuB.resize(ep.nBndAll);
            runsUp(nuB.data(), packLists(lists), ep, "nu's patch values");
            emptyMirror(nuB.data(), nuC, "nu");
            if (hooksEmptyCheck)
            {
                hooksHeld("nu's patch values", nuB, 0, flattenPatches(lists, fvp));
            }
        };
        if (deviceClosure)
        {
            // the mixture's nu alone: the step adds the device's nut (DeviceInterStepControls::nutCell)
            nuC.copyFrom(f.nu);
            nuBoundaryUp(f.nuBnd);
            deviceCopy(dStepNu, nuC);
            deviceCopy(dStepNuBnd, nuB);
        }
        else if (!f.turbulence.on && ep.kept)
        {
            // laminar: nuEff IS the mixture's nu (interNuEff copies both lists and returns)
            nuC.copyFrom(f.nu);
            nuBoundaryUp(f.nuBnd);
        }
        else
        {
            std::vector<scalar> nuEff;
            std::vector<std::vector<scalar>> nuEffB;
            interNuEff(f.turbulence, f.nu, f.nuBnd, nuEff, nuEffB);
            nuC.copyFrom(nuEff);
            nuBoundaryUp(nuEffB);
        }

        // snGrad(p_rgh) is read ONLY when the case runs a momentum predictor; it is explicit there and
        // implicit in the pressure equation, and carrying it into both would count it twice.
        forcesPart.emplace("forces hook: snGrad(p_rgh) for the momentum predictor");
        if (f.momentumPredictorOn)
        {
            // the gradient the last constrainPressure left, and zero only before the first -- see the
            // host driver's UEqn stage for what zeroing it every step cost
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!f.p_rgh.boundary[pi]->updateableSnGrad()) continue;
                if (f.p_rgh.boundary[pi]->snGradEverSet()) continue;
                f.p_rgh.boundary[pi]->updateSnGrad(
                    std::vector<scalar>(static_cast<std::size_t>(fvp[pi].size), scalar(0)));
            }
            // ON THE DEVICE, as the two above: the internal faces by the kernel on the device's own p_rgh, the
            // uncoupled patch faces by the host (the same gradient coefficients fvc::snGrad reads), a pair's
            // faces by deviceCyclicSnGrad. It was the host's whole on every mesh: MEASURED on
            // RAS/mixerVesselAMI, 38.6 ms a step. NOT where a jump crosses a pair (the neighbour value is then
            // the cell's less the jump, which the pair's kernel does not carry), nor where the correction's
            // gradient is cell-limited across a pair. BRAE_CONTROL_FORCES_PRGH_HOST=1 keeps the host's.
            static const bool prghHost = std::getenv("BRAE_CONTROL_FORCES_PRGH_HOST") != nullptr;
            bool pairJump = false;
            for (const CyclicInterface& c : cyclics)
            {
                const std::vector<scalar>* j = f.p_rgh.boundary[static_cast<std::size_t>(c.patch)]->coupledJump();
                if (j && !j->empty()) pairJump = true;
            }
            const bool prghLimitedAcrossPair = !cyclics.empty() && f.snGradScheme.corrected
                                            && f.gradPrgh.cellLimitK > scalar(0);
            const bool prghOnDevice = !prghHost && forcesOnDevice && prghForHooks != nullptr
                                   && prghForHooks->size() == static_cast<std::size_t>(m.nCells())
                                   && !pairJump && !prghLimitedAcrossPair;
            if (prghOnDevice)
            {
                DeviceBuffer<scalar> pBval;
                valuesForGradient(f.p_rgh, *prghForHooks, "prgh", pBval);
                DeviceBuffer<scalar> snPInternal;
                DeviceBuffer<scalar> gPx;
                DeviceBuffer<scalar> gPy;
                DeviceBuffer<scalar> gPz;
                deviceSnGradInternal(*prghForHooks, pBval, f.gradPrgh, gPx, gPy, gPz, snPInternal);
                if (ep.kept)
                {
                    appendBoundaryRuns(snP, snPInternal, snGradBoundary(f.p_rgh, fvp, true, true), "snGrad(p_rgh)");
                    emptySet(snP.data() + nIf, scalar(0), "snGradPrgh");
                    if (hooksEmptyCheck)
                    {
                        hooksHeld("snGrad(p_rgh)'s patch faces", snP, static_cast<std::size_t>(nIf),
                                  snGradBoundary(f.p_rgh, fvp, true));
                    }
                }
                else
                {
                    appendBoundary(snP, snPInternal, snGradBoundary(f.p_rgh, fvp, true));
                }
                if (pairOnDevice)
                {
                    deviceCyclicSnGrad(*cycForHooks, *prghForHooks, gPx, gPy, gPz,
                                       f.snGradScheme.corrected && !forcesNoCorrection, f.snGradScheme.limitCoeff,
                                       f.snGradScheme.nonOrthCoeffs, dSnPrghIf);
                }
                if (forcesCheck)
                {
                    const SurfaceScalarField snPF = fvc::snGrad(f.p_rgh, m, g, fvp, f.snGradScheme.corrected,
                                                                f.gradPrgh.leastSquares, f.gradPrgh.cellLimitK,
                                                                f.snGradScheme.limitCoeff,
                                                                f.snGradScheme.nonOrthCoeffs);
                    held("snGrad(p_rgh)", snP, fullFace(snPF, fvp));
                    if (pairOnDevice)
                    {
                        held("snGrad(p_rgh) on the pair", dSnPrghIf, coupledFace(snPF, cyclics),
                             pairFloor(f.p_rgh.internal));
                    }
                }
            }
            else
            {
                const SurfaceScalarField snPF = fvc::snGrad(f.p_rgh, m, g, fvp, f.snGradScheme.corrected,
                                                            f.gradPrgh.leastSquares, f.gradPrgh.cellLimitK,
                                                            f.snGradScheme.limitCoeff,
                                                            f.snGradScheme.nonOrthCoeffs);
                snP.copyFrom(fullFace(snPF, fvp));
                if (!cyclics.empty()) dSnPrghIf.copyFrom(coupledFace(snPF, cyclics));
            }
        }
        else snP.resize(0);
    };
    // the pressure hooks' switches (the comment in pressureCoeffs says what each does)
    static const bool pEmptyFromHost = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST") != nullptr;
    static const bool pEmptyCheck = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_CHECK") != nullptr;
    static const bool pEmptyCoeffsWrong = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_COEFFS_WRONG") != nullptr;
    static const bool pEmptyNoMirror = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_NO_MIRROR") != nullptr;
    // THE HOST'S PATCHES GO DOWN AND UP A RUN AT A TIME. The hooks below copied each patch's faces between the
    // device's boundary arrays and the host on their own -- two copies down and two up a patch in pressureCoeffs,
    // one up in boundaryValues -- and a copy is a synchronous call whose cost does not depend on its length.
    // MEASURED on RAS/motorBike, 2026-10-05 (62 patches the host handles, 4,649 boundary faces, six assemblies a
    // step): 1,860 copies a step, 4.1 ms down and 3.4 up in pressureCoeffs and 1.6 in boundaryValues, of a
    // 143 ms step. Patches that follow one another in the device's numbering are ONE range of it: copied once
    // and sliced on the host. An `empty` patch (the GPU's own, see pressureCoeffs) ends a run.
    //   BRAE_CONTROL_PRESSURE_PATCH_COPIES=1   a patch at a time, as before
    //   BRAE_CONTROL_PRESSURE_RUN_SHIFTED=1    a gate's CONTROL, deliberately wrong: a run's coefficients go up
    //                                          one face late
    static const bool pPatchCopies = std::getenv("BRAE_CONTROL_PRESSURE_PATCH_COPIES") != nullptr;
    static const bool pRunShifted = std::getenv("BRAE_CONTROL_PRESSURE_RUN_SHIFTED") != nullptr;
    struct HostRun
    {
        std::size_t at = 0;
        std::size_t n = 0;
        std::vector<std::size_t> patches;
    };
    const auto pressureHostRuns = [&]()
    {
        std::vector<HostRun> runs;
        std::size_t at = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (n > 0 && (pEmptyFromHost || fvp[pi].type != "empty"))
            {
                if (runs.empty() || runs.back().at + runs.back().n != at)
                {
                    runs.emplace_back();
                    runs.back().at = at;
                }
                runs.back().n += n;
                runs.back().patches.push_back(pi);
            }
            at += n;
        }
        static bool said = false;
        if (!said && !pPatchCopies)
        {
            said = true;
            std::size_t nPatches = 0;
            for (const HostRun& r : runs)
            {
                nPatches += r.patches.size();
            }
            std::printf("  p_rgh boundary: the host's %zu patches are copied as %zu run(s) of the boundary arrays; "
                        "BRAE_CONTROL_PRESSURE_PATCH_COPIES=1 copies a patch at a time\n", nPatches, runs.size());
            if (pRunShifted)
            {
                std::printf("  *** CONTROL MODE: a run's laplacian coefficients go up one face late. This run is "
                            "deliberately wrong. ***\n");
            }
        }
        return runs;
    };
    H.pressure.pressureCoeffs =
        [&](const DeviceBuffer<scalar>&, const DeviceBuffer<scalar>& phiHB,
            const DeviceBuffer<scalar>& rAUfAll, const DeviceBuffer<scalar>& rAUCell,
            DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC, DeviceBuffer<scalar>& cycJump)
    {
        interPhase::Nested timed("hook pressure.pressureCoeffs");
        std::optional<interPhase::Nested> hookPart;
        hookPart.emplace("p hook: the pair's flux, phiHbyA and rAUf of the boundary down");
        // THE PAIR'S FLUX, as it stands at THIS assembly. porousBafflePressure's jump is built from it
        // below and the host pEqn takes it from the phi the LAST CORRECTOR wrote, so it is refreshed
        // here rather than left to the step's own pushFlux, which runs once per corrector and not once
        // per non-orthogonal pass.
        if (cycPhiForHost && !cyclics.empty())
        {
            std::vector<scalar> pif;
            cycPhiForHost->copyTo(pif);
            std::size_t off = 0;
            for (const CyclicInterface& c : cyclics)
            {
                const std::size_t pj = static_cast<std::size_t>(c.patch);
                const std::size_t n = c.faceCells.size();
                if (pj < f.phi.boundary.size() && off + n <= pif.size())
                {
                    f.phi.boundary[pj].assign(pif.begin() + off, pif.begin() + off + n);
                }
                off += n;
            }
        }
        // ONLY THE BOUNDARY'S rAUf comes down -- the hook reads no internal face -- and rAU's cells only where a
        // coupled patch interpolates them. MEASURED on RAS/DTCHull (845,536 cells, 69,887 boundary faces): the
        // whole of both, and the whole-mesh fvm::laplacian below it, made this hook 34 ms a step.
        // ...AND NOT AN `empty` PATCH'S FACES. A 2-D mesh's two empty patches are a face a cell each: on
        // waveMakerPiston at 896,000 cells 1,792,000 of the 1,796,320 boundary faces. This hook, the stored
        // values below it and the patches' evaluation walked them all on the host at every assembly -- 41 ms a
        // step in the three -- to produce zeros and copies of cell values. Their entries are written on the GPU
        // (emptyPressureCoeffsKernel, mirrorEmptyScalarKernel) and the host handles the other patches' faces,
        // patch by patch.
        //   BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST=1    every face on the host, as before
        //   BRAE_CONTROL_PRESSURE_EMPTY_CHECK=1        the host builds every face's entry as well and compares
        //   BRAE_CONTROL_PRESSURE_EMPTY_COEFFS_WRONG=1 a gate's CONTROL: the empty faces' coefficients are 1
        //   BRAE_CONTROL_PRESSURE_EMPTY_NO_MIRROR=1    a gate's CONTROL: the empty faces' values are zeroed
        const std::size_t nBnd = rAUfAll.size() - static_cast<std::size_t>(nIf);
        if (!pEmptyFromHost)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::size_t nAllFaces = 0;
                std::size_t nHost = 0;
                for (const DeviceBoundaryRange& r : deviceNonEmptyBoundaryRanges(fvp, nAllFaces))
                {
                    nHost += r.n;
                }
                std::printf("  p_rgh boundary: an empty patch's entries are written on the GPU (%zu of %zu boundary "
                            "faces are the host's); BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST=1 builds and uploads "
                            "them all\n", nHost, nAllFaces);
            }
        }
        // a patch's own run of the device's boundary arrays, for the patches the host handles
        const auto hostsPatch = [&](std::size_t pi)
        {
            return !isCoupledInterfaceType(fvp[pi].type) && fvp[pi].size > 0
                && (pEmptyFromHost || fvp[pi].type != "empty");
        };
        std::vector<std::vector<scalar>> hBp(fvp.size()), rAp(fvp.size());
        std::vector<scalar> rAUc;
        const std::vector<HostRun> runs = pPatchCopies ? std::vector<HostRun>() : pressureHostRuns();
        {
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (pPatchCopies && hostsPatch(pi))
                {
                    hBp[pi].resize(n);
                    rAp[pi].resize(n);
                    cudaCheck(cudaMemcpy(hBp[pi].data(), phiHB.data() + at, n*sizeof(scalar),
                                         cudaMemcpyDeviceToHost), "pressureCoeffs phiHbyA of a patch");
                    cudaCheck(cudaMemcpy(rAp[pi].data(), rAUfAll.data() + nIf + at, n*sizeof(scalar),
                                         cudaMemcpyDeviceToHost), "pressureCoeffs rAUf of a patch");
                }
                at += n;
            }
            if (at != nBnd)
            {
                throw std::runtime_error("brae interFoam (device): pressureCoeffs: the patches hold "
                                         + std::to_string(at) + " boundary faces and rAUf's array "
                                         + std::to_string(nBnd) + ".");
            }
            // a run down in two copies, and each of its patches its own slice of them
            std::vector<scalar> hRun;
            std::vector<scalar> rRun;
            for (const HostRun& r : runs)
            {
                hRun.resize(r.n);
                rRun.resize(r.n);
                cudaCheck(cudaMemcpy(hRun.data(), phiHB.data() + r.at, r.n*sizeof(scalar), cudaMemcpyDeviceToHost),
                          "pressureCoeffs phiHbyA of a run");
                cudaCheck(cudaMemcpy(rRun.data(), rAUfAll.data() + nIf + r.at, r.n*sizeof(scalar),
                                     cudaMemcpyDeviceToHost), "pressureCoeffs rAUf of a run");
                std::ptrdiff_t o = 0;
                for (const std::size_t pi : r.patches)
                {
                    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(fvp[pi].size);
                    hBp[pi].assign(hRun.begin() + o, hRun.begin() + o + n);
                    rAp[pi].assign(rRun.begin() + o, rRun.begin() + o + n);
                    o += n;
                }
            }
        }
        if (!cyclics.empty())
        {
            rAUCell.copyTo(rAUc);
        }
        hookPart.emplace("p hook: constrainPressure (the prescribed gradients)");
        // constrainPressure: a fixedFluxPressure gradient is PRESCRIBED from phiHbyA, and brae refuses
        // to assemble one that has not been set. rAUf is taken PER FACE from the full array.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& q = fvp[pi];
            // the device's phiHbyA and rAUf arrays have no coupled patch in them, and a cyclic never
            // prescribes a gradient anyway
            if (isCoupledInterfaceType(q.type)) continue;
            if (f.p_rgh.boundary[pi]->updateableSnGrad())
            {
                if (!hostsPatch(pi) && q.size > 0)
                {
                    throw std::runtime_error(
                        "brae interFoam (device): p_rgh patch `" + q.name + "` prescribes its gradient and is "
                        "an `empty` patch, whose faces the host does not hold here.");
                }
                const std::vector<scalar>& hB = hBp[pi];
                const std::vector<scalar>& rA = rAp[pi];
                // (phiHbyA_b - (Sf_b & U_b))/(magSf_b*rAUf_b): the VELOCITY's flux, not the stored
                // phi_b -- see pressureCorrector, and tests/interfoam_waves_vs_openfoam.sh for what
                // the difference is worth on a patch whose U_b changes. f.U's patch values are current:
                // updateUBoundary ran after the last corrector.
                const std::vector<vector>& ub = f.U.boundary[pi]->value();
                std::vector<scalar> sn(static_cast<std::size_t>(q.size));
                for (label i = 0; i < q.size; ++i)
                {
                    const scalar SfU = dot(g.Sf()[q.start + i], ub[i]);
                    sn[i] = (hB[static_cast<std::size_t>(i)] - SfU) / (q.magSf[i] * rA[static_cast<std::size_t>(i)]);
                }
                // prghPermeableAlphaTotalPressure rebuilds its refValue and valueFraction INSIDE
                // updateSnGrad, from rho, phi and U on the patch and gh at the face centres
                // (...FvPatchScalarField.C:151-212), which the host pEqn does at this same point
                // (inter_peqn_cpp.cu:761-771). The phi is the field as it stands -- the last
                // corrector's, which the step's last pushFlux unflattened into f.phi -- not phiHbyA.
                if (f.p_rgh.boundary[pi]->isPrghPermeableAlphaTotalPressure())
                {
                    if (f.rhoBnd.size() <= pi || f.ghfBoundary.size() <= pi || f.phi.boundary.size() <= pi)
                    {
                        throw std::runtime_error(
                            "brae interFoam (device): p_rgh patch `" + q.name + "` is a "
                            "prghPermeableAlphaTotalPressure, which needs rho's patch values, gh at the "
                            "patch's face centres and phi on the patch, and the driver has none for it.");
                    }
                    f.p_rgh.boundary[pi]->updatePermeableTotalPressure(f.rhoBnd[pi], f.phi.boundary[pi], ub,
                                                                       f.ghfBoundary[pi]);
                }
                f.p_rgh.boundary[pi]->updateSnGrad(sn);
            }
        }
        hookPart.emplace("p hook: rAUf a patch, totalPressure and the baffle's jump");
        // rAUf on the patches: the device's array on an uncoupled one, fvc::interpolate(rAU) -- the two cells'
        // rAU on the pair's own weights -- on a coupled one, which the device's array does not carry
        std::vector<std::vector<scalar>> rfB(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& q = fvp[pi];
            if (isCoupledInterfaceType(q.type))
            {
                for (label i = 0; i < q.size; ++i)
                {
                    rfB[pi].push_back(coupledLinear(q, i, rAUc));
                }
                continue;
            }
            // the device's own array's run for this patch; nothing for a patch the host does not handle
            rfB[pi] = std::move(rAp[pi]);
        }
        // totalPressure's updateCoeffs, where the fvMatrix constructor runs it. f.U's patch values and
        // f.phi's are current (updateUBoundary ran after the last corrector and pushed the flux); a
        // totalPressure patch is never a contact-angle wall, so f.rhoBnd is exact on it.
        updatePressurePatchesFromVelocity(f.p_rgh, f.U, &f.rhoBnd, fvp);
        // ...and syringePressure's and plenumPressure's, on the same current flux and U
        updatePressureFamilyState(f.p_rgh, f.U, f.phi, fvp);
        // ...and U10's prghPressure, prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure, from the same
        // rho, flux and U, as the host pEqn does at the same point
        updatePrghFamily(f.p_rgh, f.U, f.phi, &f.rhoBnd, &f.g, f.ghRefValue, fvp);
        // ...and the coded and expression p_rgh patches' (inter_coded_bc_cpp.cuh), on p_rgh's cells as the last
        // corrector left them in f.p_rgh.internal
        coded.prghAssembly(stepTime, stepDeltaT);
        // porousBafflePressure::updateCoeffs, which the fvMatrix constructor runs at THIS assembly:
        // the OWNER's jump from phi as it stands -- the last corrector's, not phiHbyA -- and from the
        // stored patch values of the laminar nu and of rho; the other side takes the owner's. The
        // host pEqn does this inside its own corrector loop (inter_peqn_cpp.cu:723-740); on the
        // device the assembly is split across the hook and the step, and this is the hook's half.
        // Without it the jump stays at the file's value and the device ran the PLAIN-CYCLIC answer --
        // measured on the gate's `jump` profile, alpha 4.9e-02 and U 45% from the host, which is
        // exactly the control's distance.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!fvp[pi].owner || !f.p_rgh.boundary[pi]->isPorousBafflePressure()) continue;
            if (f.rhoBnd.size() <= pi || f.nuBnd.size() <= pi)
            {
                throw std::runtime_error(
                    "brae interFoam (device): p_rgh patch `" + fvp[pi].name + "` is a "
                    "porousBafflePressure, which needs the patch values of rho and of the mixture's "
                    "laminar nu, and the driver has none for it.");
            }
            const std::vector<scalar> jump = f.p_rgh.boundary[pi]->porousBaffleJump(
                namedPatchFlux(f.p_rgh.boundary[pi]->fluxName(), pi, fvp[pi].name, f.phi, &f.rhoPhi),
                f.nuBnd[pi], f.rhoBnd[pi]);
            f.p_rgh.boundary[pi]->setOwnerJump(jump);
            f.p_rgh.boundary[static_cast<std::size_t>(fvp[pi].nbrPatch)]->setOwnerJump(jump);
        }
        // ...and uniformJump's, its table at the step's time (uniformJumpFvPatchField.C:111-125), as the host pEqn does
        updateUniformJumps(f.p_rgh.boundary, fvp);
        // ...and a fan's, its curve at the owner's flux as it stands (fanFvPatchFields.C:44-161), as the host pEqn does.
        // CONTROL BRAE_CONTROL_FAN_JUMP_IGNORED=1: none
        static const bool fanIgnored = std::getenv("BRAE_CONTROL_FAN_JUMP_IGNORED") != nullptr;
        for (std::size_t pi = 0; pi < fvp.size() && !fanIgnored; ++pi)
        {
            const FanCurve* fc = f.p_rgh.boundary[pi]->fanCurve();
            if (!fvp[pi].owner || !fc || !f.p_rgh.boundary[pi]->coupled()) continue;
            const std::vector<scalar> jump = fc->jump(
                fvp[pi], namedPatchFlux("phi", pi, fvp[pi].name, f.phi, &f.rhoPhi));
            f.p_rgh.boundary[pi]->setOwnerJump(jump);
            f.p_rgh.boundary[static_cast<std::size_t>(fvp[pi].nbrPatch)]->setOwnerJump(jump);
        }
        // fvm::laplacian's PATCH coefficients alone (fvm.cuh, the uncoupled branch): gamma*magSf times the
        // patch field's gradient coefficients. The pair's are the interface's, and nothing here reads the
        // internal faces, so the whole-mesh assembly this was is not built.
        hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
        // ...a patch at a time, each to its own run of the device arrays; the empty patches' runs by the kernel
        iC.resize(nBnd);
        bC.resize(nBnd);
        if (static_cast<std::size_t>(dm.nBndFaces) != nBnd)
        {
            throw std::runtime_error("brae interFoam (device): pressureCoeffs: the device mesh has "
                                     + std::to_string(dm.nBndFaces) + " boundary faces and rAUf's array "
                                     + std::to_string(nBnd) + ".");
        }
        if (!pEmptyFromHost && nBnd > 0)
        {
            const int nB = dm.nBndFaces;
            emptyPressureCoeffsKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                iC.data(),
                bC.data(),
                pEmptyCoeffsWrong ? scalar(1) : scalar(0));
            cudaCheck(cudaGetLastError(), "emptyPressureCoeffsKernel");
            cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "emptyPressureCoeffsKernel sync");
        }
        // a run's coefficients built into one list and up in two copies
        for (const HostRun& r : runs)
        {
            std::vector<scalar> i2(r.n);
            std::vector<scalar> b2(r.n);
            std::size_t o = 0;
            for (const std::size_t pi : r.patches)
            {
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar pGamma = rfB[pi][i]
                                        * g.magSf()[static_cast<std::size_t>(fvp[pi].start) + i];
                    const std::size_t k = pRunShifted ? (o + i + 1) % r.n : o + i;
                    i2[k] = pGamma * gIC[i];
                    b2[k] = (-pGamma) * gBC[i];
                }
                o += n;
            }
            hookPart.emplace("p hook: the coefficients and the jump up");
            cudaCheck(cudaMemcpy(iC.data() + r.at, i2.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                      "pressureCoeffs internal coefficients of a run");
            cudaCheck(cudaMemcpy(bC.data() + r.at, b2.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                      "pressureCoeffs boundary coefficients of a run");
            hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
        }
        if (pPatchCopies)
        {
            std::vector<scalar> i2, b2;
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;   // the pair's are the interface's
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (hostsPatch(pi))
                {
                    const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                    const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                    i2.resize(n);
                    b2.resize(n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const scalar pGamma = rfB[pi][i]
                                            * g.magSf()[static_cast<std::size_t>(fvp[pi].start) + i];
                        i2[i] = pGamma * gIC[i];
                        b2[i] = (-pGamma) * gBC[i];
                    }
                    hookPart.emplace("p hook: the coefficients and the jump up");
                    cudaCheck(cudaMemcpy(iC.data() + at, i2.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                              "pressureCoeffs internal coefficients of a patch");
                    cudaCheck(cudaMemcpy(bC.data() + at, b2.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                              "pressureCoeffs boundary coefficients of a patch");
                    hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
                }
                at += n;
            }
        }
        if (pEmptyCheck && !pEmptyFromHost)
        {
            // every face's entry as the host builds it -- an empty patch's too -- against the device's arrays
            std::vector<scalar> rAll(nBnd);
            cudaCheck(cudaMemcpy(rAll.data(), rAUfAll.data() + nIf, nBnd*sizeof(scalar), cudaMemcpyDeviceToHost),
                      "pressureCoeffs check rAUf");
            std::vector<scalar> wantI, wantB, haveI, haveB;
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const scalar pGamma = rAll[at + static_cast<std::size_t>(i)]
                                        * g.magSf()[static_cast<std::size_t>(fvp[pi].start + i)];
                    wantI.push_back(pGamma * gIC[static_cast<std::size_t>(i)]);
                    wantB.push_back((-pGamma) * gBC[static_cast<std::size_t>(i)]);
                }
                at += static_cast<std::size_t>(fvp[pi].size);
            }
            iC.copyTo(haveI);
            bC.copyTo(haveB);
            for (std::size_t b = 0; b < nBnd; ++b)
            {
                if (std::memcmp(&wantI[b], &haveI[b], sizeof(scalar)) != 0
                 || std::memcmp(&wantB[b], &haveB[b], sizeof(scalar)) != 0)
                {
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "brae interFoam (device): BRAE_CONTROL_PRESSURE_EMPTY_CHECK: boundary face %zu's "
                                  "laplacian coefficients are (%.17g, %.17g) on the device and (%.17g, %.17g) as "
                                  "the host builds them.", b, haveI[b], haveB[b], wantI[b], wantB[b]);
                    throw std::runtime_error(buf);
                }
            }
        }
        hookPart.emplace("p hook: the coefficients and the jump up");

        // p_rgh's JUMP on the pair, as the updates above have just left it. porousBafflePressure
        // recomputes it in updateCoeffs from THIS assembly's flux and viscosity, so it is taken here
        // and not once at the start. The value a patch returns is already signed -- the owner's on
        // the owner side and its negative on the other (fixedJumpFvPatchField::jump, and
        // fv_patch_field.cuh's setOwnerJump) -- which is the sign the matrix wants.
        std::vector<scalar> jf;
        bool anyJump = false;
        for (const CyclicInterface& c : cyclics)
        {
            const std::size_t pj = static_cast<std::size_t>(c.patch);
            const std::vector<scalar>* j = f.p_rgh.boundary[pj]->coupledJump();
            if (j && !j->empty())
            {
                anyJump = true;
            }
            for (std::size_t i = 0; i < c.faceCells.size(); ++i)
            {
                jf.push_back((j && i < j->size()) ? (*j)[i] : scalar(0));
            }
        }
        if (anyJump)
        {
            cycJump.copyFrom(jf);
        }
        else
        {
            cycJump.resize(0);        // no jump on this pair: the kernels take the plain neighbour
        }
    };
    // p_rgh's stored patch values, for the corrected laplacian's grad(p_rgh): what the host's
    // gradOf(p_rgh) reads, after pressureCoeffs has run the patches' updates
    H.pressure.boundaryValues = [&](const DeviceBuffer<scalar>& pr, DeviceBuffer<scalar>& bval)
    {
        interPhase::Nested timed("hook pressure.boundaryValues");
        if (pEmptyFromHost)
        {
            std::vector<scalar> flat;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                flat.insert(flat.end(), v.begin(), v.end());
            }
            bval.copyFrom(flat);
            return;
        }
        // an empty patch's entries are its cells' values (EmptyPatchField::evaluate): taken from the device's
        // own p_rgh; every other patch's stored values go up to their run
        const int nB = dm.nBndFaces;
        bval.resize(static_cast<std::size_t>(nB));
        if (nB > 0)
        {
            mirrorEmptyScalarKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                dm.bndCell.data(),
                pr.data(),
                bval.data(),
                pEmptyNoMirror ? 0 : 1);
            cudaCheck(cudaGetLastError(), "mirrorEmptyScalarKernel");
            cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "mirrorEmptyScalarKernel sync");
        }
        if (!pPatchCopies)
        {
            // a run's stored values gathered into one list and up in one copy (pressureHostRuns)
            std::vector<scalar> vRun;
            for (const HostRun& r : pressureHostRuns())
            {
                vRun.clear();
                vRun.reserve(r.n);
                for (const std::size_t pi : r.patches)
                {
                    const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                    if (v.size() != static_cast<std::size_t>(fvp[pi].size))
                    {
                        throw std::runtime_error(
                            "brae interFoam (device): boundaryValues: p_rgh patch `" + fvp[pi].name + "` holds "
                            + std::to_string(v.size()) + " values for " + std::to_string(fvp[pi].size) + " faces.");
                    }
                    vRun.insert(vRun.end(), v.begin(), v.end());
                }
                cudaCheck(cudaMemcpy(bval.data() + r.at, vRun.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                          "boundaryValues of a run");
            }
        }
        std::size_t at = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (pPatchCopies && n > 0 && fvp[pi].type != "empty")
            {
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                cudaCheck(cudaMemcpy(bval.data() + at, v.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                          "boundaryValues of a patch");
            }
            at += n;
        }
        if (pEmptyCheck)
        {
            // the oracle: every patch's values as the host holds them, an empty patch's as
            // EmptyPatchField::evaluate gives them from the p_rgh the kernel was handed
            std::vector<scalar> cells, have, want;
            pr.copyTo(cells);
            bval.copyTo(have);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                if (fvp[pi].type == "empty")
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        want.push_back(cells[static_cast<std::size_t>(fvp[pi].faceCells[i])]);
                    }
                    continue;
                }
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                want.insert(want.end(), v.begin(), v.end());
            }
            for (std::size_t b = 0; b < want.size(); ++b)
            {
                if (b >= have.size() || std::memcmp(&want[b], &have[b], sizeof(scalar)) != 0)
                {
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "brae interFoam (device): BRAE_CONTROL_PRESSURE_EMPTY_CHECK: boundary face %zu's "
                                  "stored p_rgh is %.17g on the device and %.17g as the host holds it.",
                                  b, b < have.size() ? have[b] : 0.0, want[b]);
                    throw std::runtime_error(buf);
                }
            }
        }
    };
    // adjustPhi(phiHbyA, U, p_rgh) through the host's own function, on the boundary flux the device
    // step hands over: U's patch TYPES decide which faces are adjustable (adjustPhi reads no U values),
    // and those live on the host. Coupled patches are not in the device array and stay empty here, which
    // adjustPhi.C:57 skips anyway.
    H.pressure.adjustPhi = [&](const DeviceBuffer<scalar>& phiHI, DeviceBuffer<scalar>& phiHB)
    {
        SurfaceScalarField ph;
        phiHI.copyTo(ph.internal);
        unflatten(phiHB, ph.boundary);
        cpu::interFoam::adjustPhi(ph, f.U, true, fvp);
        phiHB.copyFrom(flattenPatches(ph.boundary, fvp));
    };
    H.pressure.updateBoundary = [&](const DeviceBuffer<scalar>& pr)
    {
        interPhase::Nested timed("hook pressure.updateBoundary");
        std::optional<interPhase::Nested> hookPart;
        hookPart.emplace("p hook: p_rgh down to the host field");
        pr.copyTo(f.p_rgh.internal);
        // p_rgh's pair holds its file `value` no longer: a swirlFanVelocity reads the evaluate from here on
        swirlPStartPending = false;
        hookPart.emplace("p hook: p_rgh's patches evaluated (host)");
        // the coded p_rgh patches' evaluate in the solve's p_rgh.correctBoundaryConditions() (inter_coded_bc_cpp.cuh)
        coded.prghEvaluate(stepTime, stepDeltaT);
        if (pEmptyFromHost)
        {
            f.p_rgh.evaluateBoundary();
        }
        else
        {
            // an empty patch's stored values are its cells' -- the device takes them from the cells where it
            // reads them (boundaryValues above), and nothing on the host reads them between two writes
            f.p_rgh.evaluateBoundaryWhere(
                [&](std::size_t pi)
                {
                    return fvp[pi].type != "empty";
                });
        }
    };

    // THE MESH'S PERIODIC PAIR on the device. The caller attaches the coupling before it hands the
    // patches over (attachCyclicCoupling, braeInterFoam.cu:166), so a coupled patch here is one whose
    // neighbour cells and weights are already filled. Its VOLUMETRIC FLUX is state of the same kind as
    // phi: seeded from the field the case started with, rewritten by every pressure corrector.
    DeviceCyclic dCyc = buildDeviceCyclic(cyclics, g, fvp);
    cycForHooks = &dCyc;
    // swirlFanVelocity on U: the pairs, and the device pair's U jump from the owner's file `jump` (fixedJumpFvPatchField.C:
    // 83-88), which fvc::grad(U) reads until U's first updateCoeffs at the first momentum assembly
    swirlPairs = buildInterSwirlPairs(f, cyclics, dCyc, fvp);
    if (!swirlPairs.empty())
    {
        for (int k = 0; k < 3; ++k)
        {
            dCyc.uJump[k] = DeviceBuffer<scalar>(static_cast<std::size_t>(dCyc.n));
        }
        dCyc.uJumpOn = true;
        std::vector<std::vector<vector>> fileJumps;
        for (const InterSwirlPair& s : swirlPairs)
        {
            const std::vector<vector>* j = f.U.boundary[s.ownPatch]->coupledJump();
            fileJumps.push_back(j ? *j : std::vector<vector>(static_cast<std::size_t>(s.n), vector{0, 0, 0}));
        }
        uploadInterSwirlJump(swirlPairs, fileJumps, dCyc);
        swirlCyc = &dCyc;
        if (std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr)
        {
            std::printf("  *** CONTROL MODE (BRAE_CONTROL_SWIRL_JUMP_IGNORED): swirlFanVelocity's jump is never formed, "
                        "the file's held. This run is deliberately wrong. ***\n");
        }
    }
    DeviceBuffer<scalar> dAlphaPhiIf, dRhoPhiIf;
    if (dCyc.n > 0)
    {
        std::vector<scalar> seed;
        for (const CyclicInterface& c : cyclics)
        {
            for (std::size_t i = 0; i < c.faceCells.size(); ++i)
            {
                seed.push_back(f.phi.boundary[static_cast<std::size_t>(c.patch)][i]);
            }
        }
        dCyc.phi.copyFrom(seed);
        dAlphaPhiIf.copyFrom(std::vector<scalar>(static_cast<std::size_t>(dCyc.n), scalar(0)));
        dRhoPhiIf.copyFrom(std::vector<scalar>(static_cast<std::size_t>(dCyc.n), scalar(0)));
    }

    // THE CASE'S MRF ZONES on the device, built from the host's validated cpu::MRF::Zone rather than from
    // a second face classification (device_MRF.cuh). The geometry is static and Omega constant, so the
    // per-face frame flux is precomputed once here. Three of interFoam's four MRF calls are the step's
    // (DDt, zeroFilter, makeRelative); the fourth is in the U-boundary hook above.
    // fvOptions' porosity on the device, built from the HOST OptionList's own transformed tensors so
    // there is no second reading of the dictionary and no second coordinate transform. RAS/angledDuct
    // rotates e1 by 45 degrees, so D and F have off-diagonal entries and the diagonal d/f form the other
    // device solvers use (and refuse a rotated system for) cannot carry them.
    DevicePorosity dPorosity;
    // IN A LAMBDA because a topology change re-runs it: OpenFOAM RE-SELECTS an option's cells at every
    // change (cellSetOption.C:383-396) and the host adapter does the same, so this list is a different
    // list afterwards -- 26,711 cells where it was 2,736 on the gate's porosity profile, the zone having
    // gained the seven children of every cell of it that was split. Uploaded once, the device applied the
    // resistance to an EIGHTH of the zone OpenFOAM applies it to: alpha 1.4218e-02 and U 9.5948e-02 from
    // the host arm, which is the same number as the host's own keep-the-labels control.
    const auto buildPorosity = [&]()
    {
        bool seen = false;
        for (const fvOptions::Option& o : f.fvOptions.options)
        {
            if (!o.active || !o.unsupported.empty() || o.fixedCoeff) continue;
            if (o.type != "explicitPorositySource") continue;
            if (seen)
            {
                throw std::runtime_error(
                    "brae interFoam (device): more than one active explicitPorositySource. The device step "
                    "carries one zone. The host loop carries them all.");
            }
            seen = true;
            std::vector<label> cells = o.cells;
            if (o.allCells)
            {
                cells.resize(static_cast<std::size_t>(m.nCells()));
                for (label c = 0; c < m.nCells(); ++c) cells[static_cast<std::size_t>(c)] = c;
            }
            dPorosity.active = true;
            dPorosity.tensorForm = true;
            dPorosity.cells.copyFrom(cells);
            const scalar* D = &o.D.xx;
            const scalar* F = &o.F.xx;
            for (int k = 0; k < 9; ++k)
            {
                dPorosity.dT[k] = D[k];
                dPorosity.fT[k] = F[k];
            }
        }
    };
    buildPorosity();

    // THE MANGROVE PAIR, from the HOST OptionList's own regions: each coefficient without its |U|, per
    // cell, in the host reference's multiplication order -- zero everywhere, then each region's cells
    // ASSIGNED in order, so a later region overwrites an earlier one on a shared cell as OpenFOAM's
    // loops do (fvOptions_cpp.cu, multiphaseMangrovesSource.C:36-101).
    DeviceMangroves dMangroves;
    {
        const std::size_t nCz = static_cast<std::size_t>(m.nCells());
        const scalar pi = 3.14159265358979323846;   // constant::mathematical::pi, M_PI
        for (const fvOptions::Option& o : f.fvOptions.options)
        {
            if (!o.active || !o.unsupported.empty()) continue;
            // ONE ENTRY PER OPTION. The list is a sum in OpenFOAM, so two options over the same
            // cellZone each contribute; one merged array would keep the last option's number alone.
            if (o.mangroves == fvOptions::Option::Mangroves::source)
            {
                std::vector<scalar> dragFac(nCz, scalar(0));
                std::vector<scalar> inertia(nCz, scalar(0));
                for (const fvOptions::Option::MangroveRegion& r : o.mangroveRegions)
                {
                    for (const label c : r.cells)
                    {
                        dragFac[static_cast<std::size_t>(c)] = 0.5*r.Cd*r.a*r.N;
                        inertia[static_cast<std::size_t>(c)] = 0.25*(r.Cm + 1)*pi*r.a*r.a*r.N;
                    }
                }
                DeviceMangroves::Source src;
                src.dragFac.copyFrom(dragFac);
                src.inertia.copyFrom(inertia);
                dMangroves.sources.push_back(std::move(src));
            }
            if (o.mangroves == fvOptions::Option::Mangroves::turbulence)
            {
                std::vector<scalar> kFac(nCz, scalar(0));
                std::vector<scalar> epsFac(nCz, scalar(0));
                for (const fvOptions::Option::MangroveRegion& r : o.mangroveRegions)
                {
                    for (const label c : r.cells)
                    {
                        kFac[static_cast<std::size_t>(c)] = r.Ckp*r.Cd*r.a*r.N;
                        epsFac[static_cast<std::size_t>(c)] = r.Cep*r.Cd*r.a*r.N;
                    }
                }
                DeviceMangroves::Turbulence t;
                t.kFac.copyFrom(kFac);
                t.epsFac.copyFrom(epsFac);
                dMangroves.turbulences.push_back(std::move(t));
            }
        }
    }

    // IN A LAMBDA for the same reason buildPorosity is: a topology change rebuilds every host zone's face
    // lists (MRF::update, mirroring MRFZone::update -> setMRFFaces) and every buffer here is derived from
    // them AND from the new geometry -- frameFluxInt and frameFluxBnd are Omega x (Cf - origin) dotted
    // with Sf, face by face, and a refined face has a new centre and a quarter of the area. The vector
    // itself is refilled rather than replaced, because C.mrf holds its address for the whole run.
    std::vector<DeviceMRFZone> dMrf;
    const auto buildMrf = [&]()
    {
        dMrf.clear();
        for (const cpu::MRF::Zone& z : f.mrfZones)
        {
            dMrf.push_back(buildDeviceMRFZone(z, m, g, fvp));
        }
    };
    buildMrf();

    // ---- controls --------------------------------------------------------------------------------
    // CRANKNICOLSON's state, the host driver's set on the device (inter_driver_cpp.cu, `cnDdt`): the
    // old-old level of U (cells and patches) and of alpha1 -- rho.oldTime().oldTime() is the mixture
    // at it -- rotated with the old ones; phi's, created when OpenFOAM creates it; the three ddt0
    // fields; and alphaPhi10's levels for alphaEqn.H's un-blend. The closure keeps its own.
    const bool cnDdt = (f.ddtU == DdtScheme::CrankNicolson);
    // ...AND ddt(alpha) CrankNicolson UNDER AN EULER MOMENTUM. alphaEqn.H takes ocCoeff from ddt(alpha) alone
    // (:8-46) and blends phiCN whenever it is above zero (:91-97), whatever ddt(rho,U) is; under an Euler
    // momentum that is all of the scheme there is (:242-250: rhoPhi takes phiCN, nothing is un-blended). This
    // loop formed the blend under a CrankNicolson momentum only and handed every alpha site the raw phi here:
    // phiCN to a rounding while phi.oldTime() is phi itself at the alpha step -- one outer corrector on a mesh
    // that does not move -- and NOT from the second outer corrector on, nor on a mesh that moves, which it
    // refused by name from 2026-10-06 until the blend was keyed on ddt(alpha), 2026-10-07
    // (interfoam_cn_vs_openfoam's eulerAlphaCNOuter holds it: two outer correctors).
    //   BRAE_CONTROL_DEVICE_CN_ALPHA_RAW_FLUX=1: a gate's CONTROL, deliberately wrong -- the raw flux again.
    static const bool cnAlphaRawFlux = std::getenv("BRAE_CONTROL_DEVICE_CN_ALPHA_RAW_FLUX") != nullptr;
    const bool cnAlphaOnly = !cnDdt && !cnAlphaRawFlux && f.ddtAlpha == AlphaDdt::CrankNicolson
                          && f.ddtAlphaOcCoeff > scalar(0);
    // ...BUT NOT ON A MESH THAT MOVES. There phi.oldTime() is created by the alpha blend itself (ddtCorr reads
    // Uf.oldTime() and never asks for it), and the creation is held to OpenFOAM under a CrankNicolson momentum
    // alone (tests/interfoam_moving's floating profiles); under an Euler one no fixture holds it. Refused by
    // name until one does; the host loop runs it. `meshIsDynamic`, which is OpenFOAM's mesh.dynamic() and
    // what ddtCorr branches on (fvcDdt.C:219-226): a refining mesh with no motion of its own has no motion
    // solver, and the test on that pointer let it through.
    if (cnAlphaOnly && f.meshIsDynamic)
    {
        throw std::runtime_error(
            "brae interFoam -device: ddt(alpha) is CrankNicolson under an Euler ddt(rho,U) on a mesh that moves. "
            "alphaEqn.H off-centres alpha's flux from ddt(alpha) alone, with phi.oldTime() -- which on a moving "
            "mesh that blend itself creates; the device loop is held to OpenFOAM there under a CrankNicolson "
            "momentum only. The host loop runs it.");
    }
    if (cnAlphaRawFlux && !cnDdt && f.ddtAlpha == AlphaDdt::CrankNicolson)
    {
        std::printf("  *** CONTROL MODE: ddt(alpha) CrankNicolson under an Euler momentum runs alpha on the raw "
                    "flux. This run is deliberately wrong. ***\n");
    }
    DeviceBuffer<scalar> dAOO(f.alpha1.internal);
    DeviceBuffer<scalar> dUoox(f.U.internal.size()), dUooy(f.U.internal.size()), dUooz(f.U.internal.size());
    DeviceBuffer<scalar> dUoobx, dUooby, dUoobz;
    // ...and rho's patch values at the same two levels, with the operands of ddt0(rho,U)'s patch half:
    // read only by the state's writer (the host loop's cnPatchRhoU)
    DeviceBuffer<scalar> dRhoOB, dRhoOOB;
    DeviceCnDdt0PatchOperands cnPatchRhoU;
    const bool keepCnPatches = writer && writer->writesCrankNicolson();
    // a cold start's U.oldTime(), whose fixed-value patches take what the FIRST assembly's updateCoeffs
    // left (the host loop's UOldCreationPending)
    bool uOldCreationPending = keepCnPatches;
    DeviceBuffer<scalar> dPhiOOI, dPhiOOB;
    std::vector<scalar> phiOldPrevI, phiOldPrevB;
    bool phiOOExists = false;
    // ...and whether anything has asked for phi.oldTime() yet -- the static ddtCorr does, the moving
    // one does not (it reads Uf.oldTime()), and the alpha blend asks last. See the host driver.
    bool phiOldRequested = false;
    // ...and the PAIR's, kept beside them for the same reason its old level is
    DeviceBuffer<scalar> dPhiOOIf;
    std::vector<scalar> phiOldPrevIf;
    bool phiOOIfExists = false;
    scalar deltaTPrev = f.deltaT;
    cpu::fv::CrankNicolsonClock cnClock;
    cnClock.ocCoeff = f.ddtOcCoeff;
    DeviceInterCrankNicolson dCn;
    dCn.clock = &cnClock;
    dCn.ddt0RhoU.name = "ddt0(rho,U)";
    dCn.ddtCorrU.name = "ddtCorrDdt0(U)";
    dCn.ddtCorrPhi.name = "ddtCorrDdt0(phi)";
    dCn.ddtCorrUf.name = "ddtCorrDdt0(Uf)";
    // A RESTART from a directory OpenFOAM wrote under CrankNicolson, the host driver's seed on the
    // device (inter_cn_restart.cuh): each ddt0 field with startTimeIndex -2, so the scheme is WARM on the
    // first step. deviceCnFvmDdt keeps no boundary for the momentum's field and deviceCnDdtCorr keeps one
    // over the non-coupled faces for its two, which is what the sizes below say.
    seedCnDdt0(dCn.ddt0RhoU, f.cnRestart, 3, static_cast<std::size_t>(nC), 0, fvp);
    seedCnDdt0(dCn.ddtCorrU, f.cnRestart, 3, static_cast<std::size_t>(nC),
               static_cast<std::size_t>(dm.nBndFaces), fvp);
    seedCnDdt0(dCn.ddtCorrPhi, f.cnRestart, 1, static_cast<std::size_t>(nIf),
               static_cast<std::size_t>(dm.nBndFaces), fvp);
    // ...AND phi's OLD-TIME LEVEL, out of phi_0. The loop keeps it as the host vectors it rotates from,
    // so the seed fills those and says the level exists: the first step then takes phi.oldTime().oldTime()
    // from the file rather than creating it as a copy of the flux beside it. `phiOldRequested` follows,
    // because on a restart the level is there before anything asks for it.
    {
        SurfaceScalarField phiOldFile;
        if (readCnOldOldSurface(f.cnRestart, "phi_0", nIf, fvp, phiOldFile))
        {
            phiOldPrevI = phiOldFile.internal;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                phiOldPrevB.insert(phiOldPrevB.end(),
                                   phiOldFile.boundary[pi].begin(), phiOldFile.boundary[pi].end());
            }
            phiOOExists = true;
            phiOldRequested = true;
        }
    }
    DeviceBuffer<scalar> dAlphaPhiEndI, dAlphaPhiEndB, dAlphaPhiOldI, dAlphaPhiOldB, dAlphaPhiOutI, dAlphaPhiOutB;
    bool alphaPhiOldExists = false;
    label alphaPhiOldIndex = -1;
    // ...and the PAIR's three, kept beside them: alphaPhi10 on the coupled faces lives in its own
    // array, so its old level and its end-of-step copy do too.
    DeviceBuffer<scalar> dAlphaPhiEndIf, dAlphaPhiOldIf, dAlphaPhiOutIf;
    label alphaPhiOldIfIndex = -1;
    DeviceInterStepControls C;
    C.alpha.nAlphaSubCycles = static_cast<int>(f.alphaCtl.nAlphaSubCycles);
    C.alpha.nAlphaCorr      = static_cast<int>(f.alphaCtl.nAlphaCorr);
    C.alpha.MULESCorr       = f.alphaCtl.MULESCorr;
    // THE HOST'S ANSWER FOR THE mixture.correct() AFTER THE SUB-CYCLE (DeviceInterAlphaControls): the alpha hook
    // would write nothing new there unless a patch makes it. Asked once -- a run does not change its patches'
    // classes (a refinement maps their fields, not their types).
    {
        std::string why;
        for (std::size_t pi = 0; pi < fvp.size() && why.empty(); ++pi)
        {
            // (a pair keeps the pass by itself: the step sees it)
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const fvPatchField<scalar>& ap = *f.alpha1.boundary[pi];
            if (ap.contactAngleTheta0() >= scalar(0))
            {
                why = "alpha's patch `" + fvp[pi].name + "` is a contact angle, whose gradient every curvature "
                      "pass moves";
            }
            else if (!ap.evaluateRepeats())
            {
                why = "alpha's patch `" + fvp[pi].name + "` is of a class whose evaluate is not known to repeat";
            }
            else if (ap.fluxName() == "rhoPhi")
            {
                // the sub-cycle has just summed rhoPhi's boundary: this patch's evaluate would see a new flux.
                // (A p_rgh or U patch that names it is told that flux by what is left of the hook.)
                why = "alpha's patch `" + fvp[pi].name + "` names rhoPhi, whose boundary the sub-cycle has "
                      "just summed";
            }
        }
        C.alpha.mixtureCorrectRepeats = why.empty();
        C.alpha.mixtureRepeatKeptFor = why;
        // ...and whether the curvature pass moves alpha's patch values on the host (a contact angle): the step
        // then takes the values the pass left, not the ones the hook uploaded in front of it
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            if (f.alpha1.boundary[pi]->contactAngleTheta0() >= scalar(0))
            {
                C.alpha.curvaturePassMovesPatches = true;
            }
        }
    }
    // THE CASE'S OWN alpha SOLVE: its smoother where it names a Gauss-Seidel one (the device has
    // OpenFOAM's, level-scheduled and exact), and its tolerances either way. See deviceAlphaPreSolve.
    // `alphaApplyPrevCorr`: the cache outlives every step, so it lives here. See
    // DeviceInterAlphaControls -- the device ignored this switch until it was measured.
    DeviceBuffer<scalar> dPrevCorrI, dPrevCorrB;
    // ...BUT NOT ACROSS A COUPLED PAIR. The cache holds the internal and the boundary faces; a pair's faces
    // are in neither array here, so the previous correction would be limited without the cell across the
    // pair and never stored or applied on the pair's own faces, where OpenFOAM limits and integrates a
    // coupled patch like any other (CMULESTemplates.C:327-338, :516-536, :53-54). No shipped tutorial sets
    // the switch on a mesh with a pair (the three that set it have none) and the host loop carries every
    // patch. Refused by name; without MULESCorr the switch does nothing and the case runs.
    if (f.alphaCtl.alphaApplyPrevCorr && f.alphaCtl.MULESCorr && dCyc.n > 0)
    {
        throw std::runtime_error(
            "brae interFoam -device: fvSolution sets `alphaApplyPrevCorr yes` with `MULESCorr yes` on a mesh "
            "with a coupled pair. alphaEqn.H:133-147 limits and applies the previous step's correction on "
            "every face, the pair's among them; the device loop's cache holds the internal and the boundary "
            "faces only. The host loop runs it.");
    }
    C.alpha.alphaApplyPrevCorr = f.alphaCtl.alphaApplyPrevCorr;
    C.alpha.prevCorrInt = &dPrevCorrI;
    C.alpha.prevCorrBnd = &dPrevCorrB;
    // alpha2's STORED PATCH VALUES, where the compressive flux's limiter reads them. alpha2 is a stored field,
    // assigned `1.0 - alpha1` at alphaEqn.H:152 and :223, and fvc::flux(-phir, alpha2, alpharScheme) takes a
    // gradient of it under a limited scheme (vanLeer here): its patch values are alpha1's as they stood at
    // the last assignment, one curvature pass older than alpha1's own. The corrector built alpha2's from the
    // cells, which is the same number on a patch whose value is its cell's (zeroGradient, empty, a symmetry
    // plane, a wedge) and not on a contact angle, an inlet, or an inletOutlet in inflow. MEASURED 2026-10-07
    // on laminar/capillaryRise with `div(phirb,alpha) Gauss vanLeer`, six pinned steps: U 3.0e-03 from
    // OpenFOAM's on both loops. No shipped tutorial pairs the scheme with such a patch (the seven that name
    // vanLeer there have zeroGradient and empty alpha patches alone).
    // Kept here across steps, for the faces of the patches that need it and for no other; the step's
    // assignments write this buffer (DeviceInterAlphaControls::alpha2BndStored).
    //   BRAE_CONTROL_ALPHA2_PATCH_ZERO_GRADIENT=1: a gate's CONTROL, deliberately wrong -- the cells' value on
    //   every face, as before (the host loop reads the same switch).
    DeviceBuffer<scalar> dAlpha2Stored;
    DeviceBuffer<int> dAlpha2StoredMask;
    {
        static const bool zeroGradientEverywhere = std::getenv("BRAE_CONTROL_ALPHA2_PATCH_ZERO_GRADIENT") != nullptr;
        std::vector<int> mask;
        long kept = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const std::string& type = fvp[pi].type;
            const bool cellValued = type == "empty" || type == "symmetry" || type == "symmetryPlane" || type == "wedge"
                                 || dynamic_cast<const ZeroGradientPatchField<scalar>*>(f.alpha1.boundary[pi].get());
            mask.insert(mask.end(), static_cast<std::size_t>(fvp[pi].size), cellValued ? 0 : 1);
            kept += cellValued ? 0 : fvp[pi].size;
        }
        if (f.divPhirbAlpha == cpu::interFoam::AlphaFluxScheme::vanLeer && kept > 0 && !zeroGradientEverywhere)
        {
            // ...BUT NOT ON A MESH THAT REFINES: the values would have to come down, be mapped with the faces
            // and go up again at every change, and no fixture holds that. The host loop carries them through a
            // change (inter_amr_cpp.cu) and runs the case.
            if (f.amr && f.amr->active)
            {
                throw std::runtime_error(
                    "brae interFoam -device: `div(phirb,alpha)` is vanLeer, an alpha patch keeps a value of its "
                    "own (a contact angle, an inlet, an inletOutlet) and the mesh refines. The limiter's "
                    "gradient of alpha2 reads alpha2's stored patch values (alphaEqn.H:164-176), which this "
                    "loop does not carry through a topology change. The host loop runs it.");
            }
            dAlpha2Stored.copyFrom(flattenPatches(f.alpha2Bnd, fvp));
            dAlpha2StoredMask.copyFrom(mask);
            C.alpha.alpha2BndStored = &dAlpha2Stored;
            C.alpha.alpha2BndStoredMask = &dAlpha2StoredMask;
            std::printf("  alpha2: the compressive flux's limiter reads alpha2's stored patch values on %ld "
                        "boundary face(s), the cells' value on the others\n", kept);
        }
        // THE HOST'S COPY IS NOT KEPT ON THIS LOOP. The case reader fills it at alpha2's construction and the
        // HOST loop's alpha step re-assigns it every corrector; here the assignments are the device's, so the
        // vector would stay at its construction for the whole run -- and updateMixtureBoundary, which the
        // alpha hook calls for rho on a patch, blends rho2 with it where it finds it. Emptied, that function
        // takes 1 - alpha1's patch value, as this loop always had it. FOUND by the damBreak gate's `inflow`
        // profile the day the reader began filling it: p_rgh 2.6e-04 and U 1.7e-04 from OpenFOAM by step
        // three, the atmosphere's rho blended with the alpha2 of a start that had no water there.
        f.alpha2Bnd.clear();
    }
    // gradSchemes: every scalar gradient on this arm takes the case's own entry. grad(p_rgh) goes through
    // deviceGradOf at the corrected laplacian's explicit correction; alpha1's and alpha2's limiter
    // gradients through the alpha step (DeviceAlphaStepInput::gradAlpha1LeastSquares and its siblings);
    // nHat through deviceInterfaceCorrect (DeviceAlphaStepInput::nHatGradLeastSquares); grad(rho)'s one
    // consumer is snGrad(rho), which the interfaceForces hook takes on the HOST with f.gradRho. NOT
    // grad(pcorr): CorrectPhi runs on the host on both arms (correctPhi, inter_correct_phi_cpp.cu) and
    // takes the entry through correctPhiControlsOf -- gated on LES/nozzleFlow2D `pcorrGrad`, grad(pcorr)
    // leastSquares on a mesh non-orthogonal to 40 degrees with one non-orthogonal pass, where the entry
    // moves OpenFOAM's own U by 1.7e-05.
    //
    // RAS/electrostaticDeposition is the case that needs them: `gradSchemes { default cellLimited
    // leastSquares 1; }`, host arm RUNS. It is the only device refusal in this port that a stock
    // tutorial reaches, which is why the sites were lifted at all.
    C.alphaInput.nHatGradLeastSquares = f.interface.nHatGrad.leastSquares;
    C.alphaInput.nHatGradCellLimitK   = f.interface.nHatGrad.cellLimitK;
    // deviceInterfaceCorrect takes grad(alpha1) unsmoothed; the host's calculateK smooths a copy first
    // (interfaceProperties.C:119-131), and the boundary hook above runs THAT one, so without this the
    // two halves of one nHatf would come from two different fields
    if (f.interface.nAlphaSmoothCurvature > 0)
        throw std::runtime_error(
            "brae interFoam (device): nAlphaSmoothCurvature is not ported to the device curvature "
            "(deviceInterfaceCorrect). The host arm runs it. Refused rather than take the unsmoothed "
            "gradient.");
    // grad(U) under leastSquares: the momentum's dev2 term takes it (gpu::MomentumInput::
    // gradUSchemeLeastSq, which refuses it beside any site still Gauss), and so do the kEpsilon and
    // kOmegaSST closures (co.gradULeastSq, inter_turbulence_cpp.cu readGradU). The LES kEqn closure
    // does not: device_les_keqn.cu builds its production from deviceGradU alone.
    if (f.gradULeastSq && f.turbulence.model == cpu::interFoam::InterRasModel::KEqnLES)
        throw std::runtime_error(
            "brae interFoam (device): fvSchemes grad(U) resolves to leastSquares under LES kEqn, whose "
            "device closure takes grad(U) Gauss (device_les_keqn.cu). The host arm runs it. Refused "
            "rather than run another gradient.");
    // the entry of each outer corrector: `<alpha>Final` on the last (InterFields::aSolveFinal)
    auto setAlphaSolve = [&](bool finalOuter)
    {
        const InterFields::AlphaLinearSolve& as = finalOuter ? f.aSolveFinal : f.aSolve;
        C.alpha.preSolve.minIter = as.minIter;   // gated on laminar/damBreak `alphaminiter`
        C.alpha.preSolve.tol = as.tol;
        C.alpha.preSolve.relTol = as.relTol;
        C.alpha.preSolve.maxIter = as.maxIter;
        C.alpha.preSolve.smoothSolver = as.gaussSeidel();
        C.alpha.preSolve.symmetric = (as.smoother == "symGaussSeidel");
        C.alpha.preSolve.nSweeps = as.nSweeps;
    };
    setAlphaSolve(true);
    C.mules = DeviceMulesControls{f.mulesCtl.nLimiterIter, f.mulesCtl.smoothLimiter,
                                  f.mulesCtl.extremaCoeff, f.mulesCtl.boundaryExtremaCoeff};
    C.alphaInput.cAlpha = f.interface.cAlpha;
    // the CONSTRUCTOR's deltaN, which buildInterFields took off the mesh before any motion -- the
    // same number the host arm's calculateK uses, and not this mesh's (InterfaceCoeffs::deltaN)
    C.alphaInput.deltaN = f.interface.deltaN;
    // The alpha fluxes' schemes, EVERY ONE NAMED and neither mapping ending in a fall-through: both
    // used to, and `Gauss interfaceCompression` would have been taken as vanLeer on one flux and as
    // linear on the other without a word.
    auto alphaScheme = [](AlphaFluxScheme s, const char* which) -> DeviceAlphaScheme
    {
        switch (s)
        {
            case AlphaFluxScheme::linear:  return DeviceAlphaScheme::linear;
            case AlphaFluxScheme::upwind:  return DeviceAlphaScheme::upwind;
            case AlphaFluxScheme::vanLeer: return DeviceAlphaScheme::vanLeer;
            case AlphaFluxScheme::interfaceCompression:
                return DeviceAlphaScheme::interfaceCompression;
        }
        throw std::runtime_error(
            std::string("brae interFoam -device: the case's ") + which + " scheme is not one this "
            "loop implements (linear, upwind, vanLeer, interfaceCompression).");
    };
    // localEuler: the pre-solve's fvm::ddt and CMULES read the local step (unless the gate's control
    // switches the consumer off, which is what the host loop's control does too)
    C.alphaInput.rDeltaT = (f.lts && !ltsScalar.count("alpha")) ? &dRDeltaT : nullptr;
    C.rDeltaTUEqn = (f.lts && !ltsScalar.count("ueqn")) ? &dRDeltaT : nullptr;
    C.rDeltaTfInt = (f.lts && !ltsScalar.count("ddtcorr")) ? &dRDeltaTfI : nullptr;
    C.rDeltaTfBnd = (f.lts && !ltsScalar.count("ddtcorr")) ? &dRDeltaTfB : nullptr;
    // fvSolution's cached grad(U): the host's field packed for the device -- validate() ran on the host, so the
    // registry the first assembly reuses is that one, and so is what the host-closure instrument leaves
    auto uploadHostGradU = [&]()
    {
        const std::size_t n = static_cast<std::size_t>(nC);
        std::vector<scalar> t9(9*n);
        for (std::size_t c = 0; c < n; ++c)
        {
            const scalar* q = &f.gradUCache.cells[c].xx;
            for (int k = 0; k < 9; ++k) t9[static_cast<std::size_t>(k)*n + c] = q[k];
        }
        std::size_t nB = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (!isCoupledInterfaceType(fvp[pi].type)) nB += static_cast<std::size_t>(fvp[pi].size);
        std::vector<scalar> b9(9*nB);
        std::size_t b = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            for (label i = 0; i < fvp[pi].size; ++i, ++b)
            {
                const scalar* q = &f.gradUCache.bnd[pi][static_cast<std::size_t>(i)].xx;
                for (int k = 0; k < 9; ++k) b9[static_cast<std::size_t>(k)*nB + b] = q[k];
            }
        }
        deviceSetGradU(dGradUCache, t9, b9, nC);
    };
    dGradUCache.on = f.gradUCache.on;
    C.gradUCache = dGradUCache.on ? &dGradUCache : nullptr;
    C.gradUUncachedControl = gradUUncached;
    C.gradUBndLiveControl = gradUBndLive;
    if (dGradUCache.on && f.gradUCache.valid)
    {
        uploadHostGradU();
    }
    C.alphaInput.alphaScheme  = alphaScheme(f.divPhiAlpha, "div(phi,alpha)");
    C.alphaInput.alpharScheme = alphaScheme(f.divPhirbAlpha, "div(phirb,alpha)");
    // ...and the gradient each limiter reads, by the field's OWN gradSchemes entry, as the host hands
    // fluxWithScheme gradAlpha1 for alpha1 and gradAlpha2 for alpha2 (alpha_eqn_cpp.cu:324-356)
    C.alphaInput.gradAlpha1LeastSquares = f.gradAlpha1.leastSquares;
    C.alphaInput.gradAlpha1CellLimitK   = f.gradAlpha1.cellLimitK;
    C.alphaInput.gradAlpha2LeastSquares = f.gradAlpha2.leastSquares;
    C.alphaInput.gradAlpha2CellLimitK   = f.gradAlpha2.cellLimitK;
    // EVERY SCHEME NAMED, NO default: this switch used to end in `default: upwind`, and interFoam's
    // `linear` -- which its own enum carries and three shipped tutorials name -- fell through it, so
    // a -device run of such a case would have convected upwind under the name `linear`.
    switch (f.divRhoPhiU)
    {
        case DivScheme::linearUpwind:   C.divScheme = brae::cpu::DivScheme::linearUpwind;   break;
        case DivScheme::linearUpwindV:  C.divScheme = brae::cpu::DivScheme::linearUpwindV;  break;
        case DivScheme::limitedLinear:  C.divScheme = brae::cpu::DivScheme::limitedLinear;  break;
        case DivScheme::limitedLinearV: C.divScheme = brae::cpu::DivScheme::limitedLinearV; break;
        case DivScheme::LUST:           C.divScheme = brae::cpu::DivScheme::LUST;           break;
        case DivScheme::vanLeerV:       C.divScheme = brae::cpu::DivScheme::vanLeerV;       break;
        case DivScheme::linear:         C.divScheme = brae::cpu::DivScheme::linear;         break;
        case DivScheme::upwind:         C.divScheme = brae::cpu::DivScheme::upwind;         break;
    }
    C.divSchemeCoeff = f.divRhoPhiUCoeff;
    C.nCorrectors = static_cast<int>(f.pimple.nCorrectors);
    C.mrf = f.mrfZones.empty() ? nullptr : &dMrf;
    C.cyc        = (dCyc.n > 0) ? &dCyc : nullptr;
    C.alphaPhiIf = (dCyc.n > 0) ? &dAlphaPhiIf : nullptr;
    C.rhoPhiIf   = (dCyc.n > 0) ? &dRhoPhiIf : nullptr;
    // ...and phig's three fields on the pair. dGhfIf is filled below, before the first step.
    C.stfIf       = (dCyc.n > 0) ? &dStfIf : nullptr;
    C.ghfIf       = (dCyc.n > 0) ? &dGhfIf : nullptr;
    C.snGradRhoIf = (dCyc.n > 0) ? &dSnRhoIf : nullptr;
    C.snGradPrghIf = (dCyc.n > 0) ? &dSnPrghIf : nullptr;
    C.nHatfIf     = (dCyc.n > 0) ? &dNHIf : nullptr;
    cycPhiForHost = (dCyc.n > 0) ? &dCyc.phi : nullptr;
    C.porosity = dPorosity.active ? &dPorosity : nullptr;
    C.mangroves = dMangroves.source() ? &dMangroves : nullptr;
    C.cn = (cnDdt || cnAlphaOnly) ? &dCn : nullptr;
    dCn.momentum = cnDdt;
    // p_rgh's reference, where the host driver sets it (inter_driver_cpp.cu:779-781). These three were
    // dead for as long as the device refused a case that needs one, and a step that never pins leaves the
    // singular system's level to the solver: MEASURED on laminar/mixerVessel2D before they were set, a
    // constant -2.17e+01 in p_rgh with a spread of only 1.5e-02 about it.
    C.needReference = f.pRef.needReference;
    C.pRefCell      = static_cast<int>(f.pRef.pRefCell);
    C.pRefValue     = f.pRef.pRefValue;
    C.nNonOrthogonalCorrectors = static_cast<int>(f.nNonOrthogonalCorrectors);
    // gradSchemes' `grad(U)`, which the momentum takes at TWO sites -- linearUpwind's reconstruction
    // and divDevReff's dev2 term -- and which this loop set at NEITHER. The host hands the same one
    // entry to both (inter_driver_cpp.cu:809, `mi.gradULimitK = f.gradULimitK`), and the case struct
    // carries one field because interFoam's tutorials name it once. Left at 0 the device ran the
    // viscous term on an unlimited gradient while the host limited it, which the refusal in front of
    // it made unreachable: the refusal-in-front-of-a-substitution shape again.
    C.gradULimitK       = f.gradULimitK;
    C.gradUSchemeLimitK = f.gradULimitK;
    C.gradUSchemeLeastSq = f.gradULeastSq;
    C.frozenFlow = f.pimple.frozenFlow;
    C.correctedLaplacian = f.laplacianScheme.corrected;
    // ...and grad(p_rgh)'s own gradSchemes entry, which the corrected laplacian's explicit correction is
    // built from. The host takes it through gradOf; the device now takes the same two numbers.
    C.prghGradLeastSquares = f.gradPrgh.leastSquares;
    C.prghGradCellLimitK   = f.gradPrgh.cellLimitK;
    C.nonOrthCoeffs = f.laplacianScheme.nonOrthCoeffs;
    C.snGradLimitCoeff = f.laplacianScheme.limitCoeff;
    C.momentumPredictor = f.momentumPredictorOn;
    C.relaxU = f.relaxUFinal;
    C.relaxEquationU = f.relaxEquationUFinal;
    // Both entries, selected per corrector inside the step -- and the case's own PCG with DIC where it
    // names one, which every shipped interFoam tutorial does. The DIC is the level-scheduled DILU with
    // lower aliased to upper, bit-identical to DICPreconditioner.C (tests/test_device_dic.cu). Any other
    // solver still runs the device BiCGStab, under the notice buildInterFields already printed.
    //
    // ...AND THE CASE'S OWN GAMG, where it names that: OpenFOAM's V-cycle on the device
    // (device_gamg_solver.cuh) on the host-built faceAreaPair hierarchy. The device's has the DIC
    // smoother, which is what every shipped interFoam tutorial that names GAMG asks for; the other
    // three the host runs are refused here rather than run as DIC.
    for (const InterFields::PressureLinearSolve* entry : {&f.pSolve, &f.pSolveFinal})
    {
        // ...and the GAMG PRECONDITIONER, which this loop runs too (devicePcgGamgSolve): the same
        // PCG, with that sub-dictionary's V-cycles in place of DIC's sweeps. Its smoother is checked
        // like the solver's, on the SUB-DICTIONARY's entry, because that is where it is written.
        const std::string& smoother = entry->pcgGamg() ? entry->gamgPrecond.gamg.smoother
                                                       : entry->gamg.smoother;
        if ((entry->gamgSolver() || entry->pcgGamg()) && !deviceGamgSmootherPorted(smoother))
        {
            throw std::runtime_error(
                "brae interFoam -device: fvSolution's GAMG entry for p_rgh asks for `smoother "
                + smoother + "`, which the device's GAMG does not run (device_gamg_solver.cuh has "
                "DIC, DICGaussSeidel, GaussSeidel and symGaussSeidel). Refused rather than smoothed "
                "with something the case did not name.");
        }
    }
    // THE DIC SCHEDULE IS BUILT ONLY WHERE A PRESSURE SOLVE READS IT. It is OpenFOAM's DIC -- the level schedule
    // of the incomplete Cholesky sweep -- and three solvers take it, all of them the CASE'S OWN: PCG with DIC,
    // GAMG (its fine level) and PCG preconditioned by GAMG (device_inter_pressure_step.cu). Under the pressure
    // rule p_rgh runs the AMG-PCG, whose smoother is weighted Jacobi and which never reads it; it was built
    // all the same, at start-up and again after every change of topology. MEASURED: 14 ms a step of
    // damBreakWithObstacle's 272 and 7 of RAS/motorBike's 197. A solve that needs it and finds none refuses by
    // name, as before.
    //   BRAE_CONTROL_DIC_SCHEDULE_ALWAYS=1  builds it whatever the path, as before
    //   BRAE_CONTROL_DIC_SCHEDULE_NEVER=1   a gate's CONTROL: never built, so the case's own solver must refuse
    const bool dicSchedule = [&]()
    {
        if (std::getenv("BRAE_CONTROL_DIC_SCHEDULE_NEVER") != nullptr) return false;
        if (std::getenv("BRAE_CONTROL_DIC_SCHEDULE_ALWAYS") != nullptr) return true;
        if (std::getenv("BRAE_PRESSURE_CASE_SOLVER") == nullptr) return false;
        return f.pSolve.pcgDIC() || f.pSolve.gamgSolver() || f.pSolve.pcgGamg()
            || f.pSolveFinal.pcgDIC() || f.pSolveFinal.gamgSolver() || f.pSolveFinal.pcgGamg();
    }();
    DeviceDilu dic;
    if (dicSchedule)
    {
        dic = buildDeviceDilu(m.owner(), m.neighbour(), nC);
        C.dic = &dic;
    }
    else
    {
        std::printf("  DIC schedule: not built -- no pressure solve here runs the case's own DIC or GAMG; "
                    "BRAE_CONTROL_DIC_SCHEDULE_ALWAYS=1 builds it\n");
    }
    std::vector<DeviceSolverPerf> pLog, aLog, uLog[3];
    C.momentumSolveLog = uLog;
    C.pressureSolveLog = &pLog;
    C.alpha.preSolveLog = &aLog;
    C.pressurePcgDIC = f.pSolve.pcgDIC();
    C.pressureFinalPcgDIC = f.pSolveFinal.pcgDIC();
    DeviceGamgCache gamgCache;
    gamgCache.mesh = &m;
    gamgCache.geometry = &g;
    gamgCache.host = &meshAgglomeration;
    GamgSolveLog gamgLog;
    C.pressureGamg = f.pSolve.gamgSolver() ? &f.pSolve.gamg : nullptr;
    C.pressureFinalGamg = f.pSolveFinal.gamgSolver() ? &f.pSolveFinal.gamg : nullptr;
    C.pressurePcgGamg = f.pSolve.pcgGamg() ? &f.pSolve.gamgPrecond : nullptr;
    C.pressureFinalPcgGamg = f.pSolveFinal.pcgGamg() ? &f.pSolveFinal.gamgPrecond : nullptr;
    C.gamgCache = &gamgCache;
    DeviceAmgPcgCache amgPcgCache;
    amgPcgCache.mesh = &m;
    amgPcgCache.geometry = &g;
    amgPcgCache.caseDir = caseDir;
    amgPcgCache.memo = &amgHierarchyMemo;
    C.amgPcg = &amgPcgCache;
    C.nonConformingAmi = nonConformingAmi;
    C.gamgLog = &gamgLog;
    C.pressure.tol = f.pSolve.tol;
    C.pressure.relTol = f.pSolve.relTol;
    C.pressure.maxIter = f.pSolve.maxIter;
    C.pressureFinal.tol = f.pSolveFinal.tol;
    C.pressureFinal.relTol = f.pSolveFinal.relTol;
    C.pressureFinal.maxIter = f.pSolveFinal.maxIter;
    // THE CASE'S OWN SOLVE FOR U, where a hardcoded 1e-12 on Jacobi-BiCGStab used to stand. Which
    // entry fvMatrix::solve() selects is the mesh's finalIteration flag: `UFinal` on the LAST outer
    // corrector and `U` on the others (inter_driver_cpp.cu:697-698, and the note on
    // InterFields::uSolve). Set per outer corrector in the loop below.
    auto setMomentumSolve = [&](bool finalOuter)
    {
        // UEqn.relax() by the name of this outer corrector (InterFields::relaxEquationUFinal) -- before
        // the early return: the matrix is relaxed whether or not the predictor solves it
        C.relaxU = finalOuter ? f.relaxUFinal : f.relaxU;
        C.relaxEquationU = finalOuter ? f.relaxEquationUFinal : f.relaxEquationU;
        if (!f.momentumPredictorOn) return;
        const InterFields::AlphaLinearSolve& us = finalOuter ? f.uSolveFinal : f.uSolve;
        C.momentum.tol = us.tol;
        C.momentum.relTol = us.relTol;
        C.momentum.maxIter = us.maxIter;
        C.momentum.minIter = us.minIter;
        // minIter reaches BOTH device branches: deviceSymGaussSeidel takes it, and
        // deviceJacobiBiCGStab has taken it on both overloads all along (device_pcg.cuh:128-138) --
        // device_inter_step.cu simply never passed it. The refusal that stood here claimed that branch
        // had no iteration floor; it was wrong about brae's own code, and the fix was to pass the
        // argument rather than to refuse the case.
        C.momentum.smoothSolver = us.gaussSeidel();
        C.momentum.symmetric = (us.smoother == "symGaussSeidel");
        C.momentum.nSweeps = us.nSweeps;
    };
    setMomentumSolve(true);
    C.takeUAtBoundary = &dTakeU;
    C.uFluxIsRhoPhi = uNamesRhoPhiAny ? &dUNamesRhoPhi : nullptr;
    if (deviceClosure)
    {
        C.nutCell = &dTurb.nut;
        C.nutBnd = &dTurb.nutBnd;
    }
    { const SolutionDirections sd = solutionDirections(fvp);
      for (int k = 0; k < 3; ++k) C.solutionD[k] = sd.d[k]; }

    DevicePhaseProperties props{f.mixture.phases.rho1, f.mixture.phases.nu1,
                                f.mixture.phases.rho2, f.mixture.phases.nu2};

    // ---- the state on the device -----------------------------------------------------------------
    std::vector<scalar> ux(nC), uy(nC), uz(nC);
    for (label c = 0; c < nC; ++c)
    { ux[c] = f.U.internal[c].x; uy[c] = f.U.internal[c].y; uz[c] = f.U.internal[c].z; }

    DeviceBuffer<scalar> dA(f.alpha1.internal), dAOld(f.alpha1.internal);
    DeviceBuffer<scalar> dUx(ux), dUy(uy), dUz(uz), dUox(ux), dUoy(uy), dUoz(uz);
    mappedUCells[0] = &dUx;
    mappedUCells[1] = &dUy;
    mappedUCells[2] = &dUz;
    mappedUOld[0] = &dUox;
    mappedUOld[1] = &dUoy;
    mappedUOld[2] = &dUoz;
    // U.oldTime()'s PATCH values, snapshotted with the cells below: ddtCorr's boundary half
    // interpolates the STORED patch value on an uncoupled patch, not the face cell
    DeviceBuffer<scalar> dUobx, dUoby, dUobz;
    // A RESTART: the OLD-TIME level OpenFOAM reads back out of U_0, cells and patch values (see
    // inter_cn_restart.cuh). It goes into the OLD level and not the old-old one BECAUSE the rotation at
    // the top of this loop's first step moves it there -- U_0_0 = U_0 = the file, then U_0 = U at the
    // start time -- which is exactly what OpenFOAM's storeOldTime does on that step. Seeding the old-old
    // level directly would be overwritten by that rotation.
    if (cnDdt)
    {
        std::vector<vector> uOO;
        std::vector<std::vector<vector>> uOOBnd;
        if (readCnOldOld(f.cnRestart, "U_0", static_cast<std::size_t>(nC), fvp, uOO, uOOBnd))
        {
            std::vector<scalar> cx(nC), cy(nC), cz(nC), bx, by, bz;
            for (label c = 0; c < nC; ++c)
            { cx[c] = uOO[c].x; cy[c] = uOO[c].y; cz[c] = uOO[c].z; }
            dUox.copyFrom(cx); dUoy.copyFrom(cy); dUoz.copyFrom(cz);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (const vector& v : uOOBnd[pi])
                {
                    bx.push_back(v.x); by.push_back(v.y); bz.push_back(v.z);
                }
            }
            dUobx.copyFrom(bx); dUoby.copyFrom(by); dUobz.copyFrom(bz);
        }
    }
    DeviceBuffer<scalar> dPhiI(f.phi.internal);
    DeviceBuffer<scalar> dPrgh(f.p_rgh.internal), dP;
    prghForHooks = &dPrgh;
    pForHooks = &dP;
    DeviceBuffer<scalar> dNH(f.nHatf.internal), dNHB(flattenPatches(f.nHatf.boundary, fvp));
    // ...and ON THE PAIR, seeded from the same field buildInterFields built: at the first step of a
    // run that normal is calculateK's own.
    if (dCyc.n > 0)
    {
        dNHIf.copyFrom(coupledFace(f.nHatf, cyclics));
    }
    DeviceBuffer<scalar> dABnd(patchValues(f.alpha1, fvp)), dK(f.K);
    // |Sf| over the full face array IN THE DEVICE'S ORDER -- internal faces, then the boundary patches
    // with the coupled ones LEFT OUT, as every array the pressure step indexes it beside is laid out
    // (fullFace). It was uploaded in MESH order, which is the same array only while no coupled patch
    // precedes another patch: on damBreakLeakage the two symmetry blocks follow the pair and read each
    // other's neighbours' areas. NOT DISCRIMINATED by any gate -- phig is zero on every patch that
    // could see it there (snGrad(rho) and stf both vanish on a symmetry or a wall) -- so this is a
    // correction by construction and is claimed as nothing more.
    auto magSfAll = [&]()
    {
        SurfaceScalarField a;
        const label nIfA = m.nInternalFaces();
        a.internal.assign(g.magSf().begin(), g.magSf().begin() + nIfA);
        a.boundary.resize(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            a.boundary[pi].assign(g.magSf().begin() + fvp[pi].start,
                                  g.magSf().begin() + fvp[pi].start + fvp[pi].size);
        }
        return fullFace(a, fvp);
    };
    DeviceBuffer<scalar> dGh(f.gh), dGhf, dMagSf(magSfAll());
    { SurfaceScalarField gf; gf.internal = f.ghfInternal; gf.boundary = f.ghfBoundary;
      dGhf.copyFrom(fullFace(gf, fvp));
      // ghf on the pair: gravity dotted with the face centre, which does not change with the solution
      if (!cyclics.empty()) dGhfIf.copyFrom(coupledFace(gf, cyclics)); }
    DeviceBuffer<scalar> dRho, dMu, dNu;
    DeviceVectorBoundary dbU = buildDeviceVectorBoundary(f.U, fvp, g, false, nullptr, false);
    // the body's faces for its load on the device, kept across moves (deviceInterBodyLoad)
    InterBodyLoadFaces bodyLoadFaces;
    // the io switch on the state the run starts from, as rhoSimpleFoam's device arm does right after its
    // own build (rhoSimpleFoam.cu:391): anything that reads dbU before the first momentum assembly --
    // correctPhi's constrainHbyA, the alpha step's gradients -- would otherwise see an inletOutlet as a
    // fixedValue wall at its inletValue.
    if (uNamesRhoPhiAny) deviceUpdateInletOutlet(dbU, uSwitchFlux(dPhiB));
    else                 deviceUpdateInletOutlet(dbU, dPhiB);

    // THE MESH UPDATE'S OWN OBJECTS, as the host driver keeps them (inter_driver_cpp.cu): the mesh's
    // GAMG hierarchy, which the motion solve builds and the run keeps, and the case's CorrectPhi
    // controls, which interMeshUpdate uses when `correctPhi` is on.
    const CorrectPhiControls meshCpc = withDevicePcorr(correctPhiControlsOf(f, meshAgglomeration));
    // the volumes the mesh had before this step's move; empty on a static mesh, where the ddt's
    // other branch runs
    DeviceBuffer<scalar> dV0;
    // ...and the volumes two steps back (fvMesh::V00), which only CrankNicolson's moving branch reads
    DeviceBuffer<scalar> dV00;
    // ...and the mesh flux the move produced, which the pressure corrector makes phi relative to
    DeviceBuffer<scalar> dMeshPhi;
    // Uf.oldTime() and the face flux ddtCorr reads off it, (Sf & Uf.oldTime()) per internal face.
    // The host driver keeps the same pair (UfOld, dc.UfOld); on a moving mesh OpenFOAM's ddtCorr
    // takes this in phi.oldTime()'s place (EulerDdtScheme's fvcDdtUfCorr).
    SurfaceVectorField UfOld = f.Uf;
    DeviceBuffer<scalar> dPhiUfOld;
    // ...and UNDER CRANKNICOLSON its old-old level and the four component arrays each of them needs on
    // the device: fvcDdtUfCorr is built from Uf.oldTime() and Uf.oldTime().oldTime() as VECTORS, on
    // the internal faces and the boundary faces. `UfOOExists` is the host driver's lazy creation --
    // GeometricField::oldTime() on a level that has never been stored returns the current one.
    SurfaceVectorField UfOO = f.Uf;
    bool UfOOExists = false;
    DeviceBuffer<scalar> dUfOld[3], dUfOldB[3], dUfOO[3], dUfOOB[3];
    // ...and the ABSOLUTE flux the pressure step leaves for fvc::correctUf below, which reads phi
    // one line before makeRelative turns it relative (pEqn.H:66 and :69).
    DeviceBuffer<scalar> dPhiAbsI, dPhiAbsB;
    // ...and on the pair's faces, with the mesh flux there (DeviceInterPressureInput::meshPhiIf)
    DeviceBuffer<scalar> dPhiAbsIf, dMeshPhiIf;
    SurfaceScalarField phiAbs;
    // ...and rAU, which the NEXT step's mesh update solves CorrectPhi with (interFoam.C:138,
    // correctPhi.H) on a case that asks for it
    DeviceBuffer<scalar> dRAU;

    // THE cyclicACMI RESCALE, through the alpha step's geometryUpdate -- after phic, before the
    // pre-solve, ONCE PER TIME STEP -- with the same host call the host loop makes and at the same
    // clock: `stepTime` is rep.time + rep.deltaT, the ACCUMULATED sum the host hands rescale(), and
    // the baffle opens on the step where that sum first passes the scale's threshold (500 additions of
    // 1e-3 are 0.50000000000000033, not 0.5). What follows it re-uploads what the device holds of the
    // geometry that moved, IN PLACE:
    //   the mesh's areas, volumes and centres        refreshDeviceMeshGeometry, from the host's g --
    //                                                which keeps its cached weights and deltaCoeffs
    //                                                across a rescale, as OpenFOAM's static mesh does
    //   the pair's own areas                         refreshDeviceCyclicAreas, and ONLY the areas
    //   |Sf| for phig                                dMagSf
    // dbU is rebuilt by the momentum's updateUBoundary before anything reads it, and the grad(U) memo
    // carries the boundary areas in its fingerprint for exactly this step (device_kepsilon.cu).
    bool acmiRescaledThisStep = false;
    if (acmi && acmi->scaled())
    {
        // the closure's boundary arrays are built once and keep the OLD areas on the non-overlap
        // patches. That is inert while k, epsilon and nut are zero-gradient there -- a coefficient of
        // zero times an area -- which is what a symmetry patch gives them; anything else is refused
        if (deviceClosure)
        {
            for (const cpu::cyclicACMI::Side& side : acmi->sides())
            {
                const std::size_t no = static_cast<std::size_t>(side.nonOverlap);
                const bool flat = f.turbulence.k.boundary[no]->bcCategory() == 0
                               && f.turbulence.nut.boundary[no]->bcCategory() == 0;
                if (!flat)
                {
                    throw std::runtime_error(
                        "brae interFoam -device: the cyclicACMI's non-overlap patch `" + fvp[no].name +
                        "` carries a turbulence condition that is not zero-gradient, and the device "
                        "closure's boundary areas are built once -- they would keep the area the patch "
                        "had before the interface moved. Run without -device.");
                }
            }
        }
        H.alpha.geometryUpdate = [&]()
        {
            if (acmiRescaledThisStep)
            {
                return;
            }
            acmi->rescale(stepTime, m, *mutableMesh->g, *mutableMesh->patches);
            acmiRescaledThisStep = true;
            refreshDeviceMeshGeometry(dm, m, g, fvp);
            ++meshGeometryEpoch;
            refreshDeviceCyclicAreas(dCyc, cyclics, g, fvp);
            dMagSf.copyFrom(magSfAll());
        };
    }

    // THE OPENING BAFFLES (activeBaffleVelocity, activePressureForceBaffleVelocity on U: active_baffle_velocity_cpp.cuh),
    // updated once a time index at the forces hook (baffleUpdate, its call says why there), with the clock the PID
    // controller's update takes (the run's start index plus the step) and p as OpenFOAM's registered p stands at UEqn:
    // the last corrector's `p == p_rgh + rho*gh` (pEqn.H), which the device's p holds once a pressure step has formed
    // it, and createFields' at the first step (f.p). The areas go to the host geometry (the mesh's own, as the cyclicACMI
    // rescale writes it) and from it, in place, to the device copies that hold them:
    //   the device mesh's Sf and magSf on the walls' faces (the internal faces and the other patches do not move);
    //   |Sf| for phig (dMagSf, rebuilt whole at its own address);
    //   the cyclic pairs' Sf and magSf (refreshDeviceCyclicAreas);
    //   U's device boundary, built whole at the momentum hook's next call once the geometry count moves.
    // Kept as the cyclicACMI rescale keeps them: the volumes, centres, weights and delta coefficients, which a static
    // mesh never recomputes. ddtCorr's flux of U.oldTime() is formed in the pressure step from the areas as they stand.
    // CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN=1: the fraction kept where it starts; CONTROL
    // BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED=1: the fraction moves and the areas stay the mesh's own.
    std::vector<activeBaffle::Baffle> baffles = activeBaffle::collect(fvp, g, f.U, cyclics);
    std::vector<std::size_t> baffleSideStart;
    std::vector<label> baffleSideCells;
    std::vector<label> baffleWallBnd;
    DeviceBuffer<label> dBaffleSideCells;
    DeviceBuffer<scalar> dBaffleSideP;
    if (!baffles.empty())
    {
        const std::string who = "brae interFoam -device: U patch `" + baffles.front().name + "` (" +
                                baffles.front().type + "): ";
        // a closure's device boundary arrays are built once (the cyclicACMI refusal above): they would keep the areas
        // the wall had before the baffle moved
        if (f.turbulence.on)
        {
            throw std::runtime_error(who + "under a turbulence model, whose boundary arrays are built once and would keep "
                                     "the wall's starting areas. Carried laminar only.");
        }
        if (dyn || (f.amr && f.amr->active))
        {
            throw std::runtime_error(who + "on a moving or refining mesh; the baffle's starting areas are the static "
                                     "mesh's. Carried on a static mesh only.");
        }
        if (acmi && acmi->scaled())
        {
            throw std::runtime_error(who + "beside a cyclicACMI whose scale moves the mesh's areas too; the two are not "
                                     "composed. Refused.");
        }
        if (f.pimple.frozenFlow)
        {
            throw std::runtime_error(who + "under frozenFlow, which constructs no UEqn and so never updates the baffle "
                                     "(interFoam.C); the forces hook that carries the update runs before the frozen "
                                     "flow's return. Refused.");
        }
        if (f.ddtU == DdtScheme::CrankNicolson)
        {
            throw std::runtime_error(who + "under CrankNicolson, whose ddtCorr keeps the pair's old corrections across "
                                     "steps on the areas they were formed on; not carried. Refused.");
        }
        // the areas are written into the mesh's own geometry, which this loop reads as `g`
        if (!mutableMesh || mutableMesh->g != &g)
        {
            throw std::runtime_error(who + "the loop was not handed the mesh's geometry to rescale. Refused.");
        }
        for (const activeBaffle::Baffle& b : baffles)
        {
            baffleSideStart.push_back(baffleSideCells.size());
            const std::vector<label> side = activeBaffle::sideCells(b, fvp);
            baffleSideCells.insert(baffleSideCells.end(), side.begin(), side.end());
            // the wall's first face on the uncoupled boundary layout the device mesh's boundary half has
            // (deviceMeshGeometryHost)
            label off = 0;
            for (label pj = 0; pj < b.wall; ++pj)
            {
                if (!isCoupledInterfaceType(fvp[static_cast<std::size_t>(pj)].type))
                {
                    off += fvp[static_cast<std::size_t>(pj)].size;
                }
            }
            baffleWallBnd.push_back(off);
            std::printf("  %s on %s: the open fraction moved at U's first fvMatrix of each time step, and the areas of "
                        "the wall and of the pair %s/%s split by it (the device geometry refreshed in place)\n",
                        b.type.c_str(),
                        b.name.c_str(),
                        fvp[static_cast<std::size_t>(b.cyclic)].name.c_str(),
                        fvp[static_cast<std::size_t>(b.nbr)].name.c_str());
        }
        dBaffleSideCells.copyFrom(baffleSideCells);
        baffleUpdate = [&]()
        {
            static const bool frozen = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN") != nullptr;
            static const bool unscaled = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED") != nullptr;
            const long timeIndex = static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex);
            std::vector<scalar> ps;
            if (pForHooks && pForHooks->size() == static_cast<std::size_t>(m.nCells()))
            {
                deviceGatherIndexed(*pForHooks, dBaffleSideCells, dBaffleSideP);
                ps = dBaffleSideP.host();
            }
            else
            {
                ps.reserve(baffleSideCells.size());
                for (const label c : baffleSideCells)
                {
                    ps.push_back(f.p[static_cast<std::size_t>(c)]);
                }
            }
            bool moved = false;
            for (std::size_t k = 0; k < baffles.size(); ++k)
            {
                const bool now = activeBaffle::update(baffles[k],
                                                      timeIndex,
                                                      stepDeltaT,
                                                      ps.data() + baffleSideStart[k],
                                                      fvp,
                                                      frozen);
                moved = moved || now;
                // the writer's open fraction (ActiveBaffleVelocityPatchField::State)
                auto* ab = dynamic_cast<ActiveBaffleVelocityPatchField*>(
                    f.U.boundary[static_cast<std::size_t>(baffles[k].wall)].get());
                ab->state().set = true;
                ab->state().openFraction = baffles[k].openFraction;
            }
            if (!moved || unscaled)
            {
                return;
            }
            for (const activeBaffle::Baffle& b : baffles)
            {
                activeBaffle::setAreas(b, fvp, *mutableMesh->g);
            }
            const auto put = [](
                DeviceBuffer<scalar>& d,
                std::size_t offset,
                const std::vector<scalar>& v)
            {
                if (v.empty()) return;
                if (offset + v.size() > d.size())
                {
                    throw std::runtime_error("brae interFoam -device: an opening baffle's areas fall outside the device "
                                             "mesh's arrays");
                }
                cudaCheck(cudaMemcpy(d.data() + offset, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice),
                          "active baffle areas");
            };
            for (std::size_t k = 0; k < baffles.size(); ++k)
            {
                const FvPatch& W = fvp[static_cast<std::size_t>(baffles[k].wall)];
                const std::size_t n = static_cast<std::size_t>(W.size);
                std::vector<scalar> sx(n), sy(n), sz(n), ms(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t fi = static_cast<std::size_t>(W.start) + i;
                    sx[i] = g.Sf()[fi].x;
                    sy[i] = g.Sf()[fi].y;
                    sz[i] = g.Sf()[fi].z;
                    ms[i] = g.magSf()[fi];
                }
                const std::size_t all = static_cast<std::size_t>(dm.nInternalFaces) +
                                        static_cast<std::size_t>(baffleWallBnd[k]);
                put(dm.Sfx, all, sx);
                put(dm.Sfy, all, sy);
                put(dm.Sfz, all, sz);
                put(dm.magSf, all, ms);
            }
            dMagSf.copyFrom(magSfAll());
            refreshDeviceCyclicAreas(dCyc, cyclics, g, fvp);
            ++meshGeometryEpoch;
        };
    }

    RunReport rep;
    rep.pcorrSolves = initPcorrSolves;
    rep.deltaT = f.deltaT;
    rep.turbulenceOnDevice = deviceClosure;
    // THE CLOCK STARTS WHERE THE START DIRECTORY SAYS, as the host loop's does (startTimeOf). This one
    // started at 0 whatever the directory was named, which a run from 0 cannot see and a RESTART
    // cannot survive: every time-dependent input -- a cyclicACMI's scale, a wave, a table, the mesh
    // motion -- was evaluated `startTime` early. adjustDeltaT and the write cadence measure from the
    // start (Time.C:1150), so they take rep.time - startTime, exactly rep.time when the start is 0.
    const scalar startTime = startTimeOf(startDir);
    rep.time = startTime;
    // a function object's active window is in the run's time (WriteCadence::startTime)
    f.writeCadence.startTime = startTime;
    // Time::writeTime_ for the step being taken, decided at its start (as ++runTime is), and the alpha flux
    // its last alpha solve leaves, copied out on the device only on a write step
    bool writeNow = false;
    DeviceBuffer<scalar> dAlphaPhiWriteI, dAlphaPhiWriteB, dAlphaPhiWriteIf;
    // alpha.<phase1>_0 of a sub-cycled alpha: alpha as the step found it, downloaded only on a write step
    std::vector<scalar> alphaOldWrite;
    std::vector<std::vector<scalar>> alphaOldBndWrite;
    // ...and alpha1Bnd as the step's last sub-cycle began, copied on the device on a write step
    DeviceBuffer<scalar> dAlphaSubBndWrite;
    std::vector<std::vector<scalar>> alphaSubBndWrite;
    // continuityErrs.H after every corrector, for uniform/cumulativeContErr -- one divergence and one
    // read-back per corrector, and none at all without a writer. A periodic pair's faces are not in
    // deviceDiv's sum; they cancel in the volume-weighted total up to rounding.
    if (writer)
    {
        H.correctorDone = [&](
            const DeviceBuffer<scalar>& phiInt,
            const DeviceBuffer<scalar>& phiBnd)
        {
            interPhase::Nested timed("hook correctorDone");
            // continuityErrs.H takes the ABSOLUTE flux (pEqn.H:64, before makeRelative at :70), which a
            // moving mesh's step hands back in dPhiAbs* before making phi relative
            const bool absolute = C.phiAbsIntOut && C.phiAbsBndOut;
            DeviceBuffer<scalar> divPhi;
            deviceDiv(
                dm,
                absolute ? *C.phiAbsIntOut : phiInt,
                absolute ? *C.phiAbsBndOut : phiBnd,
                divPhi);
            // ...AND THE PAIR's faces, which fvc::div sums into their own cells. Across a plain cyclic
            // the two sides cancel in the volume-weighted total; across a cyclicAMI they do not (the
            // weighted stencil is not conservative face by face) and on a moving mesh the flux here is
            // the absolute one. MEASURED on RAS/mixerVesselAMI, one step, without it: cumulativeContErr
            // 2.9e+09 of OpenFOAM's in relative terms, with every field at 7e-13.
            if (dCyc.n > 0 && std::getenv("BRAE_CONTROL_DEVICE_CONTERR_NO_PAIR") == nullptr)
            {
                const bool absIf = C.phiAbsIfOut
                                && C.phiAbsIfOut->size() == static_cast<std::size_t>(dCyc.n);
                deviceCyclicAddDivFlux(dCyc, absIf ? *C.phiAbsIfOut : dCyc.phi, dm.V, divPhi);
            }
            std::vector<scalar> dv;
            divPhi.copyTo(dv);
            writer->addContinuityError(rep.deltaT, dv, g.V());
        };
    }

    CellFaces ltsCells;
    unsigned long long ltsCellsId = 0;
    bool ltsCellsBuilt = false;
    // setRDeltaT's wave on the device, in the host's order (device_fvc_smooth.cuh). MEASURED on RAS/DTCHull:
    // the host wave is 430 ms a step. BRAE_CONTROL_WAVE_HOST=1 runs the host wave, the identity gate's other arm.
    static const bool waveHost = std::getenv("BRAE_CONTROL_WAVE_HOST") != nullptr;
    DeviceSmoothWave ltsWave;
    // interFoam.C:81-85, BEFORE the time loop and not under LTS: CourantNo.H on the flux the start has (the
    // pair's faces in the sum, as in the loop), then setInitialDeltaT.H -- see time_controls.cuh and the host
    // loop (inter_driver_cpp.cu).
    //   BRAE_CONTROL_INITIAL_DELTAT_SKIPPED=1: not made, as before
    if (!f.lts && f.timeCtl.base.adjustTimeStep)
    {
        static const bool skipped = std::getenv("BRAE_CONTROL_INITIAL_DELTAT_SKIPPED") != nullptr;
        const scalar Co0 = deviceAlphaCourantNo(dm, dPhiI, dPhiB, nullptr, rep.deltaT, dCyc.n > 0 ? &dCyc : nullptr,
                                                nullptr).CoNum;
        // the start's time index is the case's (uniform/time's on a restart), with a writer or without one
        const label startIndex = f.startTimeIndex;
        const scalar dt0 = setInitialDeltaT(rep.deltaT, Co0, f.timeCtl.base, startIndex, f.writeCadence);
        std::printf(skipped
            ? "  *** CONTROL MODE: setInitialDeltaT.H is not made before the time loop (Courant number %.17g, "
              "deltaT %.17g would be %.17g). This run is deliberately wrong. ***\n"
            : "  setInitialDeltaT: Courant number %.17g at the start, deltaT %.17g -> %.17g\n",
            (double)Co0, (double)rep.deltaT, (double)dt0);
        if (!skipped)
        {
            rep.deltaT = dt0;
        }
    }
    // p's PATCH VALUES UNDER frozenFlow. pEqn.H's `p == p_rgh + rho*gh` is all that assigns them after
    // createFields.H, and frozenFlow never reaches it (interFoam.C:156-159): OpenFOAM writes p as the start
    // left it, cells and patches. The write rebuilt the patches from the live density and gh, which the
    // alpha step and a mesh move change with no pressure corrector behind them. MEASURED 2026-10-07 on
    // laminar/sloshingTank2D with the switch: p 7.0e-03 from OpenFOAM's after one step and 1.4e-02 after
    // two on both loops, every other file at round-off (tests/interfoam_write/core/frozen_flow_moving.sh).
    //   BRAE_CONTROL_FROZEN_FLOW_P_REBUILT=1: a gate's CONTROL, deliberately wrong -- rebuilt at the write.
    static const bool frozenPRebuilt = std::getenv("BRAE_CONTROL_FROZEN_FLOW_P_REBUILT") != nullptr;
    const bool pPatchesFrozen = f.pimple.frozenFlow && !frozenPRebuilt;
    std::vector<std::vector<scalar>> pBFrozen;
    if (pPatchesFrozen)
    {
        pBFrozen = staticPressureBoundary(f.p_rgh, f.rhoBnd, f.ghfBoundary);
    }
    interPhase::start();
    poolStatsAt("start-up", false);
    hostTrim();
    for (label s = 0; s < nSteps; ++s)
    {
        interPhase::mark("0 between steps (clock, write, downloads)");
        if (!(rep.time < endTime - scalar(0.5)*rep.deltaT)) break;   // Time::run(), Time.C:1000
        if (s > 0) poolStatsAtStepEnd(static_cast<long>(s));
        poolPhase("step");
        // a step has ended: the pool hands back what has sat idle too long (DevicePool::endOfStep)
        if (s > 0) detail::devicePool().endOfStep();
        if (s > 0) hostTrimAfterFirstStep();
        // the pool's counters once the first step has asked for every size a fixed mesh needs
        if (s == 1 && !poolAtLoopSet)
        {
            poolAtLoopSet = true;
            poolSecondsAtLoop = detail::devicePool().mallocSeconds();
            poolMallocsAtLoop = detail::devicePool().mallocs();
            poolBytesAtLoop = detail::devicePool().mallocBytes();
            poolHeldAtLoop = detail::devicePool().heldBytes();
        }
        // whether Uf.oldTime() was STORED with its old-old level in existence, which is when OpenFOAM
        // starts writing Uf_0: the state the last step ended in (the host loop's UfOldStoredWithOO)
        const bool ufOldStoredWithOO = UfOOExists;

        // interFoam.C:98-100 -- CourantNo.H, alphaCourantNo.H, setDeltaT.H, and only THEN ++runTime.
        // Both numbers come off the flux the LAST step left behind and the step size still in force;
        // computing them after the step, or after deltaT moves, throttles on the wrong pair.
        //
        // OpenFOAM's two #includes each build their own surfaceSum(mag(phi)), and so do these two
        // calls. The host driver caches one and shares it, which is the single place it deliberately
        // differs from OpenFOAM; the device does not need to, so it does not.
        if (f.lts)
        {
            // setRDeltaT.H in the three includes' place (interFoam.C:94-103), before ++runTime, on the HOST
            // from this loop's fields: rhoPhi is the last alpha step's -- the host's createFields one at the
            // first step, before this loop has written any -- phi the last corrector's, rho the last
            // mixture's, alpha1 the cells and its STORED patch values (the alpha hook keeps f.alpha1's).
            // deltaT stays controlDict's: under localEuler it is 1 and no ddt reads it.
            SurfaceScalarField phiH = f.phi;
            dPhiI.copyTo(phiH.internal);
            unflatten(dPhiB, phiH.boundary);
            SurfaceScalarField rhoPhiH = f.rhoPhi;
            if (dRpI.size() > 0)
            {
                dRpI.copyTo(rhoPhiH.internal);
                unflatten(dRpB, rhoPhiH.boundary);
            }
            dA.copyTo(f.alpha1.internal);
            std::vector<scalar> rhoH = f.rho;
            if (dRho.size() == static_cast<std::size_t>(nC))
            {
                dRho.copyTo(rhoH);
            }
            SetRDeltaTInput ri;
            ri.rhoPhi = &rhoPhiH;
            ri.phi = &phiH;
            ri.alpha1 = &f.alpha1;
            ri.rho = &rhoH;
            // timeIndex > startTimeIndex + 1, before ++runTime: `s` steps of this run are done
            ri.damp = s > 1;
            // ...and the mesh's cell-to-face list, kept until the addressing changes (buildDeviceMesh stamps a
            // new addressingId at every topology change). BRAE_CONTROL_LTS_CELLS_REBUILT=1 rebuilds it every
            // step, as the call did before -- the identity check's other arm.
            if (!ltsCellsBuilt || ltsCellsId != dm.addressingId)
            {
                ltsCells = cellFaces(m);
                ltsCellsId = dm.addressingId;
                ltsCellsBuilt = true;
                ltsWave.built = false;
            }
            ri.cells = std::getenv("BRAE_CONTROL_LTS_CELLS_REBUILT") ? nullptr : &ltsCells;
            if (!waveHost)
            {
                ri.smooth = [&](std::vector<scalar>& field, scalar coeff)
                {
                    deviceSmooth(field, coeff, m, fvp, ltsCells, ltsWave);
                };
            }
            LocalEulerControls lec = f.ltsCtl;
            applySetRDeltaTControls(lec, ri.damp);
            interPhase::mark("0 before setRDeltaT (downloads)");
            const SetRDeltaTReport lr = setRDeltaT(f.rDeltaT, lec, ri, m, g, fvp);
            interPhase::mark("0 setRDeltaT (host)");
            rep.ltsLog.push_back(lr);
            rep.rDeltaTPerStep.push_back(f.rDeltaT);
            dRDeltaT.copyFrom(f.rDeltaT);
            // ddtCorr's face field, by the host's own interpolation (patch faces take the face cell's)
            const SurfaceScalarField rDeltaTf = interpolateRDeltaT(f.rDeltaT, m, g, fvp);
            dRDeltaTfI.copyFrom(rDeltaTf.internal);
            dRDeltaTfB.copyFrom(flattenPatches(rDeltaTf.boundary, fvp));
            if (verbose)
            {
                std::printf("  Flow time scale min/max = %.17g, %.17g\n", (double)lr.flowMin, (double)lr.flowMax);
                std::printf("  Smoothed flow time scale min/max = %.17g, %.17g\n",
                            (double)lr.smoothedMin, (double)lr.smoothedMax);
                if (lr.damped)
                {
                    std::printf("  Damped flow time scale min/max = %.17g, %.17g\n",
                                (double)lr.dampedMin, (double)lr.dampedMax);
                }
            }
        }
        else
        {
            // THE PAIR'S FACES ARE IN THE SUM (deviceAlphaCourantNo's header): dCyc holds their flux as the last
            // pressure corrector left it, which is the phi the two Courant numbers are taken of.
            //   BRAE_CONTROL_COURANT_CHECK=1   each cell's flux sum of BOTH numbers against the host's
            //                                  surfaceSumMagPhi of the same flux, every patch in its own order
            //                                  (the second times the host's nearInterface mask): a cell may
            //                                  differ by the order its faces were added in, not by a face. It
            //                                  also prints the two numbers, mean and max, as OpenFOAM's log
            //                                  does -- the gate holds them to that log.
            static const bool courantCheck = std::getenv("BRAE_CONTROL_COURANT_CHECK") != nullptr;
            //   BRAE_TRACE_COURANT_CELL=1      the cell that carries the Courant number, every step: its
            //                                  index, centre, volume, velocity and flux sum -- for a run whose
            //                                  time step falls where OpenFOAM's does not
            static const bool courantCell = std::getenv("BRAE_TRACE_COURANT_CELL") != nullptr;
            const DeviceCyclic* pairForCo = dCyc.n > 0 ? &dCyc : nullptr;
            std::vector<scalar> sumPhiDevice;
            std::vector<scalar> sumPhiBandDevice;
            const DeviceCourantNumbers co = deviceAlphaCourantNo(dm, dPhiI, dPhiB, nullptr, rep.deltaT, pairForCo,
                                                                 (courantCheck || courantCell) ? &sumPhiDevice
                                                                                               : nullptr);
            if (courantCell && sumPhiDevice.size() == g.V().size())
            {
                const std::vector<scalar>& vol = g.V();
                const std::vector<vector>& ctr = g.C();
                std::size_t at = 0;
                for (std::size_t c = 1; c < vol.size(); ++c)
                {
                    if (sumPhiDevice[c]/vol[c] > sumPhiDevice[at]/vol[at])
                    {
                        at = c;
                    }
                }
                std::vector<scalar> ux, uy, uz, al;
                dUx.copyTo(ux);
                dUy.copyTo(uy);
                dUz.copyTo(uz);
                dA.copyTo(al);
                std::printf("  Courant cell: %zu of %zu at (%.6g %.6g %.6g) V %.4e U (%.5g %.5g %.5g) alpha %.6g "
                            "sum|phi| %.4e Co %.4g\n", at, vol.size(), (double)ctr[at].x, (double)ctr[at].y,
                            (double)ctr[at].z, (double)vol[at], (double)ux[at], (double)uy[at], (double)uz[at],
                            (double)al[at], (double)sumPhiDevice[at],
                            (double)(scalar(0.5)*sumPhiDevice[at]/vol[at]*rep.deltaT));
                // ...and, once it is fast, its faces: the cell across each, that cell's velocity, pressure
                // and phase, and the face's flux -- what the cell is being driven by
                const scalar speed = std::sqrt(ux[at]*ux[at] + uy[at]*uy[at] + uz[at]*uz[at]);
                if (speed > scalar(12))
                {
                    std::vector<scalar> pr, ph, nutC, kC;
                    dPrgh.copyTo(pr);
                    dPhiI.copyTo(ph);
                    if (dTurb.nut.size() == vol.size())
                    {
                        dTurb.nut.copyTo(nutC);
                        dTurb.k.copyTo(kC);
                    }
                    std::printf("    cell %zu: p_rgh %.6g nut %.4g k %.4g\n", at, (double)pr[at],
                                nutC.empty() ? 0.0 : (double)nutC[at], kC.empty() ? 0.0 : (double)kC[at]);
                    const std::vector<label>& own = m.owner();
                    const std::vector<label>& nei = m.neighbour();
                    for (std::size_t fi = 0; fi < own.size(); ++fi)
                    {
                        const bool internal = fi < nei.size();
                        if (static_cast<std::size_t>(own[fi]) != at
                         && !(internal && static_cast<std::size_t>(nei[fi]) == at))
                        {
                            continue;
                        }
                        if (internal)
                        {
                            const std::size_t o = static_cast<std::size_t>(own[fi]) == at
                                                ? static_cast<std::size_t>(nei[fi])
                                                : static_cast<std::size_t>(own[fi]);
                            std::printf("    face %zu -> cell %zu V %.3e U (%.5g %.5g %.5g) p_rgh %.6g alpha %.4g "
                                        "phi %.4e nut %.4g\n", fi, o, (double)vol[o], (double)ux[o],
                                        (double)uy[o], (double)uz[o], (double)pr[o], (double)al[o],
                                        (double)ph[fi], nutC.empty() ? 0.0 : (double)nutC[o]);
                        }
                        else
                        {
                            const char* name = "?";
                            for (const FvPatch& q : fvp)
                            {
                                if (static_cast<label>(fi) >= q.start && static_cast<label>(fi) < q.start + q.size)
                                {
                                    name = q.name.c_str();
                                }
                            }
                            std::printf("    face %zu on patch %s\n", fi, name);
                        }
                    }
                }
            }
            const DeviceCourantNumbers coBand = deviceAlphaCourantNo(dm, dPhiI, dPhiB, &dA, rep.deltaT, pairForCo,
                                                                     courantCheck ? &sumPhiBandDevice : nullptr);
            rep.CoNum = co.CoNum;
            rep.alphaCoNum = coBand.CoNum;
            if (courantCheck)
            {
                // said BEFORE the comparison, so a control that the comparison stops has its numbers in the log
                std::printf("  Courant check: Courant Number mean: %.17g max: %.17g\n",
                            (double)co.meanCoNum, (double)co.CoNum);
                std::printf("  Courant check: Interface Courant Number mean: %.17g max: %.17g\n",
                            (double)coBand.meanCoNum, (double)coBand.CoNum);
                // the flux of every boundary face in FACE order, as the host's loop takes it: a patch the
                // device keeps in its boundary list from dPhiB, a coupled one from the pair
                std::vector<scalar> hostInt;
                std::vector<scalar> flat;
                std::vector<scalar> pairFlux;
                std::vector<scalar> alphaHost;
                dPhiI.copyTo(hostInt);
                dPhiB.copyTo(flat);
                dA.copyTo(alphaHost);
                if (dCyc.n > 0)
                {
                    dCyc.phi.copyTo(pairFlux);
                }
                std::vector<scalar> all(static_cast<std::size_t>(m.nFaces() - nIf), scalar(0));
                std::size_t at = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        all[static_cast<std::size_t>(fvp[pi].start - nIf + i)] = flat[at++];
                    }
                }
                const std::vector<scalar> band = nearInterface(alphaHost);
                // how many faces of the pair carry a flux into a cell of the band: a fixture whose pair has
                // none holds nothing of the interface number's pair term
                label pairBandFaces = 0;
                std::size_t off = 0;
                for (const CyclicInterface& c : cyclics)
                {
                    const FvPatch& q = fvp[static_cast<std::size_t>(c.patch)];
                    for (std::size_t i = 0; i < c.faceCells.size(); ++i)
                    {
                        all[static_cast<std::size_t>(q.start - nIf) + i] = pairFlux[off + i];
                        if (pairFlux[off + i] != scalar(0)
                         && band[static_cast<std::size_t>(c.faceCells[i])] != scalar(0))
                        {
                            ++pairBandFaces;
                        }
                    }
                    off += c.faceCells.size();
                }
                const std::vector<scalar> want =
                    surfaceSumMagPhi(m.owner(), m.neighbour(), hostInt, all, nC, nIf);
                std::vector<scalar> wantBand(want.size());
                scalar largest = 0;
                for (std::size_t k = 0; k < want.size(); ++k)
                {
                    wantBand[k] = band[k]*want[k];
                    largest = std::fmax(largest, std::fabs(want[k]));
                }
                // a cell's faces are added in another order on the device: rounding of a sum of a dozen terms.
                // MEASURED worst, of the largest cell's sum: 2.8e-16 damBreakPorousBaffle, 3.4e-16
                // damBreakLeakage, 3.6e-16 mixerVesselAMI (83,656 coupled faces); the bound is a decade above.
                // A face left out moves its cell's sum by the face's own flux -- half of it, on the baffle.
                const scalar allowed = scalar(4.0e-15);
                auto held = [&](
                    const char* which,
                    const std::vector<scalar>& device,
                    const std::vector<scalar>& host) -> scalar
                {
                    if (device.size() != host.size())
                    {
                        throw std::runtime_error(
                            std::string("brae interFoam (device): BRAE_CONTROL_COURANT_CHECK: the ") + which
                            + " flux sum came down with " + std::to_string(device.size()) + " cells for "
                            + std::to_string(host.size()) + ".");
                    }
                    scalar worst = 0;
                    std::size_t worstCell = 0;
                    for (std::size_t k = 0; k < host.size(); ++k)
                    {
                        // written so that a sum that is not a number is the worst cell, and stops the run
                        const scalar d = std::fabs(host[k] - device[k]);
                        if (d <= worst) continue;
                        worst = d;
                        worstCell = k;
                    }
                    if (!(worst <= allowed*largest))
                    {
                        char buf[400];
                        std::snprintf(buf, sizeof(buf),
                                      "brae interFoam (device): BRAE_CONTROL_COURANT_CHECK: cell %zu's %s flux "
                                      "sum is %.17g on the device and %.17g as the host sums every patch's "
                                      "faces: %.3e of the largest cell's sum %.17g, allowed %.1e.", worstCell,
                                      which, device[worstCell], host[worstCell],
                                      (double)(largest > 0 ? worst/largest : worst), largest, (double)allowed);
                        throw std::runtime_error(buf);
                    }
                    return largest > 0 ? worst/largest : scalar(0);
                };
                const scalar offAll = held("whole", sumPhiDevice, want);
                const scalar offBand = held("interface band", sumPhiBandDevice, wantBand);
                // a call with no flux anywhere compares zeros and holds nothing: counted apart, and said
                // whenever the count of those that hold something, the worst cell or the pair's band grows
                static long compared = 0;
                static scalar worstSeen = -1;
                static label mostBandFaces = -1;
                if (largest > 0)
                {
                    ++compared;
                    const scalar now = std::fmax(offAll, offBand);
                    if (compared == 1 || now > worstSeen || pairBandFaces > mostBandFaces)
                    {
                        worstSeen = std::fmax(worstSeen, now);
                        mostBandFaces = pairBandFaces > mostBandFaces ? pairBandFaces : mostBandFaces;
                        std::printf("  Courant check: %ld calls with a flux compared; the worst cell is %.3g of "
                                    "the largest sum off the host's; %ld faces of the pair carry a flux into "
                                    "the interface band\n", compared, (double)worstSeen, (long)mostBandFaces);
                    }
                }
            }
            rep.deltaT = setDeltaTVoF(rep.deltaT, rep.CoNum, rep.alphaCoNum, f.timeCtl,
                                      rep.time - startTime, &f.writeCadence);
        }

        // Uf.oldTime(), snapshotted where the host driver snapshots it (inter_driver_cpp.cu:897,
        // alongside UOld and phiOld). The FLUX off it is built after this step's move, below: the
        // field is the step's, the geometry it is dotted with is the mesh's as it stands then.
        // ON A DYNAMIC MESH, which is moving OR topo-changing: Uf exists whenever mesh.dynamic() does
        // (createUfIfPresent.H) and ddtCorr reads its old level on the same condition (fvcDdt.C:219).
        // Asking `dyn` here left an ADAPTIVE case's UfOld at the field Uf started the run as, for the
        // whole run -- alpha was exact (2.2e-15) and p_rgh 1.5e-02, U 2.2e-01 and phi 3.6e-01 out,
        // measured against the host arm on damBreakWithObstacle. The rotation is the whole fix.
        if (f.meshIsDynamic)
        {
            // storeOldTime rotates the level that EXISTS, before the old one is overwritten -- the
            // host driver does it at the end of the step, which is the same place: between the last
            // read of UfOld and its reassignment
            if (UfOOExists) UfOO = UfOld;
            UfOld = f.Uf;
            // Uf is built for a dynamic mesh only (inter_case_cpp.cu, createUfIfPresent.H), and the
            // loop below reads it face by face -- so its size is checked rather than assumed.
            // Reading past it is what a missing Uf would do QUIETLY, and phiHbyA is six orders
            // larger than the field it feeds when that happens.
            if (UfOld.internal.size() != static_cast<std::size_t>(nIf))
            {
                throw std::runtime_error(
                    "brae interFoam -device: the case has a dynamic mesh but Uf has " +
                    std::to_string(UfOld.internal.size()) + " internal faces, not " +
                    std::to_string(nIf) + ". ddtCorr reads (Sf & Uf.oldTime()) off it on a dynamic "
                    "mesh (EulerDdtScheme's fvcDdtUfCorr); refusing rather than reading past it.");
            }
        }

        // the old-old levels CrankNicolson reads take the old ones first (GeometricField::storeOldTime
        // recurses into the old level before overwriting it)
        if (cnDdt)
        {
            deviceCopy(dAOO, dAOld);
            deviceCopy(dUoox, dUox);
            deviceCopy(dUooy, dUoy);
            deviceCopy(dUooz, dUoz);
            if (dUobx.size())
            {
                deviceCopy(dUoobx, dUobx);
                deviceCopy(dUooby, dUoby);
                deviceCopy(dUoobz, dUobz);
            }
            // rho's two patch levels, rotated with them: the old one is what the last step left
            if (keepCnPatches)
            {
                DeviceBuffer<scalar> now(flattenPatches(stepRhoBnd.empty() ? f.rhoBnd : stepRhoBnd, fvp));
                deviceCopy(dRhoOOB, dRhoOB.size() ? dRhoOB : now);
                deviceCopy(dRhoOB, now);
            }
        }
        // THE OLD-TIME LEVELS OF alpha, U AND phi ARE COPIED ON THE DEVICE. Each went down into a fresh host
        // vector and up again at every step, and nothing reads those host copies (phi's are read under
        // CrankNicolson alone, below, and are still taken there). MEASURED on laminar/waves/streamFunction
        // (160,000 cells), 2026-10-05: about 1.5 of the 2.3 ms of `0 step preparation`.
        deviceCopyNotViaHost(dAOld, dA, "alpha's old-time level");
        deviceCopyNotViaHost(dUox, dUx, "Ux's old-time level");
        deviceCopyNotViaHost(dUoy, dUy, "Uy's old-time level");
        deviceCopyNotViaHost(dUoz, dUz, "Uz's old-time level");
        {
            interPhase::Nested timed("step: U's old-time patch values up");
            // AN `empty` PATCH'S OLD-TIME VALUES ARE ITS CELLS' (EmptyPatchField::evaluate, and nothing moves U
            // between a step's last evaluate and the next step's start): mirrored on the device from the U this
            // step starts on, the other patches' packed and up run by run. Every face was flattened here by
            // push_back and uploaded in three copies: MEASURED on laminar/waves/streamFunction (320,000 of
            // 324,160 boundary faces empty), 1.5 ms a step. The momentum hook's switches cover it:
            // BRAE_CONTROL_U_EMPTY_FROM_HOST=1 as before, BRAE_CONTROL_U_EMPTY_CHECK=1 every entry against the
            // host's whole list, bitwise. BRAE_CONTROL_U_OLD_VALUES_NO_MIRROR=1 is the gate's CONTROL,
            // deliberately wrong: the mirror is skipped here alone and the entries keep the step before's.
            static const bool oldNoMirror = std::getenv("BRAE_CONTROL_U_OLD_VALUES_NO_MIRROR") != nullptr;
            const UBoundaryPlan oldPlan = uBoundaryPlan();
            DeviceBuffer<scalar>* dUob[3] = {&dUobx, &dUoby, &dUobz};
            std::vector<scalar> all[3];
            if (!oldPlan.emptyOnDevice || uEmptyCheck)
            {
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    for (const vector& v : f.U.boundary[pi]->value())
                    {
                        all[0].push_back(v.x);
                        all[1].push_back(v.y);
                        all[2].push_back(v.z);
                    }
                }
            }
            if (oldPlan.emptyOnDevice)
            {
                const std::size_t nHost = oldPlan.nHostFaces;
                std::vector<scalar> pack(3*nHost);
                std::size_t at = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
                    for (const vector& v : f.U.boundary[pi]->value())
                    {
                        pack[at] = v.x;
                        pack[nHost + at] = v.y;
                        pack[2*nHost + at] = v.z;
                        ++at;
                    }
                }
                if (at != nHost)
                {
                    throw std::runtime_error("brae interFoam: U's patches do not hold a value a face.");
                }
                if (nHost > 0)
                {
                    uValuesStage.copyFrom(pack);
                }
                for (int k = 0; k < 3; ++k)
                {
                    dUob[k]->resize(oldPlan.nBndAll);
                }
                deviceScatterRuns(uValuesStage, nHost, oldPlan.ranges, {dUob[0], dUob[1], dUob[2]}, {0, 1, 2});
                if (!uEmptyNoMirror && !oldNoMirror)
                {
                    const int nB = dm.nBndFaces;
                    mirrorEmptyFacesKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                        nB,
                        dm.bndIsEmpty.data(),
                        dm.bndCell.data(),
                        dUx.data(),
                        dUy.data(),
                        dUz.data(),
                        dUobx.data(),
                        dUoby.data(),
                        dUobz.data());
                    cudaCheck(cudaGetLastError(), "mirrorEmptyFacesKernel");
                }
                cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "U's old-time patch values");
                for (int k = 0; uEmptyCheck && k < 3; ++k)
                {
                    sameOnDevice("the old-time patch values", k, *dUob[k], all[k]);
                }
                static long checked = 0;
                if (uEmptyCheck && (++checked == 1 || checked % 10 == 0))
                {
                    std::printf("  U old-time patch values check: %ld steps, %zu boundary faces a component the "
                                "host's whole list, bitwise\n", checked, oldPlan.nBndAll);
                }
            }
            else
            {
                for (int k = 0; k < 3; ++k)
                {
                    dUob[k]->copyFrom(all[k]);
                }
            }
            // ...and at the first step the old-old patch values, which are the old ones (a copy)
            if (cnDdt && dUoobx.size() == 0)
            {
                deviceCopy(dUoobx, dUobx);
                deviceCopy(dUooby, dUoby);
                deviceCopy(dUoobz, dUobz);
            }
        }
        std::vector<scalar> poi, pob;
        DeviceBuffer<scalar> dPhiOI;
        DeviceBuffer<scalar> dPhiOB;
        deviceCopyNotViaHost(dPhiOI, dPhiI, "phi's old-time level");
        deviceCopyNotViaHost(dPhiOB, dPhiB, "phi's old-time patch level");
        // (the host copies CrankNicolson's old-old rotation reads, below -- and held to their sizes, because
        // an empty one handed to that rotation would shrink the old-old level to nothing without a message)
        if (cnDdt)
        {
            dPhiI.copyTo(poi);
            dPhiB.copyTo(pob);
            if (poi.size() != dPhiI.size() || pob.size() != dPhiB.size())
                throw std::runtime_error(
                    "brae interFoam (device): CrankNicolson's host copies of phi's old-time level are "
                    + std::to_string(poi.size()) + " and " + std::to_string(pob.size()) + " values for "
                    + std::to_string(dPhiI.size()) + " internal and " + std::to_string(dPhiB.size())
                    + " boundary faces.");
        }
        // ...and the PAIR's flux at the same instant. fvc::ddtCorr compares phi.oldTime() with the
        // flux of U.oldTime() on every face a coupled patch included, and the pressure corrector
        // rewrites cyc.phi, so the snapshot has to be taken here with the other two.
        std::vector<scalar> poif;
        DeviceBuffer<scalar> dPhiOIf;
        if (dCyc.n > 0)
        {
            dCyc.phi.copyTo(poif);
            dPhiOIf.copyFrom(poif);
            C.phiOldIf = &dPhiOIf;
        }
        if (cnDdt)
        {
            // phi.oldTime().oldTime(): rotated once it exists; CREATED, as a copy of phi.oldTime(), on
            // the step whose first ddtCorr evaluates dphidt0 and so asks for it -- the host driver's
            // phiOOExists, with the measurement
            const label thisIndex = s + 1;
            if (phiOOExists)
            {
                dPhiOOI.copyFrom(phiOldPrevI);
                dPhiOOB.copyFrom(phiOldPrevB);
            }
            else if (dCn.ddtCorrPhi.exists && dCn.ddtCorrPhi.timeIndex != thisIndex)
            {
                dPhiOOI.copyFrom(poi);
                dPhiOOB.copyFrom(pob);
                phiOOExists = true;
            }
            else
            {
                dPhiOOI.copyFrom(poi);   // read by nothing on the step the field is created
                dPhiOOB.copyFrom(pob);
            }
            // ...and the PAIR's old-old level, rotated by the SAME test: one surfaceScalarField's
            // levels, split across two arrays because the device keeps the coupled faces apart.
            if (dCyc.n > 0)
            {
                if (phiOOIfExists)
                {
                    dPhiOOIf.copyFrom(phiOldPrevIf);
                }
                else
                {
                    dPhiOOIf.copyFrom(poif);
                    if (dCn.ddtCorrPhi.exists && dCn.ddtCorrPhi.timeIndex != thisIndex)
                    {
                        phiOOIfExists = true;
                    }
                }
                phiOldPrevIf = poif;
                dCn.phiOOIf = &dPhiOOIf;
            }
            phiOldPrevI = poi;
            phiOldPrevB = pob;
            dCn.phiOOInt = &dPhiOOI;
            dCn.phiOOBnd = &dPhiOOB;
            // ...and ON A DYNAMIC MESH the Uf pair fvcDdtUfCorr takes in phi's place, with the same
            // lazy creation (the host driver's UfOOExists): the level is CREATED, as a copy of
            // Uf.oldTime(), on the step whose first ddtCorr evaluates dUfdt0 and so asks for it.
            //
            // DYNAMIC, not moving: fvcDdt.C:219 routes ddtCorr(U, phi, Uf) on mesh.dynamic(), and a
            // REFINING mesh is dynamic. Asking `dyn` here left an adaptive case's CN ddtCorr on the PHI
            // branch, which CREATES ddtCorrDdt0(phi) -- a level OpenFOAM never makes on such a case, and
            // the level the host arm does not have either. The adaptive branch's own check caught it.
            if (f.meshIsDynamic)
            {
                if (!UfOOExists && dCn.ddtCorrUf.exists && dCn.ddtCorrUf.timeIndex != thisIndex)
                {
                    UfOO = UfOld;
                    UfOOExists = true;
                }
                if (!UfOOExists)
                {
                    UfOO = UfOld;   // read by nothing on the step the field is created
                }
                uploadSurfaceVector(UfOld, fvp, dUfOld, dUfOldB);
                uploadSurfaceVector(UfOO, fvp, dUfOO, dUfOOB);
                for (int k = 0; k < 3; ++k)
                {
                    dCn.UfOld[k] = &dUfOld[k];
                    dCn.UfOldBnd[k] = &dUfOldB[k];
                    dCn.UfOO[k] = &dUfOO[k];
                    dCn.UfOOBnd[k] = &dUfOOB[k];
                }
            }
            dCn.alpha1OO = &dAOO;
            dCn.UOO[0] = &dUoox; dCn.UOO[1] = &dUooy; dCn.UOO[2] = &dUooz;
            dCn.UOOBnd[0] = &dUoobx; dCn.UOOBnd[1] = &dUooby; dCn.UOOBnd[2] = &dUoobz;
            if (keepCnPatches)
            {
                cnPatchRhoU.rhoOld = &dRhoOB;
                cnPatchRhoU.rhoOO = &dRhoOOB;
                cnPatchRhoU.vfOld[0] = &dUobx; cnPatchRhoU.vfOld[1] = &dUoby; cnPatchRhoU.vfOld[2] = &dUobz;
                cnPatchRhoU.vfOO[0] = &dUoobx; cnPatchRhoU.vfOO[1] = &dUooby; cnPatchRhoU.vfOO[2] = &dUoobz;
                dCn.ddt0RhoUPatch = &cnPatchRhoU;
            }
            // Time::operator++: deltaT0_ = deltaTSave_; deltaTSave_ = deltaT_
            cnClock.timeIndex = thisIndex;
            cnClock.deltaT = rep.deltaT;
            cnClock.deltaT0 = deltaTPrev;
            deltaTPrev = rep.deltaT;
            // alphaEqn.H:18-56: the off-centring the scheme constructed for ddt(alpha) gives on this
            // step -- 0 before the scheme is warm -- and alphaPhi10.oldTime(), created by the first
            // un-blend as a copy of the current flux, then the flux the previous step ended on
            // ...with alphaRestart ORed into the warm-up test (alphaEqn.H:36-45), as the host loop has
            // it: a start directory that holds alphaPhi0 off-centres from the FIRST step
            dCn.ocAlpha = offCentringCoeff(f.ddtAlpha, f.alphaCtl.nAlphaSubCycles, f.ddtAlphaOcCoeff,
                                           f.cnAlphaRestart || thisIndex > 1);
            dCn.cnAlpha = blendingCoeff(dCn.ocAlpha);
            // ...and whether phi HAS an old-time level for that blend to use. On a MOVING mesh
            // ddtCorr is fvcDdtUfCorr and reads Uf.oldTime(), so nothing requests phi.oldTime()
            // before the alpha step -- which then creates it as a copy of the flux beside it, making
            // the blend inert for that one step (see the host driver's note at offCentredFlux).
            dCn.phiOldExists = phiOldRequested;
            if (dCn.ocAlpha > scalar(0)) phiOldRequested = true;
            // ...and on a mesh that is NOT DYNAMIC the pressure corrector's own ddtCorr (fvcDdtPhiCorr)
            // asks for phi.oldTime() later in this same step, so the level exists from the next one.
            //
            // DYNAMIC, NOT MOVING, and this is the EIGHTH site of that rule in this port. An ADAPTIVE mesh
            // has no motion solver, so `dyn` is null and this said "nothing else will ask" -- where the
            // host asks f.meshIsDynamic (inter_driver_cpp.cu) and does not. The consequence is one step of
            // the ALPHA equation: at step 2, the first step whose ocAlpha is non-zero, the device convected
            // with (1-cn)*phi.oldTime() + cn*phi where OpenFOAM's level is BORN there, as a copy of the
            // flux beside it, so the blend is inert for that one step. MEASURED on damBreakWithObstacle
            // under CrankNicolson with a change at step 2: max(alpha) 1.00008757432554 against the host's
            // 1.00000006354563, and alpha 6.9e-04 from OpenFOAM by the end. It hides everywhere else --
            // with no change that step, `phi` at that line already IS phi.oldTime() and the blend is inert
            // either way; under Euler ocAlpha is 0 and it never runs. The value is unchanged for a static
            // mesh (both predicates true) and for a moving one (both false).
            if (!f.meshIsDynamic) phiOldRequested = true;
            dCn.alphaPhiOldInt = nullptr;
            dCn.alphaPhiOldBnd = nullptr;
            if (dCn.ocAlpha > scalar(0))
            {
                if (alphaPhiOldExists)
                {
                    if (alphaPhiOldIndex != thisIndex)
                    {
                        deviceCopy(dAlphaPhiOldI, dAlphaPhiEndI);
                        deviceCopy(dAlphaPhiOldB, dAlphaPhiEndB);
                        alphaPhiOldIndex = thisIndex;
                    }
                    dCn.alphaPhiOldInt = &dAlphaPhiOldI;
                    dCn.alphaPhiOldBnd = &dAlphaPhiOldB;
                }
                // ...else null: the step's first un-blend creates the level from the current flux
            }
            dCn.alphaPhiOutInt = &dAlphaPhiOutI;
            dCn.alphaPhiOutBnd = &dAlphaPhiOutB;
            dCn.alphaPhiCreatedInt = &dAlphaPhiOldI;
            dCn.alphaPhiCreatedBnd = &dAlphaPhiOldB;
            // ...and the PAIR's own level of the same field, rotated at the same instant. Its faces
            // are in neither of the two arrays above, and the un-blend is face-local.
            if (dCyc.n > 0)
            {
                dCn.alphaPhiOldIf = nullptr;
                if (dCn.ocAlpha > scalar(0) && alphaPhiOldExists)
                {
                    if (alphaPhiOldIfIndex != thisIndex)
                    {
                        deviceCopy(dAlphaPhiOldIf, dAlphaPhiEndIf);
                        alphaPhiOldIfIndex = thisIndex;
                    }
                    dCn.alphaPhiOldIf = &dAlphaPhiOldIf;
                }
                dCn.alphaPhiOutIf = &dAlphaPhiOutIf;
                dCn.alphaPhiCreatedIf = &dAlphaPhiOldIf;
            }
        }
        else if (cnAlphaOnly)
        {
            // alpha's off-centring by itself (DeviceInterCrankNicolson::momentum): the coefficient this step
            // has, and whether phi.oldTime() exists yet -- the same two rules as above, which are alphaEqn.H's
            // and the field's own and do not ask what ddt(rho,U) is
            dCn.ocAlpha = offCentringCoeff(f.ddtAlpha, f.alphaCtl.nAlphaSubCycles, f.ddtAlphaOcCoeff,
                                           f.cnAlphaRestart || s + 1 > 1);
            dCn.cnAlpha = blendingCoeff(dCn.ocAlpha);
            dCn.phiOldExists = phiOldRequested;
            if (dCn.ocAlpha > scalar(0) || !f.meshIsDynamic)
            {
                phiOldRequested = true;
            }
        }

        // OpenFOAM's clock for the step about to be taken: ++runTime comes before the alpha step
        stepDeltaT = rep.deltaT;
        stepTime = rep.time + rep.deltaT;
        acmiRescaledThisStep = false;   // once per TIME STEP, not per outer corrector
        stepIndex = s + 1;
        // advective and acousticWaveTransmissive U patches read field.oldTime().boundaryField()
        // (advectiveFvPatchField.C:186-191, :275): the patch values as the step starts, which the last corrector's
        // evaluate left on the host patches (at the first step, the values as read). Taken once a TIME STEP, before
        // the hook's first update of it (updateAdvectivePatches)
        keepAdvectiveOldTime(f.U);
        // Time::operator++ moves writeTimeIndex_ with the step's time and deltaT, BEFORE the step -- what
        // the next adjustDeltaT measures from, and under runTime/adjustableRunTime the write flag
        {
            const bool indexMoved = f.writeCadence.advance(stepTime - startTime, rep.deltaT);
            writeNow = false;
            if (writer)
            {
                writer->stepTaken(rep.deltaT);
                writeNow = writer->isWriteTime(f.startTimeIndex + stepIndex, indexMoved);
            }
            if (writeNow && writer->writesAlphaOld())
            {
                dA.copyTo(alphaOldWrite);
                alphaOldBndWrite.assign(f.alpha1.boundary.size(), std::vector<scalar>());
                for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
                {
                    alphaOldBndWrite[pi] = f.alpha1.boundary[pi]->value();
                }
            }
            C.alphaPhiWriteInt = writeNow ? &dAlphaPhiWriteI : nullptr;
            C.alphaPhiWriteBnd = writeNow ? &dAlphaPhiWriteB : nullptr;
            C.alphaPhiWriteIf  = writeNow ? &dAlphaPhiWriteIf : nullptr;
            C.alphaSubCycleBndWrite = (writeNow && writer->writesAlphaOld()) ? &dAlphaSubBndWrite : nullptr;
        }

        // rho.oldTime() for the closure's ddt: f.rho still holds what the LAST step's hook left, and
        // dRho what the last step wrote -- nothing yet at the first, where the host's is the field
        const std::vector<scalar> rhoOldHost = hostClosure ? f.rho : std::vector<scalar>();
        DeviceBuffer<scalar> dRhoOld;
        if (deviceClosure)
        {
            if (dRho.size() == static_cast<std::size_t>(nC))
            {
                deviceCopy(dRhoOld, dRho);
            }
            else
            {
                dRhoOld.copyFrom(f.rho);
            }
        }
        // ...and rho.oldTime().oldTime() for its CrankNicolson ddt: the mixture at alpha1's old-old
        // level, rebuilt as the step rebuilds rho.oldTime() from alpha1.oldTime()
        DeviceBuffer<scalar> dRhoOO;
        if (cnDdt && deviceClosure && f.turbulence.variableDensity)
        {
            dRhoOO.resize(static_cast<std::size_t>(nC));
            deviceMixtureCorrect(dAOO.data(), nC, props, nullptr, dRhoOO.data(), nullptr, nullptr);
        }
        if (cnDdt && hostClosure)
            throw std::runtime_error(
                "brae interFoam (device): BRAE_INTER_HOST_CLOSURE under CrankNicolson is not carried "
                "(the instrument keeps no rho.oldTime().oldTime() for the host closure).");

        // THE PIMPLE OUTER LOOP, interFoam.C:107-176 and the host's runTimeStep
        // (inter_solve_cpp.cu:111-131). Every outer corrector re-solves alpha from the SAME
        // alpha.oldTime() with the latest flux, reassembles the momentum matrix and runs the pressure
        // correctors again; the old-time fields above are the TIME STEP's and are snapshotted once,
        // OUTSIDE this loop, which is what makes that true.
        for (label outer = 0; outer < f.pimple.nOuterCorrectors; ++outer)
        {
            const bool finalOuter = (outer == f.pimple.nOuterCorrectors - 1);
            setMomentumSolve(finalOuter);
            setAlphaSolve(finalOuter);
            // pimple.finalInnerIter() under finalOnLastPimpleIterOnly (PimpleControls, inter_solve_cpp.cuh)
            static const bool finalEveryOuter = std::getenv("BRAE_CONTROL_FINAL_ON_EVERY_OUTER") != nullptr;
            C.pressureFinalThisOuter = !f.pimple.finalOnLastPimpleIterOnly || finalEveryOuter || finalOuter;

            // interFoam.C:112-149, THE MESH UPDATE, through the same host stage the host loop calls
            // (interMeshUpdate). The motion solve, CorrectPhi and mixture.correct() are host
            // operations on either arm; what this loop owes afterwards is the geometry it had
            // uploaded. A moving mesh with an AMI or a coupled pair is refused above, so the
            // interfaces below it do not move.
            // interFoam.C:112: `if (pimple.firstIter() || moveMeshOuterCorrectors)` -- the move, CorrectPhi and
            // the geometry refresh below run on the first outer corrector only unless the case asks for more,
            // as the host stage returns early (inter_driver_cpp.cu, interMeshUpdate) and the adaptive branch
            // below is guarded. Unguarded, this block ran at every corrector: the host phi it copies under
            // correctPhi is the one the host skipped rewriting (stale), and V0 was re-taken from the MOVED
            // volumes -- neither seen by a gate while every device-arm moving profile ran one corrector.
            // A MESH THAT REFINES AND MOVES (laminar/oscillatingBox): dynamicRefineFvMesh::update changes the
            // topology FIRST and moves the points AFTER (dynamicRefineFvMesh.C:1468-1474), and interFoam.C:
            // 112-148 then runs one block on the moved mesh. So the motion below is a block this corrector
            // runs either on its own or AFTER the adaptive branch -- the host loop's meshUpdate stage.
            const bool refineAndMove = dyn && f.amr && f.amr->active
                                    && std::getenv("BRAE_CONTROL_DEVICE_REFINE_MOVE_REFUSED") == nullptr;
            const bool moveThisCorrector = dyn && (outer == 0 || f.moveMeshOuterCorrectors || moveEveryOuter);
            auto moveMeshNow = [&]()
            {
                if (v0FromV)
                {
                    dV0.copyFrom(dm.V.host());
                }
                // THE BODY'S LOAD AS ONE REDUCTION ON THE DEVICE (BodyLoad::deviceSums): forces' face integration
                // (forces_device.cuh) on the device's U, its grad(U) and the closure's patch nut, as the fields stand
                // at the move. The patch values of p, rho and nu are the ones this driver keeps on the host (the
                // hooks evaluate them there), so the body's faces of those three go up, and twelve sums a patch come
                // down. Before it, every move brought U's cells and the whole closure down and summed on the host.
                // BRAE_CONTROL_DEVICE_BODY_STALE=1 sums on the host copies of U and nut as they stand, never brought
                // down -- the control of tests/interfoam_moving_vs_openfoam.sh and interfoam_write/device_body.
                const bool bodyStale = std::getenv("BRAE_CONTROL_DEVICE_BODY_STALE") != nullptr;
                if (dyn->needsBodyLoad() && bodyStale)
                {
                    std::printf("  *** CONTROL MODE: the body's load is taken from the host copies as they "
                                "stand, stale. This run is deliberately wrong. ***\n");
                }
                // BRAE_INTER_DEVICE_BODY_LOAD=1 takes the load as that one reduction; unset, U's cells and the closure
                // are brought down at every move and the load is summed on the host (bodyForces), as before it. The
                // reduction's loads agree with the host's to a rounding unit of the sum (1e-14 on RAS/DTCHullMoving),
                // but its first-step pointDisplacement is 7.3e-8 of the field's largest value from OpenFOAM's where the
                // host sum's is 0 (Arrhenius 6928458), and OpenFOAM's own first step does not move under the hull's
                // mass changed by 550 rounding units (6929209): the difference is not localised, so the reduction
                // stays a selection until it is.
                static const bool deviceLoad = []
                {
                    const char* e = std::getenv("BRAE_INTER_DEVICE_BODY_LOAD");
                    return e != nullptr && std::atoi(e) != 0;
                }();
                decltype(BodyLoad::deviceSums) bodySums;
                if (dyn->needsBodyLoad() && !bodyStale && !deviceLoad)
                {
                    if (deviceClosure && dTurb.k.size() == static_cast<std::size_t>(nC))
                    {
                        downloadDeviceInterTurbulence(dTurb, f.turbulence, fvp);
                    }
                    std::vector<scalar> cx;
                    std::vector<scalar> cy;
                    std::vector<scalar> cz;
                    dUx.copyTo(cx);
                    dUy.copyTo(cy);
                    dUz.copyTo(cz);
                    for (label c = 0; c < nC; ++c)
                    {
                        const std::size_t cs = static_cast<std::size_t>(c);
                        f.U.internal[cs] = vector{cx[cs], cy[cs], cz[cs]};
                    }
                }
                if (dyn->needsBodyLoad() && !bodyStale && deviceLoad)
                {
                    bodySums = [&](
                        const std::vector<label>& bodyPatches,
                        const vector&             CofR,
                        scalar                    pRef,
                        scalar                    rhoRefP,
                        scalar                    rhoViscous) -> ForceResult
                    {
                        interPhase::Nested timedLoad("update: the body's load, one reduction on the device");
                        return deviceInterBodyLoad(
                            bodyLoadFaces,
                            bodyPatches,
                            CofR,
                            pRef,
                            rhoRefP,
                            rhoViscous,
                            f,
                            fvp,
                            dm,
                            dbU,
                            dUx,
                            dUy,
                            dUz,
                            dCyc.n > 0 ? &dCyc : nullptr,
                            deviceClosure && f.turbulence.on ? &dTurb.nutBnd : nullptr);
                    };
                }
                // ...and alpha's values on an `empty` patch, where the hooks left them to the GPU: the update's
                // curvature pass reads every patch's (calculateK whole, whose patch snGrad is the value less
                // the cell's). The host's cells are the last hook's copy, so this is the evaluate a whole
                // hook made. FOUND by BRAE_CONTROL_HOOKS_EMPTY_POISON on laminar/waves/waveMakerFlap: p, U and
                // phi NaN in the second step. BRAE_CONTROL_HOOKS_EMPTY_STALE_AT_MESH_UPDATE=1 leaves the values
                // as they stand -- the gate's control.
                static const bool staleAtUpdate =
                    std::getenv("BRAE_CONTROL_HOOKS_EMPTY_STALE_AT_MESH_UPDATE") != nullptr;
                if (staleAtUpdate)
                {
                    static bool said = false;
                    if (!said)
                    {
                        said = true;
                        std::printf("  *** CONTROL MODE: the mesh update reads alpha's stale values on the empty "
                                    "patches. This run is deliberately wrong. ***\n");
                    }
                }
                else if (hooksEmptyPlan().kept && !hooksEmptyCheck)
                {
                    f.alpha1.evaluateBoundaryWhere(emptyPatch);
                }
                std::vector<scalar> cpDiv;
                {
                    interPhase::Nested timedHost("mesh: the host update, whole (motion, CorrectPhi, mixture)");
                    interMeshUpdate(dyn, f, m, g, fvp, mutableMesh, mutableMesh ? mutableMesh->ami : nullptr,
                                    meshAgglomeration, meshCpc, rep, stepTime, stepIndex, outer,
                                    f.pimple.nOuterCorrectors,
                                    f.ddtU == DdtScheme::CrankNicolson ? &cnClock : nullptr,
                                    writer ? &cpDiv : nullptr,
                                    turbWaveRunner ? &turbWaveRunner : nullptr,
                                    bodySums ? &bodySums : nullptr);
                }
                interPhase::Nested timedRefresh("mesh: the device refresh after it (geometry, fluxes, boundary)");
                std::optional<interPhase::Nested> refreshPart;
                refreshPart.emplace("refresh: the continuity error and the old volumes up");
                // correctPhi.H:11 -- the mesh update's CorrectPhi is host code on this arm too
                if (writer && !cpDiv.empty())
                {
                    writer->addContinuityError(rep.deltaT, cpDiv, g.V());
                }
                // storeOldVol -- OF fvMesh::movePoints:944, the volumes the cells had when the TIME STEP
                // began, stored ONCE per time index inside update() (dynamic_motion_solver_fv_mesh_cpp.cu).
                // Not dm.V before the call: under moveMeshOuterCorrectors the second update's dm.V is the
                // first update's moved volume.
                if (!v0FromV)
                {
                    dV0.copyFrom(dyn->V0());
                }
                C.V0 = &dV0;
                // ...and now every buffer this loop uploaded from the geometry. clearGeom +
                // clearOut on the device side: the addressing is untouched, as the move keeps the
                // topology fixed (device_mesh.cuh).
                // ...and mesh().V00(), which CrankNicolson's moving branch weights the old-old level
                // by. Asked for AFTER the move, as the host arm asks at its momentum assembly: the
                // mesh rotates V00 <- V0 inside update() and creates it on first use, so the two arms
                // get the same array whichever asks first.
                if (cnDdt)
                {
                    dV00.copyFrom(dyn->V00());
                    C.V00 = &dV00;
                }
                refreshPart.emplace("refresh: the device mesh's geometry (refreshDeviceMeshGeometry)");
                // FROM THE DEVICE'S OWN GEOMETRY where the move's geometry was built there and the host has not
                // written to it since (refreshDeviceMeshFromDeviceGeometry): copies, splits and subtractions on
                // the device in place of the host rebuilding the whole device mesh and uploading it. MEASURED
                // on waveMakerPiston refined to 896,000 cells: 52 ms a step on the host, 3.4 here.
                // BRAE_CONTROL_DEVICE_MESH_FROM_HOST=1 takes the host's refresh -- the identity gate's other arm.
                // BRAE_CONTROL_DEVICE_MESH_CHECK=1 builds the device mesh from the host too and stops on one
                // bit's difference in any geometric buffer -- its oracle.
                static const bool meshFromHost = std::getenv("BRAE_CONTROL_DEVICE_MESH_FROM_HOST") != nullptr;
                static const bool meshCheck = std::getenv("BRAE_CONTROL_DEVICE_MESH_CHECK") != nullptr;
                if (!meshFromHost && refreshDeviceMeshFromDeviceGeometry(dm, deviceGeometry, g, fvp))
                {
                    static bool said = false;
                    if (!said)
                    {
                        said = true;
                        std::printf("  device mesh: after each move its geometry is taken from the GPU's own; "
                                    "BRAE_CONTROL_DEVICE_MESH_FROM_HOST=1 rebuilds and uploads it from the host\n");
                    }
                    if (meshCheck)
                    {
                        const DeviceMesh fresh = buildDeviceMesh(m, g, fvp);
                        auto same = [](
                            const char* what,
                            const DeviceBuffer<scalar>& got,
                            const DeviceBuffer<scalar>& want)
                        {
                            std::vector<scalar> a;
                            std::vector<scalar> b;
                            got.copyTo(a);
                            want.copyTo(b);
                            if (a.size() == b.size()
                             && (b.empty() || std::memcmp(a.data(), b.data(), b.size()*sizeof(scalar)) == 0))
                            {
                                return;
                            }
                            std::size_t at = 0;
                            while (at < a.size() && at < b.size() && std::memcmp(&a[at], &b[at], sizeof(scalar)) == 0)
                            {
                                ++at;
                            }
                            char line[200];
                            std::snprintf(line, sizeof(line), "%s, entry %zu of %zu: %.17g, from the host %.17g",
                                          what, at, b.size(), at < a.size() ? a[at] : 0.0,
                                          at < b.size() ? b[at] : 0.0);
                            throw std::runtime_error(
                                std::string("brae interFoam: the device mesh refreshed on the GPU is not the one "
                                            "built from the host: ") + line);
                        };
                        same("V", dm.V, fresh.V);
                        same("w", dm.w, fresh.w);
                        same("dc", dm.dc, fresh.dc);
                        same("nonOrthDc", dm.nonOrthDc, fresh.nonOrthDc);
                        same("Sfx", dm.Sfx, fresh.Sfx);
                        same("Sfy", dm.Sfy, fresh.Sfy);
                        same("Sfz", dm.Sfz, fresh.Sfz);
                        same("magSf", dm.magSf, fresh.magSf);
                        same("corrVecX", dm.corrVecX, fresh.corrVecX);
                        same("corrVecY", dm.corrVecY, fresh.corrVecY);
                        same("corrVecZ", dm.corrVecZ, fresh.corrVecZ);
                        same("Cfx", dm.Cfx, fresh.Cfx);
                        same("Cfy", dm.Cfy, fresh.Cfy);
                        same("Cfz", dm.Cfz, fresh.Cfz);
                        same("Cx", dm.Cx, fresh.Cx);
                        same("Cy", dm.Cy, fresh.Cy);
                        same("Cz", dm.Cz, fresh.Cz);
                        same("dBndX", dm.dBndX, fresh.dBndX);
                        same("dBndY", dm.dBndY, fresh.dBndY);
                        same("dBndZ", dm.dBndZ, fresh.dBndZ);
                    }
                }
                else
                {
                    refreshDeviceMeshGeometry(dm, m, g, fvp);
                }
                ++meshGeometryEpoch;
                refreshPart.emplace("refresh: the pair, |Sf|, gh and ghf up");
                // ...and THE PAIR: the host stage above has recomputed every cyclicAMI's weights on the
                // moved points and coupled its patches again (cyclicAMIFvPatch::Interfaces::update)
                if (dCyc.n > 0)
                {
                    cyclics = buildCyclicInterfaces(m, g, fvp, /*includeCoupledACMI=*/true,
                                                    /*includeCoupledAMI=*/true);
                    // THE NON-CONFORMING AMI RULE on the rebuilt pair (the rule's note, above): what the p_rgh solves
                    // of this step and the next take, until the next rebuild
                    if (amiPair && amiRuleOn && !amiConformityOnce)
                    {
                        const label at = firstNonConformingAmi(cyclics);
                        const std::string now = at < 0
                            ? std::string()
                            : fvp[static_cast<std::size_t>(cyclics[static_cast<std::size_t>(at)].patch)].name;
                        AmiPressurePaths& paths = amiPressurePaths();
                        ++paths.assessments;
                        if (!now.empty()) ++paths.nonConforming;
                        if (now != nonConformingAmi)
                        {
                            ++paths.changes;
                            // the first changes named; the rest counted (a pair turning every step changes often)
                            if (paths.changes <= 10)
                            {
                                std::printf("  AMI conformity changed at time %.9g: %s (it was: %s)%s\n",
                                            static_cast<double>(stepTime),
                                            now.empty() ? "every side conforms" : ("`" + now + "` does not conform").c_str(),
                                            nonConformingAmi.empty()
                                                ? "every side conforms"
                                                : ("`" + nonConformingAmi + "` did not conform").c_str(),
                                            paths.changes == 10 ? "; further changes are counted, not named" : "");
                            }
                        }
                        nonConformingAmi = now;
                        C.nonConformingAmi = now;
                    }
                    if (std::getenv("BRAE_CONTROL_DEVICE_PAIR_STALE") == nullptr)
                    {
                        refreshDeviceCyclicAfterMove(dCyc, cyclics, g, fvp);
                    }
                    else
                    {
                        std::printf("  *** CONTROL MODE: the device keeps the pair it was built with after the "
                                    "mesh moves. This run is deliberately wrong. ***\n");
                    }
                }
                dMagSf.copyFrom(magSfAll());
                dGh.copyFrom(f.gh);
                {
                    SurfaceScalarField gf;
                    gf.internal = f.ghfInternal;
                    gf.boundary = f.ghfBoundary;
                    dGhf.copyFrom(fullFace(gf, fvp));
                    if (dCyc.n > 0) dGhfIf.copyFrom(coupledFace(gf, cyclics));
                }
                // the patch geometry moved with the cells, and dbU carries the patch deltas and
                // normals every boundary evaluation reads
                refreshPart.emplace("refresh: U's device boundary built");
                if (!uOldGeometry)
                {
                    uEmptyCurrent();
                    dbU = buildDeviceVectorBoundary(f.U, fvp, g, false, nullptr, false);
                }
                recordUBoundaryBuilt(dbU);
                refreshPart.emplace("refresh: the turbulence closure's distances");
                // EVERY DISTANCE THE CLOSURE HOLDS WAS MEASURED ON THE OLD MESH. OpenFOAM's wallDist
                // and nearWallDist are MeshObjects that fvMesh::movePoints updates; this loop ran
                // neither, on either closure path, so kOmegaSST's F1/F2 blended on the distance the
                // cells had at time zero and every wall function read a y the wall had moved away
                // from. The host block goes first -- moveInterTurbulence re-runs wallDist's own
                // method on the moved points -- and the device arrays follow it.
                // THAT HOST BLOCK IS interMeshUpdate's, and it has just run: it calls moveInterTurbulence
                // itself, ahead of CorrectPhi, where wallDist::movePoints sits in fvMesh::movePoints. This
                // refresh used to call it AGAIN for the same moved mesh, so every move computed the distance
                // twice -- MEASURED on RAS/DTCHullMoving (845,536 cells): 399 ms a step on the host there and
                // 107 here, of a 1,678 ms step. The one call now takes the GPU wave (interMeshUpdate's
                // waveRunner) and this one is gone. BRAE_CONTROL_TURBULENCE_DISTANCE_TWICE=1 makes it again
                // -- the identity gate's other arm.
                static const bool distanceTwice = std::getenv("BRAE_CONTROL_TURBULENCE_DISTANCE_TWICE") != nullptr;
                if (f.turbulence.on)
                {
                    if (distanceTwice)
                    {
                        moveInterTurbulence(f.turbulence, m, g, fvp, stepIndex,
                                            turbWaveRunner ? &turbWaveRunner : nullptr);
                    }
                    else
                    {
                        static bool said = false;
                        if (!said)
                        {
                            said = true;
                            std::printf("  wall distance: the closure's is computed once a mesh move; "
                                        "BRAE_CONTROL_TURBULENCE_DISTANCE_TWICE=1 computes it again in the "
                                        "device refresh\n");
                        }
                    }
                    if (deviceClosure)
                    {
                        refreshDeviceInterTurbulenceGeometry(dTurb, f.turbulence, f.U, m, g, fvp, dm);
                    }
                }
                // CorrectPhi and makeRelative rewrote phi on the host -- but ONLY under `correctPhi`
                // (interFoam.C:130, and interMeshUpdate does nothing to phi without it). Taking the
                // host's phi unconditionally overwrote the flux THIS loop had just computed with a
                // stale copy at every outer corrector after the first, which is why carrying meshPhi
                // into the pressure step changed no digit until this guard went in.
                refreshPart.emplace("refresh: phi and nHatf up");
                if (f.correctPhi)
                {
                    dPhiI.copyFrom(f.phi.internal);
                    dPhiB.copyFrom(flattenPatches(f.phi.boundary, fvp));
                    // ...and mixture.correct() ON THE MOVED MESH, which interFoam.C:141 runs inside
                    // this same `if (correctPhi)` and interMeshUpdate has just done on the host. The
                    // alpha equation below reads nHatf at the TOP of its first corrector, before any
                    // mixture.correct() of its own, so the device would otherwise convect with the
                    // interface normal of the mesh as it stood BEFORE the move. K is left to the
                    // alpha step, whose own mixture.correct() rewrites it before the pressure
                    // corrector reads it.
                    dNH.copyFrom(f.nHatf.internal);
                    dNHB.copyFrom(flattenPatches(f.nHatf.boundary, fvp));
                    // ...and both on the pair's faces: CorrectPhi's flux, already relative, and nHatf
                    if (dCyc.n > 0)
                    {
                        dCyc.phi.copyFrom(coupledFace(f.phi, cyclics));
                        dNHIf.copyFrom(coupledFace(f.nHatf, cyclics));
                    }
                }
                // ...and THE MESH FLUX the move produced, which the pressure corrector makes phi
                // relative to (fvc::makeRelative, pEqn.H:73). Over the full face array, as phi is.
                refreshPart.emplace("refresh: the mesh flux up");
                dMeshPhi.copyFrom(fullFace(fvcMeshPhi(*dyn, f), fvp));
                C.meshPhiAll = &dMeshPhi;
                if (dCyc.n > 0)
                {
                    dMeshPhiIf.copyFrom(coupledFace(fvcMeshPhi(*dyn, f), cyclics));
                    C.meshPhiIf = &dMeshPhiIf;
                }
                refreshPart.reset();
            };
            if (moveThisCorrector && !refineAndMove)
            {
                moveMeshNow();
            }
            // ...AND THE ADAPTIVE MESH, which is the same line of interFoam.C for a different
            // dynamicFvMesh: mesh.update() selects, refines, unrefines and MAPS EVERY FIELD, and
            // everything the solver rebuilds afterwards is what `changed` gates. `dyn` is null here --
            // buildInterFields hands an adaptive case to no motion factory, and a case that asks for
            // both is refused by name in readInterAmr -- so the two branches are exclusive.
            //
            // THE CHANGE IS HOST WORK ON EITHER ARM, exactly as the motion solve and CorrectPhi are:
            // topology surgery, six integer maps and one autoMap per patch field, none of it per-cell
            // arithmetic (manifest interFoam_dynamicRefine, HOST_ONLY). What this loop owes is the
            // round trip -- the fields the mapper carries come down, the change happens, and every
            // mesh-sized buffer goes back up. The moving branch above owes only the GEOMETRY, because
            // a move keeps the addressing; a topology change keeps nothing, so this rebuilds the
            // DeviceMesh itself and with it every schedule cache that keys on its addressingId.
            if (f.amr && f.amr->active && (outer == 0 || f.moveMeshOuterCorrectors))
            {
                // BRAE_INTER_PHASE_TIME: the stage whole, and part by part. The download and interAmrUpdate's
                // selection run at EVERY step; the rebuild and the upload only when the mesh changed.
                interPhase::Nested timedStage("stage: the refinement stage, whole (down, update, rebuild, up)");
                std::optional<interPhase::Nested> stagePart;
                stagePart.emplace("stage: the device state down to the host (every step)");
                // ---- DOWN: the state the mapper carries, as the device holds it now.
                //
                // A BUFFER THIS LOOP HAS NOT WRITTEN YET IS EMPTY, and then the HOST's copy is the one
                // both arms hold -- buildInterFields wrote it and nothing has touched it. rhoPhi's is
                // the case: the alpha step writes it, and at the first change no alpha step has run.
                // Reading it anyway walked off the end of the array (SIGSEGV in unflatten, frame one a
                // memcpy). Any size that is neither empty nor the mesh's is a defect and says so.
                const auto ready = [&](const char* what, std::size_t have, label want) -> bool
                {
                    if (have == 0) return false;
                    if (have != static_cast<std::size_t>(want))
                        throw std::runtime_error(
                            std::string("brae interFoam (device, adaptive mesh): ") + what + " is "
                            + std::to_string(have) + " long where the mesh has " + std::to_string(want)
                            + ". A buffer at another mesh's size cannot be mapped.");
                    return true;
                };
                // THE TURBULENCE STATE FIRST, whole. On this arm the closure lives in device buffers and
                // the HOST copy is whatever the build uploaded -- never updated, because nothing on this
                // loop calls the host correct(). The mapper maps the HOST copy, so without this download a
                // change would map the initial fields and hand them back as the step's. It brings k, the
                // second scalar, nut, their patch values and the four old-time arrays.
                if (f.turbulence.on && ready("turbulence k", dTurb.k.size(), nC))
                {
                    downloadDeviceInterTurbulence(dTurb, f.turbulence, fvp);
                }
                if (f.turbulence.on && std::getenv("BRAE_AMR_TRACE"))
                {
                    const auto mnmx = [](const std::vector<scalar>& v)
                    {
                        scalar lo = v.empty() ? scalar(0) : v[0], hi = lo;
                        for (const scalar x : v) { lo = std::fmin(lo, x); hi = std::fmax(hi, x); }
                        return std::pair<scalar, scalar>{lo, hi};
                    };
                    const auto kk = mnmx(f.turbulence.k.internal);
                    const auto nn = mnmx(f.turbulence.nut.internal);
                    std::printf("  [trace] DOWNLOADED before the change: k %zu [%.6g, %.6g]  nut %zu "
                                "[%.6g, %.6g]  dTurb.k %zu  kOldStep %zu\n",
                                f.turbulence.k.internal.size(), (double)kk.first, (double)kk.second,
                                f.turbulence.nut.internal.size(), (double)nn.first, (double)nn.second,
                                (std::size_t)dTurb.k.size(), f.turbulence.kOldStep.size());
                }
                if (ready("alpha", dA.size(), nC))          dA.copyTo(f.alpha1.internal);
                if (ready("p_rgh", dPrgh.size(), nC))       dPrgh.copyTo(f.p_rgh.internal);
                if (ready("nHatf", dNH.size(), nIf))        dNH.copyTo(f.nHatf.internal);
                if (ready("K", dK.size(), nC))              dK.copyTo(f.K);
                if (ready("rhoPhi", dRpI.size(), nIf))      dRpI.copyTo(f.rhoPhi.internal);
                if (ready("phi", dPhiI.size(), nIf))        dPhiI.copyTo(f.phi.internal);
                if (ready("phi's patches", dPhiB.size(), nBf))     unflatten(dPhiB, f.phi.boundary);
                if (ready("nHatf's patches", dNHB.size(), nBf))    unflatten(dNHB, f.nHatf.boundary);
                if (ready("rhoPhi's patches", dRpB.size(), nBf))   unflatten(dRpB, f.rhoPhi.boundary);
                {
                    std::vector<scalar> cx, cy, cz;
                    dUx.copyTo(cx); dUy.copyTo(cy); dUz.copyTo(cz);
                    for (label c = 0; c < nC; ++c)
                    {
                        f.U.internal[static_cast<std::size_t>(c)] =
                            vector{cx[static_cast<std::size_t>(c)], cy[static_cast<std::size_t>(c)],
                                   cz[static_cast<std::size_t>(c)]};
                    }
                    f.U.evaluateBoundary();
                    uEmptyStale = false;
                }
                // alpha's PATCH VALUES are the device's too, and they are what alpha's own patch field
                // maps -- setValue writes value_ alone, which is the only part that was ever uploaded.
                if (ready("alpha's patches", dABnd.size(), nBf))
                {
                    std::vector<std::vector<scalar>> ab;
                    unflatten(dABnd, ab);
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        f.alpha1.boundary[pi]->setValue(ab[pi]);
                    }
                }
                // ...and THE OLD-TIME LEVELS, which this loop keeps in device buffers where the host
                // loop keeps them as locals. They go through the mapper as host vectors and come back
                // mapped. At this point in the step they are bit-copies of their own fields -- the
                // snapshot above the outer loop has just stored them -- which is why the host gate's
                // re-capture control reads 0.0e+00; they are mapped anyway, because relying on that
                // equality is how the next change (moveMeshOuterCorrectors) would go wrong in silence.
                std::vector<scalar> aOldH = f.alpha1.internal;
                if (ready("alpha.oldTime", dAOld.size(), nC)) dAOld.copyTo(aOldH);
                std::vector<vector> uOldH = f.U.internal;
                if (ready("U.oldTime", dUox.size(), nC))
                {
                    std::vector<scalar> ox, oy, oz;
                    dUox.copyTo(ox); dUoy.copyTo(oy); dUoz.copyTo(oz);
                    for (label c = 0; c < nC; ++c)
                    {
                        uOldH[static_cast<std::size_t>(c)] =
                            vector{ox[static_cast<std::size_t>(c)], oy[static_cast<std::size_t>(c)],
                                   oz[static_cast<std::size_t>(c)]};
                    }
                }
                std::vector<std::vector<vector>> uOldBndH(fvp.size());
                uEmptyCurrent();
                for (std::size_t pi = 0; pi < fvp.size(); ++pi) uOldBndH[pi] = f.U.boundary[pi]->value();
                if (ready("U.oldTime's patches", dUobx.size(), nBf))
                {
                    std::vector<scalar> bx, by, bz;
                    dUobx.copyTo(bx); dUoby.copyTo(by); dUobz.copyTo(bz);
                    std::size_t off = 0;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        if (off + n > bx.size()) break;
                        uOldBndH[pi].resize(n);
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            uOldBndH[pi][i] = vector{bx[off + i], by[off + i], bz[off + i]};
                        }
                        off += n;
                    }
                }
                SurfaceScalarField phiOldH = f.phi;
                if (ready("phi.oldTime", dPhiOI.size(), nIf)) dPhiOI.copyTo(phiOldH.internal);
                if (ready("phi.oldTime's patches", dPhiOB.size(), nBf))
                    unflatten(dPhiOB, phiOldH.boundary);

                // rho.oldTime() FOR THE CLOSURE, and it is the defect this unit's gate found. dRhoOld is
                // captured at the TOP of the step from the previous step's dRho (above), i.e. BEFORE the
                // change -- so after one it is still at the old cell count while every other closure input
                // is at the new one. Nothing else reads it: the laminar path has no ddt(rho, k), so the
                // buffer stayed at 2268 against a mesh of 2814 for as long as an adaptive turbulent case
                // was refused. MEASURED, before this was carried: EVERY ONE of the 546 cells the change
                // added (78 refined x 7 children) came out of the closure's first solve with k collapsed
                // to 1.2e-12 where OpenFOAM's minimum is 0.0922, and nut followed it to 3.8e-25 against
                // 9.06e-05 -- because the kernel read past the end of rhoOld for exactly those cells.
                // It is CARRIED rather than recomputed from the mapped alpha.oldTime(), because OpenFOAM's
                // rho.oldTime() is an autoMapped old-time level of a registered field and that is what the
                // host arm hands the mapper too.
                std::vector<scalar> rhoOldH;
                if (deviceClosure && ready("rho.oldTime", dRhoOld.size(), nC))
                {
                    dRhoOld.copyTo(rhoOldH);
                }

                InterAmrOldTime oldT;
                oldT.alphaOld = &aOldH;
                oldT.UOld = &uOldH;
                oldT.UOldBnd = &uOldBndH;
                oldT.phiOld = &phiOldH;
                oldT.UfOld = &UfOld;
                oldT.rhoOld = rhoOldH.empty() ? nullptr : &rhoOldH;

                // ---- AND THE CrankNicolson STATE, which on THIS arm lives in device buffers where the
                // host loop keeps it in locals. Every level is a registered field in OpenFOAM and is
                // autoMapped with the rest (DDt0Field), so the same InterAmrCn carries them: they come
                // down component by component, go through the mapper as host objects, and go back up.
                //
                // `exists`, `startTimeIndex` and `timeIndex` travel WITH each level and are not re-seeded:
                // they are the field's own state in OpenFOAM too, and re-seeding them restarts the scheme
                // as Euler at each change -- which is exactly what the gate's control does on purpose.
                fv::CrankNicolsonDdt0<vector> hRhoU, hCorrU, hCorrUf;
                std::vector<scalar> alphaOOH;
                std::vector<vector> uOOH;
                std::vector<std::vector<vector>> uOOBndH(fvp.size());
                SurfaceScalarField phiOOH, alphaPhiEndH, alphaPhiOldH;
                InterAmrCn cnState;
                const auto downComponents = [&](const DeviceBuffer<scalar>* comp[3],
                                                std::vector<vector>& out,
                                                label n)
                {
                    std::vector<scalar> c[3];
                    for (int k = 0; k < 3; ++k) comp[k]->copyTo(c[k]);
                    out.assign(static_cast<std::size_t>(n), vector{0, 0, 0});
                    for (label i = 0; i < n; ++i)
                    {
                        const std::size_t ii = static_cast<std::size_t>(i);
                        out[ii] = vector{c[0][ii], c[1][ii], c[2][ii]};
                    }
                };
                const auto splitPatches = [&](const std::vector<vector>& flat,
                                              std::vector<std::vector<vector>>& out)
                {
                    out.assign(fvp.size(), std::vector<vector>());
                    std::size_t off = 0;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        if (off + n > flat.size()) break;
                        out[pi].assign(flat.begin() + off, flat.begin() + off + n);
                        off += n;
                    }
                };
                const auto downDdt0 = [&](const DeviceCnDdt0& d,
                                          fv::CrankNicolsonDdt0<vector>& h,
                                          label nInternal)
                {
                    h.name = d.name;
                    h.exists = d.exists;
                    h.startTimeIndex = d.startTimeIndex;
                    h.timeIndex = d.timeIndex;
                    h.internal.clear();
                    h.boundary.clear();
                    if (!d.exists) return;
                    const DeviceBuffer<scalar>* ci[3] = {&d.internal[0], &d.internal[1], &d.internal[2]};
                    if (ready((h.name + "'s cells").c_str(), d.internal[0].size(), nInternal))
                    {
                        downComponents(ci, h.internal, nInternal);
                    }
                    // a level created by the fvmDdt path carries NO boundary at all, which is brae's own
                    // shape and not a shortcut (crank_nicolson_ddt_scheme_cpp.cu:91 against :257 and :406)
                    if (d.boundary[0].size() == 0) return;
                    if (!ready((h.name + "'s patches").c_str(), d.boundary[0].size(), nBf)) return;
                    const DeviceBuffer<scalar>* cb[3] = {&d.boundary[0], &d.boundary[1], &d.boundary[2]};
                    std::vector<vector> flat;
                    downComponents(cb, flat, nBf);
                    splitPatches(flat, h.boundary);
                };
                if (cnDdt)
                {
                    downDdt0(dCn.ddt0RhoU, hRhoU, nC);
                    downDdt0(dCn.ddtCorrU, hCorrU, nC);
                    downDdt0(dCn.ddtCorrUf, hCorrUf, nIf);
                    if (ready("alpha.oldTime().oldTime()", dAOO.size(), nC)) dAOO.copyTo(alphaOOH);
                    {
                        const DeviceBuffer<scalar>* ci[3] = {&dUoox, &dUooy, &dUooz};
                        if (ready("U.oldTime().oldTime()", dUoox.size(), nC))
                        {
                            downComponents(ci, uOOH, nC);
                        }
                        const DeviceBuffer<scalar>* cb[3] = {&dUoobx, &dUooby, &dUoobz};
                        if (dUoobx.size() && ready("U.oldTime().oldTime()'s patches", dUoobx.size(), nBf))
                        {
                            std::vector<vector> flat;
                            downComponents(cb, flat, nBf);
                            splitPatches(flat, uOOBndH);
                        }
                    }
                    // phi's old-old LEVEL is the device buffer, NOT the host vector beside it.
                    // `phiOldPrevI` is this loop's bookkeeping for the NEXT step's level and has ALREADY
                    // been advanced to this step's phiOld by the time this branch runs, so reading it here
                    // carried phi(end of k-1) where the level holds phi(end of k-2). MEASURED by the trace:
                    // at step 3 it gave phiOO 7.40256964e-05 against the host arm's 0.000325582339, which
                    // is phiOld and not the old-old level at all.
                    if (ready("phi.oldTime().oldTime()", dPhiOOI.size(), nIf))
                    {
                        dPhiOOI.copyTo(phiOOH.internal);
                        phiOOH.boundary.assign(fvp.size(), std::vector<scalar>());
                        if (dPhiOOB.size()) unflatten(dPhiOOB, phiOOH.boundary);
                    }
                    const auto downFlux = [&](const DeviceBuffer<scalar>& di,
                                              const DeviceBuffer<scalar>& db,
                                              SurfaceScalarField& out,
                                              const char* what)
                    {
                        if (!ready(what, di.size(), nIf)) return;
                        di.copyTo(out.internal);
                        out.boundary.assign(fvp.size(), std::vector<scalar>());
                        if (db.size()) unflatten(db, out.boundary);
                    };
                    downFlux(dAlphaPhiEndI, dAlphaPhiEndB, alphaPhiEndH, "alphaPhi10 at the step's end");
                    downFlux(dAlphaPhiOldI, dAlphaPhiOldB, alphaPhiOldH, "alphaPhi10.oldTime()");

                    cnState.ddt0RhoU = &hRhoU;
                    cnState.ddtCorrU = &hCorrU;
                    cnState.ddtCorrUf = &hCorrUf;
                    cnState.ddtCorrPhi = nullptr;   // never created on a dynamic mesh; dCn's is checked below
                    cnState.UfOO = &UfOO;
                    cnState.phiOO = phiOOH.internal.empty() ? nullptr : &phiOOH;
                    cnState.alphaPhiEnd = alphaPhiEndH.internal.empty() ? nullptr : &alphaPhiEndH;
                    cnState.alphaPhiOld = alphaPhiOldH.internal.empty() ? nullptr : &alphaPhiOldH;
                    oldT.alphaOO = alphaOOH.empty() ? nullptr : &alphaOOH;
                    oldT.UOO = uOOH.empty() ? nullptr : &uOOH;
                    oldT.UOOBnd = uOOBndH[0].empty() && uOOBndH.size() ? nullptr : &uOOBndH;
                    if (dCn.ddtCorrPhi.exists)
                        throw std::runtime_error(
                            "brae interFoam (device, adaptive mesh): ddtCorrDdt0(phi) exists. ddtCorr takes "
                            "the Uf branch on a dynamic mesh (fvcDdt.C:219), so this level should never have "
                            "been created -- and nothing here maps it.");
                }
                if (cnDdt && std::getenv("BRAE_AMR_TRACE"))
                {
                    const auto amx = [](const std::vector<scalar>& v)
                    { scalar m = 0; for (scalar x : v) m = std::fmax(m, std::fabs(x)); return m; };
                    const auto amxv = [](const std::vector<vector>& v)
                    { scalar m = 0; for (const vector& x : v) m = std::fmax(m, mag(x)); return m; };
                    std::printf("  TRACE device step %ld: ddt0RhoU %.9g/%d/%ld ddtCorrU %.9g ddtCorrUf %.9g "
                                "alphaOO %.9g UOO %.9g phiOO %.9g UfOO %.9g aPhiEnd %.9g aPhiOld %.9g "
                                "aOld %.9g UOld %.9g phiOld %.9g UfOld %.9g\n",
                                (long)stepIndex, (double)amxv(hRhoU.internal), (int)hRhoU.exists,
                                (long)hRhoU.startTimeIndex, (double)amxv(hCorrU.internal),
                                (double)amxv(hCorrUf.internal), (double)amx(alphaOOH), (double)amxv(uOOH),
                                (double)amx(phiOOH.internal), (double)amxv(UfOO.internal),
                                (double)amx(alphaPhiEndH.internal), (double)amx(alphaPhiOldH.internal),
                                (double)amx(aOldH), (double)amxv(uOldH), (double)amx(phiOldH.internal),
                                (double)amxv(UfOld.internal));
                }
                if (refineAndMove)
                {
                    // hexRef8 lays its new points out on the LIVE mesh (hexRef8.C:3362, :3462, :3650); the
                    // adapter's copy was last written at the previous change, so it is given the points the
                    // motion has moved it to since -- and the motion's points0, which each change maps
                    // (the host loop's two lines, inter_driver_cpp.cu)
                    // BRAE_CONTROL_DEVICE_REFINE_STALE_POINTS=1 leaves the adapter on the points of its last
                    // change -- the write gate's control: the change then hands the mesh back where it was
                    if (std::getenv("BRAE_CONTROL_DEVICE_REFINE_STALE_POINTS") == nullptr)
                    {
                        f.amr->state.m.movePoints(mutableMesh->m->points());
                    }
                    else
                    {
                        std::printf("  *** CONTROL MODE: the refinement works on the points of its last change, not "
                                    "the moved ones. This run is deliberately wrong. ***\n");
                    }
                    f.amr->state.points0 = &dyn->points0Ref();
                }
                stagePart.emplace("stage: interAmrUpdate (host)");
                const bool changed =
                    interAmrUpdate(*f.amr, f, *mutableMesh, stepIndex, oldT, cnState);
                // fvMesh::updateMesh as the motion sees it: the change's V0, the mesh flux recreated on the
                // new faces (DynamicMotionSolverFvMesh::topoChanged)
                if (changed && refineAndMove)
                {
                    dyn->topoChanged(f.amr->state.V0, stepIndex);
                }
                // the sub-cycled old level on a refining mesh is alpha as this update left it (see the host
                // loop): the host copy the change mapped. Without a change the start-of-step copy already is.
                if (changed && writeNow && writer->writesAlphaOld())
                {
                    alphaOldWrite = f.alpha1.internal;
                    alphaOldBndWrite.assign(f.alpha1.boundary.size(), std::vector<scalar>());
                    for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
                    {
                        alphaOldBndWrite[pi] = f.alpha1.boundary[pi]->value();
                    }
                }
                if (changed)
                {
                    // the solver's own rebuild, interFoam.C:118-142: gh and ghf, the flux from Sf & Uf
                    // and its pcorr solve, the mixture and the curvature. One copy, shared with the
                    // host loop, and the GAMG hierarchy un-built inside it.
                    // the GLOBAL time index, which the wall-distance schedule tests (wallDist.C:198)
                    stagePart.emplace("stage: interAfterMeshChange (host)");
                    // ...with the closure's wall-distance wave on the GPU, as after a move: the runner
                    // builds its copy of the addressing again where the owner or neighbour list is
                    // another. MEASURED on RAS/motorBike, 2026-10-05: the host's wave 6.2 ms a step,
                    // this 2.7 and 1.4 for the copy. BRAE_CONTROL_TURBULENCE_WAVE_HOST=1 runs the host's.
                    interAfterMeshChange(f, *mutableMesh, meshAgglomeration, meshCpc, rep,
                                         f.amr->startTimeIndex + stepIndex, /*motionFollows=*/refineAndMove,
                                         turbWaveRunner ? &turbWaveRunner : nullptr);

                    // ---- the counts every array below is sized by
                    nC = m.nCells();
                    nIf = m.nInternalFaces();
                    nFaces = static_cast<label>(g.magSf().size());
                    nBf = 0;
                    for (const FvPatch& q : fvp) nBf += q.size;

                    // ---- A FRESH DeviceMesh, not a geometry refresh. refreshDeviceMeshGeometry
                    // THROWS on a changed count on purpose (device_mesh.cuh:237), and it would be the
                    // wrong call anyway: buildDeviceMesh stamps a new addressingId, and every schedule
                    // cache in the tree -- the Gauss-Seidel colourings, the AMG hierarchies, the PCG
                    // and V-cycle workspaces, the coarse-level ids -- keys its validity on that id
                    // (tools/cache_key_audit.py). Rebuilding the mesh is what invalidates all of them.
                    stagePart.emplace("stage: the device mesh rebuilt (buildDeviceMesh)");
                    dm = buildDeviceMesh(m, g, fvp);
                    ++meshGeometryEpoch;
                    stagePart.emplace("stage: the DIC schedule rebuilt (buildDeviceDilu)");
                    if (dicSchedule)
                    {
                        dic = buildDeviceDilu(m.owner(), m.neighbour(), nC);
                        C.dic = &dic;
                    }
                    // ...and the GAMG upload, whose key is the HOST hierarchy's build count. That count
                    // is monotone across the change (inter_amr_cpp.cu un-builds the cache without
                    // resetting it), so this would be correct without the line; it is set because an
                    // upload from the old mesh must not survive on the strength of an argument.
                    gamgCache.uploaded = false;
                    gamgCache.uploadedBuild = -1;

                    // ---- the masks and the boundary geometry, per boundary FACE
                    // ...the porosity's cell list, which interAfterMeshChange has just RE-SELECTED
                    stagePart.emplace("stage: porosity and MRF rebuilt");
                    buildPorosity();
                    // ...and the MRF zones, whose host face lists it has just REBUILT
                    buildMrf();
                    stagePart.emplace("stage: the device closure rebuilt");
                    // ...and the TURBULENCE closure, which is a FULL rebuild rather than the moving-mesh
                    // refresh: refreshDeviceInterTurbulenceGeometry refuses a changed boundary-face count
                    // by name ("A move keeps the topology fixed; this is a topology change"), and every
                    // buffer here -- the fields, the wall-function masks, the per-face coefficients, the
                    // two wall distances, the DILU level schedule -- is sized by the mesh. What a fresh
                    // build does NOT carry is the closure's own old-time state, so it is restored from the
                    // host arrays the mapper has just mapped, and oldStepTimeIndex with it: a fresh build
                    // leaves that at -1, which would make the next step's advance take the COLD-START
                    // branch and copy k into the old-old level mid-run.
                    if (f.turbulence.on)
                    {
                        // a change before the closure's first correct still holds the constructors' coefficients
                        const bool ran = dTurb.corrected || !dTurb.constructionCoeffs;
                        dTurb = buildDeviceInterTurbulence(f.turbulence, f.U, m, g, fvp, /*constructionState=*/!ran);
                        dTurb.corrected = ran;
                        // THE OLD-TIME LEVELS ARE SET UNCONDITIONALLY, empty included, and that is not
                        // tidiness. buildDeviceInterTurbulence does ONCE-PER-RUN RESTART WORK -- it calls
                        // seedCnDdt0 twice and readClosureCnOldTime, which seed kOldStep and epsOldStep
                        // from the START directory's `<field>_0` files (device_inter_turbulence.cu:355-365)
                        // -- and it is being called MID-RUN here. Written as `if (!host.empty()) copyFrom`,
                        // the result would depend on the ORDER of those two writes: correct only because
                        // the restore happens to come second, and wrong at the FIRST change of a restarted
                        // case, where the host array is empty and the seed is not. A start directory
                        // holding `k_0` means a CrankNicolson restart, which is refused beside a change
                        // twice over -- so this is unreachable today, and an invariant that rests on the
                        // order of two lines is the kind this port keeps finding broken.
                        dTurb.kOldStep.copyFrom(f.turbulence.kOldStep);
                        dTurb.epsOldStep.copyFrom(f.turbulence.epsOldStep);
                        dTurb.cnKOO.copyFrom(f.turbulence.cn.kOO);
                        dTurb.cnEpsOO.copyFrom(f.turbulence.cn.epsOO);
                        dTurb.oldStepTimeIndex = f.turbulence.oldStepTimeIndex;
                        // ...and rho.oldTime(), which the mapper has just mapped through rhoOldH
                        if (!rhoOldH.empty()) dRhoOld.copyFrom(rhoOldH);
                        if (std::getenv("BRAE_AMR_TRACE"))
                        {
                            const auto mnmx = [](const std::vector<scalar>& v)
                            {
                                scalar lo = v.empty() ? scalar(0) : v[0], hi = lo;
                                for (const scalar x : v) { lo = std::fmin(lo, x); hi = std::fmax(hi, x); }
                                return std::pair<scalar, scalar>{lo, hi};
                            };
                            const auto kk = mnmx(f.turbulence.k.internal);
                            const auto nn = mnmx(f.turbulence.nut.internal);
                            std::vector<scalar> dk, dn;
                            dTurb.k.copyTo(dk);
                            dTurb.nut.copyTo(dn);
                            const auto dkk = mnmx(dk);
                            const auto dnn = mnmx(dn);
                            std::printf("  [trace] ...and the DEVICE buffers after the rebuild: k %zu "
                                        "[%.6g, %.6g]  nut %zu [%.6g, %.6g]\n",
                                        dk.size(), (double)dkk.first, (double)dkk.second,
                                        dn.size(), (double)dnn.first, (double)dnn.second);
                            std::printf("  [trace] REBUILT after the change: host k %zu [%.6g, %.6g]  nut "
                                        "%zu [%.6g, %.6g]  dTurb.k %zu nut %zu yCell %zu\n",
                                        f.turbulence.k.internal.size(), (double)kk.first, (double)kk.second,
                                        f.turbulence.nut.internal.size(), (double)nn.first, (double)nn.second,
                                        (std::size_t)dTurb.k.size(), (std::size_t)dTurb.nut.size(),
                                        f.turbulence.yCell.size());
                        }
                    }
                    stagePart.emplace("stage: the boundary masks and U's device boundary rebuilt");
                    buildBoundaryMasks();
                    dAFixes.copyFrom(aFixes);
                    dAFlag.copyFrom(aFlag);
                    dTakeU.copyFrom(takeU);
                    dUFixes.copyFrom(uFixes);
                    dUNamesRhoPhi.copyFrom(uNamesRhoPhi);
                    uEmptyCurrent();
                    dbU = buildDeviceVectorBoundary(f.U, fvp, g, false, nullptr, false);
                    recordUBoundaryBuilt(dbU);
                    if (uNamesRhoPhiAny) deviceUpdateInletOutlet(dbU, uSwitchFlux(dPhiB));
                    else                 deviceUpdateInletOutlet(dbU, dPhiB);

                    // ---- UP: every mesh-sized buffer the step READS, from the mapped host fields
                    stagePart.emplace("stage: the fields back up to the device");
                    dA.copyFrom(f.alpha1.internal);
                    dAOld.copyFrom(aOldH);
                    {
                        std::vector<scalar> cx(static_cast<std::size_t>(nC)),
                                           cy(static_cast<std::size_t>(nC)),
                                           cz(static_cast<std::size_t>(nC));
                        for (label c = 0; c < nC; ++c)
                        {
                            const vector& u = f.U.internal[static_cast<std::size_t>(c)];
                            cx[static_cast<std::size_t>(c)] = u.x;
                            cy[static_cast<std::size_t>(c)] = u.y;
                            cz[static_cast<std::size_t>(c)] = u.z;
                        }
                        dUx.copyFrom(cx); dUy.copyFrom(cy); dUz.copyFrom(cz);
                        for (label c = 0; c < nC; ++c)
                        {
                            const vector& u = uOldH[static_cast<std::size_t>(c)];
                            cx[static_cast<std::size_t>(c)] = u.x;
                            cy[static_cast<std::size_t>(c)] = u.y;
                            cz[static_cast<std::size_t>(c)] = u.z;
                        }
                        dUox.copyFrom(cx); dUoy.copyFrom(cy); dUoz.copyFrom(cz);
                    }
                    {
                        std::vector<scalar> bx, by, bz;
                        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                        {
                            if (isCoupledInterfaceType(fvp[pi].type)) continue;
                            for (const vector& v : uOldBndH[pi])
                            {
                                bx.push_back(v.x); by.push_back(v.y); bz.push_back(v.z);
                            }
                        }
                            if (dUobx.size()) { dUobx.copyFrom(bx); dUoby.copyFrom(by); dUobz.copyFrom(bz); }
                    }
                    dPhiI.copyFrom(f.phi.internal);
                    dPhiB.copyFrom(flattenPatches(f.phi.boundary, fvp));
                    if (dPhiOI.size()) dPhiOI.copyFrom(phiOldH.internal);
                    if (dPhiOB.size()) dPhiOB.copyFrom(flattenPatches(phiOldH.boundary, fvp));
                    dPrgh.copyFrom(f.p_rgh.internal);
                    dNH.copyFrom(f.nHatf.internal);
                    dNHB.copyFrom(flattenPatches(f.nHatf.boundary, fvp));
                    dABnd.copyFrom(patchValues(f.alpha1, fvp));
                    dK.copyFrom(f.K);
                    if (dRpI.size()) dRpI.copyFrom(f.rhoPhi.internal);
                    if (dRpB.size()) dRpB.copyFrom(flattenPatches(f.rhoPhi.boundary, fvp));
                    dGh.copyFrom(f.gh);
                    {
                        SurfaceScalarField gf;
                        gf.internal = f.ghfInternal;
                        gf.boundary = f.ghfBoundary;
                        dGhf.copyFrom(fullFace(gf, fvp));
                    }
                    dMagSf.copyFrom(magSfAll());
                    dRAU.copyFrom(f.rAU);
                    // rho, mu, nu and p are NOT uploaded: the step resizes and rewrites all four from
                    // the mapped alpha before anything reads them (device_inter_alpha_step.cu:112-117),
                    // and interAfterMeshChange has just recomputed the host's for its own pcorr solve.

                    // ---- and the MULES correction flux is DROPPED, interFoam.C:118-123: it is a flux
                    // on faces that no longer exist. Empty is how the alpha step is told there is none
                    // (device_inter_alpha_step.cu:224 tests its size against nIf).
                    dPrevCorrI.copyFrom(std::vector<scalar>());
                    dPrevCorrB.copyFrom(std::vector<scalar>());

                    // ---- AND THE CrankNicolson STATE BACK UP, each level into the buffers it came from,
                    // at the NEW counts. The scalars ride with it untouched.
                    if (cnDdt)
                    {
                        const auto upComponents = [&](const std::vector<vector>& src,
                                                      DeviceBuffer<scalar>* comp[3])
                        {
                            std::vector<scalar> c[3];
                            for (int k = 0; k < 3; ++k) c[k].resize(src.size());
                            for (std::size_t i = 0; i < src.size(); ++i)
                            {
                                c[0][i] = src[i].x; c[1][i] = src[i].y; c[2][i] = src[i].z;
                            }
                            for (int k = 0; k < 3; ++k) comp[k]->copyFrom(c[k]);
                        };
                        const auto flatPatches = [&](const std::vector<std::vector<vector>>& b)
                        {
                            std::vector<vector> flat;
                            for (std::size_t pi = 0; pi < fvp.size() && pi < b.size(); ++pi)
                            {
                                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                                flat.insert(flat.end(), b[pi].begin(), b[pi].end());
                            }
                            return flat;
                        };
                        const auto upDdt0 = [&](const fv::CrankNicolsonDdt0<vector>& h, DeviceCnDdt0& d)
                        {
                            if (!h.exists) return;
                            DeviceBuffer<scalar>* ci[3] = {&d.internal[0], &d.internal[1], &d.internal[2]};
                            upComponents(h.internal, ci);
                            if (h.boundary.empty()) return;
                            DeviceBuffer<scalar>* cb[3] = {&d.boundary[0], &d.boundary[1], &d.boundary[2]};
                            upComponents(flatPatches(h.boundary), cb);
                        };
                        upDdt0(hRhoU, dCn.ddt0RhoU);
                        upDdt0(hCorrU, dCn.ddtCorrU);
                        upDdt0(hCorrUf, dCn.ddtCorrUf);
                        // ...and the Uf pair, which is uploaded at the TOP of a step from the host copies
                        // the mapper has just rewritten: without this the rest of THIS step reads the old
                        // face count, exactly as phi's old-old level would.
                        uploadSurfaceVector(UfOld, fvp, dUfOld, dUfOldB);
                        uploadSurfaceVector(UfOO, fvp, dUfOO, dUfOOB);
                        if (!alphaOOH.empty()) dAOO.copyFrom(alphaOOH);
                        if (!uOOH.empty())
                        {
                            DeviceBuffer<scalar>* ci[3] = {&dUoox, &dUooy, &dUooz};
                            upComponents(uOOH, ci);
                        }
                        if (dUoobx.size())
                        {
                            DeviceBuffer<scalar>* cb[3] = {&dUoobx, &dUooby, &dUoobz};
                            upComponents(flatPatches(uOOBndH), cb);
                        }
                        if (!phiOOH.internal.empty())
                        {
                            // the LEVEL back into its own buffer, which the rest of THIS step reads: it is
                            // uploaded at the TOP of a step, so after a change in the middle of one it
                            // would still be the old face count -- what the ddtCorr size check caught.
                            if (dPhiOOI.size()) dPhiOOI.copyFrom(phiOOH.internal);
                            if (dPhiOOB.size()) dPhiOOB.copyFrom(flattenPatches(phiOOH.boundary, fvp));
                        }
                        // ...and the loop's bookkeeping for the NEXT step's level, which holds THIS step's
                        // phiOld and is mapped with it.
                        if (!phiOldPrevI.empty())
                        {
                            phiOldPrevI = phiOldH.internal;
                            phiOldPrevB = flattenPatches(phiOldH.boundary, fvp);
                        }
                        if (!alphaPhiEndH.internal.empty())
                        {
                            dAlphaPhiEndI.copyFrom(alphaPhiEndH.internal);
                            if (dAlphaPhiEndB.size())
                                dAlphaPhiEndB.copyFrom(flattenPatches(alphaPhiEndH.boundary, fvp));
                        }
                        if (!alphaPhiOldH.internal.empty())
                        {
                            dAlphaPhiOldI.copyFrom(alphaPhiOldH.internal);
                            if (dAlphaPhiOldB.size())
                                dAlphaPhiOldB.copyFrom(flattenPatches(alphaPhiOldH.boundary, fvp));
                        }
                    }
                }
                stagePart.reset();
                if (changed && cnDdt && std::getenv("BRAE_AMR_TRACE"))
                {
                    std::printf("  TRACE sizes after the change: nC %ld nIf %ld nBf %ld | ddt0RhoU %zu/%zu "
                                "ddtCorrU %zu/%zu ddtCorrUf %zu/%zu | dAOO %zu dUoox %zu dUoobx %zu "
                                "dPhiOO %zu/%zu aPhiEnd %zu/%zu aPhiOld %zu/%zu dUfOld %zu/%zu "
                                "dUfOO %zu/%zu\n",
                                (long)nC, (long)nIf, (long)nBf,
                                dCn.ddt0RhoU.internal[0].size(), dCn.ddt0RhoU.boundary[0].size(),
                                dCn.ddtCorrU.internal[0].size(), dCn.ddtCorrU.boundary[0].size(),
                                dCn.ddtCorrUf.internal[0].size(), dCn.ddtCorrUf.boundary[0].size(),
                                dAOO.size(), dUoox.size(), dUoobx.size(),
                                dPhiOOI.size(), dPhiOOB.size(),
                                dAlphaPhiEndI.size(), dAlphaPhiEndB.size(),
                                dAlphaPhiOldI.size(), dAlphaPhiOldB.size(),
                                dUfOld[0].size(), dUfOldB[0].size(),
                                dUfOO[0].size(), dUfOOB[0].size());
                }
                if (verbose)
                {
                    std::printf("    mesh: %ld cells refined, %ld split points unrefined, now %ld cells\n",
                                (long)f.amr->nRefined, (long)f.amr->nUnrefined, (long)m.nCells());
                }
            }
            // ...and THEN the move, with the block interFoam.C:112-148 runs after mesh.update(): the moving
            // walls, gh/ghf, `phi = Sf & Uf`, CorrectPhi with the mesh flux, makeRelative and the mixture --
            // once, on the moved mesh, with the geometry refreshed on the DeviceMesh the change just rebuilt
            if (moveThisCorrector && refineAndMove)
            {
                moveMeshNow();
            }

            // (Sf & Uf.oldTime()), the flux ddtCorr takes in phi.oldTime()'s place ON A DYNAMIC MESH --
            // fvcDdt.C:219 asks mesh.dynamic(), which is moving OR topo-changing, so a REFINING mesh
            // takes this branch as a moving one does. Built HERE, after either mesh update: fvcDdtUfCorr
            // dots the STORED old Uf with mesh().Sf() (EulerDdtScheme.C:527-531), which a move or a
            // change has just rewritten. Built before it, the error is INVISIBLE in step one -- Uf starts
            // at zero and so does the flux, whatever the geometry -- and by step two it is 13% of |U| on
            // testTubeMixer (measured: |U| 4.8e-01 of 3.6e+00 against the host arm, alpha still 6e-13;
            // step one 1.6e-11).
            // correctPhi on a mesh that does NOT move: rAU is still AUTO_WRITE and 1/UEqn.A()
            // (initCorrectPhi.H:3-17, pEqn.H:4), and nothing in this loop reads it, so it is taken back
            // on a write step only. Without it the device wrote the start value (1 on a cold start).
            if (!f.meshIsDynamic)
            {
                C.rAUOut = (writer && writeNow && writer->writesRAU()) ? &dRAU : nullptr;
            }
            if (f.meshIsDynamic)
            {
                // the ABSOLUTE flux fvc::correctUf reads at the end of the corrector, and rAU for the
                // NEXT mesh update's CorrectPhi. Both are wanted on a refining mesh exactly as on a
                // moving one, and both were set inside the moving branch until this block existed.
                C.phiAbsIntOut = &dPhiAbsI;
                C.phiAbsBndOut = &dPhiAbsB;
                // ...on a mesh that MOVES only: a refining mesh's flux is absolute throughout
                phiAbsBndForU = dyn ? &dPhiAbsB : nullptr;
                C.phiAbsIfOut  = (dCyc.n > 0) ? &dPhiAbsIf : nullptr;
                C.rAUOut       = &dRAU;
                std::vector<scalar> pu(static_cast<std::size_t>(nIf));
                for (label fc = 0; fc < nIf; ++fc)
                {
                    pu[static_cast<std::size_t>(fc)] = dot(g.Sf()[fc], UfOld.internal[fc]);
                }
                dPhiUfOld.copyFrom(pu);
                C.phiUfOldInt = &dPhiUfOld;
            }

            // mesh().changing() this step: the registry is bypassed and deleted (gradScheme.C:132-142)
            C.gradUMeshChanging = dyn && dyn->moving();
            // subCycle.H:78: the run's first alpha1.oldTime() creates the old level ahead of this step's
            // alpha solve, keeping the valueFractions and contact-angle gradients alpha has now (idempotent)
            if (writer && writer->writesAlphaOld())
            {
                writer->noteAlphaOldCreation(f.alpha1);
            }
            // phi.oldTime() IS CREATED BY THE ALPHA BLEND of the first corrector that off-centres on a
            // dynamic mesh (alphaEqn.H:91-97; GeometricField::oldTime() copies the field as it stands), and
            // THE COPY STAYS for the rest of the time index: the next outer corrector blends with it, not
            // with the flux beside it and not with the previous step's. The level is made here, from the
            // flux this corrector's alpha step is about to read, so every corrector takes one path. The
            // host driver's twin has the measurement (RAS/floatingObject, U 3.1e-08 at step two).
            // BRAE_CONTROL_CN_PHIOLD_PREV=1 leaves the previous step's flux in the level -- the control.
            if ((cnDdt || cnAlphaOnly) && dCn.ocAlpha > scalar(0) && !dCn.phiOldExists)
            {
                if (std::getenv("BRAE_CONTROL_CN_PHIOLD_PREV") != nullptr)
                {
                    std::printf("  *** CONTROL MODE: phi.oldTime() keeps the previous step's flux where "
                                "OpenFOAM creates it from this corrector's. This run is deliberately wrong. ***\n");
                }
                else
                {
                    deviceCopy(dPhiOI, dPhiI);
                    deviceCopy(dPhiOB, dPhiB);
                    if (dCyc.n > 0)
                    {
                        deviceCopy(dPhiOIf, dCyc.phi);
                    }
                }
                dCn.phiOldExists = true;
            }
            // a cold start's U.oldTime() is CREATED inside the first assembly's fvm::ddt, after
            // updateCoeffs (GeometricField::oldTime() copies the field as it stands): on every patch
            // where U fixes its value the old level -- and the old-old one, a copy of it -- holds what
            // the patch holds then, not what the start file wrote. The solve never reads it; U_0 and
            // ddt0's patches are written with it. BRAE_CONTROL_CN_OLD_AT_ENTRY=1 leaves it as it began.
            // TAKEN HERE, ahead of the step: the mesh update above has run U.correctBoundaryConditions()
            // (a moving wall holds this step's velocity), and the patches whose updateCoeffs the assembly
            // itself would move -- a time-varying inlet -- are not on any case that reaches this.
            if (uOldCreationPending)
            {
                if (cnDdt && std::getenv("BRAE_CONTROL_CN_OLD_AT_ENTRY") == nullptr)
                {
                    std::vector<scalar> bx, by, bz;
                    dUobx.copyTo(bx); dUoby.copyTo(by); dUobz.copyTo(bz);
                    std::size_t off = 0;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        const std::vector<vector>& v = f.U.boundary[pi]->value();
                        if (f.U.boundary[pi]->fixesValue())
                        {
                            for (std::size_t i = 0; i < v.size() && off + i < bx.size(); ++i)
                            {
                                bx[off + i] = v[i].x; by[off + i] = v[i].y; bz[off + i] = v[i].z;
                            }
                        }
                        off += v.size();
                    }
                    dUobx.copyFrom(bx); dUoby.copyFrom(by); dUobz.copyFrom(bz);
                    dUoobx.copyFrom(bx); dUooby.copyFrom(by); dUoobz.copyFrom(bz);
                }
                uOldCreationPending = false;
            }
            interPhase::mark("0 step preparation");
            deviceInterStep(dm, rep.deltaT, C, props, H, dGh, dGhf, dMagSf,
                            dA, dAOld, dUx, dUy, dUz, dUox, dUoy, dUoz,
                            dUobx, dUoby, dUobz,
                            dPhiI, dPhiB, dPhiOI, dPhiOB, dUFixes, dPrgh, dP,
                            dNH, dNHB, dABnd, dK, dAFixes, dAFlag, dbU,
                            dRho, dMu, dNu, dRpI, dRpB, tapsOut);
            interPhase::mark("5 pressure correctors");
            if (cnDdt && dCn.ocAlpha > scalar(0))
            {
                // the flux this pass ended on is alphaPhi10 as it stands: the next step's oldTime()
                // stores it
                deviceCopy(dAlphaPhiEndI, dAlphaPhiOutI);
                deviceCopy(dAlphaPhiEndB, dAlphaPhiOutB);
                if (dCyc.n > 0) deviceCopy(dAlphaPhiEndIf, dAlphaPhiOutIf);
                if (!alphaPhiOldExists)
                {
                    // GeometricField::oldTime() on the first blended step: the level was created by this
                    // pass as a copy of the flux BEFORE the un-blend (alphaPhiCreated*, written into the
                    // old level's buffer), and the step's other passes read that same copy --
                    // storeOldTimes stores nothing within a time index
                    alphaPhiOldExists = true;
                    alphaPhiOldIndex = s + 1;
                    dCn.alphaPhiOldInt = &dAlphaPhiOldI;
                    dCn.alphaPhiOldBnd = &dAlphaPhiOldB;
                    if (dCyc.n > 0)
                    {
                        alphaPhiOldIfIndex = s + 1;
                        dCn.alphaPhiOldIf = &dAlphaPhiOldIf;
                    }
                }
            }

            // turbulence->correct(), interFoam.C:169-172 -- after this outer corrector's last
            // pressure corrector. dbU is current: the step's last updateUBoundary rebuilt it and the
            // pressureInletOutletVelocity switch ran on it after that.
            //
            // pimple.turbCorr(): with turbOnFinalIterOnly -- OpenFOAM's default -- the closure
            // advances ONCE per time step, on the final outer corrector. Running it on every one
            // would advance k and epsilon nOuterCorrectors times per physical step.
            // ...and frozenFlow skips the closure too: the `continue` at interFoam.C:158 jumps past
            // turbulence->correct() at :171, not only past the momentum and the pressure. A port that
            // guarded UEqn and pEqn alone would keep advancing k and epsilon on a frozen velocity.
            if (!f.pimple.frozenFlow && (!f.pimple.turbOnFinalIterOnly || finalOuter))
            {
            if (deviceClosure)
            {
                DeviceInterTurbulenceStepInput ti;
                ti.Ux = &dUx;
                ti.Uy = &dUy;
                ti.Uz = &dUz;
                ti.phiInt = &dPhiI;
                ti.phiBnd = &dPhiB;
                ti.rhoPhiInt = &dRpI;
                ti.rhoPhiBnd = &dRpB;
                ti.rho = &dRho;
                ti.rhoBnd = &dStepRhoBnd;
                ti.cyc       = (dCyc.n > 0) ? &dCyc : nullptr;
                ti.cycPhi    = (dCyc.n > 0) ? &dCyc.phi : nullptr;
                ti.cycRhoPhi = (dCyc.n > 0) ? &dRhoPhiIf : nullptr;
                ti.rhoOld = &dRhoOld;
                ti.nu = &dStepNu;
                ti.nuBnd = &dStepNuBnd;
                // localEuler: the closure's two fvm::ddts take the local step (unless the gate's control
                // switches the `turbulence` consumer off)
                ti.rDeltaT = (f.lts && !ltsScalar.count("turbulence")) ? &dRDeltaT : nullptr;
                ti.deltaT = rep.deltaT;
                // ...and its time, at which a z0 table of time is evaluated
                ti.time = stepTime;
                // the step's index and the corrector, as the host loop supplies them -- `s + 1` is the
                // expression the CrankNicolson block already uses for this step's index
                ti.timeIndex = s + 1;
                ti.finalIter = finalOuter ? 1 : 0;
                // A MOVING MESH's two terms, the pair the HOST closure has always taken
                // (InterTurbulenceStepInput::V0/meshPhi at inter_driver_cpp.cu): the volumes the cells
                // had BEFORE this step's move -- dV0 above, the mesh's own once-per-step store, which is OF
                // fvMesh::movePoints:944's storeOldVol -- and the
                // mesh flux, split back into the internal and boundary arrays the closure's deviceDiv
                // takes (dMeshPhi is the FULL face array, as phi is).
                DeviceBuffer<scalar> dMeshPhiI, dMeshPhiB;
                if (dyn && dMeshPhi.size() == static_cast<std::size_t>(nFaces))
                {
                    const std::vector<scalar> mp = dMeshPhi.host();
                    dMeshPhiI.copyFrom(std::vector<scalar>(mp.begin(), mp.begin() + nIf));
                    dMeshPhiB.copyFrom(std::vector<scalar>(mp.begin() + nIf, mp.end()));
                    ti.V0         = &dV0;
                    ti.V00        = (cnDdt && dV00.size() == static_cast<std::size_t>(nC)) ? &dV00 : nullptr;
                    ti.meshPhiInt = &dMeshPhiI;
                    ti.meshPhiBnd = &dMeshPhiB;
                    ti.meshPhiIf  = (dCyc.n > 0) ? &dMeshPhiIf : nullptr;
                }
                // the second field's log is omega's under kOmegaSST, as the host driver keeps it
                ti.epsilonLog = (f.turbulence.model == cpu::interFoam::InterRasModel::KOmegaSST)
                              ? &rep.omegaSolves : &rep.epsilonSolves;
                ti.kLog = &rep.kSolves;
                ti.mangroves = dMangroves.turbulence() ? &dMangroves : nullptr;
                if (cnDdt)
                {
                    ti.cn = &cnClock;
                    ti.rhoOO = &dRhoOO;
                }
                if (std::getenv("BRAE_AMR_TRACE"))
                {
                    // EVERY MESH-SIZED INPUT THE CLOSURE IS HANDED, BY SIZE, and this line is what named
                    // the rho.oldTime() defect above: one entry read 2268 where every other read 2814, and
                    // 546 of 2814 cells -- every cell the change had added -- came out of the solve with k
                    // collapsed. A buffer left at the old count looks like nothing else from inside a
                    // kernel, and it is cheaper to print the sizes than to bisect the arithmetic.
                    const auto sz = [](const DeviceBuffer<scalar>* b) { return b ? (long)b->size() : -1L; };
                    std::printf("  [trace] closure inputs at step %ld (nC %ld nIf %ld nBf %ld): Ux %ld "
                                "phiInt %ld phiBnd %ld rhoPhiInt %ld rho %ld rhoBnd %ld rhoOld %ld nu %ld "
                                "nuBnd %ld k %ld eps %ld nut %ld nutBnd %ld\n",
                                (long)stepIndex, (long)nC, (long)nIf, (long)nBf,
                                sz(ti.Ux), sz(ti.phiInt), sz(ti.phiBnd), sz(ti.rhoPhiInt), sz(ti.rho),
                                sz(ti.rhoBnd), sz(ti.rhoOld), sz(ti.nu), sz(ti.nuBnd),
                                (long)dTurb.k.size(), (long)dTurb.epsilon.size(),
                                (long)dTurb.nut.size(), (long)dTurb.nutBnd.size());
                }
                interPhase::mark("6 after the step, before the closure");
                deviceCorrectInterTurbulence(dTurb, f.turbulence, ti, dm, dbU);
                interPhase::mark("7 turbulence closure");
                // ...and "Updating grad(U)": kOmegaSST's correct forms it, and a caching case keeps it -- the host
                // loop's re-formation after the closure (inter_turbulence_cpp.cu), from U as it stands and its
                // STORED patch values (f.U's, which the step's last U hook wrote). Not on a changing mesh, where
                // OpenFOAM forms and does not keep it.
                if (dGradUCache.on && f.turbulence.model == cpu::interFoam::InterRasModel::KOmegaSST
                 && !f.turbulence.frozen && !(dyn && dyn->moving()) && gradUStale)
                {
                    dGradUCache.valid = true;   // the control: validate()'s field, kept
                }
                else if (dGradUCache.on && f.turbulence.model == cpu::interFoam::InterRasModel::KOmegaSST
                 && !f.turbulence.frozen && !(dyn && dyn->moving()))
                {
                    uEmptyCurrent();
                    std::vector<scalar> bx, by, bz;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        for (const vector& u : f.U.boundary[pi]->value())
                        {
                            bx.push_back(u.x);
                            by.push_back(u.y);
                            bz.push_back(u.z);
                        }
                    }
                    DeviceBuffer<scalar> sbx(bx), sby(by), sbz(bz);
                    const DeviceBuffer<scalar>* sb[3] = {&sbx, &sby, &sbz};
                    deviceStoreGradU(dGradUCache, dm, dbU, dUx, dUy, dUz, sb);
                }
                interPhase::mark("8 grad(U) kept after the closure");
                if (std::getenv("BRAE_AMR_TRACE"))
                {
                    std::vector<scalar> tk, tn;
                    dTurb.k.copyTo(tk);
                    dTurb.nut.copyTo(tn);
                    scalar klo = tk.empty() ? 0 : tk[0], khi = klo, nlo = tn.empty() ? 0 : tn[0], nhi = nlo;
                    for (const scalar x : tk) { klo = std::fmin(klo, x); khi = std::fmax(khi, x); }
                    for (const scalar x : tn) { nlo = std::fmin(nlo, x); nhi = std::fmax(nhi, x); }
                    std::printf("  [trace] after correct() at step %ld: k [%.6g, %.6g]  nut [%.6g, %.6g]\n",
                                (long)stepIndex, (double)klo, (double)khi, (double)nlo, (double)nhi);
                }
            }
            // ...or THE HOST CLOSURE in the same loop. f.U is current (the step's last updateUBoundary
            // wrote it, patches included) and so are f.rho, f.nu and f.nuBnd (the hooks'); phi's interior
            // and rhoPhi are the device's only.
            if (hostClosure)
            {
                dPhiI.copyTo(f.phi.internal);
                // WHOLE: the host closure takes phi with every patch's faces
                pushFlux(false, true);
                dRpI.copyTo(f.rhoPhi.internal);
                {
                    std::vector<scalar> rb;
                    dRpB.copyTo(rb);
                    f.rhoPhi.boundary.resize(fvp.size());
                    std::size_t off = 0;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        f.rhoPhi.boundary[pi].assign(rb.begin() + off, rb.begin() + off + n);
                        off += n;
                    }
                    // ...and the PAIR's own faces, which that array does not carry. The host
                    // reference fills rhoPhi on every patch, coupled included
                    // (alpha_eqn_cpp.cu:389-394), so leaving them here is a value from before the
                    // step -- and this block is a GATE'S INSTRUMENT, whose whole job is to say
                    // whether a disagreement is the closure's or the loop's.
                    // NOT DISCRIMINATED by any gate in the tree: the closure reads rhoPhi only under
                    // `density variable` (inter_turbulence_cpp.cu:531) and no coupled fixture sets
                    // it, so the baffle gate's five profiles read identically with and without this
                    // block, to every digit. It is here because the reference's contract says so.
                    if (dCyc.n > 0 && !cyclics.empty())
                    {
                        std::vector<scalar> rif;
                        dRhoPhiIf.copyTo(rif);
                        std::size_t o = 0;
                        for (const CyclicInterface& c : cyclics)
                        {
                            const std::size_t pi = static_cast<std::size_t>(c.patch);
                            const std::size_t n = c.faceCells.size();
                            if (pi < f.rhoPhi.boundary.size() && o + n <= rif.size())
                            {
                                f.rhoPhi.boundary[pi].assign(rif.begin() + o, rif.begin() + o + n);
                            }
                            o += n;
                        }
                    }
                }
                InterTurbulenceStepInput ti;
                ti.U = &f.U;
                ti.phi = &f.phi;
                ti.rhoPhi = &f.rhoPhi;
                ti.rho = &f.rho;
                ti.rhoBnd = &stepRhoBnd;
                ti.rhoOld = &rhoOldHost;
                ti.nu = &f.nu;
                ti.nuBnd = &f.nuBnd;
                ti.deltaT = rep.deltaT;
                // localEuler: the host closure takes the host's field, as the host loop hands it
                ti.rDeltaT = (f.lts && !ltsScalar.count("turbulence")) ? &f.rDeltaT : nullptr;
                // the step's index and the corrector, as the host loop supplies them -- `s + 1` is the
                // expression the CrankNicolson block already uses for this step's index
                ti.timeIndex = s + 1;
                ti.finalIter = finalOuter ? 1 : 0;
                // fvOptions(k) and fvOptions(epsilon), as the host loop hands them (inter_driver_cpp.cu):
                // without this the instrument ran the mangroves' case with no turbulence source at all
                ti.fvOptions = f.fvOptions.empty() ? nullptr : &f.fvOptions;
                // the host closure keeps the two second fields in separate logs and fills the model's own
                ti.omegaLog = &rep.omegaSolves;
                ti.epsilonLog = &rep.epsilonSolves;
                ti.kLog = &rep.kSolves;
                // the host closure fills the host registry; the device assembly reads its own copy of it
                ti.gradUCache = &f.gradUCache;
                correctInterTurbulence(f.turbulence, ti, m, g, fvp);
                // only when THIS call formed it: a frozen closure returns before its store, and the host flag
                // still says valid from validate() -- this loop never clears it (review finding)
                if (dGradUCache.on && f.turbulence.model == cpu::interFoam::InterRasModel::KOmegaSST
                 && !f.turbulence.frozen && !(dyn && dyn->moving()))
                {
                    uploadHostGradU();
                }
            }
            }   // pimple.turbCorr()

            // fvc::correctUf(Uf, U, phi), pEqn.H:70-72 -- the END of the pressure corrector on a
            // DYNAMIC mesh, which fvcMeshPhi.C:224 gates on mesh.dynamic() and a refining mesh is. Uf is
            // a HOST field (next step's ddtCorr reads (Sf & Uf.oldTime()) off it), so the device's U and
            // phi come back for it. One copy of the arithmetic, shared with the host loop (correctUf,
            // inter_peqn_cpp.cu). rAU comes back with it, for the next change's CorrectPhi.
            // NOT UNDER frozenFlow: interFoam.C:156-159 `continue`s past pEqn.H, so Uf is left as it is
            // and the absolute flux this reads was never formed. MEASURED 2026-10-07 on laminar/
            // sloshingTank2D with `frozenFlow yes`: this block read the empty buffers and the first step
            // ended in a segmentation fault where the host loop runs.
            //   BRAE_CONTROL_FROZEN_FLOW_CORRECT_UF=1: a gate's CONTROL, deliberately wrong -- the block
            //   under frozenFlow too.
            static const bool frozenCorrectUf = std::getenv("BRAE_CONTROL_FROZEN_FLOW_CORRECT_UF") != nullptr;
            if (f.meshIsDynamic && (!f.pimple.frozenFlow || frozenCorrectUf))
            {
                { std::vector<scalar> ux, uy, uz;
                  dUx.copyTo(ux); dUy.copyTo(uy); dUz.copyTo(uz);
                  for (label c = 0; c < nC; ++c)
                      f.U.internal[c] = vector{ux[c], uy[c], uz[c]};
                  f.U.evaluateBoundary();
                  uEmptyStale = false; }
                dPhiI.copyTo(f.phi.internal);
                // WHOLE: the mesh's next update maps and reads the boundary flux as this push leaves it
                pushFlux(false, !fluxDynamicByRuns);
                // ...with the flux as it stood BEFORE makeRelative, which is the one pEqn.H:66 hands
                // fvc::correctUf. Handing it the relative flux instead puts the MESH's normal
                // velocity into Uf, and nothing in the step that wrote it can see the error: Uf is
                // read only by the NEXT step's ddtCorr. MEASURED on testTubeMixer against the host
                // arm, one step: |Uf| 1.5004e+00 of 3.3328e+00 while U was 1.6e-11 and alpha 5.6e-15;
                // by step two that Uf was |U| 4.8e-01 of 3.6e+00.
                phiAbs.boundary = f.phi.boundary;
                dPhiAbsI.copyTo(phiAbs.internal);
                unflatten(dPhiAbsB, phiAbs.boundary);
                // ...and the pair's, which the unflatten does not touch (it has no coupled patch in it):
                // the copy above left the RELATIVE flux there, and the next move's `phi = Sf & Uf` reads
                // the pair's Uf like any other face's
                if (dCyc.n > 0 && dPhiAbsIf.size() == static_cast<std::size_t>(dCyc.n))
                {
                    const std::vector<scalar> pa = dPhiAbsIf.host();
                    std::size_t off = 0;
                    for (const CyclicInterface& c : cyclics)
                    {
                        const std::size_t pi = static_cast<std::size_t>(c.patch);
                        const std::size_t n = c.faceCells.size();
                        phiAbs.boundary[pi].assign(pa.begin() + off, pa.begin() + off + n);
                        off += n;
                    }
                }
                correctUf(f.Uf, f.U, phiAbs, m, g, fvp);
                // ...and rAU, for the same reason and with the same blindness: the NEXT mesh update
                // interpolates it for CorrectPhi's laplacian, and nothing THIS step does reads it.
                // Left at the value buildInterFields wrote, step one is exact (both arms start there)
                // and step two is 2.3e-02 of |U| on waveMakerSolitary.
                if (dRAU.size()) dRAU.copyTo(f.rAU);
            }
            if (!f.meshIsDynamic && C.rAUOut && dRAU.size())
            {
                dRAU.copyTo(f.rAU);
            }
        }   // the outer corrector loop
        interPhase::mark("9 end of the outer corrector (Uf, rAU)");

        rep.steps = s + 1;
        rep.time += rep.deltaT;
        poolPhase("output");

        // runTime.write() (interFoam.C:175): the cells from the device into writer-owned copies, the patch
        // values as the hooks left them on the host. The closure is the exception: its download writes
        // f.turbulence, the host copy this loop never reads -- arm F of tests/interfoam_write_vs_openfoam.sh
        // holds the run byte-identical whether it writes every step or once.
        if (writer && writeNow)
        {
            std::vector<scalar> aW, prghW, pW, ux, uy, uz;
            dA.copyTo(aW);
            dPrgh.copyTo(prghW);
            dP.copyTo(pW);
            // ...and under frozenFlow no pressure corrector ever filled the device's p: OpenFOAM writes the
            // field createFields.H built, which is the host's as buildInterFields left it. The copy above
            // wrote a p with no cells (found with the patch values, core/frozen_flow_moving.sh).
            if (pPatchesFrozen)
            {
                pW = f.p;
            }
            dUx.copyTo(ux);
            dUy.copyTo(uy);
            dUz.copyTo(uz);
            std::vector<vector> uW(static_cast<std::size_t>(nC));
            for (label c = 0; c < nC; ++c)
            {
                uW[c] = vector{ux[c], uy[c], uz[c]};
            }
            SurfaceScalarField phiW;
            dPhiI.copyTo(phiW.internal);
            phiW.boundary = f.phi.boundary;
            SurfaceScalarField aPhiW;
            dAlphaPhiWriteI.copyTo(aPhiW.internal);
            aPhiW.boundary.assign(fvp.size(), std::vector<scalar>());
            unflatten(dAlphaPhiWriteB, aPhiW.boundary);
            if (!cyclics.empty() && dAlphaPhiWriteIf.size())
            {
                std::vector<scalar> pif;
                dAlphaPhiWriteIf.copyTo(pif);
                std::size_t off = 0;
                for (const CyclicInterface& c : cyclics)
                {
                    const std::size_t pi = static_cast<std::size_t>(c.patch);
                    const std::size_t n = c.faceCells.size();
                    if (pi < aPhiW.boundary.size() && off + n <= pif.size())
                    {
                        aPhiW.boundary[pi].assign(pif.begin() + off, pif.begin() + off + n);
                    }
                    off += n;
                }
            }
            if (deviceClosure)
            {
                downloadDeviceInterTurbulence(dTurb, f.turbulence, fvp);
                // ...whose evaluateBoundary blends a flux-conditional patch with the HOST object's
                // valueFraction, which this loop never switches: the device keeps the switch in
                // dbK/dbEps (deviceUpdateInletOutlet). RAS/damBreak's atmosphere wrote the cells, epsilon
                // 1.7 off OpenFOAM's `uniform` inletValue at 0.0012, and RAS/waterChannel's outlet omega
                // 3.0e-01 off, where the host arm wrote OpenFOAM's values. Those faces take the device's
                // own values -- what its last correctBoundaryConditions left, as OpenFOAM's are.
                auto deviceFluxConditional = [&](
                    const DeviceBoundary& db,
                    const DeviceBuffer<scalar>& cells,
                    GeometricField<scalar>& fld)
                {
                    DeviceBuffer<scalar> dv;
                    deviceBCValue(db, cells, dv);
                    std::vector<std::vector<scalar>> bv;
                    unflatten(dv, bv);
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        const int cat = fld.boundary[pi]->bcCategory();
                        if (cat == 3 || cat == 4)
                        {
                            fld.boundary[pi]->setValue(bv[pi]);
                        }
                    }
                };
                deviceFluxConditional(dTurb.dbK, dTurb.k, f.turbulence.k);
                if (f.turbulence.model != cpu::interFoam::InterRasModel::KEqnLES)
                {
                    const bool sst = f.turbulence.model == cpu::interFoam::InterRasModel::KOmegaSST;
                    GeometricField<scalar>& second = sst ? f.turbulence.omega : f.turbulence.epsilon;
                    deviceFluxConditional(dTurb.dbEps, dTurb.epsilon, second);
                }
            }
            const std::vector<std::vector<scalar>> pB =
                pPatchesFrozen ? pBFrozen : staticPressureBoundary(f.p_rgh, stepRhoBnd, f.ghfBoundary);
            InterWriteState ws;
            ws.time = rep.time;
            ws.timeIndex = f.startTimeIndex + rep.steps;
            ws.deltaT = rep.deltaT;
            ws.alpha1 = &f.alpha1;
            ws.U = &f.U;
            ws.p_rgh = &f.p_rgh;
            ws.p = &pW;
            ws.pBoundary = &pB;
            ws.phi = &phiW;
            ws.alphaPhi0 = &aPhiW;
            ws.turbulence = &f.turbulence;
            ws.alpha1Cells = &aW;
            ws.UCells = &uW;
            ws.p_rghCells = &prghW;
            ws.alpha1OldCells = &alphaOldWrite;
            ws.alpha1OldBoundary = &alphaOldBndWrite;
            // coupled patches keep the host's values; the writer takes the step's start there anyway
            alphaSubBndWrite.assign(f.alpha1.boundary.size(), std::vector<scalar>());
            for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
            {
                alphaSubBndWrite[pi] = f.alpha1.boundary[pi]->value();
            }
            if (writer->writesAlphaOld() && dAlphaSubBndWrite.size())
            {
                unflatten(dAlphaSubBndWrite, alphaSubBndWrite);
            }
            ws.alpha1SubCycleBoundary = &alphaSubBndWrite;
            ws.rDeltaT = &f.rDeltaT;
            ws.Uf = &f.Uf;
            ws.meshPhi = f.dynamicMesh ? &f.dynamicMesh->meshPhi() : nullptr;
            ws.points = &m.points();
            ws.displacement = f.dynamicMesh ? f.dynamicMesh->displacement() : nullptr;
            ws.rigidBody = f.dynamicMesh ? f.dynamicMesh->rigidBody() : nullptr;
            ws.sixDoF = f.dynamicMesh ? f.dynamicMesh->sixDoF() : nullptr;
            ws.rAU = &f.rAU;
            // CrankNicolson on a moving mesh: the scheme's registry state as the step left it, brought
            // down in the host loop's own form (InterWriteCrankNicolson)
            InterWriteCrankNicolson wcn;
            fv::CrankNicolsonDdt0<vector> wDdt0RhoU, wDdtCorrU, wDdtCorrUf;
            std::vector<vector> wUOld;
            std::vector<std::vector<vector>> wUOldBnd;
            if (writer->writesCrankNicolson() && cnDdt && dyn)
            {
                auto splitVec = [&](const DeviceBuffer<scalar>* b[3], std::vector<std::vector<vector>>& out)
                {
                    std::vector<scalar> x, y, z;
                    b[0]->copyTo(x); b[1]->copyTo(y); b[2]->copyTo(z);
                    out.assign(fvp.size(), {});
                    std::size_t off = 0;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type)) continue;
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        if (off + n > x.size()) break;
                        out[pi].resize(n);
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            out[pi][i] = vector{x[off + i], y[off + i], z[off + i]};
                        }
                        off += n;
                    }
                };
                auto down = [&](const DeviceCnDdt0& src, const char* name, fv::CrankNicolsonDdt0<vector>& dst)
                {
                    std::vector<scalar> x, y, z;
                    src.internal[0].copyTo(x); src.internal[1].copyTo(y); src.internal[2].copyTo(z);
                    dst.name = name;
                    dst.internal.resize(x.size());
                    for (std::size_t i = 0; i < x.size(); ++i)
                    {
                        dst.internal[i] = vector{x[i], y[i], z[i]};
                    }
                    const DeviceBuffer<scalar>* bb[3] = {&src.boundary[0], &src.boundary[1], &src.boundary[2]};
                    splitVec(bb, dst.boundary);
                    dst.startTimeIndex = src.startTimeIndex;
                    dst.timeIndex = src.timeIndex;
                    dst.exists = src.exists;
                };
                down(dCn.ddt0RhoU, "ddt0(rho,U)", wDdt0RhoU);
                down(dCn.ddtCorrU, "ddtCorrDdt0(U)", wDdtCorrU);
                down(dCn.ddtCorrUf, "ddtCorrDdt0(Uf)", wDdtCorrUf);
                {
                    std::vector<scalar> x, y, z;
                    dUox.copyTo(x); dUoy.copyTo(y); dUoz.copyTo(z);
                    wUOld.resize(x.size());
                    for (std::size_t i = 0; i < x.size(); ++i)
                    {
                        wUOld[i] = vector{x[i], y[i], z[i]};
                    }
                    const DeviceBuffer<scalar>* bb[3] = {&dUobx, &dUoby, &dUobz};
                    splitVec(bb, wUOldBnd);
                }
                wcn.ddt0RhoU = &wDdt0RhoU;
                wcn.ddtCorrU = &wDdtCorrU;
                wcn.ddtCorrUf = &wDdtCorrUf;
                wcn.meshPhi0 = &f.cnMeshPhi0;
                wcn.UOld = &wUOld;
                wcn.UOldBnd = &wUOldBnd;
                wcn.V0 = &dyn->V0();
                wcn.UfOld = ufOldStoredWithOO ? &UfOld : nullptr;
                ws.cn = &wcn;
            }
            if (f.amr && f.amr->active)
            {
                // the LIVE history compacted, as refinementHistory's operator<< does (see the host loop)
                cpu::hexRef8::compactHistory(f.amr->state.history);
                ws.mesh = &m;
                ws.amr = &*f.amr;
                ws.points0 = f.dynamicMesh ? &f.dynamicMesh->points0() : nullptr;
            }
            writer->write(ws);
        }

        interPhase::mark("9 write");
        if (verbose)
        {
            std::vector<scalar> av;
            dA.copyTo(av);
            scalar lo = av.empty() ? 0 : av[0], hi = lo;
            for (scalar v : av) { lo = std::fmin(lo, v); hi = std::fmax(hi, v); }
            std::printf("   t = %.17g  dt = %.17g  Co %.3f  alphaCo %.3f  [device]  "
                        "alpha [%.3e, %.15g]\n",
                        (double)rep.time, (double)rep.deltaT, (double)rep.CoNum,
                        (double)rep.alphaCoNum, (double)lo, (double)hi);
        }
    }

    if (meshAgglomeration.built)
    {
        const GamgAgglomeration& a = meshAgglomeration.agglomeration;
        for (label leveli = 0; leveli <= a.size(); ++leveli)
        {
            const GamgLduAddressing& addr = a.meshLevel(leveli);
            RunReport::GamgLevel lv;
            lv.nCells = addr.nCells;
            lv.nFaces = static_cast<label>(addr.upperAddr.size());
            lv.profile = gamgLduBand(addr).second;
            rep.gamgLevels.push_back(lv);
        }
        for (const SolverPerformance& sp : gamgLog.coarsest)
        {
            rep.gamgCoarsestSolves.push_back(LinearSolveRecord{sp.initialResidual, sp.finalResidual, sp.nIterations});
        }
    }
    for (const DeviceSolverPerf& sp : pLog)
    {
        rep.pSolves.push_back(PressureSolveRecord{sp.initialResidual, sp.finalResidual, sp.nIterations});
    }
    for (const DeviceSolverPerf& sp : aLog)
    {
        rep.alphaSolves.push_back(LinearSolveRecord{sp.initialResidual, sp.finalResidual, sp.nIterations});
    }
    for (int k = 0; k < 3; ++k)
    {
        for (const DeviceSolverPerf& sp : uLog[k])
        {
            rep.uSolves[k].push_back(LinearSolveRecord{sp.initialResidual, sp.finalResidual, sp.nIterations});
        }
    }

    // hand the device's answer back through the host fields, so a caller compares the same objects.
    // alpha's patch values are the ones the last alpha step's hooks left, not re-evaluated: see the
    // interfaceForces hook.
    dA.copyTo(f.alpha1.internal);
    { std::vector<scalar> x, y, z;
      dUx.copyTo(x); dUy.copyTo(y); dUz.copyTo(z);
      for (label c = 0; c < nC; ++c) f.U.internal[c] = vector{x[c], y[c], z[c]};
      f.U.evaluateBoundary();
      uEmptyStale = false; }
    dPrgh.copyTo(f.p_rgh.internal);
    f.p_rgh.evaluateBoundary();
    dP.copyTo(f.p);
    dRho.copyTo(f.rho);
    if (deviceClosure)
    {
        downloadDeviceInterTurbulence(dTurb, f.turbulence, fvp);
    }
    dPhiI.copyTo(f.phi.internal);

    // ...and the REPORT's own numbers. Leaving maxU and worstDivPhi at their defaults printed
    // "max|U| 0 m/s, worst |div(phi)| 0.000e+00" on a run whose U reaches 0.27 -- a false statement in
    // the solver's own output, and the kind a reader trusts because the rest of the line is right.
    rep.maxU = 0;
    for (label c = 0; c < nC; ++c)
        rep.maxU = std::fmax(rep.maxU, std::sqrt(f.U.internal[c].x*f.U.internal[c].x
                                               + f.U.internal[c].y*f.U.internal[c].y
                                               + f.U.internal[c].z*f.U.internal[c].z));
    {
        // dPhiB carries ONLY the non-coupled patches (device_mesh.cuh:41-44), and the pair's own faces
        // come from the interface array. Walking fvp whole here shifted every patch after the first
        // coupled one: MEASURED on damBreakPorousBaffle, this report read worst |div(phi)| 2.875e-01
        // against the host's 7.932e-05 on a run whose max|U| agreed to every digit.
        pushFlux(false, true);
        // ...and the host's lists an empty patch's entries were kept off, for whoever reads the fields after
        // the run
        if (hooksEmptyPlan().kept && !hooksEmptyCheck)
        {
            hooksHostWhole();
        }
        SurfaceScalarField phiOut;
        phiOut.internal = f.phi.internal;
        phiOut.boundary = f.phi.boundary;
        const std::vector<scalar> d = fvc::div(phiOut, m, g, fvp);
        rep.worstDivPhi = 0;
        for (label c = 0; c < nC; ++c) rep.worstDivPhi = std::fmax(rep.worstDivPhi, std::fabs(d[c]));
    }

    std::vector<scalar> av;
    dA.copyTo(av);
    rep.alphaMin = av.empty() ? 0 : av[0];
    rep.alphaMax = rep.alphaMin;
    rep.alphaMass = 0;
    for (label c = 0; c < nC; ++c)
    {
        rep.alphaMin = std::fmin(rep.alphaMin, av[c]);
        rep.alphaMax = std::fmax(rep.alphaMax, av[c]);
        rep.alphaMass += av[c]*g.V()[c];
    }
    (void)nFaces;
    (void)nBf;
    if (fieldsOut) *fieldsOut = std::move(f);
    rep.gradUCacheConsumed = dGradUCache.consumed;
    interPhase::mark("0 between steps (clock, write, downloads)");
    poolStatsAt("loop end", true);
    // THE DEVICE POOL'S OWN ALLOCATIONS AFTER THE FIRST STEP. The pool hands a freed block to the next request of
    // EXACTLY its size, so a mesh that keeps its topology asks the driver for nothing once the first step is
    // done; a mesh that refines changes every size at every change. Charged here so the table shows what that
    // costs, and the idle bytes printed so a run that keeps growing is seen.
    if (poolAtLoopSet)
    {
        const detail::DevicePool& pool = detail::devicePool();
        interPhase::charge("device pool: cudaMalloc after the first step",
                           pool.mallocSeconds() - poolSecondsAtLoop,
                           static_cast<long>(pool.mallocs() - poolMallocsAtLoop));
        interPhase::charge("device pool: idle blocks handed back (cudaFree)", pool.freeSeconds(),
                           static_cast<long>(pool.frees()));
        // printed whenever the run is asked for it, so a gate can read the pool's own counts
        if (interPhase::on() || std::getenv("BRAE_POOL_REPORT"))
        {
            std::printf("  device pool after the first step (%s): %zu allocations, %.1f MB asked for; idle in "
                        "the free list %.1f MB after that step and %.1f MB at the end; %zu blocks, %.1f MB, "
                        "handed back; in use at the end %.1f MB\n",
                        pool.exactKeys() ? "exact-size keys, BRAE_CONTROL_POOL_EXACT" : "size classes",
                        pool.mallocs() - poolMallocsAtLoop,
                        static_cast<double>(pool.mallocBytes() - poolBytesAtLoop)/1048576.0,
                        static_cast<double>(poolHeldAtLoop)/1048576.0,
                        static_cast<double>(pool.heldBytes())/1048576.0,
                        pool.frees(),
                        static_cast<double>(pool.freedBytes())/1048576.0,
                        static_cast<double>(pool.mallocBytes() - pool.freedBytes() - pool.heldBytes())/1048576.0);
        }
    }
    // the last time directory may still be on its way to the disk (InterWriter::write): the run ends with it
    if (writer)
    {
        interPhase::Nested timed("write: waiting for the last write at the end of the run");
        writer->finish();
    }
    // the record under the no-redo control too, which a gate reads
    if (amiPair && std::getenv("BRAE_PRESSURE_CASE_SOLVER") == nullptr)
    {
        amiPressurePathsReport();
    }
    interPhase::report(static_cast<long>(rep.steps));
    return rep;
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
