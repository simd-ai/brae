#pragma once
// cf GPU offload, on-device boundary-condition evaluation. Encodes each boundary face's BC category
// (0=extrapolated, 1=fixedValue, 2=calculated) + its refValue / deltaCoeffs / |Sf| / faceCell, then
// computes on device: the boundary value() (from the internal field) and the matrix boundary coefficients
// (laplacian internalCoeffs/boundaryCoeffs from a diffusivity, div internalCoeffs/boundaryCoeffs from a
// face flux). This removes the host round-trip: the SIMPLE step's boundary coeffs are built on the GPU.
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include "fv_geometry.cuh"
#include "geometric_field.cuh"
#include "device_buffer.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>

namespace brae {

// See DeviceBoundary::ioStored. Read once; "0" disables the stored-value seed.
inline bool ioStoredEnabled()
{
    static const bool on = !(std::getenv("BRAE_IO_STORED") && std::string(std::getenv("BRAE_IO_STORED")) == "0");
    return on;
}

struct DeviceBoundary
{
    int n = 0;                              // total boundary faces (patch order = DeviceMesh bndCell order)
    DeviceBuffer<label>  bcType;            // 0 extrapolated, 1 fixedValue, 2 calculated (3=inletOutlet -> resolved
                                            // to 0|1 per face each step by deviceUpdateInletOutlet; 5=mixed/Robin;
                                            // 8=COUPLED (processor): zero matrix coeffs, value injected by the halo)
    // fvPatchField::assignable() per face -- may an ASSIGNMENT to the field overwrite this patch's value?
    // False for the fixedValue, mixed and transform families; inletOutlet overrides it back to TRUE
    // (fv_patch_field.cuh:57-67). Carried explicitly rather than derived from bcType, because bcType
    // resolves an inletOutlet to fixedValue on an inflow face and that is exactly the case the two
    // questions disagree on. Foam::bound's boundary half (bound.C:59) is an assignment, so it is the
    // consumer: without this the device arms clamped nothing there, and clamping everything would move
    // wall-function faces OpenFOAM leaves alone.
    DeviceBuffer<label>  assignableMask;
    DeviceBuffer<label>  wallFunctionMask;  // 1 on an epsilon/omegaWallFunction face, whose value follows the wall cell it writes
    // Foam::bound's boundary half (bound.C:59), the one state this descriptor stores. A face whose field solved below the
    // floor and whose patch takes the assignment holds the floor until that field's next evaluate, where its cell holds
    // the bounded average; every read through deviceBCValue returns it. Empty when no face holds one. See deviceBoundCap.
    mutable DeviceBuffer<label> boundCapped;
    mutable scalar boundCap = 0;
    DeviceBuffer<label>  ioMask;            // 1 if the face is inletOutlet (bcType recomputed from the flux sign)
    DeviceBuffer<label>  oioMask;           // 1 if the face is outletInlet (freestreamPressure): opposite flux switch
    // The STORED patch value of an inletOutlet / outletInlet face, and whether it is still what an evaluate
    // must return. OpenFOAM constructs both with valueFraction 0 and the file's `value` (or the cells,
    // absent one) and first runs the flux switch inside the first assembly's updateCoeffs; until then every
    // fvc::grad / interpolate reads that stored value. This arm keeps no stored patch values, so before
    // its first deviceUpdateInletOutlet an evaluate could only return what the construction-time
    // coefficients give -- fixedValue(inletValue) here, which is neither the stored value on an outflow
    // face (the owner cell) nor on an inflow one (the last refValue). Measured on gasMixing/injectorPipe
    // restarted from OpenFOAM's own iteration 5: the closure's assembled epsilon off-diagonals 1.6e-04
    // off the host with 100% of it on outlet-adjacent faces (461 outflow faces, OpenFOAM's written value
    // equal to the owner cell on every one); seeded zeroGradient instead, 8.8e-04 with 100% of it on the
    // two turbulent inlets. From rest (inletValue == internalField) nothing showed. ioFresh is cleared by
    // the first flux switch, after which the coefficients ARE the last evaluate.
    // inletOutlet ONLY, and ONLY where the builder is asked (storedIoSeed): the closure's k and
    // epsilon|omega boundaries, whose stored value the closure reconstructs at its first step (kEpsilon.cu,
    // kOmegaSST.cu) -- measured on the gasMixing restart above, CUDA 1.2e-11 of OpenFOAM after. Seeding
    // the SOLVER fields the same way went the other way on validation/restart_vs_openfoam.sh
    // (aerofoilNACA0012 restarted, T/k/omega inletOutlet on the freestream, thermo-derived T patch):
    // p 1.5e-05 -> 1.16e-03 and T 1.6e-04 -> 4.2e-03 against OpenFOAM, so U/p/he/T keep their
    // fixedValue(inletValue) construction seed. Recorded as OPEN in the manifest: which construction
    // state OpenFOAM's solver fields effectively see at a restart has not been named by a stage
    // measurement yet, and a seed that helps one gate and hurts another is not a port.
    // BRAE_IO_STORED=0 disables the seed (ioFresh all zero): the control that reproduces the
    // fixedValue(inletValue) construction state from a shipped binary, as BRAE_DILU_KE does for the
    // preconditioner. Never the default.
    DeviceBuffer<scalar> ioStored;
    // 2: the stored value under the constructor's valueFraction 1 (atmBoundaryLayerInlet*), its snGrad not zero
    DeviceBuffer<label>  ioFresh;
    DeviceBuffer<label>  mixedMask;         // 1 if the face is mixed/Robin (freestreamVelocity/Pressure, plain mixed)
    // 1 if the face's valueFraction is the freestream family's, recomputed each step (deviceUpdateMixedFreestream). A
    // plain `mixed` is in mixedMask (non-assignable, its coefficients a Robin blend) but NOT here: OpenFOAM keeps the
    // valueFraction its dictionary gave. With one mask for both, a plain mixed U or p ran as freestreamVelocity or
    // freestreamPressure, its valueFraction replaced every step: airFoil2D under simpleFoam with U a plain mixed at the
    // start's freestream valueFraction, 2.6e-05 at the first iteration and 2.3e-03 by the third (Arrhenius 5855534)
    DeviceBuffer<label>  freestreamMask;
    DeviceBuffer<label>  piovMask;          // 1 if the face is pressureInletOutletVelocity (bcType+refValue recomputed)
                                            // 2/3 fixedNormalInletOutletVelocity (3: fixTangentialInflow), 4 its fail-proof
    DeviceBuffer<label>  symMask;            // 1 if the face is slip/symmetry (per-comp vf=|n_k|, ref recomputed each step)
    // wedge (axisymmetric constraint): 1 on a wedge face, with that patch's HALF-angle rotation packed
    // per face (9 per face, row-major). The valueFraction is geometry and set once; only refValue is
    // recomputed each step, from the rotated cell velocity -- see deviceUpdateWedge.
    DeviceBuffer<label>  wedgeMask;
    DeviceBuffer<scalar> wedgeT;             // 9*n, faceT
    // THE GRADIENT FIELD'S CONSTRAINT TYPE ON A SYMMETRY PLANE. fvc::grad(U) is built with
    // extrapolatedCalculated patches, but fvPatchField::New puts a constraint patch's OWN type in their
    // place -- keyed on the MESH patch type, not on U's condition (fvPatchFieldNew.C:57-64) -- and
    // gaussGrad ends in correctBoundaryConditions, so on a `symmetry` or `symmetryPlane` patch the
    // gradient's value is the cell gradient averaged with its mirror image, (G + R G R^T)/2 with
    // R = I - 2 nn (basicSymmetryFvPatchField::evaluate). gradSymMask is 1 on those faces and gradSymN
    // the normal the mirror takes, three per face: the face's own Sf/magSf on a `symmetry`, the
    // patch's ONE area-weighted normal on a `symmetryPlane` (symmetryPlanePolyPatch.C:48-57).
    // NOT symMask: that one follows U's BC and is 1 on a `slip` wall too, where OpenFOAM's gradient
    // keeps the plain cell value.
    DeviceBuffer<label>  gradSymMask;
    DeviceBuffer<scalar> gradSymN;           // 3*n, row per face
    DeviceBuffer<label>  tpMask;             // 1 if the face is totalPressure (fixedValue-p, refValue recomputed each step)
    DeviceBuffer<scalar> valueFraction;     // per-face vf for mixed faces (deviceUpdateMixedFreestream); blends 0->1
    // fixedGradient's prescribed normal gradient, per face. ZERO for every other BC, which is what makes
    // one code path serve both: OF's fixedGradient IS zeroGradient plus a source proportional to g.
    DeviceBuffer<scalar> refGrad;
    // 1 on a fixedFluxPressure face: the SOLVER overwrites refGrad there every pressure assembly
    // (deviceConstrainPressure), exactly as constrainPressure.C hands updateSnGrad the flux-consistent
    // gradient. Empty mask = no such faces, and the kernel is skipped entirely.
    DeviceBuffer<label>  snGradMask;
    label                nSnGradFaces = 0;   // host-side count, for cheap has-any checks at call sites
    DeviceBuffer<scalar> refValue, p0, deltaCoeffs, magSf;   // p0 = totalPressure reference (constant; refValue = p0 - 0.5*neg(phi)|U|^2)
    DeviceBuffer<label>  faceCell;
};

// CONTROL BRAE_CONTROL_MIXED_VF_FREESTREAM=1: every mixed face in freestreamMask, as before -- a plain mixed U or p takes
// the freestream family's valueFraction every step
inline bool controlMixedValueFractionFreestream()
{
    static const bool on = std::getenv("BRAE_CONTROL_MIXED_VF_FREESTREAM") != nullptr;
    return on;
}

// THE BOUNDARY ARRAYS NOTHING WRITES AFTER THE BUILD, UPLOADED ONCE BY CONTENT (a memory prototype, opt-in by the caller
// handing one to the builders below): an array with the bytes of one uploaded or adopted through the same share before it
// is not allocated but made a view of that one's block (DeviceBuffer::borrow). Only faceCell, deltaCoeffs, magSf, the
// face-type masks and the vector builder's wedge and mirror geometry go through it: every kernel reads them through a
// const pointer, and the only writer, a moving mesh's geometry refresh (copyFrom), throws on a view. The type, the
// inletOutlet state, refValue, valueFraction, refGrad and p0 are written per step and are always the field's own. The
// first upload of each content owns its block: the caller keeps every owner, unwritten, as long as the boundaries built
// through the share (the share itself may go first; it holds views only). A content is found by its hash and confirmed
// byte for byte against the owner's device copy, so a -0.0 is never a 0.0.
class DeviceUploadShare
{
public:
    // the name of the next boundary built through the share, which its views carry
    void field(
        const std::string& name)
    {
        field_ = name;
        ownState_ = false;
    }
    // ...whose state arrays an updater writes that the builder's reading of the face types does not see: each its own
    void ownState()
    {
        ownState_ = true;
    }
    // an array already on the device, as the owner a later upload with its bytes views
    void adopt(
        const DeviceBuffer<label>& owner,
        const std::string& as)
    {
        if (owner.size()) labels_.push_back({hashOf(owner.host()), DeviceBuffer<label>::borrow(owner, keep(as)), as});
    }
    void upload(
        DeviceBuffer<label>& dst,
        const std::vector<label>& h,
        const char* member)
    {
        put(labels_, dst, h, member);
    }
    void upload(
        DeviceBuffer<scalar>& dst,
        const std::vector<scalar>& h,
        const char* member)
    {
        put(scalars_, dst, h, member);
    }
    std::size_t shared() const { return shared_; }
    std::size_t sharedBytes() const { return sharedBytes_; }
    // THE PER-FIELD STATE ARRAYS ON A BLOCK OF ZEROS (a second memory prototype, opt-in by the caller handing the share one):
    // `zero` is a block of zeros as long as every boundary built through the share, which the caller owns, never writes and
    // keeps as long as them. A state array (p0, refGrad, valueFraction, ioStored) whose every face holds +0.0 and which no
    // updater of its field writes -- `written`, the builder's reading of the field's face types -- is then a view of it, not
    // an allocation; any other state array is the field's own, as before. A kernel that wrote a view anyway would write every
    // field's array at once, so the caller checks the block still holds zeros at every step's end and refuses by name if not
    void zeroState(
        const DeviceBuffer<scalar>& zero)
    {
        zero_ = DeviceBuffer<scalar>::borrow(zero, "the zero state block");
    }
    void state(
        DeviceBuffer<scalar>& dst,
        const std::vector<scalar>& h,
        bool written,
        const std::string& member)
    {
        if (!written && !ownState_ && zero_.size() != 0 && h.size() == zero_.size() && allPositiveZero(h))
        {
            dst = DeviceBuffer<scalar>::borrow(zero_, keep(field_ + "." + member + " (a view of the zero state block)"));
            zeroShared_ += 1;
            zeroSharedBytes_ += h.size() * sizeof(scalar);
            return;
        }
        dst.copyFrom(h);
    }
    std::size_t zeroShared() const { return zeroShared_; }
    std::size_t zeroSharedBytes() const { return zeroSharedBytes_; }

private:
    template <typename T>
    struct Entry
    {
        std::uint64_t hash;
        DeviceBuffer<T> view;
        std::string name;
    };
    // FNV-1a over 8-byte words, then the tail bytes. Only a filter: put() confirms every match byte for byte. Byte by byte
    // it took ~6 s of a 10M-cell aerofoil's start-up, whose empty patches hold 20M faces
    template <typename T>
    static std::uint64_t hashOf(
        const std::vector<T>& h)
    {
        std::uint64_t x = 1469598103934665603ULL;
        const unsigned char* b = reinterpret_cast<const unsigned char*>(h.data());
        const std::size_t n = h.size() * sizeof(T);
        const std::size_t words = n / sizeof(std::uint64_t);
        for (std::size_t i = 0; i < words; ++i)
        {
            std::uint64_t w;
            std::memcpy(&w, b + i * sizeof(std::uint64_t), sizeof(w));
            x ^= w;
            x *= 1099511628211ULL;
        }
        for (std::size_t i = words * sizeof(std::uint64_t); i < n; ++i)
        {
            x ^= b[i];
            x *= 1099511628211ULL;
        }
        return x;
    }
    // a view's name outlives the share and the view: kept for the process
    static const char* keep(
        const std::string& s)
    {
        static std::list<std::string> names;
        names.push_back(s);
        return names.back().c_str();
    }
    template <typename T>
    void put(
        std::vector<Entry<T>>& entries,
        DeviceBuffer<T>& dst,
        const std::vector<T>& h,
        const char* member)
    {
        const std::string as = field_ + "." + member;
        const std::uint64_t k = hashOf(h);
        // CONTROL BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE=1: an array views the first of its length, whatever its bytes
        static const bool bySize = std::getenv("BRAE_CONTROL_UPLOAD_SHARE_BY_SIZE") != nullptr;
        for (const Entry<T>& e : entries)
        {
            if (h.empty() || e.view.size() != h.size()) continue;
            if (!bySize && e.hash != k) continue;
            const std::vector<T> d = e.view.host();
            if (!bySize && std::memcmp(d.data(), h.data(), h.size() * sizeof(T)) != 0) continue;
            dst = DeviceBuffer<T>::borrow(e.view, keep(as + " (a view of " + e.name + ")"));
            shared_ += 1;
            sharedBytes_ += h.size() * sizeof(T);
            return;
        }
        dst.copyFrom(h);
        if (!h.empty()) entries.push_back({k, DeviceBuffer<T>::borrow(dst, keep(as)), as});
    }

    // +0.0 on every face, bit for bit (a -0.0 is not one)
    static bool allPositiveZero(
        const std::vector<scalar>& h)
    {
        const scalar z = 0.0;
        for (const scalar& v : h)
        {
            if (std::memcmp(&v, &z, sizeof(scalar)) != 0) return false;
        }
        return true;
    }

    std::string field_;
    std::vector<Entry<label>> labels_;
    std::vector<Entry<scalar>> scalars_;
    std::size_t shared_ = 0;
    std::size_t sharedBytes_ = 0;
    DeviceBuffer<scalar> zero_;
    bool ownState_ = false;
    std::size_t zeroShared_ = 0;
    std::size_t zeroSharedBytes_ = 0;
};

// a host write of a boundary state array. On a view of the zero block a write that leaves its bytes as they are is
// skipped; any other write to a view stays copyFrom's refusal
inline void writeState(
    DeviceBuffer<scalar>& b,
    const std::vector<scalar>& h)
{
    if (b.borrowed() && h.size() == b.size())
    {
        const std::vector<scalar> d = b.host();
        if (std::memcmp(d.data(), h.data(), h.size() * sizeof(scalar)) == 0)
        {
            return;
        }
    }
    b.copyFrom(h);
}

// a state array from h, through the share's zero block when there is one (DeviceUploadShare::state)
inline void uploadState(
    DeviceUploadShare* share,
    DeviceBuffer<scalar>& dst,
    const std::vector<scalar>& h,
    bool written,
    const std::string& member)
{
    if (share) share->state(dst, h, written, member);
    else dst.copyFrom(h);
}

// whether any face carries the mask
inline bool anyFace(
    const std::vector<label>& mask)
{
    return std::find_if(mask.begin(), mask.end(), [](label v) { return v != 0; }) != mask.end();
}

// dst from h, through the share when there is one
template <typename T>
inline void uploadShared(
    DeviceUploadShare* share,
    DeviceBuffer<T>& dst,
    const std::vector<T>& h,
    const char* member)
{
    if (share) share->upload(dst, h, member);
    else dst.copyFrom(h);
}

inline DeviceBoundary buildDeviceBoundary(
    const GeometricField<scalar>& f,
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g,
    // Seed inletOutlet faces with the field's stored value until the first flux switch (ioStored). ON for
    // the closure fields only -- see DeviceBoundary::ioStored for the two measurements that bound it.
    bool storedIoSeed = false,
    // the arrays nothing writes after the build uploaded by content (DeviceUploadShare); null: each its own
    DeviceUploadShare* share = nullptr)
{
    std::vector<label> ty, fc, io, oio, mx, fsm, pv, sm, tp, sg, asg, iofr, wfm;
    std::vector<scalar> ref, dc, ms, vf, p0, rg, iost;   // rg = fixedGradient normal gradient (0 elsewhere)
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;                     // cyclic = internal-like (handled by appended faces)
        // A processor patch is COUPLED: it stays in the boundary gather (the explicit operators need its bval
        // slot, filled with the halo-interpolated face value by DeviceHalo::scatterBoundaryValues), but must
        // contribute NO matrix coefficients -- its coupling is the interface off-diagonal. bcCategory() is NOT
        // overridden on ProcessorFvPatchField, so it would otherwise report 0 (= zeroGradient) whose
        // valueInternalCoeffs is 1, DOUBLE-COUNTING the interface diagonal.
        const int cat = (fvp[pi].type == "processor") ? 8 : f.boundary[pi]->bcCategory();
        // The REFERENCE value, not the current one: the mixed/inletOutlet evaluators blend towards it, and
        // a restarted field carries the value OpenFOAM wrote in value() -- which is a blend, not a
        // reference. refValues() is value() for every BC that does not distinguish them.
        const std::vector<scalar> val = f.boundary[pi]->refValues();   // totalPressure: p0
        // totalPressure's initial device VALUE is the patch value -- the written `value` on a restart from
        // OpenFOAM's output, p0 on a cold start -- while its p0 buffer takes the reference (queue 20).
        const std::vector<scalar> cur = (cat == 7 || cat == 3 || cat == 4) ? f.boundary[pi]->value() : std::vector<scalar>{};
        const std::vector<scalar>* vfp = f.boundary[pi]->valueFractionPtr();   // mixed (cat 5): per-face vf seed
        const std::vector<scalar>* rgp = f.boundary[pi]->refGradPtr();         // fixedGradient: per-face g
        const label sgm = f.boundary[pi]->updateableSnGrad() ? 1 : 0;   // fixedFluxPressure
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            // Categories whose VALUE is resolved per-step but whose TYPE is a plain fixedValue: totalPressure
            // and flowRateInletVelocity(mass) map to 1 here -- pushing the category through as a device
            // bcType leaves an unknown type that no evaluator handles. inletOutlet and outletInlet START
            // AS zeroGradient (0): OpenFOAM constructs both with valueFraction 0 (inletOutletFvPatchField.C
            // and outletInletFvPatchField.C, the dictionary constructors) and the flux switch first runs
            // inside the first assembly's updateCoeffs. This arm keeps no stored patch values, so until
            // that first switch every evaluate is what these construction-time coefficients give: seeded
            // fixedValue(inletValue), a RESTARTED case saw inletValue on every inletOutlet face at its
            // first step where OpenFOAM's stored value is the last evaluate. Measured on gasMixing/
            // injectorPipe restarted from OpenFOAM's iteration 5: the closure's assembled epsilon
            // off-diagonals 1.6e-04 off the host, 100% of it on faces of outlet-adjacent cells (the
            // outlet's k/epsilon are inletOutlet, all 461 faces outflow, OpenFOAM's written value equal to
            // the owner cell on every one), while from rest (inletValue == internalField) nothing showed.
            ty.push_back((cat == 3 || cat == 4 || cat == 7 || cat == 9) ? 1 : cat);   // 5 stays mixed
            iost.push_back(((cat == 3 || cat == 4) && i < (label)cur.size()) ? cur[i] : 0.0);
            iofr.push_back((cat == 3 && storedIoSeed && ioStoredEnabled()) ? 1 : 0);
            asg.push_back(f.boundary[pi]->assignable() ? 1 : 0);
            wfm.push_back(f.boundary[pi]->isTurbulenceWallFunction() ? 1 : 0);
            io.push_back(cat == 3 ? 1 : 0);
            oio.push_back(cat == 4 ? 1 : 0);
            mx.push_back(cat == 5 ? 1 : 0);
            fsm.push_back((cat == 5 && (controlMixedValueFractionFreestream() || f.boundary[pi]->freestreamValueFraction())) ? 1 : 0);
            pv.push_back(0);
            sm.push_back(0);
            tp.push_back(cat == 7 ? 1 : 0);
            p0.push_back(cat == 7 ? val[i] : 0.0);   // totalPressure: mask + the reference p0
            vf.push_back((cat == 5 && vfp) ? (*vfp)[i] : 0.0);
            rg.push_back(rgp ? (*rgp)[i] : 0.0);
            sg.push_back(sgm);
            ref.push_back((cat == 7 && i < (label)cur.size()) ? cur[i] : val[i]);
            dc.push_back(fvp[pi].deltaCoeffs[i]);
            ms.push_back(g.magSf()[fvp[pi].start + i]);
            fc.push_back(fvp[pi].faceCells[i]);
        }
    }
    DeviceBoundary db;
    db.n = static_cast<int>(ty.size());
    db.bcType.copyFrom(ty);
    uploadShared(share, db.assignableMask, asg, "assignableMask");
    uploadShared(share, db.wallFunctionMask, wfm, "wallFunctionMask");
    uploadShared(share, db.ioMask, io, "ioMask");
    uploadShared(share, db.oioMask, oio, "oioMask");
    // what writes each state array after the build: ioStored only an inletOutlet / outletInlet face's store; p0 a totalPressure
    // face's (a fan's jump through copyFrom, which refuses a view); refGrad a fixedFluxPressure face's constrainPressure;
    // valueFraction a mixed face's freestream update
    const bool ioWritten = anyFace(io) || anyFace(oio);
    const bool p0Written = anyFace(tp);
    const bool refGradWritten = anyFace(sg);
    const bool vfWritten = anyFace(mx) || anyFace(fsm);
    uploadState(share, db.ioStored, iost, ioWritten, "ioStored");
    db.ioFresh.copyFrom(iofr);
    uploadShared(share, db.mixedMask, mx, "mixedMask");
    uploadShared(share, db.freestreamMask, fsm, "freestreamMask");
    uploadShared(share, db.piovMask, pv, "piovMask");
    uploadShared(share, db.symMask, sm, "symMask");
    uploadShared(share, db.tpMask, tp, "tpMask");
    uploadState(share, db.p0, p0, p0Written, "p0");
    uploadState(share, db.valueFraction, vf, vfWritten, "valueFraction");
    uploadState(share, db.refGrad, rg, refGradWritten, "refGrad");
    uploadShared(share, db.snGradMask, sg, "snGradMask");
    for (label v : sg) db.nSnGradFaces += v;
    db.refValue.copyFrom(ref);
    uploadShared(share, db.deltaCoeffs, dc, "deltaCoeffs");
    uploadShared(share, db.magSf, ms, "magSf");
    uploadShared(share, db.faceCell, fc, "faceCell");
    return db;
}

// 2 where the constructor fixes an inletOutlet face (atmBoundaryLayerInletKFvPatchScalarField.C:67-79), 1 on outletInlet,
// vf 0 (outletInletFvPatchField.C:71-84). CONTROL BRAE_CONTROL_RHO_OUTLETINLET_TURB_START_SEEDED=1 leaves outletInlet out
inline void seedConstructedFixedFresh(DeviceBoundary& db, const GeometricField<scalar>& f,
                                      const std::vector<FvPatch>& fvp, bool ctorFixed = true)
{
    if (!ioStoredEnabled() || db.ioFresh.size() != static_cast<std::size_t>(db.n))
    {
        return;
    }
    static const bool oiSeeded = std::getenv("BRAE_CONTROL_RHO_OUTLETINLET_TURB_START_SEEDED") != nullptr;
    std::vector<label> fr = db.ioFresh.host();
    std::size_t off = 0;
    bool any = false;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        const int cat = fvp[pi].type == "processor" ? 8 : f.boundary[pi]->bcCategory();
        const label v = (ctorFixed && cat == 3 && f.boundary[pi]->constructedFullyFixed()) ? 2
                        : (cat == 4 && !oiSeeded) ? 1 : 0;
        for (label i = 0; i < fvp[pi].size; ++i, ++off)
        {
            if (v && off < fr.size()) fr[off] = v;
        }
        any = any || (cat == 4 && fvp[pi].size > 0);
    }
    if (off != fr.size())
    {
        throw std::runtime_error("brae: the construction state has " + std::to_string(off) + " faces for a boundary of "
                                 + std::to_string(fr.size()) + ".");
    }
    if (oiSeeded && any)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("CONTROL BRAE_CONTROL_RHO_OUTLETINLET_TURB_START_SEEDED INJECTED: outletInlet's turbulence "
                        "start is its outletValue; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
    }
    db.ioFresh.copyFrom(fr);
}

struct DeviceMesh;
// A MESH MOVE moves the patch geometry this descriptor copied at its construction: deltaCoeffs, 1/|nf & (Cf - C)|
// (fvPatch.C:156-161, basicFvGeometryScheme's patch deltaCoeffs, as fv_patch.cu forms them), and |Sf|. Formed here
// from the device mesh after its own refresh (dm.dBnd* = Cf - C, dm.Sf*, dm.magSf over [internal | boundary]), one
// kernel, no transfer. The descriptor's faces are the device mesh's boundary slots (both skip the coupled patches in
// patch order), which this asserts by count. MEASURED on interFoam RAS/floatingObject under displacementLaplacian
// (tests/interfoam_sixdof_vs_openfoam.sh): with the closure's k and epsilon descriptors left at the construction's
// geometry, the device arm's k read 4.6e-08 from OpenFOAM after one step and 2.0e-04 after ten, every differing cell
// under one of the 58 atmosphere faces that flow in (inletOutlet's fixedValue faces, whose diffusion reads deltaCoeffs).
void deviceRefreshBoundaryGeometry(
    DeviceBoundary& db,
    const DeviceMesh& dm);

// inletOutlet: recompute the effective per-face bcType from the patch flux sign (OF valueFraction = neg(phi)):
// inflow phiBnd<0 -> fixedValue(1, =inletValue), outflow phiBnd>=0 -> zeroGradient(0). Only ioMask=1 faces change.
// Call at the start of each SIMPLE step (before assembly), with the previous step's boundary flux (matches OF).
void deviceUpdateInletOutlet(DeviceBoundary& db, const DeviceBuffer<scalar>& phiBnd);
void deviceBCValue(const DeviceBoundary& db, const DeviceBuffer<scalar>& internal, DeviceBuffer<scalar>& value,
                   const int* skipIf = nullptr);   // skipIf: device flag, the launch is a no-op when set
// A wall function writes cells (updateCoeffs) with no evaluate after it: a face that stores the last evaluate keeps it, a wall
// function's own face reads the new cell. value holds the live evaluate on entry; stored is the evaluate before the write.
void deviceBCKeepStored(const DeviceBoundary& db, const DeviceBuffer<scalar>& stored, DeviceBuffer<scalar>& value);
// bound.C:59, vsf.boundaryFieldRef() = max(vsf.boundaryField(), lowerBound): bval is the patch values the solve's evaluate left,
// and a face below the floor stays AT the floor until the field's next evaluate. deviceBoundCapClear is that evaluate.
void deviceBoundCap(const DeviceBoundary& db, const DeviceBuffer<scalar>& bval, scalar floor);
void deviceBoundCapClear(const DeviceBoundary& db);
void deviceBCLaplacianCoeffs(const DeviceBoundary& db, const DeviceBuffer<scalar>& gammaCell,
                             DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC);
// variant taking gamma per BOUNDARY FACE (for nuEff with the true wall nut, not the cell value).
void deviceBCLaplacianCoeffsFace(const DeviceBoundary& db, const DeviceBuffer<scalar>& gammaFace,
                                 DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC);
void deviceBCDivCoeffs(const DeviceBoundary& db, const DeviceBuffer<scalar>& phiB,
                       DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC);
// pEqn.flux() at boundary faces = internalCoeffs*p[faceCell] - boundaryCoeffs.
void deviceMatrixFluxBoundary(const DeviceBoundary& db, const DeviceBuffer<scalar>& iC, const DeviceBuffer<scalar>& bC,
                              const DeviceBuffer<scalar>& p, DeviceBuffer<scalar>& fluxB);

// A vector field's BC is three scalar boundaries (one per component): the laplacian/div internalCoeffs are
// isotropic (component-independent), only the refValue-dependent boundaryCoeffs / value differ by component.
// So the per-component momentum boundary coeffs reuse the scalar kernels on comp[k].
struct DeviceVectorBoundary
{
    DeviceBoundary comp[3];
    int n = 0;
    DeviceBuffer<scalar> nx, ny, nz;   // nx/ny/nz = unit face normal (pressureInletOutletVelocity)
    // pressureInletOutletVelocity's refValue per boundary face, EMPTY unless a patch carries a
    // `tangentialVelocity`: OpenFOAM makes it once, tangentialVelocity - n*(n & tangentialVelocity) at
    // construction (pressureInletOutletVelocityFvPatchVectorField.C:120-126), and the inflow value is
    // directionMixed's (vf & refValue) + ((I - vf) & U_cell). Zero on every other face.
    DeviceBuffer<scalar> piovRef[3];
    // partialSlip and fixedNormalSlip (unit U12): symMask is 2 on their faces, and per face the slip fraction v, the
    // reference R and the normal speed un of TransformSlipPatchField (fv_patch_field.cuh), from which the symmetry
    // update forms the per-component descriptor (transformSlipComponents below). EMPTY unless a patch carries one, so
    // a symmetry face's update is untouched.
    DeviceBuffer<scalar> slipFraction;
    DeviceBuffer<scalar> slipRef[3];
    DeviceBuffer<scalar> slipNormalSpeed;
};

// The per-component mixed descriptor of a partialSlip or fixedNormalSlip face from its cell velocity U_c: the value
// (1 - v)*((I - nn) & U_c) + v*R + n*un (partialSlipFvPatchField.C:160-184, fixedNormalSlipFvPatchField.C:148-168) and
// its transform diagonal vf_k = v + (1 - v)|n_k| (:187-197, :171-178), with ref_k the reference the device's mixed blend
// vf_k*ref_k + (1 - vf_k)*U_c,k needs to give that value. The blend's coefficients are then OpenFOAM's
// transformFvPatchField ones: 1 - vf_k, value_k - (1 - vf_k) U_c,k, -deltaCoeffs*vf_k. A component with vf_k = 0 is
// the cell's (the value is then U_c,k exactly). The builder and the symmetry update both call it.
BRAE_HD inline void transformSlipComponents(
    scalar nx,
    scalar ny,
    scalar nz,
    scalar ux,
    scalar uy,
    scalar uz,
    scalar v,
    scalar rx,
    scalar ry,
    scalar rz,
    scalar un,
    scalar* vf,
    scalar* ref,
    scalar* value)
{
    const scalar nU = nx*ux + ny*uy + nz*uz;
    const scalar n[3] = {nx, ny, nz};
    const scalar u[3] = {ux, uy, uz};
    const scalar r[3] = {rx, ry, rz};
    for (int k = 0; k < 3; ++k)
    {
        const scalar t = u[k] - n[k]*nU;
        const scalar val = (scalar(1) - v)*t + v*r[k] + n[k]*un;
        const scalar f = v + (scalar(1) - v)*fabs(n[k]);
        vf[k] = f;
        ref[k] = f > scalar(0) ? (val - (scalar(1) - f)*u[k])/f : u[k];
        value[k] = val;
    }
}

// inletOutlet on a vector field: same patch flux for all 3 components -> update each component's bcType.
inline void deviceUpdateInletOutlet(DeviceVectorBoundary& db, const DeviceBuffer<scalar>& phiBnd)
{
    for (int k = 0; k < 3; ++k)
        deviceUpdateInletOutlet(db.comp[k], phiBnd);
}

// mixed (Robin) freestreamVelocity/Pressure updateCoeffs: recompute per-face vf from the flow angle. The normal
// flux U.n = phi_b/|Sf| is exact (lagged like OF + the inletOutlet switch); |U| is the local adjacent-cell speed.
// Writes vf to the 3 U components (velocity sign 0.5-0.5c) and to p (pressure sign 0.5+0.5c); non-mixed faces
// untouched. Call at the start of each step (before assembly), after the io switch.
// `which`: 1 = the velocity patches only, 2 = the pressure patches only, 3 = both. OpenFOAM rebuilds
// freestreamVelocity's valueFraction at every evaluate on U (the momentum assembly and the velocity
// correction's correctBoundaryConditions) and freestreamPressure's inside the pressure fvMatrix
// constructor and under the limiter, so the two move at different points of the iteration; the
// incompressible driver keeps rebuilding both together (3).
void deviceUpdateMixedFreestream(DeviceVectorBoundary& dbU, DeviceBoundary& dbP, const DeviceBuffer<scalar>& phiBnd,
                                 const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                                 const DeviceBuffer<scalar>& Uz,
                                 const DeviceBuffer<scalar>* rhoBnd = nullptr,   // compressible: rho at boundary faces
                                 int which = 3,
                                 // OF's `Up` is the patch field's OWN STORED value -- `const Field<vector>& Up = *this`
                                 // (freestreamVelocityFvPatchVectorField.C) -- i.e. what the last evaluate left, NOT a
                                 // re-evaluation against the cells as they stand now. Pass the stored patch velocity
                                 // (the rhoSimpleFoam mirror carries it as f.UxBnd/UyBnd/UzBnd, refreshed exactly where
                                 // the host reference calls U.evaluateBoundary) and this uses it. Null keeps the old
                                 // reconstruction, which is the same number only while the cells have not moved since.
                                 const DeviceBuffer<scalar>* UbX = nullptr,
                                 const DeviceBuffer<scalar>* UbY = nullptr,
                                 const DeviceBuffer<scalar>* UbZ = nullptr);
// constrainHbyA at mixed velocity faces: OF resets phiHbyA_b = U_b.Sf at fixesValue patches (mixed fixesValue=true).
// cf's HbyA boundary value uses HbyA_cell in the (1-vf) part; at mixed faces replace hb[k] with the boundary value
// of U itself (U_b = (1-vf) U_cell + vf U_freestream) so the boundary flux uses U_b, not HbyA_b. Non-mixed faces
// untouched (pure fixedValue already = U_b; zeroGradient is not fixesValue).
// U's patch values as OpenFOAM's fvc::grad(U) reads them at a momentum assembly, for a driver that keeps the
// freestream faces' STORED value (UbStored, the last evaluate's) apart from the valueFraction the assembly has
// just rebuilt: ub[k] arrives holding deviceBCValue's evaluation and leaves with the freestream velocity faces
// (comp[0].mixedMask) replaced by UbStored[k]. Every other face is untouched.
void deviceStoredFreestreamValues(const DeviceVectorBoundary& dbU,
                                  const DeviceBuffer<scalar>* const* UbStored,
                                  DeviceBuffer<scalar>* ub);
// advectiveFvPatchField::updateCoeffs on the faces of `mask` (U's advective patches): refValue and valueFraction from
// the old-time patch values (Uold, and Uold2 under backward), the boundary flux and deltaT; lInf and fieldInf per face.
// A face whose mask is 2 is acousticWaveTransmissive's, its speed cSpeed's (the constant advectiveSpeed) where every
// other face takes phi_b/|Sf|. See advectiveUpdateKernel.
void deviceUpdateAdvective(DeviceVectorBoundary& dbU,
                           const DeviceBuffer<label>& mask,
                           const DeviceBuffer<scalar>& cSpeed,
                           const DeviceBuffer<scalar>& phiBnd,
                           const DeviceBuffer<scalar>* const* Uold,
                           const DeviceBuffer<scalar>* const* Uold2,
                           scalar deltaT,
                           bool backward,
                           const DeviceBuffer<scalar>& lInf,
                           const DeviceBuffer<scalar>* const* fieldInf);
// pressurePermeableAlphaInletOutletVelocityFvPatchVectorField::updateCoeffs with alpha `none`, on the faces of `mask`
// (.C:127-176): refValue = (phi/magSf)*n, or (phi/(rho_b*magSf))*n for a mass flux (rhoBnd non-null), and valueFraction
// neg(phi) on every component. nx/ny/nz: the faces' unit normals on the boundary layout.
void deviceUpdatePermeableAlphaPiov(DeviceVectorBoundary& dbU,
                                    const DeviceBuffer<label>& mask,
                                    const DeviceBuffer<scalar>& nx,
                                    const DeviceBuffer<scalar>& ny,
                                    const DeviceBuffer<scalar>& nz,
                                    const DeviceBuffer<scalar>& phiBnd,
                                    const DeviceBuffer<scalar>* rhoBnd);
// pressureInletOutletParSlipVelocityFvPatchVectorField::updateCoeffs on the faces where mask is 2 (.C:117-156): refValue
// the cell's tangential velocity plus n*phi/magSf (n*phi/(rho_b*magSf) for a mass flux, rhoBnd non-null), valueFraction
// neg(phi). cells: U's three components gathered onto the boundary layout (deviceGatherPatchInternal) as they stand at
// the call; null leaves the tangential part out (the fail-proof's form).
void deviceUpdateParSlipPiov(DeviceVectorBoundary& dbU,
                             const DeviceBuffer<label>& mask,
                             const DeviceBuffer<scalar>& nx,
                             const DeviceBuffer<scalar>& ny,
                             const DeviceBuffer<scalar>& nz,
                             const DeviceBuffer<scalar>& phiBnd,
                             const DeviceBuffer<scalar>* rhoBnd,
                             const DeviceBuffer<scalar>* cells);
// The pressure-driven velocity inlets' updateCoeffs (PressureFluxVelocityPatchField), on the faces whose kind is not 0
// (PressureFluxKind): refValue (n*phi)/magSf, or (inletDir*phi)/((n & inletDir)*magSf) for the directed pair, the
// denominator times rho_b for a mass flux (rhoBnd non-null); valueFraction 1, or neg(phi) for the inlet-outlet pair;
// then, on each run of faces uniformStart/uniformCount (pressureInletUniformVelocity's patches), nf*gSum(Sf & ref)/
// gSum(magSf) summed in face order. n, dir: unit normals and inletDirection on the boundary layout.
void deviceUpdatePressureFluxVelocity(DeviceVectorBoundary& dbU,
                                      const DeviceBuffer<label>& kind,
                                      const DeviceBuffer<scalar> (&n)[3],
                                      const DeviceBuffer<scalar> (&dir)[3],
                                      const DeviceBuffer<scalar>& phiBnd,
                                      const DeviceBuffer<scalar>* rhoBnd,
                                      const DeviceBuffer<label>& uniformStart,
                                      const DeviceBuffer<label>& uniformCount);

// The flow-rate outlets and flowRateInletVelocity's extrapolated profile (ScaledProfileVelocityPatchField), one entry a
// patch: start/count its run of uncoupled boundary faces, sign +1 (outflow clipped) or -1 (inflow), rate, mass (rho_b
// weighting: rhoBnd's patch values where non-null, else rhoFallback), and for a matched outlet inStart/inCount its inlet's
// run (-1: the patch's own rate), whose rate -gSum(rho_in*(Sf & U_in)) is read off refValue there. n the faces' unit
// normals; Ux/Uy/Uz the cells. Writes refValue on the patches' faces; the matched ones go after the others.
void deviceUpdateScaledProfileVelocity(DeviceVectorBoundary& dbU,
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
                                       const DeviceBuffer<scalar>* rhoBnd);

// stored[k] = refValue on the faces where mask is nonzero: a fixedValue condition carried as a mixed one with valueFraction
// 1, whose updateCoeffs (operator==) moves the stored value the momentum assembly's fvc::grad(U) reads
void deviceStoreRefValues(const DeviceVectorBoundary& dbU,
                          const DeviceBuffer<label>& mask,
                          DeviceBuffer<scalar> (&stored)[3]);

// refValue[k] = a[k] + b[k]/rho on the faces where mask is nonzero (swirlFlowRateInletVelocity under a mass flux)
void deviceSetRefValuesOverRho(DeviceVectorBoundary& dbU,
                               const DeviceBuffer<label>& mask,
                               const DeviceBuffer<scalar> (&a)[3],
                               const DeviceBuffer<scalar> (&b)[3],
                               const DeviceBuffer<scalar>& rho);
// ub = stored on the faces of mask, unchanged elsewhere
void deviceStoredMaskedValues(const DeviceBuffer<label>& mask,
                              const DeviceBuffer<scalar>* const* stored,
                              DeviceBuffer<scalar>* ub);
// ...and U's inletOutlet faces the same way (comp[0].ioMask replaced by UbIo): OpenFOAM's fvc::grad(U) inside the
// momentum assembly reads the value the last evaluate left -- the file's at the first assembly after a read -- while
// the assembly's updateCoeffs has already switched the valueFraction that a re-derivation would blend with
void deviceStoredInletOutletValues(const DeviceVectorBoundary& dbU,
                                   const DeviceBuffer<scalar>* const* UbIo,
                                   DeviceBuffer<scalar>* ub);
// ...and p's: pb arrives holding deviceBCValue's evaluation and leaves with the freestream pressure faces
// (dbP.mixedMask) replaced by pbStored -- what the last evaluate, and p.relax() after it, left there.
void deviceStoredFreestreamValues(const DeviceBoundary& dbP,
                                  const DeviceBuffer<scalar>& pbStored,
                                  DeviceBuffer<scalar>& pb);
void deviceConstrainMixedHbyA(const DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& Ux,
                              const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                              DeviceBuffer<scalar>& hbx, DeviceBuffer<scalar>& hby, DeviceBuffer<scalar>& hbz);
// The OTHER half of constrainHbyA: the patches OF deliberately does NOT constrain. OF's rule is
// `!U.boundaryField()[patchi].assignable()`, and inletOutlet overrides assignable() back to TRUE
// (inletOutletFvPatchField.H:164) even though its mixed base returns false -- so HbyA keeps the value it
// was born with, the extrapolatedCalculated boundary of rAU*UEqn.H(), i.e. the ADJACENT CELL value.
// Evaluating HbyA through U's inletOutlet descriptor instead pins phiHbyA_b to the CLAMPED inlet
// velocity, which on a backflow face is zero: a different pressure equation, not a different rounding.
// `ext` is HbyA evaluated with a zero-gradient boundary; io faces take it, everything else is untouched.
void deviceExtrapolateIOHbyA(const DeviceVectorBoundary& dbU,
                             const DeviceBuffer<scalar>& extx, const DeviceBuffer<scalar>& exty,
                             const DeviceBuffer<scalar>& extz,
                             DeviceBuffer<scalar>& hbx, DeviceBuffer<scalar>& hby, DeviceBuffer<scalar>& hbz);
// pressureInletOutletVelocity is assignable too (pressureInletOutletVelocityFvPatchVectorField.H:162), so OpenFOAM's
// constrainHbyA leaves its faces alone and HbyA_b is the extrapolatedCalculated value rAU*UEqn.H() was born with, the
// adjacent cell's. `cell` is HbyA's cell value gathered onto every boundary face; piov faces take it, the rest are untouched.
void deviceSelectPiovHbyA(
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& cellx,
    const DeviceBuffer<scalar>& celly,
    const DeviceBuffer<scalar>& cellz,
    DeviceBuffer<scalar>& hbx,
    DeviceBuffer<scalar>& hby,
    DeviceBuffer<scalar>& hbz);
// constrainHbyA at slip/symmetry faces: HbyA_b = HbyA_c - n(n.HbyA_c) so the wall flux is exactly 0 (no penetration).
void deviceConstrainSymmetryHbyA(const DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& Hx,
                                 const DeviceBuffer<scalar>& Hy, const DeviceBuffer<scalar>& Hz,
                                 DeviceBuffer<scalar>& hbx, DeviceBuffer<scalar>& hby, DeviceBuffer<scalar>& hbz);

// pressureInletOutletVelocity updateCoeffs (directionMixed, valueFraction = neg(phi)*(I - n n)): per piov face by the
// boundary flux sign, set each component's bcType, valueFraction and refValue. Outflow (phi>=0) -> zeroGradient;
// inflow (phi<0) -> the mixed (cat 5) form of OpenFOAM's transform coefficients, vf_k = sqrt(1 - n_k^2) with the
// refValue chosen so the blend is n*(n.U_cell) -- see piovUpdateKernel. Call wherever OpenFOAM reaches an
// updateCoeffs or an evaluate on U (the momentum assembly, after its solve, after the velocity correction), with
// the flux registered at that moment and the cell velocity as it stands.
// `directionMixed` selects that form; false keeps the kernel's earlier typing (every inflow component
// fixedValue at n*(n.U_cell)) for the frozen incompressible driver, which reads 1.1459e-04 against
// OpenFOAM on validation/piov with it and 1.4911e-03 with the directionMixed form (bisected 2026-09-03).
void deviceUpdatePressureInletOutletVelocity(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& phiBnd,
                                             const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                                             const DeviceBuffer<scalar>& Uz, bool directionMixed = false);

// slip/symmetry updateCoeffs (OF basicSymmetry, GENERAL non-axis-aligned): reuses the mixed (cat 5) kernels with a
// PER-COMPONENT valueFraction vf_k = |n_k| and ref_k = U_c[k] - sign(n_k)*(n.U_c). Then valueIC_k = 1-|n_k|,
// gradIC_k = -dc*|n_k|, value = U_c - n(n.U_c), identical to OF's snGradTransformDiag=(|nx|,|ny|,|nz|) coeffs. Call
// each step before assembly with the previous step's cell velocity (the cross-component n.U is lagged, as in a
// segregated solve). Reduces bit-exactly to fixedValue-0(normal)+zeroGradient(tangential) for an axis-aligned plane.
// wedge updateCoeffs (OF wedgeFvPatchField<vector>): per wedge face, ref_k is chosen so that the mixed
// blend d_k*ref_k + (1 - d_k)*U_c[k] reproduces OF's value transform(faceT, U_cell)[k], with the
// valueFraction d_k = 0.5*(1 - cellT_kk) already stored. That makes the IMPLICIT coefficients
// (1 - d_k and -deltaCoeffs*d_k) identical to OF's valueInternalCoeffs/gradientInternalCoeffs, and puts
// the cross-component rotation where it belongs: in the explicit value.
void deviceUpdateWedge(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                       const DeviceBuffer<scalar>& Uz);
// b = faceT & f_cell on the wedge faces (other faces untouched) -- for evaluating a field that is NOT the
// one the wedge refValue was built from, i.e. HbyA. See wedgeFaceValueKernel.
void deviceWedgeFaceValue(const DeviceVectorBoundary& dbU,
                          const DeviceBuffer<scalar>& fx, const DeviceBuffer<scalar>& fy,
                          const DeviceBuffer<scalar>& fz,
                          DeviceBuffer<scalar>& bx, DeviceBuffer<scalar>& by, DeviceBuffer<scalar>& bz);
// A laplacian's boundaryCoeffs on the WEDGE faces, component k, overwritten with OpenFOAM's own
// -gamma*magSf*gradientBoundaryCoeffs -- which the mixed slot's single refValue cannot carry, because it
// is spent reproducing the wedge's VALUE (faceT) and OpenFOAM's gradient coefficient takes cellT and
// half the deltaCoeffs. Call it right after deviceBCLaplacianCoeffsFace on the same bC, with the field
// the coefficients are for. A mesh with no wedge returns at once.
void deviceWedgeLaplacianBC(const DeviceVectorBoundary& dbU, int k, const DeviceBuffer<scalar>& gammaFace,
                            const DeviceBuffer<scalar>& fx, const DeviceBuffer<scalar>& fy,
                            const DeviceBuffer<scalar>& fz, DeviceBuffer<scalar>& bC);
void deviceUpdateSymmetry(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy,
                          const DeviceBuffer<scalar>& Uz);
// OF correctUphiBCs: overwrite phiB on the faces where `adjustable` is 0 (i.e. U fixesValue) with phiFixed.
void deviceSelectFixedFlux(const DeviceBuffer<label>& adjustable, const DeviceBuffer<scalar>& phiFixed,
                           DeviceBuffer<scalar>& phiB);

// totalPressure updateCoeffs (OF totalPressureFvPatchScalarField, incompressible rho=none/psi=none): per face
// refValue = p0 - 0.5*neg(phi_b)*magSqr(U_b)  (inflow phi<0 -> p0 - dynamic head; outflow -> p0). bcType stays
// fixedValue(1). Call each step AFTER the U-boundary updates, with the boundary U (deviceBCValue of current U) + flux.
// flowRateInletVelocity (massFlowRate): set U_b = avgU*n on the masked patch faces. See the .cu.
// turbulentIntensityKineticEnergyInlet / turbulentMixingLength{DissipationRate,Frequency}Inlet.
// OF re-evaluates both every updateCoeffs; these refresh the boundary refValue in place from the CURRENT
// boundary U (for k) and the CURRENT boundary k (for epsilon|omega). mask: k side 1 = active;
// second side 1 = epsilon, 2 = omega.
void deviceUpdateTurbulentInletK(const DeviceVectorBoundary& dbU, const DeviceBuffer<label>& mask,
                                 const DeviceBuffer<scalar>& intensity, DeviceBoundary& dbK);
// cmuFace: each face's own Cmu for the dissipation inlet (TurbulentInletMasks::mlCmu); null -> Cmu on every face
void deviceUpdateTurbulentInletSecond(const DeviceBoundary& dbK, const DeviceBuffer<label>& mask,
                                      const DeviceBuffer<scalar>& len, scalar Cmu, DeviceBoundary& dbSecond,
                                      const DeviceBuffer<scalar>* cmuFace = nullptr);
// The same two from the PATCH VALUES OpenFOAM reads, `Up` and `kp` (lookupPatchField: what the field's last
// evaluate left), one value per boundary face. The two above read the refValue arrays instead, which is the
// patch value only on a face that is fixedValue: on a pressureInletOutletVelocity inlet U's refValue holds
// the tangential velocity, zero, and k's refValue there is the inflow formula, not k's last value.
void deviceUpdateTurbulentInletK(const DeviceBuffer<scalar>& Ubx, const DeviceBuffer<scalar>& Uby,
                                 const DeviceBuffer<scalar>& Ubz, const DeviceBuffer<label>& mask,
                                 const DeviceBuffer<scalar>& intensity, DeviceBoundary& dbK);
void deviceUpdateTurbulentInletSecond(const DeviceBuffer<scalar>& kb, const DeviceBuffer<label>& mask,
                                      const DeviceBuffer<scalar>& len, scalar Cmu, DeviceBoundary& dbSecond,
                                      const DeviceBuffer<scalar>* cmuFace = nullptr);
// BRAE_CONTROL_TURB_INLET_REFVALUE=1: the refValue form above where a caller has the patch values, as before (the
// simpleFoam path, tests/pimple_tjunction_boundary_vs_openfoam.sh; the device kEpsilon and kOmegaSST closures,
// tests/interfoam_write/turb_inlet/)
inline bool turbInletRefValueControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_TURB_INLET_REFVALUE") != nullptr;
    return on;
}

// The last three are the caller's STORED boundary-value arrays, written on the masked faces alongside
// the refValue. OpenFOAM's flowRateInletVelocity assigns its patch VALUE inside updateCoeffs
// (flowRateInletVelocityFvPatchVectorField.C:194-196, operator==(avgU*n)), so a caller that keeps its
// own U boundary arrays and assembles against them must be given the new value here -- refreshing only
// the refValue left rhoTI's momentum assembly differentiating against 0/U's seed (50) where OpenFOAM
// had 50.687834607787899, worth U 8.9e-06 at iteration 1. Null where the caller re-derives from dbU.
void deviceUpdateFlowRateInlet(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& maskMagSf, scalar avgU,
                               const DeviceBuffer<scalar>& nx, const DeviceBuffer<scalar>& ny,
                               const DeviceBuffer<scalar>& nz,
                               DeviceBuffer<scalar>* UxBnd = nullptr,
                               DeviceBuffer<scalar>* UyBnd = nullptr,
                               DeviceBuffer<scalar>* UzBnd = nullptr);
// FP-9: the same update with the reduction kept on the DEVICE -- gSum(rho*magSf) into a device scalar,
// avgU formed there, and the patch kernel reading it. The host-scalar form above costs a blocking copy
// per inlet patch per iteration (measured: one 463 us gap on squareBend, the GPU idle across it).
void deviceUpdateFlowRateInletDev(DeviceVectorBoundary& dbU, const DeviceBuffer<scalar>& maskMagSf,
                                  scalar mdot, bool isMass, const DeviceBuffer<scalar>& rhoBnd,
                                  const DeviceBuffer<scalar>& nx, const DeviceBuffer<scalar>& ny,
                                  const DeviceBuffer<scalar>& nz,
                                  DeviceBuffer<scalar>* UxBnd = nullptr,
                                  DeviceBuffer<scalar>* UyBnd = nullptr,
                                  DeviceBuffer<scalar>* UzBnd = nullptr);

// patchInternalField for every boundary face (out[i] = cellField[faceCell[i]]), for BCs whose value is a
// patch-wide functional of the adjacent cells -- fixedMean is one.
void deviceGatherPatchInternal(const DeviceBoundary& db, const DeviceBuffer<scalar>& cellField,
                               DeviceBuffer<scalar>& out);

// Compressible inflow/outflow boundaries (rhoCentralFoam's nozzle boundaries, milestone H), each on a list of the
// boundary's faces (flat indices into db) with its own per-face reference and gamma. They write those faces' refValue
// (and, for the advective one, valueFraction), which deviceBCValue then evaluates as a fixedValue (bcType 1) or mixed
// (bcType 5) face. Every product OpenFOAM's field algebra stores before it is used is rounded alone.
//   totalPressureFvPatchScalarField::updateCoeffs, the psi (isentropic, high-speed) branch, totalPressure...C:
//     gamma > 1:  p_b = p0/pow(1 + 0.5*psi_b*gM1ByG*neg(phi_b)*magSqr(U_b), 1/gM1ByG),  gM1ByG = (gamma - 1)/gamma
//     else:       p_b = p0/(1 + 0.5*psi_b*neg(phi_b)*magSqr(U_b))
//   totalTemperatureFvPatchScalarField::updateCoeffs:  T_b = T0/(1 + 0.5*psi_b*gM1ByG*neg(phi_b)*magSqr(U_b))
//   waveTransmissiveFvPatchField / advectiveFvPatchField::updateCoeffs with Euler (or CrankNicolson):
//     w = max(phi_b[/rho_b]/magSf + sqrt(gamma/psi_b), 0), alpha = w*deltaT*deltaCoeffs;
//     lInf > 0: k = w*deltaT/lInf, refValue = (f_b,old + k*fieldInf)/(1 + k), valueFraction = (1 + k)/(1 + alpha + k)
//     else:     refValue = f_b,old, valueFraction = 1/(1 + alpha)        (refGrad 0: advective's constructor)
//   phiIsMass: phi is a mass flux (dimMass/dimTime), divided by rho_b first, as waveTransmissive's advectionSpeed does.
void deviceUpdateTotalPressurePsi(DeviceBoundary& db, const DeviceBuffer<label>& faces, const DeviceBuffer<scalar>& p0,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<scalar>& phiB,
                                  const DeviceBuffer<scalar>& Uxb, const DeviceBuffer<scalar>& Uyb,
                                  const DeviceBuffer<scalar>& Uzb, const DeviceBuffer<scalar>& psiB);
void deviceUpdateTotalTemperature(DeviceBoundary& db, const DeviceBuffer<label>& faces, const DeviceBuffer<scalar>& T0,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<scalar>& phiB,
                                  const DeviceBuffer<scalar>& Uxb, const DeviceBuffer<scalar>& Uyb,
                                  const DeviceBuffer<scalar>& Uzb, const DeviceBuffer<scalar>& psiB);
//   ...and the whole advective family on the same faces, each face's speed by its kind (0 waveTransmissive, 1 advective:
//   phi_b/(rho_b*|Sf|), 2 acousticWaveTransmissive: its constant `speed`); zeroGradient: valueFraction 0 (a control).
void deviceUpdateWaveTransmissive(DeviceBoundary& db, const DeviceBuffer<label>& faces,
                                  const DeviceBuffer<scalar>& fieldInf, const DeviceBuffer<scalar>& lInf,
                                  const DeviceBuffer<scalar>& gamma, const DeviceBuffer<label>& kind,
                                  const DeviceBuffer<scalar>& speed, const DeviceBuffer<scalar>& fOldB,
                                  const DeviceBuffer<scalar>& phiB, const DeviceBuffer<scalar>& rhoB,
                                  const DeviceBuffer<scalar>& psiB, scalar deltaT, bool phiIsMass, bool zeroGradient);
// p.relax() on the totalPressure faces: refValue = prevIter + alpha*(refValue - prevIter) where tpMask is set; the other
// faces are left as they are. prevIter is refValue as simple.loop()/pimple.loop() stored it (storePrevIterFields).
void deviceRelaxTotalPressure(DeviceBoundary& db, const DeviceBuffer<scalar>& prevIter, scalar alpha);
void deviceUpdateTotalPressure(DeviceBoundary& db, const DeviceBuffer<scalar>& phiB, const DeviceBuffer<scalar>& Uxb,
                               const DeviceBuffer<scalar>& Uyb, const DeviceBuffer<scalar>& Uzb,
                               const DeviceBuffer<scalar>* rhoBnd = nullptr);   // compressible: rho at the face
                                                                                // (p in Pa -> 0.5*rho*|U|^2)

// THE HOST HALF of buildDeviceVectorBoundary: every per-face array the device boundary holds, from the field's
// patches as they stand. Split from the upload so a caller whose mesh does not move can refresh only the arrays
// that move (refreshDeviceVectorBoundaryState) from the same arithmetic.
struct DeviceVectorBoundaryHost
{
    std::vector<label> ty[3], fc, io, oio, mx, fsm, pv, sm, wdg, iofr, gsm;
    std::vector<scalar> dc, ms, ref[3], vf[3], nrm[3], rg[3], wdgT, iost[3], gsn;   // rg = fixedGradient, per component
    // pressureInletOutletVelocity's refValue per face (DeviceVectorBoundary::piovRef)
    std::vector<scalar> prv[3];
    bool anyPiovRef = false;
    // partialSlip / fixedNormalSlip per face (DeviceVectorBoundary::slipFraction, slipRef, slipNormalSpeed)
    std::vector<scalar> sfr, sun, sref[3];
    bool anySlipTransform = false;
};

inline DeviceVectorBoundaryHost deviceVectorBoundaryArrays(
    const GeometricField<vector>& f,
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g,
    bool storedIoSeed,
    // the per-call STATE alone (ty, vf, ref, rg, iost, iofr): every other array is left empty -- the caller has
    // established they are the ones a full build gave (deviceVectorBoundaryShape)
    bool stateOnly = false,
    // ...and, of that state, NOTHING FOR AN `empty` PATCH: the arrays come out compact, the other patches' faces
    // in patch order (deviceNonEmptyBoundaryRanges says where each run belongs), for a caller that keeps the
    // empty faces' entries on the device itself. An empty patch's state is constant but for its refValue, which
    // is its cells' values (EmptyPatchField::evaluate).
    bool skipEmpty = false)
{
    if (skipEmpty && !stateOnly)
    {
        throw std::runtime_error("brae deviceVectorBoundaryArrays: skipEmpty is for a state-only build.");
    }
    DeviceVectorBoundaryHost h;
    std::vector<label> (&ty)[3] = h.ty;
    std::vector<label>& fc = h.fc;
    std::vector<label>& io = h.io;
    std::vector<label>& oio = h.oio;
    std::vector<label>& mx = h.mx;
    std::vector<label>& fsm = h.fsm;
    std::vector<label>& pv = h.pv;
    std::vector<label>& sm = h.sm;
    std::vector<label>& wdg = h.wdg;
    std::vector<label>& iofr = h.iofr;
    std::vector<label>& gsm = h.gsm;
    std::vector<scalar>& dc = h.dc;
    std::vector<scalar>& ms = h.ms;
    std::vector<scalar> (&ref)[3] = h.ref;
    std::vector<scalar> (&vf)[3] = h.vf;
    std::vector<scalar> (&nrm)[3] = h.nrm;
    std::vector<scalar> (&rg)[3] = h.rg;
    std::vector<scalar>& wdgT = h.wdgT;
    std::vector<scalar> (&iost)[3] = h.iost;
    std::vector<scalar>& gsn = h.gsn;
    std::vector<scalar> (&prv)[3] = h.prv;
    bool& anyPiovRef = h.anyPiovRef;
    // every array at its final size up front: twenty vectors grown a push_back at a time were most of the
    // refresh on a 2-D case, whose two `empty` patches hold as many faces as the mesh has cells
    std::size_t nAll = 0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (skipEmpty && fvp[pi].type == "empty") continue;
        if (!isCoupledInterfaceType(fvp[pi].type)) nAll += static_cast<std::size_t>(fvp[pi].size);
    }
    iofr.reserve(nAll);
    for (int k = 0; k < 3; ++k)
    {
        ty[k].reserve(nAll);
        vf[k].reserve(nAll);
        ref[k].reserve(nAll);
        rg[k].reserve(nAll);
        iost[k].reserve(nAll);
    }
    if (!stateOnly)
    {
        fc.reserve(nAll);
        io.reserve(nAll);
        oio.reserve(nAll);
        mx.reserve(nAll);
        pv.reserve(nAll);
        sm.reserve(nAll);
        wdg.reserve(nAll);
        gsm.reserve(nAll);
        dc.reserve(nAll);
        ms.reserve(nAll);
        gsn.reserve(3*nAll);
        wdgT.reserve(9*nAll);
        for (int k = 0; k < 3; ++k)
        {
            nrm[k].reserve(nAll);
            prv[k].reserve(nAll);
        }
    }
    // BRAE_CONTROL_BOUNDARY_ARRAYS_PER_FACE=1 takes the per-face loop on every patch, as before -- the identity
    // check's other arm
    static const bool perFaceAlways = std::getenv("BRAE_CONTROL_BOUNDARY_ARRAYS_PER_FACE") != nullptr;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;                     // cyclic = internal-like (handled by appended faces)
        if (skipEmpty && fvp[pi].type == "empty") continue;
        // the gradient's mirror normal, in the host reference's own arithmetic (fvc.cu, boundaryGradU):
        // Sf/magSf by DIVISION per face on a `symmetry`; sumA/mag(sumA) once per patch on a
        // `symmetryPlane`, summed in face order from zero and (0,0,0) below 1e-150
        const bool gradSym = (fvp[pi].type == "symmetry");
        const bool gradSymPlane = (fvp[pi].type == "symmetryPlane");
        vector planeN{0, 0, 0};
        if (gradSymPlane)
        {
            vector sumA{0, 0, 0};
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                sumA = sumA + g.Sf()[fvp[pi].start + i];
            }
            const scalar a = mag(sumA);
            planeN = (a > scalar(1.0e-150)) ? sumA/a : vector{0, 0, 0};
        }
        // A PLAIN PATCH -- no wedge, no symmetry, no inletOutlet stored value, no per-face valueFraction, gradient
        // or tangential reference -- has per-patch constants in every array but the geometry and refValue, and
        // those are written in bulk below; every other patch takes the per-face loops. The arrays are the same.
        const int catEarly = (fvp[pi].type == "processor") ? 8 : f.boundary[pi]->bcCategory();
        const bool plain = !perFaceAlways && !gradSym && !gradSymPlane && catEarly != 3
                        && !f.boundary[pi]->isSymmetry()
                        && !(f.boundary[pi]->wedgeFaceT() && f.boundary[pi]->wedgeCellT())
                        && f.boundary[pi]->tangentialRefPtr() == nullptr
                        && f.boundary[pi]->fixedNormalInletOutletMode() == 0
                        && f.boundary[pi]->refGradPtr() == nullptr
                        && !(catEarly == 5 && f.boundary[pi]->valueFractionPtr())
                        && dynamic_cast<const DirectionMixedPatchField*>(f.boundary[pi].get()) == nullptr;
        if (plain)
        {
            const std::size_t np = static_cast<std::size_t>(fvp[pi].size);
            const std::size_t start = static_cast<std::size_t>(fvp[pi].start);
            const std::vector<vector> val = f.boundary[pi]->refValues();
            if (!stateOnly)
            {
                gsm.insert(gsm.end(), np, 0);
                gsn.insert(gsn.end(), 3*np, planeN.x);
                fc.insert(fc.end(), fvp[pi].faceCells.begin(), fvp[pi].faceCells.begin() + fvp[pi].size);
                dc.insert(dc.end(), fvp[pi].deltaCoeffs.begin(), fvp[pi].deltaCoeffs.begin() + fvp[pi].size);
                ms.insert(ms.end(), g.magSf().begin() + fvp[pi].start,
                          g.magSf().begin() + fvp[pi].start + fvp[pi].size);
                io.insert(io.end(), np, 0);
                oio.insert(oio.end(), np, catEarly == 4 ? 1 : 0);
                mx.insert(mx.end(), np, catEarly == 5 ? 1 : 0);
                fsm.insert(fsm.end(), np,
                           (catEarly == 5 && (controlMixedValueFractionFreestream() || f.boundary[pi]->freestreamValueFraction())) ? 1 : 0);
                pv.insert(pv.end(), np, catEarly == 6 ? 1 : 0);
                sm.insert(sm.end(), np, 0);
                wdg.insert(wdg.end(), np, 0);
                const std::size_t t0 = wdgT.size();
                wdgT.resize(t0 + 9*np, scalar(0));
                for (std::size_t i = 0; i < np; ++i)
                {
                    wdgT[t0 + 9*i] = scalar(1);
                    wdgT[t0 + 9*i + 4] = scalar(1);
                    wdgT[t0 + 9*i + 8] = scalar(1);
                }
                for (int k = 0; k < 3; ++k)
                {
                    prv[k].insert(prv[k].end(), np, scalar(0));
                    nrm[k].resize(nrm[k].size() + np);
                    h.sref[k].insert(h.sref[k].end(), np, scalar(0));
                }
                h.sfr.insert(h.sfr.end(), np, scalar(0));
                h.sun.insert(h.sun.end(), np, scalar(0));
                const std::size_t n0 = nrm[0].size() - np;
                for (std::size_t i = 0; i < np; ++i)
                {
                    const vector Sf = g.Sf()[start + i];
                    const scalar mg = g.magSf()[start + i];
                    nrm[0][n0 + i] = mg > 0 ? Sf.x / mg : 0.0;
                    nrm[1][n0 + i] = mg > 0 ? Sf.y / mg : 0.0;
                    nrm[2][n0 + i] = mg > 0 ? Sf.z / mg : 0.0;
                }
            }
            iofr.insert(iofr.end(), np, 0);
            const label tyPlain = (catEarly == 4 || catEarly == 9) ? 1 : (catEarly == 6 ? 0 : catEarly);
            for (int k = 0; k < 3; ++k)
            {
                rg[k].insert(rg[k].end(), np, scalar(0));
                ty[k].insert(ty[k].end(), np, tyPlain);
                vf[k].insert(vf[k].end(), np, scalar(0));
                iost[k].insert(iost[k].end(), np, scalar(0));
                ref[k].resize(ref[k].size() + np);
            }
            const std::size_t r0 = ref[0].size() - np;
            for (std::size_t i = 0; i < np; ++i)
            {
                ref[0][r0 + i] = val[i].x;
                ref[1][r0 + i] = val[i].y;
                ref[2][r0 + i] = val[i].z;
            }
            continue;
        }
        for (label i = 0; i < fvp[pi].size && !stateOnly; ++i)
        {
            const label gf = fvp[pi].start + i;
            const vector n = gradSym ? g.Sf()[gf]/g.magSf()[gf] : planeN;
            gsm.push_back((gradSym || gradSymPlane) ? 1 : 0);
            gsn.push_back(n.x);
            gsn.push_back(n.y);
            gsn.push_back(n.z);
        }
        // A processor patch is COUPLED: it stays in the boundary gather (the explicit operators need its bval
        // slot, filled with the halo-interpolated face value by DeviceHalo::scatterBoundaryValues), but must
        // contribute NO matrix coefficients -- its coupling is the interface off-diagonal. bcCategory() is NOT
        // overridden on ProcessorFvPatchField, so it would otherwise report 0 (= zeroGradient) whose
        // valueInternalCoeffs is 1, DOUBLE-COUNTING the interface diagonal.
        const int cat = (fvp[pi].type == "processor") ? 8 : f.boundary[pi]->bcCategory();
        // pressureInletOutletVelocity with a tangentialVelocity: the refValue the host patch made from it
        // at construction goes up beside the normals, and the directionMixed kernel adds it to the inflow
        // value (deviceUpdatePressureInletOutletVelocity). The factory refuses the entry for every solver
        // that has not claimed it, so only interFoam reaches here with one.
        // fixedNormalInletOutletVelocity (piovMask 2, or 3 with fixTangentialInflow): its refValue, the normalVelocity's
        // value, in the same slot -- the kernel forms its directionMixed from it (deviceUpdatePressureInletOutletVelocity)
        const int fniovMode = f.boundary[pi]->fixedNormalInletOutletMode();
        const std::vector<vector>* piovRefHost =
            fniovMode ? f.boundary[pi]->slipReferencePtr() : f.boundary[pi]->tangentialRefPtr();
        if (piovRefHost && piovRefHost->size() != static_cast<std::size_t>(fvp[pi].size))
        {
            throw std::runtime_error(
                "brae: patch " + fvp[pi].name + " carries a `tangentialVelocity` and its refValue is not one "
                "vector per face.");
        }
        anyPiovRef = anyPiovRef || piovRefHost != nullptr;
        for (label i = 0; i < fvp[pi].size && !stateOnly; ++i)
        {
            const vector rv = piovRefHost ? (*piovRefHost)[static_cast<std::size_t>(i)] : vector{0, 0, 0};
            prv[0].push_back(rv.x);
            prv[1].push_back(rv.y);
            prv[2].push_back(rv.z);
        }
        const bool sym = f.boundary[pi]->isSymmetry();
        // partialSlip / fixedNormalSlip: a symmetry face with a fraction, a reference and a normal speed (symMask 2)
        const std::vector<scalar>* slipV = f.boundary[pi]->slipFractionPtr();
        const std::vector<vector>* slipR = f.boundary[pi]->slipReferencePtr();
        const std::vector<scalar>* slipUn = f.boundary[pi]->slipNormalSpeedPtr();
        const bool slipX = sym && slipV && slipR && slipUn;
        if (slipX && (slipV->size() != static_cast<std::size_t>(fvp[pi].size)
                      || slipR->size() != static_cast<std::size_t>(fvp[pi].size)
                      || slipUn->size() != static_cast<std::size_t>(fvp[pi].size)))
        {
            throw std::runtime_error("brae: patch " + fvp[pi].name + " carries slip data that is not one value per face.");
        }
        h.anySlipTransform = h.anySlipTransform || slipX;
        // wedge: the patch field carries the two rotation tensors; the valueFraction comes from the
        // FULL-angle one and the per-step refValue from the HALF-angle one.
        const tensor* wfT = f.boundary[pi]->wedgeFaceT();
        const tensor* wcT = f.boundary[pi]->wedgeCellT();
        const bool wedge = (wfT && wcT);
        const scalar wdgVf[3] = { wedge ? scalar(0.5)*(scalar(1) - wcT->xx) : scalar(0),
                                  wedge ? scalar(0.5)*(scalar(1) - wcT->yy) : scalar(0),
                                  wedge ? scalar(0.5)*(scalar(1) - wcT->zz) : scalar(0) };
        // The REFERENCE value, not the current one -- see the scalar builder above.
        const std::vector<vector> val = f.boundary[pi]->refValues();
        // ...and the STORED value of an inletOutlet/outletInlet face -- see DeviceBoundary::ioStored.
        const std::vector<vector> curv = (cat == 3) ? f.boundary[pi]->value() : std::vector<vector>{};
        const std::vector<scalar>* vfp = f.boundary[pi]->valueFractionPtr();   // mixed (cat 5): per-face vf seed
        // fixedGradient on a VECTOR field: the gradient is a vector, so it splits per component -- each
        // DeviceBoundary in comp[] carries its own refGrad, exactly as each carries its own refValue.
        const std::vector<vector>* rgv = f.boundary[pi]->refGradPtr();
        // directionMixed: with a diagonal valueFraction of 0s and 1s, (vf & refValue) + ((I - vf) & (pif +
        // refGrad/deltaCoeffs)) is refValue_k on a component whose vf_kk is 1 and pif_k + refGrad_k/deltaCoeffs on one
        // whose vf_kk is 0, and the transform diagonal sqrt|vf_kk| is vf_kk, so transformFvPatchField's coefficients
        // (transformFvPatchField.C:93-136) are a fixedValue's and a fixedGradient's, component by component. Any other
        // valueFraction couples the components or weighs the value by vf_kk and the matrix by sqrt(vf_kk), which one
        // mixed fraction per component cannot carry: refused by name.
        const DirectionMixedPatchField* dmix = dynamic_cast<const DirectionMixedPatchField*>(f.boundary[pi].get());
        if (dmix)
        {
            for (const symmTensor& t : dmix->directionValueFraction())
            {
                const bool diagonal = t.xy == scalar(0) && t.xz == scalar(0) && t.yz == scalar(0);
                const auto zeroOrOne = [](scalar v)
                {
                    return v == scalar(0) || v == scalar(1);
                };
                if (!diagonal || !zeroOrOne(t.xx) || !zeroOrOne(t.yy) || !zeroOrOne(t.zz))
                {
                    throw std::runtime_error(
                        "brae: patch " + fvp[pi].name + " is directionMixed with a valueFraction that is not "
                        "diagonal with entries 0 or 1; the device carries each component as a fixedValue or a "
                        "fixedGradient only, and any other fraction blends the value by vf and the matrix by "
                        "sqrt|vf_kk| (directionMixedFvPatchField.C:178-199).");
                }
            }
        }
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            if (!stateOnly)
            {
                fc.push_back(fvp[pi].faceCells[i]);
                dc.push_back(fvp[pi].deltaCoeffs[i]);
                ms.push_back(g.magSf()[fvp[pi].start + i]);
                io.push_back(cat == 3 ? 1 : 0);
                oio.push_back(cat == 4 ? 1 : 0);   // inletOutlet / outletInlet (same flux for all 3 comps)
            }
            iofr.push_back((cat == 3 && storedIoSeed && ioStoredEnabled()) ? 1 : 0);
            // A WEDGE is NOT in the mixed mask, even though it reports category 5. It borrows the mixed
            // (Robin) slot for its COEFFICIENTS only -- its valueFraction d_k = 0.5*(1 - cellT_kk) is pure
            // geometry, fixed for the run. deviceUpdateMixedFreestream rewrites the valueFraction of every
            // masked face from the flux sign, so leaving a wedge in here overwrote (0, 1.9e-3, 1.9e-3)
            // with a flat 1 -- turning the axisymmetric constraint into a fixedValue wall on both wedge
            // planes. On movingCone that put nuEff*magSf*deltaCoeffs (which scales as 1/r^2 at the axis)
            // into the momentum diagonal: rAU fell 17x in the first radial row, so U = HbyA - rAU*grad(p)
            // came out 7x short of OpenFOAM's on a pressure field that agreed to 2%.
            // ...nor is a directionMixed: its components take a fixedValue's or a fixedGradient's coefficients (ty above),
            // not the mixed slot, and its valueFraction is the file's for the run
            if (!stateOnly)
            {
                mx.push_back((cat == 5 && !wedge && dmix == nullptr) ? 1 : 0);
                fsm.push_back((cat == 5 && !wedge
                               && (controlMixedValueFractionFreestream() || f.boundary[pi]->freestreamValueFraction())) ? 1 : 0);
                pv.push_back(cat == 6 ? 1 + fniovMode : 0);
                sm.push_back(sym ? (slipX ? 2 : 1) : 0);   // mixed / piov / symmetry masks
                const std::size_t q = static_cast<std::size_t>(i);
                h.sfr.push_back(slipX ? (*slipV)[q] : scalar(0));
                h.sun.push_back(slipX ? (*slipUn)[q] : scalar(0));
                h.sref[0].push_back(slipX ? (*slipR)[q].x : scalar(0));
                h.sref[1].push_back(slipX ? (*slipR)[q].y : scalar(0));
                h.sref[2].push_back(slipX ? (*slipR)[q].z : scalar(0));
            }
            const scalar seedVf = (cat == 5 && vfp) ? (*vfp)[i] : 0.0;
            {
                // fvPatch::nf() = Sf()/magSf() (fvPatch.C:150-153), a DIVISION, as the host's patch.nf is
                // (fv_patch.cu). It was Sf*(1/magSf): another last bit, and on a nearly axis-aligned face the
                // pressureInletOutletVelocity transform diagonal sqrt(1 - n_k*n_k) cancels it up by ~1e4 --
                // MEASURED on the piston's top patch as rAU 7.7e-11 from the host's on 40 cells at step one.
                const vector Sf = g.Sf()[fvp[pi].start + i];
                const scalar mg = g.magSf()[fvp[pi].start + i];
                nrm[0].push_back(mg > 0 ? Sf.x / mg : 0.0);
                nrm[1].push_back(mg > 0 ? Sf.y / mg : 0.0);
                nrm[2].push_back(mg > 0 ? Sf.z / mg : 0.0);
            }
            {
                const vector gv = rgv ? (*rgv)[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                rg[0].push_back(gv.x); rg[1].push_back(gv.y); rg[2].push_back(gv.z);
            }
            const scalar rv[3] = { val[i].x, val[i].y, val[i].z };
            if (!stateOnly)
            {
                wdg.push_back(wedge ? 1 : 0);
                const tensor T = wedge ? *wfT : tensor{1,0,0,0,1,0,0,0,1};
                const scalar t9[9] = {T.xx, T.xy, T.xz, T.yx, T.yy, T.yz, T.zx, T.zy, T.zz};
                for (int q = 0; q < 9; ++q) wdgT.push_back(t9[q]);
            }
            if (wedge)   // mixed kernels; vf_k = 0.5*(1 - cellT_kk) (geometry, fixed), ref per step
            {
                for (int k = 0; k < 3; ++k)
                {
                    ty[k].push_back(5);
                    vf[k].push_back(wdgVf[k]);
                    ref[k].push_back(rv[k]);
                    iost[k].push_back(0.0);   // never an io face; every per-face array is indexed alike
                }
            }
            else if (slipX)   // mixed kernels; the descriptor of transformSlipComponents from the cell, per step too
            {
                const std::size_t q = static_cast<std::size_t>(i);
                const label c = fvp[pi].faceCells[i];
                const vector uc = (c >= 0 && static_cast<std::size_t>(c) < f.internal.size())
                                ? f.internal[static_cast<std::size_t>(c)] : vector{0, 0, 0};
                scalar fv[3];
                scalar fr[3];
                scalar fval[3];
                transformSlipComponents(
                    nrm[0].back(),
                    nrm[1].back(),
                    nrm[2].back(),
                    uc.x,
                    uc.y,
                    uc.z,
                    (*slipV)[q],
                    (*slipR)[q].x,
                    (*slipR)[q].y,
                    (*slipR)[q].z,
                    (*slipUn)[q],
                    fv,
                    fr,
                    fval);
                for (int k = 0; k < 3; ++k)
                {
                    ty[k].push_back(5);
                    vf[k].push_back(fv[k]);
                    ref[k].push_back(fr[k]);
                    iost[k].push_back(0.0);
                }
            }
            else if (sym)   // mixed kernels; vf_k=|n_k|, ref recomputed per step (init = host value v - n(n.v))
            {
                for (int k = 0; k < 3; ++k)
                {
                    ty[k].push_back(5);
                    vf[k].push_back(std::fabs(nrm[k].back()));
                    ref[k].push_back(rv[k]);
                    // never an io face, but ioStored must have one entry per face like every other array:
                    // a shorter one was read past its end on a case with a symmetry patch (an illegal
                    // address in test_mean_velocity_force).
                    iost[k].push_back(0.0);
                }
            }
            else if (dmix)   // a fixedValue (vf_kk 1) or a fixedGradient (vf_kk 0) per component, as checked above
            {
                const std::size_t q = static_cast<std::size_t>(i);
                const symmTensor& t = dmix->directionValueFraction()[q];
                const vector& R = dmix->directionRefValue()[q];
                const vector& G = dmix->directionRefGrad()[q];
                const scalar d[3] = {t.xx, t.yy, t.zz};
                const scalar r3[3] = {R.x, R.y, R.z};
                const scalar g3[3] = {G.x, G.y, G.z};
                for (int k = 0; k < 3; ++k)
                {
                    const bool fixed = d[k] == scalar(1);
                    ty[k].push_back(fixed ? 1 : 0);
                    vf[k].push_back(scalar(0));
                    ref[k].push_back(r3[k]);
                    rg[k].back() = fixed ? scalar(0) : g3[k];
                    iost[k].push_back(0.0);
                }
            }
            else
            {
                for (int k = 0; k < 3; ++k)
                {
                    // io/oio/flowRateInlet init fixedValue (the device rewrites refValue per step); piov
                    // zeroGradient init. Anything whose VALUE is resolved per-step but whose TYPE is a
                    // plain fixedValue MUST map to 1 -- pushing the category through leaves an unknown
                    // device bcType that no evaluator handles, and the patch then behaves arbitrarily.
                    ty[k].push_back((cat == 3 || cat == 4 || cat == 9) ? 1 : (cat == 6 ? 0 : cat));
                    vf[k].push_back(seedVf);
                    ref[k].push_back(rv[k]);
                    iost[k].push_back((cat == 3 && i < (label)curv.size())
                                      ? (k == 0 ? curv[i].x : k == 1 ? curv[i].y : curv[i].z) : 0.0);
                }
            }
        }
    }
    return h;
}

// the upload half of buildDeviceVectorBoundary, from arrays already built. `wedgeSymComp0Only`: the wedge faces' faceT and
// the symmetry faces' mirror normal on component 0 alone, and only where a face is a wedge or a symmetry face; false
// uploads them to every component, the layout interFoam, rhoCentralFoam, the rebuilt simpleFoam and the rhoSimpleFoam
// mirror keep (rhoCentralFoam's moving-mesh refresh writes every component's copy in place)
inline DeviceVectorBoundary uploadDeviceVectorBoundary(
    const DeviceVectorBoundaryHost& h,
    DeviceUploadShare* share = nullptr,   // as buildDeviceBoundary's
    bool wedgeSymComp0Only = true)
{
    const std::vector<label> (&ty)[3] = h.ty;
    const std::vector<label>& fc = h.fc;
    const std::vector<label>& io = h.io;
    const std::vector<label>& oio = h.oio;
    const std::vector<label>& mx = h.mx;
    const std::vector<label>& fsm = h.fsm;
    const std::vector<label>& pv = h.pv;
    const std::vector<label>& sm = h.sm;
    const std::vector<label>& wdg = h.wdg;
    const std::vector<label>& iofr = h.iofr;
    const std::vector<label>& gsm = h.gsm;
    const std::vector<scalar>& dc = h.dc;
    const std::vector<scalar>& ms = h.ms;
    const std::vector<scalar> (&ref)[3] = h.ref;
    const std::vector<scalar> (&vf)[3] = h.vf;
    const std::vector<scalar> (&nrm)[3] = h.nrm;
    const std::vector<scalar> (&rg)[3] = h.rg;
    const std::vector<scalar>& wdgT = h.wdgT;
    const std::vector<scalar> (&iost)[3] = h.iost;
    const std::vector<scalar>& gsn = h.gsn;
    const std::vector<scalar> (&prv)[3] = h.prv;
    const bool anyPiovRef = h.anyPiovRef;
    DeviceVectorBoundary db;
    db.n = static_cast<int>(fc.size());
    // BRAE_CONTROL_DEVICE_PIOV_NOREF=1 leaves the refValue off the device -- the inflow tangential part is
    // then zero, which is what this builder refused to run before it carried the entry. A gate's control.
    if (anyPiovRef && std::getenv("BRAE_CONTROL_DEVICE_PIOV_NOREF") == nullptr)
    {
        for (int k = 0; k < 3; ++k)
        {
            db.piovRef[k].copyFrom(prv[k]);
        }
    }
    db.nx.copyFrom(nrm[0]);
    db.ny.copyFrom(nrm[1]);
    db.nz.copyFrom(nrm[2]);
    // partialSlip / fixedNormalSlip: their fraction, reference and normal speed, for the symmetry update
    // CONTROL BRAE_CONTROL_SLIP_TRANSFORM_AS_SYMMETRY=1: left off the device, so a symMask-2 face updates as symmetry.
    // The bc_rows partialSlip and fixedNormalSlip rows, 8.1e-12 to 5.4e-10 from OpenFOAM in simpleFoam, pimpleFoam,
    // rhoSimpleFoam and interFoam (Arrhenius 6715930), go to 7.6e-06 (interFoam, whose host evaluates the patch) to 1.1
    // (6715931)
    if (h.anySlipTransform && std::getenv("BRAE_CONTROL_SLIP_TRANSFORM_AS_SYMMETRY") == nullptr)
    {
        db.slipFraction.copyFrom(h.sfr);
        db.slipNormalSpeed.copyFrom(h.sun);
        for (int k = 0; k < 3; ++k)
        {
            db.slipRef[k].copyFrom(h.sref[k]);
        }
    }
    // wedgeSymComp0Only: the wedge faces' faceT (9 a face) and the symmetry faces' mirror normal (3 a face) on component 0
    // alone, and only when some face is a wedge or a symmetry face: every reader takes comp[0]'s, behind the face's own
    // wedgeMask or gradSymMask (device_boundary_flow.cu, device_divdevreff.cu, device_maxwell.cu). The three copies of faceT
    // are 216 bytes a boundary face; on a mesh with no wedge none of them is read, and comp[1] and comp[2]'s never are
    const bool anyWedge = std::find_if(wdg.begin(), wdg.end(), [](label w) { return w != 0; }) != wdg.end();
    const bool anyGradSym = std::find_if(gsm.begin(), gsm.end(), [](label w) { return w != 0; }) != gsm.end();
    // what writes a component's state arrays after the build (as the scalar builder's): ioStored an inletOutlet / outletInlet
    // face's store; valueFraction the mixed, freestream, pressureInletOutletVelocity, slip and symmetry and wedge updates and
    // the transform-slip family's; refGrad no updater of a velocity (a coded mixed condition's snippet does, which the caller
    // refuses with the zero block)
    const bool ioWrittenU = anyFace(io) || anyFace(oio);
    const bool vfWrittenU = anyFace(mx) || anyFace(fsm) || anyFace(pv) || anyFace(sm) || anyFace(wdg) || h.anySlipTransform
                            || anyPiovRef;
    for (int k = 0; k < 3; ++k)
    {
        db.comp[k].n = db.n;
        db.comp[k].bcType.copyFrom(ty[k]);
        uploadShared(share, db.comp[k].ioMask, io, "ioMask");
        uploadShared(share, db.comp[k].oioMask, oio, "oioMask");
        const std::string comp = "comp" + std::to_string(k) + ".";
        uploadState(share, db.comp[k].ioStored, iost[k], ioWrittenU, comp + "ioStored");
        db.comp[k].ioFresh.copyFrom(iofr);
        uploadShared(share, db.comp[k].mixedMask, mx, "mixedMask");
        uploadShared(share, db.comp[k].freestreamMask, fsm, "freestreamMask");
        uploadShared(share, db.comp[k].piovMask, pv, "piovMask");
        uploadShared(share, db.comp[k].symMask, sm, "symMask");
        uploadShared(share, db.comp[k].wedgeMask, wdg, "wedgeMask");
        if (!wedgeSymComp0Only || (k == 0 && anyWedge))
        {
            uploadShared(share, db.comp[k].wedgeT, wdgT, "wedgeT");
        }
        uploadShared(share, db.comp[k].gradSymMask, gsm, "gradSymMask");
        if (!wedgeSymComp0Only || (k == 0 && anyGradSym))
        {
            uploadShared(share, db.comp[k].gradSymN, gsn, "gradSymN");
        }
        uploadState(share, db.comp[k].valueFraction, vf[k], vfWrittenU, comp + "valueFraction");
        db.comp[k].refValue.copyFrom(ref[k]);
        uploadState(share, db.comp[k].refGrad, rg[k], false, comp + "refGrad");
        uploadShared(share, db.comp[k].deltaCoeffs, dc, "deltaCoeffs");
        uploadShared(share, db.comp[k].magSf, ms, "magSf");
        uploadShared(share, db.comp[k].faceCell, fc, "faceCell");
    }
    return db;
}

inline DeviceVectorBoundary buildDeviceVectorBoundary(
    const GeometricField<vector>& f,
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g,
    bool storedIoSeed = false,   // as the scalar builder's
    DeviceUploadShare* share = nullptr,
    bool wedgeSymComp0Only = true)   // as uploadDeviceVectorBoundary's
{
    return uploadDeviceVectorBoundary(deviceVectorBoundaryArrays(f, fvp, g, storedIoSeed),
                                      share,
                                      wedgeSymComp0Only);
}

// THE GEOMETRY A MOVING MESH CHANGES in a built boundary, without building it again: every uncoupled patch's faces in
// patch order, as both builders above lay them out (empty patches included) -- the patch's deltaCoeffs, magSf, and
// the vector builder's gradient mirror normal (gradSymN) and unit normals nx/ny/nz, each in that builder's arithmetic:
// Sf/magSf by DIVISION (0 where magSf is 0), a symmetryPlane's normal summed in face order. The arrays are the ones a
// fresh build gives, element for element; a caller copies them over the built boundary's (DeviceBoundary::
// deltaCoeffs, magSf, gradSymN; DeviceVectorBoundary::nx/ny/nz). Measured motive: rhoCentralFoam's mesh.update()
// rebuilt U's, p's and T's whole boundaries to keep these, 7.1 of the 11.9 ms a step on movingCone (milestone K).
struct DeviceBoundaryGeometryHost
{
    std::vector<scalar> dc, ms, gsn, nrm[3];
};

inline DeviceBoundaryGeometryHost deviceBoundaryGeometry(
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g)
{
    DeviceBoundaryGeometryHost h;
    std::size_t nAll = 0;
    for (const FvPatch& p : fvp)
    {
        if (!isCoupledInterfaceType(p.type)) nAll += static_cast<std::size_t>(p.size);
    }
    h.dc.reserve(nAll);
    h.ms.reserve(nAll);
    h.gsn.reserve(3*nAll);
    for (int k = 0; k < 3; ++k) h.nrm[k].reserve(nAll);
    for (const FvPatch& p : fvp)
    {
        if (isCoupledInterfaceType(p.type)) continue;
        const bool gradSym = (p.type == "symmetry");
        vector planeN{0, 0, 0};
        if (p.type == "symmetryPlane")
        {
            vector sumA{0, 0, 0};
            for (label i = 0; i < p.size; ++i)
            {
                sumA = sumA + g.Sf()[p.start + i];
            }
            const scalar a = mag(sumA);
            planeN = (a > scalar(1.0e-150)) ? sumA/a : vector{0, 0, 0};
        }
        for (label i = 0; i < p.size; ++i)
        {
            const label gf = p.start + i;
            h.dc.push_back(p.deltaCoeffs[i]);
            h.ms.push_back(g.magSf()[gf]);
            const vector n = gradSym ? g.Sf()[gf]/g.magSf()[gf] : planeN;
            h.gsn.push_back(n.x);
            h.gsn.push_back(n.y);
            h.gsn.push_back(n.z);
            const vector Sf = g.Sf()[gf];
            const scalar mg = g.magSf()[gf];
            h.nrm[0].push_back(mg > 0 ? Sf.x / mg : 0.0);
            h.nrm[1].push_back(mg > 0 ? Sf.y / mg : 0.0);
            h.nrm[2].push_back(mg > 0 ? Sf.z / mg : 0.0);
        }
    }
    return h;
}

// WHAT THE NON-STATE ARRAYS ARE BUILT FROM: the boundary's geometry (face cells, the patches' deltaCoeffs, Sf
// and magSf on their faces) and each uncoupled patch's kind -- its type, category, symmetry, wedge tensors and
// tangentialVelocity refValue. Two equal keys give the same non-state arrays, so a refresh can skip building
// them; a cyclicACMI whose open fraction moves changes its faces' areas and so its key.
struct DeviceVectorBoundaryShape
{
    std::vector<label> fc;
    std::vector<scalar> geom;
    std::vector<std::string> kind;
    std::vector<scalar> kindData;

    bool operator==(const DeviceVectorBoundaryShape& o) const
    {
        return fc == o.fc && geom == o.geom && kind == o.kind && kindData == o.kindData;
    }
};

inline DeviceVectorBoundaryShape deviceVectorBoundaryShape(
    const GeometricField<vector>& f,
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g,
    // an `empty` patch's face cells and geometry left out of the key, for a caller that keys them otherwise --
    // on the mesh's addressing and on a count of its geometry's changes. They change only when the mesh does,
    // and on a 2-D mesh they are two faces a cell: MEASURED on waveMakerPiston refined to 896,000 cells, the key
    // alone 29 ms a step, four calls.
    bool skipEmpty = false)
{
    DeviceVectorBoundaryShape k;
    std::size_t nAll = 0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (skipEmpty && fvp[pi].type == "empty") continue;
        if (!isCoupledInterfaceType(fvp[pi].type)) nAll += static_cast<std::size_t>(fvp[pi].size);
    }
    k.fc.reserve(nAll);
    k.geom.resize(5*nAll);
    std::size_t at = 0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        const int cat = (fvp[pi].type == "processor") ? 8 : f.boundary[pi]->bcCategory();
        k.kind.push_back(fvp[pi].type + "|" + std::to_string(cat) + "|"
                         + (f.boundary[pi]->isSymmetry() ? "s" : "-")
                         + (f.boundary[pi]->fixedNormalInletOutletMode()
                                ? "|n" + std::to_string(f.boundary[pi]->fixedNormalInletOutletMode())
                                : std::string()));
        const tensor* wfT = f.boundary[pi]->wedgeFaceT();
        const tensor* wcT = f.boundary[pi]->wedgeCellT();
        for (const tensor* T : {wfT, wcT})
        {
            if (T)
            {
                k.kindData.insert(k.kindData.end(), {T->xx, T->xy, T->xz, T->yx, T->yy, T->yz, T->zx, T->zy, T->zz});
            }
        }
        if (const std::vector<vector>* tr = f.boundary[pi]->tangentialRefPtr())
        {
            for (const vector& v : *tr)
            {
                k.kindData.insert(k.kindData.end(), {v.x, v.y, v.z});
            }
        }
        if (skipEmpty && fvp[pi].type == "empty") continue;
        k.fc.insert(k.fc.end(), fvp[pi].faceCells.begin(), fvp[pi].faceCells.begin() + fvp[pi].size);
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            const std::size_t gf = static_cast<std::size_t>(fvp[pi].start + i);
            k.geom[at] = fvp[pi].deltaCoeffs[i];
            k.geom[at + 1] = g.magSf()[gf];
            k.geom[at + 2] = g.Sf()[gf].x;
            k.geom[at + 3] = g.Sf()[gf].y;
            k.geom[at + 4] = g.Sf()[gf].z;
            at += 5;
        }
    }
    return k;
}

// ...and on a mesh that does NOT MOVE, the arrays that can change between two builds alone: the per-face type,
// valueFraction, refValue, refGrad and the inletOutlet stored value and seed -- the patches' state, and what the
// device's update kernels rewrite in place. The geometry, the masks and the wedge tensors stay as `db` holds
// them from its full build. MEASURED on RAS/DTCHull (69,887 boundary faces): a full build 16 ms, three a step,
// two thirds of it the uploads. The caller owns the precondition: deviceVectorBoundaryShape equal to the one `db`
// was built with. MEASURED on RAS/damBreakLeakage, where a cyclicACMI's open fraction moves on an unmoved mesh:
// U 3.0e-01 from OpenFOAM on the device arm with the first build's geometry kept, 5.1e-12 rebuilt.
// where the faces of the patches that are neither `empty` nor a coupled interface sit in the device boundary's
// numbering (the non-coupled patches in order), run by run; `nAll` is that numbering's size
struct DeviceBoundaryRange
{
    std::size_t at = 0;
    std::size_t n = 0;
};
inline std::vector<DeviceBoundaryRange> deviceNonEmptyBoundaryRanges(
    const std::vector<FvPatch>& fvp,
    std::size_t& nAll)
{
    std::vector<DeviceBoundaryRange> ranges;
    nAll = 0;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (isCoupledInterfaceType(fvp[pi].type)) continue;
        const std::size_t np = static_cast<std::size_t>(fvp[pi].size);
        if (fvp[pi].type != "empty" && np > 0)
        {
            ranges.push_back(DeviceBoundaryRange{nAll, np});
        }
        nAll += np;
    }
    return ranges;
}

// ARRAYS OF ONE STAGED BLOCK TO THEIR PLACES IN THE BOUNDARY'S NUMBERING, RUN BY RUN, IN ONE LAUNCH
// (device_boundary_flow.cu). `stage` holds whole arrays of `nh` compact entries one after another; array from[k]
// of it goes to *to[k], entry i to the place the runs give it. The faces between the runs are left as they are.
// It stands for a device-to-device copy an array a run, which is what a refresh was: MEASURED 2026-10-06 on
// stokesII (four patches that are not empty, so 72 copies for U's eighteen state arrays at each of three calls
// a step), the refresh 0.5 -> 0.1 ms a step and the step 7.73 -> 7.30; on damBreak's 2,268 cells the step
// 6.0 -> 5.3 with the assembly's mirror. At most twelve arrays a call.
// BRAE_CONTROL_SCATTER_RUNS_BY_COPIES=1 makes those copies instead -- the identity gate's other arm;
// BRAE_CONTROL_SCATTER_RUNS_REVERSED=1 is its control, deliberately wrong: the entries land in reverse order.
void deviceScatterRuns(
    const DeviceBuffer<scalar>& stage,
    std::size_t nh,
    const std::vector<DeviceBoundaryRange>& runs,
    const std::vector<DeviceBuffer<scalar>*>& to,
    const std::vector<int>& from);
void deviceScatterRuns(
    const DeviceBuffer<label>& stage,
    std::size_t nh,
    const std::vector<DeviceBoundaryRange>& runs,
    const std::vector<DeviceBuffer<label>*>& to,
    const std::vector<int>& from);

// `ranges` null: h holds every boundary face's state and all of it goes up. `ranges` set: h is COMPACT -- built
// with skipEmpty -- and each run goes to its place, the faces between them (the empty patches') left as they are.
inline void refreshDeviceVectorBoundaryState(
    DeviceVectorBoundary& db,
    const DeviceVectorBoundaryHost& h,
    const std::vector<DeviceBoundaryRange>* ranges = nullptr)
{
    std::size_t nCompact = 0;
    if (ranges)
    {
        for (const DeviceBoundaryRange& r : *ranges)
        {
            if (r.at + r.n > static_cast<std::size_t>(db.n))
            {
                throw std::runtime_error("brae: refreshDeviceVectorBoundaryState: a run past the boundary's end.");
            }
            nCompact += r.n;
        }
    }
    if (static_cast<std::size_t>(h.ty[0].size()) != (ranges ? nCompact : static_cast<std::size_t>(db.n)))
    {
        throw std::runtime_error(
            "brae: refreshDeviceVectorBoundaryState on a boundary of another size -- the device boundary was "
            "built for a different mesh, which needs buildDeviceVectorBoundary.");
    }
    // ONE UPLOAD per type, then the device splits it: eighteen blocking uploads of one boundary's worth each
    // were 23.7 ms a step on RAS/DTCHull (69,887 boundary faces, three calls a step)
    const std::size_t n = static_cast<std::size_t>(db.n);
    const std::size_t nh = ranges ? nCompact : n;
    std::vector<scalar> packS;
    packS.reserve(12*nh);
    std::vector<label> packL;
    packL.reserve(4*nh);
    for (int k = 0; k < 3; ++k)
    {
        packS.insert(packS.end(), h.iost[k].begin(), h.iost[k].end());
        packS.insert(packS.end(), h.vf[k].begin(), h.vf[k].end());
        packS.insert(packS.end(), h.ref[k].begin(), h.ref[k].end());
        packS.insert(packS.end(), h.rg[k].begin(), h.rg[k].end());
        packL.insert(packL.end(), h.ty[k].begin(), h.ty[k].end());
    }
    packL.insert(packL.end(), h.iofr.begin(), h.iofr.end());
    static DeviceBuffer<scalar> stageS;
    static DeviceBuffer<label> stageL;
    if (nh > 0)
    {
        stageS.copyFrom(packS);
        stageL.copyFrom(packL);
    }
    // every array of the two staged blocks to its buffer, whole or run by run, in one launch a block
    const std::vector<DeviceBoundaryRange> whole{DeviceBoundaryRange{0, n}};
    const std::vector<DeviceBoundaryRange>& runs = ranges ? *ranges : whole;
    auto sized = [&](auto& to)
    {
        if (to.size() == n) return;
        if (ranges)
        {
            throw std::runtime_error("brae: refreshDeviceVectorBoundaryState: a run-by-run refresh of a "
                                     "boundary that was never built whole.");
        }
        to.resize(n);
    };
    std::vector<DeviceBuffer<scalar>*> toS;
    std::vector<int> fromS;
    std::vector<DeviceBuffer<label>*> toL;
    std::vector<int> fromL;
    for (int k = 0; k < 3; ++k)
    {
        sized(db.comp[k].ioStored);
        sized(db.comp[k].valueFraction);
        sized(db.comp[k].refValue);
        sized(db.comp[k].refGrad);
        sized(db.comp[k].bcType);
        sized(db.comp[k].ioFresh);
        toS.push_back(&db.comp[k].ioStored);
        fromS.push_back(4*k);
        toS.push_back(&db.comp[k].valueFraction);
        fromS.push_back(4*k + 1);
        toS.push_back(&db.comp[k].refValue);
        fromS.push_back(4*k + 2);
        toS.push_back(&db.comp[k].refGrad);
        fromS.push_back(4*k + 3);
        toL.push_back(&db.comp[k].bcType);
        fromL.push_back(k);
        toL.push_back(&db.comp[k].ioFresh);
        fromL.push_back(3);
    }
    // a view of another block (DeviceUploadShare's zero state block) is never written through
    for (const DeviceBuffer<scalar>* t : toS)
    {
        if (t->borrowed())
        {
            throw std::runtime_error("brae: refreshDeviceVectorBoundaryState would write a boundary state array that is a view of "
                                     "another block (a shared zero block): refused");
        }
    }
    deviceScatterRuns(stageS, nh, runs, toS, fromS);
    deviceScatterRuns(stageL, nh, runs, toL, fromL);
}

} // namespace brae
