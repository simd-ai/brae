#pragma once
// brae::bc -- WHOLE-PATCH QUANTITIES A BOUNDARY UPDATE READS, through the backend of bc_backend.cuh.
//
// Every helper here is the identity on one GPU: with no backend installed it computes what the update computes
// today, from the same faces in the same order, and returns it. The single-GPU numbers are therefore the current
// ones bit for bit, and no kernel, copy or synchronisation is added (tests/test_bc_update_interface.cu measures
// both).
//
// THE ZERO-FACE RULE. On a split mesh every rank holds every patch, most of them with no faces on most ranks. A
// reduction is a collective: if one rank skips it because ITS part of the patch is empty, the ranks pair their
// later reductions wrongly, or hang. So, at every call site:
//   - the reduction is called whatever the local face count, the update's own early return comes AFTER it;
//   - an empty part contributes the reduction's identity (reduceIdentity: 0 for a sum, +max for a min, -max for a
//     max), which the local loops below give by construction;
//   - the sequence of reductions depends only on what every rank knows alike (the patch list, the field's types,
//     the solver's stages), never on face counts, local values or local flags;
//   - a refusal decided from local data is first made global (anyRank) so that every rank stops, with the same
//     message, and none is left waiting in a collective.
// What a call site must therefore never put behind a local face count: every reduction below, the geometry
// set-up, the random generator's advance (drawVectors01 advances it by the WHOLE patch's draws when the backend
// numbers the faces globally), a mapped exchange (a rank with no faces of the mapped patch may still own the cells
// it samples), the coupled begin/end pair, and any refusal.
#include "cf_types.cuh"
#include "bc_backend.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <string>
#include <vector>

namespace brae {
namespace bc {

// ---- (1) patch-wide reductions ----------------------------------------------------------------------------------

inline scalar reduceIdentity(ReduceOp op)
{
    return op == ReduceOp::sum ? scalar(0) : (op == ReduceOp::min ? DBL_MAX : -DBL_MAX);
}

// values[0 .. n) reduced over every rank, in place; nothing on one GPU
inline void patchReduce(scalar* values, int n, ReduceOp op)
{
    const BcBackend& b = bcBackend();
    if (b.reduceHost)
    {
        b.reduceHost(b.ctx, values, n, op);
    }
}

// OpenFOAM's gSum of a value whose local part the update has already formed on the host
inline scalar patchSum(scalar local)
{
    patchReduce(&local, 1, ReduceOp::sum);
    return local;
}

inline scalar patchMin(scalar local)
{
    patchReduce(&local, 1, ReduceOp::min);
    return local;
}

inline scalar patchMax(scalar local)
{
    patchReduce(&local, 1, ReduceOp::max);
    return local;
}

// ...a partial kept on the device, reduced there on `stream`; nothing on one GPU (no launch, no copy, no wait)
inline void patchReduceDevice(scalar* dValues, int n, ReduceOp op, cudaStream_t stream = cudaStreamPerThread)
{
    const BcBackend& b = bcBackend();
    if (b.reduceDevice)
    {
        b.reduceDevice(b.ctx, dValues, n, op, stream);
    }
}

// A condition true on any rank, true on every rank: the form a refusal decided from local data takes, so that every
// rank throws the same message at the same point
inline bool anyRank(bool local)
{
    scalar v = local ? scalar(1) : scalar(0);
    patchReduce(&v, 1, ReduceOp::max);
    return v > scalar(0);
}

// ---- (2) whole-patch geometry -----------------------------------------------------------------------------------

// The three area sums a geometric inlet's defaults are made of (swirlFlowRateInletVelocityFvPatchVectorField.C:66-83:
// origin gSum(Cf*magSf)/gSum(magSf), axis -gSum(Sf)/gSum(magSf)), each summed in face order as the host patch field
// sums them (fv_patch_field.cuh, GeometricInletVelocityPatchField::areaCentre and ::inwardAxis). Sf is nf*magSf: the
// host patch keeps no Sf. An empty part leaves all three zero, the sum's identity.
struct PatchAreaMoments
{
    vector sumCfMagSf{0, 0, 0};
    vector sumSf{0, 0, 0};
    scalar sumMagSf = 0;
};

inline PatchAreaMoments localAreaMoments(const FvPatch& p)
{
    PatchAreaMoments m;
    for (label i = 0; i < p.size; ++i)
    {
        const std::size_t f = static_cast<std::size_t>(i);
        m.sumCfMagSf += p.Cf[f]*p.magSf[f];
        m.sumSf += p.nf[f]*p.magSf[f];
        m.sumMagSf += p.magSf[f];
    }
    return m;
}

// ...over the whole patch: the local sums, then ONE reduction of the seven numbers (a collective on every rank)
inline PatchAreaMoments globalAreaMoments(const FvPatch& p)
{
    PatchAreaMoments m = localAreaMoments(p);
    if (bcBackend().reduceHost)
    {
        scalar v[7] = {m.sumCfMagSf.x, m.sumCfMagSf.y, m.sumCfMagSf.z, m.sumSf.x, m.sumSf.y, m.sumSf.z, m.sumMagSf};
        patchReduce(v, 7, ReduceOp::sum);
        m.sumCfMagSf = vector{v[0], v[1], v[2]};
        m.sumSf = vector{v[3], v[4], v[5]};
        m.sumMagSf = v[6];
    }
    return m;
}

inline vector globalAreaCentre(const FvPatch& p)
{
    const PatchAreaMoments m = globalAreaMoments(p);
    return m.sumCfMagSf/m.sumMagSf;
}

inline vector globalInwardAxis(const FvPatch& p)
{
    const PatchAreaMoments m = globalAreaMoments(p);
    return (vector{0, 0, 0} - m.sumSf)/m.sumMagSf;
}

inline scalar globalArea(const FvPatch& p)
{
    return globalAreaMoments(p).sumMagSf;
}

// boundBox(pp.localPoints()).min() over the WHOLE patch (atmBoundaryLayer.C:45, the ground height of the profile),
// from the faces start .. start + size of mesh m, every point of every face, as buildPatches takes FvPatch::ppMin
// (fv_patch.cu). A patch with no points anywhere keeps buildPatches' zero default. One min-reduction of four numbers:
// the three components and a flag, -1 where a rank has points, so that a min also says whether any rank had one.
inline vector globalPointsMin(const PrimitiveMesh& m, label start, label size)
{
    scalar v[4] = {DBL_MAX, DBL_MAX, DBL_MAX, scalar(0)};
    for (label i = 0; i < size; ++i)
    {
        const label f = start + i;
        for (label k = m.faceOffsets()[f]; k < m.faceOffsets()[f + 1]; ++k)
        {
            const vector& pt = m.points()[m.faceVerts()[k]];
            v[0] = std::min(v[0], pt.x);
            v[1] = std::min(v[1], pt.y);
            v[2] = std::min(v[2], pt.z);
            v[3] = scalar(-1);
        }
    }
    patchReduce(v, 4, ReduceOp::min);
    if (v[3] == scalar(0))
    {
        return vector{0, 0, 0};
    }
    return vector{v[0], v[1], v[2]};
}

// ---- (3) mapped-field exchange ----------------------------------------------------------------------------------

// A mapped update's sample plan. planId is the backend's number for it, set at setup on EVERY rank that holds the
// mapped patch (every rank does), whether or not this rank has faces of it or samples anything remote: the exchange
// is collective over the ranks the backend pairs. -1 on one GPU, where every sample is local and the update's own
// gather is all there is.
struct MappedSamplePlan
{
    int planId = -1;
    label nRemote = 0;   // receive-buffer slots this rank's faces read
};

inline void mappedExchange(const MappedSamplePlan& plan, const scalar* dSrc, int nComp, scalar* dRecv,
                           cudaStream_t stream = cudaStreamPerThread)
{
    const BcBackend& b = bcBackend();
    if (b.mappedExchange && plan.planId >= 0)
    {
        b.mappedExchange(b.ctx, plan.planId, dSrc, nComp, dRecv, stream);
    }
}

// ---- (4) coupled-patch communication ----------------------------------------------------------------------------

inline void coupledBegin(int field, int stage)
{
    const BcBackend& b = bcBackend();
    if (b.coupledBegin)
    {
        b.coupledBegin(b.ctx, field, stage);
    }
}

inline void coupledEnd(int field, int stage)
{
    const BcBackend& b = bcBackend();
    if (b.coupledEnd)
    {
        b.coupledEnd(b.ctx, field, stage);
    }
}

// ---- (5) random boundary state ----------------------------------------------------------------------------------

// Which of the whole patch's draws this rank's faces take. Local (the default, and OpenFOAM's own -parallel
// behaviour): the generator draws for the local faces, in face order. Global (a backend numbering the faces): the
// generator draws for EVERY face of the patch in OpenFOAM's serial face order, on every rank, and each rank keeps
// its own faces' draws -- the serial run's numbers whatever the decomposition, and every rank's generator in the
// same state after the call.
struct PatchDrawMap
{
    label globalSize = -1;
    std::vector<label> localOf;   // global face -> local face, -1 where another rank holds it; empty when local

    bool global() const
    {
        return globalSize >= 0;
    }
};

// Asked once, at setup, for patch `patchi` with `localSize` faces here
inline PatchDrawMap patchDrawMap(int patchi, label localSize)
{
    PatchDrawMap map;
    const BcBackend& b = bcBackend();
    label globalSize = -1;
    const label* localToGlobal = nullptr;
    if (b.globalPatchFaces && b.globalPatchFaces(b.ctx, patchi, &globalSize, &localToGlobal) && globalSize >= 0)
    {
        map.globalSize = globalSize;
        map.localOf.assign(static_cast<std::size_t>(globalSize), label(-1));
        for (label i = 0; i < localSize; ++i)
        {
            map.localOf[static_cast<std::size_t>(localToGlobal[i])] = i;
        }
    }
    return map;
}

// One vector in [0, 1)^3 per face, OpenFOAM's Random::randomise01<vector> (RandomTemplates.C: sample01, the x, y and
// z draws of one face before the next face's), into out[0 .. nLocal). Gen is the generator the condition carries
// (OFRandom); its state after the call is the same on every rank when the map is global.
template <typename Gen>
inline void drawVectors01(
    Gen& gen,
    const PatchDrawMap& map,
    std::size_t nLocal,
    std::vector<vector>& out)
{
    out.resize(nLocal);
    if (!map.global())
    {
        for (std::size_t f = 0; f < nLocal; ++f)
        {
            out[f].x = gen.scalar01();
            out[f].y = gen.scalar01();
            out[f].z = gen.scalar01();
        }
        return;
    }
    for (std::size_t g = 0; g < static_cast<std::size_t>(map.globalSize); ++g)
    {
        vector r;
        r.x = gen.scalar01();
        r.y = gen.scalar01();
        r.z = gen.scalar01();
        const label i = map.localOf[g];
        if (i >= 0)
        {
            out[static_cast<std::size_t>(i)] = r;
        }
    }
}

// ---- (7) global case paths --------------------------------------------------------------------------------------

// The case directory constant/boundaryData/<patch> is read under, for the field file at fieldPath
// (<case>/<time>/<field>): the backend's case root when it names one, else the directory above the field's time
// directory, as readTimeVaryingMapped takes it (foam_field_reader.cuh)
inline std::string boundaryDataCaseDir(const std::string& fieldPath)
{
    const BcBackend& b = bcBackend();
    if (b.caseRoot)
    {
        const char* root = b.caseRoot(b.ctx);
        if (root && *root)
        {
            return std::string(root);
        }
    }
    const std::size_t s1 = fieldPath.rfind('/');
    const std::string timeP = fieldPath.substr(0, s1);
    return timeP.substr(0, timeP.rfind('/'));
}

} // namespace bc
} // namespace brae
