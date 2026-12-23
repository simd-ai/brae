#pragma once
// brae::bc::BcBackend -- THE SEAM A DISTRIBUTED BACKEND PLUGS INTO FOR BOUNDARY-CONDITION UPDATES.
//
// OpenFOAM's boundary conditions reach beyond their own faces in five ways, and each is a collective or a
// communication when the mesh is split across ranks:
//   (1) patch-wide reductions inside updateCoeffs: gSum, gAverage, gMin, gMax, reduce (Pstream). A patch split
//       over ranks still has ONE value: flowRateInletVelocity's gSum(rho*magSf), fixedMean's gAverage, ...;
//   (2) whole-patch geometry: the patch's area centre and mean normal (swirlFlowRateInletVelocity), the bound box
//       of its points (atmBoundaryLayer's ppMin), its total area;
//   (3) mapped sampling: a mapped patch reads cells or faces another rank may own (mappedPatchBase's mapDistribute);
//   (4) coupled patches: GeometricBoundaryField::evaluate's initEvaluate / evaluate pair, which posts and completes
//       a processor patch's exchange between the two loops;
//   (5) stochastic conditions: a Random per patch, drawn once per face in face order.
// and, outside the updates, (7) the case root a condition reads its tables from (constant/boundaryData), which is
// not the directory a decomposed field file sits in.
//
// On ONE GPU every one of these is the identity: the local sum is the patch's sum, the local faces are the patch,
// nothing is remote. That is the default below: every hook is a null function pointer, and every helper in
// bc_patch_global.cuh tests the pointer and returns its argument. A distributed backend installs its hooks ONCE,
// before any field is read, and they are called only at setup and at per-step host points that already hold a
// host value (after the reduction's own device-to-host copy) -- never inside a kernel, never per face, never in a
// solver's inner loop. See bc_patch_global.cuh for the rules a call site follows, the zero-face rule first.
//
// WHY A STRUCT OF FUNCTION POINTERS, NOT A COMPILE-TIME POLICY OR A VIRTUAL CLASS. A compile-time policy would make
// brae's core library a different binary per backend, and every translation unit that updates a boundary a template
// on it; a distributed build then compiles its own copy of the core rather than linking the public one. A virtual
// interface adds a vtable load to every call and an object whose lifetime has to be managed. A plain struct of C
// function pointers is one load and one predictable branch at each call, the branch never taken on one GPU, and the
// public build carries no code a backend needs. The cost is measured in tests/test_bc_update_interface.cu.
//
// Public brae installs no backend: it is fully functional with every hook null, and nothing here includes MPI.
#include "cf_types.cuh"
#include <cuda_runtime.h>

namespace brae {
namespace bc {

// What a patch-wide reduction combines. OpenFOAM's gSum/gMin/gMax: sumOp, minOp, maxOp over every rank.
enum class ReduceOp : int
{
    sum = 0,
    min = 1,
    max = 2
};

struct BcBackend
{
    // handed back to every hook, untouched by brae
    void* ctx = nullptr;

    // (1) PATCH-WIDE REDUCTIONS. In place, over every rank: values[i] becomes the reduction of every rank's
    // values[i]. Every rank calls it with the same n, the same op and in the same order, whether or not it holds a
    // face of the patch (bc_patch_global.cuh, the zero-face rule). Host memory: called where the local partial is
    // already on the host, as every reduction a boundary update makes today is.
    void (*reduceHost)(void* ctx, scalar* values, int n, ReduceOp op) = nullptr;
    // ...the same on device memory, enqueued on `stream`, the result left on the device: for an update that keeps its
    // partial on the device and must not add a host round-trip. Null on one GPU, where the call is skipped.
    void (*reduceDevice)(void* ctx, scalar* dValues, int n, ReduceOp op, cudaStream_t stream) = nullptr;

    // (3) MAPPED-FIELD EXCHANGE. A mapped update's sample plan (setup-time, by the backend) names, for each face,
    // either a local index or a slot of a receive buffer. Before the update's own device gather the backend fills
    // the receive buffer: `nComp` interleaved components of `dSrc` (the sampled field on this rank, device memory)
    // sent to the ranks that sample them, and the values this rank samples elsewhere written to dRecv. Null on one
    // GPU: every sample is local, there is no receive buffer, and the gather is the one the update runs today.
    void (*mappedExchange)(void* ctx, int planId, const scalar* dSrc, int nComp, scalar* dRecv,
                           cudaStream_t stream) = nullptr;

    // (4) COUPLED-PATCH COMMUNICATION, around an evaluate of field `field` (bc_stages.cuh's BcField): begin before the
    // evaluate's patch loop (OpenFOAM's initEvaluate on every patch), end before the patches that read the
    // neighbour's values (evaluate after the wait). A backend that couples split patches posts and completes its
    // exchange here. The public coupled interfaces (cyclic, cyclicAMI) are unchanged and do not call it.
    void (*coupledBegin)(void* ctx, int field, int stage) = nullptr;
    void (*coupledEnd)(void* ctx, int field, int stage) = nullptr;

    // (5) RANDOM BOUNDARY STATE. The global numbering of patch `patchi`'s local faces: *globalSize the patch's face
    // count over every rank, *localToGlobal (length = the local face count) each local face's index in the whole
    // patch, in OpenFOAM's serial face order. Returns false when the backend keeps the generator per rank (each rank
    // draws for its own faces only, which is what OpenFOAM's own -parallel run does: one Random per processor patch,
    // seeded alike). Called at setup only.
    bool (*globalPatchFaces)(void* ctx, int patchi, label* globalSize, const label** localToGlobal) = nullptr;

    // (7) GLOBAL CASE PATHS. The case root a condition reads constant/ from (boundaryData, tables): OpenFOAM's
    // time().globalPath(), which for a decomposed case is the directory above processorN. Null: the directory the
    // field file's time directory sits in, as on one GPU. Called at setup only.
    const char* (*caseRoot)(void* ctx) = nullptr;
};

// The one process-wide backend. A function-local static of an inline function: one object for the whole program,
// however many translation units include this header (the factory's carried-family flags use the same pattern).
inline BcBackend& bcBackendStorage()
{
    static BcBackend backend;
    return backend;
}

inline const BcBackend& bcBackend()
{
    return bcBackendStorage();
}

// Whether any hook is installed: false on one GPU. A call site never needs it -- every helper tests its own hook --
// but a driver may print it.
inline bool bcBackendInstalled()
{
    const BcBackend& b = bcBackend();
    return b.reduceHost || b.reduceDevice || b.mappedExchange || b.coupledBegin || b.coupledEnd
        || b.globalPatchFaces || b.caseRoot;
}

// Installed ONCE, before the first field is read, and kept for the run. A scope so that a test can install one and
// put the previous back.
struct BcBackendScope
{
    explicit BcBackendScope(const BcBackend& b)
        : previous_(bcBackendStorage())
    {
        bcBackendStorage() = b;
    }
    ~BcBackendScope()
    {
        bcBackendStorage() = previous_;
    }
    BcBackendScope(const BcBackendScope&) = delete;
    BcBackendScope& operator=(const BcBackendScope&) = delete;

private:
    BcBackend previous_;
};

} // namespace bc
} // namespace brae
