#pragma once
// cf GPU offload (#6 + #7): an algebraic-multigrid PRECONDITIONER for the device Krylov solvers, the #1 perf
// lever vs Jacobi. RECURSIVE MULTI-LEVEL: the grid is pairwise-agglomerated repeatedly (host, static geometry,
// carrying face weights = sum of |Sf|) down to a tiny coarsest level, giving a level hierarchy. The V-cycle
// recurses level-to-level (weighted-Jacobi pre/post smoothing, Galerkin-coarsened operators, a many-sweep solve
// on the coarsest level, fused into one thread-block cluster when small enough, #7b). Each level's matrix is
// re-built by a device Galerkin scatter from the level above each time the fine matrix changes.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_ldu.cuh"
#include "device_pcg.cuh"   // DeviceSolverPerf
#include "graph_relocate.cuh"
#include <vector>
#include <memory>
#include <string>
#include <cstdlib>

namespace brae {

// Cached CUDA graph of the V-cycle: captured once and replayed across solves while the fine-matrix buffer
// pointer (key) is unchanged. Owned via unique_ptr so AMGData stays movable and the graph is freed on destruct.
struct AMGGraphCache {
    cudaGraphExec_t exec = nullptr; cudaGraph_t graph = nullptr; const void* key = nullptr;
    int keyEpoch = -1;   // deviceReductionScratchEpoch() at capture: the V-cycle captures reductions, whose scratch is regrown by freeing
    // ...and the ADDRESSING the graph was captured against. `key` is A.diag, a pointer, and the pool
    // hands equal-sized blocks back at the same address: on a moving mesh the hierarchy is rebuilt
    // every step and its levels return at the same pointers with the same counts and a different
    // pairing, so a pointer-only guard replays the previous step's V-cycle. That is the defect
    // measured on waveMakerMultiPaddlePiston (device U 3.0057e-02, and a second run in the same
    // process differing from the first), fixed there by stamping the addressing --
    // nextDeviceAddressingId(), device_mesh.cuh -- and compared here for the same reason.
    long long keyAddressingId = 0;
    // ...and the coupled pair's buffers the cycle read at capture (AMGPair::epoch)
    unsigned long long keyPairEpoch = 0;
    // ...and the matrix's OFF-DIAGONAL buffers (amgGraphViewMoved, below)
    const void* keyUpper = nullptr;
    const void* keyLower = nullptr;
    ~AMGGraphCache();
};

// WHETHER THE VIEW A CAPTURED V-CYCLE READ HAS MOVED. A capture bakes every pointer the cycle was handed, and
// the double-precision cycle is handed the caller's matrix itself on the finest grid: diag, upper, lower. The
// guards compared `diag` alone. interFoam's pressure step folds its diagonal into a buffer that is new at
// every solve and takes upper and lower from the matrix of that corrector, and the pool hands the three
// blocks back in another combination: MEASURED 2026-10-06 on laminar/waves/stokesI, the plain loop with the
// double-precision cycle (BRAE_PCG_DEVICE=0 BRAE_AMG_FP32=0, and BRAE_CORR_SCALING=1, which takes that loop),
// solve by solve: diag 0x3324a0000 at two solves running, the key equal, and upper 0x33a400000 then
// 0x339e00000. The replayed cycle smoothed with the off-diagonals of the solve before, which by then held
// something else, and every Final solve from the second step on ran its 1,000 iterations without moving
// (25,224 iterations in 27 steps for 309). The single-precision cycle reads its own cast copies and takes
// only addressing from the view -- but for a hierarchy of one grid, where the coarsest solve is the view's --
// so all four guards ask this. The default path is not one of them: deviceAMGPCGGraph copies the matrix into
// buffers of its own at every solve. BRAE_CONTROL_AMG_GRAPH_VIEW_NOT_COMPARED=1 answers "not moved" always --
// the gate's control, deliberately wrong (tests/interfoam_write/amg_pcg/captured_cycle_view.sh).
inline bool amgGraphViewMoved(
    const AMGGraphCache& c,
    const DeviceLduView& A)
{
    static const bool notCompared = std::getenv("BRAE_CONTROL_AMG_GRAPH_VIEW_NOT_COMPARED") != nullptr;
    if (notCompared)
    {
        return false;
    }
    return c.keyUpper != A.upper || c.keyLower != A.lower
        || c.keyAddressingId != static_cast<long long>(A.addressingId);
}

inline void amgGraphViewStamp(
    AMGGraphCache& c,
    const DeviceLduView& A)
{
    c.keyUpper = A.upper;
    c.keyLower = A.lower;
    c.keyAddressingId = static_cast<long long>(A.addressingId);
}

// Cached CUDA conditional-graph of the device-resident PCG WHILE-body (#6, BRAE_PCG_DEVICE). Owned PER-SOLVER (in
// AMGData) so it is destroyed with the hierarchy. A process-global cache is unsafe: after one solver is freed, a
// later solver whose pressure buffer lands at the recycled address would hit the stale entry and replay a graph
// baked against freed buffers (illegal memory access). Holds the graph-referenced persistent work buffers.
struct PCGGraphCache {
    cudaGraphExec_t exec = nullptr; cudaGraph_t graph = nullptr;
    cudaGraphConditionalHandle handle{}; const void* key = nullptr;
    // tol/relTol/maxIter are baked into the captured pcgSetCondK node, so they are part of the
    // cache identity: replaying with a changed convergence control would silently keep the stale
    // bound. They stay constant per field in the SIMPLE loop (no extra re-capture there), so
    // including them in the key only guards the case where a caller reuses this cache with new
    // controls. Sentinels chosen so the first solve always misses.
    scalar keyTol = -1.0; scalar keyRelTol = -1.0; int keyMaxIter = -1; int keyMinIter = -1;
    int keyEpoch = -1;   // deviceReductionScratchEpoch() at capture (same hazard as AMGGraphCache)
    // The whole solve is captured now (item 72), so the graph also holds the MESH pointers and the sizes
    // it was built for; a different matrix on the same psi must rebuild rather than replay.
    const void* keyOwner = nullptr; int keyNC = -1; int keyNF = -1;
    unsigned long long keyAddressingId = 0;   // the owner pointer's content identity (recycled pool blocks)
    DeviceBuffer<scalar> pA, Ax, sNormF, sInit, sRes; DeviceBuffer<int> sIter;   // persistent (graph-referenced)
    // ...and the right-hand side and the fine matrix, copied in per solve, because a captured prologue
    // bakes their pointers and the callers hand in fresh buffers each time.
    DeviceBuffer<scalar> gB, gDiag, gUpper, gLower;
    // A matrix handed with ONE off-diagonal (lower == upper: simpleFoam's symmetric pressure) is copied into gUpper
    // alone and the graph reads gUpper as the lower; gLower stays empty. The lower the graph reads is in the key,
    // so a view whose off-diagonals stop or start sharing is captured afresh instead of replayed.
    const void* keyLower = nullptr;
    // THE COUPLED PAIR'S VALUES the same way -- the cyclic coefficient, its jump, the AMI coefficient -- and its
    // ADDRESSING in the key. A caller that builds the jump afresh each solve (interFoam's pressure step) had the
    // graph replay against the first solve's pointer: RAS/damBreakPorousBaffle, phi 5.6e-03 from OpenFOAM.
    DeviceBuffer<scalar> gCycCoeff, gCycJump, gAmiIfc, gAmiJump;
    int keyNCyc = -1; int keyNAmi = -1; bool keyJump = false; bool keyAmiJump = false;
    unsigned long long keyPairEpoch = 0;      // AMGPair::epoch at capture: the cycle's pair buffers
    const void* keyCycOwn = nullptr; const void* keyCycNbr = nullptr;
    const void* keyAmiOwn = nullptr; const void* keyAmiOff = nullptr;
    const void* keyAmiNbr = nullptr; const void* keyAmiW = nullptr;
    // THE STOPPING CONTROLS ON THE DEVICE (tol, relTol, maxIter, minIter), written before each launch, for the
    // serial graph: entries that differ in them -- interFoam's p_rgh and p_rghFinal, relTol 0.01 and 0 -- then
    // share one captured graph instead of re-capturing at every solve.
    DeviceBuffer<scalar> sCtl;
    // AMGData::pcgFeed: the graph reads the caller's matrix and source, whose addresses are in `held`
    bool keyFeed = false;
    bool keyOneOff = false;
    // the WHILE node's body, owned by the graph, and the buffers the graph names that may move between solves: a moved one is
    // rewritten in place (graphRelocate) instead of captured again
    cudaGraph_t body = nullptr;
    GraphBuffers held;
    long captures = 0;
    ~PCGGraphCache();
};

// One agglomeration level: maps grid k (nFine cells) -> grid k+1 (nCoarse cells), and holds grid k+1's matrix.
struct AMGLevel {
    int nFine = 0, nCoarse = 0, nCoarseFaces = 0;
    DeviceBuffer<label>  map;                                   // grid-k cell -> grid-(k+1) cell
    DeviceBuffer<label>  cOwn, cNei, cOwnerStart, cLosort, cLosortStart;  // grid-(k+1) addressing (SpMV gather)
    unsigned long long   addressingId = 0;                      // of cOwn/cNei's content, see nextDeviceAddressingId
    DeviceBuffer<label>  faceRestrict, faceFlip;               // grid-k face -> grid-(k+1) face (>=0) / -1-coarseCell
    // grid-(k+1) matrix (rebuilt by Galerkin); cLower is empty while the level has one off-diagonal (coarseLower)
    DeviceBuffer<scalar> cDiag, cUpper, cLower;
    // DETERMINISTIC GALERKIN GATHER (see the note above galDiagGatherK in device_amg.cu).
    // The inverses of map/faceRestrict, as CSR lists over the COARSE entities. Agglomeration is static
    // for the life of the mesh, so these are built once on the host and reused by every solve; they let
    // the coarse operator be assembled by a fixed-order gather instead of an atomicAdd scatter, which is
    // what makes the whole solve reproducible run to run.
    DeviceBuffer<label>  galCellStart, galCellList;             // coarse cell <- fine cells
    DeviceBuffer<label>  galDFaceStart, galDFaceList;           // coarse cell <- fine faces interior to it
    DeviceBuffer<label>  galFaceStart, galFaceList, galFaceFlipList;  // coarse face <- fine faces
    // SMOOTHED AGGREGATION (BRAE_AMG_SA)
    // The tentative prolongator (= map) smoothed by one Jacobi step P=(I-omega D^-1 A)P_tent, stored sparse (CSR by
    // fine row). Built ONCE from the geometric (face-weight) proxy Laplacian; sparsity + values are fixed, so the
    // restrict/prolong kernels stay graph-capturable. The coarse matrix is then the GENERAL Galerkin A_c=P^T A P,
    // re-evaluated each step from the current fine matrix by the precomputed RAP scatter recipe below.
    DeviceBuffer<label>  Prow, Pcol;                           // CSR rowPtr [nFine+1], col [nnz] (coarse columns)
    DeviceBuffer<scalar> Pval;                                 // CSR values [nnz]
    // ...and in single precision, for the single-precision cycle: cast once with that cycle's buffers
    // (amgCastFP32). The values are fixed for the life of the hierarchy, so neither a clone nor the disk cache
    // carries them.
    DeviceBuffer<float>  PvalF;
    // RAP scatter recipe: nTriples contributions A_c[dst] += w * A_fine[src]. src/dstKind: 0=diag 1=upper 2=lower.
    int nTriples = 0;
    DeviceBuffer<label>  rapSrcKind, rapSrcIdx, rapDstKind, rapDstIdx;
    DeviceBuffer<scalar> rapW;
    // THE SAME TWO SUMS IN A FIXED ORDER (amgSaFixedOrder): P^T by coarse row -- the fine row and the value of
    // each entry, fine rows ascending -- and the recipe above SORTED BY DESTINATION (diag, then upper, then
    // lower; the build's order within one), with where each destination's triples start. The restriction and
    // the coarse matrices were atomicAdd scatters, whose order is whichever thread arrives first: pcorr on a
    // 2-D moving mesh takes this hierarchy by default, and MEASURED 2026-10-06 two runs of the same binary
    // wrote 44 of 51 files differently on waveMakerFlap and 79 of 102 on waveMakerPiston (as shipped, 30 and
    // 66 steps), none with BRAE_PCORR_AMG=plain. Derived from the lists above and so in neither the disk
    // cache nor a comparison of two hierarchies; a clone copies them. RvalF is cast where PvalF is.
    // EACH SUM IS TAKEN IN TWO LAUNCHES: every product, one thread an entry, into the `term` buffers below;
    // then each destination's run of them added in order, one thread a destination. One launch that did
    // both -- a thread a destination, loading each term's operands as it went -- cost more than the scatter
    // it replaced. MEASURED 2026-10-06 on waveMakerPiston, the same 22 steps and 1,051 pcorr iterations in
    // every arm, ms a step, scatter / one launch / two: the coarse matrices 7.9 / 12.7 / 8.9 and the
    // iterations 75.7 / 78.9 / 78.1 at 896,000 cells (the step 745.7 / 754.1 / 748.7); the coarse matrices
    // 0.5 / 1.0 / 0.5 at the tutorial's 56,000 (the step 42.7 / 43.6 / 42.7).
    DeviceBuffer<label> Rrow;
    DeviceBuffer<label> Rfine;
    DeviceBuffer<scalar> Rval;
    DeviceBuffer<float> RvalF;
    DeviceBuffer<label> rapStart;
    DeviceBuffer<scalar> Rterm;
    DeviceBuffer<float> RtermF;
    DeviceBuffer<scalar> rapTerm;
    // ONE OFF-DIAGONAL FOR A SYMMETRIC MATRIX (amgGalerkin): an injection level coarsened only from fine matrices
    // handed with one off-diagonal has no cLower, and every reader of the lower is handed cUpper -- the same bits.
    const scalar* coarseLower() const { return cLower.size() > 0 ? cLower.data() : cUpper.data(); }
    DeviceLduView coarseView() const {
        DeviceLduView v{nCoarse, nCoarseFaces, cDiag.data(), cUpper.data(), coarseLower(), cOwn.data(), cNei.data(),
                        cOwnerStart.data(), cLosort.data(), cLosortStart.data()};
        v.addressingId = addressingId;
        return v;
    }
};

// Per-grid greedy cell coloring for the multicolor Gauss-Seidel smoother (BRAE_AMG_GS). Cells of one color share no
// face -> their GS updates are mutually independent (race-free) and read the latest neighbour values -> true GS.
// The standard cure for high-aspect-ratio anisotropy where point Jacobi/Chebyshev stall (see cf-airfoil-aero-test).
struct GridColoring {
    int nColors = 0;
    int nCells = 0;                        // of the graph coloured, with its addressing id: gsColoringFor's stale check
    unsigned long long addressingId = 0;
    DeviceBuffer<label> cells;   // grid cells reordered by color (size = grid nCells)
    DeviceBuffer<label> start;   // color offsets into cells[] (size nColors+1, host-readable copy below)
    std::vector<label>  startH;  // host copy of start (the smoother loops colors on the host, launching per color)

    // THE COLOUR-MAJOR PERMUTED LAYOUT of this grid (device_amg_smoothers.cu has the measurement).
    // gsColorT walks cells[] over the NATURAL cell numbering, so every colour launch touches every
    // cache line of every per-cell and per-face array and uses only the fraction belonging to its
    // colour. The layout below numbers the cells COLOUR-MAJOR -- colour k is rows
    // [startH[k], startH[k+1]) and cells[new] is the original index of the cell at that position --
    // and lays each row's entries out in gsColorT's own accumulation order, so a colour launch is one
    // contiguous block with no indirection.
    //
    // Lifetime. The permutation and rowStart/rowNbr/rowSrc are a function of this grid's GRAPH only,
    // so they are built once per grid per mesh (amgEnsurePermutedGSLayout) and survive the AMG binary
    // cache: the cache stores the colouring and the addressing, and this is derived from them exactly
    // as the Galerkin gather lists are, with no format change. coeff and diagP are VALUES: they are
    // re-gathered by amgGalerkin, which is where they change. bP/psiP are re-gathered by every sweep,
    // because the V-cycle's natural-layout kernels (zeroT, deviceAmul, restrict, prolong) produce and
    // consume b and x between one smooth and the next. Mutable because gsSweep takes the colouring by
    // const reference; none of it carries state between sweeps.
    mutable bool permBuilt = false;
    mutable int permCells = 0;
    mutable int permFaces = 0;
    mutable const void* permOwner = nullptr;   // the addressing the layout was built for (see above)
    mutable const void* permNei = nullptr;
    mutable DeviceBuffer<label> rowStart;      // nCells+1: row i's entries are [rowStart[i], rowStart[i+1])
    mutable DeviceBuffer<label> rowNbr;        // 2*nInternalFaces: the neighbour's NEW index
    // ...and where the entry's coefficient comes from: f >= 0 is upper[f] (the row's cell OWNS face f),
    // a negative v is lower[-1 - v] (the row's cell is that face's NEIGHBOUR). One array rather than a
    // face index plus a side byte, so the per-Galerkin gather reads 4 bytes per entry instead of 5.
    mutable DeviceBuffer<label> rowSrc;
    mutable DeviceBuffer<scalar> coeff;        // 2*nInternalFaces: gathered per Galerkin update
    mutable DeviceBuffer<scalar> diagP;        // nCells: gathered per Galerkin update
    mutable DeviceBuffer<scalar> bP, psiP;     // nCells: gathered per sweep
};

// THE MATRIX'S COUPLED PAIR (cyclic, cyclicAMI) ON EVERY GRID. The hierarchy is built on internal faces, so until
// 2026-10-04 its cycle preconditioned the two sides of a pair as uncoupled blocks and left the Krylov loop
// everything that crosses it. MEASURED on RAS/mixerVesselAMI (894,950 cells, every solve pinned at 1e-13),
// p_rgh's first four solves: 482 409 467 398 iterations, and 66 62 65 63 for the same hierarchy on the operator
// WITHOUT the pair -- the pair was the difference.
// With aggregation (a piecewise-constant prolongator) the Galerkin coarse pair is the fine one with its cells
// mapped: A_c[I][J] = sum of A[i][j] over i in I, j in J, and a cell of one side never shares an aggregate with
// one of the other (aggregates follow internal faces). So grid g holds, for each interface face, the grid-g cell
// of its own cell and of each neighbour slot; the stencil's offsets, its weights and the coefficients are the
// fine pair's own. The pair's diagonal part is already in the folded diagonal amgGalerkin coarsens.
// Refreshed at EVERY solve by amgCouplePair: the coefficients are the solve's, and a rotating AMI changes its
// stencil at every step.
struct AMGPair
{
    int n = 0;                                  // interface faces; 0 = this solve's matrix has no pair
    int nSlots = 0;                             // neighbour slots: n one-to-one, the stencil's entries for an AMI
    bool stencil = false;                       // an AMI's weighted stencil (off, w); else one slot of weight 1
    std::vector<DeviceBuffer<label>> own;       // [g][face]: the grid-g cell of the face's own cell
    std::vector<DeviceBuffer<label>> nbr;       // [g][slot]: the grid-g cell of the slot's neighbour cell
    DeviceBuffer<label> off;                    // stencil: face -> its slots, n + 1
    DeviceBuffer<scalar> w;                     // stencil weights, and in single precision
    DeviceBuffer<float> wF;
    DeviceBuffer<scalar> ifc;                   // this solve's coefficient a face, and in single precision
    DeviceBuffer<float> ifcF;
    DeviceBuffer<scalar> dense;                 // the coarsest grid's pair entries, row-major, for its dense LU
    // ON A SMALL GRID THE PAIR IS A DENSE MATRIX (single precision, n_g x n_g row-major; empty on a larger grid).
    // Every one of the pair's faces is carried on every grid unmerged, so on a grid of a few hundred cells tens
    // of thousands of atomic adds land on the same few addresses: MEASURED on RAS/mixerVesselAMI (83,656 faces),
    // what the pair adds to an iteration grid by grid, us: 23-52 on grids of 895k down to 3k cells, and 60-72 on
    // the grids of 787, 392, 195 and 97 cells. There the entries are summed once a solve into denseF and a
    // product adds a row a thread, no atomics.
    std::vector<DeviceBuffer<float>> denseF;
    // THE PAIR'S FACES BY OWN CELL, GRID BY GRID, so that a cell's faces are added in face order. Every face is
    // carried on every grid, so a coarse cell owns hundreds of them and the fine one up to six; added with
    // atomicAdd a face (pairAddT, pairDenseK) their sum's order was the threads' -- MEASURED 2026-10-07 on
    // RAS/mixerVesselAMI's pinned row: with every other pair sum ordered, two runs of one binary still wrote
    // 25 of 34 files differently on the AMG-PCG and none on the case's own solver. ownCells[g] lists the
    // grid-g cells that own a face, ownStart[g] where each one's faces begin in ownFaces[g] (face order). One
    // thread a cell adds its faces' terms in that order (pairGatherT; the dense grids' rows, pairDenseChunkT).
    // The own cells are the mesh's and the hierarchy's, so the lists are made once (byOwnAddressing,
    // byOwnFaces say for what).
    // WHERE A CELL OWNS MANY FACES THE SUM IS TAKEN IN TWO OR THREE LAUNCHES, not by one thread: every face's
    // term (a thread a face, into `term`, in the by-own order), then a cell's run of terms added in order, or
    // -- where a run is longer than PAIR_DIRECT_MAX -- each chunk of PAIR_CHUNK terms summed first and a
    // cell's chunks added in order: a fixed association all the same. One thread a cell
    // walking its faces was the first cut and it cost the solve itself: MEASURED on mixerVesselAMI, the
    // pressure solve 280 ms a step with the atomic adds and 610 with one thread a cell, all of it on the
    // grids of 25,651 down to 1,580 cells, where a few hundred cells own the pair's 83,656 faces between them
    // (grid 9's residual 3.6 -> 93.5 ms a step).
    std::vector<DeviceBuffer<label>> ownCells, ownStart, ownFaces;
    std::vector<DeviceBuffer<label>> chunkStart, cellChunk;    // [g]: a chunk's first term; a cell's first chunk
    std::vector<int> mostFaces;                                // [g]: the most faces one cell of the grid owns
    mutable DeviceBuffer<scalar> term, chunkSum;               // the work of one product, shared by the grids
    mutable DeviceBuffer<float> termF, chunkSumF;
    DeviceBuffer<scalar> strip;                                // the dense matrices' work: a strip a chunk
    DeviceBuffer<float> stripF;
    unsigned long long byOwnAddressing = 0;
    int byOwnFaces = 0;
    unsigned long long epoch = 0;               // moves when a buffer above does: what a captured cycle compares
};

// THE COARSEST SOLVE'S ALTERNATIVES (BRAE_AMG_COARSE_SOLVE, an experiment on perf/amg-coarse-solve):
// lu applies coarseLU with coarseLUSolveKernel; tri the same factors by one warp; inverse (the default,
// device_amg_coarse_default.cuh) A^-1 formed at the factorisation and applied as a product, the LU's substitutions
// where its check finds it unsafe; cholesky L L^T where the level is SPD, the LU
// otherwise (decided on the device, so it holds inside a captured graph). Prepared beside the LU, outside
// every capture; same lifecycle as coarseLU.
enum class CoarseSolveKind { LU = 0, Tri = 1, Inverse = 2, Cholesky = 3 };
struct CoarseDirect
{
    CoarseSolveKind kind = CoarseSolveKind::LU;
    int n = 0;
    DeviceBuffer<scalar> fc;                                    // the LU, column-major (tri, and cholesky's fallback)
    DeviceBuffer<scalar> f2;                                    // A^-1 row-major (inverse), L and L^T column-major (cholesky)
    DeviceBuffer<scalar> work;                                  // cholesky's working matrix where it does not fit in shared
    DeviceBuffer<int> perm;                                     // the LU's interchanges as one gather
    DeviceBuffer<int> chol;                                     // 1 where cholesky factorised the level
    DeviceBuffer<int> unsafe;                                   // inverse: 0, or why its solves take the LU (1 floored, 2 not finite, 3 probes)
    DeviceBuffer<scalar> probe;                                 // inverse: the check's two vectors' scratch
};

// WHAT A HIERARCHY'S BUILD LEAVES OFF THE DEVICE (buildAMG's lean form; a memory census of a 16.6 M-cell partition).
//   faceRestrict  each level's faceRestrict and faceFlip, read on the device by nothing but the disk cache, the clone and their
//                 comparison (the Galerkin reads the gather lists made from them on the host): 0.57 GiB on that partition
//   symmetric     each level's galFaceFlipList, which only a fine matrix with two off-diagonals reads: every Galerkin of this
//                 hierarchy is handed one (amgGalerkin refuses another), so no level takes a cLower
//   coarseRows    a coarse grid that gets the double cycle's rows (BRAE_AMG_CSR64_BELOW) gets them from the host's build and keeps
//                 no face addressing on the device, which nothing reads once its rows are made; the coarsest grid keeps its own
//                 for its dense factorisation
struct AMGBuildLean
{
    bool faceRestrict = false;
    bool symmetric = false;
    bool coarseRows = false;
    bool any() const { return faceRestrict || symmetric || coarseRows; }
};

struct AMGData {
    int nFine = 0;
    // what the build left off the device (AMGBuildLean); none for every hierarchy built the usual way
    AMGBuildLean lean;
    std::vector<AMGLevel> level;                                // level[k]: grid k -> grid k+1 (+ grid k+1's matrix)
    std::vector<GridColoring> coloring;                         // coloring[g] for smoothed grid g (0=fine .. nLevels-1); GS only
    std::vector<DeviceBuffer<scalar>> vAx, vR, vX, vB, vD, vPc; // V-cycle scratch per grid (vD = Chebyshev dir; vPc = prolonged corr.)
    std::vector<scalar> lambdaMax;                             // per-grid lambda_max(D^-1 A) for the Chebyshev smoother
    bool spectrumReady = false;                                // estimated once (D^-1 A is diagonal-scale invariant -> stable)
    bool gsSmooth = false;                                      // multicolor Gauss-Seidel smoother (BRAE_AMG_GS) instead of weighted-Jacobi
    bool saSmooth = false;                                      // smoothed aggregation (BRAE_AMG_SA): sparse smoothed P + general RAP coarse operator
    // THE HIERARCHY HOLDS THE CALLER'S COUPLED PAIR ITSELF: it was agglomerated over [internal faces | interface
    // entries] and its coarse matrices are made from both (DeviceSimpleSolver -- simpleFoam, pimpleFoam). Set by
    // that builder; amgCouplePair then carries nothing. A pair carried a SECOND time on the coarse grids leaves
    // the cycle no positive-definite preconditioner: tests/test_mean_velocity_force.cu's undriven duct, two
    // pressure solves of 100 ended after 1,000 iterations at residuals 3.4e+02 and 9.5e+04 and the mean velocity
    // was 11,116 after 50 steps where it decays to 0.437 -- found by the full suite 2026-10-08, there since the
    // pair went onto every grid for interFoam (2026-10-04).
    bool pairInCoarseMatrices = false;
    bool corrScaling = false;                                  // OF-GAMG coarse-correction scaling (nonlinear precond -> needs flexible CG)
    DeviceBuffer<scalar> sScNum, sScDen, sScAlpha, sZrOld;     // correction-scaling + flexible-CG scalars (device-resident, graph-safe)
    DeviceBuffer<scalar> wA, rA;                                // persistent V-cycle out/in (fixed addrs -> graph valid)
    DeviceBuffer<scalar> sWArA, sWArAold, sPap, sAlpha, sNegAlpha, sBeta, sResNorm;  // device-resident PCG scalars (1 each)
    // #7 MIXED PRECISION (BRAE_AMG_FP32): FP32 mirrors of every level matrix + work vectors so the BW-bound V-cycle
    // (SpMV+smoother) moves half the bytes. The outer Krylov + residual stay FP64 (accuracy preserved); the coarsest
    // solve casts back to FP64. Index g = grid g (0=fine, g>=1 = level[g-1].coarseView()).
    std::vector<DeviceBuffer<float>> fDiag, fUpper, fLower;     // FP32 matrices per grid
    std::vector<DeviceBuffer<float>> vAxF, vRF, vXF, vBF;       // FP32 V-cycle work vectors per grid
    bool fp32Alloc = false;
    // THE FINE COEFFICIENTS THE COARSE MATRICES WERE LAST BUILT FROM (amgGalerkinKept), for a caller whose
    // matrix often comes back the same -- a PISO corrector after the first in a step solves the first one's
    // matrix (amgFineCompare has the measurement). keptDiffers is the comparison's answer on the device.
    // fp32Current: the single-precision copies were cast since the last Galerkin; fp32Stands: the caller found
    // the fine matrix unchanged (amgGalerkinStands), so the next amgCastFP32 has nothing to cast.
    DeviceBuffer<scalar> keptDiag, keptUpper, keptLower;
    DeviceBuffer<int> keptDiffers;
    bool keptValid = false;
    bool fp32Current = false;
    bool fp32Stands = false;
    // amgGalerkin has run on this hierarchy: a cycle captured since may hold its levels' coarse views
    // (amgTakeCoarseLower)
    bool galerkinRun = false;
    // FP-12: the FP32 SpMV's operand, per grid, as ONE contiguous row instead of two indirections.
    // csrRow[g] is nCells+1 offsets; csrCol[g] the column of each entry; csrVal[g] its FP32 value;
    // csrSrc[g], only under BRAE_AMG_CSR_SRC=1, says where that value comes from in the FP64 face arrays (f for
    // upper[f], -(f+1) for lower[f]); otherwise amgCastFP32 refills the values through the grid's own addressing
    // (csrGatherFacesK), in one pass per grid either way. The entries of a row are the
    // cell's owner faces in ownerStart order and then its neighbour faces in losort order -- the exact
    // sequence amulFK sums in, so the arithmetic and the bits are unchanged. Empty for grids that keep
    // the face form (see amgCsrBelow).
    std::vector<DeviceBuffer<label>> csrRow, csrCol, csrSrc;
    std::vector<DeviceBuffer<float>> csrVal;
    bool csrBuilt = false;
    // THE DOUBLE CYCLE'S ROW LAYOUT, on every coarse grid under BRAE_AMG_CSR64_BELOW cells (off by default, the private build's setting;
    // device_amg_vcycle.cu's amgGatherCsr64), and on the finest grid (index 0, amgGatherFineCsr64, BRAE_AMG_FINE_CSR): each row is the
    // cell's faces in increasing face index, amulKernel's order, so the same bits as that kernel; csr64Src says where each value comes
    // from (f: upper[f], -(f+1): lower[f]). The finest grid's rows belong to the view they were made from (csr64FineKey, its
    // ownerStart, and its size), and its values are gathered again at every solve
    std::vector<DeviceBuffer<label>> csr64Row, csr64Col, csr64Src;
    std::vector<DeviceBuffer<scalar>> csr64Val;
    bool csr64Built = false;
    const label* csr64FineKey = nullptr;
    int csr64FineCells = 0;
    int csr64FineFaces = 0;
    bool csr64FineFilled = false;
    // BRAE_MEMX_PRESS_FINE_SRC: the finest grid keeps no csr64Src; each row's walk of its faces fills it
    bool csr64FineMerged = false;
    // amgReleaseValues: the values are with the pool, and the sizes to take them again at, in amgForEachValue's order
    bool valuesReleased = false;
    std::vector<std::size_t> releasedSizes;
    // the caller's matrix and right-hand side keep their addresses, so the PCG graph reads them in place
    bool pcgFeed = false;
    // which cycle's work vectors amgReleasePcgUnreadScratch kept
    enum class ScratchKept
    {
        all,
        doubleCycle,
        singleCycle
    };
    ScratchKept scratchKept = ScratchKept::all;
    // the single-precision cycle forms each residual in vAxF: no vRF is made
    bool residualInProduct = false;
    // BRAE_MEMX_PAMG3_VALUES: the cycle's values go back to the pool after each solve (amgParkSolveValues) and amgGalerkin takes
    // them again; BRAE_MEMX_PAMG3_KRYLOV: the PCG's pA, Ax, wA and rA the same way. The sizes they were handed back at
    bool parkValues = false;
    bool parkKrylov = false;
    bool valuesParked = false;
    std::vector<std::size_t> parkedSizes;
    std::unique_ptr<AMGGraphCache> gcache;                      // cached V-cycle graph (capture once, replay)
    std::unique_ptr<AMGGraphCache> gcacheF;                     // cached FP32 V-cycle graph (#7 mixed precision)
    std::unique_ptr<PCGGraphCache> pcgCache;                    // cached device-resident PCG WHILE-body graph (#6); per-solver lifetime
    // DIRECT COARSEST SOLVE (BRAE_AMG_COARSE_LU, on by default; device_amg_detail.cuh has the design).
    // The dense LU of the coarsest matrix, refreshed by amgGalerkin -- the one point where the coarse
    // coefficients change, and, as with the permuted GS coefficients, the one point outside every graph
    // capture. coarseLUn is the level size it was factorised for, and 0 when there is no factorisation
    // (level too big, flag off, or amgGalerkin not yet run): the V-cycle dispatch tests it against the
    // grid it is about to solve and falls through to the iterative coarsest solvers when they differ.
    AMGPair pair;                                               // the solve's coupled pair on every grid
    DeviceBuffer<scalar> coarseLU;                              // n*n row-major, L (unit diagonal) and U in place
    DeviceBuffer<int>    coarsePiv;                             // n row interchanges, in factorisation order
    int coarseLUn = 0;
    CoarseDirect coarseDirect;                                  // the coarsest solve's alternative (BRAE_AMG_COARSE_SOLVE)
    int nCoarse = 0, nCoarseFaces = 0;                          // back-compat: the FIRST coarse level (level[0])
    int nLevels() const { return static_cast<int>(level.size()); }
    DeviceLduView coarseView() const { return level.front().coarseView(); }   // first coarse level (for #7b tests)
};

// Build the multi-level agglomeration hierarchy (host, once) from the fine internal addressing + face weights (|Sf|).
// `smoothedAggregation`: null takes the BRAE_AMG_SA switch; a caller that wants one hierarchy smoothed and
// another not (interFoam's pcorr against its p_rgh) says so here.
AMGData buildAMG(const std::vector<label>& fineOwner, const std::vector<label>& fineNei,
                 const std::vector<scalar>& faceWeights, int nFine, const bool* smoothedAggregation = nullptr);
// The same hierarchy with less of its build kept on the device (AMGData::lean), for a caller that cycles it in double precision
// with the injection Galerkin and never caches, clones or compares it; the same numbers from every grid. Refused for a smoothed
// hierarchy. The parts a lean hierarchy lacks are refused by name where they would be read (writeAMGCache, cloneAMG,
// firstAMGDifference, amgGalerkin with two off-diagonals, amgCastFP32)
AMGData buildAMG(
    const std::vector<label>& fineOwner,
    const std::vector<label>& fineNei,
    const std::vector<scalar>& faceWeights,
    int nFine,
    const bool* smoothedAggregation,
    const AMGBuildLean& lean);
// The plain hierarchy's pairwise passes a level for a fine grid of `nFine` cells: BRAE_AMG_MERGE where set, else
// one -- or two at `cellsOrFewer` cells or fewer once a solver has asked for the small-mesh rule (device_amg.cu).
void amgMergeSmallMeshes(int cellsOrFewer);
int amgMergeFor(int nFine);

// AMG hierarchy cache (the "partition" step): the agglomeration is static per mesh -> serialize the STRUCTURE so a
// warm run reloads it instead of re-agglomerating. Only the structure is cached (cDiag/cUpper/cLower VALUES are
// Galerkin-rebuilt each step).
// THE FILE IS KEYED ON WHAT THE HIERARCHY IS A FUNCTION OF (amgHierarchySignature): the internal faces' owner,
// neighbour and weights, the cell count, plain or smoothed aggregation, the build's parameters (BRAE_AMG_TARGET,
// _MERGE, _SOC, _GS) and AMG_BUILD_VERSION. It was keyed on nothing -- a caller compared two sizes, or the
// file's date with the owner file's -- so a file of another mesh with the same counts, or one written by a build
// whose agglomeration has since changed, was loaded. That is harmless to the answer only while the structure
// fits the mesh; a smoothed hierarchy's prolongator and RAP recipe are VALUES of the mesh it was built on.
// A plain and a smoothed hierarchy of one mesh are two files (amgCachePath).
enum class AMGCacheRead
{
    loaded,
    absent,
    otherMeshOrBuild,
    unreadable
};
unsigned long long amgHierarchySignature(
    const std::vector<label>&  fineOwner,
    const std::vector<label>&  fineNei,
    const std::vector<scalar>& faceWeights,
    int                        nFine,
    bool                       smoothedAggregation);
std::string amgCachePath(
    const std::string& cacheDir,
    bool               smoothedAggregation);
// Written beside its final name and renamed into place, so a run that is stopped or a disk that fills leaves no
// half file behind; false (and nothing left) when it could not be written whole.
bool writeAMGCache(
    const AMGData&     A,
    const std::string& path,
    unsigned long long signature);
// `compareSignature` false is a gate's CONTROL (BRAE_CONTROL_AMG_CACHE_STALE): the file is read whatever it is of
AMGCacheRead readAMGCache(
    const std::string& path,
    AMGData&           A,
    unsigned long long signature,
    bool               smoothedAggregation,
    bool               compareSignature = true);
// A SECOND HIERARCHY OF THE SAME STRUCTURE, copied device to device: what loadAMGCache does through a file,
// without the file or the host. The copy's levels take addressing ids of their own, as a build's do, and its
// per-solve state (the smoother's spectrum, the captured graphs, the coarse matrices' values) starts fresh.
AMGData cloneAMG(const AMGData& A);
// the first part of the two hierarchies' STRUCTURE that differs, or null: the check a clone is held to
const char* firstAMGDifference(const AMGData& A, const AMGData& B);
// Build the hierarchy, or reload it from cacheDir where the file there is THIS mesh's and this build's (the
// signature above). writeCache persists a build. `smoothedAggregation` as buildAMG's; `how` says what the cache
// held. BRAE_CONTROL_AMG_CACHE_CHECK=1 builds as well after a load and compares every buffer of the structure.
AMGData buildOrLoadAMG(const std::vector<label>& fineOwner, const std::vector<label>& fineNei,
                       const std::vector<scalar>& faceWeights, int nFine, const std::string& cacheDir,
                       bool writeCache, const bool* smoothedAggregation = nullptr,
                       AMGCacheRead* how = nullptr);

// Galerkin: rebuild the coarse matrix coefficients from the current fine matrix (diag/upper/lower).
void amgGalerkin(AMGData& A, const DeviceBuffer<scalar>& fineDiag, const DeviceBuffer<scalar>& fineUpper,
                 const DeviceBuffer<scalar>& fineLower);
// The same from the fine coefficients wherever they are on this GPU (nFineFaces upper and lower values; upper == lower hands one
// off-diagonal): for a caller that keeps no copy of its own
void amgGalerkin(
    AMGData& A,
    const scalar* fineDiag,
    const scalar* fineUpper,
    const scalar* fineLower,
    int nFineFaces);

// THE SAME MATRIX AGAIN. In a PISO loop every corrector after the first of a step solves the first one's
// matrix, bit for bit: rAU and the mesh have not changed, only the source has. MEASURED 2026-10-06 by
// comparing each solve's three arrays with the solve before's: 28 of 56 solves on stokesII (two correctors),
// 60 of 90 on damBreak, angledDuct, waveMakerFlap, capillaryRise and weirOverflow (three). Those solves were
// rebuilding every coarse matrix and casting every grid again: about forty launches on a ten-grid hierarchy,
// 0.17 ms a solve on stokesII's 27,500 cells net of the comparison and its read (the step 7.97 -> 7.80 ms).
//   amgFineCompare    launches the comparison of these coefficients with the kept ones, as bit patterns, and
//                     returns where its answer will be on the device (an int: 0 the same, 1 not); null when
//                     nothing is kept or the sizes differ, which is "build".
//   amgGalerkinKept   amgGalerkin, and the coefficients kept for the next comparison.
//   amgGalerkinStands the caller read 0: the coarse matrices stand, and so do the single-precision copies of
//                     the last cast. The view the solve is then handed must be that same matrix.
// A plain amgGalerkin drops the kept copy, so a caller that never asks pays nothing and reuses nothing.
const int* amgFineCompare(
    AMGData& A,
    const DeviceBuffer<scalar>& fineDiag,
    const DeviceBuffer<scalar>& fineUpper,
    const DeviceBuffer<scalar>& fineLower);
void amgGalerkinKept(
    AMGData& A,
    const DeviceBuffer<scalar>& fineDiag,
    const DeviceBuffer<scalar>& fineUpper,
    const DeviceBuffer<scalar>& fineLower);
void amgGalerkinStands(AMGData& A);

// THE COLOUR-MAJOR PERMUTED GAUSS-SEIDEL LAYOUT (GridColoring above; device_amg_smoothers.cu has the
// build, the sweep and the measurement). Public because tests/test_gpu_amg.cu holds the two sweeps
// together, checks the addressing against the level's own matvec, and corrupts a layout to prove the
// checker sees it; the V-cycle itself only ever calls gsSweep.

// Build grid g's permuted layout from the matrix it will be swept with, and gather its coefficients
// once, if it is not already current for that addressing. Cheap (two pointer compares) when warm.
// Throws, naming itself, when the colouring's sizes are not the matrix's -- a colouring swept over a
// grid it was not built for is a data race that no residual can see. Returns false, without building,
// when called with a stream capture in progress and no layout yet: the build reads the addressing back
// to the host, which a capture cannot record, so the caller falls back to the indirection sweep (the
// same bits, see below) rather than baking a half-built layout into a graph.
bool amgEnsurePermutedGSLayout(const GridColoring& gc, const DeviceLduView& A);

// The permuted coefficients (coeff) and diagonal (diagP) of one grid, from the matrix values that grid
// was just Galerkin-updated to. A no-op when the layout is not built. Called once per outer iteration
// from amgGalerkin -- the one point where the coefficients change, and the one point outside every
// graph capture: a "have I gathered this solve" host test evaluated INSIDE a captured V-cycle bakes its
// answer into the graph, and every replay would then smooth with the coefficients of the iteration the
// graph was captured in.
void amgGatherPermutedGSCoeffs(const GridColoring& gc, const scalar* diag, const scalar* upper, const scalar* lower);

// One multicolour Gauss-Seidel sweep, the two layouts. Same operands in the same order per row, so the
// same bits (test arm (a)); gsSweep picks between them on BRAE_AMG_GS_PERM. The permuted one refuses
// (throws) a layout that is not current for A.
void amgGSSweepPermuted(const DeviceLduView& A, const DeviceBuffer<scalar>& b, DeviceBuffer<scalar>& x,
                        const GridColoring& gc, bool forward);
void amgGSSweepIndirect(const DeviceLduView& A, const DeviceBuffer<scalar>& b, DeviceBuffer<scalar>& x,
                        const GridColoring& gc, bool forward);

// Apsi = A psi computed THROUGH the permuted layout (the gathered coefficients and row entries the
// sweep reads), written back to the natural numbering. Its per-row summation is amulKernel's
// (device_spmv.cu: the diagonal, then the faces in increasing face index, owned and neighboured
// interleaved -- a merge of the row's two runs, which the sweep keeps in gsColorT's order), so it is the
// same bits as deviceAmul on a sound layout -- which is what makes it a test of the ADDRESSING. Throws as the sweep does. It writes the
// colouring's per-sweep scratch (bP/psiP), which every sweep rewrites anyway, so it must not be called
// between a sweep's gather and its colour launches -- a diagnostic, not a solver call.
void amgPermutedLayoutAmul(const GridColoring& gc, const DeviceLduView& A,
                           const DeviceBuffer<scalar>& psi, DeviceBuffer<scalar>& Apsi);

// The layout's own fail-proof, run on the built layout read back from the device: cells[] is a
// bijection of [0, nCells), the colour ranges tile it, each row carries exactly the entries its cell
// owns and neighbours in gsColorT's order, every entry names the right face and side, and no entry
// names a cell of the row's own colour. Returns "" when the layout is sound, else what is wrong,
// naming the offending row or entry. The builder runs the same check on its host arrays before it
// uploads anything.
std::string amgCheckPermutedGSLayout(const GridColoring& gc, const DeviceLduView& A);

// AMG-preconditioned CG (the V-cycle replaces the Jacobi preconditioner). Same solution as deviceJacobiPCG.
// captureVcycle: record the (host-scalar-free) V-cycle into a CUDA graph and replay it each PCG iteration, same
// result, far less host launch overhead. WIN ONLY when captured once and replayed many times (a long solve with
// stable buffers): measured 1.44-1.54x on a standalone solve. In a SIMPLE loop the pressure buffers change every
// step, so per-solve re-instantiate costs more than it saves -> default OFF; the loop needs persistent buffers +
// a cached graph exec (cudaGraphExecUpdate) to benefit, which is the follow-up.
// checkEvery: read the residual norm to the host (the one per-iter host sync left after the device-resident
// scalars) only every K iterations instead of every iteration. K>1 cuts (K-1)/K of the PCG host syncs AND skips the
// residual reduction on non-check iters, at the cost of overshooting true convergence by < K iters (extra V-cycles,
// which only make the solution MORE converged). NOT bit-identical to K=1 (the iteration count changes) -> default 1
// so all direct-solver callers stay exactly per-iter; the SIMPLE loop opts into K>1 (validated vs OpenFOAM).
// corrScaling: enable OF-GAMG coarse-correction scaling in the V-cycle (a per-level line-search that fixes the
// unsmoothed-aggregation correction magnitude, the dominant cycle-count lever at scale). It makes the
// preconditioner NONLINEAR, so it switches the Krylov accelerator to flexible CG (Polak-Ribiere+ beta). Default
// false -> plain injection + standard CG (bit-identical to before); the SIMPLE loop opts in (validated vs OpenFOAM).
DeviceSolverPerf deviceAMGPCG(const DeviceLduView& Afine, AMGData& amg, const DeviceBuffer<scalar>& b,
                              DeviceBuffer<scalar>& psi, scalar normFactor, scalar tol, scalar relTol, int maxIter,
                              bool captureVcycle = false, int checkEvery = 1, bool corrScaling = false,
                              int minIter = 0);
// the same solve with the normFactor on the device (item 66)
DeviceSolverPerf deviceAMGPCG(const DeviceLduView& Afine, AMGData& amg, const DeviceBuffer<scalar>& b,
                              DeviceBuffer<scalar>& psi, const scalar* dNormFactor, scalar tol, scalar relTol, int maxIter,
                              bool captureVcycle = false, int checkEvery = 1, bool corrScaling = false,
                              int minIter = 0);


// z = M^-1 r : one symmetric AMG V-cycle applied as a PRECONDITIONER (the V-cycle factored out of deviceAMGPCG).
// Used by the distributed Krylov (deviceParallelAMGPCG) to precondition each rank's LOCAL block with AMG -- the
// V-cycle is internal-face only, so it omits the processor interface (block-Jacobi/additive-Schwarz: the outer
// distributed matvec supplies the interface coupling). amg must be built (buildAMG) and current (amgGalerkin).
// captureVcycle: replay the V-cycle from a cached CUDA graph (keyed on A.diag) instead of launching every kernel,
// removing the launch overhead of the V-cycle's many small kernels. Default false (direct launch).
void amgVCycleApply(AMGData& amg, const DeviceLduView& A,
                    const DeviceBuffer<scalar>& r, DeviceBuffer<scalar>& z, bool captureVcycle = false);

// THE FINEST GRID'S ROW LAYOUT (BRAE_AMG_FINE_CSR, on by default, 0 the fallback): A's rows made once for its addressing and its
// values gathered from A's upper and lower, which a caller does at every solve before any captured graph replays (the values change
// in their buffers from one system to the next). The V-cycle's finest-grid products and amgFineAmul then read the rows: amulKernel's
// sum in its order, so the same bits. On an LDU view of 2.9 M cells a GH200 took 113.6 us a product in amulKernel and 98.3 in the
// rows (6.1 M: 238.7 and 205.7; private bench, JUPITER job 2738781), the gather about one product. Not for a view with coupled
// faces (a cyclic's or AMI's terms are deviceAmul's): it keeps amulKernel
void amgGatherFineCsr64(AMGData& amg, const DeviceLduView& A);
// BRAE_POOL_STATS census (2026-11-21): every buffer of a hierarchy, and of a matrix held beside one, by name and grid, to stderr
void amgMemoryReport(const AMGData& A, const char* who, const char* when);
void lduMemoryReport(const DeviceLduMatrix& M, const char* who, const char* when);
// the V-cycle's work vectors the direct double-precision cycle of a symmetric matrix never reads, released (device_amg_vcycle.cu);
// the bytes handed back, 0 when a smoother or form in force reads them
std::size_t amgReleaseUnreadScratch(AMGData& amg);

// ...in its two parts, for a caller that captures the fill. amgPrepareFineCsr64 makes the rows for A outside any capture and says
// whether they serve it; amgFillFineCsr64 is one launch, which a capture holds: at every replay it reads the upper and lower the
// capture baked, as a captured amulKernel would, so a graph keyed wrongly reads stale coefficients in either form
bool amgPrepareFineCsr64(AMGData& amg, const DeviceLduView& A);
void amgFillFineCsr64(AMGData& amg, const DeviceLduView& A);
// THE ROWS FROM THE HOST'S ADDRESSING, for a matrix that keeps no face addressing on the device (A's owner, nei and losort may be
// null; its ownerStart is the rows' key, as amgPrepareFineCsr64's): the same rows as amgPrepareFineCsr64 makes from the device, and,
// given the coefficients, their values gathered on the host, the same doubles. Throws where amgPrepareFineCsr64 would keep
// amulKernel (BRAE_AMG_FINE_CSR=0, a coupled pair, no faces, rows of another size held): such a matrix has no amulKernel to keep
void amgPrepareFineCsr64Host(
    AMGData& amg,
    const DeviceLduView& A,
    const std::vector<label>& owner,
    const std::vector<label>& nei,
    const std::vector<scalar>* upper,
    const std::vector<scalar>* lower);
// amgFillFineCsr64 from the coefficients wherever they are on this GPU, for a matrix that keeps none of its own: one launch
void amgFillFineCsr64From(
    AMGData& amg,
    const DeviceLduView& A,
    const scalar* upper,
    const scalar* lower);
// THE RESIDUAL IN PLACE (device_amg_vcycle.cu): every grid's vR released, the direct double cycle then forming each grid's residual
// in vAx (b - A x, the same expression) and restricting it from there; vAx is next written by the post-smooth's product. The bytes
// handed back, 0 (nothing released) where a form in force reads vR or vAx after the restriction: the scaled coarse correction, the
// Chebyshev spectrum estimate, the fused level products, the single-precision cycle
std::size_t amgReleaseResidualScratch(AMGData& amg);
// Before the first solve: release the work vectors neither the cycle in force nor deviceAMGPCG reads (`unread`), and form each
// grid's residual in its product's vector (`residual`). Returns the bytes; a cycle that reads a released vector throws
bool amgPcgScratchReleasable(
    const AMGData& amg,
    bool corrScaling);
std::size_t amgReleasePcgUnreadScratch(
    AMGData& amg,
    bool corrScaling,
    bool unread,
    bool residual);
// Once the disk cache is written: release faceRestrict and faceFlip, which only the cache writer and the clone read.
// Returns the bytes, 0 for a smoothed hierarchy
std::size_t amgReleaseFaceRestrict(
    AMGData& amg);
// THE VALUES BETWEEN TWO SYSTEMS (device_amg_vcycle.cu), for a caller that, for every system, takes them again (amgTakeValues), runs
// amgGalerkin and fills the finest rows before any cycle, and keys any graph it captures on amgValueKey: every coarse grid's matrix
// (cDiag, cUpper, cLower), every grid's rows' values (csr64Val) and every grid's V-cycle work vectors (vAx, vR, vX, vB, vD, vPc), each
// written whole before it is read in every system, handed back to the pool. The structure (maps, gather lists, rows, addressing) and
// the coarsest grid's factorisation stay. The bytes handed back. Until amgTakeValues, amgGalerkin, amgVCycleApply and the rows' fills
// refuse the hierarchy by name
std::size_t amgReleaseValues(AMGData& amg);
// whether amgReleaseValues takes this hierarchy (it refuses the forms named above): asked before any value is handed back
bool amgValuesReleasable(const AMGData& amg);
// the same buffers at the sizes they were handed back at; what they hold is undefined until the refresh writes it
void amgTakeValues(AMGData& amg);
// the cycle the environment asks for is the direct weighted-Jacobi one: no Gauss-Seidel, two-stage Gauss-Seidel, Chebyshev
// smoother or smoothed aggregation (BRAE_AMG_GS, BRAE_AMG_TSGS, BRAE_CHEBYSHEV, BRAE_AMG_SA)
bool amgJacobiCycle();
// the finest grid's row layout serves the products where a view can have it (BRAE_AMG_FINE_CSR unset or not 0)
bool amgFineRowsOn();
// some coarse grid can get the double cycle's row layout (BRAE_AMG_CSR64_BELOW above 0); at 0 a lean hierarchy has no coarse rows to make
bool amgCoarseRowsOn();
// the device addresses of those buffers, appended to `key` in a fixed order, for a captured graph that reads them
void amgValueKey(
    const AMGData& amg,
    std::vector<const void*>& key);
// THE VALUES BETWEEN TWO SOLVES IN EITHER PRECISION (BRAE_MEMX_PAMG3_VALUES): every coarse grid's matrix, each grid's rows'
// values and work vectors, and the single-precision copies and work vectors, each written whole before it is read in every
// solve, handed back to the pool at the solve's end with its address kept (DeviceBuffer::park); amgGalerkin takes them again
// first. A captured graph that names them is rewritten where one comes back elsewhere (amgMovableBuffers). The structure and
// the coarsest grid's factorisation stay. Not for the forms that keep values across solves: a smoothed hierarchy, a
// Gauss-Seidel or Chebyshev smoother, the scaled coarse correction, coarse rows, and a caller that lets the coarse matrices
// stand (amgGalerkinStands)
bool amgSolveValuesParkable(
    const AMGData& amg,
    bool corrScaling);
std::size_t amgParkSolveValues(
    AMGData& amg);
void amgTakeSolveValues(
    AMGData& amg);
// the buffers a captured cycle of this hierarchy reads that a solve may find at another address, in a fixed order
void amgMovableBuffers(
    const AMGData& amg,
    GraphBuffers& out);

// FUSED LEVEL PRODUCTS in the double weighted-Jacobi cycle (device_amg_vcycle.cu), set by a caller before it captures a cycle:
// 0 off (the default, and every caller's here), 1 on (the same arithmetic, the product's row sum not written out), 2 the CONTROL,
// deliberately wrong (the post-smooth's row summed from its last entry). A captured cycle keeps the mode it was captured with: no
// graph cache is keyed on it. Gate: tests/test_amg_fused_level_products.cu
void amgFusedLevelProducts(
    int mode);
int amgFusedLevelProductsMode();

// y = A x on the finest grid: the rows of amgGatherFineCsr64 when they are A's, deviceAmul otherwise
void amgFineAmul(AMGData& amg, const DeviceLduView& A, const DeviceBuffer<scalar>& x, DeviceBuffer<scalar>& y);

// THE ASYMMETRIC V-CYCLE (upper != lower: the transonic pressure equation's fvm::div(phid, p)).
//
// The HIERARCHY needs nothing: buildAMG agglomerates on the face weights alone and never sees the matrix,
// and amgGalerkin already takes OpenFOAM's asymmetric branch, producing both cUpper and cLower with the
// owner/neighbour flip (GAMGSolverAgglomerateMatrix.C:135-170's `if (fineMatrix.hasLower())` path). What is
// NOT valid for an asymmetric operator is the coarsest SOLVE -- deviceCoarsePCG is a conjugate gradient,
// whose step length presumes p.Ap is an A-norm -- and three of the V-cycle's options. So `asymmetric` is a
// SOLVE-TIME argument, not a property of the built hierarchy: the same cached hierarchy serves both.
//
// vcycleAt keeps its 5-argument symmetric entry point (the callers in device_amg.cu / device_amg_pcg.cu
// declare it themselves and are unchanged); this 6-argument overload is the one to call with
// asymmetric = true. It is an OVERLOAD rather than a defaulted parameter because those local declarations
// would otherwise make every existing 5-argument call ambiguous.
void vcycleAt(int g, AMGData& amg, const DeviceLduView& Ag, const DeviceBuffer<scalar>& bg,
              DeviceBuffer<scalar>& xg, bool asymmetric);

// The smoothed hierarchy's fixed-order lists of one level (AMGLevel::Rrow .. rapTerm), from its prolongator and
// its triple-product recipe as they stand on the device; the recipe's five lists are put in destination order
// where they are not already (the build hands them over in its own; a file read back holds them sorted, and
// the cache's signature says so -- amgHierarchySignature). Run wherever those are set: the build, the disk
// cache's load. One download of each list and two counting sorts on the host, once a hierarchy.
void amgSaFixedOrder(AMGLevel& L);
// BRAE_CONTROL_AMG_SA_SCATTER=1: the two atomicAdd scatters as they were -- the arm the fixed order is held to,
// and the timing's other arm. BRAE_CONTROL_AMG_SA_GATHER_REVERSED=1: each sum taken from its last term to its
// first -- a gate's control, another fixed order, which the written files have to show.
inline bool amgSaScatter()
{
    static const bool on = std::getenv("BRAE_CONTROL_AMG_SA_SCATTER") != nullptr;
    return on;
}

inline bool amgSaGatherReversed()
{
    static const bool on = std::getenv("BRAE_CONTROL_AMG_SA_GATHER_REVERSED") != nullptr;
    return on;
}

// The refusals the asymmetric V-cycle makes, one std::runtime_error per option, each naming itself and
// what to set instead. Exposed (rather than left inside vcycleAt) so a test can exercise each one; vcycleAt
// calls exactly this with (useChebyshev(), amg.corrScaling, amg.saSmooth). A no-op when nothing is set.
void amgRefuseAsymmetric(bool chebyshev, bool corrScaling, bool smoothedAggregation);

// The pair of this solve's matrix `A` carried onto every grid of `amg` (AMGPair), and the coarsest grid's dense
// factorisation redone with the pair's entries in it. Called by deviceAMGPCG at every solve, after the caller's
// amgGalerkin and outside every graph capture. A view without a pair clears it. Not carried, as before: a
// smoothed-aggregation hierarchy (its prolongator is not an aggregate map) and BRAE_CONTROL_AMG_PAIR_UNCOUPLED=1.
void amgCouplePair(AMGData& amg, const DeviceLduView& A);

// WHICH CYCLE a solve's preconditioner runs: the single-precision one (vcycleAtF) unless BRAE_AMG_FP32=0 or the
// smoother is one only the double-precision cycle has (multicolour GS, Chebyshev). THE ONE PLACE that decides
// -- the captured loop, the plain loop and the distributed apply each asked the same question in their own
// words, and a smoothed-aggregation hierarchy was excluded in each.
bool amgSinglePrecisionCycle(const AMGData& amg);

// Prepare the FP32 mixed-precision V-cycle for this solve: cast the (Galerkin-updated) matrices to FP32 mirrors.
// Call ONCE per solve before the amgVCycleApply loop; after it, amgVCycleApply runs FP32 automatically. No-op
// unless BRAE_AMG_FP32 (default on) and the default smoother (GS/Chebyshev stay FP64): amgSinglePrecisionCycle.
void amgPrepareFP32(AMGData& amg, const DeviceLduView& A);

class DeviceHalo;   // fwd (parallel/pstream/device_halo.cuh)

// DISTRIBUTED whole-loop graph PCG: the entire steady-state PCG WHILE body captured once into a conditional CUDA
// graph and replayed on-device (no per-iteration host launches), with deviceParallelAmul (halo) + on-stream
// NVSHMEM reduces INSIDE the captured body. Real-multi-GPU only (1 PE/GPU; the MPG host-MPI reduce fallback is
// not graph-capturable). Captures once per run only if the caller holds psi/matrix buffers persistent.
DeviceSolverPerf deviceParallelAMGPCGGraph(
    const DeviceLduView& A, AMGData& amg, DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& b, DeviceBuffer<scalar>& psi,
    scalar normFactor, scalar tol, scalar relTol, int maxIter);

// #7 (clusters+DSM): the coarse-level weighted-Jacobi solve (nSweeps of x += omega*(b-Ax)/diag), fused into a
// SINGLE thread-block-cluster kernel, the whole coarse vector lives in the cluster's distributed shared memory
// and all sweeps run with cluster.sync() between them (1 launch instead of 2*nSweeps). xc is the in/out guess.
// Returns false (does nothing) if the coarse level doesn't fit one cluster's DSM (caller uses the loop instead).
bool deviceCoarseFitsCluster(int nCoarse);
void deviceCoarseJacobiFused(const DeviceLduView& cv, const DeviceBuffer<scalar>& rc, DeviceBuffer<scalar>& xc, int nSweeps);
// Reference: the unfused coarse Jacobi (deviceAmul + smooth, nSweeps launches each), for validation/timing.
void deviceCoarseJacobiLoop(const DeviceLduView& cv, const DeviceBuffer<scalar>& rc, DeviceBuffer<scalar>& xc, int nSweeps);

// symGaussSeidel scalar solver: OpenFOAM's smoothSolver STOPPING RULE (smoothSolver.C:135-209) around
// symGaussSeidelSmoother.C's own sweep, level-scheduled so it runs on the device without changing a
// single operation (device_sym_gauss_seidel.cuh). It USED to be a multicolour sweep, which visits the
// same cells in a different order and is therefore a different smoother: tests/gs_ladder measured it
// 1.36x behind OpenFOAM after one sweep and 6.88x after ten on T3A's own momentum system, and on that
// case the two orders stop on opposite sides of `relTol 0.1; maxIter 10`. There is no substitution here
// any more; the opt-in BRAE_TURB_FP32 / BRAE_TURB_JACOBI / BRAE_GS_DEVICE paths below still take the
// colour order and are experiments, not the solver the case asked for.
// For the stiff near-wall k/omega/epsilon transport on low-Re (y+~1) meshes where Jacobi-BiCGStab amplifies the
// near-wall instability. Coloring is built once per mesh (cached on A.owner), internal-face LDU only (no interface).
scalar deviceSymGaussSeidel(const DeviceLduView& A, const DeviceBuffer<scalar>& b, DeviceBuffer<scalar>& psi,
                            scalar normFactor, scalar tol, scalar relTol, int maxIter,
                            DeviceSolverPerf* perf = nullptr,
                            int minIter = 0,   // OF's floor on the sweep count; > 0 takes the host loop
                            // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1): the
                            // number of smoothing sweeps between residual EVALUATIONS. > 1 takes the
                            // host loop, which evaluates where OpenFOAM evaluates.
                            int nSweeps = 1,
                            // WHICH OpenFOAM smoother: true = symGaussSeidel (ascending then
                            // descending), false = GaussSeidel (ascending ONLY, GaussSeidelSmoother.C
                            // has no reverse half). Read from the case's `smoother` entry; they are
                            // different solvers and a loose solve stops in different places.
                            bool symmetric = true);   // returns the OF initialResidual; *perf (if given) gets init/final/nIter
// The same solve with the normFactor on the device (item 66): the graph and host-smoother paths divide
// by it there and the host never reads it; the host loop and the opt-in paths read it once.
scalar deviceSymGaussSeidel(const DeviceLduView& A, const DeviceBuffer<scalar>& b, DeviceBuffer<scalar>& psi,
                            const scalar* dNormFactor, scalar tol, scalar relTol, int maxIter,
                            DeviceSolverPerf* perf = nullptr, int minIter = 0, int nSweeps = 1, bool symmetric = true);

// Which sweep deviceSymGaussSeidel runs in THIS process for the matrix A: the level-scheduled device loop or
// OpenFOAM's sequential one on the CPU. BRAE_GS_HOST_SMOOTHER=1 sends every matrix to the host, =0 every matrix
// to the device; unset, a matrix with a cyclic or cyclicAMI pair takes the host (which carries the pair as
// OpenFOAM's sweep does) and any other the device when its mesh averages enough cells a level
// (device_amg_gauss_seidel.cu, the path rule), the host below that. Without a pair both are the same arithmetic; an identity gate needs to know which of
// them it compared.
bool deviceGaussSeidelUsesHostSmoother(const DeviceLduView& A);
// ...and for every matrix with a coupled pair, which needs no matrix to answer: the host unless
// BRAE_GS_HOST_SMOOTHER=0.
bool deviceGaussSeidelCoupledUsesHostSmoother();

// BRAE_MEMX_GS3_RELEASE: whether a device Gauss-Seidel solve, level walk or colour sweep, hands its per-solve operands back to
// the pool at its end (announced once)
bool gaussSeidelReleaseOperands();

// The components of ONE vector matrix, solved together (item 60a): their systems share topology, upper
// and lower; each has its own folded diagonal, source, normFactor, residual, sweep count and stop. One
// level walk per sweep updates every still-active component, so the per-level latency is paid once.
// Byte-identical to nComp calls of deviceSymGaussSeidel in order (tests/gs_fused_identity); the fallbacks
// (BRAE_GS_FUSED=0, BRAE_GS_HOST_LOOP, the FP32/Jacobi opt-ins, unshared coefficients, nComp 1) ARE those
// calls. perf[k] receives the k-th component's OpenFOAM report.
struct GSFusedComponent
{
    const DeviceLduView* A = nullptr;
    const DeviceBuffer<scalar>* b = nullptr;
    DeviceBuffer<scalar>* psi = nullptr;
    scalar normFactor = 1.0;
    const scalar* dNormFactor = nullptr;      // when set, the normFactor lives on the device and wins (item 66)
};
void deviceSymGaussSeidelFused(int nComp,
                               const GSFusedComponent* comps,
                               scalar tol,
                               scalar relTol,
                               int maxIter,
                               int minIter,
                               int nSweeps,
                               bool symmetric,
                               DeviceSolverPerf* perf);

} // namespace brae
