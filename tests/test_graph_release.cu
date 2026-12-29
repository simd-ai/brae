// Captured graphs whose buffers go back to the pool between solves (graph_relocate.cuh), on pitzDaily's Laplacian, each arm in
// its own process. Between solves the arm's "blockers" take the blocks just handed back and fill them with 0xff, so every
// buffer comes back at another address and a graph that replayed an old one would read NaN:
//   (a) the pressure AMG-PCG with its cycle's values and its four vectors handed back (AMGData::parkValues, parkKrylov), the
//       single and the double cycle: every solve the bits of a hierarchy that keeps them, the graph rewritten and never
//       captured again
//   (b) the device Gauss-Seidel loop, a field and a fused pair, whose operands go back at every solve's end: the same, against
//       solves that each capture a graph of their own (a new psi every round: the graphs are keyed on it, so none is ever
//       rewritten) on a pool without the stress
//   (c) the colour sweep, whose operands go back at every solve's end: the bits of a new colouring for every solve (none
//       runs on what a release left) on a pool without the stress, and nothing of the solve held after it
//   (d) without blockers or stress: once the first rounds have taken their blocks, every buffer comes back where it was and
//       no graph is rewritten
//   (e) the rewrite itself on a memset, a kernel and a copy: two buffers trading blocks are each moved once, and the graph's
//       list of nodes, made at the first move, serves the next
// CONTROL BRAE_CONTROL_GRAPH_RELOCATE_SKIP: the move is taken as done and a graph replays the old addresses: the bits differ.
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "fv_patch_field.cuh"
#include "fvm.cuh"
#include "device_buffer.cuh"
#include "device_ldu.cuh"
#include "device_amg.cuh"
#include "device_amg_detail.cuh"   // BRAE_HAS_GS_DEVICE: the whole-loop graphs (CUDA 13)
#include "device_colour_gauss_seidel.cuh"
#include "graph_relocate.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>

using namespace brae;

__global__ void plusTenK(
    const scalar* src,
    scalar* dst,
    int n)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        dst[i] = src[i] + 10.0;
    }
}

namespace {

int failures = 0;

void check(
    bool ok,
    const char* what)
{
    std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
    {
        ++failures;
    }
}

// the arm in a child process; its exit status
int inChild(
    const std::function<bool()>& body)
{
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0)
    {
        bool ok = false;
        try
        {
            ok = body();
        }
        catch (const std::exception& e)
        {
            std::printf("  FAIL: unexpected exception: %s\n", e.what());
        }
        std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 99;
}

std::string readFile(
    const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void writeFile(
    const std::string& path,
    const std::string& s)
{
    std::ofstream f(path, std::ios::binary);
    f << s;
}

// pitzDaily's Laplacian with its boundary folded in, a source, the hierarchy's inputs, and a lower weighted face by face
struct Problem
{
    label nC = 0;
    label nIf = 0;
    std::vector<scalar> diag;
    std::vector<scalar> upper;
    std::vector<scalar> lower;
    std::vector<scalar> b;
    std::vector<label> owner;
    std::vector<label> nei;
    std::vector<scalar> magSf;
};

Problem problem(
    const std::string& caseDir)
{
    PrimitiveMesh m;
    m.read(caseDir + "/constant/polyMesh");
    FvGeometry g;
    g.build(m);
    const std::vector<FvPatch> fvp = buildPatches(m, g);
    Problem P;
    P.nC = m.nCells();
    P.nIf = m.nInternalFaces();
    GeometricField<scalar> f;
    f.internal.assign(P.nC, 0.0);
    for (const FvPatch& p : fvp)
    {
        if (p.type == "empty")
        {
            f.boundary.push_back(std::make_unique<EmptyPatchField<scalar>>(p));
        }
        else if (p.type == "wall")
        {
            f.boundary.push_back(std::make_unique<ZeroGradientPatchField<scalar>>(p));
        }
        else
        {
            f.boundary.push_back(std::make_unique<FixedValuePatchField<scalar>>(p, true, 0.0, std::vector<scalar>{}));
        }
    }
    f.evaluateBoundary();
    FvScalarMatrix M = fvm::laplacian(f, 1.0, m, g, fvp);
    P.diag = M.diag;
    P.upper = M.upper;
    P.b.resize(P.nC);
    for (label c = 0; c < P.nC; ++c)
    {
        P.b[c] = g.V()[c]*std::sin(0.01*c + 0.4);
    }
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            const label c = fvp[pi].faceCells[i];
            P.diag[c] += M.internalCoeffs[pi][i];
            P.b[c] += M.boundaryCoeffs[pi][i];
        }
    }
    P.lower = P.upper;
    for (std::size_t i = 0; i < P.lower.size(); ++i)
    {
        P.lower[i] *= 1.0 + 0.3*std::sin(0.37*i);
    }
    P.owner.assign(m.owner().begin(), m.owner().begin() + P.nIf);
    P.nei = m.neighbour();
    P.magSf.assign(g.magSf().begin(), g.magSf().begin() + P.nIf);
    return P;
}

scalar normOf(
    const std::vector<scalar>& b)
{
    scalar n = 1e-20;
    for (const scalar v : b)
    {
        n += std::fabs(v);
    }
    return n;
}

std::vector<scalar> scaled(
    const std::vector<scalar>& v,
    scalar a,
    scalar w)
{
    std::vector<scalar> o(v);
    for (std::size_t i = 0; i < o.size(); ++i)
    {
        o[i] *= 1.0 + a*std::cos(w*static_cast<scalar>(i));
    }
    return o;
}

// blocks of these sizes taken and filled with 0xff, and held to the arm's end: the blocks a solve just handed back, and a margin
struct Blockers
{
    std::vector<DeviceBuffer<unsigned char>> held;

    void take(
        const std::map<std::size_t, int>& sizes)
    {
        for (const auto& kv : sizes)
        {
            for (int i = 0; i < kv.second + 8; ++i)
            {
                held.emplace_back(kv.first);
                cudaCheck(cudaMemsetAsync(held.back().data(), 0xff, kv.first, cudaStreamPerThread), "blocker fill");
            }
        }
    }

    void drop()
    {
        held.clear();
    }
};

// what an arm writes: its bits, then the counts
struct Record
{
    std::string bits;

    void add(
        const DeviceSolverPerf& p,
        const DeviceBuffer<scalar>& psi)
    {
        cudaCheck(cudaDeviceSynchronize(), "solve");
        const scalar head[3] = {p.initialResidual, p.finalResidual, static_cast<scalar>(p.nIterations)};
        bits.append(reinterpret_cast<const char*>(head), sizeof head);
        const std::vector<scalar> h = psi.host();
        bits.append(reinterpret_cast<const char*>(h.data()), h.size()*sizeof(scalar));
    }
};

// the counts, and the rewrites after `settled` (the relocations once the first rounds have taken every block)
std::string counts(
    long settled)
{
    const GraphRelocateCounts& c = graphRelocateCounts();
    return "relocations " + std::to_string(c.relocations) + " nodes " + std::to_string(c.nodes) + " recaptures "
         + std::to_string(c.recaptures) + " steady " + std::to_string(c.relocations - settled) + "\n";
}

// (a): four solves of the pressure AMG-PCG, each after its Galerkin, the sources and the diagonal changing
bool pcgArm(
    const std::string& caseDir,
    const std::string& out,
    bool park,
    bool block)
{
    const Problem P = problem(caseDir);
    const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.upper, P.owner, P.nei, P.nC);
    DeviceLduView v = M.view();
    v.lower = v.upper;
    const DeviceBuffer<scalar> diag2(scaled(P.diag, 0.2, 0.03));
    DeviceLduView v2 = v;
    v2.diag = diag2.data();
    DeviceBuffer<scalar> x(std::vector<scalar>(P.nC, 0.0));
    AMGData amg = buildAMG(P.owner, P.nei, P.magSf, P.nC);
    std::string txt;
    txt += std::string("parkable ") + (amgSolveValuesParkable(amg, false) ? "1" : "0") + "\n";
    amg.parkValues = park;
    amg.parkKrylov = park;
    Record rec;
    Blockers blockers;
    // the solves that captured the graph
    std::string captured;
    long capturesBefore = 0;
    // every source made before the first solve, so nothing but the solves takes a block between them
    std::vector<std::vector<scalar>> bsAll;
    std::vector<DeviceBuffer<scalar>> dbAll;
    for (int s = 0; s < 4; ++s)
    {
        bsAll.push_back(scaled(P.b, 0.1*(s + 1), 0.011*(s + 1)));
        dbAll.emplace_back(bsAll.back());
    }
    long settled = 0;
    for (int s = 0; s < 4; ++s)
    {
        if (s == 2)
        {
            settled = graphRelocateCounts().relocations;
        }
        const DeviceLduView& vs = (s % 2 == 0) ? v : v2;
        const std::vector<scalar>& bs = bsAll[static_cast<std::size_t>(s)];
        const DeviceBuffer<scalar>& db = dbAll[static_cast<std::size_t>(s)];
        amgGalerkin(amg, vs.diag, vs.upper, vs.lower, vs.nInternalFaces);
        // the sizes this solve's movable buffers hold, for the blockers after it
        GraphBuffers named;
        amgMovableBuffers(amg, named);
        std::map<std::size_t, int> sizes;
        for (std::size_t i = 0; i < named.bytes.size(); ++i)
        {
            if (named.bytes[i] > 0)
            {
                sizes[named.bytes[i]] += 1;
            }
        }
        sizes[static_cast<std::size_t>(P.nC)*sizeof(scalar)] += 2;
        cudaCheck(cudaMemsetAsync(x.data(), 0, x.size()*sizeof(scalar), cudaStreamPerThread), "psi = 0");
        const DeviceSolverPerf p = deviceAMGPCG(vs, amg, db, x, normOf(bs), 1e-30, 0.0, 8, true);
        rec.add(p, x);
        const long capturesNow = amg.pcgCache ? amg.pcgCache->captures : 0;
        if (capturesNow != capturesBefore)
        {
            captured += " " + std::to_string(s);
        }
        capturesBefore = capturesNow;
        if (s == 0)
        {
            txt += std::string("parked ") + (amg.valuesParked ? "1" : "0") + " krylov " + (amg.wA.size() == 0 ? "1" : "0") + "\n";
        }
        if (block)
        {
            blockers.take(sizes);
        }
    }
    blockers.drop();
    txt += "captured at" + captured + " ;\n" + counts(settled);
    // a solve on parked values without its Galerkin is refused by name
    if (park)
    {
        bool refused = false;
        try
        {
            const DeviceBuffer<scalar> db(P.b);
            deviceAMGPCG(v, amg, db, x, normOf(P.b), 1e-30, 0.0, 8, true);
        }
        catch (const std::exception& e)
        {
            refused = std::strstr(e.what(), "parked") != nullptr;
        }
        txt += std::string("refused ") + (refused ? "1" : "0") + "\n";
    }
    writeFile(out + ".bin", rec.bits);
    writeFile(out + ".txt", txt);
    return true;
}

// (b): four rounds of a GaussSeidel field in the device loop and a symGaussSeidel pair in the fused walk. fresh: every round on
// new psi buffers, the same values, so that every solve captures its graph and none is rewritten
bool gsArm(
    const std::string& caseDir,
    const std::string& out,
    bool block,
    bool fresh)
{
    const Problem P = problem(caseDir);
    const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.lower, P.owner, P.nei, P.nC);
    const DeviceLduView v = M.view();
    const DeviceBuffer<scalar> diag2(scaled(P.diag, 0.1, 0.05));
    DeviceLduView v2 = v;
    v2.diag = diag2.data();
    const std::vector<scalar> zero(P.nC, 0.0);
    // every psi made before the first solve, so nothing but the solves takes a block between them
    const int nPsi = fresh ? 12 : 3;
    std::vector<DeviceBuffer<scalar>> psis;
    psis.reserve(static_cast<std::size_t>(nPsi));
    for (int k = 0; k < nPsi; ++k)
    {
        psis.emplace_back(zero);
    }
    Record rec;
    Blockers blockers;
    const std::size_t cellBytes = static_cast<std::size_t>(P.nC)*sizeof(scalar);
    const std::size_t faceBytes = static_cast<std::size_t>(P.nIf)*sizeof(scalar);
    const std::map<std::size_t, int> sizes = {{cellBytes, 16}, {faceBytes, 2}, {2*faceBytes, 2}};
    std::vector<std::vector<scalar>> bAll;
    std::vector<DeviceBuffer<scalar>> dbAll;
    for (int s = 0; s < 4; ++s)
    {
        bAll.push_back(scaled(P.b, 0.3, 0.013*(s + 1)));
        bAll.push_back(scaled(P.b, 0.2, 0.031*(s + 1)));
        bAll.push_back(scaled(P.b, -0.3, 0.007*(s + 1)));
    }
    for (const std::vector<scalar>& b : bAll)
    {
        dbAll.emplace_back(b);
    }
    long settled = 0;
    for (int s = 0; s < 4; ++s)
    {
        if (s == 2)
        {
            settled = graphRelocateCounts().relocations;
        }
        const std::size_t i = 3*static_cast<std::size_t>(s);
        const std::vector<scalar>& bA = bAll[i];
        const std::vector<scalar>& bU0 = bAll[i + 1];
        const std::vector<scalar>& bU1 = bAll[i + 2];
        const DeviceBuffer<scalar>& dbA = dbAll[i];
        const DeviceBuffer<scalar>& dbU0 = dbAll[i + 1];
        const DeviceBuffer<scalar>& dbU1 = dbAll[i + 2];
        const std::size_t at = fresh ? i : 0;
        DeviceBuffer<scalar>& psiA = psis[at];
        DeviceBuffer<scalar>& psiU0 = psis[at + 1];
        DeviceBuffer<scalar>& psiU1 = psis[at + 2];
        if (fresh && s > 0)
        {
            // the pair starts from the last round's solution, as on one psi
            cudaCheck(cudaMemcpyAsync(psiU0.data(), psis[at - 2].data(), cellBytes, cudaMemcpyDeviceToDevice,
                                      cudaStreamPerThread),
                      "psi carried");
            cudaCheck(cudaMemcpyAsync(psiU1.data(), psis[at - 1].data(), cellBytes, cudaMemcpyDeviceToDevice,
                                      cudaStreamPerThread),
                      "psi carried");
        }
        cudaCheck(cudaMemsetAsync(psiA.data(), 0, psiA.size()*sizeof(scalar), cudaStreamPerThread), "psi = 0");
        DeviceSolverPerf p;
        deviceSymGaussSeidel(v, dbA, psiA, normOf(bA), 1e-30, 0.0, 12, &p, 0, 1, false);
        rec.add(p, psiA);
        if (block)
        {
            blockers.take(sizes);
        }
        GSFusedComponent comps[2];
        comps[0].A = &v;
        comps[0].b = &dbU0;
        comps[0].psi = &psiU0;
        comps[0].normFactor = normOf(bU0);
        comps[1].A = &v2;
        comps[1].b = &dbU1;
        comps[1].psi = &psiU1;
        comps[1].normFactor = normOf(bU1);
        DeviceSolverPerf pf[2];
        deviceSymGaussSeidelFused(2, comps, 1e-30, 0.0, 10, 0, 1, true, pf);
        rec.add(pf[0], psiU0);
        rec.add(pf[1], psiU1);
        if (block)
        {
            blockers.take(sizes);
        }
    }
    blockers.drop();
    writeFile(out + ".bin", rec.bits);
    writeFile(out + ".txt", counts(settled));
    return true;
}

// (c): the colour sweep, a pair and a field, three rounds. fresh: every solve on a new colouring, the same greedy one, whose
// operands no solve has handed back
bool colourArm(
    const std::string& caseDir,
    const std::string& out,
    bool fresh)
{
    const Problem P = problem(caseDir);
    const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.lower, P.owner, P.nei, P.nC);
    const DeviceLduView v = M.view();
    const DeviceBuffer<scalar> diag2(scaled(P.diag, 0.1, 0.05));
    DeviceLduView v2 = v;
    v2.diag = diag2.data();
    // each made in place from the builder's result, so no colouring is moved
    const int nCol = fresh ? 6 : 1;
    std::vector<std::unique_ptr<const DeviceCellColouring>> cols;
    for (int k = 0; k < nCol; ++k)
    {
        cols.emplace_back(new DeviceCellColouring(buildDeviceCellColouring(P.owner, P.nei, P.nC)));
    }
    const std::vector<scalar> zero(P.nC, 0.0);
    DeviceBuffer<scalar> psiA(zero);
    DeviceBuffer<scalar> psiU0(zero);
    DeviceBuffer<scalar> psiU1(zero);
    Record rec;
    std::string txt;
    for (int s = 0; s < 3; ++s)
    {
        const std::vector<scalar> bA = scaled(P.b, 0.3, 0.013*(s + 1));
        const std::vector<scalar> bU0 = scaled(P.b, 0.2, 0.031*(s + 1));
        const std::vector<scalar> bU1 = scaled(P.b, -0.3, 0.007*(s + 1));
        const DeviceBuffer<scalar> dbA(bA);
        const DeviceBuffer<scalar> dbU0(bU0);
        const DeviceBuffer<scalar> dbU1(bU1);
        GSFusedComponent comps[2];
        comps[0].A = &v;
        comps[0].b = &dbU0;
        comps[0].psi = &psiU0;
        comps[0].normFactor = normOf(bU0);
        comps[1].A = &v2;
        comps[1].b = &dbU1;
        comps[1].psi = &psiU1;
        comps[1].normFactor = normOf(bU1);
        DeviceSolverPerf pf[2];
        const DeviceCellColouring& colPair = *cols[fresh ? 2*static_cast<std::size_t>(s) : 0];
        deviceColourGaussSeidelFused(2, comps, colPair, 1e-30, 0.0, 6, 0, 1, false, pf);
        rec.add(pf[0], psiU0);
        rec.add(pf[1], psiU1);
        GSFusedComponent one;
        one.A = &v;
        one.b = &dbA;
        one.psi = &psiA;
        one.normFactor = normOf(bA);
        DeviceSolverPerf p;
        const DeviceCellColouring& colOne = *cols[fresh ? 2*static_cast<std::size_t>(s) + 1 : 0];
        deviceColourGaussSeidelFused(1, &one, colOne, 1e-30, 0.0, 6, 0, 2, true, &p);
        rec.add(p, psiA);
    }
    // on the colouring the last solve ran on
    const DeviceCellColouring& col = *cols.back();
    std::size_t heldAfter = col.coeff.size() + col.partP.size() + col.dRes.size();
    for (int k = 0; k < COLOUR_GS_MAX_COMPONENTS; ++k)
    {
        heldAfter += col.diagP[k].size() + col.bP[k].size() + col.psiP[k].size() + col.saveP[k].size();
    }
    txt += "held after " + std::to_string(heldAfter) + "\n";
    writeFile(out + ".bin", rec.bits);
    writeFile(out + ".txt", txt);
    return true;
}

// (e): out = (src + 10) through dst, dst zeroed first; the three buffers moved under the captured graph
bool swapArm(
    const std::string& out)
{
    const int n = 1000;
    const std::size_t bytes = n*sizeof(scalar);
    DeviceBuffer<scalar> a(std::vector<scalar>(n, 1.0));
    DeviceBuffer<scalar> b(std::vector<scalar>(n, 2.0));
    DeviceBuffer<scalar> c(std::vector<scalar>(n, 3.0));
    DeviceBuffer<scalar> z(std::vector<scalar>(n, 7.0));
    cudaStream_t s = cudaStreamPerThread;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    // src a, dst b, out c
    cudaCheck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    cudaCheck(cudaMemsetAsync(b.data(), 0, bytes, s), "memset");
    plusTenK<<<(n + 255)/256, 256, 0, s>>>(a.data(), b.data(), n);
    cudaCheck(cudaMemcpyAsync(c.data(), b.data(), bytes, cudaMemcpyDeviceToDevice, s), "copy");
    cudaCheck(cudaStreamEndCapture(s, &g), "capture end");
    cudaCheck(cudaGraphInstantiate(&exec, g, 0), "instantiate");
    GraphBuffers held;
    held.add(a.data(), bytes);
    held.add(b.data(), bytes);
    held.add(c.data(), bytes);
    std::string txt;
    const auto at0 = [&](const DeviceBuffer<scalar>& x)
    {
        cudaCheck(cudaDeviceSynchronize(), "sync");
        return x.host()[0];
    };
    cudaCheck(cudaGraphLaunch(exec, s), "launch");
    txt += "first " + std::to_string(at0(c)) + "\n";
    // src and dst trade blocks: src now at b's, dst at a's; out stays
    const std::vector<scalar> five(n, 5.0);
    b.copyFrom(five);
    cudaCheck(cudaDeviceSynchronize(), "sync");
    GraphBuffers now;
    now.add(b.data(), bytes);
    now.add(a.data(), bytes);
    now.add(c.data(), bytes);
    const GraphMove m1 = graphRelocate({g}, exec, held, now, "swap");
    cudaCheck(cudaGraphLaunch(exec, s), "launch");
    txt += "swap " + std::string(m1 == GraphMove::relocated ? "relocated" : "other") + " out " + std::to_string(at0(c))
         + " src " + std::to_string(at0(b)) + " listed " + (held.index ? "1" : "0") + "\n";
    // src again, to z: the list made at the swap serves this move
    GraphBuffers next;
    next.add(z.data(), bytes);
    next.add(a.data(), bytes);
    next.add(c.data(), bytes);
    const std::shared_ptr<GraphIndex> listed = held.index;
    const GraphMove m2 = graphRelocate({g}, exec, held, next, "swap");
    cudaCheck(cudaGraphLaunch(exec, s), "launch");
    txt += "again " + std::string(m2 == GraphMove::relocated ? "relocated" : "other") + " out " + std::to_string(at0(c))
         + " same list " + (held.index == listed && listed != nullptr ? "1" : "0") + "\n";
    // nothing moved: nothing done
    const GraphMove m3 = graphRelocate({g}, exec, held, next, "swap");
    txt += std::string("still ") + (m3 == GraphMove::same ? "same" : "other") + "\n";
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(g);
    writeFile(out + ".txt", txt);
    return true;
}

bool has(
    const std::string& txt,
    const std::string& what)
{
    return txt.find(what) != std::string::npos;
}

long countOf(
    const std::string& txt,
    const std::string& key)
{
    const std::size_t at = txt.find(key + " ");
    if (at == std::string::npos)
    {
        return -1;
    }
    return std::atol(txt.c_str() + at + key.size() + 1);
}

}   // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "validation/pitzDaily";
    char tmpl[] = "/tmp/graph_release_XXXXXX";
    const char* dirC = mkdtemp(tmpl);
    if (dirC == nullptr)
    {
        std::printf("FAIL: no temporary directory\n");
        return 1;
    }
    const std::string dir(dirC);
    std::printf("Captured graphs over buffers handed back between solves (%s):\n", caseDir.c_str());
    // the pool's stress for an arm, and the device loop, before its first device buffer
    auto pool = [](bool stress)
    {
        setenv("BRAE_MEMX_ALLOC_SPLIT_STRESS", stress ? "1" : "0", 1);
        setenv("BRAE_GS_HOST_SMOOTHER", "0", 1);
    };

#ifdef BRAE_HAS_GS_DEVICE
    for (int precision = 0; precision < 2; ++precision)
    {
        const char* fp = precision == 0 ? "1" : "0";
        const std::string tag = precision == 0 ? "single" : "double";
        std::printf("(a) the pressure AMG-PCG, the %s cycle\n", tag.c_str());
        struct PcgArm
        {
            const char* name;
            bool park;
            bool block;
            bool stress;
            bool skip;
        };
        const PcgArm arms[] =
        {
            {"ref", false, true, true, false},
            {"park", true, true, true, false},
            {"skip", true, true, true, true},
            {"still", true, false, false, false},
        };
        int rc[4] = {};
        for (int a = 0; a < 4; ++a)
        {
            const PcgArm arm = arms[a];
            const std::string out = dir + "/pcg-" + tag + "-" + arm.name;
            rc[a] = inChild([&, arm, out]()
            {
                pool(arm.stress);
                setenv("BRAE_AMG_FP32", fp, 1);
                if (arm.skip)
                {
                    setenv("BRAE_CONTROL_GRAPH_RELOCATE_SKIP", "1", 1);
                }
                return pcgArm(caseDir, out, arm.park, arm.block);
            });
            std::printf("    arm %-6s exit %d: %s", arm.name, rc[a], readFile(out + ".txt").c_str());
        }
        const std::string base = dir + "/pcg-" + tag + "-";
        const std::string ref = readFile(base + "ref.bin");
        const std::string parkTxt = readFile(base + "park.txt");
        const std::string stillTxt = readFile(base + "still.txt");
        check(rc[0] == 0 && rc[1] == 0 && rc[3] == 0 && !ref.empty(), "(a) the arms run");
        check(has(parkTxt, "parkable 1") && has(parkTxt, "parked 1 krylov 1"),
              "(a) premise: the hierarchy's values and the PCG's vectors are handed back after the solve");
        check(ref == readFile(base + "park.bin"), "(a) handed back and taken elsewhere: every solve the reference's bits");
        // the reference's captures, the first solve's and any its own keys ask for: a moved buffer adds none
        const std::size_t at = readFile(base + "ref.txt").find("captured at");
        const std::string refCaptured = at == std::string::npos ? "none" : readFile(base + "ref.txt").substr(at);
        const std::string capturedLine = refCaptured.substr(0, refCaptured.find('\n'));
        check(has(parkTxt, "captured at 0 ") && has(parkTxt, capturedLine),
              "(a) premise: the reference and the parked arm capture on the same solves");
        check(countOf(parkTxt, "relocations") > 0 && countOf(parkTxt, "recaptures") == 0,
              "(a) ...the graph rewritten in place, never captured again for a move");
        check(has(parkTxt, "refused 1"), "(a) a solve on parked values without its Galerkin: refused by name");
        check(ref == readFile(base + "still.bin"), "(d) no blockers, no stress: the reference's bits");
        check(countOf(stillTxt, "steady") == 0 && countOf(stillTxt, "recaptures") == 0 && has(stillTxt, capturedLine),
              "(d) ...once settled every buffer back where it was: no graph rewritten, none captured again");
        const std::string skip = readFile(base + "skip.bin");
        check(rc[2] != 0 || (skip != ref && !skip.empty()), "(a) CONTROL, the move not applied: the replay's bits differ");
    }

    std::printf("(b) the device Gauss-Seidel loop\n");
    {
        struct GsArm
        {
            const char* name;
            bool fresh;
            bool block;
            bool stress;
            bool skip;
        };
        // the reference: every solve its own graph, so no rewrite stands in its bits, and no 0xff in a block given back
        const GsArm arms[] =
        {
            {"ref", true, true, false, false},
            {"release", false, true, true, false},
            {"skip", false, true, true, true},
            {"still", false, false, false, false},
        };
        int rc[4] = {};
        for (int a = 0; a < 4; ++a)
        {
            const GsArm arm = arms[a];
            const std::string out = dir + "/gs-" + arm.name;
            rc[a] = inChild([&, arm, out]()
            {
                pool(arm.stress);
                if (arm.skip)
                {
                    setenv("BRAE_CONTROL_GRAPH_RELOCATE_SKIP", "1", 1);
                }
                return gsArm(caseDir, out, arm.block, arm.fresh);
            });
            std::printf("    arm %-8s exit %d: %s", arm.name, rc[a], readFile(out + ".txt").c_str());
        }
        const std::string ref = readFile(dir + "/gs-ref.bin");
        const std::string relTxt = readFile(dir + "/gs-release.txt");
        const std::string stillTxt = readFile(dir + "/gs-still.txt");
        check(rc[0] == 0 && rc[1] == 0 && rc[3] == 0 && !ref.empty(), "(b) the arms run");
        check(countOf(readFile(dir + "/gs-ref.txt"), "relocations") == 0,
              "(b) premise: the reference captures a graph for every solve and rewrites none");
        check(ref == readFile(dir + "/gs-release.bin"), "(b) handed back and taken elsewhere: every solve the reference's bits");
        check(countOf(relTxt, "relocations") > 0 && countOf(relTxt, "recaptures") == 0,
              "(b) ...the field's and the pair's graphs rewritten in place, never captured again");
        check(ref == readFile(dir + "/gs-still.bin"), "(d) no blockers, no stress: the reference's bits");
        check(countOf(stillTxt, "steady") == 0 && countOf(stillTxt, "recaptures") == 0,
              "(d) ...once settled every buffer back where it was: no graph rewritten, none captured again");
        const std::string skip = readFile(dir + "/gs-skip.bin");
        check(rc[2] != 0 || (skip != ref && !skip.empty()), "(b) CONTROL, the move not applied: the replay's bits differ");
    }
#else
    std::printf("  (a, b, d) not run: no whole-loop graphs in this build (they need CUDA 13)\n");
#endif

    std::printf("(c) the colour sweep\n");
    {
        int rc[2] = {};
        for (int a = 0; a < 2; ++a)
        {
            // the reference: a new colouring for every solve, on a pool without the stress
            const bool release = a == 1;
            const std::string out = dir + (release ? "/colour-release" : "/colour-ref");
            rc[a] = inChild([&, release, out]()
            {
                pool(release);
                return colourArm(caseDir, out, !release);
            });
            std::printf("    arm %-8s exit %d: %s", release ? "release" : "ref", rc[a], readFile(out + ".txt").c_str());
        }
        const std::string ref = readFile(dir + "/colour-ref.bin");
        check(rc[0] == 0 && rc[1] == 0 && !ref.empty(), "(c) the arms run");
        check(ref == readFile(dir + "/colour-release.bin"), "(c) handed back after every solve: the reference's bits");
        check(has(readFile(dir + "/colour-release.txt"), "held after 0\n"), "(c) nothing of the solve is held after it");
    }

    std::printf("(e) the rewrite of a memset, a kernel and a copy\n");
    {
        const std::string out = dir + "/swap";
        const int rc = inChild([&, out]()
        {
            return swapArm(out);
        });
        const std::string txt = readFile(out + ".txt");
        std::printf("    exit %d:\n%s", rc, txt.c_str());
        check(rc == 0 && has(txt, "first 11.0"), "(e) premise: the graph's first launch, 1 + 10");
        check(has(txt, "swap relocated out 15.0") && has(txt, "src 5.0"),
              "(e) source and destination trading blocks: each moved once, 5 + 10 read from the new source");
        check(has(txt, "listed 1") && has(txt, "again relocated out 17.0") && has(txt, "same list 1"),
              "(e) the next move rewritten from the list made at the first: 7 + 10");
        check(has(txt, "still same"), "(e) nothing moved: nothing rewritten");
    }

    std::string rm = "rm -rf '" + dir + "'";
    if (std::system(rm.c_str()) != 0)
    {
        std::printf("  (the temporary directory %s was left)\n", dir.c_str());
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
