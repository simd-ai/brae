// The pressure AMG-PCG's lean buffers (pressure_amg_lean.cuh) on pitzDaily's Laplacian, each leg in its own process. Every
// reference is a hierarchy that never took the saving, set up in the same process by the AMGData fields a caller sets:
//   (a, b) the PCG graph on the caller's buffers (pcgFeed), against a copying graph (pcgFeed false), and recaptured when one
//          moves, against a fresh copying solver (CONTROL BRAE_CONTROL_PCG_FEED_UNKEYED)
//   (c) the finest rows without csr64Src, against rows that keep it (fineRowsKeepSource, interFoam's choice)
//       (CONTROL BRAE_CONTROL_AMG_CSR64_ORDER)
//   (d) the unread work vectors and the residual in place, single and double cycle, against a hierarchy that released none;
//       a cycle reading them throws
//   (e) the face restriction released: same bits as a hierarchy that keeps it, and the cache writer and the clone refuse it
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "fv_patch_field.cuh"
#include "fvm.cuh"
#include "device_buffer.cuh"
#include "device_ldu.cuh"
#include "device_amg.cuh"
#include "device_amg_detail.cuh"   // BRAE_HAS_GS_DEVICE: the whole-loop PCG graph (CUDA 13)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>

using namespace brae;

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

bool sameBits(
    const std::vector<scalar>& a,
    const std::vector<scalar>& b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()*sizeof(scalar)) == 0);
}

// the leg in a child process, which prints its own checks; true when every one held
bool inChild(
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
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

void writeVec(
    const std::string& path,
    const std::vector<scalar>& v)
{
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()*sizeof(scalar)));
}

std::vector<scalar> readVec(
    const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<scalar> v(s.size()/sizeof(scalar));
    if (!v.empty())
    {
        std::memcpy(v.data(), s.data(), v.size()*sizeof(scalar));
    }
    return v;
}

std::string readFile(
    const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// pitzDaily's Laplacian with its boundary folded in, a source, and the hierarchy's inputs
struct Problem
{
    label nC = 0;
    label nIf = 0;
    std::vector<scalar> diag;
    std::vector<scalar> upper;
    std::vector<scalar> b;
    std::vector<label> owner;
    std::vector<label> nei;
    std::vector<scalar> magSf;
    scalar normFactor = 1e-20;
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
    for (label c = 0; c < P.nC; ++c)
    {
        P.normFactor += std::fabs(P.b[c]);
    }
    P.owner.assign(m.owner().begin(), m.owner().begin() + P.nIf);
    P.nei = m.neighbour();
    P.magSf.assign(g.magSf().begin(), g.magSf().begin() + P.nIf);
    return P;
}

// one symmetric view: the upper as the lower, as DeviceSimpleSolver's pressure hands it
DeviceLduView symmetricView(
    const DeviceLduMatrix& M)
{
    DeviceLduView v = M.view();
    v.lower = v.upper;
    return v;
}

AMGData hierarchy(
    const Problem& P,
    const DeviceLduView& v)
{
    AMGData a = buildAMG(P.owner, P.nei, P.magSf, P.nC);
    amgGalerkin(a, v.diag, v.upper, v.lower, v.nInternalFaces);
    return a;
}

// eight iterations from zero into the one psi a hierarchy's graph is keyed on
std::vector<scalar> solve(
    AMGData& amg,
    const DeviceLduView& v,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& x,
    scalar normFactor)
{
    cudaCheck(cudaMemsetAsync(x.data(), 0, x.size()*sizeof(scalar), cudaStreamPerThread), "psi = 0");
    deviceAMGPCG(v, amg, b, x, normFactor, 1e-30, 0.0, 8, true);
    cudaCheck(cudaDeviceSynchronize(), "solve");
    return x.host();
}

}   // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "validation/pitzDaily";
    char tmpl[] = "/tmp/pressure_memory_XXXXXX";
    const char* dirC = mkdtemp(tmpl);
    if (dirC == nullptr)
    {
        std::printf("FAIL: no temporary directory\n");
        return 1;
    }
    const std::string dir(dirC);
    std::printf("The pressure AMG-PCG's lean buffers (%s):\n", caseDir.c_str());

#ifdef BRAE_HAS_GS_DEVICE
    std::printf("(a, b) the PCG graph on the caller's matrix and source\n");
    check(inChild([&]()
    {
        const int before = failures;
        const Problem P = problem(caseDir);
        const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.upper, P.owner, P.nei, P.nC);
        std::vector<scalar> diag2(P.diag);
        std::vector<scalar> b2(P.b);
        for (label c = 0; c < P.nC; ++c)
        {
            diag2[c] *= 1.0 + 0.25*std::cos(0.03*c);
            b2[c] *= 1.0 + 0.5*std::sin(0.07*c);
        }
        const DeviceLduMatrix M2 = buildDeviceLdu(diag2, P.upper, P.upper, P.owner, P.nei, P.nC);
        const DeviceLduView v = symmetricView(M);
        // the same upper and addressing, another diagonal in another buffer
        DeviceLduView v2 = v;
        v2.diag = M2.diag.data();
        const DeviceBuffer<scalar> db(P.b);
        const DeviceBuffer<scalar> db2(b2);
        DeviceBuffer<scalar> x(std::vector<scalar>(P.nC, 0.0));
        AMGData C = hierarchy(P, v);
        const std::vector<scalar> ref = solve(C, v, db, x, P.normFactor);
        AMGData F = hierarchy(P, v);
        F.pcgFeed = true;
        const std::vector<scalar> fed = solve(F, v, db, x, P.normFactor);
        check(C.pcgCache && C.pcgCache->gB.size() == static_cast<std::size_t>(P.nC)
              && C.pcgCache->gUpper.size() == static_cast<std::size_t>(P.nIf),
              "(a) premise: the copying graph holds the source and the matrix");
        check(F.pcgCache && F.pcgCache->gB.size() == 0 && F.pcgCache->gDiag.size() == 0 && F.pcgCache->gUpper.size() == 0
              && F.pcgCache->gLower.size() == 0,
              "(a) fed, the graph holds no copy of them");
        check(sameBits(ref, fed), "(a) fed, the solve is the copying graph's, bit for bit");
        // the references of the moved buffers: fresh copying solvers
        AMGData Cb = hierarchy(P, v);
        const std::vector<scalar> refB2 = solve(Cb, v, db2, x, P.normFactor);
        AMGData Cd = hierarchy(P, v2);
        const std::vector<scalar> refD2 = solve(Cd, v2, db, x, P.normFactor);
        check(!sameBits(ref, refB2) && !sameBits(ref, refD2), "(b) premise: the moved source's and diagonal's solves differ");
        for (int arm = 0; arm < 2; ++arm)
        {
            const bool control = arm == 1;
            if (control)
            {
                setenv("BRAE_CONTROL_PCG_FEED_UNKEYED", "1", 1);
            }
            AMGData E = hierarchy(P, v);
            E.pcgFeed = true;
            solve(E, v, db, x, P.normFactor);
            const std::vector<scalar> movedB = solve(E, v, db2, x, P.normFactor);
            AMGData G = hierarchy(P, v);
            G.pcgFeed = true;
            solve(G, v, db, x, P.normFactor);
            amgGalerkin(G, v2.diag, v2.upper, v2.lower, v2.nInternalFaces);
            const std::vector<scalar> movedD = solve(G, v2, db, x, P.normFactor);
            if (control)
            {
                unsetenv("BRAE_CONTROL_PCG_FEED_UNKEYED");
                check(!sameBits(movedB, refB2), "(b) CONTROL, unkeyed: the moved source's solve replays the old source");
                check(!sameBits(movedD, refD2), "(b) CONTROL, unkeyed: the moved diagonal's solve replays the old diagonal");
            }
            else
            {
                check(sameBits(movedB, refB2), "(b) the source moved: the solve is a fresh solver's, bit for bit");
                check(sameBits(movedD, refD2), "(b) the diagonal moved: the solve is a fresh solver's, bit for bit");
            }
        }
        return failures == before;
    }), "(a, b) child");
#else
    std::printf("  (a, b) not run: no whole-loop PCG graph in this build (it needs CUDA 13)\n");
#endif

    std::printf("(c) the finest rows without their source list\n");
    // arm: 0 the rows keep their source list (the caller's choice, as interFoam's), 1 the default, 2 that with the CONTROL order
    auto rowsArm = [&](int arm)
    {
        return inChild([&, arm]()
        {
            if (arm == 2)
            {
                setenv("BRAE_CONTROL_AMG_CSR64_ORDER", "1", 1);
            }
            const int before = failures;
            const Problem P = problem(caseDir);
            const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.upper, P.owner, P.nei, P.nC);
            const DeviceLduView v = symmetricView(M);
            const DeviceBuffer<scalar> db(P.b);
            DeviceBuffer<scalar> x(std::vector<scalar>(P.nC, 0.0));
            AMGData A = hierarchy(P, v);
            // asked where the rows are made, at the first solve (amgPrepareFineCsr64)
            A.fineRowsKeepSource = arm == 0;
            const std::vector<scalar> sol = solve(A, v, db, x, P.normFactor);
            const bool merged = A.csr64FineMerged && !A.csr64Src.empty() && A.csr64Src[0].size() == 0;
            const bool listed = !A.csr64FineMerged && !A.csr64Src.empty() && A.csr64Src[0].size() > 0;
            check(arm == 0 ? listed : merged, arm == 0 ? "(c) premise: the rows keep their source list"
                                                       : "(c) the rows keep no source list");
            writeVec(dir + "/rows" + std::to_string(arm), A.csr64Val[0].host());
            writeVec(dir + "/sol" + std::to_string(arm), sol);
            return failures == before;
        });
    };
    check(rowsArm(0), "(c) child, the source list");
    check(rowsArm(1), "(c) child, no source list");
    check(rowsArm(2), "(c) child, the CONTROL order");
    {
        const std::vector<scalar> r0 = readVec(dir + "/rows0");
        check(!r0.empty() && sameBits(r0, readVec(dir + "/rows1")), "(c) the rows' values the source list's, bit for bit");
        check(sameBits(readVec(dir + "/sol0"), readVec(dir + "/sol1")), "(c) the solve the source list's, bit for bit");
        check(!sameBits(r0, readVec(dir + "/rows2")), "(c) CONTROL, another order: the comparison sees other values");
    }

    std::printf("(d) the unread work vectors and the residual in the product's vector\n");
    for (int precision = 0; precision < 2; ++precision)
    {
        const bool single = precision == 0;
        check(inChild([&, single]()
        {
            setenv("BRAE_AMG_FP32", single ? "1" : "0", 1);
            const int before = failures;
            const Problem P = problem(caseDir);
            const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.upper, P.owner, P.nei, P.nC);
            const DeviceLduView v = symmetricView(M);
            const DeviceBuffer<scalar> db(P.b);
            DeviceBuffer<scalar> x(std::vector<scalar>(P.nC, 0.0));
            AMGData A = hierarchy(P, v);
            const std::vector<scalar> ref = solve(A, v, db, x, P.normFactor);
            AMGData L = hierarchy(P, v);
            check(amgPcgScratchReleasable(L, false) && !amgPcgScratchReleasable(L, true),
                  "premise: releasable before the first solve, not under the scaled correction");
            const std::size_t bytes = amgReleasePcgUnreadScratch(L, false);
            std::printf("    %s cycle: %zu bytes handed back, %d grids\n", single ? "single" : "double", bytes, L.nLevels() + 1);
            check(bytes > 0, "bytes handed back");
            const std::vector<scalar> lean = solve(L, v, db, x, P.normFactor);
            if (single)
            {
                bool noRF = L.residualInProduct;
                for (int g = 0; g < static_cast<int>(L.vRF.size()); ++g)
                {
                    noRF = noRF && L.vRF[g].size() == 0;
                }
                check(noRF, "no vRF made: the single cycle's residual is in its product's vector");
            }
            check(sameBits(ref, lean), "the solve on the released hierarchy, bit for bit");
            check(!amgPcgScratchReleasable(L, false) && amgReleasePcgUnreadScratch(L, false) == 0,
                  "after a solve: not released again");
            // a solve that reads a released vector: the scaled coarse correction, the double cycle
            bool refused = false;
            try
            {
                deviceAMGPCG(v, L, db, x, P.normFactor, 1e-30, 0.0, 8, false, 1, true);
                cudaCheck(cudaDeviceSynchronize(), "scaled solve");
            }
            catch (const std::exception& e)
            {
                refused = std::strstr(e.what(), "released") != nullptr;
                std::printf("    refused: %s\n", e.what());
            }
            check(refused, "CONTROL, the scaled coarse correction: refused by name, not run on released vectors");
            return failures == before;
        }), single ? "(d) child, the single-precision cycle" : "(d) child, the double-precision cycle");
    }

    std::printf("(e) the face restriction released\n");
    check(inChild([&]()
    {
        const int before = failures;
        const Problem P = problem(caseDir);
        const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.upper, P.owner, P.nei, P.nC);
        const DeviceLduView v = symmetricView(M);
        const DeviceBuffer<scalar> db(P.b);
        DeviceBuffer<scalar> x(std::vector<scalar>(P.nC, 0.0));
        const unsigned long long sig = amgHierarchySignature(P.owner, P.nei, P.magSf, P.nC, false);
        AMGData A = hierarchy(P, v);
        AMGData R = hierarchy(P, v);
        check(writeAMGCache(A, dir + "/cacheA", sig) && writeAMGCache(R, dir + "/cacheR", sig),
              "premise: both hierarchies write their cache");
        const std::vector<scalar> ref = solve(A, v, db, x, P.normFactor);
        const std::size_t bytes = amgReleaseFaceRestrict(R);
        std::printf("    %zu bytes handed back\n", bytes);
        check(bytes > 0 && R.lean.faceRestrict, "released, and the hierarchy says so");
        check(readFile(dir + "/cacheA") == readFile(dir + "/cacheR") && !readFile(dir + "/cacheA").empty(),
              "premise: two builds write the same cache, byte for byte");
        check(sameBits(ref, solve(R, v, db, x, P.normFactor)), "the solve on the released hierarchy, bit for bit");
        bool writeRefused = false;
        try
        {
            writeAMGCache(R, dir + "/cacheR2", sig);
        }
        catch (const std::exception& e)
        {
            writeRefused = std::strstr(e.what(), "lean") != nullptr;
        }
        bool cloneRefused = false;
        try
        {
            cloneAMG(R);
        }
        catch (const std::exception& e)
        {
            cloneRefused = std::strstr(e.what(), "lean") != nullptr;
        }
        check(writeRefused && cloneRefused, "CONTROL: the cache writer and the clone refuse it by name");
        return failures == before;
    }), "(e) child");

    std::string rm = "rm -rf '" + dir + "'";
    if (std::system(rm.c_str()) != 0)
    {
        std::printf("  (the temporary directory %s was left)\n", dir.c_str());
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
