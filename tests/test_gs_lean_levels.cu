// The device Gauss-Seidel loop's memory switches on pitzDaily's Laplacian (made asymmetric), each arm in its own process:
// a GaussSeidel pair (fused) and field, a symGaussSeidel field in the host loop that grows the level set, the field again
// (its graph replayed on the grown set), the pair as symGaussSeidel, a GaussSeidel field in the host loop.
//   BRAE_MEMX_GS_LEAN_LEVELS: the level set holds no descending walk until the first symmetric solve, then grows it in place
//   BRAE_MEMX_GS_LEAN_NORM: the loop's residuals in the product's vector
// Every arm's fields, residuals and sweep counts are the reference arm's bits, with the level gather and with the index gather.
// CONTROLS: BRAE_CONTROL_GS_LEVELS_MOVED (the growth moves the walk the set held: the address check sees it, and the
// index gather's replay must differ) and
// BRAE_CONTROL_GS_LEAN_NORM_SKIP (the initial residual left as A psi: the residuals must differ).
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "fv_patch_field.cuh"
#include "fvm.cuh"
#include "device_buffer.cuh"
#include "device_ldu.cuh"
#include "device_amg.cuh"
#include "device_sym_gauss_seidel.cuh"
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
            std::printf("  (the arm stopped: %s)\n", e.what());
        }
        std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

std::string readFile(
    const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Problem
{
    label nC = 0;
    std::vector<scalar> diag;
    std::vector<scalar> upper;
    std::vector<scalar> lower;
    std::vector<scalar> b;
    std::vector<label> owner;
    std::vector<label> nei;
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
    const label nIf = m.nInternalFaces();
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
    // a transport-like matrix: the lower weighted face by face, the diagonal dominant
    P.lower = P.upper;
    for (label i = 0; i < nIf; ++i)
    {
        P.lower[i] *= 1.0 + 0.3*std::sin(0.37*i);
    }
    for (label c = 0; c < P.nC; ++c)
    {
        P.diag[c] *= 1.6;
    }
    P.owner.assign(m.owner().begin(), m.owner().begin() + nIf);
    P.nei = m.neighbour();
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

// the arm's sequence; its bits to <out>.bin, the level set's state to <out>.txt
bool sequence(
    const std::string& caseDir,
    const std::string& out)
{
    const Problem P = problem(caseDir);
    const DeviceLduMatrix M = buildDeviceLdu(P.diag, P.upper, P.lower, P.owner, P.nei, P.nC);
    const DeviceLduView v = M.view();
    // a second diagonal for the pair's other component: same addressing and off-diagonals
    const DeviceBuffer<scalar> diag2(scaled(P.diag, 0.1, 0.05));
    DeviceLduView v2 = v;
    v2.diag = diag2.data();
    const std::vector<scalar> bA = P.b;
    const std::vector<scalar> bA2 = scaled(P.b, 0.4, 0.013);
    const std::vector<scalar> bU0 = scaled(P.b, 0.2, 0.031);
    const std::vector<scalar> bU1 = scaled(P.b, -0.3, 0.007);
    const std::vector<scalar> bC = scaled(P.b, 0.5, 0.019);
    const DeviceBuffer<scalar> dbA(bA);
    const DeviceBuffer<scalar> dbA2(bA2);
    const DeviceBuffer<scalar> dbU0(bU0);
    const DeviceBuffer<scalar> dbU1(bU1);
    const DeviceBuffer<scalar> dbC(bC);
    const std::vector<scalar> zero(P.nC, 0.0);
    DeviceBuffer<scalar> psiA(zero);
    DeviceBuffer<scalar> psiU0(zero);
    DeviceBuffer<scalar> psiU1(zero);
    DeviceBuffer<scalar> psiC(zero);
    DeviceBuffer<scalar> psiD(zero);
    std::vector<scalar> bits;
    auto keep = [&bits](const DeviceSolverPerf& p, const DeviceBuffer<scalar>& psi)
    {
        cudaCheck(cudaDeviceSynchronize(), "solve");
        bits.push_back(p.initialResidual);
        bits.push_back(p.finalResidual);
        bits.push_back(static_cast<scalar>(p.nIterations));
        const std::vector<scalar> h = psi.host();
        bits.insert(bits.end(), h.begin(), h.end());
    };
    std::ofstream txt(out + ".txt");
    GSLevelParts least;
    least.backward = false;
    least.entNbr = false;
    least.entSrc = false;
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
    DeviceSolverPerf p;
    // 1: GaussSeidel, a pair in the fused walk: the mesh's operands for two components, the ascending half
    deviceSymGaussSeidelFused(2, comps, 1e-30, 0.0, 10, 0, 1, false, pf);
    keep(pf[0], psiU0);
    keep(pf[1], psiU1);
    // 2: GaussSeidel, the device loop: its graph captured on the level set as it stands
    deviceSymGaussSeidel(v, dbA, psiA, normOf(bA), 1e-30, 0.0, 12, &p, 0, 1, false);
    keep(p, psiA);
    const DeviceGaussSeidelLevels& lv = gsLevelsFor(v, least);
    const void* set = &lv;
    const void* fwd[5] = {lv.fwdCells.data(), lv.fwdOffD.data(), lv.fwdEntStart.data(), lv.fwdEntNbr.data(), lv.fwdEntSrc.data()};
    txt << "after GaussSeidel: backward " << lv.hasBackward << " bwdCells " << lv.bwdCells.size() << " bwdEntNbr "
        << lv.bwdEntNbr.size() << "\n" << std::flush;
    // 3: symGaussSeidel on another field, the device loop: the set grows. Under the level gather this solve also makes the
    // operand set's descending half, a new generation, so the graph of 2 re-captures; under the index gather it replays
    deviceSymGaussSeidel(v, dbC, psiC, normOf(bC), 1e-30, 0.0, 10, &p, 0, 2, true);
    keep(p, psiC);
    const DeviceGaussSeidelLevels& lv2 = gsLevelsFor(v, least);
    const void* fwd2[5] = {lv2.fwdCells.data(), lv2.fwdOffD.data(), lv2.fwdEntStart.data(), lv2.fwdEntNbr.data(),
                           lv2.fwdEntSrc.data()};
    bool inPlace = (const void*)&lv2 == set;
    for (int i = 0; i < 5; ++i)
    {
        inPlace = inPlace && fwd2[i] == fwd[i];
    }
    txt << "after symGaussSeidel: backward " << lv2.hasBackward << " bwdCells " << lv2.bwdCells.size() << " in place "
        << inPlace << "\n" << std::flush;
    // 4: the field of 2 again from zero, another source, on the grown set
    cudaCheck(cudaMemsetAsync(psiA.data(), 0, psiA.size()*sizeof(scalar), cudaStreamPerThread), "psi = 0");
    deviceSymGaussSeidel(v, dbA2, psiA, normOf(bA2), 1e-30, 0.0, 12, &p, 0, 1, false);
    keep(p, psiA);
    // 5: symGaussSeidel, the pair of 1 in the fused walk, from where 1 left it
    deviceSymGaussSeidelFused(2, comps, 1e-30, 0.0, 10, 0, 1, true, pf);
    keep(pf[0], psiU0);
    keep(pf[1], psiU1);
    // 6: GaussSeidel in the host loop
    deviceSymGaussSeidel(v, dbA, psiD, normOf(bA), 1e-30, 0.0, 10, &p, 0, 2, false);
    keep(p, psiD);
    std::ofstream bin(out + ".bin", std::ios::binary);
    bin.write(reinterpret_cast<const char*>(bits.data()), static_cast<std::streamsize>(bits.size()*sizeof(scalar)));
    return true;
}

}   // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "validation/pitzDaily";
    char tmpl[] = "/tmp/gs_lean_levels_XXXXXX";
    const char* dirC = mkdtemp(tmpl);
    if (dirC == nullptr)
    {
        std::printf("FAIL: no temporary directory\n");
        return 1;
    }
    const std::string dir(dirC);
    std::printf("The device Gauss-Seidel loop's memory switches (%s):\n", caseDir.c_str());
    // arm: name, the switches, the index gather, the controls
    struct Arm
    {
        const char* name;
        bool lean;
        bool index;
        const char* control;
    };
    const Arm arms[] =
    {
        {"ref", false, false, nullptr},
        {"lean", true, false, nullptr},
        {"ref-index", false, true, nullptr},
        {"lean-index", true, true, nullptr},
        {"moved", true, false, "BRAE_CONTROL_GS_LEVELS_MOVED"},
        {"moved-index", true, true, "BRAE_CONTROL_GS_LEVELS_MOVED"},
        {"norm-skip", true, false, "BRAE_CONTROL_GS_LEAN_NORM_SKIP"},
    };
    int rc[7] = {};
    for (int a = 0; a < 7; ++a)
    {
        const Arm arm = arms[a];
        rc[a] = inChild([&, arm]()
        {
            setenv("BRAE_GS_HOST_SMOOTHER", "0", 1);
            setenv("BRAE_MEMX_GS_LEAN_LEVELS", arm.lean ? "1" : "0", 1);
            setenv("BRAE_MEMX_GS_LEAN_NORM", arm.lean ? "1" : "0", 1);
            if (arm.index)
            {
                setenv("BRAE_GS_LEVEL_GATHER", "0", 1);
            }
            if (arm.control)
            {
                setenv(arm.control, "1", 1);
            }
            return sequence(caseDir, dir + "/" + arm.name);
        });
        std::printf("    arm %-12s exit %d: %s", arm.name, rc[a], readFile(dir + "/" + arm.name + ".txt").c_str());
    }
    for (int a = 0; a < 4; ++a)
    {
        check(rc[a] == 0, (std::string("arm ") + arms[a].name + " runs").c_str());
    }
    const std::string ref = readFile(dir + "/ref.bin");
    const std::string refIndex = readFile(dir + "/ref-index.bin");
    check(!ref.empty() && ref.size() == refIndex.size(), "premise: the reference arms wrote their bits");
    const std::string leanTxt = readFile(dir + "/lean.txt");
    const std::string refTxt = readFile(dir + "/ref.txt");
    check(refTxt.find("after GaussSeidel: backward 1") != std::string::npos,
          "premise: without the switch the GaussSeidel solve builds the descending walk");
    check(leanTxt.find("after GaussSeidel: backward 0 bwdCells 0 bwdEntNbr 0") != std::string::npos,
          "BRAE_MEMX_GS_LEAN_LEVELS: after the GaussSeidel solve the set holds no descending walk");
    check(leanTxt.find("after symGaussSeidel: backward 1") != std::string::npos
          && leanTxt.find("in place 1") != std::string::npos,
          "...and the symGaussSeidel solve grows it in place: the set and its ascending walk where they were");
    check(readFile(dir + "/lean-index.txt").find("in place 1") != std::string::npos,
          "...with the index gather too");
    check(ref == readFile(dir + "/lean.bin"), "the switches: every field, residual and sweep count the reference's bits");
    check(refIndex == readFile(dir + "/lean-index.bin"), "...and with the index gather");
    check(readFile(dir + "/moved.txt").find("in place 0") != std::string::npos
          && readFile(dir + "/moved-index.txt").find("in place 0") != std::string::npos,
          "CONTROL, the growth moves the walk held: the address check sees it");
    const std::string movedIndex = readFile(dir + "/moved-index.bin");
    check(rc[5] != 0 || (movedIndex != refIndex && !movedIndex.empty()),
          "CONTROL, ...and the index gather's replay reads the moved walk: the bits differ");
    const std::string skip = readFile(dir + "/norm-skip.bin");
    check(rc[6] != 0 || (skip != ref && !skip.empty()), "CONTROL, the initial residual left as A psi: the bits differ");
    std::string rm = "rm -rf '" + dir + "'";
    if (std::system(rm.c_str()) != 0)
    {
        std::printf("  (the temporary directory %s was left)\n", dir.c_str());
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
