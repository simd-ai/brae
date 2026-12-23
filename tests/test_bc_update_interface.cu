// test_bc_update_interface -- the public boundary-condition update interface (src/finiteVolume/fields/bc_update/) on
// ONE GPU, with no backend installed: the identity, bit for bit, against the code paths the updates use today, and no
// device work of its own.
//
//   A  reduction    flowRateInletVelocity's divisor as DeviceSimpleSolver::updateFlowRateInlets forms it,
//                   deviceDot(rho_b, magSf mask) and deviceSumMag(mask), against bc::patchSum of the same; and
//                   bc::patchReduceDevice, which must leave device memory untouched
//   B  geometry     GeometricInletVelocityPatchField::areaCentre / ::inwardAxis and buildPatches' FvPatch::ppMin against
//                   bc::globalAreaCentre / globalInwardAxis / globalPointsMin, every patch of the case
//   C  zero faces   a patch split over two simulated ranks, one of them with no faces: the rank without faces gets the
//                   whole patch's value only by taking part in the reduction with the identity element
//   D  random       turbulentInlet's draws (cpu::turbulentInlet::State::update) against bc::drawVectors01 with the local
//                   map; and with a global map over two simulated ranks, the serial draws whatever the split
//   E  case path    bc::boundaryDataCaseDir against readTimeVaryingMapped's derivation
//   F  stages       the five solvers' tables declare; OpenFOAM's updated() model gives the decisions DeviceSimpleSolver
//                   and interFoam's device step encode by hand today (which updates run at which call)
//   G  dispatch     three non-commuting updates called directly and through StageSchedule::run: the same bytes, and,
//                   by stream capture, the same kernels in the same number
//   H  cost         host time of the default hooks and of a schedule run, against direct calls and a reduction
//
// usage: test_bc_update_interface <caseDir> [--control] [--print]
//   --control  THE NEGATIVE CONTROL: a backend whose reductions move the last bit and names another case root, a
//              zero-face rank that skips its reduction, a global map drawn as a local one, a guard-ignoring
//              registration and an update registered twice. Every arm must then FAIL: the run prints "CONTROL STRONG"
//              and exits non-zero only when all of them did (a control that leaves an arm passing is a weak control,
//              and exits 0).
//   --print    the stage tables, one row per instant
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"
#include "device_buffer.cuh"
#include "device_blas.cuh"
#include "of_random.cuh"
#include "turbulent_inlet_cpp.cuh"
#include "bc_backend.cuh"
#include "bc_patch_global.cuh"
#include "bc_stages.cuh"
#include "bc_stage_tables.cuh"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace brae;

namespace {

bool gControl = false;
int gArms = 0;
int gFailed = 0;

void arm(const char* name, bool ok, const std::string& detail)
{
    ++gArms;
    if (!ok)
    {
        ++gFailed;
    }
    std::printf("  %s %s: %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

template <typename T>
bool sameBytes(const T& a, const T& b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

std::string fmt(const char* f, double a)
{
    char buf[256];
    std::snprintf(buf, sizeof(buf), f, a);
    return buf;
}

struct NvtxRange
{
    explicit NvtxRange(const char* n)
    {
        nvtxRangePushA(n);
    }
    ~NvtxRange()
    {
        nvtxRangePop();
    }
};

// ---- the control's backend: every reduction moves the result by one ulp, and the case root is another directory -----
void perturbedReduce(void*, scalar* v, int n, bc::ReduceOp)
{
    for (int i = 0; i < n; ++i)
    {
        v[i] = std::nextafter(v[i], DBL_MAX);
    }
}

const char* perturbedRoot(void*)
{
    return "/elsewhere";
}

// ---- a two-rank reduction simulated in one process: the other rank's partial, added (or min'ed) in -----------------
struct OtherRank
{
    std::vector<scalar> values;
};

void simulatedReduce(void* ctx, scalar* v, int n, bc::ReduceOp op)
{
    const OtherRank& o = *static_cast<const OtherRank*>(ctx);
    for (int i = 0; i < n; ++i)
    {
        const scalar w = i < static_cast<int>(o.values.size()) ? o.values[static_cast<std::size_t>(i)]
                                                               : bc::reduceIdentity(op);
        v[i] = op == bc::ReduceOp::sum ? v[i] + w : (op == bc::ReduceOp::min ? std::min(v[i], w) : std::max(v[i], w));
    }
}

FvPatch slice(const FvPatch& p, label from, label to)
{
    FvPatch s;
    s.name = p.name;
    s.type = p.type;
    s.start = p.start + from;
    s.size = to - from;
    for (label i = from; i < to; ++i)
    {
        const std::size_t f = static_cast<std::size_t>(i);
        s.Cf.push_back(p.Cf[f]);
        s.nf.push_back(p.nf[f]);
        s.magSf.push_back(p.magSf[f]);
    }
    return s;
}

std::vector<scalar> moments(const FvPatch& p)
{
    const bc::PatchAreaMoments m = bc::localAreaMoments(p);
    return {m.sumCfMagSf.x, m.sumCfMagSf.y, m.sumCfMagSf.z, m.sumSf.x, m.sumSf.y, m.sumSf.z, m.sumMagSf};
}

// ---- A: reductions ------------------------------------------------------------------------------------------------
void armReduction(const std::vector<FvPatch>& patches, label nBnd)
{
    bool ok = true;
    int compared = 0;
    double sample = 0;
    std::vector<scalar> rhoHost(static_cast<std::size_t>(nBnd));
    for (label i = 0; i < nBnd; ++i)
    {
        rhoHost[static_cast<std::size_t>(i)] = 1.2 + 0.05*std::sin(0.37*i);
    }
    DeviceBuffer<scalar> rho(rhoHost);
    label offset = 0;
    for (const FvPatch& p : patches)
    {
        std::vector<scalar> maskHost(static_cast<std::size_t>(nBnd), scalar(0));
        for (label i = 0; i < p.size; ++i)
        {
            maskHost[static_cast<std::size_t>(offset + i)] = p.magSf[static_cast<std::size_t>(i)];
        }
        offset += p.size;
        if (p.size == 0)
        {
            continue;
        }
        DeviceBuffer<scalar> mask(maskHost);
        scalar dotNow, sumNow, dotIf, sumIf;
        {
            NvtxRange r("A:reduce:current");
            dotNow = deviceDot(rho, mask);
            sumNow = deviceSumMag(mask);
        }
        {
            NvtxRange r("A:reduce:interface");
            dotIf = bc::patchSum(deviceDot(rho, mask));
            sumIf = bc::patchSum(deviceSumMag(mask));
        }
        ok = ok && sameBytes(dotNow, dotIf) && sameBytes(sumNow, sumIf);
        ++compared;
        sample = dotNow;
    }
    // the device-resident form leaves the device's bytes as they are
    std::vector<scalar> before = rho.host();
    {
        NvtxRange r("A:reduceDevice:interface");
        bc::patchReduceDevice(rho.data(), static_cast<int>(nBnd), bc::ReduceOp::sum);
    }
    std::vector<scalar> after = rho.host();
    const bool deviceUntouched = std::memcmp(before.data(), after.data(), before.size()*sizeof(scalar)) == 0;
    arm("A reduction", ok && deviceUntouched,
        std::to_string(compared) + " patches, gSum(rho*magSf) and gSum(magSf) bitwise; device buffer "
            + (deviceUntouched ? "untouched" : "CHANGED") + fmt("; e.g. %.17g", sample));
}

// ---- B: whole-patch geometry --------------------------------------------------------------------------------------
void armGeometry(const std::vector<FvPatch>& patches, const PrimitiveMesh& m)
{
    bool ok = true;
    int compared = 0;
    NvtxRange r("B:geometry:both");
    for (const FvPatch& p : patches)
    {
        if (p.size == 0)
        {
            continue;
        }
        const vector c0 = GeometricInletVelocityPatchField::areaCentre(p);
        const vector a0 = GeometricInletVelocityPatchField::inwardAxis(p);
        const vector c1 = bc::globalAreaCentre(p);
        const vector a1 = bc::globalInwardAxis(p);
        const vector m1 = bc::globalPointsMin(m, p.start, p.size);
        const bool same = sameBytes(c0, c1) && sameBytes(a0, a1) && sameBytes(p.ppMin, m1);
        if (!same)
        {
            std::printf("    patch %s: centre %.17g %.17g, axis %.17g %.17g, ppMin.z %.17g %.17g\n", p.name.c_str(),
                        c0.x, c1.x, a0.x, a1.x, p.ppMin.z, m1.z);
        }
        ok = ok && same;
        ++compared;
    }
    arm("B geometry", ok, std::to_string(compared) + " patches, area centre, inward axis and ppMin bitwise");
}

// ---- C: the zero-face rule ----------------------------------------------------------------------------------------
void armZeroFaces(const std::vector<FvPatch>& patches)
{
    const FvPatch* big = nullptr;
    for (const FvPatch& p : patches)
    {
        if (!big || p.size > big->size)
        {
            big = &p;
        }
    }
    const vector whole = bc::globalAreaCentre(*big);
    bool ok = true;
    double worst = 0;
    std::string detail;
    for (const label k : {label(0), big->size/3})
    {
        const FvPatch a = slice(*big, 0, k);
        const FvPatch b = slice(*big, k, big->size);
        OtherRank toA{moments(b)}, toB{moments(a)};
        vector seenByA, seenByB;
        {
            bc::BcBackend be;
            be.ctx = &toA;
            be.reduceHost = simulatedReduce;
            // the control's defect: the rank with no faces skips the collective
            const bool skip = gControl && a.size == 0;
            if (skip)
            {
                be.reduceHost = nullptr;
            }
            bc::BcBackendScope s(be);
            seenByA = bc::globalAreaCentre(a);
        }
        {
            bc::BcBackend be;
            be.ctx = &toB;
            be.reduceHost = simulatedReduce;
            bc::BcBackendScope s(be);
            seenByB = bc::globalAreaCentre(b);
        }
        // both ranks hold the same number (a + b == b + a), and the whole patch's to round-off (another sum order);
        // a rank with no faces adds 0 to the other's sum, so there it is the whole patch's bit for bit
        const double rel = std::fabs(seenByA.x - whole.x)/std::max(std::fabs(whole.x), 1e-300);
        worst = std::max(worst, rel);
        const bool agree = sameBytes(seenByA, seenByB) && rel < 1e-12 && (k != 0 || sameBytes(seenByA, whole));
        ok = ok && agree;
        detail += "split " + std::to_string(k) + "/" + std::to_string(big->size - k) + (agree ? " agree" : " DISAGREE")
                + "; ";
    }
    arm("C zero faces", ok, "patch " + big->name + ": " + detail + fmt("largest relative difference %.3g", worst));
}

// ---- D: random boundary state -------------------------------------------------------------------------------------
void armRandom()
{
    const std::size_t n = 37;
    std::vector<vector> ref(n), value(n);
    for (std::size_t f = 0; f < n; ++f)
    {
        ref[f] = vector{1.0 + 0.01*f, 0.2, -0.1*f};
        value[f] = vector{0.9, 0.1, 0.0};
    }
    const vector scale{0.05, 0.02, 0.03};
    const scalar alpha = 0.1;
    // today's draws: three scalar01() per face, x, y, z of one face before the next face's, from the generator seeded
    // at 0 -- the loop of cpu::turbulentInlet::State::update (turbulent_inlet_cpp.cuh), as it stands
    OFRandom today(0);
    std::vector<vector> r0(n);
    for (std::size_t f = 0; f < n; ++f)
    {
        r0[f].x = today.scalar01();
        r0[f].y = today.scalar01();
        r0[f].z = today.scalar01();
    }
    // the interface's draws, with the local map
    OFRandom g(0);
    std::vector<vector> r;
    bc::drawVectors01(g, bc::PatchDrawMap{}, n, r);
    const bool sameDraws = std::memcmp(r0.data(), r.data(), n*sizeof(vector)) == 0;
    // ...and the condition's own update: its generator ends where the interface's does (the same number of draws)
    cpu::turbulentInlet::State st(scale, ref, alpha);
    std::vector<vector> v0 = value;
    st.update(1, v0);
    const bool sameState = st.ranGen.next() == g.next();
    // For information only, not a criterion: the blend re-evaluated here from the interface's draws. It is another
    // compilation of the same expression, so the host compiler may contract it to fused multiply-adds differently
    // (aarch64 GCC contracts by default); the first run of this test measured it different from the condition's.
    std::vector<vector> v1 = value;
    const scalar rmsCorr = std::sqrt(12.0*(2.0*alpha - alpha*alpha))/alpha;
    double blendDiff = 0;
    for (std::size_t f = 0; f < n; ++f)
    {
        const vector& rf = ref[f];
        const scalar magRef = std::sqrt(rf.x*rf.x + rf.y*rf.y + rf.z*rf.z);
        const vector fl{(r[f].x - 0.5)*scale.x, (r[f].y - 0.5)*scale.y, (r[f].z - 0.5)*scale.z};
        const vector t{rmsCorr*fl.x*magRef, rmsCorr*fl.y*magRef, rmsCorr*fl.z*magRef};
        const vector u{rf.x + t.x, rf.y + t.y, rf.z + t.z};
        const scalar b = 1.0 - alpha;
        v1[f] = vector{b*v1[f].x + alpha*u.x, b*v1[f].y + alpha*u.y, b*v1[f].z + alpha*u.z};
        blendDiff = std::max({blendDiff, std::fabs(v1[f].x - v0[f].x), std::fabs(v1[f].y - v0[f].y),
                              std::fabs(v1[f].z - v0[f].z)});
    }
    const bool local = sameDraws && sameState;
    // a global numbering over two simulated ranks: each draws the whole patch and keeps its own faces
    OFRandom serial(0);
    std::vector<vector> rs;
    bc::drawVectors01(serial, bc::PatchDrawMap{}, n, rs);
    bool global = true;
    for (const std::size_t k : {std::size_t(0), std::size_t(11)})
    {
        std::vector<vector> joined(n);
        std::vector<std::uint32_t> after;
        for (int rank = 0; rank < 2; ++rank)
        {
            const std::size_t from = rank == 0 ? 0 : k;
            const std::size_t to = rank == 0 ? k : n;
            bc::PatchDrawMap map;
            map.globalSize = static_cast<label>(n);
            map.localOf.assign(n, label(-1));
            for (std::size_t f = from; f < to; ++f)
            {
                map.localOf[f] = static_cast<label>(f - from);
            }
            // the control's defect: the map's global numbering dropped, each rank drawing for its own faces
            if (gControl)
            {
                map = bc::PatchDrawMap{};
            }
            OFRandom gr(0);
            std::vector<vector> mine;
            bc::drawVectors01(gr, map, to - from, mine);
            for (std::size_t f = from; f < to; ++f)
            {
                joined[f] = mine[f - from];
            }
            after.push_back(gr.next());
        }
        OFRandom tail(0);
        std::vector<vector> skip;
        bc::drawVectors01(tail, bc::PatchDrawMap{}, n, skip);
        const std::uint32_t serialNext = tail.next();
        global = global && std::memcmp(joined.data(), rs.data(), n*sizeof(vector)) == 0 && after[0] == serialNext
              && after[1] == serialNext;
    }
    arm("D random", local && global,
        std::string("local map: turbulentInlet's draws ") + (sameDraws ? "bitwise" : "DIFFER") + ", its generator state "
            + (sameState ? "the same" : "DIFFERENT") + "; global map, splits 0/37 and 11/26: serial draws and generator "
            + "state " + (global ? "bitwise" : "DIFFER") + fmt("; (info) blend recomputed here, largest difference %.3g",
                                                               blendDiff));
}

// ---- E: the case root ---------------------------------------------------------------------------------------------
void armCasePath()
{
    const char* paths[] = {"/data/case/0/U", "/data/case/processor3/0.5/U", "rel/case/1000/T"};
    bool ok = true;
    for (const char* fp : paths)
    {
        const std::string fieldPath(fp);
        const std::size_t s1 = fieldPath.rfind('/');
        const std::string timeP = fieldPath.substr(0, s1);
        const std::string today = timeP.substr(0, timeP.rfind('/'));   // readTimeVaryingMapped (foam_field_reader.cuh)
        ok = ok && bc::boundaryDataCaseDir(fieldPath) == today;
    }
    arm("E case path", ok, "3 field paths, boundaryData's case directory as readTimeVaryingMapped takes it");
}

// ---- F: the stage tables and OpenFOAM's updated() model ------------------------------------------------------------
struct Probe
{
    struct Hit
    {
        bc::Instant instant;
        int corrector;
        int nonOrth;
        bool fieldUpdated;
    };
    std::vector<Hit> hits;
};

void probeFn(void* owner, const bc::StageContext& c)
{
    static_cast<Probe*>(owner)->hits.push_back(Probe::Hit{c.instant, c.corrector, c.nonOrth, c.fieldUpdated});
}

bool ranAt(const Probe& p, bc::Instant i, int corr, int nonOrth)
{
    for (const Probe::Hit& h : p.hits)
    {
        if (h.instant == i && h.corrector == corr && (nonOrth < 0 || h.nonOrth == nonOrth))
        {
            return true;
        }
    }
    return false;
}

// the order pimpleStep/step() and interFoam's device step run the instants in, one outer corrector
void runOuter(bc::StageSchedule& s, int nCorr, int nNonOrth, bool momentumPredictor, bool turbulence)
{
    bc::StageContext c;
    c.momentumPredictor = momentumPredictor;
    s.run(bc::Instant::UConstruct, c);
    if (momentumPredictor)
    {
        s.run(bc::Instant::UEvaluateSolve, c);
    }
    for (int corr = 0; corr < nCorr; ++corr)
    {
        c.corrector = corr;
        s.run(bc::Instant::HbyAConstrain, c);
        s.run(bc::Instant::pConstrain, c);
        for (int pass = 0; pass <= nNonOrth; ++pass)
        {
            c.nonOrth = pass;
            s.run(bc::Instant::pConstruct, c);
            s.run(bc::Instant::pEvaluateSolve, c);
        }
        c.nonOrth = 0;
        s.run(bc::Instant::pAssignRelax, c);
        s.run(bc::Instant::UAssignCorrect, c);
        s.run(bc::Instant::UEvaluateCorrect, c);
    }
    if (turbulence)
    {
        c.corrector = 0;
        for (const bc::StageSpec& row : bc::kKEpsilonStages)
        {
            s.run(row.instant, c);
        }
    }
}

void armStages(bool print)
{
    // every solver with every closure declares, and an instant it lacks is refused by name
    int declared = 0;
    bool refuses = false;
    const bc::Solver solvers[] = {bc::Solver::simpleFoam, bc::Solver::pimpleFoam, bc::Solver::rhoSimpleFoam,
                                  bc::Solver::interFoam, bc::Solver::rhoCentralFoam};
    const bc::Closure closures[] = {bc::Closure::laminar, bc::Closure::kEpsilon, bc::Closure::kOmegaSST,
                                    bc::Closure::SpalartAllmaras};
    for (const bc::Solver sv : solvers)
    {
        for (const bc::Closure cl : closures)
        {
            bc::StageSchedule s;
            bc::declareSolver(s, sv, cl);
            ++declared;
            if (sv == bc::Solver::simpleFoam && cl == bc::Closure::kEpsilon)
            {
                try
                {
                    Probe p;
                    s.add(bc::Instant::alphaEvaluateLimiter, probeFn, &p, bc::UpdateRule::guarded, "probe");
                }
                catch (const std::runtime_error&)
                {
                    refuses = true;
                }
            }
            if (print && cl == bc::Closure::kEpsilon)
            {
                static const char* names[] = {"simpleFoam", "pimpleFoam", "rhoSimpleFoam", "interFoam",
                                              "rhoCentralFoam"};
                std::printf("  -- %s + kEpsilon\n", names[static_cast<int>(sv)]);
                for (const bc::Instant i : s.order())
                {
                    const bc::StageSpec& r = *s.spec(i);
                    std::printf("     %-14s %-8s %s\n", bc::eventName(r.event), bc::fieldNameOrNone(r.field), r.ofSite);
                }
            }
        }
    }
    // the decisions, over a grid of PIMPLE controls
    int cases = 0;
    int mismatches = 0;
    for (int nOuter = 1; nOuter <= 2; ++nOuter)
    for (int nCorr = 1; nCorr <= 3; ++nCorr)
    for (int nNonOrth = 0; nNonOrth <= 2; ++nNonOrth)
    for (int mp = 0; mp <= 1; ++mp)
    {
        bc::StageSchedule s;
        bc::declareSolver(s, bc::Solver::pimpleFoam, bc::Closure::kEpsilon);
        Probe uEval, uFlag, uSolve, uCtor, pCtor, epsTop, epsCtor, kCtor, nut;
        // the control's defect: U's flux-conditional update registered against the guard
        s.add(bc::Instant::UEvaluateCorrect, probeFn, &uEval,
              gControl ? bc::UpdateRule::always : bc::UpdateRule::guarded, "U at pEqn's evaluate");
        // interFoam's classification of that call (DeviceUBoundaryCall: evaluate or evaluateStillUpdated) reads the
        // flag whether or not the update runs: an item that always runs and only looks at it
        s.add(bc::Instant::UEvaluateCorrect, probeFn, &uFlag, bc::UpdateRule::always, "U's flag at pEqn's evaluate");
        s.add(bc::Instant::UEvaluateSolve, probeFn, &uSolve, bc::UpdateRule::guarded, "U at the solve's evaluate");
        s.add(bc::Instant::UConstruct, probeFn, &uCtor, bc::UpdateRule::guarded, "U at the assembly");
        s.add(bc::Instant::pConstruct, probeFn, &pCtor, bc::UpdateRule::guarded, "p at the pressure assembly");
        s.add(bc::Instant::dissipationUpdateCoeffs, probeFn, &epsTop, bc::UpdateRule::guarded, "epsilon at the top");
        s.add(bc::Instant::dissipationConstruct, probeFn, &epsCtor, bc::UpdateRule::guarded, "epsilon at epsEqn");
        s.add(bc::Instant::kConstruct, probeFn, &kCtor, bc::UpdateRule::guarded, "k at kEqn");
        s.add(bc::Instant::nutEvaluate, probeFn, &nut, bc::UpdateRule::guarded, "nut at correctNut");
        s.seal();
        bc::StageContext c;
        s.run(bc::Instant::timeAdvance, c);
        for (int oc = 0; oc < nOuter; ++oc)
        {
            uEval.hits.clear();
            uFlag.hits.clear();
            uSolve.hits.clear();
            uCtor.hits.clear();
            pCtor.hits.clear();
            runOuter(s, nCorr, nNonOrth, mp != 0, oc == nOuter - 1);
            for (int corr = 0; corr < nCorr; ++corr)
            {
                ++cases;
                // DeviceSimpleSolver's hand-written rule at pEqn.H's U.correctBoundaryConditions():
                //   (ctl_.innerCorrector > 0 || ctl_.momentumPredictor)   device_simple_foam.cu, correctPressureVelocity
                // interFoam's device step: stillUpdated = (corr == 0) && !ctl.momentumPredictor   device_inter_step.cu
                const bool braeSimple = corr > 0 || mp != 0;
                const bool braeInter = !((corr == 0) && mp == 0);
                const bool model = ranAt(uEval, bc::Instant::UEvaluateCorrect, corr, -1);
                // interFoam's DeviceUBoundaryCall at that call: evaluateStillUpdated exactly where the flag stands
                bool flag = false;
                for (const Probe::Hit& h : uFlag.hits)
                {
                    if (h.corrector == corr)
                    {
                        flag = h.fieldUpdated;
                    }
                }
                const bool stillUpdatedMatches = flag == ((corr == 0) && mp == 0);
                // the pressure assembly's update at every non-orthogonal pass (fixedMean, coded p, outletMachNumber:
                // once at the assembly and again at every pass > 0)
                bool everyPass = true;
                for (int pass = 0; pass <= nNonOrth; ++pass)
                {
                    everyPass = everyPass && ranAt(pCtor, bc::Instant::pConstruct, corr, pass);
                }
                if (model != braeSimple || model != braeInter || !stillUpdatedMatches || !everyPass)
                {
                    ++mismatches;
                }
            }
            // the assembly always updates; the predictor solve's evaluate never re-runs updateCoeffs
            // (DeviceUBoundaryCall::evaluateAfterPredictor)
            ++cases;
            if (uCtor.hits.size() != 1 || !uSolve.hits.empty())
            {
                ++mismatches;
            }
        }
        // kEpsilon::correct: epsilon's update at the top, none at epsEqn (still updated), k's at kEqn, nut's at
        // correctNut -- DeviceSimpleSolver::correctTurbulence's one switch of each
        ++cases;
        if (epsTop.hits.size() != 1 || !epsCtor.hits.empty() || kCtor.hits.size() != 1 || nut.hits.size() != 1)
        {
            ++mismatches;
        }
    }
    arm("F stages", refuses && mismatches == 0,
        std::to_string(declared) + " solver x closure schedules declared; an undeclared instant "
            + (refuses ? "refused" : "NOT refused") + "; " + std::to_string(cases) + " decisions, "
            + std::to_string(mismatches) + " differ from the hand-written rules");
}

// ---- G: dispatch through the schedule -----------------------------------------------------------------------------
__global__ void twiceOnePlusKernel(scalar* x, int n)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = 2.0*x[i] + 1.0;
}

__global__ void squareKernel(scalar* x, int n)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i]*x[i];
}

__global__ void minusHalfKernel(scalar* x, int n)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] - 0.5;
}

struct FamilyData
{
    DeviceBuffer<scalar>* x;
    bool present;   // whether the case has the family: an absent one returns at once, as today's update* members do
};

__attribute__((noinline)) void updateA(FamilyData& d)
{
    if (!d.present) return;
    const int n = static_cast<int>(d.x->size());
    twiceOnePlusKernel<<<(n + 255)/256, 256>>>(d.x->data(), n);
}

__attribute__((noinline)) void updateB(FamilyData& d)
{
    if (!d.present) return;
    const int n = static_cast<int>(d.x->size());
    squareKernel<<<(n + 255)/256, 256>>>(d.x->data(), n);
}

__attribute__((noinline)) void updateC(FamilyData& d)
{
    if (!d.present) return;
    const int n = static_cast<int>(d.x->size());
    minusHalfKernel<<<(n + 255)/256, 256>>>(d.x->data(), n);
}

void thunkA(void* o, const bc::StageContext&) { updateA(*static_cast<FamilyData*>(o)); }
void thunkB(void* o, const bc::StageContext&) { updateB(*static_cast<FamilyData*>(o)); }
void thunkC(void* o, const bc::StageContext&) { updateC(*static_cast<FamilyData*>(o)); }

// The driver's three calls, registered in its order. The control's defect: one of them registered twice, the
// added launch a schedule must never make
void registerABC(bc::StageSchedule& s, FamilyData& d)
{
    s.add(bc::Instant::UConstruct, thunkA, &d, bc::UpdateRule::guarded, "A");
    s.add(bc::Instant::UConstruct, thunkB, &d, bc::UpdateRule::guarded, "B");
    s.add(bc::Instant::UConstruct, thunkC, &d, bc::UpdateRule::guarded, "C");
    if (gControl)
    {
        s.add(bc::Instant::UConstruct, thunkA, &d, bc::UpdateRule::guarded, "A again");
    }
}

int capturedKernels(const std::function<void()>& work, std::vector<void*>& funcs)
{
    cudaGraph_t graph;
    cudaCheck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "begin capture");
    work();
    cudaCheck(cudaStreamEndCapture(cudaStreamPerThread, &graph), "end capture");
    size_t n = 0;
    cudaCheck(cudaGraphGetNodes(graph, nullptr, &n), "graph nodes");
    std::vector<cudaGraphNode_t> nodes(n);
    cudaCheck(cudaGraphGetNodes(graph, nodes.data(), &n), "graph nodes");
    // one stream's capture is a chain: walk it from its root, so that the order is the launch order
    cudaGraphNode_t cur = nullptr;
    for (cudaGraphNode_t nd : nodes)
    {
        size_t nDeps = 0;
        cudaCheck(cudaGraphNodeGetDependencies(nd, nullptr, nullptr, &nDeps), "dependencies");
        if (nDeps == 0)
        {
            cur = nd;
            break;
        }
    }
    int kernels = 0;
    size_t walked = 0;
    while (cur != nullptr)
    {
        ++walked;
        cudaGraphNodeType t;
        cudaCheck(cudaGraphNodeGetType(cur, &t), "node type");
        if (t == cudaGraphNodeTypeKernel)
        {
            cudaKernelNodeParams kp;
            cudaCheck(cudaGraphKernelNodeGetParams(cur, &kp), "kernel params");
            funcs.push_back(kp.func);
            ++kernels;
        }
        size_t nDep = 0;
        cudaCheck(cudaGraphNodeGetDependentNodes(cur, nullptr, nullptr, &nDep), "dependents");
        if (nDep == 0)
        {
            break;
        }
        std::vector<cudaGraphNode_t> next(nDep);
        cudaCheck(cudaGraphNodeGetDependentNodes(cur, next.data(), nullptr, &nDep), "dependents");
        cur = next[0];
    }
    if (walked != n)
    {
        kernels = -1;   // not a chain
    }
    cudaGraphDestroy(graph);
    return static_cast<int>(n) == kernels ? kernels : -1;   // -1: not a chain, or a node that is not a kernel
}

void armDispatch()
{
    const int n = 4096;
    std::vector<scalar> x0(n);
    for (int i = 0; i < n; ++i) x0[static_cast<std::size_t>(i)] = 0.001*i - 1.3;
    DeviceBuffer<scalar> xa(x0), xb(x0);
    FamilyData da{&xa, true}, db{&xb, true};
    bc::StageSchedule s;
    bc::declareSolver(s, bc::Solver::pimpleFoam, bc::Closure::laminar);
    registerABC(s, db);
    s.seal();
    std::vector<void*> fa, fb;
    int ka, kb;
    {
        NvtxRange r("G:dispatch:current");
        ka = capturedKernels([&]() { updateA(da); updateB(da); updateC(da); }, fa);
    }
    {
        NvtxRange r("G:dispatch:interface");
        kb = capturedKernels([&]() { s.run(bc::Instant::UConstruct, bc::StageContext{}); }, fb);
    }
    // ...and the same work run, not captured, for the bytes
    {
        NvtxRange r("G:run:current");
        updateA(da);
        updateB(da);
        updateC(da);
    }
    {
        // a fresh schedule for the run: the captured run above has set U's flag, and a second UConstruct of the same
        // step would be skipped by the guard, as OpenFOAM's would
        bc::StageSchedule s2;
        bc::declareSolver(s2, bc::Solver::pimpleFoam, bc::Closure::laminar);
        registerABC(s2, db);
        s2.seal();
        NvtxRange r("G:run:interface");
        s2.run(bc::Instant::UConstruct, bc::StageContext{});
    }
    cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "sync");
    const std::vector<scalar> ha = xa.host(), hb = xb.host();
    const bool bytes = std::memcmp(ha.data(), hb.data(), ha.size()*sizeof(scalar)) == 0;
    const bool sameKernels = ka == 3 && kb == 3 && fa == fb;
    arm("G dispatch", bytes && sameKernels,
        std::string("values ") + (bytes ? "bitwise" : "DIFFER") + "; captured kernels direct " + std::to_string(ka)
            + ", through the schedule " + std::to_string(kb) + (fa == fb ? ", same kernels in the same order" : ", NOT the same"));
}

// ---- H: host cost -------------------------------------------------------------------------------------------------
__attribute__((noinline)) void absentUpdate(FamilyData& d)
{
    if (!d.present) return;
    updateA(d);
}

void absentThunk(void* o, const bc::StageContext&) { absentUpdate(*static_cast<FamilyData*>(o)); }

void armCost(label nBnd)
{
    using Clock = std::chrono::steady_clock;
    // Each figure is taken in 7 interleaved rounds; the minimum and the median are printed (the GB10 is shared, and its
    // cores are of two kinds: run pinned to one core for these numbers)
    const int nRounds = 7;
    volatile scalar sink = 0;
    const long nCalls = 20000000;
    const long nRuns = 5000000;
    DeviceBuffer<scalar> dummy(std::vector<scalar>(1, 0.0));
    FamilyData absent{&dummy, false};
    bc::StageSchedule empty;
    bc::declareSolver(empty, bc::Solver::pimpleFoam, bc::Closure::laminar);
    empty.seal();
    bc::StageSchedule five;
    bc::declareSolver(five, bc::Solver::pimpleFoam, bc::Closure::laminar);
    for (int k = 0; k < 5; ++k)
    {
        five.add(bc::Instant::UEvaluateCorrect, absentThunk, &absent, bc::UpdateRule::always, "absent");
    }
    five.seal();
    std::vector<scalar> h(static_cast<std::size_t>(nBnd), 1.0);
    DeviceBuffer<scalar> a(h), b(h);
    const int nDots = 500;
    auto ns = [](Clock::time_point t0, double n) {
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count()/n;
    };
    std::vector<double> base, sum, direct, none, reg5, dot;
    for (int round = 0; round < nRounds; ++round)
    {
        // a dependent chain of additions, without and with the default patchSum in it
        scalar x = 1.0;
        auto t0 = Clock::now();
        for (long i = 0; i < nCalls; ++i)
        {
            x = x + 1e-300;
            sink = x;
        }
        base.push_back(ns(t0, nCalls));
        x = 1.0;
        t0 = Clock::now();
        for (long i = 0; i < nCalls; ++i)
        {
            x = bc::patchSum(x + 1e-300);
            sink = x;
        }
        sum.push_back(ns(t0, nCalls));
        // five update families the case does not have: today five direct member calls that return at once; through
        // the schedule, an instant with nothing registered, and the five registered
        t0 = Clock::now();
        for (long i = 0; i < nRuns; ++i)
        {
            absentUpdate(absent);
            absentUpdate(absent);
            absentUpdate(absent);
            absentUpdate(absent);
            absentUpdate(absent);
        }
        direct.push_back(ns(t0, nRuns));
        t0 = Clock::now();
        for (long i = 0; i < nRuns; ++i)
        {
            empty.run(bc::Instant::UConstruct, bc::StageContext{});
            empty.run(bc::Instant::UEvaluateCorrect, bc::StageContext{});
        }
        none.push_back(ns(t0, 2.0*nRuns));
        t0 = Clock::now();
        for (long i = 0; i < nRuns; ++i)
        {
            five.run(bc::Instant::UEvaluateCorrect, bc::StageContext{});
        }
        reg5.push_back(ns(t0, nRuns));
        // a reduction an update makes today, with its device-to-host copy
        scalar acc = 0;
        t0 = Clock::now();
        for (int i = 0; i < nDots; ++i)
        {
            acc += deviceDot(a, b);
        }
        dot.push_back(ns(t0, nDots)/1000.0);
        sink = sink + acc;
    }
    auto minMed = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f/%.2f", v.front(), v[v.size()/2]);
        return std::string(buf);
    };
    std::printf("  COST (min/median of %d rounds) default patchSum in a dependent chain %s ns/iteration, the chain without "
                "it %s ns; five absent families: five direct calls %s ns, schedule run with none registered %s ns, with "
                "the five registered %s ns; deviceDot over %d boundary faces %s us/call\n",
                nRounds, minMed(sum).c_str(), minMed(base).c_str(), minMed(direct).c_str(), minMed(none).c_str(),
                minMed(reg5).c_str(), static_cast<int>(nBnd), minMed(dot).c_str());
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: %s <caseDir> [--control] [--print]\n", argv[0]);
        return 2;
    }
    bool print = false;
    for (int i = 2; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--control") gControl = true;
        if (std::string(argv[i]) == "--print") print = true;
    }
    PrimitiveMesh m;
    m.read(std::string(argv[1]) + "/constant/polyMesh");
    FvGeometry g;
    g.build(m);
    const std::vector<FvPatch> patches = buildPatches(m, g);
    label nBnd = 0;
    for (const FvPatch& p : patches) nBnd += p.size;
    std::printf("test_bc_update_interface: %s, %d cells, %zu patches, %d boundary faces%s\n", argv[1],
                static_cast<int>(m.nCells()), patches.size(), static_cast<int>(nBnd),
                gControl ? "  *** CONTROL: deliberately defective arms ***" : "");
    {
        bc::BcBackend be;
        if (gControl)
        {
            be.reduceHost = perturbedReduce;
            be.caseRoot = perturbedRoot;
        }
        bc::BcBackendScope s(be);
        std::printf("  backend installed: %s\n", bc::bcBackendInstalled() ? "yes (the control's)" : "no");
        armReduction(patches, nBnd);
        armGeometry(patches, m);
        NvtxRange r("E:casePath");
        armCasePath();
    }
    {
        NvtxRange r("C:zeroFaces");
        armZeroFaces(patches);
    }
    {
        NvtxRange r("D:random");
        armRandom();
    }
    {
        NvtxRange r("F:stages");
        armStages(print);
    }
    armDispatch();
    if (!gControl)
    {
        armCost(nBnd);
    }
    if (gControl)
    {
        std::printf("control: %d of %d arms failed: %s\n", gFailed, gArms,
                    gFailed == gArms ? "CONTROL STRONG, every arm failed with its defect in place"
                                     : "*** WEAK CONTROL: an arm passed with its defect in place ***");
        return gFailed == gArms ? 1 : 0;
    }
    std::printf("%s: %d of %d arms passed\n", gFailed == 0 ? "PASS" : "FAIL", gArms - gFailed, gArms);
    return gFailed == 0 ? 0 : 1;
}
