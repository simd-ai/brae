#pragma once
// linear_solver_setup.cuh -- fvSolution -> DeviceSimpleControls, for EVERY solver driver.
//
// This exists because the compressible driver was ported by copying the parts of gpuSimpleFoam it needed
// to make the physics run, and fifteen controls were left behind. Each one then fell back to a struct
// default whose own comment said it should come from fvSolution:
//
//   relTol{P,U,KE}   unset -> 0     => every equation solved to ABSOLUTE tolerance every outer iteration,
//                                      where OF does a loose solve (all six rhoSimpleFoam tutorials set it)
//   consistent       unread         => "consistent yes" silently ran SIMPLE instead of SIMPLEC
//   nNonOrth         unset -> 0     => nNonOrthogonalCorrectors ignored
//   gs{U,K,Eps}      unset -> false => "solver smoothSolver" ignored, always BiCGStab
//   {bicg,pcg}CheckEvery, useGraph, corrScaling, bodyForce
//
// None of that is visible in a converged field on a case that happens not to use them, which is why it
// survived. Reading them in ONE place is the structural fix: a new driver gets the whole set or none.
//
// Everything here is read-only on the dicts and writes only into ctl.

#include "solver_controls.cuh"
#include <regex>
#include "foam_dict.cuh"
#include "brae_notice.cuh"   // noticeApproximated / noticeIgnored
#include "solver_norm.cuh"   // readSolverNorm
#include "solution_relaxation.cuh"   // fieldRelaxation, equationRelaxation: solution.C's lookup
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// fvSolution solvers.{p,U,<second>,...} tolerances/relTol + smoothSolver selection, and the SIMPLE
// sub-dict controls (consistent / nNonOrthogonalCorrectors / bodyForce).
//
// secondName is the 2nd turbulence scalar's FIELD name: "omega" on kOmegaSST, "epsilon" on kEpsilon,
// unused when ctl.sa (SA solves nuTilda only). Pass it explicitly -- deriving it here would re-hardcode
// the thing that already went wrong once.
//
// algorithmDict is the fvSolution sub-dict holding the algorithm controls: "SIMPLE" for the steady
// solvers, "PIMPLE" for the transient one. OF parameterises this the same way -- solutionControl reads
// consistent/nNonOrthogonalCorrectors from subOrEmptyDict(algorithmName_) (solutionControl.C:46,51,302)
// and the name is a constructor argument defaulting to "SIMPLE" in simpleControl.H:100 and "PIMPLE" in
// pimpleControl.H:135. Hardcoding "SIMPLE" here would read nNonOrthogonalCorrectors as 0 on every
// transient case, so this is required, not cosmetic.
// WHAT THE CALLING DRIVER ACTUALLY RUNS, in OpenFOAM's own vocabulary, so the notices below compare like
// with like. It cannot be derived from the dictionary: two drivers reading the same fvSolution wire
// different things, and a notice describing the wrong one is as misleading as no notice at all -- it
// teaches the reader to discount them all.
//
// THE NAMES ARE OPENFOAM'S, and that is the whole point. PBiCGStab is "preconditioned bi-conjugate
// gradient stabilized ... using a run-time selectable preconditioner" (PBiCGStab.H), so brae's BiCGStab
// with a diagonal preconditioner IS `solver PBiCGStab; preconditioner diagonal;` and its DILU form IS
// `solver PBiCGStab; preconditioner DILU;`. Calling either "Jacobi-BiCGStab" and comparing that string
// against the dict's `PBiCGStab` announced a substitution on every field brae was running exactly as
// asked -- on essentially every tutorial in existence, since PBiCGStab is what they all name. Likewise
// brae's AMG-PCG is an AMG-preconditioned CG (device_amg.cuh), which is OF's `PCG` +
// `preconditioner GAMG`, NOT OF's `GAMG` -- that is multigrid as the solver, a different algorithm.
// What the case-order path runs on a nuTilda smoothSolver entry, said where it differs from the entry:
// symGaussSeidel with one sweep between residual evaluations (gsKESym and nSweepsKE are read from k's entry,
// which a Spalart-Allmaras case does not have). Kept, not ported -- user decision 2026-10-15, brae keeps its
// own smoother path where it has one. Shared by the reader and by a caller that owns the line
// (SolverRunsAs::turbulenceSmootherNoticedByCaller).
inline void noticeNuTildaCaseOrder(
    const DeviceSimpleControls& ctl,
    bool smoother = true)   // false: the sweep count only (a caller whose own line names the smoother)
{
    if (smoother && !ctl.gsNuTildaSym)
    {
        noticeApproximated("solvers/nuTilda smoother",
                           "'GaussSeidel' in the case (GaussSeidelSmoother.C sweeps ascending only); "
                           "brae runs symGaussSeidel on nuTilda (ascending, then back down).");
    }
    if (ctl.nSweepsNuTilda != 1)
    {
        noticeApproximated("solvers/nuTilda nSweeps",
                           std::to_string(ctl.nSweepsNuTilda) + " in the case; brae evaluates the "
                           "residual after every sweep (nSweeps 1), so its nuTilda solves stop "
                           "where OpenFOAM's do not.");
    }
}

struct SolverRunsAs
{
    // The pressure equation. The default is what every driver but the OF-mirror runs. Those drivers fall
    // back to a Jacobi-preconditioned CG on an interface-coupled mesh (cyclic/AMI, where the Galerkin
    // coarse operator cannot represent the interface edges), which this description does not carry: the
    // caller knows at run time, the reader does not.
    //
    // `GAMG` here names OpenFOAM's PRECONDITIONER, and it is the honest name for brae's V-cycle in both
    // places one runs: preconditioning a PCG on the symmetric pressure, and (since 2026-09-08, on the
    // OF-mirror's transonic branch) preconditioning a PBiCGStab on the asymmetric one -- OpenFOAM
    // registers GAMGPreconditioner in the asymmetric constructor table as well
    // (GAMGPreconditioner.C:37-42), so `solver PBiCGStab; preconditioner GAMG;` is a legal setting there.
    // A CALLER THAT SETS THIS PAIR MUST PRINT ITS OWN LINE: noticeSolverChoice below is silent whenever
    // the case names exactly what the caller runs, and brae's V-cycle is not OpenFOAM's GAMG (its own
    // agglomeration, a weighted-Jacobi smoother, one V-cycle where GAMGPreconditioner defaults to
    // nVcycles 2, an FP32 cycle by default), so that silence is a lie unless the caller breaks it.
    // rhoSimpleFoamDriver.cu's `transonic p preconditioner` notice is the worked example.
    std::string pSolver = "PCG";
    std::string pPrecon = "GAMG";
    // Does this driver precondition the ENERGY solve with DILU when the case asks? Only the OF-mirror
    // does; every compressible tutorial writes the energy field into the same regex block as U and k, so
    // a driver honouring two of the three still substitutes on the third.
    bool diluOnEnergy = false;
    // ...and does it honour `solver smoothSolver` on the ENERGY equation? Only the OF-mirror's CUDA arm
    // does. The flag exists because the notice is shared: a driver that substitutes must still say so,
    // and one that honours must not claim a substitution it no longer makes.
    bool smoothSolverOnEnergy = false;
    // ...and on momentum / the turbulence pair. Default true: every other driver has run OpenFOAM's own
    // sweep on those since the level-scheduled smoother landed. The OF-mirror sets all three from one
    // switch so the gate can compare the honoured path against the substituted one with the notices
    // truthful in BOTH modes.
    bool smoothSolverOnMomentum = true;
    bool smoothSolverOnTurbulence = true;
    // ...and does it run DILU whatever the dict says? The OF-mirror's HOST arm does -- pbicgstab.cuh is
    // DILU throughout -- so a case asking `none` or `diagonal` there gets DILU and has a right to be told.
    bool alwaysDilu = false;
    // ...and does the CALLER announce the momentum solve itself? The OF-mirror's colour Gauss-Seidel
    // experiment runs a solver this reader has no name for -- a multicolour Gauss-Seidel smoothSolver,
    // which is neither OpenFOAM's own sweep (what gsU = true asserts, and what silences the U notice)
    // nor the PBiCGStab the gsU = false notice would announce. With this set the reader still reads U's
    // tolerance, relTol, maxIter, minIter and nSweeps exactly as before and prints NO U notice; the
    // driver prints the one that is true. Default false: every other caller keeps the reader's lines.
    bool momentumNoticedByCaller = false;
    // ...and does the CALLER announce nuTilda's smoother and sweep count? simpleFoam's legacy driver does
    // when its colour rule is asked for: whether nuTilda then runs the case's own entry in colour order or
    // the case-order path's symGaussSeidel is decided after the mesh is read, so the reader cannot know which
    // line is true. The reader still reads the entry into ctl (gsNuTildaSym, nSweepsNuTilda).
    bool turbulenceSmootherNoticedByCaller = false;
    // The ONE field whose solver path runs OpenFOAM's fixed-count nSweeps branch (a negative nSweeps,
    // smoothSolver.C:95-119); the reader hands that field its raw value and refuses it on every other.
    std::string fixedSweepsField;
};

// THE DEGREE IS DERIVED, not chosen. fvMatrix::relax bounds the series' convergence ratio by the
// relaxation factor (see turbPreconFor), so a degree-d truncation leaves at most alpha^d of the error:
//
//     d = ceil( ln(POLY_TAU) / ln(alpha) )
//
// POLY_TAU is what the preconditioner alone is asked to remove. At alpha 0.9 the current 0.15 derives
// degree 19; at 0.8, 9; at 0.7, 6; at 0.5, 3.
//
// IT WAS 0.1 -- a tenfold reduction, the same order as the relTol a SIMPLE step asks of the whole solve
// -- and 0.25 replaced it on 2026-09-13 (FP-11, bench/results/rhoSimpleFoam_tutorials_gb10.md) because
// the tenfold target costs and buys nothing measurable. The evidence, all of it against OpenFOAM's own
// answer rather than against brae's trajectory:
//
//   - squareBend at 896,000 cells, 1500 iterations in BOTH codes, residuals at 1e-08 so the comparison
//     is of ANSWERS: degrees 22, 16, 12 and 8 all land within 7.1e-08 of OpenFOAM's velocity, 3.7e-08
//     of its pressure and 3.2e-07 to 5.6e-07 of its k, and the spread between degrees is UNORDERED in
//     the degree (8 is the closest, 16 the furthest), so it is the iterative tolerance, not the
//     preconditioner. The cost is ordered: the turbulence block 46.6, 40.1, 35.9, 32.4 ms per
//     iteration, and the whole run 247, 236, 230, 224 s against OpenFOAM-20-core's 638.
//   - turbulentFlatPlate:kEpsilon at y+ ~ 1 -- the case that DIVERGED until the turbulence solve
//     stopped being under-preconditioned, and the reason this derivation exists -- passes its gate at
//     degrees 22, 12 AND 8, with identical numbers (epsilon 1.383e-03, nut 1.884e-04).
//   - and the failure table below still decides the floor: everything that failed sits above
//     alpha^d = 0.65 and everything comfortable below 0.35.
//
// 0.25 WAS TRIED FIRST AND A GATE SAID NO, which is why the constant is 0.15 and not the 0.25 the
// converged comparison alone would have allowed. turb_precon_vs_openfoam holds brae's k/epsilon and nut
// EXTREMES against OpenFOAM's at outer iteration 12 -- a transient health check, not a converged one --
// and 0.25 (degree 14 at alpha 0.9) puts nut's minimum at 6.54e-05 against its 7.01e-05 bound. Swept on
// that fixture: degrees 22, 20, 18 and 16 pass (nut min 1.98e-04, 2.04e-04, 2.84e-04, 1.96e-04) and 14
// fails. So the comfortable threshold is nearer alpha^d = 0.19 than 0.35, and 0.15 sits below it with
// margin: degree 19 at alpha 0.9, three above the last degree measured good and five above the first
// measured bad. It still buys back most of the cost -- the turbulence block at 896,000 cells reads 46.6
// ms/it at degree 22 and 40.1 at 16 -- while the converged answer, which never moved across any of
// these degrees, stays where it was.
//
// THIS IS WHAT THE MEASURED FAILURES SAY, once alpha^d is the variable rather than d. Swept end to end
// on squareBend, cells at the bound floor at outer iteration 8, all at alpha = 0.9:
//
//     degree   alpha^d      112k        307k        896k
//        2      0.81     FAIL 287    FAIL 133    FAIL 908
//        3      0.729      ok*         ok          ok        (*epsilon min 89.6 against 173 higher up)
//        4      0.656      ok          ok        FAIL 2351
//        6      0.531      ok          ok          ok
//       10      0.349      ok          ok          ok
//       22      0.098      ok          ok          ok
//
// The apparent non-monotonicity -- degree 4 failing where the WEAKER degree 3 does not, reproducibly --
// is chaos on top of a preconditioner that barely preconditions: at alpha 0.9 degree 4 removes 34% of
// the error. Everything that failed sits above alpha^d = 0.65; everything comfortable sits below 0.35.
// A hardcoded 10 was a margin picked off that table and could not say why 4 was worse than 3; the
// truncation target can, and it moves with the case's own relaxation instead of being fixed to one.
//
// Cost, turbulence block at 307k, ms per outer iteration: diagonal 12.2 (and broken), degree 10 13.5,
// degree 22 15.2, degree 45 22.8, DILU 33.6. The derived degree costs 1.7 ms/it more than the magic
// number and 18.4 less than the factorisation.
constexpr scalar POLY_TAU = 0.15;
// ...and the cap. Above it the series is asked for more terms than have been validated (22 and 24 are
// the largest measured clean at 112k, 307k and 896k), and the honest answer there is the operator that
// needs no tuning at all: DILU. At TAU 0.25 the cap is reached only above alpha 0.944 (0.945 derives
// 25 and falls back), where at TAU 0.1 it fell back above 0.92. (0.943 derives 24 and is the last that
// does not.)
constexpr int POLY_DEG_KE_MAX = 24;

// THE ONE RULE for what preconditions a substituted PBiCGStab on a transported turbulence scalar, as a
// free function because there are TWO callers and they used to decide separately: readLinearSolverControls
// below, and the V2 simpleFoam driver, whose copy read `preconditioner` itself, keyed its escape hatch on
// BRAE_DILU rather than BRAE_DILU_KE, and had no Neumann series at all -- so a V2 case naming GAMG on the
// pair still got the bare diagonal that item 78 removed everywhere else. Sharing the decision is the point;
// a second copy is how the two drift.
//
//   the case NAMES a preconditioner   -> honour it (DILU, or the diagonal it asked for)
//   it names none, and the field is relaxed by alpha < 1
//                                     -> the degree-10 Neumann series, whose convergence ratio
//                                        fvMatrix::relax then bounds by alpha (see turbPreconFor)
//   it names none and there is no such bound
//                                     -> DILU, which needs none
//   the field runs as a smoothSolver  -> neither; there is no preconditioner in that path
struct TurbPreconChoice
{
    bool dilu = false;
    int  polyDeg = 1;                                  // 1 == plain Jacobi (the series' first term)
};
// The series' degree for `field` when fvMatrix::relax bounds it, 0 when it does not (no relaxation
// factor below 1, or a degree past POLY_DEG_KE_MAX). The one derivation turbPreconFor uses and the
// rhoSimpleFoam mirror's DILU-entry policy reuses (FP-2).
inline int neumannDegreeIfRelaxed(const FoamDict& fvSolution, const std::string& field, bool finalCorrector = true)
{
    const FoamDict* rf = fvSolution.subDict("relaxationFactors");
    const FoamDict* eqs = rf ? rf->subDict("equations") : nullptr;
    const FoamDict* src = eqs ? eqs : rf;
    scalar alpha = 1.0;
    if (src)
    {
        scalar a0 = 1;
        relaxation::factorFor(src, field, a0);
        scalar aFinal = a0;
        // <field>Final is asked for on PIMPLE's final iteration only (fvMatrix.C:1250-1263)
        if (finalCorrector || relaxation::finalUnderSimple())
        {
            relaxation::factorFor(src, field + "Final", aFinal);
        }
        alpha = std::fmax(a0, aFinal);
    }
    if (!(alpha < scalar(1))) return 0;
    const int d = static_cast<int>(std::ceil(std::log(POLY_TAU) / std::log(static_cast<double>(alpha))));
    return (d <= POLY_DEG_KE_MAX) ? std::max(2, d) : 0;
}
inline TurbPreconChoice turbPreconFor(const FoamDict* solvers,
                                      const FoamDict& fvSolution,
                                      const std::string& field,
                                      bool gs,
                                      bool finalCorrector = true)
{
    TurbPreconChoice c;
    if (gs) return c;                                  // a smoothSolver carries no preconditioner
    const FoamDict* sd = solvers ? solvers->subDict(field) : nullptr;
    const std::string prec = sd ? sd->wordHeadOr("preconditioner", "") : std::string();
    if (prec == "DILU") c.dilu = true;
    if (const char* e = std::getenv("BRAE_DILU_KE")) c.dilu = (std::atoi(e) != 0);
    if (c.dilu) return c;
    if (!prec.empty()) return c;                       // a named non-DILU preconditioner is the case's own
    // The blank a substitution leaves. fvMatrix::relax forces D >= sum|offdiag| and THEN divides by the
    // factor (fvMatrix.C:105-113), so a relaxed equation has sum|offdiag|/|a_ii| <= alpha and the series'
    // ratio is bounded by alpha, mesh-independently. Take the LARGEST factor that will be applied: a
    // `".*Final" 1.0` corrector has no bound even where the ordinary factor does
    // (neumannDegreeIfRelaxed). No bound, or more terms than are validated -> the factorisation.
    const int deg = neumannDegreeIfRelaxed(fvSolution, field, finalCorrector);
    if (deg > 0) c.polyDeg = deg;
    else         c.dilu = true;
    if (const char* e = std::getenv("BRAE_POLY_KE"))
    {
        c.polyDeg = std::max(1, std::atoi(e));
        if (c.polyDeg > 1) c.dilu = false;
    }
    return c;
}

inline void readLinearSolverControls(
    const FoamDict& fvSolution,
    const std::string& secondName,
    DeviceSimpleControls& ctl,
    const std::string& algorithmDict = "SIMPLE",
    // The energy field's name (h or e), for the compressible callers. Empty = no energy equation.
    const std::string& heName = "",
    // What the CALLER actually runs -- see SolverRunsAs. Defaulted to the legacy/incompressible drivers,
    // so every existing call site keeps describing itself correctly.
    const SolverRunsAs& runsAs = SolverRunsAs{})
{
    const FoamDict* solvers = fvSolution.subDict("solvers");

    // AN ENTRY THAT NAMES NO SOLVER is refused, as OpenFOAM refuses it: lduMatrix::solver::New takes the
    // solver from `solverControls.get<word>("solver")` (lduMatrixSolver.C:148), which has no default. brae
    // read such an entry's tolerances and ran its own default solver on it with no notice -- found on the
    // boxy5 UAV, where an edit left `"(U|nuTilda)" { }` and nuTilda ran Neumann6-BiCGStab. Checked for the
    // fields this reader resolves an entry for; an entry that is absent altogether keeps the defaults below.
    {
        std::vector<std::string> fields = {"p", "U"};
        if (ctl.turbulent && !ctl.les)
        {
            if (ctl.sa)
            {
                fields.push_back("nuTilda");
            }
            else
            {
                fields.push_back("k");
                fields.push_back(secondName);
            }
        }
        if (!heName.empty()) fields.push_back(heName);
        for (const std::string& f : fields)
        {
            const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
            if (s && s->wordOr("solver", "").empty())
                throw std::runtime_error(
                    "system/fvSolution: the solvers entry that matches '" + f + "' names no `solver`. OpenFOAM "
                    "refuses it (lduMatrix::solver::New reads the keyword with no default, "
                    "lduMatrixSolver.C:148); brae would run a default of its own in its place, so it refuses too.");
        }
    }

    auto solverTol = [&](const std::string& f, scalar def)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        return s ? s->scalarOr("tolerance", def) : def;
    };
    auto solverRelTol = [&](const std::string& f)   // SIMPLE only needs a loose per-step solve
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        return s ? s->scalarOr("relTol", 0.0) : 0.0;
    };
    // OF lduMatrix::solver reads maxIter (default 1000) and minIter (default 0) from the same
    // sub-dictionary. Both change WHERE the solve stops, so an unread `maxIter 10` is not a performance
    // detail -- see the note in DeviceSimpleControls.
    auto solverMaxIter = [&](const std::string& f, int def)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        return s ? s->intOr("maxIter", static_cast<int>(def)) : def;
    };
    auto solverMinIter = [&](const std::string& f, int def)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        return s ? s->intOr("minIter", static_cast<int>(def)) : def;
    };
    // Does this driver precondition field f with DILU? Not a property of the dictionary -- see
    // SolverRunsAs -- and the BRAE_DILU / BRAE_DILU_KE hatches move it again, so the notices consult the
    // same answer the solve will use rather than a second copy of the rule.
    auto diluHere = [&](const std::string& f) -> bool
    {
        if (runsAs.alwaysDilu) return true;
        const bool wires = (f == "U" || f == "k" || f == secondName || f == "nuTilda")
                        || (runsAs.diluOnEnergy && !heName.empty() && f == heName);
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        bool on = wires && s && s->wordHeadOr("preconditioner", "") == "DILU";
        const char* e = nullptr;
        if (f == "U") e = std::getenv("BRAE_DILU");
        else if (f == "k" || f == secondName || f == "nuTilda") e = std::getenv("BRAE_DILU_KE");
        if (e) on = wires && (std::atoi(e) != 0);
        return on;
    };
    // ...and the same question for the polynomial: on the transported scalars, a blank `preconditioner`
    // is filled by a truncated Neumann series rather than by the bare diagonal (see the block that sets
    // ctl.polyDegKE). The notices below have to name what RUNS, so they ask the same question here
    // rather than printing "diagonal" over a solve that is not one.
    // The notices name what RUNS, by asking turbPreconFor -- the same function the policy below assigns
    // from. A notice that said `diagonal` over a Neumann-preconditioned solve, or stayed silent over a
    // DILU the caller never applied, is the defect this pair of readings exists to prevent.
    auto krylovPreconGs = [&](const std::string& f, bool gs) -> std::string
    {
        if (gs) return std::string("diagonal");            // unused: a smoothSolver has no preconditioner
        const FoamDict* sd = solvers ? solvers->subDict(f) : nullptr;
        const bool named = sd && !sd->wordHeadOr("preconditioner", "").empty();
        const TurbPreconChoice c = turbPreconFor(solvers, fvSolution, f, gs, algorithmDict == "PIMPLE");
        if (c.polyDeg > 1)
        {
            return "a degree-" + std::to_string(c.polyDeg) + " truncated Neumann series (the case names none)";
        }
        if (c.dilu && !named)
        {
            return "DILU (the case names none, and relaxes " + f + " by 1 or not at all, which leaves the "
                   "cheaper polynomial preconditioner without a convergence bound)";
        }
        return c.dilu ? std::string("DILU") : std::string("diagonal");
    };
    auto krylovPrecon = [&](const std::string& f) -> std::string
    {
        return diluHere(f) ? "DILU" : "diagonal";
    };

    // E2/E3 (dict_audit): SAY what brae runs when it is not what the case asked for.
    //
    // A substituted linear solver is not a wrong answer -- it solves the same linear system to the same
    // tolerance, so the converged SIMPLE result is unchanged. That is why this notices rather than
    // refuses, per the rule in brae_notice.cuh. What it DOES change is the iteration count and the cost,
    // and at a loose per-step relTol (0.01 on p is the SIMPLE norm) two solvers stop at different points,
    // so the intermediate fields differ. A user comparing brae's "Solving for p" line against OF's has a
    // right to know the solver is not the one they asked for.
    //
    // dict_audit found these unread: solvers/p/solver, solvers/p/smoother, solvers/(U|h|e)/preconditioner.
    // `gs` says brae took the smoothSolver path for this field. That honours the SELECTION and the
    // STOPPING RULE, and substitutes the SWEEP: brae's is multicolour where symGaussSeidelSmoother.C
    // walks cells in index order. It is the same algorithm under a permutation, but Gauss-Seidel is
    // order-dependent, so at the loose relTol a SIMPLE step asks for the two stop in different places --
    // measured on validation/T3A, OpenFOAM reached relTol 0.1 on Ux in ONE sweep (1.6186e-05 ->
    // 6.940e-07) where brae took SEVEN (-> 1.278e-06). This used to read "it HONOURED the request -- in
    // which case there is nothing to report", and that premise made every driver that includes this
    // reader silent about the substitution. Passed explicitly rather than inferred from the label: comparing the
    // dict's "smoothSolver" against a display string of "smoothSolver(symGaussSeidel)" made brae announce a
    // substitution on every field it was in fact running exactly as asked. The negative control in
    // tests/test_solver_notices.cu is what caught that, and it is the reason the test has one.
    auto noticeSolverChoice = [&](const std::string& f, const std::string& braeSolver,
                                  const std::string& braePrecon, bool gs)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        if (!s) return;
        const std::string want = s->wordOr("solver", "");
        const std::string smoo = s->wordHeadOr("smoother", "");
        const std::string prec = s->wordHeadOr("preconditioner", "");
        if (!want.empty() && !gs && want != braeSolver)
        {
            // The usual case: same system, same tolerance, so the CONVERGED answer is the same and only
            // the iteration count differs. An iteration CAP breaks that premise -- both solvers then stop
            // where the cap says, not where the tolerance says, and two different solvers stopped at the
            // same iteration count hold two different residuals. LES/NACA4412 is the live example:
            // `maxIter 10` on p, and at its impulsive first step OF's GAMG leaves at a residual of 4.26
            // against an initial 1 while brae's leaves at 2.55. Neither is converged; they cannot agree.
            const bool capped = s->found("maxIter") && s->scalarOr("maxIter", 1000.0) < 1000.0;
            noticeApproximated("solvers/" + f + " solver",
                               "case asks '" + want + "', brae runs " + braeSolver
                             + " preconditioned with " + braePrecon +
                               (capped
                                ? " AND this entry caps the solve at maxIter " + std::to_string((int)s->scalarOr("maxIter", 1000.0))
                                  + " -- with a cap the two solvers stop at DIFFERENT residuals, so the fields differ"
                                    " by however far the solve is from converged, not just in cost"
                                : " (same linear system and tolerance -- iteration count and cost differ)"));
        }
        // A smoother entry only means anything to brae when it actually took the smoothSolver path.
        if (!smoo.empty() && !gs)
            noticeIgnored("solvers/" + f + " smoother",
                          "'" + smoo + "' -- brae is not running a smoothSolver on this field");
        // ...and when it DID take that path there is nothing left to announce: device_sym_gauss_seidel.cuh
        // runs OpenFOAM's own sweep, level-scheduled, in whichever of the two variants the case named --
        // symGaussSeidelSmoother.C's up-then-down or GaussSeidelSmoother.C's up-only. tests/gs_ladder
        // holds both to OpenFOAM's own per-sweep residual. The `ignored` arm above still fires for a
        // smoother brae does not run at all, so the two cannot both be silent for a field.
        // Against what THIS DRIVER preconditions with, not against a fixed exemption list. The old test
        // was `prec != "diagonal" && prec != "none" && !diluWired`, which had two holes: the wired list
        // named the fields a DIFFERENT driver wires (queue item 27), and `none` is not `diagonal` --
        // noPreconditioner is wA = rA and diagonalPreconditioner is wA = rA/diag (their .C files), so a
        // case asking for no preconditioner at all was answered with Jacobi and told nothing.
        //
        // AND THE SUBSTITUTION IS NOT COST-ONLY, which is what the wording used to imply. Both
        // preconditioners reach the requested relTol; they stop in different places. On
        // turbulentFlatPlate:kEpsilon, over 60 consecutive k solves, OpenFOAM's DILU lands at a median
        // 0.0064 of the initial residual -- one iteration overshooting the case's relTol of 0.1 by more
        // than 10x -- while Jacobi stops at 0.0726. That gap left k and epsilon mutually inconsistent
        // every outer iteration and the case DIVERGED at iteration 171. A preconditioner substitution
        // can change whether a case runs at all.
        if (!prec.empty() && !gs && prec != braePrecon)
            noticeApproximated("solvers/" + f + " preconditioner",
                               "case asks '" + prec + "', brae preconditions with " + braePrecon + ". Both reach the"
                               " requested relTol but stop at DIFFERENT residuals, which can change stability, not"
                               " just cost");
    };

    // OF's selection, exactly: solver smoothSolver + a GaussSeidel-family smoother -> brae's symmetric
    // multicolor deviceSymGaussSeidel. Anything else (PBiCG[Stab]/GAMG/...) keeps BiCGStab.
    auto useSymGS = [&](const std::string& f)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        if (!s || s->wordOr("solver", "") != "smoothSolver") return false;
        const std::string sm = s->wordHeadOr("smoother", "");
        return sm == "symGaussSeidel" || sm == "GaussSeidel";
    };
    // ...and WHICH of the two OF smoothers it named. They are different algorithms, not settings:
    // symGaussSeidelSmoother.C walks the cells up then back down, GaussSeidelSmoother.C walks them up
    // ONLY. Anything other than a bare `GaussSeidel` is the symmetric one (the field either did not take
    // this path at all, in which case the flag is unused, or it named symGaussSeidel).
    auto gsIsSymmetric = [&](const std::string& f)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        return !(s && s->wordHeadOr("smoother", "") == "GaussSeidel");
    };

    // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1, NO clamp). Read for every field
    // that can take the smoothSolver path: OpenFOAM smooths nSweeps times BETWEEN residual evaluations
    // and counts sweeps, not evaluations (:205), so a case asking 2 and answered with 1 stops somewhere
    // else. A NEGATIVE nSweeps is OpenFOAM's fixed-count branch (:95-119: exactly -nSweeps sweeps, no
    // residual evaluated, nIterations = -nSweeps) and nSweeps 0 never advances its do-while (:202-209).
    // The first version clamped both to the default and said nothing; now the raw value goes to the one
    // path that runs the fixed-count branch (SolverRunsAs::fixedSweepsField) and every other path refuses
    // it by name rather than running a different solve under the case's own words.
    auto solverNSweeps = [&](const std::string& f, int dflt)
    {
        const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
        if (!s || !s->found("nSweeps")) return dflt;
        // Only smoothSolver reads the key (smoothSolver.C:78 is its one reader in the tree); on a
        // PBiCGStab or GAMG entry the key is dead and OpenFOAM runs as if it were absent, so the
        // default is what runs there -- refusing it would abort a case OpenFOAM accepts.
        if (s->wordOr("solver", "") != "smoothSolver") return dflt;
        const int n = s->intOr("nSweeps", static_cast<int>((scalar)dflt));
        if (n == 0)
        {
            throw std::runtime_error("solvers/" + f + " nSweeps 0: OpenFOAM's smoothSolver never advances "
                                     "nIterations with it and its do-while never terminates "
                                     "(smoothSolver.C:202-209); no solver path runs that. Write a positive nSweeps.");
        }
        if (n > 0 || runsAs.fixedSweepsField == f) return n;
        throw std::runtime_error("solvers/" + f + " nSweeps " + std::to_string(n) + ": a negative nSweeps is "
                                 "OpenFOAM's fixed-count branch (smoothSolver.C:95-119: exactly -nSweeps sweeps, "
                                 "no residual evaluated), which the solver path this driver runs on " + f +
                                 " does not have. Write a positive nSweeps for this field.");
    };
    // lduMatrix::solver::readControls (lduMatrixSolver.C:199): tolerance_ = lduMatrix::defaultTolerance,
    // 1e-6 (lduMatrix.C:45), for EVERY field. U and the turbulence pair defaulted to 1e-8 here, 100x
    // tighter than OpenFOAM on an entry that omits `tolerance` (item 79 review, both rounds).
    constexpr scalar kOpenFoamDefaultTolerance = 1e-6;
    ctl.tolP = solverTol("p", kOpenFoamDefaultTolerance);
    ctl.tolU = solverTol("U", kOpenFoamDefaultTolerance);
    ctl.relTolP = solverRelTol("p");
    ctl.relTolU = solverRelTol("U");
    ctl.maxIterP = solverMaxIter("p", 1000);
    ctl.maxIterU = solverMaxIter("U", 1000);
    ctl.minIterP = solverMinIter("p", 0);
    // each entry's `norm` (lduMatrixSolver.C:203); a Final entry the case omits takes its base field's
    auto entryNorm = [&](const std::string& f)
    {
        return readSolverNorm(solvers ? solvers->subDict(f) : nullptr, f);
    };
    auto finalNorm = [&](const std::string& f, const SolverNorm& base)
    {
        return (solvers && solvers->subDict(f)) ? entryNorm(f) : base;
    };
    ctl.normP = entryNorm("p");
    ctl.normU = entryNorm("U");
    ctl.normPFinal = finalNorm("pFinal", ctl.normP);
    ctl.normUFinal = finalNorm("UFinal", ctl.normU);
    ctl.normPcorr = entryNorm("pcorr");
    ctl.normPcorrFinal = finalNorm("pcorrFinal", ctl.normPcorr);
    // pcorr (CorrectPhi). The tutorials spell the key as the regex "pcorr.*"; FoamDict already does OF's
    // regex-keyword lookup, so this finds it either way. Defaults are OF's lduMatrix ones, not p's --
    // a case that asks for correctPhi without a pcorr entry gets a converged projection, not p's relTol.
    ctl.tolPcorr = solverTol("pcorr", kOpenFoamDefaultTolerance);
    ctl.relTolPcorr = solverRelTol("pcorr");
    ctl.maxIterPcorr = solverMaxIter("pcorr", 1000);
    ctl.minIterPcorr = solverMinIter("pcorr", 0);
    // CorrectPhi solves pcorr.select(pimple.finalNonOrthogonalIter()) (CorrectPhi.C:108-110): its last non-orthogonal pass,
    // the only one under nNonOrthogonalCorrectors 0, on pcorrFinal, the passes before it on pcorr, each looked up with a
    // mandatory subDict (solution.C:474-478). brae read pcorr alone, so it solved every pass on pcorr's settings
    // (rotatingFanInRoom as shipped: relTol 0.1, where OpenFOAM's only pass takes `(p|pcorr)Final`'s 0) and ran where
    // OpenFOAM stops. CONTROL BRAE_CONTROL_PCORR_FINAL_UNREAD=1: pcorr's settings on every pass, and its defaults without
    // the entry, as before.
    {
        static const bool pcorrFinalUnread = std::getenv("BRAE_CONTROL_PCORR_FINAL_UNREAD") != nullptr;
        if (pcorrFinalUnread)
        {
            ctl.tolPcorrFinal = ctl.tolPcorr;
            ctl.relTolPcorrFinal = ctl.relTolPcorr;
            ctl.maxIterPcorrFinal = ctl.maxIterPcorr;
            ctl.minIterPcorrFinal = ctl.minIterPcorr;
        }
        else
        {
            ctl.tolPcorrFinal = solverTol("pcorrFinal", kOpenFoamDefaultTolerance);
            ctl.relTolPcorrFinal = solverRelTol("pcorrFinal");
            ctl.maxIterPcorrFinal = solverMaxIter("pcorrFinal", 1000);
            ctl.minIterPcorrFinal = solverMinIter("pcorrFinal", 0);
            ctl.pcorrMissing = !(solvers && solvers->subDict("pcorr"));
            ctl.pcorrFinalMissing = !(solvers && solvers->subDict("pcorrFinal"));
        }
    }
    ctl.minIterU = solverMinIter("U", 0);
    // The `Final` variants (the note in DeviceSimpleControls). Read unconditionally: a steady case never sets finalIter,
    // and reading them here is what stops the dict audit calling pFinal an unimplemented input. Each key the entry omits
    // takes lduMatrix::solver's default (lduMatrixSolver.C:193-207), where brae took the base entry's; an absent entry
    // stands in as the base one, and a PIMPLE solve on it refuses by name (DeviceSimpleControls::requireFinalEntry).
    // CONTROL BRAE_CONTROL_FINAL_FROM_BASE=1: every key the Final entry omits, and a missing entry, from the base, as before.
    {
        static const bool finalFromBase = std::getenv("BRAE_CONTROL_FINAL_FROM_BASE") != nullptr;
        auto readFinal = [&](const std::string& f,
                             bool& missing,
                             scalar& tol,
                             scalar& relTol,
                             int& maxIter,
                             int& minIter,
                             scalar baseTol,
                             scalar baseRelTol,
                             int baseMaxIter,
                             int baseMinIter)
        {
            const bool found = solvers && solvers->subDict(f);
            missing = !found && !finalFromBase;
            tol = solverTol(f, found && !finalFromBase ? kOpenFoamDefaultTolerance : baseTol);
            relTol = found ? solverRelTol(f) : baseRelTol;
            maxIter = solverMaxIter(f, found && !finalFromBase ? 1000 : baseMaxIter);
            minIter = solverMinIter(f, found && !finalFromBase ? 0 : baseMinIter);
        };
        readFinal("pFinal", ctl.pFinalMissing, ctl.tolPFinal, ctl.relTolPFinal, ctl.maxIterPFinal, ctl.minIterPFinal,
                  ctl.tolP, ctl.relTolP, ctl.maxIterP, ctl.minIterP);
        readFinal("UFinal", ctl.UFinalMissing, ctl.tolUFinal, ctl.relTolUFinal, ctl.maxIterUFinal, ctl.minIterUFinal,
                  ctl.tolU, ctl.relTolU, ctl.maxIterU, ctl.minIterU);
        // The Maxwell model's sigma (read whenever the case has the entry; only correctMaxwell takes it)
        if (solvers && solvers->subDict("sigma"))
        {
            ctl.tolSigma = solverTol("sigma", kOpenFoamDefaultTolerance);
            ctl.relTolSigma = solverRelTol("sigma");
            ctl.maxIterSigma = solverMaxIter("sigma", 1000);
            ctl.minIterSigma = solverMinIter("sigma", 0);
            ctl.normSigma = entryNorm("sigma");
            ctl.normSigmaFinal = finalNorm("sigmaFinal", ctl.normSigma);
            readFinal("sigmaFinal", ctl.sigmaFinalMissing, ctl.tolSigmaFinal, ctl.relTolSigmaFinal,
                      ctl.maxIterSigmaFinal, ctl.minIterSigmaFinal,
                      ctl.tolSigma, ctl.relTolSigma, ctl.maxIterSigma, ctl.minIterSigma);
            // ...and its solver: a smoothSolver with a GaussSeidel-family smoother runs that smoother (OpenFOAM's
            // order, device_sym_gauss_seidel.cuh) with the entry's nSweeps, each component on its own as
            // fvMatrix<symmTensor>::solveSegregated does; sigmaFinal's own on PIMPLE's final iteration. Anything else
            // is solved by the scalar-transport BiCGStab, and said.
            ctl.gsSigma = useSymGS("sigma");
            ctl.gsSigmaSym = gsIsSymmetric("sigma");
            ctl.nSweepsSigma = solverNSweeps("sigma", 1);
            const bool finalFound = solvers->subDict("sigmaFinal") != nullptr;
            const std::string finalName = finalFound ? "sigmaFinal" : "sigma";
            ctl.gsSigmaFinal = useSymGS(finalName);
            ctl.gsSigmaSymFinal = gsIsSymmetric(finalName);
            ctl.nSweepsSigmaFinal = solverNSweeps(finalName, 1);
            std::vector<std::string> sigmaEntries{"sigma"};
            if (finalFound)
            {
                sigmaEntries.push_back("sigmaFinal");
            }
            for (const std::string& f : sigmaEntries)
            {
                const FoamDict* ss = solvers->subDict(f);
                const std::string want = ss->wordOr("solver", "");
                if (!useSymGS(f) && want != "PBiCGStab")
                {
                    noticeApproximated("solvers/" + f + " solver",
                                       "case asks '" + want
                                           + (ss->wordHeadOr("smoother", "").empty()
                                                  ? std::string()
                                                  : "(" + ss->wordHeadOr("smoother", "") + ")")
                                           + "', brae solves each sigma component with its scalar-transport BiCGStab, "
                                             "stopped by the entry's tolerance, relTol, maxIter and minIter");
                }
            }
        }
    }
    if (!heName.empty())
    {
        ctl.tolHe     = solverTol(heName, kOpenFoamDefaultTolerance);
        ctl.normHe    = entryNorm(heName);
        ctl.relTolHe  = solverRelTol(heName);
        ctl.maxIterHe = solverMaxIter(heName, 1000);
        ctl.minIterHe = solverMinIter(heName, 0);
        ctl.nSweepsHe = solverNSweeps(heName, 1);
        // The energy field takes OpenFOAM's own smoother only where the CALLER runs it; every other
        // driver keeps BiCGStab and must keep announcing the substitution.
        ctl.gsHe    = useSymGS(heName) && runsAs.smoothSolverOnEnergy;
        ctl.gsHeSym = gsIsSymmetric(heName);
        noticeSolverChoice(heName, "PBiCGStab", krylovPrecon(heName), ctl.gsHe);
    }
    ctl.gsU = useSymGS("U") && runsAs.smoothSolverOnMomentum;
    ctl.gsUSym = gsIsSymmetric("U");
    ctl.nSweepsU = solverNSweeps("U", 1);
    if (const char* gsuEnv = std::getenv("BRAE_GS_U"))
        ctl.gsU = (std::atoi(gsuEnv) != 0) && ctl.gsU;
    // DILU on the momentum equations, when the case asks for it and brae is on the BiCGStab path.
    {
        const FoamDict* su = solvers ? solvers->subDict("U") : nullptr;
        ctl.diluU = !ctl.gsU && su && su->wordHeadOr("preconditioner", "") == "DILU";
        if (const char* e = std::getenv("BRAE_DILU"))   // attribution escape hatch, both directions
            ctl.diluU = (std::atoi(e) != 0) && !ctl.gsU;
    }
    // DILU on the energy solve, read from the energy field's own block. Same shape as diluU above, and
    // like it, only meaningful on the BiCGStab path.
    if (!heName.empty())
    {
        const FoamDict* sh = solvers ? solvers->subDict(heName) : nullptr;
        ctl.diluHe = sh && sh->wordHeadOr("preconditioner", "") == "DILU";
    }
    // p is never the case's choice: this driver runs what SolverRunsAs says whatever the dict asks.
    noticeSolverChoice("p", runsAs.pSolver, runsAs.pPrecon, false);   // p never takes the smoothSolver path
    // ...unless the caller owns the momentum notice (SolverRunsAs::momentumNoticedByCaller): every line
    // this call could print describes PBiCGStab or OpenFOAM's sweep, and that caller runs neither.
    if (!runsAs.momentumNoticedByCaller)
        noticeSolverChoice("U", "PBiCGStab", krylovPrecon("U"), ctl.gsU);

    // One field's OWN stop rule: tolerance, relTol, maxIter and minIter from its dictionary, with lduMatrix::solver's
    // defaults where the entry is silent (lduMatrixSolver.C:193-207). A name that matches no entry leaves the four
    // as they stand -- for a `Final` name, the base field's rule, where OpenFOAM would stop (an open defect for the
    // turbulence fields in PIMPLE; the Final note in DeviceSimpleControls).
    auto readOwnStop = [&](const std::string& f,
                           scalar& tol,
                           scalar& relTol,
                           int& maxIter,
                           int& minIter)
    {
        if (!solvers || !solvers->subDict(f))
            return;
        tol = solverTol(f, kOpenFoamDefaultTolerance);
        relTol = solverRelTol(f);
        maxIter = solverMaxIter(f, 1000);
        minIter = solverMinIter(f, 0);
    };
    if (ctl.turbulent)
    {
        // The ...KE figures solve the turbulence pair to ONE tolerance (the tighter of the two), so the
        // Final pair collapses the same way. Falling back to the base value per field keeps a case that
        // defines only one of them (kFinal but no epsilonFinal) from tightening the pair on the strength of
        // it. The device closures take each field's own instead (tolK, tolEps; DeviceSimpleControls).
        if (ctl.sa)
        {
            ctl.tolKE = solverTol("nuTilda", kOpenFoamDefaultTolerance);
            ctl.relTolKE = solverRelTol("nuTilda");
            ctl.maxIterKE = solverMaxIter("nuTilda", 1000);
            ctl.minIterKE = solverMinIter("nuTilda", 0);
            ctl.tolKEFinal = solverTol("nuTildaFinal", ctl.tolKE);
            ctl.relTolKEFinal = solvers && solvers->subDict("nuTildaFinal") ? solverRelTol("nuTildaFinal") : ctl.relTolKE;
            // the k slot is nuTilda's: its own rule, and its Final entry's
            readOwnStop("nuTilda", ctl.tolK, ctl.relTolK, ctl.maxIterK, ctl.minIterK);
            ctl.tolKFinal = ctl.tolK;
            ctl.relTolKFinal = ctl.relTolK;
            ctl.maxIterKFinal = ctl.maxIterK;
            ctl.minIterKFinal = ctl.minIterK;
            readOwnStop("nuTildaFinal", ctl.tolKFinal, ctl.relTolKFinal, ctl.maxIterKFinal, ctl.minIterKFinal);
            ctl.normK = entryNorm("nuTilda");
            ctl.normKFinal = finalNorm("nuTildaFinal", ctl.normK);
            ctl.gsK = useSymGS("nuTilda") && runsAs.smoothSolverOnTurbulence;
            ctl.gsEps = false;
            noticeSolverChoice("nuTilda", "PBiCGStab", krylovPreconGs("nuTilda", ctl.gsK), ctl.gsK);
            // nuTilda's SMOOTHER and SWEEP COUNT are not read into ctl: gsKESym and nSweepsKE come from k's
            // entry in the branch below, so every caller of this reader runs nuTilda with symGaussSeidel
            // and one sweep between residual evaluations, whatever nuTilda's own entry says. Kept, not
            // ported -- user decision 2026-10-15, brae keeps its own smoother path where it has one -- and
            // announced HERE because it is true for every caller (the rebuilt driver, BRAE_SIMPLEFOAM_V2=1,
            // reads its own fvSolution and honours both).
            ctl.gsNuTildaSym = gsIsSymmetric("nuTilda");
            ctl.nSweepsNuTilda = solverNSweeps("nuTilda", 1);
            if (ctl.gsK && !runsAs.turbulenceSmootherNoticedByCaller)
            {
                noticeNuTildaCaseOrder(ctl);
            }
            // THIS BRANCH NEVER SET THE PRECONDITIONER. ctl.diluKE was assigned only in the k/epsilon
            // branch below, so it stayed false here and a case naming `preconditioner DILU` on nuTilda --
            // which 37 of the 43 SpalartAllmaras tutorials in OpenFOAM do (4 name smoothSolver, 2 PBiCG,
            // none GAMG) -- had its entry read and then ignored, and the solve ran the DIAGONAL.
            //
            // It said nothing, and the reason it said nothing is the point: noticeSolverChoice compares
            // the case's `preconditioner` against what diluHere() answers, diluHere() wires "nuTilda" and
            // answered DILU, so prec == braePrecon and the notice stayed silent over a solve that was not
            // doing it. A capability the shared reader reports and this branch never applied -- the same
            // shape as item 58. Measured on validation/airFoil2D with its nuTilda entry rewritten to
            // PBiCGStab/DILU: brae printed `Jacobi-BiCGStab: Solving for nuTilda`.
            {
                const TurbPreconChoice ch = turbPreconFor(solvers, fvSolution, "nuTilda", ctl.gsK,
                                                          algorithmDict == "PIMPLE");
                ctl.diluKE = ch.dilu;
                ctl.polyDegKE = ch.polyDeg;
            }
        }
        else
        {
            ctl.tolKE = std::fmin(solverTol("k", kOpenFoamDefaultTolerance), solverTol(secondName, kOpenFoamDefaultTolerance));
            ctl.relTolKE = std::fmin(solverRelTol("k"), solverRelTol(secondName));
            // One cap for the pair, as one tolerance: the tighter maxIter and the larger minIter. A cap
            // decides where a solve STOPS, so two entries that disagree are announced rather than one
            // being taken silently. Neither was read before this; both sat at the struct defaults.
            ctl.maxIterKE = std::min(solverMaxIter("k", 1000), solverMaxIter(secondName, 1000));
            ctl.minIterKE = std::max(solverMinIter("k", 0), solverMinIter(secondName, 0));
            if (solverMaxIter("k", 1000) != solverMaxIter(secondName, 1000)
             || solverMinIter("k", 0) != solverMinIter(secondName, 0))
                noticeApproximated("solvers/k and solvers/" + secondName + " maxIter/minIter",
                                   "rhoSimpleFoam's mirror drivers (BRAE_RHOSIMPLEFOAM_MIRROR) solve the pair under"
                                   " ONE cap: the tighter maxIter and the larger minIter of the two entries; the"
                                   " device closures take each field's own");
            ctl.tolKEFinal = std::fmin(solverTol("kFinal", solverTol("k", kOpenFoamDefaultTolerance)),
                                       solverTol(secondName + "Final", solverTol(secondName, kOpenFoamDefaultTolerance)));
            ctl.relTolKEFinal = std::fmin(
                solvers && solvers->subDict("kFinal") ? solverRelTol("kFinal") : solverRelTol("k"),
                solvers && solvers->subDict(secondName + "Final") ? solverRelTol(secondName + "Final") : solverRelTol(secondName));
            // Each field under its OWN entry, the device closures' rule, and each Final entry's.
            readOwnStop("k", ctl.tolK, ctl.relTolK, ctl.maxIterK, ctl.minIterK);
            readOwnStop(secondName, ctl.tolEps, ctl.relTolEps, ctl.maxIterEps, ctl.minIterEps);
            ctl.tolKFinal = ctl.tolK;
            ctl.relTolKFinal = ctl.relTolK;
            ctl.maxIterKFinal = ctl.maxIterK;
            ctl.minIterKFinal = ctl.minIterK;
            ctl.tolEpsFinal = ctl.tolEps;
            ctl.relTolEpsFinal = ctl.relTolEps;
            ctl.maxIterEpsFinal = ctl.maxIterEps;
            ctl.minIterEpsFinal = ctl.minIterEps;
            readOwnStop("kFinal", ctl.tolKFinal, ctl.relTolKFinal, ctl.maxIterKFinal, ctl.minIterKFinal);
            readOwnStop(secondName + "Final", ctl.tolEpsFinal, ctl.relTolEpsFinal, ctl.maxIterEpsFinal, ctl.minIterEpsFinal);
            ctl.normK = entryNorm("k");
            ctl.normEps = entryNorm(secondName);
            ctl.normKFinal = finalNorm("kFinal", ctl.normK);
            ctl.normEpsFinal = finalNorm(secondName + "Final", ctl.normEps);
            // BRAE_CONTROL_TURB_PAIR_ONE_RULE=1, the stop-rule gate's CONTROL
            // (tests/simple_turbulence_stop_rule_vs_openfoam.sh): both fields under the merged figures, as the
            // device closures solved them before each field's own was handed down.
            if (std::getenv("BRAE_CONTROL_TURB_PAIR_ONE_RULE"))
            {
                ctl.tolK = ctl.tolKE;
                ctl.relTolK = ctl.relTolKE;
                ctl.maxIterK = ctl.maxIterKE;
                ctl.minIterK = ctl.minIterKE;
                ctl.tolEps = ctl.tolKE;
                ctl.relTolEps = ctl.relTolKE;
                ctl.maxIterEps = ctl.maxIterKE;
                ctl.minIterEps = ctl.minIterKE;
                ctl.tolKFinal = ctl.tolKEFinal;
                ctl.relTolKFinal = ctl.relTolKEFinal;
                ctl.maxIterKFinal = ctl.maxIterKE;
                ctl.minIterKFinal = ctl.minIterKE;
                ctl.tolEpsFinal = ctl.tolKEFinal;
                ctl.relTolEpsFinal = ctl.relTolKEFinal;
                ctl.maxIterEpsFinal = ctl.maxIterKE;
                ctl.minIterEpsFinal = ctl.minIterKE;
            }
            ctl.gsK = useSymGS("k") && runsAs.smoothSolverOnTurbulence;
            ctl.gsEps = useSymGS(secondName) && runsAs.smoothSolverOnTurbulence;
            // ONE smoother variant for the transported pair, as nSweeps is: the model solves both
            // scalars through one call. A case that names symGaussSeidel on one and GaussSeidel on the
            // other is refused rather than run with whichever entry was read first -- running would
            // apply one field's smoother under the other's name.
            ctl.gsKESym = gsIsSymmetric("k");
            // ONE nSweeps for the pair, for the reason the smoother variant is one: k and epsilon are
            // solved through one model call. Two different counts would run one field's setting under
            // the other's name, so they are refused rather than resolved by order.
            ctl.nSweepsKE = solverNSweeps("k", 1);
            // BOTH must actually run the smoothSolver path, not either. gsIsSymmetric() and
            // solverNSweeps() return their DEFAULTS for a field that names no smoother at all, so with
            // `||` a pair like `k { smoothSolver; GaussSeidel; }` + `omega { PBiCGStab; }` compared k's
            // real setting against omega's default and refused -- a case OpenFOAM runs without comment,
            // because omega never takes the GS path and its nSweeps/smoother are not read.
            if (ctl.gsK && ctl.gsEps && solverNSweeps(secondName, 1) != ctl.nSweepsKE)
                throw std::runtime_error(
                    "system/fvSolution gives k and " + secondName + " different `nSweeps` on a "
                    "smoothSolver. OpenFOAM smooths nSweeps times between residual evaluations and "
                    "counts sweeps, so the two entries stop the solves in different places, and this "
                    "driver carries one count for the transported pair.");
            if (ctl.gsK && ctl.gsEps && gsIsSymmetric(secondName) != ctl.gsKESym)
                throw std::runtime_error(
                    "system/fvSolution names a `GaussSeidel` smoother on one of k / " + secondName
                    + " and `symGaussSeidel` on the other. Those are different OpenFOAM smoothers "
                      "(GaussSeidelSmoother.C sweeps ascending only; symGaussSeidelSmoother.C also "
                      "sweeps back), and this driver carries one smoother for the transported pair, so "
                      "running would apply one field's setting under the other's name.");
            noticeSolverChoice("k", "PBiCGStab", krylovPreconGs("k", ctl.gsK), ctl.gsK);
            noticeSolverChoice(secondName, "PBiCGStab", krylovPreconGs(secondName, ctl.gsEps), ctl.gsEps);
            // DILU on whichever of the pair runs BiCGStab. subDict is regex-aware (literal first, then
            // last wildcard match, OF semantics), so a case writing its solver block as
            // "(omega|epsilon|k)" -- which is how essentially every tutorial writes it -- resolves here
            // without a special case. Read AFTER gsK/gsEps, since a smoothSolver field has no
            // preconditioner to honour.
            {
                const FoamDict* sk = solvers ? solvers->subDict("k") : nullptr;
                const FoamDict* ss = solvers ? solvers->subDict(secondName) : nullptr;
                const bool pimple = algorithmDict == "PIMPLE";
                const TurbPreconChoice kc = turbPreconFor(solvers, fvSolution, "k", ctl.gsK, pimple);
                const TurbPreconChoice sc = turbPreconFor(solvers, fvSolution, secondName, ctl.gsEps, pimple);
                // The pair is solved through ONE model call and carries one preconditioner, so the two
                // fields' answers are merged: DILU if either asks for it (it is the stronger operator),
                // and otherwise the larger degree.
                ctl.diluKE = kc.dilu || sc.dilu;
                ctl.polyDegKE = ctl.diluKE ? 1 : std::max(kc.polyDeg, sc.polyDeg);
            }
            // kOmegaSSTLM's two scalars, each on the entry fvMatrix::solve() looks up (solution.C:474-478, mandatory),
            // with lduMatrix::solver's defaults (lduMatrixSolver.C:193-207) and its `norm` (:203)
            auto transition = [&](const std::string& f, DeviceSimpleControls::TransitionSolve& t)
            {
                t = DeviceSimpleControls::TransitionSolve{};
                const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
                if (!s)
                {
                    t.refused = "Entry '" + f + "' not found in dictionary system/fvSolution/solvers, where OpenFOAM "
                                "looks up the entry it solves this field on (solution.C:474-478)";
                    return;
                }
                t.tol = solverTol(f, kOpenFoamDefaultTolerance);
                t.relTol = solverRelTol(f);
                t.maxIter = solverMaxIter(f, 1000);
                t.minIter = solverMinIter(f, 0);
                t.gs = useSymGS(f) && runsAs.smoothSolverOnTurbulence;
                t.gsSymmetric = gsIsSymmetric(f);
                t.norm = readSolverNorm(s, f);
                const std::string solver = s->wordOr("solver", "");
                const std::string prec = s->wordHeadOr("preconditioner", "");
                // the Krylov path's preconditioner is k's and omega's (turbPrecon), DILU or the diagonal
                const bool krylov = solver == "PBiCGStab" && prec == (ctl.diluKE ? "DILU" : "diagonal");
                if (t.gs)
                {
                    t.nSweeps = s->found("nSweeps") ? s->intOr("nSweeps", 1) : 1;
                    if (t.nSweeps < 1)
                        t.refused = "solvers/" + f + " nSweeps " + std::to_string(t.nSweeps) + ": this driver's smoothSolver "
                                    "evaluates the residual between sweeps; OpenFOAM's fixed-count or endless branch "
                                    "(smoothSolver.C:95-119, :202-209) is not run here";
                }
                else if (solver.empty())
                {
                    t.refused = "Entry 'solver' not found in dictionary system/fvSolution/solvers/" + f + ", which "
                                "lduMatrix::solver::New reads (lduMatrixSolver.C:148)";
                }
                else if (!krylov)
                {
                    const std::string smoother = s->wordHeadOr("smoother", "");
                    t.refused = "solvers/" + f + " asks `solver " + solver
                              + (smoother.empty() ? std::string() : "; smoother " + smoother)
                              + (prec.empty() ? std::string() : "; preconditioner " + prec)
                              + "`; this driver solves it with smoothSolver and a GaussSeidel-family smoother, or with "
                                "PBiCGStab preconditioned as k and " + secondName + " are ("
                              + (ctl.diluKE ? "DILU" : "diagonal") + ")";
                }
            };
            if (ctl.lm)
            {
                transition("ReThetat", ctl.reThetatSolve);
                transition("ReThetatFinal", ctl.reThetatSolveFinal);
                transition("gammaInt", ctl.gammaIntSolve);
                transition("gammaIntFinal", ctl.gammaIntSolveFinal);
            }
        }
    }

    const FoamDict* algo = fvSolution.subDict(algorithmDict);
    // SIMPLEC: getOrDefault<bool> (solutionControl.C:51), a Switch, and a block stops OpenFOAM
    ctl.consistent = algo ? algo->switchOr("consistent", false) : false;
    ctl.nNonOrth = algo ? algo->intOr("nNonOrthogonalCorrectors", 0) : 0;
    {
        // pimpleControl.C:53. When set, pFinal is reserved for the last pressure corrector of the LAST
        // outer iteration; by default every outer iteration's last corrector gets it.
        // A bool read through Switch (bool.C:53-57); simpleControl never reads it, so SIMPLE's is left alone
        if (algo && algorithmDict == "PIMPLE")
        {
            const std::string fl = algo->wordOr("finalOnLastPimpleIterOnly", "no");
            ctl.finalOnLastPimpleIterOnly = FoamDict::switchWordsByHand()
                ? (fl == "yes" || fl == "true" || fl == "on" || fl == "1")
                : algo->switchOr("finalOnLastPimpleIterOnly", false);
        }
    }
    {
        const std::vector<scalar> bf = algo ? algo->scalarListOr("bodyForce", {}) : std::vector<scalar>{};
        if (bf.size() >= 3) ctl.bodyForce = vector{bf[0], bf[1], bf[2]};   // constant momentum source
    }

    // Performance knobs (no effect on the converged answer). Kept here so a driver cannot get the
    // correctness controls and miss these, which is how they drifted apart before.
    ctl.pcgCheckEvery = 4;   // batched PCG residual read; OF-validated identical to K=1
    if (const char* ce = std::getenv("BRAE_PCG_CHECK_EVERY"))
    {
        const int k = std::atoi(ce);
        if (k >= 1) ctl.pcgCheckEvery = k;
    }
    if (const char* be = std::getenv("BRAE_BICG_CHECK_EVERY"))
    {
        const int k = std::atoi(be);
        if (k >= 1) ctl.bicgCheckEvery = k;
    }
    if (const char* cs = std::getenv("BRAE_CORR_SCALING")) ctl.corrScaling = (std::atoi(cs) != 0);
    if (const char* ug = std::getenv("BRAE_USE_GRAPH")) ctl.useGraph = (std::atoi(ug) != 0);
}

// relaxationFactors -> ctl.relax{U,P,K,Eps}. Third copy of this in the tree when it was written, each a
// different subset -- the steady driver had all of it, the compressible one had no alpha<=0 guard, and the
// transient one had neither the guard, nor the legacy form, nor the right key for the second scalar (it
// reused k's factor for epsilon/omega, so `omega 0.4` was ignored and omega ran at k's factor).
//
// Call AFTER the turbulence model is read: it branches on ctl.sa/ctl.sst to pick the field names.
// OF looks a relaxation factor up with keyType::REGEX (solution.C:341,383), which is the ONLY reason the
// near-universal PIMPLE idiom
//     relaxationFactors { equations { U 0.8; ".*Final" 1; } }
// does anything: on the last outer corrector OF appends "Final" to the name (GeometricField::relax and
// fvMatrix::relax both go through psi.select(isFinalIteration())), so "UFinal" matches ".*Final" and the
// final corrector runs UNRELAXED. Match the name literally first, then by regex, exactly as OF does.
// pOnly reproduces the filter in OF's legacy branch (solution.C:82-100): when relaxationFactors is the
// FLAT form, only keys beginning `p` or `rho` become FIELD relaxation, while the whole dict becomes
// EQUATION relaxation. Without the filter a flat `{ ".*" 0.7; }` would field-relax pFinal, which OF
// does not do -- its fieldRelaxDict_ never receives that key, so relax() is skipped entirely.
inline bool relaxLookup(const FoamDict* d, const std::string& name, scalar& out, bool pOnly = false)
{
    if (!d) return false;
    auto eligible = [pOnly](const std::string& k)
    { return !pOnly || k.rfind("p", 0) == 0 || k.rfind("rho", 0) == 0; };
    // the eligible keys alone, a literal first, then the last pattern; a value or a Function1 block alike
    const relaxation::Entry e = relaxation::entryFor(*d, name, true, eligible);
    if (e.key.empty())
    {
        return false;
    }
    out = relaxation::entryValue(*d, e);
    return true;
}

// solution::relaxEquation(name, factor) (solution.C:379-410): the name, literally or by regex, else a
// `default` entry; neither means fvMatrix::relax() leaves the equation as assembled. `factor` takes the
// entry's value on a match.
inline bool relaxEquationNamed(const FoamDict* d, const std::string& name, scalar& factor)
{
    if (relaxLookup(d, name, factor))
    {
        return true;
    }
    if (!d)
    {
        return false;
    }
    // Control: `default` not read, as brae did before.
    if (const char* c = std::getenv("BRAE_CONTROL_RELAX_DEFAULT_IGNORED"); c && c[0] == '1')
    {
        return false;
    }
    return relaxation::factorFor(d, "default", factor, false);
}

inline void readRelaxationFactors(const FoamDict& fvSolution, DeviceSimpleControls& ctl,
                                  bool finalCorrector = true)
{
    // the <field>Final factors are asked for on PIMPLE's final iteration only (fvMatrix.C:1250-1263,
    // GeometricField.C:1099-1114): a SIMPLE solver leaves them unread, and so unrefused
    const bool finals = finalCorrector || relaxation::finalUnderSimple();
    const FoamDict* rf  = fvSolution.subDict("relaxationFactors");
    const FoamDict* eqs = rf ? rf->subDict("equations") : nullptr;
    // B1: the pressure EQUATION relaxation, distinct from the pressure FIELD relaxation in fields{}.
    // Only the transonic branch relaxes the pEqn, and only when the case names it (OF fvMatrix::relax()) -- by its name or
    // a `default`, in the sub-dictionary or the flat form (equationRelaxation, solution.C:379-418). This read `p` in
    // `equations` alone. CONTROL BRAE_CONTROL_RELAX_DEFAULT_PARTIAL=1: the name alone, as before (and the p field's,
    // below, and rhoSimpleFoam's rho field and energy equation, thermo_parse.cuh and rho_simple_controls.cuh)
    static const bool relaxPartial = std::getenv("BRAE_CONTROL_RELAX_DEFAULT_PARTIAL") != nullptr;
    if (relaxPartial)
    {
        if (eqs && eqs->found("p"))
        {
            ctl.hasRelaxPEqn = true;
            ctl.relaxPEqn = eqs->scalarOr("p", 1.0);
        }
    }
    else
    {
        const RelaxFactor pEqn = equationRelaxation(fvSolution, "p");
        ctl.hasRelaxPEqn = pEqn.on;
        ctl.relaxPEqn = pEqn.factor;
    }
    const FoamDict* fld = rf ? rf->subDict("fields") : nullptr;
    // OF accepts BOTH the modern nested {equations{} fields{}} and the legacy FLAT {p ..; U ..;} form, the flat one
    // only when NEITHER sub-dictionary is there: either switches the compatibility branch off, and a kind without its
    // sub-dictionary then has no entries at all (solution.C:62-104). So `fields { p 0.3; }` beside a flat `U 0.7;`
    // leaves U unrelaxed; the flat entries were read here as U's factor before. CONTROL
    // BRAE_CONTROL_RELAX_FLAT_BESIDE_FIELDS=1: the flat entries read beside fields{}, as before
    static const bool flatBesideFields = std::getenv("BRAE_CONTROL_RELAX_FLAT_BESIDE_FIELDS") != nullptr;
    const FoamDict* eqSrc  = eqs ? eqs : ((fld && !flatBesideFields) ? nullptr : rf);
    const FoamDict* fldSrc = fld ? fld : rf;

    const char* kName    = ctl.sa ? "nuTilda" : "k";              // SA: relaxK carries the nuTilda relax
    const std::string sName = ctl.sst ? "omega" : "epsilon";

    // the equations' factors, 1 until an entry answers (relaxEquationNamed below)
    ctl.relaxU   = 1.0;
    ctl.relaxK   = 1.0;
    ctl.relaxEps = 1.0;
    // p goes through the filtered lookup too, not scalarOr: FoamDict's lookup is regex-aware, so on the
    // LEGACY flat form a catch-all `".*" 0.7;` would otherwise field-relax the pressure. OF's legacy
    // branch never copies that key into fieldRelaxDict_, so it relaxes the equations only.
    ctl.relaxP   = 1.0;
    // ...and its `default`, which solution::relaxField answers with where no entry names p (solution.C:337-376): a case
    // relaxing its fields through `fields { default 0.3; }` ran p unrelaxed (fieldRelaxation). Under the control above,
    // the name alone, as before
    if (relaxPartial)
    {
        relaxLookup(fldSrc, "p", ctl.relaxP, /*pOnly*/!fld);
    }
    else
    {
        ctl.relaxP = fieldRelaxation(fvSolution, "p").factor;
    }
    // ...and the FINAL-corrector factors, which brae had no notion of: it applied the ordinary factor on
    // every outer corrector including the last. OF does not, and in PIMPLE that is not a matter of
    // convergence rate -- the final corrector is what makes the step satisfy momentum and continuity
    // together, so relaxing it leaves a residue that the next step inherits. Measured on LES/vortexShed
    // (`relaxationFactors { nuTilda 0.8; U 0.8; p 0.8; ".*Final" 1.0; }`): the outer loop's initial
    // pressure residual GREW corrector by corrector (0.208 -> 0.256 -> 0.311 -> 0.354) instead of
    // falling, contLocal ran 1e-7 -> 40 over twenty steps, and |U| reached 1.29e+06 against OpenFOAM's
    // 0.0435.
    // NO MATCH MEANS NO RELAXATION, which is neither "reuse the ordinary factor" nor "relax with 1".
    // fvMatrix::relax() looks the equation up -- with "Final" appended on the last outer corrector
    // (psi.select(isFinalIteration())) -- and calls relax(alpha) only on a match or a `default` entry
    // (fvMatrix.C:1250-1263, solution.C:379-410). relax(1) still changes the matrix (see
    // DeviceSimpleControls::relaxEquationU), so each equation carries whether the case names it, and
    // the momentum predictor and the turbulence solves leave an unnamed one as assembled. Measured on
    // airFoil2D under pimpleFoam, whose case names no factor, with U's inlet a plain `mixed` at
    // valueFraction 0: relaxing with 1 put p 1.2e-06 off OpenFOAM at the first step and U 1.6e-08 at
    // the inlet, where steady SIMPLE (whose factors are named) was exact.
    ctl.relaxUFinal = 1.0;
    ctl.relaxKFinal = 1.0;
    ctl.relaxEpsFinal = 1.0;
    ctl.relaxEquationU        = relaxEquationNamed(eqSrc, "U", ctl.relaxU);
    ctl.relaxEquationK        = relaxEquationNamed(eqSrc, kName, ctl.relaxK);
    ctl.relaxEquationEps      = relaxEquationNamed(eqSrc, sName, ctl.relaxEps);
    ctl.relaxEquationUFinal   = finals && relaxEquationNamed(eqSrc, "UFinal", ctl.relaxUFinal);
    ctl.relaxEquationKFinal   = finals && relaxEquationNamed(eqSrc, kName + std::string("Final"), ctl.relaxKFinal);
    ctl.relaxEquationEpsFinal = finals && relaxEquationNamed(eqSrc, sName + "Final", ctl.relaxEpsFinal);
    if (ctl.lm)
    {
        ctl.relaxReThetat = 1.0;      relaxLookup(eqSrc, "ReThetat", ctl.relaxReThetat);
        ctl.relaxGammaInt = 1.0;      relaxLookup(eqSrc, "gammaInt", ctl.relaxGammaInt);
        ctl.relaxReThetatFinal = 1.0;
        ctl.relaxGammaIntFinal = 1.0;
        ctl.relaxEquationReThetat      = relaxEquationNamed(eqSrc, "ReThetat", ctl.relaxReThetat);
        ctl.relaxEquationGammaInt      = relaxEquationNamed(eqSrc, "gammaInt", ctl.relaxGammaInt);
        ctl.relaxEquationReThetatFinal = finals && relaxEquationNamed(eqSrc, "ReThetatFinal", ctl.relaxReThetatFinal);
        ctl.relaxEquationGammaIntFinal = finals && relaxEquationNamed(eqSrc, "gammaIntFinal", ctl.relaxGammaIntFinal);
    }
    // Control: relax every equation the case does not name with factor 1, as brae did before.
    if (const char* c = std::getenv("BRAE_CONTROL_RELAX_UNNAMED_AS_ONE"); c && c[0] == '1')
    {
        ctl.relaxEquationU = true;
        ctl.relaxEquationK = true;
        ctl.relaxEquationEps = true;
        ctl.relaxEquationUFinal = true;
        ctl.relaxEquationKFinal = true;
        ctl.relaxEquationEpsFinal = true;
        ctl.relaxEquationReThetat = true;
        ctl.relaxEquationGammaInt = true;
        ctl.relaxEquationReThetatFinal = true;
        ctl.relaxEquationGammaIntFinal = true;
    }
    // the last corrector's p.relax() asks for pFinal (GeometricField.C:1099-1114), a `default` answering it as any name
    ctl.relaxPFinal = 1.0;
    if (finals && relaxPartial)
    {
        relaxLookup(fldSrc, "pFinal", ctl.relaxPFinal, /*pOnly*/!fld);
    }
    else if (finals)
    {
        ctl.relaxPFinal = fieldRelaxation(fvSolution, "pFinal").factor;
    }

    // An EQUATION factor <= 0: fvMatrix::relax(alpha) returns at once (fvMatrix.C:1102-1107), so the equation is solved
    // as assembled, which is not relax(1): its diagonal-dominance step moves the matrix where a boundary's coefficients
    // differ by component, a slip wall's (fvMatrix.C:1143-1149, :1225-1240). Such an equation is marked unrelaxed; its
    // factor is set to 1 only so that nothing divides by it. Before, the factor became 1 and the equation was still
    // relaxed, under a warning that said otherwise. CONTROL BRAE_CONTROL_RELAX_NONPOSITIVE_AS_ONE=1: relaxed with 1, as
    // before
    static const bool nonPositiveAsOne = std::getenv("BRAE_CONTROL_RELAX_NONPOSITIVE_AS_ONE") != nullptr;
    auto fixEquationRelax = [](scalar& a, bool& relaxed, const std::string& nm)
    {
        if (relaxed && a <= 0.0)
        {
            std::fprintf(stderr,
                         "brae NOTICE: relaxationFactors %s = %g <= 0: the equation is solved unrelaxed, as OpenFOAM's "
                         "fvMatrix::relax does (fvMatrix.C:1102-1107)\n",
                         nm.c_str(),
                         (double)a);
            a = 1.0;
            relaxed = nonPositiveAsOne;
        }
    };
    fixEquationRelax(ctl.relaxU, ctl.relaxEquationU, "U");
    fixEquationRelax(ctl.relaxK, ctl.relaxEquationK, kName);
    fixEquationRelax(ctl.relaxEps, ctl.relaxEquationEps, sName);
    fixEquationRelax(ctl.relaxUFinal, ctl.relaxEquationUFinal, "UFinal");
    fixEquationRelax(ctl.relaxKFinal, ctl.relaxEquationKFinal, kName + std::string("Final"));
    fixEquationRelax(ctl.relaxEpsFinal, ctl.relaxEquationEpsFinal, sName + "Final");
    if (ctl.lm)
    {
        fixEquationRelax(ctl.relaxReThetat, ctl.relaxEquationReThetat, "ReThetat");
        fixEquationRelax(ctl.relaxGammaInt, ctl.relaxEquationGammaInt, "gammaInt");
        fixEquationRelax(ctl.relaxReThetatFinal, ctl.relaxEquationReThetatFinal, "ReThetatFinal");
        fixEquationRelax(ctl.relaxGammaIntFinal, ctl.relaxEquationGammaIntFinal, "gammaIntFinal");
    }
    // a factor read where no equation names one (the fallback 1 above) still divides nothing
    auto fixRelax = [](scalar& a)
    {
        if (a <= 0.0)
        {
            a = 1.0;
        }
    };
    fixRelax(ctl.relaxU);
    fixRelax(ctl.relaxK);
    fixRelax(ctl.relaxEps);
    // the p FIELD's factor is a blend, p = p_prev + alpha (p - p_prev) (GeometricField.C:1089-1095), which OpenFOAM
    // applies for any alpha: at 0 p stays at its previous iterate. brae took 1 for a factor <= 0, without a word; such a
    // case is refused by name instead
    if (ctl.relaxP <= 0.0)
    {
        throw std::runtime_error("brae: fvSolution relaxationFactors gives the p field a factor "
                                 + std::to_string(ctl.relaxP) + " <= 0; OpenFOAM's p.relax() then blends p_prev + "
                                 "alpha (p - p_prev) with it (GeometricField.C:1089-1095), which leaves p at its "
                                 "previous iterate or past it. brae does not run that; refused.");
    }
    // whether p.relax() runs at all, whatever its factor (DeviceSimpleControls::relaxFieldPNamed): p or pFinal by name or
    // regex, or the fields sub-dictionary's `default` (solution.C:337-376; the flat form copies p-prefixed keys only), by
    // the one lookup every relaxation reader uses
    ctl.relaxFieldPNamed = fieldRelaxation(fvSolution, "p").on
                        || (finals && fieldRelaxation(fvSolution, "pFinal").on);
}

// The energy equation's linear solver, which OF names "h" for sensibleEnthalpy and "e" for
// sensibleInternalEnergy. Was hardcoded tol=1e-10, relTol=0, BiCGStab regardless of the case.
struct EnergySolverControls
{
    scalar tol = 1e-10;
    scalar relTol = 0.0;
    bool   useGS = false;
    SolverNorm norm;
};

// a driver whose solves all divide by the normFactor: `norm none` on any entry it solves is refused by name
inline void refuseNormNoneSteady(
    const DeviceSimpleControls& ctl,
    const std::string& secondName,
    const std::string& heName,
    const std::string& where)
{
    refuseSolverNormNone(ctl.normP, "p", where);
    refuseSolverNormNone(ctl.normU, "U", where);
    if (!heName.empty())
    {
        refuseSolverNormNone(ctl.normHe, heName, where);
    }
    if (ctl.turbulent)
    {
        refuseSolverNormNone(ctl.normK, ctl.sa ? "nuTilda" : "k", where);
        refuseSolverNormNone(ctl.normEps, secondName, where);
    }
}

inline EnergySolverControls readEnergySolverControls(
    const FoamDict& fvSolution,
    bool internalEnergy)
{
    EnergySolverControls e;
    const FoamDict* solvers = fvSolution.subDict("solvers");
    if (!solvers) return e;
    // Try the case's own energy-field name first, then the other, so a case listing only one is honoured.
    const char* primary = internalEnergy ? "e" : "h";
    const char* fallback = internalEnergy ? "h" : "e";
    const FoamDict* s = solvers->subDict(primary);
    if (!s) s = solvers->subDict(fallback);
    if (!s) return e;
    e.tol = s->scalarOr("tolerance", e.tol);
    e.relTol = s->scalarOr("relTol", e.relTol);
    e.norm = readSolverNorm(s, solvers->subDict(primary) ? primary : fallback);
    if (s->wordOr("solver", "") == "smoothSolver")
    {
        const std::string sm = s->wordHeadOr("smoother", "");
        e.useGS = (sm == "symGaussSeidel" || sm == "GaussSeidel");
    }
    // E2/E3: same reporting as the momentum/turbulence fields. The energy entry is usually a REGEX in the
    // stock tutorials -- `"(U|h|e)" { solver smoothSolver; ... preconditioner DILU; }` -- which is exactly
    // why dict_audit flagged `solvers/(U|h|e)/preconditioner`: brae read the tolerances out of that entry
    // and never looked at the preconditioner in it.
    {
        const std::string want = s->wordOr("solver", "");
        const std::string smoo = s->wordHeadOr("smoother", "");
        const std::string prec = s->wordHeadOr("preconditioner", "");
        const std::string field = std::string("solvers/") + primary;
        // The same OpenFOAM vocabulary as readLinearSolverControls above: this reader's callers (the
        // legacy compressible drivers) run a diagonal-preconditioned BiCGStab on the energy field, which
        // IS `PBiCGStab` + `preconditioner diagonal`. The OF-mirror does not call this function -- it
        // reads the energy entry through readLinearSolverControls, where SolverRunsAs::diluOnEnergy says
        // that it wires DILU there.
        if (!want.empty() && !e.useGS && want != "PBiCGStab")
            noticeApproximated(field + " solver",
                               "case asks '" + want + "', brae runs PBiCGStab preconditioned with diagonal"
                               " (same linear system and tolerance -- iteration count and cost differ)");
        if (!smoo.empty() && !e.useGS)
            noticeIgnored(field + " smoother", "'" + smoo + "' -- brae is not running a smoothSolver on this field");
        if (!prec.empty() && !e.useGS && prec != "diagonal")
            noticeApproximated(field + " preconditioner",
                               "case asks '" + prec + "', brae preconditions with diagonal (Jacobi)");
    }
    return e;
}

}   // namespace brae
