#pragma once
// The dictionary half of OpenFOAM's functionObjects::scalarTransport (scalarTransport.C read(), :206-236, and the lookups
// execute() makes, :245-256 and :315-332), shared by brae's two tracer objects: the rhoSimpleFoam OF-mirror arms'
// (rhoSimpleFoam/rhoScalarTransportFO.cuh) and the default device path's (common/scalar_transport_fo.cuh, gpuSimpleFoam,
// gpuPimpleFoam, gpuRhoSimpleFoam). One builder, so the two cannot read the same entry two ways.
//
// What it reads: `field`, `schemesField` (default the field), a constant `D` (the only diffusivity ported), `nCorr`
// (default 0: OpenFOAM solves nCorr + 1 times, `for (int i = 0; i <= nCorr_; ++i)`) and `tolerance` (default 1: the loop
// stops once a solve's initial residual is below it); div(phi,<schemesField>) and the laplacian from fvSchemes,
// grad(<field>) for the limiter and the corrected laplacian (LimitedScheme.C:54, correctedSnGrad.C:52-55); the linear
// solver from fvSolution solvers/<schemesField> (sEqn.solve(schemesField_) -> fvMatrix::solve(solverDict(name)),
// fvMatrixSolve.C:350-353); and the equation's relaxation factor, its name or the equations' `default` (mesh.relaxEquation,
// solution.C:379-418: 0 when the case names neither, and fvMatrix::relax(0) returns untouched, fvMatrix.C:1104-1107).
#include "foam_dict.cuh"
#include "solver_norm.cuh"           // SolverNorm
#include "brae_notice.cuh"           // noticeIgnored
#include "scheme_parse.cuh"          // parseFieldDivScheme, parseFieldGradScheme, parseNamedGradScheme, requireUncappedLaplacian
#include "linear_solver_setup.cuh"   // relaxLookup
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {
namespace tracer {   // its own namespace: cpu::rhoSimple and gpu::rhoSimple both host a `rhoSimple` the drivers sit in
// solvers/<field> and relaxationFactors/equations/<field>, as solve(schemesField) and relaxEquation read them. The
// defaults are lduMatrix::solver's (lduMatrixSolver.C:179-207): tolerance lduMatrix::defaultTolerance, 1e-6
// (lduMatrix.C:45; this read 1e-8, which an entry without a tolerance stood in for), relTol 0, maxIter
// lduMatrix::defaultMaxIter, 1000 (lduMatrix.H:125), minIter 0; smoothSolver's nSweeps 1 (smoothSolver.C:78).
struct TracerSolverControls
{
    scalar      tol     = 1e-6;
    scalar      relTol  = 0.0;
    int         maxIter = 1000;
    int         minIter = 0;
    int         nSweeps = 1;      // smoothSolver only
    bool        gs      = false;  // smoothSolver (honoured on the device arms; the mirror's host arm has no Gauss-Seidel)
    bool        gsSym   = true;
    std::string solver;           // the entry's own word, for the notices
    std::string preconditioner;   // a Krylov entry's, "" when it names none
    scalar      relax   = 0.0;    // 0 = the equation is not named under relaxationFactors: no relaxation
    SolverNorm  norm;             // the entry's `norm` (solver_norm.cuh)
};

// BRAE_CONTROL_TRACER_TOL_DEFAULT_OLD=1: an entry without a tolerance takes 1e-8, as the OF-mirror's tracer did before
// (tests/rho_tracer_ddt_vs_openfoam.sh arm T4)
inline bool tracerTolDefaultOld()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_TOL_DEFAULT_OLD") != nullptr;
    return on;
}
// BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD=1: the OF-mirror's CUDA arm solves as it did before, under the entry's tolerance
// and relTol only: maxIter at kUnreadEntryMaxIter, no minIter, one sweep between residual checks, symGaussSeidel whatever
// the smoother, and Jacobi whatever the preconditioner (tests/rho_tracer_ddt_vs_openfoam.sh arm T6)
inline bool tracerMirrorSolveOld()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD") != nullptr;
    return on;
}

inline TracerSolverControls readTracerSolverControls(const FoamDict& fvSolution, const std::string& field)
{
    TracerSolverControls c;
    if (tracerTolDefaultOld())
    {
        c.tol = 1e-8;
    }
    const FoamDict* solvers = fvSolution.subDict("solvers");
    const FoamDict* s = solvers ? solvers->subDict(field) : nullptr;
    if (!s)
        throw std::runtime_error("brae: scalarTransport '" + field + "' has no fvSolution solvers/" + field +
                                 " entry; OpenFOAM's sEqn.solve(\"" + field + "\") would refuse the case too.");
    c.tol     = s->scalarOr("tolerance", c.tol);
    c.relTol  = s->scalarOr("relTol", c.relTol);
    c.maxIter = static_cast<int>(s->scalarOr("maxIter", static_cast<scalar>(c.maxIter)));
    c.minIter = static_cast<int>(s->scalarOr("minIter", static_cast<scalar>(c.minIter)));
    c.nSweeps = static_cast<int>(s->scalarOr("nSweeps", static_cast<scalar>(c.nSweeps)));
    c.norm    = readSolverNorm(s, field);
    const std::string solver = s->wordOr("solver", "");
    c.solver = solver;
    if (solver == "smoothSolver")
    {
        // a negative nSweeps is smoothSolver's fixed-sweep branch (smoothSolver.C:95-115), not ported here
        if (c.nSweeps < 1)
            throw std::runtime_error("brae: scalarTransport '" + field + "' asks smoothSolver nSweeps " +
                                     std::to_string(c.nSweeps) + ", the fixed-sweep branch, which brae has not ported.");
        const std::string sm = s->wordOr("smoother", "");
        if (sm != "symGaussSeidel" && sm != "GaussSeidel")
            throw std::runtime_error("brae: scalarTransport '" + field + "' asks smoothSolver smoother '" + sm +
                                     "', which brae has not ported (symGaussSeidel, GaussSeidel).");
        c.gs = true;
        c.gsSym = (sm == "symGaussSeidel");
    }
    else if (solver != "PBiCGStab" && solver != "PBiCG")
        throw std::runtime_error("brae: scalarTransport '" + field + "' asks solver '" + solver +
                                 "', which brae has not ported for a scalar (PBiCGStab, PBiCG, smoothSolver).");
    else
        c.preconditioner = s->wordOr("preconditioner", "");
    // scalarTransport.C:253-254: relaxEquation(schemesField_, relaxCoeff), the name or the equations' `default`, in the
    // sub-dictionary or the flat form (equationRelaxation, solution.C:379-418); unanswered, relaxCoeff stays 0 and
    // sEqn.relax(0) relaxes nothing. This read the name in `equations` alone. CONTROL BRAE_CONTROL_RELAX_DEFAULT_PARTIAL=1:
    // that, as before
    static const bool relaxPartial = std::getenv("BRAE_CONTROL_RELAX_DEFAULT_PARTIAL") != nullptr;
    if (relaxPartial)
    {
        const FoamDict* rf = fvSolution.subDict("relaxationFactors");
        const FoamDict* re = rf ? rf->subDict("equations") : nullptr;
        scalar a = 0.0;
        if (relaxLookup(re, field, a))
        {
            c.relax = a;
        }
        return c;
    }
    const RelaxFactor r = equationRelaxation(fvSolution, field);
    if (r.on)
    {
        c.relax = r.factor;
    }
    return c;
}

struct TracerSpec
{
    std::string          name;          // the functionObject's name
    std::string          field;         // the transported field
    std::string          schemesField;  // the name the schemes and solver are looked up under
    scalar               D = 0.0;
    int                  nCorr = 0;     // OpenFOAM's nCorr_: nCorr + 1 solves
    scalar               tol = 1.0;     // the functionObject's own `tolerance`: stop the nCorr loop below it
    FieldDivScheme       scheme;
    FieldGradScheme      grad;          // gradSchemes grad(<field>): the limiter's and the corrected laplacian's gradient
    TracerSolverControls sc;
    // The default device path's own keys before it took OpenFOAM's: `relaxCoeff` (default 1) as the relaxation factor
    // and `tol` (default 1e-6) as the linear tolerance. OpenFOAM reads neither (scalarTransport.C:206-236). Kept for that
    // path's controls alone (BRAE_CONTROL_TRACER_RELAX_COEFF_KEY, BRAE_CONTROL_TRACER_SOLVE_TOL_KEY).
    scalar               keyRelax = 1.0;
    scalar               keyTol   = 1e-6;
};

// The number of solves an execute makes (see the header), and whether fvm::ddt(rho, s) is dropped: both the
// gate's controls.
inline int tracerSolves(const TracerSpec& sp)
{
    static const bool asSolves = std::getenv("BRAE_CONTROL_TRACER_NCORR_AS_SOLVES") != nullptr;
    return asSolves ? std::max(1, sp.nCorr) : sp.nCorr + 1;
}
inline bool tracerDdtIgnored()
{
    static const bool ignored = std::getenv("BRAE_CONTROL_TRACER_DDT_IGNORED") != nullptr;
    return ignored;
}
// OpenFOAM's tracer is NO_WRITE (scalarTransport.C:66-67): only the object's write() writes it, s.write() into the
// time it ran at (:379-389), right after that step's execute. The drivers wrote it beside the solved fields instead,
// before the object had run: every intermediate <time>/<field> held the previous iteration's solve, and the first
// time after a restart held none (gasMixing/injectorPipe from OpenFOAM's iteration 5: no 6/tracer0). The driver's
// final write still writes it, after the last execute. BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE=1: as before.
// BRAE_CONTROL_TRACER_GRAD_GAUSS=1: grad(<field>) as Gauss linear whatever the entry says, as before.
inline bool tracerGradGauss()
{
    static const bool gauss = std::getenv("BRAE_CONTROL_TRACER_GRAD_GAUSS") != nullptr;
    return gauss;
}
inline bool tracerWriteBeforeSolve()
{
    static const bool before = std::getenv("BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE") != nullptr;
    return before;
}
// The default device path's three other defects, each its gate's control (tests/tracer_default_vs_openfoam.sh):
//   RELAX_COEFF_KEY  the relaxation factor from the object's `relaxCoeff` key (default 1), as before, where OpenFOAM takes
//                    relaxationFactors/equations/<schemesField> (scalarTransport.C:253-254);
//   SOLVE_TOL_KEY    the linear solve under the object's `tol` key (default 1e-6), k's relTol and kUnreadEntryMaxIter on
//                    BiCGStab with the turbulence preconditioner, as before, where OpenFOAM takes solvers/<schemesField>
//                    (:331, fvMatrixSolve.C:350-353);
//   BOUNDARY_ECHO    the written file's patch values echoed from the start file, as before, where s.write() writes
//                    each patch's own value (an inletOutlet's evaluated one).
inline bool tracerRelaxCoeffKey()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_RELAX_COEFF_KEY") != nullptr;
    return on;
}
inline bool tracerSolveTolKey()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_SOLVE_TOL_KEY") != nullptr;
    return on;
}
// inletOutlet's flux switch: OpenFOAM's updateCoeffs sets valueFraction = neg(phi) at each assembly
// (inletOutletFvPatchField.C:114-127), so an outflow face is zeroGradient. buildDeviceBoundary seeds the face as
// fixedValue(inletValue) until the first deviceUpdateInletOutlet, and the default path's tracer never called it: an
// outflow outlet held the tracer at inletValue for the whole run, and the file was written with it (pitzDaily's outlet,
// tests/tracer_default_vs_openfoam.sh). The OF-mirror's two arms never switched it either: the host arm never told the
// patch its flux, so it kept the value it was read with, and the CUDA arm held inletValue as the default path did.
// BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1: as before, no switch, on every arm.
inline bool tracerInletOutletStale()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_INLETOUTLET_STALE") != nullptr;
    return on;
}
inline bool tracerBoundaryEcho()
{
    static const bool on = std::getenv("BRAE_CONTROL_TRACER_BOUNDARY_ECHO") != nullptr;
    return on;
}

// The dictionary half, shared by both arms. Returns false (after a notice) for a tracer brae declines.
inline bool parseTracerSpec(const std::string& foName, const FoamDict& fd, const std::string& caseDir,
                            const FoamDict& fvSolution, TracerSpec& out)
{
    if (!fd.found("D"))
    {
        noticeIgnored("functions/" + foName,
                      "scalarTransport without a constant `D` (nut-based or alphaD/alphaDt diffusivity) is not "
                      "implemented, so this tracer is NOT solved.");
        return false;
    }
    out.name         = foName;
    out.field        = fd.wordOr("field", foName);
    out.schemesField = fd.wordOr("schemesField", out.field);
    out.D            = fd.scalarOr("D", 0.0);
    out.nCorr        = static_cast<int>(fd.scalarOr("nCorr", 0.0));
    if (out.nCorr < 0)
    {
        throw std::runtime_error("brae: scalarTransport '" + out.field + "' asks nCorr " + std::to_string(out.nCorr) +
                                 "; OpenFOAM solves nCorr + 1 times, and a negative count is not a case brae runs.");
    }
    out.tol          = fd.scalarOr("tolerance", 1.0);
    out.keyRelax     = fd.scalarOr("relaxCoeff", 1.0);
    out.keyTol       = fd.scalarOr("tol", 1e-6);
    try
    {
        out.scheme = parseFieldDivScheme(caseDir, out.schemesField);
        requireUncappedLaplacian(out.scheme, out.schemesField);
        out.sc     = readTracerSolverControls(fvSolution, out.schemesField);
        // grad(<field>), by the FIELD's name: what limitedLinear's limiter (LimitedScheme.C:54, fvc::grad(lPhi)) and the
        // corrected laplacian's correction (correctedSnGrad.C:52-55) take. gasMixing/injectorPipe resolves it to its
        // `default leastSquares`; both arms took Gauss linear, 1.2e-03 in tracer0 over three iterations from OpenFOAM's
        // iteration 5 (Arrhenius 5877691).
        out.grad   = parseFieldGradScheme(caseDir, out.field);
        if (!out.grad.unsupportedLimiter.empty() || !(out.grad.leastSquares || out.grad.gaussLinear))
        {
            throw std::runtime_error("brae: scalarTransport '" + out.field + "': gradSchemes grad(" + out.field + ") is `" +
                                     out.grad.raw + "`; the tracer carries Gauss linear or leastSquares, optionally "
                                     "cellLimited");
        }
        // linearUpwind's correction takes the gradient its entry NAMES (linearUpwind.C:61-68), a third lookup: carried
        // here only when that and grad(<field>) are both plain Gauss linear, the one gradient both arms build for it
        if (out.scheme.linearUpwind)
        {
            const FieldGradScheme lu = parseNamedGradScheme(caseDir, out.scheme.luGradName);
            const bool plainField = out.grad.gaussLinear && !out.grad.leastSquares && out.grad.cellLimitK <= scalar(0);
            const bool plainLu    = lu.gaussLinear && !lu.leastSquares && lu.cellLimitK <= scalar(0) && lu.unsupportedLimiter.empty();
            if (!plainField || !plainLu)
            {
                throw std::runtime_error("brae: scalarTransport '" + out.field + "': linearUpwind " + out.scheme.luGradName +
                                         " with grad(" + out.field + ") `" + out.grad.raw + "` and `" + lu.raw +
                                         "`; the tracer's linearUpwind carries plain Gauss linear only");
            }
        }
    }
    catch (const std::exception& e)
    {
        noticeIgnored("functions/" + foName, std::string(e.what()) + " -- this tracer is NOT solved.");
        return false;
    }
    return true;
}


}   // namespace tracer
}   // namespace brae
