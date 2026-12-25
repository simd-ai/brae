#pragma once
// OpenFOAM's functionObjects::scalarTransport on the rhoSimpleFoam OF-mirror, both arms (item 15c).
//
// scalarTransport.C, the mass-flux branch (phi.dimensions() == dimMass/dimTime, :311-333):
//     fvScalarMatrix sEqn( fvm::ddt(rho, s) + fvm::div(phi, s, divScheme) - fvm::laplacian(D, s, laplacianScheme)
//                         == fvOptions(rho, s) );
//     sEqn.relax(relaxCoeff);  fvOptions.constrain(sEqn);  sEqn.solve(schemesField_);
// with D = dimensionedScalar(Dname, phi.dimensions()/dimLength, D_) -- the constant the case writes IS the
// diffusivity of the mass-flux equation, no rho on it (:99) -- divScheme "div(phi,<schemesField>)",
// laplacianScheme "laplacian(D<schemesField>,<schemesField>)" (:250), relaxCoeff from
// mesh.relaxEquation(schemesField) (:254; 0 when the case names none, and fvMatrix::relax(0) is a no-op),
// the linear solver from solvers/<schemesField> (:331), and nCorr + 1 solves, `for (int i = 0; i <= nCorr_;
// ++i)` (:315), each stopping the loop once its initialResidual < tol (both from the functionObject dict;
// defaults nCorr_(0) and tol_(1), :184-185). Only the constant-D branch is ported; nut-based and
// alphaD/alphaDt are refused by name, as the legacy driver's is.
//
// fvm::ddt(rho, s) under `ddtSchemes default Euler` (gasMixing/injectorPipe ships it with a tracer) is
// rDeltaT*rho*V on the diagonal and rDeltaT*rho.oldTime()*s.oldTime()*V on the source (EulerDdtScheme.C:437-470);
// under steadyState it vanishes. The object runs from Time::run() after the iteration's write, still at that
// iteration's time index (Time.C:820-825), so:
//   s.oldTime()   is s as this execute found it: its old level is stored at the first access in the time index,
//                 which is this solve's, and on a process's first execute it is CREATED as a copy of s as it stands
//                 (GeometricField::oldTime);
//   rho.oldTime() is rho as the previous execute found it: only pEqn assigns rho (rho = thermo.rho(), the first
//                 write in the next time index, which stores the old level), and nothing writes it between this
//                 execute and that one. On a process's first execute it is rho itself: the closures' ddt (or
//                 this object's, laminar) creates the level after pEqn has written rho, the same rule
//                 RhoStepInput::firstIteration gives the closures.
// Both arms keep those two levels here rather than in the drivers. BRAE_CONTROL_TRACER_DDT_IGNORED=1 drops the term,
// as before; BRAE_CONTROL_TRACER_NCORR_AS_SOLVES=1 takes nCorr as the number of solves (default 1), as before.
//
// Each assembly runs the tracer's updateCoeffs first (fvMatrix.C:396), so an inletOutlet face takes valueFraction =
// neg(phi) from the mass flux every solve (inletOutletFvPatchField.C:114-127); both arms tell it before assembling
// (BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1: never, as before). The CUDA arm solves under the whole of
// solvers/<schemesField>: tolerance, relTol, maxIter, minIter, nSweeps, the smoother, and a Krylov entry's DILU
// (BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD=1: tolerance and relTol alone, as before). The host arm runs PBiCGStab on any
// entry, and its notice says so.
//
// The mirror reads controlDict.functions at Time's construction and reported every entry as skipped
// (item 15). This registers a factory for `scalarTransport`, so the entry is BUILT, solved every
// iteration from the mirror's own corrected mass flux, and written on the write cadence beside the
// solved fields. The objects resolve their fields lazily, at the first execute(), because Time is
// constructed before createFields and the start directory is only known after Time resolves it.
#include "brae_time.cuh"
#include "brae_notice.cuh"
#include "foam_dict.cuh"
#include "foam_field_reader.cuh"
#include "geometric_field.cuh"
#include "fv_patch.cuh"
#include "fv_geometry.cuh"
#include "primitive_mesh.cuh"
#include "fvm.cuh"
#include "fvc.cuh"
#include "fv_matrix_ops.cuh"        // relaxMatrix
#include "ldu_matrix.cuh"           // addEqual
#include "pbicgstab.cuh"
#include "limitedSchemes_cpp.cuh"   // limitedLinearWeights
#include "scheme_parse.cuh"
#include "linear_solver_setup.cuh"  // relaxLookup
#include "scalar_transport_spec.cuh" // TracerSpec, parseTracerSpec, tracerSolves and the gate's controls
#include "rhoCreateFields_cpp.cuh"  // RhoSimpleFields
#include "rhoCreateFields.cuh"      // RhoDeviceFields
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_scalar_transport.cuh"
#include "device_ddt.cuh"           // deviceEulerFvmDdtRho
#include "foam_field_writer.cuh"    // writeVolField
#include "grad_choice.cuh"           // gradOf
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace brae {
namespace tracer {   // its own namespace: cpu::rhoSimple and gpu::rhoSimple both host a `rhoSimple` the drivers sit in

// The parts of the run a tracer needs. Filled by the driver AFTER createFields; the objects read it at
// their first execute(), which is after the first momentum/pressure step and so after the fill.
struct TracerHostContext
{
    const cpu::rhoSimple::RhoSimpleFields* f = nullptr;
    const PrimitiveMesh*        m       = nullptr;
    const FvGeometry*           g       = nullptr;
    const std::vector<FvPatch>* patches = nullptr;
    std::string                 fieldDir;      // <case>/<startTime>, where the tracer's file is read from
    std::string                 caseDir;       // where write() puts <time>/<field>
    scalar                      rDeltaT = 0;   // 1/deltaT under ddtSchemes default Euler, 0 under steadyState
};
struct TracerCudaContext
{
    const gpu::rhoSimple::RhoDeviceFields* dev = nullptr;
    const PrimitiveMesh*        m       = nullptr;
    const FvGeometry*           g       = nullptr;
    const std::vector<FvPatch>* patches = nullptr;
    std::string                 fieldDir;
    std::string                 caseDir;
    scalar                      rDeltaT = 0;   // as the host's
};

inline void printSolve(const TracerSpec& sp, const SolverPerformance& p, bool gs)
{
    std::printf("%s:  Solving for %s, Initial residual = %g, Final residual = %g, No Iterations %d\n",
                gs ? "smoothSolver" : "PBiCGStab", sp.field.c_str(), (double)p.initialResidual,
                (double)p.finalResidual, p.nIterations);
}

// ---------------------------------------------------------------------------------------------
// The HOST arm: the equation assembled with the host fvm operators, exactly as the host closures
// assemble theirs (kEpsilon_cpp.cu), solved with the host PBiCGStab.
class RhoTracerHostFO : public FunctionObject
{
public:
    RhoTracerHostFO(TracerSpec spec, const TracerHostContext& ctx) : spec_(std::move(spec)), ctx_(ctx)
    {
        // the host arm's pbicgstab scales every residual by the normFactor
        refuseSolverNormNone(spec_.sc.norm, spec_.schemesField, "the OF-mirror's host scalarTransport");
    }
    const std::string& name() const override { return spec_.name; }

    bool execute() override
    {
        if (failed_) return true;
        if (!ready_ && !initialise()) return true;
        const PrimitiveMesh& m = *ctx_.m;
        const FvGeometry& g = *ctx_.g;
        const std::vector<FvPatch>& patches = *ctx_.patches;
        const SurfaceScalarField& phi = ctx_.f->phi;   // the corrected MASS flux this iteration produced
        const label nC = m.nCells();
        const std::vector<scalar> divPhi = fvc::div(phi, m, g, patches);
        SurfaceScalarField Df;
        Df.internal.assign(m.nInternalFaces(), spec_.D);
        Df.boundary.resize(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi) Df.boundary[pi].assign(patches[pi].size, spec_.D);
        // fvm::ddt(rho, s)'s two old levels (see the header): s as this execute found it, and rho as the previous
        // execute found it (rho itself on this process's first)
        const std::vector<scalar>& rho = ctx_.f->rho.internal;
        const bool ddt = (ctx_.rDeltaT > scalar(0)) && !tracerDdtIgnored();
        const std::vector<scalar> s0 = ddt ? s_.internal : std::vector<scalar>();
        const std::vector<scalar>& rho0 = rhoPrev_.empty() ? rho : rhoPrev_;
        const int nSolves = tracerSolves(spec_);
        for (int corr = 0; corr < nSolves; ++corr)
        {
            // inletOutlet's updateCoeffs (inletOutletFvPatchField.C:114-127), which the fvMatrix constructor runs at
            // every assembly (fvMatrix.C:396): valueFraction = neg(phi), from the mass flux this object solves with,
            // the `phi` the patch looks up. Only the fraction: the value the gradient below reads stays the last
            // evaluate's, as OpenFOAM's does. BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1: never told, as before.
            if (!tracerInletOutletStale())
            {
                for (std::size_t pi = 0; pi < patches.size(); ++pi)
                {
                    s_.boundary[pi]->updateFromFlux(phi.boundary[pi]);
                }
            }
            std::vector<std::vector<scalar>> sb(patches.size());
            for (std::size_t pi = 0; pi < patches.size(); ++pi) sb[pi] = s_.boundary[pi]->value();
            const bool needGrad = spec_.scheme.limited || spec_.scheme.linearUpwind || spec_.scheme.nonOrth;
            GradChoice choice;
            if (!tracerGradGauss())
            {
                choice.leastSquares = spec_.grad.leastSquares;
                choice.cellLimitK   = spec_.grad.cellLimitK;
            }
            const std::vector<vector> gradS = !needGrad ? std::vector<vector>()
                                            : choice.gaussLinear() ? fvc::gaussGrad(s_.internal, sb, m, g, patches)
                                                                   : gradOf(s_, choice, m, g, patches);
            FvScalarMatrix M = spec_.scheme.limited
                ? fvm::div(phi.internal, phi.boundary, s_,
                           cpu::limitedSchemes::limitedLinearWeights(phi.internal, s_, gradS, spec_.scheme.coeff, m, g),
                           m, patches)
                : fvm::div(phi.internal, phi.boundary, s_, m, patches);
            FvScalarMatrix L = fvm::laplacian(Df, s_, m, g, patches, spec_.scheme.nonOrth);
            if (spec_.scheme.nonOrth)
            {
                const std::vector<scalar> nc = fvm::laplacianNonOrthSource<scalar, vector>(Df, s_, gradS, m, g, patches);
                for (label c = 0; c < nC; ++c) L.source[c] -= nc[c];
            }
            addEqual(M, L, -1.0);
            if (spec_.scheme.bounded)
                for (label c = 0; c < nC; ++c) M.diag[c] -= divPhi[c] * g.V()[c];   // -Sp(div(phi), s)
            if (spec_.scheme.linearUpwind)
            {
                const std::vector<scalar> lu = fvm::linearUpwindCorrection<scalar, vector>(phi.internal, gradS, m, g);
                for (label c = 0; c < nC; ++c) M.source[c] -= lu[c];
            }
            if (ddt)   // fvm::ddt(rho, s), EulerDdtScheme.C:452-466, added as the closures add theirs (kEpsilon_cpp.cu:633)
            {
                for (label c = 0; c < nC; ++c)
                {
                    const scalar V = g.V()[c];
                    M.diag[c]   += ctx_.rDeltaT * rho[c] * V;
                    M.source[c] += ctx_.rDeltaT * rho0[c] * s0[c] * V;
                }
            }
            relaxMatrix(M, s_, m, patches, spec_.sc.relax);   // alpha <= 0 is a no-op, as fvMatrix::relax
            const SolverPerformance p = pbicgstab(M, s_.internal, m, patches, spec_.sc.tol, spec_.sc.relTol,
                                                  spec_.sc.maxIter, spec_.sc.minIter);
            s_.evaluateBoundary();
            printSolve(spec_, p, false);
            if (p.initialResidual < spec_.tol) break;
        }
        if (ctx_.rDeltaT > scalar(0))
        {
            rhoPrev_ = rho;
        }
        return true;
    }
    bool write() override
    {
        if (!ready_ || tracerWriteBeforeSolve())
        {
            return true;
        }
        const std::string outDir = ctx_.caseDir + "/" + step().timeName;
        std::filesystem::create_directories(outDir);
        writeVolField(ctx_.fieldDir + "/" + spec_.field, outDir + "/" + spec_.field, s_.internal, *ctx_.patches, 12,
                      boundaryFlat());
        return true;
    }
    bool ready() const { return ready_; }
    const std::string& fieldName() const { return spec_.field; }
    const std::vector<scalar>& hostField() const { return s_.internal; }
    std::vector<scalar> boundaryFlat() const
    {
        std::vector<scalar> out;
        for (std::size_t pi = 0; pi < ctx_.patches->size(); ++pi)
        {
            if (isCoupledInterfaceType((*ctx_.patches)[pi].type)) continue;
            const std::vector<scalar>& v = s_.boundary[pi]->value();
            out.insert(out.end(), v.begin(), v.end());
        }
        return out;
    }

private:
    bool initialise()
    {
        if (!ctx_.f || !ctx_.m || !ctx_.g || !ctx_.patches || ctx_.fieldDir.empty()) return false;
        const std::string path = ctx_.fieldDir + "/" + spec_.field;
        if (!std::filesystem::exists(path))
        {
            noticeIgnored("functions/" + spec_.name, "scalarTransport field '" + spec_.field + "' is not present at " +
                          path + ", so this tracer is NOT solved.");
            failed_ = true;
            return false;
        }
        if (spec_.sc.gs)
            noticeApproximated("solvers/" + spec_.schemesField + " solver",
                               "case asks 'smoothSolver'; the host mirror arm runs PBiCGStab on it (same system and "
                               "tolerance; the device arm honours the smoother)");
        s_ = buildField<scalar>(readField<scalar>(path), *ctx_.patches, ctx_.m->nCells());
        s_.evaluateBoundary();
        ready_ = true;
        return true;
    }
    TracerSpec               spec_;
    const TracerHostContext& ctx_;
    GeometricField<scalar>   s_;
    std::vector<scalar>      rhoPrev_;   // rho as the previous execute found it: the next one's rho.oldTime()
    bool                     ready_ = false, failed_ = false;
};

// ---------------------------------------------------------------------------------------------
// The CUDA arm: the same equation through deviceSolveScalarTransport, the module the device closures
// use, on the device mirror's corrected mass flux.
class RhoTracerCudaFO : public FunctionObject
{
public:
    RhoTracerCudaFO(TracerSpec spec, const TracerCudaContext& ctx) : spec_(std::move(spec)), ctx_(ctx) {}
    const std::string& name() const override { return spec_.name; }

    bool execute() override
    {
        if (failed_) return true;
        if (!ready_ && !initialise()) return true;
        const DeviceMesh& dm = ctx_.dev->dm;
        const gpu::rhoSimple::RhoSolverFields& f = ctx_.dev->f;
        DeviceBuffer<scalar> divPhi;
        deviceDiv(dm, f.phiInt, f.phiBnd, divPhi);   // fvc::div(phi) of the mass flux: the `bounded` Sp term
        // solvers/<schemesField> as lduMatrix::solver reads it (lduMatrixSolver.C:179-207): tolerance, relTol, maxIter,
        // minIter; with nSweeps and the smoother below. BRAE_CONTROL_TRACER_MIRROR_SOLVE_OLD=1: the tolerance and relTol
        // alone, as before
        const bool solveOld = tracerMirrorSolveOld();
        const ScalarStopRule stop = solveOld
            ? ScalarStopRule{spec_.sc.tol, spec_.sc.relTol, kUnreadEntryMaxIter, 0}
            : ScalarStopRule{spec_.sc.tol, spec_.sc.relTol, spec_.sc.maxIter, spec_.sc.minIter, spec_.sc.norm.noNorm()};
        // fvm::ddt(rho, s)'s two old levels (see the header): s as this execute found it, and rho as the previous
        // execute found it (rho itself on this process's first)
        const bool ddt = (ctx_.rDeltaT > scalar(0)) && !tracerDdtIgnored();
        DeviceBuffer<scalar> s0;
        if (ddt)
        {
            deviceCopy(s0, field_);
        }
        const DeviceBuffer<scalar>& rho0 = rhoPrev_.size() ? rhoPrev_ : f.rho;
        // ...added where the transport adds a reaction: to the assembled diagonal and source, before relax
        auto ddtTerm = [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src)
        {
            if (!ddt)
            {
                return;   // passive: no reaction
            }
            DeviceBuffer<scalar> dd, ds;
            deviceEulerFvmDdtRho(ctx_.rDeltaT, f.rho, rho0, s0, dm.V, dd, ds);   // EulerDdtScheme.C:452-466
            deviceAxpy(scalar(1), dd, diag);
            deviceAxpy(scalar(1), ds, src);
        };
        const int nSolves = tracerSolves(spec_);
        const bool needGrad = spec_.scheme.limited || spec_.scheme.linearUpwind || spec_.scheme.nonOrth;
        const bool ownGrad  = needGrad && !tracerGradGauss() &&
                              (spec_.grad.leastSquares || spec_.grad.cellLimitK > scalar(0));
        for (int corr = 0; corr < nSolves; ++corr)
        {
            // inletOutlet's switch, as the host arm's: each face fixedValue(inletValue) or zeroGradient on the mass
            // flux's sign. buildDeviceBoundary seeds it fixedValue(inletValue) until this call, so without it an
            // outflow face held inletValue in the solve and the file. BRAE_CONTROL_TRACER_INLETOUTLET_STALE=1: as before.
            if (!tracerInletOutletStale())
            {
                deviceUpdateInletOutlet(db_, f.phiBnd);
            }
            // grad(<field>) under its own entry, from the field as this solve finds it (null: the transport's Gauss)
            DeviceBuffer<scalar> fgx, fgy, fgz;
            if (ownGrad)
            {
                DeviceBuffer<scalar> bv;
                deviceBCValue(db_, field_, bv);
                deviceGradOf(dm, field_, bv, spec_.grad.leastSquares, spec_.grad.cellLimitK, fgx, fgy, fgz);
            }
            // The transport's three process-wide settings belong to other fields (simpleFoam's colour rule, the
            // turbulence fields' preconditioner and Neumann degree): held aside for this solve, so the smoother sweeps in
            // OpenFOAM's cell order and a Krylov entry takes its own DILU or Jacobi, as on the default path
            const TurbColourRule savedRule = turbColourRule();
            const DeviceDilu* savedPrecon = turbPrecon();
            const int savedPolyDeg = turbPolyDeg();
            turbColourRule() = TurbColourRule{};
            turbPrecon() = nullptr;
            turbPolyDeg() = 1;
            deviceSolveScalarTransport(
                dm, db_, field_, spec_.field.c_str(), D_, f.phiInt, f.phiBnd, divPhi,
                spec_.scheme.bounded, spec_.scheme.limited, spec_.scheme.linearUpwind, spec_.scheme.nonOrth,
                spec_.scheme.twoByk, spec_.sc.relax, stop, /*checkEvery*/1, spec_.sc.gs,
                ddtTerm,
                nullptr, nullptr, nullptr, nullptr,
                ScalarDdt{},            // the incompressible bundle: fvm::ddt(rho, s) comes in through ddtTerm
                nullptr, scalar(0),
                false,                  // scalarTransport does not bound its field
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,   // fvoSetMask .. limGradZ: none
                // the entry's preconditioner (DILU, or null for Jacobi), its nSweeps (smoothSolver.C:78, one sweep
                // between residual checks by default) and its smoother; boundFloor, fieldGradLimitK, storedBnd and
                // lapLimit as before
                solveOld ? nullptr : (dilu_.valid ? &dilu_ : nullptr),
                solveOld ? 1 : spec_.sc.nSweeps,
                solveOld ? true : spec_.sc.gsSym,
                scalar(1e-15), scalar(0), nullptr, scalar(1),
                ownGrad ? &fgx : nullptr, ownGrad ? &fgy : nullptr, ownGrad ? &fgz : nullptr);
            turbColourRule() = savedRule;
            turbPrecon() = savedPrecon;
            turbPolyDeg() = savedPolyDeg;
            // deviceSolveScalarTransport records its solve in the closure store for the device closures'
            // report; the mirror driver prints that store for the turbulence fields only, so the tracer's
            // line is printed here (and taken off the store, where it does not belong). Its initial residual
            // is what stops the nCorr loop.
            if (turbStore().empty() || turbStore().back().field != spec_.field)
            {
                if (nSolves > 1)
                {
                    throw std::runtime_error("brae: scalarTransport '" + spec_.field + "' (device arm): the solve left no "
                                             "residual record, so the nCorr loop cannot stop where OpenFOAM's does.");
                }
                break;
            }
            const DeviceSolverPerf& perf = turbStore().back().perf;
            SolverPerformance p;
            p.initialResidual = perf.initialResidual;
            p.finalResidual   = perf.finalResidual;
            p.nIterations     = perf.nIterations;
            printSolve(spec_, p, spec_.sc.gs);
            turbStore().pop_back();
            if (p.initialResidual < spec_.tol)
            {
                break;
            }
        }
        if (ctx_.rDeltaT > scalar(0))
        {
            deviceCopy(rhoPrev_, f.rho);
        }
        return true;
    }
    bool write() override
    {
        if (!ready_ || tracerWriteBeforeSolve())
        {
            return true;
        }
        const std::string outDir = ctx_.caseDir + "/" + step().timeName;
        std::filesystem::create_directories(outDir);
        writeVolField(ctx_.fieldDir + "/" + spec_.field, outDir + "/" + spec_.field, hostField(), *ctx_.patches, 12,
                      boundaryFlat());
        return true;
    }
    bool ready() const { return ready_; }
    const std::string& fieldName() const { return spec_.field; }
    std::vector<scalar> hostField() const { return field_.host(); }
    std::vector<scalar> boundaryFlat() const
    {
        DeviceBuffer<scalar> b;
        deviceBCValue(db_, field_, b);
        return b.host();
    }

private:
    bool initialise()
    {
        if (!ctx_.dev || !ctx_.m || !ctx_.g || !ctx_.patches || ctx_.fieldDir.empty()) return false;
        const std::string path = ctx_.fieldDir + "/" + spec_.field;
        if (!std::filesystem::exists(path))
        {
            noticeIgnored("functions/" + spec_.name, "scalarTransport field '" + spec_.field + "' is not present at " +
                          path + ", so this tracer is NOT solved.");
            failed_ = true;
            return false;
        }
        const label nC = ctx_.m->nCells();
        GeometricField<scalar> sf = buildField<scalar>(readField<scalar>(path), *ctx_.patches, nC);
        sf.evaluateBoundary();
        field_.copyFrom(sf.internal);
        D_.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nC), spec_.D));
        db_ = buildDeviceBoundary(sf, *ctx_.patches, *ctx_.g);
        if (!spec_.sc.gs)
        {
            if (spec_.sc.preconditioner == "DILU")
            {
                dilu_ = buildDeviceDilu(ctx_.m->owner(), ctx_.m->neighbour(), nC);
            }
            // the device's Krylov solve is BiCGStab under DILU or Jacobi (the diagonal preconditioner): converged, any
            // entry agrees with it; stopped by a relTol or maxIter, another method or preconditioner stops elsewhere
            const bool sameMethod = spec_.sc.solver == "PBiCGStab";
            const bool samePrecon = dilu_.valid || spec_.sc.preconditioner == "diagonal";
            if (!sameMethod || !samePrecon)
            {
                noticeApproximated("solvers/" + spec_.schemesField,
                                   "scalarTransport '" + spec_.field + "' asks " + spec_.sc.solver + " with preconditioner '" +
                                   spec_.sc.preconditioner + "'; the CUDA mirror arm solves it with BiCGStab under " +
                                   (dilu_.valid ? "DILU" : "Jacobi") + ", which stops elsewhere under a relTol or maxIter");
            }
        }
        ready_ = true;
        return true;
    }
    TracerSpec               spec_;
    const TracerCudaContext& ctx_;
    DeviceBuffer<scalar>     field_, D_;
    DeviceBuffer<scalar>     rhoPrev_;   // as the host arm's
    DeviceDilu               dilu_;      // a Krylov entry's DILU (OpenFOAM's DILUPreconditioner), built once
    DeviceBoundary           db_;
    bool                     ready_ = false, failed_ = false;
};

// The factories Time registers. Each pushes the object it builds onto the driver's list, which is how
// the driver writes the tracers on its write cadence (OF's write() writes transportedField()).
inline FunctionObjectList::Factory rhoTracerHostFactory(const std::string& caseDir, const FoamDict& fvSolution,
                                                        const TracerHostContext& ctx,
                                                        std::vector<RhoTracerHostFO*>& made)
{
    return [&caseDir, &fvSolution, &ctx, &made](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
    {
        TracerSpec spec;
        if (!parseTracerSpec(foName, fd, caseDir, fvSolution, spec)) return nullptr;
        auto fo = std::make_unique<RhoTracerHostFO>(std::move(spec), ctx);
        made.push_back(fo.get());
        return fo;
    };
}
inline FunctionObjectList::Factory rhoTracerCudaFactory(const std::string& caseDir, const FoamDict& fvSolution,
                                                        const TracerCudaContext& ctx,
                                                        std::vector<RhoTracerCudaFO*>& made)
{
    return [&caseDir, &fvSolution, &ctx, &made](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
    {
        TracerSpec spec;
        if (!parseTracerSpec(foName, fd, caseDir, fvSolution, spec)) return nullptr;
        auto fo = std::make_unique<RhoTracerCudaFO>(std::move(spec), ctx);
        made.push_back(fo.get());
        return fo;
    };
}

}   // namespace tracer
}   // namespace brae
