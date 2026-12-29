#pragma once
// functionObjects::scalarTransport on the default device path (gpuSimpleFoam, gpuPimpleFoam, gpuRhoSimpleFoam) --
// OF src/functionObjects/solvers/scalarTransport/scalarTransport.C.
//
// WHAT OF DOES, and what is reproduced here. The volumetric-flux branch (:335-357) and the mass-flux one (:311-334) are
//
//     for (int i = 0; i <= nCorr_; ++i)
//     {
//         fvScalarMatrix sEqn( fvm::ddt([rho,] s) + fvm::div(phi, s, divScheme) - fvm::laplacian(D, s, laplacianScheme)
//                             == fvOptions_([rho,] s) );
//         sEqn.relax(relaxCoeff);
//         fvOptions_.constrain(sEqn);
//         converged = (sEqn.solve(schemesField_).initialResidual() < tol_);
//         if (converged) break;
//     }
//
// read by tracer::parseTracerSpec (scalar_transport_spec.cuh), the builder the OF-mirror's tracer shares: nCorr + 1
// solves under the object's `tolerance`, relaxCoeff from relaxationFactors/equations (:253-254), the linear solver from
// solvers/<schemesField>, and grad(<field>) under its own gradSchemes entry for the limiter and the corrected laplacian.
// The field is NO_WRITE (:66-67): only write() writes it, into the time it ran at (:379-389), so write() here does and
// the drivers write it only at their final write, after Time::end()'s last execute.
//
// This object used to read the dictionary itself, and five things stood in for the case's own: the drivers wrote the
// field before the object ran, one solve whatever nCorr said, a `relaxCoeff` key (default 1) for the relaxation, a `tol`
// key (default 1e-6) with k's relTol and kUnreadEntryMaxIter on BiCGStab for the linear solve, and Gauss linear for
// grad(<field>); the written file echoed the start file's patch values; and an inletOutlet face was never switched on
// the flux, so an outflow outlet held inletValue. Each is its gate's control (tests/tracer_default_vs_openfoam.sh):
// BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE, _NCORR_AS_SOLVES, _RELAX_COEFF_KEY, _SOLVE_TOL_KEY, _GRAD_GAUSS,
// _BOUNDARY_ECHO, _INLETOUTLET_STALE.
//
// LOOKED UP BY NAME, LATE. Everything this needs comes from the ObjectRegistry on FIRST EXECUTE, not
// from references captured at construction. That is OF's own arrangement (Time IS an objectRegistry;
// scalarTransport.C's transportedField() creates or finds its field on first use), and it is what makes
// construction order irrelevant: Time can be built at start-up -- so the functionObject report survives
// a later refusal -- while the solver it will drive is built 200 lines further down.
//
// NOT YET READY is not an error. If the registry has no solver at the first execute() the object simply
// defers; a steady solver registers before its loop, so this resolves on the first iteration.
//
// SCOPE, and what is refused rather than approximated:
//   * D: OF picks between a constant, a named nut field, and alphaD*nu + alphaDt*nut (scalarTransport.C
//     D()). ONLY the constant branch is built; parseTracerSpec declines the others BY NAME. Substituting a
//     constant for a nut-based diffusivity would change the answer while appearing to work.
//   * ddt: TRANSIENT IS supported. This object owns the field's old time levels (old/old2/ddt0,
//     device_ddt.cuh:95) and solvePassiveScalar advances them with the SOLVER's time scheme, once an execute --
//     a case has one time scheme, and choosing it is not a functionObject's business. On a steady solver the
//     term drops out, which is OF's ddt only under `ddtSchemes default steadyState`: OF's tracer takes
//     fvm::ddt(s) under a steady solver's Euler too (scalarTransport.C:341), so gpuSimpleFoam and
//     gpuRhoSimpleFoam refuse that pairing at start-up. CrankNicolson's ddt0 is not carried for a tracer,
//     so gpuPimpleFoam refuses that pairing at start-up too.
//   * grad(<field>) across a cyclicAMI: deviceGradOf has no gradient across one, so a tracer that needs its own
//     leastSquares or cellLimited gradient there is declined by name.
//
// PASSIVE: nothing here writes back into U, p, T, rho or the turbulence, so a case solves identically
// with the tracer present or absent. That is what makes it safe to run from the functionObject
// lifecycle rather than from inside the SIMPLE loop.

#include "brae_time.cuh"
#include "object_registry.cuh"
#include "device_simple_foam.cuh"
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"           // writeVolField
#include "foam_dict.cuh"                   // readDict: the case's writePrecision
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "brae_notice.cuh"
#include "scalar_transport_spec.cuh"       // tracer::TracerSpec, parseTracerSpec, tracerSolves and the gate's controls
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace brae {

class ScalarTransportFO : public FunctionObject
{
public:
    ScalarTransportFO(
        tracer::TracerSpec spec,
        std::string fieldPath,
        std::string caseDir,
        const ObjectRegistry& registry)
      : spec_(std::move(spec)),
        fieldPath_(std::move(fieldPath)),
        caseDir_(std::move(caseDir)),
        registry_(registry),
        writePrecision_(readDict(caseDir_ + "/system/controlDict").intOr("writePrecision", 6))
    {}

    const std::string& name() const override { return spec_.name; }

    // OF solves the transport equation in execute(), every time step: nCorr + 1 solves, stopping once one's initial
    // residual is below the object's `tolerance`
    bool execute() override
    {
        if (failed_)
        {
            return true;   // already reported; do not re-report each step
        }
        if (!ready_ && !initialise())
        {
            return true;   // registry not populated yet; try again next step
        }
        const int nSolves = tracer::tracerSolves(spec_);
        for (int corr = 0; corr < nSolves; ++corr)
        {
            ps_.advanceOld = (corr == 0);
            const DeviceSolverPerf p = solver_->solvePassiveScalar(field_, boundary_, spec_.field.c_str(), Dbuf_, ps_,
                                                                   spec_.scheme.bounded, spec_.scheme.limited,
                                                                   spec_.scheme.linearUpwind, spec_.scheme.twoByk,
                                                                   spec_.scheme.nonOrth, &old_, &old2_, &ddt0_);
            std::printf("%s:  Solving for %s, Initial residual = %g, Final residual = %g, No Iterations %d\n",
                        solverWord(), spec_.field.c_str(), (double)p.initialResidual, (double)p.finalResidual,
                        p.nIterations);
            if (p.initialResidual < spec_.tol)
            {
                break;
            }
        }
        return true;
    }

    // OF scalarTransport::write(): s.write(), into the time this step ran at, under the object's own writeControl
    bool write() override
    {
        if (!ready_ || tracer::tracerWriteBeforeSolve())
        {
            return true;
        }
        const std::string outDir = caseDir_ + "/" + step().timeName;
        std::filesystem::create_directories(outDir);
        writeTo(outDir);
        return true;
    }

    // s.write(): at IOstream::defaultPrecision, which Time sets from the case's writePrecision (TimeIO.C:375-383; 6 when
    // unset), and a cyclicAMI patch with its evaluated value (cyclicAMIFvPatchField::write, :1010-1013). brae wrote 12
    // digits and the start file's cyclicAMI entry: on a 30-degree sector whose sides are a rotational cyclicAMI
    // (tests/pimple_rotational_pair_gradient_vs_openfoam.sh), OpenFOAM's T carries 17 digits and a value on each side and
    // brae's carried 12 and none. CONTROLS BRAE_CONTROL_TRACER_PRECISION_12=1 (12 digits, as before) and
    // BRAE_CONTROL_AMI_TEMPLATE_VALUES=1 (the start file's cyclicAMI entry, as amiPatchValues honours it).
    void writeTo(const std::string& outDir) const
    {
        static const bool twelve = std::getenv("BRAE_CONTROL_TRACER_PRECISION_12") != nullptr;
        const std::map<std::string, std::vector<scalar>> amiValues = solver_->amiPatchValues(field_, *fvp_);
        writeVolField(fieldPath_,
                      outDir + "/" + spec_.field,
                      hostField(),
                      *fvp_,
                      twelve ? 12 : writePrecision_,
                      hostBoundary(),
                      nullptr,
                      nullptr,
                      nullptr,
                      nullptr,
                      &amiValues);
    }

    // Host copies for a driver's final write, pulled only when a write is due
    std::vector<scalar> hostField() const { return ready_ ? field_.host() : std::vector<scalar>(); }
    // each patch's own value as the solve left it (an inletOutlet's evaluated one), in DeviceBoundary's flattening;
    // empty under BRAE_CONTROL_TRACER_BOUNDARY_ECHO, which echoes the start file's as before
    std::vector<scalar> hostBoundary() const
    {
        if (!ready_ || tracer::tracerBoundaryEcho())
        {
            return std::vector<scalar>();
        }
        DeviceBuffer<scalar> bv;
        deviceBCValue(boundary_, field_, bv);
        return bv.host();
    }
    const std::string&  fieldName() const { return spec_.field; }
    const std::string&  fieldPath() const { return fieldPath_; }
    bool                ready()     const { return ready_; }

private:
    const char* solverWord() const
    {
        if (ps_.asBefore)
        {
            return "PBiCGStab";
        }
        if (ps_.gs)
        {
            return "smoothSolver";
        }
        return ps_.precon ? "DILUPBiCGStab" : "PBiCGStab";
    }

    // Resolve everything BY NAME, once. Returns false while the registry is still incomplete.
    bool initialise()
    {
        solver_ = registry_.lookupObject<DeviceSimpleSolver>("solver");
        fvp_ = registry_.lookupObject<std::vector<FvPatch>>("patches");
        const auto* m = registry_.lookupObject<PrimitiveMesh>("mesh");
        if (!solver_ || !fvp_ || !m)
        {
            return false;
        }

        if (!std::filesystem::exists(fieldPath_))
        {
            noticeIgnored("functions/" + spec_.name,
                          "scalarTransport field '" + spec_.field + "' is not present at " + fieldPath_ +
                          ", so this tracer is NOT solved.");
            failed_ = true;
            return false;
        }

        // grad(<field>) under its own entry where it is not the transport's Gauss linear
        const bool needGrad = spec_.scheme.limited || spec_.scheme.linearUpwind || spec_.scheme.nonOrth;
        const bool ownGrad = needGrad && !tracer::tracerGradGauss() &&
                             (spec_.grad.leastSquares || spec_.grad.cellLimitK > scalar(0));
        if (ownGrad && solver_->hasAMI())
        {
            noticeIgnored("functions/" + spec_.name,
                          "scalarTransport '" + spec_.field + "': grad(" + spec_.field + ") `" + spec_.grad.raw +
                          "` across a cyclicAMI interface is not carried for a tracer, so this tracer is NOT solved.");
            failed_ = true;
            return false;
        }

        const label nC = m->nCells();
        GeometricField<scalar> sf = buildField<scalar>(readField<scalar>(fieldPath_), *fvp_, nC);
        sf.evaluateBoundary();
        field_.copyFrom(sf.internal);
        Dbuf_.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nC), spec_.D));

        const auto* g = registry_.lookupObject<FvGeometry>("geometry");
        if (!g)
        {
            return false;
        }
        boundary_ = buildDeviceBoundary(sf, *fvp_, *g);

        // sEqn.solve(schemesField_)'s controls (solvers/<schemesField>) and sEqn.relax(relaxCoeff)'s factor
        const tracer::TracerSolverControls& sc = spec_.sc;
        ps_.relax = tracer::tracerRelaxCoeffKey() ? spec_.keyRelax : sc.relax;
        ps_.stop = ScalarStopRule{sc.tol, sc.relTol, sc.maxIter, sc.minIter, sc.norm.noNorm()};
        ps_.gs = sc.gs;
        ps_.gsSymmetric = sc.gsSym;
        ps_.nSweeps = sc.nSweeps;
        ps_.asBefore = tracer::tracerSolveTolKey();
        ps_.keyTol = spec_.keyTol;
        ps_.ownGrad = ownGrad;
        ps_.leastSquares = spec_.grad.leastSquares;
        ps_.cellLimitK = spec_.grad.cellLimitK;
        ps_.switchInletOutlet = !tracer::tracerInletOutletStale();
        if (!sc.gs)
        {
            if (sc.preconditioner == "DILU")
            {
                dilu_ = buildDeviceDilu(m->owner(), m->neighbour(), nC);
                ps_.precon = dilu_.valid ? &dilu_ : nullptr;
            }
            // brae's Krylov solve is BiCGStab under DILU or Jacobi (the diagonal preconditioner): converged, any entry
            // agrees with it; stopped by a relTol or maxIter, another method or preconditioner stops elsewhere
            const bool sameMethod = sc.solver == "PBiCGStab";
            const bool samePrecon = ps_.precon || sc.preconditioner == "diagonal";
            if (!sameMethod || !samePrecon)
            {
                noticeApproximated("solvers/" + spec_.schemesField,
                                   "scalarTransport '" + spec_.field + "' asks " + sc.solver + " with preconditioner '" +
                                   sc.preconditioner + "'; brae solves it with BiCGStab under " +
                                   (ps_.precon ? "DILU" : "Jacobi") + ", which stops elsewhere under a relTol or maxIter");
            }
        }

        ready_ = true;
        return true;
    }

    tracer::TracerSpec          spec_;
    std::string                 fieldPath_;
    std::string                 caseDir_;
    const ObjectRegistry&       registry_;

    DeviceSimpleSolver*         solver_ = nullptr;
    const std::vector<FvPatch>* fvp_ = nullptr;
    PassiveScalarSolve          ps_;
    DeviceDilu                  dilu_;
    DeviceBuffer<scalar>        field_;
    int                         writePrecision_ = 6;
    DeviceBuffer<scalar>        Dbuf_;
    DeviceBoundary              boundary_;
    DeviceBuffer<scalar>        old_, old2_, ddt0_;   // fvm::ddt(s) levels, one set per tracer
    bool                        ready_  = false;
    bool                        failed_ = false;   // reported once; do not retry or re-report every step
};

}   // namespace brae
