#pragma once
// cf GPU offload (#4): the device-resident SIMPLE(+kEpsilon) solver as a reusable object. U/p/phi/k/eps/nut
// all live on the GPU between iterations; step() runs one SIMPLE iteration entirely on device:
//   faithful momentum  div(phi,U) - laplacian(nuEff,U) - fvc::div(nuEff*dev2(T(grad U)))   (BiCGStab/comp)
//   AMG-PCG pressure correction + conservative flux + corrector
//   (turbulent) device kEpsilon::correct()  [production -> wall functions -> eps/k -> nut]
// The loop body is the one validated machine-precision vs the CPU oracle in test_gpu_resident_turb. The
// AMG agglomeration is built once (static geometry); the coarse matrix is re-Galerkined each step (rAU
// changes). step() returns the OF residualControl signal (initial residuals of the U and p solves).
//
// nuEff at boundary faces = the adjacent-cell value (this path's convention, consistent with its laplacian
// boundary). The fully-faithful boundary-nut (nutkWallFunction) treatment lives in the host simple_foam.cuh.
#include "cf_types.cuh"
#include "solution_health.cuh"
#include "function1.cuh"
#include "foam_field_reader.cuh"   // FieldData/PatchFieldData: the parsed p0 Function1
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "fvc.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_ldu.cuh"
#include "device_blas.cuh"
#include "thermo_model.cuh"   // hConstHeToT: boundary he -> boundary T for the written field
#include "device_pcg.cuh"
#include "device_dilu.cuh"   // OF DILU preconditioner for the momentum BiCGStab
#include "device_simple.cuh"
#include "solution_directions.cuh"   // polyMesh::solutionD(): which U components OpenFOAM solves
#include "device_boundary.cuh"
#include "mapped_interpolation.cuh"   // a mapped nearestCell sampler's interpolationScheme
#include "thermo_types.cuh"
#include "device_thermo.cuh"
#include "alphat_wall_function.cuh"   // alphat's thermal conditions, the laws rhoCentralFoam's closure runs too
#include "device_energy.cuh"
#include "rho_simple_controls.cuh"
#include "device_cyclic.cuh"
#include "device_ami.cuh"
#include "device_interface.cuh"   // interface<Op>() overloads dispatching to the cyclic/AMI backends
#include "device_kepsilon.cuh"
#include "device_komega_sst.cuh"   // deviceS2/deviceF2/deviceNutSST for the startup validate() correctNut
#include "device_generalized_newtonian.cuh"   // laminar generalizedNewtonian/powerLaw viscosity
#include "device_smagorinsky.cuh"  // deviceSmagorinskyNut for the pure-LES (algebraic sub-grid nut) path
#include "device_coded_bc.cuh"     // NVRTC device-resident coded (runtime-compiled) boundary conditions
#include <memory>                  // ExprPatchBC's shared evaluators
#include "cell_wall_dist.cuh"
#include "cell_max_delta.cuh"      // cellMaxDeltaXYZ -> hmax_ (SA-IDDES filter width, maxDeltaxyz)
#include "device_mrf.cuh"
#include "device_MRF.cuh"   // DeviceMRFZone: OpenFOAM's face classification (MRFZone.C:48-193)
#include "device_divdevreff.cuh"
#include "device_ddt.cuh"          // transient fvm::ddt(U) for the PIMPLE path (no-op in steady SIMPLE)
#include "device_amg.cuh"
#include "device_colour_gauss_seidel.cuh"   // the colour rule's sweep (DeviceCellColouring)
#include "fv_options.cuh"
#include "active_baffle_velocity_cpp.cuh"   // the opening baffles' update (activeBaffles_)
#include "thermal_patch_fields.cuh"   // the thermal conditions on T whose coefficients the energy assembly recomputes
#include "device_fvoptions.cuh"
#include "solver_controls.cuh"
#include "time_controls.cuh"   // CourantNumbers   // NutWall, DeviceSimpleControls, DeviceSimpleResidual (moved out for reuse)
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <vector>
#include <cuda_runtime.h>
#include "forces_device.cuh"   // functionObjects::forces' face integration

namespace brae {

// NutWall, DeviceSimpleControls, DeviceSimpleResidual now live in solver_controls.cuh (included above).

// One solve of a scalarTransport object's equation, as the object sets it up from its TracerSpec
// (common/scalar_transport_fo.cuh, common/scalar_transport_spec.cuh): OpenFOAM's sEqn.relax(relaxCoeff) and
// sEqn.solve(schemesField_) (scalarTransport.C:325-331).
struct PassiveScalarSolve
{
    scalar            relax = 0;             // relaxationFactors/equations/<schemesField>; <= 0: none (fvMatrix.C:1104-1107)
    ScalarStopRule    stop{scalar(1e-6), scalar(0), 1000, 0};   // solvers/<schemesField>: tolerance, relTol, maxIter, minIter
    bool              gs = false;            // smoothSolver
    bool              gsSymmetric = true;    // symGaussSeidel, or GaussSeidel
    int               nSweeps = 1;
    const DeviceDilu* precon = nullptr;      // a Krylov entry's DILU, null: Jacobi
    // BRAE_CONTROL_TRACER_SOLVE_TOL_KEY: the solve as before, the object's `tol`, k's relTol, kUnreadEntryMaxIter, BiCGStab
    // under the turbulence fields' preconditioner and residual cadence
    bool              asBefore = false;
    scalar            keyTol = 1e-6;
    // the execute's first solve rotates the old levels; the nCorr loop's later solves reuse them, as OpenFOAM's
    // s.oldTime() is stored once in a time index
    bool              advanceOld = true;
    // grad(<field>) under its gradSchemes entry for the limiter and the corrected laplacian, when it is not the
    // transport's own Gauss linear
    bool              ownGrad = false;
    bool              leastSquares = false;
    scalar            cellLimitK = 0;
    // inletOutlet / outletInlet faces switched on this flux's sign before the solve, as OpenFOAM's updateCoeffs does at
    // the assembly; false: BRAE_CONTROL_TRACER_INLETOUTLET_STALE, the construction-time seed, as before
    bool              switchInletOutlet = true;
};

namespace radiation
{
class DeviceP1;
struct P1Model;
}

// What the solver's build decides which buffers to hold on, told by the driver before it builds the solver. A solver built
// untold holds every one a moving mesh or a coded condition reads.
struct SimpleSolverCase
{
    bool told = false;
    // pimpleStep, not step
    bool transient = false;
    // a mesh that moves or a cyclicACMI whose scale changes in time: the geometry refresh writes the boundary arrays
    bool moving = false;
    // a coded or expression condition on a field the solver carries, whose kernel reads the boundary face centres
    bool coded = false;
};

inline SimpleSolverCase& simpleSolverCase()
{
    static SimpleSolverCase c;
    return c;
}

class DeviceSimpleSolver
{
public:
    DeviceSimpleSolver(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const GeometricField<scalar>& p,
        const SurfaceScalarField& phi,
        const DeviceSimpleControls& ctl,
        const GeometricField<scalar>* k = nullptr,
        const GeometricField<scalar>* eps = nullptr,
        const GeometricField<scalar>* nut = nullptr,
        const GeometricField<scalar>* ReThetat = nullptr,
        const GeometricField<scalar>* gammaInt = nullptr,
        // Whether `phi` came off disk. On a coupled patch that decides whether its boundary values are
        // the previous run's CONSERVATIVE interface flux or an un-coupled placeholder.
        bool                          phiWasRead = false);

    // Releases every long-lived device buffer this solver owns back to the pool, where the next solver
    // can be handed the same addresses. Any CUDA graph captured against them is then stale, and the
    // pointer keys those caches use cannot tell -- so bump the generation they also check.
    ~DeviceSimpleSolver();

    // OF turbulence-model load sequence, ported byte-for-byte (do NOT skip, this is why OF never blows up on a
    // case cf does): (1) the model ctor bounds the read fields  [kEpsilon.C:105-106 bound(k_,kMin_); bound(epsilon_,...);
    // kOmegaSSTBase.C:200-201 bound(k_,kMin_); bound(omega_,omegaMin_)]  and (2) simpleFoam.C:92 turbulence->validate()
    // -> eddyViscosity::validate() -> correctNut(), recomputing the INTERNAL nut from the bounded k/(omega|eps) BEFORE
    // iter 1. Without (2) the FIRST momentum predictor runs with nut straight from 0/nut, which is `uniform 0` in
    // motorBike AND pitzDaily, i.e. fully laminar; harmless on attached flows but the seed of divergence on high-Re
    // skewed meshes. kMin_/epsilonMin_/omegaMin_ default to SMALL (= 1e-15), matching the floors used in correct().
    void validateTurbulence();
    // The names on the `Solving for U?` lines: what the momentum solve RUNS, from the conditions it branches
    // on -- the colour rule, OpenFOAM's sweep, or BiCGStab (an interface mesh's, or a Krylov entry's, with
    // the DILU it was handed when it was). The label said `Jacobi-BiCGStab` under an honoured DILU, and
    // `smoothSolver[...]` on a cyclic mesh, where the sweep is not run.
    std::string momentumSolverName() const;
    bool colourTurbulence() const { return colourTurb_; }
    // THE COLOUR RULE: whether U and the transported turbulence fields are swept in colour order on the GPU
    // (colourU_, colourTurb_), the colouring they share, and the one true line per field (the .cu has why).
    void decideColourRule(const PrimitiveMesh& m);
    // E7: re-run OF's validate() ONCE the thermo exists, which is where OF does it.
    //
    // OF constructs the thermo, THEN the turbulence model, THEN calls validate() -> correctNut(). brae
    // constructs the solver (validate included) before the compressible driver has seeded the thermo, so
    // its startup correctNut saw a boundary velocity built from a PLACEHOLDER density: a
    // flowRateInletVelocity patch falls back to `rhoInlet` until a real rho exists, and on rhoTI that is
    // 1.0 against a true 1.161, giving an inlet U of 58.85 m/s instead of 50.69 against a uniform internal
    // 50. The resulting du/dx = 354 makes sqrt(S2) = 500.6 and trips the SST Bradshaw limiter, so
    // nut/(k/omega) came out 0.2477 where OF has 1 -- predicted to six decimals by that arithmetic before
    // any code changed. Invisible with `turbulence on` (the next iteration overwrites the seed), and the
    // answer with `turbulence off`.
    //
    // rhoBndSeed, when given, is the BOUNDARY half of a `rho` field read off disk. OF's createFields.H
    // builds rho with IOobject::READ_IF_PRESENT, so a restart resumes the STORED density rather than
    // recomputing thermo.rho(); the stored one carries rho.relax()'s history and is NOT reproducible
    // from p and T. Pass nullptr (or a wrong-sized vector) for OF's fresh-start fallback, thermo.rho().
    void revalidateAfterThermo(const std::vector<scalar>* rhoBndSeed = nullptr);
    // PIMPLE-foundation composable phase: turbulence transport (k/eps/omega/nuTilda -> nut). Uses only members,
    // so SIMPLE's step() and a future PIMPLE outer loop both call it (once per outer corrector) unchanged.
    // releaseGradUMemo: the model may hand the shared grad(U) memo back once it has read it (Spalart-Allmaras); only
    // step() asks, which drops the memo after turbulence anyway. pimpleStep and rhoSimpleStep keep it.
    void correctTurbulence(bool releaseGradUMemo = false);
    void boundaryNuEff(const DeviceBuffer<scalar>& nuEff, DeviceBuffer<scalar>& nuEffBnd);
    void nonWallNutPatches(DeviceBuffer<scalar>& nutBnd, bool calculatedDone);
    void sstCalculatedNut(DeviceBuffer<scalar>& nutBnd);
    void realizableCalculatedNut(DeviceBuffer<scalar>& nutBnd);
    void refreshNutBoundary();
    // epsilonWallFunction's own coefficients onto wall_ (fillEpsilonWallCoeffs), after every wall-data build
    void applyEpsilonWallCoeffs();
    // nut's patch values as turbulence->validate() leaves them, before the time loop and so before the first move: the
    // update points entered first, so that an inletOutlet k|epsilon|omega|nuTilda face reads its stored value, as validate()
    // and the first assembly do (enterOpenFoamUpdatePoints), then refreshNutBoundary. pimpleFoam's driver only.
    void validateNutBoundary();
    // totalPressure's updateCoeffs: p0(t), then p_b = p0 - 0.5 neg(phi_b)|U_b|^2 from U's patch values and
    // the flux as they stand at the call. See pimpleStep for where each driver calls it.
    void updateTotalPressure();
    // uniformDensityHydrostaticPressure's updateCoeffs on p (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142):
    // its formula into the refValue of its faces, at every point OpenFOAM updates p's patches
    void updateHydrostaticP();
    void updateNormalRamps();
    void updateFixedMean();
    // timeVaryingMappedFixedValue with a `value`: the device boundary carries the file's value until the field's first
    // update, where OpenFOAM's first updateCoeffs maps it; this hands the mapped values over there (U 0, p 1, the k slot
    // 2, the epsilon|omega slot 3) -- once
    void applyMappedStart(int field);
    // uniformFixedGradient and uniformMixed with a `value` (fvPatchField::startHeldToEvaluate), on U (0) and p (1): the
    // device boundary returns the file's value on their faces until the field's first evaluate, with their coefficients
    // zero until the first update. holdStartUpdate hands the coefficients back at that update (applyMappedStart's point),
    // releaseHeldStart lets the faces evaluate from the cells at the evaluate -- once each
    void holdStartUpdate(int field);
    void releaseHeldStart(int field);
    // ...and p's first prevIter, which OpenFOAM's first storePrevIter makes by copying p, whose held patches evaluate in the
    // copy while p keeps the file's value: prev's held faces set to that evaluate -- once
    void heldStartPrevIter(DeviceBuffer<scalar>& prev);
    // PIMPLE-foundation composable phase 1: the momentum predictor -- assemble div(phi,U) - laplacian(nuEff,U)
    // - fvc::div(nuEff dev2(grad U)^T) + fvOptions/MRF/limiters + body force, relax, and solve each U component
    // (BiCGStab/GaussSeidel). Fills Uk_ + the shared members mDiagR/mUp/mLo/iC/bCb/relaxSrc (the relaxed matrix
    // + boundary coeffs + relaxed source) that correctPressureVelocity() reads. res gets the U-solve residuals.
    void solveMomentumPredictor(DeviceSimpleResidual& res);
    // PIMPLE-foundation composable phase: pressure-velocity coupling (SIMPLE/SIMPLEC corrector). Reads the
    // predictor outputs (member relaxed matrix + boundary coeffs + source), forms rAU/HbyA, solves the pressure
    // correction (with non-orth passes) and corrects U + the conservative face flux. res gets the p residuals.
    // releaseMomentumMatrix: mUp/mLo and relaxSrc go back to the pool once HbyA's flux is taken (H() and SIMPLEC's row
    // sum were their last readers). Only step() asks; pimpleStep's next pressure corrector re-reads them in H().
    void correctPressureVelocity(
        DeviceSimpleResidual& res,
        bool releaseMomentumMatrix = false);
    // constrainPressure (constrainPressure.C:37-78) on every fixedFluxPressure face of p: the gradient becomes
    // (phiHbyA_b - rho_b (Sf_b & U_b)) / (magSf_b den_b), rho_b one (the incompressible overload) or the registered rho's
    // patch value, den_b rAtU_b or rho_b rAtU_b. A no-op without such a face.
    void constrainPressureGradients(
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& phiHb,
        const DeviceBuffer<scalar>& rAtU);

    // Moves every boundary update to OpenFOAM's point for the steps that take them (ofUpdatePoints_), seeding the
    // inletOutlet faces' stored values once.
    void enterOpenFoamUpdatePoints();

    DeviceSimpleResidual step();

    // --- Transient (PIMPLE) interface -- reuses the three composable phases above under an outer/inner-corrector loop,
    // with the implicit fvm::ddt(U) folded into solveMomentumPredictor. setDdtScheme() switches this solver from steady
    // (SIMPLE, the default) to transient; the steady step() path is completely unaffected (ddt stays a no-op).
    // The steady step's TURBULENCE time derivative. OpenFOAM's turbulence models construct fvm::ddt(alpha, rho, k) and
    // fvm::ddt(alpha, rho, epsilon|omega) (nuTilda, the transition scalars) whatever the solver (kEpsilon.C:254, 275,
    // kOmegaSSTBase.C:572, 602, SpalartAllmarasBase.C:468), so a steady case whose ddtSchemes default is Euler solves each
    // of them with (psi - psi.oldTime())/deltaT, deltaT the solver's own time step: incompressible/simpleFoam/squareBend
    // and lumpedPointMotion's steady cases ship it. simpleFoam's UEqn has no ddt, so the momentum assembly takes none and
    // ddtScheme_ stays steadyState. step() takes the old level at the start of the iteration (Time::operator++).
    void setSteadyTurbulenceDdt(DdtScheme s, scalar deltaT)
    {
        steadyTurbDdt_ = s;
        steadyTurbDeltaT_ = deltaT;
    }
    // Set and not switched off by the control: BRAE_CONTROL_STEADY_TURBULENCE_DDT_IGNORED=1 drops the term, as before.
    bool steadyTurbulenceDdtActive() const
    {
        static const bool ignored = std::getenv("BRAE_CONTROL_STEADY_TURBULENCE_DDT_IGNORED") != nullptr;
        return steadyTurbDdt_ != DdtScheme::steadyState && steadyTurbDeltaT_ > scalar(0) && !ignored;
    }

    void setDdtScheme(DdtScheme s, scalar ocCoeff = scalar(1))
    {
        ddtScheme_ = s;
        ocCoeff_   = ocCoeff;
        if (s == DdtScheme::CrankNicolson)   // allocate + zero each transported variable's stored old ddt (ddt0)
        {
            const std::vector<scalar> z(nC_, scalar(0));
            for (int k = 0; k < 3; ++k) Uddt0_[k].copyFrom(z);
            if (ctl_.turbulent && !ctl_.les)
            {
                kddt0_.copyFrom(z);
                if (!ctl_.sa) e2ddt0_.copyFrom(z);
                if (ctl_.lm) { ReThetatddt0_.copyFrom(z); gammaIntddt0_.copyFrom(z); }
            }
        }
    }
    // Advance one time level: store U.oldTime()[.oldTime()] + roll deltaT -> deltaT0 (OF runTime++ / GeometricField::oldTime).
    // Move the mesh for one time step -- OF pimpleFoam.C:139-160, in OF's order:
    //     mesh.controlledUpdate();          move points, recompute geometry
    //     if (mesh.changing()) { ... fvc::makeRelative(phi, U); }
    // The mesh moves BEFORE the equations, and phi is made relative immediately after, so the
    // convective term never sees an absolute flux on a moving mesh.
    //
    // Every input is already verified independently: the transform (rigid invariants), the geometry
    // refresh (bit-identical to a rebuild, addressing preserved), meshPhi (SCL to 1e-20) and
    // makeRelative (relative flux vanishes, mutation-proven). This only composes them.
    //
    // Returns the per-face meshPhi so the caller can build movingWallVelocity from it.
    std::vector<scalar> moveMesh(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const std::vector<vector>& oldPoints,
        const std::vector<vector>& newPoints,
        scalar deltaT);

    // A time step that does not update a moving mesh (dynamicMeshDict updateInterval): mesh.phi() is zero there --
    // fvMesh::phi() sets it to zero the first time it is asked for in a time index that has not moved the mesh
    // (fvMeshGeometry.C:426-431) -- so the flux is made relative to nothing. The old volumes stay the last move's
    // (storeOldVol runs in movePoints only, fvMesh.C:164-203), as Vold_ does here.
    void zeroMeshPhi(label nFaces, scalar deltaT)
    {
        ageMeshPhi(deltaT, false);
        meshPhi_.assign(static_cast<std::size_t>(nFaces), scalar(0));
        meshPhiValid_ = true;
    }

    // fvc::meshPhi(U), the mesh flux the ddt scheme makes a flux relative with and movingWallVelocity takes its normal
    // velocity from (movingWallVelocityFvPatchVectorField.C Uwall). Euler's is mesh.phi(); backward's is
    // (1 + c)*mesh.phi() - c*mesh.phi().oldTime(), c = dt/(dt + dt0) (backwardDdtScheme.C meshPhi, dt0 GREAT while the time
    // index is under 2). brae took mesh.phi() under every scheme. CONTROL BRAE_CONTROL_BACKWARD_MESH_PHI_RAW=1: mesh.phi(), as
    // before. Per mesh face, internal then boundary, as meshPhi_. CrankNicolson's carries a DDt0Field of its own (see the
    // definition), evaluated by the first call of a time index.
    std::vector<scalar> schemeMeshPhi() const;
    // CrankNicolson's meshPhiCN_0, AUTO_WRITE from its creation (CrankNicolsonDdtScheme::ddt0_): whether it exists, its values
    // per mesh face, and a restart's read of it (startTimeIndex -2, evaluated at the first restarted step)
    bool cnMeshPhi0Created() const { return cnMeshPhi0Start_ != -1; }
    const std::vector<scalar>& cnMeshPhi0() const { return cnMeshPhi0_; }
    void setCnMeshPhi0Read(const std::vector<scalar>& v, long startIndex)
    {
        cnMeshPhi0_ = v;
        cnMeshPhi0Start_ = -2;
        cnMeshPhi0Index_ = startIndex;
    }

    // A mesh flux read from a start's meshPhi (fvMesh.C:329-350): the mesh is moving, and the flux is the old level the first
    // step's ages (meshPhi_0 is made from it, GeometricField::oldTime)
    void setMeshPhiRead(const std::vector<scalar>& mp)
    {
        meshPhi_ = mp;
        meshPhiValid_ = true;
        meshPhiIndex_ = timeIndex_;
        meshPhiHasOld_ = false;   // read without an old level: the constructor asks for none
    }

    // V0 read from a start (fvMesh.C:306-325): the old volumes, and V00 made from them ((void)V00() there, fvMeshGeometry.C)
    void setOldVolumesRead(const std::vector<scalar>& V0);
    // V0 as OpenFOAM writes it: AUTO_WRITE once V00 has been asked for (fvMeshGeometry.C V00()), which backward's fvmDdt does on
    // a moving mesh; empty otherwise
    std::vector<scalar> oldVolumesForWrite() const;

    // fvc::makeRelative(phi, U) -- subtract mesh.phi() from every stored flux, INCLUDING the coupled
    // patches (cyc_/ami_.phi), which brae never reached. Called at the end of each pressure corrector,
    // where OF's pEqn.H calls it; a no-op until moveMesh has supplied a meshPhi. See the definition.
    void makeFluxRelative(const std::vector<FvPatch>& fvp, label nInternalFaces);
    // fvc::correctUf(Uf, U, phi) -- rebuild the face velocity from the current U and the ABSOLUTE flux.
    // Called at the end of each pressure corrector, before makeFluxRelative, exactly as pEqn.H does.
    void correctUf();
    // meanVelocityForce::correct(U) with rA = 1/A of the momentum matrix (device_simple_foam.cu)
    void mvfCorrect(const DeviceBuffer<scalar>& rAU);
    // OF createUfIfPresent.H: the face velocity exists only on a dynamic mesh, and is constructed as
    // fvc::interpolate(U) at case setup -- BEFORE any motion, which is why the driver calls this once
    // before the time loop rather than letting the first mesh move trigger it. No mesh motion, no Uf,
    // and fvc::ddtCorr falls back to its phi.oldTime() form exactly as OF's does.
    void enableUf();
    // A RESTART'S Uf: the face velocity read from the start time (OF createUfIfPresent.H, READ_IF_PRESENT), in place of
    // enableUf's interpolation, and its old level a copy of it -- OF's Uf.oldTime(), created as a copy of the field as it
    // stands on its first call, as the continuous run's is the step before's Uf. Call after enableUf. `Uf` is laid out as
    // the mesh's surface fields are (internal faces, then each patch's faces); an `empty` patch carries none.
    // oldLevel: Uf_0 instead, read beside Uf by readOldTimeIfPresent (GeometricField's read constructor): the old level the
    // first restarted step ages into the old-old one, as U_0 is. Call after the Uf it belongs to.
    void setFaceVelocity(
        const SurfaceVectorField& Uf,
        const std::vector<FvPatch>& fvp,
        bool oldLevel = false);
    // ...and the two as OpenFOAM writes them at a write time: Uf, and mesh.phi() from the last move. Empty when the mesh
    // has not moved (no Uf, no meshPhi).
    SurfaceVectorField faceVelocity(const std::vector<FvPatch>& fvp, bool oldLevel = false) const;
    // Uf_0 is written once it has an old level of its own (GeometricField::storeOldTime hands it Uf's writeOpt): under
    // backward, whose fvc::ddtCorr asks for Uf.oldTime().oldTime(), from the second step, or the first after a restart that
    // read Uf_0
    bool faceVelocityOldWritten() const
    {
        if (ufActive_ && ddtScheme_ == DdtScheme::CrankNicolson)
        {
            // CrankNicolson's fvcDdtUfCorr asks for Uf.oldTime().oldTime() from its first evaluation (or Uf_0 was read)
            return cnUfOldReadKept() || (cnUfOld2At_ >= 0 && timeIndex_ > cnUfOld2At_);
        }
        return ufActive_ && ddtScheme_ == DdtScheme::backward && ufAgeCount_ >= 2;
    }
    // U_0, phi_0 and the transported turbulence fields' _0 under backward, as OpenFOAM writes them: an old level is created
    // NO_WRITE (GeometricField::oldTime) and takes its field's writeOpt at a storeOldTime once it has an old level of its own
    // (GeometricField.C storeOldTime). backward's fvm::ddt reads vf.oldTime() before vf.oldTime().oldTime() (its source), so
    // the first step's storeOldTime runs before U_0_0 exists: from the run's second step, or from the start when the restart
    // read U_0 (readOldTimeIfPresent makes it AUTO_WRITE). brae wrote them from the first step: OpenFOAM restarted from brae's
    // first write of movingCone then took two old levels where its own write gives one, 1.1e+01 from its own restart at the
    // next step (Arrhenius 6201123). CONTROL BRAE_CONTROL_OLD_LEVEL_WRITE_FIRST_STEP=1: from the first step, as before.
    // CrankNicolson's fvm::ddt asks for vf.oldTime().oldTime() first (CrankNicolsonDdtScheme.C:861), so U_0_0 exists at the
    // first step's storeOldTime and they are written from the first step: OpenFOAM's first write of pimpleFoam/RAS/pitzDaily
    // holds U_0, k_0 and epsilon_0. Written from the second step, OpenFOAM restarted from brae's first write was 1.3e+00 off its
    // own restart (Arrhenius 6203288). CONTROL BRAE_CONTROL_CN_OLD_LEVEL_WRITE_SECOND_STEP=1: from the second step.
    // Uf_0 read and kept as the old-old level's source. MEASURED on movingCone under CrankNicolson 0.9, the mesh updated every
    // second step, restarted from OpenFOAM's step 3: the read was recorded only under a scheme the driver had not yet named,
    // so the first restarted step made Uf's old-old level a copy of the old where OpenFOAM's is Uf_0 as read,
    // ddtCorrDdt0(Uf) 5.0e-01 and U 3.1e-01 off OpenFOAM's restart there, and Uf_0 not written (Arrhenius 6203481).
    // CONTROL BRAE_CONTROL_CN_RESTART_UF_OLD2_COPY=1: as before.
    bool cnUfOldReadKept() const
    {
        static const bool asBefore = std::getenv("BRAE_CONTROL_CN_RESTART_UF_OLD2_COPY") != nullptr;
        return ufOldRead_ && !asBefore;
    }
    bool oldLevelsWritten() const
    {
        static const bool firstStep = std::getenv("BRAE_CONTROL_OLD_LEVEL_WRITE_FIRST_STEP") != nullptr;
        static const bool cnSecondStep = std::getenv("BRAE_CONTROL_CN_OLD_LEVEL_WRITE_SECOND_STEP") != nullptr;
        if (ddtScheme_ == DdtScheme::CrankNicolson)
        {
            return !cnSecondStep || uAgeCount_ >= 2;
        }
        return ddtScheme_ != DdtScheme::backward || firstStep || uAgeCount_ >= 2;
    }
    SurfaceScalarField meshPhiField(const std::vector<FvPatch>& fvp) const;
    // OF CorrectPhi (finiteVolume/cfdTools/general/CorrectPhi) + the pimpleFoam.C lines that wrap it.
    // Call after the mesh has moved and U's boundary has been refreshed, before the momentum predictor.
    // Returns the initial continuity residual of the pcorr solve (div(phi) before the projection).
    scalar correctPhi(const std::vector<FvPatch>& fvp, int nNonOrth);
    // How many times the turbulence transport was advanced, and how many outer correctors ran, since
    // the last reset. The PIMPLE contract is a statement about CADENCE -- turbulence once per time step
    // by default, outer loop possibly cut short by residualControl -- and a cadence cannot be asserted
    // from a converged field. Counting is the only way to test it.
    long turbCorrections()  const { return turbCorrections_; }
    long outerIterations()  const { return outerIterations_; }
    // inside pimpleStep's moveMesh callback: whether this move runs on PIMPLE's last outer corrector, the mesh's
    // finalIteration flag, on which the motion's solve takes its Final solver entry
    bool motionFinalIteration() const { return motionFinalIteration_; }
    void resetLoopCounters() { turbCorrections_ = 0; outerIterations_ = 0; }
    // The momentum components OpenFOAM SOLVES on this mesh, from the EMPTY patches alone
    // (polyMesh::calcDirections, polyMesh.C:75-118). The driver reads it to print OpenFOAM's lines and
    // no others, and to take its residualControl max over the same components OpenFOAM's cmptMax sees.
    const SolutionDirections& solutionD() const { return sd_; }
private:
    long turbCorrections_ = 0, outerIterations_ = 0;
    // Built once in the constructor, where the patch list is: a DeviceMesh cannot recover a patch type,
    // and polyMesh::calcDirections needs the EMPTY patches' face areas.
    SolutionDirections sd_;
    // PIMPLE residualControl (pimpleControl::criteriaSatisfied, pimpleControl.C:61-126). The time step's solves as
    // OpenFOAM's solverPerformanceDict holds them for maxResidual (solutionControl.C:216-239): one entry a field, in the
    // order of the fields' first solves (meshStateTemplates.C:33-58 empties the dictionary at the step's first solve and
    // appends every solve after it), each with its first and its last solve's initial residual. The last solve's final
    // residual is read by the control BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL alone.
    struct OuterSolve
    {
        std::string field;
        scalar first = 0;
        scalar last = 0;
        scalar lastFinal = 0;
    };
    std::vector<OuterSolve> outerSolves_;
    // fieldData::initialResidual of each residualControl entry, in the entries' order (solutionControl.H:57-63): 0 from
    // read() (solutionControl.C:82) until the second outer corrector stores it, and kept from one step to the next
    std::vector<scalar> outerInitialResidual_;
    bool outerConverged_ = false;
    bool motionFinalIteration_ = false;
    bool outerControlChecked_ = false;
    int outerPass_ = 0;   // the outer corrector running, from 0 (pimpleStep)
    void recordOuterSolve(
        const std::string& field,
        scalar initial,
        scalar final);
    void checkOuterResidualControl(bool meshMoves);
    bool outerCriteriaSatisfied(
        int corr,
        int nOuter);
public:
    // phi +/- mesh.phi() applied to one set of flux buffers (internal, boundary, cyclic, AMI).
    // sign -1 = fvc::makeRelative, +1 = fvc::makeAbsolute.
    void applyMeshPhi(const std::vector<FvPatch>& fvp, const std::vector<scalar>& mp, scalar sign,
                      DeviceBuffer<scalar>& fInt, DeviceBuffer<scalar>& fBnd,
                      DeviceBuffer<scalar>& fCyc, DeviceBuffer<scalar>& fAmi);

    // fvSolution PIMPLE/ddtCorr. OF defaults it to true and pimpleFoam's pEqn.H guards the whole
    // fvc::ddtCorr term with it, so it is the switch that makes brae's answer comparable to a run with
    // the correction deliberately turned off.
    void setDdtCorr(bool on) { ddtCorr_ = on; }

    // runTime.timeIndex() of the step about to run: uniform/time's index at the start plus the steps taken. backward's
    // fvc::ddtCorr on a step without a second old level takes Euler's form only while it is below 2
    // (backwardDdtScheme.C:62-71), so that branch refuses to run without it.
    void setTimeIndex(long index) { timeIndex_ = index; }

    // the radiation fvOption's P1 model (radiation.C:76-87): its correct() at this iteration's EEqn, after the thermal
    // conditions' updateCoeffs, and its -Sh in the EEqn before the relaxation. Built here on the device mesh from the
    // host model readP1Model left (G's file for its patch types). rhoSimpleStep only.
    void enableRadiation(
        const radiation::P1Model& host,
        const FieldData<scalar>& Gfd,
        const PrimitiveMesh& m,
        const std::vector<FvPatch>& patches);
    const radiation::DeviceP1* radiationModel() const { return radiation_.get(); }
    // runTime.timeIndex() of the iteration, which radiationModel::correct's solverFreq counts (radiationModel.C:235)
    void setRadiationTimeIndex(long index) { radiationTimeIndex_ = index; }

    // Maxwell: hand over the six components of the sigma field the driver read from 0/sigma (as six
    // scalar fields, which is how they are solved). Must be called before the first step when
    // `laminar { model Maxwell; }` is selected; the solver refuses to run the model without it.
    void setMaxwellSigma(const std::vector<GeometricField<scalar>>& sigma, const std::vector<FvPatch>& fvp,
                         const FvGeometry& g);
    // ...and read it back for writing (six components, cell values).
    std::vector<std::vector<scalar>> maxwellSigma() const
    {
        std::vector<std::vector<scalar>> out;
        for (int k = 0; k < 6; ++k) out.push_back(sig_[k].host());
        return out;
    }
    // The viscoelastic stress transport, OF Maxwell::correct(). Called from correctTurbulence().
    void correctMaxwell();

    // Overwrite one U patch's refValue -- the device half of movingWallVelocity's updateCoeffs.
    // OF does `vectorField::operator=(Uwall())` on the patch field; this is the same assignment, on the
    // buffers the momentum assembly reads.
    void setPatchVelocity(label patchi, const std::vector<vector>& Uw);

    // Rebuild the wall-function geometry from the CURRENT mesh. Everything in DeviceWallData is a
    // function of the geometry -- the near-wall distance, the face deltaCoeffs, and (the reason this
    // exists) the cyclicACMI area fractions that decide which non-overlap faces count as wall at all.
    // A sliding ACMI re-splits those areas every step, so a set built once at construction is stale
    // from the second step on. Call after the mesh has moved AND after any movingWallVelocity patch has
    // been assigned, since the wall velocities are read back out of the device boundary.
    void refreshWallData(const PrimitiveMesh& m, const FvGeometry& g, const std::vector<FvPatch>& fvp);
    // The wall distance on the moved mesh, as OpenFOAM's wallDist::movePoints (device_simple_foam.cu, refreshWallDistance)
    void refreshWallDistance(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp);
    // The LES width and vanDriest's wall distance on the moved mesh (device_simple_foam.cu, refreshLesGeometry)
    void refreshLesGeometry(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp);
    // DEShybrid's width on a moving mesh, held from one turbulence correction to the next (device_simple_foam.cu,
    // holdDesHybridWidth). The driver calls it once, before the time loop, when the mesh moves.
    void holdDesHybridWidth();
    // Read-only view of that data, so a test can assert the refresh actually happened.
    const DeviceWallData& wallData() const { return wall_; }
    // Read-only view of the pressure boundary, so a test can check a per-step BC's contract (fixedMean's
    // area-weighted mean) against the values the solver actually imposed.
    const DeviceBoundary& pressureBoundary() const { return dbP_; }

    void advanceTime(scalar deltaT);
    // One PIMPLE time step: advanceTime, then nOuterCorrectors x { momentum predictor (ddt folded in); nCorrectors x
    // pressure-velocity correction; turbulence }, then continuity errors. Returns the outer-loop residual signal.
    // `moveMesh` is the mesh-update callback, invoked from INSIDE the outer loop at OpenFOAM's own
    // condition: `pimple.firstIter() || moveMeshOuterCorrectors` (pimpleFoam.C:140). It receives the
    // 0-based outer-iteration index. Passing nullptr leaves the loop static, which is every non-moving
    // case and every other solver that shares this method.
    //
    // The mesh update HAS to live inside the loop to be faithful. With moveMeshOuterCorrectors true the
    // mesh moves before every outer corrector, so the momentum and pressure equations of iteration 2
    // are assembled on different geometry than iteration 1 -- an outer loop that also converges the
    // mesh position. Hoisting it into the driver, as brae did, makes that flag unimplementable.
    DeviceSimpleResidual pimpleStep(scalar deltaT, int nOuterCorrectors, int nCorrectors,
                                    const std::function<void(int)>& moveMesh = nullptr);

    // Steady COMPRESSIBLE step (rhoSimpleFoam). Composes the same three phases as simpleStep/pimpleStep
    // with the energy equation and the thermo update inserted, in OF's rhoSimpleFoam.C order:
    //
    //     UEqn -> EEqn -> pEqn -> thermo.correct() -> rho.relax() -> turbulence
    //
    // EEqn sits between momentum and pressure because the pressure equation needs the density the NEW
    // temperature implies, not the previous one. Requires setCompressible() first.
    DeviceSimpleResidual rhoSimpleStep();

    // The compressible state, so the driver can seed T/he before the loop and read T back after it.
    // The solver owns the buffers (they are sized against its mesh); the driver owns what goes in them.
    DeviceThermo& thermo() { return th_; }
    const DeviceThermo& thermo() const { return th_; }

    // Switch the solver into compressible mode. dbHe is the enthalpy boundary (built from the case's 0/T
    // via deviceEnergyBoundaryFromT); th is allocated and seeded by the caller so the driver owns field
    // construction, exactly as it already owns U/p.
    // Per-boundary-face Prt from 0/alphat: alphatWallFunction patches carry their own (OF default 0.85),
    // every other face uses the turbulence model's (OF default 1.0). Optional -- absent, the model's is used.
    // OF functionObjects::scalarTransport (scalarTransport.C). Solves ONE passive scalar on the
    // device against the flux this solver already holds:
    //
    //     fvm::div(phi, s) - fvm::laplacian(D, s) == 0        (steady; ddt drops out)
    //
    // PASSIVE means passive: nothing here writes back into U, p, T, rho or the turbulence, so a case
    // that carries a tracer solves identically with and without it. That is also why it is safe to run
    // from a functionObject rather than from inside the SIMPLE loop proper.
    //
    // Reuses deviceSolveScalarTransport -- the same routine k, epsilon, omega and the energy already go
    // through -- so the tracer gets the case's own div/laplacian schemes rather than a private
    // discretisation. boundPositive is FALSE: OF's scalarTransport does not bound, and a tracer is not a
    // positive-definite turbulence quantity.
    // Returns the solve's performance, taken off the turbulence report store, where it does not belong.
    DeviceSolverPerf solvePassiveScalar(
        DeviceBuffer<scalar>& field,
        DeviceBoundary& db,         // its inletOutlet faces are switched here
        const char* fieldName,
        const DeviceBuffer<scalar>& D,   // built ONCE by the caller; a per-step H2D fill would be waste
        const PassiveScalarSolve& ps,
        // The FIELD'S OWN convection scheme, from the case's div(phi,<field>) entry
        // (OF scalarTransport.C:249). Borrowing the momentum's flags instead ran a tracer through an
        // unbounded central scheme and reached 5.59 against a bound of 1.0.
        bool   schemeBounded,
        bool   schemeLimited,
        bool   schemeLinearUpwind,
        scalar schemeTwoByk,
        bool   schemeNonOrth,   // from laplacian(D<field>,<field>), not the solver's global setting
        // TRANSIENT support. OF's scalarTransport carries fvm::ddt(s), which needs the field's own old
        // time levels. Pass them and this builds the ddt from the SOLVER's own scheme and deltaT (there
        // is exactly one time scheme in a case, and it is not the functionObject's to choose) and
        // advances them here, mirroring advanceTime(). Omit them and the term drops out, which is
        // correct for a steady solver and WRONG for a transient one -- so a transient caller must pass
        // them or not register scalarTransport at all.
        DeviceBuffer<scalar>* old  = nullptr,
        DeviceBuffer<scalar>* old2 = nullptr,
        DeviceBuffer<scalar>* ddt0 = nullptr);

    // a cyclicAMI interface: the tracer's own grad(<field>) has no gradient across one (deviceGradOf carries a cyclic)
    bool hasAMI() const { return hasAMI_; }
    void setAlphatPrt(const std::vector<scalar>& prtFace);
    // alphat's thermal conditions per boundary face, in prtFace's order: the kind (alphatThermalJayatilleke for
    // compressible::alphatJayatillekeWallFunction, alphatThermalConvective for convectiveHeatTransfer, alphatThermalNone
    // elsewhere), Jayatilleke's coefficients, convectiveHeatTransfer's L, and alphat's patch values as read, which both
    // laws lag at validate(). See updateAlphatThermal
    void setAlphatThermal(
        const std::vector<label>& kind,
        const std::vector<AlphatJayatillekeCase>& jay,
        const std::vector<scalar>& convL,
        const std::vector<scalar>& alphatRead);
    // Energy linear solver from fvSolution solvers.(h|e). Was hardcoded tol=1e-10, relTol=0, BiCGStab.
    void setEnergySolver(scalar tol, scalar relTol, bool useGS, const SolverNorm& norm = SolverNorm{})
    { eTol_ = tol; eRelTol_ = relTol; eUseGS_ = useGS; eNorm_ = norm; }
    void setCompressible(
        const ThermoCoeffs& tc,
        const RhoSimpleControls& rc,
        DeviceBoundary dbHe);
    // T's uniformFixedGradient and uniformMixed patches with a `value` (fvPatchField::keepsFileValue): the energy boundary
    // returns he of the file's T on those faces (heHeld, per face of idx, the device boundary's layout) until the first
    // energy solve, so T_b, rho_b and the turbulence's alphat_b start from it. After setCompressible, before
    // revalidateAfterThermo
    void holdEnergyStart(
        const std::vector<label>& idx,
        const std::vector<scalar>& heHeld);
    // the held faces' ioFresh: 1 holds he there, 0 evaluates it
    void setHeldEnergyFresh(label fresh);

    // Enable an MRF rotating zone: builds the device frame data + makes the resident flux RELATIVE (so the
    // momentum/pressure are solved in the rotating frame). Call once after construction, before stepping.
    void setMRF(
        const MRFZone& z,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<std::string>& nonRotating = {});
    // MRFZoneList on cpu::MRF::buildZone's zones: DDt (UEqn.H:8), makeRelative (pEqn.H:5) and the frame velocity before
    // each momentum assembly (UEqn.H:3). phi is left as createPhi made it
    void setMRFZones(
        const std::vector<cpu::MRF::Zone>& zones,
        const PrimitiveMesh& m,
        const FvGeometry& g);

    // Enable fvOptions (system/fvOptions). Empty data -> every hook below stays a no-op (bit-identical to no file),
    // exactly like fv::options::New on a case without the dict. Copies the precomputed per-cell source terms to the
    // device. Call once after construction. The momentum source feeds relaxSrc (so it reaches BOTH the predictor and
    // H()/HbyA, like the body force / OF UEqn.H fvOptions(U)); the implicit Sp lowers the momentum diagonal.
    void setFvOptions(const FvOptionsData& fo);
    // the sources switched where a time window opens or closes (cellSetOption::isActive, cellSetOption.C:385): every
    // source cleared, then `fo`'s set, meanVelocityForce's gradient kept where it was on and is on still; the driver
    // sets the rotor after it, as after setFvOptions
    void resetFvOptions(const FvOptionsData& fo);
    // rotorDiskSource (BEM): the device rotor is built from the mesh in gpuSimpleFoam and handed over here.
    void setRotorDisk(DeviceRotorDisk r) { rotor_ = std::move(r); }
    // fvOptions scalar source for a transported scalar field (k/epsilon/...): src += Su, diag -= Sp.  No-op when absent.
    void fvOptionsAddSupScalar(
        const std::string& field,
        DeviceBuffer<scalar>* src,
        DeviceBuffer<scalar>* diag)
    {
        if (auto it = fvoScaSu_.find(field); it != fvoScaSu_.end() && src) deviceAxpy(1.0, it->second, *src);
        if (auto it = fvoScaSp_.find(field); it != fvoScaSp_.end() && diag) deviceAxpy(-1.0, it->second, *diag);
    }

    // pull device fields back to host (reconstruct for output / validation).
    std::vector<vector> U() const
    {
        const auto x=Uk_[0].host(), y=Uk_[1].host(), z=Uk_[2].host();
        std::vector<vector> u(nC_);
        for (label c=0;c<nC_;++c)
            u[c]={x[c],y[c],z[c]};
        return u;
    }
    std::vector<scalar> p()   const { return dp_.host(); }
    // Device-side p, for the compressible thermo update (which must not round-trip through the host).
    const DeviceBuffer<scalar>& pDevice() const { return dp_; }
    // Turbulence magnitude for the divergence tripwire: sum|k| + sum|second scalar|, as a DEVICE reduction
    // (no D2H of the fields). Used only to detect blow-up, never as a convergence measure.
    scalar turbSumMag() const
    {
        scalar s = 0;
        if (dk_.size()) s += deviceSumMag(dk_);
        if (de_.size()) s += deviceSumMag(de_);
        return s;
    }
    // The reductions the divergence detector reads (solvers/common/solution_health.cuh), of every field the loop carries.
    // One group of device reads per field, so one queue drain each, once an iteration.
    std::vector<HealthField> healthFields() const
    {
        std::vector<HealthField> out;
        const auto add = [&](const char* name, const DeviceBuffer<scalar>& x, bool boundedBelow)
        {
            if (x.size() == 0) return;
            HealthField f;
            f.name = name;
            f.boundedBelow = boundedBelow;
            DeviceBuffer<scalar> mmm(3);
            deviceMinMaxMeanInto(x, mmm.data());
            DeviceReadValue v[3];
            v[0].dSrc = mmm.data();     v[0].hDst = &f.min;  v[0].isInt = false;
            v[1].dSrc = mmm.data() + 1; v[1].hDst = &f.max;  v[1].isInt = false;
            v[2].dSrc = mmm.data() + 2; v[2].hDst = &f.mean; v[2].isInt = false;
            deviceReadValues(v, 3);
            out.push_back(f);
        };
        add("Ux", Uk_[0], false);
        add("Uy", Uk_[1], false);
        add("Uz", Uk_[2], false);
        add("p", dp_, false);
        add("phi", phiInt_, false);
        add("k", dk_, true);
        add("epsilon|omega|nuTilda", de_, true);
        add("nut", dnut_, false);
        return out;
    }
    // TEST CONTROL (BRAE_TEST_CORRUPT=<field>:<nan|inf|neg|big>:<iteration>): one cell of one field, so the gates can show
    // the detector stops a run on each thing it claims to read. Nothing else reaches this.
    void corruptForTest(const std::string& field, const std::string& kind)
    {
        DeviceBuffer<scalar>* x = field == "U" ? &Uk_[0]
                                : field == "p" ? &dp_
                                : field == "phi" ? &phiInt_
                                : field == "k" ? &dk_
                                : field == "omega" || field == "epsilon" ? &de_
                                : field == "nut" ? &dnut_ : nullptr;
        if (!x || x->size() == 0)
        {
            throw std::runtime_error("BRAE_TEST_CORRUPT: no field '" + field + "'");
        }
        scalar v = kind == "nan" ? std::numeric_limits<scalar>::quiet_NaN()
                 : kind == "inf" ? std::numeric_limits<scalar>::infinity()
                 : kind == "neg" ? scalar(-1) : kind == "big" ? scalar(1e12) : scalar(0);
        if (kind != "nan" && kind != "inf" && kind != "neg" && kind != "big")
        {
            throw std::runtime_error("BRAE_TEST_CORRUPT: no kind '" + kind + "'");
        }
        const std::size_t c = x->size() / 2;
        cudaCheck(cudaMemcpy(x->data() + c, &v, sizeof(scalar), cudaMemcpyHostToDevice), "test corrupt");
    }
    // Per-face turbulent-inlet data, so the boundary values can be refreshed per iteration (OF parity).
    void setTurbulentInlets(const std::vector<label>& tiMask, const std::vector<scalar>& tiIntensity,
                            const std::vector<label>& mlMask, const std::vector<scalar>& mlLength,
                            const std::vector<scalar>& mlCmu = {})
    {
        label nTi = 0, nMl = 0;
        for (label m : tiMask) if (m) ++nTi;
        for (label m : mlMask) if (m) ++nMl;
        // Positive confirmation, because the failure mode here is SILENT and expensive: a
        // turbulentIntensityKineticEnergyInlet that is never refreshed sits at whatever the file's
        // `value` entry says, and OpenFOAM tutorials routinely write `value $internalField` there. On
        // pipeCyclic that is k = 1, against the 0.0038-0.0067 the intensity actually implies -- a 200x
        // inlet that feeds the whole entrance region and decays only by the pipe exit.
        std::printf("  turbulent inlets: %d face(s) intensity-based k, %d face(s) mixing-length "
                    "epsilon/omega, refreshed every iteration\n", (int)nTi, (int)nMl);
        if (!nTi && !nMl) return;
        tiMask_.copyFrom(tiMask); tiIntensity_.copyFrom(tiIntensity);
        mlMask_.copyFrom(mlMask); mlLength_.copyFrom(mlLength);
        if (mlCmu.size() == mlMask.size() && !mlCmu.empty())
        {
            mlCmu_.copyFrom(mlCmu);
        }
        hasTurbInlet_ = true;
    }
    std::vector<scalar> k()   const { return dk_.host(); }
    std::vector<scalar> eps() const { return de_.host(); }
    std::vector<scalar> ReThetat() const { return ReThetat_.host(); }   // kOmegaSSTLM
    std::vector<scalar> gammaInt() const { return gammaInt_.host(); }
    std::vector<scalar> nut() const { return dnut_.host(); }
    // SA: the per-boundary-face nutUSpaldingWallFunction wall nut (empty for non-SA), for the viscous force.
    std::vector<scalar> nutWall() const { return dnutBndWall_.size() ? dnutBndWall_.host() : std::vector<scalar>(); }
    std::vector<scalar> cellY() const { return y_.size() ? y_.host() : std::vector<scalar>(); }   // cell wall distance (SST/SA)
    // diagnostics: the conservative face flux (internal then boundary) for continuity-error localisation.
    // Courant number on the DEVICE, coupled interfaces included, returning two scalars.
    //
    // The driver used to pull phiInternal() and phiBoundary() to the host every step of an adaptive run
    // and loop over faces and cells serially -- and it read only those two arrays, so cyclic and AMI
    // flux never entered the sum at all. That is a correctness bug before it is a performance one: the
    // Courant number was understated on exactly the cells a rotating interface makes fastest, and on an
    // adjustTimeStep case the understated maxCo chooses the NEXT deltaT.
    CourantNumbers courantNumbers(scalar deltaT) const;
    std::vector<scalar> phiInternal() const { return phiInt_.host(); }
    // The SOLVED boundary values, so the written boundaryField reports what the solve used rather than
    // echoing the input file. nut is the one that matters most: on a wall its value comes from the wall
    // function, and post-processing (yPlus, wall shear, force split) reads it straight back.
    // functionObjects::forces' twelve sums a selected patch on the current fields (forces_device.cuh): fvc::grad(U) under the
    // case's grad(U) scheme (Gauss linear, cellLimited), U and p at the boundary faces, and nuEff there as correctNut leaves
    // it (refreshNutBoundary, after the step's turbulence correction). rhoP: the pressure force's density; rhoV: the viscous
    // stress's; pRef: pRef/rhoRef
    std::vector<double> forcePatchSums(
        const DeviceForceFaces& faces,
        scalar rhoP,
        scalar rhoV,
        scalar pRef,
        const vector& origin);
    // ...on a moving body's patches (sixDoFRigidBodyMotionSolver.C:238-247, sixDoFRigidBodyDisplacementPointPatchVectorField.C
    // updateCoeffs: a forces object on the body's patches, built at the update): `faces` is the caller's, its selection rebuilt
    // when `patches` changes and its Sf and Cf taken from the device mesh as it stands (deviceForceFacesGeometry), so no face
    // geometry goes up from the host for it. The patches' sums in the order given.
    std::vector<double> bodyForcePatchSums(
        DeviceForceFaces& faces,
        std::vector<label>& selected,
        const std::vector<label>& patches,
        const std::vector<FvPatch>& fvp,
        scalar rhoP,
        scalar rhoV,
        scalar pRef,
        const vector& origin);
    // functionObjects::wallShearStress on the given faces (wall_shear_stress_fo.cuh): (-Sf/magSf) & devReff at each, three doubles
    // a face in the selection's order, from the same boundary fields as forcePatchSums
    std::vector<double> wallShearStress(const DeviceForceFaces& faces);
    std::vector<scalar> nutBoundary() const
    {
        return nutBndAll_.size() ? nutBndAll_.host() : std::vector<scalar>();
    }
    // Generic: evaluate any cell field on its own boundary descriptor.
    std::vector<scalar> boundaryOf(const DeviceBoundary& db, const DeviceBuffer<scalar>& f) const
    {
        if (!db.n || !f.size()) return {};
        DeviceBuffer<scalar> b;
        deviceBCValue(db, f, b);
        return b.host();
    }
    // T on the boundary. he is the solved variable, so the boundary T is T(he_b) -- evaluating he's own
    // BC (which now resolves inletOutlet per iteration) and converting, rather than echoing 0/T.
    // T at boundary faces, for the field WRITER and the initialisation dumps.
    //
    // This inverts he_b for the same reason the solver's own boundary path does, and it must use the same
    // thermodynamics -- it did not. On the liquid path it ran the perfect-gas closed form over a liquid
    // he_b of ~-1.56e7 J/kg and wrote nonsense into every `T` boundaryField brae produced, including the
    // init_Tb dump that step 6's "boundary matches OF" check was read from. The solve was unaffected
    // (nothing reads this back), which is precisely why it survived: a wrong number on an output path
    // that no assertion covered.
    // grad(U) on the CURRENT U, for comparing brae's gradient operator against OF's `postProcess -func
    // grad(U)` on byte-identical input. Called at set-up (before any equation is solved) so both sides
    // see the same field -- a diff taken inside turbulence.correct() compares a post-momentum-predictor
    // U against OF's untouched initial one and measures the solve, not the operator.
    std::vector<scalar> gradUField()
    {
        DeviceBuffer<scalar> g;
        deviceGradU(dm_, dbU_, Uk_[0], Uk_[1], Uk_[2], g,
                    hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
        return g.host();
    }
    std::vector<scalar> TBoundary() const
    {
        if (!compressible_ || !dbHe_.n || !th_.he.size()) return {};
        // Prefer the boundary temperature the thermo already established this correct(). Re-deriving it
        // here would be a SECOND inversion with its own answer: on a fixedValue patch the solver holds
        // the prescribed value exactly, while an independent Newton lands a residual away from it, so
        // brae would write 349.999999999999 for a wall OF writes as 350. Two code paths for one quantity
        // is the same defect as the four boundary property kernels, just smaller.
        if (TBnd_.size() == static_cast<std::size_t>(dbHe_.n)) return TBnd_.host();
        DeviceBuffer<scalar> heB;
        deviceBCValue(dbHe_, th_.he, heB);
        const std::vector<scalar> h = heB.host();
        std::vector<scalar> t(h.size());
        if (tc_.model == ThermoModel::liquidH2O)
        {
            // e = h(T) - p/rho(T) needs p at the same faces; Hs does not, and passes 0.
            std::vector<scalar> pb;
            if (tc_.internalEnergy && dbP_.n == dbHe_.n)
            {
                DeviceBuffer<scalar> pB;
                deviceBCValue(dbP_, dp_, pB);
                pb = pB.host();
            }
            const EnergyForm form = tc_.internalEnergy ? EnergyForm::sensibleInternalEnergy
                                                       : EnergyForm::sensibleEnthalpy;
            for (std::size_t i = 0; i < h.size(); ++i)
                t[i] = h2oEnergyToT(form, h[i], i < pb.size() ? pb[i] : scalar(0), 300.0).T;
        }
        else
        {
            for (std::size_t i = 0; i < h.size(); ++i) t[i] = hConstHeToT(h[i], tc_);
        }
        // fixesValue LAST, and on BOTH paths. A prescribed temperature is an input, so it is copied
        // rather than recovered -- an inversion would land a Newton residual away from it and write
        // 349.999999999999 for a wall OF writes as 350. Applied here and not only in the branch above
        // because this fallback runs before the first correct() has filled TBnd_, which is exactly when
        // the initialisation dump is taken.
        if (TFixMask_.size() == h.size() && TFixBnd_.size() == h.size())
        {
            const std::vector<label>  msk = TFixMask_.host();
            const std::vector<scalar> fix = TFixBnd_.host();
            for (std::size_t i = 0; i < h.size(); ++i) if (msk[i]) t[i] = fix[i];
        }
        return t;
    }
    // U on the boundary: each component evaluated against its own descriptor, then recombined. Needed
    // because a vector BC can be per-component (slip/symmetry set vf = |n_k| per component), so there is
    // no single scalar evaluation that covers it.
    std::vector<vector> UBoundary() const
    {
        if (!dbU_.comp[0].n) return {};
        DeviceBuffer<scalar> b0, b1, b2;
        deviceBCValue(dbU_.comp[0], Uk_[0], b0);
        deviceBCValue(dbU_.comp[1], Uk_[1], b1);
        deviceBCValue(dbU_.comp[2], Uk_[2], b2);
        const std::vector<scalar> h0 = b0.host(), h1 = b1.host(), h2 = b2.host();
        std::vector<vector> v(h0.size());
        for (std::size_t i = 0; i < h0.size(); ++i) v[i] = vector{h0[i], h1[i], h2[i]};
        return v;
    }
    // nuTilda shares the k slot on the SA path.
    std::vector<scalar> nuTildaBoundary() const { return boundaryOf(dbK_, dk_); }
    std::vector<scalar> kBoundary()   const { return boundaryOf(dbK_,   dk_); }
    std::vector<scalar> epsBoundary() const { return boundaryOf(dbEps_, de_); }
    // p's patch values as OpenFOAM writes them. p.relax() is operator==(prevIter() + alpha*(*this - prevIter())), which relaxes
    // the PATCH values with the cells (GeometricField::relax), and nothing evaluates p again before the write: a freestream face
    // holds the relaxed value the pressure corrector kept (pbStored_), not a blend of the relaxed cells under the valueFraction,
    // which is another number wherever the valueFraction moved. airFoil2D under the tutorial's p relaxation 0.3: p's
    // freestreamPressure entries 1.2e-01 from OpenFOAM's, every other entry as with 1 (Arrhenius 5846805). CONTROL
    // BRAE_CONTROL_P_WRITE_EVALUATED=1: the evaluated blend, as before
    std::vector<scalar> pBoundary() const
    {
        static const bool evaluated = std::getenv("BRAE_CONTROL_P_WRITE_EVALUATED") != nullptr;
        if (!dbP_.n || !dp_.size()) return {};
        DeviceBuffer<scalar> b;
        deviceBCValue(dbP_, dp_, b);
        if (freestreamStored() && !evaluated) deviceStoredFreestreamValues(dbP_, pbStored_, b);
        if (!evaluated) heldPressureFaces(b);
        return b.host();
    }
    std::vector<scalar> phiBoundary() const { return phiBnd_.host(); }
    // A fan pair's written entries (fanFvPatchField::write): per patch name its `value` -- the jump cyclic's evaluate,
    // w*p_own + (1 - w)*(p_nbr - jump) (jumpCyclicFvPatchField.C:95-129) -- and, on the owner side, its jump (empty on
    // the neighbour, which writes none). Empty without a fan.
    // per fixedFluxPressure patch name, the gradient the last constrainPressure set (dbP_.refGrad), which OpenFOAM writes as the
    // patch's `gradient` (fixedGradientFvPatchField::write) and reads back on a restart; empty without such a patch
    std::map<std::string, std::vector<scalar>> fixedFluxPressureGradients(
        const std::vector<FvPatch>& fvp) const;
    std::map<std::string, std::pair<std::vector<scalar>, std::vector<scalar>>> fanPatchValues(
        const std::vector<FvPatch>& fvp) const;

    // THE INTERFACE FLUX, per coupled patch, for the phi write. A cyclic/AMI patch's flux is NOT in
    // phiBoundary -- it lives on the interface object (cyc_.phi / ami_.phi), because that is what the
    // coupling reads. OpenFOAM keeps it in phi's boundaryField and WRITES it, so its restart resumes the
    // exact flux; brae wrote the patch with a type and no value, so the flux could not survive a restart
    // and was rebuilt from U instead. It is not the same number: on
    // pimpleFoam/RAS/oscillatingInletACMI2D the rebuild differed from the stored flux by 1.3e-04 on the
    // first face, and since the momentum interface coefficient is upwind (max(phi,0)) that landed
    // directly on the diagonal -- 0.95% of rAU on every one of the 40 source-side interface cells, and
    // nothing else in the mesh.
    // Returns (fvPatch index, per-face flux in patch face order); empty when there is no interface.
    std::vector<std::pair<label, std::vector<scalar>>> interfacePatchFlux() const;
    // A CYCLICAMI PATCH'S WRITTEN VALUE, per patch name: cyclicAMIFvPatchField::write writes `value`, the patch field as its last
    // evaluate left it -- coupledFvPatchField::evaluate, w*psi_own + (1 - w)*patchNeighbourField(), the neighbour cells
    // AMI-interpolated (and rotated, for a vector across a rotational pair). Every field brae writes was last evaluated on its
    // final cells: U after the last corrector, p after its solve, k/omega/epsilon/nuTilda after theirs, nut after correctNut.
    // brae wrote the input template instead (`uniform 0`, where OpenFOAM's omega on rotatingFanInRoom's AMI1 reaches 27.6).
    // A plain cyclicAMI only: a cyclicACMI's and a cyclicPeriodicAMI's keep the template (open). Written by both drivers. A
    // field-relaxed p is no exception: GeometricField::relax is operator==(prevIter() + alpha*(*this - prevIter())), and every
    // field operator ends in correctLocalBoundaryConditions, which with localConsistency on (v2412's default) re-evaluates a
    // coupled patch from the result's cells -- so the relaxed p's patch is the evaluate of its relaxed cells, with no history
    // (tests/simple_ami_write_vs_openfoam.sh, arm E0). CONTROL BRAE_CONTROL_AMI_TEMPLATE_VALUES=1: nothing returned, the
    // template written, as before.
    enum class AmiValueField
    {
        p,
        k,
        eps,
        nut
    };
    std::map<std::string, std::vector<scalar>> amiPatchValues(
        AmiValueField field,
        const std::vector<FvPatch>& fvp) const;
    // the same for any cell field of this mesh (a tracer's); `jump` p's on a jump cyclicAMI pair (pAmiJumpPtr), or none
    std::map<std::string, std::vector<scalar>> amiPatchValues(
        const DeviceBuffer<scalar>& cell,
        const std::vector<FvPatch>& fvp,
        const DeviceBuffer<scalar>* jump = nullptr) const;
    std::map<std::string, std::vector<vector>> amiPatchValuesU(
        const std::vector<FvPatch>& fvp) const;
    // The inverse, for a restart: seed cyc_.phi / ami_.phi from the values just read out of phi's file.
    void setInterfacePatchFlux(const std::vector<std::pair<label, std::vector<scalar>>>& byPatch);
    // A fan's or porousBafflePressure's p on its owner patch as constructed, per owner patch index: the file's `value`
    // (fanFvPatchField.C:121-124, porousBafflePressureFvPatchField.C:78-84 read it). rhoSimpleFoam's rho on that pair
    // starts as thermo.rho() there (createFields.H:12-23), rho(p_b, T_b) (heRhoThermo.C:102-140); revalidateAfterThermo
    // forms it; a pair not named is refused there on a start with no rho file.
    void setJumpPairStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byOwnerPatch);
    // p's patch values on a swirlFanVelocity pair's two p patches as constructed, per p patch index: the file's `value` of a
    // jump cyclic that reads one (fanFvPatchField.C:121-124, fixedJumpFvPatchField.C:93-99), which the first momentum
    // assembly's calcFanJump reads. A patch not named keeps the construction's evaluate from p's cells (a plain cyclic,
    // cyclicFvPatchField.C:71-74)
    void setSwirlStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byPatch);
    // ...those values from p's file: the `value` of every fan, fixedJump, uniformJump and porousBafflePressure patch that has
    // one, per patch index
    static std::vector<std::pair<label, std::vector<scalar>>> jumpPatchStartValues(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& fvp);
    // p's faces that p.relax() leaves at prevIter + alpha*(p - prevIter) and that nothing evaluates again before the next
    // pEqn.solve() (GeometricField.C:1089-1095, operator== at :1408-1421 assigns the patches, fvPatchField.C:552-568; mixed
    // overrides operator= but not operator==, mixedFvPatchField.H:303-317): the fixedFluxPressure family's and p's
    // inletOutlet and outletInlet faces, in an incompressible run. With p relaxed somewhere in the run, a fixedFluxPressure
    // patch that read both `value` and `gradient` keeps the file's value until the first solve
    // (fixedFluxPressureFvPatchScalarField.C:56-63). From p's file, before the first iteration
    void setHeldPressureFaces(const FieldData<scalar>& pFd, const std::vector<FvPatch>& fvp);
    // A swirlFanVelocity pair's written entries (swirlFanVelocityFvPatchField::write): per patch name its `value` -- the jump
    // cyclic's evaluate of U's cells (jumpCyclicFvPatchField.C:95-128) -- and the owner's jump (empty on the other side).
    // Empty without such a pair.
    std::map<std::string, std::pair<std::vector<vector>, std::vector<vector>>> swirlPatchValues(
        const std::vector<FvPatch>& fvp) const;
    // ...and the owner side's entries written after its `value` (swirlFanWriteTail), per owner patch name
    std::map<std::string, std::string> swirlWriteEntries(int precision) const;
    // rho on the boundary -- the EOS result the solve actually used, already maintained per face by the
    // pressure equation (phiHbyA is rho-weighted with it). Not derivable from the T/p descriptors here,
    // which is why it needs its own accessor rather than boundaryOf().
    std::vector<scalar> rhoBoundary() const { return compressible_ ? rhoBnd_.host() : std::vector<scalar>{}; }
    // rho on the boundary as OpenFOAM WRITES it: the solver's registered `rho` (rhoSimpleFoam createFields.H:12-23,
    // AUTO_WRITE), which pEqn.H:105-110 (pcEqn.H:118-123) assigns from thermo.rho() and relaxes at the tail of every
    // iteration, patch values included: rhoBndP_. rhoBnd_ above is thermo's boundary rho, refreshed at other points of
    // the step. MEASURED on the bc_rows rho fixture (rhoSimpleFoam/noSlip, 20 iterations): rhoBnd_ on the zeroGradient-T
    // outlet 1.0e-04 from OpenFOAM's written rho there (1.14193 against 1.14182 on the first face, OpenFOAM's
    // p_b/(R T_cell) to 1e-8), every other patch and the cells within 5e-12 (Arrhenius 6698956).
    std::vector<scalar> registeredRhoBoundary() const
    {
        if (!compressible_)
        {
            return {};
        }
        if (rhoBndP_.size() == rhoBnd_.size())
        {
            return rhoBndP_.host();
        }
        return rhoBnd_.host();
    }
    // alphat's patch values as the last correctNut leaves them (EddyDiffusivity.C:37-38 `alphat_ = rho*nut/Prt;
    // alphat_.correctBoundaryConditions()`, alphatWallFunctionFvPatchScalarField.C:119-121 `operator==(rhow*tnutw/Prt_)`):
    // rho_b*nut_b/Prt_b, rho the turbulence model's rho_ (the registered rho, registeredRhoBoundary), nut_b correctNut's
    // patch nut (nutBndAll_, what nut is written with), Prt_b the alphatWallFunction's own on its patches and the model's
    // elsewhere (setAlphatPrt). The same product deviceAlphaEffBoundary adds to the energy's patch diffusivity. Empty while
    // laminar or before setAlphatPrt.
    std::vector<scalar> alphatBoundary() const
    {
        if (!compressible_ || !nutBndAll_.size() || prtBnd_.size() != nutBndAll_.size())
        {
            return {};
        }
        const std::vector<scalar> rho = alphatRhoBndHeld_.size() ? alphatRhoBndHeld_.host() : registeredRhoBoundary();
        const std::vector<scalar> nut = nutBndAll_.host();
        const std::vector<scalar> prt = prtBnd_.host();
        if (rho.size() != nut.size())
        {
            return {};
        }
        std::vector<scalar> out(nut.size());
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = rho[i] * nut[i] / prt[i];
        }
        // the thermal conditions' faces hold what their own law left (updateAlphatThermal): correctNut's alphat_ = rho*nut/Prt
        // leaves a fixedValue patch alone (fixedValueFvPatchField.H:202-216)
        if (anyAlphatThermal_ && alphatThermalB_.size() == out.size())
        {
            const std::vector<label> kind = alphatThermal_.host();
            const std::vector<scalar> held = alphatThermalB_.host();
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                if (kind[i] != alphatThermalNone)
                {
                    out[i] = held[i];
                }
            }
        }
        return out;
    }

    // CrankNicolson ddt0 (stored old ddt) persistence -- get/set for seamless restart (the driver writes+reads these).
    bool isCrankNicolson() const { return ddtScheme_ == DdtScheme::CrankNicolson; }
    bool cnWarm() const { return cnWarm_; }
    void setCnWarm(bool w) { cnWarm_ = w; }
    // Prime the CrankNicolson time state on restart: deltaT_=deltaT0 makes the FIRST advanceTime set deltaT0_=deltaT0
    // (so the first post-restart step is full CN, not the Euler bootstrap), and the ddt0 recurrence is already warm.
    void setCnRestart(scalar deltaT0) { deltaT_ = deltaT0; cnWarm_ = true; }

    // backward's and CrankNicolson's old time levels as OpenFOAM writes them, U_0, phi_0, k_0 and epsilon_0/omega_0/nuTilda_0:
    // under either scheme every transported field holds a second old level (CrankNicolsonDdtScheme::fvmDdt asks for it
    // unconditionally), so its first one is written (GeometricField::storeOldTime hands the field's writeOpt to field0 once
    // field0 has an old level of its own, GeometricField.C:923-940). The cells are the level at this step's top; the patch values
    // are what the previous step left, snapshot in advanceTime (storeOldTime's operator==).
    bool isBackward() const { return ddtScheme_ == DdtScheme::backward; }
    bool twoOldLevels() const { return ddtScheme_ == DdtScheme::backward || ddtScheme_ == DdtScheme::CrankNicolson; }
    std::vector<vector> Uold() const;
    std::vector<vector> UoldBoundary() const;
    std::vector<scalar> phiOldInternal() const { return phiOldInt_.host(); }
    std::vector<scalar> phiOldBoundary() const { return phiOldBnd_.host(); }
    // phi_0 on the coupled patches: the interface flux at this step's top (cycPhiOld_, amiPhiOld_)
    std::vector<std::pair<label, std::vector<scalar>>> interfacePatchFluxOld() const;
    // phi_0 on a MOVING mesh. pimpleFoam never asks phi.oldTime() there: fvc::ddtCorr takes the Uf form whenever the mesh is
    // dynamic (fvcDdt.C:217-228), so OpenFOAM holds phi_0 only when the start did. readOldTimeIfPresent reads it AUTO_WRITE
    // and gives it an old level of its own (GeometricField.C:130-166), so storeOldTime keeps it written (GeometricField.C:
    // 923-940), whatever the scheme; and storeOldTimes fills it at phi's first change of a step (`phi = mesh.Sf() & Uf()`
    // after mesh.update(), pimpleFoam.C:150-160, or pEqn.H's), with the flux the previous step left. brae wrote phiOldInt_
    // there, Sf & Uf_0 (oldFluxesFromFaceVelocity), 0.37 off the previous flux on movingCone under backward, and wrote it
    // whether or not the start held phi_0 (Arrhenius 6202465). The driver says when the start holds it; pimpleStep keeps
    // the flux at its top, before the step's first move rewrites it (correctPhi).
    void setPhiOldCarried() { phiOldCarried_ = true; }
    bool phiOldCarried() const { return phiOldCarried_; }
    std::vector<scalar> phiCarriedInternal() const { return phiCarriedInt_.host(); }
    std::vector<scalar> phiCarriedBoundary() const { return phiCarriedBnd_.host(); }
    std::vector<std::pair<label, std::vector<scalar>>> interfacePatchFluxCarried() const;
    std::vector<scalar> kOld() const { return kOld_.host(); }
    std::vector<scalar> kOldBoundary() const { return kbOld_.host(); }
    std::vector<scalar> e2Old() const { return e2Old_.host(); }
    std::vector<scalar> e2OldBoundary() const { return e2bOld_.host(); }
    // fvSolution PIMPLE/ddtCorr as set: under backward phi.oldTime() is asked for by fvc::ddtCorr alone on a static mesh, so
    // phi_0 exists (and is written) only with it on
    bool ddtCorrOn() const { return ddtCorr_; }
    // ...under CrankNicolson phi's old-old level is created at ddtCorr's first evaluation (or read with phi_0), so phi_0 is
    // written from the step after that: whether this step's write carries it
    bool cnPhiOldWritten() const { return cnPhiOld2At_ >= 0 && timeIndex_ > cnPhiOld2At_; }
    // ...and on a moving mesh, the ddtCorr fields are the face velocity's (ddtCorrDdt0(Uf), not ddtCorrDdt0(phi)):
    // whether they are, ddtCorrDdt0(Uf) as written, and a restart's read of it with ddtCorrDdt0(U)
    bool cnCorrOnFaceVelocity() const { return cnCorrUf_; }
    SurfaceVectorField cnCorrDUfdt0Field(const std::vector<FvPatch>& fvp) const;
    void setCnCorrUfRestart(
        const std::vector<vector>& ddt0U,
        const std::vector<vector>& ddt0UBoundary,
        const SurfaceVectorField& dUfdt0,
        const std::vector<FvPatch>& fvp,
        long startIndex);

    // CrankNicolson's ddtCorr fields, ddtCorrDdt0(U) and ddtCorrDdt0(phi), as OpenFOAM writes them (AUTO_WRITE from their
    // creation, CrankNicolsonDdtScheme::ddt0_): whether they exist yet, and their values
    bool cnCorrCreated() const { return cnCorrStart_ != -1; }
    std::vector<vector> cnCorrDdt0U() const;
    std::vector<vector> cnCorrDdt0UBoundary() const;
    std::vector<scalar> cnCorrDphidt0Internal() const { return cnCorrDphidt0Int_.host(); }
    std::vector<scalar> cnCorrDphidt0Boundary() const { return cnCorrDphidt0Bnd_.host(); }
    // ...and its cyclic and cyclicAMI patch values, per patch (written with a value, as OpenFOAM's coupled fvsPatchField is)
    std::vector<std::pair<label, std::vector<scalar>>> cnCorrDphidt0Interface() const;
    // A CrankNicolson restart's ddtCorr fields read from the start: a DDt0Field read so has startTimeIndex_ -2 (both of its
    // coefficients 1 + ocCoeff at once) and is evaluated on the first restarted step (its timeIndex the start's,
    // CrankNicolsonDdtScheme.C:48-61, 170-180)
    void setCnCorrRestart(
        const std::vector<vector>& ddt0U,
        const std::vector<vector>& ddt0UBoundary,
        const std::vector<scalar>& dphidt0Internal,
        const std::vector<scalar>& dphidt0Boundary,
        const std::vector<std::pair<label, std::vector<scalar>>>& dphidt0Interface,
        long startIndex);

    // A backward or CrankNicolson restart: the old levels OpenFOAM holds at the first restarted step. GeometricField::readOldTimeIfPresent reads
    // <field>_0 and makes its own old level a copy of it (GeometricField.C:130-166), so at that step's storeOldTime the
    // old-old level is the file's <field>_0 and the old level the field as read. Without the file the level is created as a
    // copy of the field when first asked for (oldTime(), :945-975) and its own old level a copy of that, which is what an
    // entry left empty here gives (advanceTime copies the field). deltaT0 is runTime.deltaT0() at that step: Time::operator++
    // sets it to deltaTSave_ (Time.C:1059), which is controlDict's deltaT, or uniform/time's deltaT under adjustTimeStep
    // (Time.C:196, 294-299); uniform/time's own deltaT0 is overwritten before any ddt reads it.
    struct OldLevelsRestart
    {
        std::vector<vector> U0;             // empty: U as read
        // U_0's patch values on the uncoupled boundary layout (empty: U as read): an advective patch's old-old level at the
        // first restarted step under backward is the U_0 the start holds (readOldTimeIfPresent, then storeOldTime ages it)
        std::vector<vector> U0Boundary;
        std::vector<scalar> phi0Internal;   // empty: phi as read (boundary likewise)
        std::vector<scalar> phi0Boundary;
        std::vector<scalar> k0;             // k or nuTilda; empty: as read
        std::vector<scalar> e20;            // epsilon or omega; empty: as read
        // phi_0's cyclic and cyclicAMI patch values, per patch (empty: none read). Taken under CrankNicolson only, whose
        // ddtCorrDdt0(phi) reads the pair's old-old flux; backward's pair refuses a restart's first step on its own
        std::vector<std::pair<label, std::vector<scalar>>> phi0Interface;
        scalar deltaT0 = -1;                // runTime.deltaT0() at the first restarted step; <= 0 is refused
        long   startIndex = -1;             // the start's time index (uniform/time); the first restarted step is the next
    };
    void setOldLevelsRestart(const OldLevelsRestart& r);

    // advective U patches (AdvectivePatchField). The ddt scheme advectiveFvPatchField::updateCoeffs reads is the one the
    // FIELD's name looks up, mesh.ddtScheme("U") (advectiveFvPatchField.C:180-183), which the caller resolves from
    // fvSchemes: Euler and CrankNicolson take one form, backward the other, and anything else is refused here as OpenFOAM
    // stops on it (:259, :309). Required before the first step when hasAdvective().
    bool hasAdvective() const { return hasAdvective_; }
    // meanVelocityForce's gradP0_ + dGradP_, what its writeProps writes at a write time (meanVelocityForce.C:181-186)
    bool mvfActive() const { return mvfActive_; }
    scalar mvfGradP() const { return mvfGradP0_ + mvfDGradP_; }
    void setAdvectiveDdtScheme(const std::string& entry);

    // turbulentDigitalFilterInlet U patches. Their updateCoeffs draws a new value at each time index
    // (turbulentDigitalFilterInletFvPatchField.C:376-403), the first one initialising the box and its AMI with that step's
    // deltaT; FSM's C1 and C2 follow deltaT under adjustTimeStep (IntegralScaleBox.C:466-473), which the caller says.
    bool hasDfmInlet() const { return !dfm_.empty() || !dfsem_.empty() || !turbInlet_.empty() || !mapped_.empty(); }
    void setDfmAdjustTimeStep(bool on) { dfmAdjustTimeStep_ = on; }
    // ...and the clock those three inlets (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet) draw by on a
    // STEADY driver: runTime.timeIndex() and deltaTValue() of the iteration, which simpleControl::loop advances once an
    // iteration (runTime++), so each draws once a SIMPLE iteration, at U's first updateCoeffs of it -- the momentum
    // assembly's fvMatrix constructor. The steady step keeps deltaT_ at 0 (it carries no ddt), so the inlets take this
    // one; pimpleStep's clock is setTimeIndex and advanceTime's deltaT, as before.
    // CONTROL BRAE_CONTROL_STEADY_INLET_ONCE=1: the clock stops at the run's first iteration, so each inlet draws there
    // only and holds that value (the frozen boundary after one draw)
    void setSteadyInletClock(
        long timeIndex,
        scalar deltaT)
    {
        static const bool once = std::getenv("BRAE_CONTROL_STEADY_INLET_ONCE") != nullptr;
        if (once && steadyInletClock_)
        {
            return;
        }
        steadyInletClock_ = true;
        steadyInletIndex_ = timeIndex;
        steadyInletDeltaT_ = deltaT;
    }

    // NVRTC device-coded BC (codedFixedValue on U): compile `code` once into a device kernel over the patch's boundary
    // faces [offset, offset+count) in the flat boundary order. Applied each step in solveMomentumPredictor (writes the
    // patch's dbU_ refValue on the device). setTime feeds the current time to the snippet's `t`.
    // target: 0=U (vector), 1=p, 2=k/nuTilda, 3=second (omega/epsilon). mixed=true -> codedMixed (also writes valueFraction).
    void addCodedBC(
        const std::string& name,
        const std::string& code,
        int offset,
        int count,
        int target = 0,
        bool mixed = false,
        const CodedBcExtras& extras = CodedBcExtras());
    void setTime(scalar t) { time_ = t; }
    // the patch a coded condition registered by addCodedBC is on, for codedMixedState: set on the last one added
    void setLastCodedPatch(const std::string& patch);
    // A codedMixed patch's state as its last update left it, which OpenFOAM's write() emits (codedMixedFvPatchField.C:315-
    // 321, the parent's mixedFvPatchField::write: refValue, refGradient, valueFraction, mixedFvPatchField.C:314-323): one
    // entry per codedMixed patch on `target` (0=U 1=p 2=k|nuTilda 3=omega|epsilon), per face, `comps` values per face for
    // refValue and refGrad (3 on U), one for valueFraction. The driver's writer formats them (coded_bc_setup.cuh)
    struct CodedMixedState
    {
        std::string patch;
        int comps = 1;
        std::vector<scalar> refValue;
        std::vector<scalar> refGrad;
        std::vector<scalar> valueFraction;
    };
    std::vector<CodedMixedState> codedMixedState(int target) const;
    // exprFixedValue / exprMixed on p, k|nuTilda or epsilon|omega (expr_bc_setup.cuh): each expression evaluated on the
    // host by brae's patch-expression evaluator at the coded conditions' update point, from time and deltaT, and pushed
    // into the patch's refValue (and refGrad and valueFraction on exprMixed). A null expression is the constant beside it.
    struct ExprPatchBC
    {
        std::string patch;
        int offset = 0;
        int count = 0;
        int target = 1;   // 1=p 2=k|nuTilda 3=epsilon|omega
        bool mixed = false;
        std::shared_ptr<const PatchExprFunction1> value;      // null: Zero
        std::shared_ptr<const PatchExprFunction1> gradient;   // null: Zero
        std::shared_ptr<const PatchExprFunction1> fraction;   // null: fractionConstant
        scalar fractionConstant = 1;
    };
    void addExprBC(ExprPatchBC bc);

    // uniformTotalPressure: p0 is a Function1 of time, so the device p0 must be refreshed each step
    // before deviceUpdateTotalPressure recomputes p_b. OF does the same -- updateCoeffs() calls
    // p0_->value(time) every step (uniformTotalPressureFvPatchScalarField.C:149). One entry per patch
    // that declared a non-constant p0; a constant p0 needs none and keeps the value set at read time.
    struct TimeVaryingP0 { label start = 0, count = 0; Function1 f; };
    // fanPressure: p0 is shifted every step by the fan's pressure rise at the CURRENT patch flow rate.
    //   volFlowRate = dir*sum(phi_patch),  dir = -1 for `direction in`, +1 for `out`
    //   p0_eff      = p0 - dir*fanCurve(max(volFlowRate, 0))
    // (fanPressureFvPatchScalarField::updateCoeffs, which then defers to totalPressure with that p0.)
    // The curve is (flowRate, deltaP) pairs, a TableBase: its outOfBounds and interpolationScheme (keys, clamp and
    // linear when the case gives neither, TableBase.C:69-86) as the dictionary it is built on gives them.
    struct FanPressure
    {
        label  start = 0, count = 0;
        scalar p0 = 0, dir = -1;
        std::vector<std::pair<scalar, scalar>> curve;
        TableKeys keys;
        // nonDimensional: the rate and the rise scaled by rpm and dm (FanNonDimensional; fanPressureFvPatchScalarField.C:
        // 184-212), as fanPressure's write echoes them (:229-234)
        bool nonDimensional = false;
        FanNonDimensional nd;
        std::vector<std::string> rpmTokens;
        std::vector<std::string> dmTokens;
        // TableBase::value (TableBase.C:270-294): checkMinBounds and checkMaxBounds under the curve's outOfBounds
        // (tableBound), then the interpolator's weights (tableWeights: linearInterpolationWeights.C:88-150, or
        // splineInterpolationWeights.C:89-218) summed as w0*v0 and then each further w*v in one fused multiply-add, as
        // the aarch64 GCC build of OpenFOAM v2412 computes it (TableBase<double>::value's fmadd,
        // Function1Ops<scalar>::addProduct in function1.cuh). For clamp and linear these are the bits this computed before
        scalar dp(scalar q) const
        {
            if (curve.empty()) return 0;
            const int side = tableBound(keys.bounding, curve.front().first, curve.back().first, q, "fanPressure fanCurve");
            if (side != 0) return side < 0 ? curve.front().second : curve.back().second;
            std::vector<scalar> s(curve.size());
            for (std::size_t i = 0; i < s.size(); ++i) s[i] = curve[i].first;
            int idx[4];
            scalar w[4];
            const int n = tableWeights(s, q, keys.spline, idx, w);
            scalar y = w[0]*curve[static_cast<std::size_t>(idx[0])].second;
            for (int i = 1; i < n; ++i) y = std::fma(w[i], curve[static_cast<std::size_t>(idx[i])].second, y);
            return y;
        }
    };
    void setFanPressure(std::vector<FanPressure> v) { fanP0_ = std::move(v); }
    // fixedMean (OF fixedMeanFvPatchField): a fixedValue whose face values are the ADJACENT CELL values,
    // shifted or scaled so their area-weighted mean equals a prescribed one:
    //     psi   = patchInternalField()
    //     mean  = sum(magSf*psi)/sum(magSf)
    //     |target| > SMALL and |mean| > 0.5|target| : psi *= |target|/|mean|
    //     otherwise                                : psi += (target - mean)
    // It is built as a plain fixedValue and its refValue recomputed here every step, the same way
    // codedFixedValue and fanPressure are.
    struct FixedMean { label start = 0, count = 0; scalar meanValue = 0; };
    void setFixedMean(std::vector<FixedMean> v) { fixedMean_ = std::move(v); }
    // uniformFixedValue on p with a `table` uniformValue (the reader keeps its points, foam_field_reader.cuh): every
    // updateCoeffs sets the patch to refValueFunc_->value(t) (uniformFixedValueFvPatchField.C:171-182), which on this
    // solver's points is the pressure assembly's (fvMatrix.C:396), and p.relax() blends it with prevIter as it blends
    // fixedMean's (updatePTables). takePTables clears the entry's refusal for the factory, here only, where the solver
    // takes the entry: without a `value` the patch starts at the start time's value, as the dictionary constructor's
    // evaluate gives it (:69-76). Faces in DeviceBoundary order, which skips the coupled patches
    struct PTable
    {
        label     start = 0;
        label     count = 0;
        Function1 fn;
    };
    static std::vector<PTable> takePTables(
        FieldData<scalar>& pFd,
        const std::vector<FvPatch>& patches,
        scalar startTime)
    {
        std::vector<PTable> out;
        label start = 0;
        for (const FvPatch& fp : patches)
        {
            if (isCoupledInterfaceType(fp.type))
            {
                continue;
            }
            for (auto& b : pFd.boundary)
            {
                if (b.name != fp.name || b.type != "uniformFixedValue" || !b.hasUniformValueTable
                    || b.unsupportedFunction1 != "table")
                {
                    continue;
                }
                b.unsupportedFunction1.clear();
                if (!b.hasValue)
                {
                    b.valueUniform = true;
                    b.uniformValue = b.uniformValueTable.value(startTime);
                    b.hasValue = true;
                }
                PTable e;
                e.start = start;
                e.count = fp.size;
                e.fn = b.uniformValueTable;
                out.push_back(std::move(e));
                break;
            }
            start += fp.size;
        }
        return out;
    }
    void setPTables(std::vector<PTable> v) { pTables_ = std::move(v); }
    void setTimeVaryingP0(std::vector<TimeVaryingP0> v) { tvP0_ = std::move(v); }
    // surfaceNormalFixedValue's `ramp`: U_b = (refValue*nf)*ramp(t) at every updateCoeffs of U
    // (surfaceNormalFixedValueFvPatchVectorField.C:155-166). One entry per ramped patch, in DeviceBoundary face order;
    // `base` is refValue*nf per face. Set by gpuSimpleFoam, the one driver that clears the reader's "ramp" refusal.
    struct NormalRamp { label start = 0, count = 0; Function1 f; std::vector<vector> base; };
    void setNormalRamps(std::vector<NormalRamp> v) { normalRamps_ = std::move(v); }

    // Build the list from a pressure field's parsed boundary entries. Shared so all three drivers wire
    // it identically -- three hand-rolled loops over patch offsets is how the copies in this codebase
    // have historically drifted.
    //
    // The offsets must be the DeviceBoundary face order, which buildDeviceBoundary produces by walking
    // `patches` in order and emitting patch.size faces each. Getting that wrong would ramp the wrong
    // patch's p0, so it is derived from the same traversal rather than assumed.
    static std::vector<TimeVaryingP0> collectTimeVaryingP0(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& patches)
    {
        std::vector<TimeVaryingP0> out;
        label start = 0;
        for (const FvPatch& fp : patches)
        {
            // dbP_.p0 is in DeviceBoundary face order, which SKIPS the coupled patches -- so the running
            // offset has to skip them too, or every entry after a cyclic/AMI patch addresses the wrong faces.
            if (isCoupledInterfaceType(fp.type)) continue;
            for (const auto& b : pFd.boundary)
            {
                if (b.name != fp.name || !b.hasP0Function1) continue;
                TimeVaryingP0 e;
                e.start = start;
                e.count = fp.size;
                e.f     = b.p0Function1;
                out.push_back(std::move(e));
                break;
            }
            start += fp.size;
        }
        return out;
    }
    // totalPressure's (and uniformTotalPressure's) high-speed branch, psi named (totalPressureFvPatchScalarField.C:175-197),
    // on rhoSimpleFoam's p: the faces in DeviceBoundary order and each patch's gamma. updateTotalPressure overwrites their
    // low-speed value with p0/pow(1 + 0.5*psi_b*gM1ByG*neg(phi)*|U_b|^2, 1/gM1ByG), or p0/(1 + 0.5*psi_b*neg(phi)*|U_b|^2)
    // for gamma <= 1, psi_b thermo's 1/(R T_b) (perfectGas.H) from the last thermo.correct().
    struct TotalPressurePsi
    {
        label start = 0, count = 0;
        scalar gamma = 1;
    };
    void setTotalPressurePsi(const std::vector<TotalPressurePsi>& v);
    // totalPressure, uniformTotalPressure, rotatingTotalPressure and fanPressure naming `rho thermo:rho`: the rho their
    // update reads is the field of that name (totalPressureFvPatchScalarField.C:172 lookupPatchField(rhoName_),
    // fanPressureFvPatchScalarField.C:169), heRhoThermo's thermo:rho (rhoThermo.C:50), not the solver's registered
    // and relaxed rho. Their faces in DeviceBoundary order; setTotalPressureThermoRho keeps them
    struct FaceRange
    {
        label start = 0;
        label count = 0;
    };
    static std::vector<FaceRange> collectTotalPressureThermoRho(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& patches)
    {
        std::vector<FaceRange> out;
        label start = 0;
        for (const FvPatch& fp : patches)
        {
            if (isCoupledInterfaceType(fp.type))
            {
                continue;
            }
            // the entry the patch's condition was built from (findPatchEntry: its name, a group, then a pattern,
            // GeometricBoundaryField.C:206-308). CONTROL BRAE_CONTROL_TOTAL_PRESSURE_RHO_BY_NAME=1: the entry written
            // under the patch's own name only, as before
            const PatchFieldData<scalar>* b = nullptr;
            if (dictControl("BRAE_CONTROL_TOTAL_PRESSURE_RHO_BY_NAME", "a totalPressure's thermo:rho is found by the "
                            "patch's name only"))
            {
                for (const auto& e : pFd.boundary)
                    if (e.name == fp.name && !b) b = &e;
            }
            else
            {
                b = findPatchEntry(pFd.boundary, fp);
            }
            const bool total = b && (b->type == "totalPressure" || b->type == "uniformTotalPressure"
                                     || b->type == "rotatingTotalPressure" || b->type == "fanPressure");
            if (total && b->flowRateRhoName == "thermo:rho")
            {
                FaceRange r;
                r.start = start;
                r.count = fp.size;
                out.push_back(r);
            }
            start += fp.size;
        }
        return out;
    }
    void setTotalPressureThermoRho(std::vector<FaceRange> v) { tpThermoRho_ = std::move(v); }
    // syringePressure's and plenumPressure's clock: runTime.timeIndex() and deltaTValue() of this step (iteration), which
    // their updateCoeffs read (syringePressureFvPatchScalarField.C:194-199, plenumPressureFvPatchScalarField.C:194-205)
    void setPressureFamilyClock(
        long timeIndex,
        scalar deltaT)
    {
        pfTimeIndex_ = timeIndex;
        pfDeltaT_ = deltaT;
    }
    // ...and their state as their write() emits it, per patch name, for the driver's writer (`extra`): ams
    // (syringePressure...C:241), plenumDensity and plenumTemperature (plenumPressure...C:313-314)
    std::map<std::string, std::string> pressureFamilyStateEntries() const;
    // fixedIncidentRadiation's gradient as its last update set it, per T patch name, for the writer's `extra`
    // (fixedIncidentRadiationFvPatchScalarField.C:187-196); empty before the first update
    const std::vector<ThermalPatch>& thermalPatches() const { return thermal_; }
    static std::vector<TotalPressurePsi> collectTotalPressurePsi(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& patches)
    {
        std::vector<TotalPressurePsi> out;
        label start = 0;
        for (const FvPatch& fp : patches)
        {
            if (isCoupledInterfaceType(fp.type))
            {
                continue;
            }
            for (const auto& b : pFd.boundary)
            {
                // fanPressure hands totalPressure::updateCoeffs its shifted p0 (fanPressureFvPatchScalarField.C:214-218),
                // so a named psi takes the same high-speed branch (totalPressureFvPatchScalarField.C:175-197) on the p0
                // the fan update leaves in dbP_.p0. It was left out of this list: the factory accepted the psi and the
                // patch ran the low-speed form, the psi silently dropped. CONTROL
                // BRAE_CONTROL_TOTAL_PRESSURE_PSI_LOW_SPEED=1 drops it again
                const bool total = b.type == "totalPressure" || b.type == "uniformTotalPressure"
                                || b.type == "rotatingTotalPressure" || b.type == "fanPressure";
                if (b.name != fp.name || !total || b.psiName == "none")
                {
                    continue;
                }
                // the psi field it looks up by name (:192-195): thermo's is `thermo:psi`, and rhoSimpleFoam registers no
                // other
                if (b.psiName != "thermo:psi")
                {
                    throw std::runtime_error("brae: " + b.type + " on patch " + fp.name + " names psi `" + b.psiName
                                             + "`; the only psi field rhoSimpleFoam registers is thermo's `thermo:psi`.");
                }
                TotalPressurePsi e;
                e.start = start;
                e.count = fp.size;
                e.gamma = b.gammaTP;
                out.push_back(e);
                break;
            }
            start += fp.size;
        }
        return out;
    }
    std::vector<vector> Uddt0() const
    {
        const auto x = Uddt0_[0].host(), y = Uddt0_[1].host(), z = Uddt0_[2].host();
        std::vector<vector> r(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) r[i] = vector{x[i], y[i], z[i]};
        return r;
    }
    void setUddt0(const std::vector<vector>& v)
    {
        std::vector<scalar> x(v.size()), y(v.size()), z(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) { x[i] = v[i].x; y[i] = v[i].y; z[i] = v[i].z; }
        Uddt0_[0].copyFrom(x); Uddt0_[1].copyFrom(y); Uddt0_[2].copyFrom(z);
    }
    std::vector<scalar> kddt0()  const { return kddt0_.host(); }
    void setKddt0(const std::vector<scalar>& v)  { kddt0_.copyFrom(v); }
    std::vector<scalar> e2ddt0() const { return e2ddt0_.host(); }
    void setE2ddt0(const std::vector<scalar>& v) { e2ddt0_.copyFrom(v); }
    std::vector<scalar> reThetatddt0() const { return ReThetatddt0_.host(); }
    void setReThetatddt0(const std::vector<scalar>& v) { ReThetatddt0_.copyFrom(v); }
    std::vector<scalar> gammaIntddt0() const { return gammaIntddt0_.host(); }
    void setGammaIntddt0(const std::vector<scalar>& v) { gammaIntddt0_.copyFrom(v); }

private:
    // the boundary fields forcePatchSums and wallShearStress read, as the step left them (forces_device.cuh's DeviceForceFields:
    // fvc::grad(U), U and p at the faces, nuEff there), handed to `use` while they live; `who` names the object in a refusal
    void boundaryStressFields(
        const char* who,
        const std::function<void(DeviceForceFields&)>& use);
    const std::vector<FvPatch>& fvp_;
    DeviceSimpleControls ctl_;
    // refreshNutBoundary's nuEff at the boundary faces, for the next momentum assembly to take once
    DeviceBuffer<scalar> nuEffBndHeld_;
    bool nuEffBndHeldValid_ = false;
    // refreshNutBoundary has run inside this turbulence correction (kOmegaSSTLM), so the step's own call is skipped
    bool nutBoundaryRefreshed_ = false;
    // rhoSimpleStep's nut at the boundary faces from the last correctNut (holdRhoNutBnd), every patch's
    DeviceBuffer<scalar> rhoNutBndHeld_;
    bool rhoNutBndHeldValid_ = false;
    bool holdRhoNutBnd() const;
    // `turbulence off` on a compressible model: alphat held at validate()'s, its patches from this rho_b
    bool alphatFrozen() const;
    DeviceBuffer<scalar> alphatRhoBndHeld_;
    label nC_, nIf_;
    DeviceMesh dm_;
    DeviceVectorBoundary dbU_;
    DeviceBoundary dbP_, dbK_, dbEps_, dbExtrap_, dbReThetat_, dbGammaInt_;   // dbReThetat_/dbGammaInt_: kOmegaSSTLM
    // the cells of omega's fixedInternalValue patches, which the omega equation holds at their values
    // (kOmegaSSTBase.C:592 boundaryManipulate); empty when omega has none
    DeviceBuffer<label> omegaFivMask_;
    // pcorr (OF CorrectPhi): p's geometry, zeroGradient except fixedValue 0 where p fixes a value.
    DeviceBoundary dbPcorr_;
    DeviceWallData wall_;
    DeviceMRF mrf_;                       // optional rotating zone (inactive by default)
    std::vector<DeviceMRFZone> mrfZones_;     // setMRFZones' zones (empty by default)
    DeviceBuffer<label> mrfUFaces_;           // the included faces, as boundary-face indices
    DeviceBuffer<scalar> mrfUFrame_[3];       // Omega x (Cf - origin) on them, by component
    // fvOptions (empty by default -> no-op). Momentum source per component (relaxSrc) + implicit Sp (diagonal);
    // scalar sources keyed by field name. See setFvOptions / the unconditional hooks in step().
    bool   hasFvoMom_ = false;
    int fvoCount_ = 0;
    DeviceBuffer<scalar> fvoMomSu_[3], fvoMomSp_, fvoMomSpLagged_, fvoMomSpLaggedU_;
    std::map<std::string, DeviceBuffer<scalar>> fvoScaSu_, fvoScaSp_;
    DevicePorosity por_;                  // explicitPorositySource (DarcyForchheimer), evaluated each iter
    // meanVelocityForce: accumulated pressure gradient gradP_ driving the mean velocity to Ubar (channel flow).
    bool   mvfActive_ = false;
    vector mvfFlowDir_{0,0,0};
    // meanVelocityForce keeps TWO gradients, exactly as OF does (meanVelocityForce.C:146-247), and the
    // pair is not an implementation detail -- collapsing them into one accumulator makes the channel
    // diverge. See the constrain step in the momentum assembly.
    scalar mvfUbarMag_ = 0, mvfRelax_ = 1.0, mvfGradP0_ = 0, mvfDGradP_ = 0, mvfVtot_ = 0;
    DeviceBuffer<scalar> mvfMaskV_, mvfMask01_;   // V (and 1) in the zone, 0 else (= V / ones for selectionMode all)
    bool   limUActive_ = false;
    scalar limUMax_ = 0;
    DeviceBuffer<label> limUCells_;   // limitVelocity clamp
    // limitTemperature. Held as HE limits, not T limits: OF converts once with the case thermo and clamps
    // the energy variable the equation actually solved (limitTemperature::correct(he)).
    bool   limTActive_ = false;
    bool   limTAllCells_ = false;     // selectionMode all -> the he BOUNDARY is clamped too
    scalar limTMin_ = 0, limTMax_ = 0;
    DeviceBuffer<label> limTCells_;
    // fixedTemperatureConstraint: OF constrains the ENERGY matrix (eqn.setValues), so this is carried as a
    // per-cell mask + per-cell he value and handed to the same setValues path the eps wall function uses.
    bool                fixTActive_ = false;
    DeviceWallData      fixTMask_;    // only isWallCell is used by the setValues kernels
    DeviceBuffer<scalar> fixTHe_;
    // scalarFixedValueConstraint on k / epsilon|omega. Per-cell mask + per-cell value, handed to the same
    // setValues path; OF applies it before the eps wall function (kEpsilon.C:266 then :267).
    bool                 fixScaK_ = false, fixScaE_ = false;
    DeviceBuffer<label>  fixScaMask_;
    DeviceBuffer<scalar> fixScaKVal_, fixScaEVal_;
    bool   vdcActive_ = false;
    scalar vdcUMax_ = 0, vdcC_ = 1;
    DeviceBuffer<label> vdcCells_;   // velocityDampingConstraint
    // actuationDiskSource (Froude): thrust over a disk cellZone, computed each iter from the monitored upstream U.
    // One entry per actuationDiskSource. Each turbine carries its OWN masks: sharing them across disks
    // would apply every turbine's thrust to the union of their cells, which converges to a plausible
    // but wrong wind field rather than failing.
    struct ActuationDiskDev
    {
        vector diskDir{1,0,0};
        scalar area = 0, a = 0, vtot = 0, nmon = 0;
        DeviceBuffer<scalar> maskVDisk, monMask01;   // V in disk cells / 1 in monitor cells
    };
    bool adActive_ = false;
    std::vector<ActuationDiskDev> adDisks_;
    DeviceRotorDisk rotor_;                            // rotorDiskSource (BEM); per-cell force recomputed each iter
    DeviceBuffer<scalar> rotorFx_, rotorFy_, rotorFz_;
    AMGData amg_;
    DeviceBuffer<scalar> Uk_[3], dp_, phiInt_, phiBnd_, dk_, de_, dnut_, y_;   // y_ = cell wall distance (SST/SA)
    DeviceBuffer<scalar> hmax_;   // per-cell maxDeltaxyz (IDDES filter width); built only when ctl_.iddes
    // The LES filter width the case's `delta` entry selects, when it is not cubeRootVol. Empty otherwise,
    // and every consumer then falls back to cbrt(V) in its own kernel -- so a case that says nothing is
    // byte-for-byte unchanged. Shared by the sub-grid model, the DES length scale AND the convection
    // scheme, which must all agree about the resolved scale.
    DeviceBuffer<scalar> lesDelta_;
    // the width of the mesh as it last moved, taken into lesDelta_ at the next turbulence correction (refreshLesGeometry)
    DeviceBuffer<scalar> lesWidthMoved_;
    bool lesWidthStale_ = false;
    // DEShybrid's width as the last turbulence correction left it, on a moving mesh where brae would otherwise read the
    // moved mesh's: the volumes the sensor takes cbrt of (desWidthIsVolume_), or IDDES's hmax or delta. Empty on a static
    // mesh, and for a width held as a field (lesDelta_, staged above)
    DeviceBuffer<scalar> desWidthHeld_;
    bool desWidthIsVolume_ = false;
    const DeviceBuffer<scalar>* desHybridDelta() const;
    std::vector<scalar> lesGeometricWidth(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp) const;
    void takeLesWidthAfterMove();
    // pure LES (Smagorinsky, WALE): the model's nut on every boundary face as its correctNut assigns it, which a
    // `calculated` patch keeps. LESdelta's field has calculated patches at SMALL that cubeRootVol and maxDeltaxyz never
    // set (LESdelta.C constructor; their calcDelta assigns the cells), so this is the expression at delta_b = SMALL with
    // fvc::grad(U)'s boundary values: ~1e-35, nu + nut_b = nu. Empty until the first correctNut (or the start-up one).
    DeviceBuffer<scalar> lesNutCalcB_;
    void lesCalculatedNut(
        const DeviceBuffer<scalar>& gradU,
        const DeviceBuffer<scalar>* const* UbStored = nullptr);   // U's patch values as validate() finds them
    // vanDriest (vanDriestDelta.C): the geometric delta it wraps, wallDistAddressing's y (meshWave with correctWalls,
    // whatever the case's wallDist method), each cell's wall index in that object's map, and each wall index's place in
    // the boundary arrays. Empty unless the case names `delta vanDriest`.
    DeviceBuffer<scalar> vdGeom_;
    DeviceBuffer<scalar> vdY_;
    DeviceBuffer<label>  vdCellWall_;
    DeviceBuffer<label>  vdWallBnd_;
    // vanDriestDelta::calcDelta into lesDelta_, at LESModel::correct's delta().correct() (every calcInterval-th time index)
    void updateVanDriestDelta();
    // Maxwell viscoelastic stress: the six components of sigma with their own boundaries, plus the
    // per-outer-corrector production. Empty on every other case, and every Maxwell branch is gated on
    // ctl_.maxwell, so a Newtonian run is untouched.
    DeviceBuffer<scalar> sig_[6];
    DeviceBoundary       dbSig_[6];
    DeviceBuffer<scalar> sigOld_[6], sigOld2_[6], sigddt0_[6];   // fvm::ddt(sigma) old levels (backward/CN)
    // OF wallDist::n() packed 3 x nC: the nearest wall face's OUTWARD unit normal. Built only for
    // ZDES2020 shielding, which is the only consumer; empty otherwise.
    DeviceBuffer<scalar> wallN_;
    DeviceBuffer<scalar> hwn_;    // per-cell wall-normal grid spacing (IDDES delta 3rd term); built only when ctl_.iddes
    // IDDESDelta's delta field, min(max(max(Cw y, Cw hmax), hwn), hmax) (IDDESDelta.C:92-104), for a DEShybrid entry that
    // names `delta` under IDDES; built with hmax_ and hwn_
    DeviceBuffer<scalar> iddesDelta_;
    // Transient (PIMPLE) state: ddt scheme + time steps + old-time velocity levels (U.oldTime()[.oldTime()]), rotated by
    // advanceTime(). steadyState + empty old-time buffers in the default steady SIMPLE path, where ddt is a no-op.
    DdtScheme ddtScheme_ = DdtScheme::steadyState;
    std::vector<TimeVaryingP0> tvP0_;   // uniformTotalPressure p0(t), empty for constant p0
    // rotatingTotalPressure on p: each patch's faces (DeviceBoundary order), face centres and omega(t); updateTotalPressure
    // adds the rotation velocity to U_b on them (rotatingTotalPressureFvPatchScalarField.C:101-122)
    struct RotatingTotalP
    {
        label start = 0;
        std::vector<vector> Cf;
        VectorFunction1 omega;
    };
    std::vector<RotatingTotalP> rotTotalP_;
    DeviceBuffer<label>  tpPsiFaces_;   // totalPressure's psi-named faces (setTotalPressurePsi), empty for none
    // the faces of the total-pressure family naming `rho thermo:rho` (setTotalPressureThermoRho), and the boundary rho
    // their update reads: the registered rho with those faces taken from thermo:rho (totalPressureRho)
    std::vector<FaceRange> tpThermoRho_;
    DeviceBuffer<scalar>   tpRhoNamed_;
    const DeviceBuffer<scalar>* totalPressureRho(const DeviceBuffer<scalar>* registered);
    const DeviceBuffer<scalar>& withThermoRhoRuns(
        const DeviceBuffer<scalar>& registered,
        const std::vector<FaceRange>& runs,
        DeviceBuffer<scalar>& out) const;
    DeviceBuffer<scalar> tpPsiGamma_;   // ...and each face's gamma
    std::vector<FanPressure>   fanP0_;  // fanPressure: p0 shifted by the fan curve each step
    std::vector<FixedMean>     fixedMean_;   // fixedMean: refValue re-derived from the adjacent cells each step
    std::vector<PTable>        pTables_;     // uniformFixedValue p's `table` of time, set at the pressure assembly
    DeviceBuffer<scalar>       ptPrev_;      // their faces' prevIter, for p.relax()
    void updatePTables();
    std::vector<NormalRamp>    normalRamps_;   // surfaceNormalFixedValue ramp(t), re-applied at each update of U
    scalar    deltaT_ = 0, deltaT0_ = 0;
    scalar    ocCoeff_ = 1;         // CrankNicolson off-centring (fvSchemes "CrankNicolson <oc>"); 0=Euler-like, 1=pure CN
    bool      cnWarm_  = false;     // CrankNicolson: the ddt0 recurrence has done its first (Euler-startup) update
    // NVRTC device-coded BCs (codedFixedValue). bndCf* = flat boundary face centres (patch order, cyclic excluded).
    struct SolverCodedBC
    {
        CodedBcKernel kernel;
        int offset = 0, count = 0;
        int target = 0;   // 0=U 1=p 2=k 3=second
        bool mixed = false;
        std::string patch;
        // On U and p: OpenFOAM's redirect patch field, which the snippet runs on, and the two updated() flags
        // (codedFixedValueFvPatchField.C:231-313, codedMixedFvPatchField.C:221-311): the redirect's state on the field's
        // whole boundary layout (rRef, and rGrad and rFrac on codedMixed; p's in component 0), and whether the redirect
        // and the coded patch are updated()
        DeviceBuffer<scalar> rRef[3];
        DeviceBuffer<scalar> rGrad[3];
        DeviceBuffer<scalar> rFrac[3];
        bool rUpdated = false;
        bool cUpdated = false;
    };
    std::vector<SolverCodedBC> codedBCs_;
    std::vector<ExprPatchBC> exprBCs_;
    // the conditions whose target's bit (1 << target: 1 p, 2 k|nuTilda, 3 epsilon|omega) is set in targetMask
    void evaluateExprBCs(unsigned targetMask);
    void launchCodedScalar(const SolverCodedBC& cbc);
    // U's and p's coded patches (target 0 or 1): the coded patch's updateCoeffs, its redirect's, and the patch's evaluate
    // (each correctBoundaryConditions of the field)
    void codedUpdate(SolverCodedBC& cbc);
    void codedRedirectUpdate(SolverCodedBC& cbc);
    void codedEvaluate(int target);
    static bool codedNoRedirect(int target);
    // p's coded and expression conditions where OpenFOAM's pEqn constructor updates them (codedPAtPressure); true when
    // there is one
    bool updateCodedAndExprP();
    bool codedPAtPressure() const;
    // the coded and expression conditions on k|nuTilda (target 2) or epsilon|omega (3), where OpenFOAM's turbulence
    // correction updates them (codedTurbulenceAtClosure)
    void updateCodedAndExprTurbulence(int target);
    bool codedTurbulenceAtClosure() const;
    // the stored patch values the closures' gradients read (correctTurbulence's kStored, epsStored), on the coded and
    // expression patches of fixedValue kind on that target: their updateCoeffs sets the stored value
    void storeCodedAndExprFixedFaces(
        int target,
        DeviceBuffer<scalar>& stored);
    DeviceBuffer<scalar> bndCfX_, bndCfY_, bndCfZ_;
    scalar    time_ = 0;            // current time, fed to the coded-BC snippet's `t`
    DeviceBuffer<scalar> Uold_[3], Uold2_[3];
    // Turbulence old-time levels for the URANS fvm::ddt(k/eps/omega/nuTilda): dk_ (k or nuTilda) + de_ (epsilon or omega).
    DeviceBuffer<scalar> kOld_, kOld2_, e2Old_, e2Old2_;
    // whether each second old level exists this step, set where advanceTime ages one into place. It is kept apart from the
    // buffer, which the step release hands back after the level's last reader and the next ageing takes again
    struct OldOldLevels
    {
        bool U = false;
        bool phi = false;
        bool k = false;
        bool e2 = false;
    };
    OldOldLevels old2_;
    // ...and whether p's prevIter has been stored (each outer iteration's momentum predictor)
    bool pPrevIterHeld_ = false;
    // whether a held level exists with n entries (its first level's). One the state holds and the release handed back is
    // refused by name: a reader after the release would otherwise take the level as absent
    bool levelExists(
        const DeviceBuffer<scalar>& level,
        bool held,
        std::size_t n,
        const char* what) const;
    // the level where it is held, else an empty buffer; refused by name as levelExists
    const DeviceBuffer<scalar>& levelIfHeld(
        const DeviceBuffer<scalar>& level,
        bool held,
        const char* what) const;
    // the step release (a static mesh, not CrankNicolson): the flow's levels go after the final iteration's last corrector,
    // the turbulence fields' after its correction
    bool stepReleaseTaken();
    int stepRelease_ = -1;   // decided at the first step: -1 not yet, 0 not taken, 1 taken
    void releaseStepFlowLevels();
    void releaseStepTurbulenceLevels();
    // under backward, the patch values U, k and epsilon|omega held at this step's top: the old levels' patch values as
    // OpenFOAM writes them (U_0, k_0, ...), snapshot in advanceTime
    DeviceBuffer<scalar> UbOld_[3], kbOld_, e2bOld_;
    // ADVECTIVE U PATCHES. advMask_ is 1 on each face of one (2 on acousticWaveTransmissive's), on the uncoupled boundary
    // layout; advLInf_ and advFInf_ their
    // patch's lInf (-GREAT without one) and fieldInf. Their old-time patch values are UbOld_, taken at every step's top
    // when an advective patch exists (whatever the scheme), with these faces from the stored values (UbStored_, the last
    // evaluate: what OpenFOAM's U_0 copies), and under backward UbOld2_, the old-old ones (kept on every face whenever the
    // ddt scheme is backward: its fvc::ddtCorr reads them; advOld2CopyPending_ carries the advective restart control's copy
    // to the first restarted step). advScheme_ is the form
    // updateCoeffs takes: 0 Euler or CrankNicolson, 1 backward, -1 not set (refused at the first update). Empty and false
    // without an advective patch. See updateAdvective.
    bool hasAdvective_ = false;
    DeviceBuffer<label>  advMask_;
    DeviceBuffer<scalar> advLInf_;
    DeviceBuffer<scalar> advSpeed_;   // acousticWaveTransmissive's advectiveSpeed on its faces (mask 2), 0 elsewhere
    DeviceBuffer<scalar> advFInf_[3];
    DeviceBuffer<scalar> UbOld2_[3];
    bool advOld2CopyPending_ = false;
    int advScheme_ = -1;
    void updateAdvective();
    void updatePermeableU();
    void updatePressureFluxU();
    void updateScaledProfileU();
    void updateSwirlFlowRateMassU();
    // fixedMean and fixedMeanOutletInlet on U (FixedMeanPatchField, FixedMeanOutletInletPatchField), one entry a patch on the
    // uncoupled boundary layout: its run of faces and its constant meanValue; refValue rebuilt from the cells at U's
    // updateCoeffs (updateFixedMeanU). fmFixedFaceU_ marks the fixedMean faces, whose operator== moves the stored value
    // (UbStored_). copiedFaceK_ marks k's copiedFixedValue faces, which take nut's patch values at k's updateCoeffs
    // (updateCopiedK). dmixFaceU_ marks U's directionMixed faces, where constrainHbyA takes U_b.
    struct FixedMeanU
    {
        label start = 0;
        label count = 0;
        vector meanValue{0, 0, 0};
    };
    std::vector<FixedMeanU> fixedMeanU_;
    DeviceBuffer<label>     fmFixedFaceU_;
    bool                    hasFixedMeanFixedU_ = false;
    DeviceBuffer<label>     copiedFaceK_;
    bool                    hasCopiedK_ = false;
    DeviceBuffer<label>     dmixFaceU_;
    bool                    hasDirectionMixedU_ = false;
    void setGenericUpdates(
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const GeometricField<scalar>& p,
        const GeometricField<scalar>* k);
    void updateFixedMeanU();
    void updateCopiedK();
    // fixedShearStress on U (FixedShearStressPatchField), one entry a patch on the uncoupled boundary layout: its run of
    // faces, its tau, and the faces' deltaCoeffs; refValue rebuilt at U's updateCoeffs from the cells and nuEff on the patch
    // (updateFixedShearStressU). fssFaceU_ marks its faces, whose operator== moves the stored value (UbStored_).
    struct FixedShearStressU
    {
        std::string name;
        label start = 0;
        label count = 0;
        vector tau0{0, 0, 0};
    };
    std::vector<FixedShearStressU> fixedShearU_;
    std::vector<scalar>            fssDeltaCoeffs_;
    DeviceBuffer<label>            fssFaceU_;
    // nuEff(patchi) of the momentum transport model on U's boundary faces as it stands: nut's patch values from the last
    // correctNut plus nu(patchi), mu(patchi)/rho(patchi) of the registered rho on a compressible driver
    std::vector<scalar> patchNuEffNow();
    void updateFixedShearStressU();
    // fluxCorrectedVelocity on U (FluxCorrectedVelocityPatchField): 1 on its faces on the uncoupled boundary layout. Those
    // faces take zeroGradient's coefficients (bcType 0) and their value is held in ioStored with ioFresh set, so every
    // evaluation of U's boundary returns what OpenFOAM's evaluate stored; updateFluxCorrectedU forms it at every evaluate of
    // U from the cells and the boundary flux, and constrainHbyA leaves HbyA's cell value there (the patch is assignable)
    DeviceBuffer<label> fcMaskU_;
    bool                hasFluxCorrectedU_ = false;
    void updateFluxCorrectedU();
    // U's patch values with every fluxCorrectedVelocity face at its cell's value, for the kernels that form a patch's snGrad
    // as (U_b - U_c)*deltaCoeffs: the class does not override zeroGradientFvPatchField::snGrad(), which is zero whatever the
    // stored value holds (zeroGradientFvPatchField.H:136-139)
    void fluxCorrectedSnGradValuesU(DeviceBuffer<scalar>* ub);
    // pressurePIDControlInletVelocity on U (PressurePIDControlInletVelocityPatchField), one entry a patch on the uncoupled
    // boundary layout: its run of faces, their nf and Sf, the controller's entries, its two faceZones' internal faces
    // (owner, neighbour, interpolation weight, area, centre), and the controller's state, which OpenFOAM keeps in the
    // patch: Q, error and errorIntegral as the last update left them, their values at the time index's first update
    // (oldQ, oldError, oldErrorIntegral), and that time index. Rebuilt at U's updateCoeffs (updatePIDControlU).
    struct PidZoneFace
    {
        label own = 0;
        label nei = 0;
        scalar w = 0;
        scalar da = 0;
        vector cf{0, 0, 0};
    };
    struct PidControlU
    {
        std::string name;
        label start = 0;
        label count = 0;
        PressurePIDControlInletVelocityPatchField::Controls c;
        std::vector<vector> nf;
        std::vector<vector> Sf;
        std::vector<scalar> magSf;
        std::vector<PidZoneFace> up;
        std::vector<PidZoneFace> down;
        scalar Q = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        scalar oldQ = 0;
        scalar oldError = 0;
        scalar oldErrorIntegral = 0;
        long timeIndex = 0;
    };
    std::vector<PidControlU> pidU_;
    DeviceBuffer<label>      pidFaceU_;
    void setPidControlU(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U);
    void updatePIDControlU();
    // activeBaffleVelocity and activePressureForceBaffleVelocity on U (active_baffle_velocity_cpp.cuh): each baffle's
    // state and starting areas, the cells whose p an update reads (both sides of each pair, in order, abSideStart_ the
    // first of each baffle's), this solver's copy of the face areas the updates move (abG_, the constructor's g), the
    // cyclic interfaces abG_'s pair areas go to (refreshDeviceCyclicAreas), and each wall's first face on the uncoupled
    // boundary layout (abWallBnd_). Updated at U's first assembly of a time index (updateActiveBaffles).
    std::vector<activeBaffle::Baffle> activeBaffles_;
    std::vector<std::size_t>          abSideStart_;
    DeviceBuffer<label>               abSideCells_;
    DeviceBuffer<scalar>              abSideP_;
    FvGeometry                        abG_;
    std::vector<CyclicInterface>      abCyclics_;
    std::vector<label>                abWallBnd_;
    void setActiveBaffles(
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const std::vector<CyclicInterface>& cyclics);
    void updateActiveBaffles();
    // flux(U.oldTime()) and flux(U.oldTime().oldTime()) across the cyclic pairs on the areas as they stand
    // (cycFluxUold_, cycFluxUold2_): advanceTime's, and again after updateActiveBaffles moves the pair's areas
    void formPairOldFluxes();

public:
    // the entries a U patch's write() emits before `value` that only this solver holds, by patch name: fixedShearStress's
    // tau (fixedShearStressFvPatchVectorField.C:129-134), pressurePIDControlInletVelocity's controller entries and state
    // (pressurePIDControlInletVelocityFvPatchVectorField.C:351-371), the opening baffles' entries and open fraction
    // (activeBaffleVelocityFvPatchVectorField.C:292-302, activePressureForceBaffleVelocityFvPatchVectorField.C:370-383)
    std::map<std::string, std::string> UPatchStateEntries(int precision) const;

private:
    // DIGITAL-FILTER INLETS: each patch's generator (shared with its host patch field), its run of faces on the uncoupled
    // boundary layout, its geometry for initialise(), and the time index it last drew for. See updateDfmInlets.
    struct DfmInlet
    {
        std::shared_ptr<cpu::dfm::Generator> gen;
        label offset = 0;
        label count = 0;
        cpu::dfm::PatchData data;
        long lastIndex = -1;
    };
    std::vector<DfmInlet> dfm_;
    // ...and the DFSEM inlets, the same way (turbulentDFSEMInlet): their eddies seeded at the first draw
    struct DfsemInlet
    {
        std::shared_ptr<cpu::dfsem::Generator> gen;
        label offset = 0;
        label count = 0;
        cpu::dfsem::PatchData data;
        long lastIndex = -1;
    };
    std::vector<DfsemInlet> dfsem_;
    // ...and the turbulentInlet patches, the same way: the value each holds, blended once a time index
    struct TurbInlet
    {
        std::shared_ptr<cpu::turbulentInlet::State> state;
        label offset = 0;
        label count = 0;
        std::vector<vector> value;
    };
    std::vector<TurbInlet> turbInlet_;
    // a nearestCell sampler's interpolationScheme other than cell (mapped_interpolation.cuh): the cells and boundary
    // faces its stencil reads, the faces at their index in dbU_'s uncoupled layout
    struct MappedInterp
    {
        std::shared_ptr<mapped::SampleInterpolation> interp;
        DeviceBuffer<label> cells;
        DeviceBuffer<label> faces;
        std::string name;
        // the stencil's faces checked to hold a fixed value (interpolatedMappedU's first call)
        bool checked = false;
        // where this sampler's stencil cells and faces start in the pass's point snapshot (pointSnapCells_,
        // pointSnapFaces_)
        label snapCellAt = -1;
        label snapFaceAt = -1;
        bool active() const
        {
            return interp && interp->active();
        }
    };
    // ...and the mapped (nearestCell) U patches: each face's sampled cell, found once on the start's mesh
    struct MappedInlet
    {
        // the patch's index in the boundary: the family updates in boundary order (updateMappedFamilyU)
        label patch = -1;
        label offset = 0;
        label count = 0;
        DeviceBuffer<label> cells;
        std::vector<scalar> magSf;
        bool setAverage = false;
        vector average{0, 0, 0};
        MappedInterp interp;
    };
    std::vector<MappedInlet> mapped_;
    void updateMappedInlet(MappedInlet& in);
    std::vector<vector> interpolatedMappedU(MappedInterp& mi);
    // THE PASS'S POINT FIELD: every point-scheme sampler's stencil values as they stood at the pass's first point-scheme
    // update (mapped_interpolation.cuh, SampleInterpolation::values), each sampler's at its snapCellAt/snapFaceAt;
    // updateMappedFamilyU starts a pass
    DeviceBuffer<label> pointSnapCells_;
    DeviceBuffer<label> pointSnapFaces_;
    std::vector<vector> pointSnapCv_;
    std::vector<vector> pointSnapFv_;
    int  pointSamplers_ = -1;
    bool pointSnapValid_ = false;
    void stencilUValues(
        const DeviceBuffer<label>& cells,
        const DeviceBuffer<label>& faces,
        std::vector<vector>& cv,
        std::vector<vector>& fv);
    static MappedInlet mappedInletOf(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        const FvPatch& p,
        const PatchInfo& info,
        const MappedFixedValuePatchField& field,
        label offset);
    // ...and the timeVaryingMappedFixedValue U patches carrying a boundaryData time table: valueAt(time_) at every update of
    // U, from a copy of the host patch, which keeps the table
    struct TimeVaryingMappedU
    {
        label offset = 0;
        label count = 0;
        std::shared_ptr<const TimeVaryingMappedPatchField<vector>> field;
    };
    std::vector<TimeVaryingMappedU> tvMappedU_;
    void updateTimeVaryingMappedU();
    // ...and the outletMappedUniformInlet U patches: each outlet's faces on the uncoupled boundary layout and its fraction
    // and offset; set once a time index (outletMappedU_ last at outletMappedTime_)
    struct OutletMappedU
    {
        label offset = 0;
        label count = 0;
        std::vector<label> outletStart;
        std::vector<label> outletCount;
        std::vector<std::vector<scalar>> outletMagSf;
        // each outlet's Function1s (offset, fraction, timeDelay) and its history's key in outletMapHistories
        std::vector<OutletMappedUniformInletPatchField::Outlet> outlet;
        std::vector<std::string> historyKey;
        // the patch's uniformValue, null when absent
        std::shared_ptr<const Function1Of<vector>> uniformValue;
        std::string name;
    };
    std::vector<OutletMappedU> outletMappedU_;
    scalar outletMappedTime_ = 0;
    bool   outletMappedDone_ = false;
    void updateOutletMappedU();
    // ...and the mappedFlowRate U patches: each face's sampled face on the uncoupled boundary layout (nearestPatchFace on
    // the mappedPatch's samplePatch), its unit normal and area
    struct MappedFlowRateU
    {
        label offset = 0;
        label count = 0;
        std::vector<label> sampled;
        std::vector<vector> nf;
        std::vector<scalar> magSf;
    };
    std::vector<MappedFlowRateU> mappedFlowRateU_;
    void updateMappedFlowRateU();
    // ...and the rest of the family on U (unit MAP2): mappedMixed and mappedMixedField (kind Mixed), mappedFixedInternalValue
    // (InternalValue), mappedFixedPushedInternalValue (Pushed), mappedVelocityFlux (VelocityFlux), and mapped and mappedField
    // sampling by nearestPatchFace (Field: the pushed type's update without its write), on the uncoupled boundary layout of
    // dbU_. Each face's sampled face and its cell (nearestPatchFace), or its sampled cell (nearestCell, Pushed only)
    struct Mapped2U
    {
        enum Kind
        {
            Mixed,
            InternalValue,
            Pushed,
            VelocityFlux,
            Field
        };
        Kind kind = Mixed;
        std::string name;
        // the patch's index in the boundary (updateMappedFamilyU)
        label patch = -1;
        label offset = 0;
        label count = 0;
        // nearestPatchFace: the sampled faces on the uncoupled layout, their cells, unit normals and deltaCoeffs. nbrLater:
        // the sampled patch comes after this one, so a correctBoundaryConditions updates this patch before it evaluates the
        // sampled one, and an update that reads the sampled patch's values reads what the corrector's assignment
        // `U = HbyA - rAtU*fvc::grad(p)` left there (GeometricField::operator=, fvPatchField::operator=)
        std::vector<label> nbrFaces;
        DeviceBuffer<label> nbrCells;
        std::vector<vector> nbrNf;
        std::vector<scalar> nbrDelta;
        bool nbrLater = false;
        // mappedField and mappedMixedField sampling by nearestPatchFaceAMI or nearestFace (mapped::Stencil): the nbr* lists
        // above hold one ENTRY each, face i reading entries [rowStart[i], rowStart[i + 1]) weighted by rowW (none: zero);
        // the per-entry values (cells, assigned values, deltaCoeffs, weights) are summed with these weights, in entry
        // order from zero, as interpolateToSource sums (AMIInterpolationTemplates.C:34-80)
        bool stencil = false;
        std::vector<label> rowStart;
        std::vector<scalar> rowW;
        // nearestCell (Pushed): the cell each face samples, and the interpolation its scheme makes there
        DeviceBuffer<label> sampleCells;
        bool cellSampling = false;
        MappedInterp interp;
        // this patch's cells (a weightField reads them) and, for the internal-value kinds, the cells written with the face
        // whose value each takes: UIndirectList's assignment in face order leaves the last face's value on a repeated cell
        DeviceBuffer<label> myCells;
        DeviceBuffer<label> writeCells;
        DeviceBuffer<label> writeFaces;
        bool setAverage = false;
        vector average{0, 0, 0};
        std::vector<scalar> magSf;
        // Mixed: this side's patch deltaCoeffs and the weightField (0 none, 2 k)
        std::vector<scalar> myDelta;
        int weight = 0;
        // the sampled faces' values as the corrector's assignment leaves them (captureMapped2Assigned), and the SIMPLEC part
        // of that assignment (captureMapped2OldTerm), per face along the face normal
        std::vector<vector> assigned;
        std::vector<scalar> oldTerm;
    };
    std::vector<Mapped2U> mapped2U_;
    bool mapped2OldSet_ = false;
    bool mapped2Assigned_ = false;
    // U.oldTime() not yet created in this time step: the run's first step with no U_0 read (advanceTime). OpenFOAM creates
    // it inside the first fvm::ddt(U), after the fvMatrix constructor's updateCoeffs, so it holds the internal-value kinds'
    // cells as that update wrote them (updateMapped2U)
    bool UOldCreationPending_ = false;
    // the cells the first assembly's internal-value kinds rewrote, with their values as read: rhoSimpleStep makes
    // validate()'s boundary nut at that assembly, which OpenFOAM made before the time loop on the cells as read
    // (rhoSimpleFoam.C:64; kOmegaSSTBase.C:123)
    struct CellsAsRead
    {
        DeviceBuffer<label> cells;
        DeviceBuffer<scalar> values[3];
    };
    std::vector<CellsAsRead> cellsAsRead_;
    void updateMapped2U(
        bool atAssembly,
        const std::function<void(label)>& before);
    // the two lists above, mapped_ and mapped2U_, in one pass in boundary order
    void updateMappedFamilyU(bool atAssembly);
    bool mapped2ReadsAssigned() const;
    void captureMapped2OldTerm(
        const DeviceBuffer<scalar>& drAtU,
        DeviceBuffer<scalar>* const g[3]);
    void captureMapped2Assigned(
        const DeviceBuffer<scalar>& rAtU,
        DeviceBuffer<scalar>* const g[3],
        const DeviceBuffer<scalar>& pb);
public:
    // mappedPatchBase's NEARESTPATCHFACE sampling of one patch on another of the same mesh (mappedPatchBase.C:380-449): the
    // index, within the sampled patch, of the face each face's centre plus the offset lands on. Public for rhoSimpleFoam's
    // driver, which resolves the coupled thermal conditions' pairs with it (coupleThermalPatches)
    static std::vector<label> nearestPatchFaces(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const FvPatch& p,
        const PatchInfo& info,
        const std::vector<FvPatch>& patches);
private:
    bool dfmAdjustTimeStep_ = false;
    // setSteadyInletClock's: set = a steady driver hands the inlets its iteration's index and deltaT
    bool   steadyInletClock_ = false;
    long   steadyInletIndex_ = -1;
    scalar steadyInletDeltaT_ = 0;
    void updateDfmInlets();
    // setOldLevelsRestart's deltaT0, which the first advanceTime takes where deltaT_ is still 0; 0 = none (a cold start, whose
    // first step bootstraps to Euler as backwardDdtScheme does while timeIndex < 2)
    scalar restartDeltaT0_ = 0;
    // setOldLevelsRestart was called and the first advanceTime has not run: a level it was not given is copied from the field
    // there
    bool   restartSeedPending_ = false;
    // ages `older` from `old` by swapping the buffers: the same doubles with one copy fewer, `old` then left for its own
    // copy from the field
    void ageLevel(
        DeviceBuffer<scalar>& older,
        DeviceBuffer<scalar>& old);
    DeviceBuffer<scalar> ReThetatOld_, ReThetatOld2_, gammaIntOld_, gammaIntOld2_;   // kOmegaSSTLM transition old-time
    DeviceBuffer<scalar> Uddt0_[3], kddt0_, e2ddt0_, ReThetatddt0_, gammaIntddt0_;   // CrankNicolson stored old ddt (per variable); allocated only for CN
    // Momentum-predictor outputs, shared with the pressure-velocity phase (PIMPLE foundation: solveMomentumPredictor()
    // fills them once per outer corrector; correctPressureVelocity() reads them). Members so both phases see them + to
    // avoid per-step reallocation. mDiagR/mUp/mLo = relaxed momentum matrix; iC/bCb = per-component boundary coeffs;
    // relaxSrc = relaxed momentum source (feeds both the predictor solve AND H()/HbyA).
    DeviceBuffer<scalar> mDiagR, mUp, mLo;
    DeviceBuffer<scalar> iC[3], bCb[3], relaxSrc[3];
    DeviceBuffer<scalar> gx, gy, gz;   // gradient workspace: grad(U) in the predictor, reused as grad(p) in the pressure phase
    // this assembly made grad(p) at the sources (no coupled interface), and it goes back after the pressure phase
    bool gradPMadeLate_ = false;
    void releaseGradPAfterPressure();
    DeviceBuffer<scalar> ReThetat_, gammaInt_, gammaIntEff_;                   // kOmegaSSTLM transition fields
    DeviceBuffer<scalar> dnutBndWall_;                                          // persistent Spalding wall-nut (SA warm seed)
    DeviceBuffer<scalar> nuConst_, zeroSrc_, zeroBndU_;
    // the unit cell vector: deviceOnes' cached one, which the turbulence solves take too
    const DeviceBuffer<scalar>& ones_;
    // nuEff += nu: nuConst_, or the uniform nu while it is not held
    void addNuConst(
        DeviceBuffer<scalar>& nuEff) const;
    // the block of zeros the unwritten all-zero boundary state arrays and zeroBndU_ view, and the check at every step's end
    // that it still holds zeros: a kernel that wrote through a view stops the run by name
    DeviceBuffer<scalar> stateZero_;
    void checkStateZero();
    // what the build shared or left out: the boundary arrays as views of one upload, pcorr's boundary, the boundary face
    // centres
    bool persistAliased_ = false;
    bool persistPcorr_ = false;
    bool persistCodedCf_ = false;

    // Compressible state (rhoSimpleFoam). compressible_ stays false for every incompressible case, so
    // none of this is reachable from the existing solvers and the steady/PIMPLE paths are untouched.
    bool compressible_ = false;
    ThermoCoeffs tc_{};
    RhoSimpleControls rc_{};
    DeviceThermo th_{};
    DeviceBoundary dbHe_{};
    DeviceBuffer<scalar> pD_, pU_, pL_, diagCp_, bp_;            // persistent pressure matrix (graph-stable addresses);
                                                                 // pL_ is filled only where it can differ from pU_ (transonic)
    DeviceBuffer<label>  bndIsWall_, adjustMask_;              // wall mask (true boundary nut); adjustPhi adjustable mask
    // kEpsilon: 1 on boundary faces whose 0/nut BC is 'calculated'. OF fills those by field assignment
    // (Cmu*k_b^2/eps_b) rather than extrapolating the cell, and the two differ by >12x at a fixed-k inlet.
    DeviceBuffer<label>  nutCalcMask_;
    // OF fvMesh::movePoints does storeOldVol(V()) BEFORE moving: the ddt source needs V^{n-1} while the
    // diagonal uses V^n. Empty on a fixed mesh, where both are the same buffer and nothing changes.
    DeviceBuffer<scalar> Vold_;
    // V0 for a transported scalar's fvm::ddt (k, epsilon, omega, nuTilda, sigma, ReThetat, gammaInt, a tracer): Vold_ once
    // the mesh has moved, else null (V0 is V). Those solves took V, so on movingCone under kOmegaSST, three steps at 5e-6, k
    // was 4.2e-3 off OpenFOAM at the first step (1.8e-2 in a cell) and nut 4.7e-2, against 1.1e-10 and 3.5e-9 on the same
    // case on a static mesh. CONTROL BRAE_CONTROL_SCALAR_DDT_CURRENT_VOLUME=1: V, as before.
    const DeviceBuffer<scalar>* oldVolumes() const
    {
        static const bool currentVolume = std::getenv("BRAE_CONTROL_SCALAR_DDT_CURRENT_VOLUME") != nullptr;
        return (Vold_.size() && !currentVolume) ? &Vold_ : nullptr;
    }
    // V00, backward's weight on the old-old level on a moving mesh, rDeltaT*(coefft0*psi0*V0 - coefft00*psi00*V00)
    // (backwardDdtScheme.C fvmDdt, mesh().moving()): V0 as storeOldVol last found it (fvMesh.C:164-219), made from V0 the
    // first time (fvMeshGeometry.C V00()). brae weighted both old levels by V0. Null under any other scheme and on a static
    // mesh. CONTROL BRAE_CONTROL_BACKWARD_V00_AS_V0=1: null, V0 for both, as before.
    DeviceBuffer<scalar> Vold2_;
    long vOldIndex_ = -1;   // fvMesh::curTimeIndex_: the time index the old volumes were last stored at
    const DeviceBuffer<scalar>* oldOldVolumes() const
    {
        static const bool asV0 = std::getenv("BRAE_CONTROL_BACKWARD_V00_AS_V0") != nullptr;
        return (ddtScheme_ == DdtScheme::backward && Vold2_.size() && Vold_.size() && !asV0) ? &Vold2_ : nullptr;
    }
    // ...and CrankNicolson's, its ddt0's weight on vf.oldTime().oldTime() on a moving mesh (CrankNicolsonDdtScheme.C fvmDdt,
    // mesh().moving(): (rDtCoef0*(V0*psi0 - V00*psi00) - V00*offCentre(ddt0))/V0). Null on a static mesh. brae updated
    // ddt0 in the static form. CONTROL BRAE_CONTROL_CN_DDT0_STATIC_FORM=1: null, the static form, as before
    const DeviceBuffer<scalar>* cnOldOldVolumes() const
    {
        static const bool staticForm = std::getenv("BRAE_CONTROL_CN_DDT0_STATIC_FORM") != nullptr;
        return (ddtScheme_ == DdtScheme::CrankNicolson && Vold2_.size() && Vold_.size() && !staticForm) ? &Vold2_ : nullptr;
    }
    // The divergence of the ABSOLUTE flux, fvc::div(fvc::absolute(phi, U)) = div(phi + mesh.phi()), into divU, and true,
    // on a mesh whose flux has been made relative; false (divU untouched) on a static one. kEpsilon's and kOmegaSST's
    // (2/3)divU term takes it (kEpsilon.C, kOmegaSSTBase.C:517-519); brae's took the relative flux's, which on a deforming
    // mesh is off by div(mesh.phi()). The flux is made absolute on copies, every stored place (applyMeshPhi), so the live
    // relative flux is not touched. CONTROL BRAE_CONTROL_DIVU_RELATIVE_FLUX=1: false, the relative flux's, as before.
    bool absoluteDivU(DeviceBuffer<scalar>& divU);
    std::vector<label> patchStart_;   // DeviceBoundary face offset per patch
    // kLowReWallFunction on k (updateKLowReWall): each such face's index among the boundary faces, its coefficients and its
    // wall distance, and the patches they come from; empty when no k patch carries one
    // nutTabulatedWallFunction's u+ values (ctl_.nutTableData), uploaded at the first wall-nut evaluation
    DeviceBuffer<scalar>         nutTableData_;
    // nutkRoughWallFunction (applyNutkRoughWall): each such face's index among the boundary faces and its entries
    DeviceBuffer<label>             nutkRoughFace_;
    DeviceBuffer<NutkRoughFaceCase> nutkRoughCo_;
    void applyNutkRoughWall(DeviceBuffer<scalar>& nutBnd);
    DeviceBuffer<label>          kLowReFace_;
    DeviceBuffer<KLowReWallCase> kLowReCo_;
    DeviceBuffer<scalar>         kLowReY_;
    std::vector<std::pair<std::size_t, KLowReWallCase>> kLowRePatches_;
    void setKLowReWallY(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp);
    void updateKLowReWall(DeviceBuffer<scalar>* stored);
    DeviceBuffer<scalar> nutBndFile_;   // nut's own boundaryField (OF reads nut_b from here, not cells)
    SpaldingFaceControls spaldingControls_;   // each nutUSpaldingWallFunction patch's own tolerance and maxIter, per boundary face
    // each boundary face's nut wall function's own Cmu^0.25, kappa, E, yPlusLam and nutUBlended n (NutWallFaceCoeffs), from
    // its nut patch, built once at start-up: the nutk, atmNutk, nutU, nutUSpalding and nutUBlended kernels read them per face
    NutWallFaceCoeffs nutFaceCo_;
    // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each boundary face's own law (nutWallLawCaseOf), so
    // two walls with their own entries each run theirs; empty when the walls carry none of the three
    DeviceBuffer<NutWallLawCase> nutLawFace_;
    // atmNutkWallFunction's z0 per boundary face (ctl_.atmNutk.z0Bnd points here), and the faces of the atmospheric wall
    // functions whose z0 is a table of time: wall_.wfAtmZ0's (atmEpsilon, atmOmega), this array's (atmNutk) and nutLawFace_'s
    // (atmNut, atmNutU), each rewritten at the step's time by applyAtmZ0Time
    DeviceBuffer<scalar> atmNutkZ0Bnd_;
    std::vector<AtmZ0Slot> atmWallZ0Slots_;
    std::vector<AtmZ0Slot> atmNutkZ0Slots_;
    std::vector<AtmZ0Slot> nutLawZ0Slots_;
    void applyAtmZ0Time();
    bool hasNutCalc_ = false;
    bool hasNutFixed_ = false;
    DeviceBuffer<label> nutCalcSel_;   // complement of nutCalcMask_ (0 on calc faces), for deviceSelectFixedFlux
    DeviceBuffer<label> nutFixedMask_;   // 0 where nut's BC fixes a value on a non-wall patch
    // nut's own condition on every boundary face of a patch that is not a wall (NutPatchKind, NutPatchUntouched on a wall's
    // faces), and the value that condition holds there (the fixedValue's value, the inletOutlet's inletValue, the
    // freestream's freestreamValue): what correctNut's nut_.correctBoundaryConditions() evaluates (nonWallNutPatches).
    // Empty without a nut field
    DeviceBuffer<label> nutPatchKind_;
    DeviceBuffer<scalar> nutPatchRef_;
    DeviceBuffer<scalar> bndY_, nuBndConst_;                    // nearWallDist y per boundary face; nu over bnd faces
    // Compressible only: per-boundary-face rho and laminar mu, refreshed each outer iteration from the
    // boundary p/he. OF gets these from rho.boundaryField()[patchi] and transport_.mu(patchi); they feed
    // muEff_b = mu_b + rho_b*nut_b and the kinematic nu_b = mu_b/rho_b the wall functions ask for.
    // SIMPLEC: (rAtU - rAU) for the HbyA correction, rho*(rAtU - rAU) for the FLUX correction on the
    // compressible path (OF pcEqn.H). Identical buffers when incompressible.
    DeviceBuffer<scalar> drAtUFlux_;
    scalar eTol_ = 1e-10, eRelTol_ = 0.0;
    bool   eUseGS_ = false;
    SolverNorm eNorm_;
    DeviceBuffer<scalar> rhoBnd_, muBnd_, nuWallBnd_;
    // T at boundary faces, refreshed from he_b immediately before the boundary properties that consume
    // it -- OF heRhoThermo::calculate establishes T_b once per patch and then evaluates rho/mu/alphah
    // from it, rather than re-inverting he_b inside each one.
    DeviceBuffer<scalar> TBnd_;
    // the radiation fvOption's model (enableRadiation), T's patch values as its correct() reads them, and the iteration's
    // runTime.timeIndex()
    std::shared_ptr<radiation::DeviceP1> radiation_;
    DeviceBuffer<scalar> radTb_;
    long radiationTimeIndex_ = 0;
    // OF's fvPatchField::fixesValue(), captured from the T boundary at set-up: 1 where T is PRESCRIBED,
    // with the prescribed value alongside. Those faces keep T_b exact and have he_b re-derived from the
    // live p_b every correct(), instead of inverting an he_b frozen at the initial pressure.
    DeviceBuffer<label>  TFixMask_;
    DeviceBuffer<scalar> TFixBnd_;
    DeviceBuffer<label>  TInverted_;
public:
    // Both vectors are in DeviceBoundary face order and must be dbHe_.n long, or they are ignored.
    void setFixedBoundaryT(const std::vector<label>& mask, const std::vector<scalar>& value)
    {
        if (mask.size() != value.size()) return;
        TFixMask_.copyFrom(mask);
        TFixBnd_.copyFrom(value);
    }
    // 1 on the faces whose T patch does not fix its value, which the EEqn's thermo.correct() inverts from their own T_b
    // (deviceThermoTBoundary's `inverted`); DeviceBoundary face order
    void setInvertedBoundaryT(const std::vector<label>& mask) { TInverted_.copyFrom(mask); }
    // The thermo constructor's calculate on those faces, seeded with T_b (TbStart, or for hConst the closed form of he_b),
    // heRhoThermo.C:102-142; ThermoTStop where OpenFOAM's stops. CONTROL BRAE_CONTROL_THERMO_START_BOUNDARY_UNINVERTED=1
    void thermoConstructBoundary(const std::vector<scalar>& TbStart)
    {
        if (!compressible_ || TInverted_.size() != static_cast<std::size_t>(dbHe_.n)) return;
        static const bool unInverted = [] {
            const bool on = std::getenv("BRAE_CONTROL_THERMO_START_BOUNDARY_UNINVERTED") != nullptr;
            if (on) std::printf("CONTROL BRAE_CONTROL_THERMO_START_BOUNDARY_UNINVERTED INJECTED: the thermo's "
                                "construction inverts the cells only, not T_b where T's patch does not fix it\n");
            return on;
        }();
        if (unInverted) return;
        if (tc_.model == ThermoModel::liquidH2O)
        {
            // the liquid's Newton is brae's own (nsrds_functions.cuh); OpenFOAM's negative-seed stop comes before any step
            if (TbStart.size() != static_cast<std::size_t>(dbHe_.n)) return;
            const std::vector<label> inv = TInverted_.host();
            for (std::size_t i = 0; i < TbStart.size(); ++i)
            {
                if (inv[i] && TbStart[i] < 0)
                    throw ThermoTStop(1, "boundary face " + std::to_string(i), TbStart[i], 0, 0, 0, 0, 0);
            }
            return;
        }
        DeviceBuffer<scalar> Tb;
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, Tb);
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, Tb, &TInverted_);
    }
    // An `expression` PatchFunction1 on a T patch (uniformFixedValue `uniformValue { type expression; ... }`): the
    // parsed function, owned by the driver's T field; the fvPatch, for its face cells and deltaCoeffs; and the
    // patch's first face in the flat boundary arrays. rhoSimpleStep evaluates each one where OpenFOAM's EEqn does.
    struct TExpressionPatch
    {
        label                     bndOffset = 0;
        const FvPatch*            fvp       = nullptr;
        const PatchExprFunction1* fn        = nullptr;
    };
    // After setFixedBoundaryT and setCompressible: every face of each patch must be a fixed-value T face of dbHe_.
    void setTExpressions(const std::vector<TExpressionPatch>& patches);
    // A `table` uniformValue under uniformFixedValue on a T patch: the Function1 and the patch's faces in the flat
    // boundary arrays. rhoSimpleStep evaluates it where it evaluates the expressions, uniform over the patch
    // (uniformFixedValueFvPatchField.C:171-182, `operator==(refValueFunc_->value(t))`). The same precondition.
    struct TTablePatch
    {
        label     bndOffset = 0;
        label     nFaces    = 0;
        Function1 fn;
    };
    void setTTables(const std::vector<TTablePatch>& patches);
    // outletMappedUniformInletHeatAddition on a T patch (unit MAP2): its faces and its outlet's in the flat boundary arrays,
    // the outlet's face areas, the constant Q and the clamp. rhoSimpleStep updates it where it evaluates the expressions.
    // The same precondition
    struct THeatAdditionPatch
    {
        label               bndOffset = 0;
        label               nFaces = 0;
        label               outletOffset = 0;
        label               outletFaces = 0;
        std::vector<scalar> outletMagSf;
        scalar              Q = 0;
        scalar              TMin = 0;
        scalar              TMax = 5000;
    };
    void setTHeatAddition(const std::vector<THeatAdditionPatch>& patches);
    // The time uniformFixedValue::updateCoeffs hands the function (timeOutputValue) and deltaT, read by the T
    // expressions' time() and deltaT() only; time_ (uniformTotalPressure, the coded BCs) is not touched.
    void setExpressionTime(
        scalar t,
        scalar deltaT)
    {
        exprTime_ = t;
        exprDeltaT_ = deltaT;
    }
    // The thermal conditions on T (thermal_patch_fields.cuh), each parsed with its first face in the flat boundary arrays.
    // After setFixedBoundaryT and setCompressible: the mixed four must be mixed faces of dbHe_, totalTemperature fixed-value
    // T and energy faces, inletOutletTotalTemperature inletOutlet ones.
    // pPrevIterRegistered: whether p is a relaxed field (solution::relaxField("p")), so that pPrevIter is registered and
    // kappaMethod lookup may name it
    void setThermalPatches(
        std::vector<ThermalPatch> patches,
        bool pPrevIterRegistered = false);
    // fixedRho on the solver's registered rho: its faces in the flat boundary arrays and the values they hold for the whole
    // run (rhoSimpleFoam never updates rho's patches, and assignment leaves a fixedValue patch as it is). After
    // revalidateAfterThermo has seeded the registered rho from the rho file
    void setFixedRho(
        std::vector<label> faces,
        std::vector<scalar> values);
    // maxwellSlipU on U (MaxwellSlipUPatchField, fv_patch_field.cuh): its first face in the flat boundary arrays, its
    // accommodation coefficient, wall velocity, and the value it was read with
    struct MaxwellSlipPatch
    {
        std::string name;
        label bndOffset = 0;
        label nFaces = 0;
        scalar accommodationCoeff = 1;
        bool thermalCreep = false;
        std::vector<vector> Uwall;
        std::vector<vector> value;
    };
    // After the device boundary is built: the faces must be U's partialSlip faces (slipFraction, slipRef)
    void setMaxwellSlip(std::vector<MaxwellSlipPatch> patches);
    const std::vector<MaxwellSlipPatch>& maxwellSlipPatches() const
    {
        return maxwell_;
    }
    // patch i's valueFraction and refValue as its last update left them, which maxwellSlipUFvPatchVectorField::write emits
    // before the value (.C:195-216)
    void maxwellSlipState(
        std::size_t i,
        std::vector<scalar>& valueFraction,
        std::vector<vector>& refValue) const;
private:
    // updateCoeffs of maxwellSlipU where U's updates run it (.C:148-192), from mu, rho and psi on the patch as they stand
    void updateMaxwellSlipU();
    std::vector<MaxwellSlipPatch>    maxwell_;
    DeviceBuffer<label>              maxwellMask_;        // 1 on a maxwellSlipU face
    DeviceBuffer<label>              maxwellCells_;       // ...their faces' cells, patch after patch
    DeviceBuffer<scalar>             UbMaxwell_[3];       // U's values on those faces as the last evaluate left them
    // outletMachNumberPressure on p (OutletMachNumberPressurePatchField, mach_number_patch_fields.cuh), set up with the
    // other p conditions (setPressureFamily...): each patch's run of faces in the flat boundary arrays, its entries and
    // areas, and the old-time patch values its updates read (pOld, UOld). Updated where pEqn.H's matrix construction and
    // the pressure limit's p.correctBoundaryConditions() run it (updateOutletMachP)
    struct OutletMachP
    {
        std::string name;
        label start = 0;
        label count = 0;
        OutletMachNumberPressureCoeffs c;
        std::vector<scalar> magSf;
        std::vector<scalar> pOld;
        std::vector<vector> UOld;
    };
    std::vector<OutletMachP> outletMachP_;
    bool outletMachFirst_ = true;   // no update yet in this process: p's and U's old levels are not created yet
    // stage 0: the start of an iteration (the old levels stored); 1: the pressure matrix's construction; 2: the limit's
    // evaluate
    void updateOutletMachP(int stage);
    // U's patch values as they stand (deviceBCValue, the stored values on the mixed faces), on the host
    std::vector<vector> UPatchValuesNow() const;
    // supersonicFreestream on U (SupersonicFreestreamPatchField): each patch's run of faces, its entries and its normals;
    // updated where UEqn's matrix construction and pEqn.H's U.correctBoundaryConditions() run it, from p's patch values pb
    // (updateSupersonicFreestreamU)
    struct SupersonicU
    {
        std::string name;
        label start = 0;
        label count = 0;
        SupersonicFreestreamCoeffs c;
        std::vector<vector> nf;
        std::vector<label> faceCells;
    };
    std::vector<SupersonicU> supersonicU_;
    DeviceBuffer<label>      supersonicCells_;   // their faces' cells, patch after patch
    void updateSupersonicFreestreamU(const DeviceBuffer<scalar>& pb);
    void evaluateTExpressions();
    // updateCoeffs of the thermal conditions where the EEqn's construction runs it, on alphaEff's patch values as this
    // EEqn assembles them
    void updateThermalPatches(const DeviceBuffer<scalar>& alphaEffBnd, const DeviceBuffer<scalar>& rhoBnd);
    std::vector<ThermalPatch>        thermal_;
    DeviceBuffer<label>              thermalFaceCells_;   // every thermal face's cell, patch after patch, then the coupled
                                                          // conditions' neighbours' face cells
    // the boundary faces whose qr the conditions naming it read (ThermalPatch::qrOff, qrNbrOff): gathered from the
    // radiation model's qr beside thermalFaceCells_' T, in the same copy; empty when no condition names qr
    DeviceBuffer<label>              thermalQrFaces_;
    DeviceBuffer<label>              fixedRhoFaces_;      // setFixedRho
    DeviceBuffer<scalar>             fixedRhoValues_;
    // rho_b on the fixedRho faces back to their values, where the registered rho is assigned from thermo's
    void holdFixedRho();
    DeviceBuffer<label>              mixedHoldMask_;      // dbHe_.mixedMask less the faces whose T does not fix its value
    // the faces of the thermal conditions carrying useImplicit (ThermalPatch::useImplicit), 1 on each, over dbHe_'s faces:
    // left out of the energy matrix's boundary diagonal and source at its solve (setThermalPatches). Empty: none
    DeviceBuffer<label>              heImplicitOut_;
    std::vector<TExpressionPatch>    tExpr_;
    std::vector<TTablePatch>         tTable_;
    std::vector<THeatAdditionPatch>  tHeat_;
    void updateTHeatAddition();
    // he_b = HE(p_b, T_b) and T_b on the fixed-value faces [off, off + Tw.size()) (fixedEnergyFvPatchScalarField.C:105-109)
    void setFixedPatchT(
        std::size_t off,
        const std::vector<scalar>& TwNew);
    std::vector<DeviceBuffer<label>> tExprFaceCells_;
    scalar exprTime_ = std::numeric_limits<scalar>::quiet_NaN();
    scalar exprDeltaT_ = std::numeric_limits<scalar>::quiet_NaN();
    // The BOUNDARY half of the solver's own `rho` field -- the one OF relaxes. rhoBnd_ above is
    // thermo.rho() at the boundary, recomputed fresh from p_b and T_b every time it is asked for, which
    // is right for everything that reads thermo.rho() (nu(patchi), alphaEff(patchi), the turbulence
    // model). It is WRONG for `phiHbyA = fvc::interpolate(rho)*fvc::flux(HbyA)`, which reads the solver's
    // rho field, and that field is assigned once per outer iteration and then relaxed.
    DeviceBuffer<scalar> rhoBndP_, rhoBndPPrev_;
    // rhoSimpleStep: T's patch value on its inletOutlet faces as the EEqn's assembly evaluated it, which thermo.correct()
    // keeps until the next EEqn (holdInletOutletT). Empty until the first energy assembly.
    DeviceBuffer<scalar> TioHeld_;
    void holdInletOutletT(DeviceBuffer<scalar>& TBnd) const;
    // rhoSimpleStep, heRhoThermo: thermo's boundary rho as the EEqn's thermo.correct() made it, from the p of that moment
    // (heRhoThermo.C calculate), which pEqn.H's `rho = thermo.rho()` then hands the registered rho
    DeviceBuffer<scalar> rhoBndEEqn_;
    // The boundary rho the turbulence model reads: its rho_, the solver's registered and relaxed field (rhoBndP_), on
    // rhoSimpleStep's update points; thermo's (rhoBnd_) otherwise
    const DeviceBuffer<scalar>& turbulenceRhoBnd() const;
    // heRhoThermo's registered thermo:rho on the boundary, as OpenFOAM's registry holds it at an update of U's patches: the
    // last EEqn's thermo.correct() made it (rhoBndEEqn_), and before the first the thermo's construction (rhoBnd_, the
    // step top's from the start's p and T). Refuses where the driver does not keep it (not heRhoThermo, or not on
    // rhoSimpleStep's update points)
    const DeviceBuffer<scalar>& thermoRhoBoundary(const std::string& patch) const;
    // BRAE_PTRACE: which SIMPLE iteration the pressure stage trace is on. Advanced once per call to
    // correctPressureVelocity, read by the pre-limit dump, so P0..P6 of one iteration share an index.
    int pTraceIt_ = 0;
    // pEqn.relax() source (D - D0)*p. Absolute, so it is added to bp_ AFTER deviceFoldPressure (which
    // multiplies divPhi by the cell volume); a member so the fold site can see it.
    DeviceBuffer<scalar> pRelaxSrc_;
    // flowRateInletVelocity, BOTH forms: OF recomputes avgU = -flowRate/gSum(rho*magSf) every updateCoeffs,
    // so it moves with the solution. frMagSf_ is magSf masked to the flowRate patches (0 elsewhere), making
    // the patch sum a single dot product against the live boundary rho; frN_ holds the outward normals.
    // The DIVISOR depends on the form and on whether a rho field is registered
    // (flowRateInletVelocityFvPatchVectorField.C:201-238), so each patch carries which it is:
    //   volumetric, or `rho none`      -> gSum(magSf)                 (.C:208-210, rho is literally one{})
    //   mass, rho registered           -> gSum(rho_b*magSf)           (.C:215-220) -- the compressible arms
    //   mass, no rho, rhoInlet given   -> rhoInlet*gSum(magSf)        (.C:233)     -- the incompressible arms
    //   mass, no rho, no rhoInlet      -> OpenFOAM FatalErrors        (.C:225-231)
    // thermoRho: the entry names `rho thermo:rho` (flowRateDensity), which the update takes from thermoRhoBoundary()
    struct FlowRatePatch { scalar mdot; bool isMass; scalar rhoInlet; std::string name; bool thermoRho = false; };
    std::vector<FlowRatePatch> frPatches_;
    std::vector<DeviceBuffer<scalar>> frMagSf_;
    DeviceBuffer<scalar> frNx_, frNy_, frNz_;
    // turbulentIntensityKineticEnergyInlet / turbulentMixingLength*Inlet: per-face masks + coefficients so
    // the inlet k and epsilon|omega can be REBUILT each outer iteration, as OF's updateCoeffs does. Frozen
    // set-up values are exact only when the inlet U never moves; flowRateInletVelocity moves it.
    DeviceBuffer<label>  tiMask_;      // 1 where k has a turbulentIntensityKineticEnergyInlet face
    DeviceBuffer<scalar> tiIntensity_;
    DeviceBuffer<label>  mlMask_;      // 1 = epsilon, 2 = omega
    DeviceBuffer<scalar> mlLength_;
    DeviceBuffer<scalar> mlCmu_;       // each dissipation inlet face's own Cmu (TurbulentInletMasks::mlCmu)
    bool hasTurbInlet_ = false;
    bool hasFlowRate_ = false;
    // flowRateInletVelocity's updateCoeffs, at OpenFOAM's point for it: the momentum assembly.
    void updateFlowRateInlets();
    DeviceBuffer<label>  wfBndIdx_;   // wall-face -> boundary-face index (built once)
    DeviceBuffer<scalar> wfNu_;       // nu = mu_b/rho_b gathered onto wall faces, for omegaWallFunction/G0
    DeviceBuffer<scalar> nutBndAll_;  // nut at boundary faces (wall-function value on walls), for alphat_b
    DeviceBuffer<scalar> prtBnd_;     // per-face Prt: the alphatWallFunction's on its patches, the model's elsewhere
    // alphat's thermal conditions (setAlphatThermal): per boundary face the kind, Jayatilleke's coefficients,
    // convectiveHeatTransfer's L, and alphat's patch value as the last update left it (the file's until validate())
    DeviceBuffer<label> alphatThermal_;
    DeviceBuffer<AlphatJayatillekeCase> alphatJay_;
    DeviceBuffer<scalar> alphatConvL_;
    DeviceBuffer<scalar> alphatThermalB_;
    bool anyAlphatThermal_ = false;
    bool alphatThermalValidated_ = false;
    // EddyDiffusivity::correctNut's alphat_.correctBoundaryConditions() on the thermal conditions' faces, from the fields as
    // they stand: validate()'s, then every turbulence correction's
    void updateAlphatThermal();
    // alphaEff(patchi) on the thermal conditions' faces: CpByCpv*(alpha_w + alphat_w) with alphat_w their own value
    void alphaEffThermalPatches(DeviceBuffer<scalar>& alphaEffBnd) const;
    // any inletOutlet U patch present -> HbyA must keep its extrapolated boundary there (constrainHbyA
    // skips assignable patches, and inletOutlet is one). Costs three zero-gradient evaluations per
    // corrector, so it is gated on the case actually having such a patch.
    bool   hasInletOutletU_ = false;
    // U's assignable fixedGradient faces (1) on the uncoupled boundary layout: HbyA's patch value there is its cell's
    bool   hasFixedGradientU_ = false;
    DeviceBuffer<label> fgHbyAMaskU_;
    // U's permeableAlphaPressureInletOutletVelocity faces (1) on the uncoupled boundary layout and their unit normals:
    // refValue and valueFraction rebuilt from the flux at every update (updatePermeableU), HbyA's patch value its cell's
    // (the patch is assignable)
    bool   hasPermeableU_ = false;
    DeviceBuffer<label>  permMaskU_;
    DeviceBuffer<scalar> permNx_;
    DeviceBuffer<scalar> permNy_;
    DeviceBuffer<scalar> permNz_;
    // ...of which pressureInletOutletParSlipVelocity faces (permMaskU_ 2), whose refValue also takes U's cells
    bool   hasParSlipU_ = false;
    // U's pressure-driven velocity inlet faces (PressureFluxVelocityPatchField) on the uncoupled boundary layout: the
    // kind (PressureFluxKind, 0 elsewhere), the unit normals and inletDirection; refValue and valueFraction rebuilt from
    // the flux at every update (updatePressureFluxU), HbyA's patch value its cell's (every kind is assignable). The
    // pressureInletUniformVelocity patches' runs of faces are summed in face order, as gSum does.
    bool   hasPressureFluxU_ = false;
    DeviceBuffer<label>  pfKindU_;
    // 1 on the faces of the three fixedValue kinds (pressureInlet, pressureInletUniform, pressureDirectedInlet): their
    // updateCoeffs moves the stored value (operator==), which the momentum assembly's fvc::grad(U) reads (UbStored_)
    DeviceBuffer<label>  pfFixedU_;
    bool pfHasFixedKind_ = false;   // any face of the three fixedValue kinds
    DeviceBuffer<label>  pfMaskU_;
    DeviceBuffer<scalar> pfN_[3];
    DeviceBuffer<scalar> pfDir_[3];
    DeviceBuffer<label>  pfUniformStart_;
    DeviceBuffer<label>  pfUniformCount_;
    // p's fixedFluxExtrapolatedPressure faces (1) on the uncoupled boundary layout where constrainHbyA leaves HbyA's own
    // extrapolated value though U is not assignable (constrainHbyA.C:56-67, constrainHbyATakesU)
    bool   hasFfepP_ = false;
    DeviceBuffer<label>  ffepMaskP_;
    // U's flow-rate outlets and extrapolated flowRateInletVelocity patches (ScaledProfileVelocityPatchField), one entry a
    // patch on the uncoupled boundary layout: its run of faces, the clipping sign, the rate, a mass rate's fallback
    // density, and for a matched outlet its inlet patch's run; refValue rebuilt from the cells at every update
    // (updateScaledProfileU). spMass_ and spRhoFallback_ are the host's copies, for the update's refusals.
    bool   hasScaledProfileU_ = false;
    std::vector<std::string> spName_;
    std::vector<label>   spMass_;
    std::vector<scalar>  spRhoFallback_;
    std::vector<label>   spMatched_;
    // the faces (start, count) of those whose entry names `rho thermo:rho`, and the density the update weights by there
    // (rhoBndP_ elsewhere, thermoRhoBoundary() on them)
    std::vector<std::pair<label, label>> spThermoRho_;
    DeviceBuffer<scalar> spRho_;
    DeviceBuffer<label>  spStart_;
    DeviceBuffer<label>  spCount_;
    DeviceBuffer<scalar> spSign_;
    DeviceBuffer<scalar> spRate_;
    DeviceBuffer<label>  spMassD_;
    DeviceBuffer<scalar> spRhoFallbackD_;
    DeviceBuffer<label>  spInStart_;
    DeviceBuffer<label>  spInCount_;
    DeviceBuffer<scalar> spN_[3];
    DeviceBuffer<label>  spFaceU_;   // 1 on every face of these patches, on the uncoupled boundary layout (UbStored_)
    // U's swirlFlowRateInletVelocity faces: 1 in swMask_, and the condition's two terms there (axisHat ^ omega*(Cf - origin)
    // in swTang_, n*avgU in swNormal_), for a compressible driver's update, refValue = swTang_ + swNormal_/rho_b
    // (updateSwirlFlowRateMassU). Empty without such a patch.
    bool hasSwirlFlowRateU_ = false;
    // ...the faces of those naming `rho thermo:rho`, and the rho their update divides by (updateSwirlFlowRateMassU)
    std::vector<FaceRange> swThermoRho_;
    DeviceBuffer<scalar>   swRhoNamed_;
    DeviceBuffer<label>  swMask_;
    DeviceBuffer<scalar> swTang_[3];
    DeviceBuffer<scalar> swNormal_[3];
    bool   hasMixed_ = false;
    // U's STORED patch values (OpenFOAM's U.boundaryField(): what the last evaluate left), on the uncoupled
    // boundary layout, for the freestream family. freestreamVelocity and freestreamPressure take their
    // valueFraction from them (`const Field<vector>& Up = *this`, freestreamVelocityFvPatchVectorField.C:105;
    // lookupPatchField, freestreamPressureFvPatchScalarField.C:117) and fvc::grad(U) reads them at the
    // momentum assembly. Seeded from the field as read, refreshed where OpenFOAM evaluates U's boundary:
    // after the momentum solve and after the velocity correction. Empty without a freestream patch, and
    // under the control BRAE_CONTROL_FREESTREAM_REEVALUATE=1 (the re-derivation this replaced).
    DeviceBuffer<scalar> UbStored_[3];
    // applyMappedStart's data: per field, the device boundary faces of its timeVaryingMappedFixedValue patches that started
    // from the file's value, and their mapped values per component
    std::vector<label> mappedStartIdx_[4];
    std::vector<scalar> mappedStartVal_[4][3];
    bool mappedStartPending_[4] = {false, false, false, false};
    // holdStartUpdate's and releaseHeldStart's data: per field (U 0, p 1), the device boundary faces of its held patches,
    // and the coefficients their first update gives, per component (refGrad, refValue, valueFraction)
    std::vector<label> heldStartIdx_[2];
    std::vector<scalar> heldStartGrad_[2][3];
    std::vector<scalar> heldStartRef_[2][3];
    std::vector<scalar> heldStartFrac_[2][3];
    bool heldStartUpdatePending_[2] = {false, false};
    bool heldStartValuePending_[2] = {false, false};
    bool heldStartPrevIterPending_ = false;   // p's held faces, until the first prevIter store (heldStartPrevIter)
    // holdEnergyStart's faces, released after the first energy solve
    std::vector<label> heldEnergyIdx_;
    // ...and p's, for freestreamPressure: what p's last evaluate left and p.relax() then relaxed with the field
    // (GeometricField::relax assigns the boundary too, `operator==(prevIter() + alpha*(*this - prevIter()))`).
    // The momentum assembly's grad(p) and the velocity correction's read it. pbPrev_ is prevIter()'s, taken
    // where simple.loop() stores it, at the top of the iteration.
    DeviceBuffer<scalar> pbStored_;
    DeviceBuffer<scalar> tpPrev_;   // p's boundary refValue at storePrevIterFields: the totalPressure faces' prevIter
    // uniformDensityHydrostaticPressure on p: its faces (DeviceBoundary order), the formula's values, and the faces'
    // prevIter (updateHydrostaticP, and p.relax()'s blend in correctPressureVelocity)
    std::vector<label>   uhFacesP_;
    std::vector<scalar>  uhValueP_;
    DeviceBuffer<scalar> uhPrev_;
    std::vector<label>   relaxFacesP_;   // the faces p.relax() blends with uhPrev_: the hydrostatic, syringe and plenum ones
    // syringePressure and plenumPressure on p: each patch's faces (DeviceBoundary order) and state, advanced at every update
    // of p's patches (updatePressureFamilyState)
    struct SyringeP
    {
        std::string name;
        label start = 0, count = 0;
        SyringeState st;
    };
    struct PlenumP
    {
        std::string name;
        label start = 0, count = 0;
        PlenumState st;
    };
    std::vector<SyringeP> syringeP_;
    std::vector<PlenumP>  plenumP_;
    long   pfTimeIndex_ = 0;
    scalar pfDeltaT_ = 0;
    void updatePressureFamilyState();
    DeviceBuffer<scalar> fmPrev_;   // the same, for the fixedMean faces' prevIter
    // p's boundary values at storePrevIterFields, every face; the fixedFluxPressure faces' are the prevIter that
    // p.relax() blends the corrector's boundary value with (correctPressureVelocity)
    DeviceBuffer<scalar> ffpPrev_;
    // ...and the held faces of setHeldPressureFaces: their mask, the value each holds while pHeldValid_ (from p.relax() to
    // the next p solve, or from the file to the first), and their prevIter (every face, the held ones as held)
    DeviceBuffer<label>  pHeldMask_;
    DeviceBuffer<scalar> pHeld_;
    DeviceBuffer<scalar> pHeldPrev_;
    bool pHeldValid_ = false;
    // ...and, from the file to the first p solve, the fixedFluxPressure faces alone that hold the file's value
    DeviceBuffer<label>  pHeldStartMask_;
    bool pHeldStart_ = false;
    // ...and, among them, p's inletOutlet and outletInlet faces: until the first p solve they keep the constructor's
    // valueFraction 0 and refGrad 0, so SIMPLEC's fvc::snGrad(p) is 0 there
    std::vector<label> pIoStartFaces_;
    // pb's held faces set to what they hold, while they hold it (a no-op otherwise)
    void heldPressureFaces(DeviceBuffer<scalar>& pb) const;
    DeviceBuffer<scalar> pbPrev_;
    // ...and the cells' prevIter, taken at the same point. Every corrector's p.relax() blends with it, so the second
    // corrector of an outer iteration relaxes toward the iteration's start, not toward the first corrector's result
    DeviceBuffer<scalar> pPrevIter_;
    bool freestreamStored() const { return UbStored_[0].size() > 0; }
    // p's patch values as the field holds them, where rhoSimpleFoam's EEqn and thermo read them (pBoundaryHeld)
    void pBoundaryHeld(DeviceBuffer<scalar>& pb);
    // U's inletOutlet faces as the last evaluate left them -- the file's value until the first momentum solve -- for the
    // momentum assembly's fvc::grad(U), which reads them after the assembly's updateCoeffs has switched the valueFraction
    // (the freestream faces' UbStored_, for the flux-switched family). Empty without an inletOutlet U patch or oiStoredU_.
    DeviceBuffer<scalar> UbIo_[3];
    bool ioStoredU() const { return UbIo_[0].size() > 0; }
    // ...and U's outletInlet faces read the same copy (dbU_.comp[0].oioMask) at every assembly and in HbyA
    bool oiStoredU_ = false;
    // U's patch values as read, for validate() under kOmegaSST, LES and realizableKE: empty once the first iteration begins
    DeviceBuffer<scalar> UbRead_[3];
    // ...and, per face, the value whose difference from the cell is the patch's snGrad() under its constructor's coefficients
    DeviceBuffer<scalar> UbReadSn_[3];
    // k's and epsilon|omega's inletOutlet faces whose constructor leaves valueFraction 0, for ioFresh at the update points
    std::vector<label> ioFreshCtor_[2];
    static std::vector<label> ioFreshAtConstruction(
        const GeometricField<scalar>& f,
        const std::vector<FvPatch>& fvp);
    bool   hasWedge_ = false;   // any wedge (axisymmetric constraint) U patch -> per-step rotated value                                  // any freestreamVelocity/Pressure (mixed) patch present
    bool   hasPiov_ = false;                                   // any pressureInletOutletVelocity (directionMixed) patch present
    bool   hasSym_ = false;                                    // any slip/symmetry patch present (general normal)
    // ANY U patch whose boundary coefficients DIFFER PER COMPONENT, which is what the shared momentum
    // diagonal has to be folded from (fvMatrix::A() takes cmptAv of internalCoeffs, relax() takes
    // cmptMax(cmptMag)): symmetry/slip (vf_k = |n_k|), a WEDGE (d_k = 0.5(1 - cellT_kk)), and a
    // directionMixed pressureInletOutletVelocity (d_k = sqrt(1 - n_k^2): the normal component
    // zeroGradient, the tangential ones fixed). Folding iC[0] instead is right ONLY while the three
    // components agree -- which is why the piov compensation stayed hidden for so long; see
    // tests/simple_piov_vs_openfoam.sh's header for the measurement that named it.
    bool   hasCmptBC_ = false;
    bool   hasTotalP_ = false;                                 // any totalPressure p patch present (per-step refValue)
    // Set by pimpleStep, step() and rhoSimpleStep (enterOpenFoamUpdatePoints): the boundary updates run where OpenFOAM's
    // pimpleFoam, simpleFoam and rhoSimpleFoam run them, each in the constructor or evaluate of its own field's equation --
    // totalPressure at every pressure assembly, for one.
    bool   ofUpdatePoints_ = false;
    DdtScheme steadyTurbDdt_ = DdtScheme::steadyState;   // setSteadyTurbulenceDdt
    scalar    steadyTurbDeltaT_ = 0;
    bool   hasCyclic_ = false;                                 // any cyclic (periodic) interface -> Jacobi-PCG pressure (no AMG)
    // fan on p, a jump cyclic. Per pair whose OWNER patch is a fan: its curve (a copy of the patch field's FanCurve), the two
    // sides' runs in cyc_'s face order, and their cells and weights for the written value.
    // pJump_ is the SIGNED jump on every cyc_ face -- the owner's +, the neighbour's - (jumpCyclicFvPatchField.C:104-108)
    // -- empty without a fan, so every kernel then takes the plain neighbour.
    struct FanPair
    {
        FanCurve            curve;
        // fixedJump, uniformJump or porousBafflePressure on the pair in place of a fan (the owner's JumpCyclicSpec): the
        // same pJump_ carries it, computed by its own rule (computeFanJump)
        bool                isFan = true;
        JumpCyclicSpec      spec;
        label               ownPatch = -1;
        label               nbrPatch = -1;
        label               ownStart = 0;
        label               nbrStart = 0;
        label               n = 0;
        std::vector<label>  ownCells;
        std::vector<label>  nbrCells;
        std::vector<scalar> ownW;
        std::vector<scalar> nbrW;
        // a fan's or porousBafflePressure's p `value` on the owner side as read (setJumpPairStartPressure), and rho's patch
        // value there until the first rho.relax() on a start with no rho file (revalidateAfterThermo); empty otherwise
        std::vector<scalar> pStart;
        std::vector<scalar> rhoStart;
        // under SIMPLEC (`consistent yes`): rho's patch value on the owner side as pcEqn.H:1's `rho = thermo.rho()` leaves
        // it before this iteration's pressure assembly, thermo's rho(p_b, T_b) (formPairRhoThermo); empty otherwise
        std::vector<scalar> rhoThermo;
    };
    std::vector<FanPair>  fanPairs_;
    // pcEqn.H:1 on a fan's and a porousBafflePressure's pair: rhoThermo from p's owner-side patch value and T's coupled
    // evaluate as EEqn's thermo.correct() found them (heRhoThermo.C:102-140), at the top of each SIMPLEC pressure stage
    void formPairRhoThermo();
    label                 pairRhoThermoForms_ = 0;
    // formPairRhoThermo's gather: the pairs' owner then neighbour cells, each pair's offset, and T's and p's values there
    DeviceBuffer<label>      pairCells_;
    std::vector<std::size_t> pairCellStart_;
    DeviceBuffer<scalar>     pairT_;
    DeviceBuffer<scalar>     pairP_;
    // rho.relax() has run (rhoSimpleStep): rho's patch value on a pair is now the coupled evaluate of its relaxed cells
    bool                  pairRhoRelaxed_ = false;
    // rho's patch value on a jump pair's owner faces, as a fan's and a porousBafflePressure's updateCoeffs read it under the
    // mass flux (fanFvPatchFields.C:60-64, porousBafflePressureFvPatchField.C:141-144)
    std::vector<scalar> jumpPairRho(
        const FanPair& f,
        const std::vector<scalar>& rhoCells) const;
    std::vector<scalar>   pJumpHost_;          // the jump every p crossing of the pair reads (OpenFOAM's jump_)
    std::vector<scalar>   pJumpPending_;       // calcFanJump's result for this corrector, not yet applied
    DeviceBuffer<scalar>  pJump_;
    const DeviceBuffer<scalar>* pJumpPtr() const { return pJump_.size() ? &pJump_ : nullptr; }
    // calcFanJump (fanFvPatchFields.C:45-161) reads `phi` as the pressure assembly finds it -- the previous corrector's
    // flux -- which brae's cyc_.phi holds only until phiHbyA replaces it. So it is computed at the corrector's top ...
    void computeFanJump();
    // the OWNER's jump of a uniformJump or porousBafflePressure pair (JumpCyclicSpec) at this pressure assembly, from the
    // time or from the pair's flux phip as computeFanJump finds it
    std::vector<scalar> jumpPairJump(
        const FanPair& f,
        const std::vector<scalar>& phip,
        const std::vector<scalar>& rhoB) const;
    // ... and applied where OpenFOAM's fvm::laplacian(rAtU, p) runs p's updateCoeffs (fvMatrix.C:396): the momentum
    // predictor's grad(p) and the SIMPLEC snGrad(p) before it read the previous jump. True when a value moved.
    bool applyFanJump();
    // fixedJumpAMI and uniformJumpAMI on p (a JumpCyclicSpec with `ami`), the jump cyclics over a cyclicAMI pair. Per pair,
    // the owner's spec, both sides' runs in ami_'s source-face order, and the NEIGHBOUR side's stencil onto the owner's
    // faces: the non-owner's jump is the owner's AMI-interpolated onto it (fixedJumpAMIFvPatchField.C:106-134) and its
    // neighbour value interp(p) less that, negated (jumpCyclicAMIFvPatchField.C:126-132). The owner is cyclicAMIPolyPatch::
    // owner(), index() < neighbPatchID(). pAmiJump_ is the SIGNED jump on every ami_ face, as pJump_ is on cyc_'s; empty
    // without such a pair, so every kernel then takes the plain neighbour.
    struct AmiJumpPair
    {
        JumpCyclicSpec      spec;
        label               ownPatch = -1;
        label               nbrPatch = -1;
        label               ownStart = 0;
        label               nbrStart = 0;
        label               nOwn = 0;
        label               nNbr = 0;
        std::vector<label>  nbrOff;    // the neighbour side's stencil (AMIInterface::srcOffset of the neighbour patch)
        std::vector<label>  nbrFace;   // ...its owner-patch faces
        std::vector<scalar> nbrW;      // ...and weights
    };
    // swirlFanVelocity on U (SwirlFanSpec), a vector fixedJump over a one-to-one cyclic pair: the owner's spec, both sides'
    // runs in cyc_'s face order, the two sides' cells and weights, the geometry calcFanJump reads (tanDir, the faces' radius
    // from the origin) and p's stored patch values on the two sides, as p's last evaluate left them. The owner's jump is
    // formed from those at U's updateCoeffs -- the momentum assembly's fvMatrix constructor and every
    // U.correctBoundaryConditions() (swirlFanVelocityFvPatchField.C:242-250 never sets updated()) -- and carried signed
    // in cyc_.uJump.
    struct SwirlPair
    {
        SwirlFanSpec        spec;
        label               ownPatch = -1;
        label               nbrPatch = -1;
        label               ownStart = 0;
        label               nbrStart = 0;
        label               n = 0;
        std::vector<label>  ownCells;
        std::vector<label>  nbrCells;
        std::vector<scalar> ownW;
        std::vector<scalar> nbrW;
        std::vector<vector> tanDir;
        std::vector<scalar> rMag;
        std::vector<scalar> pOwn;
        std::vector<scalar> pNbr;
        std::vector<vector> jump;
        // rhoSimpleFoam's mass flux (deltaP over rho's patch value on the owner side, :55-58): rho there on a start with no
        // rho file, createFields' copy of thermo's rho(p_b, T_b) until the first rho.relax() (revalidateAfterThermo); and
        // the owner's p values the next EEqn's thermo.correct() forms rho_b from (heRhoThermo.C:102-140), as the momentum
        // assembly found them
        std::vector<scalar> rhoStart;
        std::vector<scalar> pOwnThermo;
    };
    std::vector<SwirlPair> swirlPairs_;
    // calcFanJump (swirlFanVelocityFvPatchField.C:37-119) for every pair at time t from the stored p values, into cyc_.uJump:
    // at the momentum assembly (afterPressure false) or at pEqn.H's U.correctBoundaryConditions() (true), which under a
    // mass flux read rho's patch value as it stands at each
    void updateSwirlJump(
        scalar t,
        bool afterPressure);
    // rho's patch value on the owner side of a swirl pair as updateSwirlJump's read point finds it (swirlPairRho)
    std::vector<scalar> swirlPairRho(
        const SwirlPair& s,
        bool afterPressure) const;
    // p's patch values on the swirl pairs' p patches, coupledFvPatchField::evaluate of p's current cells less p's jump on
    // the pair (jumpCyclicFvPatchField.C:95-128): what pEqn's solve leaves there for U.correctBoundaryConditions() to read
    void evaluateSwirlPressure();
    // the signed per-face jumps of every pair into cyc_.uJump (owner +J, the other side -J)
    void uploadSwirlJump();
    std::vector<AmiJumpPair> amiJumpPairs_;
    std::vector<scalar>      pAmiJumpHost_;
    std::vector<scalar>      pAmiJumpPending_;
    DeviceBuffer<scalar>     pAmiJump_;
    const DeviceBuffer<scalar>* pAmiJumpPtr() const { return pAmiJump_.size() ? &pAmiJump_ : nullptr; }
    // the owner's per-face jump Jown into `into` (ami_ order): the owner's faces +Jown, the neighbour's -interp(Jown)
    void setAmiJumpPair(
        const AmiJumpPair& f,
        const std::vector<scalar>& Jown,
        std::vector<scalar>& into) const;
    DeviceCyclic cyc_;                                          // periodic interface coupling (OF updateInterfaceMatrix)
    // (fvPatch index, face count) of each side stacked into cyc_.phi / ami_.phi, in the order
    // buildDeviceCyclic / buildDeviceAMI concatenated them -- the map interfacePatchFlux() needs.
    // The MOMENTUM interface off-diagonal, kept aside because cyc_/ami_.ifCoeff is shared with the
    // pressure laplacian assembly and UEqn.H() needs the momentum one on every corrector, not just the
    // first. See solveMomentumPredictor for what reading the wrong one costs.
    // fvc::ddtCorr state. phi.oldTime() -- the flux at the previous TIME level, snapshotted in
    // advanceTime and held constant across the step's correctors, exactly as OF's oldTime() is. The
    // boundary mask is 0 wherever OF zeroes the coupling coefficient (U fixesValue, or a coupled patch)
    // and 1 elsewhere; it is built once, since neither condition changes during a run.
    DeviceBuffer<scalar> phiOldInt_, phiOldBnd_, ddtCorrBndMask_;
    // ...and the same two things ON the interface, where OF's ddtCorr is the ONLY place it survives.
    // ddtScheme::fvcDdtPhiCoeff zeroes the coefficient on `isA<cyclicAMIFvPatch>`, and cyclicACMIFvPatch
    // derives from coupledFvPatch, NOT from cyclicAMIFvPatch -- so a plain cyclicAMI gets no correction
    // and a cyclicACMI does. Everywhere else it vanishes on its own: a boundary face's phi IS U_b & Sf,
    // so phiCorr is identically zero there. Measured on oscillatingInletACMI2D at t=0.01, OF's term is
    // 0 on inlet/outlet/walls/blockage and max 1.07e-04 on the two coupled patches.
    DeviceBuffer<scalar> amiPhiOld_, cycPhiOld_, amiFluxUold_, cycFluxUold_, ddtCorrIfOnes_;
    // phi as the previous step left it, on a moving mesh whose start held phi_0 (setPhiOldCarried)
    bool phiOldCarried_ = false;
    DeviceBuffer<scalar> phiCarriedInt_, phiCarriedBnd_, cycPhiCarried_, amiPhiCarried_;
    // backward's second levels on a cyclic pair: phi.oldTime().oldTime() and flux(U.oldTime().oldTime()) (advanceTime)
    DeviceBuffer<scalar> cycPhiOld2_, cycFluxUold2_;
    // ...and a cyclicAMI's phi.oldTime().oldTime(), which CrankNicolson's ddtCorrDdt0(phi) reads on the pair's faces
    DeviceBuffer<scalar> amiPhiOld2_;
    // a coupled patch's per-face values split by patch, in the order cycRuns_ / amiRuns_ lay them out
    std::vector<std::pair<label, std::vector<scalar>>> interfacePatchFluxFrom(
        const DeviceBuffer<scalar>& cyc,
        const DeviceBuffer<scalar>& ami) const;
    // ...and the reverse: per-patch values laid out as cyc_ / ami_ hold them, every patch of the pair present or a throw
    // naming `what`
    void interfacePatchFluxInto(
        const std::vector<std::pair<label, std::vector<scalar>>>& byPatch,
        DeviceBuffer<scalar>& cyc,
        DeviceBuffer<scalar>& ami,
        const char* what) const;
    // the interface ddtCorr's mask, per source face of ami_: 1 on a cyclicACMI's, 0 on a plain cyclicAMI's (the note above)
    DeviceBuffer<scalar> amiDdtMask_;
    bool amiHasAcmi_ = false;   // any face of ami_ is a cyclicACMI's (setAmiDdtMask)
    // y_ and what rides on it (wallN_, hmax_, hwn_), at construction and on every move (refreshWallDistance)
    void computeWallDistance(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp);
    void setAmiDdtMask(
        const std::vector<AMIInterface>& amis);
    bool   ddtCorr_ = true;         // fvSolution PIMPLE/ddtCorr (OF pimpleControl.C:55, default true)
    bool   ddtCorrNoticed_ = false; // say once if the scheme is one brae has no ddtCorr form for
    long   timeIndex_ = -1;         // setTimeIndex; -1 = not set, which backward's first-step ddtCorr refuses
    // CrankNicolson's fvc::ddtCorr state, CrankNicolsonDdtScheme's two DDt0Fields: ddtCorrDdt0(U) (cells and patch values)
    // and ddtCorrDdt0(phi) (internal and boundary faces), with the time index they were created at and last evaluated at;
    // -1 = not created yet
    DeviceBuffer<scalar> cnCorrDdt0U_[3], cnCorrDdt0Ub_[3], cnCorrDphidt0Int_, cnCorrDphidt0Bnd_;
    // ddtCorrDdt0(phi) on the pair's faces, which the boundary layout skips: the cyclic's (cyc_ order) and the cyclicAMI's
    // (ami_ order); empty on a mesh without one
    DeviceBuffer<scalar> cnCorrDphidt0Cyc_, cnCorrDphidt0Ami_;
    long   cnCorrStart_ = -1;
    long   cnCorrEvaluated_ = -1;
    // the time index from which phi's old-old level exists (CrankNicolson): ddtCorr's first evaluation, or before the first
    // restarted step when phi_0 was read; -1 = not yet. phi_0 is written from the step after it.
    long   cnPhiOld2At_ = -1;
    // ...on a moving mesh the face velocity's instead (fvcDdtUfCorr): whether the ddtCorr fields are Uf's (ddtCorrDdt0(Uf),
    // per component on the internal and the uncoupled boundary faces, as UfOldInt_/UfOldBnd_ lay them out) rather than
    // phi's, and the time index from which Uf's old-old level exists (as cnPhiOld2At_; Uf_0 written from the step after)
    bool   cnCorrUf_ = false;
    DeviceBuffer<scalar> cnCorrDUfdt0Int_[3], cnCorrDUfdt0Bnd_[3];
    // ...and on a cyclic pair's faces, as UfOldCyc_ lays them out (cyc_ order); empty on a mesh without one
    DeviceBuffer<scalar> cnCorrDUfdt0Cyc_[3];
    long   cnUfOld2At_ = -1;
    // Uf_0 was read at the start: its old-old level exists from there (readOldTimeIfPresent), and it is written from the first
    // restarted step. Recorded whatever the scheme: the driver reads Uf_0 before it names the scheme (setDdtScheme)
    bool   ufOldRead_ = false;

    // mesh.phi() from the last move (per mesh face, internal then boundary). Held rather than applied at
    // the move: fvc::makeRelative belongs at the end of the pressure corrector. See makeFluxRelative.
    std::vector<scalar> meshPhi_;
    // mesh.phi().oldTime(), and whether OpenFOAM has made it yet. GeometricField::oldTime makes it, a copy of the flux as it
    // stands, the first time anything asks for it (GeometricField.C:945-973): fvMesh::movePoints at every move after the one
    // that created the flux (fvMesh.C:969-979), backward's meshPhi at every call, CrankNicolson's at the first evaluation of
    // meshPhiCN_0. From then on a new time index ages it (storeOldTimes), at a move or at fvMesh::phi()'s zeroing of a step
    // without one; before, that zeroing ages nothing (GeometricField.C:904-919). Mutable: schemeMeshPhi makes it, as
    // OpenFOAM's scheme does, lazily.
    mutable std::vector<scalar> meshPhiOld_;
    mutable bool meshPhiHasOld_ = false;
    // CrankNicolson's meshPhiCN_0 (schemeMeshPhi): its values, its startTimeIndex (-1 not created, -2 read) and the time
    // index it was last evaluated at. Mutable: OpenFOAM evaluates it lazily, at the first fvc::meshPhi of a time index
    mutable std::vector<scalar> cnMeshPhi0_;
    mutable long cnMeshPhi0Start_ = -1;
    mutable long cnMeshPhi0Index_ = -1;
    long   meshPhiIndex_ = -1;      // the time index meshPhi_ belongs to
    scalar meshPhiC_ = 0;           // backward's dt/(dt + dt0) for this step's mesh flux; 0 under Euler and at the first step
    // At the first mesh update of a time index: the old mesh flux aged and backward's coefficient taken. This runs before
    // advanceTime, so deltaT_ is still the last step's (dt0), or 0: a restart's dt0 then, else the first step, where
    // OpenFOAM's dt0 is GREAT.
    void ageMeshPhi(scalar deltaT, bool move);
    // mesh.phi().oldTime() asked for by a ddt scheme's meshPhi: made now, from the flux as it stands, if it does not exist
    void meshPhiOldAsked() const;
    // fvc::ddtCorr's old fluxes on the mesh's current areas, mesh.Sf() & Uf.oldTime() (and & Uf.oldTime().oldTime() under
    // backward): advanceTime's, and again after a later move in the same step
    void oldFluxesFromFaceVelocity();
    // Uf -- the FACE VELOCITY a moving-mesh pimpleFoam carries beside phi (createUfIfPresent.H, made
    // whenever mesh.dynamic()). Held in brae's four flux compartments: internal faces, non-coupled
    // boundary faces, and the two interfaces. Updated by fvc::correctUf at the end of every pressure
    // corrector, aged into *Old_ at the top of each step, and read by fvc::ddtCorr as
    // phiUf0 = Sf_current & Uf.oldTime().
    //
    // WHY IT EXISTS RATHER THAN A SHORTCUT. phi + mesh.phi() reproduces phiUf0 exactly while Sf holds
    // still, and that covered a translating mesh -- but a cyclicACMI rescales its coupled face areas
    // every step from the overlap mask, and a rotating mesh turns Sf under the stored Uf. On the moving
    // oscillatingInletACMI2D the shortcut was exact at step 1 and 5.1e-03 off by step 10, all of it on
    // the interface columns. Carrying the real field removes the approximation instead of announcing it.
    DeviceBuffer<scalar> UfInt_[3], UfBnd_[3], UfAmi_[3], UfCyc_[3];
    DeviceBuffer<scalar> UfOldInt_[3], UfOldBnd_[3], UfOldAmi_[3], UfOldCyc_[3];
    // Second old level, for backward's fvcDdtUfCorr. OF forms it as (Sf & Uf.oldTime().oldTime()) --
    // CURRENT areas against the two-steps-old face velocity -- so on a moving mesh it cannot be produced
    // by ageing the phi VALUE, which would carry the older Sf along with it. A cyclic pair's faces carry it
    // too (UfOld2Cyc_): backward's correction runs on them as on the internal faces.
    DeviceBuffer<scalar> UfOld2Int_[3], UfOld2Bnd_[3], UfOld2Cyc_[3];
    DeviceBuffer<scalar> phiOld2Int_, phiOld2Bnd_;
    bool   ufActive_ = false;            // set once the mesh-motion path has run: OF's mesh.dynamic()
    long   oldFluxIndex_ = -1;          // the time index advanceTime last formed the old fluxes from Uf's old levels at
    int    ufAgeCount_ = 0;              // Uf's old levels: advanceTime's ageings, 1 more when Uf_0 was read
    int    uAgeCount_ = 0;               // the same for U's: advanceTime's ageings, 1 more when U_0 was read
    bool   meshPhiValid_ = false;
    DeviceBuffer<scalar> cycIfCoeffMom_, amiIfCoeffMom_;
    // Coupled-interface edges added to the AMG agglomeration, in the order they were appended to the
    // fine edge list (internal faces first). The level-0 Galerkin needs a fine coefficient array of the
    // same extended length, so the interface coefficients are gathered into these positions each step.
    label                nAmgIfEdges_ = 0, nAmgCycEdges_ = 0, nAmgAmiEdges_ = 0;
    DeviceBuffer<label>  amgIfAmiSrc_;   // per appended AMI edge: its source face (index into ami_.ifCoeff)
    DeviceBuffer<scalar> amgIfAmiW_;     // per appended AMI edge: its stencil weight
    std::vector<label>   amgIfOwn_, amgIfNbr_;
    const char*          pSolvedBy_ = "AMG-PCG";   // the coupled-mesh p solve's path, for the debug line
    // the hierarchy's inputs but the AMI's: the internal faces and the cyclic edges, kept for buildPressureAmg
    std::vector<label>   amgIntOwn_, amgIntNei_, amgCycOwn_, amgCycNbr_;
    std::vector<scalar>  amgIntFw_, amgCycFw_;
    DeviceBuffer<scalar> amgFineUpper_, amgFineLower_;   // [internal faces | interface entries]
    std::vector<std::pair<label, label>> cycRuns_, amiRuns_;
    // DILU for the momentum solves (OF's `preconditioner DILU`). The level schedule depends only on the
    // mesh addressing, so it is built once; rD is refactorised inside every solve.
    DeviceDilu dilu_;   // shared by the momentum and turbulence BiCGStab (schedule depends only on the mesh)
    // THE COLOUR RULE (constructor): U, and the transported turbulence fields, swept in colour order on the
    // GPU over this colouring -- one per mesh, shared by both, as rhoSimpleFoam's FP-1 shares its own.
    bool   colourU_ = false;
    bool   colourTurb_ = false;
    DeviceCellColouring colouring_;
    bool   hasAMI_ = false;                                     // any cyclicAMI interface -> Jacobi-PCG pressure (no AMG)
    bool   amiNonConforming_ = false;                           // ...and a face with >1 partner -> BiCGStab (see below)
    // the side that does not conform, by name, empty when every side does: the reason p leaves the PCG
    std::string amiNonConformingPatch_;
    // THE RUN'S RECORD across an AMI pair (the user's decision of 2026-12-18: the fallback explicit and observable): the
    // conformity assessments (the start mesh and every AMI rebuild), the p solves by path and how many were left short,
    // pcorr's Jacobi-PCG solves and their Jacobi-BiCGStab redos. Printed by the destructor.
    struct AmiRecord
    {
        long assessments = 0;
        long nonConforming = 0;
        long changes = 0;
        long pPcg = 0;
        long pPcgShort = 0;
        long pBiCGStab = 0;
        long pBiCGStabShort = 0;
        long pcorrPcg = 0;
        long pcorrPcgShort = 0;
        long pcorrRedone = 0;
        long pcorrRedoneShort = 0;
    };
    AmiRecord amiRecord_;
    // assesses every AMI pair's conformity (amiSideNonConforming) and sets amiNonConforming_: at start-up with t < 0,
    // and at every AMI rebuild of a moving mesh with the time, where a change is announced
    bool interfaceGsBicgstab() const;
    void buildPressureAmg(
        const std::vector<AMIInterface>& amis,
        bool mayUseCache);
    void assessAmiConformity(
        const std::vector<AMIInterface>& amis,
        const std::vector<FvPatch>& patches,
        scalar t);
    DeviceAMI    ami_;                                          // cyclicAMI weighted-stencil coupling (translational path)
    // ami_.phi came from the written phi (the constructor's restore, or setInterfacePatchFlux's), not from fvc::flux(U):
    // revalidateAfterThermo keeps it
    bool   amiPhiFromFile_ = false;
    // cyc_.phi came from the written phi (setInterfacePatchFlux, every face of every pair): revalidateAfterThermo keeps it
    bool   cycPhiFromFile_ = false;
};

} // namespace brae
