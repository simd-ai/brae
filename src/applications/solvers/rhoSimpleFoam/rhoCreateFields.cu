// The device projection of rhoSimpleFoam's createFields.H. See rhoCreateFields.cuh for the contract and
// for what deliberately stays on the host.
#include <cstdio>
#include <cstdlib>
#include <string>
#include "nut_wall_function.cuh"   // enum class NutWall: which member each nut patch carries
#include "rhoCreateFields.cuh"
#include "near_wall_dist.cuh"
#include "cell_wall_dist.cuh"   // cellWallDist: F1/F2 read y per CELL
#include <stdexcept>

namespace brae {
namespace gpu {
namespace rhoSimple {

namespace {

// CONTROL BRAE_CONTROL_RHO_MIRROR_F1_SNGRAD_STORED=1: F1's patch half takes the stored-value snGrad, as before
bool f1SnGradStored()
{
    static const bool on = std::getenv("BRAE_CONTROL_RHO_MIRROR_F1_SNGRAD_STORED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_RHO_MIRROR_F1_SNGRAD_STORED INJECTED: F1's patch half reads the stored "
                    "value's snGrad; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

} // namespace

std::vector<scalar> flattenBoundary(
    const std::vector<std::vector<scalar>>& perPatch,
    const std::vector<FvPatch>&             patches,
    int                                     nBndFaces,
    scalar                                  pad)
{
    std::vector<scalar> out;
    out.reserve(static_cast<std::size_t>(nBndFaces));
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        for (label i = 0; i < patches[pi].size; ++i)
        {
            out.push_back(pi < perPatch.size() && i < (label)perPatch[pi].size() ? perPatch[pi][i] : pad);
        }
    }
    // PADDED, not truncated. DeviceMesh's boundary gather SKIPS cyclic and processor faces, so nBndFaces
    // can exceed the sum of the patch sizes this loop walked; a short array would then be read past its
    // end by any kernel indexing on the device's own boundary count.
    out.resize(static_cast<std::size_t>(nBndFaces), pad);
    return out;
}


std::vector<scalar> flattenFieldBoundary(
    const GeometricField<scalar>& f,
    const std::vector<FvPatch>&   patches,
    int                           nBndFaces,
    scalar                        pad)
{
    std::vector<std::vector<scalar>> v(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi) v[pi] = f.boundary[pi]->value();
    return flattenBoundary(v, patches, nBndFaces, pad);
}


std::vector<scalar> gatherWallFaces(
    const std::vector<scalar>& bndFaceValues,
    const std::vector<label>&  wfFaceOfBnd)
{
    std::vector<scalar> out(wfFaceOfBnd.size());
    for (std::size_t i = 0; i < wfFaceOfBnd.size(); ++i)
    {
        out[i] = bndFaceValues[static_cast<std::size_t>(wfFaceOfBnd[i])];
    }
    return out;
}


RhoDeviceFields createDeviceFields(
    const cpu::rhoSimple::RhoSimpleFields& hf,
    const PrimitiveMesh&                   m,
    const FvGeometry&                      g,
    const std::vector<FvPatch>&            patches)
{
    // `properties liquid` runs on this arm as of stage H3.6. The refusal that stood here from H3.4 --
    // the host step had its accessors and the device kernels did not -- is gone because the device now
    // asks the same ones: rhoThermoDevice.cu's thermo.correct(), thermo.rho() and effective transport,
    // the turbulence hook's nu, the live energy boundary conditions (updateEnergyBoundaryCoeffs), and
    // limitTemperature / fixedTemperatureConstraint as he(p, T) per cell. What still refuses a liquid is
    // the parser (any liquid but H2O, any form but sensibleInternalEnergy) and createFields' correlation
    // range, both shared with the host.
    for (std::size_t pi_ = 0; pi_ < patches.size(); ++pi_)
    {
        const FvPatch& p = patches[pi_];
        // The PREDICATE, not a hand list: buildPatches also accepts cyclicPeriodicAMI, which the
        // four-name list let slip. isCoupledInterfaceType is the same test the V2 envelope and the
        // host guard use; processor is outside it and named separately everywhere.
        // A TILTED symmetry/slip plane used to be refused here. It is not any more, and the reason it
        // ever drifted was never in this file: the device's segregated per-component model is exact for
        // ANY normal (OpenFOAM's own symmetryPlaneFvPatchField::snGradTransformDiag() is
        // (|n_x|, |n_y|, |n_z|), so brae's vf = |n_k| is OpenFOAM's implicit diagonal, and
        // vf*ref + (1 - vf)*U_c = U_k - n_k*(n.U) is OpenFOAM's evaluate()). What drifted was WHEN that
        // ref was rebuilt -- rhoSimpleFoam.cu refreshed U's boundary after the momentum solve and after
        // the velocity correction without rebuilding the symmetry ref those refreshes blend towards.
        // Fixed there; the measurement is in that file and in validation/rhoBoxSym/README.md.
        if (isCoupledInterfaceType(p.type) || p.type == "processor")
        {
            throw std::runtime_error(
                "rhoSimpleFoam createFields(cuda): the mesh has a coupled patch ('" + p.name + "', type "
                + p.type + "). buildDeviceMesh keeps those faces out of the LDU, so every equation this "
                "field set feeds would lose their contribution silently. Refusing rather than building a "
                "device projection that is missing part of the mesh.");
        }
    }

    RhoDeviceFields d;
    const label nC = m.nCells();

    d.dm = buildDeviceMesh(m, g, patches);
    d.nBndFaces = d.dm.nBndFaces;
    d.turbulent = hf.turbulent;
    d.turbulenceFrozen = hf.turbulenceFrozen;

    // BRAE_IO_STORED_SOLVER=1: the stored-value seed (DeviceBoundary::ioStored) on the SOLVER fields'
    // inletOutlet faces too. OFF by default, and INERT on this arm: nothing evaluates U/p/he/T's
    // inletOutlet faces before the step's first flux switch, so with it on neither mirror arm changes a
    // digit on the naca0012 restart (tests/rho_naca_restart_vs_openfoam.sh, both arms 1.8e-09 of
    // OpenFOAM's own restart). The 1.16e-03 that validation/restart_vs_openfoam.sh once read with a seed
    // was the PRE-MIRROR driver (that gate runs it) under the outletInlet/freestreamPressure seed, which
    // buildDeviceBoundary no longer takes for any field. The hatch stays as the control.
    const bool solverIoSeed = std::getenv("BRAE_IO_STORED_SOLVER") && std::string(std::getenv("BRAE_IO_STORED_SOLVER")) == "1";
    d.dbU  = buildDeviceVectorBoundary(hf.U, patches, g, solverIoSeed, nullptr, false);
    d.dbP  = buildDeviceBoundary(hf.p, patches, g, solverIoSeed);
    d.dbHe = buildDeviceBoundary(hf.he, patches, g, solverIoSeed);
    d.dbT  = buildDeviceBoundary(hf.T, patches, g, solverIoSeed);

    // THE ENERGY CONDITIONS, classified once. basicThermo::heBoundaryTypes dispatches on T's patch class
    // in this order -- fixedValue, then zeroGradient/fixedGradient, then mixed (basicThermo.C:197-231)
    // -- and the step rebuilds the classified faces' coefficients from the live p and T every energy
    // assembly (updateEnergyBoundaryCoeffs). zeroGradient is 0 here for the reason energy_boundary.cuh
    // gives: its snGrad is identically zero, so gradientEnergy's gradient is zero for every thermo. The
    // he patch has to be the class the dispatch implies -- createFields builds it by copying T's type --
    // and a pairing that does not hold is refused rather than updated as something else.
    {
        std::vector<label> kind;
        kind.reserve(static_cast<std::size_t>(d.dbHe.n));
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const fvPatchField<scalar>& Tp = *hf.T.boundary[pi];
            const fvPatchField<scalar>& hp = *hf.he.boundary[pi];
            label k = 0;
            bool  paired = true;
            if (dynamic_cast<const FixedValuePatchField<scalar>*>(&Tp))
            {
                k = 1;
                paired = dynamic_cast<const FixedValuePatchField<scalar>*>(&hp) != nullptr;
            }
            else if (dynamic_cast<const FixedGradientPatchField<scalar>*>(&Tp))
            {
                k = 2;
                paired = dynamic_cast<const FixedGradientPatchField<scalar>*>(&hp) != nullptr;
            }
            else if (dynamic_cast<const MixedPatchField<scalar>*>(&Tp))
            {
                k = Tp.isInletOutlet() ? 4 : 3;
                paired = dynamic_cast<const MixedPatchField<scalar>*>(&hp) != nullptr;
            }
            if (!paired)
                throw std::runtime_error(
                    "rhoSimpleFoam createFields(cuda): T on patch '" + patches[pi].name + "' maps to an "
                    "energy condition (basicThermo::heBoundaryTypes) whose class he's patch there does not "
                    "have. Refusing rather than updating it as another condition.");
            for (label i = 0; i < patches[pi].size; ++i) kind.push_back(k);
        }
        kind.resize(static_cast<std::size_t>(d.dbHe.n), 0);
        d.heEnergyKind.copyFrom(kind);
    }

    // ---- updateCoeffs() metadata, for the boundary conditions whose coefficients move with the
    //      solution. See the block comment on RhoDeviceFields: the device boundary objects are a
    //      snapshot, so the driver has to recompute per iteration what OpenFOAM recomputes inside
    //      updateCoeffs(). This gathers what those updates need and cannot derive themselves.
    {
        // The freestream family. A wedge also reports category 5 and must NOT count -- its valueFraction
        // is geometry, fixed for the run, not a flow angle -- so an axisymmetric case has nothing to
        // update and should not pay for a kernel that would rewrite a geometric blend every iteration.
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if ((hf.U.boundary[pi]->bcCategory() == 5 && !hf.U.boundary[pi]->wedgeFaceT())
             || hf.p.boundary[pi]->bcCategory() == 5)
            {
                d.hasMixed = true;
                break;
            }
        }

        // flowRateInletVelocity, mass form (category 9). The mask is magSf on this patch and 0 on every
        // other face, so dot(rhoBnd, mask) is exactly OpenFOAM's gSum(rho*magSf) over the patch. The walk
        // is the SAME one flattenBoundary uses -- every patch in order, no skipping -- which is
        // unambiguous here only because this function has already refused any coupled patch above.
        std::vector<scalar> nx, ny, nz;
        nx.reserve(static_cast<std::size_t>(d.nBndFaces));
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            for (label i = 0; i < patches[pi].size; ++i)
            {
                nx.push_back(patches[pi].nf[i].x);
                ny.push_back(patches[pi].nf[i].y);
                nz.push_back(patches[pi].nf[i].z);
            }
        }
        nx.resize(static_cast<std::size_t>(d.nBndFaces), 0.0);
        ny.resize(static_cast<std::size_t>(d.nBndFaces), 0.0);
        nz.resize(static_cast<std::size_t>(d.nBndFaces), 0.0);

        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            // isFlowRateInlet(), not bcCategory()==9: the latter is the MASS form alone, and a
            // volumetric flowRateInletVelocity then got no mask and no update at all.
            if (!hf.U.boundary[pi]->isFlowRateInlet()) continue;
            d.hasFlowRate = true;
            std::vector<scalar> mask(static_cast<std::size_t>(d.nBndFaces), 0.0);
            label bi = 0;
            for (std::size_t pj = 0; pj < patches.size(); ++pj)
            {
                for (label i = 0; i < patches[pj].size; ++i, ++bi)
                {
                    if (pj == pi && bi < d.nBndFaces) mask[static_cast<std::size_t>(bi)] = patches[pj].magSf[i];
                }
            }
            d.frMagSf.emplace_back();
            d.frMagSf.back().copyFrom(mask);
            // OpenFOAM re-reads flowRate_->value(t) at every updateCoeffs. Seeded here at the start time the
            // host fields were built at; the driver refreshes it every iteration (a constant rate returns
            // the same number, a `coded` one is re-evaluated).
            d.frMdot.push_back(hf.U.boundary[pi]->flowRateAt(hf.startTime));
            d.frPatch.push_back(pi);
            d.frIsMass.push_back(hf.U.boundary[pi]->flowRateIsMass() ? 1 : 0);
        }
        if (d.hasFlowRate)
        {
            d.frNx.copyFrom(nx);
            d.frNy.copyFrom(ny);
            d.frNz.copyFrom(nz);
        }
    }

    // ---- the `expression` PatchFunction1s on T --------------------------------------------------
    // Bound to the host patch that parsed them; the step evaluates them on the host at the energy
    // assembly and pushes the result into dbT (RhoStepInput::tExpr). The offset is the patch's first face
    // in the flat boundary arrays, which run over the non-coupled patches in mesh order (the coupled
    // ones are refused on this arm).
    {
        label off = 0;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (const PatchExprFunction1* fn = hf.T.boundary[pi]->patchExpression())
            {
                PatchExprBinding b;
                b.patch     = pi;
                b.bndOffset = off;
                b.fvp       = &patches[pi];
                b.fn        = fn;
                d.tExpr.push_back(b);
            }
            if (!isCoupledInterfaceType(patches[pi].type)) off += patches[pi].size;
        }
    }

    // ---- the solution state ------------------------------------------------------------------
    {
        std::vector<scalar> ux(nC), uy(nC), uz(nC);
        for (label c = 0; c < nC; ++c)
        {
            ux[c] = hf.U.internal[c].x;
            uy[c] = hf.U.internal[c].y;
            uz[c] = hf.U.internal[c].z;
        }
        d.f.Ux.copyFrom(ux);
        d.f.Uy.copyFrom(uy);
        d.f.Uz.copyFrom(uz);

        std::vector<std::vector<scalar>> bx(patches.size()), by(patches.size()), bz(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const std::vector<vector>& b = hf.U.boundary[pi]->value();
            bx[pi].resize(b.size());
            by[pi].resize(b.size());
            bz[pi].resize(b.size());
            for (std::size_t i = 0; i < b.size(); ++i)
            {
                bx[pi][i] = b[i].x;
                by[pi][i] = b[i].y;
                bz[pi][i] = b[i].z;
            }
        }
        d.f.UxBnd.copyFrom(flattenBoundary(bx, patches, d.nBndFaces, 0.0));
        d.f.UyBnd.copyFrom(flattenBoundary(by, patches, d.nBndFaces, 0.0));
        d.f.UzBnd.copyFrom(flattenBoundary(bz, patches, d.nBndFaces, 0.0));
    }

    d.f.p.copyFrom(hf.p.internal);
    d.f.pBnd.copyFrom(flattenFieldBoundary(hf.p, patches, d.nBndFaces, 0.0));
    d.f.he.copyFrom(hf.he.internal);
    d.f.heBnd.copyFrom(flattenFieldBoundary(hf.he, patches, d.nBndFaces, 0.0));
    d.f.T.copyFrom(hf.T.internal);
    d.f.TBnd.copyFrom(flattenFieldBoundary(hf.T, patches, d.nBndFaces, 0.0));
    d.f.rho.copyFrom(hf.rho.internal);
    // rho pads with 1, not 0: a padded face that reached a divisor would produce an infinity rather than
    // a number that is merely wrong, and the two are not equally easy to notice.
    d.f.rhoBnd.copyFrom(flattenFieldBoundary(hf.rho, patches, d.nBndFaces, 1.0));
    d.f.psi.copyFrom(hf.psi);
    d.f.psiBnd.copyFrom(flattenBoundary(hf.psiBnd, patches, d.nBndFaces, 0.0));
    // The thermo's OWN density, which is not the solver's rho -- see RhoSolverFields. basicThermo's
    // constructor runs calculate() before any solving, so it starts equal to rho, which is exactly what
    // the reference's createFields leaves in hf.rhoThermo.
    d.f.rhoThermo.copyFrom(hf.rhoThermo);
    d.f.rhoThermoBnd.copyFrom(flattenBoundary(hf.rhoThermoBnd, patches, d.nBndFaces, 1.0));
    d.f.phiInt.copyFrom(hf.phi.internal);
    d.f.phiBnd.copyFrom(flattenBoundary(hf.phi.boundary, patches, d.nBndFaces, 0.0));
    d.f.initialMass = hf.initialMass;
    // generalizedNewtonian's nu_ as its CONSTRUCTOR left it (createFields, generalizedNewtonian.C:87):
    // iteration 1's momentum equation reads this one, and correct() replaces it at the end of the step.
    if (hf.generalizedNewtonian)
    {
        d.f.gnNu.copyFrom(hf.gnNu);
        d.f.gnNuBnd.copyFrom(flattenBoundary(hf.gnNuBnd, patches, d.nBndFaces, 0.0));
    }

    // ---- the two masks, and they are NOT the same question ------------------------------------
    {
        std::vector<label> takeU, adjustable;
        takeU.reserve(static_cast<std::size_t>(d.nBndFaces));
        adjustable.reserve(static_cast<std::size_t>(d.nBndFaces));
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            for (label i = 0; i < patches[pi].size; ++i)
            {
                // constrainHbyA: `assignable`. slip and inletOutlet are non-assignable WITHOUT fixing a
                // value, so this cannot be recovered from fixesValue below.
                takeU.push_back(hf.U.boundary[pi]->assignable() ? 0 : 1);
                // adjustPhi: `fixesValue() && !isInletOutlet()`, and BOTH halves matter --
                // mixedFvPatchField::fixesValue() is TRUE and inletOutlet inherits it, so testing
                // fixesValue alone marks an inletOutlet OUTLET as fixed outflow and leaves adjustPhi
                // nothing adjustable to balance the inflow against.
                const bool fixed =
                    hf.U.boundary[pi]->fixesValue() && !hf.U.boundary[pi]->isInletOutlet();
                adjustable.push_back(fixed ? 0 : 1);
            }
        }
        takeU.resize(static_cast<std::size_t>(d.nBndFaces), 0);
        adjustable.resize(static_cast<std::size_t>(d.nBndFaces), 0);
        d.takeUAtBoundary.copyFrom(takeU);
        d.adjustable.copyFrom(adjustable);
    }

    // ---- the closure's static geometry --------------------------------------------------------
    // REFUSED BY NAME, because the block below is gated on epsilon being present and kOmegaSST leaves
    // it EMPTY -- its second scalar is omega (rhoCreateFields_cpp.cu:665-669). So an SST case did not
    // merely skip the closure: it skipped `d.f.nut.copyFrom(...)` too, which lives inside this block,
    // and the device then ran the whole case with muEff = the LAMINAR viscosity while reporting
    // kOmegaSST. That is a wrong run, not a missing feature, and it is invisible from the device side
    // because every buffer it would have filled is simply absent.
    //
    // The device closure is the compressible kEpsilon (gpu::kEpsilonRAS) and nothing else. The frozen
    // case refuses too: `turbulence off` still needs the nut this block uploads, so a frozen SST case
    // would run laminar just as loudly.
    // The device closure carries the compressible kEpsilon AND kOmegaSST now, each in the OF-MIRROR
    // lineage (kEpsilon.cu, kOmegaSST.cu) rather than the legacy whole-closure entry points. Any other
    // RAS model still refuses: the nut upload lives inside the closure's own set-up, so running one
    // would be a laminar run wearing a turbulent model's name.
    // The mirror device kOmegaSST closure (kOmegaSST.cu) is VALIDATED and reachable by default.
    // tests/rho_sst_device_vs_openfoam.sh is the gate; measured against real OpenFOAM v2412 with every
    // linear solver at tolerance 1e-14 relTol 0 and the case's own momentum solver, so the comparison is
    // of the discretisation and not of where two Krylov solvers stopped:
    //
    //   validation/rhoSST   t=1 and t=20, every field (k omega nut U T p)   <= 1.3e-12
    //   validation/rhoTI    t=1 and t=20, k/omega/nut                       <= 1.4e-12
    //   CONTROL             the LEGACY device closure, same harness         3e+07 x the bound
    //
    // Five defects closed to get there, each with its own fail-proof measurement in the gate's header:
    // the wall production read a RECOMPUTED nutkWallFunction where omegaWallFunction reads the STORED
    // nut patch value; F1 on a boundary face was the owner cell's instead of the blender evaluated ON
    // the face; the turbulent inlets never refreshed; the second-scalar inlet mask only ever matched
    // mixingLengthEpsilon, so every kOmegaSST case had an empty omega mask; and F1's inletOutlet patch
    // snGrad read the stored value instead of the coefficients.
    //
    // BRAE_SST_DEVICE is no longer consulted. It is still accepted and ignored, because scripts and
    // benchmark harnesses set it.
    if (hf.turbulent && !hf.rasModel.empty() && hf.rasModel != "kEpsilon" && hf.rasModel != "kOmegaSST")
        throw std::runtime_error(
            "brae rhoSimpleFoam (CUDA): RASModel '" + hf.rasModel + "' -- the device closure implements "
            "the compressible kEpsilon and kOmegaSST. This case would otherwise run with NO turbulent "
            "viscosity at all, or with one that is measurably wrong. The host arm "
            "(BRAE_RHOSIMPLEFOAM_MIRROR=1) carries the same two; refusing rather than running this case "
            "without a validated closure.");
    // The device closure used to compute nutkWallFunction for EVERY wall-function face, so this arm
    // refused nutU and nutLowRe by name. It dispatches on the face's own NutWall code now, from the
    // per-face array built below, exactly as the host arm dispatches on the patch's. What is still
    // outside the ported set (nutUSpalding, nutUBlended, the atm family) is refused by createFields on
    // both arms, where the dictionary type still exists.
    // THE SECOND SCALAR rides the `epsilon` slot whichever model is running -- omega under kOmegaSST.
    // Naming it once, here, is what lets the hook and the closures take one pair of buffers instead of
    // branching on the model at every use; the closure that reads them knows which it is.
    const bool sstModel = (hf.rasModel == "kOmegaSST");
    // Every question below about "the second scalar's patch" -- its turbulent-inlet kind, whether it
    // carries a wall function, that function's coefficients -- is asked of THIS field. Asking hf.epsilon
    // walked off an empty vector under kOmegaSST, where only hf.omega is ever built.
    const GeometricField<scalar>& second = sstModel ? hf.omega : hf.epsilon;
    if (hf.turbulent && !second.internal.empty())
    {
        // The closure's boundaries take the stored-value seed (DeviceBoundary::ioStored): the closure
        // reconstructs each field's stored patch values at its first step from these coefficients.
        d.dbK   = buildDeviceBoundary(hf.k, patches, g, /*storedIoSeed=*/true);
        d.dbEps = buildDeviceBoundary(second, patches, g, /*storedIoSeed=*/true);
        // F1's patch half takes an inletOutlet face's snGrad from its coefficients (mixedFvPatchField.C:255-262), an
        // atmBoundaryLayerInlet face's at its constructor's valueFraction 1 until the first switch; outletInlet holds
        // its file value until then
        if (sstModel)
        {
            const bool fromCoeffs = !f1SnGradStored();
            seedConstructedFixedFresh(d.dbK, hf.k, patches, fromCoeffs);
            seedConstructedFixedFresh(d.dbEps, second, patches, fromCoeffs);
            d.f1SnGradFromCoeffs = fromCoeffs;
        }

        // F1 and F2 read the wall distance per CELL (arg1/arg2 in kOmegaSSTBase.C), which is a
        // different field from the per-boundary-face nearWallDist the wall functions take.
        if (sstModel) d.yCell.copyFrom(cellWallDist(m, g, patches));

        // WHICH boundary faces nut's own patch FILLS. OpenFOAM's correctNut is a field assignment, so a
        // `calculated` nut takes the expression and a fixedValue one ignores it
        // (fixedValueFvPatchField::operator= is a no-op). deviceSSTNutBoundary needs that mask; the
        // kEpsilon closure derives the same thing from its wall-function mask.
        {
            std::vector<label> cm(static_cast<std::size_t>(d.nBndFaces), 0);
            label b = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (isCoupledInterfaceType(patches[pi].type)) continue;
                for (label i = 0; i < patches[pi].size; ++i, ++b)
                    if (b < d.nBndFaces && hf.nut.boundary[pi]->bcCategory() == 2) cm[b] = 1;
            }
            d.nutCalcMask.copyFrom(cm);
        }

        d.f.k.copyFrom(hf.k.internal);
        d.f.epsilon.copyFrom(second.internal);
        d.f.nut.copyFrom(hf.nut.internal);
        d.f.nutBnd.copyFrom(flattenFieldBoundary(hf.nut, patches, d.nBndFaces, 0.0));
        if (!hf.alphat.internal.empty())
        {
            d.f.alphat.copyFrom(hf.alphat.internal);
            // The BOUNDARY alphat too. A device-resident alphaEff reads it on every patch face, and a
            // wall carrying compressible::alphatWallFunction has a patch value the adjacent cell does
            // not: leaving this unseeded would drop the turbulent half of the energy diffusivity at
            // exactly the wall where it is largest.
            d.f.alphatBnd.copyFrom(flattenFieldBoundary(hf.alphat, patches, d.nBndFaces, 0.0));

            // ...and WHICH faces the closure must recompute, with which Prt. OpenFOAM's
            // EddyDiffusivity::correctNut is a whole-field assignment, `alphat_ = rho*nut/Prt_`
            // (EddyDiffusivity.C:38): every ASSIGNABLE patch -- `calculated` on an inlet or outlet --
            // takes rho_b*nut_b/Prt with the MODEL's Prt, a fixedValue patch ignores the assignment
            // (fixedValueFvPatchField::operator= is a no-op), and compressible::alphatWallFunction
            // recomputes rho_w*nut_w/Prt_ with its OWN Prt in updateCoeffs. This mask used to cover the
            // wall-function faces only, so the calculated faces kept the 0/alphat seed for the whole run
            // on the device while the host (correctAlphatBoundary) and OpenFOAM moved them: measured on
            // rhoKE at iteration 3 with the closure solvers pinned, he 1.3e-06 / T 1.2e-08 device against
            // host from that alone. Same predicate as the host's: skip fixesValue, wall Prt else model Prt.
            std::vector<label>  am(static_cast<std::size_t>(d.nBndFaces), 0);
            std::vector<scalar> ap(static_cast<std::size_t>(d.nBndFaces), scalar(0.85));
            label abi = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                const bool wf = pi < hf.alphatWallFn.size() && hf.alphatWallFn[pi] != 0;
                const bool fixes = pi < hf.alphat.boundary.size() && hf.alphat.boundary[pi]->fixesValue();
                const scalar pr = wf ? (pi < hf.alphatPrt.size() ? hf.alphatPrt[pi] : scalar(0.85)) : hf.Prt;
                for (label i = 0; i < patches[pi].size; ++i, ++abi)
                {
                    if (abi >= d.nBndFaces) break;
                    if (wf || !fixes) { am[abi] = 1; ap[abi] = pr; }
                }
            }
            d.alphatWallMask.copyFrom(am);
            d.alphatPrtFace.copyFrom(ap);
        }

        // The TURBULENT INLETS, per boundary face. OF's turbulentIntensityKineticEnergyInlet and
        // turbulentMixingLengthDissipationRateInlet recompute their value every updateCoeffs, so the
        // closure needs the per-face intensity / mixing length rather than the seeded k and epsilon.
        // No per-face Cmu: under kEpsilon the inlet's Cmu is the model's on every face (the patch's own
        // entry is overridden at ...DissipationRateInlet...C:149 by a coeffDict entry kEpsilon always
        // adds, kEpsilon.C:102-108), which the closure takes from KEpsilonInput::co.
        // The walk is flattenBoundary's -- every patch in order -- which is unambiguous here because
        // this function has already refused any coupled patch.
        {
            std::vector<label>  km(static_cast<std::size_t>(d.nBndFaces), 0);
            std::vector<label>  em(static_cast<std::size_t>(d.nBndFaces), 0);
            std::vector<scalar> ki(static_cast<std::size_t>(d.nBndFaces), scalar(0));
            std::vector<scalar> el(static_cast<std::size_t>(d.nBndFaces), scalar(0));
            label bi = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                // Kind 0 is intensityK, 1 is mixingLengthEpsilon (TurbulentInletPatchField::Kind); -1 on
                // every other patch type, which is what lets this tell "no such patch" from "a patch
                // whose coefficient happens to be zero".
                const int  kk = hf.k.boundary[pi]->turbulentInletKind();
                const int  ek = second.boundary[pi]->turbulentInletKind();
                const scalar kc = hf.k.boundary[pi]->turbulentInletCoefficient();
                const scalar ec = second.boundary[pi]->turbulentInletCoefficient();
                for (label i = 0; i < patches[pi].size; ++i, ++bi)
                {
                    if (bi >= d.nBndFaces) break;
                    if (kk == 0) { km[bi] = 1; ki[bi] = kc; d.hasTurbulentInlet = true; }
                    // The mask CARRIES the kind, because the device updater needs to know which of the
                    // two mixing-length inlets it is evaluating: 1 = epsilon (Cmu^0.75*k^1.5/L),
                    // 2 = omega (sqrt(k)/(Cmu^0.25*L)). Testing only for 1 here left every kOmegaSST
                    // case with an EMPTY omega mask, so its turbulentMixingLengthFrequencyInlet never
                    // fired -- rhoTI's omega inlet stayed at the placeholder 100 against OpenFOAM's 115.5.
                    if (ek == 1 || ek == 2) { em[bi] = ek; el[bi] = ec; d.hasTurbulentInlet = true; }
                }
            }
            if (d.hasTurbulentInlet)
            {
                d.turbInletKMask.copyFrom(km);
                d.turbInletEpsMask.copyFrom(em);
                d.turbInletKInt.copyFrom(ki);
                d.turbInletEpsLen.copyFrom(el);
            }
        }

        // The predicate is the BC's, not the patch type's -- see the header.
        std::vector<char> wfPatch(patches.size(), 0);
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            wfPatch[pi] = second.boundary[pi]->isTurbulenceWallFunction() ? 1 : 0;
        }
        d.wall = buildDeviceWallData(m, g, patches, hf.U, wfPatch);
        d.wall.refreshUw = wallVelocityMovesWithCells(hf.U, patches);

        // The per-FACE question, which is not the per-cell one DeviceWallData answers: a cell can touch a
        // wall and an inlet at once, and correctNut must give those two faces different values.
        const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, patches);
        std::vector<label>  mask;
        std::vector<scalar> yBnd;
        // Each wall function's OWN coefficients, per face: the NUT patch's entry for nutkWallFunction
        // (boundary-face order), the EPSILON patch's for epsilonWallFunction (wall-face order, the one
        // buildDeviceWallData built). OpenFOAM reads them per patch field (wallFunctionCoefficients);
        // the model-wide value the kernels fall back to is the legacy drivers' approximation.
        std::vector<scalar> nCmu25, nKappa, nE, nYpl;
        std::vector<label>  nKind;   // per boundary face: which nut wall function (a NutWall code)
        std::vector<scalar> eCmu25, eCmu75, eKappa, eE, eYpl, eBeta1;
        std::vector<label> f1One;
        label bndIdx = 0;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const bool isWF = isTurbWallPatch(patches, pi, wfPatch);
            // A wall or empty patch takes F1 = 1; every other patch has it evaluated from the patch's
            // own k, omega and cross-diffusion. Keyed on the MESH patch type, as OpenFOAM's wallDist is.
            const bool f1IsOne = (patches[pi].type == "wall" || patches[pi].type == "empty");
            const WallFunctionCoeffs& nc = hf.nut.boundary[pi]->wallCoeffs();
            const WallFunctionCoeffs& ec = second.boundary[pi]->wallCoeffs();
            for (label i = 0; i < patches[pi].size; ++i, ++bndIdx)
            {
                mask.push_back(isWF ? 1 : 0);
                f1One.push_back(f1IsOne ? 1 : 0);
                yBnd.push_back(isWF ? yW[pi][i] : scalar(0.0));
                nCmu25.push_back(std::pow(nc.Cmu, 0.25));
                nKappa.push_back(nc.kappa);
                nE.push_back(nc.E);
                nYpl.push_back(nc.yPlusLam());
                // WHICH member of the family this face carries, from 0/nut's boundaryField type -- read
                // by createFields, the last place the dictionary type exists. Per FACE because that is
                // how the kernel is indexed; the source is per PATCH.
                nKind.push_back(pi < hf.nutWallKind.size() ? hf.nutWallKind[pi]
                                                          : static_cast<int>(NutWall::Nutk));
                if (isWF)
                {
                    eCmu25.push_back(std::pow(ec.Cmu, 0.25));
                    eCmu75.push_back(std::pow(ec.Cmu, 0.75));
                    eKappa.push_back(ec.kappa);
                    eE.push_back(ec.E);
                    eYpl.push_back(ec.yPlusLam());
                    eBeta1.push_back(ec.beta1);
                }
                // The wall-face ORDER has to be the one buildDeviceWallData built, because
                // deviceGatherWallNu indexes into it -- so it is recorded here, where that order is
                // decided, rather than reconstructed by a caller walking the patches again.
                if (isWF) d.wfFaceOfBnd.push_back(bndIdx);
            }
        }
        mask.resize(static_cast<std::size_t>(d.nBndFaces), 0);
        f1One.resize(static_cast<std::size_t>(d.nBndFaces), 0);
        yBnd.resize(static_cast<std::size_t>(d.nBndFaces), scalar(0.0));
        d.wfBndMask.copyFrom(mask);
        d.f1OneMask.copyFrom(f1One);
        d.wallYBndFace.copyFrom(yBnd);
        nCmu25.resize(static_cast<std::size_t>(d.nBndFaces), std::pow(scalar(0.09), 0.25));
        nKappa.resize(static_cast<std::size_t>(d.nBndFaces), scalar(0.41));
        nE.resize(static_cast<std::size_t>(d.nBndFaces), scalar(9.8));
        nYpl.resize(static_cast<std::size_t>(d.nBndFaces), WallFunctionCoeffs{}.yPlusLam());
        d.nutWfCmu25Bnd.copyFrom(nCmu25);
        d.nutWfKappaBnd.copyFrom(nKappa);
        d.nutWfEBnd.copyFrom(nE);
        d.nutWfYplLamBnd.copyFrom(nYpl);
        nKind.resize(static_cast<std::size_t>(d.nBndFaces), static_cast<int>(NutWall::Nutk));
        d.nutWfKindBnd.copyFrom(nKind);
        if (static_cast<int>(eCmu25.size()) != d.wall.nWF)
        {
            throw std::runtime_error("rhoSimpleFoam createFields: the epsilon wall-function coefficient list ("
                                     + std::to_string(eCmu25.size()) + " faces) does not match the wall-face set ("
                                     + std::to_string(d.wall.nWF) + "); the two walks disagree on what a wall is");
        }
        d.wall.wfCmu25.copyFrom(eCmu25);
        d.wall.wfCmu75.copyFrom(eCmu75);
        d.wall.wfKappa.copyFrom(eKappa);
        d.wall.wfE.copyFrom(eE);
        d.wall.wfYplLam.copyFrom(eYpl);
        // omegaWallFunction's own beta1 (omegaWallFunctionFvPatchScalarField.C:222, :408); without, the wall took the
        // model's. CONTROL BRAE_CONTROL_RHO_MIRROR_WALL_BETA1_MODEL=1: without
        if (std::getenv("BRAE_CONTROL_RHO_MIRROR_WALL_BETA1_MODEL"))
        {
            std::printf("CONTROL BRAE_CONTROL_RHO_MIRROR_WALL_BETA1_MODEL INJECTED: the omega wall function takes the "
                        "model's beta1; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        else
        {
            d.wall.wfBeta1.copyFrom(eBeta1);
        }
    }

    return d;
}

} // namespace rhoSimple
} // namespace gpu
} // namespace brae
