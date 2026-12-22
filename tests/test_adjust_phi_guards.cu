// deviceAdjustPhi against OpenFOAM's own two guards.
//
// OF adjustPhi.C:90-119 is not one clause but three:
//
//     scalar totalFlux = VSMALL + sum(mag(phi)).value();          // INTERNAL faces only: Foam::sum()
//                                    // of a GeometricField is gSum(f1.primitiveField())
//                                    // (GeometricFieldFunctions.C:470-497), so the boundary is excluded
//     if (magAdjustableMassOut > VSMALL && magAdjustableMassOut/totalFlux > SMALL)
//         massCorr = (massIn - fixedMassOut)/adjustableMassOut;
//     else if (mag(fixedMassOut - massIn)/totalFlux > 1e-8)
//         FatalErrorInFunction << "Continuity error cannot be removed by adjusting the outflow..."
//
// brae's device kernel had only `if (fabs(adjOut) > 1e-300) massCorr = (massIn - fixedOut)/adjOut;`
// and no else. That differs from OpenFOAM twice:
//
//   1. OF's test is RELATIVE, against totalFlux. An absolute 1e-300 accepts an adjustable outflow that
//      is negligible beside the flux already in the domain and then DIVIDES BY IT -- precisely the
//      uninitialised-outflow case whose remedy OF's message spells out.
//   2. OF REFUSES on the other branch. brae carried on with massCorr = 1.0 and handed the pressure
//      equation a right-hand side that does not satisfy global continuity, which converges to something
//      plausible and wrong.
//
// Both HOST twins already implemented the full clause -- rhoPEqn_cpp.cu:99-122 and
// simpleFoam/pEqn_cpp.cu:92-125 -- so the device kernel was the one of the three that did not, while
// being the one all six device call sites reach (rhoPEqn.cu, rhoPcEqn.cu, simpleFoam/pEqn.cu and three
// in device_simple_foam.cu, i.e. the shipped incompressible solver as well as the OF-mirror one).
//
// NO FIXTURE IS NEEDED and none would be better. The guards are arithmetic on three flux sums, so the
// inputs can be constructed exactly -- including the cases a real mesh would only reach by accident.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_simple.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"
#include "geometric_field.cuh"
#include "rhoPEqn_cpp.cuh"
#include "inter_peqn_cpp.cuh"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace brae;

static int failures = 0;
// The rhoBox mesh arms 8 and 9 read: argv[1] when given (CMake passes the source tree's validation/rhoBox, so a build
// directory anywhere finds it), else validation/rhoBox from the working directory or its parent. A build tree that is
// not beside its source (a shipped tree's build) failed both arms on "mesh reachable" before.
static std::string rhoBoxRoot = "";

static void check(const std::string& what, bool ok)
{
    if (!ok) ++failures;
    std::printf("     %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
}

// One call, reporting whether it threw and what it returned. `adjOut` is placed on an adjustable face,
// `fixedOut` on a non-adjustable one, and `massIn` as a negative (inflow) face.
struct Result { bool threw = false; scalar massCorr = 0; bool closedVolume = true; std::string msg; };

static Result run(scalar massIn, scalar fixedOut, scalar adjOut, scalar internalFlux)
{
    // Three boundary faces: inflow, fixed outflow, adjustable outflow.
    const std::vector<scalar> phiB = { -massIn, fixedOut, adjOut };
    const std::vector<label>  adj  = { 0, 0, 1 };
    DeviceBuffer<scalar> dPhiB(phiB);
    DeviceBuffer<label>  dAdj(adj);
    // totalFlux. OF sums mag(phi) over the INTERNAL faces only (Foam::sum() of a GeometricField is
    // gSum of the primitive field), so a domain with a large interior flux makes a given adjustable
    // outflow relatively smaller -- which is the entire point of the relative guard and cannot be
    // expressed without this term.
    DeviceBuffer<scalar> dPhiInt(std::vector<scalar>{ internalFlux });

    Result r;
    try { r.massCorr = deviceAdjustPhi(dAdj, dPhiB, &dPhiInt, &r.closedVolume); }
    catch (const std::exception& e) { r.threw = true; r.msg = e.what(); }
    return r;
}

int main(
    int argc,
    char** argv)
{
    if (argc > 1)
    {
        rhoBoxRoot = argv[1];
    }
    std::printf("deviceAdjustPhi: OpenFOAM's two guards (adjustPhi.C:90-119)\n");

    // ---- 1. THE ORDINARY CASE still behaves, and is the negative control for everything below. ----
    // massIn 3, fixedOut 0.5, adjOut 2 against an interior flux of 10: the adjustable outflow is a
    // healthy fraction of totalFlux, so OF takes the first branch.
    //
    // (3 - 0.5)/2 = 1.25, deliberately NOT 1. massCorr's default when neither branch fires is exactly
    // 1.0, so a case whose answer happens to be 1 cannot distinguish "computed it" from "left it alone" --
    // the first version of this check used 2/0.5/1.5, which is 1.0, and would have passed against a
    // kernel that did no arithmetic at all.
    {
        const Result r = run(3.0, 0.5, 2.0, 10.0);
        const double want = (3.0 - 0.5) / 2.0;
        check("a well-posed case does NOT throw (negative control)", !r.threw);
        std::printf("       %-56s %.12g (want %.12g)\n", "(massCorr)", (double)r.massCorr, want);
        check("...and returns (massIn - fixedMassOut)/adjustableMassOut",
              std::fabs((double)r.massCorr - want) < 1e-12);
        check("...a value that is NOT the untouched default of 1 (non-vacuous)",
              std::fabs(want - 1.0) > 0.1);
    }

    // ---- 2. THE REFUSAL: no adjustable outflow, and a continuity error that needs one. ----
    // massIn 2, fixedOut 0.5, adjOut 0. OF's first branch fails on magAdjustableMassOut > VSMALL, and
    // |fixedMassOut - massIn|/totalFlux = 1.5/12.5 is far above 1e-8, so OF exits fatally.
    // brae previously returned massCorr = 1.0 and scaled nothing, silently.
    {
        const Result r = run(2.0, 0.5, 0.0, 10.0);
        check("no adjustable outflow + a real continuity error REFUSES", r.threw);
        check("...and the refusal names the OpenFOAM remedy",
              r.msg.find("potentialFoam") != std::string::npos);
        check("...and reports the four numbers OpenFOAM reports",
              r.msg.find("total flux") != std::string::npos
           && r.msg.find("adjustable mass outflow") != std::string::npos);
    }

    // ---- 3. THE RELATIVE GUARD, which is the clause an absolute test cannot express. ----
    // adjOut = 1e-20 is comfortably above the old `fabs(adjOut) > 1e-300`, so the previous code took the
    // first branch and computed massCorr = 1.5/1e-20 = 1.5e+20 -- scaling a vanishing outflow by twenty
    // orders of magnitude. OF's magAdjustableMassOut/totalFlux > SMALL (1e-15) rejects it: 1e-20/12.5 is
    // 8e-22. This is the case the two forms disagree on, and it is why the test is relative.
    {
        const Result r = run(2.0, 0.5, 1.0e-20, 10.0);
        check("a NEGLIGIBLE adjustable outflow is refused, not divided by", r.threw);
        if (!r.threw)
            std::printf("       %-56s %.6g\n", "(massCorr the absolute test would have produced)",
                        (double)r.massCorr);
    }

    // ---- 4. NO adjustable outflow and NO continuity error: OF does neither, and nor must brae. ----
    // massIn == fixedMassOut, so the second branch's test is 0 > 1e-8, false. OF falls through with
    // massCorr = 1.0. A refusal here would be a false positive on a perfectly balanced case.
    {
        const Result r = run(2.0, 2.0, 0.0, 10.0);
        check("a BALANCED case with no adjustable outflow does not throw", !r.threw);
        check("...and leaves massCorr at 1", !r.threw && std::fabs((double)r.massCorr - 1.0) < 1e-15);
    }

    // ---- 5. THE NORMALISER INCLUDES THE INTERNAL FACES, not just the boundary slice. ----
    // Same three boundary faces both times; only the interior flux differs. With a small interior the
    // adjustable outflow is a large fraction of totalFlux and OF adjusts; with a large one it is below
    // SMALL and OF refuses. A kernel normalising on the boundary alone -- which is all deviceAdjustPhi
    // is handed unless the caller passes the internal flux -- cannot tell these two apart.
    {
        const Result small = run(2.0, 0.5, 1.0e-13, 1.0e-3);
        const Result large = run(2.0, 0.5, 1.0e-13, 1.0e+6);
        std::printf("       %-56s small interior: %s, large interior: %s\n",
                    "(same boundary, different totalFlux)",
                    small.threw ? "refused" : "adjusted", large.threw ? "refused" : "adjusted");
        check("totalFlux includes the INTERNAL faces (the two cases differ)",
              small.threw != large.threw);
    }

    // ---- 6. closedVolume is MEASURED, not implied by the call having run. ----
    // OF adjustPhi.C:145-147 returns `closed` only when massIn, fixedMassOut AND adjustableMassOut are
    // ALL negligible against totalFlux. The device drivers used to hardcode `closedVolume = true` after
    // deviceAdjustPhi -- right on every genuinely closed fixture, and wrong on rhoBoxP (an OPEN case
    // whose p is all-Neumann via an inletOutlet outlet), where the closed-volume mass correction then
    // shifted p by a uniform +43 Pa per outer iteration while the residual sat at 8.6e-15.
    std::printf("  6. closedVolume is measured from the fluxes\n");
    {
        const Result open   = run(3.0, 0.5, 2.0, 10.0);      // real through-flow
        const Result closed = run(1e-20, 1e-20, 1e-20, 10.0); // every boundary flux negligible
        check("a through-flow case is NOT closed", !open.threw && !open.closedVolume);
        check("an all-negligible boundary IS closed", !closed.threw && closed.closedVolume);
        // the two cases must DISAGREE, or a hardcoded value passes both
        check("...and the two disagree (a hardcoded answer cannot)",
              open.closedVolume != closed.closedVolume);
    }

    // ---- 7. THE NORMALISER EXCLUDES THE BOUNDARY FACES -- the straddle that proves it. ----
    // massIn 1, fixedOut 1+2e-8, no adjustable outflow, interior flux 1. With OF's internal-only
    // totalFlux the residual continuity error is 2e-8/1 > 1e-8 and the fatal fires; a normaliser that
    // also summed the boundary (1 + 2 = 3) reads 6.7e-9 and sails past it. The companion at d = 5e-9
    // sits below the threshold under EITHER normaliser, so the pair pins the throw to the threshold
    // itself and not to a kernel that throws at anything.
    std::printf("  7. totalFlux excludes the boundary faces (gSum of the primitive field)\n");
    {
        const Result hot  = run(1.0, 1.0 + 2.0e-8, 0.0, 1.0);
        const Result cool = run(1.0, 1.0 + 5.0e-9, 0.0, 1.0);
        check("a 2e-8 relative error against the INTERNAL flux refuses", hot.threw);
        check("...and 5e-9 does not (the throw is the threshold, not noise)", !cool.threw);
    }

    // ---- 8. THE HOST TWIN agrees, through cpu::rhoSimple::adjustPhi on a real mesh. ----
    // The host copies used to add the boundary faces into totalFlux (rhoPEqn_cpp.cu and
    // simpleFoam/pEqn_cpp.cu both), which is exactly the case arm 7 straddles: on these inputs the
    // inflated normaliser does NOT throw where OpenFOAM does. rhoBox's mesh carries the patch shapes;
    // every flux is hand-set, so the arithmetic is the same exact straddle as arm 7.
    std::printf("  8. the host twin normalises the same way\n");
    {
        std::string root = rhoBoxRoot.empty() ? std::string("validation/rhoBox") : rhoBoxRoot;
        if (rhoBoxRoot.empty() && !std::ifstream(root + "/constant/polyMesh/boundary").good()) root = "../" + root;
        if (!std::ifstream(root + "/constant/polyMesh/boundary").good())
        {
            check("validation/rhoBox mesh reachable for the host arm", false);
        }
        else
        {
            PrimitiveMesh m;
            m.read(root + "/constant/polyMesh");
            FvGeometry g;
            g.build(m);
            const std::vector<FvPatch> fvp = buildPatches(m, g);

            auto hostRun = [&](scalar d) -> bool
            {
                // inlet (patch 0, FixedValue U): face 0 carries the inflow, face 1 the fixed outflow;
                // outlet (ZeroGradient U) is adjustable with zero flux, walls are fixed with zero flux.
                GeometricField<vector> U;
                GeometricField<scalar> p;
                SurfaceScalarField     phi;
                U.internal.assign(static_cast<std::size_t>(m.nCells()), vector{});
                p.internal.assign(static_cast<std::size_t>(m.nCells()), 0.0);
                phi.internal.assign(static_cast<std::size_t>(m.nInternalFaces()), 0.0);
                phi.internal[0] = 1.0;   // totalFlux's internal half = 1
                for (const auto& q : fvp)
                {
                    const bool adjustable = (q.name == "outlet");
                    if (adjustable)
                        U.boundary.push_back(std::make_unique<ZeroGradientPatchField<vector>>(q));
                    else
                        U.boundary.push_back(std::make_unique<FixedValuePatchField<vector>>(
                            q, true, vector{}, std::vector<vector>{}));
                    // all-Neumann p, so adjustPhi's needsRef gate lets the guards run
                    p.boundary.push_back(std::make_unique<ZeroGradientPatchField<scalar>>(q));
                    phi.boundary.emplace_back(static_cast<std::size_t>(q.size), 0.0);
                }
                phi.boundary[0][0] = -1.0;       // massIn = 1
                phi.boundary[0][1] = 1.0 + d;    // fixedMassOut = 1 + d
                bool threw = false;
                try { cpu::rhoSimple::adjustPhi(phi, U, p, m, fvp); }
                catch (const std::exception&) { threw = true; }
                return threw;
            };

            check("host: a 2e-8 relative error against the INTERNAL flux refuses", hostRun(2.0e-8));
            check("host: ...and 5e-9 does not", !hostRun(5.0e-9));
        }
    }

    // ---- 9. interFoam's host copy, cpu::interFoam::adjustPhi -- the one the interFoam pressure
    // corrector, CorrectPhi on both arms and the device pressure step's adjustPhi hook all call. It
    // summed the boundary into totalFlux after the other two had been corrected; on arm 7's straddle it
    // did not stop where OpenFOAM does. Same mesh, same hand-set fluxes as arm 8.
    std::printf("  9. interFoam's host copy normalises the same way, and stops in OpenFOAM's words\n");
    {
        std::string root = rhoBoxRoot.empty() ? std::string("validation/rhoBox") : rhoBoxRoot;
        if (rhoBoxRoot.empty() && !std::ifstream(root + "/constant/polyMesh/boundary").good()) root = "../" + root;
        if (!std::ifstream(root + "/constant/polyMesh/boundary").good())
        {
            check("validation/rhoBox mesh reachable for the interFoam arm", false);
        }
        else
        {
            PrimitiveMesh m;
            m.read(root + "/constant/polyMesh");
            FvGeometry g;
            g.build(m);
            const std::vector<FvPatch> fvp = buildPatches(m, g);

            // inlet: face 0 inflow 1, face 1 fixed outflow 1 + d; outlet (zeroGradient U) adjustable,
            // its first face carrying `adj`
            struct InterRun { bool threw = false; std::string msg; scalar outFace = 0; };
            auto interRun = [&](scalar d, scalar adj) -> InterRun
            {
                GeometricField<vector> U;
                SurfaceScalarField     phi;
                U.internal.assign(static_cast<std::size_t>(m.nCells()), vector{});
                phi.internal.assign(static_cast<std::size_t>(m.nInternalFaces()), 0.0);
                phi.internal[0] = 1.0;   // totalFlux's internal half = 1
                std::size_t outlet = fvp.size();
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    const FvPatch& q = fvp[pi];
                    if (q.name == "outlet")
                    {
                        outlet = pi;
                        U.boundary.push_back(std::make_unique<ZeroGradientPatchField<vector>>(q));
                    }
                    else
                    {
                        U.boundary.push_back(std::make_unique<FixedValuePatchField<vector>>(
                            q, true, vector{}, std::vector<vector>{}));
                    }
                    phi.boundary.emplace_back(static_cast<std::size_t>(q.size), 0.0);
                }
                phi.boundary[0][0] = -1.0;       // massIn = 1
                phi.boundary[0][1] = 1.0 + d;    // fixedMassOut = 1 + d
                if (outlet < fvp.size()) phi.boundary[outlet][0] = adj;
                InterRun r;
                try { cpu::interFoam::adjustPhi(phi, U, true, fvp); }
                catch (const std::exception& e) { r.threw = true; r.msg = e.what(); }
                if (outlet < fvp.size()) r.outFace = phi.boundary[outlet][0];
                return r;
            };

            const InterRun hot  = interRun(2.0e-8, 0.0);
            const InterRun cool = interRun(5.0e-9, 0.0);
            check("interFoam: a 2e-8 relative error against the INTERNAL flux stops", hot.threw);
            check("interFoam: ...and 5e-9 does not", !cool.threw);
            check("interFoam: ...in OpenFOAM's words",
                  hot.msg.find("Continuity error cannot be removed by adjusting the outflow")
                  != std::string::npos);
            // the four numbers as OpenFOAM prints them, %.6e: std::to_string's %f wrote all four as
            // 0.000000 on damBreak. Total flux is 1 -- VSMALL + the internal face alone -- and would be 3
            // under the old normaliser, which is the number this arm's straddle is about.
            check("interFoam: ...with its four numbers, the normaliser internal-only",
                  hot.msg.find("Total flux              : 1.000000e+00") != std::string::npos
                  && hot.msg.find("Specified mass inflow   : 1.000000e+00") != std::string::npos
                  && hot.msg.find("Specified mass outflow  : 1.000000e+00") != std::string::npos
                  && hot.msg.find("Adjustable mass outflow : 0.000000e+00") != std::string::npos);
            // THE NEGATIVE CONTROL: an adjustable outflow scales, to (massIn - fixed)/adj, not 1
            const InterRun scaled = interRun(-0.5, 0.25);
            check("interFoam: an adjustable outflow is scaled, not refused", !scaled.threw);
            check("interFoam: ...to (massIn - fixedMassOut)/adjustableMassOut of itself",
                  std::fabs((double)scaled.outFace - 0.25*((1.0 - 0.5)/0.25)) < 1e-15);
        }
    }

    if (failures == 0) std::printf("PASS\n");
    else               std::printf("FAIL (%d)\n", failures);
    return failures == 0 ? 0 : 1;
}
