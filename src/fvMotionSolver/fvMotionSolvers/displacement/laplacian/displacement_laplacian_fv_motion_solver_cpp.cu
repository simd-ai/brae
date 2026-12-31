#include "inter_phase_time.cuh"
#include "displacement_laplacian_fv_motion_solver_cpp.cuh"
#include "uniform_interpolated_displacement_cpp.cuh"
#include "face_cpp.cuh"
#include "cell_motion_file_types.cuh"   // refuseCellMotionFileTypes: the cell motion file's own patch types
#include "foam_field_reader.cuh"
#include "time_instances.cuh"
#include "fv_patch_field.cuh"
#include "fvc.cuh"
#include "fvm.cuh"
#include "geometric_field.cuh"
#include "patch_set.cuh"
#include "patch_wave_cpp.cuh"
#include "primitive_patch_cpp.cuh"
#include "scheme_parse.cuh"
#include "solution_directions.cuh"
#include <sstream>
#include <cstring>
#include <cstdio>
#include <optional>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace brae {

namespace {

const char* const WHO = "brae displacementLaplacian: ";

bool fileExists(const std::string& path)
{
    return std::filesystem::exists(path) || std::filesystem::exists(path + ".gz");
}

// the tokens of an fvSchemes entry, the specific key first and `default` after it (fvSchemes.C: the named scheme, else
// the block's default). Read by STATEMENT (fvSchemesStatement): FoamDict splits a key such as
// `laplacian(diffusivity,cellDisplacement)` at its parenthesis, so a lookup by that key never found the case's own entry
// and the default stood in for it -- MEASURED on wingMotion2D_pimpleFoam's displacement form, whose named entry
// `Gauss linear corrected` was read as the default `Gauss linear limited corrected 0.5` and refused
std::vector<std::string> schemeTokens(
    const std::string& caseDir,
    const char* section,
    const std::string& key)
{
    const std::string statement = fvSchemesStatement(caseDir, section, key);
    if (statement.empty())
    {
        throw std::runtime_error(
            std::string(WHO) + "system/fvSchemes' " + section + " has neither `" + key + "` nor a default.");
    }
    std::vector<std::string> tokens;
    std::istringstream in(statement);
    std::string t;
    while (in >> t)
    {
        tokens.push_back(t);
    }
    return tokens;
}

std::string joined(const std::vector<std::string>& tokens)
{
    std::string s;
    for (const std::string& t : tokens)
    {
        s += (s.empty() ? "" : " ") + t;
    }
    return s;
}

// a `uniform (x y z)` entry, which is the only form read here
vector uniformVector(
    const FoamDict& d,
    const std::string& key,
    const std::string& where)
{
    const std::vector<std::string>* v = d.find(key);
    if (!v || v->empty() || v->front() != "uniform")
    {
        throw std::runtime_error(
            std::string(WHO) + where + "'s `" + key + "` is not `uniform (x y z)`. Only a uniform value "
            "is read.");
    }
    const std::vector<scalar> c = d.scalarListOr(key, {});
    if (c.size() != 3)
    {
        throw std::runtime_error(std::string(WHO) + where + "'s `" + key + "` is not a vector.");
    }
    return vector{c[0], c[1], c[2]};
}

// A point condition this solver does not carry, refused by its name with what it needs. Under an fv motion solver
// cellMotionBoundaryTypes (fvMotionSolverTemplates.C:36-67) gives the cell field `cellMotion` for a fixedValue-derived
// point condition and the point condition's OWN type name otherwise, which fvPatchField::New then looks up: a point
// condition with no fv counterpart stops OpenFOAM there (fvPatchFieldNew.C:49, `Unknown patchField type`; measured for
// `value` and `exprValue` under displacementLaplacian in interFoam).
[[noreturn]] void refuseUnported(
    const std::string& type,
    const std::string& patch)
{
    const std::string at = std::string(WHO) + "pointDisplacement's patch `" + patch + "` is `" + type + "`. ";
    if (type == "value" || type == "exprValue")
    {
        throw std::runtime_error(
            at + "It is a valuePointPatchField that does not derive from fixedValue (" + type +
            "PointPatchField.H), so OpenFOAM's fv motion solvers hand the cell motion field the type name `" + type +
            "` (fvMotionSolverTemplates.C:36-67) and stop: `Unknown patchField type " + type + "` "
            "(fvPatchFieldNew.C:49). The point motion solvers that would take it are not ported; refused.");
    }
    if (type == "edgeSlipDisplacement" || type == "pointAttraction")
    {
        throw std::runtime_error(
            at + "It moves the patch's points onto the feature edges or points of an edgeMesh file (" + type +
            (type == "pointAttraction" ? "DisplacementPointPatchVectorField.H:30-40" : "PointPatchVectorField.C") +
            "), and it does not derive from fixedValue, so OpenFOAM's fv motion solvers stop on it as on `value` "
            "(fvMotionSolverTemplates.C:36-67, fvPatchFieldNew.C:49). brae reads no edgeMesh; refused.");
    }
    if (type == "lumpedPointDisplacement")
    {
        throw std::runtime_error(
            at + "Its motion comes from a lumpedPointMovement model coupled to an external structural code "
            "(lumpedPointDisplacementPointPatchVectorField.C, constant/lumpedPointMovement). brae ports neither "
            "the model nor the coupling; refused.");
    }
    if (type == "oscillatingVelocity" || type == "angularOscillatingVelocity")
    {
        throw std::runtime_error(
            at + "It is a velocity condition for a velocity motion solver's pointMotionU; on pointDisplacement it "
            "would be read as a displacement. Refused.");
    }
    throw std::runtime_error(
        at + "Ported: fixedValue, zeroGradient, empty, waveMaker, oscillatingDisplacement, "
        "angularOscillatingDisplacement, waveDisplacement, timeVaryingUniformFixedValue, zeroFixedValue, "
        "solidBodyMotionDisplacement, uniformInterpolatedDisplacement, surfaceDisplacement, surfaceSlipDisplacement. "
        "A constraint type (slip, symmetry, ...) also constrains the corner points (pointConstraints), which is not.");
}

GamgControls readSolverEntry(
    const FoamDict& solvers,
    const std::string& name)
{
    const FoamDict* d = solvers.subDict(name);
    if (!d)
    {
        throw std::runtime_error(
            std::string(WHO) + "system/fvSolution has no solver entry for `" + name + "`. "
            "solution::solverDict reads it with a mandatory lookup.");
    }
    const std::string solver = d->wordOr("solver", "");
    if (solver != "GAMG")
    {
        throw std::runtime_error(
            std::string(WHO) + "system/fvSolution solves `" + name + "` with `solver " + solver + "`. Only "
            "GAMG is ported for the displacement equation.");
    }
    return readGamgControls(
        *d,
        d->scalarOr("tolerance", scalar(1e-6)),
        d->scalarOr("relTol", scalar(0)),
        d->intOr("maxIter", 1000),
        std::string(WHO) + "system/fvSolution's GAMG entry for " + name + " ");
}

// surfaceSlipDisplacementFvPatchField's value: a slip's evaluate on `cells` with the patch's normals as they stand,
// the tangential part of each face cell's value (basicSymmetryFvPatchField.C:99-116), from the class the equation's
// own slip patch is, so the two cannot differ
std::vector<vector> slipValues(
    const FvPatch& p,
    const std::vector<vector>& cells)
{
    SymmetryPlanePatchField<vector> slip(p, true);
    slip.evaluate(cells);
    return slip.value();
}

} // namespace

std::unique_ptr<DisplacementLaplacianFvMotionSolver> DisplacementLaplacianFvMotionSolver::New(
    const FoamDict& coeffs,
    const std::string& caseDir,
    const std::string& startDir,
    bool gravityRegistered,
    bool densityField)
{
    std::unique_ptr<DisplacementLaplacianFvMotionSolver> s(new DisplacementLaplacianFvMotionSolver());
    s->caseDir_ = caseDir;
    s->gravityRegistered_ = gravityRegistered;
    s->densityField_ = densityField;
    s->bodyClock_ = SixDoFStepClock::fromCase(caseDir, startDir);

    // motionDiffusivity::New(mesh, coeffDict().lookup("diffusivity")): the type word, then inverseDistance's patches as
    // wordRes (inverseDistanceDiffusivity.C:54-61). A bare parenthesis is a token of its own, so only those are the list's
    // and a quoted pattern keeps its own, `"(left|right)wall"`.
    // CONTROL BRAE_CONTROL_DIFFUSIVITY_PARENS_STRIPPED=1: every parenthesis stripped from each word (`left|rightwall`), as
    // before
    static const bool parensStripped = [] {
        const char* v = std::getenv("BRAE_CONTROL_DIFFUSIVITY_PARENS_STRIPPED");
        const bool c = v && *v && std::string(v) != "0";
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_DIFFUSIVITY_PARENS_STRIPPED INJECTED: the diffusivity's words lose their "
                        "parentheses; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    std::vector<std::string> diffusivity;
    if (coeffs.found("diffusivity"))
    {
        coeffs.refuseBlockValue("diffusivity");
        const std::vector<std::string> toks = FoamDict::listBody(*coeffs.find("diffusivity"));
        for (std::size_t i = 0; parensStripped && i < toks.size(); ++i)
        {
            std::string w;
            for (char ch : toks[i]) if (ch != '(' && ch != ')') w += ch;
            if (!w.empty()) diffusivity.push_back(w);
        }
        for (std::size_t i = 0; !parensStripped && i < toks.size(); ++i)
        {
            const std::string& t = toks[i];
            // a list's own syntax: its parentheses, and the size of `N(...)` (ListIO.C:196-203); no word is all digits
            const bool size = !t.empty() && t.find_first_not_of("0123456789") == std::string::npos && i + 1 < toks.size()
                && toks[i + 1] == "(";
            if (t != "(" && t != ")" && !size)
            {
                diffusivity.push_back(t);
            }
        }
    }
    if (diffusivity.empty())
    {
        throw std::runtime_error(
            std::string(WHO) + "displacementLaplacianCoeffs has no `diffusivity`. OpenFOAM reads it with "
            "a mandatory lookup and stops without it.");
    }
    if (diffusivity.front() != "inverseDistance")
    {
        throw std::runtime_error(
            std::string(WHO) + "displacementLaplacianCoeffs asks for `diffusivity " + joined(diffusivity) +
            "`. Only inverseDistance is ported; another diffusivity distributes the motion differently.");
    }
    s->diffusivityPatches_.assign(diffusivity.begin() + 1, diffusivity.end());
    if (s->diffusivityPatches_.empty())
    {
        throw std::runtime_error(
            std::string(WHO) + "`diffusivity inverseDistance` names no patches. OpenFOAM then takes a "
            "uniform distance of 1 (inverseDistanceDiffusivity.C, the empty patchSet), which is not "
            "ported.");
    }
    for (const char* key : {"interpolation", "frozenPointsZone"})
    {
        if (coeffs.found(key))
        {
            throw std::runtime_error(
                std::string(WHO) + "displacementLaplacianCoeffs sets `" + key + "`, which is not ported.");
        }
    }
    for (const char* key : {"cellZone", "cellSet"})
    {
        const std::string name = coeffs.wordOr(key, "");
        if (!name.empty() && name != "none")
        {
            throw std::runtime_error(
                std::string(WHO) + "displacementLaplacianCoeffs names `" + key + " " + name + "`, which "
                "is not ported.");
        }
    }
    if (fileExists(startDir + "/pointLocation"))
    {
        throw std::runtime_error(
            std::string(WHO) + startDir + "/pointLocation exists. OpenFOAM reads it and applies its boundary "
            "conditions to the new point locations, which is not ported.");
    }
    // cellDisplacement: READ_IF_PRESENT (displacementLaplacianFvMotionSolver.C:71-84), a restart's -- the start of
    // the first solve, and its zeroGradient patches' values the cells' (read in attach())
    if (fileExists(startDir + "/cellDisplacement"))
    {
        s->cellDisplacementPath_ = startDir + "/cellDisplacement";
    }
    // points0: constant/polyMesh/points (points0MotionSolver::points0IO, points0MotionSolver.C:42-76; a points0 file
    // is refused by DynamicMotionSolverFvMesh). The driver reads the mesh it starts on from the points' instance, a
    // time directory once the mesh has moved (polyMesh.C:175-245), so points0 is read here then, and is the start
    // mesh's own points otherwise
    if (cpu::timePaths::meshInstancesForStartDir(caseDir, startDir).points != "constant")
    {
        s->points0Dir_ = caseDir + "/constant/polyMesh";
    }
    const std::string pdPath = startDir + "/pointDisplacement";
    if (!std::filesystem::exists(pdPath))
    {
        throw std::runtime_error(
            std::string(WHO) + pdPath + " does not exist. displacementMotionSolver reads it with "
            "MUST_READ.");
    }
    s->pointDisplacementDict_ = readDict(pdPath);

    // the run's start time, the waveMaker's default `startTime`
    {
        const std::string base = std::filesystem::path(startDir).filename().string();
        char* end = nullptr;
        const double t = std::strtod(base.c_str(), &end);
        if (base.empty() || end == base.c_str() || *end != '\0')
        {
            throw std::runtime_error(std::string(WHO) + "the start directory `" + startDir + "` is not a time.");
        }
        s->startTime_ = t;
    }

    // constant/g, which the waveMaker reads through meshObjects::gravity
    const std::string gPath = caseDir + "/constant/g";
    if (std::filesystem::exists(gPath))
    {
        const FoamDict gd = readDict(gPath);
        const std::vector<scalar> gv = gd.scalarListOr("value", {});
        if (gv.size() == 3)
        {
            s->g_ = vector{gv[0], gv[1], gv[2]};
        }
    }

    // the equation's solver: fvMatrix::solverDict(), the Final entry under PIMPLE's last iteration
    const FoamDict fvSolution = readDict(caseDir + "/system/fvSolution");
    const FoamDict* solvers = fvSolution.subDict("solvers");
    if (!solvers)
    {
        throw std::runtime_error(std::string(WHO) + "system/fvSolution has no `solvers`.");
    }
    s->controls_ = readSolverEntry(*solvers, "cellDisplacement");
    s->controlsFinal_ = solvers->subDict("cellDisplacementFinal")
        ? readSolverEntry(*solvers, "cellDisplacementFinal")
        : GamgControls();
    if (!solvers->subDict("cellDisplacementFinal"))
    {
        s->controlsFinal_.smoother.clear();
    }
    s->norm_ = readSolverNorm(solvers->subDict("cellDisplacement"), "cellDisplacement");
    s->normFinal_ = readSolverNorm(solvers->subDict("cellDisplacementFinal"), "cellDisplacementFinal");

    // the schemes on the equation's path
    const FoamDict fvSchemes = readDict(caseDir + "/system/fvSchemes");
    const std::vector<std::string> lap =
        schemeTokens(caseDir, "laplacianSchemes", "laplacian(diffusivity,cellDisplacement)");
    if (joined(lap) != "Gauss linear corrected")
    {
        throw std::runtime_error(
            std::string(WHO) + "laplacian(diffusivity,cellDisplacement) is `" + joined(lap) + "`. Only "
            "`Gauss linear corrected` is ported for the displacement equation.");
    }
    const std::vector<std::string> grad = schemeTokens(caseDir, "gradSchemes", "grad(cellDisplacement)");
    if (joined(grad) != "Gauss linear")
    {
        throw std::runtime_error(
            std::string(WHO) + "grad(cellDisplacement), which the corrected laplacian's non-orthogonal "
            "correction takes, is `" + joined(grad) + "`. Only `Gauss linear` is ported there.");
    }
    // wallDist's y is named "y" & "patch" -- word::operator& capitalises -- and interpolated by name
    const std::vector<std::string> interp = schemeTokens(caseDir, "interpolationSchemes", "interpolate(yPatch)");
    if (joined(interp) != "linear")
    {
        throw std::runtime_error(
            std::string(WHO) + "interpolate(yPatch), which the inverseDistance diffusivity takes, is `" +
            joined(interp) + "`. Only `linear` is ported there.");
    }
    // ...and the wall distance itself: inverseDistanceDiffusivity::correct asks for
    // wallDist::New(mesh, meshWave, patchSet), whose patch type name is "patch", so it reads fvSchemes'
    // `patchDist` sub-dictionary (wallDist.C:98-101, subOrEmptyDict) -- meshWave unless it names another
    // method (patchDistMethod.C:64-76), meshWave's correctWalls (default true), and updateInterval
    // (default 1: recomputed at every motion). diffusivityCorrect runs meshWave with correctWalls, every
    // step; anything else the dictionary asks for is refused.
    if (const FoamDict* pd = fvSchemes.subDict("patchDist"))
    {
        const std::string method = pd->wordOr("method", "meshWave");
        if (method != "meshWave")
        {
            throw std::runtime_error(
                std::string(WHO) + "fvSchemes names `patchDist { method " + method + "; }`, the wall distance "
                "the inverseDistance diffusivity takes. Only meshWave is ported.");
        }
        // a Switch (meshWavePatchDistMethod.C:59): read by hand, `0` and `none` ran corrected
        if (!pd->switchOr("correctWalls", true))
        {
            throw std::runtime_error(
                std::string(WHO) + "fvSchemes sets `patchDist { correctWalls " + pd->wordOr("correctWalls", "")
                + "; }`; the ported meshWave always corrects the cells beside the patches.");
        }
        const scalar interval = pd->scalarOr("updateInterval", scalar(1));
        if (interval != scalar(1))
        {
            throw std::runtime_error(
                std::string(WHO) + "fvSchemes sets `patchDist { updateInterval " + pd->wordOr("updateInterval", "")
                + "; }`; only 1, the default, is ported (the distance is recomputed at every motion).");
        }
    }
    return s;
}

void DisplacementLaplacianFvMotionSolver::attach(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    points0_ = points0Dir_.empty() ? m.points() : PrimitiveMesh::readPointsAt(points0Dir_);
    if (points0_.size() != m.points().size())
    {
        throw std::runtime_error(
            std::string(WHO) + points0Dir_ + "/points holds " + std::to_string(points0_.size()) + " points for the "
            "start mesh's " + std::to_string(m.points().size()) + ".");
    }

    const FoamDict* bf = pointDisplacementDict_.subDict("boundaryField");
    if (!bf)
    {
        throw std::runtime_error(std::string(WHO) + "pointDisplacement has no boundaryField.");
    }
    // `uniform (x y z)`, or a restart's `nonuniform List<vector> N (...)`: the last curPoints' displacement, which the
    // next one overwrites
    const std::vector<std::string>* internalTokens = pointDisplacementDict_.find("internalField");
    if (internalTokens && !internalTokens->empty() && internalTokens->front() == "nonuniform")
    {
        const std::vector<scalar> c = pointDisplacementDict_.scalarListOr("internalField", {});
        const std::size_t n = static_cast<std::size_t>(m.nPoints());
        if (c.size() != 3*n + 1 || static_cast<std::size_t>(c[0]) != n)
        {
            throw std::runtime_error(
                std::string(WHO) + "pointDisplacement's nonuniform internalField is not a List<vector> of the mesh's "
                + std::to_string(n) + " points.");
        }
        pointDisplacement_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            pointDisplacement_[i] = vector{c[1 + 3*i], c[2 + 3*i], c[3 + 3*i]};
        }
    }
    else
    {
        const vector internalValue = uniformVector(pointDisplacementDict_, "internalField", "pointDisplacement");
        pointDisplacement_.assign(static_cast<std::size_t>(m.nPoints()), internalValue);
    }

    // the patch's points as the mesh was built (solidBodyMotionDisplacement's localPoints0, read from
    // constant/polyMesh/points: solidBodyMotionDisplacementPointPatchVectorField.C:137-159), which points0_ is: the
    // start mesh's own points, or that file read on a restart of a moved mesh
    auto patchPoints0 = [&](const std::vector<label>& meshPoints)
    {
        std::vector<vector> out(meshPoints.size());
        for (std::size_t i = 0; i < meshPoints.size(); ++i)
        {
            out[i] = points0_[static_cast<std::size_t>(meshPoints[i])];
        }
        return out;
    };
    // the patch's faces in mesh point labels, which surfaceDisplacement's and surfaceSlipDisplacement's point normals
    // are made from on the mesh as it stands
    auto patchFaces = [&](const PrimitivePatchAddressing& addressing)
    {
        std::vector<std::vector<label>> faces(addressing.faces.size());
        for (std::size_t fi = 0; fi < addressing.faces.size(); ++fi)
        {
            const label f = addressing.faces[fi];
            for (label fp = 0; fp < m.faceSize(f); ++fp)
            {
                faces[fi].push_back(m.faceVert(f, fp));
            }
        }
        return faces;
    };
    pointPatches_.clear();
    pointPatches_.resize(patches.size());
    std::vector<std::string> pointTypeNames(patches.size());   // each patch's pointDisplacement type, as written
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        PointPatch& pp = pointPatches_[pi];
        pp.name = p.name;
        if (isCoupledInterfaceType(p.type))
        {
            throw std::runtime_error(
                std::string(WHO) + "patch `" + p.name + "` is " + p.type + ". A coupled patch couples the "
                "point field and the interpolation across it, which is not ported.");
        }
        // the entry OpenFOAM's passes give the patch (findPatchDict), patterns included
        const FoamDict* d = findPatchDict(*bf, p);
        std::string type;
        if (d)
        {
            type = d->wordOr("type", "");
        }
        else if (p.type == "empty")
        {
            type = "empty";
        }
        else
        {
            throw std::runtime_error(
                std::string(WHO) + "pointDisplacement has no boundaryField entry for patch `" + p.name + "`.");
        }
        pp.dict = d;
        pointTypeNames[pi] = type;
        const PrimitivePatchAddressing addressing = primitivePatch(m, faceRange(p.start, p.size));
        pp.meshPoints = addressing.meshPoints;
        std::vector<vector> localPoints(pp.meshPoints.size());
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            localPoints[i] = m.points()[static_cast<std::size_t>(pp.meshPoints[i])];
        }
        if (type == "fixedValue")
        {
            pp.type = PointPatchType::fixedValue;
            pp.value.assign(pp.meshPoints.size(), uniformVector(*d, "value", "pointDisplacement patch " + p.name));
        }
        else if (type == "zeroGradient")
        {
            pp.type = PointPatchType::zeroGradient;
        }
        else if (type == "empty")
        {
            if (p.type != "empty")
            {
                throw std::runtime_error(
                    std::string(WHO) + "pointDisplacement's patch `" + p.name + "` is `empty` on a " +
                    p.type + " patch.");
            }
            pp.type = PointPatchType::empty;
        }
        else if (type == "waveMaker")
        {
            pp.type = PointPatchType::waveMaker;
            pp.waveMaker.reset(new WaveMakerPointPatchVectorField(*d, p.name, localPoints, g_, startTime_));
            // the constructor builds fixedValuePointPatchField with NO_READ (waveMakerPointPatchVectorField.C:167): the
            // written `value` is not read and the field starts at zero (valuePointPatchField.C:121-125). A restart
            // writes the flap's value point by point, which reading it as uniform refused.
            pp.value.assign(pp.meshPoints.size(), vector{0, 0, 0});
        }
        else if (type == "uniformInterpolatedDisplacement")
        {
            // the whole point mesh: every point, and every point patch the read fields' conditions are evaluated on
            std::vector<PointPatchPoints> all(patches.size());
            for (std::size_t qi = 0; qi < patches.size(); ++qi)
            {
                all[qi].name = patches[qi].name;
                all[qi].polyType = patches[qi].type;
                all[qi].inGroups = patches[qi].inGroups;
                all[qi].meshPoints = primitivePatch(m, faceRange(patches[qi].start, patches[qi].size)).meshPoints;
            }
            std::unique_ptr<DisplacementPointPatchCondition> c =
                std::make_unique<UniformInterpolatedDisplacementPointPatch>(
                    *d,
                    std::string(WHO) + "pointDisplacement patch " + p.name + " (" + type + ")",
                    caseDir_,
                    pp.meshPoints,
                    static_cast<std::size_t>(m.nPoints()),
                    std::move(all));
            pp.type = PointPatchType::prescribed;
            pp.value = c->updateCoeffs(startTime_, localPoints);
            pp.prescribed = std::move(c);
        }
        else if (type == "surfaceDisplacement")
        {
            std::unique_ptr<SurfaceDisplacementPointPatchVectorField> c =
                std::make_unique<SurfaceDisplacementPointPatchVectorField>(
                    *d,
                    std::string(WHO) + "pointDisplacement patch " + p.name + " (" + type + ")",
                    p.name,
                    pp.meshPoints,
                    patchFaces(addressing),
                    addressing.pointFaces);
            pp.type = PointPatchType::prescribed;
            // the `value` the dictionary constructor reads (MUST_READ): nothing projects before the first solve
            pp.value = c->startValue();
            pp.prescribed = std::move(c);
        }
        else if (type == "sixDoFRigidBodyDisplacement" || type == "uncoupledSixDoFRigidBodyDisplacement")
        {
            if (gravityRegistered_ && !std::filesystem::exists(caseDir_ + "/constant/g"))
            {
                throw std::runtime_error(std::string(WHO) + "the solver registers g and the case has no constant/g.");
            }
            std::unique_ptr<SixDoFRigidBodyDisplacementPointPatch> c =
                std::make_unique<SixDoFRigidBodyDisplacementPointPatch>(
                    type == "sixDoFRigidBodyDisplacement",
                    *d,
                    std::string(WHO) + "pointDisplacement patch " + p.name + " (" + type + ")",
                    startTime_,
                    caseDir_,
                    localPoints,
                    gravityRegistered_ ? &g_ : nullptr,
                    densityField_);
            pp.type = PointPatchType::prescribed;
            // the `value` fixedValuePointPatchField reads (MUST_READ): uniform, or a restart's list
            const std::vector<std::string>* vt = d->find("value");
            const std::vector<scalar> vc = d->scalarListOr("value", {});
            const std::size_t n = pp.meshPoints.size();
            if (vt && !vt->empty() && vt->front() == "uniform" && vc.size() == 3)
            {
                pp.value.assign(n, vector{vc[0], vc[1], vc[2]});
            }
            else if (vt && !vt->empty() && vt->front() == "nonuniform" && vc.size() == 3*n + 1
                     && static_cast<std::size_t>(vc[0]) == n)
            {
                pp.value.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    pp.value[i] = vector{vc[1 + 3*i], vc[2 + 3*i], vc[3 + 3*i]};
                }
            }
            else if (vt)
            {
                throw std::runtime_error(std::string(WHO) + "pointDisplacement patch " + p.name + ": `value` is not a "
                                         "uniform vector or a list of the patch's " + std::to_string(n) + " points.");
            }
            pp.prescribed = std::move(c);
        }
        else if (type == "surfaceSlipDisplacement")
        {
            // no value: the condition is a pointPatchVectorField and writes its projection straight into the point
            // field at each solve (surfaceSlipDisplacementPointPatchVectorField.C:441-472)
            pp.type = PointPatchType::surfaceSlip;
            pp.surfaceSlip = std::make_unique<SurfaceSlipDisplacementPointPatchVectorField>(
                *d,
                std::string(WHO) + "pointDisplacement patch " + p.name + " (" + type + ")",
                p.name,
                pp.meshPoints,
                patchFaces(addressing),
                addressing.pointFaces);
        }
        else if (std::unique_ptr<DisplacementPointPatchCondition> c = DisplacementPointPatchCondition::New(
                     type,
                     *d,
                     std::string(WHO) + "pointDisplacement patch " + p.name,
                     patchPoints0(pp.meshPoints),
                     localPoints,
                     caseDir_))
        {
            pp.type = PointPatchType::prescribed;
            // the value before the first motion: updateCoeffs at the start (OpenFOAM's constructors read `value` or
            // evaluate; nothing reads the point field before the first solve evaluates it again)
            pp.value = c->updateCoeffs(startTime_, localPoints);
            pp.prescribed = std::move(c);
        }
        else
        {
            refuseUnported(type, p.name);
        }
        if (p.type == "empty" && pp.type != PointPatchType::empty)
        {
            throw std::runtime_error(
                std::string(WHO) + "patch `" + p.name + "` is empty and its point condition is not.");
        }
        // pointPatchField::New (pointPatchFieldNew.C:144-165, the dictionary constructor): on a
        // constraint patch the patch's own constraint type replaces the dictionary's unless `patchType`
        // names the patch's type, so a zeroGradient written on a symmetryPlane runs as symmetryPlane (a
        // slip, plus pointConstraints at its corners) -- neither of which is ported. Running the
        // dictionary's type would move the mesh differently from OpenFOAM and write the wrong type.
        if (p.type == "symmetryPlane" || p.type == "symmetry" || p.type == "wedge"
            || p.type == "cyclic" || p.type == "cyclicSlip" || p.type == "cyclicAMI"
            || p.type == "cyclicACMI" || p.type == "nonuniformTransformCyclic")
        {
            const std::string named = p.meshType.empty() ? p.type : p.meshType;
            throw std::runtime_error(
                std::string(WHO) + "patch `" + p.name + "` is " + named + ", a constraint patch whose "
                "point condition OpenFOAM replaces with its own " + named + " type; that point "
                "constraint is not ported.");
        }
    }

    // the cell displacement: zero, and zero on every patch (GeometricField's `boundaryField_ == value`)
    cellDisplacement_.assign(static_cast<std::size_t>(m.nCells()), vector{0, 0, 0});
    cellDisplacementBoundary_.assign(patches.size(), std::vector<vector>());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (pointPatches_[pi].type == PointPatchType::empty) continue;
        cellDisplacementBoundary_[pi].assign(static_cast<std::size_t>(patches[pi].size), vector{0, 0, 0});
    }
    // ...or a restart's, read: its cells start the first solve, and a zeroGradient patch's values are its cells' (the
    // dictionary constructor evaluates it), which the first non-orthogonal correction's gradient reads; so is a
    // surfaceSlipDisplacement patch's, a slip whose dictionary constructor evaluates it on the start mesh
    // (basicSymmetryFvPatchField.C:58-68) and ignores the written value. cellMotion's values are made again from the
    // point field before they are read
    if (!cellDisplacementPath_.empty())
    {
        const FieldData<vector> cd = readField<vector>(cellDisplacementPath_);
        // cellMotionBoundaryTypes: cellMotion on a fixedValue-derived point patch, the point type's name elsewhere
        std::vector<std::string> derived(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const PointPatchType t = pointPatches_[pi].type;
            const bool fixes = t == PointPatchType::fixedValue || t == PointPatchType::waveMaker
                            || t == PointPatchType::prescribed;
            derived[pi] = fixes ? std::string("cellMotion") : pointTypeNames[pi];
        }
        refuseCellMotionFileTypes(cd, patches, derived, WHO, cellDisplacementPath_);
        if (cd.internalUniform)
        {
            cellDisplacement_.assign(static_cast<std::size_t>(m.nCells()), cd.internalUniformValue);
        }
        else if (cd.internalField.size() == static_cast<std::size_t>(m.nCells()))
        {
            cellDisplacement_ = cd.internalField;
        }
        else
        {
            throw std::runtime_error(
                std::string(WHO) + cellDisplacementPath_ + " has " + std::to_string(cd.internalField.size()) +
                " values for " + std::to_string(m.nCells()) + " cells.");
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (pointPatches_[pi].type == PointPatchType::surfaceSlip)
            {
                cellDisplacementBoundary_[pi] = slipValues(patches[pi], cellDisplacement_);
                continue;
            }
            if (pointPatches_[pi].type != PointPatchType::zeroGradient) continue;
            const FvPatch& p = patches[pi];
            for (label i = 0; i < p.size; ++i)
            {
                cellDisplacementBoundary_[pi][static_cast<std::size_t>(i)] =
                    cellDisplacement_[static_cast<std::size_t>(p.faceCells[static_cast<std::size_t>(i)])];
            }
        }
    }

    // polyBoundaryMesh::patchSet(patchNames): names, groups and patterns -- the same selection interFoam
    // makes for kOmegaSST, which shares this wallDist (InterTurbulence::wallDistPatchIDs)
    diffusivityPatchIDs_ = patchSet(patches, diffusivityPatches_);
    if (diffusivityPatchIDs_.empty())
    {
        throw std::runtime_error(
            std::string(WHO) + "`diffusivity inverseDistance` names no patch of this mesh.");
    }

    twoDCorrector_.build(m, g, patches);
    // the pointFaces branch of calcPointCells: the wall distance asks for pointFaces first
    meshPointFaces_ = meshPointFaces(m);
    pointCells_ = pointCellsFromPointFaces(m, meshPointFaces_);
    // ...and what the two per-step passes keep from the addressing: the wave's cell-to-face lists and the
    // interpolation's own (vol_point_interpolation_cpp.cuh)
    meshCells_ = meshCells(m);
    interpolation_.clearAddressing();
    attached_ = true;
}

void DisplacementLaplacianFvMotionSolver::diffusivityCorrect(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    // wallDist::New(mesh, meshWave, patchSet).y(), which the MeshObject keeps current as the mesh moves
    // BRAE_CONTROL_MOTION_CELLS_REBUILT=1 has the wave build its cell-to-face lists itself, as before
    static const bool cellsRebuilt = std::getenv("BRAE_CONTROL_MOTION_CELLS_REBUILT") != nullptr;
    const PatchWave wave = patchWave(
        m,
        g,
        patches,
        diffusivityPatchIDs_,
        true,
        cellsRebuilt ? nullptr : &meshCells_,
        waveRunner_ ? &waveRunner_ : nullptr,
        cellsRebuilt ? nullptr : &meshPointFaces_);
    if (wave.nUnset > 0)
    {
        throw std::runtime_error(
            std::string(WHO) + "the wall distance did not reach " + std::to_string(wave.nUnset) + " cells "
            "and faces. OpenFOAM carries on with -GREAT there; brae does not.");
    }
    y_ = wave.distance;
    interPhase::Nested timedFace("wave: the face diffusivity from the distance (host interpolate, 1/y)");

    // meshWave::correct: the wave's patch distances on every non-empty patch, then
    // correctBoundaryConditions -- fixedValue on the named patches keeps them, zeroGradient elsewhere
    // takes the cell's
    faceDiffusivity_ = fvc::interpolate(y_, m, g, patches);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        std::vector<scalar>& b = faceDiffusivity_.boundary[pi];
        if (p.type == "empty")
        {
            std::fill(b.begin(), b.end(), scalar(0));
            continue;
        }
        const bool fixed =
            std::find(diffusivityPatchIDs_.begin(), diffusivityPatchIDs_.end(), static_cast<label>(pi))
         != diffusivityPatchIDs_.end();
        for (label i = 0; i < p.size; ++i)
        {
            b[static_cast<std::size_t>(i)] = fixed
                ? wave.patchDistance[pi][static_cast<std::size_t>(i)]
                : y_[static_cast<std::size_t>(p.faceCells[static_cast<std::size_t>(i)])];
        }
    }
    // faceDiffusivity_ = one/fvc::interpolate(y)
    for (scalar& v : faceDiffusivity_.internal)
    {
        v = 1.0/v;
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (patches[pi].type == "empty") continue;
        for (scalar& v : faceDiffusivity_.boundary[pi])
        {
            v = 1.0/v;
        }
    }
}

FvMatrix<vector> DisplacementLaplacianFvMotionSolver::assembleOnHost(
    const GeometricField<vector>& D,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches) const
{
    FvMatrix<vector> M;
    {
        interPhase::Nested timedMatrix("motion: assembly, the laplacian matrix");
        M = fvm::laplacian<vector>(faceDiffusivity_, D, m, g, patches, true);
    }
    interPhase::Nested timedCorr("motion: assembly, the gradient and the non-orthogonal source");
    std::vector<std::vector<vector>> bnd(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        bnd[pi] = (pointPatches_[pi].type == PointPatchType::empty)
            ? std::vector<vector>(static_cast<std::size_t>(patches[pi].size), vector{0, 0, 0})
            : cellDisplacementBoundary_[pi];
    }
    const std::vector<tensor> gradD = fvc::gaussGrad(D.internal, bnd, m, g, patches);
    const std::vector<vector> corr = fvm::laplacianNonOrthSource<vector, tensor>(
        faceDiffusivity_, D, gradD, m, g, patches);
    for (std::size_t c = 0; c < corr.size(); ++c)
    {
        M.source[c] -= corr[c];
    }
    return M;
}

void DisplacementLaplacianFvMotionSolver::sameAssembly(
    const FvMatrix<vector>& got,
    const FvMatrix<vector>& host) const
{
    // bytes, not values: -0 against +0 and one rounding's difference are both differences
    auto same = [](
        const char* what,
        const scalar* a,
        std::size_t na,
        const scalar* b,
        std::size_t nb)
    {
        if (na != nb)
        {
            throw std::runtime_error(
                std::string(WHO) + "the assembly run elsewhere has " + std::to_string(na) + " entries of " + what
                + ", the host's " + std::to_string(nb) + ".");
        }
        if (na == 0 || std::memcmp(a, b, na*sizeof(scalar)) == 0) return;
        std::size_t at = 0;
        while (std::memcmp(a + at, b + at, sizeof(scalar)) == 0)
        {
            ++at;
        }
        char line[160];
        std::snprintf(line, sizeof(line), " entry %zu is %.17g, the host's %.17g.", at, a[at], b[at]);
        throw std::runtime_error(
            std::string(WHO) + "the assembly run elsewhere is not the host's: " + what + line);
    };
    same("upper", got.upper.data(), got.upper.size(), host.upper.data(), host.upper.size());
    same("lower", got.lower.data(), got.lower.size(), host.lower.data(), host.lower.size());
    same("diag", got.diag.data(), got.diag.size(), host.diag.data(), host.diag.size());
    same("source (3 a cell)", &got.source.data()->x, 3*got.source.size(), &host.source.data()->x,
         3*host.source.size());
    if (got.internalCoeffs.size() != host.internalCoeffs.size()
     || got.boundaryCoeffs.size() != host.boundaryCoeffs.size())
    {
        throw std::runtime_error(std::string(WHO) + "the assembly run elsewhere has another number of patches.");
    }
    for (std::size_t pi = 0; pi < host.internalCoeffs.size(); ++pi)
    {
        const std::vector<vector>& gi = got.internalCoeffs[pi];
        const std::vector<vector>& hi = host.internalCoeffs[pi];
        const std::vector<vector>& gb = got.boundaryCoeffs[pi];
        const std::vector<vector>& hb = host.boundaryCoeffs[pi];
        same("internalCoeffs (3 a face)", gi.empty() ? nullptr : &gi.data()->x, 3*gi.size(),
             hi.empty() ? nullptr : &hi.data()->x, 3*hi.size());
        same("boundaryCoeffs (3 a face)", gb.empty() ? nullptr : &gb.data()->x, 3*gb.size(),
             hb.empty() ? nullptr : &hb.data()->x, 3*hb.size());
    }
}

void DisplacementLaplacianFvMotionSolver::solve(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    GamgAgglomerationCache& agglomeration)
{
    {
        interPhase::Nested timed("motion: inverseDistance diffusivity (meshWave)");
        diffusivityCorrect(m, g, patches);
    }
    interPhase::Nested timedRest("motion: assemble and solve cellDisplacement");

    // pointDisplacement_.boundaryFieldRef().updateCoeffs(): valuePointPatchField::updateCoeffs writes
    // each fixing patch's values into the point field, patch by patch
    std::optional<interPhase::Nested> timedPart;
    timedPart.emplace("motion: assembly, the boundary values and the field");
    // BRAE_CONTROL_POINT_CONDITION_FROZEN=1: the prescribed conditions and the wave maker keep their start values, as a
    // port that never called their updateCoeffs would; every row of tests/bc_rows/rows_point.py that moves one goes red
    static const bool frozen = std::getenv("BRAE_CONTROL_POINT_CONDITION_FROZEN") != nullptr;
    for (PointPatch& pp : pointPatches_)
    {
        if (pp.type == PointPatchType::waveMaker && !frozen)
        {
            std::vector<vector> localPoints(pp.meshPoints.size());
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                localPoints[i] = m.points()[static_cast<std::size_t>(pp.meshPoints[i])];
            }
            pp.value = pp.waveMaker->updateCoeffs(time, localPoints);
        }
        const auto* surface = dynamic_cast<const SurfaceDisplacementPointPatchVectorField*>(pp.prescribed.get());
        if (surface && !frozen)
        {
            // patchInternalField(): the point field at the patch's points as it stands -- the last curPoints', with
            // the values of every patch updated before this one written over it
            // (surfaceDisplacementPointPatchVectorField.C:437)
            std::vector<vector> current(pp.meshPoints.size());
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                current[i] = pointDisplacement_[static_cast<std::size_t>(pp.meshPoints[i])];
            }
            pp.value = surface->updateCoeffs(current, points0_, m.points(), deltaT);
        }
        else if (pp.type == PointPatchType::prescribed && !frozen
                 && dynamic_cast<SixDoFRigidBodyDisplacementPointPatch*>(pp.prescribed.get()))
        {
            // the body's one update of this solve (sixDoFRigidBodyDisplacementPointPatchVectorField.C:171-253)
            auto* six = static_cast<SixDoFRigidBodyDisplacementPointPatch*>(pp.prescribed.get());
            const label patchIndex = static_cast<label>(&pp - pointPatches_.data());
            pp.value = six->updateBody(bodyTimeIndex_, time, deltaT, bodyClock_.deltaT0, bodyLoad_, m, g, patches,
                                       patchIndex);
        }
        else if (pp.type == PointPatchType::prescribed && !frozen)
        {
            std::vector<vector> localPoints(pp.meshPoints.size());
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                localPoints[i] = m.points()[static_cast<std::size_t>(pp.meshPoints[i])];
            }
            pp.value = pp.prescribed->updateCoeffs(time, localPoints);
        }
        if (pp.type == PointPatchType::surfaceSlip && !frozen)
        {
            // patchInternalField(), projected, and setInInternalField: the projection written into the point field,
            // over the values of every patch updated before this one at the points it shares with them
            // (surfaceSlipDisplacementPointPatchVectorField.C:450-467)
            std::vector<vector> current(pp.meshPoints.size());
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                current[i] = pointDisplacement_[static_cast<std::size_t>(pp.meshPoints[i])];
            }
            const std::vector<vector> projected = pp.surfaceSlip->updateCoeffs(current, points0_, m.points());
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                pointDisplacement_[static_cast<std::size_t>(pp.meshPoints[i])] = projected[i];
            }
        }
        if (pp.fixesValue())
        {
            for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
            {
                pointDisplacement_[static_cast<std::size_t>(pp.meshPoints[i])] = pp.value[i];
            }
        }
    }

    // cellDisplacement_.boundaryFieldRef().updateCoeffs(): cellMotion is the face average of the
    // POINT field -- not of the patch's own values -- over the mesh's current points
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!pointPatches_[pi].fixesValue()) continue;
        const FvPatch& p = patches[pi];
        for (label i = 0; i < p.size; ++i)
        {
            cellDisplacementBoundary_[pi][static_cast<std::size_t>(i)] =
                faceAverage(m, p.start + i, m.points(), pointDisplacement_);
        }
    }

    // BRAE_CONTROL_SURFACE_SLIP_NO_SLIP=1: surfaceSlipDisplacement's cell patch taken as zeroGradient, the face cells'
    // whole value, normal part included, as a port that gave the cell field the point patch's zeroGradient would;
    // every arm of the row interFoam/surfaceSlipDisplacement goes red
    static const bool noSlip = std::getenv("BRAE_CONTROL_SURFACE_SLIP_NO_SLIP") != nullptr;

    // the field the matrix is assembled on: cellMotion is fixedValue, the rest what the point
    // condition was
    GeometricField<vector> D;
    D.internal = cellDisplacement_;
    D.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        switch (pointPatches_[pi].type)
        {
            case PointPatchType::fixedValue:
            case PointPatchType::waveMaker:
            case PointPatchType::prescribed:
            {
                D.boundary[pi].reset(new FixedValuePatchField<vector>(
                    p,
                    false,
                    vector{0, 0, 0},
                    cellDisplacementBoundary_[pi]));
                D.boundary[pi]->evaluate(D.internal);
                break;
            }
            case PointPatchType::zeroGradient:
            {
                D.boundary[pi].reset(new ZeroGradientPatchField<vector>(p));
                D.boundary[pi]->setStoredValues(cellDisplacementBoundary_[pi]);
                break;
            }
            case PointPatchType::surfaceSlip:
            {
                // surfaceSlipDisplacementFvPatchField, a slip: its coefficients from the cells and the normals as they
                // stand (transformFvPatchField.C:121-136, basicSymmetryFvPatchField.C:84-126), its stored value the
                // last evaluate's -- the previous solve's, on the mesh before the last move, or zero at the start --
                // which the gradient of the non-orthogonal correction reads (updateCoeffs at :349 evaluates nothing)
                if (noSlip)
                {
                    D.boundary[pi].reset(new ZeroGradientPatchField<vector>(p));
                }
                else
                {
                    D.boundary[pi].reset(new SymmetryPlanePatchField<vector>(p, true));
                    D.boundary[pi]->evaluate(D.internal);
                }
                D.boundary[pi]->setStoredValues(cellDisplacementBoundary_[pi]);
                break;
            }
            case PointPatchType::empty:
            {
                D.boundary[pi].reset(new EmptyPatchField<vector>(p));
                break;
            }
        }
    }

    // fvm::laplacian(1*diffusivity, cellDisplacement), Gauss linear corrected
    FvMatrix<vector> M;
    if (assemblyRunner_)
    {
        // the interior elsewhere, the patches' coefficients from the code fvm::laplacian runs, and the source
        // as below: zero, minus the correction
        timedPart.emplace("motion: assembly, the interior elsewhere and the patches' coefficients");
        std::vector<std::vector<vector>> bnd(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (pointPatches_[pi].type != PointPatchType::empty)
            {
                bnd[pi] = cellDisplacementBoundary_[pi];
            }
        }
        std::vector<vector> corr;
        assemblyRunner_(patches, faceDiffusivity_.internal, D.internal, bnd, M.upper, M.diag, corr);
        if (M.upper.size() != static_cast<std::size_t>(m.nInternalFaces())
         || M.diag.size() != static_cast<std::size_t>(m.nCells())
         || corr.size() != static_cast<std::size_t>(m.nCells()))
        {
            throw std::runtime_error(std::string(WHO) + "the assembly run elsewhere returned another mesh's.");
        }
        M.lower = M.upper;
        M.source.assign(corr.size(), vector{0, 0, 0});
        fvm::laplacianBoundaryCoeffs<vector>(M, faceDiffusivity_, D, g, patches, true, false);
        for (std::size_t c = 0; c < corr.size(); ++c)
        {
            M.source[c] -= corr[c];
        }
        timedPart.reset();
        // BRAE_CONTROL_MOTION_ASSEMBLY_CHECK=1: the host assembles too, and one bit's difference anywhere in the
        // matrix stops the run and names the entry -- the identity gate's oracle, at every step
        static const bool check = std::getenv("BRAE_CONTROL_MOTION_ASSEMBLY_CHECK") != nullptr;
        if (check)
        {
            sameAssembly(M, assembleOnHost(D, m, g, patches));
        }
    }
    else
    {
        M = assembleOnHost(D, m, g, patches);
    }

    // fvMatrix<vector>::solveSegregated: one GAMG solve per solved component
    const GamgControls& controls = finalIteration ? controlsFinal_ : controls_;
    if (controls.smoother.empty())
    {
        throw std::runtime_error(
            std::string(WHO) + "the last PIMPLE iteration solves with the `cellDisplacementFinal` entry, "
            "and system/fvSolution has none.");
    }
    refuseSolverNormNone(finalIteration ? normFinal_ : norm_, finalIteration ? "cellDisplacementFinal" : "cellDisplacement",
                         std::string(WHO) + "the displacement equation");
    timedPart.emplace("motion: the GAMG agglomeration of the moved mesh");
    const GamgAgglomeration& a = agglomeration.get(m, g, controls.nCellsInCoarsestLevel);
    timedPart.reset();
    const SolutionDirections sd = solutionDirections(patches);
    lastSolve_ = DisplacementSolveRecord();
    interPhase::Nested timedSolves("motion: the component solves");
    // ONE scalar system for the components: the matrix is theirs in common and is taken from M whole, and
    // each component brings only its source and its patches' coefficients, written over the last one's. It
    // was copied afresh for every component, the coefficients pushed back a face at a time. MEASURED on
    // waveMakerPiston refined to 896,000 cells: the component solves 122 -> 94 ms a step, every written file
    // of waveMakerFlap and waveMakerSolitary the same bytes as before.
    FvScalarMatrix Mc;
    Mc.diag = std::move(M.diag);
    Mc.upper = std::move(M.upper);
    Mc.lower = std::move(M.lower);
    Mc.source.resize(M.source.size());
    Mc.internalCoeffs.resize(patches.size());
    Mc.boundaryCoeffs.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        Mc.internalCoeffs[pi].resize(M.internalCoeffs[pi].size());
        Mc.boundaryCoeffs[pi].resize(M.boundaryCoeffs[pi].size());
    }
    for (int cmpt = 0; cmpt < 3; ++cmpt)
    {
        if (!sd.valid(cmpt)) continue;
        auto component = [cmpt](const vector& v)
        {
            return cmpt == 0 ? v.x : (cmpt == 1 ? v.y : v.z);
        };
        for (std::size_t c = 0; c < M.source.size(); ++c)
        {
            Mc.source[c] = component(M.source[c]);
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            const std::vector<vector>& ic = M.internalCoeffs[pi];
            const std::vector<vector>& bc = M.boundaryCoeffs[pi];
            for (std::size_t i = 0; i < ic.size(); ++i)
            {
                Mc.internalCoeffs[pi][i] = component(ic[i]);
            }
            for (std::size_t i = 0; i < bc.size(); ++i)
            {
                Mc.boundaryCoeffs[pi][i] = component(bc[i]);
            }
        }
        std::vector<scalar> psi(cellDisplacement_.size());
        for (std::size_t c = 0; c < psi.size(); ++c)
        {
            psi[c] = component(cellDisplacement_[c]);
        }
        lastSolve_.perf[cmpt] = gamgSolve(Mc, psi, m, patches, a, controls, nullptr);
        lastSolve_.solved[cmpt] = true;
        for (std::size_t c = 0; c < psi.size(); ++c)
        {
            if (cmpt == 0)
            {
                cellDisplacement_[c].x = psi[c];
            }
            else if (cmpt == 1)
            {
                cellDisplacement_[c].y = psi[c];
            }
            else
            {
                cellDisplacement_[c].z = psi[c];
            }
        }
    }

    // psi.correctBoundaryConditions(): zeroGradient takes the new cell values, cellMotion keeps its own, and
    // surfaceSlipDisplacement's slip the tangential part of the new cells on the mesh as it stands
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (pointPatches_[pi].type == PointPatchType::surfaceSlip && !noSlip)
        {
            cellDisplacementBoundary_[pi] = slipValues(patches[pi], cellDisplacement_);
            continue;
        }
        if (pointPatches_[pi].type != PointPatchType::zeroGradient
         && pointPatches_[pi].type != PointPatchType::surfaceSlip) continue;
        const FvPatch& p = patches[pi];
        for (label i = 0; i < p.size; ++i)
        {
            cellDisplacementBoundary_[pi][static_cast<std::size_t>(i)] =
                cellDisplacement_[static_cast<std::size_t>(p.faceCells[static_cast<std::size_t>(i)])];
        }
    }
}

std::vector<vector> DisplacementLaplacianFvMotionSolver::curPoints(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    // volPointInterpolation::New(mesh).interpolate(cellDisplacement, pointDisplacement), the weights
    // remade on the mesh as it stands (volPointInterpolation::movePoints)
    interPhase::Nested timed("motion: cells to points (volPointInterpolation)");
    interpolation_.makeWeights(m, g, patches, pointCells_);
    interpolation_.interpolateInternalField(cellDisplacement_, pointDisplacement_);
    interpolation_.interpolateBoundaryField(cellDisplacementBoundary_, pointDisplacement_);
    // pointConstraints::constrain(pf, false): correctBoundaryConditions, patch by patch -- the fixing
    // patches write their values back over the interpolated ones; no constraint patch, so no corners
    for (const PointPatch& pp : pointPatches_)
    {
        if (!pp.fixesValue()) continue;
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            pointDisplacement_[static_cast<std::size_t>(pp.meshPoints[i])] = pp.value[i];
        }
    }

    std::vector<vector> curPoints(points0_.size());
    for (std::size_t i = 0; i < points0_.size(); ++i)
    {
        curPoints[i] = points0_[i] + pointDisplacement_[i];
    }
    twoDCorrector_.correctPoints(m.points(), curPoints);
    return curPoints;
}

std::vector<vector> DisplacementLaplacianFvMotionSolver::newPoints(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    GamgAgglomerationCache& agglomeration,
    label timeIndex,
    const BodyLoad* load)
{
    if (!attached_)
    {
        throw std::runtime_error(std::string(WHO) + "newPoints() before attach().");
    }
    bodyClock_.advance(timeIndex, deltaT);
    bodyTimeIndex_ = timeIndex;
    bodyLoad_ = load;
    solve(time, deltaT, finalIteration, m, g, patches, agglomeration);
    bodyLoad_ = nullptr;
    return curPoints(m, g, patches);
}

bool DisplacementLaplacianFvMotionSolver::needsBodyLoad() const
{
    for (const PointPatch& pp : pointPatches_)
    {
        const auto* six = dynamic_cast<const SixDoFRigidBodyDisplacementPointPatch*>(pp.prescribed.get());
        if (six && six->coupled())
        {
            return true;
        }
    }
    return false;
}

} // namespace brae
