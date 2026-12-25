#include "velocity_laplacian_fv_motion_solver_cpp.cuh"
#include "inter_phase_time.cuh"   // BRAE_INTER_PHASE_TIME (off by default)
#include "face_cpp.cuh"
#include "cell_motion_file_types.cuh"   // refuseCellMotionFileTypes: the cell motion file's own patch types
#include "foam_field_reader.cuh"
#include "fv_patch_field.cuh"
#include "fvm.cuh"
#include "geometric_field.cuh"
#include "primitive_patch_cpp.cuh"
#include "scheme_parse.cuh"
#include "solution_directions.cuh"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace brae {

namespace {

const char* const WHO = "brae velocityLaplacian: ";

bool fileExists(const std::string& path)
{
    return std::filesystem::exists(path) || std::filesystem::exists(path + ".gz");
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

// a number token, its parentheses stripped (`(1`, `0)`)
scalar number(
    std::string t,
    const std::string& where)
{
    while (!t.empty() && t.front() == '(') t.erase(t.begin());
    while (!t.empty() && t.back() == ')') t.pop_back();
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (t.empty() || *end != '\0')
    {
        throw std::runtime_error(std::string(WHO) + where + ": `" + t + "` is not a number.");
    }
    return v;
}

// the point field's boundaryField entry for a patch, by its name or one of its groups, as the field reader resolves it
const FoamDict* patchDict(
    const FoamDict& d,
    const FvPatch& p)
{
    const FoamDict* bf = d.subDict("boundaryField");
    const FoamDict* e = bf ? bf->subDict(p.name) : nullptr;
    for (std::size_t i = 0; bf && !e && i < p.inGroups.size(); ++i)
    {
        e = bf->subDict(p.inGroups[i]);
    }
    return e;
}

scalar vectorComponent(
    const vector& v,
    int cmpt)
{
    return cmpt == 0 ? v.x : (cmpt == 1 ? v.y : v.z);
}

void setVectorComponent(
    vector& v,
    int cmpt,
    scalar s)
{
    if (cmpt == 0)
    {
        v.x = s;
    }
    else if (cmpt == 1)
    {
        v.y = s;
    }
    else
    {
        v.z = s;
    }
}

} // namespace

std::unique_ptr<VelocityLaplacianFvMotionSolver> VelocityLaplacianFvMotionSolver::New(
    const FoamDict& coeffs,
    const std::string& caseDir,
    const std::string& startDir)
{
    std::unique_ptr<VelocityLaplacianFvMotionSolver> s(new VelocityLaplacianFvMotionSolver());
    s->caseDir_ = caseDir;
    s->startDir_ = startDir;
    // the start's time, at which a timeVaryingUniformFixedValue's constructor evaluates its table
    {
        const std::string base = std::filesystem::path(startDir).filename().string();
        char* end = nullptr;
        const double t = std::strtod(base.c_str(), &end);
        s->startTime_ = (base.empty() || end == base.c_str() || *end != '\0') ? scalar(0) : t;
    }

    // pointMotionU: MUST_READ (velocityMotionSolver.C), in the base class's constructor, before the `interpolation`
    // and `diffusivity` lookups (velocityLaplacianFvMotionSolver.C's initialiser list), so a case short of it stops here
    const std::string pm = startDir + "/pointMotionU";
    if (!fileExists(pm))
    {
        throw std::runtime_error(
            std::string(WHO) + pm + " does not exist. velocityMotionSolver reads it with MUST_READ.");
    }

    if (coeffs.found("interpolation"))
    {
        throw std::runtime_error(std::string(WHO) + "`interpolation` is set, which is not ported (motionInterpolation "
                                 "default: volPointInterpolation).");
    }

    // motionDiffusivity::New(fvMesh_, coeffDict().lookup("diffusivity")): uniform, or directional (Dx Dy Dz)
    const std::vector<std::string> diffusivity = coeffs.wordListOr("diffusivity", {});
    if (diffusivity.empty())
    {
        throw std::runtime_error(std::string(WHO) + "no `diffusivity`. OpenFOAM reads it with a mandatory lookup.");
    }
    if (diffusivity.front() == "uniform")
    {
        s->directional_ = false;
    }
    else if (diffusivity.front() == "directional")
    {
        if (diffusivity.size() != 4)
        {
            throw std::runtime_error(
                std::string(WHO) + "`diffusivity " + joined(diffusivity) + "`: directional reads one vector.");
        }
        s->directional_ = true;
        s->diffusivityVector_ = vector{number(diffusivity[1], "diffusivity"),
                                       number(diffusivity[2], "diffusivity"),
                                       number(diffusivity[3], "diffusivity")};
    }
    else
    {
        throw std::runtime_error(
            std::string(WHO) + "`diffusivity " + joined(diffusivity) + "`. Only uniform and directional are ported "
            "for this solver; another diffusivity distributes the motion differently.");
    }
    for (const char* key : {"cellZone", "cellSet"})
    {
        const std::string name = coeffs.wordOr(key, "");
        if (!name.empty() && name != "none")
        {
            throw std::runtime_error(std::string(WHO) + "`" + key + " " + name + "` is not ported.");
        }
    }


    // fvSolution's cellMotionU, and cellMotionUFinal for a solve on PIMPLE's last outer corrector: PCG with DIC
    {
        const FoamDict fvSolution = readDict(caseDir + "/system/fvSolution");
        const FoamDict* solvers = fvSolution.subDict("solvers");
        auto readEntry = [&](const std::string& name, PcgEntry& e) -> std::string
        {
            const FoamDict* d = solvers ? solvers->subDict(name) : nullptr;
            if (!d)
            {
                return std::string(WHO) + "system/fvSolution has no solver entry for `" + name + "`. "
                       "solution::solverDict reads it with a mandatory lookup.";
            }
            const std::string solver = d->wordOr("solver", "");
            const std::string pre = d->wordOr("preconditioner", "");
            if (solver != "PCG" || pre != "DIC")
            {
                return std::string(WHO) + "system/fvSolution solves `" + name + "` with `solver " + solver +
                       "; preconditioner " + pre + "`. Only PCG with DIC is ported for this equation.";
            }
            // fvMatrix::solveSegregatedOrCoupled (fvMatrixSolve.C:61-105): `type` segregated by default, and no solve
            // at all under maxIter 0
            if (d->wordOr("type", "segregated") != "segregated")
            {
                return std::string(WHO) + "system/fvSolution's `" + name + "` asks for `type " +
                       d->wordOr("type", "") + "`; only the segregated solve is ported.";
            }
            if (d->found("maxIter") && d->scalarOr("maxIter", scalar(-1)) == 0)
            {
                return std::string(WHO) + "system/fvSolution's `" + name + "` says `maxIter 0`, under which OpenFOAM "
                       "does not solve; not ported.";
            }
            e.norm = readSolverNorm(d, name);
            e.tolerance = d->scalarOr("tolerance", scalar(1e-6));
            e.relTol = d->scalarOr("relTol", scalar(0));
            e.maxIter = static_cast<int>(d->scalarOr("maxIter", scalar(1000)));
            e.minIter = static_cast<int>(d->scalarOr("minIter", scalar(0)));
            return std::string();
        };
        const std::string why = readEntry("cellMotionU", s->entry_);
        if (!why.empty())
        {
            throw std::runtime_error(why);
        }
        s->finalRefusal_ = readEntry("cellMotionUFinal", s->entryFinal_);
    }

    // fvSchemes' laplacian(diffusivity,cellMotionU) (the name fvm::laplacian is given)
    {
        const std::string lap = fvSchemesStatement(caseDir, "laplacianSchemes", "laplacian(diffusivity,cellMotionU)");
        if (lap == "Gauss linear uncorrected" || lap == "Gauss linear limited 0")
        {
            s->orthogonal_ = false;
        }
        else if (lap == "Gauss linear orthogonal")
        {
            s->orthogonal_ = true;
        }
        else
        {
            throw std::runtime_error(
                std::string(WHO) + "laplacian(diffusivity,cellMotionU) is `" + lap + "`. Ported: Gauss linear "
                "uncorrected (and limited 0), Gauss linear orthogonal; a corrected scheme adds the non-orthogonal "
                "correction, which is not ported for this equation.");
        }
    }
    return s;
}

void VelocityLaplacianFvMotionSolver::attach(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const std::string pmPath = startDir_ + "/pointMotionU";
    const FieldData<vector> pfd = readField<vector>(pmPath);
    const FoamDict pmDict = readDict(pmPath);
    if (!pfd.internalUniform)
    {
        // a restart's: the last curPoints' values, overwritten by the next one
        if (pfd.internalField.size() != m.points().size())
        {
            throw std::runtime_error(std::string(WHO) + pmPath + " has " + std::to_string(pfd.internalField.size()) +
                                     " values for " + std::to_string(m.points().size()) + " points.");
        }
        pointMotionU_ = pfd.internalField;
    }
    else
    {
        pointMotionU_.assign(m.points().size(), pfd.internalUniformValue);
    }

    auto entryFor = [&](const FvPatch& p) -> const PatchFieldData<vector>* {
        for (const PatchFieldData<vector>& e : pfd.boundary)
            if (e.name == p.name) return &e;
        for (const std::string& grp : p.inGroups)
            for (const PatchFieldData<vector>& e : pfd.boundary)
                if (e.name == grp) return &e;
        return nullptr;
    };

    pointPatches_.clear();
    pointPatches_.resize(patches.size());
    cellMotionUTypes_.assign(patches.size(), "");
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        PointPatch& pp = pointPatches_[pi];
        pp.name = p.name;
        if (isCoupledInterfaceType(p.type))
        {
            throw std::runtime_error(
                std::string(WHO) + "patch `" + p.name + "` is " + p.type + ". A coupled patch couples the point "
                "field and the interpolation across it, which is not ported.");
        }
        const PatchFieldData<vector>* e = entryFor(p);
        std::string type;
        if (e) type = e->type;
        else if (p.type == "empty") type = "empty";
        else
        {
            throw std::runtime_error(
                std::string(WHO) + "pointMotionU has no boundaryField entry for patch `" + p.name + "`.");
        }
        // pointPatchField::New: on a constraint patch the patch's own constraint type replaces the dictionary's
        if (p.type == "wedge" || p.type == "symmetryPlane" || p.type == "symmetry" || p.type == "empty")
        {
            type = p.type;
        }
        pp.typeName = type;
        pp.meshPoints = primitivePatch(m, faceRange(p.start, p.size)).meshPoints;
        std::vector<vector> localPoints(pp.meshPoints.size());
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            localPoints[i] = m.points()[static_cast<std::size_t>(pp.meshPoints[i])];
        }
        const std::string who = std::string(WHO) + "pointMotionU's patch " + p.name;
        if (type == "fixedValue")
        {
            pp.type = PointPatchType::fixedValue;
            if (!e || !e->hasValue || !e->valueUniform)
            {
                throw std::runtime_error(who + " is fixedValue without a uniform `value`; only a uniform one is read.");
            }
            pp.value.assign(pp.meshPoints.size(), e->uniformValue);
        }
        else if (type == "value" || type == "exprValue")
        {
            // cellMotionBoundaryTypes (fvMotionSolverTemplates.C:36-67) gives the cell field the point condition's own
            // type name when it is not fixedValue-derived, and fvPatchField::New stops on it (fvPatchFieldNew.C:49)
            throw std::runtime_error(
                who + " is `" + type + "`, a valuePointPatchField that does not derive from fixedValue, so OpenFOAM's "
                "fv motion solvers hand the cell motion field the type name `" + type + "` and stop: `Unknown "
                "patchField type " + type + "` (fvPatchFieldNew.C:49). Refused.");
        }
        else if (type == "zeroGradient")
        {
            pp.type = PointPatchType::zeroGradient;
        }
        else if (type == "empty")
        {
            pp.type = PointPatchType::empty;
        }
        else if (type == "slip" || type == "symmetryPlane" || type == "symmetry" || type == "wedge")
        {
            throw std::runtime_error(
                who + " is `" + type + "`, which constrains a vector by the patch's normal (its transform and the "
                "point constraints); not ported for velocityLaplacian.");
        }
        else
        {
            const FoamDict* d = patchDict(pmDict, p);
            std::unique_ptr<VelocityPointPatchCondition> c =
                d ? VelocityPointPatchCondition::New(type, *d, who, localPoints, caseDir_) : nullptr;
            if (!c)
            {
                throw std::runtime_error(
                    who + " is `" + type + "`. Ported: fixedValue (uniform), oscillatingVelocity, "
                    "angularOscillatingVelocity, timeVaryingUniformFixedValue, zeroFixedValue, zeroGradient, empty.");
            }
            pp.type = PointPatchType::prescribed;
            pp.condition = std::move(c);
            // the value the constructor leaves: `value` as read (fixedValuePointPatchField's dictionary constructor),
            // which the first updateCoeffs overwrites; the time-only conditions evaluate theirs
            if (pp.condition->valueFirst())
            {
                pp.value = pp.condition->updateCoeffs(startTime_, 1, localPoints);
            }
            else if (e && e->hasValue && e->valueUniform)
            {
                pp.value.assign(pp.meshPoints.size(), e->uniformValue);
            }
            else if (e && e->hasValue && e->values.size() == pp.meshPoints.size())
            {
                pp.value = e->values;
            }
            else
            {
                pp.value.assign(pp.meshPoints.size(), vector{0, 0, 0});
            }
        }
        // cellMotionBoundaryTypes: a fixedValue-derived point patch gives the cell field cellMotion; any other keeps
        // its point type's name
        cellMotionUTypes_[pi] = pp.fixesValue() ? "cellMotion" : type;
    }

    // cellMotionU: READ_IF_PRESENT, else zero; its patches zero until evaluated
    cellMotionU_.assign(static_cast<std::size_t>(m.nCells()), vector{0, 0, 0});
    const std::string cmPath = startDir_ + "/cellMotionU";
    if (fileExists(cmPath))
    {
        const FieldData<vector> cfd = readField<vector>(cmPath);
        if (cfd.internalUniform)
        {
            cellMotionU_.assign(static_cast<std::size_t>(m.nCells()), cfd.internalUniformValue);
        }
        else
        {
            if (cfd.internalField.size() != static_cast<std::size_t>(m.nCells()))
            {
                throw std::runtime_error(std::string(WHO) + cmPath + " has another mesh's cell count.");
            }
            cellMotionU_ = cfd.internalField;
        }
        refuseCellMotionFileTypes(cfd, patches, cellMotionUTypes_, WHO, cmPath);
    }
    cellMotionUBoundary_.assign(patches.size(), std::vector<vector>());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (pointPatches_[pi].type == PointPatchType::empty) continue;
        cellMotionUBoundary_[pi].assign(static_cast<std::size_t>(patches[pi].size), vector{0, 0, 0});
        if (!pointPatches_[pi].fixesValue())   // GeometricField's construction evaluates a zeroGradient patch
        {
            for (label i = 0; i < patches[pi].size; ++i)
            {
                cellMotionUBoundary_[pi][static_cast<std::size_t>(i)] =
                    cellMotionU_[static_cast<std::size_t>(patches[pi].faceCells[static_cast<std::size_t>(i)])];
            }
        }
    }

    twoDCorrector_.build(m, g, patches);
    pointCells_ = pointCellsFromPointFaces(m, meshPointFaces(m));
    interpolation_.clearAddressing();
    attached_ = true;
}

void VelocityLaplacianFvMotionSolver::diffusivityCorrect(
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    // uniformDiffusivity: 1 everywhere; directionalDiffusivity::correct: n & cmptMultiply(diffusivityVector_, n)
    auto dd = [&](std::size_t f) {
        const vector sf = g.Sf()[f];
        const scalar ms = g.magSf()[f];
        const vector n{sf.x/ms, sf.y/ms, sf.z/ms};
        const vector c{diffusivityVector_.x*n.x, diffusivityVector_.y*n.y, diffusivityVector_.z*n.z};
        return n.x*c.x + n.y*c.y + n.z*c.z;
    };
    std::size_t nb = 0;
    for (const FvPatch& p : patches)
    {
        nb += static_cast<std::size_t>(p.size);
    }
    const std::size_t nIF = g.Sf().size() - nb;
    faceDiffusivity_.internal.resize(nIF);
    for (std::size_t f = 0; f < nIF; ++f)
    {
        faceDiffusivity_.internal[f] = directional_ ? dd(f) : scalar(1);
    }
    faceDiffusivity_.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        std::vector<scalar>& b = faceDiffusivity_.boundary[pi];
        b.assign(static_cast<std::size_t>(p.size), scalar(0));
        if (p.type == "empty") continue;
        for (label i = 0; i < p.size; ++i)
        {
            b[static_cast<std::size_t>(i)] = directional_ ? dd(static_cast<std::size_t>(p.start + i)) : scalar(1);
        }
    }
}

void VelocityLaplacianFvMotionSolver::solve(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::optional<interPhase::Nested> ph;
    ph.emplace("motion solver: diffusivity, BCs, laplacian");
    diffusivityCorrect(g, patches);

    // pointMotionU_.boundaryFieldRef().updateCoeffs(): each prescribed patch at the time with the step, its points as
    // the mesh stands, then every fixing patch's values into the point field in patch order.
    // BRAE_CONTROL_POINT_CONDITION_FROZEN=1 keeps the values they were built with, as a port that never called their
    // updateCoeffs would; the oscillatingVelocity and angularOscillatingVelocity rows of tests/bc_rows/rows_point.py go red
    static const bool frozen = std::getenv("BRAE_CONTROL_POINT_CONDITION_FROZEN") != nullptr;
    for (PointPatch& pp : pointPatches_)
    {
        if (pp.type != PointPatchType::prescribed || frozen) continue;
        std::vector<vector> localPoints(pp.meshPoints.size());
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            localPoints[i] = m.points()[static_cast<std::size_t>(pp.meshPoints[i])];
        }
        pp.value = pp.condition->updateCoeffs(time, deltaT, localPoints);
    }
    for (const PointPatch& pp : pointPatches_)
    {
        if (!pp.fixesValue()) continue;
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            pointMotionU_[static_cast<std::size_t>(pp.meshPoints[i])] = pp.value[i];
        }
    }

    // the field the matrix is assembled on; its construction runs cellMotion's updateCoeffs: the face average of the
    // POINT field over the mesh's current points
    GeometricField<vector> U;
    U.internal = cellMotionU_;
    U.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        const PointPatch& pp = pointPatches_[pi];
        if (pp.fixesValue())
        {
            for (label i = 0; i < p.size; ++i)
            {
                cellMotionUBoundary_[pi][static_cast<std::size_t>(i)] =
                    faceAverage(m, p.start + i, m.points(), pointMotionU_);
            }
            U.boundary[pi].reset(new FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, cellMotionUBoundary_[pi]));
            U.boundary[pi]->evaluate(U.internal);
        }
        else if (pp.type == PointPatchType::empty)
        {
            U.boundary[pi].reset(new EmptyPatchField<vector>(p));
        }
        else
        {
            U.boundary[pi].reset(new ZeroGradientPatchField<vector>(p));
            U.boundary[pi]->setStoredValues(cellMotionUBoundary_[pi]);
        }
    }

    // fvm::laplacian(1*diffusivity, cellMotionU): Gauss linear uncorrected (nonOrthDeltaCoeffs, no correction) or
    // orthogonal (deltaCoeffs)
    FvMatrix<vector> M = fvm::laplacian<vector>(faceDiffusivity_, U, m, g, patches, false, !orthogonal_);
    ph.reset();
    ph.emplace("motion solver: PCG");
    if (finalIteration && !finalRefusal_.empty())
    {
        throw std::runtime_error(finalRefusal_ + " The mesh moves on the last PIMPLE outer corrector, where "
                                 "fvMatrix::solverDict() selects the Final entry.");
    }
    const PcgEntry& e = finalIteration ? entryFinal_ : entry_;
    refuseSolverNormNone(e.norm, finalIteration ? "cellMotionUFinal" : "cellMotionU",
                         std::string(WHO) + "the motion equation");

    // fvMatrix<vector>::solveSegregated: one scalar system per component the mesh solves for (validComponents: an
    // empty direction is skipped), the matrix the components share, each with its own source and patch coefficients
    const SolutionDirections sd = solutionDirections(patches);
    FvScalarMatrix Mc;
    Mc.diag = M.diag;
    Mc.upper = M.upper;
    Mc.lower = M.lower;
    Mc.source.resize(M.source.size());
    Mc.internalCoeffs.resize(patches.size());
    Mc.boundaryCoeffs.resize(patches.size());
    for (int cmpt = 0; cmpt < 3; ++cmpt)
    {
        solved_[cmpt] = false;
        if (!sd.valid(cmpt)) continue;
        for (std::size_t c = 0; c < M.source.size(); ++c)
        {
            Mc.source[c] = vectorComponent(M.source[c], cmpt);
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            Mc.internalCoeffs[pi].resize(M.internalCoeffs[pi].size());
            Mc.boundaryCoeffs[pi].resize(M.boundaryCoeffs[pi].size());
            for (std::size_t i = 0; i < M.internalCoeffs[pi].size(); ++i)
            {
                Mc.internalCoeffs[pi][i] = vectorComponent(M.internalCoeffs[pi][i], cmpt);
            }
            for (std::size_t i = 0; i < M.boundaryCoeffs[pi].size(); ++i)
            {
                Mc.boundaryCoeffs[pi][i] = vectorComponent(M.boundaryCoeffs[pi][i], cmpt);
            }
        }
        std::vector<scalar> psi(cellMotionU_.size());
        for (std::size_t c = 0; c < psi.size(); ++c)
        {
            psi[c] = vectorComponent(cellMotionU_[c], cmpt);
        }
        lastSolve_[cmpt] = pcg(Mc, psi, m, patches, e.tolerance, e.relTol, e.maxIter, e.minIter);
        solved_[cmpt] = true;
        for (std::size_t c = 0; c < psi.size(); ++c)
        {
            setVectorComponent(cellMotionU_[c], cmpt, psi[c]);
        }
    }
    ph.reset();

    // psi.correctBoundaryConditions(): the zeroGradient patches take the new cell values, cellMotion keeps its own
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const PointPatch& pp = pointPatches_[pi];
        if (pp.fixesValue() || pp.type == PointPatchType::empty) continue;
        const FvPatch& p = patches[pi];
        for (label i = 0; i < p.size; ++i)
        {
            cellMotionUBoundary_[pi][static_cast<std::size_t>(i)] =
                cellMotionU_[static_cast<std::size_t>(p.faceCells[static_cast<std::size_t>(i)])];
        }
    }
}

std::vector<vector> VelocityLaplacianFvMotionSolver::curPoints(
    scalar deltaT,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    // interpolationPtr_->interpolate(cellMotionU_, pointMotionU_): volPointInterpolation, the weights for the mesh as it
    // stands (movePoints)
    interPhase::Nested ph("motion solver: curPoints (volPointInterpolation, twoD)");
    interpolation_.makeWeights(m, g, patches, pointCells_);
    interpolation_.interpolateInternalField(cellMotionU_, pointMotionU_);
    interpolation_.interpolateBoundaryField(cellMotionUBoundary_, pointMotionU_);
    // pointConstraints::constrain(pf, false): correctBoundaryConditions, patch by patch -- the fixing patches write their
    // values back; no constraint patch is ported, so there is no corner constraint to apply
    for (const PointPatch& pp : pointPatches_)
    {
        if (!pp.fixesValue()) continue;
        for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
        {
            pointMotionU_[static_cast<std::size_t>(pp.meshPoints[i])] = pp.value[i];
        }
    }

    // fvMesh_.points() + deltaT*pointMotionU_: two Field operations, each its own loop -- the product rounded before the
    // sum, never one fused multiply-add
    std::vector<vector> d(pointMotionU_.size());
    for (std::size_t i = 0; i < d.size(); ++i)
    {
        d[i] = vector{deltaT*pointMotionU_[i].x, deltaT*pointMotionU_[i].y, deltaT*pointMotionU_[i].z};
    }
    std::vector<vector> cur = m.points();
    for (std::size_t i = 0; i < cur.size(); ++i)
    {
        cur[i] = vector{cur[i].x + d[i].x, cur[i].y + d[i].y, cur[i].z + d[i].z};
    }
    twoDCorrector_.correctPoints(m.points(), cur);
    return cur;
}

std::vector<vector> VelocityLaplacianFvMotionSolver::newPoints(
    scalar time,
    scalar deltaT,
    bool finalIteration,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (!attached_)
    {
        throw std::runtime_error(std::string(WHO) + "newPoints() before attach().");
    }
    solve(time, deltaT, finalIteration, m, g, patches);
    return curPoints(deltaT, m, g, patches);
}

} // namespace brae
