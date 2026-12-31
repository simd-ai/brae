#pragma once
// functionObjects::wallShearStress, OpenFOAM v2412 (src/functionObjects/field/wallShearStress/wallShearStress.C), run in the
// functionObject lifecycle (brae_time.cuh): executed on the steps its executeControl selects, written on those its writeControl
// selects (OpenFOAM's default for both: every step). Wired into the incompressible drivers, simpleFoam and pimpleFoam.
//
// WHAT IS COMPUTED. calcShearStress on each selected patch: (-Sf/magSf) & devReff at every face, devReff the incompressible
// model's (-nuEff)*devTwoSymm(fvc::grad(U)) (forces_device.cuh deviceWallShearStress, on the boundary fields forces reads).
// Selected: the walls among the patches `patches` names (names, groups or regular expressions, as forces reads them), else every
// wall. A wall is a wallPolyPatch: wall and the wall-derived mappedWall and regionCoupledWall. A named patch that is not a wall
// is said and left out, as OpenFOAM warns and leaves it out.
//
// WHAT IS WRITTEN. writeFields (default true): the field wallShearStress (<name>:wallShearStress under useNamePrefix, the
// functionObject's scopedName) in the time's directory, as GeometricField::write writes OpenFOAM's: dimensions [0 2 -2 0 0 0 0] (devReff's), internalField uniform (0 0 0), a selected wall its values, every
// other patch `calculated` with value uniform (0 0 0) (the field is built zero and only the selected walls are assigned; a patch
// with no face on the rank nonuniform List<vector> 0(), as Field::writeEntry writes an empty list, Field.C:734),
// empty, symmetry, symmetryPlane, wedge, cyclic, cyclicSlip and nonuniformTransformCyclic their type alone (their patch fields
// write no value: emptyFvPatchField.C, fvPatchField::write, cyclicFvPatchField.C:244), processor and processorCyclic their type
// and value uniform (0 0 0) (coupledFvPatchField.C:218). A value list is `uniform` where it has values all the same, else
// nonuniform, on one line up to ten values (Field::writeEntry, UList::writeList, ListPolicy short_length 10).
// postProcessing/<name>/<start time>/wallShearStress.dat (writeToFile, default true): writeFile's header, then a row a selected
// patch at each write, the time, the patch's name, and the component-wise min and max of its values over the ranks (gMinMax;
// (1e+300 1e+300 1e+300) and (-1e+300 -1e+300 -1e+300) for a patch with no face).
//
// WHAT IS REFUSED (said, and the object not run): a grad(U) scheme other than the two the solver carries, a region other than the
// default, and a mesh with a cyclicAMI, cyclicACMI or cyclicPeriodicAMI patch (their patch field writes a neighbourValue entry
// when it caches one, cyclicAMIFvPatchField.C:1010, which brae does not reproduce).
//
// ONE LIFECYCLE DIFFERENCE. OpenFOAM creates the .dat file and its header when it constructs the object; brae at the object's
// first execute or write. An object that never runs leaves no file here.
#include "brae_notice.cuh"
#include "brae_time.cuh"
#include "device_simple_foam.cuh"
#include "foam_dict.cuh"
#include "foam_field_writer.cuh"
#include "forces_device.cuh"
#include "forces_fo.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "object_registry.cuh"
#include "time_dict_writer.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace brae
{

// The run's side of a wallShearStress object, and the multi-GPU layer's hooks. One GPU: no reduction, it writes the .dat file
// and the log, and the field goes to <case>/<time>/wallShearStress.
struct WallShearStressContext
{
    std::string caseDir;
    ObjectRegistry* registry = nullptr;   // "solver", "patches", "geometry", looked up at the first execute
    int controlDictPrecision = 6;         // IOstream::defaultPrecision: the field's digits and the .dat file's default
    std::string gradUScheme;              // the case's gradSchemes entry for grad(U), as written
    // gMinMax's reduce: n mins and n maxes over the ranks, in place, every rank the same answer
    std::function<void(double*, double*, int)> minMax;
    bool master = true;
    // this rank's directory of a time (on a partition processor<rank>/<time>), where the field file goes
    std::function<std::string(const std::string&)> fieldPath;
    // the patches as the field's file names and types them, one for one with the solver's (a partition's processor patches under
    // OpenFOAM's procBoundary names); unset, the solver's own
    std::function<std::vector<FvPatch>(const std::vector<FvPatch>&)> filePatches;
};

inline WallShearStressContext wallShearStressContext(
    const std::string& caseDir,
    ObjectRegistry& registry,
    const FoamDict& controlDict)
{
    const ForcesContext f = forcesContext(caseDir, registry, controlDict);
    WallShearStressContext c;
    c.caseDir = f.caseDir;
    c.registry = f.registry;
    c.controlDictPrecision = f.controlDictPrecision;
    c.gradUScheme = f.gradUScheme;
    return c;
}

namespace wallShearStressDetail
{

// wallPolyPatch and the patch types derived from it (mappedWallPolyPatch, regionCoupledWallPolyPatch)
inline bool isWall(const FvPatch& p)
{
    return p.type == "wall" || p.type == "mappedWall" || p.type == "regionCoupledWall";
}

// a patch field type that writes its type alone
inline bool writesTypeOnly(const std::string& t)
{
    return t == "empty" || t == "symmetry" || t == "symmetryPlane" || t == "wedge" || t == "cyclic" || t == "cyclicSlip"
        || t == "nonuniformTransformCyclic";
}

// VectorSpace's operator==: each component within VSMALL (1e-300) of the other's
inline bool sameValue(
    const vector& a,
    const vector& b)
{
    return std::fabs(a.x - b.x) <= 1e-300 && std::fabs(a.y - b.y) <= 1e-300 && std::fabs(a.z - b.z) <= 1e-300;
}

// Field::writeEntry's value from after `value` to the end of the line: uniform when there are values and they are all the same,
// else nonuniform List<vector> in UList::writeList's form (ASCII: one line up to ten values, else a value a line; binary: the
// raw doubles)
inline void writeValueEntry(
    std::ostream& os,
    const vector* v,
    std::size_t n)
{
    bool uniform = n > 0;
    for (std::size_t i = 1; uniform && i < n; ++i)
    {
        uniform = sameValue(v[i], v[0]);
    }
    if (uniform)
    {
        os << "uniform ";
        formatFoamValue(os, v[0]);
        os << ";\n";
        return;
    }
    os << "nonuniform List<vector>";
    if (fieldWriteFormat().binary || n > 10)
    {
        writeFoamListEntry(os, v, n);
        return;
    }
    os << ' ' << n << '(';
    for (std::size_t i = 0; i < n; ++i)
    {
        if (i > 0)
        {
            os << ' ';
        }
        formatFoamValue(os, v[i]);
    }
    os << ");\n";
}

} // namespace wallShearStressDetail

// The field file, as GeometricField::write writes OpenFOAM's (the header above). patches: the mesh's patches in order;
// selected: the patches with values, by ascending index; offset: where each selected patch's values start in `values`, then
// their end
inline void writeWallShearStressField(
    const std::string& path,
    const std::string& objectName,
    const std::string& timeName,
    const std::vector<FvPatch>& patches,
    const std::vector<int>& selected,
    const std::vector<int>& offset,
    const std::vector<vector>& values,
    int precision)
{
    using namespace wallShearStressDetail;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    FoamFileBuffer buffer;
    std::ofstream unused;
    std::ostream out(&buffer);
    out << std::setprecision(precision);
    out << detail::foamBanner() << "FoamFile\n{\n    version     2.0;\n    format      " << (fieldWriteFormat().binary ? "binary" : "ascii")
        << ";\n    arch        \"LSB;label=" << 8 * sizeof(label) << ";scalar=" << 8 * sizeof(scalar) << "\";\n"
        << "    class       volVectorField;\n    location    \"" << timeName << "\";\n    object      " << objectName << ";\n}\n"
        << "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
        << "dimensions      [0 2 -2 0 0 0 0];\n\n"
        << "internalField   uniform (0 0 0);\n\n"
        << "boundaryField\n{\n";
    const vector zero{0, 0, 0};
    std::size_t next = 0;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        out << "    " << p.name << "\n    {\n";
        if (next < selected.size() && selected[next] == static_cast<int>(pi))
        {
            out << "        type            calculated;\n        value           ";
            const int b = offset[next];
            writeValueEntry(out, values.data() + b, static_cast<std::size_t>(offset[next + 1] - b));
            ++next;
        }
        else if (writesTypeOnly(p.type))
        {
            out << "        type            " << p.type << ";\n";
        }
        else
        {
            const bool coupled = p.type == "processor" || p.type == "processorCyclic";
            out << "        type            " << (coupled ? p.type : std::string("calculated")) << ";\n        value           ";
            // the patch's own zeros: uniform where it has faces, OpenFOAM's empty list where it has none on this rank (a partition's
            // outlet, which brae wrote uniform (0 0 0): Arrhenius 6434527, np 2 and np 4)
            writeValueEntry(out, &zero, p.size > 0 ? 1 : 0);
        }
        out << "    }\n";
    }
    out << "}\n\n\n// ************************************************************************* //\n";
    finishFoamFile(path, true, buffer, unused, t0);
}

class WallShearStressFO : public FunctionObject
{
public:
    // The object, or null when its dictionary asks for what brae does not carry (said so, and counted as not run)
    static std::unique_ptr<FunctionObject> make(
        const std::string& name,
        const FoamDict& d,
        const WallShearStressContext& c)
    {
        std::unique_ptr<WallShearStressFO> fo(new WallShearStressFO(name, c));
        const std::string why = fo->read(d);
        if (!why.empty())
        {
            noticeIgnored("functions/" + name, "wallShearStress: " + why + ". This functionObject is NOT run.");
            return nullptr;
        }
        return fo;
    }

    const std::string& name() const override { return name_; }

    bool execute() override
    {
        if (!ready_ && !initialise())
        {
            return true;
        }
        if (refused_)
        {
            return true;
        }
        const std::vector<double> v = solver_->wallShearStress(faces_);
        for (std::size_t i = 0; i < values_.size(); ++i)
        {
            values_[i] = vector{v[3 * i], v[3 * i + 1], v[3 * i + 2]};
        }
        return true;
    }

    // wallShearStress::write: the field (writeFields), then a row a selected patch, from what the last execute left (the field
    // is built zero, so a write before any execute writes zeros, as OpenFOAM's would)
    bool write() override
    {
        if (!ready_ && !initialise())
        {
            return true;
        }
        if (refused_)
        {
            return true;
        }
        const std::string& timeName = step().timeName;
        const bool log = log_ && ctx_.master;
        if (log)
        {
            std::printf("wallShearStress %s write:\n", name_.c_str());
        }
        if (writeFields_)
        {
            if (log)
            {
                std::printf("    writing field %s\n", fieldName_.c_str());
            }
            const std::string path = (ctx_.fieldPath ? ctx_.fieldPath(timeName) : ctx_.caseDir + "/" + timeName) + "/" + fieldName_;
            const std::vector<FvPatch> inFile = ctx_.filePatches ? ctx_.filePatches(*patches_) : *patches_;
            if (inFile.size() != patches_->size())
            {
                throw std::logic_error("wallShearStress " + name_ + ": the file's patches are not the solver's one for one");
            }
            writeWallShearStressField(path, fieldName_, timeName, inFile, selected_, faces_.patchOffset, values_,
                                      ctx_.controlDictPrecision);
        }
        // gMinMax a patch: the min and max of its faces' values, each component apart, reduced over the ranks
        const std::size_t nSel = selected_.size();
        std::vector<double> mn(3 * nSel, 1e300);
        std::vector<double> mx(3 * nSel, -1e300);
        for (std::size_t s = 0; s < nSel; ++s)
        {
            for (int f = faces_.patchOffset[s]; f < faces_.patchOffset[s + 1]; ++f)
            {
                const vector& v = values_[static_cast<std::size_t>(f)];
                const double c[3] = {v.x, v.y, v.z};
                for (int k = 0; k < 3; ++k)
                {
                    mn[3 * s + k] = std::min(mn[3 * s + k], c[k]);
                    mx[3 * s + k] = std::max(mx[3 * s + k], c[k]);
                }
            }
        }
        if (ctx_.minMax && nSel > 0)
        {
            ctx_.minMax(mn.data(), mx.data(), static_cast<int>(3 * nSel));
        }
        if (ctx_.master && writeToFile_ && !file_)
        {
            openFile();
        }
        for (std::size_t s = 0; s < nSel; ++s)
        {
            const std::string& pname = (*patches_)[static_cast<std::size_t>(selected_[s])].name;
            const vector lo{mn[3 * s], mn[3 * s + 1], mn[3 * s + 2]};
            const vector hi{mx[3 * s], mx[3 * s + 1], mx[3 * s + 2]};
            if (file_)
            {
                file_->time(timeName);
                file_->os() << '\t' << pname << '\t' << file_->text(lo) << '\t' << file_->text(hi) << std::endl;
            }
            if (log)
            {
                std::printf("    min/max(%s) = (%.*g %.*g %.*g), (%.*g %.*g %.*g)\n", pname.c_str(), ctx_.controlDictPrecision, lo.x,
                            ctx_.controlDictPrecision, lo.y, ctx_.controlDictPrecision, lo.z, ctx_.controlDictPrecision, hi.x,
                            ctx_.controlDictPrecision, hi.y, ctx_.controlDictPrecision, hi.z);
            }
        }
        return true;
    }

private:
    WallShearStressFO(
        const std::string& name,
        const WallShearStressContext& c)
      : name_(name),
        ctx_(c)
    {
    }

    // wallShearStress::read, fvMeshFunctionObject::read and writeFile::read: "" when every entry is one brae carries
    std::string read(const FoamDict& d)
    {
        const std::string region = d.wordOr("region", "region0");
        if (region != "region0")
        {
            return "region " + region + ": brae runs one region";
        }
        const std::string g = ctx_.gradUScheme;
        static const std::regex gauss(R"(^\s*Gauss\s+linear\s*$)");
        static const std::regex limited(R"(^\s*cellLimited\s+Gauss\s+linear\s+[-+0-9.eE]+\s*$)");
        if (!g.empty() && !std::regex_match(g, gauss) && !std::regex_match(g, limited))
        {
            return "grad(U) '" + g + "': devReff takes fvc::grad(U) under the case's scheme, and brae carries Gauss linear and "
                   "cellLimited Gauss linear";
        }
        if (d.find("patches"))
        {
            const std::string why = forcesDetail::patchMatcherFrom(d, matcher_);
            if (!why.empty())
            {
                return why;
            }
            named_ = !matcher_.empty();
        }
        writeFields_ = d.switchOr("writeFields", true);
        // functionObject::read: useNamePrefix (default false) names the field <name>:wallShearStress
        fieldName_ = d.switchOr("useNamePrefix", false) ? name_ + ":wallShearStress" : std::string("wallShearStress");
        writePrecision_ = d.intOr("writePrecision", ctx_.controlDictPrecision);
        writeToFile_ = d.switchOr("writeToFile", true);
        log_ = d.switchOr("log", true);
        return "";
    }

    // the selection, the wall patches by ascending index (every one, a patch with no face included: it has its row), and the
    // faces' places in the solver's boundary arrays (every non-coupled patch counted, empty ones too: forces' initialise)
    bool initialise()
    {
        using namespace wallShearStressDetail;
        if (!ctx_.registry)
        {
            return false;
        }
        solver_ = ctx_.registry->lookupObject<DeviceSimpleSolver>("solver");
        patches_ = ctx_.registry->lookupObject<std::vector<FvPatch>>("patches");
        const auto* g = ctx_.registry->lookupObject<FvGeometry>("geometry");
        if (!solver_ || !patches_ || !g)
        {
            return false;
        }
        ready_ = true;
        for (const FvPatch& p : *patches_)
        {
            if (p.type == "cyclicAMI" || p.type == "cyclicACMI" || p.type == "cyclicPeriodicAMI")
            {
                noticeIgnored("functions/" + name_, "wallShearStress: the mesh's " + p.type + " patch " + p.name + " writes a "
                              "neighbourValue entry when its field caches one, which brae does not reproduce. This functionObject "
                              "is NOT run.");
                refused_ = true;
                return true;
            }
        }
        std::vector<label> bnd;
        std::vector<scalar> Sf;
        std::vector<std::string> nonWall;
        std::vector<std::string> picked;
        label off = 0;
        const std::vector<char> sel = named_ ? matcher_.selected(*patches_) : std::vector<char>(patches_->size(), 0);
        for (std::size_t pi = 0; pi < patches_->size(); ++pi)
        {
            const FvPatch& p = (*patches_)[pi];
            if (isCoupledInterfaceType(p.type))
            {
                continue;
            }
            const bool named = named_ && sel[pi];
            if (named && !isWall(p))
            {
                nonWall.push_back(p.name);
            }
            if (isWall(p) && (!named_ || named))
            {
                for (label i = 0; i < p.size; ++i)
                {
                    bnd.push_back(off + i);
                    const vector S = g->Sf()[static_cast<std::size_t>(p.start + i)];
                    Sf.insert(Sf.end(), {S.x, S.y, S.z});
                }
                selected_.push_back(static_cast<int>(pi));
                faces_.patchOffset.push_back(static_cast<int>(bnd.size()));
                picked.push_back(p.name);
            }
            off += p.size;
        }
        faces_.nFaces = static_cast<int>(bnd.size());
        faces_.bnd.copyFrom(bnd);
        faces_.Sf.copyFrom(Sf);
        values_.assign(bnd.size(), vector{0, 0, 0});
        if (ctx_.master && !nonWall.empty())
        {
            std::string list;
            for (const std::string& n : nonWall)
            {
                list += (list.empty() ? "" : " ") + n;
            }
            noticeIgnored("functions/" + name_ + "/patches", "wallShearStress on " + std::to_string(nonWall.size()) + " non-wall "
                          "patch(es) (" + list + "): left out, as OpenFOAM warns \"Requested wall shear stress on non-wall patches\"");
        }
        if (log_ && ctx_.master)
        {
            std::printf("wallShearStress %s:\n    processing %s(%zu) wall patches\n", name_.c_str(), named_ ? "" : "all ", picked.size());
        }
        return true;
    }

    void openFile()
    {
        file_ = std::make_unique<forcesDetail::DatFile>();
        if (!file_->open(ctx_.caseDir, name_, step().startName, "wallShearStress", writePrecision_))
        {
            file_.reset();
            return;
        }
        // wallShearStress::writeFileHeader: writeHeader, writeCommented, a writeTabbed a column
        file_->header("Wall shear stress");
        file_->commented("Time");
        file_->tabbed("patch");
        file_->tabbed("min");
        file_->tabbed("max");
        file_->os() << std::endl;
    }

    std::string name_;
    WallShearStressContext ctx_;
    forcesDetail::PatchMatcher matcher_;
    bool named_ = false;
    bool writeFields_ = true;
    std::string fieldName_ = "wallShearStress";
    int writePrecision_ = 6;
    bool writeToFile_ = true;
    bool log_ = true;
    bool ready_ = false;
    bool refused_ = false;
    DeviceSimpleSolver* solver_ = nullptr;
    const std::vector<FvPatch>* patches_ = nullptr;
    std::vector<int> selected_;
    DeviceForceFaces faces_;
    std::vector<vector> values_;
    std::unique_ptr<forcesDetail::DatFile> file_;
};

} // namespace brae
