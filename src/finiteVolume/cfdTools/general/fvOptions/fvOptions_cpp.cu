// _cpp REFERENCE implementation -- see fvOptions_cpp.cuh for the OpenFOAM provenance and the sign note.
#include "fvOptions_cpp.cuh"
#include "fv_matrix_ops.cuh"
#include "cell_selection.cuh"   // resolveCellSelection: OF cellSetOption::setSelection, already ported for MRF
#include "mrf_read.cuh"         // readCellZones
#include "start_time.cuh"       // resolveStartTime: the run a source's time window is held against
#include <cmath>
#include <filesystem>

namespace brae {
namespace cpu {
namespace fvOptions {

namespace {

// The tokens of a dictionary's own entry `key`, exactly as written, or null.
const std::vector<std::string>* leafOf(
    const FoamDict& d,
    const std::string& key)
{
    for (const auto& l : d.leaves)
    {
        if (l.first == key)
        {
            return &l.second;
        }
    }
    return nullptr;
}

// A `d [0 -2 0 0 0 0 0] (5e7 -1000 -1000)` entry: OpenFOAM's dimensioned<vector>. The dimension set is
// skipped -- brae carries no dimension checking -- and the three numbers are the vector.
bool readDimensionedVector(const FoamDict& d, const std::string& key, vector& out)
{
    const std::vector<std::string>* v = d.find(key);
    if (!v) return false;
    std::vector<scalar> nums;
    for (const std::string& tok : *v)
    {
        try
        {
            std::size_t pos = 0;
            const scalar x = std::stod(tok, &pos);
            if (pos == tok.size()) nums.push_back(x);
        }
        catch (...)
        {
        }
    }
    // [dimensions](7) then the vector(3); take the LAST three, which is the vector either way.
    if (nums.size() < 3) return false;
    out = vector{ nums[nums.size()-3], nums[nums.size()-2], nums[nums.size()-1] };
    return true;
}

// porosityModel::adjustNegativeResistance. A NEGATIVE resistance component in the dictionary is not a
// literal negative coefficient: OpenFOAM replaces it with `val*(-maxCmpt)`, i.e. it becomes POSITIVE and
// scaled by the largest component. angledDuctExplicitFixedCoeff's `alpha (500 -1000 -1000)` is really
// (500, 500000, 500000) -- a very strong resistance across the duct and a weak one along it -- and
// tr(alpha) goes from -1500 to 1000500. Reading it verbatim put the momentum diagonal 667x out inside
// the porosity zone and exact everywhere else, which is what localised it.
//
// All-negative is a fatal error in OpenFOAM, not a clamp, so it is refused here rather than adjusted.
void adjustNegativeResistance(vector& r, const char* what)
{
    const scalar maxCmpt = std::max(r.x, std::max(r.y, r.z));
    if (maxCmpt < 0.0)
        throw std::runtime_error(
            std::string("porosity: every component of `") + what + "` is negative. OpenFOAM treats that "
            "as a fatal error (porosityModel::adjustNegativeResistance) rather than a resistance.");
    if (r.x < 0.0) r.x *= -maxCmpt;
    if (r.y < 0.0) r.y *= -maxCmpt;
    if (r.z < 0.0) r.z *= -maxCmpt;
}

// csys().transform(T) for a Cartesian system given by e1/e2: R & T & R^T with R's rows the local axes.
tensor transformDiag(const vector& diag, const vector& e1in, const vector& e2in)
{
    auto norm = [](vector v) {
        const scalar m = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        return m > 0 ? vector{v.x/m, v.y/m, v.z/m} : vector{0,0,0};
    };
    const vector e1 = norm(e1in);
    // Gram-Schmidt e2 against e1, then e3 = e1 x e2 -- OpenFOAM's coordinateSystem does the same, so a
    // non-orthogonal e2 in the dictionary gives the same axes here as there.
    vector e2 = e2in;
    const scalar dot = e1.x*e2.x + e1.y*e2.y + e1.z*e2.z;
    e2 = norm(vector{e2.x - dot*e1.x, e2.y - dot*e1.y, e2.z - dot*e1.z});
    const vector e3 { e1.y*e2.z - e1.z*e2.y, e1.z*e2.x - e1.x*e2.z, e1.x*e2.y - e1.y*e2.x };

    const scalar R[3][3] = { {e1.x, e1.y, e1.z}, {e2.x, e2.y, e2.z}, {e3.x, e3.y, e3.z} };
    const scalar Dl[3]   = { diag.x, diag.y, diag.z };
    scalar T[3][3] = {};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            scalar v = 0;
            for (int q = 0; q < 3; ++q) v += R[q][i] * Dl[q] * R[q][j];   // R^T * diag * R
            T[i][j] = v;
        }
    return tensor{ T[0][0], T[0][1], T[0][2],
                   T[1][0], T[1][1], T[1][2],
                   T[2][0], T[2][1], T[2][2] };
}

} // namespace


void reselect(
    OptionList&                                      list,
    const std::map<std::string, std::vector<label>>& zones,
    const std::string&                               polyMeshDir)
{
    for (Option& o : list.options)
    {
        // OpenFOAM's isActive() short-circuits before the refresh, so an inactive option is not
        // re-selected -- and an option whose type this port does not implement is refused elsewhere.
        if (!o.active || !o.unsupported.empty()) continue;
        if (o.selectionMode.empty() || o.selectionMode == "all")
        {
            o.allCells = true;
            o.cells.clear();
            continue;
        }
        const CellSelection sel =
            resolveCellSelection(polyMeshDir, o.selectionMode, o.selectionName, zones);
        if (!sel.ok)
            throw std::runtime_error(
                "brae fvOptions: the mesh changed and `" + o.name + "`'s selection could not be resolved "
                "again on the new mesh: " + sel.reason + ". OpenFOAM re-selects at every topology change "
                "(cellSetOption.C:383-396), so a selection that resolved once has to resolve again.");
        o.cells = sel.cells;
        o.allCells = sel.all;
    }
    // ...and the MANGROVE regions, whose selection is a cellZone name each and nothing else
    for (Option& o : list.options)
    {
        if (!o.active || o.mangroves == Option::Mangroves::none) continue;
        for (Option::MangroveRegion& r : o.mangroveRegions)
        {
            const auto it = zones.find(r.name);
            if (it == zones.end())
                throw std::runtime_error(
                    "brae fvOptions: the mesh changed and mangrove region `" + r.name + "` is no longer a "
                    "cellZone of it.");
            r.cells = it->second;
        }
    }
}

std::string OptionList::firstUnsupported(const std::vector<std::string>& implementedByCaller) const
{
    for (const Option& o : options)
    {
        // THE MANGROVES are implemented in this file but applied by interFoam's host loop only, which
        // checks its options one by one. Every driver that asks this function treats an implemented
        // option it does not recognise as a porosity (simpleFoamV2's device path builds one from D and
        // F, zero here), so to them a mangrove option is reported as what it is: not theirs.
        // the disks likewise: addSup adds nothing for them, and only a driver that builds them from readFvOptions
        // (simpleFoamV2) applies them
        if (o.active && o.unsupported.empty() && (o.mangroves != Option::Mangroves::none || o.rotorDisk || o.actuationDisk))
        {
            bool ok = false;
            for (const std::string& t : implementedByCaller)
                if (o.type == t) { ok = true; break; }
            if (!ok) return o.type;
            continue;
        }
        if (!o.active || o.unsupported.empty()) continue;
        // Scanned rather than short-circuited on the FIRST match: a case can declare an option the
        // caller implements AND one it does not, and returning "" for the first would hide the second.
        bool ok = false;
        for (const std::string& t : implementedByCaller)
            if (o.unsupported == t) { ok = true; break; }
        if (!ok) return o.unsupported;
    }
    return "";
}


// The selection a dictionary names, recorded on the option so a topology change can resolve it AGAIN.
// One helper for all three sites, because three copies of a two-line read is how they drift.
namespace {
void recordSelection(
    Option&          o,
    const FoamDict&  where)
{
    o.selectionMode = where.wordOr("selectionMode", "all");
    o.selectionName = where.wordOr("cellZone", where.wordOr("cellSet", ""));
}
}   // namespace

// WHAT explicitPorositySource REQUIRES OR ACTS ON that this reader defaulted or never read. `option` is the
// source's coefficients (selectionMode, the time window) and `model` the porosity model's (the two
// resistances, the coordinate system). Returns why the option cannot be carried as written, or nothing.
//   selectionMode     no default: selectionModeTypeNames_.get("selectionMode", coeffs_), cellSetOption.C:362.
//                     It defaulted to `all`.
//   timeStart         with `duration`, the window the option acts in (cellSetOption.C:438-440,
//                     cellSetOptionI.H:43-54). Never read: the option acted for the whole run.
//   the resistances   no default (DarcyForchheimer.C:59-60, fixedCoeff's the same). A missing one was zero.
//   coordinateSystem  a mandatory sub-dictionary (porosityModel.C:97-100, coordinateSystemNew.C:107-119)
//                     whose rotation is e1/e2, e2/e3, e3/e1, axis/direction or a typed `rotation`
//                     (axesRotation.C:160-199, coordinateSystem.C:96-122). Only e1 and e2 were read, each
//                     defaulting to an axis of the mesh.
namespace {
// The porous zone: porosityModel's cellZone, named by the selection's zoneName() or, under `all`, by the coefficients'
// `cellZone` (explicitPorositySource.C:62, cellSetOptionI.H:77-80, porosityModel.C:102-120). Under cellSet the set must
// exist too (cellSetOption.C:269-276). The reason, or "" with the zone's cells set and recorded as the selection
std::string porousZone(
    Option&                                          o,
    const FoamDict&                                  src,
    const std::string&                               polyMeshDir,
    const std::map<std::string, std::vector<label>>& zones)
{
    const std::string sm = src.wordOr("selectionMode", "");
    std::string zn;
    if (sm == "cellZone")
    {
        if (leafOf(src, "cellZones"))
        {
            return "a `cellZones` list, which OpenFOAM reads before `cellZone` and matches as patterns and groups "
                   "(cellSetOption.C:115-126); brae reads one `cellZone`";
        }
        zn = src.wordOr("cellZone", "");
    }
    else if (sm == "cellSet")
    {
        zn = src.wordOr("cellSet", "");
        if (zn.empty())
        {
            return "Entry 'cellSet' not found in dictionary; OpenFOAM reads it with no default (cellSetOption.C:109-110) "
                   "and stops";
        }
        const CellSelection set = resolveCellSelection(polyMeshDir, "cellSet", zn, zones);
        if (!set.ok)
        {
            return set.reason;
        }
    }
    else if (sm == "all")
    {
        zn = src.wordOr("cellZone", "");
    }
    else
    {
        for (const char* m : {"geometric", "points", "movingPoints", "cellType"})
        {
            if (sm == m)
            {
                return "selectionMode " + sm + "; brae carries the porous zone of `all`, `cellZone` and `cellSet` only";
            }
        }
        return "Lookup:selectionMode enumeration " + sm + " is not in enumeration: (all geometric points movingPoints "
               "cellSet cellZone cellType); OpenFOAM stops there (cellSetOption.C:362, Enum.C:158-172)";
    }
    if (zn.empty())
    {
        return "Entry 'cellZone' not found in dictionary; OpenFOAM reads it with no default (cellSetOption.C:122-123, "
               "porosityModel.C:102-106) and stops";
    }
    const auto it = zones.find(zn);
    if (it == zones.end())
    {
        return "Cannot find porous cellZone " + zn + ": the mesh has no zone of that name, and brae matches zone names "
               "exactly; OpenFOAM matches them as names, patterns and zone groups, and stops when they match none "
               "(porosityModel.C:108-120)";
    }
    o.cells = it->second;
    o.allCells = false;
    o.selectionMode = "cellZone";
    o.selectionName = zn;
    return "";
}

std::string porosityNotAsWritten(
    const FoamDict& option,
    const FoamDict& model,
    const char* first,
    const char* second)
{
    if (!option.found("selectionMode"))
    {
        return "no `selectionMode`, which OpenFOAM reads with no default (cellSetOption.C:362)";
    }
    if (option.found("timeStart") && !option.found("duration"))
    {
        return "`timeStart` without `duration`: Entry 'duration' not found in dictionary; OpenFOAM reads it with no "
               "default (cellSetOption.C:438-440) and stops";
    }
    // a negative timeStart is always on (cellSetOptionI.H:43-52)
    if (option.found("timeStart") && option.scalarOr("timeStart", -1) >= scalar(0))
    {
        return "`timeStart` and `duration`: the option acts inside that time window "
               "(cellSetOption.C:438-440), which is not ported";
    }
    vector t;
    for (const char* name : {first, second})
    {
        if (!readDimensionedVector(model, name, t))
        {
            return std::string("no `") + name + "`, which OpenFOAM reads with no default";
        }
    }
    const FoamDict* cs = model.subDict("coordinateSystem");
    if (!cs)
    {
        return "no `coordinateSystem` sub-dictionary, which the porosity model requires "
               "(porosityModel.C:97-100)";
    }
    const FoamDict* rot = cs->subDict("rotation");
    const std::string type = rot ? rot->wordOr("type", "") : cs->wordOr("rotation", "axes");
    if (type != "axes" && type != "axesRotation")
    {
        return "a coordinateSystem whose rotation is `" + type + "`; the axes form (e1, e2) is the one read";
    }
    const FoamDict& r = rot ? *rot : *cs;
    if (!r.found("e1") || !r.found("e2"))
    {
        return "a coordinateSystem whose axes are not given as `e1` and `e2` (OpenFOAM also takes e2/e3, "
               "e3/e1 and axis/direction, axesRotation.C:160-199; those are not ported)";
    }
    return std::string();
}
}   // namespace

std::string windowNotCovering(const std::string& caseDir, const FoamDict& coeffs)
{
    if (!coeffs.found("timeStart")) return "";
    if (!coeffs.found("duration"))
    {
        return "gives timeStart without duration: Entry 'duration' not found in dictionary; OpenFOAM reads it with no "
               "default (cellSetOption.C:438-440) and stops";
    }
    const scalar ts = coeffs.scalarOr("timeStart", -1);
    const scalar dur = coeffs.scalarOr("duration", 0);
    if (ts < scalar(0)) return "";   // always on (cellSetOptionI.H:43-52)
    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    const scalar start = static_cast<scalar>(resolveStartTime(caseDir, controlDict).value);
    const scalar end = controlDict.scalarOr("endTime", 0);
    if (ts <= start && ts + dur >= end) return "";
    return "acts only for t in [" + std::to_string(ts) + ", " + std::to_string(ts + dur) + "] (timeStart, duration; "
           "cellSetOptionI.H:43-52), which does not cover this run [" + std::to_string(start) + ", "
           + std::to_string(end) + "]; brae applies it at every step";
}

OptionList read(const std::string& caseDir, const PrimitiveMesh& m)
{
    (void)m;
    OptionList list;
    namespace fs = std::filesystem;
    std::string path;
    // constant/ FIRST, then system/: fv::options::createIOobject (fvOptions.C:46-84) tries the constant
    // directory and looks in system only when there is no file there. This had them the other way
    // round, which reads the wrong file on a case that carries both.
    for (const std::string& p : {caseDir + "/constant/fvOptions", caseDir + "/system/fvOptions"})
        if (fs::exists(p))
        {
            path = p;
            break;
        }
    if (path.empty()) return list;

    const FoamDict root = readDict(path);
    const std::string polyMeshDir = caseDir + "/constant/polyMesh";
    const auto zones = readCellZones(polyMeshDir);

    // the options may sit under `options { }` (fv::optionList::optionsDict, fvOptionList.C:44-50:
    // optionalSubDict). Read at the top level alone, such a file was one option named `options`.
    const FoamDict* wrapped = root.subDict("options");
    for (const auto& entry : (wrapped ? *wrapped : root).subs)
    {
        Option o;
        o.name = entry.first;
        const FoamDict& d = entry.second;
        o.type = d.wordOr("type", "");
        // a bool through Switch(token) (fvOption.C:72, bool.C:53-57): read by hand, `active none;` or `n` left the option
        // on; an integer is on unless it is 0
        o.active = d.boolOr("active", true, "fvOption '" + o.name + "' (" + o.type + ")");
        if (!o.active)
        {
            list.options.push_back(o);
            continue;
        }

        // rotorDiskSource is implemented (rotorDiskSource_cpp.cu, gated by
        // tests/rotordisk_vs_openfoam.sh against OpenFOAM's own reported drag/lift/AOA). Its parameters
        // are read by readFvOptions into RotorDiskParams, not here -- this list only decides whether the
        // envelope refuses the case, and the geometry needs a mesh this reader does not take.
        if (o.type == "rotorDisk" || o.type == "rotorDiskSource")
        {
            o.rotorDisk = true;
            list.options.push_back(o);
            continue;
        }
        // actuationDiskSource (Froude) is implemented (actuationDiskSource_cpp.cu + actuation_disk.cu,
        // gated by tests/actuationdisk_vs_openfoam.sh against the Uref and thrust OpenFOAM writes for
        // itself). Like the rotor, its parameters come from readFvOptions, which has the mesh; what is
        // refused there -- variableScaling, a Function1 Cp/Ct -- reaches the driver as an unsupported
        // entry rather than through this list.
        if (o.type == "actuationDiskSource")
        {
            o.actuationDisk = true;
            list.options.push_back(o);
            continue;
        }
        // The CONSTRAINTS. Both resolve a cell list the same way a source does and then apply
        // eqn.setValues on it; the value is what differs.
        if (o.type == "fixedTemperatureConstraint" || o.type == "scalarFixedValueConstraint")
        {
            const FoamDict* cc = d.subDict(o.type + "Coeffs");
            const FoamDict& cs = cc ? *cc : d;
            if (cs.found("timeStart"))
            {
                const std::string why = windowNotCovering(caseDir, cs);
                if (!why.empty())
                {
                    o.unsupported = o.type + ": " + why;
                    list.options.push_back(o);
                    continue;
                }
            }
            if (!cs.found("selectionMode"))
            {
                o.unsupported = o.type + ": Entry 'selectionMode' not found in dictionary; OpenFOAM reads it with no "
                                "default (cellSetOption.C:362) and stops";
                list.options.push_back(o);
                continue;
            }
            const CellSelection csel = resolveCellSelection(
                polyMeshDir, cs.wordOr("selectionMode", "all"),
                cs.wordOr("cellZone", cs.wordOr("cellSet", "")), zones);
            if (!csel.ok)
            {
                o.unsupported = o.type + ": " + csel.reason;
                list.options.push_back(o);
                continue;
            }
            recordSelection(o, cs);
            o.cells    = csel.cells;
            o.allCells = csel.all;

            if (o.type == "fixedTemperatureConstraint")
            {
                // `lookup` mode takes T from a named field per iteration; only `uniform` is implemented,
                // and the other is refused rather than run as a constant.
                const std::string mode = cs.wordOr("mode", "uniform");
                if (mode != "uniform")
                {
                    o.unsupported = "fixedTemperatureConstraint mode '" + mode + "'";
                    list.options.push_back(o);
                    continue;
                }
                o.constraint = Option::Constraint::fixedTemperature;
                o.Tuniform   = cs.scalarOr("temperature", 0.0);
            }
            else
            {
                const FoamDict* fv = cs.subDict("fieldValues");
                if (!fv)
                {
                    o.unsupported = "scalarFixedValueConstraint without fieldValues";
                    list.options.push_back(o);
                    continue;
                }
                o.constraint = Option::Constraint::scalarFixedValue;
                for (const auto& leaf : fv->leaves)
                    o.fieldValues.emplace_back(leaf.first, fv->scalarOr(leaf.first, 0.0));
            }
            list.options.push_back(o);
            continue;
        }
        // THE MANGROVES. fv::option (not cellSetOption): the cells come from each region's cellZone,
        // the coefficients from <type>Coeffs or the entry itself (fvOption.C, optionalSubDict), every one
        // read with readEntry -- a missing one is fatal in OpenFOAM and refused here, by name.
        if (o.type == "multiphaseMangrovesSource" || o.type == "multiphaseMangrovesTurbulenceModel")
        {
            const bool turb = (o.type == "multiphaseMangrovesTurbulenceModel");
            const FoamDict* cc = d.subDict(o.type + "Coeffs");
            const FoamDict& cs = cc ? *cc : d;
            // the fields it applies to: U by default for the source (UNames, or `U`), epsilon AND k for
            // the turbulence model (epsilonNames, or `epsilon`) -- an override names another field,
            // which the caller would not know to hand it
            if (!turb)
            {
                const std::vector<std::string>* un = leafOf(cs, "U");
                if (leafOf(cs, "UNames") || (un && !(un->size() == 1 && (*un)[0] == "U")))
                {
                    o.unsupported = o.type + " applied to a field other than U (UNames/U)";
                }
            }
            else if (leafOf(cs, "epsilonNames") || leafOf(cs, "epsilon"))
            {
                o.unsupported = o.type + " applied to named fields (epsilonNames/epsilon)";
            }
            const FoamDict* regions = cs.subDict("regions");
            if (o.unsupported.empty() && !regions)
            {
                o.unsupported = o.type + " without `regions`";
            }
            if (o.unsupported.empty())
            {
                // regionsDict.toc(): the regions in the order they are written
                for (const auto& r : regions->subs)
                {
                    Option::MangroveRegion mr;
                    mr.name = r.first;
                    const FoamDict& rd = r.second;
                    const std::string zone = rd.wordOr("cellZone", "");
                    const auto z = zones.find(zone);
                    if (zone.empty() || z == zones.end())
                    {
                        o.unsupported = o.type + ": region `" + mr.name + "` names cellZone `" + zone
                                      + "`, which the mesh does not have";
                        break;
                    }
                    mr.cells = z->second;
                    const std::vector<std::string> keys = turb
                        ? std::vector<std::string>{"a", "N", "Ckp", "Cep", "Cd"}
                        : std::vector<std::string>{"a", "N", "Cm", "Cd"};
                    for (const std::string& k : keys)
                    {
                        if (!leafOf(rd, k))
                        {
                            o.unsupported = o.type + ": region `" + mr.name + "` has no `" + k + "`";
                            break;
                        }
                    }
                    if (!o.unsupported.empty())
                    {
                        break;
                    }
                    mr.a = rd.scalarOr("a", 1);
                    mr.N = rd.scalarOr("N", 1);
                    mr.Cd = rd.scalarOr("Cd", 1);
                    if (turb)
                    {
                        mr.Ckp = rd.scalarOr("Ckp", 1);
                        mr.Cep = rd.scalarOr("Cep", 1);
                    }
                    else
                    {
                        mr.Cm = rd.scalarOr("Cm", 1);
                    }
                    o.mangroveRegions.push_back(mr);
                }
            }
            if (o.unsupported.empty())
            {
                o.mangroves = turb ? Option::Mangroves::turbulence : Option::Mangroves::source;
            }
            list.options.push_back(o);
            continue;
        }
        if (o.type != "explicitPorositySource")
        {
            o.unsupported = o.type.empty() ? std::string("(no type)") : o.type;
            list.options.push_back(o);
            continue;
        }

        // OpenFOAM allows the coefficients either in <type>Coeffs or inline (v2412 reads both).
        const FoamDict* c = d.subDict("explicitPorositySourceCoeffs");
        const FoamDict& src = c ? *c : d;

        const std::string pType = src.wordOr("type", "");
        if (pType == "fixedCoeff")
        {
            {
                const FoamDict* coeffs = src.subDict("fixedCoeffCoeffs");
                const std::string why = porosityNotAsWritten(src, coeffs ? *coeffs : src, "alpha", "beta");
                if (!why.empty())
                {
                    o.unsupported = "explicitPorositySource: " + why;
                    list.options.push_back(o);
                    continue;
                }
            }
            if (const std::string why = porousZone(o, src, polyMeshDir, zones); !why.empty())
            {
                o.unsupported = "explicitPorositySource: " + why;
                list.options.push_back(o);
                continue;
            }

            const FoamDict* fcc = src.subDict("fixedCoeffCoeffs");
            const FoamDict& fc  = fcc ? *fcc : src;
            vector av{0,0,0}, bv{0,0,0};
            readDimensionedVector(fc, "alpha", av);
            readDimensionedVector(fc, "beta",  bv);
            adjustNegativeResistance(av, "alpha");
            adjustNegativeResistance(bv, "beta");

            vector fe1{1,0,0}, fe2{0,1,0};
            if (const FoamDict* cs = fc.subDict("coordinateSystem"))
            {
                const FoamDict* rot = cs->subDict("rotation");
                const FoamDict& r = rot ? *rot : *cs;
                vector t;
                if (readDimensionedVector(r, "e1", t)) fe1 = t;
                if (readDimensionedVector(r, "e2", t)) fe2 = t;
            }
            o.fixedCoeff = true;
            o.alpha  = transformDiag(av, fe1, fe2);
            o.beta   = transformDiag(bv, fe1, fe2);
            o.rhoRef = fc.scalarOr("rhoRef", 1.0);
            list.options.push_back(o);
            continue;
        }
        if (pType != "DarcyForchheimer")
        {
            o.unsupported = "explicitPorositySource/" + (pType.empty() ? std::string("(no type)") : pType);
            list.options.push_back(o);
            continue;
        }

        {
            const FoamDict* coeffs = src.subDict("DarcyForchheimerCoeffs");
            const std::string why = porosityNotAsWritten(src, coeffs ? *coeffs : src, "d", "f");
            if (!why.empty())
            {
                o.unsupported = "explicitPorositySource: " + why;
                list.options.push_back(o);
                continue;
            }
        }
        if (const std::string why = porousZone(o, src, polyMeshDir, zones); !why.empty())
        {
            o.unsupported = "explicitPorositySource: " + why;
            list.options.push_back(o);
            continue;
        }

        const FoamDict* dfc = src.subDict("DarcyForchheimerCoeffs");
        const FoamDict& df = dfc ? *dfc : src;
        vector dv{0,0,0}, fv{0,0,0};
        readDimensionedVector(df, "d", dv);
        readDimensionedVector(df, "f", fv);
        // DarcyForchheimer.C:67-68 calls it on d and f too, so the same shorthand applies there.
        adjustNegativeResistance(dv, "d");
        adjustNegativeResistance(fv, "f");

        vector e1{1,0,0}, e2{0,1,0};
        if (const FoamDict* cs = df.subDict("coordinateSystem"))
        {
            const FoamDict* rot = cs->subDict("rotation");
            const FoamDict& r = rot ? *rot : *cs;
            vector t;
            if (readDimensionedVector(r, "e1", t)) e1 = t;
            if (readDimensionedVector(r, "e2", t)) e2 = t;
        }

        // calcTransformModelData: D = csys(diag(d)), F = csys(diag(0.5*f)). The 0.5 is HERE, not in the
        // resistance -- putting it in both places halves the Forchheimer term twice.
        o.D = transformDiag(dv, e1, e2);
        o.F = transformDiag(vector{0.5*fv.x, 0.5*fv.y, 0.5*fv.z}, e1, e2);
        list.options.push_back(o);
    }
    return list;
}


void addSup(
    const OptionList&             opts,
    FvVectorMatrix&               UEqn,
    const GeometricField<vector>& U,
    scalar                        nu,
    const FvGeometry&             g,
    bool                          forceDimensions,
    const std::vector<scalar>*    rhoCell,
    const std::vector<scalar>*    muCell,
    const std::vector<vector>*    UOld,
    scalar                        deltaT)
{
    // A force-dimensioned DarcyForchheimer without the per-cell fields cannot be computed -- the old
    // path took nu = 0 and no rho, which zeroes the Darcy half and under-weights the Forchheimer half
    // by the whole density, silently. Refuse by name instead.
    if (forceDimensions && !muCell)
        for (const Option& o : opts.options)
            if (o.active && o.unsupported.empty() && !o.fixedCoeff
                && o.constraint == Option::Constraint::none)
                throw std::runtime_error(
                    "fvOptions addSup: a DarcyForchheimer porosity on a force-dimensioned momentum "
                    "equation needs the per-cell rho and laminar mu (Cd = mu*D + rho*|U|*F, "
                    "DarcyForchheimerTemplates.C:53); the caller supplied neither.");

    const std::vector<scalar>& V = g.V();
    for (const Option& o : opts.options)
    {
        if (!o.active || !o.unsupported.empty()) continue;
        if (o.constraint != Option::Constraint::none) continue;   // constraints are not sources
        if (o.mangroves == Option::Mangroves::turbulence) continue;  // k and epsilon, not U
        if (o.mangroves == Option::Mangroves::source)
        {
            if (!rhoCell || !UOld || !(deltaT > scalar(0)))
            {
                throw std::runtime_error(
                    "fvOptions addSup: `" + o.name + "` (multiphaseMangrovesSource) needs the density, "
                    "U.oldTime() and the time step -- its added mass is rho*inertiaCoeff*ddt(U) "
                    "(multiphaseMangrovesSource.C:125-143) -- and the caller supplied "
                    + std::string(!rhoCell ? "no density" : !UOld ? "no old velocity" : "no time step") + ".");
            }
            // dragCoeff and inertiaCoeff: zero everywhere, then each region's cells ASSIGNED in order
            // (a later region overwrites an earlier one on a shared cell, as OpenFOAM's loops do)
            const std::size_t nC = U.internal.size();
            std::vector<scalar> drag(nC, scalar(0));
            std::vector<scalar> inertia(nC, scalar(0));
            const scalar pi = 3.14159265358979323846;   // constant::mathematical::pi, M_PI
            for (const Option::MangroveRegion& r : o.mangroveRegions)
            {
                for (const label c : r.cells)
                {
                    const vector& u = U.internal[c];
                    drag[c] = 0.5*r.Cd*r.a*r.N*std::sqrt(u.x*u.x + u.y*u.y + u.z*u.z);
                    inertia[c] = 0.25*(r.Cm + 1)*pi*r.a*r.a*r.N;
                }
            }
            // eqn += -Sp(rho*drag, U) - rho*inertia*ddt(U), then UEqn == options: the two negations
            // cancel, and -(A) - B == -(A + B) exactly, so the momentum matrix takes
            //     diag   += V*(rho*drag) + (rDeltaT*V)*(rho*inertia)
            //     source += ((rDeltaT*U0)*V)*(rho*inertia)
            // with fvm::Sp's V*coeff and EulerDdtScheme::fvmDdt's rDeltaT*V and rDeltaT*U0*V, scaled
            // after by the field the matrix is multiplied with
            const scalar rDeltaT = scalar(1)/deltaT;
            for (std::size_t c = 0; c < nC; ++c)
            {
                const scalar rd = (*rhoCell)[c]*drag[c];
                const scalar ri = (*rhoCell)[c]*inertia[c];
                const vector& u0 = (*UOld)[c];
                UEqn.diag[c] += V[c]*rd + (rDeltaT*V[c])*ri;
                UEqn.source[c].x += ((rDeltaT*u0.x)*V[c])*ri;
                UEqn.source[c].y += ((rDeltaT*u0.y)*V[c])*ri;
                UEqn.source[c].z += ((rDeltaT*u0.z)*V[c])*ri;
            }
            continue;
        }

        // fixedCoeff's rho is the dict's rhoRef on a force-dimensioned equation and 1 otherwise -- it is
        // NOT the local density, which is easy to assume and wrong (fixedCoeff.C:202-207).
        const scalar fcRho = forceDimensions ? o.rhoRef : scalar(1.0);

        const std::size_t n = o.allCells ? U.internal.size() : o.cells.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const label c = o.allCells ? static_cast<label>(i) : o.cells[i];
            const vector& u = U.internal[c];
            const scalar magU = std::sqrt(u.x*u.x + u.y*u.y + u.z*u.z);

            // Cd, by model. fixedCoeff: rho*(alpha + beta*|U|). DarcyForchheimer: mu*D + (rho*magU)*F,
            // with mu = nu and rho = 1 for a kinematic equation. Everything below -- the isotropic split,
            // the diagonal, the sign of the source -- is fixedCoeff.C:apply and is shared by both.
            scalar cd[9];
            if (o.fixedCoeff)
            {
                const scalar* al = &o.alpha.xx;
                const scalar* be = &o.beta.xx;
                for (int k = 0; k < 9; ++k) cd[k] = fcRho * (al[k] + magU * be[k]);
            }
            else
            {
                const scalar* dd = &o.D.xx;
                const scalar* ff = &o.F.xx;
                // Cd = mu*D + (rho*|U|)*F (DarcyForchheimerTemplates.C:53). Incompressibly mu is the
                // kinematic nu and rho is geometricOneField, which the null defaults reproduce.
                const scalar muc  = muCell  ? (*muCell)[c]  : nu;
                const scalar rhoc = rhoCell ? (*rhoCell)[c] : scalar(1);
                for (int k = 0; k < 9; ++k) cd[k] = muc * dd[k] + rhoc * magU * ff[k];
            }
            const scalar isoCd = cd[0] + cd[4] + cd[8];

            UEqn.diag[c] += V[c]*isoCd;
            // (Cd - I*isoCd) & U : the OFF-isotropic part, moved to the source. The diagonal keeps the
            // isotropic part implicit, which is what makes a large Darcy coefficient stable.
            const scalar a[9] = { cd[0]-isoCd, cd[1], cd[2],
                                  cd[3], cd[4]-isoCd, cd[5],
                                  cd[6], cd[7], cd[8]-isoCd };
            UEqn.source[c].x -= V[c]*(a[0]*u.x + a[1]*u.y + a[2]*u.z);
            UEqn.source[c].y -= V[c]*(a[3]*u.x + a[4]*u.y + a[5]*u.z);
            UEqn.source[c].z -= V[c]*(a[6]*u.x + a[7]*u.y + a[8]*u.z);
        }
    }
}

void addSup(
    const OptionList&           opts,
    FvScalarMatrix&             eqn,
    const std::string&          field,
    const std::vector<vector>&  U,
    const FvGeometry&           g,
    const std::vector<scalar>*  rhoCell)
{
    const std::vector<scalar>& V = g.V();
    for (const Option& o : opts.options)
    {
        if (!o.active || !o.unsupported.empty() || o.mangroves != Option::Mangroves::turbulence)
        {
            continue;
        }
        const bool eps = (field == "epsilon");
        if (!eps && field != "k")
        {
            continue;   // fieldNames_ is epsilon and k (the read refuses any other)
        }
        // kCoeff = Ckp*Cd*a*N*|U|, epsilonCoeff = Cep*Cd*a*N*|U|, zero outside the regions
        std::vector<scalar> coeff(U.size(), scalar(0));
        for (const Option::MangroveRegion& r : o.mangroveRegions)
        {
            const scalar Cx = eps ? r.Cep : r.Ckp;
            for (const label c : r.cells)
            {
                const vector& u = U[c];
                coeff[c] = Cx*r.Cd*r.a*r.N*std::sqrt(u.x*u.x + u.y*u.y + u.z*u.z);
            }
        }
        // eqn += -Sp(coeff, field): on the right of the equation, so the matrix takes +V*coeff.
        //
        // ...and -Sp(rho*coeff, field) on the DENSITY-WEIGHTED lineage. `fvOptions(alpha, rho, k_)`
        // with alpha one dispatches to addSup(rho, eqn) (fvOptionListTemplates.C:283-289), and that
        // overload is `-fvm::Sp(rho*kCoeff(U), eqn.psi())` (multiphaseMangrovesTurbulenceModel.C:
        // 185-210): the product is formed as a FIELD and fvm::Sp then multiplies by V, so the matrix
        // takes V*(rho*coeff) -- not (V*rho)*coeff, which rounds differently. Two loops rather than a
        // branch inside one, so the uniform lineage keeps the expression it always had.
        if (rhoCell)
        {
            for (std::size_t c = 0; c < coeff.size(); ++c)
            {
                eqn.diag[c] += V[c]*((*rhoCell)[c]*coeff[c]);
            }
        }
        else
        {
            for (std::size_t c = 0; c < coeff.size(); ++c)
            {
                eqn.diag[c] += V[c]*coeff[c];
            }
        }
    }
}

void constrain(
    const OptionList&           opts,
    FvScalarMatrix&             eqn,
    std::vector<scalar>&        psi,
    const std::string&          field,
    const PrimitiveMesh&        m,
    const std::vector<FvPatch>& patches,
    scalar                    (*heOfPT)(scalar, scalar),
    const std::vector<scalar>*  pCell)
{
    for (const Option& o : opts.options)
    {
        if (!o.active || !o.unsupported.empty()) continue;
        if (o.constraint == Option::Constraint::none) continue;

        std::vector<label>  cells;
        std::vector<scalar> vals;

        if (o.constraint == Option::Constraint::fixedTemperature)
        {
            // The energy equation only. OpenFOAM sets he(p, Tuniform), NOT the temperature: putting a
            // temperature where an energy belongs is a 400x error that still converges.
            if (field != "e" && field != "h") continue;
            if (!heOfPT || !pCell || static_cast<label>(pCell->size()) != m.nCells())
                throw std::runtime_error(
                    "fvOptions: a fixedTemperatureConstraint is active but no he(p, T) conversion and "
                    "cell pressure were supplied. OpenFOAM constrains the energy equation to "
                    "he(p, Tuniform) at each cell's pressure; refusing rather than constraining it to a "
                    "temperature.");
            cells = o.allCells ? std::vector<label>() : o.cells;
            if (o.allCells) { cells.resize(m.nCells()); for (label c = 0; c < m.nCells(); ++c) cells[c] = c; }
            vals.resize(cells.size());
            for (std::size_t i = 0; i < cells.size(); ++i)
                vals[i] = heOfPT((*pCell)[static_cast<std::size_t>(cells[i])], o.Tuniform);
        }
        else
        {
            scalar v = 0.0;
            bool   found = false;
            for (const auto& fv : o.fieldValues)
                if (fv.first == field) { v = fv.second; found = true; }
            if (!found) continue;
            cells = o.allCells ? std::vector<label>() : o.cells;
            if (o.allCells) { cells.resize(m.nCells()); for (label c = 0; c < m.nCells(); ++c) cells[c] = c; }
            vals.assign(cells.size(), v);
        }

        if (!cells.empty()) setValues(eqn, psi, m, patches, cells, vals);
    }
}

} // namespace fvOptions
} // namespace cpu
} // namespace brae
