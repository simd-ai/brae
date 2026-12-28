#pragma once
// brae::FvOptions, OpenFOAM fvOptions framework (system/fvOptions or constant/fvOptions).
//
// Mirrors fv::options::New(mesh): if the file is present its option list is read, otherwise the list is EMPTY and
// every equation hook is a no-op, bit-identical to a case with no fvOptions (OF's "No finite volume options
// present"). The solver calls the hooks UNCONDITIONALLY (== fvOptions(U), fvOptions.constrain, fvOptions.correct,
// + fvOptions(k|epsilon)) exactly like UEqn.H / kEpsilon.C; emptiness is handled here, not at the call sites.
//
// Implemented sources (the generic, dict-groundable ones):
//   vectorSemiImplicitSource / scalarSemiImplicitSource, explicit Su [+ implicit Sp] on a cell selection,
//   volumeMode {specific|absolute} (OF: SuValue = Su/VDash, SpValue = Sp/VDash, VDash = absolute? V_selection : 1;
//   eqn += Su*V[cell] + fvm::SuSp(Sp,psi)). selectionMode {all|cellZone}.
//
// The per-cell explicit/implicit contributions are precomputed on the host (steady -> constant) and the solver
// adds them with deviceAxpy; no new device kernel is needed.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "cell_selection.cuh"   // OF cellSetOption: all|cellZone|cellSet resolved in ONE place
#include "rotor_disk.cuh"
#include "time_dict_writer.cuh"   // writeDictFile: meanVelocityForce's uniform/<name>Properties
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// A Function1 entry's leading token is either the function's NAME or, in OF's bare shorthand, the value
// itself. Telling those apart is all that separates `Cp 0.386;` from `Cp table (...)`.
inline bool isFoamScalarToken(const std::string& t)
{
    try
    {
        std::size_t n = 0;
        (void)std::stod(t, &n);
        return n == t.size();
    }
    catch (...) { return false; }
}

struct FvOptionsData
{
    // momentum (vectorSemiImplicitSource on field "U"): Su*V/VDash, and Sp*V/VDash as fvm::SuSp takes it
    // (fvmSup.C:268-270): a positive Sp into the diagonal, a negative one times the current U into the source
    bool                hasMomentum = false;
    std::vector<scalar> momSu[3];        // per cell, += into relaxSrc[comp]  (0 outside selection)
    std::vector<scalar> momSp;           // per cell, -= into momentum diagonal (0 outside selection / no Sp)
    std::vector<scalar> momSpLagged;     // per cell, times the current U += into relaxSrc[comp]
    // scalar sources (scalarSemiImplicitSource), keyed by field name (k, epsilon, omega, ...).
    std::map<std::string, std::vector<scalar>> scaSu, scaSp;
    // explicitPorositySource (DarcyForchheimer): a per-iteration momentum resistance on a cellZone. NOT precomputable
    // (the Forchheimer term depends on |U|), so we store the zone cells + the adjusted d/f coefficients and the
    // solver evaluates the resistance each iteration. Diagonal D/F only (identity coordinateSystem, simpleCar).
    bool                porActive = false;
    std::vector<label>  porCells;
    vector              porD{0,0,0}, porF{0,0,0};   // adjusted Darcy d [1/m^2] + Forchheimer f [1/m]
    // porosityModels::fixedCoeff -- a SECOND model, not a variant. alpha [1/s], beta [1/m], both passed
    // through adjustNegativeResistance, then diag(alpha)/diag(beta) rotated into the coordinateSystem's
    // frame (fixedCoeff.C calcTransformModelData). Row-major 3x3.
    bool                porFixed = false;
    scalar              porAlphaT[9] = {0,0,0,0,0,0,0,0,0};
    scalar              porBetaT[9]  = {0,0,0,0,0,0,0,0,0};
    scalar              porRhoRef = 1.0;
    std::string         porName;                    // its source's name
    // meanVelocityForce: a uniform body force adjusted each iter to drive the mean velocity to Ubar (channel flow).
    bool                mvfActive = false;
    vector              mvfUbar{0,0,0};
    scalar              mvfRelax = 1.0;
    std::vector<label>  mvfCells;                   // empty => all cells (selectionMode all)
    std::string         mvfName;                    // the source's name: its state file is <time>/uniform/<name>Properties
    scalar              mvfGradP0 = 0;              // gradient read from the start's state file (the driver sets it)
    // limitVelocity (fvConstraint): clamp |U| <= max on a selection, post-solve (aero/atmospheric stabiliser).
    bool                limUActive = false;
    scalar              limUMax = 0;
    std::vector<label>  limUCells;                  // empty => all cells
    // fixedTemperatureConstraint (fvConstraint, mode uniform): pin T on a cell selection by CONSTRAINING the
    // energy matrix -- OF does `eqn.setValues(cells_, thermo.he(thermo.p(), Tuni, cells_))`, i.e. the same
    // matrix manipulation the epsilon wall function uses (zero the row's off-diagonals, force the value).
    // Clamping he after the solve instead would be a different operator: the neighbours' rows would still
    // carry the unconstrained coupling.
    // scalarFixedValueConstraint: OF FixedValueConstraint reads a `fieldValues` sub-dict, one entry per
    // field name (FixedValueConstraint.C read()), and constrains each with eqn.setValues.
    std::map<std::string, scalar> fixScaVals;   // field name -> fixed value
    std::vector<label>            fixScaCells;

    bool                fixTActive = false;
    scalar              fixTTemp = 0;               // `temperature` [K]; converted to he by the solver's thermo
    std::vector<label>  fixTCells;

    // limitTemperature (fvConstraint): clamp T into [Tmin, Tmax] on a selection, applied through the ENERGY
    // variable. OF's limitTemperature::correct(he) converts the two temperature limits to he limits with the
    // case's own thermo (heMin = thermo.he(p, Tmin, cells)) and clamps he, NOT T -- he is what the equation
    // solved, so clamping T and converting back would leave he and T inconsistent for the rest of the
    // iteration. It then clamps the he BOUNDARY too on every patch that does not fix a value, but only when
    // the selection is the whole mesh (limitTemperature.C: `if (!cellSetOption::useSubMesh())`).
    bool                limTActive = false;
    scalar              limTMin = 0, limTMax = 0;
    std::vector<label>  limTCells;                  // empty => all cells
    bool                limTAllCells = false;       // selectionMode all -> also clamp the he boundary
    // velocityDampingConstraint (fvConstraint): implicit diagonal sink diag += C*V^(2/3)*(|U|-UMax) where |U|>UMax.
    bool                vdcActive = false;
    scalar              vdcUMax = 0, vdcC = 1;
    bool                vdcAll = false;             // selectionMode all
    std::vector<label>  vdcCells;                   // selectionMode cellZone: the zones' cells (may be empty on a part)
    // actuationDiskSource (Froude): wind-turbine/propeller momentum source over a disk cellZone, the thrust computed
    // each iter from the upstream-monitored velocity. T = 2*rho*A*(Uref.diskDir)^2*a*(1-a), a = 1 - Cp/Ct.
    // actuationDiskSource: a LIST. A wind farm is several turbines (simpleFoam/turbineSiting ships two),
    // and each is fully independent -- its own monitor cells, its own Uref, its own thrust, its own disk
    // cells. Their momentum sinks simply superpose. brae kept only the first and refused the rest, so a
    // two-turbine case could not run at all.
    //
    // The masks MUST be per disk. Sharing one mask would apply every turbine's thrust to the union of
    // their cells -- a plausible-looking wrong wind field, which is the failure mode this codebase
    // refuses on principle.
    struct ActuationDisk
    {
        vector             diskDir{1,0,0};
        scalar             area = 0, a = 0;       // diskArea, induction a = 1 - Cp/Ct
        std::vector<label> diskCells, monitorCells;
    };
    bool                       adActive = false;
    std::vector<ActuationDisk> adDisks;
    RotorDiskParams     rotor;                      // rotorDiskSource (BEM); geometry built later from the mesh
    std::string         rotorName;                  // its source's name
    int  count = 0;                      // number of options read (0 => no file / empty => all hooks no-op)
    // OF fv::cellSetOption's TIME WINDOW: a source is active only while
    //     timeStart <= t <= timeStart + duration
    // and unconditionally when `timeStart` is absent (OF's default timeStart_ = -1, see
    // cellSetOption::inTimeLimits). The STEADY solver has no time and ignores these; a TRANSIENT driver
    // cannot, because applying a windowed source outside its window is wrong physics that still
    // converges. Recorded per source so the driver can decide.
    struct TimeWindow { std::string name; scalar start = -1; scalar duration = 0; };
    std::vector<TimeWindow> windows;   // only sources that actually SET timeStart
    // Sources whose NAME brae recognizes but that it CANNOT apply here (unsupported selectionMode cellSet, a
    // parsed-but-unapplied scalarSemiImplicitSource, or an unknown type). Recorded instead of silently dropped;
    // the single-GPU driver throws on a non-empty list so a valid-looking case never runs with wrong physics. The
    // parallel path (readFvOptions is shared) ignores this field, so its behaviour is unchanged.
    std::vector<std::string> unsupported;
    // the `radiation` sources (fv::radiation, radiation.C:48-88), by name, when the caller takes them (readFvOptions'
    // takeRadiation): rhoSimpleFoam's driver runs the model of constant/radiationProperties on its energy. Every other
    // caller leaves them in `unsupported`, as before. They do not count in `count`: the model is not one of these sources
    std::vector<std::string> radiation;
    bool empty() const { return count == 0; }
};

namespace fvoptions_detail {

// Pull the (Su, Sp) numbers from an injectionRateSuSp field entry: vector form "U ((sx sy sz) sp)" -> [sx,sy,sz,sp];
// scalar form "k (su sp)" -> [su,sp]. FoamDict::scalarListOr already extracts all numeric tokens in order.
inline std::vector<scalar> suSpNumbers(const FoamDict& inj, const std::string& field)
{
    return inj.scalarListOr(field, {});
}

// CONTROL BRAE_CONTROL_FVOPTIONS_SP_IMPLICIT=1 (see the momentum source below)
inline bool spImplicit()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_SP_IMPLICIT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_SP_IMPLICIT INJECTED: a momentum Sp goes into the diagonal at "
                        "either sign, unscaled; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// Resolve an option's coeffs dict: OF accepts the option dict itself OR a nested "<type>Coeffs" sub-dict.
inline const FoamDict& coeffsOf(const FoamDict& opt, const std::string& type)
{
    if (const FoamDict* c = opt.subDict(type + "Coeffs")) return *c;
    return opt;
}

// a cellSetOption's time window, read from its coefficients (cellSetOption.C:436-440): timeStart if present, then duration
// with no default. radiation is an fv::option and has none. The refusal, or "" with `ts` < 0 for no window
inline std::string windowOf(const std::string& name, const std::string& type, const FoamDict& co, scalar& ts, scalar& dur)
{
    ts = -1;
    dur = 0;
    if (type == "radiation" || !co.found("timeStart")) return "";
    if (!co.found("duration"))
    {
        return "source '" + name + "' (" + type + ") gives timeStart without duration: Entry 'duration' not found in "
               "dictionary; OpenFOAM reads it with no default (cellSetOption.C:438-440) and stops";
    }
    ts = co.scalarOr("timeStart", -1);
    dur = co.scalarOr("duration", 0);
    return "";
}

// fvOption.C:72 reads `active` with getOrDefault<bool>: Switch's words or an integer, on unless it is 0 (bool.C:53-57,
// Switch.C:223-242); anything else stops OpenFOAM, and brae stops with its words and the source's name (FoamDict::boolOr)
inline bool isActive(const std::string& name, const std::string& type, const FoamDict& opt)
{
    return opt.boolOr("active", true, "source '" + name + "' (" + type + ")");
}

// cellSetOption reads selectionMode with Enum::get, no default (cellSetOption.C:362): "" when the source gives none
inline std::string selectionModeOf(const FoamDict& co, const FoamDict& opt)
{
    return co.wordOr("selectionMode", opt.wordOr("selectionMode", ""));
}

inline std::string noSelectionMode(const std::string& name, const std::string& type)
{
    return "source '" + name + "' (" + type + "): Entry 'selectionMode' not found in dictionary; OpenFOAM reads it with "
           "no default (cellSetOption.C:362) and stops";
}

// a selectionMode none of cellSetOption's seven names (cellSetOption.C:49-59): Enum::get stops OpenFOAM there
// (cellSetOption.C:362, Enum.C:158-172), in these words. "" for one of the seven
inline std::string modeUnknown(const std::string& name, const std::string& type, const std::string& mode)
{
    for (const char* m : {"all", "geometric", "points", "movingPoints", "cellSet", "cellZone", "cellType"})
        if (mode == m) return "";
    return "source '" + name + "' (" + type + "): Lookup:selectionMode enumeration " + mode + " is not in enumeration: "
           "(all geometric points movingPoints cellSet cellZone cellType); OpenFOAM stops there (cellSetOption.C:362, "
           "Enum.C:158-172)";
}

inline std::string modeNotTaken(const std::string& name, const std::string& type, const std::string& mode,
                                const std::string& taken)
{
    const std::string unknown = modeUnknown(name, type, mode);
    if (!unknown.empty()) return unknown;
    return "source '" + name + "' (" + type + ") selects its cells by `selectionMode " + mode + "`; brae applies it on "
           + taken + " only";
}

// selectionMode cellZone as brae reads it: the one zone `cellZone` names, matched by its exact name. OpenFOAM reads a
// `cellZones` list first and matches its names as words, patterns or zone groups (cellSetOption.C:115-126, :282-297),
// and stops with "No matching cellZones" when they match none (:288-297). The refusal, or "" with `cells` set
inline std::string zoneCells(const std::string& name, const std::string& type, const FoamDict& co, const FoamDict& opt,
                             const std::map<std::string, std::vector<label>>& zones, std::vector<label>& cells)
{
    if (!co.wordListOr("cellZones", opt.wordListOr("cellZones", {})).empty())
    {
        return "source '" + name + "' (" + type + ") names its zones in a `cellZones` list, which OpenFOAM reads before "
               "`cellZone` and matches as patterns and groups (cellSetOption.C:115-126, :282-297); brae reads one "
               "`cellZone`";
    }
    const std::string zn = co.wordOr("cellZone", opt.wordOr("cellZone", ""));
    if (zn.empty())
    {
        return "source '" + name + "' (" + type + "): Entry 'cellZone' not found in dictionary; OpenFOAM reads it with "
               "no default under selectionMode cellZone (cellSetOption.C:122-123) and stops";
    }
    const auto it = zones.find(zn);
    if (it == zones.end())
    {
        return "source '" + name + "' (" + type + "): No matching cellZones: (" + zn + "): the mesh has no zone of that "
               "name, and brae matches zone names exactly; OpenFOAM matches them as names, patterns and zone groups, and "
               "stops when they match none (cellSetOption.C:282-297)";
    }
    cells = it->second;
    return "";
}

// A semi-implicit source's field entries: OpenFOAM takes `<field> (Su Sp)` or a dictionary of `explicit`/`implicit`
// Function1s (SemiImplicitSource.C:91-180); brae reads the tuple alone, four numbers for the vector source's U
inline std::string semiFieldsNotTaken(const std::string& name, const std::string& type, const FoamDict& inj)
{
    if (!inj.subs.empty())
    {
        const std::string& f = inj.subs.front().first;
        return "source '" + name + "' (" + type + ") writes its entry for " + f + " as a dictionary (explicit and "
               "implicit Function1s, SemiImplicitSource.C:91-166); brae reads the `" + f + " (Su Sp)` tuple form only";
    }
    if (type == "vectorSemiImplicitSource" && inj.found("U") && inj.scalarListOr("U", {}).size() != 4)
    {
        return "source '" + name + "' (" + type + ") gives " + std::to_string(inj.scalarListOr("U", {}).size())
               + " numbers for U; brae reads the `U ((Sx Sy Sz) Sp)` tuple form only";
    }
    return "";
}

// what of a semi-implicit source a dictionary alone tells: its field entries and its selection's mode
inline std::string semiDictNotTaken(const std::string& name, const std::string& type, const FoamDict& co,
                                    const FoamDict& opt)
{
    const std::string sm = selectionModeOf(co, opt);
    if (sm.empty())
    {
        return noSelectionMode(name, type);
    }
    if (sm != "all" && sm != "cellZone")
    {
        return modeNotTaken(name, type, sm, "`all` and a `cellZone`");
    }
    if (sm == "cellZone" && !co.wordListOr("cellZones", opt.wordListOr("cellZones", {})).empty())
    {
        std::vector<label> none;
        return zoneCells(name, type, co, opt, {}, none);
    }
    for (const char* key : {"injectionRateSuSp", "sources"})
    {
        const FoamDict* inj = co.subDict(key);
        if (!inj) inj = opt.subDict(key);
        if (inj)
        {
            return semiFieldsNotTaken(name, type, *inj);
        }
    }
    return "";
}

} // namespace fvoptions_detail

// Read fvOptions for a case. `zones` = cellZone name -> cells (readCellZones). `V` = cell volumes. Absent file -> empty.
// Dict-only PRE-FLIGHT: the source types, their time windows, and whether a semi-implicit source has any
// numbers to read -- all without a mesh. readFvOptions needs cell volumes and so can only run once the
// polyMesh is in, which is far too late to refuse a case: the driver should stop before paying for the
// mesh, and a guard fixture without one should still see the refusal it is testing for.
struct FvOptionsPreflight
{
    bool present = false;
    std::vector<std::string> unsupported;
    std::vector<FvOptionsData::TimeWindow> windows;
};

inline FvOptionsPreflight preflightFvOptions(const std::string& caseDir)
{
    FvOptionsPreflight pf;
    std::string path = caseDir + "/system/fvOptions";
    {
        std::ifstream f(path);
        if (!f.good())
        {
            path = caseDir + "/constant/fvOptions";
            std::ifstream g(path);
            if (!g.good()) return pf;
        }
    }
    pf.present = true;
    const FoamDict d = readDict(path);
    for (const auto& s : d.subs)
    {
        const FoamDict& opt = s.second;
        const std::string type = opt.wordOr("type", "");
        if (!fvoptions_detail::isActive(s.first, type, opt)) continue;
        static const char* supported[] = {
            "vectorSemiImplicitSource", "explicitPorositySource", "meanVelocityForce", "limitVelocity",
            "actuationDiskSource", "rotorDisk", "rotorDiskSource", "velocityDampingConstraint",
            "limitTemperature", "fixedTemperatureConstraint", "scalarFixedValueConstraint" };
        bool ok = false;
        for (const char* t : supported) if (type == t) { ok = true; break; }
        if (!ok)
        {
            pf.unsupported.push_back("source '" + s.first + "' has unsupported type '" + type + "'");
            continue;
        }
        const FoamDict& co = fvoptions_detail::coeffsOf(opt, type);
        {
            const std::string sm = fvoptions_detail::selectionModeOf(co, opt);
            const std::string unknown = sm.empty() ? "" : fvoptions_detail::modeUnknown(s.first, type, sm);
            if (!unknown.empty())
            {
                pf.unsupported.push_back(unknown);
                continue;
            }
        }
        if (type == "vectorSemiImplicitSource"
            && !co.subDict("injectionRateSuSp") && !opt.subDict("injectionRateSuSp")
            && !co.subDict("sources")           && !opt.subDict("sources"))
            pf.unsupported.push_back(
                "source '" + s.first + "' (" + type + ") has neither a `sources` nor an "
                "`injectionRateSuSp` sub-dictionary, so brae found nothing to apply");
        else if (type == "vectorSemiImplicitSource")
        {
            const std::string why = fvoptions_detail::semiDictNotTaken(s.first, type, co, opt);
            if (!why.empty()) pf.unsupported.push_back(why);
        }
        scalar ts, dur;
        const std::string why = fvoptions_detail::windowOf(s.first, type, co, ts, dur);
        if (!why.empty()) pf.unsupported.push_back(why);
        else if (ts >= scalar(0)) pf.windows.push_back({s.first, ts, dur});
    }
    return pf;
}


// a windowed source acts only inside its window, steady iterations included (cellSetOptionI.H:43-52), and the steady drivers
// apply it on every iteration: a window not covering [startTime, endTime] is refused, pimpleFoam's rule (gpuPimpleFoam.cu:197)
inline std::vector<std::string> steadyWindowsNotCovering(const FvOptionsData& fo, scalar startTime, scalar endTime)
{
    std::vector<std::string> out;
    for (const auto& w : fo.windows)
        if (w.start > startTime || w.start + w.duration < endTime)
            out.push_back("source '" + w.name + "' acts only for t in [" + std::to_string(w.start) + ", "
                          + std::to_string(w.start + w.duration) + "] (timeStart, duration; cellSetOptionI.H:43-52), the "
                          "steady iterations included, which does not cover this run [" + std::to_string(startTime) + ", "
                          + std::to_string(endTime) + "]; this driver applies it on every iteration");
    return out;
}

inline void refuseSteadyTimeWindows(const FvOptionsData& fo, const std::string& solver, scalar startTime, scalar endTime)
{
    const std::vector<std::string> why = steadyWindowsNotCovering(fo, startTime, endTime);
    if (why.empty()) return;
    std::string msg = "brae: " + solver + ": fvOptions this steady driver cannot apply:";
    for (const auto& w : why) msg += "\n  - " + w;
    throw std::runtime_error(msg);
}

// a rotorDisk read on a driver that hands none to its solver (setRotorDisk is gpuSimpleFoam's and gpuPimpleFoam's);
// OpenFOAM adds it to UEqn (rotorDiskSource::addSup). The refusal, or ""
inline std::string rotorDiskNotApplied(const FvOptionsData& fo, const std::string& driver)
{
    if (!fo.rotor.active) return "";
    return "source '" + fo.rotorName + "' (rotorDisk): " + driver + " does not apply a rotorDisk (only the simpleFoam and "
           "pimpleFoam drivers hand one to their solver); OpenFOAM adds its force to the momentum equation";
}

// a DarcyForchheimer porosity on a driver whose momentum equation is in force units: OpenFOAM builds
// Cd = mu*D + (rho*|U|)*F from the per-cell laminar mu and density (DarcyForchheimer.C:195-209,
// DarcyForchheimerTemplates.C:52-53), and the device kernel takes the kinematic nu and rho 1. The refusal, or ""
inline std::string darcyForchheimerNotApplied(const FvOptionsData& fo, const std::string& driver)
{
    if (!fo.porActive || fo.porFixed) return "";
    return "source '" + fo.porName + "' (explicitPorositySource, DarcyForchheimer): OpenFOAM builds Cd = mu*D + rho*|U|*F "
           "from the per-cell laminar viscosity and density (DarcyForchheimerTemplates.C:52-53); " + driver + "'s device "
           "kernel takes the kinematic viscosity and density 1. BRAE_RHOSIMPLEFOAM_MIRROR=1 applies it as OpenFOAM does";
}

inline FvOptionsData readFvOptions(
    const std::string& caseDir,
    const std::map<std::string, std::vector<label>>& zonesIn,
    const std::vector<scalar>& V,
    label nCells,
    const std::vector<vector>& cellCentres = {},
    bool takeRadiation = false)
{
    FvOptionsData fo;
    // Local copy: a cellSet resolved below is adopted into this map under its own name, so every
    // source branch can look it up exactly as it looks up a cellZone -- one lookup path, both modes.
    std::map<std::string, std::vector<label>> zones = zonesIn;
    const std::string polyMeshDir = caseDir + "/constant/polyMesh";
    std::string path = caseDir + "/system/fvOptions";
    {
        std::ifstream f(path);
        if (!f.good())
        {
            path = caseDir + "/constant/fvOptions";
            std::ifstream g(path);
            if (!g.good()) return fo;
        }
    }
    const FoamDict d = readDict(path);

    auto ensure = [&](std::vector<scalar>& v) { if (v.empty()) v.assign(nCells, 0.0); };

    // OF porosityModel::adjustNegativeResistance: a negative component -> val*(-maxComponent) (strong resistance).
    auto adjustNeg = [](vector v) -> vector
    {
        const scalar mx = std::max(v.x, std::max(v.y, v.z));
        scalar* c = &v.x;
        for (int i = 0; i < 3; ++i)
            if (c[i] < 0) c[i] *= -mx;
        return v;
    };
    for (const auto& s : d.subs)
    {
        const FoamDict& opt = s.second;
        const std::string type = opt.wordOr("type", "");
        const bool isVec = (type == "vectorSemiImplicitSource");
        const bool isSca = (type == "scalarSemiImplicitSource");
        const bool isPor = (type == "explicitPorositySource");
        const bool isMvf = (type == "meanVelocityForce");
        const bool isLim = (type == "limitVelocity");
        const bool isAd  = (type == "actuationDiskSource");
        const bool isRot = (type == "rotorDisk" || type == "rotorDiskSource");
        const bool isVdc = (type == "velocityDampingConstraint");
        const bool isLimT = (type == "limitTemperature");
        const bool isFixT = (type == "fixedTemperatureConstraint");
        const bool isFixS = (type == "scalarFixedValueConstraint");
        if (!fvoptions_detail::isActive(s.first, type, opt)) continue;   // inactive -> skip (OF)
        if (type == "radiation" && takeRadiation)
        {
            fo.radiation.push_back(s.first);
            continue;
        }
        if (!isVec && !isSca && !isPor && !isMvf && !isLim && !isAd && !isRot && !isVdc && !isLimT && !isFixT && !isFixS)
        {
            fo.unsupported.push_back("source '" + s.first + "' has unsupported type '" + type + "'");
            continue;
        }
        const FoamDict& co = fvoptions_detail::coeffsOf(opt, type);
        {   // the time window, if this source sets one (a negative timeStart is always on, cellSetOptionI.H:43-52)
            scalar ts, dur;
            const std::string why = fvoptions_detail::windowOf(s.first, type, co, ts, dur);
            if (!why.empty())
            {
                fo.unsupported.push_back(why);
                continue;
            }
            if (ts >= scalar(0)) fo.windows.push_back({s.first, ts, dur});
        }
        {   // a selectionMode cellSetOption has no name for stops OpenFOAM in Enum::get (cellSetOption.C:362)
            const std::string sm = fvoptions_detail::selectionModeOf(co, opt);
            const std::string unknown = sm.empty() ? "" : fvoptions_detail::modeUnknown(s.first, type, sm);
            if (!unknown.empty())
            {
                fo.unsupported.push_back(unknown);
                continue;
            }
        }
        // selection cells by selectionMode: cellZone -> named zone; cellSet -> the same-named cellZone (topoSet usually
        // creates both, e.g. turbineSiting actuationDisk1/2); all -> whole domain. Fail loud if a named set/zone is absent.
        auto selZoneName = [&](const FoamDict& c, const FoamDict& o) -> std::string {
            const std::string sm = c.wordOr("selectionMode", o.wordOr("selectionMode", "all"));
            if (sm == "cellZone") return c.wordOr("cellZone", o.wordOr("cellZone", ""));
            if (sm == "cellSet")  return c.wordOr("cellSet",  o.wordOr("cellSet",  ""));   // mapped to the same-named cellZone
            return "";
        };
        // selectionMode cellSet: resolved through the SHARED resolver, as OF does in cellSetOption
        // (cellSetOption.H:175) rather than per source. Previously this required a same-named cellZone
        // to exist, so simpleFoam/turbineSiting -- whose actuationDiskSource[Froude] brae already
        // implements -- was refused outright for want of a file reader. Reading the set makes it work
        // for EVERY source type at once, which is why it belongs here and not in the disk branch.
        if (co.wordOr("selectionMode", opt.wordOr("selectionMode", "all")) == "cellSet")
        {
            const std::string cs = co.wordOr("cellSet", opt.wordOr("cellSet", ""));
            if (zones.find(cs) == zones.end())
            {
                const CellSelection sel = resolveCellSelection(polyMeshDir, "cellSet", cs, zones);
                if (!sel.ok)
                {
                    fo.unsupported.push_back("source '" + s.first + "' " + sel.reason);
                    continue;
                }
                zones[cs] = sel.cells;   // adopt it under its own name; every branch below reads `zones`
            }
        }

        if (isMvf)   // meanVelocityForce (channel-flow driver)
        {
            // OpenFOAM's constructor reads Ubar with get<vector> and `fields` with readEntry, neither with a default, and
            // stops unless `fields` names one field (meanVelocityForce.C:87, 94-100); cellSetOption reads selectionMode with
            // Enum::get, no default (cellSetOption.C:362), the zones from `cellZones (...)` or else `cellZone` (:115-126), and
            // stops with "No matching cellZones" when they match none in the mesh (:284-299). brae dropped the source without
            // a word when Ubar was not three numbers, and took every cell for a zone it did not find, for a cellSet and for a
            // missing selectionMode: the force then drove the mean over the whole domain (tests/test_mvf_selection.cu)
            const std::vector<scalar> ub = co.scalarListOr("Ubar", opt.scalarListOr("Ubar", {}));
            if (ub.size() != 3)
            {
                fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce) has no Ubar vector ("
                                         + std::to_string(ub.size()) + " numbers read); OpenFOAM reads it with no default "
                                         "and stops");
                continue;
            }
            const std::vector<std::string> fields = co.wordListOr("fields", opt.wordListOr("fields", {}));
            if (fields.size() != 1 || fields.front() != "U")
            {
                fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce) names " + std::to_string(fields.size())
                                         + " fields; OpenFOAM requires exactly one (it stops otherwise) and brae drives U");
                continue;
            }
            const std::string selMode = co.wordOr("selectionMode", opt.wordOr("selectionMode", ""));
            if (selMode == "cellZone" || selMode == "cellSet")
            {
                // a cellSet has been put into `zones` under its own name by the shared resolver above
                std::vector<std::string> wanted = selMode == "cellSet"
                    ? std::vector<std::string>{co.wordOr("cellSet", opt.wordOr("cellSet", ""))}
                    : co.wordListOr("cellZones", opt.wordListOr("cellZones", {}));
                if (wanted.empty())
                {
                    wanted.push_back(co.wordOr("cellZone", opt.wordOr("cellZone", "")));
                }
                std::set<label> picked;
                std::string missing;
                for (const std::string& zn : wanted)
                {
                    const auto it = zones.find(zn);
                    if (zn.empty() || it == zones.end())
                    {
                        missing += (missing.empty() ? "" : ", ") + (zn.empty() ? std::string("(none named)") : zn);
                        continue;
                    }
                    picked.insert(it->second.begin(), it->second.end());
                }
                if (!missing.empty() && picked.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce): no " + selMode + " " + missing
                                             + " in the mesh (OpenFOAM: \"No matching cellZones\", and it stops)");
                    continue;
                }
                // OpenFOAM takes the zones the names match, as words, patterns or zone groups (zones.indices, cellSetOption.C:
                // 287), and passes over a name that matches none; brae matches names exactly, so it cannot tell such a name
                // from a pattern or a group whose cells it would leave out
                if (!missing.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce): " + selMode + " " + missing
                                             + " is not a zone in the mesh, and brae does not match zone names as patterns "
                                             "or groups as OpenFOAM does");
                    continue;
                }
                // an empty selection is not the whole mesh: OpenFOAM divides by its zero volume (meanVelocityForce.C:140)
                if (picked.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce): its " + selMode
                                             + " selects no cells (OpenFOAM: \"No cells selected!\", then a zero volume)");
                    continue;
                }
                fo.mvfCells.assign(picked.begin(), picked.end());
            }
            else if (selMode != "all")
            {
                fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce) selects its cells by `selectionMode "
                                         + (selMode.empty() ? std::string("(none: OpenFOAM requires one)") : selMode)
                                         + "`; brae implements all, cellZone and cellSet");
                continue;
            }   // all: empty mvfCells -> whole domain
            fo.mvfUbar = vector{ub[0], ub[1], ub[2]};
            fo.mvfRelax = co.scalarOr("relaxation", opt.scalarOr("relaxation", 1.0));
            fo.mvfName = s.first;
            fo.mvfActive = true;
            ++fo.count;
            continue;
        }
        if (isFixS)   // scalarFixedValueConstraint
        {
            const std::string selMode = fvoptions_detail::selectionModeOf(co, opt);
            if (selMode.empty())
            {
                fo.unsupported.push_back(fvoptions_detail::noSelectionMode(s.first, type));
                continue;
            }
            if (selMode == "cellZone")
            {
                const std::string why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, fo.fixScaCells);
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
            }
            else if (selMode == "all")
            {
                fo.fixScaCells.resize(nCells);
                for (label c = 0; c < nCells; ++c) fo.fixScaCells[c] = c;
            }
            else
            {
                fo.unsupported.push_back("scalarFixedValueConstraint '" + s.first + "': selectionMode '"
                                         + selMode + "' -- brae supports all|cellZone");
                continue;
            }
            const FoamDict* fvd = co.subDict("fieldValues");
            if (!fvd || fo.fixScaCells.empty())
            {
                fo.unsupported.push_back("scalarFixedValueConstraint '" + s.first + "': needs a fieldValues sub-dict");
                continue;
            }
            for (const auto& lv : fvd->leaves)   // OF iterates the fieldValues sub-dict entry by entry
            {
                const std::string& fn = lv.first;
                if (fn == "k" || fn == "epsilon" || fn == "omega") fo.fixScaVals[fn] = fvd->scalarOr(fn, 0.0);
                else fo.unsupported.push_back("scalarFixedValueConstraint '" + s.first + "': field '" + fn
                                              + "' -- brae constrains k|epsilon|omega here");
            }
            if (fo.fixScaVals.empty()) continue;
            ++fo.count;
            continue;
        }

        if (isFixT)   // fixedTemperatureConstraint (mode uniform)
        {
            const std::string mode = co.wordOr("mode", opt.wordOr("mode", "uniform"));
            if (mode != "uniform")
            {
                fo.unsupported.push_back("fixedTemperatureConstraint '" + s.first + "': mode '" + mode
                                         + "' -- brae supports `uniform` (lookup reads another T field)");
                continue;
            }
            fo.fixTTemp = co.scalarOr("temperature", opt.scalarOr("temperature", 0.0));
            if (!(fo.fixTTemp > 0))
            {
                fo.unsupported.push_back("fixedTemperatureConstraint '" + s.first + "': needs a positive `temperature`");
                continue;
            }
            const std::string selMode = fvoptions_detail::selectionModeOf(co, opt);
            if (selMode.empty())
            {
                fo.unsupported.push_back(fvoptions_detail::noSelectionMode(s.first, type));
                continue;
            }
            if (selMode == "cellZone")
            {
                const std::string why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, fo.fixTCells);
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
            }
            else if (selMode == "all")
            {
                fo.fixTCells.resize(nCells);
                for (label c = 0; c < nCells; ++c) fo.fixTCells[c] = c;
            }
            else
            {
                fo.unsupported.push_back("fixedTemperatureConstraint '" + s.first + "': selectionMode '"
                                         + selMode + "' -- brae supports all|cellZone");
                continue;
            }
            if (fo.fixTCells.empty()) continue;
            fo.fixTActive = true;
            ++fo.count;
            continue;
        }

        if (isLimT)   // limitTemperature (clamp T into [min, max] via the energy variable)
        {
            // OF reads them as plain `min`/`max` on the option dict (limitTemperature.C read()).
            fo.limTMin = co.scalarOr("min", opt.scalarOr("min", 0.0));
            fo.limTMax = co.scalarOr("max", opt.scalarOr("max", 0.0));
            if (!(fo.limTMax > fo.limTMin))
            {
                fo.unsupported.push_back("limitTemperature '" + s.first + "': needs max > min");
                continue;
            }
            // an empty limTCells is every cell to the drivers, so a zone not found was the whole mesh
            const std::string selMode = fvoptions_detail::selectionModeOf(co, opt);
            if (selMode.empty())
            {
                fo.unsupported.push_back(fvoptions_detail::noSelectionMode(s.first, type));
                continue;
            }
            if (selMode == "cellZone")
            {
                const std::string why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, fo.limTCells);
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
                if (fo.limTCells.empty()) continue;   // a zone with no cells limits none, as OpenFOAM's
            }
            else if (selMode != "all")
            {
                fo.unsupported.push_back("limitTemperature '" + s.first + "': selectionMode '" + selMode
                                         + "' -- brae supports all|cellZone");
                continue;
            }
            fo.limTAllCells = (selMode == "all");
            fo.limTActive = true;
            ++fo.count;
            continue;
        }

        if (isLim)   // limitVelocity (clamp |U| <= max)
        {
            fo.limUMax = co.scalarOr("max", opt.scalarOr("max", 0.0));
            if (fo.limUMax <= 0) continue;
            // an empty limUCells is every cell to the drivers, so a zone not found, a cellSet or any other mode was the
            // whole mesh
            const std::string selMode = fvoptions_detail::selectionModeOf(co, opt);
            if (selMode.empty())
            {
                fo.unsupported.push_back(fvoptions_detail::noSelectionMode(s.first, type));
                continue;
            }
            if (selMode == "cellZone")
            {
                const std::string why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, fo.limUCells);
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
                if (fo.limUCells.empty()) continue;   // a zone with no cells limits none, as OpenFOAM's
            }
            else if (selMode != "all")
            {
                fo.unsupported.push_back(fvoptions_detail::modeNotTaken(s.first, type, selMode, "`all` and a `cellZone`"));
                continue;
            }
            fo.limUActive = true;
            ++fo.count;
            continue;
        }
        if (isVdc)   // velocityDampingConstraint (implicit diag sink)
        {
            // OpenFOAM's velocityDampingConstraint::read and cellSetOption (velocityDampingConstraint.C, cellSetOption.C:362):
            // UMax is read with no default (readEntry) and so is selectionMode (Enum::get); `cellZones (...)` or `cellZone`
            // name the cells, every zone they match taken (a zone that matches none stops OpenFOAM); C defaults to 1; the
            // field is U unless UNames/U says otherwise. This took a missing or non-positive UMax as "no option" and dropped
            // it, and a missing selectionMode, an unknown one or a cellZone not in the mesh as the whole mesh.
            if (!co.found("UMax") && !opt.found("UMax"))
            {
                fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint) has no UMax; OpenFOAM reads it "
                                         "with no default and stops");
                continue;
            }
            fo.vdcUMax = co.scalarOr("UMax", opt.scalarOr("UMax", 0.0));
            fo.vdcC = co.scalarOr("C", opt.scalarOr("C", 1.0));
            const std::string field = co.wordOr("U", opt.wordOr("U", "U"));
            const std::vector<std::string> names = co.wordListOr("UNames", opt.wordListOr("UNames", {field}));
            if (names.size() != 1 || names.front() != "U")
            {
                fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint) damps fields other than U");
                continue;
            }
            const std::string selMode = co.wordOr("selectionMode", opt.wordOr("selectionMode", ""));
            if (selMode == "all")
            {
                fo.vdcAll = true;
            }
            else if (selMode == "cellZone" || selMode == "cellSet")
            {
                // cellZone: `cellZones (...)` or `cellZone` (cellSetOption.C, setSelection); cellSet: its set, which the shared
                // resolver above has put into `zones` under its own name
                std::vector<std::string> wanted = selMode == "cellSet"
                    ? std::vector<std::string>{co.wordOr("cellSet", opt.wordOr("cellSet", ""))}
                    : co.wordListOr("cellZones", opt.wordListOr("cellZones", {}));
                if (wanted.empty())
                {
                    wanted.push_back(co.wordOr("cellZone", opt.wordOr("cellZone", "")));
                }
                std::set<label> picked;
                std::string missing;
                for (const std::string& zn : wanted)
                {
                    const auto it = zones.find(zn);
                    if (zn.empty() || it == zones.end())
                    {
                        missing += (missing.empty() ? "" : ", ") + (zn.empty() ? std::string("(none named)") : zn);
                        continue;
                    }
                    picked.insert(it->second.begin(), it->second.end());
                }
                if (!missing.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint): no " + selMode + " " + missing
                                             + " in the mesh (OpenFOAM: \"No matching cellZones\", and it stops)");
                    continue;
                }
                fo.vdcCells.assign(picked.begin(), picked.end());
            }
            else
            {
                fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint) selects its cells by `selectionMode "
                                         + (selMode.empty() ? std::string("(none: OpenFOAM requires one)") : selMode)
                                         + "`; brae implements all, cellZone and cellSet");
                continue;
            }
            fo.vdcActive = true;
            ++fo.count;
            continue;
        }
        if (type == "actuationDiskSource")   // Froude actuator disk (turbine/propeller)
        {
            // OF's own keyword. variableScaling is a DIFFERENT thrust law, not a refinement of Froude,
            // so dropping the source would run the turbine site with no turbines in it and converge.
            if (co.wordOr("variant", "Froude") != "Froude")
            {
                fo.unsupported.push_back(
                    "source '" + s.first + "' is actuationDiskSource with variant '"
                    + co.wordOr("variant", "Froude") + "'; brae implements only Froude");
                continue;
            }
            FvOptionsData::ActuationDisk disk;
            const std::vector<scalar> dd = co.scalarListOr("diskDir", {});
            if (dd.size() >= 3)
            {
                vector d{dd[dd.size()-3], dd[dd.size()-2], dd[dd.size()-1]};
                const scalar m = std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z);
                if (m > 0) disk.diskDir = vector{d.x/m, d.y/m, d.z/m};
            }
            disk.area = co.scalarOr("diskArea", 0.0);
            // OF builds Cp and Ct as Function1<scalar> of mag(Uref) and evaluates them EVERY iteration, so
            // a table is a thrust curve, not a decoration. brae reads the constant form only; taking the
            // first knot of a table would run a plausible-looking turbine at the wrong operating point.
            bool curved = false;
            for (const char* key : {"Cp", "Ct"})
            {
                const std::string w = co.wordOr(key, "");
                if (w.empty() || isFoamScalarToken(w) || w == "constant" || w == "uniform") continue;
                curved = true;
                fo.unsupported.push_back(
                    "source '" + s.first + "' has actuationDiskSource " + key + " as a non-constant "
                    "Function1 ('" + w + "'); brae evaluates only `constant`/`uniform`");
            }
            if (curved) continue;
            const scalar Cp = co.scalarOr("Cp", 0.0), Ct = co.scalarOr("Ct", 0.0);
            if (disk.area <= 0 || Ct <= 0 || Cp <= 0)
            {
                fo.unsupported.push_back(
                    "source '" + s.first + "' is actuationDiskSource with diskArea/Cp/Ct missing or "
                    "non-positive; OpenFOAM itself fails on Cp,Ct <= 0");
                continue;
            }
            disk.a = 1.0 - Cp/Ct;                                        // induction (sink cancels: OF scales
                                                                         // BOTH Cp and Ct by sink_)
            {
                // a zone not found, `all` or another mode found no cells, and the disk was dropped
                const std::string sm = fvoptions_detail::selectionModeOf(co, opt);
                std::string why;
                if (sm.empty())
                {
                    why = fvoptions_detail::noSelectionMode(s.first, type);
                }
                else if (sm == "cellZone")
                {
                    why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, disk.diskCells);
                }
                else if (sm == "cellSet")
                {
                    const auto it = zones.find(selZoneName(co, opt));
                    if (it != zones.end()) disk.diskCells = it->second;
                }
                else
                {
                    why = fvoptions_detail::modeNotTaken(s.first, type, sm, "a `cellZone` and a `cellSet`");
                }
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
            }
            if (disk.diskCells.empty()) continue;
            // monitor cells: POINTS -> findCell(upstreamPoint) (closest cell centre); cellSet/cellZone -> named zone.
            const std::string mm = co.wordOr("monitorMethod", "points");
            bool pointNoCentres = false;   // a point given, and no cell centres to find its cell in (brae check)
            if (mm == "points")
            {
                std::vector<scalar> up = co.scalarListOr("upstreamPoint", {});
                if (up.size() < 3)
                {
                    const FoamDict* mc = co.subDict("monitorCoeffs");
                    if (mc) up = mc->scalarListOr("points", {});
                }
                pointNoCentres = up.size() >= 3 && cellCentres.empty();
                if (up.size() >= 3 && !cellCentres.empty())
                {
                    const vector p{up[up.size()-3], up[up.size()-2], up[up.size()-1]};
                    label best = 0;
                    scalar bd = 1e300;
                    for (label c = 0; c < (label)cellCentres.size(); ++c)
                    {
                        const vector r{cellCentres[c].x-p.x, cellCentres[c].y-p.y, cellCentres[c].z-p.z};
                        const scalar d2 = r.x*r.x+r.y*r.y+r.z*r.z;
                        if (d2 < bd) { bd = d2; best = c; }
                    }
                    disk.monitorCells = { best };
                }
            }
            else   // cellSet/cellZone monitor
            {
                const auto it = zones.find(co.wordOr("cellSet", co.wordOr("cellZone", "")));
                if (it != zones.end()) disk.monitorCells = it->second;
            }
            // with no centres to search (brae check) a given point is no refusal: the run always finds its nearest cell
            if (disk.monitorCells.empty() && !pointNoCentres)
            {
                fo.unsupported.push_back("source '" + s.first + "' (actuationDiskSource): brae found no monitor cell for "
                                         "monitorMethod " + mm + " (an upstreamPoint, or the named set or zone)");
                continue;
            }
            fo.adDisks.push_back(std::move(disk));   // every turbine, not just the first
            fo.adActive = true;
            ++fo.count;
            continue;
        }
        if (isRot)   // rotorDiskSource (Froude BEM, scoped)
        {
            constexpr scalar PI = 3.14159265358979323846;
            RotorDiskParams& rp = fo.rotor;
            auto v3 = [](const std::vector<scalar>& a, vector df) { return a.size()>=3 ? vector{a[a.size()-3],a[a.size()-2],a[a.size()-1]} : df; };
            rp.nBlades  = (int)co.scalarOr("nBlades", 0);
            rp.tipEffect = co.scalarOr("tipEffect", 1.0);
            rp.omega    = co.scalarOr("rpm", 0.0) * PI/30.0;              // rpm -> rad/s
            rp.origin   = v3(co.scalarListOr("origin", {}), vector{0,0,0});
            rp.axis     = v3(co.scalarListOr("axis", {}), vector{0,1,0});
            rp.refDir   = v3(co.scalarListOr("refDirection", {}), vector{0,0,1});
            rp.localInflow = (co.wordOr("inletFlowType", "local") == "local");
            rp.inletVel = v3(co.scalarListOr("inletVelocity", {}), vector{0,0,0});
            {
                const FoamDict* tc = co.subDict("fixedTrimCoeffs");
                rp.theta0 = (tc ? tc->scalarOr("theta0", 0.0) : co.scalarOr("theta0", 0.0)) * PI/180.0;   // deg -> rad
            }
            // Whole-token numeric filter: scalarListOr's regex would pull the "1" out of a profile name like
            // "profile1"; here we keep ONLY tokens that parse fully as a number (skips profile names + parens).
            auto wholeNums = [](const std::vector<std::string>* toks)
            {
                std::vector<scalar> v;
                if (!toks) return v;
                for (const auto& s : *toks)
                {
                    char* e = nullptr;
                    const double x = std::strtod(s.c_str(), &e);
                    if (e != s.c_str() && *e == '\0') v.push_back(x);
                }
                return v;
            };
            // blade.data: list of (profileName (radius twist chord)) -> numbers in groups of 3 (twist deg->rad)
            if (const FoamDict* bl = co.subDict("blade"))
            {
                const std::vector<scalar> bd = wholeNums(bl->find("data"));
                for (std::size_t k=0; k+2<bd.size(); k+=3)
                {
                    rp.bladeR.push_back(bd[k]);
                    rp.bladeTwist.push_back(bd[k+1]*PI/180.0);
                    rp.bladeChord.push_back(bd[k+2]);
                }
            }
            // profiles: the first profile sub-dict, data = list of (alpha Cd Cl) -> groups of 3 (alpha deg->rad). OpenFOAM
            // maps each blade section to the profile it names (profileModelList.C:79-111); brae runs every section on this one
            std::string profileWhy;
            if (const FoamDict* pf = co.subDict("profiles"))
            {
                if (pf->subs.size() > 1)
                {
                    profileWhy = "source '" + s.first + "' (" + type + ") has " + std::to_string(pf->subs.size())
                               + " profiles; OpenFOAM maps each blade section to the profile it names "
                                 "(profileModelList.C:79-111), brae runs every section on the first (`"
                               + pf->subs[0].first + "`)";
                }
                else if (!pf->subs.empty())
                {
                    const FoamDict* bl = co.subDict("blade");
                    const std::vector<std::string>* toks = bl ? bl->find("data") : nullptr;
                    for (std::size_t k = 0; toks && k < toks->size() && profileWhy.empty(); ++k)
                    {
                        std::string w;
                        for (const char c : (*toks)[k]) if (c != '(' && c != ')') w += c;
                        char* e = nullptr;
                        std::strtod(w.c_str(), &e);
                        if (!w.empty() && (e == w.c_str() || *e != '\0') && w != pf->subs[0].first)
                            profileWhy = "source '" + s.first + "' (" + type + ") blade data names profile `" + w
                                       + "`, which its profiles do not have: OpenFOAM stops (Profile " + w + " could "
                                         "not be found in profile list, profileModelList.C:95-104)";
                    }
                }
                if (!pf->subs.empty())
                {
                    const std::vector<scalar> pd = wholeNums(pf->subs[0].second.find("data"));
                    for (std::size_t k=0; k+2<pd.size(); k+=3)
                    {
                        rp.pAlpha.push_back(pd[k]*PI/180.0);
                        rp.pCd.push_back(pd[k+1]);
                        rp.pCl.push_back(pd[k+2]);
                    }
                }
            }
            {
                // it read `cellZone` whatever the mode: a cellSet, `all` or a zone not found found no cells and dropped it
                const std::string sm = fvoptions_detail::selectionModeOf(co, opt);
                std::string why;
                if (sm.empty())
                {
                    why = fvoptions_detail::noSelectionMode(s.first, type);
                }
                else if (sm == "cellZone")
                {
                    why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, rp.cells);
                }
                else if (sm == "cellSet")
                {
                    const auto it = zones.find(selZoneName(co, opt));
                    if (it != zones.end()) rp.cells = it->second;
                }
                else
                {
                    why = fvoptions_detail::modeNotTaken(s.first, type, sm, "a `cellZone` and a `cellSet`");
                }
                if (why.empty() && (rp.bladeR.empty() || rp.pAlpha.empty()))
                {
                    why = "source '" + s.first + "' (" + type + "): brae read no " + (rp.bladeR.empty() ? "blade" : "profile")
                        + " data, which OpenFOAM reads with no default";
                }
                if (why.empty()) why = profileWhy;
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
            }
            if (rp.cells.empty()) continue;
            if (rp.active) fo.unsupported.push_back("source '" + s.first + "': a 2nd rotorDisk -- brae keeps only one");
            rp.active = true;
            if (fo.rotorName.empty()) fo.rotorName = s.first;
            ++fo.count;
            continue;
        }

        if (isPor)   // explicitPorositySource (DarcyForchheimer)
        {
            // the zone: porosityModel's, the selection's zone name or, where that is empty (`all`), the coefficients'
            // `cellZone` (explicitPorositySource.C:62, porosityModel.C:102-120). This read `cellZone` whatever the mode, and
            // a zone not found, a missing selectionMode or a cellSet dropped the source
            {
                const std::string sm = fvoptions_detail::selectionModeOf(co, opt);
                std::string why;
                std::vector<label> pc;
                const std::string zn = co.wordOr("cellZone", "");
                if (sm.empty())
                {
                    why = fvoptions_detail::noSelectionMode(s.first, type);
                }
                else if (sm == "cellZone" && !co.wordListOr("cellZones", {}).empty())
                {
                    why = fvoptions_detail::zoneCells(s.first, type, co, co, zones, pc);
                }
                else if (sm == "cellZone" || sm == "all")
                {
                    if (zn.empty())
                    {
                        why = "source '" + s.first + "' (" + type + "): Entry 'cellZone' not found in dictionary; "
                              "OpenFOAM reads it with no default (cellSetOption.C:122-123, porosityModel.C:102-106) and stops";
                    }
                    else if (zones.find(zn) == zones.end())
                    {
                        why = "source '" + s.first + "' (" + type + "): " + (sm == "all" ? "Cannot find porous cellZone "
                              + zn : "No matching cellZones: (" + zn + ")") + ", the mesh has no such zone; OpenFOAM "
                              "stops there (" + (sm == "all" ? "porosityModel.C:108-120" : "cellSetOption.C:288-297") + ")";
                    }
                }
                else
                {
                    why = fvoptions_detail::modeNotTaken(s.first, type, sm, "`all` and a `cellZone`");
                }
                if (!why.empty())
                {
                    fo.unsupported.push_back(why);
                    continue;
                }
            }
            const std::string pm = co.wordOr("type", "");
            if (pm != "DarcyForchheimer" && pm != "fixedCoeff")   // powerLaw would silently apply ZERO resistance
            {
                fo.unsupported.push_back("porosity source '" + s.first + "' uses model '" + pm
                                         + "' -- brae supports DarcyForchheimer and fixedCoeff");
                continue;
            }
            if (pm == "fixedCoeff")
            {
                const std::string zn2 = co.wordOr("cellZone", "");
                const auto it2 = zones.find(zn2);
                if (it2 == zones.end() || it2->second.empty()) continue;
                const FoamDict* fcp = co.subDict("fixedCoeffCoeffs");
                const FoamDict& fc = fcp ? *fcp : co;
                auto last3 = [](const std::vector<scalar>& a) -> vector
                { return a.size() >= 3 ? vector{a[a.size()-3], a[a.size()-2], a[a.size()-1]} : vector{0,0,0}; };
                const vector al = adjustNeg(last3(fc.scalarListOr("alpha", {})));
                const vector be = adjustNeg(last3(fc.scalarListOr("beta",  {})));
                fo.porRhoRef = fc.scalarOr("rhoRef", 1.0);

                // coordinateSystem -> rotation. OF axesRotation (axesRotation.C): the LOCAL AXES ARE THE
                // COLUMNS of R, for axisOrder E1_E2: col0 = e1, col1 = e2 with the e1-collinear part
                // removed, col2 = col0 ^ col1. Then csys().transform(T) = R & T & R.T (transform.H:214).
                scalar R[9] = {1,0,0, 0,1,0, 0,0,1};
                const FoamDict* cs = fc.subDict("coordinateSystem");
                if (cs)
                {
                    const std::vector<scalar> e1v = cs->scalarListOr("e1", {1,0,0});
                    const std::vector<scalar> e2v = cs->scalarListOr("e2", {0,1,0});
                    scalar a1[3] = {e1v.size()>2?e1v[e1v.size()-3]:1, e1v.size()>1?e1v[e1v.size()-2]:0, e1v.size()>0?e1v[e1v.size()-1]:0};
                    scalar a2[3] = {e2v.size()>2?e2v[e2v.size()-3]:0, e2v.size()>1?e2v[e2v.size()-2]:1, e2v.size()>0?e2v[e2v.size()-1]:0};
                    scalar m1 = std::sqrt(a1[0]*a1[0]+a1[1]*a1[1]+a1[2]*a1[2]);
                    if (m1 > 0) { a1[0]/=m1; a1[1]/=m1; a1[2]/=m1; }
                    const scalar dot = a2[0]*a1[0]+a2[1]*a1[1]+a2[2]*a1[2];   // removeCollinear(ax1)
                    for (int k = 0; k < 3; ++k) a2[k] -= dot*a1[k];
                    scalar m2 = std::sqrt(a2[0]*a2[0]+a2[1]*a2[1]+a2[2]*a2[2]);
                    if (m2 > 0) { a2[0]/=m2; a2[1]/=m2; a2[2]/=m2; }
                    const scalar a3[3] = { a1[1]*a2[2]-a1[2]*a2[1], a1[2]*a2[0]-a1[0]*a2[2], a1[0]*a2[1]-a1[1]*a2[0] };
                    for (int r = 0; r < 3; ++r) { R[3*r+0]=a1[r]; R[3*r+1]=a2[r]; R[3*r+2]=a3[r]; }   // axes are COLUMNS
                }
                // T' = R & diag(v) & R.T
                auto rot = [&](const vector& v, scalar* out)
                {
                    const scalar d[3] = {v.x, v.y, v.z};
                    for (int i2 = 0; i2 < 3; ++i2)
                        for (int j2 = 0; j2 < 3; ++j2)
                        {
                            scalar acc = 0;
                            for (int k = 0; k < 3; ++k) acc += R[3*i2+k]*d[k]*R[3*j2+k];
                            out[3*i2+j2] = acc;
                        }
                };
                rot(al, fo.porAlphaT);
                rot(be, fo.porBetaT);
                fo.porCells = it2->second;
                if (fo.porActive) fo.unsupported.push_back("source '" + s.first + "': a 2nd explicitPorositySource -- brae keeps only one");
                fo.porActive = true;
                fo.porFixed  = true;
                fo.porName   = s.first;
                ++fo.count;
                continue;
            }
            const std::string zn = co.wordOr("cellZone", "");
            const auto it = zones.find(zn);
            if (it == zones.end() || it->second.empty()) continue;
            const FoamDict* dfp = co.subDict("DarcyForchheimerCoeffs");
            const FoamDict& df = dfp ? *dfp : co;
            // d/f are dimensionedVectors: "d  d [dims] (vx vy vz)"; the value vector is the LAST 3 numbers.
            auto last3 = [](const std::vector<scalar>& a) -> vector
            {
                return a.size() >= 3 ? vector{a[a.size()-3], a[a.size()-2], a[a.size()-1]} : vector{0,0,0};
            };
            fo.porD = adjustNeg(last3(df.scalarListOr("d", {})));
            fo.porF = adjustNeg(last3(df.scalarListOr("f", {})));
            fo.porCells = it->second;
            if (fo.porActive) fo.unsupported.push_back("source '" + s.first + "': a 2nd explicitPorositySource -- brae keeps only one");
            fo.porActive = true;
            fo.porName   = s.first;
            ++fo.count;
            continue;
        }

        // selection: all cells, or a named cellZone. Any other selection, a missing selectionMode or a zone the mesh does
        // not have found no cells, and the source was dropped
        const std::string selMode = fvoptions_detail::selectionModeOf(co, opt);
        std::vector<label> cells;
        {
            std::string why = fvoptions_detail::semiDictNotTaken(s.first, type, co, opt);
            if (why.empty() && selMode == "cellZone")
            {
                why = fvoptions_detail::zoneCells(s.first, type, co, opt, zones, cells);
            }
            if (!why.empty())
            {
                fo.unsupported.push_back(why);
                continue;
            }
        }
        if (cells.empty() && selMode == "all")
        {
            cells.resize(nCells);
            for (label c = 0; c < nCells; ++c)
                cells[c] = c;
        }
        if (cells.empty()) continue;

        const bool absolute = co.wordOr("volumeMode", opt.wordOr("volumeMode", "specific")) == "absolute";
        scalar Vsel = 0;
        for (label c : cells)
            Vsel += V[c];
        const scalar VDash = absolute ? (Vsel > 0 ? Vsel : 1.0) : 1.0;

        // OF SemiImplicitSource::readCoeffs: `injectionRateSuSp` is the 2112-and-earlier spelling, kept for
        // compatibility, and `sources` is the current one -- findDict the old, else subDict the new. brae
        // looked only for the old name, so a modern case (pimpleFoam/laminar/planarPoiseuille writes
        // `sources { U ((5 0 0) 0); }`) fell through the `continue` below and the source vanished with the
        // driver printing "No finite volume options present". A silently dropped body force is exactly what
        // the transient refusal existed to prevent, so the miss must be LOUD, not a skip.
        const FoamDict* inj = co.subDict("injectionRateSuSp");
        if (!inj) inj = opt.subDict("injectionRateSuSp");
        if (!inj) inj = co.subDict("sources");
        if (!inj) inj = opt.subDict("sources");
        if (!inj)
        {
            fo.unsupported.push_back(
                "source '" + s.first + "' (" + type + ") has neither a `sources` nor an "
                "`injectionRateSuSp` sub-dictionary, so brae found nothing to apply");
            continue;
        }

        ++fo.count;
        if (isVec)   // momentum: field "U"
        {
            const std::vector<scalar> n = fvoptions_detail::suSpNumbers(*inj, "U");
            const vector Su{ n.size() > 0 ? n[0] : 0.0, n.size() > 1 ? n[1] : 0.0, n.size() > 2 ? n[2] : 0.0 };
            const scalar Sp = n.size() > 3 ? n[3] : 0.0;
            fo.hasMomentum = true;
            for (int comp = 0; comp < 3; ++comp)
                ensure(fo.momSu[comp]);
            // Sp/VDash (SemiImplicitSource.C:495), through fvm::SuSp: implicit where positive, explicit where negative
            // CONTROL BRAE_CONTROL_FVOPTIONS_SP_IMPLICIT=1: Sp*V into the diagonal at either sign, unscaled
            const bool allImplicit = fvoptions_detail::spImplicit();
            const scalar sp = allImplicit ? Sp : Sp / VDash;
            if (sp > 0.0 || (allImplicit && sp != 0.0)) ensure(fo.momSp);
            if (sp < 0.0 && !allImplicit) ensure(fo.momSpLagged);
            for (label c : cells)
            {
                const scalar vd = V[c] / VDash;
                fo.momSu[0][c] += Su.x * vd;
                fo.momSu[1][c] += Su.y * vd;
                fo.momSu[2][c] += Su.z * vd;
                if (sp > 0.0 || (allImplicit && sp != 0.0)) fo.momSp[c] += sp * V[c];
                else if (sp < 0.0) fo.momSpLagged[c] += sp * V[c];
            }
        }
        else   // scalarSemiImplicitSource: brae PARSES it but never applies it (fvOptionsAddSupScalar has no callers),
        {      // so the source would be silently ignored. Record it; the single-GPU driver refuses to run.
            fo.unsupported.push_back("source '" + s.first + "' is a scalarSemiImplicitSource (parsed but not applied)");
        }
    }
    return fo;
}

// meanVelocityForce's state, <time>/uniform/<name>Properties. Its constructor reads `gradient` from the start's when the
// file exists, with readEntry (meanVelocityForce.C:104-117), and correct() writes gradP0_ + dGradP_ there at every write
// time (writeProps, :49-73, 186) -- in pimpleFoam and simpleFoam alike, both of which call fvOptions.correct(U) (simpleFoam's
// UEqn.H:23 and pEqn.H's last line). Sets fo.mvfGradP0 and returns true when the start holds the file
inline bool readMeanVelocityForceGradient(
    const std::string& fieldDir,
    FvOptionsData& fo)
{
    if (!fo.mvfActive)
    {
        return false;
    }
    const std::string props = fieldDir + "/uniform/" + fo.mvfName + "Properties";
    if (!std::filesystem::exists(props) && !std::filesystem::exists(props + ".gz"))
    {
        return false;
    }
    const FoamDict pd = readDict(props);
    if (!pd.found("gradient"))
    {
        throw std::runtime_error("brae: " + props + " has no 'gradient' entry, which OpenFOAM's meanVelocityForce reads "
                                 "(readEntry)");
    }
    fo.mvfGradP0 = pd.scalarOr("gradient", scalar(0));
    std::printf("  meanVelocityForce %s: initial pressure gradient %g, read from %s\n", fo.mvfName.c_str(),
                static_cast<double>(fo.mvfGradP0), props.c_str());
    return true;
}

// ...and written, with the dictionary's ascii header as uniform/time is
inline void writeMeanVelocityForceGradient(
    const std::string& outDir,
    const std::string& tname,
    const std::string& name,
    scalar gradP,
    int precision)
{
    std::filesystem::create_directories(outDir + "/uniform");
    std::string body = detail::entry("gradient", detail::foamScalar(static_cast<double>(gradP), precision));
    body.resize(body.size() - 1);   // the entry's blank line is the footer's
    detail::writeDictFile(
        outDir + "/uniform/" + name + "Properties",
        tname + "/uniform",
        name + "Properties",
        body);
}

} // namespace brae
