#pragma once
// brae::FvOptions, OpenFOAM fvOptions framework (system/fvOptions or constant/fvOptions).
//
// Mirrors fv::options::New(mesh): if the file is present its option list is read, otherwise the list is EMPTY and
// every equation hook is a no-op, bit-identical to a case with no fvOptions (OF's "No finite volume options
// present"). The solver calls the hooks UNCONDITIONALLY (== fvOptions(U), fvOptions.constrain, fvOptions.correct,
// + fvOptions(k|epsilon)) exactly like UEqn.H / kEpsilon.C; emptiness is handled here, not at the call sites.
//
// Implemented sources (the generic, dict-groundable ones):
//   vectorSemiImplicitSource: Su and Sp over VDash (the selection's volume if volumeMode absolute, else 1), Sp as
//   fvm::SuSp takes it (SemiImplicitSource.C:367-495, fvmSup.C:268-270); scalarSemiImplicitSource is refused.
//
// The per-cell explicit/implicit contributions are precomputed on the host (steady -> constant) and the solver
// adds them with deviceAxpy; no new device kernel is needed.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "function1_new.cuh"
#include "cell_selection.cuh"   // OF cellSetOption: all|cellZone|cellSet resolved in ONE place
#include "rotor_disk.cuh"
#include "time_dict_writer.cuh"   // writeDictFile: meanVelocityForce's uniform/<name>Properties
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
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
    // cellSetOption::inTimeLimits). A steady run has a time too, its iteration's (simpleControl::loop's runTime++),
    // and the steady drivers switch each windowed source on and off by it (fvOptionsWindowOff); the transient
    // driver refuses a window that does not cover its run. fv::radiation is an fv::option, which reads no window
    // (fvOption.C:59-80), and is never listed. Recorded per source so the driver can decide.
    struct TimeWindow { std::string name; scalar start = -1; scalar duration = 0; std::string type; };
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
    // forms this reader runs as OpenFOAM does that only some drivers are gated on against OpenFOAM, each with the refusal
    // a driver gated on none of them gives (fvOptionsNotGated): `semi`, a semi-implicit source's Function1 entry, cellSet,
    // cellZones list or zone pattern (fvOptions-semiSelection, -function1Dicts, -cellZonesMatch: simpleFoam, pimpleFoam);
    // `porosityPattern`, a porosity's zone matched as a pattern or group (fvOptions-typeZones: simpleFoam); `rotorProfiles`,
    // a rotorDisk with more than one profile (fvOptions-rotorDiskProfiles: simpleFoam)
    struct GatedForm { std::string form; std::string why; };
    std::vector<GatedForm> gatedForms;
    bool empty() const { return count == 0; }
};

namespace fvoptions_detail {

// CONTROL BRAE_CONTROL_FVOPTIONS_SOURCES_PATTERNS=1: injectionRateSuSp, sources and a field's rates answered by a
// pattern keyword, and found beside a <type>Coeffs dictionary, as before
inline bool sourcesByPattern()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_SOURCES_PATTERNS") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_SOURCES_PATTERNS INJECTED: a semi-implicit source's rates are "
                        "found through patterns and beside its Coeffs; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_FUNCTION1_UNREAD=1: a source's rates and a disk's direction read as values, as before
inline bool function1Unread()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_FUNCTION1_UNREAD") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_FUNCTION1_UNREAD INJECTED: fvOptions rates and diskDir are read "
                        "as values; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// A field's tuple, `U ((sx sy sz) sp)` -> [sx,sy,sz,sp]. Its keyword is the field's name, so only a literal one answers
// (SemiImplicitSource.C:86-88)
inline std::vector<scalar> suSpNumbers(const FoamDict& inj, const std::string& field)
{
    if (!sourcesByPattern() && !function1Unread() && !function1Detail::literalEntry(inj, field).leaf)
    {
        return {};
    }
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

// CONTROL BRAE_CONTROL_FVOPTIONS_SUSP_AS_SOURCES=1: injectionRateSuSp's dictionary form read with explicit/implicit, as
// before
inline bool suSpAsSources()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_SUSP_AS_SOURCES") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_SUSP_AS_SOURCES INJECTED: injectionRateSuSp's dictionaries are "
                        "read with explicit/implicit; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_VOLUME_MODE_DEFAULT=1: volumeMode defaults to specific and any other word reads as it,
// as before
inline bool volumeModeDefaulted()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_VOLUME_MODE_DEFAULT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_VOLUME_MODE_DEFAULT INJECTED: volumeMode defaults to specific; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED=1: a semi-implicit source selected by a cellSet, by cellZones, or by a
// selection not resolved, is skipped, as before
inline bool cellSetSkipped()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED INJECTED: a semi-implicit source on a cellSet is "
                        "skipped; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_CELLSET_AS_ZONE=1: a cellSet taken from a same-named cellZone, and an empty set
// refused, as before
inline bool cellSetAsZone()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_CELLSET_AS_ZONE") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_CELLSET_AS_ZONE INJECTED: a cellSet is taken from a same-named "
                        "cellZone; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_SELECTION_MODE_DEFAULT=1: selectionMode defaults to all, as before
inline bool selectionModeDefaulted()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_SELECTION_MODE_DEFAULT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_SELECTION_MODE_DEFAULT INJECTED: selectionMode defaults to all; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_CELLZONES_EXACT=1: a semi-implicit source's cellZones matched by exact names, each
// required, and a single word read as a list, as before
inline bool cellZonesExact()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_CELLZONES_EXACT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_CELLZONES_EXACT INJECTED: cellZones are matched by exact names; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// cellSetOption reads selectionMode from coeffs_ with Enum::get, literally and with no default (cellSetOption.C:362,
// Enum.C:156-175): "" when it is there and one of the modes, else OpenFOAM's stop
inline std::string selectionModeStop(const FoamDict& co)
{
    if (selectionModeDefaulted())
    {
        return std::string();
    }
    const function1Detail::LiteralEntry e = function1Detail::literalEntry(co, "selectionMode");
    if (e.sub)
    {
        return "Attempt to return stream of primitives from a dictionary entry selectionMode, where OpenFOAM stops "
               "(dictionaryEntry.C:70-79)";
    }
    if (!e.leaf || e.leaf->empty())
    {
        return "Entry 'selectionMode' not found in dictionary, where OpenFOAM stops (cellSetOption.C:362, "
               "dictionaryTemplates.C:325-330)";
    }
    static const char* const modes[] = {"all", "geometric", "points", "movingPoints", "cellSet", "cellZone", "cellType"};
    for (const char* m : modes)
    {
        if (e.leaf->front() == m)
        {
            return std::string();
        }
    }
    return "Lookup:selectionMode enumeration " + e.leaf->front() + " is not in enumeration: (all geometric points "
           "movingPoints cellSet cellZone cellType), where OpenFOAM stops (cellSetOption.C:46-59, Enum.C:164-171)";
}

// constant/polyMesh/sets/<name>, which cellSet(mesh, name) reads (cellSetOption.C:275); OpenFOAM stops without it
inline bool cellSetFileExists(const std::string& polyMeshDir, const std::string& name)
{
    const std::string p = polyMeshDir + "/sets/" + name;
    return !name.empty() && (std::filesystem::exists(p) || std::filesystem::exists(p + ".gz"));
}

// whether any cellZone names a group (`inGroups`): ZoneMesh::indices matches a name against the groups too
// (ZoneMesh.C:530-640), which readCellZones does not read
inline bool cellZoneGroupsWritten(const std::string& polyMeshDir)
{
    for (const char* f : {"/cellZones", "/cellZones.gz"})
    {
        std::ifstream in(polyMeshDir + f, std::ios::binary);
        if (!in.good())
        {
            continue;
        }
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.find("inGroups") != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

// the words of a dictionary file as written, quoted and bare: brae's tokens carry no quotes (the tokenizer strips them),
// and a wordRe is a pattern when quoted, a literal name when bare (wordRe.H)
struct WrittenForms
{
    std::set<std::string> quoted;
    std::set<std::string> bare;
};

inline WrittenForms writtenForms(const std::string& path)
{
    WrittenForms w;
    std::ifstream in(path, std::ios::binary);
    const std::string t((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (std::size_t i = 0; i < t.size(); )
    {
        const char c = t[i];
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '/')
        {
            while (i < t.size() && t[i] != '\n') ++i;
        }
        else if (c == '/' && i + 1 < t.size() && t[i + 1] == '*')
        {
            const std::size_t e = t.find("*/", i + 2);
            i = e == std::string::npos ? t.size() : e + 2;
        }
        else if (c == '"')
        {
            std::string q;
            for (++i; i < t.size() && t[i] != '"' && t[i] != '\n'; ++i)
            {
                if (t[i] == '\\' && i + 1 < t.size()) ++i;
                q += t[i];
            }
            ++i;
            w.quoted.insert(q);
        }
        else if (std::isspace(static_cast<unsigned char>(c)) || c == ';' || c == '(' || c == ')' || c == '{' || c == '}')
        {
            ++i;
        }
        else
        {
            std::string b;
            while (i < t.size() && !std::isspace(static_cast<unsigned char>(t[i])) && t[i] != ';' && t[i] != '"'
                   && t[i] != '(' && t[i] != ')' && t[i] != '{' && t[i] != '}')
            {
                b += t[i++];
            }
            w.bare.insert(b);
        }
    }
    return w;
}

// the names of a cellZone selection: `cellZones`, a wordRes, when present and not empty, else `cellZone`
// (cellSetOption.C:115-126); false with OpenFOAM's stop in `why`
inline bool selectionZoneNames(const FoamDict& co, std::vector<std::string>& names, std::string& why)
{
    if (const std::vector<std::string>* t = co.find("cellZones"))   // readIfPresent: a List<wordRe> (ListIO.C:139-207)
    {
        const std::vector<std::string> body = FoamDict::listBody(*t);
        const bool list = !t->empty() && (t->front() == "(" || t->front().rfind("List<", 0) == 0
                                          || body.size() < t->size());
        if (!t->empty() && !list)
        {
            why = "cellZones `" + t->front() + "` is a word where a list is read: incorrect first token, expected "
                  "<int> or '(', found " + t->front() + ", where OpenFOAM stops (ListIO.C:139-207)";
            return false;
        }
        for (const std::string& w : body)
        {
            if (w != "(" && w != ")")
            {
                names.push_back(w);
            }
        }
    }
    if (names.empty())
    {
        const std::vector<std::string>* z = co.find("cellZone");
        if (!z || z->empty())
        {
            why = "Entry 'cellZone' not found in dictionary, where OpenFOAM stops (cellSetOption.C:124)";
            return false;
        }
        names.push_back(z->front());
    }
    return true;
}

// the cells of the zones `names` match, each a wordRe (ZoneMesh::indices, ZoneMesh.C:530-640), into `all`, and the names
// matching none into `passed`; false when none matches, or with what brae cannot tell in `why`
inline bool matchZoneNames(
    const std::vector<std::string>& names,
    const std::map<std::string, std::vector<label>>& zones,
    const std::string& polyMeshDir,
    const WrittenForms& written,
    std::set<label>& all,
    std::string& passed,
    std::string& why)
{
    const bool groups = cellZoneGroupsWritten(polyMeshDir);
    bool any = false;
    for (const std::string& n : names)
    {
        // a name with a regular expression's characters selects other zones as a pattern than as a literal only if
        // some zone matches it and is not named it; then how it was written decides, or brae refuses
        bool pattern = false;
        if (n.find_first_of(".*+?|()[]{}^$\\") != std::string::npos)
        {
            bool differs = false;
            try
            {
                // a quoted name is a pattern only when it holds a meta character (wordRe.C:64-81, wordReI.H:127-129)
                const FoamRegex re = compileFoamWordRe(n);
                for (const auto& z : zones)
                {
                    differs = differs || (z.first != n && re.match(z.first));
                }
            }
            catch (const std::exception&)
            {
            }
            const bool q = written.quoted.count(n) > 0;
            const bool b = written.bare.count(n) > 0;
            if (differs && q == b)
            {
                why = "cellZones name `" + n + "`: OpenFOAM matches it as a pattern if quoted and as a name if bare "
                      "(wordRe.H), and brae cannot tell from fvOptions how it was written";
                return false;
            }
            pattern = differs && q;
        }
        if (groups && (pattern || zones.find(n) == zones.end()))
        {
            why = "cellZones " + n + ": the mesh's cellZones name groups (inGroups), which OpenFOAM matches as well "
                  "(ZoneMesh.C:530-640) and brae does not read";
            return false;
        }
        bool hit = false;
        if (pattern)
        {
            const FoamRegex re = compileFoamWordRe(n);
            for (const auto& z : zones)
            {
                if (re.match(z.first))
                {
                    all.insert(z.second.begin(), z.second.end());
                    hit = true;
                }
            }
        }
        else if (const auto it = zones.find(n); it != zones.end())
        {
            all.insert(it->second.begin(), it->second.end());
            hit = true;
        }
        any = any || hit;
        if (!hit)
        {
            passed += (passed.empty() ? "" : " ") + n;
        }
    }
    return any;
}

// cellSetOption's cellZone selection (cellSetOption.C:115-126, :278-311): `cellZones`, a wordRes, when present and not
// empty, else `cellZone`, a wordRe. A quoted name is a pattern; the zones any name matches are taken, a name matching
// none is passed over, and none matching stops OpenFOAM ("No matching cellZones"). Fills `cells` (sorted) or says why
// not in `why`: OpenFOAM's stop, or what brae cannot tell (a group; a name read both ways that `written` cannot place)
inline void selectCellZones(
    const FoamDict& co,
    const std::map<std::string, std::vector<label>>& zones,
    const std::string& polyMeshDir,
    const WrittenForms& written,
    std::vector<label>& cells,
    std::string& why)
{
    std::vector<std::string> names;
    if (!selectionZoneNames(co, names, why))
    {
        return;
    }
    std::set<label> all;
    std::string passed;
    if (!matchZoneNames(names, zones, polyMeshDir, written, all, passed, why))
    {
        if (why.empty())
        {
            std::string valid;
            for (const auto& z : zones)
            {
                valid += (valid.empty() ? "" : " ") + z.first;
            }
            why = "No matching cellZones: (" + passed + "), valid zones: (" + valid + "), where OpenFOAM stops "
                  "(cellSetOption.C:289-300)";
        }
        return;
    }
    if (!passed.empty())
    {
        std::printf("  fvOptions: cellZones (%s) match no zone; the zones the other names match are taken, as OpenFOAM "
                    "takes them (cellSetOption.C:284-311)\n", passed.c_str());
    }
    cells.assign(all.begin(), all.end());
}

// CONTROL BRAE_CONTROL_FVOPTIONS_SELECTION_PER_TYPE=1: the sources other than the semi-implicit ones take one exact
// cellZone or cellSet name, a name not in the mesh no cells, as before
inline bool selectionPerType()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_SELECTION_PER_TYPE") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_SELECTION_PER_TYPE INJECTED: a source takes one exact zone name, "
                        "a missing one no cells; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_REQUIRED_KEYS_DEFAULTED=1: limitVelocity's max, limitTemperature's min and max,
// fixedTemperatureConstraint's mode and a window's duration read with defaults, as before
inline bool requiredKeysDefaulted()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_REQUIRED_KEYS_DEFAULTED") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_REQUIRED_KEYS_DEFAULTED INJECTED: required source entries are "
                        "defaulted; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_OUTER_KEYS=1: a source's entries also read from the option dictionary beside its
// <type>Coeffs, as before
inline bool outerKeys()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_OUTER_KEYS") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_OUTER_KEYS INJECTED: a source's entries are read beside its "
                        "Coeffs too; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// a cellSetOption's cells (cellSetOption.C:62-139, :193-347), the selection read from coeffs_ alone: `all`; cellSet, its
// set file; cellZone, the zones `cellZones` or `cellZone` match. An empty cellSet or zone selection is OpenFOAM's
// warning "No cells selected!", and the source acts on no cells. `why` holds OpenFOAM's stop, or the modes brae does not run.
// `perType`: the selection BRAE_CONTROL_FVOPTIONS_SELECTION_PER_TYPE restores for the other types (not the semi-implicit
// sources, which had their own)
struct Selection
{
    bool all = false;
    std::vector<label> cells;
    std::string first;   // zoneName(): the first name of a cellSet or cellZone selection (cellSetOptionI.H:77-80)
    std::string why;
};

inline Selection cellSetOptionCells(
    const FoamDict& co,
    const FoamDict& opt,
    const std::map<std::string, std::vector<label>>& zones,
    std::map<std::string, std::vector<label>>& sets,
    const std::string& polyMeshDir,
    const WrittenForms& written,
    bool perType = true)
{
    Selection r;
    const function1Detail::LiteralEntry e = function1Detail::literalEntry(co, "selectionMode");
    const std::string mode = e.leaf && !e.leaf->empty() ? e.leaf->front() : std::string("all");
    if (mode == "all")
    {
        r.all = true;
        return r;
    }
    if (perType && selectionPerType())
    {
        if (mode == "cellZone" || mode == "cellSet")
        {
            r.first = co.wordOr(mode, opt.wordOr(mode, ""));
            const auto& pool = mode == "cellSet" && sets.count(r.first) ? sets : zones;
            const auto it = pool.find(r.first);
            if (it != pool.end())
            {
                r.cells = it->second;
            }
        }
        else
        {
            r.why = "selectionMode " + mode + ": brae selects cells by all, cellZone and cellSet";
        }
        return r;
    }
    if (mode == "cellSet")
    {
        const std::vector<std::string>* t = co.find("cellSet");
        if (!t || t->empty())
        {
            r.why = "Entry 'cellSet' not found in dictionary, where OpenFOAM stops (cellSetOption.C:112)";
            return r;
        }
        r.first = t->front();
        if (sets.find(r.first) == sets.end())
        {
            if (!cellSetFileExists(polyMeshDir, r.first))
            {
                r.why = "selectionMode cellSet '" + r.first + "': there is no constant/polyMesh/sets/" + r.first
                        + ", and OpenFOAM stops, cannot find file (cellSetOption.C:275)";
                return r;
            }
            sets[r.first] = readCellSet(polyMeshDir, r.first);
        }
        r.cells = sets[r.first];
    }
    else if (mode == "cellZone")
    {
        std::vector<std::string> names;
        if (!selectionZoneNames(co, names, r.why))
        {
            return r;
        }
        r.first = names.front();
        selectCellZones(co, zones, polyMeshDir, written, r.cells, r.why);
    }
    else
    {
        r.why = "selects its cells by `selectionMode " + mode + "`; brae selects cells by all, cellZone and cellSet";
        return r;
    }
    if (r.why.empty() && r.cells.empty())
    {
        std::printf("  fvOptions: selectionMode %s %s selects no cells (OpenFOAM: \"No cells selected!\"); the source "
                    "acts on none\n", mode.c_str(), r.first.c_str());
    }
    return r;
}

// porosityModel's own cells (porosityModel.C:94-115): the zones its name matches, a wordRe; the name is the source's
// zoneName(), else (selectionMode all) the Coeffs' `cellZone`. None matching stops OpenFOAM
inline bool porosityZoneCells(
    const FoamDict& co,
    const Selection& sel,
    const std::map<std::string, std::vector<label>>& zones,
    const std::string& polyMeshDir,
    const WrittenForms& written,
    std::vector<label>& cells,
    std::string& why)
{
    std::string name = sel.first;
    if (name.empty())
    {
        const std::vector<std::string>* t = co.find("cellZone");
        if (!t || t->empty())
        {
            why = "Entry 'cellZone' not found in dictionary, where OpenFOAM stops (porosityModel.C:105)";
            return false;
        }
        name = t->front();
    }
    std::set<label> all;
    std::string passed;
    if (!matchZoneNames({name}, zones, polyMeshDir, written, all, passed, why))
    {
        if (why.empty())
        {
            std::string valid;
            for (const auto& z : zones)
            {
                valid += (valid.empty() ? "" : " ") + z.first;
            }
            why = "Cannot find porous cellZone " + name + ", valid zones: (" + valid + "), where OpenFOAM stops "
                  "(porosityModel.C:110-120)";
        }
        return false;
    }
    cells.assign(all.begin(), all.end());
    return true;
}

// CONTROL BRAE_CONTROL_FVOPTIONS_DISKDIR_ZERO_RUNS=1: a zero diskDir runs as (1 0 0), as before
inline bool diskDirZeroRuns()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_DISKDIR_ZERO_RUNS") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_DISKDIR_ZERO_RUNS INJECTED: a zero diskDir runs as (1 0 0); "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_ROTORDISK_FIRST_PROFILE=1: every blade section takes the first profile, as before
inline bool rotorFirstProfile()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_ROTORDISK_FIRST_PROFILE") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_ROTORDISK_FIRST_PROFILE INJECTED: every blade section takes the first "
                        "profile; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_ROTORDISK_DEFAULTS=1: a rotorDisk's required entries defaulted and a source with no blade data or
// no profile dropped without a word, as before
inline bool rotorDefaults()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_ROTORDISK_DEFAULTS") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_ROTORDISK_DEFAULTS INJECTED: a rotorDisk's required entries are defaulted; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// a List<Tuple2<word, vector>> or List<vector> as the tokens hold it: each element's word (empty for a vector list) and
// its numbers, the elements of the outer `( )` (a size before it is the list's, ListIO.C). False when an element is not
// that shape
inline bool rotorTable(const std::vector<std::string>* toks, bool named, std::vector<std::string>& names,
                       std::vector<std::vector<scalar>>& rows)
{
    names.clear();
    rows.clear();
    if (!toks)
    {
        return true;
    }
    int depth = 0;
    const int numberDepth = named ? 3 : 2;
    for (const std::string& t : *toks)
    {
        if (t == "(")
        {
            ++depth;
            if (depth == 2)
            {
                names.emplace_back();
                rows.emplace_back();
            }
            continue;
        }
        if (t == ")")
        {
            --depth;
            continue;
        }
        if (depth == 0)
        {
            continue;   // the list's size
        }
        char* e = nullptr;
        const double x = std::strtod(t.c_str(), &e);
        const bool number = e != t.c_str() && *e == '\0';
        if (depth == numberDepth && number && !rows.empty())
        {
            rows.back().push_back(x);
        }
        else if (named && depth == 2 && !number && !names.empty() && names.back().empty())
        {
            names.back() = t;
        }
        else
        {
            return false;
        }
    }
    for (std::size_t k = 0; k < rows.size(); ++k)
    {
        if (rows[k].size() != 3 || (named && names[k].empty()))
        {
            return false;
        }
    }
    return depth == 0;
}

// rotorDiskSource as OpenFOAM constructs and reads it (rotorDiskSource.C:441-468, :535-577): the trim model and its
// angles (trimModelNew.C:39, fixedTrim.C:56, :66-68), the blade (bladeModel.C:92-135) and each profile (profileModel.C:74,
// lookupProfile.C:95-136), then fields, rpm, nBlades, inletFlowType, tipEffect, flapCoeffs, geometryMode and its
// origin, axis and refDirection (:261-347), each section's profile by name and the inflow's velocity (checkData,
// :77-116, profileModelList.C:72-114), and rhoRef, which the incompressible addSup reads (:489). Every entry is read
// from coeffs_ with no default. "" when brae runs it, else OpenFOAM's stop, or the form brae has not ported
inline std::string readRotorDisk(const FoamDict& co, RotorDiskParams& rp)
{
    constexpr scalar PI = 3.14159265358979323846;
    const auto missing = [](const std::string& k, const std::string& where)
    {
        return "Entry '" + k + "' not found in dictionary, where OpenFOAM stops (" + where + ")";
    };
    const auto vec = [](const FoamDict& d, const std::string& k, vector& v)
    {
        const std::vector<scalar> a = d.scalarListOr(k, {});
        if (a.size() < 3)
        {
            return false;
        }
        v = vector{a[a.size() - 3], a[a.size() - 2], a[a.size() - 1]};
        return true;
    };
    // the trim model, constructed first (rotorDiskSource.C:463)
    const std::string trim = co.wordOr("trimModel", "");
    if (trim.empty())
    {
        return missing("trimModel", "trimModelNew.C:39");
    }
    if (trim != "fixedTrim")
    {
        return trim == "targetCoeffTrim"
             ? "trimModel targetCoeffTrim: brae runs fixedTrim only (targetCoeffTrim.C is not ported)"
             : "Unknown trimModel type " + trim + ", where OpenFOAM stops (trimModelNew.C:47-53)";
    }
    {
        const FoamDict* tc = co.subDict("fixedTrimCoeffs");
        const FoamDict& t = tc ? *tc : co;
        for (const char* k : {"theta0", "theta1c", "theta1s"})
        {
            if (!t.found(k))
            {
                return missing(k, "fixedTrim.C:56, :66-68");
            }
        }
        if (t.scalarOr("theta1c", 0.0) != 0.0 || t.scalarOr("theta1s", 0.0) != 0.0)
        {
            return "fixedTrim theta1c and theta1s, a cyclic pitch: brae runs the collective theta0 alone";
        }
        rp.theta0 = t.scalarOr("theta0", 0.0) * PI / 180.0;
    }
    // the blade: List<Tuple2<word, vector>> data, (profile (radius twist chord)) per section
    const FoamDict* bl = co.subDict("blade");
    if (!bl)
    {
        return missing("blade", "rotorDiskSource.C:464");
    }
    std::vector<std::string> sections;
    std::vector<std::vector<scalar>> bd;
    if (!bl->found("data"))
    {
        return missing("data", "bladeModel.C:109");
    }
    if (!rotorTable(bl->find("data"), true, sections, bd))
    {
        return "the blade's data is not a list of (profile (radius twist chord)) that brae reads";
    }
    if (bd.empty())
    {
        return "No blade data specified, where OpenFOAM stops (bladeModel.C:130-134)";
    }
    // the profiles: one lookup table each, by its dictionary's name (profileModelList.C:32-67)
    const FoamDict* pf = co.subDict("profiles");
    if (!pf)
    {
        return missing("profiles", "rotorDiskSource.C:465");
    }
    std::vector<std::string> profiles;
    for (const auto& p : pf->subs)
    {
        const std::string type = p.second.wordOr("type", "");
        if (type.empty())
        {
            return missing("type", "profileModel.C:74");
        }
        if (type != "lookup")
        {
            return type == "series" ? "profile " + p.first + ": a series profile, which brae does not run (seriesProfile.C "
                                      "is not ported); brae runs lookup profiles"
                                    : "Unknown profileModel type " + type + ", where OpenFOAM stops (profileModel.C:82-88)";
        }
        if (p.second.found("file"))
        {
            return "profile " + p.first + " reads its table from a file, which brae does not read";
        }
        if (!p.second.found("data"))
        {
            return missing("data", "lookupProfile.C:114");
        }
        std::vector<std::string> none;
        std::vector<std::vector<scalar>> pd;
        if (!rotorTable(p.second.find("data"), false, none, pd))
        {
            return "profile " + p.first + "'s data is not a list of (alpha Cd Cl) that brae reads";
        }
        if (pd.empty())
        {
            return "No profile data specified, where OpenFOAM stops (lookupProfile.C:131-135)";
        }
        rp.profStart.push_back(static_cast<int>(rp.pAlpha.size()));
        for (const std::vector<scalar>& r : pd)
        {
            rp.pAlpha.push_back(r[0] * PI / 180.0);
            rp.pCd.push_back(r[1]);
            rp.pCl.push_back(r[2]);
        }
        profiles.push_back(p.first);
    }
    rp.profStart.push_back(static_cast<int>(rp.pAlpha.size()));
    // read(): the invariant properties (rotorDiskSource.C:539-554)
    if (!co.found("fields"))
    {
        return missing("fields", "rotorDiskSource.C:539");
    }
    {
        const std::vector<std::string> fields = co.wordListOr("fields", {});
        if (std::find(fields.begin(), fields.end(), "U") == fields.end())
        {
            return "fields does not name U, so OpenFOAM's rotorDisk adds no force; brae applies it to U";
        }
    }
    for (const char* k : {"rpm", "nBlades", "inletFlowType", "tipEffect"})
    {
        if (!co.found(k))
        {
            return missing(k, "rotorDiskSource.C:543-549");
        }
    }
    rp.omega = co.scalarOr("rpm", 0.0) * PI / 30.0;
    rp.nBlades = co.intOr("nBlades", 0);
    rp.tipEffect = co.scalarOr("tipEffect", 1.0);
    const std::string inflow = co.wordOr("inletFlowType", "");
    if (inflow != "local" && inflow != "fixed" && inflow != "surfaceNormal")
    {
        return "Lookup:inletFlowType enumeration " + inflow + " is not in enumeration: 3(fixed surfaceNormal local), where "
               "OpenFOAM stops (Enum.C:164-171)";
    }
    {
        const FoamDict* fl = co.subDict("flapCoeffs");
        if (!fl)
        {
            return missing("flapCoeffs", "rotorDiskSource.C:551");
        }
        for (const char* k : {"beta0", "beta1c", "beta2s"})
        {
            if (!fl->found(k))
            {
                return missing(k, "rotorDiskSource.C:552-554");
            }
            if (fl->scalarOr(k, 0.0) != 0.0)
            {
                return "flapCoeffs " + std::string(k) + " is not 0, a coning or flapping blade: brae runs a flat disk";
            }
        }
    }
    // createCoordinateSystem (rotorDiskSource.C:260-347)
    const std::string gm = co.wordOr("geometryMode", "");
    if (gm.empty())
    {
        return missing("geometryMode", "rotorDiskSource.C:268");
    }
    if (gm != "specified")
    {
        return gm == "auto" ? "geometryMode auto: brae takes the origin, axis and refDirection as specified"
                            : "Lookup:geometryMode enumeration " + gm + " is not in enumeration: 2(auto specified), where "
                              "OpenFOAM stops (Enum.C:164-171)";
    }
    if (!vec(co, "origin", rp.origin))
    {
        return missing("origin", "rotorDiskSource.C:342");
    }
    if (!vec(co, "axis", rp.axis))
    {
        return missing("axis", "rotorDiskSource.C:343");
    }
    if (!vec(co, "refDirection", rp.refDir))
    {
        return missing("refDirection", "rotorDiskSource.C:344");
    }
    // checkData: each section's profile, found by name in the list (profileModelList.C:72-114), and the inflow
    const bool firstOnly = rotorFirstProfile();
    for (std::size_t k = 0; k < bd.size(); ++k)
    {
        const auto at = std::find(profiles.begin(), profiles.end(), sections[k]);
        if (at == profiles.end() && !(firstOnly && !profiles.empty()))
        {
            std::string avail;
            for (const std::string& n : profiles)
            {
                avail += (avail.empty() ? "" : " ") + n;
            }
            return "Profile " + sections[k] + " could not be found in profile list.  Available profiles are "
                   + std::to_string(profiles.size()) + "(" + avail + "), where OpenFOAM stops (profileModelList.C:"
                   "100-107)";
        }
        rp.bladeR.push_back(bd[k][0]);
        rp.bladeTwist.push_back(bd[k][1] * PI / 180.0);
        rp.bladeChord.push_back(bd[k][2]);
        rp.bladeProfile.push_back(firstOnly ? 0 : static_cast<int>(at - profiles.begin()));
    }
    rp.localInflow = inflow == "local";
    if (inflow == "fixed" && !vec(co, "inletVelocity", rp.inletVel))
    {
        return missing("inletVelocity", "rotorDiskSource.C:91");
    }
    if (inflow == "surfaceNormal")
    {
        // inletVelocity_ = -coordSys_.e3()*UIn (rotorDiskSource.C:96-97), e3 the axis
        if (!co.found("inletNormalVelocity"))
        {
            return missing("inletNormalVelocity", "rotorDiskSource.C:96");
        }
        const scalar u = co.scalarOr("inletNormalVelocity", 0.0);
        const scalar am = std::sqrt(rp.axis.x * rp.axis.x + rp.axis.y * rp.axis.y + rp.axis.z * rp.axis.z);
        rp.inletVel = vector{-u * rp.axis.x / am, -u * rp.axis.y / am, -u * rp.axis.z / am};
    }
    if (!co.found("rhoRef"))
    {
        return missing("rhoRef", "rotorDiskSource.C:489, the incompressible addSup");
    }
    return std::string();
}

// A semi-implicit source's rates: coeffs_'s injectionRateSuSp block, its keys Su and Sp, else its sources block, keys
// explicit and implicit, each found literally (SemiImplicitSource.C:541-563); `why` OpenFOAM's stop where neither is
struct SourceRatesDict
{
    const FoamDict* d = nullptr;
    const char* keyExplicit = "explicit";
    const char* keyImplicit = "implicit";
    std::string why;
};

inline SourceRatesDict sourceRatesDict(
    const FoamDict& co,
    const FoamDict& opt)
{
    SourceRatesDict r;
    if (sourcesByPattern())
    {
        r.d = co.subDict("injectionRateSuSp");
        r.d = r.d ? r.d : opt.subDict("injectionRateSuSp");
        const bool suSp = r.d != nullptr;
        r.d = r.d ? r.d : co.subDict("sources");
        r.d = r.d ? r.d : opt.subDict("sources");
        if (suSp && !suSpAsSources())
        {
            r.keyExplicit = "Su";
            r.keyImplicit = "Sp";
        }
    }
    else if ((r.d = function1Detail::literalEntry(co, "injectionRateSuSp").sub) != nullptr)
    {
        r.keyExplicit = suSpAsSources() ? "explicit" : "Su";
        r.keyImplicit = suSpAsSources() ? "implicit" : "Sp";
    }
    else
    {
        const function1Detail::LiteralEntry e = function1Detail::literalEntry(co, "sources");
        r.d = e.sub;
        if (!r.d)
        {
            // dictionary::subDict and primitiveEntry::dict (dictionary.C:455-460, primitiveEntry.C:292-297)
            r.why = e.leaf ? "Attempt to return primitive entry sources as a sub-dictionary"
                           : "Entry 'sources' not found in dictionary";
        }
    }
    if (!r.d && r.why.empty())
    {
        r.why = "Entry 'sources' not found in dictionary";
    }
    return r;
}

// A field's dictionary form `U { explicit ..; implicit ..; }` (`{ Su ..; Sp ..; }` in injectionRateSuSp), each a
// Function1 of time (SemiImplicitSource.C:91-166): sets Su and Sp when constant in time, else says why brae does not
inline std::string sourceRates(
    const FoamDict& f,
    const std::string& who,
    const std::string& field,
    const std::string& caseDir,
    const char* keyExplicit,
    const char* keyImplicit,
    vector& Su,
    scalar& Sp)
{
    for (const char* k : {keyExplicit, keyImplicit})
    {
        const FoamDict* b = function1Detail::literalEntry(f, k).sub;
        const std::vector<std::string>* t = b ? function1Detail::literalLeaf(*b, "type") : nullptr;
        if (t && !t->empty() && t->front() == "exprField")
        {
            return std::string("`") + k + "` is an exprField, which brae does not evaluate";
        }
    }
    const Function1Context ctx{who, caseDir};
    const auto su = function1New<vector>(keyExplicit, f, ctx, false);
    const auto sp = function1New<scalar>(keyImplicit, f, ctx, false);
    if (!su && !sp)
    {
        throw std::runtime_error("brae: " + who + "Require at least one of " + keyExplicit + "/" + keyImplicit
                                 + " entries for field: " + field + " (SemiImplicitSource.C:197-203, OpenFOAM stops)");
    }
    if ((su && !su->constantInX()) || (sp && !sp->constantInX()))
    {
        return "a rate that is a Function1 of time, which OpenFOAM evaluates at each step and brae applies once";
    }
    Su = su ? su->value(0) : vector{0, 0, 0};
    Sp = sp ? sp->value(0) : scalar(0);
    return std::string();
}

// Resolve an option's coeffs dict: OF accepts the option dict itself OR a nested "<type>Coeffs" sub-dict.
inline const FoamDict& coeffsOf(const FoamDict& opt, const std::string& type)
{
    if (const FoamDict* c = opt.subDict(type + "Coeffs")) return *c;
    return opt;
}

// fvOption.C:72, a bool read through Switch (bool.C:53-57)
inline bool optionActive(const FoamDict& opt)
{
    const std::string act = opt.wordOr("active", "yes");
    return FoamDict::switchWordsByHand() ? (act == "yes" || act == "true" || act == "on" || act == "1")
                                         : opt.switchOr("active", true);
}

// where a cellSetOption reads timeStart and duration: coeffs_ (cellSetOption.C:438-441)
inline const FoamDict& windowDict(const FoamDict& opt, const std::string& type)
{
    return outerKeys() ? opt : coeffsOf(opt, type);
}

// CONTROL BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED=1: the steady drivers apply every source at every iteration, its
// time window ignored, as before
inline bool steadyWindowIgnored()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED INJECTED: a steady run applies every fvOptions "
                        "source at every iteration; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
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

inline std::string zonesListed(const std::string& name, const std::string& type)
{
    return "source '" + name + "' (" + type + ") names its zones in a `cellZones` list, which OpenFOAM reads before "
           "`cellZone` and matches as patterns and groups (cellSetOption.C:115-126, :282-297); brae reads one `cellZone`";
}

inline std::string zoneNotExact(const std::string& name, const std::string& type, const std::string& zone)
{
    return "source '" + name + "' (" + type + "): No matching cellZones: (" + zone + "): the mesh has no zone of that "
           "name, and brae matches zone names exactly; OpenFOAM matches them as names, patterns and zone groups, and "
           "stops when they match none (cellSetOption.C:282-297)";
}

// the selection of a source other than the semi-implicit ones, which cellSetOptionCells resolves as cellSetOption does,
// held to what this type is gated on against OpenFOAM: one `cellZone` by its exact name (`patterns`: as a pattern or
// group too), `all` and a `cellSet` where this type takes them. The refusal, or "" (a missing or unknown selectionMode is
// selectionModeStop's). CONTROL BRAE_CONTROL_FVOPTIONS_SELECTION_PER_TYPE=1 restores the selection as before
inline std::string selectionNotGated(const std::string& name, const std::string& type, const FoamDict& co,
                                     const FoamDict& od, const std::map<std::string, std::vector<label>>& zones,
                                     bool all, bool cellSet, bool patterns)
{
    if (selectionPerType())
    {
        return std::string();
    }
    const std::string sm = co.wordOr("selectionMode", od.wordOr("selectionMode", ""));
    if (sm == "cellZone")
    {
        if (!co.wordListOr("cellZones", od.wordListOr("cellZones", {})).empty())
        {
            return zonesListed(name, type);
        }
        const std::string zn = co.wordOr("cellZone", od.wordOr("cellZone", ""));
        if (!patterns && !zn.empty() && zones.find(zn) == zones.end())
        {
            return zoneNotExact(name, type, zn);
        }
        return std::string();
    }
    if ((sm == "all" && !all) || (sm == "cellSet" && !cellSet))
    {
        const std::string taken = std::string(all ? "`all` and " : "") + "a `cellZone`" + (cellSet ? " and a `cellSet`" : "");
        return modeNotTaken(name, type, sm, taken);
    }
    return std::string();
}

// what of a semi-implicit source only simpleFoam's and pimpleFoam's rows gate (FvOptionsData::gatedForms): its U entry as
// a dictionary of Function1s (SemiImplicitSource.C:91-166), its cells a cellSet, a cellZones list or a zone matched as a
// pattern or group (cellSetOption.C:109-126, :269-300). The refusal, or ""
inline std::string semiNotGated(const std::string& name, const std::string& type, const FoamDict& co, const FoamDict& od,
                                const FoamDict* inj, const std::map<std::string, std::vector<label>>& zones)
{
    static const std::string where = " on this driver (the simpleFoam and pimpleFoam drivers take it as OpenFOAM does)";
    if (inj && inj->subDict("U"))
    {
        return "source '" + name + "' (" + type + ") writes its entry for U as a dictionary (explicit and implicit "
               "Function1s, SemiImplicitSource.C:91-166); brae reads the `U (Su Sp)` tuple form only" + where;
    }
    const std::string sm = co.wordOr("selectionMode", od.wordOr("selectionMode", ""));
    if (sm == "cellSet")
    {
        return modeNotTaken(name, type, sm, "`all` and a `cellZone`") + where;
    }
    if (sm == "cellZone")
    {
        if (!co.wordListOr("cellZones", od.wordListOr("cellZones", {})).empty())
        {
            return zonesListed(name, type) + where;
        }
        const std::string zn = co.wordOr("cellZone", od.wordOr("cellZone", ""));
        if (zones.find(zn) == zones.end())
        {
            return zoneNotExact(name, type, zn) + where;
        }
    }
    return std::string();
}

} // namespace fvoptions_detail

// cellSetOption::inTimeLimits (cellSetOptionI.H:43-52), which isActive asks each time a source is requested
// (cellSetOption.C:385): no window (timeStart < 0), or timeStart <= t <= timeStart + duration on the time's value
inline bool fvOptionsInTimeLimits(const FvOptionsData::TimeWindow& w, scalar t)
{
    return w.start < 0 || (t >= w.start && t <= w.start + w.duration);
}

// the sources their windows hold off at time t, by name, and `state`, '1' or '0' per window in fo.windows' order: a steady
// driver rebuilds its sources (readFvOptions' `off`) where the state changes from the iteration before
inline std::set<std::string> fvOptionsWindowOff(const std::vector<FvOptionsData::TimeWindow>& windows, scalar t,
                                                std::string& state)
{
    std::set<std::string> off;
    state.clear();
    for (const FvOptionsData::TimeWindow& w : windows)
    {
        const bool on = fvOptionsInTimeLimits(w, t);
        state += on ? '1' : '0';
        if (!on)
        {
            off.insert(w.name);
        }
    }
    return off;
}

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
        if (!fvoptions_detail::optionActive(opt)) continue;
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
        {   // a selectionMode cellSetOption has no name for stops OpenFOAM in Enum::get (cellSetOption.C:362)
            const std::string sm = co.wordOr("selectionMode", "");
            const std::string unknown = sm.empty() ? "" : fvoptions_detail::modeUnknown(s.first, type, sm);
            if (!unknown.empty())
            {
                pf.unsupported.push_back(unknown);
                continue;
            }
        }
        if (type == "vectorSemiImplicitSource")
        {
            const fvoptions_detail::SourceRatesDict r = fvoptions_detail::sourceRatesDict(co, opt);
            if (!r.d)
            {
                pf.unsupported.push_back("source '" + s.first + "' (" + type + ") has neither a `sources` nor an "
                                         "`injectionRateSuSp` sub-dictionary: OpenFOAM stops, \"" + r.why
                                         + "\" (SemiImplicitSource.C:556-563)");
            }
        }
        const FoamDict& wd = fvoptions_detail::windowDict(opt, type);
        // timeStart with no duration stops OpenFOAM (cellSetOption.C:438-440), before any window is held to the run
        if (type != "radiation" && wd.found("timeStart") && !wd.found("duration")
            && !fvoptions_detail::requiredKeysDefaulted())
        {
            pf.unsupported.push_back("source '" + s.first + "' (" + type + ") gives timeStart without duration: Entry "
                                     "'duration' not found in dictionary; OpenFOAM reads it with no default "
                                     "(cellSetOption.C:438-440) and stops");
            continue;
        }
        const scalar ts = wd.scalarOr("timeStart", -1e300);
        if (type != "radiation" && ts > -1e299 && ts >= scalar(0))
            pf.windows.push_back({s.first, ts, wd.scalarOr("duration", 0.0), type});
    }
    return pf;
}


// a windowed source acts only inside its window, steady iterations included (cellSetOptionI.H:43-52). A steady driver switches
// the source types in `run` by their windows (fvOptionsWindowOff); a window of any other type not covering [startTime,
// endTime] is refused, pimpleFoam's rule (gpuPimpleFoam.cu:197)
inline std::vector<std::string> steadyWindowsNotCovering(const FvOptionsData& fo, scalar startTime, scalar endTime,
                                                         const std::set<std::string>& run = {})
{
    std::vector<std::string> out;
    for (const auto& w : fo.windows)
        if (!run.count(w.type) && (w.start > startTime || w.start + w.duration < endTime))
            out.push_back("source '" + w.name + "' acts only for t in [" + std::to_string(w.start) + ", "
                          + std::to_string(w.start + w.duration) + "] (timeStart, duration; cellSetOptionI.H:43-52), the "
                          "steady iterations included, which does not cover this run [" + std::to_string(startTime) + ", "
                          + std::to_string(endTime) + "]; this driver applies it on every iteration");
    return out;
}

inline void refuseSteadyTimeWindows(const FvOptionsData& fo, const std::string& solver, scalar startTime, scalar endTime,
                                    const std::set<std::string>& run = {})
{
    const std::vector<std::string> why = steadyWindowsNotCovering(fo, startTime, endTime, run);
    if (why.empty()) return;
    std::string msg = "brae: " + solver + ": fvOptions this steady driver cannot apply:";
    for (const auto& w : why) msg += "\n  - " + w;
    throw std::runtime_error(msg);
}

// a rotorDisk read on a driver that hands none to its solver (setRotorDisk is gpuSimpleFoam's and gpuPimpleFoam's);
// OpenFOAM adds it to UEqn, rho-weighted on a compressible solver (rotorDiskSource::addSup, rotorDiskSource.C:505-532). The
// refusal, or "". CONTROL BRAE_CONTROL_ROTORDISK_DEFAULTS=1: run without it, as before
inline std::string rotorDiskNotApplied(const FvOptionsData& fo, const std::string& driver)
{
    if (!fo.rotor.active || fvoptions_detail::rotorDefaults()) return "";
    return "source '" + fo.rotorName + "' (rotorDisk): " + driver + " does not apply a rotorDisk (only the simpleFoam and "
           "pimpleFoam drivers hand one to their solver). fvOptions rotorDisk on " + driver + ": this driver does not "
           "apply the rotor's force, which OpenFOAM adds to the momentum equation (rotorDiskSource.C:505-532)";
}

// the steady drivers' source types switched by their time windows, each gated against OpenFOAM on that driver
// (fvOptions-steadyWindow, -diskWindow, -mvfWindow)
inline std::set<std::string> fvOptionsWindowsRun(const std::string& driver)
{
    if (driver == "simpleFoam") return {"vectorSemiImplicitSource", "actuationDiskSource", "meanVelocityForce"};
    if (driver == "simpleFoamV2") return {"actuationDiskSource"};
    if (driver == "rhoSimpleFoam") return {"vectorSemiImplicitSource"};
    return {};
}

// what a driver refuses of the forms readFvOptions read for it: those its rows have not gated against OpenFOAM
// (FvOptionsData::gatedForms), and on a steady driver the time windows of the types it does not switch
// (fvOptionsWindowsRun). `driver`: simpleFoam, simpleFoamV2, pimpleFoam, rhoSimpleFoam, or a developer executable's name
inline std::vector<std::string> fvOptionsNotGated(const FvOptionsData& fo, const std::string& driver, bool steady,
                                                  scalar startTime, scalar endTime)
{
    std::vector<std::string> out;
    for (const FvOptionsData::GatedForm& g : fo.gatedForms)
    {
        const bool gated = g.form == "semi" ? (driver == "simpleFoam" || driver == "pimpleFoam")
                         : g.form == "porosityPattern" || g.form == "rotorProfiles" ? driver == "simpleFoam" : false;
        if (!gated) out.push_back(g.why);
    }
    if (steady)
    {
        for (const std::string& w : steadyWindowsNotCovering(fo, startTime, endTime, fvOptionsWindowsRun(driver)))
            out.push_back(w);
    }
    return out;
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
    bool takeRadiation = false,
    const std::set<std::string>* off = nullptr)
{
    // `off`: the sources a time window holds off at the driver's time (fvOptionsWindowOff), read as absent; their
    // windows are still listed. The driver read every source at its start, and refused what it cannot apply then
    FvOptionsData fo;
    // Local copy: a cellSet resolved below is adopted into this map under its own name, so every
    // source branch can look it up exactly as it looks up a cellZone -- one lookup path, both modes.
    std::map<std::string, std::vector<label>> zones = zonesIn;
    // the cellSets selectionMode cellSet names, read from constant/polyMesh/sets by name (cellSetOption.C:269-277); a
    // cellZone of the same name is another selection and does not answer for it
    std::map<std::string, std::vector<label>> sets;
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
    const fvoptions_detail::WrittenForms written = fvoptions_detail::writtenForms(path);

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
        if (!fvoptions_detail::optionActive(opt)) continue;   // inactive -> skip (OF)
        {   // the time window, if this source sets one (-1e300 sentinel = the key is absent)
            const FoamDict& wd = fvoptions_detail::windowDict(opt, type);
            if (wd.found("timeStart") && !wd.found("duration") && type != "radiation"
                && !fvoptions_detail::requiredKeysDefaulted())
            {
                fo.unsupported.push_back("source '" + s.first + "' (" + type + "): timeStart without duration: Entry "
                                         "'duration' not found in dictionary, where OpenFOAM stops (cellSetOption.C:440)");
                continue;
            }
            const scalar ts = wd.scalarOr("timeStart", -1e300);
            if (type != "radiation" && ts > -1e299 && ts >= scalar(0))
                fo.windows.push_back({s.first, ts, wd.scalarOr("duration", 0.0), type});
        }
        if (off && off->count(s.first) && type != "radiation")
        {
            continue;
        }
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
        // every entry but `active` is read from coeffs_, the <type>Coeffs dictionary when there is one (fvOptionIO.C:31-39)
        static const FoamDict noEntries;
        const FoamDict& od = fvoptions_detail::outerKeys() ? opt : noEntries;
        // the name a selection reads: the zone of cellZone, the set of cellSet (read from its file below); none for all
        auto selZoneName = [&](const FoamDict& c, const FoamDict& o) -> std::string {
            const std::string sm = c.wordOr("selectionMode", o.wordOr("selectionMode", "all"));
            if (sm == "cellZone") return c.wordOr("cellZone", o.wordOr("cellZone", ""));
            if (sm == "cellSet")  return c.wordOr("cellSet",  o.wordOr("cellSet",  ""));
            return "";
        };
        // every source brae applies is a cellSetOption, whose constructor reads selectionMode from coeffs_ with no default
        // (cellSetOption.C:362): a source without one stops OpenFOAM, where brae ran it on every cell
        {
            const std::string stop = fvoptions_detail::selectionModeStop(co);
            if (!stop.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (" + type + "): " + stop);
                continue;
            }
        }
        // selectionMode cellSet: the set constant/polyMesh/sets/<cellSet>, read once by name for every source type
        // (cellSet(mesh_, zoneName()), cellSetOption.C:269-277). A missing file stops OpenFOAM; an empty set is a warning
        // ("No cells selected!", :339-347) and the source acts on no cells
        if (co.wordOr("selectionMode", od.wordOr("selectionMode", "all")) == "cellSet")
        {
            const std::string cs = co.wordOr("cellSet", od.wordOr("cellSet", ""));
            if (cs.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (" + type + "): Entry 'cellSet' not found in "
                                         "dictionary, where OpenFOAM stops (cellSetOption.C:112)");
                continue;
            }
            if (fvoptions_detail::cellSetAsZone())
            {
                if (zones.find(cs) == zones.end())
                {
                    const CellSelection sel = resolveCellSelection(polyMeshDir, "cellSet", cs, zones);
                    if (!sel.ok)
                    {
                        fo.unsupported.push_back("source '" + s.first + "' " + sel.reason);
                        continue;
                    }
                    zones[cs] = sel.cells;
                }
                sets[cs] = zones[cs];
            }
            else if (sets.find(cs) == sets.end())
            {
                if (!fvoptions_detail::cellSetFileExists(polyMeshDir, cs))
                {
                    fo.unsupported.push_back("source '" + s.first + "' selectionMode cellSet '" + cs + "': there is no "
                                             "constant/polyMesh/sets/" + cs + ", and OpenFOAM stops, cannot find file "
                                             "(cellSetOption.C:275; run topoSet first, or check the name)");
                    continue;
                }
                sets[cs] = readCellSet(polyMeshDir, cs);
                if (sets[cs].empty())
                {
                    std::printf("  fvOptions source '%s': cellSet %s holds no cells (OpenFOAM: \"No cells selected!\"); "
                                "the source acts on none\n", s.first.c_str(), cs.c_str());
                }
            }
        }
        // the cells a selection by name gives: a cellSet's from `sets`, a cellZone's from `zones`
        auto selPool = [&](const std::string& mode) -> const std::map<std::string, std::vector<label>>& {
            return mode == "cellSet" ? sets : zones;
        };

        if (isMvf)   // meanVelocityForce (channel-flow driver)
        {
            // OpenFOAM's constructor reads Ubar with get<vector> and `fields` with readEntry, neither with a default, and
            // stops unless `fields` names one field (meanVelocityForce.C:87, 94-100); cellSetOption reads selectionMode with
            // Enum::get, no default (cellSetOption.C:362), the zones from `cellZones (...)` or else `cellZone` (:115-126), and
            // stops with "No matching cellZones" when they match none in the mesh (:284-299). brae dropped the source without
            // a word when Ubar was not three numbers, and took every cell for a zone it did not find, for a cellSet and for a
            // missing selectionMode: the force then drove the mean over the whole domain (tests/test_mvf_selection.cu)
            const std::vector<scalar> ub = co.scalarListOr("Ubar", od.scalarListOr("Ubar", {}));
            if (ub.size() != 3)
            {
                fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce) has no Ubar vector ("
                                         + std::to_string(ub.size()) + " numbers read); OpenFOAM reads it with no default "
                                         "and stops");
                continue;
            }
            const std::vector<std::string> fields = co.wordListOr("fields", od.wordListOr("fields", {}));
            if (fields.size() != 1 || fields.front() != "U")
            {
                fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce) names " + std::to_string(fields.size())
                                         + " fields; OpenFOAM requires exactly one (it stops otherwise) and brae drives U");
                continue;
            }
            {
                const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                           polyMeshDir, written);
                if (!sel.why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce): " + sel.why);
                    continue;
                }
                // an empty selection is not the whole mesh: OpenFOAM divides by its zero volume (meanVelocityForce.C:140)
                if (!sel.all && sel.cells.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (meanVelocityForce): its selection selects no cells "
                                             "(OpenFOAM: \"No cells selected!\", then a zero volume)");
                    continue;
                }
                fo.mvfCells = sel.cells;   // empty: all, the whole domain
            }
            fo.mvfUbar = vector{ub[0], ub[1], ub[2]};
            fo.mvfRelax = co.scalarOr("relaxation", od.scalarOr("relaxation", 1.0));
            fo.mvfName = s.first;
            fo.mvfActive = true;
            ++fo.count;
            continue;
        }
        if (isFixS)   // scalarFixedValueConstraint
        {
            // the selection this type is gated on against OpenFOAM (selectionNotGated)
            if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, true, false, false);
                !gate.empty())
            {
                fo.unsupported.push_back(gate);
                continue;
            }
            const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                       polyMeshDir, written);
            if (!sel.why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (scalarFixedValueConstraint): " + sel.why);
                continue;
            }
            fo.fixScaCells = sel.cells;
            if (sel.all)
            {
                fo.fixScaCells.resize(nCells);
                for (label c = 0; c < nCells; ++c) fo.fixScaCells[c] = c;
            }
            if (fo.fixScaCells.empty()) continue;   // no cells: nothing to constrain
            const FoamDict* fvd = co.subDict("fieldValues");
            if (!fvd)
            {
                fo.unsupported.push_back("source '" + s.first + "' (scalarFixedValueConstraint): keyword fieldValues is "
                                         "undefined, where OpenFOAM stops (FixedValueConstraint.C:58)");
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
            // mode, an Enum of coeffs_ with no default, and the uniform temperature, a Function1 of coeffs_
            // (fixedTemperatureConstraint.C:57-58, :73, :83)
            const function1Detail::LiteralEntry me = function1Detail::literalEntry(co, "mode");
            const std::string mode = me.leaf && !me.leaf->empty() ? me.leaf->front()
                                   : fvoptions_detail::requiredKeysDefaulted() ? std::string("uniform")
                                   : fvoptions_detail::outerKeys() ? opt.wordOr("mode", "uniform") : std::string();
            if (mode.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (fixedTemperatureConstraint): Entry 'mode' not found "
                                         "in dictionary, where OpenFOAM stops (fixedTemperatureConstraint.C:73)");
                continue;
            }
            if (mode != "uniform" && mode != "lookup")
            {
                fo.unsupported.push_back("source '" + s.first + "' (fixedTemperatureConstraint): Lookup:mode enumeration "
                                         + mode + " is not in enumeration: (uniform lookup), where OpenFOAM stops "
                                         "(fixedTemperatureConstraint.C:57-58, :73)");
                continue;
            }
            if (mode != "uniform")
            {
                fo.unsupported.push_back("fixedTemperatureConstraint '" + s.first + "': mode '" + mode
                                         + "' -- brae supports `uniform` (lookup reads another T field)");
                continue;
            }
            fo.fixTTemp = co.scalarOr("temperature", od.scalarOr("temperature", 0.0));
            if (!(fo.fixTTemp > 0))
            {
                fo.unsupported.push_back("fixedTemperatureConstraint '" + s.first + "': needs a positive `temperature`");
                continue;
            }
            // the selection this type is gated on against OpenFOAM (selectionNotGated)
            if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, true, false, false);
                !gate.empty())
            {
                fo.unsupported.push_back(gate);
                continue;
            }
            const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                       polyMeshDir, written);
            if (!sel.why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (fixedTemperatureConstraint): " + sel.why);
                continue;
            }
            fo.fixTCells = sel.cells;
            if (sel.all)
            {
                fo.fixTCells.resize(nCells);
                for (label c = 0; c < nCells; ++c) fo.fixTCells[c] = c;
            }
            if (fo.fixTCells.empty()) continue;   // no cells: nothing to constrain
            fo.fixTActive = true;
            ++fo.count;
            continue;
        }

        if (isLimT)   // limitTemperature (clamp T into [min, max] via the energy variable)
        {
            // min and max, read from coeffs_ with no default (limitTemperature.C:96-97)
            bool missing = false;
            for (const char* k : {"min", "max"})
            {
                if (!co.found(k) && !od.found(k) && !missing && !fvoptions_detail::requiredKeysDefaulted())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (limitTemperature): Entry '" + k + "' not found in "
                                             "dictionary, where OpenFOAM stops (limitTemperature.C:96-97)");
                    missing = true;
                }
            }
            if (missing) continue;
            fo.limTMin = co.scalarOr("min", od.scalarOr("min", 0.0));
            fo.limTMax = co.scalarOr("max", od.scalarOr("max", 0.0));
            if (!(fo.limTMax > fo.limTMin))
            {
                fo.unsupported.push_back("limitTemperature '" + s.first + "': needs max > min");
                continue;
            }
            // the selection this type is gated on against OpenFOAM (selectionNotGated)
            if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, true, false, false);
                !gate.empty())
            {
                fo.unsupported.push_back(gate);
                continue;
            }
            const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                       polyMeshDir, written);
            if (!sel.why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (limitTemperature): " + sel.why);
                continue;
            }
            // an empty limTCells is the whole mesh to the solver: a selection of no cells limits nothing
            if (!sel.all && sel.cells.empty() && !fvoptions_detail::selectionPerType()) continue;
            fo.limTCells = sel.cells;
            fo.limTAllCells = sel.all;
            fo.limTActive = true;
            ++fo.count;
            continue;
        }

        if (isLim)   // limitVelocity (clamp |U| <= max)
        {
            // max, read from coeffs_ with no default (limitVelocity.C:90)
            if (!co.found("max") && !od.found("max") && fvoptions_detail::requiredKeysDefaulted())
            {
                continue;   // as before: no max, no source
            }
            if (!co.found("max") && !od.found("max"))
            {
                fo.unsupported.push_back("source '" + s.first + "' (limitVelocity): Entry 'max' not found in dictionary, "
                                         "where OpenFOAM stops (limitVelocity.C:90)");
                continue;
            }
            fo.limUMax = co.scalarOr("max", od.scalarOr("max", 0.0));
            if (fo.limUMax <= 0)
            {
                fo.unsupported.push_back("source '" + s.first + "' (limitVelocity): max " + std::to_string(fo.limUMax)
                                         + ", which OpenFOAM applies as a limit of every speed to it; brae runs max > 0");
                continue;
            }
            // the selection this type is gated on against OpenFOAM (selectionNotGated)
            if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, true, false, false);
                !gate.empty())
            {
                fo.unsupported.push_back(gate);
                continue;
            }
            const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                       polyMeshDir, written);
            if (!sel.why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (limitVelocity): " + sel.why);
                continue;
            }
            // an empty limUCells is every cell to the solver: a selection of no cells limits nothing
            if (!sel.all && sel.cells.empty()) continue;
            fo.limUCells = sel.cells;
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
            if (!co.found("UMax") && !od.found("UMax"))
            {
                fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint): Entry 'UMax' not found in "
                                         "dictionary, where OpenFOAM stops (velocityDampingConstraint.C:168)");
                continue;
            }
            fo.vdcUMax = co.scalarOr("UMax", od.scalarOr("UMax", 0.0));
            fo.vdcC = co.scalarOr("C", od.scalarOr("C", 1.0));
            const std::string field = co.wordOr("U", od.wordOr("U", "U"));
            const std::vector<std::string> names = co.wordListOr("UNames", od.wordListOr("UNames", {field}));
            if (names.size() != 1 || names.front() != "U")
            {
                fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint) damps fields other than U");
                continue;
            }
            {
                const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                           polyMeshDir, written);
                if (!sel.why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (velocityDampingConstraint): " + sel.why);
                    continue;
                }
                fo.vdcAll = sel.all;
                fo.vdcCells = sel.cells;   // empty and not all: damps nothing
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
            // diskDir a Function1 of time, Cp and Ct Function1s of mag(Uref), each evaluated at every use
            // (actuationDiskSource.C:213-215): read in every form, applied when constant, refused otherwise
            const Function1Context f1{"source '" + s.first + "' (actuationDiskSource): ", caseDir};
            if (fvoptions_detail::function1Unread())
            {
                (void)co.scalarListOr("diskDir", {});
            }
            const auto dirF = function1New<vector>("diskDir", co, f1, true);
            bool curved = !dirF->constantInX();
            vector dirGiven{1, 0, 0};
            if (curved)
            {
                fo.unsupported.push_back("source '" + s.first + "' has actuationDiskSource diskDir as a non-constant "
                                         "Function1 ('" + std::string(dirF->typeName()) + "'); brae evaluates only a "
                                         "constant");
            }
            else
            {
                const vector d = dirF->value(0);
                const scalar m = std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z);
                dirGiven = d;
                if (m > 0) disk.diskDir = vector{d.x/m, d.y/m, d.z/m};
            }
            disk.area = co.scalarOr("diskArea", 0.0);
            scalar Cp = 0;
            scalar Ct = 0;
            for (const char* key : {"Cp", "Ct"})
            {
                const auto f = function1New<scalar>(key, co, f1, true);
                if (f->constantInX())
                {
                    (std::string(key) == "Cp" ? Cp : Ct) = f->value(0);
                    continue;
                }
                curved = true;
                fo.unsupported.push_back(
                    "source '" + s.first + "' has actuationDiskSource " + key + " as a non-constant "
                    "Function1 ('" + std::string(f->typeName()) + "'); brae evaluates only a constant");
            }
            if (curved) continue;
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
                // the selection this type is gated on against OpenFOAM (selectionNotGated)
                if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, false, true, false);
                    !gate.empty())
                {
                    fo.unsupported.push_back(gate);
                    continue;
                }
                const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                           polyMeshDir, written);
                if (!sel.why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (actuationDiskSource): " + sel.why);
                    continue;
                }
                disk.diskCells = sel.cells;
                if (sel.all)
                {
                    disk.diskCells.resize(nCells);
                    for (label c = 0; c < nCells; ++c) disk.diskCells[c] = c;
                }
            }
            if (disk.diskCells.empty()) continue;   // no cells: no force
            // a direction below SMALL stops OpenFOAM where the force is first computed (actuationDiskSource.C:235-250)
            const scalar dirMag = std::sqrt(dirGiven.x*dirGiven.x + dirGiven.y*dirGiven.y + dirGiven.z*dirGiven.z);
            if (dirMag < 1e-15 && !fvoptions_detail::diskDirZeroRuns())
            {
                char dirText[160];
                std::snprintf(dirText, sizeof dirText, "(%g %g %g)", static_cast<double>(dirGiven.x),
                              static_cast<double>(dirGiven.y), static_cast<double>(dirGiven.z));
                throw std::runtime_error("brae: source '" + s.first + "' (actuationDiskSource): Actuator disk "
                                         "surface-normal vector is zero: " + std::string(dirText) + ", where OpenFOAM "
                                         "stops (actuationDiskSource.C:235-250)");
            }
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
            else if (fvoptions_detail::cellSetAsZone())   // cellSet/cellZone monitor, a zone of the name, as before
            {
                const auto it = zones.find(co.wordOr("cellSet", co.wordOr("cellZone", "")));
                if (it != zones.end()) disk.monitorCells = it->second;
            }
            else   // monitorMethod cellSet: cellSet(mesh_, zoneName()), the selection's name read as a set (actuationDiskSource.C:146-152)
            {
                const std::string mn = selZoneName(co, od);
                if (sets.find(mn) == sets.end() && fvoptions_detail::cellSetFileExists(polyMeshDir, mn))
                {
                    sets[mn] = readCellSet(polyMeshDir, mn);
                }
                const auto it = sets.find(mn);
                if (it == sets.end())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (actuationDiskSource) monitors the cellSet '" + mn
                                             + "', and there is no constant/polyMesh/sets/" + mn + ": OpenFOAM stops, "
                                             "cannot find file (actuationDiskSource.C:146-152)");
                    continue;
                }
                disk.monitorCells = it->second;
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
            if (fo.rotor.active)
            {
                fo.unsupported.push_back("source '" + s.first + "': a 2nd rotorDisk -- brae keeps only one");
                continue;
            }
            RotorDiskParams& rp = fo.rotor;
            const bool asBefore = fvoptions_detail::rotorDefaults();
            if (!asBefore)
            {
                // every entry OpenFOAM requires, each blade section's own profile (fvoptions_detail::readRotorDisk)
                RotorDiskParams read;
                const std::string stop = fvoptions_detail::readRotorDisk(co, read);
                if (!stop.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (rotorDisk): " + stop);
                    continue;
                }
                rp = read;
                const std::size_t nProfiles = read.profStart.empty() ? 1 : read.profStart.size() - 1;
                if (nProfiles > 1)
                {
                    fo.gatedForms.push_back({"rotorProfiles", "source '" + s.first + "' (" + type + ") has "
                                             + std::to_string(nProfiles) + " profiles; OpenFOAM maps each blade section "
                                             "to the profile it names (profileModelList.C:72-114), which brae applies on "
                                             "the default simpleFoam driver only"});
                }
            }
            else
            {
                constexpr scalar PI = 3.14159265358979323846;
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
                // profiles: the first profile sub-dict, data = list of (alpha Cd Cl) -> groups of 3 (alpha deg->rad)
                if (const FoamDict* pf = co.subDict("profiles"))
                {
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
            }
            {
                // the selection this type is gated on against OpenFOAM (selectionNotGated)
                if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, false, true, false);
                    !gate.empty())
                {
                    fo.unsupported.push_back(gate);
                    continue;
                }
                const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                           polyMeshDir, written);
                if (!sel.why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (rotorDisk): " + sel.why);
                    continue;
                }
                rp.cells = sel.cells;
                if (sel.all)
                {
                    rp.cells.resize(nCells);
                    for (label c = 0; c < nCells; ++c) rp.cells[c] = c;
                }
            }
            // a selection of no cells is OpenFOAM's warning, and the rotor acts on none; an empty blade or profile list is
            // its stop, read above (CONTROL BRAE_CONTROL_ROTORDISK_DEFAULTS=1: dropped without a word, as before)
            if (rp.cells.empty() || rp.bladeR.empty() || rp.pAlpha.empty()) continue;
            rp.active = true;
            if (fo.rotorName.empty()) fo.rotorName = s.first;
            ++fo.count;
            continue;
        }

        if (isPor)   // explicitPorositySource (DarcyForchheimer)
        {
            // the selection this type is gated on against OpenFOAM (selectionNotGated): `all` or one `cellZone`, which the
            // porosity's zone then matches as a pattern or group (porosityModel.C:94-120), on simpleFoam's rows alone
            if (const std::string gate = fvoptions_detail::selectionNotGated(s.first, type, co, od, zones, true, false, true);
                !gate.empty())
            {
                fo.unsupported.push_back(gate);
                continue;
            }
            {
                const std::string zn = co.wordOr("cellZone", od.wordOr("cellZone", ""));
                if (!zn.empty() && zones.find(zn) == zones.end() && !fvoptions_detail::selectionPerType())
                {
                    fo.gatedForms.push_back({"porosityPattern", fvoptions_detail::zoneNotExact(s.first, type, zn)});
                }
            }
            const std::string pm = co.wordOr("type", "");
            if (pm != "DarcyForchheimer" && pm != "fixedCoeff")   // powerLaw would silently apply ZERO resistance
            {
                fo.unsupported.push_back("porosity source '" + s.first + "' uses model '" + pm
                                         + "' -- brae supports DarcyForchheimer and fixedCoeff");
                continue;
            }
            // the source's own selection, then the porosity model's zone (explicitPorositySource.C:57-62,
            // porosityModel.C:94-120): the resistance acts on the zones the zone's name matches
            std::vector<label> porCells;
            {
                const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets,
                                                                                           polyMeshDir, written);
                std::string why = sel.why;
                if (why.empty() && fvoptions_detail::selectionPerType())
                {
                    const auto it = zones.find(co.wordOr("cellZone", ""));
                    if (it != zones.end()) porCells = it->second;
                }
                else if (why.empty())
                {
                    fvoptions_detail::porosityZoneCells(co, sel, zones, polyMeshDir, written, porCells, why);
                }
                if (!why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (explicitPorositySource): " + why);
                    continue;
                }
            }
            if (porCells.empty()) continue;   // a zone of no cells: no resistance
            if (pm == "fixedCoeff")
            {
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
                fo.porCells = porCells;
                if (fo.porActive) fo.unsupported.push_back("source '" + s.first + "': a 2nd explicitPorositySource -- brae keeps only one");
                fo.porActive = true;
                fo.porFixed  = true;
                fo.porName   = s.first;
                ++fo.count;
                continue;
            }
            const FoamDict* dfp = co.subDict("DarcyForchheimerCoeffs");
            const FoamDict& df = dfp ? *dfp : co;
            // d/f are dimensionedVectors: "d  d [dims] (vx vy vz)"; the value vector is the LAST 3 numbers.
            auto last3 = [](const std::vector<scalar>& a) -> vector
            {
                return a.size() >= 3 ? vector{a[a.size()-3], a[a.size()-2], a[a.size()-1]} : vector{0,0,0};
            };
            fo.porD = adjustNeg(last3(df.scalarListOr("d", {})));
            fo.porF = adjustNeg(last3(df.scalarListOr("f", {})));
            fo.porCells = porCells;
            if (fo.porActive) fo.unsupported.push_back("source '" + s.first + "': a 2nd explicitPorositySource -- brae keeps only one");
            fo.porActive = true;
            fo.porName   = s.first;
            ++fo.count;
            continue;
        }

        // selection: the cellSetOption's, as every other source type selects (fvoptions_detail::cellSetOptionCells,
        // cellSetOption.C:62-139, :193-347): all cells, a cellSet read from its file, or the cellZones the names match
        const std::string selMode = co.wordOr("selectionMode", od.wordOr("selectionMode", "all"));
        std::vector<label> cells;
        if (!fvoptions_detail::cellSetSkipped() && !fvoptions_detail::cellZonesExact())
        {
            const fvoptions_detail::Selection sel = fvoptions_detail::cellSetOptionCells(co, opt, zones, sets, polyMeshDir,
                                                                                       written, false);
            if (!sel.why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (" + type + "): " + sel.why);
                continue;
            }
            cells = sel.cells;
            if (sel.all)
            {
                cells.resize(nCells);
                for (label c = 0; c < nCells; ++c)
                    cells[c] = c;
            }
        }
        else
        {
        // the semi-implicit sources' own selection, as before, under BRAE_CONTROL_FVOPTIONS_CELLSET_SKIPPED and
        // BRAE_CONTROL_FVOPTIONS_CELLZONES_EXACT, which restore its two forms
        bool selected = selMode == "all";
        if (selMode == "cellZone" && !fvoptions_detail::cellSetSkipped() && !fvoptions_detail::cellZonesExact())
        {
            std::string why;
            fvoptions_detail::selectCellZones(co, zones, polyMeshDir, written, cells, why);
            if (!why.empty())
            {
                fo.unsupported.push_back("source '" + s.first + "' (" + type + "): " + why);
                continue;
            }
            selected = true;
        }
        const std::vector<std::string> zoneList = selMode == "cellZone" && !fvoptions_detail::cellSetSkipped()
                                                          && fvoptions_detail::cellZonesExact()
                                                ? co.wordListOr("cellZones", {}) : std::vector<std::string>();
        if (!selected && !zoneList.empty())
        {
            // cellZones before cellZone, the union of the zones by exact name, each required, as before
            std::set<label> all;
            selected = true;
            for (const std::string& zn : zoneList)
            {
                const auto it = zones.find(zn);
                selected = selected && it != zones.end();
                if (it != zones.end()) all.insert(it->second.begin(), it->second.end());
            }
            if (selected) cells.assign(all.begin(), all.end());
        }
        else if (!selected && (selMode == "cellZone" || (selMode == "cellSet" && !fvoptions_detail::cellSetSkipped())))
        {
            const std::string zn = co.wordOr(selMode, od.wordOr(selMode, ""));
            const auto& pool = selPool(selMode);
            const auto it = pool.find(zn);
            selected = it != pool.end();
            if (selected) cells = it->second;
        }
        if (!selected && !fvoptions_detail::cellSetSkipped())
        {
            fo.unsupported.push_back("source '" + s.first + "' (" + type + ") selects its cells by `selectionMode "
                                     + selMode + "`, a selection brae does not resolve here");
            continue;
        }
        if (cells.empty() && selMode == "all")
        {
            cells.resize(nCells);
            for (label c = 0; c < nCells; ++c)
                cells[c] = c;
        }
        }
        // what of this source only simpleFoam's and pimpleFoam's rows gate against OpenFOAM (fvOptionsNotGated)
        if (isVec)
        {
            const std::string g = fvoptions_detail::semiNotGated(s.first, type, co, od,
                                                                 fvoptions_detail::sourceRatesDict(co, opt).d, zones);
            if (!g.empty()) fo.gatedForms.push_back({"semi", g});
        }
        if (cells.empty()) continue;

        // volumeMode has no default, a word of coeffs_ found literally (SemiImplicitSource.C:534, Enum.C:156-175)
        std::string volumeMode = co.wordOr("volumeMode", od.wordOr("volumeMode", "specific"));
        if (isVec && !fvoptions_detail::volumeModeDefaulted())
        {
            const function1Detail::LiteralEntry vm = function1Detail::literalEntry(co, "volumeMode");
            const std::string who = "brae: source '" + s.first + "' (" + type + "): ";
            if (vm.sub)
            {
                throw std::runtime_error(who + "Attempt to return stream of primitives from a dictionary entry "
                                         "volumeMode, where OpenFOAM stops (dictionaryEntry.C:70-79)");
            }
            if (!vm.leaf || vm.leaf->empty())
            {
                throw std::runtime_error(who + "Entry 'volumeMode' not found in dictionary, where OpenFOAM stops "
                                         "(SemiImplicitSource.C:534, dictionaryTemplates.C:325-330)");
            }
            volumeMode = vm.leaf->front();
            if (volumeMode != "absolute" && volumeMode != "specific")
            {
                throw std::runtime_error(who + "Lookup:volumeMode enumeration " + volumeMode + " is not in "
                                         "enumeration: 2(absolute specific), where OpenFOAM stops (Enum.C:164-171)");
            }
        }
        const bool absolute = volumeMode == "absolute";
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
        const fvoptions_detail::SourceRatesDict rates = fvoptions_detail::sourceRatesDict(co, opt);
        const FoamDict* inj = rates.d;
        if (!inj)
        {
            fo.unsupported.push_back("source '" + s.first + "' (" + type + ") has neither a `sources` nor an "
                                     "`injectionRateSuSp` sub-dictionary: OpenFOAM stops, \"" + rates.why
                                     + "\" (SemiImplicitSource.C:556-563)");
            continue;
        }

        if (isVec)   // momentum: field "U"
        {
            vector Su{0, 0, 0};
            scalar Sp = 0;
            const FoamDict::Answer u = inj->answer("U", false);
            if (u.found && u.block && u.ordered && !fvoptions_detail::function1Unread())
            {
                const std::string why = fvoptions_detail::sourceRates(*inj->subDict("U"), "source '" + s.first + "' U: ",
                                                                      "U", caseDir, rates.keyExplicit,
                                                                      rates.keyImplicit, Su, Sp);
                if (!why.empty())
                {
                    fo.unsupported.push_back("source '" + s.first + "' (" + type + ") U: " + why);
                    continue;
                }
            }
            else
            {
                const std::vector<scalar> n = fvoptions_detail::suSpNumbers(*inj, "U");
                // the tuple `U ((Sx Sy Sz) Sp)` is four numbers; another count is a form brae does not read
                if (!n.empty() && n.size() != 4)
                {
                    fo.unsupported.push_back("source '" + s.first + "' (" + type + ") gives " + std::to_string(n.size())
                                             + " numbers for U; brae reads the `U ((Sx Sy Sz) Sp)` tuple form only");
                    continue;
                }
                Su = vector{n.size() > 0 ? n[0] : 0.0, n.size() > 1 ? n[1] : 0.0, n.size() > 2 ? n[2] : 0.0};
                Sp = n.size() > 3 ? n[3] : 0.0;
            }
            ++fo.count;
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
            ++fo.count;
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
