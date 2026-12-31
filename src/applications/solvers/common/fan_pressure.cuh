#pragma once
// fanPressure: read the fan curve and the patch's operating parameters out of the case.
//
// OF's fanPressureFvPatchScalarField::updateCoeffs computes the patch's volumetric flow rate, looks up the
// fan's pressure rise at that rate, and hands totalPressure a shifted p0:
//     dir         = -1 for `direction in`, +1 for `out`   (2*ffd - 1, ffdIn = 0)
//     volFlowRate = dir*sum(phi_patch)
//     p0_eff      = p0 - dir*fanCurve(max(volFlowRate, 0))
// The FACE treatment is then plain totalPressure, which brae already has, so all that is needed here is
// the curve and the sign.
//
// The curve arrives as a Function1 `table`, and the tutorial writes it as an external file
// (`fanCurve { type table; file "<constant>/FluxVsdP.dat"; }`). brae's Function1 builds inline tables
// only, so the file form is read here instead -- this runs in the DRIVER, which knows the case directory
// and can expand `<constant>`; the field parser does not and must not need to.
#include "foam_dict.cuh"
#include "function1_new.cuh"   // rpm and dm in every Function1 form (function1New)
#include "fv_patch.cuh"
#include "patch_entry_lookup.cuh"   // findPatchDict: the entry the field read gives the patch
#include "device_simple_foam.cuh"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iterator>

namespace brae {

// Parse "((x0 y0) (x1 y1) ...)" -- the body of an OF table, from a file or an inline entry. Anything that
// is not a number or a bracket is ignored, which is how OF's own token reader treats the comments these
// files usually carry.
inline std::vector<std::pair<scalar, scalar>> parseFanTable(const std::string& text)
{
    std::vector<scalar> nums;
    std::string t = text;
    for (char& c : t) if (c == '(' || c == ')' || c == ',' || c == ';') c = ' ';
    // strip // comments
    std::istringstream ls(t);
    std::string line, cleaned;
    while (std::getline(ls, line))
    {
        const std::size_t c = line.find("//");
        cleaned += (c == std::string::npos ? line : line.substr(0, c));
        cleaned += '\n';
    }
    std::istringstream ws(cleaned);
    std::vector<std::string> words;
    for (std::string w; ws >> w; ) words.push_back(w);
    joinSignApart(words);
    std::string joined;
    for (const std::string& w : words) joined += w + ' ';
    std::istringstream is(joined);
    scalar v;
    while (is >> v) nums.push_back(v);
    std::vector<std::pair<scalar, scalar>> out;
    for (std::size_t i = 0; i + 1 < nums.size(); i += 2) out.push_back({nums[i], nums[i+1]});
    return out;
}

// An inline table entry's tokens, `table [N] ( (x y) ... )` (Table.C:44-56, ListIO.C): the leading word and a
// list size are not data. In the order given, as parseFanTable keeps it: TableBase::initialise stops on a rate that does
// not increase (fanCurveInOrder), where these two sorted the points and ran.
inline std::vector<std::pair<scalar, scalar>> parseFanTableTokens(const std::vector<std::string>& toks)
{
    std::size_t k = 0;
    if (k < toks.size() && toks[k] == "table") ++k;
    if (k + 1 < toks.size() && toks[k] != "(" && toks[k + 1] == "(") ++k;   // a list size
    std::vector<scalar> nums;
    for (; k < toks.size(); ++k)
    {
        if (toks[k] == "(" || toks[k] == ")") continue;
        std::size_t used = 0;
        const scalar v = std::stod(toks[k], &used);
        if (used != toks[k].size())
            throw std::runtime_error("brae: fanPressure: the inline fanCurve table holds `" + toks[k]
                                     + "`, which is not a number.");
        nums.push_back(v);
    }
    std::vector<std::pair<scalar, scalar>> out;
    for (std::size_t i = 0; i + 1 < nums.size(); i += 2) out.push_back({nums[i], nums[i+1]});
    return out;
}

// TableBase::initialise (TableBase.C:110-137): every rate after the first above the one before it, or OpenFOAM stops with
// "out-of-order value: <x> at index <i>"
inline void fanCurveInOrder(const std::vector<std::pair<scalar, scalar>>& curve, const std::string& patch)
{
    for (std::size_t i = 1; i < curve.size(); ++i)
    {
        if (curve[i].first <= curve[i - 1].first)
        {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", static_cast<double>(curve[i].first));
            throw std::runtime_error("brae: fanPressure on patch " + patch + ": its fan curve has an out-of-order value: "
                                     + buf + " at index " + std::to_string(i) + " (TableBase.C:110-137, OpenFOAM stops "
                                     "on it).");
        }
    }
}

// A fan's Function1<scalar> of time from its patch dictionary (Function1<scalar>::New, Function1New.C): a bare value,
// `constant <v>`, an inline `table [N]((x y) ...)` or `polynomial [N]((c e) ...)` read here as before; every other form
// (a dictionary entry, `<key> <type>;` with its <key>Coeffs, a table's file forms, a sine, a ramp, ...) by the shared
// parser (function1New) as Function1New.C:36-150 selects it; required (no default). `tokens` keeps the entry as read
inline Function1 readFanFunction1(
    const FoamDict& b,
    const std::string& key,
    const std::string& who,
    std::vector<std::string>& tokens,
    const std::string& caseDir)
{
    const std::vector<std::string>* v = b.find(key);
    const bool dictEntry = (!v || v->empty()) && b.subDict(key);
    const bool typeWord = v && v->size() == 1 && function1Detail::isWordToken(v->front());
    if (dictEntry || typeWord)
    {
        Function1Context ctx;
        ctx.who = who;
        ctx.caseDir = caseDir;
        if (v)
        {
            tokens = *v;
        }
        return Function1::general(function1New<scalar>(key, b, ctx, true));
    }
    if (!v || v->empty())
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing (Function1<scalar>::New).");
    }
    tokens = *v;
    std::size_t used = 0;
    const std::string& w0 = v->front();
    if (v->size() == 1 || (v->size() == 2 && w0 == "constant"))
    {
        const std::string& num = v->back();
        scalar x = 0;
        try
        {
            x = std::stod(num, &used);
        }
        catch (const std::exception&)
        {
            used = 0;
        }
        if (used != num.size() || used == 0)
        {
            throw std::runtime_error(who + "`" + key + "` holds `" + num + "`, which is not a number; brae reads a "
                                     "Function1 of time as `constant <v>`, a bare value, an inline table or a "
                                     "polynomial.");
        }
        return Function1::constant(x);
    }
    if (w0 == "table" || w0 == "polynomial")
    {
        std::vector<std::string> t = *v;
        t.front() = "table";
        std::vector<std::pair<scalar, scalar>> pts = parseFanTableTokens(t);
        return w0 == "table" ? Function1::table(std::move(pts)) : Function1::polynomial(std::move(pts));
    }
    throw std::runtime_error(who + "`" + key + " " + w0 + " ...` is a Function1 brae does not read here; it reads "
                             "`constant <v>`, a bare value, an inline table or a polynomial.");
}

// One entry per patch whose p field says `type fanPressure`. timeDir is the directory the p field was
// read from, so a restart picks up the same boundary specification the run is actually using.
inline std::vector<DeviceSimpleSolver::FanPressure> collectFanPressure(
    const std::string& caseDir,
    const std::string& timeDir,
    const std::vector<FvPatch>& patches)
{
    std::vector<DeviceSimpleSolver::FanPressure> out;
    const std::string pPath = timeDir + "/p";
    { std::ifstream f(pPath); if (!f.good()) { std::ifstream g(pPath + ".gz"); if (!g.good()) return out; } }
    const FoamDict pd = readDict(pPath);
    const FoamDict* bf = pd.subDict("boundaryField");
    if (!bf) return out;

    label start = 0;
    for (const FvPatch& fp : patches)
    {
        if (isCoupledInterfaceType(fp.type)) continue;   // DeviceBoundary order skips these
        const FoamDict* b = findPatchDict(*bf, fp);
        if (b && b->wordOr("type", "") == "fanPressure")
        {
            DeviceSimpleSolver::FanPressure e;
            e.start = start;
            e.count = fp.size;
            // p0 has no default (fanPressure is a totalPressure: totalPressureFvPatchScalarField.C:67); this read 0
            // without one, which is how brae's writer left fanPressure patches until 2026-11-19
            if (!b->find("p0"))
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + " has no `p0` entry, which OpenFOAM "
                                         "requires (fanPressure is a totalPressure). brae wrote p0 as `inletValue` "
                                         "before 2026-11-19: rename that entry to `p0`.");
            e.p0    = b->scalarOr("p0", 0.0);
            // `direction` has no default: the dictionary constructor reads it with fanFlowDirectionNames_.get
            // (fanPressureFvPatchScalarField.C:91), and OpenFOAM stops when it is missing. brae took `in`.
            if (!b->find("direction"))
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + " has no `direction` entry, which "
                                         "OpenFOAM requires (`in` or `out`, fanPressureFvPatchScalarField.C:91).");
            const std::string dirw = b->wordOr("direction", "in");
            if (dirw != "in" && dirw != "out")
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + " has direction '" + dirw
                                         + "'; OpenFOAM allows only `in` or `out`.");
            e.dir = (dirw == "out") ? scalar(1) : scalar(-1);   // OF: 2*ffd - 1, ffdIn = 0
            // nonDimensional is a bool read through Switch (getOrDefault, fanPressureFvPatchScalarField.C:92): `on`,
            // `yes`, `y`, `t`, `1` and `any` switch it on as `true` does. Only the literal `true` was refused here, so
            // the other spellings ran the dimensional curve with rpm and dm unread (WP0 audit, 2026-12-14)
            bool nonDimensional = false;
            try
            {
                const std::vector<std::string>* nd = b->find("nonDimensional");
                nonDimensional = FoamDict::switchAt(b->wordOr("nonDimensional", "false"), "nonDimensional",
                                                    nd && b->leafQuoted(nd), nd ? b->leafSign(nd) : 0);
            }
            catch (const std::exception& x)
            {
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + ": " + x.what()
                                         + " (fanPressureFvPatchScalarField.C:92).");
            }
            // ...and with it rpm and dm, Function1s of time (fanPressureFvPatchScalarField.C:109-113), which rescale the
            // flow rate and the curve's rise (:184-212, FanNonDimensional; unit VTP)
            e.nonDimensional = nonDimensional;
            if (nonDimensional)
            {
                const std::string who = "brae: fanPressure on patch " + fp.name + " (nonDimensional): ";
                e.nd.rpm = readFanFunction1(*b, "rpm", who, e.rpmTokens, caseDir);
                e.nd.dm = readFanFunction1(*b, "dm", who, e.dmTokens, caseDir);
            }
            // The curve: Function1<scalar>::New("fanCurve", dict) (fanPressureFvPatchScalarField.C:106) builds the table
            // on its coefficients -- fanCurve's own dictionary (`fanCurve { type table; file ...; }`, as cases write it),
            // fanCurveCoeffs beside `fanCurve table;` (as OpenFOAM writes it, Function1::writeData), and beside an inline
            // `fanCurve table ((0 0) (0.01 20));` fanCurveCoeffs when the patch has one, else the patch dictionary
            // (Function1New.C:123-132). Table takes its points from there: the inline list (Table.C:44-56, from the
            // patch dictionary only), else `file`, else `values` (:57-80); and the table's outOfBounds and
            // interpolationScheme too (TableBase.C:69-86). A `file` in the patch dictionary is the older form: a tableFile
            // built on the patch dictionary, fanCurve unread (fanPressureFvPatchScalarField.C:96-104). This read the
            // inline list beside a fanCurveCoeffs, fanCurve beside a patch `file`, and neither key.
            const FoamDict* coeffs = nullptr;
            const std::vector<std::string>* inlineCurve = nullptr;
            std::string ftype;
            if (b->find("file"))
            {
                coeffs = b;
                ftype = "tableFile";
            }
            else if (const FoamDict* fd = b->subDict("fanCurve"))
            {
                // its `type` is mandatory (Function1New.C:56-66, no redirect type); this took a table without one
                if (!fd->find("type"))
                    throw std::runtime_error("brae: fanPressure on patch " + fp.name + ": its fanCurve dictionary has "
                                             "no `type`: Entry 'type' not found (Function1New.C:56-66), and OpenFOAM "
                                             "stops on it.");
                coeffs = fd;
                ftype = fd->wordOr("type", "table");
            }
            else if (const std::vector<std::string>* v = b->find("fanCurve"); v && !v->empty())
            {
                ftype = v->front();
                coeffs = b->subDict("fanCurveCoeffs");
                if (!coeffs && v->size() > 1)
                {
                    coeffs = b;
                    inlineCurve = v;
                }
            }
            if (!coeffs)
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + " has no `fanCurve` entry (neither "
                                         "`fanCurve { ... }` nor `fanCurve <type>;` with `fanCurveCoeffs { ... }`).");
            if (ftype != "table" && ftype != "tableFile")
                throw std::runtime_error("brae: fanPressure on patch " + fp.name + " has fanCurve type '"
                                         + ftype + "'; only `table` is implemented.");
            std::string file = inlineCurve ? std::string() : coeffs->wordOr("file", "");
            if (inlineCurve)
            {
                e.curve = parseFanTableTokens(*inlineCurve);
            }
            else if (!file.empty())
            {
                for (char& c : file) if (c == '"') c = ' ';
                const std::size_t a = file.find_first_not_of(" \t");
                const std::size_t z = file.find_last_not_of(" \t");
                file = (a == std::string::npos) ? "" : file.substr(a, z - a + 1);
                // a quoted name reaches here as written, its `$` names unexpanded, and the table expands them where it
                // opens the file (Table.C:59-64, TableFile.C:45-49, fileName::expand): $FOAM_CASE the case's absolute
                // path, another name the environment's
                // CONTROL BRAE_CONTROL_FAN_FILE_UNEXPANDED=1: the name opened as written, as before
                // ...and a name without one its leading <case>, <constant> or <system> only (stringOps.C:75-126, :186-219)
                // CONTROL BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE=1: a `<constant>` anywhere in it, as before
                const bool dollar = file.find('$') != std::string::npos;
                bool expanded = false;
                if (dollar
                    && !dictControl("BRAE_CONTROL_FAN_FILE_UNEXPANDED", "fanPressure opens its file name as written"))
                {
                    Function1Context fc;
                    fc.who = "fanPressure on patch " + fp.name + ": ";
                    fc.caseDir = std::filesystem::absolute(caseDir).lexically_normal().string();
                    file = function1Detail::expandFileName(file, fc);
                    expanded = true;
                }
                else if (!dollar && !function1Detail::fileNameTagsAnywhere())
                {
                    file = function1Detail::expandLeadingFileTag(
                        file, std::filesystem::absolute(caseDir).lexically_normal().string());
                    expanded = true;
                }
                const std::string tag = "<constant>";
                const std::size_t k = expanded ? std::string::npos : file.find(tag);
                if (k != std::string::npos) file.replace(k, tag.size(), caseDir + "/constant");
                else if (!file.empty() && file[0] != '/') file = caseDir + "/" + file;
                std::ifstream tf(file);
                if (!tf) throw std::runtime_error("brae: fanPressure on patch " + fp.name
                                                  + " -- cannot read fanCurve file " + file);
                const std::string txt((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
                e.curve = parseFanTable(txt);
            }
            else
            {
                // `values ((0 20) (0.0023 10) ...)`, or `values N (...)` as OpenFOAM writes it (Table.C:116,
                // a List's size first). scalarListOr returned EVERY number, the size included, so a restart from
                // OpenFOAM's own write read `values 2 ((0 0) (0.01 20))` as the points (2 0) (0 0.01).
                const std::vector<std::string>* v = coeffs->find("values");
                if (!v || ftype == "tableFile")
                    throw std::runtime_error("brae: fanPressure on patch " + fp.name + ": its fan curve has no `"
                                             + std::string(ftype == "tableFile" ? "file" : "values") + "` where "
                                             "OpenFOAM reads the table (Table.C:57-80; TableFile.C: `file`), and "
                                             "OpenFOAM stops on it.");
                std::vector<std::string> toks{"table"};
                toks.insert(toks.end(), v->begin(), v->end());
                e.curve = parseFanTableTokens(toks);
            }
            fanCurveInOrder(e.curve, fp.name);
            e.keys = readTableKeys(coeffs->wordOr("outOfBounds", ""), coeffs->wordOr("interpolationScheme", ""),
                                   "fanPressure on patch " + fp.name);

            if (e.curve.size() < 2)
                throw std::runtime_error("brae: fanPressure on patch " + fp.name
                                         + " -- the fan curve has fewer than two points, so there is nothing to "
                                           "interpolate. Check the `fanCurve` entry.");
            out.push_back(std::move(e));
        }
        start += fp.size;
    }
    return out;
}

// OF fixedMeanFvPatchField::updateCoeffs, as a pure function over ONE patch, so the solver and its test
// share a single copy of the formula:
//     mean = sum(magSf*psi)/sum(magSf)
//     |target| > SMALL and |mean| > 0.5*|target| : psi *= |target|/|mean|   (SCALE -- matches the
//                                                                           MAGNITUDE, keeps psi's sign)
//     otherwise                                  : psi += (target - mean)   (SHIFT)
// psi is the patchInternalField (the adjacent cell values); out may alias nothing.
inline void applyFixedMean(scalar target, const scalar* magSf, const scalar* psi, label n, scalar* out)
{
    scalar sA = 0, sV = 0;
    for (label i = 0; i < n; ++i) { sA += magSf[i]; sV += magSf[i]*psi[i]; }
    if (!(sA > scalar(0))) return;
    const scalar mean = sV / sA;
    const bool scaleIt = std::fabs(target) > scalar(1e-15)
                      && std::fabs(mean)   > scalar(0.5)*std::fabs(target);
    for (label i = 0; i < n; ++i)
        out[i] = scaleIt ? psi[i]*std::fabs(target)/std::fabs(mean) : psi[i] + (target - mean);
}

// fixedMean, same family: a boundary condition whose per-step value the DRIVER has to read out of the
// case, because the field parser has no case directory and no way to know which field it belongs to.
//
// brae recomputes it for the PRESSURE field only, which is where OF's tutorials use it. On any other
// field the patch would be built as a plain fixedValue and never updated -- a frozen boundary where the
// case asked for a maintained mean -- so that is refused rather than run.
inline std::vector<DeviceSimpleSolver::FixedMean> collectFixedMean(
    const std::string& timeDir,
    const std::vector<FvPatch>& patches,
    const std::vector<std::string>& otherFields)
{
    std::vector<DeviceSimpleSolver::FixedMean> out;
    for (const std::string& f : otherFields)
    {
        const std::string path = timeDir + "/" + f;
        { std::ifstream a(path); if (!a.good()) { std::ifstream g(path + ".gz"); if (!g.good()) continue; } }
        const FoamDict d = readDict(path);
        const FoamDict* bf = d.subDict("boundaryField");
        if (!bf) continue;
        for (const FvPatch& fp : patches)
        {
            const FoamDict* b = findPatchDict(*bf, fp);
            if (b && b->wordOr("type", "") == "fixedMean")
                throw std::runtime_error(
                    "brae: patch " + fp.name + " of field " + f + " is `fixedMean`, which brae maintains "
                    "for the pressure only. On any other field it would be built as a plain fixedValue "
                    "and frozen at its initial value, so the prescribed mean would silently not hold.");
        }
    }
    const std::string pPath = timeDir + "/p";
    { std::ifstream a(pPath); if (!a.good()) { std::ifstream g(pPath + ".gz"); if (!g.good()) return out; } }
    const FoamDict pd = readDict(pPath);
    const FoamDict* bf = pd.subDict("boundaryField");
    if (!bf) return out;
    label start = 0;
    for (const FvPatch& fp : patches)
    {
        if (isCoupledInterfaceType(fp.type)) continue;   // DeviceBoundary order skips these
        const FoamDict* b = findPatchDict(*bf, fp);
        if (b && b->wordOr("type", "") == "fixedMean")
        {
            DeviceSimpleSolver::FixedMean e;
            e.start = start;
            e.count = fp.size;
            // meanValue is a Function1 that OpenFOAM requires (Function1::New("meanValue", dict)). A constant -- a bare
            // number, or `constant <number>` -- is what brae holds; anything else (a table, a sine, a missing entry) was
            // read as its last token or as 0, so it stops here by name.
            const std::vector<std::string>* mv = b->find("meanValue");
            const bool bare = mv && mv->size() == 1;
            const bool constantForm = mv && mv->size() == 2 && mv->front() == "constant";
            std::size_t used = 0;
            bool numeric = false;
            if (bare || constantForm)
            {
                try
                {
                    std::stod(mv->back(), &used);
                    numeric = used == mv->back().size();
                }
                catch (const std::exception&)
                {
                    numeric = false;
                }
            }
            if (!numeric)
            {
                throw std::runtime_error(
                    "brae: fixedMean on patch " + fp.name + " of p -- its `meanValue` is "
                    + (mv ? std::string("not a constant") : std::string("missing")) + ". brae holds a constant "
                    "mean only (a number, or `constant <number>`); a time-varying Function1 is not supported.");
            }
            e.meanValue = std::stod(mv->back());
            out.push_back(e);
        }
        start += fp.size;
    }
    return out;
}

} // namespace brae
