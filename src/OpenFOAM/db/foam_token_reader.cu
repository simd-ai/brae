#include "foam_token_reader.cuh"
#include "eval_expression.cuh"   // OF #eval scalar expressions
#include "foam_dict.cuh"   // expandDictVariables ($macro expansion) for the expandVars path

#include <fstream>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <iterator>
#include <filesystem>
#include <zlib.h>    // transparent gzip read of OF's default-gzipped polyMesh (points.gz, faces.gz, ...) and fields

namespace brae {

// gzSlurp is EXTERNAL (declared in foam_token_reader.cuh; the mesh reader FastScan uses it too), so it lives
// OUTSIDE the file-local anonymous namespace that begins after it.
// Read a file into bytes, transparently gunzipping. OF gzips polyMesh/fields by default (`points.gz`, ...); zlib's
// gzread reads BOTH gzip and plain files, so this also handles uncompressed files. Resolves <base> -> <base>.gz when
// <base> itself is absent (prefers the uncompressed file if both exist). maxBytes>0 stops early (header sniffing).
std::vector<char> gzSlurp(const std::string& base, std::size_t maxBytes)   // default in foam_token_reader.cuh
{
    std::string path = base;
    {
        std::ifstream a(base, std::ios::binary);
        if (!a.good())
        {
            std::ifstream g(base + ".gz", std::ios::binary);
            if (g.good()) path = base + ".gz";
        }
    }
    gzFile f = gzopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("brae: cannot open " + base + " (or " + base + ".gz)");
    std::vector<char> out;
    char buf[1 << 16];
    int n;
    while ((n = gzread(f, buf, sizeof(buf))) > 0)
    {
        out.insert(out.end(), buf, buf + n);
        if (maxBytes && out.size() >= maxBytes) break;
    }
    gzclose(f);
    return out;
}

namespace {   // file-local parser helpers below

// Rewrite the RAW LIST PAYLOADS of a binary foam file as ASCII, leaving the dictionary structure around
// them untouched, so the ordinary TokenStream can read the file exactly as it reads an ASCII one.
//
// OF's binary format is a hybrid: everything is the usual ASCII dictionary except that a list of a
// PRIMITIVE type is written as
//     List<vector> \n 89728 \n ( <89728*3 raw doubles> )
// Word lists (`inGroups 1(wall)`) stay ASCII even in a binary file, so only the primitive types are
// transcoded -- rewriting a word list would corrupt it.
//
// brae already had binary readers for the polyMesh (points/faces/owner/cellZones), each a dedicated
// parser. Fields could not reuse those: a field file is a dictionary whose payloads happen to be binary,
// and it carries #includes, $macros and a boundaryField whose entries the ASCII path already handles.
// Transcoding here means all of that machinery is reused unchanged, and it covers any binary foam
// dictionary rather than just the one file type that prompted it.
// (pimpleFoam/LES/NACA4412 writes 0/U binary; brae stopped with "expected '(' got <raw bytes>".)
std::size_t foamComponentCount(const std::string& type)
{
    if (type == "scalar" || type == "sphericalTensor" || type == "label") return 1;
    if (type == "vector")     return 3;
    if (type == "symmTensor") return 6;
    if (type == "tensor")     return 9;
    return 0;   // word/string/anything else: NOT a raw payload, leave alone
}

std::string foamBinaryToAscii(const std::vector<char>& in)
{
    std::string out;
    out.reserve(in.size() + in.size()/2);
    const std::size_t n = in.size();
    std::size_t i = 0;
    while (i < n)
    {
        // find the next "List<"
        std::size_t p = std::string::npos;
        for (std::size_t q = i; q + 5 <= n; ++q)
            if (in[q]=='L' && in[q+1]=='i' && in[q+2]=='s' && in[q+3]=='t' && in[q+4]=='<') { p = q; break; }
        if (p == std::string::npos) { out.append(in.begin()+i, in.end()); break; }

        std::size_t close = p + 5;
        while (close < n && in[close] != '>') ++close;
        if (close >= n) { out.append(in.begin()+i, in.end()); break; }
        const std::string type(in.begin()+p+5, in.begin()+close);
        const std::size_t nCmpt = foamComponentCount(type);

        std::size_t j = close + 1;                       // just past '>'
        while (j < n && std::isspace((unsigned char)in[j])) ++j;
        std::size_t d0 = j;
        while (j < n && std::isdigit((unsigned char)in[j])) ++j;
        const bool haveCount = (j > d0);
        std::size_t count = 0;
        if (haveCount) count = std::strtoull(std::string(in.begin()+d0, in.begin()+j).c_str(), nullptr, 10);
        std::size_t k = j;
        while (k < n && std::isspace((unsigned char)in[k])) ++k;

        // An EMPTY binary list is its count alone: OpenFOAM writes `nl << len << nl` and the bytes with their delimiters only
        // when len is not zero (UListIO.C:92-102, and reads it back the same way, :237-250), so a patch with no face on a part
        // reads `value nonuniform List<scalar> \n0\n;`. Copied through, the ascii parser asked for '(' and refused a legal
        // file (Arrhenius 5144475: foamFormatConvert's binary fields of a decomposed case, an empty patch on processor0; the
        // official occDrivAerStaticMesh's parts are written binary). Written as the ascii empty list `0()`.
        // TEST CONTROL BRAE_CONTROL_BINARY_EMPTY_LIST_ASIS: copied through as before
        if (nCmpt != 0 && haveCount && count == 0 && k < n && in[k] != '(' && !std::getenv("BRAE_CONTROL_BINARY_EMPTY_LIST_ASIS"))
        {
            out.append(in.begin()+i, in.begin()+close+1);    // "...List<scalar>"
            out += " 0()";
            i = k;                                           // on from the ';'
            continue;
        }

        // Not a raw primitive payload (a word list, or no `N (` shape): copy through and continue.
        if (nCmpt == 0 || !haveCount || k >= n || in[k] != '(')
        {
            out.append(in.begin()+i, in.begin()+close+1);
            i = close + 1;
            continue;
        }

        const std::size_t width = (type == "label") ? sizeof(int32_t) : sizeof(double);
        const std::size_t bytes = count * nCmpt * width;
        if (k + 1 + bytes >= n)   // truncated / not actually binary: leave it be
        {
            out.append(in.begin()+i, in.begin()+close+1);
            i = close + 1;
            continue;
        }

        out.append(in.begin()+i, in.begin()+close+1);    // "...List<vector>"
        out += "\n";
        out += std::to_string(count);
        out += "\n(\n";
        const char* raw = in.data() + k + 1;
        char buf[64];
        for (std::size_t e = 0; e < count; ++e)
        {
            if (nCmpt > 1) out += '(';
            for (std::size_t c = 0; c < nCmpt; ++c)
            {
                if (c) out += ' ';
                if (type == "label")
                {
                    int32_t v;
                    std::memcpy(&v, raw + (e*nCmpt + c)*width, sizeof v);
                    out += std::to_string((long long)v);
                }
                else
                {
                    double v;
                    std::memcpy(&v, raw + (e*nCmpt + c)*width, sizeof v);
                    std::snprintf(buf, sizeof buf, "%.17g", v);
                    out += buf;
                }
            }
            if (nCmpt > 1) out += ')';
            out += '\n';
        }
        out += ")";
        i = k + 1 + bytes;                                // the ')' that closes the blob
        if (i < n && in[i] == ')') ++i;
    }
    return out;
}

// True when the FoamFile header of this buffer says `format binary`.
bool foamBufferIsBinary(const std::vector<char>& b)
{
    const std::size_t lim = std::min<std::size_t>(b.size(), 2048);
    const std::string head(b.begin(), b.begin() + lim);
    const std::size_t f = head.find("format");
    if (f == std::string::npos) return false;
    const std::size_t e = head.find(';', f);
    if (e == std::string::npos) return false;
    return head.substr(f, e - f).find("binary") != std::string::npos;
}

std::string readWhole(const std::string& path)
{
    const std::vector<char> b = gzSlurp(path);
    if (foamBufferIsBinary(b)) return foamBinaryToAscii(b);
    return std::string(b.begin(), b.end());
}

std::string dirOf(const std::string& p)
{
    const auto s = p.find_last_of('/');
    return s == std::string::npos ? "." : p.substr(0, s);
}

// Strip a leading "FoamFile { ... }" header from an included fragment (most fragments have none; full dicts do).
std::string stripFoamHeader(const std::string& s)
{
    const auto f = s.find("FoamFile");
    if (f == std::string::npos) return s;
    const auto b = s.find('{', f);
    if (b == std::string::npos) return s;
    int depth = 0;
    std::size_t i = b;
    for (; i < s.size(); ++i)
    {
        if (s[i] == '{') ++depth;
        else if (s[i] == '}') { if (--depth == 0) { ++i; break; } }
    }
    return s.substr(0, f) + s.substr(i);
}

// Resolve a #includeEtc path against the OpenFOAM etc tree (BRAE_FOAM_ETC / FOAM_ETC / $WM_PROJECT_DIR/etc / install).
std::string resolveEtc(const std::string& rel)
{
    std::vector<std::string> roots;
    if (const char* e = std::getenv("BRAE_FOAM_ETC"))    roots.emplace_back(e);
    if (const char* e = std::getenv("FOAM_ETC"))       roots.emplace_back(e);
    if (const char* e = std::getenv("WM_PROJECT_DIR")) roots.emplace_back(std::string(e) + "/etc");
    roots.emplace_back("/usr/lib/openfoam/openfoam2412/etc");
    for (const auto& r : roots)
    {
        std::ifstream t(r + "/" + rel);
        if (t.good()) return r + "/" + rel;
    }
    return "";
}

// Recursively search the OpenFOAM caseDicts library (etc roots) for a function-object template named `name`
// (OF's functionObjectList search path for #includeFunc). Returns the full path, or "" if not found.
std::string resolveFunc(const std::string& name)
{
    namespace fs = std::filesystem;
    std::vector<std::string> roots;
    if (const char* e = std::getenv("BRAE_FOAM_ETC"))    roots.emplace_back(e);
    if (const char* e = std::getenv("FOAM_ETC"))         roots.emplace_back(e);
    if (const char* e = std::getenv("WM_PROJECT_DIR"))   roots.emplace_back(std::string(e) + "/etc");
    roots.emplace_back("/usr/lib/openfoam/openfoam2412/etc");
    for (const auto& r : roots)
    {
        const std::string base = r + "/caseDicts";
        std::error_code ec;
        if (!fs::is_directory(base, ec)) continue;
        for (fs::recursive_directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_regular_file(ec) && it->path().filename() == name) return it->path().string();
    }
    return "";
}
// Which function objects brae RUNS during a steady simpleFoam solve: forces / force coefficients. Everything else
// (visualization, sampling, transient particle tracks, output-format writers, solverInfo, ...) is skipped and left
// to OpenFOAM's postProcess on brae's output.
bool isSteadyForceFO(const std::string& name)
{
    std::string l;
    l.reserve(name.size());
    for (char c : name) l += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return l.find("force") != std::string::npos;   // forces / forceCoeffs / forceCoeffsIncompressible
}

// Environment-variable substitution in an #include path, matching OF includeEntry::resolveFile's
// stringOps::inplaceExpand(fName, dict, allowEnv=true, allowEmpty=true): $NAME / ${NAME} -> getenv (empty if unset).
// (OF also expands parent-dict variables in the path; those are rare in include paths and need the partial dict,
// which is not available at this text-level pass, env vars cover $FOAM_CASE/$FOAM_TUTORIALS/$WM_PROJECT_DIR etc.)
std::string expandEnvVars(const std::string& s)
{
    if (s.find('$') == std::string::npos) return s;
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); )
    {
        if (s[i] == '$')
        {
            std::size_t j = i + 1;
            std::string name;
            if (j < s.size() && s[j] == '{')
            {
                ++j;
                while (j < s.size() && s[j] != '}') name += s[j++];
                if (j < s.size()) ++j;
            }
            else
            {
                while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) name += s[j++];
            }
            if (!name.empty()) { if (const char* v = std::getenv(name.c_str())) out += v; }   // allowEmpty: unset -> ""
            i = j;
        }
        else out += s[i++];
    }
    return out;
}

// Expand OpenFOAM #include directives (text-level, recursive), byte-faithful to includeEntry/includeEtcEntry:
//   resolveFile: expand $vars/env; if the (expanded) name is absolute use it as-is, else <includingDir>/name.
//   resolveEtcFile (#includeEtc): findEtcFile over the OF etc tree.
//   #include / #includeEtc are MANDATORY, a missing file is a hard error (OF FatalIOError). Only the optional
//   forms #sinclude / #includeIfPresent / #sincludeEtc skip a missing file silently. Bounded recursion.
// A leading `<case>/`, `<constant>/`, `<system>/` or `<etc>/` tag of an #include path, as stringOps::inplaceExpand
// gives it (stringOps.C:67-120): FOAM_CASE, which every driver sets before it reads a dictionary, else the nearest
// directory above `baseDir` holding system/controlDict
static std::string expandIncludeTag(const std::string& s, const std::string& baseDir)
{
    if (s.empty() || s[0] != '<')
    {
        return s;
    }
    const std::size_t e = s.find('>');
    if (e == std::string::npos || (e + 1 < s.size() && s[e + 1] != '/'))
    {
        return s;
    }
    const std::string tag = s.substr(1, e - 1);
    const std::string file = e + 2 <= s.size() ? s.substr(std::min(e + 2, s.size())) : std::string();
    if (tag == "etc")
    {
        const std::string found = resolveEtc(file);
        return found.empty() ? s : found;   // not found: the name as written, which no file holds
    }
    if (tag.compare(0, 4, "etc:") == 0)
    {
        // <etc:[ugoa]+>: the user, group or other etc entry findEtcEntry picks (stringOps.C:118-123)
        throw std::runtime_error("brae: the #include path \"" + s + "\" starts with the tag <" + tag + ">, which "
                                 "OpenFOAM expands to its user, group or other etc directory (stringOps.C:118-123); "
                                 "brae does not expand this tag. Refused.");
    }
    if (tag != "case" && tag != "constant" && tag != "system")
    {
        return s;
    }
    std::string root;
    if (const char* c = std::getenv("FOAM_CASE"))
    {
        root = c;
    }
    for (std::filesystem::path d = std::filesystem::absolute(baseDir); root.empty() && !d.empty();
         d = d.parent_path())
    {
        std::error_code ec;
        if (std::filesystem::exists(d / "system" / "controlDict", ec))
        {
            root = d.string();
        }
        if (d == d.root_path())
        {
            break;
        }
    }
    if (root.empty())
    {
        return s;
    }
    return root + (tag == "case" ? std::string() : "/" + tag) + (file.empty() ? std::string() : "/" + file);
}

std::string expandIncludes(const std::string& text, const std::string& baseDir, int depth)
{
    if (depth > 20 || text.find('#') == std::string::npos) return text;
    std::string out;
    out.reserve(text.size());
    // the one-entry mode words in a row with only space and comments after them, where in `out`, and their lengths: an
    // #include after them runs under the file's mode, each word spent on the next (entryIO.C:193-212, inputMode.C:140-187)
    std::vector<std::pair<std::size_t, std::size_t>> oneEntries;
    const auto spend = [&]()
    {
        for (const auto& w : oneEntries)
        {
            out.replace(w.first, w.second, w.second, ' ');
        }
        oneEntries.clear();
    };
    std::size_t i = 0;
    while (i < text.size())
    {
        // A DIRECTIVE INSIDE A COMMENT IS NOT A DIRECTIVE. OpenFOAM's lexer discards comments before a
        // '#' can start a token; this pass ran ahead of stripComments and honoured them. cylinder2D's
        // controlDict switches a function object off with `// #include "DMDs/stdmd30"` and brae read
        // all of stdmd30 in; three snappyHexMeshDicts carry `// #includeEtc "caseDicts/meshQualityDict"`
        // and gained its thirteen entries. Measured against foamDictionary -expand over the 9,500
        // tutorial dictionaries: 140 entries OpenFOAM does not have. The comment is copied through for
        // stripComments to remove.
        if (text[i] == '/' && i + 1 < text.size() && text[i + 1] == '/')
        {
            while (i < text.size() && text[i] != '\n')
            {
                out += text[i++];
            }
            continue;
        }
        if (text[i] == '/' && i + 1 < text.size() && text[i + 1] == '*')
        {
            const std::size_t close = text.find("*/", i + 2);
            const std::size_t end = (close == std::string::npos) ? text.size() : close + 2;
            out += text.substr(i, end - i);
            i = end;
            continue;
        }
        // ...nor is one inside a verbatim block: `#{ ... #}` is ONE string token to OpenFOAM's lexer (ISstream::
        // readVerbatim), the C++ of a coded function object or boundary condition, and its `#include "clockValue.H"`
        // is for the compiler. occDrivAerStaticMesh's FOwallClockTimeStatistics carries three, and brae went looking
        // for system/clockValue.H.
        if (text[i] == '#' && i + 1 < text.size() && text[i + 1] == '{')
        {
            const std::size_t close = text.find("#}", i + 2);
            const std::size_t end = (close == std::string::npos) ? text.size() : close + 2;
            out += text.substr(i, end - i);
            i = end;
            oneEntries.clear();
            continue;
        }
        // ...and neither is one inside a string, nor is a "//" there a comment (`"http://..."`)
        if (text[i] == '"')
        {
            oneEntries.clear();
            out += text[i++];
            while (i < text.size() && text[i] != '"' && text[i] != '\n')
            {
                if (text[i] == '\\' && i + 1 < text.size())
                {
                    out += text[i++];
                }
                out += text[i++];
            }
            if (i < text.size() && text[i] == '"')
            {
                out += text[i++];
            }
            continue;
        }
        if (text[i] == '#')
        {
            std::size_t j = i + 1;
            while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
            const std::string dir = text.substr(i + 1, j - i - 1);
            if ((dir == "default" || dir == "merge" || dir == "overwrite" || dir == "warn" || dir == "error")
                && !dictOneEntryDirective())
            {
                oneEntries.emplace_back(out.size(), j - i);
                out.append(text, i, j - i);
                i = j;
                continue;
            }
            if (dir != "includeFunc" && dir != "include" && dir != "sinclude" && dir != "includeIfPresent"
                && dir != "includeEtc" && dir != "sincludeEtc")
            {
                oneEntries.clear();
            }
            // brae does not evaluate #calc/#eval/#codeStream: the raw expression string flows into stod/stoi and is
            // silently mis-parsed (e.g. endTime #calc "1000*2" -> 1000). Fail loud rather than run a wrong control value.
            // #eval / #calc are handled in a LATER pass (expandEvalDirectives), after $macro
            // expansion -- their bodies routinely reference macros (`#eval{ $lRef*0.004 }`, NACA4412),
            // and evaluating here would see a literal '$'. Left untouched by this pass.
            if (dir == "eval") { out += text[i]; ++i; continue; }
            if (dir == "calc" || dir == "codeStream")
                throw std::runtime_error("brae does not evaluate #" + dir + " directives -- OpenFOAM"
                    " COMPILES these (calcEntry.C -> codeStream/dynamicCode), so they may contain"
                    " arbitrary C++, not just arithmetic. #eval IS evaluated; replace #" + dir +
                    " with #eval{...} if the body is a scalar expression, else with a literal value.");
            if (dir == "includeFunc")
            {
                // #includeFunc <name>[(args)] (unquoted; OF function-template include). brae only RUNS force/forceCoeffs
                // for steady simpleFoam, resolve those from the case system/ dir then the OpenFOAM caseDicts library.
                // Every other function object (streamLines, cuttingPlane, ensightWrite, solverInfo, ...) is SKIPPED
                // gracefully (run those via OpenFOAM's postProcess on brae's output). Never a hard error.
                std::size_t k = j;
                while (k < text.size() && (text[k] == ' ' || text[k] == '\t')) ++k;
                const bool q = (k < text.size() && text[k] == '"');
                if (q) ++k;
                std::size_t e = k;
                while (e < text.size() && text[e] != '\n' && text[e] != '(' && text[e] != ';'
                       && (q ? text[e] != '"' : (text[e] != ' ' && text[e] != '\t'))) ++e;
                const std::string name = text.substr(k, e - k);
                std::size_t adv = e;
                while (adv < text.size() && text[adv] != '\n') ++adv;   // consume the rest of the line
                spend();
                if (!name.empty())
                {
                    if (isSteadyForceFO(name))
                    {
                        std::string path = std::ifstream(baseDir + "/" + name).good() ? (baseDir + "/" + name) : resolveFunc(name);
                        std::ifstream f(path);
                        if (f.good())
                        {
                            std::ostringstream ss;
                            ss << f.rdbuf();
                            out += name + "\n{\n" + expandIncludes(stripFoamHeader(ss.str()), dirOf(path), depth + 1) + "\n}\n";
                        }
                        else std::fprintf(stderr, "brae: skipping #includeFunc %s (template not found)\n", name.c_str());
                    }
                    else
                        std::fprintf(stderr, "brae: skipping function object '%s' (not a steady simpleFoam FO brae runs; use OpenFOAM postProcess on the output)\n", name.c_str());
                }
                i = adv;
                continue;
            }
            if (dir == "include" || dir == "sinclude" || dir == "includeIfPresent" || dir == "includeEtc"
                || dir == "sincludeEtc")
            {
                std::size_t k = j;
                while (k < text.size() && (text[k] == ' ' || text[k] == '\t')) ++k;
                if (k < text.size() && text[k] == '"')
                {
                    const std::size_t e = text.find('"', k + 1);
                    if (e != std::string::npos)
                    {
                        spend();
                        // CONTROL BRAE_CONTROL_DICT_INCLUDE_TAG_UNEXPANDED=1: `<constant>/` and the other tags left
                        // as written, as before
                        const std::string raw = expandEnvVars(text.substr(k + 1, e - k - 1));
                        const std::string rel = dictControl("BRAE_CONTROL_DICT_INCLUDE_TAG_UNEXPANDED",
                                                            "an #include path's leading <case>, <constant>, <system> "
                                                            "or <etc> tag is left as written")
                                              ? raw : expandIncludeTag(raw, baseDir);
                        // #sincludeEtc: #includeEtc's optional form (includeEtcEntry.C:66-80)
                        const bool isEtc    = (dir == "includeEtc" || dir == "sincludeEtc");
                        const bool optional = (dir == "sinclude" || dir == "includeIfPresent" || dir == "sincludeEtc");
                        std::string path = isEtc ? resolveEtc(rel)
                                         : (!rel.empty() && rel[0] == '/') ? rel        // absolute (fName.isAbsolute())
                                         : (baseDir + "/" + rel);                       // relative -> dir/fName
                        std::ifstream f(path);
                        // a directory opens as an empty stream here, where OpenFOAM's IFstream fails on it
                        std::error_code dirEc;
                        if (f.good() && !std::filesystem::is_directory(path, dirEc))
                        {
                            std::ostringstream ss;
                            ss << f.rdbuf();
                            out += expandIncludes(stripFoamHeader(ss.str()), dirOf(path), depth + 1);
                        }
                        else if (!optional && !isEtc
                                 && !dictControl("BRAE_CONTROL_DICT_INCLUDE_MISSING_SKIPPED", "a missing #include file "
                                                 "is skipped with a warning, or a force template read in its place"))
                        {
                            // OpenFOAM stops on a missing mandatory include (includeEntry.C:179-183)
                            throw std::runtime_error("brae: Cannot open include file " + path + " (#" + dir + " \""
                                                     + text.substr(k + 1, e - k - 1) + "\"): OpenFOAM stops, \"Cannot "
                                                     "open include file " + path + " while reading dictionary ...\" "
                                                     "(includeEntry.C:179-183)");
                        }
                        else if (!optional)
                        {
                            if (isEtc)
                                throw std::runtime_error("brae::TokenStream: cannot find #includeEtc file \"" + rel + "\" in the OpenFOAM etc tree");
                            // graceful: a bare name is almost always a function-object template. Route force FOs to the
                            // caseDicts library; skip anything else (and any genuinely missing file) with a warning
                            // rather than crashing, the functions{} block must never be fatal.
                            const bool bare = rel.find('/') == std::string::npos && rel.find('.') == std::string::npos;
                            if (bare && isSteadyForceFO(rel))
                            {
                                const std::string fp = resolveFunc(rel);
                                std::ifstream ff(fp);
                                if (ff.good())
                                {
                                    std::ostringstream ss;
                                    ss << ff.rdbuf();
                                    out += rel + "\n{\n" + expandIncludes(stripFoamHeader(ss.str()), dirOf(fp), depth + 1) + "\n}\n";
                                }
                                else std::fprintf(stderr, "brae: skipping #include \"%s\" (force FO template not found)\n", rel.c_str());
                            }
                            else if (bare)
                                std::fprintf(stderr, "brae: skipping function object '%s' (not a steady simpleFoam FO brae runs; use OpenFOAM postProcess on the output)\n", rel.c_str());
                            else
                                std::fprintf(stderr, "brae WARNING: #include file \"%s\" not found (resolved: %s), skipping\n", rel.c_str(), path.c_str());
                        }
                        // optional (#sinclude/#includeIfPresent) missing -> skip silently (OF includeIfPresentEntry)
                        i = e + 1;
                        continue;
                    }
                }
            }
        }
        // the keyword after a one-entry word is read past any `;` (entryIO.C:40-54)
        if (!std::isspace(static_cast<unsigned char>(text[i]))
            && (text[i] != ';' || dictControl("BRAE_CONTROL_DICT_INCLUDE_SEMICOLON_SPENDS",
                                              "a `;` between a one-entry mode and an #include spends the mode")))
        {
            oneEntries.clear();
        }
        out += text[i++];
    }
    // one left at the end of an included text reads nothing there (entryIO.C:162-170), the including file's next entry
    // read under the file's mode
    if (depth > 0)
    {
        spend();
    }
    return out;
}

// Remove // line comments and /* ... */ block comments (the banner is one block comment).
std::string stripComments(const std::string& s)
{
    std::string out;
    out.reserve(s.size());
    enum { CODE, LINE, BLOCK } st = CODE;
    // a `//` in a string is no comment (ISstream.C:909-990)
    const bool stringsStripped = s.find('"') == std::string::npos || dictCommentInString();
    for (std::size_t i = 0; i < s.size(); ++i)
    {
        const char c = s[i];
        const char d = (i + 1 < s.size()) ? s[i + 1] : '\0';
        if (st == CODE && c == '"' && !stringsStripped)
        {
            const std::size_t e = quotedStringEnd(s, i);
            out.append(s, i, e - i);
            i = e - 1;
        }
        else if (st == CODE)
        {
            if (c == '/' && d == '/') { st = LINE;  ++i; }
            else if (c == '/' && d == '*') { st = BLOCK; ++i; }
            else out += c;
        }
        else if (st == LINE)
        {
            if (c == '\n') { st = CODE; out += '\n'; }
        }
        else   // BLOCK
        {
            if (c == '*' && d == '/') { st = CODE; ++i; }
        }
    }
    return out;
}

// A token OpenFOAM's tokenizer reads as an unsigned label: digits only (a sign, a point or an exponent make it another
// token, and only a label can be a list's size, ListIO.C:196-203)
bool isUnsignedLabelToken(const std::string& s)
{
    if (s.empty())
    {
        return false;
    }
    for (const char c : s)
    {
        if (!std::isdigit(static_cast<unsigned char>(c)))
        {
            return false;
        }
    }
    return true;
}

bool isUnquotedToken(
    const std::vector<std::string>& in,
    const std::vector<char>& quoted,
    std::size_t i,
    const char* t)
{
    return i < in.size() && !quoted[i] && in[i] == t;
}

std::size_t expandUniformList(
    const std::vector<std::string>& in,
    const std::vector<char>& quoted,
    std::size_t i,
    std::vector<std::string>& out);

// Copy in[begin, end) to `out`, every uniform list in it written out (expandUniformList). `opened`, when given, collects
// the position in `out` of the `(` of each list written out at this level.
void expandUniformLists(
    const std::vector<std::string>& in,
    const std::vector<char>& quoted,
    std::size_t begin,
    std::size_t end,
    std::vector<std::string>& out,
    std::vector<std::size_t>* opened,
    std::vector<char>* outQuoted = nullptr,
    const std::vector<char>* signs = nullptr,
    std::vector<char>* outSigns = nullptr)
{
    for (std::size_t i = begin; i < end; )
    {
        if (!quoted[i] && isUnsignedLabelToken(in[i]) && i + 1 < end && isUnquotedToken(in, quoted, i + 1, "{"))
        {
            const std::size_t at = out.size() + 1;
            const std::size_t past = expandUniformList(in, quoted, i, out);
            if (past != std::string::npos && past <= end)
            {
                if (opened)
                {
                    opened->push_back(at);
                }
                if (outQuoted)
                {
                    outQuoted->resize(out.size(), 0);
                }
                if (outSigns)
                {
                    outSigns->resize(out.size(), 0);
                }
                i = past;
                continue;
            }
        }
        out.push_back(in[i]);
        if (outQuoted)
        {
            outQuoted->push_back(quoted[i]);
        }
        if (outSigns)
        {
            outSigns->push_back(signs ? (*signs)[i] : 0);
        }
        ++i;
    }
}

// A sign apart from its number: OpenFOAM reads a lone `-` (ISstream.C:769-772) and any `+` (:586-593) as punctuation,
// and a scalar or label read takes it with the next number, 0 - value for `-` (Scalar.C:145-163, int32IO.C:103-122).
// Joined here into one token; `signs` keeps the sign for Switch, which stops on it (Switch.C:74-77). `--3` and `-+3`
// stop OpenFOAM, "ill defined primitiveEntry" (primitiveEntryIO.C:235-243). CONTROL BRAE_CONTROL_DICT_SIGN_APART=1
void joinSigns(
    std::vector<std::string>& t,
    std::vector<char>& quoted,
    std::vector<char>& signs)
{
    signs.assign(t.size(), 0);
    bool any = false;
    for (std::size_t i = 0; i < t.size() && !any; ++i)
    {
        any = !quoted[i] && !t[i].empty() && (t[i][0] == '+' || t[i] == "-"
                                              || (t[i][0] == '-' && t[i].size() > 1 && (t[i][1] == '-' || t[i][1] == '+')));
    }
    if (!any || dictControl("BRAE_CONTROL_DICT_SIGN_APART", "a sign written apart from its number is read as a token "
                            "of its own"))
    {
        return;
    }
    std::vector<std::string> out;
    std::vector<char> q;
    std::vector<char> sg;
    out.reserve(t.size());
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i];
        if (!quoted[i] && w.size() > 2 && w[0] == '-' && (w[1] == '-' || w[1] == '+')
            && (std::isdigit(static_cast<unsigned char>(w[2])) || w[2] == '.'))
        {
            throw std::runtime_error("brae: `" + w + "` is a run of signs OpenFOAM's tokenizer reads as one number it "
                                     "cannot read (ISstream.C:712-790), and it stops, \"ill defined primitiveEntry\" "
                                     "(primitiveEntryIO.C:235-243). Refused.");
        }
        char sign = 0;
        std::string num;
        if (!quoted[i] && (w == "-" || w == "+") && i + 1 < t.size() && !quoted[i + 1] && isFoamNumberToken(t[i + 1]))
        {
            sign = w[0];
            num = t[i + 1];
        }
        else if (!quoted[i] && w.size() > 1 && w[0] == '+' && isFoamNumberToken(w.substr(1)))
        {
            sign = '+';
            num = w.substr(1);
        }
        if (!sign)
        {
            out.push_back(w);
            q.push_back(quoted[i]);
            sg.push_back(0);
            continue;
        }
        if (w.size() == 1)
        {
            ++i;
        }
        const bool negative = num[0] == '-';
        const std::string mag = negative ? num.substr(1) : num;
        const bool zero = std::strtod(mag.c_str(), nullptr) == 0.0;
        out.push_back(zero || negative == (sign == '-') ? mag : "-" + mag);
        q.push_back(0);
        sg.push_back(sign);
    }
    t.swap(out);
    quoted.swap(q);
    signs.swap(sg);
}

// OpenFOAM's uniform list `N{v}`: UList::writeList writes a list of a contiguous type with two or more entries, all
// equal, as the size, `{`, the one value and `}` (UListIO.C:119-123), and List::readList reads a label, then `(` or `{`
// (Istream::readBeginList, Istream.C:178-196), and after `{` ONE value that fills every entry (ListIO.C:268-283), then
// `)` or `}` (Istream.C:199-218); a size 0 reads no value (ListIO.C:249). brae's readers each take `N ( ... )`, but none
// took `N{v}`: the dictionary reader ended the entry at the `{`, so the value became an entry named `{` and its `}`
// closed the enclosing dictionary, whose later entries moved up a level with nothing said. Written out here, once, as
// the list it stands for, `N ( v ... v )` with N copies, every reader downstream reads what List::readList reads.
// The value is one token that is not punctuation, a balanced `( ... )` (a vector, a tensor, a pair) or a uniform list
// itself; the close is `}`. Any other shape (`N{}` with N > 0, `0{v}`, two values, a `)` close OpenFOAM accepts with
// an imbalance warning) is left as it is, for the reader to refuse by name (parseDictBody). A quoted "N" is a string,
// not a label, and is left too. Returns the index past the `}` and appends the list to `out`, or npos with `out`
// untouched. CONTROL BRAE_CONTROL_UNIFORM_LIST_SPLIT=1: nothing written out, the tokens as before.
std::size_t expandUniformList(
    const std::vector<std::string>& in,
    const std::vector<char>& quoted,
    std::size_t i,
    std::vector<std::string>& out)
{
    const std::string& size = in[i];
    // a size beyond a 32-bit label is one OpenFOAM's default build cannot read either (label.H, WM_LABEL_SIZE=32)
    if (size.size() > 10)
    {
        return std::string::npos;
    }
    const unsigned long long n = std::strtoull(size.c_str(), nullptr, 10);
    if (n > 2147483647ULL)
    {
        return std::string::npos;
    }
    std::size_t j = i + 2;
    std::vector<std::string> value;
    if (n == 0)
    {
        if (!isUnquotedToken(in, quoted, j, "}"))
        {
            return std::string::npos;
        }
        out.push_back(size);
        out.push_back("(");
        out.push_back(")");
        return j + 1;
    }
    if (j >= in.size())
    {
        return std::string::npos;
    }
    if (isUnquotedToken(in, quoted, j, "("))
    {
        std::size_t k = j;
        int depth = 0;
        // a `;` or a brace inside the value is not a value OpenFOAM writes in this form; a uniform list nested in a
        // tuple is the one brace pair it may hold
        int braces = 0;
        for (; k < in.size(); ++k)
        {
            if (quoted[k])
            {
                continue;
            }
            if (in[k] == "(")
            {
                ++depth;
            }
            else if (in[k] == ")")
            {
                --depth;
                if (depth == 0)
                {
                    break;
                }
            }
            else if (in[k] == "{")
            {
                if (quoted[k - 1] || !isUnsignedLabelToken(in[k - 1]))
                {
                    return std::string::npos;
                }
                ++braces;
            }
            else if (in[k] == "}")
            {
                if (braces == 0)
                {
                    return std::string::npos;
                }
                --braces;
            }
            else if (in[k] == ";")
            {
                return std::string::npos;
            }
        }
        if (k >= in.size() || braces != 0)
        {
            return std::string::npos;
        }
        expandUniformLists(in, quoted, j, k + 1, value, nullptr);
        j = k + 1;
    }
    else if (!quoted[j] && isUnsignedLabelToken(in[j]) && isUnquotedToken(in, quoted, j + 1, "{"))
    {
        const std::size_t past = expandUniformList(in, quoted, j, value);
        if (past == std::string::npos)
        {
            return std::string::npos;
        }
        j = past;
    }
    else
    {
        const std::string& v = in[j];
        if (!quoted[j] && (v == "(" || v == ")" || v == "{" || v == "}" || v == ";"))
        {
            return std::string::npos;
        }
        value.push_back(v);
        ++j;
    }
    if (!isUnquotedToken(in, quoted, j, "}"))
    {
        return std::string::npos;
    }
    out.push_back(size);
    out.push_back("(");
    for (unsigned long long c = 0; c < n; ++c)
    {
        out.insert(out.end(), value.begin(), value.end());
    }
    out.push_back(")");
    return j + 1;
}

// Split on whitespace; treat ( ) { } ; as standalone tokens even when glued to numbers.
// A "..." string is one atomic token (quotes stripped), OF keyword regexes like "(U|k|epsilon)"
// must NOT be split on their inner ( ), and quoted values (lib names, regexes) stay intact.
// Then OpenFOAM's uniform lists `N{v}` are written out as `N ( v ... v )` (expandUniformList); `uniformOpen` receives the
// position of each one's `(`.
std::vector<std::string> tokenize(
    const std::string& s,
    std::vector<std::size_t>& uniformOpen,
    std::vector<char>* quotedOut,
    std::vector<char>* signsOut = nullptr)
{
    std::vector<std::string> t;
    std::vector<char> quoted;
    std::string cur;
    bool inQuote = false;
    bool braceAfterLabel = false;
    auto flush = [&]()
    {
        if (!cur.empty())
        {
            t.push_back(cur);
            quoted.push_back(0);
            cur.clear();
        }
    };
    for (const char c : s)
    {
        if (inQuote)
        {
            if (c == '"')
            {
                // emit quoted token (quotes stripped)
                t.push_back(cur);
                quoted.push_back(1);
                cur.clear();
                inQuote = false;
            }
            else
            {
                cur += c;
            }
        }
        else if (c == '"')
        {
            flush();
            inQuote = true;
        }
        else if (c == '(' || c == ')' || c == '{' || c == '}' || c == ';')
        {
            flush();
            if (c == '{' && !t.empty() && !quoted.back() && isUnsignedLabelToken(t.back()))
            {
                braceAfterLabel = true;
            }
            t.emplace_back(1, c);
            quoted.push_back(0);
        }
        else if (std::isspace(static_cast<unsigned char>(c)))
        {
            flush();
        }
        else
        {
            cur += c;
        }
    }
    flush();
    // a sign apart from its number first: `2{- 3}` is a uniform list of -3 (ListIO.C:268-283 reads its one value so)
    std::vector<char> signs;
    joinSigns(t, quoted, signs);
    uniformOpen.clear();
    if (!braceAfterLabel || std::getenv("BRAE_CONTROL_UNIFORM_LIST_SPLIT"))
    {
        if (quotedOut)
        {
            *quotedOut = quoted;
        }
        if (signsOut)
        {
            *signsOut = signs;
        }
        return t;
    }
    std::vector<std::string> out;
    out.reserve(t.size());
    if (quotedOut)
    {
        quotedOut->clear();
    }
    if (signsOut)
    {
        signsOut->clear();
    }
    expandUniformLists(t, quoted, 0, t.size(), out, &uniformOpen, quotedOut, &signs, signsOut);
    return out;
}

// OpenFOAM reads `#{ ... #}` as ONE token, a verbatim string (ISstream::readVerbatim): its comments,
// quotes, `$` and `#include` lines belong to the code, and the first `#}` ends it. brae's pipeline would
// take one apart -- stripComments drops the code's `//` comments, tokenize strips the quotes off a string
// literal and splits on every brace, expandIncludes acts on the code's own `#include` -- so the body is
// lifted out here, before any of that runs, and replaced by a placeholder word the reader redeems through
// TokenStream::verbatim(). `#eval #{ ... #}` is left in place: expandEvalDirectives evaluates it after the
// $macros, which is where its body is meant to be expanded. A `#{` inside a comment or a quoted string is
// not a verbatim opener and is left alone.
std::string captureVerbatim(const std::string& text, std::vector<std::string>& store)
{
    if (text.find("#{") == std::string::npos) return text;
    std::string out;
    out.reserve(text.size());
    enum { CODE, LINE, BLOCK, QUOTE } st = CODE;
    for (std::size_t i = 0; i < text.size(); ++i)
    {
        const char c = text[i];
        const char d = (i + 1 < text.size()) ? text[i + 1] : '\0';
        if (st == LINE)
        {
            if (c == '\n') st = CODE;
            out += c;
            continue;
        }
        if (st == BLOCK)
        {
            if (c == '*' && d == '/') { st = CODE; out += c; out += d; ++i; continue; }
            out += c;
            continue;
        }
        if (st == QUOTE)
        {
            if (c == '\\' && d != '\0') { out += c; out += d; ++i; continue; }
            if (c == '"') st = CODE;
            out += c;
            continue;
        }
        if (c == '/' && d == '/') { st = LINE;  out += c; continue; }
        if (c == '/' && d == '*') { st = BLOCK; out += c; continue; }
        if (c == '"')             { st = QUOTE; out += c; continue; }
        if (c == '#' && d == '{')
        {
            const std::size_t e = text.find("#}", i + 2);
            if (e == std::string::npos)
                throw std::runtime_error("brae: unterminated #{ ... #} verbatim block");
            // #eval's own block: keep it, whole, for expandEvalDirectives.
            std::size_t b = out.size();
            while (b > 0 && (out[b - 1] == ' ' || out[b - 1] == '\t')) --b;
            const bool isEval = b >= 5 && out.compare(b - 5, 5, "#eval") == 0;
            if (isEval)
            {
                out.append(text, i, e + 2 - i);
            }
            else
            {
                out += " __brae_verbatim_" + std::to_string(store.size()) + "__ ";
                store.push_back(text.substr(i + 2, e - i - 2));
            }
            i = e + 1;
            continue;
        }
        out += c;
    }
    return out;
}

} // namespace

// OpenFOAM's tokenizer (ISstream::read(token&), ISstream.C:540-830) over `text`, as far as its numbers: a token that
// starts with a digit, `.` or `-` takes every digit, `+`, `-`, `.`, `e` and `E` after it (:712-745), a lone `-` is
// punctuation (:769-772), and the rest must read whole as a label or a scalar within +-VGREAT (:776-791, Scalar.C:
// 100-118), else the token is bad and the entry holding it stops, "ill defined primitiveEntry" (primitiveEntryIO.C:
// 235-243). brae's tokenizer splits on blanks and brackets only, and its readers took a number's longest prefix
// (strtod, std::stoi): `1-3` read as 1, `1--3` as 1, `3abc` as 3. Words are skipped as ISstream::read(word&) reads
// them (:829-890: word::valid characters, `(` `)` balanced), so a scheme's `grad(U).T()` is one word, not a number
// `.T`; strings, `#{ #}`, `#eval { }` bodies (evalEntry.C:205-227) and `$` names (ISstream.C:246-420) likewise.
// Returns the first bad number token, or the first number with a word glued after it (`glued`, which OpenFOAM reads
// as two tokens, the number then the word), or "" when there is none.
std::string foamIllDefinedNumber(const std::string& s, bool& glued)
{
    glued = false;
    const std::size_t n = s.size();
    std::size_t i = 0;
    const auto blank = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    // word::valid (wordI.H:59-71)
    const auto wordChar = [&](char c) { return !blank(c) && c != '"' && c != '\'' && c != '/' && c != ';' && c != '{'
                                               && c != '}'; };
    // the punctuation tokens (ISstream.C:560-575)
    const auto punct = [](char c) { return c == ';' || c == '(' || c == ')' || c == '[' || c == ']' || c == '{'
                                           || c == '}' || c == ':' || c == ',' || c == '=' || c == '+' || c == '*'
                                           || c == '/'; };
    const auto numberChar = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) || c == '+' || c == '-'
                                                || c == '.' || c == 'e' || c == 'E'; };
    const auto skipWord = [&](bool variable)
    {
        const std::size_t from = i;
        unsigned depth = 0;
        while (i < n && (wordChar(s[i]) || (variable && s[i] == '/')))
        {
            if (s[i] == '(')
            {
                ++depth;
            }
            else if (s[i] == ')')
            {
                if (!depth)
                {
                    break;
                }
                --depth;
            }
            ++i;
        }
        if (i == from)
        {
            ++i;   // a character no token starts with: OpenFOAM stops on it, which is not this scan's to say
        }
    };
    const auto skipBalanced = [&](char open, char close)
    {
        int depth = 0;
        for (; i < n; ++i)
        {
            if (s[i] == open)
            {
                ++depth;
            }
            else if (s[i] == close && --depth == 0)
            {
                ++i;
                return;
            }
        }
    };
    const auto skipBlank = [&]()
    {
        while (i < n)
        {
            if (blank(s[i]))
            {
                ++i;
            }
            else if (s[i] == '/' && i + 1 < n && s[i + 1] == '/')
            {
                while (i < n && s[i] != '\n') ++i;
            }
            else if (s[i] == '/' && i + 1 < n && s[i + 1] == '*')
            {
                const std::size_t e = s.find("*/", i + 2);
                i = e == std::string::npos ? n : e + 2;
            }
            else
            {
                return;
            }
        }
    };
    while (true)
    {
        skipBlank();
        if (i >= n)
        {
            return std::string();
        }
        const char c = s[i];
        if (punct(c))
        {
            ++i;
        }
        else if (c == '"')
        {
            for (++i; i < n && s[i] != '"'; ++i)
            {
                if (s[i] == '\\')
                {
                    ++i;
                }
            }
            ++i;
        }
        else if (c == '#' && i + 1 < n && s[i + 1] == '{')
        {
            const std::size_t e = s.find("#}", i + 2);
            i = e == std::string::npos ? n : e + 2;
        }
        else if (c == '#')
        {
            ++i;
            const std::size_t from = i;
            skipWord(false);
            if (s.compare(from, i - from, "eval") == 0)
            {
                // `#eval [width] { ... }`: the body is read up to its closing brace, not as tokens (evalEntry.C:
                // 192-227)
                skipBlank();
                while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
                skipBlank();
                if (i < n && s[i] == '{')
                {
                    skipBalanced('{', '}');
                }
            }
        }
        else if (c == '$')
        {
            ++i;
            if (i < n && s[i] == '{')
            {
                skipBalanced('{', '}');
            }
            else if (i < n && s[i] == '[')
            {
                skipBalanced('[', ']');
            }
            else
            {
                skipWord(true);
            }
        }
        else if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == '-')
        {
            const std::size_t from = i;
            for (++i; i < n && numberChar(s[i]); ++i) {}
            const std::string num = s.substr(from, i - from);
            if (num == "-")
            {
                continue;
            }
            char* end = nullptr;
            errno = 0;
            const double v = std::strtod(num.c_str(), &end);
            // the scan's buffer holds 128 characters (ISstream.C:542, :745-756)
            if (num.size() >= 128 || end != num.c_str() + num.size() || v > 1.0e+300 || v < -1.0e+300)
            {
                return num;
            }
            if (i < n && wordChar(s[i]) && !punct(s[i]) && s[i] != '#' && s[i] != '$')
            {
                glued = true;
                skipWord(false);
                return s.substr(from, i - from);
            }
        }
        else
        {
            skipWord(false);
        }
    }
}

// The first number token OpenFOAM's tokenizer cannot read stops brae as it stops OpenFOAM; a number with a word glued
// after it, which OpenFOAM reads as two tokens and brae as one, is refused by name (foamIllDefinedNumber). CONTROL
// BRAE_CONTROL_DICT_NUMBER_PREFIX=1: neither, a number read through its longest prefix as before
void refuseIllDefinedNumbers(const std::string& text, const std::string& path)
{
    bool glued = false;
    const std::string bad = foamIllDefinedNumber(text, glued);
    if (bad.empty() || foamNumberPrefixKept())
    {
        return;
    }
    if (glued)
    {
        throw std::runtime_error("brae: `" + bad + "` in " + path + ": OpenFOAM's tokenizer reads a number and the "
                                 "word glued after it as two tokens (ISstream.C:712-791, :797-819), where brae reads "
                                 "one token and its number. Refused.");
    }
    throw std::runtime_error("brae: `" + bad + "` in " + path + " is a number OpenFOAM's tokenizer cannot read "
                             "(ISstream.C:712-791, Scalar.C:100-118): it stops, \"ill defined primitiveEntry\" "
                             "(primitiveEntryIO.C:235-243). Refused.");
}

// stripComments for a reader outside this file: `brae check`'s scan of the boundary file, where a comment holding
// a "(" before the patch list was taken for the list
std::string stripFoamComments(const std::string& s)
{
    return stripComments(s);
}

std::string expandDictIncludes(const std::string& text, const std::string& path)
{
    return expandIncludes(text, dirOf(path), 0);
}

// #eval{...} / #calc "..." -- OF src/OpenFOAM/expressions. Run AFTER $macro expansion, because the
// bodies reference macros. An expression that cannot be evaluated exactly THROWS from evalExpression;
// it is never defaulted, since an #eval that quietly became 0 is a silently wrong control value. `body`: an #eval's own
// body, its text an expression's
std::string expandEvalDirectives(const std::string& text, bool body = false)
{
    if (text.find('#') == std::string::npos) return text;
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); )
    {
        if (text[i] == '#')
        {
            std::size_t j = i + 1;
            while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
            const std::string dir = text.substr(i + 1, j - i - 1);
            // #eval ONLY. OF's #calc is a DIFFERENT mechanism: calcEntry.C includes codeStream.H and
            // dynamicCode.H -- it COMPILES C++ and can contain arbitrary code, not just arithmetic.
            // Evaluating it as an expression would work for `#calc "2*3"` and silently diverge on
            // anything else, so it stays refused with #codeStream.
            if (dir == "eval")
            {
                std::size_t k = j;
                while (k < text.size() && (text[k] == ' ' || text[k] == '\t')) ++k;
                // Three delimiter forms, all of which OF accepts:
                //   #eval{ expr }      #eval "expr"      #eval #{ expr #}
                // The last is OF's verbatim-block form and is used by LES/planeChannel.
                std::size_t bodyStart = 0, bodyEnd = 0, next = 0;
                if (k + 1 < text.size() && text[k] == '#' && text[k + 1] == '{')
                {
                    const std::size_t e = text.find("#}", k + 2);
                    if (e == std::string::npos)
                        throw std::runtime_error("brae: unterminated #" + dir + " #{ ... #} expression");
                    bodyStart = k + 2; bodyEnd = e; next = e + 2;
                }
                else
                {
                    const char open = (k < text.size() ? text[k] : '\0');
                    const char close = (open == '{') ? '}' : (open == '"' ? '"' : '\0');
                    if (close == '\0')
                        throw std::runtime_error("brae: #" + dir + " must be followed by {expression}, "
                            "\"expression\" or #{ expression #}; brae evaluates scalar expressions only.");
                    std::size_t e = k + 1;
                    int depth = 1;
                    while (e < text.size())
                    {
                        if (open == '{' && text[e] == '{') ++depth;
                        else if (text[e] == close && (open != '{' || --depth == 0)) break;
                        ++e;
                    }
                    if (e >= text.size())
                        throw std::runtime_error("brae: unterminated #" + dir + " expression");
                    bodyStart = k + 1; bodyEnd = e; next = e + 1;
                }
                // THE BODY'S OWN #eval FIRST. OpenFOAM evaluates `kref #eval{ ... };` as it reads that entry, so a later
                // `#eval{ $kref/$nutref }` sees numbers; here $macros expand before any #eval, and the body arrived holding
                // the inner directives' text (occDrivAerStaticMesh's 0/omega: "unexpected character '#'"). Evaluated
                // innermost first and written at %.17g, which reads back as the same double the entry holds in OpenFOAM.
                double value = static_cast<double>(evalExpression(
                    expandEvalDirectives(text.substr(bodyStart, bodyEnd - bodyStart), true)));
                // A SIGN GLUED TO THE DIRECTIVE is a token of its own: `-#eval{ -1 }` is OpenFOAM's `-` and `-1`
                // (ISstream.C:712-775, a lone `-` punctuation, `+` always one, :586-593), which a scalar or label read
                // takes as one number, 0 - value for `-` (Scalar.C:145-163, int32IO.C:103-120): 1. Written as text it
                // was `--1`, which strtod reads as 0. Inside a body the text is an expression's, `2 --1` its 3.
                // CONTROL BRAE_CONTROL_DICT_EVAL_SIGN_GLUED=1: glued, as before
                const std::size_t n = out.size();
                if (!body && n > 0 && (out[n - 1] == '-' || out[n - 1] == '+')
                    && (n == 1 || std::isspace(static_cast<unsigned char>(out[n - 2])) || out[n - 2] == '('
                        || out[n - 2] == '[' || out[n - 2] == '{' || out[n - 2] == '}' || out[n - 2] == ';')
                    && !dictControl("BRAE_CONTROL_DICT_EVAL_SIGN_GLUED", "a sign before an #eval is glued to its "
                                    "result as text"))
                {
                    value = out[n - 1] == '-' ? 0.0 - value : value;
                    out.pop_back();
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", value);
                out += buf;
                i = next;
                continue;
            }
        }
        out += text[i];
        ++i;
    }
    return out;
}

// An #eval written inside another #eval's expression. OpenFOAM reads the outer one's body whole (`{ }` to its balancing
// `}`, a string, or `#{ #}`; evalEntry.C:194-225), expands its `$` names and hands it to the expression scanner
// (evalEntry.C:105, :150-155), which has no `#`: it stops, "Parse error while scanning in expression"
// (fieldExprScanner.rl:592, genericRagelLemonDriver.C:155-170). Checked on the text as written, before any `$` name is
// expanded: an #eval a `$` name brings into a body is the number that entry's #eval gave, which expandEvalDirectives
// evaluates first. CONTROL BRAE_CONTROL_DICT_EVAL_NESTED=1: the inner #eval evaluated, as before
static void refuseNestedEval(const std::string& text)
{
    if (text.find("#eval") == std::string::npos
        || dictControl("BRAE_CONTROL_DICT_EVAL_NESTED", "an #eval inside an #eval's expression is evaluated"))
    {
        return;
    }
    // the text without its comments, its strings kept whole
    const auto uncommented = [](const std::string& t)
    {
        std::string out;
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            if (t[i] == '"')
            {
                const std::size_t e = t.find('"', i + 1);
                const std::size_t end = e == std::string::npos ? t.size() : e + 1;
                out += t.substr(i, end - i);
                i = end - 1;
            }
            else if (t.compare(i, 2, "//") == 0)
            {
                const std::size_t e = t.find('\n', i);
                i = e == std::string::npos ? t.size() : e - 1;
            }
            else if (t.compare(i, 2, "/*") == 0)
            {
                const std::size_t e = t.find("*/", i + 2);
                i = e == std::string::npos ? t.size() : e + 1;
                out += ' ';
            }
            else
            {
                out += t[i];
            }
        }
        return out;
    };
    const std::string t = uncommented(text);
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        if (t[i] == '"')
        {
            const std::size_t e = t.find('"', i + 1);
            i = e == std::string::npos ? t.size() : e;
            continue;
        }
        if (t.compare(i, 5, "#eval") != 0 || (i + 5 < t.size() && std::isalnum(static_cast<unsigned char>(t[i + 5]))))
        {
            continue;
        }
        std::size_t k = i + 5;
        while (k < t.size() && std::isspace(static_cast<unsigned char>(t[k]))) ++k;
        // `#eval INT ...`: the field width (evalEntry.C:194-203)
        if (k < t.size() && std::isdigit(static_cast<unsigned char>(t[k])))
        {
            while (k < t.size() && std::isdigit(static_cast<unsigned char>(t[k]))) ++k;
            while (k < t.size() && std::isspace(static_cast<unsigned char>(t[k]))) ++k;
        }
        std::size_t b = std::string::npos, e = std::string::npos, next = k;
        if (t.compare(k, 2, "#{") == 0)
        {
            b = k + 2;
            e = t.find("#}", b);
            next = e == std::string::npos ? t.size() : e + 1;
        }
        else if (k < t.size() && t[k] == '"')
        {
            b = k + 1;
            e = t.find('"', b);
            next = e == std::string::npos ? t.size() : e;
        }
        else if (k < t.size() && t[k] == '{')
        {
            b = k + 1;
            int depth = 1;
            for (std::size_t q = b; q < t.size(); ++q)
            {
                depth += t[q] == '{' ? 1 : t[q] == '}' ? -1 : 0;
                if (depth == 0)
                {
                    e = q;
                    break;
                }
            }
            next = e == std::string::npos ? t.size() : e;
        }
        if (e == std::string::npos)
        {
            i = next;
            continue;
        }
        const std::string body = t.substr(b, e - b);
        const std::size_t inner = body.find("#eval");
        if (inner != std::string::npos)
        {
            std::string shown = t.substr(i, next + 1 - i);
            for (char& c : shown)
            {
                c = c == '\n' ? ' ' : c;
            }
            throw std::runtime_error("brae: `" + shown + "` holds an #eval in its expression, which OpenFOAM's expression "
                                     "scanner does not read: it stops, \"Parse error while scanning in expression\" "
                                     "(evalEntry.C:105, :150-155, fieldExprScanner.rl:592). Refused.");
        }
        i = next;
    }
}

TokenStream::TokenStream(const std::string& path, bool expandVars)
{
    // Verbatim blocks first -- see captureVerbatim -- and once more after the includes, for a block that
    // arrives inside an included fragment.
    std::string txt = captureVerbatim(readWhole(path), verbatim_);
    const bool fv = isFvDictionaryFile(path);
    const bool control = !fv && expandVars && isControlDictFile(path);
    const bool included = (fv || control) && hasIncludeDirective(txt);
    // Expand #include directives at the text level (no-op unless a '#' is present, polyMesh stays untouched/fast).
    txt = captureVerbatim(expandIncludes(txt, dirOf(path), 0), verbatim_);
    // every token as written, before a `$` expansion or a directive drops one (ISstream.C:712-791)
    refuseIllDefinedNumbers(txt, path);
    refuseNestedEval(txt);
    if (control) txt = controlInlineExpressions(txt);
    if (control) refuseControlDictForms(txt, path);
    // Then in-file $variable macros, if requested (field reader). Done AFTER includes so a var defined in an included
    // fragment is visible. expandDictVariables strips comments + substitutes $name/${name}; stripComments below is then
    // a no-op. polyMesh/non-field reads skip this entirely (expandVars=false).
    // every other dictionary (fields, transportProperties, ...) named for its `$name` values' scoped reading
    if (expandVars) txt = expandDictVariables(txt, fv && !dictEntriesAsWritten() ? path : std::string(), control,
                                              !fv && !control ? path : std::string());
    // one entry per keyword, as OpenFOAM's dictionary holds them
    if (fv) txt = resolveDictEntries(txt, path, included);
    if (control) txt = resolveControlDictEntries(txt, path, included);
    txt = expandEvalDirectives(txt);   // after $macros: #eval bodies reference them
    std::vector<std::size_t> uniformOpen;
    std::vector<char> quoted;
    std::vector<char> signs;
    std::vector<std::string> all = tokenize(stripComments(txt), uniformOpen, &quoted, &signs);

    // Skip the leading "FoamFile { ... }" header dict, if present.
    std::size_t i = 0;
    while (i < all.size() && all[i] != "FoamFile") ++i;
    if (i < all.size())
    {
        while (i < all.size() && all[i] != "{") ++i;
        int depth = 0;
        for (; i < all.size(); ++i)
        {
            if (all[i] == "{") ++depth;
            else if (all[i] == "}") { if (--depth == 0) { ++i; break; } }
        }
    }
    else
    {
        i = 0; // no header, payload starts at the top
    }
    toks_.assign(all.begin() + i, all.end());
    quoted_.assign(quoted.begin() + static_cast<std::ptrdiff_t>(std::min(i, quoted.size())), quoted.end());
    signs_.assign(signs.begin() + static_cast<std::ptrdiff_t>(std::min(i, signs.size())), signs.end());
    for (const std::size_t at : uniformOpen)
    {
        if (at >= i)
        {
            uniformOpen_.push_back(at - i);
        }
    }
}

bool TokenStream::quotedAt(std::size_t i) const
{
    return i < quoted_.size() && quoted_[i] != 0;
}

char TokenStream::signAt(std::size_t i) const
{
    return i < signs_.size() ? signs_[i] : 0;
}

bool TokenStream::uniformListAt() const
{
    return std::binary_search(uniformOpen_.begin(), uniformOpen_.end(), pos_);
}

bool TokenStream::verbatim(const std::string& token, std::string& body) const
{
    static const std::string head = "__brae_verbatim_";
    if (token.size() <= head.size() + 2 || token.compare(0, head.size(), head) != 0) return false;
    const std::size_t n = std::strtoul(token.c_str() + head.size(), nullptr, 10);
    if (n >= verbatim_.size()) return false;
    body = verbatim_[n];
    return true;
}

const std::string& TokenStream::peek() const
{
    if (pos_ >= toks_.size()) throw std::runtime_error("brae::TokenStream: peek past end");
    return toks_[pos_];
}

std::string TokenStream::next()
{
    if (pos_ >= toks_.size()) throw std::runtime_error("brae::TokenStream: read past end");
    return toks_[pos_++];
}

void TokenStream::expect(const std::string& t)
{
    const std::string got = next();
    if (got != t)
        throw std::runtime_error("brae::TokenStream: expected '" + t + "' got '" + got + "'");
}

// A token read whole as a label, else, when it starts as a number does, as OpenFOAM's int32 read takes it (foamReadLabel:
// `1,` and `1/2` refused, `2.0` read as 2, `2.5` stopped on). Any other token reads as strtol reads it, as before.
label TokenStream::nextLabel()
{
    const std::string t = next();
    char* end = nullptr;
    const long v = std::strtol(t.c_str(), &end, 10);
    if (*end == '\0' || end == t.c_str() || foamNumberPrefixKept())
    {
        return static_cast<label>(v);
    }
    return static_cast<label>(foamReadLabel(t));
}
// OpenFOAM's tokenizer rounds a scalar within VSMALL (1e-300) of zero to zero as it reads it (foamRoundUnderflow,
// foam_token_reader.cuh), so a case's 1e-300 is OpenFOAM's 0. MEASURED on the bc_rows atmNutkWallFunction arm nut_walls_unbounded (z0 uniform 1e-300):
// OpenFOAM's wall nut is exactly -nu, log(Edash) infinite from z0 = 0, where brae's 1e-300 made log(Edash) 690 and the
// wall nut -0.70 to -0.85 nu (simpleFoam p 7.8 off, Arrhenius 6711137); rounded, 7.7e-10 (6715584). CONTROL
// BRAE_CONTROL_SCALAR_UNDERFLOW_KEPT=1: the value as strtod reads it, as before (7.819e+00 again, 6715594)
// A token that starts as a number and is not one number whole (`1,` in `(1, 0, 0)`, `1/2 0 0`) is refused by name: OpenFOAM's
// tokenizer reads the number and then `,` or `/` as punctuation, which the next component's read stops on (Scalar.C:158-170,
// VectorSpace.C:78-93). Last before the `;` it is read as the number, the rest of the entry left unread: what
// Field::assign does with a uniform value (Field.C:214-231 checks no excess tokens). A dictionary's get<scalar> does
// check, and stops on `Prt 0.85/1;` with "excess tokens" (dictionary.C:257-297); this read does not.
scalar TokenStream::nextScalar()
{
    const std::string t = next();
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (*end != '\0' && !(pos_ < toks_.size() && toks_[pos_] == ";"))
    {
        try
        {
            refuseNumberPrefix(t, "a scalar");
        }
        catch (const std::runtime_error& e)
        {
            throw std::runtime_error(std::string(e.what()) + " OpenFOAM's read of what follows stops, \"Wrong token type - "
                                     "expected scalar value, found ... punctuation\" (Scalar.C:158-172).");
        }
    }
    return static_cast<scalar>(foamRoundUnderflow(v));
}

// Binary format support
namespace {

std::vector<char> readBytes(const std::string& path)
{
    return gzSlurp(path);   // gz-aware (binary polyMesh: owner.gz/faces.gz/...)
}

void skipSpaceAndComments(const std::vector<char>& b, std::size_t& i)
{
    while (i < b.size())
    {
        const char c = b[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { ++i; }
        else if (c == '/' && i + 1 < b.size() && b[i + 1] == '/')
        {
            while (i < b.size() && b[i] != '\n') ++i;
        }
        else break;
    }
}

// Byte offset of the payload: just past the FoamFile header dict and any comment divider.
std::size_t headerPayloadOffset(const std::vector<char>& b)
{
    const std::string head(b.begin(),
                           b.begin() + std::min(b.size(), static_cast<std::size_t>(8192)));
    std::size_t i = 0;
    const std::size_t hf = head.find("FoamFile");
    if (hf != std::string::npos)
    {
        std::size_t br = head.find('{', hf);
        int depth = 0;
        for (i = br; i < b.size(); ++i)
        {
            if (b[i] == '{') ++depth;
            else if (b[i] == '}') { if (--depth == 0) { ++i; break; } }
        }
    }
    skipSpaceAndComments(b, i);
    return i;
}

// Read an ASCII list count "N (" and leave the cursor just past '('.
std::size_t readAsciiCount(const std::vector<char>& b, std::size_t& i)
{
    skipSpaceAndComments(b, i);
    std::size_t n = 0;
    bool any = false;
    while (i < b.size() && b[i] >= '0' && b[i] <= '9')
    {
        n = n * 10 + (b[i] - '0');
        ++i;
        any = true;
    }
    if (!any) throw std::runtime_error("brae binary: expected list count");
    skipSpaceAndComments(b, i);
    if (i >= b.size() || b[i] != '(') throw std::runtime_error("brae binary: expected '(' after count");
    ++i;
    return n;
}

void expectCloseParen(const std::vector<char>& b, std::size_t& i)
{
    skipSpaceAndComments(b, i);
    if (i >= b.size() || b[i] != ')') throw std::runtime_error("brae binary: expected ')'");
    ++i;
}

template <typename T>
void readRaw(const std::vector<char>& b, std::size_t& i, T* dst, std::size_t n)
{
    const std::size_t nbytes = n * sizeof(T);
    if (i + nbytes > b.size()) throw std::runtime_error("brae binary: truncated list");
    std::memcpy(dst, b.data() + i, nbytes);
    i += nbytes;
}

} // namespace

std::string foamFormat(const std::string& path)
{
    const std::vector<char> b = gzSlurp(path, 4096);   // gz-aware; only the header is needed
    const std::string s(b.begin(), b.end());
    const std::size_t fp = s.find("format");
    if (fp != std::string::npos)
    {
        const std::size_t e = s.find(';', fp);
        if (e != std::string::npos && s.substr(fp, e - fp).find("binary") != std::string::npos)
            return "binary";
    }
    return "ascii";
}

std::string foamClass(const std::string& path)
{
    const std::vector<char> b = gzSlurp(path, 4096);   // gz-aware; only the header is needed
    const std::string s = stripFoamComments(std::string(b.begin(), b.end()));
    const std::size_t ff = s.find("FoamFile");
    if (ff == std::string::npos) return "";
    const std::size_t open = s.find('{', ff);
    const std::size_t close = open == std::string::npos ? std::string::npos : s.find('}', open);
    if (close == std::string::npos) return "";
    const std::string head = s.substr(open + 1, close - open - 1);
    std::istringstream in(head);
    std::string key;
    while (in >> key)
    {
        if (key == "class")
        {
            std::string value;
            in >> value;
            if (!value.empty() && value.back() == ';') value.pop_back();
            return value;
        }
    }
    return "";
}

std::vector<vector> readBinaryPoints(const std::string& path)
{
    const std::vector<char> b = readBytes(path);
    std::size_t i = headerPayloadOffset(b);
    const std::size_t n = readAsciiCount(b, i);
    std::vector<vector> pts(n);
    readRaw(b, i, pts.data(), n);      // vector == 3 contiguous fp64 (24 bytes), LSB host
    expectCloseParen(b, i);
    return pts;
}

std::vector<label> readBinaryLabelList(const std::string& path)
{
    const std::vector<char> b = readBytes(path);
    std::size_t i = headerPayloadOffset(b);
    const std::size_t n = readAsciiCount(b, i);
    std::vector<label> v(n);
    readRaw(b, i, v.data(), n);
    expectCloseParen(b, i);
    return v;
}

void readBinaryCompactFaces(const std::string& path, std::vector<label>& offsets, std::vector<label>& verts)
{
    const std::vector<char> b = readBytes(path);
    std::size_t i = headerPayloadOffset(b);
    const std::size_t m = readAsciiCount(b, i);   // nFaces + 1 (compact CSR offsets)
    offsets.resize(m);
    readRaw(b, i, offsets.data(), m);
    expectCloseParen(b, i);
    const std::size_t k = readAsciiCount(b, i);   // total vertices
    verts.resize(k);
    readRaw(b, i, verts.data(), k);
    expectCloseParen(b, i);
}

// Byte-level helpers for the mixed ASCII/binary cellZones parser below.
namespace {

// Skip whitespace/comments, then read a token up to the next whitespace or a ( ) { } ; delimiter.
// Reads compound tokens like "List<label>" whole (the '<' '>' are not delimiters).
std::string readWordBytes(const std::vector<char>& b, std::size_t& i)
{
    skipSpaceAndComments(b, i);
    std::string w;
    while (i < b.size())
    {
        const char c = b[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r'
            || c == '(' || c == ')' || c == '{' || c == '}' || c == ';') break;
        w += c;
        ++i;
    }
    return w;
}

// Skip whitespace/comments, then require and consume the single byte `ch`.
void expectByte(const std::vector<char>& b, std::size_t& i, char ch)
{
    skipSpaceAndComments(b, i);
    if (i >= b.size() || b[i] != ch)
        throw std::runtime_error(std::string("brae binary cellZones: expected '") + ch + "'");
    ++i;
}

// Advance past the next occurrence of `ch` (consuming it). Used to skip flat entries like "type cellZone;".
void skipPastByte(const std::vector<char>& b, std::size_t& i, char ch)
{
    while (i < b.size() && b[i] != ch) ++i;
    if (i < b.size()) ++i;
}

} // namespace

std::vector<std::pair<std::string, std::vector<label>>> readBinaryCellZones(const std::string& path)
{
    const std::vector<char> b = readBytes(path);
    std::size_t i = headerPayloadOffset(b);        // past the FoamFile header (incl. nested meta{})
    const std::size_t nz = readAsciiCount(b, i);   // nZones, cursor left just past the outer '('
    std::vector<std::pair<std::string, std::vector<label>>> zones;
    zones.reserve(nz);
    for (std::size_t z = 0; z < nz; ++z)
    {
        const std::string name = readWordBytes(b, i);   // zone name (glued after '(' / previous '}')
        expectByte(b, i, '{');
        std::vector<label> cells;
        for (;;)
        {
            skipSpaceAndComments(b, i);
            if (i < b.size() && b[i] == '}') { ++i; break; }
            const std::string key = readWordBytes(b, i);
            if (key == "cellLabels")
            {
                // Optional compound token "List<label>" (some writers omit it: `cellLabels N(...)`).
                skipSpaceAndComments(b, i);
                if (i < b.size() && !(b[i] >= '0' && b[i] <= '9'))
                    readWordBytes(b, i);
                // An EMPTY list is written as `cellLabels List<label> 0;` -- a count with NO
                // parenthesised body at all, which is what OF emits for a zone that matched no cells
                // (simpleFoam/turbineSiting after a serial topoSet). Demanding '(' unconditionally
                // threw "expected '(' after count" and took the whole case down on a legal file.
                {
                    std::size_t probe = i;
                    skipSpaceAndComments(b, probe);
                    std::size_t cnt = 0; bool any = false;
                    while (probe < b.size() && b[probe] >= '0' && b[probe] <= '9')
                    { cnt = cnt*10 + (b[probe]-'0'); ++probe; any = true; }
                    skipSpaceAndComments(b, probe);
                    if (any && cnt == 0 && probe < b.size() && b[probe] == ';')
                    {
                        i = probe;                 // empty zone: nothing to read
                        skipPastByte(b, i, ';');
                        continue;
                    }
                }
                const std::size_t n = readAsciiCount(b, i);   // count, cursor just past '('
                cells.resize(n);
                readRaw(b, i, cells.data(), n);               // n raw int32 labels
                expectCloseParen(b, i);
                skipPastByte(b, i, ';');
            }
            else
            {
                skipPastByte(b, i, ';');   // e.g. "type cellZone;"
            }
        }
        zones.emplace_back(name, std::move(cells));
    }
    return zones;
}

} // namespace brae
