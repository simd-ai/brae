#pragma once
// brae::writeVolField, write a converged volume field in OpenFOAM's own structure. Unlike a raw text splice, this
// emits a fully RESOLVED field like OpenFOAM does: the internalField is the solved nonuniform list, and the
// boundaryField is written per mesh patch with an explicit `type` (+ value) entry, patch groups expanded, #include /
// #includeEtc / $macros / $internalField all resolved. So the file loads in any OpenFOAM reader (paraFoam, the
// built-in ParaView reader, postProcess, foamToVTK) exactly like a case OpenFOAM wrote itself.
#include "cf_types.cuh"
#include "foam_field_reader.cuh"   // readField -> FieldData/PatchFieldData (resolves includes/macros/$internalField)
#include "foam_dict.cuh"           // compileFoamRegex, isConstraintPatchType (same matching as buildField)
#include "patch_entry_lookup.cuh"   // findPatchEntry: the entry each patch takes, as buildField
#include "foam_token_reader.cuh"   // gzSlurp: the template field may be gzipped (OF writeCompression on)
#include "fv_patch.cuh"            // FvPatch (name / type / inGroups)
#include "field_write_format.cuh"   // FieldWriteFormat: binary, fast
#include "coded_patch_entries.cuh"  // readPatchDicts, codedWriteEntries: a coded patch's name and code, echoed
#include "nut_wall_function.cuh"     // defaultWallBlender, wallBlendName: the wall functions' blender as written
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <thread>

namespace brae {

// A switch the field reader took (the reader stops on a word Switch cannot read); absent, false.
// CONTROL BRAE_CONTROL_SWITCH_WORDS_HAND=1: true only as true, yes or on, as before
inline bool writtenSwitch(const std::string& w, const char* key, bool quoted = false)
{
    if (w.empty()) return false;
    if (FoamDict::switchWordsByHand()) return w == "true" || w == "yes" || w == "on";
    return FoamDict::switchAt(w, key, quoted);
}

// THE WRITE PATH'S OPTIONS AND COUNTERS (2026-11-19, the 66 M cell DrivAer I/O study). A driver that takes the options sets them once,
// before its first write; unset, every file is written as it always was.
//   binary  OpenFOAM's `writeFormat binary`: each nonuniform list as its raw little-endian doubles, as v2412 writes one (" \nN\n(",
//           the bytes, ")"; an empty list " 0"), the header `format binary` with OpenFOAM's arch line, so a restart reads back the
//           exact doubles. Only a driver all of whose fields go through these functions sets it (the multi-GPU driver).
//   fast    an ASCII list's values formatted in blocks by std::to_chars instead of one operator<< a value (by BRAE_WRITE_THREADS
//           threads on a long list), the file built in memory and written in one call. The same bytes: to_chars general at a
//           precision is printf's %.*g, which is what an ostream prints a double as at that precision.
// Either keeps a template's header and boundary between writes (keyed by its path, size and modification time) instead of re-reading
// and re-parsing it at every write: 3.8 s a write a rank on the 66 M DrivAer's start fields.
// The counters, in milliseconds and bytes, are read and cleared by the caller's timing report.
struct FieldWriteStats
{
    double templateMs = 0.0;   // the template read and parsed, or found in the cache
    double formatMs = 0.0;     // the values formatted; on the streaming path formatted AND written, the two interleaved
    double fileMs = 0.0;       // the file opened, written and closed (the in-memory path only)
    std::uint64_t bytes = 0;
    int files = 0;
};
// a thread's own: a background writer (the multi-GPU driver's BRAE_WRITE_ASYNC) counts its writes apart from the step's thread
inline FieldWriteStats& fieldWriteStats()
{
    static thread_local FieldWriteStats s;
    return s;
}
inline double writeMsSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
// the in-memory file: an ostream's bytes appended to a string, written in one call by writeFoamFile
class FoamFileBuffer : public std::streambuf
{
public:
    std::string data;

protected:
    int_type overflow(int_type c) override
    {
        if (c != traits_type::eof())
        {
            data.push_back(static_cast<char>(c));
        }
        return c;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override
    {
        data.append(s, static_cast<std::size_t>(n));
        return n;
    }
};
inline void writeFoamFile(const std::string& path, const std::string& data)
{
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
    const std::size_t written = std::fwrite(data.data(), 1, data.size(), f);
    const int closed = std::fclose(f);
    if (written != data.size() || closed != 0)
        throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
    FieldWriteStats& s = fieldWriteStats();
    s.fileMs += writeMsSince(t0);
    s.bytes += data.size();
    s.files += 1;
}
// a file's body done: the in-memory one written in one call (its formatting and its file system time counted apart), the streamed one
// closed (the two counted together, as they happen together)
inline void finishFoamFile(
    const std::string& path,
    bool inMemory,
    FoamFileBuffer& buffer,
    std::ofstream& file,
    std::chrono::steady_clock::time_point t0)
{
    FieldWriteStats& s = fieldWriteStats();
    if (inMemory)
    {
        s.formatMs += writeMsSince(t0);
        writeFoamFile(path, buffer.data);
        return;
    }
    const std::streamoff at = file.tellp();
    file.close();
    if (!file) throw std::runtime_error("cannot write " + path);
    s.formatMs += writeMsSince(t0);
    s.bytes += at > 0 ? static_cast<std::uint64_t>(at) : 0;
    s.files += 1;
}
// a FoamFile header made to say what follows it: `format binary` with OpenFOAM's arch line (added where the header has none), or
// `format ascii` (a binary template's header, the lists written as text)
inline std::string foamHeaderInFormat(const std::string& header, bool binary)
{
    if (!binary)
    {
        static const std::regex binRe("format\\s+binary\\s*;");
        return std::regex_replace(header, binRe, std::string("format      ascii;"));
    }
    static const std::regex fmtRe("format\\s+(ascii|binary)\\s*;");
    std::string h = std::regex_replace(header, fmtRe, std::string("format      binary;"));
    if (h.find("arch") == std::string::npos)
    {
        const std::size_t at = h.find("format      binary;");
        const std::string arch = "\n    arch        \"LSB;label=" + std::to_string(8 * sizeof(label)) + ";scalar="
                               + std::to_string(8 * sizeof(scalar)) + "\";";
        if (at != std::string::npos)
        {
            h.insert(at + std::strlen("format      binary;"), arch);
        }
    }
    return h;
}

inline void formatFoamValue(std::ostream& os, scalar v) { os << v; }
inline void formatFoamValue(std::ostream& os, const vector& v) { os << '(' << v.x << ' ' << v.y << ' ' << v.z << ')'; }
inline const char* foamListType(scalar) { return "List<scalar>"; }
inline const char* foamListType(const vector&) { return "List<vector>"; }
inline void formatFoamValue(std::ostream& os, const symmTensor& t)
{
    os << '(' << t.xx << ' ' << t.xy << ' ' << t.xz << ' ' << t.yy << ' ' << t.yz << ' ' << t.zz << ')';
}
inline const char* foamListType(const symmTensor&) { return "List<symmTensor>"; }
inline const char* foamClassName(const symmTensor&) { return "volSymmTensorField"; }
inline const char* foamClassName(scalar) { return "volScalarField"; }
inline const char* foamClassName(const vector&) { return "volVectorField"; }

// one value as text appended to a buffer: what `os << std::setprecision(p) << v` prints
inline void appendFoamValue(std::string& s, scalar v, int precision)
{
    char b[48];
    const std::to_chars_result r = std::to_chars(b, b + sizeof(b), v, std::chars_format::general, precision);
    s.append(b, r.ptr);
}
inline void appendFoamValue(std::string& s, const vector& v, int precision)
{
    s += '(';
    appendFoamValue(s, v.x, precision);
    s += ' ';
    appendFoamValue(s, v.y, precision);
    s += ' ';
    appendFoamValue(s, v.z, precision);
    s += ')';
}
inline void appendFoamValue(std::string& s, const symmTensor& t, int precision)
{
    s += '(';
    appendFoamValue(s, t.xx, precision);
    s += ' ';
    appendFoamValue(s, t.xy, precision);
    s += ' ';
    appendFoamValue(s, t.xz, precision);
    s += ' ';
    appendFoamValue(s, t.yy, precision);
    s += ' ';
    appendFoamValue(s, t.yz, precision);
    s += ' ';
    appendFoamValue(s, t.zz, precision);
    s += ')';
}
// a list's values as text, each followed by `sep`, at the stream's precision: one operator<< a value, or (fast) formatted in blocks
template <typename T>
inline void writeFoamValues(
    std::ostream& os,
    const T* v,
    std::size_t n,
    char sep)
{
    if (!fieldWriteFormat().fast)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            formatFoamValue(os, v[i]);
            os << sep;
        }
        return;
    }
    const int precision = static_cast<int>(os.precision());
    // BRAE_WRITE_THREADS (default 8): a long list's values formatted by that many threads, each its own contiguous slice into its own
    // text, the texts then written in order -- the same bytes as one thread's (a value's text depends on the value alone). The 66 M
    // DrivAer's write was 18 s of one core's formatting a rank in 4.2 GB (Arrhenius job 5496607), each rank with 72 cores idle
    static const unsigned threads = []()
    {
        const char* e = std::getenv("BRAE_WRITE_THREADS");
        const int t = e ? std::atoi(e) : 8;
        return static_cast<unsigned>(t < 1 ? 1 : (t > 64 ? 64 : t));
    }();
    const std::size_t perThread = std::size_t(1) << 18;
    if (threads > 1 && n >= 2 * perThread)
    {
        const std::size_t t = std::min<std::size_t>(threads, n / perThread);
        std::vector<std::string> text(t);
        std::vector<std::thread> pool;
        pool.reserve(t);
        for (std::size_t k = 0; k < t; ++k)
        {
            pool.emplace_back([&, k]()
            {
                const std::size_t lo = n * k / t;
                const std::size_t hi = n * (k + 1) / t;
                std::string& b = text[k];
                b.reserve((hi - lo) * 16);
                for (std::size_t i = lo; i < hi; ++i)
                {
                    appendFoamValue(b, v[i], precision);
                    b += sep;
                }
            });
        }
        for (std::thread& th : pool)
        {
            th.join();
        }
        for (const std::string& b : text)
        {
            os.write(b.data(), static_cast<std::streamsize>(b.size()));
        }
        return;
    }
    const std::size_t block = std::size_t(1) << 20;
    std::string b;
    b.reserve(block + 512);
    for (std::size_t i = 0; i < n; ++i)
    {
        appendFoamValue(b, v[i], precision);
        b += sep;
        if (b.size() >= block)
        {
            os.write(b.data(), static_cast<std::streamsize>(b.size()));
            b.clear();
        }
    }
    os.write(b.data(), static_cast<std::streamsize>(b.size()));
}
// a nonuniform list in OpenFOAM's binary form, after its `List<T>` word: " \nN\n(" the raw bytes ")"; an empty one " 0"
template <typename T>
inline void writeFoamBinaryList(
    std::ostream& os,
    const T* v,
    std::size_t n)
{
    static_assert(sizeof(scalar) == 8 && sizeof(T) % sizeof(scalar) == 0, "a binary list is written as doubles");
    if (n == 0)
    {
        os << " 0";
        return;
    }
    os << " \n" << n << "\n(";
    os.write(reinterpret_cast<const char*>(v), static_cast<std::streamsize>(n * sizeof(T)));
    os << ')';
}
// a nonuniform list entry from after its `List<T>` word to its ';' and the line's end: " \nN\n(\n" one value a line ")\n;\n" in ASCII,
// OpenFOAM's binary list then ";\n" in binary
template <typename T>
inline void writeFoamListEntry(
    std::ostream& os,
    const T* v,
    std::size_t n)
{
    if (fieldWriteFormat().binary)
    {
        writeFoamBinaryList(os, v, n);
        os << ";\n";
        return;
    }
    os << " \n" << n << "\n(\n";
    writeFoamValues(os, v, n, '\n');
    os << ")\n;\n";
}

// An atmospheric wall function's z0 as OpenFOAM writes the PatchFunction1 back, so a restart reads the same function: a
// ConstantField as `constant <v>` when uniform and as its nonuniform list otherwise (ConstantField.C:314-331), a table of time
// as Table::writeData, `table;` and the points under z0Coeffs (Table.C:103-124; clamp and linear, the only ones read, are
// TableBase's defaults and not written, TableBase.C:348-366)
template <typename T>
inline void writeAtmZ0(
    std::ostream& os,
    const PatchFieldData<T>& d)
{
    if (d.hasAblZ0Values && d.unsupportedFunction1 == "z0 nonuniform")
    {
        // Field::writeEntry: `uniform` when every face holds one value
        const std::vector<scalar>& v = d.ablZ0Values;
        if (!v.empty() && std::all_of(v.begin(), v.end(), [&](scalar x) { return x == v.front(); }))
        {
            os << "        z0              uniform " << v.front() << ";\n";
            return;
        }
        os << "        z0              nonuniform List<scalar>";
        writeFoamListEntry(os, v.data(), v.size());
        return;
    }
    if (d.hasAblZ0Table && d.unsupportedFunction1 == "z0 table")
    {
        const std::vector<std::pair<scalar, scalar>>& e = d.ablZ0Table.entries();
        os << "        z0              table;\n"
           << "        z0Coeffs\n"
           << "        {\n"
           << "            values          " << e.size() << "(";
        for (std::size_t i = 0; i < e.size(); ++i)
        {
            os << (i ? " (" : "(") << e[i].first << ' ' << e[i].second << ')';
        }
        os << ");\n"
           << "        }\n";
        return;
    }
    os << "        z0              constant " << d.ablZ0 << ";\n";
}

// Write "uniform <v>;" or "nonuniform List<...> N (...);" for a boundary entry field.
// OpenFOAM's FoamFile `location` is the TIME DIRECTORY NAME -- `location "269";` -- never a path. brae's
// surface writer put the whole output path there, so two otherwise identical runs in different
// directories wrote different phi files (tests/gs_device_loop_identity caught it as a byte diff), and
// the vol writer echoed its 0/ template's `location "0"` into every later time. Both now write what
// OpenFOAM writes. Readers ignore the entry; a diff does not.
inline std::string timeDirName(const std::string& outPath)
{
    const std::size_t slash = outPath.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? std::string(".") : outPath.substr(0, slash);
    const std::size_t s2 = dir.find_last_of('/');
    return (s2 == std::string::npos) ? dir : dir.substr(s2 + 1);
}

template <typename T>
inline void writeFieldValue(
    std::ostream& os,
    bool uniform,
    const T& uval,
    const std::vector<T>& vals)
{
    if (uniform)
    {
        os << "uniform ";
        formatFoamValue(os, uval);
        os << ";\n";
    }
    else if (fieldWriteFormat().binary)
    {
        os << "nonuniform " << foamListType(T{});
        writeFoamBinaryList(os, vals.data(), vals.size());
        os << ";\n";
    }
    else
    {
        os << "nonuniform " << foamListType(T{}) << " " << vals.size() << "(";
        writeFoamValues(os, vals.data(), vals.size(), ' ');
        os << ");\n";
    }
}

// One boundaryField patch entry in OpenFOAM structure: type, then the value entries the reader resolved (inletValue
// for inletOutlet/mixed, value for value-holding BCs). BCs that hold no value (zeroGradient/slip/symmetry/...) write
// just the type, matching OpenFOAM's output.
// The `expression` PatchFunction1 dictionary, written back as it was read: OpenFOAM's PatchExprField::
// writeData echoes dict_ (PatchFunction1Expression.C:147), so a restart from brae's output -- by OpenFOAM
// or by brae -- re-reads the same expression, variables and functions<> tables. The functions<> tokens
// are re-emitted one entry per line. The tokenizer strips quotes, so a token that could only have come
// from a quoted string -- one with whitespace, or a multi-character one holding a delimiter, like the
// regex "(?i).*walls" -- is quoted again; the single-character delimiters `{ } ( ) ;` are the
// tokenizer's own and are written bare. (OpenFOAM read brae's output with those quoted, at the
// functionObjectTrigger's `{`, as "Unexpected '}' while reading dictionary entry".)
inline void writePatchExprDict(std::ostream& os, const PatchExprSpec& e)
{
    auto quoteIfNeeded = [](const std::string& t)
    {
        const bool delimiter = t.size() == 1 && std::string("(){};").find(t[0]) != std::string::npos;
        const bool needs = t.empty()
                        || (!delimiter && t.find_first_of(" \t\r\n(){};\"$#") != std::string::npos);
        return needs ? "\"" + t + "\"" : t;
    };
    os << "        uniformValue\n        {\n            type            expression;\n";
    for (const PatchExprSpec::FunctionDict& fd : e.functionDicts)
    {
        os << "            " << fd.key << "\n            {\n";
        int depth = 1;
        bool lineStart = true;
        for (const std::string& t : fd.tokens)
        {
            if (t == "}") --depth;
            if (lineStart) os << std::string(static_cast<std::size_t>(12 + 4 * depth), ' ');
            else           os << ' ';
            os << quoteIfNeeded(t);
            lineStart = (t == ";" || t == "{" || t == "}");
            if (lineStart) os << '\n';
            if (t == "{") ++depth;
        }
        if (!lineStart) os << '\n';
        os << "            }\n";
    }
    os << "            variables\n            (\n";
    for (const std::string& v : e.variables) os << "                \"" << v << "\"\n";
    os << "            );\n"
       << "            expression\n            #{" << e.expression << "#};\n"
       << "        }\n";
}

// A wall function's own entries, as OpenFOAM's write() emits them (the order of nutWallFunction, omegaWallFunction,
// epsilonWallFunction, nutkRoughWallFunction and nutUSpaldingWallFunction's write/writeLocalEntries): the blender's
// `blending` (and `n` under binomial), always, for the four that blend; omega's beta1, epsilon's lowReCorrection,
// Cmu/kappa/E and Spalding's maxIter/tolerance where they are not OpenFOAM's defaults (writeEntryIfDifferent); the rough
// wall's Cs and Ks, always (both MUST_READ). The writer dropped them all, so a restart from brae's write ran OpenFOAM's
// defaults where the case had said otherwise: the official occDrivAerStaticMesh's `tolerance 1e-9` on every car wall
// came back as 0.01, which also switches Spalding's Newton to its other start (nutUSpaldingWallFunction.C:69)
template <typename T>
inline void writeWallFunctionEntries(
    std::ostream& os,
    const PatchFieldData<T>& d)
{
    if (d.type.find("WallFunction") == std::string::npos || d.hasABL || d.type == "kqRWallFunction")
    {
        return;
    }
    // compressible::alphatJayatillekeWallFunction writes its Prt, kappa and E where they differ from 0.85, 0.41 and 9.8
    // (alphatJayatillekeWallFunctionFvPatchScalarField.C:327-334): dropped, a restart would run the defaults
    if (d.type == "compressible::alphatJayatillekeWallFunction")
    {
        if (d.Prt != scalar(0.85))
        {
            os << "        Prt             " << d.Prt << ";\n";
        }
        if (d.wfKappa != scalar(0.41))
        {
            os << "        kappa           " << d.wfKappa << ";\n";
        }
        if (d.wfE != scalar(9.8))
        {
            os << "        E               " << d.wfE << ";\n";
        }
        return;
    }
    // compressible::alphatWallFunction writes its Prt where it differs from 0.85 (alphatWallFunctionFvPatchScalarField.C
    // :131-136, writeEntryIfDifferent), and its dictionary constructor reads it back with that default (:76). Dropped,
    // a restart from brae's own write ran alphat_w = rho_w nut_w/0.85 where the case had said otherwise. CONTROL
    // BRAE_CONTROL_ALPHAT_PRT_DROPPED=1: not written, as before
    if (d.type == "compressible::alphatWallFunction" || d.type == "alphatWallFunction")
    {
        static const bool dropped = std::getenv("BRAE_CONTROL_ALPHAT_PRT_DROPPED") != nullptr;
        if (!dropped && d.Prt != scalar(0.85))
        {
            os << "        Prt             " << d.Prt << ";\n";
        }
        return;
    }
    const bool omega = d.type == "omegaWallFunction";
    const bool epsilon = d.type == "epsilonWallFunction";
    // atmNutWallFunction, atmNutUWallFunction and atmNutkWallFunction write nutWallFunction's entries too (their write()
    // calls it first, atmNutWallFunctionFvPatchScalarField.C:235-240, atmNutUWallFunctionFvPatchScalarField.C:214-219,
    // atmNutkWallFunctionFvPatchScalarField.C:222-227; writeLocalEntries is not virtual, so nutWallFunction's own, the wall
    // coefficients, nutWallFunctionFvPatchScalarField.C:73-80, :188-195). atmNutk's were dropped: a restart from brae's own
    // write ran 0.09 and 0.41 where the wall had said 0.085 and 0.40 (RESTART 5.760e-02 from OpenFOAM's, pimpleFoam
    // atmNutkWallFunction-coeffs, the arm's own run, 2026-12-18). CONTROL BRAE_CONTROL_ATMNUTK_COEFFS_DROPPED=1: not
    // written, as before
    static const bool atmNutkDropped = std::getenv("BRAE_CONTROL_ATMNUTK_COEFFS_DROPPED") != nullptr;
    const bool nut = d.type.compare(0, 3, "nut") == 0 || d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction"
                     || (d.type == "atmNutkWallFunction" && !atmNutkDropped);
    const bool blended = omega || epsilon || d.type == "nutkWallFunction" || d.type == "nutUWallFunction";
    auto coefficients = [&]()
    {
        if (d.wfCmu != scalar(0.09))
        {
            os << "        Cmu             " << d.wfCmu << ";\n";
        }
        if (d.wfKappa != scalar(0.41))
        {
            os << "        kappa           " << d.wfKappa << ";\n";
        }
        if (d.wfE != scalar(9.8))
        {
            os << "        E               " << d.wfE << ";\n";
        }
    };
    auto blending = [&]()
    {
        // wallFunctionBlenders::writeEntries (wallFunctionBlenders.C:88-96): the blender always, n under binomial only, each
        // with the condition's own default where the case named none (defaultWallBlender: n 2 for omega and epsilon, 4 for
        // nutk and nutU). n 2 on a nut patch restarted a `blending binomial;` wall on another exponent
        const WallBlender def = defaultWallBlender(d.type);
        const std::string b = d.wfBlending.empty() ? std::string(wallBlendName(def.kind)) : d.wfBlending;
        os << "        blending        " << b << ";\n";
        if (b == "binomial")
        {
            os << "        n               " << (d.hasWfBlendN ? d.wfBlendN : def.n) << ";\n";
        }
    };
    // nutTabulatedWallFunction's writeLocalEntries replaces nutWallFunction's: uPlusTable alone, no wall coefficients
    // (nutUTabulatedWallFunctionFvPatchScalarField.C:89-95; OpenFOAM's written nut carries the one line)
    if (d.type == "nutTabulatedWallFunction")
    {
        os << "        uPlusTable      " << d.uPlusTable << ";\n";
        return;
    }
    if (nut)
    {
        coefficients();
        if (blended)
        {
            blending();
        }
        // nutURoughWallFunction's entries as its writeLocalEntries writes them, the three roughness values always and
        // maxIter and tolerance where they differ from 10 and 1e-4 (nutURoughWallFunctionFvPatchScalarField.C:219-229)
        if (d.type == "nutURoughWallFunction")
        {
            os << "        roughnessHeight " << d.roughnessHeight << ";\n"
               << "        roughnessConstant " << d.roughnessConstant << ";\n"
               << "        roughnessFactor " << d.roughnessFactor << ";\n";
            if (d.nutMaxIter != 10)
            {
                os << "        maxIter         " << d.nutMaxIter << ";\n";
            }
            if (d.hasNutTolerance && d.nutTolerance != scalar(1.0e-4))
            {
                os << "        tolerance       " << d.nutTolerance << ";\n";
            }
        }
        // nutUBlendedWallFunction's exponent where it differs from 4 (nutUBlendedWallFunctionFvPatchScalarField.C:127-133)
        if (d.type == "nutUBlendedWallFunction" && d.hasWfBlendN && d.wfBlendN != scalar(4))
        {
            os << "        n               " << d.wfBlendN << ";\n";
        }
        if (d.type == "nutkRoughWallFunction")
        {
            os << "        Cs              ";
            writeFieldValue(os, d.roughCsUniform, d.roughCsUniformValue, d.roughCsValues);
            os << "        Ks              ";
            writeFieldValue(os, d.roughKsUniform, d.roughKsUniformValue, d.roughKsValues);
        }
        if (d.type == "nutUSpaldingWallFunction")
        {
            if (d.nutMaxIter != 10)
            {
                os << "        maxIter         " << d.nutMaxIter << ";\n";
            }
            if (d.nutTolerance != scalar(0.01))
            {
                os << "        tolerance       " << d.nutTolerance << ";\n";
            }
        }
        return;
    }
    // atmEpsilonWallFunction / atmOmegaWallFunction write their own writeLocalEntries in place of the base's: epsilon's
    // lowReCorrection where true, z0 (a PatchFunction1, `constant <v>` as OpenFOAM writes the uniform one), then the wall
    // coefficients (atmEpsilonWallFunctionFvPatchScalarField.C:119-133, atmOmegaWallFunctionFvPatchScalarField.C:104-115);
    // no blending and no beta1
    if (d.type == "atmEpsilonWallFunction" || d.type == "atmOmegaWallFunction")
    {
        if (d.type == "atmEpsilonWallFunction" && d.epsLowRe)
        {
            os << "        lowReCorrection 1;\n";
        }
        writeAtmZ0(os, d);
        coefficients();
        return;
    }
    // kLowReWallFunction's own entries where they differ from its defaults, before the wall coefficients
    // (kLowReWallFunctionFvPatchScalarField.C:36-46)
    if (d.type == "kLowReWallFunction")
    {
        if (d.kLowReCeps2 != scalar(1.9))
        {
            os << "        Ceps2           " << d.kLowReCeps2 << ";\n";
        }
        if (d.kLowReCk != scalar(-0.416))
        {
            os << "        Ck              " << d.kLowReCk << ";\n";
        }
        if (d.kLowReBk != scalar(8.366))
        {
            os << "        Bk              " << d.kLowReBk << ";\n";
        }
        if (d.kLowReC != scalar(11.0))
        {
            os << "        C               " << d.kLowReC << ";\n";
        }
    }
    if (blended)
    {
        blending();
    }
    if (omega && d.wfBeta1 != scalar(0.075))
    {
        os << "        beta1           " << d.wfBeta1 << ";\n";
    }
    if (epsilon && d.epsLowRe)
    {
        os << "        lowReCorrection true;\n";
    }
    if (omega || epsilon || d.type == "kLowReWallFunction")
    {
        coefficients();
    }
}

// a table's outOfBounds and interpolationScheme where they are not TableBase's defaults (TableBase::writeEntries,
// TableBase.C:348-365), at `indent`: inside the <key>Coeffs a table is written with, or at the patch's level after an
// inline table, where the reader takes them back from (Function1New.C:121-132)
inline void writeTableKeys(
    std::ostream& os,
    const TableKeys& k,
    int indent)
{
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    if (k.bounding != TableBounding::clamp)
    {
        os << pad << "outOfBounds     " << tableBoundingName(k.bounding) << ";\n";
    }
    if (k.spline)
    {
        os << pad << "interpolationScheme spline;\n";
    }
}

// The generic family's own entries (U14), as each one's write() emits them: uniformFixedGradient's uniformGradient
// (uniformFixedGradientFvPatchField.C:170-180), uniformInletOutlet's uniformInletValue (uniformInletOutletFvPatchField.C
// :180-186), uniformMixed's three (uniformMixedFvPatchField.C:247-266), scaledFixedValue's scale and refValue dictionary
// (scaledFixedValueFvPatchField.C:182-192), fixedProfile's profile, direction and origin (fixedProfileFvPatchField.C
// :143-151). Each PatchFunction1 in the ConstantField form (`uniform`/`nonuniform`), each Function1 as `constant`
template <typename T>
inline void writeGenericEntries(
    std::ostream& os,
    const PatchFieldData<T>& d)
{
    if (d.genericType == "uniformFixedGradient")
    {
        os << "        uniformGradient ";
        writeFieldValue(os, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
    }
    else if (d.genericType == "uniformInletOutlet")
    {
        os << "        uniformInletValue constant ";
        formatFoamValue(os, d.inletUniformValue);
        os << ";\n";
    }
    else if (d.genericType == "uniformMixed")
    {
        if (d.hasUmValue)
        {
            os << "        uniformValue    ";
            writeFieldValue(os, d.refValueUniform, d.refValueUniformValue, d.refValues);
        }
        if (d.hasUmGradient)
        {
            os << "        uniformGradient ";
            writeFieldValue(os, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
        }
        if (d.hasUmFraction)
        {
            os << "        uniformValueFraction ";
            writeFieldValue(os, d.vfUniform, d.vfUniformValue, d.vfValues);
        }
    }
    else if (d.genericType == "scaledFixedValue")
    {
        os << "        scale           constant " << d.scale << ";\n";
        os << "        refValue\n        {\n            type            fixedValue;\n            value           ";
        writeFieldValue(os, d.scaledRefUniform, d.scaledRefUniformValue, d.scaledRefValues);
        os << "        }\n";
    }
    if (d.genericType == "fixedProfile" && d.hasProfile)
    {
        os << "        profile         " << (d.profileIsPolynomial ? "polynomial" : "table") << " (";
        if (d.profileIsPolynomial)
        {
            for (const auto& term : d.profilePolynomial)
            {
                os << "(";
                formatFoamValue(os, term.first);
                os << " ";
                formatFoamValue(os, term.second);
                os << ") ";
            }
        }
        else
        {
            for (const auto& e : d.profileTable)
            {
                os << "(" << e.first << " ";
                formatFoamValue(os, e.second);
                os << ") ";
            }
        }
        os << ");\n";
        writeTableKeys(os, d.profileKeys, 8);
        os << "        direction       ";
        formatFoamValue(os, d.profileDirection);
        os << ";\n        origin          " << d.profileOrigin << ";\n";
    }
}

// A Function1<scalar> of a fan's, as Function1::writeData forms it: `<key> constant <v>;` for a constant
// (Constant.C:116-122), else `<key> table|polynomial N((x y) ...);` from its points
inline void writeFanFunction1(
    std::ostream& os,
    const std::string& key,
    const Function1& f)
{
    std::string pad(16 > key.size() ? 16 - key.size() : 1, ' ');
    if (const Function1Of<scalar>* g = f.generalForm())
    {
        g->write(os, key, "        ", [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
        return;
    }
    if (f.isPolynomial() || f.entries().size() > 1)
    {
        const auto& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
        os << "        " << key << pad << (f.isPolynomial() ? "polynomial" : "table") << "\n        " << pts.size() << "(";
        for (std::size_t i = 0; i < pts.size(); ++i)
        {
            os << (i ? " (" : "(");
            formatFoamValue(os, pts[i].first);
            os << ' ';
            formatFoamValue(os, pts[i].second);
            os << ')';
        }
        os << ");\n";
        return;
    }
    os << "        " << key << pad << "constant ";
    formatFoamValue(os, f.value(0));
    os << ";\n";
}

// THE PRESSURE FAMILY OF U11: the inputs each condition's write() emits that the shared reader keeps no slot for,
// echoed token for token from the entry they were read from (none of them changes in a run). The state a condition
// carries (the plenum's density and temperature, the syringe's mass) is the solver's, handed over in `extra`.
//   uniformDensityHydrostaticPressure  rho, pRefValue, pRefPoint (uniformDensityHydrostaticPressureFvPatchScalarField.C:141-145)
//   rotatingTotalPressure              omega, a Function1<vector>, inline or with its omegaCoeffs (:125-129)
//   syringePressure                    Ap, Sp, VsI, tas, tae, tds, tde, psI, psi (:231-248); its ams is the solver's
//   plenumPressure                     gamma, R, supplyMassFlowRate, supplyTotalTemperature, plenumVolume, [rho],
//                                      inletAreaRatio, inletDischargeCoefficient, [timeScale] (:305-325); its
//                                      plenumDensity and plenumTemperature are the solver's
template <typename T>
inline void writePressureFamilyInputs(
    std::ostream& os,
    const PatchFieldData<T>& d)
{
    std::vector<std::string> keys;
    if (d.type == "uniformDensityHydrostaticPressure")
    {
        keys = {"rho", "pRefValue", "pRefPoint"};
    }
    if (d.type == "rotatingTotalPressure")
    {
        // ...and an inline omega table's patch-level outOfBounds and interpolationScheme (Function1New.C:121-132)
        keys = {"omega", "outOfBounds", "interpolationScheme"};
    }
    if (d.type == "syringePressure")
    {
        keys = {"Ap", "Sp", "VsI", "tas", "tae", "tds", "tde", "psI", "psi"};
    }
    if (d.type == "plenumPressure")
    {
        keys = {"gamma", "R", "supplyMassFlowRate", "supplyTotalTemperature", "plenumVolume", "rho", "inletAreaRatio",
                "inletDischargeCoefficient", "timeScale"};
    }
    // ...and the thermal conditions of U09 on T, the same way: their write()s' inputs (wallHeatTransferFvPatchScalarField.C
    // :170-176, externalWallHeatFluxTemperatureFvPatchScalarField.C:463-523 with temperatureCoupledBase::write,
    // lumpedMassWallTemperatureFvPatchScalarField.C:218-228, totalFlowRateAdvectiveDiffusiveFvPatchScalarField.C:182-191,
    // inletOutletTotalTemperatureFvPatchScalarField.C:185-195). lumpedMassWallTemperature's state is its value
    if (d.type == "wallHeatTransfer")
    {
        keys = {"Tinf", "alphaWall"};
    }
    if (d.type == "externalWallHeatFluxTemperature")
    {
        keys = {"kappaMethod", "kappa", "alpha", "alphaAni", "kappaValue", "alphaValue", "mode", "Q", "q", "h", "Ta",
                "thicknessLayers", "kappaLayers", "emissivity", "relaxation", "qr", "qrRelaxation"};
    }
    if (d.type == "lumpedMassWallTemperature")
    {
        keys = {"kappaMethod", "kappa", "alpha", "alphaAni", "kappaValue", "alphaValue", "Cp", "mass"};
    }
    if (d.type == "totalFlowRateAdvectiveDiffusive")
    {
        keys = {"phi", "rho", "massFluxFraction"};
    }
    if (d.type == "inletOutletTotalTemperature")
    {
        keys = {"U", "phi", "psi", "gamma", "T0"};
    }
    // ...and the Mach-number pair (mach_number_patch_fields.cuh), whose write()s emit their inputs before the value
    // (outletMachNumberPressureFvPatchScalarField.C:245-260, supersonicFreestreamFvPatchVectorField.C:288-299); neither
    // carries state beyond its value (a supersonicFreestream restarts with refValue = value and valueFraction 1, .C:80-84)
    if (d.type == "outletMachNumberPressure")
    {
        keys = {"pBack", "c1", "A1", "choked", "relax", "phi", "rho", "U", "M"};
    }
    if (d.type == "supersonicFreestream")
    {
        keys = {"T", "p", "psi", "UInf", "pInf", "TInf", "gamma"};
    }
    // smoluchowskiJumpTFvPatchScalarField.C:198-212; rhoCentralFoam writes its own (slipWallEntries, as `extra`)
    if (d.type == "smoluchowskiJumpT")
    {
        keys = {"U", "rho", "psi", "mu", "accommodationCoeff", "Twall", "gamma"};
    }
    // ...and the coupled ones of unit TBAF: temperatureCoupledBase::write's and each write()'s own (turbulentTemperature
    // CoupledBaffleMixedFvPatchScalarField.C:441-470, turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:957-990,
    // humidityTemperatureCoupledMixedFvPatchScalarField.C:762-800, thermalBaffle1DFvPatchScalarField.C:423-440 with
    // mappedPatchBase::write). thermalBaffle1D's qrPrevious, its only state, is the solver's, in `extra`
    const std::vector<std::string> kappaKeys = {"kappaMethod", "kappa", "alpha", "alphaAni", "kappaValue", "alphaValue"};
    // the P1 model's Marshak conditions on G: their write()s' own entries after mixed's (MarshakRadiationFvPatchScalarField.
    // C:158-165, the T name where it is not T; MarshakRadiationFixedTemperatureFvPatchScalarField.C:181-188, Trad, which
    // its reader requires: brae's restart from its own write stopped on "Required entry 'Trad' missing", Arrhenius
    // 6895654). Their refValue, refGradient and valueFraction are not written: the readers set them from the value or
    // from Trad (MarshakRadiationFvPatchScalarField.C:70-89, MarshakRadiationFixedTemperatureFvPatchScalarField.C:70-86)
    // and the first update recomputes them
    if (d.type == "MarshakRadiation")
    {
        keys = {"T"};
    }
    if (d.type == "MarshakRadiationFixedTemperature")
    {
        keys = {"Trad"};
    }
    // fixedIncidentRadiation: temperatureCoupledBase::write's and qrIncident (fixedIncidentRadiationFvPatchScalarField.C:
    // 187-196); its gradient is the solver's, in `extra`
    if (d.type == "fixedIncidentRadiation")
    {
        keys = kappaKeys;
        keys.push_back("qrIncident");
    }
    if (d.type == "compressible::turbulentTemperatureCoupledBaffleMixed")
    {
        keys = {"Tnbr", "thicknessLayers", "kappaLayers"};
        keys.insert(keys.end(), kappaKeys.begin(), kappaKeys.end());
    }
    if (d.type == "compressible::turbulentTemperatureRadCoupledMixed")
    {
        keys = {"Tnbr", "qrNbr", "qr", "thermalInertia", "useImplicit", "verbose", "logInterval", "thicknessLayers",
                "kappaLayers"};
        keys.insert(keys.end(), kappaKeys.begin(), kappaKeys.end());
    }
    if (d.type == "humidityTemperatureCoupledMixed")
    {
        keys = {"p", "U", "rho", "mu", "Tnbr", "qrNbr", "qr", "specie", "thicknessLayers", "kappaLayers"};
        keys.insert(keys.end(), kappaKeys.begin(), kappaKeys.end());
    }
    if (d.type == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
        || d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>")
    {
        // not baffleActivated: write() leaves it out (thermalBaffle1DFvPatchScalarField.C:422-440), so OpenFOAM's restart
        // from its own write runs the baffle active (getOrDefault true, :101) whatever the start file said
        keys = {"sampleMode", "sampleRegion", "samplePatch", "coupleGroup", "thickness", "qs", "specie", "transport",
                "thermodynamics", "equationOfState", "qr", "qrRelaxation"};
    }
    if (keys.empty() || d.sourcePath.empty())
    {
        return;
    }
    const FoamDict file = readDict(d.sourcePath);
    const FoamDict* bf = file.subDict("boundaryField");
    const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
    if (!e)
    {
        return;
    }
    // externalWallHeatFluxTemperature writes relaxation only in the coefficient mode and below 1 (:498-506), so a restart
    // from its write runs the other modes at relaxation 1
    if (d.type == "externalWallHeatFluxTemperature")
    {
        std::string mode;
        std::string relaxation;
        for (const auto& l : e->leaves)
        {
            if (l.first == "mode" && l.second.size() == 1)
            {
                mode = l.second.front();
            }
            if (l.first == "relaxation" && l.second.size() == 1)
            {
                relaxation = l.second.front();
            }
        }
        if (mode != "coefficient" || relaxation.empty() || std::stod(relaxation) >= 1)
        {
            keys.erase(std::remove(keys.begin(), keys.end(), std::string("relaxation")), keys.end());
        }
    }
    for (const std::string& key : keys)
    {
        const std::vector<std::string>* hit = nullptr;
        for (const auto& l : e->leaves)
        {
            if (l.first == key)
            {
                hit = &l.second;
            }
        }
        if (hit)
        {
            std::string tokens;
            for (const std::string& t : *hit)
            {
                tokens += (tokens.empty() ? "" : " ") + t;
            }
            os << "        " << std::string(key).append(key.size() < 15 ? 15 - key.size() : 0, ' ') << " " << tokens
               << ";\n";
        }
        for (const std::string& sub : {key, key + "Coeffs"})
        {
            const FoamDict* c = nullptr;
            for (const auto& sd : e->subs)
            {
                if (sd.first == sub)
                {
                    c = &sd.second;
                }
            }
            if (!c)
            {
                continue;
            }
            os << "        " << sub << "\n        {\n";
            for (const auto& l : c->leaves)
            {
                std::string tokens;
                for (const std::string& t : l.second)
                {
                    tokens += (tokens.empty() ? "" : " ") + t;
                }
                os << "            " << l.first << " " << tokens << ";\n";
            }
            os << "        }\n";
        }
    }
}

template <typename T>
inline void writePatchEntry(
    std::ostream& os,
    const std::string& name,
    const PatchFieldData<T>& d,
    const T* computed = nullptr,     // solver's boundary values for this patch, or null to echo the input
    std::size_t nComputed = 0,
    const std::string* extra = nullptr)   // entries a solver writes for this patch, before `value`; null: none
{
    os << "    " << name << "\n    {\n";
    // the generic family (U14) is read into its base class's slots and type; it is written under the case's own type,
    // with the entries that type's write() emits (writeGenericEntries), so OpenFOAM and brae read it back as the case gave it
    os << "        type            " << (!d.genericType.empty() ? d.genericType
                                         : (d.type.empty() ? std::string("zeroGradient") : d.type)) << ";\n";
    writeGenericEntries(os, d);
    // totalPressure, totalTemperature and waveTransmissive echo the entries OpenFOAM's readers require, under their own
    // names, so OpenFOAM restarts from brae's output. totalPressureFvPatchScalarField::write emits rho, psi, gamma and p0
    // in every form (.C:238-248), and its dictionary constructor REQUIRES p0: this wrote the psi form alone so (milestone
    // H), and every other form's p0 as `inletValue`, which OpenFOAM stops on ("Entry 'p0' not found"; movingCone's rho
    // form, found 2026-11-19, and any simpleFoam, pimpleFoam or rhoSimpleFoam case with a totalPressure outlet or inlet).
    // uniformTotalPressure writes the same entries with p0 a Function1 (uniformTotalPressureFvPatchScalarField.C:222-232),
    // and fanPressure totalPressure's plus its curve and direction (fanPressureFvPatchScalarField.C:223-235). Both were
    // written as `type` + `inletValue` + `value`: OpenFOAM stopped on either ("Missing or invalid Function1 entry: p0";
    // "Required entry 'p0' missing"), brae refused its own fanPressure output ("has no `fanCurve` entry"), and brae
    // restarted pimpleFoam/RAS/TJunction from its own output with p0 held at p0(0) = 10 where the table ramps it to 40,
    // saying nothing (2026-11-19).
    const bool uniformTP = d.type == "uniformTotalPressure";
    const bool totalPsi  = d.type == "totalPressure" || uniformTP || d.type == "fanPressure"
                        || d.type == "totalTemperature"
                        || d.type == "rotatingTotalPressure";   // totalPressure::write, then omega (rotatingTotal...C:125-129)
    if (totalPsi || d.type == "waveTransmissive")
    {
        if (d.type == "waveTransmissive" && !d.advFieldName.empty())
            os << "        field           " << d.advFieldName << ";\n";
        // U where it is not U (totalPressureFvPatchScalarField.C:241, writeEntryIfDifferent): a restart reads the same
        // velocity field again
        if (d.type != "totalTemperature" && d.type != "waveTransmissive" && d.totalUName != "U")
        {
            os << "        U               " << d.totalUName << ";\n";
        }
        if (d.phiName != "phi") os << "        phi             " << d.phiName << ";\n";
        if (d.type != "totalTemperature") os << "        rho             " << d.flowRateRhoName << ";\n";
        os << "        psi             " << d.psiName << ";\n";
        os << "        gamma           " << d.gammaTP << ";\n";
        if (d.type == "waveTransmissive")
        {
            if (d.hasAdvFieldInf) os << "        fieldInf        " << d.advFieldInf << ";\n";
            if (d.advLInf > -1e299) os << "        lInf            " << d.advLInf << ";\n";
        }
    }
    if (!(extra && d.type == "smoluchowskiJumpT"))
    {
        writePressureFamilyInputs(os, d);
    }
    // ...and the state they carry, which only the solver holds: written without it, a restart would read the start's
    if ((d.type == "syringePressure" || d.type == "plenumPressure") && !extra)
    {
        throw std::runtime_error("brae: " + d.type + " patch '" + d.name + "' is written without the state the solver "
                                 "advanced (" + (d.type == "syringePressure" ? std::string("ams")
                                                                            : std::string("plenumDensity, "
                                                                                          "plenumTemperature"))
                                 + "); this driver does not hand it to the writer.");
    }
    // turbulentDigitalFilterInletFvPatchField::write (turbulentDigitalFilterInletFvPatchField.C:407-431): the `mean` and `R`
    // PatchFunction1s, the AMI's entries, the box's (fsm, n, L, kernelType), then the value. brae keeps no copy of the first
    // two, so the entry is read again from the field it came from and its own keys written back, token for token; the
    // AMI's are its defaults, which a restart rebuilds without them. The values are the input's: none of these changes in a
    // run.
    if (d.type == "turbulentDigitalFilterInlet" && !d.sourcePath.empty())
    {
        const FoamDict file = readDict(d.sourcePath);
        const FoamDict* bf = file.subDict("boundaryField");
        const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
        if (e)
        {
            auto tokens = [](const std::vector<std::string>& v)
            {
                std::string out;
                for (const std::string& t : v)
                {
                    out += (out.empty() ? "" : " ") + t;
                }
                return out;
            };
            // `mean` and `R` in the form they were read: a sub-dictionary, or OpenFOAM's `mean mappedFile;` and its
            // `meanCoeffs`
            auto subOut = [&](const std::string& name, const FoamDict& sd)
            {
                os << "        " << name << "\n        {\n";
                for (const auto& l : sd.leaves)
                {
                    os << "            " << std::string(l.first).append(l.first.size() < 15 ? 15 - l.first.size() : 0, ' ')
                       << " " << tokens(l.second) << ";\n";
                }
                os << "        }\n";
            };
            for (const std::string sub : {std::string("mean"), std::string("R")})
            {
                if (const FoamDict* sd = e->subDict(sub))
                {
                    subOut(sub, *sd);
                    continue;
                }
                if (const std::vector<std::string>* v = e->find(sub))
                {
                    os << "        " << std::string(sub).append(sub.size() < 15 ? 15 - sub.size() : 0, ' ') << " "
                       << tokens(*v) << ";\n";
                }
                if (const FoamDict* c = e->subDict(sub + "Coeffs"))
                {
                    subOut(sub + "Coeffs", *c);
                }
            }
            // a coordinateSystem the input gave, nested as it was (brae writes none it computed; OpenFOAM writes that one,
            // and either code computes the same again from the patch)
            if (const FoamDict* cs = e->subDict("coordinateSystem"))
            {
                os << "        coordinateSystem\n        {\n";
                for (const auto& l : cs->leaves)
                {
                    os << "            " << std::string(l.first).append(l.first.size() < 15 ? 15 - l.first.size() : 0, ' ')
                       << " " << tokens(l.second) << ";\n";
                }
                for (const auto& sub : cs->subs)
                {
                    os << "            " << sub.first << "\n            {\n";
                    for (const auto& l : sub.second.leaves)
                    {
                        os << "                "
                           << std::string(l.first).append(l.first.size() < 15 ? 15 - l.first.size() : 0, ' ')
                           << " " << tokens(l.second) << ";\n";
                    }
                    os << "            }\n";
                }
                os << "        }\n";
            }
            for (const char* key : {"AMIMethod", "requireMatch", "reverseTarget", "lowWeightCorrection",
                                    "restartUncoveredSourceFace", "fsm", "n", "L", "kernelType"})
            {
                const std::vector<std::string>* v = e->find(key);
                if (v)
                {
                    os << "        " << std::string(key).append(std::string(key).size() < 15 ? 15 - std::string(key).size() : 0, ' ')
                       << " " << tokens(*v) << ";\n";
                }
            }
        }
    }
    // turbulentDFSEMInletFvPatchVectorField::write (.C:957-984): delta, the scalars that differ from their defaults, the U,
    // R and L PatchFunction1s, then the value; re-emitted from the entry they were read from, as the digital filter's are
    if (d.type == "turbulentDFSEMInlet" && !d.sourcePath.empty())
    {
        const FoamDict file = readDict(d.sourcePath);
        const FoamDict* bf = file.subDict("boundaryField");
        const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
        if (e)
        {
            auto tokens = [](const std::vector<std::string>& v)
            {
                std::string out;
                for (const std::string& t : v)
                {
                    out += (out.empty() ? "" : " ") + t;
                }
                return out;
            };
            auto pad = [](const std::string& k)
            {
                return std::string(k).append(k.size() < 15 ? 15 - k.size() : 0, ' ');
            };
            for (const char* key : {"delta", "d", "kappa", "Uref", "Lref", "scale", "m", "nCellPerEddy", "writeEddies"})
            {
                if (const std::vector<std::string>* v = e->find(key))
                {
                    os << "        " << pad(key) << " " << tokens(*v) << ";\n";
                }
            }
            auto subOut = [&](const std::string& name, const FoamDict& sd)
            {
                os << "        " << name << "\n        {\n";
                for (const auto& l : sd.leaves)
                {
                    os << "            " << pad(l.first) << " " << tokens(l.second) << ";\n";
                }
                os << "        }\n";
            };
            for (const std::string sub : {std::string("U"), std::string("R"), std::string("L")})
            {
                if (const FoamDict* sd = e->subDict(sub))
                {
                    subOut(sub, *sd);
                    continue;
                }
                if (const std::vector<std::string>* v = e->find(sub))
                {
                    os << "        " << pad(sub) << " " << tokens(*v) << ";\n";
                }
                if (const FoamDict* c = e->subDict(sub + "Coeffs"))
                {
                    subOut(sub + "Coeffs", *c);
                }
            }
        }
    }
    // advectiveFvPatchField::write (advectiveFvPatchField.C:323-338): phi and rho where they are not the defaults, then
    // fieldInf and lInf only when the relaxation is on (lInf > 0), then the value. Not its mixed base's refValue,
    // refGradient or valueFraction: it writes through fvPatchField::write, so a restart starts from the dictionary
    // constructor's state, as OpenFOAM's does
    // acousticWaveTransmissiveFvPatchField::write (acousticWaveTransmissiveFvPatchField.C:110-116): advectiveSpeed and the
    // value, nothing of advective's -- so a restart from either code's write runs WITHOUT lInf and fieldInf, as
    // OpenFOAM's own restart does
    if (d.type == "acousticWaveTransmissive")
    {
        os << "        advectiveSpeed  " << d.advSpeed << ";\n";
    }
    if (d.type == "advective")
    {
        if (d.phiName != "phi") os << "        phi             " << d.phiName << ";\n";
        if (d.flowRateRhoName != "rho") os << "        rho             " << d.flowRateRhoName << ";\n";
        if (d.advLInf > 0)
        {
            os << "        fieldInf        ";
            formatFoamValue(os, d.advFieldInfT);
            os << ";\n";
            os << "        lInf            " << d.advLInf << ";\n";
        }
    }
    // surfaceNormalFixedValue's scalar refValue (U_b = refValue * n): OpenFOAM REQUIRES it (surfaceNormalFixedValueFvPatchVectorField.C
    // reads it with the patch dictionary's get, and writes it before value), and so does brae's reader ("surfaceNormalFixedValue without
    // the refValue entry OpenFOAM requires"). It is an input the solve does not change, so it is echoed as read. Without it neither code
    // started from brae's own write: the 66 M AutoCFD5 DrivAer's inlet, from brae's steady write (Arrhenius job 5495841, 2026-11-19)
    // uniformNormalFixedValue's uniformValue the same way, which its dictionary constructor requires (PatchFunction1::New,
    // uniformNormalFixedValueFvPatchVectorField.C:57) and its write gives before the ramp and the value (:172-181), as
    // ConstantField writes itself: `constant v`, or the per-face list (ConstantField.C:314-331). This wrote type and value
    // alone, and a restart from it stopped in both codes
    if (d.hasNormalRef && (d.type == "surfaceNormalFixedValue" || d.type == "uniformNormalFixedValue"))
    {
        if (d.type == "surfaceNormalFixedValue")
        {
            os << "        refValue        ";
            writeFieldValue(os, d.normalRefUniform, d.normalRefUniformValue, d.normalRefValues);
        }
        else if (d.normalRefUniform)
        {
            os << "        uniformValue    constant ";
            formatFoamValue(os, d.normalRefUniformValue);
            os << ";\n";
        }
        else
        {
            os << "        uniformValue    ";
            writeFieldValue(os, false, d.normalRefUniformValue, d.normalRefValues);
        }
        // ...and its `ramp`, as OpenFOAM writes it after refValue (ramp_->writeData: a table as `ramp table;` and
        // `rampCoeffs { values ...; }`, the form the reader takes back). Dropped, a restart ran without it.
        if (d.hasRamp && d.rampFunction1.generalForm())
        {
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            d.rampFunction1.generalForm()->write(os, "ramp", "        ",
                                                 [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
        }
        else if (d.hasRamp)
        {
            const auto& pts = d.rampFunction1.entries();
            if (pts.size() > 1)
            {
                os << "        ramp            table;\n        rampCoeffs\n        {\n            values          "
                   << pts.size() << "\n(\n";
                for (const auto& e : pts) os << '(' << e.first << ' ' << e.second << ")\n";
                os << ")\n;\n";
                writeTableKeys(os, d.rampFunction1.tableKeys(), 12);
                os << "        }\n";
            }
            else
            {
                os << "        ramp            constant " << d.rampFunction1.value(0) << ";\n";
            }
        }
    }
    if (uniformTP && d.hasInletValue)
    {
        // Function1::writeData: a table as `p0 table;` + `p0Coeffs { values ...; }` (TableBase::writeEntries), which the
        // reader takes back (its p0Coeffs entry); any other p0 the reader accepts for this type is a constant
        const auto& pts = d.p0Function1.entries();
        if (d.hasP0Function1 && d.p0Function1.generalForm())
        {
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            d.p0Function1.generalForm()->write(os, "p0", "        ",
                                               [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
        }
        else if (d.hasP0Function1 && !d.p0Function1.isCoded() && pts.size() > 1)
        {
            os << "        p0              table;\n        p0Coeffs\n        {\n            values          "
               << pts.size() << "\n(\n";
            for (const auto& e : pts) os << '(' << e.first << ' ' << e.second << ")\n";
            os << ")\n;\n";
            writeTableKeys(os, d.p0Function1.tableKeys(), 12);
            os << "        }\n";
        }
        else
        {
            os << "        p0              constant ";
            formatFoamValue(os, d.inletUniformValue);
            os << ";\n";
        }
    }
    else if (d.type == "turbulentInlet" && d.hasInletValue)
    {
        // turbulentInletFvPatchField::write (.C:156-163): fluctuationScale, referenceField, alpha (always), then the value.
        // fluctuationScale and alpha are inputs the solve does not change, echoed from the entry they were read from
        std::string fs = "(0 0 0)";
        std::string alpha = "0.1";
        if (!d.sourcePath.empty())
        {
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
            auto joined = [](const std::vector<std::string>& v)
            {
                std::string out;
                for (const std::string& t : v)
                {
                    out += (out.empty() ? "" : " ") + t;
                }
                return out;
            };
            if (e && e->find("fluctuationScale"))
            {
                fs = joined(*e->find("fluctuationScale"));
            }
            if (e && e->find("alpha"))
            {
                alpha = joined(*e->find("alpha"));
            }
        }
        os << "        fluctuationScale " << fs << ";\n";
        os << "        referenceField  ";
        writeFieldValue(os, d.inletUniform, d.inletUniformValue, d.inletValues);
        os << "        alpha           " << alpha << ";\n";
    }
    // inletOutletTotalTemperature's T0 is in that slot too, echoed with its other inputs (writePressureFamilyInputs)
    else if (d.hasInletValue && d.type != "inletOutletTotalTemperature")
    {
        // The slot under the key the type's own write() uses: outletInletFvPatchField.C:135 `outletValue`,
        // freestreamFvPatchField.C:202, freestreamPressureFvPatchScalarField.C:129 and freestreamVelocityFvPatchVectorField.C:115
        // `freestreamValue`, inletOutletFvPatchField.C:135 `inletValue`. Written as `inletValue` for all of them, OpenFOAM
        // could not start from brae's write of airFoil2D ("Required entry 'freestreamValue' missing") or of an outletInlet nut
        // on TJunction ("... 'outletValue' missing"; Arrhenius 5853257). CONTROL BRAE_CONTROL_INLET_SLOT_KEY_INLETVALUE=1:
        // `inletValue` for every type, as before
        static const bool inletKeyAlways = std::getenv("BRAE_CONTROL_INLET_SLOT_KEY_INLETVALUE") != nullptr;
        if (totalPsi && !d.totalRefKey.empty())
        {
            os << "        " << d.totalRefKey + std::string(14 - d.totalRefKey.size(), ' ');
        }
        else if (!inletKeyAlways && (d.type == "freestream" || d.type == "freestreamPressure" || d.type == "freestreamVelocity"))
        {
            os << "        freestreamValue ";
        }
        else if (!inletKeyAlways && d.type == "outletInlet")
        {
            os << "        outletValue     ";
        }
        else
        {
            os << "        inletValue      ";
        }
        writeFieldValue(os, d.inletUniform, d.inletUniformValue, d.inletValues);
    }
    // freestreamFvPatchField::write (:194-199): where the free stream came from the `freestreamBC` sub-dictionary (the entry gave
    // no freestreamValue, :73-82), that condition's own write in a freestreamBC block, before the value. The sub-condition's
    // entries are its inputs as read; its `value` too, where OpenFOAM writes the one its last evaluate gave: neither code reads
    // that back as the free stream, which the restart's first update evaluates afresh (:178-182). Indented one level deeper
    // than a patch's entry, but for a binary list's bytes, which take no indent
    if (d.type == "freestream" && !d.hasInletValue && d.freestreamBC)
    {
        std::ostringstream sub;
        writePatchEntry(sub, "freestreamBC", *d.freestreamBC);
        const std::string text = sub.str();
        if (fieldWriteFormat().binary)
        {
            os << text;
        }
        else
        {
            std::size_t from = 0;
            while (from < text.size())
            {
                const std::size_t eol = text.find('\n', from);
                const std::size_t to = eol == std::string::npos ? text.size() : eol + 1;
                os << "    " << text.substr(from, to - from);
                from = to;
            }
        }
    }
    // mappedFixedValueFvPatchField::write (.C:139-144): mappedPatchFieldBase::write (.C:995-1015) -- `field` only when it is not
    // the field's own (brae refuses that), setAverage and average when set, interpolationScheme on a nearestCell patch (the
    // only mode brae reads) -- then the value. The inputs are echoed from the entry they were read from
    if (d.type == "mapped" && !d.sourcePath.empty())
    {
        const FoamDict file = readDict(d.sourcePath);
        const FoamDict* bf = file.subDict("boundaryField");
        const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
        // literal keys only (see the factory's mapped branch: a written file's leaves can match a regex lookup)
        auto literal = [&](const char* key) -> const std::vector<std::string>*
        {
            const std::vector<std::string>* hit = nullptr;
            if (e)
            {
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
            }
            return hit;
        };
        if (e && literal("setAverage") && e->switchOr("setAverage", false))
        {
            std::string avg;
            if (const std::vector<std::string>* v = literal("average"))
            {
                for (const std::string& t : *v)
                {
                    avg += (avg.empty() ? "" : " ") + t;
                }
            }
            os << "        setAverage      true;\n";
            os << "        average         " << avg << ";\n";
        }
        // interpolationScheme as read: OpenFOAM writes it on a nearestCell patch (mappedPatchFieldBase.C:1010-1013), where
        // its read requires it (:384-387, refused by the sampler when absent), and not on another, where brae's entry
        // does not have it either unless the case gave it
        if (const std::vector<std::string>* v = literal("interpolationScheme"))
        {
            if (!v->empty())
            {
                os << "        interpolationScheme " << v->front() << ";\n";
            }
        }
    }
    // the rest of the mapped family on U, echoed from the entry it was read from (none of its inputs changes in the run):
    // mappedFieldFvPatchField::write (.C:191-197) = mappedPatchBase::write (mappedPatchBase.C:2024-2090: sampleMode,
    // sampleRegion -- its own region's name when the entry gave none, region0 --, samplePatch, then offsetMode and offset
    // unless a nearestPatchFace sample is collocated) and mappedPatchFieldBase::write as mapped's above;
    // mappedFlowRateFvPatchVectorField::write (.C:185-195) nbrPhi (phi and rho are refused when they differ from their
    // defaults); outletMappedUniformInletFvPatchField::write (.C:423-461) uniformValue, the outlets with their offset,
    // fraction and timeDelay and the two history lists as the solver left them (outletMapHistories), empty without a
    // timeDelay (.C:388-396)
    if ((d.type == "mappedField" || d.type == "mappedFlowRate" || d.type == "outletMappedUniformInlet")
        && !d.sourcePath.empty())
    {
        const FoamDict file = readDict(d.sourcePath);
        const FoamDict* bf = file.subDict("boundaryField");
        const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
        auto literalIn = [](const FoamDict* dict, const char* key) -> std::string
        {
            std::string out;
            if (dict)
            {
                for (const auto& l : dict->leaves)
                {
                    if (l.first == key)
                    {
                        out.clear();
                        for (const std::string& t : l.second)
                        {
                            out += (out.empty() ? "" : " ") + t;
                        }
                        out += out.empty() ? "" : " ";
                    }
                }
            }
            if (!out.empty())
            {
                out.pop_back();
            }
            return out;
        };
        if (d.type == "mappedField")
        {
            const std::string mode = literalIn(e, "sampleMode");
            const std::string region = literalIn(e, "sampleRegion");
            const std::string patch = literalIn(e, "samplePatch");
            const std::string offsetMode = literalIn(e, "offsetMode");
            const std::string offset = literalIn(e, "offset");
            os << "        sampleMode      " << mode << ";\n";
            os << "        sampleRegion    " << (region.empty() ? "region0" : region) << ";\n";
            if (!patch.empty())
            {
                os << "        samplePatch     " << patch << ";\n";
            }
            // ...offsetMode and the one entry it reads (mappedPatchBase.C:2045-2075)
            const std::string offsets = literalIn(e, "offsets");
            if (offsetMode == "normal")
            {
                os << "        offsetMode      normal;\n";
                os << "        distance        " << literalIn(e, "distance") << ";\n";
            }
            else if (offsetMode == "nonuniform" || (offsetMode.empty() && offset.empty() && !offsets.empty()))
            {
                os << "        offsetMode      nonuniform;\n";
                os << "        offsets         " << offsets << ";\n";
            }
            else if (!offset.empty())
            {
                os << "        offsetMode      " << (offsetMode.empty() ? "uniform" : offsetMode) << ";\n";
                os << "        offset          " << offset << ";\n";
            }
            // ...and the AMI's requireMatch, which AMIInterpolation::write gives when it is false (AMIInterpolation.C:
            // 1321-1339): left out, a restart from this file ran the AMI with requireMatch true
            const std::string requireMatch = literalIn(e, "requireMatch");
            if (!requireMatch.empty())
            {
                os << "        requireMatch    " << requireMatch << ";\n";
            }
            // setAverage as the reader took it, through Switch (mappedPatchFieldBase.C:357-358)
            if (writtenSwitch(literalIn(e, "setAverage"), "setAverage", e && e->keyQuoted("setAverage")))
            {
                os << "        setAverage      true;\n";
                os << "        average         " << literalIn(e, "average") << ";\n";
            }
            if (mode == "nearestCell")
            {
                // as read (mappedPatchFieldBase.C:1010-1013); the sampler refuses its absence there
                os << "        interpolationScheme " << literalIn(e, "interpolationScheme") << ";\n";
            }
        }
        if (d.type == "mappedFlowRate")
        {
            const std::string nbr = literalIn(e, "nbrPhi");
            os << "        nbrPhi          " << (nbr.empty() ? "phi" : nbr) << ";\n";
        }
        if (d.type == "outletMappedUniformInlet")
        {
            const FoamDict* outlets = e ? e->subDict("outlets") : nullptr;
            // uniformValue, offset, fraction and timeDelay as their writeData writes them (.C:427-446), read again from
            // the entry by the shared parser (Function1Of::write)
            Function1Context ctx;
            ctx.who = "boundaryField/" + d.name + " in " + d.sourcePath + ": ";
            ctx.caseDir = std::filesystem::path(d.sourcePath).parent_path().parent_path().string();
            const auto num = [](std::ostream& o, scalar v) { formatFoamValue(o, v); };
            if (e)
            {
                if (const auto uv = function1New<vector>("uniformValue", *e, ctx, false))
                {
                    uv->write(os, "uniformValue", "        ", num);
                }
            }
            os << "        outlets\n        {\n";
            if (outlets)
            {
                for (const auto& sub : outlets->subs)
                {
                    os << "            " << sub.first << "\n            {\n";
                    if (const auto f = function1New<vector>("offset", sub.second, ctx, false))
                    {
                        f->write(os, "offset", "                ", num);
                    }
                    for (const char* k : {"fraction", "timeDelay"})
                    {
                        if (const auto f = function1New<scalar>(k, sub.second, ctx, false))
                        {
                            f->write(os, k, "                ", num);
                        }
                    }
                    // the outlet's history as the solver left it (outletMapHistories), as UList::writeEntry writes it
                    // (UListIO.C:37-66, writeList :93-160): `List<T> 0()` empty, two or more entries all equal as
                    // OpenFOAM's uniform `N{v}` (:119-123, which the readers take as N copies: TokenStream), `N(a b)` up
                    // to ten entries, one a line past that. CONTROL BRAE_CONTROL_UNIFORM_LIST_SPLIT=1: `N(v v)` as before
                    const auto hit = outletMapHistories().find(outletMapKey(d.name, sub.first));
                    const OutletMapHistory none;
                    const OutletMapHistory& h = hit == outletMapHistories().end() ? none : hit->second;
                    auto writeHistory = [&](const char* key, const char* tag, const auto* v, std::size_t n)
                    {
                        os << "                " << key << std::string(16 - std::strlen(key), ' ') << tag;
                        if (fieldWriteFormat().binary)
                        {
                            writeFoamBinaryList(os, v, n);
                            os << ";\n";
                            return;
                        }
                        if (n == 0)
                        {
                            os << " 0();\n";
                            return;
                        }
                        bool uniform = n > 1 && !std::getenv("BRAE_CONTROL_UNIFORM_LIST_SPLIT");
                        for (std::size_t j = 1; uniform && j < n; ++j)
                        {
                            if constexpr (std::is_same_v<std::decay_t<decltype(v[0])>, vector>)
                            {
                                uniform = v[j].x == v[0].x && v[j].y == v[0].y && v[j].z == v[0].z;
                            }
                            else
                            {
                                uniform = v[j] == v[0];
                            }
                        }
                        if (uniform)
                        {
                            os << ' ' << n << '{';
                            formatFoamValue(os, v[0]);
                            os << "};\n";
                            return;
                        }
                        if (n <= 10)
                        {
                            os << ' ' << n << '(';
                            for (std::size_t j = 0; j < n; ++j)
                            {
                                if (j)
                                {
                                    os << ' ';
                                }
                                formatFoamValue(os, v[j]);
                            }
                            os << ");\n";
                            return;
                        }
                        os << " \n" << n << "\n(\n";
                        writeFoamValues(os, v, n, '\n');
                        os << ")\n;\n";
                    };
                    writeHistory("mapField", "List<vector>", h.field.data(), h.field.size());
                    writeHistory("mapTime", "List<scalar>", h.time.data(), h.time.size());
                    os << "            }\n";
                }
            }
            os << "        }\n";
        }
    }
    // ...and its other members (unit MAP2) and timeVaryingMappedFixedValue, their inputs echoed from the entry they were
    // read from: mappedMixedFieldFvPatchField::write (.C:192-198) mappedPatchBase::write as mappedField's above; the mixed
    // pair, mappedFixedInternalValue and mappedFixedPushedInternalValue mappedPatchFieldBase::write (setAverage, average,
    // interpolationScheme as read; mappedPatchFieldBase.C:995-1015), the pair `weightField` when set
    // (mappedMixedFvPatchField.C:234-239), their refValue, refGradient and valueFraction the solver's, in `extra`;
    // mappedVelocityFlux phi when it is not phi (brae refuses that); outletMappedUniformInletHeatAdditionFvPatchField::write
    // (.C:191-203) outletPatch, Q as a Constant Function1 writes itself, TMin and TMax; timeVaryingMappedFixedValue the
    // MappedFile's entries (timeVaryingMappedFixedValueFvPatchField.C:194-202, MappedFile.C:774-819). They were written as
    // `type` and `value` alone, so a restart from brae's write took offset 0 and planar mapping whatever the case said.
    // CONTROL BRAE_CONTROL_TVM_WRITE_BARE=1: timeVaryingMappedFixedValue written so again (the fail-proof of
    // tests/bc_rows/rows_map.py's timeVaryingMappedFixedValue_variants rows)
    static const bool tvmBare = std::getenv("BRAE_CONTROL_TVM_WRITE_BARE") != nullptr;
    const bool map2 = d.type == "mappedMixed" || d.type == "mappedMixedField" || d.type == "mappedFixedInternalValue"
                   || d.type == "mappedFixedPushedInternalValue" || d.type == "mappedVelocityFlux"
                   || d.type == "outletMappedUniformInletHeatAddition";
    if ((map2 || (d.type == "timeVaryingMappedFixedValue" && !tvmBare)) && !d.sourcePath.empty())
    {
        const FoamDict file = readDict(d.sourcePath);
        const FoamDict* bf = file.subDict("boundaryField");
        const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
        // an entry read from a sub-dictionary of the patch's (freestream's freestreamBC) echoes that sub-dictionary's
        if (e && !d.subDictKey.empty())
        {
            e = e->subDict(d.subDictKey);
        }
        // literal keys only, the last occurrence, its tokens joined by a space
        auto literal = [&](const char* key) -> std::string
        {
            std::string out;
            if (e)
            {
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        out.clear();
                        for (const std::string& t : l.second)
                        {
                            out += (out.empty() ? "" : " ") + t;
                        }
                    }
                }
            }
            return out;
        };
        auto echo = [&](const char* key, const std::string& v)
        {
            if (!v.empty())
            {
                const std::size_t w = std::strlen(key);
                os << "        " << key << std::string(w < 16 ? 16 - w : 1, ' ') << v << ";\n";
            }
        };
        const bool on = writtenSwitch(literal("setAverage"), "setAverage", e && e->keyQuoted("setAverage"));
        if (d.type == "mappedMixedField")
        {
            const std::string offset = literal("offset");
            echo("sampleMode", literal("sampleMode"));
            echo("sampleRegion", literal("sampleRegion").empty() ? std::string("region0") : literal("sampleRegion"));
            echo("samplePatch", literal("samplePatch"));
            // ...offsetMode and the one entry it reads (mappedPatchBase.C:2045-2075)
            const std::string offsetMode = literal("offsetMode");
            const std::string offsets = literal("offsets");
            if (offsetMode == "normal")
            {
                echo("offsetMode", offsetMode);
                echo("distance", literal("distance"));
            }
            else if (offsetMode == "nonuniform" || (offsetMode.empty() && offset.empty() && !offsets.empty()))
            {
                echo("offsetMode", "nonuniform");
                echo("offsets", offsets);
            }
            else if (!offset.empty())
            {
                echo("offsetMode", offsetMode.empty() ? std::string("uniform") : offsetMode);
                echo("offset", offset);
            }
            // the AMI's requireMatch, as mappedField's above
            echo("requireMatch", literal("requireMatch"));
        }
        if (d.type == "mappedMixed" || d.type == "mappedMixedField" || d.type == "mappedFixedInternalValue"
            || d.type == "mappedFixedPushedInternalValue")
        {
            if (on)
            {
                echo("setAverage", "true");
                echo("average", literal("average"));
            }
            echo("interpolationScheme", literal("interpolationScheme"));
        }
        if (d.type == "mappedMixed" || d.type == "mappedMixedField")
        {
            echo("weightField", literal("weightField"));
            if (!extra)
            {
                throw std::runtime_error("brae: " + d.type + " patch '" + d.name + "' is written without the refValue, "
                                         "refGradient and valueFraction its last update set; this driver does not hand "
                                         "them to the writer.");
            }
        }
        if (d.type == "mappedVelocityFlux" && literal("phi") != "phi")
        {
            echo("phi", literal("phi"));
        }
        if (d.type == "outletMappedUniformInletHeatAddition")
        {
            std::string q = literal("Q");
            if (q.rfind("constant ", 0) == 0)
            {
                q = q.substr(9);
            }
            const std::string tMin = literal("TMin");
            const std::string tMax = literal("TMax");
            echo("outletPatch", literal("outletPatch"));
            echo("Q", "constant " + q);
            echo("TMin", tMin.empty() ? std::string("0") : tMin);
            echo("TMax", tMax.empty() ? std::string("5000") : tMax);
        }
        if (d.type == "timeVaryingMappedFixedValue")
        {
            for (const char* k : {"fieldTable", "points", "mapMethod", "setAverage", "perturb", "filterRadius",
                                  "filterSweeps", "offset"})
            {
                if (e && e->subDict(k))
                {
                    throw std::runtime_error("brae: timeVaryingMappedFixedValue patch '" + d.name + "': its `" + k
                                             + "` is a dictionary, which this writer does not echo.");
                }
                echo(k, literal(k));
            }
        }
    }
    if (d.type == "fanPressure")
    {
        // fanCurve_->writeData (`fanCurve table;` + `fanCurveCoeffs`) and `direction`, which pimpleFoam reads back from
        // the start time's p (fan_pressure.cuh) as OpenFOAM's constructor does (.C:91-107). The table's outOfBounds and
        // interpolationScheme go into fanCurveCoeffs (TableBase::writeEntries) from the dictionary the table was built on
        // (collectFanPressure): for an inline list without fanCurveCoeffs, and for a `file` in the patch dictionary (a
        // tableFile, written `fanCurve tableFile;` with the file in fanCurveCoeffs), the patch's own. As local OpenFOAM
        // v2412 writes both; this wrote the inline list's without the keys, and the inline list in place of the file
        std::string curveType = d.fanCurveType;
        std::string curveFile = d.fanCurveFile;
        std::string outOfBounds = d.fanCurveOutOfBounds;
        std::string scheme = d.fanCurveInterpolation;
        bool fromFile = false;
        if (!d.sourcePath.empty())
        {
            const FoamDict src = readDict(d.sourcePath);
            const FoamDict* bf = src.subDict("boundaryField");
            const FoamDict* e = bf ? bf->subDict(d.name) : nullptr;
            const std::vector<std::string>* inlineCurve = e && !e->subDict("fanCurve") ? e->find("fanCurve") : nullptr;
            fromFile = e && e->find("file");
            if (fromFile || (inlineCurve && inlineCurve->size() > 1 && !e->subDict("fanCurveCoeffs")))
            {
                outOfBounds = e->wordOr("outOfBounds", "");
                scheme = e->wordOr("interpolationScheme", "");
            }
            if (fromFile)
            {
                curveType = "tableFile";
                curveFile = e->wordOr("file", "");
                for (char& c : curveFile) if (c == '"') c = ' ';
                const std::size_t a = curveFile.find_first_not_of(' ');
                const std::size_t z = curveFile.find_last_not_of(' ');
                curveFile = a == std::string::npos ? std::string() : curveFile.substr(a, z - a + 1);
            }
        }
        if (!curveType.empty() || !curveFile.empty() || !d.fanCurveValues.empty())
        {
            os << "        fanCurve        " << (curveType.empty() ? "table" : curveType) << ";\n"
               << "        fanCurveCoeffs\n        {\n";
            if (!curveFile.empty()) os << "            file            \"" << curveFile << "\";\n";
            if (!d.fanCurveValues.empty() && !fromFile)
            {
                os << "            values          " << d.fanCurveValues.size() << "\n(\n";
                for (const auto& e : d.fanCurveValues) os << '(' << e.first << ' ' << e.second << ")\n";
                os << ")\n;\n";
            }
            if (!outOfBounds.empty()) os << "            outOfBounds     " << outOfBounds << ";\n";
            if (!scheme.empty())      os << "            interpolationScheme " << scheme << ";\n";
            os << "        }\n";
        }
        if (!d.fanDirection.empty()) os << "        direction       " << d.fanDirection << ";\n";
        // nonDimensional, then rpm_ and dm_->writeData (fanPressureFvPatchScalarField.C:229-234), unit VTP
        if (d.fanNonDimensional)
        {
            os << "        nonDimensional  true;\n";
            for (const char* k : {"rpm", "dm"})
            {
                const auto it = d.geomF1.find(k);
                if (it == d.geomF1.end())
                {
                    throw std::runtime_error("brae: fanPressure patch '" + d.name + "' is nonDimensional and carries no `"
                                             + std::string(k) + "` to write.");
                }
                writeFanFunction1(os, k, it->second);
            }
        }
    }
    // Plain `mixed` (and mixedEnergy, its he spelling): OpenFOAM writes refValue, refGradient and valueFraction
    // (mixedFvPatchField.C write) and its reader REQUIRES all three, as brae's factory does ("is `mixed` but has no
    // `valueFraction` entry"). The writer wrote the gradient under fixedGradient's key and dropped the other two, so
    // neither code restarted from brae's own write of a mixed patch. Inputs the solve does not change: echoed as read
    const bool mixed = d.type == "mixed" || d.type == "mixedEnergy";
    if (mixed)
    {
        if (d.hasRefValue)
        {
            os << "        refValue        ";
            writeFieldValue(os, d.refValueUniform, d.refValueUniformValue, d.refValues);
        }
        if (d.hasGradient)
        {
            os << "        refGradient     ";
            writeFieldValue(os, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
        }
        if (d.hasValueFraction)
        {
            os << "        valueFraction   ";
            writeFieldValue(os, d.vfUniform, d.vfUniformValue, d.vfValues);
        }
        // v2412's mixed holds a `source` it never reads and sets to zero at construction, and writes it
        // (mixedFvPatchField.C:93, 321)
        os << "        source          uniform ";
        formatFoamValue(os, T{});
        os << ";\n";
    }
    // directionMixed writes refValue, refGradient and valueFraction before the value (directionMixedFvPatchField.C:202-210),
    // which its dictionary constructor requires (.C:82-84); fixedMean and fixedMeanOutletInlet their meanValue
    // (fixedMeanFvPatchField.C:130-136, fixedMeanOutletInletFvPatchField.C:139-145), a Constant as `constant <value>`;
    // copiedFixedValue its sourceFieldName (copiedFixedValueFvPatchScalarField.C:111-117). Inputs the solve does not
    // change, echoed as read, so a restart from brae's write reads them.
    if (d.type == "directionMixed")
    {
        if (d.hasRefValue)
        {
            os << "        refValue        ";
            writeFieldValue(os, d.refValueUniform, d.refValueUniformValue, d.refValues);
        }
        if (d.hasGradient)
        {
            os << "        refGradient     ";
            writeFieldValue(os, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
        }
        if (d.hasDmVf)
        {
            os << "        valueFraction   ";
            writeFieldValue(os, d.dmVfUniform, d.dmVfUniformValue, d.dmVfValues);
        }
    }
    if ((d.type == "fixedMean" || d.type == "fixedMeanOutletInlet") && d.hasMeanValue)
    {
        os << "        meanValue       constant ";
        formatFoamValue(os, d.meanValue);
        os << ";\n";
    }
    if (d.type == "copiedFixedValue" && !d.sourceFieldName.empty())
    {
        os << "        sourceFieldName " << d.sourceFieldName << ";\n";
    }
    // the pressure-driven velocity inlets' own entries before the value: pressureNormalInletOutletVelocity writes phi and
    // rho always (pressureNormalInletOutletVelocityFvPatchVectorField.C:157-158), the directed pair their inletDirection,
    // which their dictionary constructors require (pressureDirectedInletVelocityFvPatchVectorField.C:178,
    // pressureDirectedInletOutletVelocityFvPatchVectorField.C:198)
    if (d.type == "pressureNormalInletOutletVelocity")
    {
        os << "        phi             " << d.phiName << ";\n";
        os << "        rho             " << d.flowRateRhoName << ";\n";
    }
    if ((d.type == "pressureDirectedInletVelocity" || d.type == "pressureDirectedInletOutletVelocity")
        && d.hasInletDirection)
    {
        os << "        inletDirection  ";
        writeFieldValue(os, d.inletDirectionUniform, d.inletDirectionUniformValue, d.inletDirectionValues);
    }
    // the geometric velocity inlets' entries before the value, as read (swirlInletVelocityFvPatchVectorField.C:157-166,
    // cylindricalInletVelocityFvPatchVectorField.C:156-165, swirlFlowRateInletVelocityFvPatchVectorField.C:204-215): origin,
    // axis and the Function1s. swirlFlowRate without origin or axis is written without them, and its restart forms the
    // same defaults from the patch.
    if (d.type == "swirlInletVelocity" || d.type == "cylindricalInletVelocity" || d.type == "swirlFlowRateInletVelocity")
    {
        auto vec = [&](const char* k, const vector& v)
        {
            os << "        " << k << std::string(16 - std::string(k).size(), ' ');
            formatFoamValue(os, v);
            os << ";\n";
        };
        // swirlFlowRate's rho where it is not `rho` (writeEntryIfDifferent, swirlFlowRateInletVelocityFvPatchVectorField.C:
        // 208): dropped, a restart went back to `rho`
        if (d.type == "swirlFlowRateInletVelocity" && d.flowRateRhoName != "rho")
        {
            os << "        rho             " << d.flowRateRhoName << ";\n";
        }
        if (d.hasGeomOrigin)
        {
            vec("origin", d.geomOrigin);
        }
        if (d.hasGeomAxis)
        {
            vec("axis", d.geomAxis);
        }
        for (const auto& kv : d.geomF1)
        {
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            if (const Function1Of<scalar>* g = kv.second.generalForm())
            {
                g->write(os, kv.first, "        ", [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
                continue;
            }
            os << "        " << kv.first << std::string(kv.first.size() < 16 ? 16 - kv.first.size() : 1, ' ');
            const Function1& f = kv.second;
            const std::vector<std::pair<scalar, scalar>>& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
            if (!f.isPolynomial() && pts.size() == 1)
            {
                os << "constant ";
                formatFoamValue(os, pts.front().second);
            }
            else
            {
                os << (f.isPolynomial() ? "polynomial (" : "table (");
                for (const auto& e : pts)
                {
                    os << '(';
                    formatFoamValue(os, e.first);
                    os << ' ';
                    formatFoamValue(os, e.second);
                    os << ')';
                }
                os << ')';
            }
            os << ";\n";
        }
        // the tables' outOfBounds and interpolationScheme at the patch's level, where the restart reads them back for
        // the inline tables written above (Function1New.C:121-132); tables that disagree cannot share that one place
        const Function1* keyed = nullptr;
        for (const auto& kv : d.geomF1)
        {
            if (std::string(kv.second.typeName()) != "table" || kv.second.tableKeys().defaults())
            {
                continue;
            }
            if (keyed && !(keyed->tableKeys() == kv.second.tableKeys()))
            {
                throw std::runtime_error("brae: patch '" + d.name + "' carries Function1 tables with different "
                                         "outOfBounds or interpolationScheme, which brae's inline write cannot keep "
                                         "apart; not written.");
            }
            keyed = &kv.second;
        }
        for (const auto& kv : d.geomF1)
        {
            if (keyed && std::string(kv.second.typeName()) == "table" && !(keyed->tableKeys() == kv.second.tableKeys()))
            {
                throw std::runtime_error("brae: patch '" + d.name + "' carries Function1 tables with different "
                                         "outOfBounds or interpolationScheme, which brae's inline write cannot keep "
                                         "apart; not written.");
            }
        }
        if (keyed)
        {
            writeTableKeys(os, keyed->tableKeys(), 8);
        }
    }
    // the wall velocities of unit U12 (half B), with the entries their dictionary constructors require, as their write()
    // emits them: partialSlip's writeValue, refValue and valueFraction (partialSlipFvPatchField.C:200-214),
    // fixedNormalSlip's writeValue and fixedValue (fixedNormalSlipFvPatchField.C:181-194), translatingWallVelocity's U
    // as a constant Function1 (translatingWallVelocityFvPatchVectorField.C:120-125). Inputs the solve does not change
    if (d.type == "partialSlip" || d.type == "fixedNormalSlip")
    {
        if (d.slipWriteValue)
        {
            os << "        writeValue      true;\n";
        }
        if (d.type == "partialSlip")
        {
            os << "        refValue        ";
            if (d.hasRefValue)
            {
                writeFieldValue(os, d.refValueUniform, d.refValueUniformValue, d.refValues);
            }
            else
            {
                os << "uniform ";
                formatFoamValue(os, T{});
                os << ";\n";
            }
            os << "        valueFraction   ";
            writeFieldValue(os, d.vfUniform, d.vfUniformValue, d.vfValues);
        }
        else
        {
            os << "        fixedValue      ";
            writeFieldValue(os, d.fnsUniform, d.fnsUniformValue, d.fnsValues);
        }
    }
    // fixedNormalInletOutletVelocityFvPatchVectorField.C:180-194: [phi], fixTangentialInflow as read, the normalVelocity
    // condition's own write in its block (a fixedValue: type, value), then the value
    if (d.type == "fixedNormalInletOutletVelocity" && d.hasFniovTangential && d.hasFniovNormal)
    {
        os << "        fixTangentialInflow " << d.fniovTangentialToken << ";\n";
        os << "        normalVelocity\n";
        os << "        {\n";
        os << "            type            " << d.fniovNormalType << ";\n";
        os << "            value           ";
        writeFieldValue(os, d.fniovNormalUniform, d.fniovNormalUniformValue, d.fniovNormalValues);
        os << "        }\n";
    }
    if (d.type == "translatingWallVelocity" && d.hasTwU)
    {
        os << "        U               constant ";
        formatFoamValue(os, d.twU);
        os << ";\n";
    }
    // rotatingWallVelocityFvPatchVectorField.C:140-147: origin, axis and omega's writeData (a constant: `omega constant
    // <v>;`, Constant.C:116-122), which its dictionary constructor requires (:59-61). This wrote type and value alone, and
    // a restart from it stopped in both codes ("Entry 'origin' not found"; brae: "needs `origin`, a non-zero `axis`")
    if (d.type == "rotatingWallVelocity" && d.hasRwOmega)
    {
        os << "        origin          ";
        formatFoamValue(os, d.rwOrigin);
        os << ";\n        axis            ";
        formatFoamValue(os, d.rwAxis);
        os << ";\n        omega           constant " << d.rwOmega << ";\n";
    }
    // fixedGradient's gradient is REQUIRED by OF's reader, not optional like value: omitting it made
    // OF abort with "Required entry 'gradient' : missing for patch ..." on any attempt to read brae's
    // output back. The gradient is an input that the solve does not change, so echo what was read --
    // but for fixedFluxPressure, whose gradient the solver sets (constrainPressure), the solver hands the
    // entry over in `extra` and the file's is stale.
    const bool solvedGradient = extra && (d.type == "fixedFluxPressure" || d.type == "fixedFluxExtrapolatedPressure"
                                          || d.type == "fixedIncidentRadiation");
    // (codedMixed's refGradient is read into the same slot, and written with its state in `extra`, below)
    // ...and directionMixed's is its refGradient, written above; the mapped mixed pair's with its state in `extra` (unit
    // MAP2)
    if (d.hasGradient && !mixed && !solvedGradient && d.type != "codedMixed" && d.type != "exprMixed"
        && d.type != "directionMixed" && d.type != "mappedMixed" && d.type != "mappedMixedField")
    {
        os << "        gradient        ";
        writeFieldValue(os, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
    }
    writeWallFunctionEntries(os, d);
    // convectiveHeatTransfer's L, before the value (convectiveHeatTransferFvPatchScalarField.C:163-168): a required entry
    // (:77). Written without it, brae refused its own alphat at a restart and OpenFOAM would stop on it (fxRCFV restart
    // arm, Arrhenius 6806240)
    if (d.type == "convectiveHeatTransfer" && d.hasConvectiveL)
    {
        os << "        L               " << d.convectiveL << ";\n";
    }
    // flowRateInletVelocity: OF REQUIRES one of volumetricFlowRate/massFlowRate and aborts without it,
    // and so does brae ("has neither 'volumetricFlowRate' nor 'massFlowRate'"). Dropping it made brae's
    // own output unrestartable -- by brae OR by OpenFOAM -- which only surfaced once brae started
    // writing phi and a brae->brae restart was attempted at all. Same class as the `gradient` entry
    // above: an INPUT the solve does not change, so echo what was read. OF's own output writes the
    // Function1 in its "constant <v>" form.
    // uniformFixedValue's `uniformValue` is a PatchFunction1 that OF's reader REQUIRES, exactly like the
    // gradient above: without it PatchFunction1::New aborts with "Missing or invalid PatchFunction1
    // entry: uniformValue", so brae's own output could be read back by neither OpenFOAM nor brae. It is
    // an INPUT the solve does not change, so echo what was read, in the `constant <v>` form OF writes.
    if (d.hasUniformFn1)
    {
        os << "        uniformValue    constant ";
        formatFoamValue(os, d.uniformFn1Value);
        os << ";\n";
    }
    // ...and a `table` uniformValue the same way, its points as they were read (uniformFixedValueFvPatchField::write
    // writes the PatchFunction1, uniformFixedValueFvPatchField.C:186-195), so a restart re-reads the same table
    if (d.hasUniformValueTable && !d.hasUniformFn1 && d.uniformValueTable.generalForm())
    {
        // a form the shared parser read: written as the PatchFunction1's Function1 writes it (UniformValueField::
        // writeData, Function1Of::write)
        d.uniformValueTable.generalForm()->write(os, "uniformValue", "        ",
                                                 [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
    }
    else if (d.hasUniformValueTable && !d.hasUniformFn1)
    {
        os << "        uniformValue    table (";
        for (const auto& e : d.uniformValueTable.entries())
        {
            os << "(" << e.first << " " << e.second << ") ";
        }
        os << ");\n";
        writeTableKeys(os, d.uniformValueTable.tableKeys(), 8);
    }
    if (d.hasPatchExpr) writePatchExprDict(os, d.patchExpr);
    // atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}: OF builds flowDir, zDir, Uref, Zref, z0 and d as
    // Function1/PatchFunction1 and REQUIRES every one of them -- reading a field back without them aborts
    // with "Missing or invalid Function1 entry: flowDir". The tutorial keeps them in an #include that the
    // written field cannot refer to, so they are echoed inline, in the `constant <v>` form OF writes.
    if (d.hasABL)
    {
        // initABL: OpenFOAM writes the flag it cleared after the constructor set the value to the profile
        // (atmBoundaryLayer::write), so a restart keeps the written value and does not reset it
        if (d.type.rfind("atmBoundaryLayerInlet", 0) == 0)
        {
            os << "        initABL         false;\n";
        }
        os << "        flowDir         constant ";
        formatFoamValue(os, d.ablFlowDir);
        os << ";\n        zDir            constant ";
        formatFoamValue(os, d.ablZDir);
        os << ";\n"
           << "        Uref            constant " << d.ablUref << ";\n"
           << "        Zref            constant " << d.ablZref << ";\n"
           << "        z0              constant " << d.ablZ0   << ";\n"
           << "        d               constant " << d.ablD    << ";\n"
           << "        kappa           " << d.ablKappa << ";\n"
           << "        Cmu             " << d.ablCmu   << ";\n"
           // OF always writes C1/C2 (atmBoundaryLayer.C write); losing a non-default pair on a
           // roundtrip would silently reset the YGCJ profile to the flat one.
           << "        C1              " << d.ablC1    << ";\n"
           << "        C2              " << d.ablC2    << ";\n";
    }
    // atmNutkWallFunction takes its roughness length as a PatchFunction1 that OF REQUIRES, and z0 IS the
    // terrain: a field written without it cannot be read back, and a z0 quietly lost would turn a rough
    // wall into a smooth one. `boundNut` is written as OpenFOAM writes it: only when true, as `1`, before z0
    // (atmNutkWallFunctionFvPatchScalarField.C:115-120, writeEntryIfDifferent against false; a bool goes out as a label).
    // The reader's default for an absent entry is the same false (.C:160), so a restart reads back the same switch.
    // CONTROL BRAE_CONTROL_ATM_BOUNDNUT_ALWAYS=1: `boundNut true|false` after z0, as before
    if (d.type == "atmNutkWallFunction")
    {
        static const bool boundNutAlways = std::getenv("BRAE_CONTROL_ATM_BOUNDNUT_ALWAYS") != nullptr;
        if (boundNutAlways)
        {
            writeAtmZ0(os, d);
            os << "        boundNut        " << (d.atmBoundNut ? "true" : "false") << ";\n";
        }
        else
        {
            if (d.atmBoundNut)
            {
                os << "        boundNut        1;\n";
            }
            writeAtmZ0(os, d);
        }
    }
    // atmNutWallFunction and atmNutUWallFunction: z0, which OpenFOAM requires on reading, and the entry each writes where it
    // differs from its default -- atmNut's z0Min against SMALL (atmNutWallFunctionFvPatchScalarField.C:115-126), atmNutU's
    // boundNut against true, a bool going out as a label (atmNutUWallFunctionFvPatchScalarField.C:102-113)
    if (d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction")
    {
        if (d.type == "atmNutWallFunction" && d.hasZ0Min && d.z0Min != scalar(1.0e-15))
        {
            os << "        z0Min           " << d.z0Min << ";\n";
        }
        if (d.type == "atmNutUWallFunction" && d.hasAtmBoundNut && !d.atmBoundNut)
        {
            os << "        boundNut        0;\n";
        }
        writeAtmZ0(os, d);
    }
    if (d.hasFlowRate)
    {
        const char* rateKey = d.flowRateIsMass ? "massFlowRate" : "volumetricFlowRate";
        if (const CodedFunction1Spec* cs = d.flowRateFunction1.codedSpec())
        {
            // OpenFOAM writes the coded dictionary back as it read it (CodedFunction1.C writeData,
            // dict_.writeEntry), so a restart recompiles the same body. Writing the number the rate had
            // at this time instead would turn a function of time into a constant for every run that
            // restarts from here -- OpenFOAM's or brae's.
            os << "        " << rateKey << "\n        {\n"
               << "            type            coded;\n"
               << "            name            " << cs->name << ";\n"
               << "            code\n            #{" << cs->code << "#};\n"
               << "        }\n";
        }
        else
        {
            os << "        " << rateKey << "    constant " << d.flowRate << ";\n";
        }
        // OF guards both of these with `if (!volumetric_)` (flowRateInletVelocityFvPatchVectorField.C:
        // 245-249) -- i.e. on the MASS form -- and writes `rho` only when it is not the default, through
        // writeEntryIfDifferent. `rho none` is not cosmetic: it selects OpenFOAM's VOLUMETRIC branch for
        // a massFlowRate (.C:208), so losing it on a round-trip changes the prescribed inlet with no
        // message on either side. Measured on validation/rhoFR with `rho none`: brae runs the inlet at
        // 6.000 m/s, wrote the patch without it, and real OpenFOAM restarted from that file computed
        // 5.160413015 -- 14% of the flow rate.
        if (d.flowRateIsMass)
        {
            if (d.flowRateRhoName != "rho")
                os << "        rho             " << d.flowRateRhoName << ";\n";
            if (d.rhoInlet >= 0) os << "        rhoInlet        " << d.rhoInlet << ";\n";
            // flowRateOutletVelocity's fallback density, written when given (flowRateOutletVelocityFvPatchVectorField.C:
            // 229-233, writeEntryIfDifferent against -VGREAT)
            if (d.type == "flowRateOutletVelocity" && d.rhoOutlet >= 0)
            {
                os << "        rhoOutlet       " << d.rhoOutlet << ";\n";
            }
        }
        // ...and the extrapolated profile, which OpenFOAM writes when it is on (flowRateInletVelocity...C:250-253): lost,
        // a restart would take the uniform profile
        if (d.type == "flowRateInletVelocity" && d.extrapolateProfile)
        {
            os << "        extrapolateProfile true;\n";
        }
    }
    // matchedFlowRateOutletVelocity: inletPatch, and for a mass rate `volumetric false` and a rho that is not the default
    // (matchedFlowRateOutletVelocityFvPatchVectorField.C:238-251); inletPatch is MUST_READ
    if (d.type == "matchedFlowRateOutletVelocity")
    {
        os << "        inletPatch      " << d.inletPatchName << ";\n";
        if (!d.matchedVolumetric)
        {
            os << "        volumetric      false;\n";
            if (d.flowRateRhoName != "rho")
            {
                os << "        rho             " << d.flowRateRhoName << ";\n";
            }
        }
    }
    // turbulentIntensityKineticEnergyInlet and turbulentMixingLength{DissipationRate,Frequency}Inlet take
    // their coefficient with dict.get<scalar>(), which THROWS when the key is absent
    // (turbulentIntensityKineticEnergyInletFvPatchScalarField.C:76), and OpenFOAM's own write() emits it
    // unconditionally (.C:154-158). Dropping it made brae's output unreadable by OpenFOAM outright --
    // `--> FOAM FATAL IO ERROR: Entry 'intensity' not found in dictionary ".../k/boundaryField/inlet"`,
    // measured by restarting real rhoSimpleFoam from brae's own t=2 write of validation/rhoTI. brae could
    // read it back only because ITS reader defaults intensity to 0, which is a silently laminar inlet.
    // OF's `U`, `phi` and `k` entries beside these are getOrDefault, so their absence is not an error.
    if (d.type == "turbulentIntensityKineticEnergyInlet")
        os << "        intensity       " << d.intensity << ";\n";
    if (d.type == "turbulentMixingLengthDissipationRateInlet"
     || d.type == "turbulentMixingLengthFrequencyInlet")
        os << "        mixingLength    " << d.mixingLength << ";\n";
    // codedMixed: the state the snippet last set, refValue, refGradient and valueFraction (and mixed's source), which
    // mixedFvPatchField::write emits before the value and from which a restart's constructor builds the patch
    // (codedMixedFvPatchField.C:315-321; mixedFvPatchField.C:113-137, 314-323). Only the solver holds it: a driver that
    // writes the patch without it would restart both codes from the start's refValue
    if (d.type == "codedMixed" && !extra)
    {
        throw std::runtime_error("brae: codedMixed patch '" + d.name + "' is written without the refValue, refGradient "
                                 "and valueFraction its snippet last set; this driver does not hand them to the writer.");
    }
    // ...and exprMixed's, the three its expressions last set (exprMixedFvPatchField.C:385-391 writes mixed's entries first)
    if (d.type == "exprMixed" && !extra)
    {
        throw std::runtime_error("brae: exprMixed patch '" + d.name + "' is written without the refValue, refGradient "
                                 "and valueFraction its expressions last set; this driver does not hand them to the writer.");
    }
    // rotatingPressureInletOutletVelocity: phi always, and omega's writeData, before the value
    // (rotatingPressureInletOutletVelocityFvPatchVectorField.C:127-136); without omega a restart, OpenFOAM's or brae's,
    // stops on the missing Function1. The factory builds the constant form only.
    if (d.type == "rotatingPressureInletOutletVelocity" && d.hasRpOmega && d.rpOmegaForm.empty())
    {
        os << "        phi             " << d.phiName << ";\n";
        os << "        omega           constant (" << d.rpOmega.x << " " << d.rpOmega.y << " " << d.rpOmega.z << ");\n";
    }
    // pressureInletOutletVelocity's tangentialVelocity, before the value (pressureInletOutletVelocityFvPatchVectorField.C:
    // 187-199): Field::writeEntry, `uniform` when every face holds one value. Without it a restart, OpenFOAM's or brae's,
    // runs the inflow's tangential velocity at zero
    if constexpr (std::is_same_v<T, vector>)
    {
        if (d.type == "pressureInletOutletVelocity" && d.hasTangentialVelocity && !d.tvBare && !d.tvUnparsed)
        {
            bool one = d.tvUniform;
            if (!one && !d.tvValues.empty())
            {
                one = true;
                for (const vector& v : d.tvValues)
                {
                    one = one && v.x == d.tvValues[0].x && v.y == d.tvValues[0].y && v.z == d.tvValues[0].z;
                }
            }
            os << "        tangentialVelocity ";
            writeFieldValue(os, one, d.tvUniform ? d.tvUniformValue : (d.tvValues.empty() ? T{} : d.tvValues[0]),
                            d.tvValues);
        }
    }
    if (extra) os << *extra;
    if (computed && nComputed)
    {
        // The SOLVED boundary values, not the ones the case was started from. Echoing the input made
        // every written boundaryField stale: a wall nut computed by the wall function was reported as
        // whatever 0/nut happened to say, so anything post-processing brae's output (yPlus, wall shear,
        // force decomposition, a restart) read a value the solve never used.
        // foamListType already IS "List<scalar>"/"List<vector>" -- wrapping it in another List<> emitted
        // "nonuniform List<List<scalar>>", which OF's reader rejects. Every scalar and vector field brae
        // wrote carried it, so no brae output could be restarted from or post-processed by OF; the
        // validation gates never caught it because they regex the internalField and never re-read the file.
        if (fieldWriteFormat().binary)
        {
            os << "        value           nonuniform " << foamListType(T{});
            writeFoamBinaryList(os, computed, nComputed);
            os << ";\n";
        }
        else
        {
            os << "        value           nonuniform " << foamListType(T{}) << " \n"
               << nComputed << "\n(\n";
            writeFoamValues(os, computed, nComputed, '\n');
            os << ")\n;\n";
        }
    }
    else if (d.hasValue)
    {
        os << "        value           ";
        writeFieldValue(os, d.valueUniform, d.uniformValue, d.values);
    }
    // codedFixedValue and codedMixed write, after the parent's entries, their `name` and the code entries as read
    // (codedFixedValueFvPatchField.C:316-323, codedMixedFvPatchField.C:314-321, codedBase.C:88-96 writeCodeDict). They
    // were dropped: brae's own write held `type codedFixedValue; value ...;` alone, which brae's next run took the snippet
    // from (coded_bc_setup.cuh reads the start time's field file) and found none, and which OpenFOAM refuses (`name` is
    // required). Taken from the file the entry was read from. CONTROL BRAE_CONTROL_CODED_WRITE_NO_CODE=1: dropped, as
    // before
    static const bool codedNoCode = std::getenv("BRAE_CONTROL_CODED_WRITE_NO_CODE") != nullptr;
    if ((d.type == "codedFixedValue" || d.type == "codedMixed") && !codedNoCode)
    {
        const CodedPatchDict* cd = nullptr;
        const std::vector<CodedPatchDict> dicts = readPatchDicts(d.sourcePath);
        for (const CodedPatchDict& c : dicts)
        {
            if (c.key == d.name)
            {
                cd = &c;
            }
        }
        if (!cd || codedName(*cd).empty())
        {
            throw std::runtime_error("brae: " + d.type + " patch '" + d.name + "': its `name` and `code` are not found in "
                                     + d.sourcePath + ", which the writer echoes them from.");
        }
        os << codedWriteEntries(*cd);
    }
    // exprFixedValue and exprMixed write, after the parent's entries, their expressions and the driver's `variables` and
    // Function1 tables (exprWriteEntries), from the file the entry was read from: the next run, brae's or OpenFOAM's,
    // reads its expressions from the written time. CONTROL BRAE_CONTROL_EXPR_WRITE_NO_EXPR=1: dropped
    static const bool exprNoExpr = std::getenv("BRAE_CONTROL_EXPR_WRITE_NO_EXPR") != nullptr;
    if ((d.type == "exprFixedValue" || d.type == "exprMixed") && !exprNoExpr)
    {
        const CodedPatchDict* cd = nullptr;
        const std::vector<CodedPatchDict> dicts = readPatchDicts(d.sourcePath);
        for (const CodedPatchDict& c : dicts)
        {
            if (c.key == d.name)
            {
                cd = &c;
            }
        }
        if (!cd || !cd->find("valueExpr"))
        {
            throw std::runtime_error("brae: " + d.type + " patch '" + d.name + "': its expressions are not found in "
                                     + d.sourcePath + ", which the writer echoes them from.");
        }
        os << exprWriteEntries(*cd);
    }
    os << "    }\n";
}

// A fan pair's patch entry, in fanFvPatchField::write's order (fanFvPatchField.C:197-210 over uniformJumpFvPatchField.C:
// 129-137 over fixedJumpFvPatchField.C:244-271): type and patchType; on the OWNER side its `jump` (uniform where every
// face has the same); `value`, the jump cyclic's evaluate; on the owner side the jump curve; `mode`. `phi` and `rho`
// are written only where they differ from their defaults, and the fan is built only with the defaults.
inline void writeFanPatchEntry(
    std::ostream& os,
    const std::string& name,
    const PatchFieldData<scalar>& d,
    bool owner,
    const std::vector<scalar>& value,
    const std::vector<scalar>& jump)
{
    using T = scalar;
    // Field::writeEntry's choice (Field.C:737): `uniform` when every element is equal
    auto list = [&](const std::vector<T>& v)
    {
        bool same = !v.empty();
        for (const T& x : v)
        {
            same = same && (x == v.front());
        }
        if (same)
        {
            os << "uniform ";
            formatFoamValue(os, v.front());
            os << ";\n";
        }
        else
        {
            os << "nonuniform " << foamListType(T{}) << " \n" << v.size() << "\n(\n";
            writeFoamValues(os, v.data(), v.size(), '\n');
            os << ")\n;\n";
        }
    };
    os << "    " << name << "\n    {\n";
    os << "        type            fan;\n";
    os << "        patchType       cyclic;\n";
    if (owner)
    {
        os << "        jump            ";
        list(jump);
    }
    os << "        value           ";
    list(value);
    if (owner && d.hasFanJumpTable)
    {
        const Function1& f = d.fanJumpTable;
        if (f.generalForm())
        {
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            f.generalForm()->write(os, "jumpTable", "        ",
                                   [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
        }
        else if (f.isPolynomial() || f.entries().size() > 1)
        {
            const auto& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
            os << "        jumpTable       " << (f.isPolynomial() ? "polynomial" : "table") << "\n        " << pts.size() << "(";
            for (std::size_t i = 0; i < pts.size(); ++i)
            {
                os << (i ? " (" : "(");
                formatFoamValue(os, pts[i].first);
                os << ' ';
                formatFoamValue(os, pts[i].second);
                os << ')';
            }
            os << ");\n";
            if (!f.isPolynomial())
            {
                writeTableKeys(os, f.tableKeys(), 8);
            }
        }
        else
        {
            os << "        jumpTable       constant ";
            formatFoamValue(os, f.value(0));
            os << ";\n";
        }
    }
    // the mode as the constructor resolved it, the older switches included (fanOperatingMode); in mode nonDimensional
    // rpm and dm follow (fanFvPatchField.C:203-209), as read (unit VTP)
    const std::string mode = fanOperatingMode(d);
    os << "        mode            " << mode << ";\n";
    if (mode == "nonDimensional")
    {
        for (const char* k : {"rpm", "dm"})
        {
            const auto it = d.geomF1.find(k);
            if (it == d.geomF1.end())
            {
                throw std::runtime_error("brae: fan patch '" + name + "' in mode nonDimensional carries no `"
                                         + std::string(k) + "` to write.");
            }
            writeFanFunction1(os, k, it->second);
        }
    }
    os << "    }\n";
}

// A swirlFanVelocity pair's U entry, in swirlFanVelocityFvPatchField::write's order (swirlFanVelocityFvPatchField.C:253-282
// over fixedJumpFvPatchField.C:243-271): type and patchType; on the OWNER side its `jump`; `value`, the jump cyclic's
// evaluate; then the owner's own entries, which the solver formats (swirlFanWriteTail) and hands in as `tail`.
inline void writeSwirlFanPatchEntry(
    std::ostream& os,
    const std::string& name,
    bool owner,
    const std::vector<vector>& value,
    const std::vector<vector>& jump,
    const std::string* tail)
{
    // Field::writeEntry's choice (Field.C:737): `uniform` when every element is equal
    auto list = [&](const std::vector<vector>& v)
    {
        bool same = !v.empty();
        for (const vector& x : v)
        {
            same = same && x.x == v.front().x && x.y == v.front().y && x.z == v.front().z;
        }
        if (same)
        {
            os << "uniform ";
            formatFoamValue(os, v.front());
            os << ";\n";
        }
        else
        {
            os << "nonuniform " << foamListType(vector{}) << " \n" << v.size() << "\n(\n";
            writeFoamValues(os, v.data(), v.size(), '\n');
            os << ")\n;\n";
        }
    };
    os << "    " << name << "\n    {\n";
    os << "        type            swirlFanVelocity;\n";
    os << "        patchType       cyclic;\n";
    if (owner)
    {
        os << "        jump            ";
        list(jump);
    }
    os << "        value           ";
    list(value);
    if (owner && tail)
    {
        os << *tail;
    }
    os << "    }\n";
}

// fixedJump, uniformJump and porousBafflePressure pairs carried by DeviceSimpleSolver (JumpCyclicSpec), in their write()s'
// order: fixedJumpFvPatchField.C:243-271 (type and patchType; on the OWNER side its `jump`; `value`), then uniformJump's
// jumpTable on the owner side (uniformJumpFvPatchField.C:128-137), porousBafflePressure's D, I, length and uniformJump on
// both (porousBafflePressureFvPatchField.C:200-209). A restart reads the fixedJump's `jump` back (MUST_READ on the owner);
// uniformJump and porousBafflePressure read none (their constructors start the jump at zero).
// fixedJumpAMI and uniformJumpAMI the same way over a cyclicAMI pair (fixedJumpAMIFvPatchField.C:163-175: patchType
// cyclicAMI, the owner's `jump`, `value`; uniformJumpAMIFvPatchField.C:124-132: then the owner's jumpTable).
inline void writeJumpCyclicPatchEntry(
    std::ostream& os,
    const std::string& name,
    const PatchFieldData<scalar>& d,
    bool owner,
    const std::vector<scalar>& value,
    const std::vector<scalar>& jump)
{
    auto list = [&](const std::vector<scalar>& v)
    {
        bool same = !v.empty();
        for (const scalar x : v)
        {
            same = same && (x == v.front());
        }
        if (same)
        {
            os << "uniform ";
            formatFoamValue(os, v.front());
            os << ";\n";
        }
        else
        {
            os << "nonuniform " << foamListType(scalar{}) << " \n" << v.size() << "\n(\n";
            writeFoamValues(os, v.data(), v.size(), '\n');
            os << ")\n;\n";
        }
    };
    const bool overAmi = d.type == "fixedJumpAMI" || d.type == "uniformJumpAMI";
    os << "    " << name << "\n    {\n";
    os << "        type            " << d.type << ";\n";
    os << "        patchType       " << (overAmi ? "cyclicAMI" : "cyclic") << ";\n";
    if (owner)
    {
        os << "        jump            ";
        list(jump);
    }
    os << "        value           ";
    list(value);
    if (owner && (d.type == "uniformJump" || d.type == "uniformJumpAMI") && d.hasFanJumpTable)
    {
        const Function1& f = d.fanJumpTable;
        if (f.generalForm())
        {
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            f.generalForm()->write(os, "jumpTable", "        ",
                                   [](std::ostream& o, scalar v) { formatFoamValue(o, v); });
        }
        else if (f.isPolynomial() || f.entries().size() > 1)
        {
            const auto& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
            os << "        jumpTable       " << (f.isPolynomial() ? "polynomial" : "table") << "\n        " << pts.size()
               << "(";
            for (std::size_t i = 0; i < pts.size(); ++i)
            {
                os << (i ? " (" : "(");
                formatFoamValue(os, pts[i].first);
                os << ' ';
                formatFoamValue(os, pts[i].second);
                os << ')';
            }
            os << ");\n";
            if (!f.isPolynomial())
            {
                writeTableKeys(os, f.tableKeys(), 8);
            }
        }
        else
        {
            os << "        jumpTable       constant ";
            formatFoamValue(os, f.value(0));
            os << ";\n";
        }
    }
    if (d.type == "porousBafflePressure")
    {
        os << "        D               constant ";
        formatFoamValue(os, d.baffleD);
        os << ";\n";
        os << "        I               constant ";
        formatFoamValue(os, d.baffleI);
        os << ";\n";
        os << "        length          ";
        formatFoamValue(os, d.baffleLength);
        os << ";\n";
        // a bool is written as a label (bool.C:60-66)
        os << "        uniformJump     " << (d.uniformJump ? 1 : 0) << ";\n";
    }
    os << "    }\n";
}

// Splice the solved internalField into a fully-resolved OpenFOAM field written for `patches`.
// A DERIVED field -- one brae computes but the case has no 0/ file for, e.g. rho. It still needs a
// template for the FoamFile header, but taking the template's identity with it is wrong: rho written from
// 0/T inherited `object T`, `dimensions [0 0 0 1 0 0 0]` (temperature), and T's boundary TYPES and VALUES,
// so the inlet density read back as 300 and a fixedGradient T wall became a density gradient of 20000.
// OF writes a derived field as `calculated` + the computed values on every non-constraint patch; this
// says so explicitly instead of inheriting.
struct DerivedFieldSpec
{
    const char* object = nullptr;       // FoamFile `object` entry, e.g. "rho"
    const char* dimensions = nullptr;   // full entry text, e.g. "dimensions      [1 -3 0 0 0 0 0];"
    const char* patchType = nullptr;    // the non-constraint patches' type; null: `calculated` (rDeltaT's is
                                        // extrapolatedCalculated, createRDeltaT.H)
    // ...and a named patch's own, where the solver keeps the type the field was read with (rhoSimpleFoam's rho from a rho
    // file: a fixedRho patch is written as fixedRho, fixedRhoFvPatchScalarField.C:118-123); null: none
    const std::map<std::string, std::string>* patchTypes = nullptr;
};

// A vol field's template as the writer takes it: the FoamFile header as written in the file, the dimensions line (empty: none) and
// the resolved boundary. Re-read at every write unless the write path is fast or binary, which keep it while the file's size and modification
// time are the ones it was read at (the multi-GPU driver's templates are the start's fields: 16.6 M values a part on the 66 M DrivAer,
// read and parsed again for every field of every write)
template <typename T>
struct VolFieldTemplate
{
    std::string header;
    std::string dims;
    FieldData<T> fd;
};
template <typename T>
inline VolFieldTemplate<T> readVolFieldTemplate(const std::string& origPath)
{
    // The ORIGINAL field is re-read here as a template: its FoamFile header, dimensions and boundaryField
    // shape are echoed into the new time directory. It may be gzipped -- OF writes `U.gz` whenever
    // writeCompression is on, and pimpleFoam/LES/periodicPlaneChannel ships its 0/ that way -- so this has
    // to go through gzSlurp like every other read, not a bare ifstream. The reader side already did;
    // only the writer still opened the file directly, and the run died at its FIRST write having done all
    // the solving.
    std::string text;
    try
    {
        const std::vector<char> b = gzSlurp(origPath);
        text.assign(b.begin(), b.end());
    }
    catch (const std::exception&)
    {
        throw std::runtime_error("writeVolField: cannot read " + origPath + " (nor " + origPath + ".gz)");
    }
    // FoamFile header block (verbatim but for `location`, rewritten below to the output time as
    // OpenFOAM writes it, and `object` for a derived field) + the dimensions line.
    const std::size_t ff = text.find("FoamFile");
    const std::size_t hb = text.find('{', ff);
    int depth = 0;
    std::size_t he = hb;
    for (; he < text.size(); ++he)
    {
        if (text[he] == '{') ++depth;
        else if (text[he] == '}')
        {
            if (--depth == 0)
            {
                ++he;
                break;
            }
        }
    }
    VolFieldTemplate<T> t;
    t.header = (ff == std::string::npos) ? "" : text.substr(0, he);
    const std::size_t dk = text.find("dimensions", he == 0 ? 0 : he);
    const std::size_t ds = (dk == std::string::npos) ? std::string::npos : text.find(';', dk);
    t.dims = (ds == std::string::npos) ? std::string() : text.substr(dk, ds - dk + 1);
    // Resolved boundary (includes / #includeEtc / $macros / $internalField expanded); groups are matched per patch below.
    t.fd = readField<T>(origPath);
    return t;
}
template <typename T>
inline const VolFieldTemplate<T>& volFieldTemplate(
    const std::string& origPath,
    VolFieldTemplate<T>& scratch)
{
    if (!fieldWriteFormat().fast && !fieldWriteFormat().binary)
    {
        scratch = readVolFieldTemplate<T>(origPath);
        return scratch;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string file = fs::exists(origPath, ec) ? origPath : origPath + ".gz";
    const std::uintmax_t size = fs::file_size(file, ec);
    const fs::file_time_type mtime = fs::last_write_time(file, ec);
    struct Kept
    {
        std::uintmax_t size = 0;
        fs::file_time_type mtime{};
        VolFieldTemplate<T> t;
    };
    // a background writer and the step's thread may both write (one at a time is the driver's rule, the map is guarded anyway)
    static std::mutex guard;
    std::lock_guard<std::mutex> lock(guard);
    static std::map<std::string, Kept> kept;
    auto it = kept.find(origPath);
    if (it == kept.end() || ec || it->second.size != size || it->second.mtime != mtime)
    {
        Kept k;
        k.size = size;
        k.mtime = mtime;
        k.t = readVolFieldTemplate<T>(origPath);
        // the internal values are not written from the template: dropped, the boundary and header kept
        k.t.fd.internalField.clear();
        k.t.fd.internalField.shrink_to_fit();
        it = kept.insert_or_assign(origPath, std::move(k)).first;
    }
    return it->second.t;
}

// T named in a parameter that must not take part in deducing it: a caller passes nullptr there, which deduces nothing
template <class T>
struct FieldWriterNoDeduce
{
    using type = T;
};

// The type a patch's boundary file names: FvPatch and PatchInfo carry it as meshType (a cyclicSlip runs as a cyclic);
// a patch record without one, or with it unset, is its type.
template <typename Patch>
auto patchMeshTypeImpl(const Patch& p, int) -> decltype(p.meshType, std::string())
{
    return p.meshType.empty() ? p.type : p.meshType;
}

template <typename Patch>
std::string patchMeshTypeImpl(const Patch& p, long)
{
    return p.type;
}

template <typename Patch>
std::string patchMeshType(const Patch& p)
{
    return patchMeshTypeImpl(p, 0);
}

// CONTROL BRAE_CONTROL_PATCH_WRITER_OWN_MATCH=1: a written field's patch entry found by the writer's own match, the last
// group or pattern entry, as before
inline bool writerOwnMatch()
{
    static const bool on = [] {
        const char* v = std::getenv("BRAE_CONTROL_PATCH_WRITER_OWN_MATCH");
        const bool set = v && *v && std::string(v) != "0";
        if (set)
            std::fprintf(stderr, "CONTROL BRAE_CONTROL_PATCH_WRITER_OWN_MATCH INJECTED: a written field's patch entry is "
                                 "the last group or pattern entry; this run's numbers are deliberately wrong\n");
        return set;
    }();
    return on;
}

template <typename T, typename Patch>
inline void writeVolField(
    const std::string& origPath,
    const std::string& outPath,
    const std::vector<T>& values,
    const std::vector<Patch>& patches,
    int precision = 16,
    // Flat boundary values in patch order, EXCLUDING cyclic/cyclicAMI -- the same flattening
    // DeviceBoundary uses, so a solver buffer can be handed over unchanged. Empty -> echo the input.
    const std::vector<T>& computedBoundary = {},
    const DerivedFieldSpec* derived = nullptr,
    // per patch name, entries the solver writes before `value` (rhoCentralFoam's maxwellSlipU and smoluchowskiJumpT:
    // the inputs and the mixed state OpenFOAM's write() emits); null: none, as before
    const std::map<std::string, std::string>* patchExtra = nullptr,
    // the file's `object` where it is not the template's (an old-time level, U_0, written from U's template): written so, rather
    // than the file rewritten after it is written
    const char* objectName = nullptr,
    // per fan patch name, its (value, signed jump) as the solver holds them (DeviceSimpleSolver::fanPatchValues): a fan's
    // coupled patch is written with them rather than echoed from the template
    const std::map<std::string, std::pair<std::vector<typename FieldWriterNoDeduce<T>::type>,
                                          std::vector<typename FieldWriterNoDeduce<T>::type>>>* fanEntries = nullptr,
    // per coupled patch name, the `value` it is written with: a cyclicAMI's evaluated value (DeviceSimpleSolver::
    // amiPatchValues), which cyclicAMIFvPatchField::write writes; a coupled patch not named keeps the template's, as before
    const std::map<std::string, std::vector<typename FieldWriterNoDeduce<T>::type>>* coupledValues = nullptr)
{
    // BRAE_RENUMBER: the cells in the case's order (a patch's values sit on boundary faces, which keep their numbers)
    std::vector<T> fileOrderScratch;
    const std::vector<T>& fileValues = cellsToFileOrder(values, fileOrderScratch);
    const FieldWriteFormat& wf = fieldWriteFormat();
    FieldWriteStats& stats = fieldWriteStats();
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    VolFieldTemplate<T> scratch;
    const VolFieldTemplate<T>& tmpl = volFieldTemplate<T>(origPath, scratch);
    std::string header = tmpl.header;
    // The template may be a BINARY file (OF writeFormat binary; pimpleFoam/LES/NACA4412 ships 0/U that
    // way). brae writes ASCII unless the write path is binary, so the header it copies has to say what
    // follows it -- otherwise the written field is labelled binary and holds text, and nothing, OpenFOAM
    // included, can read it back.
    header = foamHeaderInFormat(header, wf.binary);
    {
        static const std::regex locRe("location\\s+\"[^\"]*\";");
        header = std::regex_replace(header, locRe, std::string("location    \"") + timeDirName(outPath) + "\";");
    }
    if (derived && derived->object)
    {
        // Rewrite the template's `object <name>;` so the file identifies as what it IS. Some OF readers
        // key on it, and a mismatched one is confusing even where it is tolerated.
        const std::regex objRe("object\\s+[A-Za-z0-9_.:]+\\s*;");
        header = std::regex_replace(header, objRe, std::string("object      ") + derived->object + ";");
    }
    else if (objectName)
    {
        // an old-time level named as the multi-GPU driver's renameFoamObject names it in place: the padding gives up the characters
        // the name adds (`object      U;` -> `object    U_0;`), so the file is the bytes the write-then-rename made; a padding too
        // short for that takes the standard one
        static const std::regex objRe("object([ \\t]+)([A-Za-z0-9_.:]+);");
        std::smatch m;
        if (std::regex_search(header, m, objRe))
        {
            const std::string to = objectName;
            const std::string from = m[2].str();
            const std::size_t pad = static_cast<std::size_t>(m[1].length());
            const std::string entry = (to.size() >= from.size() && pad > to.size() - from.size())
                                    ? "object" + std::string(pad - (to.size() - from.size()), ' ') + to + ";"
                                    : "object      " + to + ";";
            header = header.substr(0, static_cast<std::size_t>(m.position(0))) + entry
                   + header.substr(static_cast<std::size_t>(m.position(0) + m.length(0)));
        }
    }
    const std::string dims = (derived && derived->dimensions)
        ? std::string(derived->dimensions)
        : (tmpl.dims.empty() ? "dimensions      [0 0 0 0 0 0 0];" : tmpl.dims);
    const FieldData<T>& fd = tmpl.fd;
    stats.templateMs += writeMsSince(t0);

    // streaming, as it always was, or (fast or binary) the file built in memory and written in one call
    t0 = std::chrono::steady_clock::now();
    const bool inMemory = wf.fast || wf.binary;
    FoamFileBuffer buffer;
    std::ofstream file;
    std::ostream mem(&buffer);
    if (!inMemory)
    {
        file.open(outPath);
        if (!file) throw std::runtime_error("writeVolField: cannot write " + outPath);
    }
    std::ostream& out = inMemory ? mem : static_cast<std::ostream&>(file);
    out << std::setprecision(precision);
    if (!header.empty()) out << header << "\n\n";
    out << dims << "\n\n";
    if (wf.binary)
    {
        out << "internalField   nonuniform " << foamListType(T{});
        writeFoamBinaryList(out, fileValues.data(), fileValues.size());
        out << ";\n\n";
    }
    else
    {
        out << "internalField   nonuniform " << foamListType(T{}) << "\n" << fileValues.size() << "\n(\n";
        writeFoamValues(out, fileValues.data(), fileValues.size(), '\n');
        out << ")\n;\n\n";
    }
    out << "boundaryField\n{\n";
    std::size_t bndOff = 0;   // index into computedBoundary (coupled patches excluded)
    for (const Patch& p : patches)   // per mesh patch, matched like buildField
    {
        // the entry OpenFOAM's passes give the patch (findPatchEntry); an empty patch none names is written as its own type
        const PatchFieldData<T>* d = findPatchEntry(fd.boundary, p);
        if (d == &emptyPatchEntry<PatchFieldData<T>>()) d = nullptr;
        if (writerOwnMatch())
        {
            d = nullptr;
            for (const auto& b : fd.boundary)
                if (b.name == p.name)
                {
                    d = &b;
                    break;
                }
            if (!d)
                for (const auto& b : fd.boundary)   // the last group or pattern hit, a pattern tried on the groups too
                {
                    bool hit = false;
                    for (const auto& g : p.inGroups)
                        if (b.name == g) hit = true;
                    try
                    {
                        const FoamRegex re = compileFoamRegex(b.name);
                        hit = hit || re.match(p.name);
                        for (const auto& g : p.inGroups)
                            hit = hit || re.match(g);
                    }
                    catch (const std::exception&) {}
                    if (hit) d = &b;
                }
        }
        PatchFieldData<T> synth;                                                     // constraint patch (empty/cyclic/...) or safety
        if (!d || derived)
        {
            synth.name = p.name;
            // A derived field takes NO boundary type from the template -- constraint patches keep their own
            // (OF writes `empty` as `empty`), everything else is `calculated`, exactly as OF writes rho.
            // a constraint patch under its OWN name: a cyclicSlip runs as a cyclic but OpenFOAM reads `type cyclic` on it as
            // an inconsistent patch field (fvPatchFieldNew.C, the dictionary New)
            synth.type = isConstraintPatchType(p.type)
                       ? patchMeshType(p)
                       : (derived ? (derived->patchType ? derived->patchType : "calculated") : "zeroGradient");
            if (derived && derived->patchTypes && !isConstraintPatchType(p.type))
            {
                const auto it = derived->patchTypes->find(p.name);
                if (it != derived->patchTypes->end())
                {
                    synth.type = it->second;
                }
            }
            d = &synth;
        }
        const bool coupled = (isCoupledInterfaceType(p.type));
        const bool haveComputed = !computedBoundary.empty() && !coupled && p.size > 0
                               && bndOff + static_cast<std::size_t>(p.size) <= computedBoundary.size()
                               && p.type != "empty";
        const std::string* extra = nullptr;
        if (patchExtra)
        {
            const auto it = patchExtra->find(p.name);
            if (it != patchExtra->end()) extra = &it->second;
        }
        bool wroteFan = false;
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (fanEntries && coupled && d->type == "fan")
            {
                const auto it = fanEntries->find(p.name);
                if (it != fanEntries->end())
                {
                    // the owner side carries the jump; the neighbour's entry has none (fixedJumpFvPatchField.C:254-263)
                    writeFanPatchEntry(out, p.name, *d, !it->second.second.empty(), it->second.first, it->second.second);
                    wroteFan = true;
                }
            }
            // ...and the other jump cyclics DeviceSimpleSolver carries the same way (fanPatchValues hands them in too)
            const bool otherJump = d->type == "fixedJump" || d->type == "uniformJump" || d->type == "porousBafflePressure"
                                || d->type == "fixedJumpAMI" || d->type == "uniformJumpAMI";
            if (fanEntries && coupled && otherJump)
            {
                const auto it = fanEntries->find(p.name);
                if (it != fanEntries->end())
                {
                    writeJumpCyclicPatchEntry(out, p.name, *d, !it->second.second.empty(), it->second.first,
                                              it->second.second);
                    wroteFan = true;
                }
            }
        }
        // swirlFanVelocity on U (DeviceSimpleSolver::swirlPatchValues hands its value and the owner's jump in the same slot)
        if constexpr (std::is_same_v<T, vector>)
        {
            if (fanEntries && coupled && d->type == "swirlFanVelocity")
            {
                const auto it = fanEntries->find(p.name);
                if (it != fanEntries->end())
                {
                    writeSwirlFanPatchEntry(out, p.name, !it->second.second.empty(), it->second.first, it->second.second,
                                            extra);
                    wroteFan = true;
                }
            }
        }
        const std::vector<T>* coupledValue = nullptr;
        if (coupled && coupledValues)
        {
            const auto it = coupledValues->find(p.name);
            if (it != coupledValues->end() && it->second.size() == static_cast<std::size_t>(p.size) && p.size > 0)
            {
                coupledValue = &it->second;
            }
        }
        if (!wroteFan && coupledValue)
        {
            writePatchEntry(out, p.name, *d, coupledValue->data(), coupledValue->size(), extra);
        }
        else if (!wroteFan)
        {
            writePatchEntry(out, p.name, *d,
                            haveComputed ? &computedBoundary[bndOff] : nullptr,
                            haveComputed ? static_cast<std::size_t>(p.size) : 0, extra);
        }
        if (!coupled) bndOff += static_cast<std::size_t>(p.size);
    }
    out << "}\n\n\n// ************************************************************************* //\n";
    finishFoamFile(outPath, inMemory, buffer, file, t0);
}

// Write a surfaceScalarField (the face flux phi) in OpenFOAM structure, matching OF's own output: internalField = the
// internal-face flux, boundaryField per patch (`type calculated` + the face-flux value list, except `empty` patches
// which write only the type). phiBoundary is the FLAT boundary flux in patch order EXCLUDING cyclic/cyclicAMI patches
// (their flux lives on the interface, not in phiBnd) -- those coupled patches write just their constraint type (v1: no
// value). Loads in any OpenFOAM reader (paraFoam/postProcess) as the case's phi.
template <typename Patch>
inline void writeSurfaceField(
    const std::string& outPath,
    const std::vector<scalar>& phiInternal,   // nInternalFaces
    const std::vector<scalar>& phiBoundary,   // flat, patch order, EXCLUDING cyclic/cyclicAMI
    const std::vector<Patch>& patches,
    int precision = 16,
    // phi's dimensions differ by solver and OF writes the real ones: the incompressible solvers carry a
    // VOLUMETRIC flux [0 3 -1 0 0 0 0] (m3/s), the compressible ones a MASS flux [1 0 -1 0 0 0 0] (kg/s).
    // Defaulted to the volumetric form so the incompressible callers are unchanged. Getting this wrong
    // still loads, but every downstream tool that checks dimensions (postProcess, funkySetFields, a
    // restart into OF) then sees a field that claims to be something it is not.
    const std::string& dimensions = "[0 3 -1 0 0 0 0]",
    // Per-COUPLED-patch flux, keyed by patch name. cyclic/cyclicAMI/cyclicACMI faces are not in
    // phiBoundary at all (their flux lives on the interface object), so without this they were written
    // as a bare `type <patchType>;` with no value -- and a restart had nothing to resume from. OF writes
    // the values; see DeviceSimpleSolver::interfacePatchFlux for what the missing round-trip cost.
    // Absent/empty keeps the old value-less form, which is still right for a solver with no interface.
    const std::map<std::string, std::vector<scalar>>& coupledValues = {},
    // the header's `object`: phi, or an old time level of it (phi_0, written under backward)
    const std::string& objectName = "phi")
{
    // BRAE_RENUMBER: the internal faces in the case's order, the flux negated where the run holds a face the other way round
    std::vector<scalar> fileOrderScratch;
    const std::vector<scalar>& filePhi = facesToFileOrder(phiInternal, true, fileOrderScratch);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const bool inMemory = fieldWriteFormat().fast || fieldWriteFormat().binary;
    FoamFileBuffer buffer;
    std::ofstream file;
    std::ostream mem(&buffer);
    if (!inMemory)
    {
        file.open(outPath);
        if (!file) throw std::runtime_error("writeSurfaceField: cannot write " + outPath);
    }
    std::ostream& out = inMemory ? mem : static_cast<std::ostream&>(file);
    out << std::setprecision(precision);
    out << foamHeaderInFormat("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       surfaceScalarField;\n"
                              "    location    \"" + timeDirName(outPath) + "\";\n    object      " + objectName + ";\n}",
                              fieldWriteFormat().binary)
        << "\n\n";
    out << "dimensions      " << dimensions << ";\n\n";
    out << "internalField   nonuniform List<scalar>";
    writeFoamListEntry(out, filePhi.data(), filePhi.size());
    out << "\n";
    out << "boundaryField\n{\n";
    std::size_t off = 0;
    for (const auto& p : patches)
    {
        out << "    " << p.name << "\n    {\n";
        if (isCoupledInterfaceType(p.type))   // coupled: flux held on the interface, not in phiBoundary
        {
            out << "        type            " << p.type << ";\n";
            const auto cv = coupledValues.find(p.name);
            if (cv != coupledValues.end() && cv->second.size() == static_cast<std::size_t>(p.size))
            {
                out << "        value           nonuniform List<scalar>";
                writeFoamListEntry(out, cv->second.data(), cv->second.size());
            }
            out << "    }\n";
            continue;                                       // do NOT advance off (phiBoundary skips these)
        }
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (p.type == "empty")
            out << "        type            empty;\n";
        else
        {
            // A constraint patch (symmetry, symmetryPlane, wedge) keeps its type, with the flux as its value, as OpenFOAM
            // writes it: fvsPatchField::New stops on any other ("inconsistent patch and patchField types for patch type
            // symmetry and patchField type calculated", fvsPatchFieldNew.C:127). This wrote `calculated` on them, so
            // OpenFOAM could not restart from brae's simpleFoam, pimpleFoam or rhoSimpleFoam output on such a mesh
            // (validation/windAroundBuildingsBox's frontAndBack, 2026-11-19).
            out << "        type            " << (isConstraintPatchType(p.type) ? p.type : std::string("calculated"))
                << ";\n        value           nonuniform List<scalar>";
            writeFoamListEntry(out, phiBoundary.data() + off, n);
        }
        off += n;
        out << "    }\n";
    }
    out << "}\n\n\n// ************************************************************************* //\n";
    finishFoamFile(outPath, inMemory, buffer, file, t0);
}

// A surfaceVectorField -- a moving mesh's face velocity Uf -- as OpenFOAM writes it: the internal faces, then every patch with
// its values: a constraint or coupled patch keeps its type (fvsPatchField::New), every other is `calculated`, an `empty` one
// is bare. `boundary` holds one list per patch in patch order (an empty patch's list empty).
template <typename Patch>
inline void writeSurfaceVectorField(
    const std::string& outPath,
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const std::vector<Patch>& patches,
    int precision,
    const std::string& dimensions,
    const std::string& objectName)
{
    // BRAE_RENUMBER: the internal faces in the case's order; a face velocity keeps its sign on a flipped face
    std::vector<vector> fileOrderScratch;
    const std::vector<vector>& fileInternal = facesToFileOrder(internal, false, fileOrderScratch);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const bool inMemory = fieldWriteFormat().fast || fieldWriteFormat().binary;
    FoamFileBuffer buffer;
    std::ofstream file;
    std::ostream mem(&buffer);
    if (!inMemory)
    {
        file.open(outPath);
        if (!file) throw std::runtime_error("writeSurfaceVectorField: cannot write " + outPath);
    }
    std::ostream& out = inMemory ? mem : static_cast<std::ostream&>(file);
    out << std::setprecision(precision);
    out << foamHeaderInFormat("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       surfaceVectorField;\n"
                              "    location    \"" + timeDirName(outPath) + "\";\n    object      " + objectName + ";\n}",
                              fieldWriteFormat().binary)
        << "\n\n";
    out << "dimensions      " << dimensions << ";\n\n";
    out << "internalField   nonuniform List<vector>";
    writeFoamListEntry(out, fileInternal.data(), fileInternal.size());
    out << "\n";
    out << "boundaryField\n{\n";
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const auto& p = patches[pi];
        out << "    " << p.name << "\n    {\n";
        if (p.type == "empty")
        {
            out << "        type            empty;\n";
        }
        else
        {
            const bool kept = isCoupledInterfaceType(p.type) || isConstraintPatchType(p.type);
            out << "        type            " << (kept ? p.type : std::string("calculated")) << ";\n";
            const std::vector<vector>& v = pi < boundary.size() ? boundary[pi] : std::vector<vector>();
            if (v.size() == static_cast<std::size_t>(p.size))
            {
                out << "        value           nonuniform List<vector>";
                writeFoamListEntry(out, v.data(), v.size());
            }
        }
        out << "    }\n";
    }
    out << "}\n\n\n// ************************************************************************* //\n";
    finishFoamFile(outPath, inMemory, buffer, file, t0);
}

// Write a field's INTERNAL part alone, a DimensionedField: `volScalarField::Internal`, which is V0 (fvMesh::writeObject writes
// it once V00 has been asked for, fvMesh.C:1110-1114; fvMesh.C:306-325 reads it back). Its list is `value`, not
// `internalField`, and it has no boundaryField.
inline void writeInternalScalarFieldRaw(
    const std::string& outPath,
    const std::string& objectName,
    const std::string& dims,
    const std::vector<scalar>& values,
    int precision = 16)
{
    // BRAE_RENUMBER: the cells in the case's order
    std::vector<scalar> fileOrderScratch;
    const std::vector<scalar>& fileValues = cellsToFileOrder(values, fileOrderScratch);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const bool inMemory = fieldWriteFormat().fast || fieldWriteFormat().binary;
    FoamFileBuffer buffer;
    std::ofstream file;
    std::ostream mem(&buffer);
    if (!inMemory)
    {
        file.open(outPath);
        if (!file)
        {
            throw std::runtime_error("writeInternalScalarFieldRaw: cannot write " + outPath);
        }
    }
    std::ostream& out = inMemory ? mem : static_cast<std::ostream&>(file);
    out << std::setprecision(precision);
    out << foamHeaderInFormat(std::string("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       ")
                              + "volScalarField::Internal;\n    object      " + objectName + ";\n}", fieldWriteFormat().binary)
        << "\n\n";
    out << "dimensions      " << dims << ";\n\n";
    if (fieldWriteFormat().binary)
    {
        out << "value           nonuniform " << foamListType(scalar{});
        writeFoamBinaryList(out, fileValues.data(), fileValues.size());
        out << ";\n";
    }
    else
    {
        out << "value           nonuniform " << foamListType(scalar{}) << "\n" << fileValues.size() << "\n(\n";
        writeFoamValues(out, fileValues.data(), fileValues.size(), '\n');
        out << ")\n;\n";
    }
    out << "\n\n// ************************************************************************* //\n";
    finishFoamFile(outPath, inMemory, buffer, file, t0);
}

// Write a vol field with NO template (the CrankNicolson ddt0 fields, which have no 0/ prototype): a constructed OF header
// (class from T, the given object name + dimensions), the internalField, and a minimal boundaryField (constraint patches
// keep their type; every other patch is `calculated` with a zero uniform value). Loads in any OF reader; on a brae
// restart only the internalField is consumed (ddt0's boundary is unused by the pointwise recurrence).
template <typename T, typename Patch>
inline void writeVolFieldRaw(
    const std::string& outPath,
    const std::string& objectName,
    const std::string& dims,
    const std::vector<T>& values,
    const std::vector<Patch>& patches,
    int precision = 16,
    // Flat boundary values in patch order, EXCLUDING cyclic/cyclicAMI -- the same flattening
    // DeviceBoundary uses, so a solver buffer can be handed over unchanged. Empty -> echo the input.
    const std::vector<T>& computedBoundary = {})
{
    // BRAE_RENUMBER: the cells in the case's order
    std::vector<T> fileOrderScratch;
    const std::vector<T>& fileValues = cellsToFileOrder(values, fileOrderScratch);
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const bool inMemory = fieldWriteFormat().fast || fieldWriteFormat().binary;
    FoamFileBuffer buffer;
    std::ofstream file;
    std::ostream mem(&buffer);
    if (!inMemory)
    {
        file.open(outPath);
        if (!file) throw std::runtime_error("writeVolFieldRaw: cannot write " + outPath);
    }
    std::ostream& out = inMemory ? mem : static_cast<std::ostream&>(file);
    out << std::setprecision(precision);
    out << foamHeaderInFormat(std::string("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       ") + foamClassName(T{})
                              + ";\n    object      " + objectName + ";\n}", fieldWriteFormat().binary)
        << "\n\n";
    out << "dimensions      " << dims << ";\n\n";
    if (fieldWriteFormat().binary)
    {
        out << "internalField   nonuniform " << foamListType(T{});
        writeFoamBinaryList(out, fileValues.data(), fileValues.size());
        out << ";\n\n";
    }
    else
    {
        out << "internalField   nonuniform " << foamListType(T{}) << "\n" << fileValues.size() << "\n(\n";
        writeFoamValues(out, fileValues.data(), fileValues.size(), '\n');
        out << ")\n;\n\n";
    }
    out << "boundaryField\n{\n";
    // computedBoundary, when given, is the flat list in DeviceBoundary's order (every patch but cyclic/cyclicAMI): its values
    // are written on the calculated patches. It was ignored, so a field with real patch values (CrankNicolson's
    // ddtCorrDdt0(U), whose outlet values enter the correction's boundary flux) was written zero there and a restart from
    // brae's write was 0.37 from OpenFOAM's continuous run (pitzDaily, Arrhenius 5866005)
    std::size_t off = 0;
    for (const Patch& p : patches)
    {
        const bool coupled = isCoupledInterfaceType(p.type);
        const std::size_t n = static_cast<std::size_t>(p.size);
        out << "    " << p.name << "\n    {\n";
        if (isConstraintPatchType(p.type))
            out << "        type            " << p.type << ";\n";
        else if (!computedBoundary.empty() && !coupled && off + n <= computedBoundary.size())
        {
            out << "        type            calculated;\n        value           nonuniform " << foamListType(T{});
            writeFoamListEntry(out, computedBoundary.data() + off, n);
        }
        else
        {
            out << "        type            calculated;\n        value           uniform ";
            formatFoamValue(out, T{});
            out << ";\n";
        }
        if (!coupled)
            off += n;
        out << "    }\n";
    }
    if (!computedBoundary.empty() && off != computedBoundary.size())
        throw std::runtime_error("writeVolFieldRaw: " + objectName + " was handed " + std::to_string(computedBoundary.size()) +
                                 " boundary values for " + std::to_string(off) + " faces");
    out << "}\n\n\n// ************************************************************************* //\n";
    finishFoamFile(outPath, inMemory, buffer, file, t0);
}

} // namespace brae
