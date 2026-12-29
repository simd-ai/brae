// interFoam's time directories -- see inter_writer_cpp.cuh.
#include "inter_writer_cpp.cuh"
#include "inter_turbulence_cpp.cuh"
#include "inter_case_cpp.cuh"
#include "inter_amr_cpp.cuh"
#include "inter_waves_cpp.cuh"
#include "inter_fan_pressure_cpp.cuh"
#include "inter_uniform_fixed_value_cpp.cuh"
#include "displacement_laplacian_fv_motion_solver_cpp.cuh"
#include "dynamic_motion_solver_fv_mesh_cpp.cuh"
#include "sixdof_rigid_body_displacement_point_patch_cpp.cuh"
#include "foam_token_reader.cuh"
#include "function1_new.cuh"   // a dictionary jumpTable, written as its Function1 writes itself
#include "frozen_bc_guard.cuh"   // openFoamNeverReadsUseImplicit
#include "brae_notice.cuh"
#include "inter_phase_time.cuh"
#include <charconv>
#include <zlib.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace brae {
namespace cpu {
namespace interFoam {

namespace {

namespace fs = std::filesystem;

// OpenFOAM's double SMALL (doubleScalar.H)
constexpr scalar kSmall = 1.0e-15;
// Time::maxPrecision_ = 3 - log10(SMALL) (Time.C:83)
constexpr int kMaxTimePrecision = 18;
// UList::writeList's shortLen for a contiguous type (UListIO.C:80-135): ten entries or fewer on one line
constexpr std::size_t kShortList = 10;

std::string fmt(
    scalar v,
    int precision)
{
    std::ostringstream o;
    o.precision(precision);
    o << v;
    return o.str();
}

std::string fmt(
    const vector& v,
    int precision)
{
    return "(" + fmt(v.x, precision) + " " + fmt(v.y, precision) + " " + fmt(v.z, precision) + ")";
}

const char* listTypeName(scalar) { return "List<scalar>"; }
const char* listTypeName(const vector&) { return "List<vector>"; }

bool sameValue(
    scalar a,
    scalar b)
{
    return a == b;
}

bool sameValue(
    const vector& a,
    const vector& b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

// Ostream::writeKeyword: the indent, the keyword, and spaces to column 16 past the indent (at least one)
void keyword(
    std::ostringstream& os,
    int indent,
    const std::string& k)
{
    os << std::string(static_cast<std::size_t>(indent), ' ') << k;
    const int pad = std::max(1, 16 - static_cast<int>(k.size()));
    os << std::string(static_cast<std::size_t>(pad), ' ');
}

// A LONG LIST'S LINES ARE NOT FORMATTED WHERE THE FILE IS BUILT (2026-10-06). The numbers were formatted one
// ostringstream each on the solver's thread, inside the step: MEASURED on laminar/waves/waveMakerPiston (56,000
// cells, 16 MB of ASCII in 12 files), 386 ms a write, seven time steps' worth. While write() builds a time
// directory (`deferring` set), a list in the many-line form leaves a marker in the text and a COPY of its
// values here; flushJob renders the copies with the same `fmt` on another thread and puts the lines where the
// markers are. The copy is what makes that safe: the solver overwrites its fields in the next step.
struct DeferredList
{
    std::vector<scalar> scalars;
    std::vector<vector> vectors;
    // BRAE_CONTROL_WRITE_ALPHA_ALIASED: the caller's own list and no copy -- a gate's CONTROL, deliberately wrong
    const std::vector<scalar>* aliased = nullptr;
    bool isVector = false;
    int precision = 0;
    // `writeFormat binary`: the values' own bytes go where the marker is, not their text (binaryLists)
    bool binary = false;
};
struct DeferredLists
{
    std::vector<DeferredList> lists;
    const std::vector<scalar>* alias = nullptr;
};
thread_local DeferredLists* deferring = nullptr;
// `writeFormat binary`, for the write in hand: a nonuniform scalar or vector list is written as OpenFOAM's binary
// stream writes it -- UList::writeList's binary-and-contiguous branch (UListIO.C): a newline, the count, a
// newline, and the values' bytes between parentheses, at ANY length; an empty one is the count alone
// (UList::writeEntry). `uniform v` stays text (Field::writeEntry asks that first). MEASURED on OpenFOAM's own
// files (laminar/damBreak and waves/waveMakerFlap run with writeFormat binary): `internalField   nonuniform
// List<scalar> \n2268\n(<18144 bytes>);\n`, and polyMesh/points `\n113082\n(<bytes>)\n\n// ***`.
// The bytes always go through a marker (deferBytes), never into the text: flushJob finds markers by their two
// bytes, which a list's bytes can hold.
thread_local bool binaryLists = false;
// a marker is \x01, the list's index, \x02: bytes no formatter here writes
constexpr char kMarkerOpen = '\x01';
constexpr char kMarkerClose = '\x02';

// one line a value, as the many-line form has them: the values [from, to)
template <typename T>
void listLines(
    std::string& out,
    const std::vector<T>& values,
    std::size_t from,
    std::size_t to,
    int precision)
{
    for (std::size_t i = from; i < to; ++i)
    {
        out += fmt(values[i], precision);
        out += '\n';
    }
}

// the lines of `values` left for later: false when nothing is deferring, and the caller writes them itself
bool deferLines(
    std::ostringstream& os,
    const std::vector<scalar>& values,
    int precision)
{
    if (!deferring) return false;
    os << kMarkerOpen << deferring->lists.size() << kMarkerClose;
    DeferredList d;
    d.precision = precision;
    if (deferring->alias == &values)
    {
        d.aliased = &values;
    }
    else
    {
        d.scalars = values;
    }
    deferring->lists.push_back(std::move(d));
    return true;
}

bool deferLines(
    std::ostringstream& os,
    const std::vector<vector>& values,
    int precision)
{
    if (!deferring) return false;
    os << kMarkerOpen << deferring->lists.size() << kMarkerClose;
    DeferredList d;
    d.precision = precision;
    d.isVector = true;
    d.vectors = values;
    deferring->lists.push_back(std::move(d));
    return true;
}

// a list's BYTES left for flushJob to put in place (binaryLists): the copy deferLines makes, marked binary
template <typename T>
void deferBytes(
    std::ostringstream& os,
    const std::vector<T>& values)
{
    if (!deferLines(os, values, 0))
    {
        throw std::runtime_error("brae interFoam writer: a binary list was built with nothing deferring; its "
                                 "bytes cannot go into a file's text");
    }
    deferring->lists.back().binary = true;
}

// Field::writeEntry (Field.C:727-748): `uniform v` when every entry compares equal (UList::uniform, which
// needs at least one), else `nonuniform List<T> ` and the list -- one line of ten or fewer, else the count,
// the values one per line at column zero, and the closing parenthesis on its own line before the `;`.
template <typename T>
void listEntry(
    std::ostringstream& os,
    int indent,
    const std::string& k,
    const std::vector<T>& values,
    int precision)
{
    keyword(os, indent, k);
    bool uniform = !values.empty();
    for (std::size_t i = 1; uniform && i < values.size(); ++i)
    {
        uniform = sameValue(values[i], values[0]);
    }
    if (uniform)
    {
        os << "uniform " << fmt(values[0], precision) << ";\n";
        return;
    }
    os << "nonuniform " << listTypeName(T{}) << " ";
    if (binaryLists)
    {
        if (values.empty())
        {
            os << "0;\n";
            return;
        }
        os << "\n" << values.size() << "\n(";
        deferBytes(os, values);
        os << ");\n";
        return;
    }
    if (values.size() <= kShortList)
    {
        os << values.size() << "(";
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            if (i > 0)
            {
                os << " ";
            }
            os << fmt(values[i], precision);
        }
        os << ");\n";
        return;
    }
    os << "\n" << values.size() << "\n(\n";
    if (!deferLines(os, values, precision))
    {
        for (const T& v : values)
        {
            os << fmt(v, precision) << "\n";
        }
    }
    os << ")\n;\n";
}

// A bare vectorField's list (polyMesh/points, points0): the count and the values one a line between
// parentheses on lines of their own, or -- binaryLists -- the values' bytes between the parentheses with no
// line of their own (UList::writeList's two branches). The caller writes the file's end after it.
void bareVectorList(
    std::ostringstream& os,
    const std::vector<vector>& values,
    int precision)
{
    if (binaryLists && !values.empty())
    {
        os << values.size() << "\n(";
        deferBytes(os, values);
        os << ")";
        return;
    }
    os << values.size() << "\n(\n";
    if (!deferLines(os, values, precision))
    {
        for (const vector& x : values)
        {
            os << fmt(x, precision) << "\n";
        }
    }
    os << ")\n";
}

void wordEntry(
    std::ostringstream& os,
    int indent,
    const std::string& k,
    const std::string& w)
{
    keyword(os, indent, k);
    os << w << ";\n";
}

void scalarEntry(
    std::ostringstream& os,
    int indent,
    const std::string& k,
    scalar v,
    int precision)
{
    keyword(os, indent, k);
    os << fmt(v, precision) << ";\n";
}

// the patch types OpenFOAM treats as constraints: a patch of one of these takes its field entry from the
// mesh (fvPatchFieldNew.C), so a field file need not name it
bool isConstraintType(const std::string& t)
{
    return t == "empty" || t == "wedge" || t == "symmetryPlane" || t == "symmetry" || t == "cyclic"
        || t == "cyclicAMI" || t == "cyclicACMI" || t == "cyclicPeriodicAMI" || t == "cyclicSlip"
        || t == "processor" || t == "processorCyclic" || t == "nonuniformTransformCyclic";
}

// the field type that constraint selection gives a mesh patch: its fvPatch's type() (fvPatchFieldNew.C), which for a
// cyclicPeriodicAMI is cyclicAMIFvPatch's, `cyclicAMI` (cyclicAMIFvPatch.C:41-48 selects that class for it)
std::string constraintFieldType(const std::string& t)
{
    return (t == "cyclicPeriodicAMI") ? std::string("cyclicAMI") : t;
}

// a cyclicAMIFvPatch: a cyclicAMI or a cyclicPeriodicAMI mesh patch (cyclicAMIFvPatch.C:41-48)
bool isCyclicAMIFv(const std::string& t)
{
    return t == "cyclicAMI" || t == "cyclicPeriodicAMI";
}

const std::vector<std::string>* leaf(
    const FoamDict& d,
    const std::string& k)
{
    return d.find(k);
}

std::string leafWord(
    const FoamDict& d,
    const std::string& k,
    const std::string& dflt)
{
    const std::vector<std::string>* v = leaf(d, k);
    return (v && !v->empty()) ? (*v)[0] : dflt;
}

bool leafScalar(
    const FoamDict& d,
    const std::string& k,
    scalar& out)
{
    const std::vector<std::string>* v = leaf(d, k);
    if (!v || v->size() != 1)
    {
        return false;
    }
    char* end = nullptr;
    out = static_cast<scalar>(std::strtod((*v)[0].c_str(), &end));
    return end && *end == '\0';
}

bool leafBool(
    const FoamDict& d,
    const std::string& k)
{
    // as the reader took it, through Switch (bool.C:53-57)
    const std::string w = leafWord(d, k, "false");
    if (FoamDict::switchWordsByHand()) return w == "true" || w == "on" || w == "yes" || w == "y" || w == "t";
    return FoamDict::switchAt(w, k, d.leafQuoted(leaf(d, k)), d.leafSign(leaf(d, k)));
}

// `uniform (x y z)` as the tokenizer leaves it -- `(`, three values, `)` or `(x`, `y`, `z)` depending on
// spacing -- joined and re-read here rather than guessed at
bool uniformVector(
    const std::vector<std::string>& toks,
    vector& out)
{
    if (toks.empty() || toks[0] != "uniform")
    {
        return false;
    }
    std::string joined;
    for (std::size_t i = 1; i < toks.size(); ++i)
    {
        joined += toks[i] + " ";
    }
    for (char& c : joined)
    {
        if (c == '(' || c == ')')
        {
            c = ' ';
        }
    }
    std::istringstream in(joined);
    double x = 0, y = 0, z = 0;
    if (!(in >> x >> y >> z))
    {
        return false;
    }
    std::string rest;
    if (in >> rest)
    {
        return false;
    }
    out = vector{static_cast<scalar>(x), static_cast<scalar>(y), static_cast<scalar>(z)};
    return true;
}

// a plain `(x y z)` -- a point read by lookup, as rotatingWallVelocity's origin and axis are -- through
// uniformVector's joining of however the tokenizer split it
bool plainVector(
    const std::vector<std::string>& toks,
    vector& out)
{
    std::vector<std::string> u{"uniform"};
    u.insert(
        u.end(),
        toks.begin(),
        toks.end());
    return uniformVector(
        u,
        out);
}

// A constant Function1 or PatchFunction1 as the template spells it: `constant v`, a bare v, and for a
// PatchFunction1 also `uniform v` (Function1New.C:83-98, PatchFunction1New.C:73-96). False for any other
// form -- a table, a coded function, a sub-dictionary -- which is refused, not echoed.
bool constantFunction1(
    const std::vector<std::string>& toks,
    bool allowUniform,
    scalar& out)
{
    std::size_t first = 0;
    if (!toks.empty() && (toks[0] == "constant" || (allowUniform && toks[0] == "uniform")))
    {
        first = 1;
    }
    if (toks.size() != first + 1)
    {
        return false;
    }
    char* end = nullptr;
    out = static_cast<scalar>(std::strtod(toks[first].c_str(), &end));
    return end && end != toks[first].c_str() && *end == '\0';
}

bool constantFunction1(
    const std::vector<std::string>& toks,
    bool allowUniform,
    vector& out)
{
    std::size_t first = 0;
    if (!toks.empty() && (toks[0] == "constant" || (allowUniform && toks[0] == "uniform")))
    {
        first = 1;
    }
    std::vector<std::string> asUniform{"uniform"};
    asUniform.insert(
        asUniform.end(),
        toks.begin() + static_cast<std::ptrdiff_t>(first),
        toks.end());
    return uniformVector(
        asUniform,
        out);
}

// PatchFunction1::writeData (PatchFunction1.C:180-187) writes coordinateScaling's entries first, read from
// the dictionary the function was built from -- the patch dictionary, or `<key>Coeffs` for the `constant`
// word form (PatchFunction1New.C:138-145, coordinateScaling.C:40-62). brae neither applies nor writes it.
bool hasCoordinateScaling(
    const FoamDict& d,
    const std::string& k)
{
    if (d.subDict(k + "Coeffs"))
    {
        return true;
    }
    for (const char* s : {"coordinateSystem", "scale1", "scale2", "scale3"})
    {
        if (d.find(s) || d.subDict(s))
        {
            return true;
        }
    }
    return false;
}

// OpenFOAM's Switch as a bool entry is read (Switch.C:233-236): its words, and a label 0/1 -- which is how
// a bool is WRITTEN (bool.C:60-66). -1 for anything else.
int ofSwitchToken(const std::string& w);

// `useImplicit` as fvPatchFieldBase::readDict reads it (readIfPresent<bool>, fvPatchFieldBase.C:109): any
// Switch spelling, `1` and `any` included. An unreadable one counts as set -- OpenFOAM would stop on it.
bool setsUseImplicit(const FoamDict& pd)
{
    return pd.find("useImplicit") && ofSwitchToken(leafWord(pd, "useImplicit", "false")) != 0;
}

int ofSwitchToken(const std::string& w)
{
    if (w == "true" || w == "on" || w == "yes" || w == "y" || w == "t" || w == "1" || w == "any")
    {
        return 1;
    }
    if (w == "false" || w == "off" || w == "no" || w == "n" || w == "f" || w == "0" || w == "none")
    {
        return 0;
    }
    return -1;
}

// One token of a dictionary OpenFOAM writes back as it holds it (ISstream.C:712-790): a label as its
// parsed value (`007` comes back `7`, `-0` as `0`), any other number as a scalar at writePrecision (`3.0`
// comes back `3`, `0.05` as 0.050000000000000003, a label too big for int32 as a scalar), a word
// unchanged. A leading `+` does not start a number there, so `+1` stays the word `+1`.
std::string dictToken(
    const std::string& t,
    int precision)
{
    if (t.empty() || t[0] == '+')
    {
        return t;
    }
    static const std::regex label("^-?[0-9]+$");
    if (std::regex_match(t, label))
    {
        // int32IO.C:42-58: strtoimax base 10, then the int32 range
        errno = 0;
        const long long v = std::strtoll(t.c_str(), nullptr, 10);
        if (errno == 0
            && v >= std::numeric_limits<int32_t>::min()
            && v <= std::numeric_limits<int32_t>::max())
        {
            return std::to_string(v);
        }
    }
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end && end != t.c_str() && *end == '\0')
    {
        // readScalar rounds |x| <= VSMALL to zero on the re-read (ISstream.C:782, Scalar.C:104-110)
        if (v >= -1.0e-300 && v <= 1.0e-300)
        {
            return "0";
        }
        return fmt(static_cast<scalar>(v), precision);
    }
    return t;
}

// Whether a dictionary token re-emits through dictToken as OpenFOAM re-emits it. ISstream makes each of
// `[ ] , : = + * /` a punctuation token of its own (ISstream.C:577-594) where brae's tokenizer keeps it in
// the word; `<` opens a compound (`List<scalar> N(...)`, ISstream.C:806-809); and strtod reads `0x10`,
// `inf`, `nan` and `infinity` as numbers ISstream does not.
bool echoableToken(const std::string& t)
{
    if (t.find_first_of("[],:=+*/<>") != std::string::npos)
    {
        return false;
    }
    static const std::regex notNumber("^-?(0[xX]|[iI][nN][fF]|[nN][aA][nN])");
    return !std::regex_search(t, notNumber);
}

// A coupled patch's value after a field expression. Every GeometricField function ends in
// correctLocalBoundaryConditions() (GeometricFieldFunctionsM.C:50, localConsistency 1 by default), and a
// coupled patch's evaluateLocal IS its evaluate (coupledFvPatchField.H:198-205): w*f_P + (1 - w)*f_N of the
// RESULT's cells. So `1.0/UEqn.A()` and `p_rgh + rho*gh` on a cyclicAMI are that, and not the arithmetic of
// their operands' patch values -- MEASURED on RAS/mixerVesselAMI: the reciprocal of A's patch value put rAU
// 1.6e-02 off OpenFOAM's on the AMI pair, and p_rgh_b + rho_b*gh_b put p 6.9e-05 off (13.5 Pa).
std::vector<scalar> coupledLocalValue(
    const FvPatch& p,
    const std::vector<scalar>& cells)
{
    CoupledCyclicPatchField<scalar> local(p);
    local.evaluate(cells);
    return local.value();
}

// UList::writeList for a label list (UListIO.C:82-178), the rule every labelList file goes by: more than one
// entry, all equal, as `N{v}`; ten or fewer on one line, `N(a b c)`; otherwise a newline, the count, and one
// entry per line between parentheses on lines of their own, ending in a newline.
// A label's decimal text appended: the digits operator<< writes, without a stream. THE REFINING MESH'S FILES
// WERE BUILT THROUGH A STREAM A LIST -- a std::ostringstream for every face of `faces` -- inside the step,
// where the long lists of numbers are only copied: MEASURED 2026-10-07 on damBreakWithObstacle as shipped
// (32,256 cells at the start, a write every ten steps), `write: the files built` 127 ms a write, more than the
// 90 ms the background job then spends formatting every number of the directory.
inline void appendLabel(
    std::string& out,
    label x)
{
    char digits[24];
    const std::to_chars_result r = std::to_chars(digits, digits + sizeof(digits), x);
    out.append(digits, r.ptr);
}

void appendLabelList(
    std::string& out,
    const label* v,
    std::size_t n)
{
    bool uniform = n > 1;
    for (std::size_t i = 1; uniform && i < n; ++i)
    {
        uniform = v[i] == v[0];
    }
    if (uniform)
    {
        appendLabel(out, static_cast<label>(n));
        out += '{';
        appendLabel(out, v[0]);
        out += '}';
        return;
    }
    if (n <= kShortList)
    {
        appendLabel(out, static_cast<label>(n));
        out += '(';
        for (std::size_t i = 0; i < n; ++i)
        {
            if (i)
            {
                out += ' ';
            }
            appendLabel(out, v[i]);
        }
        out += ')';
        return;
    }
    out += '\n';
    appendLabel(out, static_cast<label>(n));
    out += "\n(";
    for (std::size_t i = 0; i < n; ++i)
    {
        out += '\n';
        appendLabel(out, v[i]);
    }
    out += "\n)\n";
}

std::string labelListText(const std::vector<label>& v)
{
    std::string out;
    out.reserve(12*v.size() + 32);
    appendLabelList(out, v.data(), v.size());
    return out;
}

// ...and a list of elements that are not contiguous (a face, a splitCell8): one line only when it holds at
// most one, otherwise the multi-line form, each element as its own text
std::string compoundListText(const std::vector<std::string>& elements)
{
    std::ostringstream os;
    if (elements.size() <= 1)
    {
        os << elements.size() << "(";
        for (const std::string& e : elements)
        {
            os << e;
        }
        os << ")";
        return os.str();
    }
    os << "\n" << elements.size() << "\n(";
    for (const std::string& e : elements)
    {
        os << "\n" << e;
    }
    os << "\n)\n";
    return os.str();
}

// A scalar list as a dictionary entry holds it: dict.add streams UList::writeList's form into a primitive
// entry, re-read as tokens (primitiveEntryTemplates.C:36-46) and written back joined by single spaces
// (primitiveEntryIO.C:280-314). So `N ( a b )` on one line at any length, `0 ( )` when empty, and -- for
// more than one entry, all equal -- `N { v }` (UListIO.C:119-123), measured on floatingObject's body at
// rest. Each number is a token re-emitted, so dictToken. BRAE_CONTROL_RBSTATE_PAREN=1 writes the uniform
// list in the paren form instead, for the write gate's control.
std::string dictScalarList(
    const std::vector<scalar>& v,
    int precision)
{
    bool uniform = v.size() > 1;
    for (std::size_t i = 1; uniform && i < v.size(); ++i)
    {
        uniform = v[i] == v[0];
    }
    if (uniform && std::getenv("BRAE_CONTROL_RBSTATE_PAREN") != nullptr)
    {
        uniform = false;
    }
    std::string out = std::to_string(v.size());
    if (uniform)
    {
        return out + " { " + dictToken(fmt(v[0], precision), precision) + " }";
    }
    out += " (";
    for (const scalar x : v)
    {
        out += " " + dictToken(fmt(x, precision), precision);
    }
    return out + " )";
}

// The patch's entry in the template's boundaryField, matched as the reader and writeVolField match it:
// the exact name first, then a group or a regex, the LAST matching entry winning.
const FoamDict* patchDict(
    const FoamDict& boundary,
    const FvPatch& p)
{
    for (const auto& s : boundary.subs)
    {
        if (s.first == p.name)
        {
            return &s.second;
        }
    }
    const FoamDict* hit = nullptr;
    for (const auto& s : boundary.subs)
    {
        bool match = false;
        for (const std::string& g : p.inGroups)
        {
            if (s.first == g)
            {
                match = true;
            }
        }
        if (!match)
        {
            try
            {
                const std::regex re = compileFoamRegex(s.first);
                if (std::regex_match(p.name, re))
                {
                    match = true;
                }
                for (const std::string& g : p.inGroups)
                {
                    if (std::regex_match(g, re))
                    {
                        match = true;
                    }
                }
            }
            catch (const std::regex_error&)
            {
            }
        }
        if (match)
        {
            hit = &s.second;
        }
    }
    return hit;
}

[[noreturn]] void refuseWrite(
    const std::string& field,
    const FvPatch& p,
    const std::string& what)
{
    throw std::runtime_error(
        "brae interFoam writer: " + field + " on patch `" + p.name + "`: " + what
        + ". OpenFOAM writes it through the condition's own write(); brae writes only the ones it has "
          "transcribed (inter_writer_cpp.cu).");
}

// `<key> constant <value>;` -- Function1::writeData then Constant::writeData (Function1.C:163-166,
// Constant.C:116-122), or ConstantField::writeData for a PatchFunction1 (ConstantField.C:314-329): the
// `constant` word whichever of the accepted forms the file used.
template <typename T>
void constantFunction1Entry(
    std::ostringstream& os,
    const std::string& field,
    const FvPatch& p,
    const FoamDict& pd,
    const std::string& key,
    bool allowUniform,
    int precision)
{
    const std::vector<std::string>* toks = leaf(pd, key);
    T c{};
    if (!toks || !constantFunction1(*toks, allowUniform, c))
    {
        refuseWrite(field, p, "`" + key + "` is not a constant Function1; only `constant <value>` is written");
    }
    keyword(os, 8, key);
    os << "constant " << fmt(c, precision) << ";\n";
}

// An atmospheric wall function's z0 as its PatchFunction1 writes itself back, by the form the file used: a nonuniform list
// as Field::writeEntry (ConstantField.C:314-331; `uniform` when every face holds one value), a table of time as
// Table::writeData, `table;` with its points under z0Coeffs (Table.C:103-124), and the constant as before. faces is the
// patch object's per-face z0, table its Function1 when it is one
void atmZ0Entry(
    std::ostringstream& os,
    const std::string& field,
    const FvPatch& p,
    const FoamDict& pd,
    const std::vector<scalar>* faces,
    const Function1* table,
    int precision)
{
    const std::vector<std::string>* toks = leaf(pd, "z0");
    const std::string form = (toks && !toks->empty()) ? toks->front() : std::string();
    if (table)
    {
        const std::vector<std::pair<scalar, scalar>>& e = table->entries();
        keyword(os, 8, "z0");
        os << "table;\n";
        os << "        z0Coeffs\n        {\n";
        keyword(os, 12, "values");
        os << e.size() << "(";
        for (std::size_t i = 0; i < e.size(); ++i)
        {
            os << (i ? " (" : "(") << fmt(e[i].first, precision) << ' ' << fmt(e[i].second, precision) << ')';
        }
        os << ");\n        }\n";
        return;
    }
    if (form == "nonuniform")
    {
        if (!faces)
        {
            refuseWrite(field, p, "the patch object carries no z0");
        }
        listEntry(os, 8, "z0", *faces, precision);
        return;
    }
    if (hasCoordinateScaling(pd, "z0"))
    {
        refuseWrite(field, p, "its `z0` carries coordinate scaling or a Coeffs dictionary, not written");
    }
    constantFunction1Entry<scalar>(
        os,
        field,
        p,
        pd,
        "z0",
        true,
        precision);
}

// fvPatchField::write (fvPatchField.C:379-391) for a condition whose dictionary constructor runs
// fvPatchFieldBase::readDict (fvPatchFieldBase.C:106-110): the type, then `patchType` when the file set one.
// `useImplicit` would follow; brae does not honour it, so it is refused.
void baseEntries(
    std::ostringstream& os,
    const std::string& field,
    const FvPatch& p,
    const FoamDict& pd,
    const std::string& type)
{
    // ...but for a type whose constructor never reads it (openFoamNeverReadsUseImplicit, frozen_bc_guard.cuh): its flag
    // stays false, and fvPatchField::write writes no entry (fvPatchField.C:387-390)
    if (setsUseImplicit(pd) && !openFoamNeverReadsUseImplicit(type))
    {
        refuseWrite(field, p, "it sets `useImplicit`, which brae does not honour");
    }
    wordEntry(os, 8, "type", type);
    const std::string patchType = leafWord(pd, "patchType", "");
    if (!patchType.empty())
    {
        wordEntry(os, 8, "patchType", patchType);
    }
}

// atmBoundaryLayer::write (atmBoundaryLayer.C:270-301): initABL, kappa, Cmu, C1, C2, then flowDir, zDir,
// Uref, Zref (Function1s) and z0, d (PatchFunction1s), each through its own writeData. initABL is written as
// the constructor leaves it: false either way -- a `true` is cleared once the profile is set
// (atmBoundaryLayerInletVelocityFvPatchVectorField.C:71-79, and the same lines of K, Epsilon, Omega) -- and a
// bool is written as a label (bool.C:60-66). kappa, Cmu, C1 and C2 take the constructor's defaults
// (atmBoundaryLayer.C:64-70); only the `constant` form of the six functions is written.
void ablEntries(
    std::ostringstream& os,
    const std::string& field,
    const FvPatch& p,
    const FoamDict& pd,
    int precision)
{
    scalar kappa = 0.41;
    scalar Cmu = 0.09;
    scalar C1 = 0;
    scalar C2 = 1;
    const bool readable = (!leaf(pd, "kappa") || leafScalar(pd, "kappa", kappa))
                       && (!leaf(pd, "Cmu") || leafScalar(pd, "Cmu", Cmu))
                       && (!leaf(pd, "C1") || leafScalar(pd, "C1", C1))
                       && (!leaf(pd, "C2") || leafScalar(pd, "C2", C2));
    if (!readable)
    {
        refuseWrite(field, p, "one of kappa, Cmu, C1, C2 is not a plain number");
    }
    for (const char* k : {"z0", "d"})
    {
        if (hasCoordinateScaling(pd, k))
        {
            refuseWrite(field, p, std::string("its `") + k + "` carries coordinate scaling or a Coeffs dictionary, "
                                  "not written");
        }
    }
    keyword(os, 8, "initABL");
    os << "0;\n";
    scalarEntry(os, 8, "kappa", kappa, precision);
    scalarEntry(os, 8, "Cmu", Cmu, precision);
    scalarEntry(os, 8, "C1", C1, precision);
    scalarEntry(os, 8, "C2", C2, precision);
    constantFunction1Entry<vector>(
        os,
        field,
        p,
        pd,
        "flowDir",
        false,
        precision);
    constantFunction1Entry<vector>(
        os,
        field,
        p,
        pd,
        "zDir",
        false,
        precision);
    constantFunction1Entry<scalar>(
        os,
        field,
        p,
        pd,
        "Uref",
        false,
        precision);
    constantFunction1Entry<scalar>(
        os,
        field,
        p,
        pd,
        "Zref",
        false,
        precision);
    constantFunction1Entry<scalar>(
        os,
        field,
        p,
        pd,
        "z0",
        true,
        precision);
    constantFunction1Entry<scalar>(
        os,
        field,
        p,
        pd,
        "d",
        true,
        precision);
}

// wallFunctionBlenders::writeEntries (wallFunctionBlenders.C:88-96): the blending word always, `n` for
// binomial only. Both defaults belong to the condition, not to the blender (the constructors at
// epsilonWallFunctionFvPatchScalarField.C:413 STEPWISE/2, omegaWallFunctionFvPatchScalarField.C:405
// BINOMIAL/2, nutkWallFunctionFvPatchScalarField.C:216 STEPWISE/4): a shared `stepwise` default wrote
// `blending stepwise` for RAS/waterChannel's omega walls where OpenFOAM writes `binomial` and `n 2`.
void blendingEntries(
    std::ostringstream& os,
    const FoamDict& pd,
    const std::string& defaultBlending,
    scalar defaultN,
    int precision)
{
    const std::string b = leafWord(pd, "blending", defaultBlending);
    wordEntry(os, 8, "blending", b);
    if (b == "binomial")
    {
        scalar n = defaultN;
        leafScalar(pd, "n", n);
        scalarEntry(os, 8, "n", n, precision);
    }
}

// wallFunctionCoefficients::writeEntries (wallFunctionCoefficients.C:85-93): each only where it differs
void wallCoefficientEntries(
    std::ostringstream& os,
    const FoamDict& pd,
    int precision)
{
    const struct
    {
        const char* k;
        scalar dflt;
    } coeffs[] = {{"Cmu", 0.09}, {"kappa", 0.41}, {"E", 9.8}};
    for (const auto& c : coeffs)
    {
        scalar v = c.dflt;
        if (leafScalar(pd, c.k, v) && v != c.dflt)
        {
            scalarEntry(os, 8, c.k, v, precision);
        }
    }
}

// a sub-dictionary of a patch entry, nested as it was read, its leaves token for token
void echoSubDict(
    std::ostringstream& os,
    int indent,
    const std::string& name,
    const FoamDict& d)
{
    os << std::string(static_cast<std::size_t>(indent), ' ') << name << "\n"
       << std::string(static_cast<std::size_t>(indent), ' ') << "{\n";
    for (const auto& l : d.leaves)
    {
        std::string joined;
        for (const std::string& t : l.second)
        {
            joined += (joined.empty() ? "" : " ") + t;
        }
        wordEntry(os, indent + 4, l.first, joined);
    }
    for (const auto& sub : d.subs)
    {
        echoSubDict(os, indent + 4, sub.first, sub.second);
    }
    os << std::string(static_cast<std::size_t>(indent), ' ') << "}\n";
}

// the entries `keys` of a patch's start-file dictionary that it gives, token for token, then the PatchFunction1s and
// dictionaries `subs` in the form they were read: a sub-dictionary, or OpenFOAM's own write `<name> <type>;` with its
// `<name>Coeffs` (Function1Base's writeData)
void echoPatchEntries(
    std::ostringstream& os,
    const FoamDict& pd,
    const std::vector<const char*>& keys,
    const std::vector<const char*>& subs)
{
    for (const char* k : keys)
    {
        if (const std::vector<std::string>* v = leaf(pd, k))
        {
            std::string joined;
            for (const std::string& t : *v)
            {
                joined += (joined.empty() ? "" : " ") + t;
            }
            wordEntry(os, 8, k, joined);
        }
    }
    for (const char* k : subs)
    {
        if (const FoamDict* sd = pd.subDict(k))
        {
            echoSubDict(os, 8, k, *sd);
            continue;
        }
        if (const std::vector<std::string>* v = leaf(pd, k))
        {
            std::string joined;
            for (const std::string& t : *v)
            {
                joined += (joined.empty() ? "" : " ") + t;
            }
            wordEntry(os, 8, k, joined);
        }
        if (const FoamDict* c = pd.subDict(std::string(k) + "Coeffs"))
        {
            echoSubDict(os, 8, std::string(k) + "Coeffs", *c);
        }
    }
}

// One patch of a VOLUME field, through its condition's write(). `derived` is p: every non-constraint
// patch `calculated` with the given values, exactly as OpenFOAM writes a field it built itself.
template <typename T>
void volPatch(
    std::ostringstream& os,
    const std::string& field,
    const FvPatch& p,
    const FoamDict* pd,
    const fvPatchField<T>& bc,
    const std::vector<T>* derived,
    const std::vector<T>* stored,
    const std::vector<T>* storedGradient,
    int precision,
    const std::string& sourcePath)
{
    os << "    " << p.name << "\n    {\n";
    std::string type = pd ? leafWord(*pd, "type", "") : std::string();
    if (derived || type.empty())
    {
        type = isConstraintType(p.type) ? constraintFieldType(p.type)
                                        : (derived ? std::string("calculated") : std::string());
    }
    if (type.empty())
    {
        refuseWrite(field, p, "the start directory's field file has no entry for this patch");
    }
    // `stored`: an OLD-TIME level's values through this patch's own type -- the level is a copy of the
    // field, conditions and all (GeometricField.C:960-972), so only the values differ
    const std::vector<T>& value = derived ? *derived : (stored ? *stored : bc.value());
    // fvPatchField::write emits `patchType` and `useImplicit` for every condition whose dictionary
    // constructor runs fvPatchFieldBase::readDict (fvPatchField.C:383-390). The branches below that carry
    // them say so; everywhere else a file that sets one is refused rather than written without it.
    const bool writesPatchType = type == "slip" || type == "turbulentIntensityKineticEnergyInlet"
                              || type == "cyclicACMI" || type == "porousBafflePressure"
                              || type == "fixedJump" || type == "uniformJump" || type == "fan"
                              || type == "fixedJumpAMI" || type == "uniformJumpAMI" || type == "swirlFanVelocity"
                              || type == "permeableAlphaPressureInletOutletVelocity"
                              || type == "fixedGradient" || type == "mixed" || type == "freestream"
                              || type == "outletInlet" || type == "codedFixedValue" || type == "codedMixed"
                              || type == "exprFixedValue" || type == "exprMixed" || type == "fixedShearStress"
                              || type == "fluxCorrectedVelocity" || type == "pressureInletOutletParSlipVelocity"
                              || type == "pressurePIDControlInletVelocity" || type == "fixedMean"
                              || type == "fixedMeanOutletInlet" || type == "copiedFixedValue"
                              || type == "activeBaffleVelocity" || type == "activePressureForceBaffleVelocity";
    const bool writesUseImplicit = pd && setsUseImplicit(*pd) && !openFoamNeverReadsUseImplicit(type);
    if (pd && !derived && !writesPatchType && (leaf(*pd, "patchType") || writesUseImplicit))
    {
        refuseWrite(field, p, "it sets `patchType` or `useImplicit`, which this condition's branch does not write");
    }

    // fvPatchField::write (fvPatchField.C:379-391) and the overrides that add nothing: the type alone.
    // wedge/symmetryPlane/symmetry/zeroGradient have no write() of their own; empty and noSlip and cyclic
    // write the base's (emptyFvPatchField.C:127-131, noSlipFvPatchVectorField.C:90-93,
    // cyclicFvPatchField.C:244-247). cyclicSlip and nonuniformTransformCyclic are cyclicFvPatchField under
    // their own TypeName with nothing overridden (cyclicSlipFvPatchField.H, nonuniformTransformCyclicFvPatchField.H),
    // so cyclic's write under the file's own type name. fixedInternalValue is zeroGradient's with no write() of its own
    // (fixedInternalValueFvPatchField.H)
    if (type == "empty" || type == "wedge" || type == "symmetryPlane" || type == "symmetry"
     || type == "cyclic" || isCyclicAliasType(type) || type == "zeroGradient" || type == "noSlip"
     || type == "fixedInternalValue")
    {
        wordEntry(os, 8, "type", type);
    }
    // calculatedFvPatchField.C:212-216, fixedValueFvPatchField.C:154-158, kqRWallFunctionFvPatchField.C:
    // 103-107 (zeroGradient's write, then the value), movingWallVelocityFvPatchVectorField.C:150-154 (the
    // base's write and the value -- the Uwall its updateCoeffs assigned, :128-146). extrapolatedCalculated has no
    // write() of its own (extrapolatedCalculatedFvPatchField.H), so calculated's, under its own type name.
    else if (type == "calculated" || type == "extrapolatedCalculated" || type == "fixedValue"
          || type == "kqRWallFunction" || type == "movingWallVelocity")
    {
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "value", value, precision);
    }
    // inletOutletFvPatchField.C:131-137: [phi], inletValue (the refValue), value
    else if (type == "inletOutlet")
    {
        wordEntry(os, 8, "type", type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        listEntry(os, 8, "inletValue", bc.refValues(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // fixedFluxPressureFvPatchScalarField.C:167-171 over fixedGradientFvPatchField.C:237-241: the
    // gradient the last assembly SET (constrainPressure), then the value
    // ...and fixedFluxExtrapolatedPressure, which writes as its base (it overrides no write,
    // fixedFluxExtrapolatedPressureFvPatchScalarField.C)
    else if (type == "fixedFluxPressure" || type == "fixedFluxExtrapolatedPressure")
    {
        const std::vector<T>* grad = bc.refGradPtr();
        if (!grad)
        {
            refuseWrite(field, p, "a fixedFluxPressure patch object carries no gradient");
        }
        wordEntry(os, 8, "type", type);
        // BRAE_CONTROL_WRITE_CONSTRUCTION_GRADIENT=1 writes the gradient the dictionary constructor
        // leaves when the file has none (fixedFluxPressureFvPatchScalarField.C:57-61, Zero) -- the shared
        // writer's defect, echoing construction state for the gradient the solver set. The control
        // tests/interfoam_write_vs_openfoam.sh must go red on; never the default.
        const char* constructionGradient = std::getenv("BRAE_CONTROL_WRITE_CONSTRUCTION_GRADIENT");
        if (constructionGradient && std::string(constructionGradient) == "1")
        {
            listEntry(os, 8, "gradient", std::vector<T>(grad->size(), T{}), precision);
        }
        else
        {
            listEntry(os, 8, "gradient", *grad, precision);
        }
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "totalPressure")
    {
        // totalPressureFvPatchScalarField.C:238-248: [U], [phi], rho, psi, gamma always, p0, value
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "U");
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (UName != "U")
        {
            wordEntry(os, 8, "U", UName);
        }
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        wordEntry(os, 8, "rho", leafWord(*pd, "rho", "rho"));
        wordEntry(os, 8, "psi", leafWord(*pd, "psi", "none"));
        scalar gamma = 1;
        leafScalar(*pd, "gamma", gamma);
        scalarEntry(os, 8, "gamma", gamma, precision);
        // p0 as the patch object holds it (TotalPressurePatchField::refValues), which is the file's p0,
        // uniform or not
        listEntry(os, 8, "p0", bc.refValues(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "pressureInletOutletVelocity")
    {
        // pressureInletOutletVelocityFvPatchVectorField.C:187-200: [phi], [tangentialVelocity], value
        wordEntry(os, 8, "type", type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        if (const std::vector<std::string>* tv = leaf(*pd, "tangentialVelocity"))
        {
            vector t{0, 0, 0};
            if (!uniformVector(*tv, t))
            {
                refuseWrite(field, p, "tangentialVelocity is not `uniform (x y z)`; only that form is written");
            }
            keyword(os, 8, "tangentialVelocity");
            os << "uniform " << fmt(t, precision) << ";\n";
        }
        listEntry(os, 8, "value", value, precision);
    }
    // matchedFlowRateOutletVelocityFvPatchVectorField.C:238-251: inletPatch, and for a mass rate `volumetric false` and
    // [rho], then value
    else if (type == "matchedFlowRateOutletVelocity")
    {
        wordEntry(os, 8, "type", type);
        wordEntry(os, 8, "inletPatch", leafWord(*pd, "inletPatch", ""));
        const std::vector<std::string>* vol = leaf(*pd, "volumetric");
        if (vol && !vol->empty() && ofSwitchToken((*vol)[0]) == 0)
        {
            wordEntry(os, 8, "volumetric", "false");
            const std::string rhoName = leafWord(*pd, "rho", "rho");
            if (rhoName != "rho")
            {
                wordEntry(os, 8, "rho", rhoName);
            }
        }
        listEntry(os, 8, "value", value, precision);
    }
    // flowRateOutletVelocityFvPatchVectorField.C:225-235 as flowRateInletVelocity's below, its fallback density
    // rhoOutlet and no extrapolateProfile
    else if (type == "flowRateInletVelocity" || type == "flowRateOutletVelocity")
    {
        // flowRateInletVelocityFvPatchVectorField.C:241-255: the flow rate's Function1, then for a MASS
        // flow rate [rho] and [rhoInlet], then [extrapolateProfile], then value
        wordEntry(os, 8, "type", type);
        const bool volumetric = leaf(*pd, "volumetricFlowRate") != nullptr;
        const std::string key = volumetric ? "volumetricFlowRate" : "massFlowRate";
        const std::vector<std::string>* fr = leaf(*pd, key);
        if (!fr)
        {
            refuseWrite(field, p, type + " names neither volumetricFlowRate nor massFlowRate "
                                  "as a plain entry (a Function1 sub-dictionary is not written)");
        }
        // Function1::writeData then Constant::writeData: `<key> constant <value>;` -- the only Function1
        // written here; a table, a file or a coded one is refused rather than echoed
        std::string v;
        if (fr->size() == 2 && (*fr)[0] == "constant")
        {
            v = (*fr)[1];
        }
        else if (fr->size() == 1)
        {
            v = (*fr)[0];
        }
        else
        {
            refuseWrite(field, p, "the flow rate's Function1 is not `constant <value>`; only that is written");
        }
        char* end = nullptr;
        const scalar q = static_cast<scalar>(std::strtod(v.c_str(), &end));
        if (!end || *end != '\0')
        {
            refuseWrite(field, p, "the flow rate `" + v + "` is not a number");
        }
        keyword(os, 8, key);
        os << "constant " << fmt(q, precision) << ";\n";
        if (!volumetric)
        {
            const std::string rhoName = leafWord(*pd, "rho", "rho");
            if (rhoName != "rho")
            {
                wordEntry(os, 8, "rho", rhoName);
            }
            const std::string rhoKey = type == "flowRateOutletVelocity" ? "rhoOutlet" : "rhoInlet";
            scalar rhoInlet = 0;
            if (leafScalar(*pd, rhoKey, rhoInlet))
            {
                scalarEntry(os, 8, rhoKey, rhoInlet, precision);
            }
        }
        if (type == "flowRateInletVelocity" && leafBool(*pd, "extrapolateProfile"))
        {
            wordEntry(os, 8, "extrapolateProfile", "true");
        }
        listEntry(os, 8, "value", value, precision);
    }
    // atmEpsilonWallFunctionFvPatchScalarField.C:119-133 and :232-240, atmOmegaWallFunctionFvPatchScalarField.C:104-115
    // and :216-224: their own writeLocalEntries in place of the base's -- epsilon's lowReCorrection where true, z0 (a
    // PatchFunction1; the uniform one as `constant <v>`), the coefficients that differ -- then value; no blending, no beta1
    else if (type == "atmEpsilonWallFunction" || type == "atmOmegaWallFunction")
    {
        const std::vector<scalar>* z0 = bc.atmWallZ0();
        if (!z0)
        {
            refuseWrite(field, p, "it is not built as the atmospheric wall function its entry names");
        }
        wordEntry(os, 8, "type", type);
        // lowReCorrection where true, as a bool is written (writeEntryIfDifferent<bool>,
        // atmEpsilonWallFunctionFvPatchScalarField.C:124); it was refused here, so a case setting it could not write
        if (type == "atmEpsilonWallFunction" && leafBool(*pd, "lowReCorrection"))
        {
            wordEntry(os, 8, "lowReCorrection", "1");
        }
        atmZ0Entry(os, field, p, *pd, z0, bc.atmZ0Time(), precision);
        wallCoefficientEntries(os, *pd, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // kLowReWallFunctionFvPatchScalarField.C:36-46 and :200-208: Ceps2, Ck, Bk and C where they differ from 1.9, -0.416,
    // 8.366 and 11, the wall coefficients that differ, value -- the value the closure set at the last kEqn
    else if (type == "kLowReWallFunction")
    {
        const KLowReSpec* spec = bc.kLowReWall();
        if (!spec)
        {
            refuseWrite(field, p, "it is not built as kLowReWallFunction");
        }
        wordEntry(os, 8, "type", type);
        const struct
        {
            const char* k;
            scalar dflt;
            scalar v;
        } own[] = {{"Ceps2", 1.9, spec->Ceps2}, {"Ck", -0.416, spec->Ck}, {"Bk", 8.366, spec->Bk}, {"C", 11.0, spec->C}};
        for (const auto& c : own)
        {
            if (c.v != c.dflt)
            {
                scalarEntry(os, 8, c.k, c.v, precision);
            }
        }
        wallCoefficientEntries(os, *pd, precision);
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "epsilonWallFunction")
    {
        // epsilonWallFunctionFvPatchScalarField.C:351-360 and :665-673: blending, [lowReCorrection],
        // the coefficients that differ, value
        wordEntry(os, 8, "type", type);
        blendingEntries(
            os,
            *pd,
            "stepwise",
            scalar(2),
            precision);
        if (leafBool(*pd, "lowReCorrection"))
        {
            wordEntry(os, 8, "lowReCorrection", "true");
        }
        wallCoefficientEntries(os, *pd, precision);
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "omegaWallFunction")
    {
        // omegaWallFunctionFvPatchScalarField.C:346-355 and :655-663: blending, [beta1], coefficients,
        // value
        wordEntry(os, 8, "type", type);
        blendingEntries(
            os,
            *pd,
            "binomial",
            scalar(2),
            precision);
        scalar beta1 = 0.075;
        if (leafScalar(*pd, "beta1", beta1) && beta1 != scalar(0.075))
        {
            scalarEntry(os, 8, "beta1", beta1, precision);
        }
        wallCoefficientEntries(os, *pd, precision);
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "nutkWallFunction")
    {
        // nutkWallFunctionFvPatchScalarField.C:296-304: nutWallFunction's write -- the type, [U] and the
        // coefficients that differ (nutWallFunctionFvPatchScalarField.C:73-80, :188-195) -- then its own
        // blending, then the value. writeLocalEntries is not virtual, so the blending is written once
        // (OpenFOAM's own RAS/damBreak output shows it once).
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "");
        if (!UName.empty())
        {
            wordEntry(os, 8, "U", UName);
        }
        wallCoefficientEntries(os, *pd, precision);
        blendingEntries(
            os,
            *pd,
            "stepwise",
            scalar(4),
            precision);
        listEntry(os, 8, "value", value, precision);
    }
    // slip and its bases basicSymmetry and transform declare no write() (slipFvPatchField.H,
    // basicSymmetryFvPatchField.H, transformFvPatchField.H) for any Type: the base's, no value
    else if (type == "slip")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
    }
    // constantAlphaContactAngleFvPatchScalarField.C:113-121 over alphaContactAngleTwoPhaseFvPatchScalarField.C:
    // 154-161 over fixedGradientFvPatchField.C:237-241: type, gradient, limit, theta0, value. No
    // patchType: the dictionary constructor bypasses fixedGradient's (alphaContactAngleTwoPhase...C:70). The
    // gradient is the one correctContactAngle last set; an OLD-TIME level carries the one copied when the
    // level was created (GeometricField.C:949), later assignments being values only (fvPatchField.C:552-558).
    else if (type == "constantAlphaContactAngle")
    {
        const std::vector<T>* grad = stored ? storedGradient : bc.refGradPtr();
        if (!grad || grad->size() != value.size())
        {
            refuseWrite(field, p, stored ? "the old-time level's contact-angle gradient was not captured"
                                         : "the contact-angle patch object carries no gradient");
        }
        // alphaContactAngleTwoPhaseFvPatchScalarField.C:71: `limit` is mandatory
        const std::string limit = leafWord(*pd, "limit", "");
        if (limit != "none" && limit != "gradient" && limit != "zeroGradient" && limit != "alpha")
        {
            refuseWrite(field, p, "`limit` is missing or not one of none/gradient/zeroGradient/alpha");
        }
        // constantAlphaContactAngleFvPatchScalarField.C:57 reads it with get<scalar>
        scalar theta0 = 0;
        if (!leafScalar(*pd, "theta0", theta0))
        {
            refuseWrite(field, p, "`theta0` is missing or not a plain number");
        }
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "gradient", *grad, precision);
        wordEntry(os, 8, "limit", limit);
        scalarEntry(os, 8, "theta0", theta0, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // dynamicAlphaContactAngleFvPatchScalarField.C:149-157 and timeVaryingAlphaContactAngleFvPatchScalarField.C:131-142
    // over alphaContactAngleTwoPhaseFvPatchScalarField.C:154-161: type, gradient, limit, the class's scalars, value. The
    // gradient as the constant angle's
    else if (type == "dynamicAlphaContactAngle" || type == "timeVaryingAlphaContactAngle")
    {
        const std::vector<T>* grad = stored ? storedGradient : bc.refGradPtr();
        if (!grad || grad->size() != value.size())
        {
            refuseWrite(field, p, stored ? "the old-time level's contact-angle gradient was not captured"
                                         : "the contact-angle patch object carries no gradient");
        }
        const std::string limit = leafWord(*pd, "limit", "");
        if (limit != "none" && limit != "gradient" && limit != "zeroGradient" && limit != "alpha")
        {
            refuseWrite(field, p, "`limit` is missing or not one of none/gradient/zeroGradient/alpha");
        }
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "gradient", *grad, precision);
        wordEntry(os, 8, "limit", limit);
        if (const auto* da = dynamic_cast<const DynamicAlphaContactAnglePatchField*>(&bc))
        {
            scalarEntry(os, 8, "theta0", da->contactAngleTheta0(), precision);
            scalarEntry(os, 8, "uTheta", da->uTheta(), precision);
            scalarEntry(os, 8, "thetaA", da->thetaA(), precision);
            scalarEntry(os, 8, "thetaR", da->thetaR(), precision);
        }
        else if (const auto* ta = dynamic_cast<const TimeVaryingAlphaContactAnglePatchField*>(&bc))
        {
            scalarEntry(os, 8, "t0", ta->t0(), precision);
            scalarEntry(os, 8, "thetaT0", ta->contactAngleTheta0(), precision);
            scalarEntry(os, 8, "te", ta->te(), precision);
            scalarEntry(os, 8, "thetaTe", ta->thetaTe(), precision);
        }
        else
        {
            refuseWrite(field, p, "the patch object is not the moving contact angle");
        }
        listEntry(os, 8, "value", value, precision);
    }
    // variableHeightFlowRateFvPatchField.C:169-176: fvPatchField's write (the type), [phi], lowerBound,
    // upperBound, value -- not mixed's, so no refValue or valueFraction. Both bounds are read without a
    // default (.C:81-82) and never changed.
    else if (type == "variableHeightFlowRate")
    {
        scalar lowerBound = 0;
        scalar upperBound = 0;
        if (!leafScalar(*pd, "lowerBound", lowerBound) || !leafScalar(*pd, "upperBound", upperBound))
        {
            refuseWrite(field, p, "`lowerBound` or `upperBound` is not a plain number");
        }
        wordEntry(os, 8, "type", type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        scalarEntry(os, 8, "lowerBound", lowerBound, precision);
        scalarEntry(os, 8, "upperBound", upperBound, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // variableHeightFlowRateInletVelocityFvPatchVectorField.C:145-154: the type, the flow rate's Function1,
    // alpha, then the value updateCoeffs last stored (.C:131-141)
    else if (type == "variableHeightFlowRateInletVelocity")
    {
        const std::string alphaName = leafWord(*pd, "alpha", "");
        if (alphaName.empty())
        {
            refuseWrite(field, p, "it names no `alpha`");
        }
        wordEntry(os, 8, "type", type);
        constantFunction1Entry<scalar>(
            os,
            field,
            p,
            *pd,
            "flowRate",
            false,
            precision);
        wordEntry(os, 8, "alpha", alphaName);
        listEntry(os, 8, "value", value, precision);
    }
    // turbulentIntensityKineticEnergyInletFvPatchScalarField.C:149-159: fvPatchField's write (the type,
    // [patchType]; its constructor runs readDict at :79), intensity, [U], [phi], value -- NOT inletOutlet's,
    // so no inletValue: the refValue is rebuilt from U at every updateCoeffs (:142)
    else if (type == "turbulentIntensityKineticEnergyInlet")
    {
        scalar intensity = 0;
        if (!leafScalar(*pd, "intensity", intensity) || intensity != bc.turbulentInletCoefficient())
        {
            refuseWrite(field, p, "`intensity` is missing, not a number, or not the one the patch ran with");
        }
        // brae's reader takes no `U` entry, so the solve read `U` whatever the file says
        if (leafWord(*pd, "U", "U") != "U")
        {
            refuseWrite(field, p, "it names a U other than `U`, which brae does not honour");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        scalarEntry(os, 8, "intensity", intensity, precision);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // turbulentMixingLengthDissipationRateInletFvPatchScalarField.C:166-176: the type, then mixingLength,
    // phi and k ALWAYS, then value. Its constructor never runs readDict (:84-99), so no patchType. The frequency
    // inlet writes the same four (turbulentMixingLengthFrequencyInletFvPatchScalarField.C:155-165), and its
    // constructor (:73-92) does not run readDict either.
    else if (type == "turbulentMixingLengthDissipationRateInlet" || type == "turbulentMixingLengthFrequencyInlet")
    {
        scalar mixingLength = 0;
        if (!leafScalar(*pd, "mixingLength", mixingLength) || mixingLength != bc.turbulentInletCoefficient())
        {
            refuseWrite(field, p, "`mixingLength` is missing, not a number, or not the one the patch ran with");
        }
        // brae's reader takes no `k` entry, so the solve read `k` whatever the file says
        if (leafWord(*pd, "k", "k") != "k")
        {
            refuseWrite(field, p, "it names a k other than `k`, which brae does not honour");
        }
        wordEntry(os, 8, "type", type);
        scalarEntry(os, 8, "mixingLength", mixingLength, precision);
        wordEntry(os, 8, "phi", leafWord(*pd, "phi", "phi"));
        wordEntry(os, 8, "k", "k");
        listEntry(os, 8, "value", value, precision);
    }
    // cyclicACMIFvPatchField.C:974-983 and cyclicAMIFvPatchField.C:1010-1019: fvPatchField's write (type,
    // [patchType]), the stored coupled value -- coupledFvPatchField::evaluate's lerp, which only a coupled
    // patch object holds -- and `neighbourValue` only while patchNeighbourFieldPtr_ is set, which serially
    // is only a start file's (cyclicAMIFvPatchField.C:75-86), refused here
    else if (type == "cyclicACMI" || type == "cyclicAMI")
    {
        if (!derived && !stored && !bc.coupled())
        {
            refuseWrite(field, p, "the patch object is not coupled, so it holds no coupled value");
        }
        // pd is null for a field brae derives (p) or a file with no entry for the patch: the patch type's
        // own constraint field, type and value only
        if (pd && leaf(*pd, "neighbourValue"))
        {
            refuseWrite(field, p, "the start file carries `neighbourValue`, which OpenFOAM echoes until an "
                                  "assignment drops it (cyclicAMIFvPatchField.C:75-86, :1025-1066)");
        }
        if (pd)
        {
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
        }
        else
        {
            wordEntry(os, 8, "type", type);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // porousBafflePressureFvPatchField.C:200-209 over fixedJumpFvPatchField.C:243-271: type, patchType
    // (the file's, else interfaceFieldType() -- cyclic), the OWNER's jump, value, [phi], [rho], D, I,
    // length, uniformJump. relax/jump0/minJump are fixedJump state brae refuses at construction.
    // swirlFanVelocityFvPatchField::write (swirlFanVelocityFvPatchField.C:253-282): fixedJump's entries (type, patchType,
    // the OWNER's jump, value; fixedJumpFvPatchField.C:243-271), then on the owner side p, phi and rho where not their
    // defaults, origin, rpm, fanEff where not 1, and the radii (swirlFanWriteTail). The jump is the one the U hook last
    // formed (formInterSwirlJump), the value the evaluate that read it.
    else if (type == "swirlFanVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const SwirlFanSpec* spec = bc.swirlFanSpec();
            if (!spec || !bc.coupled())
            {
                refuseWrite(field, p, "the template names swirlFanVelocity but the patch object is not a coupled one");
            }
            wordEntry(os, 8, "type", type);
            wordEntry(os, 8, "patchType", leafWord(*pd, "patchType", "cyclic"));
            if (p.owner)
            {
                const std::vector<T>* jump = bc.coupledJump();
                if (!jump)
                {
                    refuseWrite(field, p, "the owner side's patch object carries no jump");
                }
                listEntry(os, 8, "jump", *jump, precision);
            }
            listEntry(os, 8, "value", value, precision);
            if (p.owner)
            {
                os << swirlFanWriteTail(*spec, precision);
            }
        }
        else
        {
            refuseWrite(field, p, "swirlFanVelocity is a vector condition");
        }
    }
    else if (type == "porousBafflePressure")
    {
        if (!bc.isPorousBafflePressure())
        {
            refuseWrite(field, p, "the template names porousBafflePressure but the patch object is not one");
        }
        if (setsUseImplicit(*pd) || leaf(*pd, "relax") || leaf(*pd, "minJump"))
        {
            refuseWrite(field, p, "useImplicit, relax or minJump is set; none is ported");
        }
        const int uniformJump = ofSwitchToken(leafWord(*pd, "uniformJump", "false"));
        scalar length = 0;
        if (uniformJump < 0 || !leafScalar(*pd, "length", length))
        {
            refuseWrite(field, p, "`uniformJump` is not a switch, or `length` is missing or not a number");
        }
        wordEntry(os, 8, "type", type);
        wordEntry(os, 8, "patchType", leafWord(*pd, "patchType", "cyclic"));
        if (p.owner)
        {
            const std::vector<T>* jump = bc.coupledJump();
            if (!jump)
            {
                refuseWrite(field, p, "the owner side's patch object carries no jump");
            }
            listEntry(os, 8, "jump", *jump, precision);
        }
        listEntry(os, 8, "value", value, precision);
        for (const char* k : {"phi", "rho"})
        {
            const std::string w = leafWord(*pd, k, k);
            if (w != k)
            {
                wordEntry(os, 8, k, w);
            }
        }
        constantFunction1Entry<scalar>(
            os,
            field,
            p,
            *pd,
            "D",
            false,
            precision);
        constantFunction1Entry<scalar>(
            os,
            field,
            p,
            *pd,
            "I",
            false,
            precision);
        scalarEntry(os, 8, "length", length, precision);
        // a bool is written as a label (bool.C:60-66)
        keyword(os, 8, "uniformJump");
        os << uniformJump << ";\n";
    }
    // fixedJumpFvPatchField.C:243-271: type, patchType (the file's, else cyclic), the OWNER's jump, value; uniformJump's
    // write adds the owner's jumpTable (uniformJumpFvPatchField.C:128-137), echoed token for token from the start file's
    // entry (it does not change in a run). relax/jump0/minJump are refused at construction. fixedJumpAMI and
    // uniformJumpAMI write the same entries over a cyclicAMI (fixedJumpAMIFvPatchField.C:163-175,
    // uniformJumpAMIFvPatchField.C:124-132), patchType cyclicAMI.
    else if (type == "fixedJump" || type == "uniformJump" || type == "fan" || type == "fixedJumpAMI"
             || type == "uniformJumpAMI")
    {
        const bool overAmi = type == "fixedJumpAMI" || type == "uniformJumpAMI";
        if (!(type == "fan" ? bc.fanCurve() != nullptr : bc.jumpSpec() != nullptr) || !bc.coupled())
        {
            refuseWrite(field, p, "the template names " + type + " but the patch object is not a coupled one");
        }
        // fixedJumpAMI and uniformJumpAMI never read useImplicit (openFoamNeverReadsUseImplicit): no entry to write
        if ((setsUseImplicit(*pd) && !openFoamNeverReadsUseImplicit(type)) || leaf(*pd, "relax") || leaf(*pd, "minJump"))
        {
            refuseWrite(field, p, "useImplicit, relax or minJump is set; none is ported");
        }
        wordEntry(os, 8, "type", type);
        wordEntry(os, 8, "patchType", leafWord(*pd, "patchType", overAmi ? "cyclicAMI" : "cyclic"));
        if (p.owner)
        {
            const std::vector<T>* jump = bc.coupledJump();
            if (!jump)
            {
                refuseWrite(field, p, "the owner side's patch object carries no jump");
            }
            listEntry(os, 8, "jump", *jump, precision);
        }
        listEntry(os, 8, "value", value, precision);
        // fanFvPatchField::write (fanFvPatchField.C:196-210): uniformJump's, then [phi], [rho], mode. The jumpTable token
        // for token, with the jumpTableCoeffs sub-dictionary OpenFOAM writes a table into (`jumpTable table;`)
        if ((type == "uniformJump" || type == "fan" || type == "uniformJumpAMI") && p.owner)
        {
            const std::vector<std::string>* toks = leaf(*pd, "jumpTable");
            if (!toks && pd->subDict("jumpTable"))
            {
                // a dictionary entry (`jumpTable { type tableFile; ... }`): written as Function1::writeData writes the
                // Function1 it builds, `jumpTable <type>;` and its jumpTableCoeffs (Function1Of::write)
                Function1Context ctx;
                ctx.who = "boundaryField/" + p.name + " in " + sourcePath + ": ";
                ctx.caseDir = std::filesystem::path(sourcePath).parent_path().parent_path().string();
                function1New<scalar>("jumpTable", *pd, ctx, true)
                    ->write(os, "jumpTable", "        ", [&](std::ostream& o, scalar v) { o << fmt(v, precision); });
            }
            else if (!toks)
            {
                refuseWrite(field, p, "its `jumpTable` is in no form this writer echoes");
            }
        }
        if ((type == "uniformJump" || type == "fan" || type == "uniformJumpAMI") && p.owner && leaf(*pd, "jumpTable"))
        {
            const std::vector<std::string>* toks = leaf(*pd, "jumpTable");
            std::string tokens;
            for (const std::string& t : *toks)
            {
                tokens += (tokens.empty() ? "" : " ") + t;
            }
            keyword(os, 8, "jumpTable");
            os << tokens << ";\n";
            for (const auto& sd : pd->subs)
            {
                if (sd.first != "jumpTableCoeffs")
                {
                    continue;
                }
                os << "        jumpTableCoeffs\n        {\n";
                for (const auto& l : sd.second.leaves)
                {
                    std::string ct;
                    for (const std::string& t : l.second)
                    {
                        ct += (ct.empty() ? "" : " ") + t;
                    }
                    os << "            " << l.first << " " << ct << ";\n";
                }
                os << "        }\n";
            }
        }
        if (type == "fan")
        {
            for (const char* k : {"phi", "rho"})
            {
                const std::string w = leafWord(*pd, k, k);
                if (w != k)
                {
                    wordEntry(os, 8, k, w);
                }
            }
            // the operating mode: the file's, else the older switches pick it (fanFvPatchField.C:83-107); in mode
            // nonDimensional rpm and dm follow, as read (fanFvPatchField.C:205-209, unit VTP)
            const FanCurve* fc = bc.fanCurve();
            const char* mode = fc->mode == FanCurve::Mode::UniformVelocity ? "uniformVelocity"
                             : fc->mode == FanCurve::Mode::VolFlowRate     ? "volumeFlowRate"
                             : fc->mode == FanCurve::Mode::NonDimensional  ? "nonDimensional"
                                                                            : "velocity";
            wordEntry(os, 8, "mode", mode);
            if (fc->mode == FanCurve::Mode::NonDimensional)
            {
                echoPatchEntries(os, *pd, {}, {"rpm", "dm"});
            }
        }
    }
    // prghPermeableAlphaTotalPressureFvPatchScalarField.C:262-278 over mixedFvPatchField.C:315-323: type,
    // refValue, refGradient, valueFraction, source, value, [phi], [rho], [U], [alpha], [alphaMin], p. Its
    // constructor is mixedFvPatchField(p, iF) (.C:65) without readDict, so no patchType. The coefficients
    // are the ones the last updateSnGrad SET (.C:215-226), stored.
    else if (type == "prghPermeableAlphaTotalPressure")
    {
        if (hasCoordinateScaling(*pd, "p"))
        {
            refuseWrite(field, p, "its `p` carries coordinate scaling or a pCoeffs dictionary, not written");
        }
        const std::vector<scalar>* fraction = bc.valueFractionPtr();
        scalar alphaMin = 1;
        if (!fraction || (leaf(*pd, "alphaMin") && !leafScalar(*pd, "alphaMin", alphaMin)))
        {
            refuseWrite(field, p, "the patch object carries no valueFraction, or `alphaMin` is not a number");
        }
        // the dictionary constructor's refGrad is 0 (.C:75) until the first updateSnGrad sets it (.C:217);
        // brae allocates refGrad_ only there, so a null pointer IS that 0 -- write() never stops
        // (the fatal at .C:252-257 is updateCoeffs')
        const std::vector<T> zeros(static_cast<std::size_t>(p.size), T{});
        const std::vector<T>* grad = bc.refGradPtr();
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "refValue", bc.refValues(), precision);
        listEntry(os, 8, "refGradient", grad ? *grad : zeros, precision);
        listEntry(os, 8, "valueFraction", *fraction, precision);
        // source_ is Zero in the (p, iF) constructor (mixedFvPatchField.C:93) and never assigned
        listEntry(os, 8, "source", zeros, precision);
        listEntry(os, 8, "value", value, precision);
        for (const char* k : {"phi", "rho", "U"})
        {
            const std::string w = leafWord(*pd, k, k);
            if (w != k)
            {
                wordEntry(os, 8, k, w);
            }
        }
        const std::string alphaName = leafWord(*pd, "alpha", "none");
        if (alphaName != "none")
        {
            wordEntry(os, 8, "alpha", alphaName);
        }
        if (alphaMin != scalar(1))
        {
            scalarEntry(os, 8, "alphaMin", alphaMin, precision);
        }
        constantFunction1Entry<scalar>(
            os,
            field,
            p,
            *pd,
            "p",
            true,
            precision);
    }
    // pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:180-190 over mixedFvPatchField.C:315-323:
    // type, [patchType] (its constructor runs readDict, .C:86), refValue, refGradient, valueFraction,
    // source, value, [phi], [rho], [alpha], [alphaMin]. refGrad and source are the constructor's Zero.
    else if (type == "permeableAlphaPressureInletOutletVelocity")
    {
        const std::vector<scalar>* fraction = bc.valueFractionPtr();
        scalar alphaMin = 1;
        if (!fraction || (leaf(*pd, "alphaMin") && !leafScalar(*pd, "alphaMin", alphaMin)))
        {
            refuseWrite(field, p, "the patch object carries no valueFraction, or `alphaMin` is not a number");
        }
        const std::vector<T> zeros(static_cast<std::size_t>(p.size), T{});
        const std::vector<T>* grad = bc.refGradPtr();
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        listEntry(os, 8, "refValue", bc.refValues(), precision);
        listEntry(os, 8, "refGradient", grad ? *grad : zeros, precision);
        listEntry(os, 8, "valueFraction", *fraction, precision);
        listEntry(os, 8, "source", zeros, precision);
        listEntry(os, 8, "value", value, precision);
        for (const char* k : {"phi", "rho"})
        {
            const std::string w = leafWord(*pd, k, k);
            if (w != k)
            {
                wordEntry(os, 8, k, w);
            }
        }
        const std::string alphaName = leafWord(*pd, "alpha", "none");
        if (alphaName != "none")
        {
            wordEntry(os, 8, "alpha", alphaName);
        }
        if (alphaMin != scalar(1))
        {
            scalarEntry(os, 8, "alphaMin", alphaMin, precision);
        }
    }
    // waveAlphaFvPatchScalarField.C:122-129 and waveVelocityFvPatchVectorField.C:122-129: the type, then
    // waveDictName -- read from `waveDict`, default waveProperties (waveModel.C:46, :68 of each) -- then
    // the value the model's last update stored
    else if (type == "waveAlpha" || type == "waveVelocity")
    {
        wordEntry(os, 8, "type", type);
        wordEntry(os, 8, "waveDictName", leafWord(*pd, "waveDict", leafWord(*pd, "waveDictName", "waveProperties")));
        listEntry(os, 8, "value", value, precision);
    }
    // uniformFixedValueFvPatchField.C:186-194: fvPatchField's write, the PatchFunction1's writeData --
    // ConstantField's `constant v` for `constant v`, `uniform v` and a bare v alike (ConstantField.C:
    // 314-329) -- then the value, which updateCoeffs sets to that constant (.C:180)
    // ...and over a time table, which interFoam claims on U (inter_uniform_fixed_value_cpp.cuh):
    // UniformValueField::writeData (UniformValueField.C:104-112) is the Function1's, Table.C:103-124 -- `uniformValue
    // table;` and a uniformValueCoeffs block holding `values` as a List writes it (outOfBounds and
    // interpolationScheme are at their defaults, so not written, TableBase.C:348-365) -- then the value the last
    // updateCoeffs set
    else if (type == "uniformFixedValue" && dynamic_cast<const UniformFixedValueTablePatchField*>(&bc))
    {
        const auto* tbl = dynamic_cast<const UniformFixedValueTablePatchField*>(&bc);
        // (the Coeffs block is the table's own here; only coordinate scaling, in the entry or in it, is refused)
        for (const FoamDict* sd : {pd, pd->subDict("uniformValueCoeffs")})
        {
            for (const char* k : {"coordinateSystem", "scale1", "scale2", "scale3"})
            {
                if (sd && (sd->find(k) || sd->subDict(k)))
                {
                    refuseWrite(field, p, "uniformValue carries coordinate scaling, not written");
                }
            }
        }
        wordEntry(os, 8, "type", type);
        wordEntry(os, 8, "uniformValue", "table");
        os << "        uniformValueCoeffs\n        {\n";
        keyword(os, 12, "values");
        os << "\n" << tbl->table().size() << "\n(\n";
        for (const std::pair<scalar, vector>& e : tbl->table())
        {
            os << "(" << fmt(e.first, precision) << " " << fmt(e.second, precision) << ")\n";
        }
        os << ")\n;\n";
        // TableBase::writeEntries (TableBase.C:348-365): outOfBounds and interpolationScheme where not the defaults
        if (tbl->tableKeys().bounding != TableBounding::clamp)
        {
            wordEntry(os, 12, "outOfBounds", tableBoundingName(tbl->tableKeys().bounding));
        }
        if (tbl->tableKeys().spline)
        {
            wordEntry(os, 12, "interpolationScheme", "spline");
        }
        os << "        }\n";
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "uniformFixedValue")
    {
        if (hasCoordinateScaling(*pd, "uniformValue"))
        {
            refuseWrite(field, p, "uniformValue carries coordinate scaling or a Coeffs dictionary, not written");
        }
        const std::vector<std::string>* uv = leaf(*pd, "uniformValue");
        T c{};
        if (!uv || !constantFunction1(*uv, true, c))
        {
            refuseWrite(field, p, "uniformValue is not a constant; only ConstantField's `constant v` is written");
        }
        // brae's reader keeps whichever of `uniformValue` and `value` comes last (foam_field_reader.cuh);
        // OpenFOAM's updateCoeffs sets the constant. A stored value off it is that substitution: refused.
        for (const T& v : value)
        {
            if (!sameValue(v, c))
            {
                refuseWrite(field, p, "the stored value is not uniformValue's constant, which OpenFOAM applies");
            }
        }
        wordEntry(os, 8, "type", type);
        keyword(os, 8, "uniformValue");
        os << "constant " << fmt(c, precision) << ";\n";
        listEntry(os, 8, "value", value, precision);
    }
    // rotatingWallVelocityFvPatchVectorField.C:141-148: type, origin, axis, omega (`constant v`), value
    else if (type == "rotatingWallVelocity")
    {
        vector origin{0, 0, 0};
        vector axis{0, 0, 0};
        const std::vector<std::string>* o = leaf(*pd, "origin");
        const std::vector<std::string>* a = leaf(*pd, "axis");
        if (!o || !plainVector(*o, origin) || !a || !plainVector(*a, axis))
        {
            refuseWrite(field, p, "origin or axis is not a plain `(x y z)`");
        }
        wordEntry(os, 8, "type", type);
        keyword(os, 8, "origin");
        os << fmt(origin, precision) << ";\n";
        keyword(os, 8, "axis");
        os << fmt(axis, precision) << ";\n";
        constantFunction1Entry<scalar>(
            os,
            field,
            p,
            *pd,
            "omega",
            false,
            precision);
        listEntry(os, 8, "value", value, precision);
    }
    // The pressure-driven velocity inlets. pressureInletVelocityFvPatchVectorField.C:142-148 (pressureInletUniformVelocity
    // writes through it): type, [phi], [rho], value. The directed pair add inletDirection before the value
    // (pressureDirectedInletVelocityFvPatchVectorField.C:171-180, pressureDirectedInletOutletVelocity...C:191-200);
    // pressureNormalInletOutletVelocity writes phi and rho always (...C:151-160). None writes its mixed state.
    else if (type == "pressureInletVelocity" || type == "pressureInletUniformVelocity"
          || type == "pressureDirectedInletVelocity" || type == "pressureDirectedInletOutletVelocity"
          || type == "pressureNormalInletOutletVelocity")
    {
        const auto* pf = dynamic_cast<const PressureFluxVelocityPatchField*>(&bc);
        if (!pf)
        {
            refuseWrite(field, p, "the patch object is not the pressure-driven velocity inlet");
        }
        wordEntry(os, 8, "type", type);
        const bool normalIO = type == "pressureNormalInletOutletVelocity";
        for (const char* k : {"phi", "rho"})
        {
            const std::string w = leafWord(*pd, k, k);
            if (normalIO || w != k)
            {
                wordEntry(os, 8, k, w);
            }
        }
        if (!pf->direction().empty())
        {
            listEntry(os, 8, "inletDirection", pf->direction(), precision);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // surfaceNormalFixedValue: type, refValue, [ramp] and NO value (surfaceNormalFixedValueFvPatchVectorField.C:172-180,
    // fvPatchField::write writes no value); uniformNormalFixedValue: type, uniformValue, [ramp], value
    // (uniformNormalFixedValueFvPatchVectorField.C:172-181). The per-face scalar as the patch object holds it; a
    // uniform one as `constant v`, the form PatchFunction1's Constant writes. A ramp is not transcribed.
    else if (type == "surfaceNormalFixedValue" || type == "uniformNormalFixedValue")
    {
        const auto* sn = dynamic_cast<const SurfaceNormalFixedValuePatchField*>(&bc);
        if (!sn)
        {
            refuseWrite(field, p, "the patch object is not the normal fixed-value condition");
        }
        if (pd->find("ramp"))
        {
            refuseWrite(field, p, "its `ramp` Function1 has no transcribed write");
        }
        wordEntry(os, 8, "type", type);
        const std::vector<scalar>& r = sn->normalRefValue();
        if (type == "surfaceNormalFixedValue")
        {
            listEntry(os, 8, "refValue", r, precision);
        }
        else
        {
            bool uniform = !r.empty();
            for (std::size_t i = 1; uniform && i < r.size(); ++i)
            {
                uniform = sameValue(r[i], r[0]);
            }
            if (uniform)
            {
                keyword(os, 8, "uniformValue");
                os << "constant " << fmt(r[0], precision) << ";\n";
            }
            else
            {
                listEntry(os, 8, "uniformValue", r, precision);
            }
            listEntry(os, 8, "value", value, precision);
        }
    }
    // The geometric velocity inlets: type, [phi], [rho] (swirlFlowRate's), origin, axis, the Function1s, value
    // (swirlInletVelocityFvPatchVectorField.C:154-163, cylindricalInletVelocityFvPatchVectorField.C:153-162,
    // swirlFlowRateInletVelocityFvPatchVectorField.C:201-214). origin and axis as the patch object holds them, which for
    // swirlFlowRate without them is the defaults its constructor formed, as OpenFOAM writes them.
    else if (type == "swirlInletVelocity" || type == "cylindricalInletVelocity" || type == "swirlFlowRateInletVelocity")
    {
        const auto* gi = dynamic_cast<const GeometricInletVelocityPatchField*>(&bc);
        if (!gi)
        {
            refuseWrite(field, p, "the patch object is not the geometric velocity inlet");
        }
        wordEntry(os, 8, "type", type);
        if (type == "swirlFlowRateInletVelocity")
        {
            for (const char* k : {"phi", "rho"})
            {
                const std::string w = leafWord(*pd, k, k);
                if (w != k)
                {
                    wordEntry(os, 8, k, w);
                }
            }
        }
        keyword(os, 8, "origin");
        os << fmt(gi->origin(), precision) << ";\n";
        keyword(os, 8, "axis");
        os << fmt(gi->axis(), precision) << ";\n";
        for (const auto& kv : gi->function1s())
        {
            const Function1& f = kv.second;
            // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
            if (const Function1Of<scalar>* g = f.generalForm())
            {
                g->write(os, kv.first, "        ", [&](std::ostream& o, scalar v) { o << fmt(v, precision); });
                continue;
            }
            keyword(os, 8, kv.first);
            const std::vector<std::pair<scalar, scalar>>& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
            if (!f.isPolynomial() && pts.size() == 1)
            {
                os << "constant " << fmt(pts.front().second, precision) << ";\n";
            }
            else
            {
                os << (f.isPolynomial() ? "polynomial (" : "table (");
                for (const auto& e : pts)
                {
                    os << '(' << fmt(e.first, precision) << ' ' << fmt(e.second, precision) << ')';
                }
                os << ");\n";
            }
        }
        listEntry(os, 8, "value", value, precision);
    }
    // outletPhaseMeanVelocityFvPatchVectorField.C:161-171: fvPatchField's write (the type), Umean, alpha,
    // value -- not mixed's. Both read without a default (.C:78-79) and never changed.
    else if (type == "outletPhaseMeanVelocity")
    {
        scalar Umean = 0;
        const std::string alphaName = leafWord(*pd, "alpha", "");
        if (!leafScalar(*pd, "Umean", Umean) || alphaName.empty())
        {
            refuseWrite(field, p, "`Umean` is not a plain number or `alpha` is missing");
        }
        wordEntry(os, 8, "type", type);
        scalarEntry(os, 8, "Umean", Umean, precision);
        wordEntry(os, 8, "alpha", alphaName);
        listEntry(os, 8, "value", value, precision);
    }
    // nutkRoughWallFunctionFvPatchScalarField.C:238-246: nutWallFunction's write -- type, [U], the
    // coefficients that differ -- then its own Cs and Ks (per-face fields, .C:130-137), then the value.
    // nutkWallFunction's write is skipped, so there is NO blending entry.
    else if (type == "nutkRoughWallFunction")
    {
        const std::vector<scalar>* Ks = bc.nutkRoughKs();
        const std::vector<scalar>* Cs = bc.nutkRoughCs();
        if (!Ks || !Cs)
        {
            refuseWrite(field, p, "the patch object carries no Ks or Cs");
        }
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "");
        if (!UName.empty())
        {
            wordEntry(os, 8, "U", UName);
        }
        wallCoefficientEntries(os, *pd, precision);
        listEntry(os, 8, "Cs", *Cs, precision);
        listEntry(os, 8, "Ks", *Ks, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // nutUWallFunction, nutLowReWallFunction, nutURoughWallFunction, atmNutWallFunction and atmNutUWallFunction:
    // nutWallFunction's write first -- type, [U], the coefficients that differ (nutWallFunctionFvPatchScalarField.C:
    // 73-80, :188-195) -- then each one's own entries, then the value:
    //   nutU: its blending, stepwise and n 4 by default (nutUWallFunctionFvPatchScalarField.C:216-222, :259, :331-339);
    //   nutLowRe: nothing of its own (nutLowReWallFunctionFvPatchScalarField.C:134-141);
    //   nutURough: the three roughness values always, maxIter and tolerance where they differ from 10 and 1e-4
    //   (nutURoughWallFunctionFvPatchScalarField.C:219-229, :339-347);
    //   atmNut: z0Min where it differs from SMALL, then z0 (atmNutWallFunctionFvPatchScalarField.C:115-126, :235-240);
    //   atmNutU: boundNut where it is not true, a bool written as a label, then z0
    //   (atmNutUWallFunctionFvPatchScalarField.C:102-113, :214-219). atmNut and atmNutU skip their base's write, so
    //   neither writes a blending entry;
    //   nutUSpalding: maxIter and tolerance where they differ from 10 and 0.01
    //   (nutUSpaldingWallFunctionFvPatchScalarField.C:199-206, :346-354);
    //   nutUBlended: n where it differs from 4 (nutUBlendedWallFunctionFvPatchScalarField.C:127-133, :228-236).
    // nutUTabulatedWallFunctionFvPatchScalarField.C:221-228: nutWallFunction's write -- type, [U], the coefficients that
    // differ (nutWallFunctionFvPatchScalarField.C:73-80, :188-195; writeLocalEntries is not virtual) -- then its own
    // uPlusTable (:89-95), then the value
    else if (type == "nutTabulatedWallFunction")
    {
        const std::string* table = bc.uPlusTableName();
        if (!table)
        {
            refuseWrite(field, p, "the patch object carries no uPlusTable");
        }
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "");
        if (!UName.empty())
        {
            wordEntry(os, 8, "U", UName);
        }
        wallCoefficientEntries(os, *pd, precision);
        wordEntry(os, 8, "uPlusTable", *table);
        listEntry(os, 8, "value", value, precision);
    }
    else if (type == "nutUWallFunction" || type == "nutLowReWallFunction" || type == "nutURoughWallFunction"
             || type == "atmNutWallFunction" || type == "atmNutUWallFunction" || type == "nutUSpaldingWallFunction"
             || type == "nutUBlendedWallFunction")
    {
        const NutWallLawSpec* law = bc.nutWallLaw();
        if (!law)
        {
            refuseWrite(field, p, "the patch object carries no wall-function law");
        }
        const bool atm = type == "atmNutWallFunction" || type == "atmNutUWallFunction";
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "");
        if (!UName.empty())
        {
            wordEntry(os, 8, "U", UName);
        }
        wallCoefficientEntries(os, *pd, precision);
        if (type == "nutUWallFunction")
        {
            blendingEntries(
                os,
                *pd,
                "stepwise",
                scalar(4),
                precision);
        }
        if (type == "nutURoughWallFunction")
        {
            scalarEntry(os, 8, "roughnessHeight", law->roughnessHeight, precision);
            scalarEntry(os, 8, "roughnessConstant", law->roughnessConstant, precision);
            scalarEntry(os, 8, "roughnessFactor", law->roughnessFactor, precision);
            if (law->maxIter != 10)
            {
                keyword(os, 8, "maxIter");
                os << law->maxIter << ";\n";
            }
            if (law->tolerance != scalar(0.0001))
            {
                scalarEntry(os, 8, "tolerance", law->tolerance, precision);
            }
        }
        if (type == "nutUSpaldingWallFunction")
        {
            if (law->maxIter != 10)
            {
                keyword(os, 8, "maxIter");
                os << law->maxIter << ";\n";
            }
            if (law->tolerance != scalar(0.01))
            {
                scalarEntry(os, 8, "tolerance", law->tolerance, precision);
            }
        }
        if (type == "nutUBlendedWallFunction" && law->blendN != scalar(4))
        {
            scalarEntry(os, 8, "n", law->blendN, precision);
        }
        if (type == "atmNutWallFunction" && law->z0Min != scalar(1.0e-15))
        {
            scalarEntry(os, 8, "z0Min", law->z0Min, precision);
        }
        if (type == "atmNutUWallFunction" && !law->boundNut)
        {
            keyword(os, 8, "boundNut");
            os << "0;\n";
        }
        if (atm)
        {
            atmZ0Entry(os, field, p, *pd, &law->z0, bc.atmZ0Time(), precision);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // atmNutkWallFunctionFvPatchScalarField.C:222-227: nutWallFunction's write -- type, [U], the coefficients that
    // differ (nutWallFunctionFvPatchScalarField.C:188-195) -- then its own writeLocalEntries (.C:108-119): boundNut
    // when it is not false (a bool written as a label, bool.C:60-66), z0 through its PatchFunction1's writeData --
    // then the value. nutkWallFunction's write is skipped, so there is NO blending entry.
    else if (type == "atmNutkWallFunction")
    {
        if (!bc.atmNutkZ0())
        {
            refuseWrite(field, p, "the patch object carries no z0");
        }
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "");
        if (!UName.empty())
        {
            wordEntry(os, 8, "U", UName);
        }
        wallCoefficientEntries(os, *pd, precision);
        if (bc.atmNutkBoundNut())
        {
            keyword(os, 8, "boundNut");
            os << "1;\n";
        }
        atmZ0Entry(os, field, p, *pd, bc.atmNutkZ0(), bc.atmZ0Time(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // fixedGradientFvPatchField.C:237-241: fvPatchField's write -- type, [patchType], the dictionary
    // constructor running readDict through fvPatchField's (fvPatchField.C:155) -- and the gradient. NO value:
    // OpenFOAM recomputes it from the gradient on a restart (fixedGradientFvPatchField.C dictionary
    // constructor, evaluate()).
    else if (type == "fixedGradient")
    {
        const std::vector<T>* grad = bc.refGradPtr();
        if (!grad)
        {
            refuseWrite(field, p, "a fixedGradient patch object carries no gradient");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        listEntry(os, 8, "gradient", *grad, precision);
    }
    // The coded and expression conditions: their parent's write, then their own entries as the start directory's file
    // holds them. codedFixedValueFvPatchField.C:315-321: fixedValue's (fvPatchField's type and [patchType], then the
    // value), `name` and codedBase::writeCodeDict's entries (codedBase.C:88-96); codedMixedFvPatchField.C:315-321:
    // mixed's (refValue, refGradient, valueFraction, source, value) and the same; exprFixedValueFvPatchField.C:227-233
    // and exprMixedFvPatchField.C:387-393: the parent's, then the expressions and the driver's `variables`
    // (patchExprFieldBase.C:144-154, fvExprDriverIO.C:223-224). The mixed state is the patch object's, as the last
    // update set it (inter_coded_bc_cpp.cuh): a restart's mixed constructor builds the patch from it
    // (mixedFvPatchField.C:113-137)
    else if (type == "codedFixedValue" || type == "codedMixed" || type == "exprFixedValue" || type == "exprMixed")
    {
        const bool mixed = type == "codedMixed" || type == "exprMixed";
        const bool codedType = type == "codedFixedValue" || type == "codedMixed";
        const CodedPatchDict* cd = nullptr;
        const std::vector<CodedPatchDict> dicts = readPatchDicts(sourcePath);
        for (const CodedPatchDict& c : dicts)
        {
            if (c.key == p.name)
            {
                cd = &c;
            }
        }
        if (!cd || (codedType && codedName(*cd).empty()) || (!codedType && !cd->find("valueExpr")))
        {
            refuseWrite(field, p, "its " + std::string(codedType ? "`name` and `code`" : "expressions") + " are not "
                        "found in " + sourcePath + ", which the writer echoes them from");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        if (mixed)
        {
            const std::vector<scalar>* fraction = bc.valueFractionPtr();
            const std::vector<T>* grad = bc.refGradPtr();
            if (!fraction || !grad)
            {
                refuseWrite(field, p, "the patch object carries no valueFraction or no refGradient");
            }
            const std::vector<T> zeros(static_cast<std::size_t>(p.size), T{});
            listEntry(os, 8, "refValue", bc.refValues(), precision);
            listEntry(os, 8, "refGradient", *grad, precision);
            listEntry(os, 8, "valueFraction", *fraction, precision);
            listEntry(os, 8, "source", zeros, precision);
        }
        listEntry(os, 8, "value", value, precision);
        os << (codedType ? codedWriteEntries(*cd) : exprWriteEntries(*cd));
    }
    // mixedFvPatchField.C:315-323: fvPatchField's write (type, [patchType]), refValue, refGradient,
    // valueFraction, source, value. source_ is Zero at construction and never read from the dictionary
    // (mixedFvPatchField.C:127, readMixedEntries :34-77), so it is written as zeros.
    else if (type == "mixed")
    {
        const std::vector<scalar>* fraction = bc.valueFractionPtr();
        const std::vector<T>* grad = bc.refGradPtr();
        if (!fraction || !grad)
        {
            refuseWrite(field, p, "the patch object carries no valueFraction or no refGradient");
        }
        const std::vector<T> zeros(static_cast<std::size_t>(p.size), T{});
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        listEntry(os, 8, "refValue", bc.refValues(), precision);
        listEntry(os, 8, "refGradient", *grad, precision);
        listEntry(os, 8, "valueFraction", *fraction, precision);
        listEntry(os, 8, "source", zeros, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // freestreamFvPatchField.C:189-205: fvPatchField's write (type, [patchType]: its dictionary constructor
    // runs readDict, .C:56), [phi], freestreamValue -- or, where the free stream came from the freestreamBC
    // sub-dictionary (the entry gave no freestreamValue, :73-82), that condition's own write in a `freestreamBC` block
    // (:194-199) -- then the value
    else if (type == "freestream")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        const auto* fs = dynamic_cast<const FreestreamBCPatchField<T>*>(&bc);
        if (fs)
        {
            const FoamDict* sd = pd->subDict("freestreamBC");
            if (!sd)
            {
                refuseWrite(field, p, "its free stream came from a `freestreamBC` the start's file does not hold");
            }
            // the sub-condition's write through its own type's branch, its value the one its last evaluate gave, which
            // is the free stream the patch holds (:180-181); one level deeper than a patch's entry
            FvPatch sp = p;
            sp.name = "freestreamBC";
            const std::vector<T> subValue = bc.refValues();
            std::ostringstream sub;
            volPatch<T>(sub, field, sp, sd, fs->freestreamBC(), nullptr, &subValue, nullptr, precision, sourcePath);
            const std::string text = sub.str();
            std::size_t from = 0;
            while (from < text.size())
            {
                const std::size_t eol = text.find('\n', from);
                const std::size_t to = eol == std::string::npos ? text.size() : eol + 1;
                os << "    " << text.substr(from, to - from);
                from = to;
            }
        }
        else
        {
            listEntry(os, 8, "freestreamValue", bc.refValues(), precision);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // freestreamPressureFvPatchScalarField.C:125-131: the type (its constructor builds mixed's (p, iF) base,
    // .C:55, so no patchType), [U], freestreamValue, value
    else if (type == "freestreamPressure")
    {
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "U");
        if (UName != "U")
        {
            wordEntry(os, 8, "U", UName);
        }
        listEntry(os, 8, "freestreamValue", bc.refValues(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // advectiveFvPatchField.C:322-337: the type (its dictionary constructor builds mixed's (p, iF) base, :85, so no
    // patchType), [phi], [rho], fieldInf and lInf only where the relaxation is on (lInf > 0), value -- not mixed's
    // refValue or valueFraction, so a restart starts from the dictionary constructor's state as OpenFOAM's does.
    // acousticWaveTransmissiveFvPatchField.C:110-116: the type, advectiveSpeed and the value, nothing of advective's, so
    // a restart from it runs without lInf and fieldInf, as OpenFOAM's own does
    else if (type == "advective" || type == "acousticWaveTransmissive")
    {
        const auto* adv = dynamic_cast<const AdvectivePatchField<T>*>(&bc);
        if (!adv)
        {
            refuseWrite(field, p, "the patch object is not the advective condition its entry names");
        }
        wordEntry(os, 8, "type", type);
        if (type == "acousticWaveTransmissive")
        {
            scalarEntry(os, 8, "advectiveSpeed", adv->advectiveSpeed(), precision);
        }
        else
        {
            const std::string phiName = leafWord(*pd, "phi", "phi");
            const std::string rhoName = leafWord(*pd, "rho", "rho");
            if (phiName != "phi")
            {
                wordEntry(os, 8, "phi", phiName);
            }
            if (rhoName != "rho")
            {
                wordEntry(os, 8, "rho", rhoName);
            }
            if (adv->lInf() > 0)
            {
                keyword(os, 8, "fieldInf");
                os << fmt(adv->fieldInf(), precision) << ";\n";
                scalarEntry(os, 8, "lInf", adv->lInf(), precision);
            }
        }
        listEntry(os, 8, "value", value, precision);
    }
    // freestreamVelocityFvPatchVectorField.C:112-117: the type (mixed's (p, iF) base, .C:50), freestreamValue,
    // value
    else if (type == "freestreamVelocity")
    {
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "freestreamValue", bc.refValues(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // outletInletFvPatchField.C:131-137: fvPatchField's write (type, [patchType]: readDict at .C:74), [phi],
    // outletValue (the refValue), value
    else if (type == "outletInlet")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        listEntry(os, 8, "outletValue", bc.refValues(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}FvPatch*Field.C write (Velocity .C:149-155, K .C:149-155,
    // Epsilon .C:150-156, Omega .C:148-154): the type (each builds inletOutlet's (p, iF) base, so no
    // patchType), [phi], atmBoundaryLayer::write, value
    else if (type == "atmBoundaryLayerInletVelocity" || type == "atmBoundaryLayerInletK"
          || type == "atmBoundaryLayerInletEpsilon" || type == "atmBoundaryLayerInletOmega")
    {
        wordEntry(os, 8, "type", type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        ablEntries(
            os,
            field,
            p,
            *pd,
            precision);
        listEntry(os, 8, "value", value, precision);
    }
    // fanPressureFvPatchScalarField.C:219-231: totalPressure's write (totalPressureFvPatchScalarField.C:238-248:
    // type, [U], [phi], rho, psi, gamma, p0 -- the FILE's p0, not the one the fan shifted -- value), then the curve's
    // writeData, Table.C:103-124: `fanCurve table;` and a fanCurveCoeffs block holding [outOfBounds] and
    // [interpolationScheme] (TableBase.C:348-365, neither written at the defaults interFoam's fan carries) and
    // `values` as a List writes it; then direction; then, nonDimensional, `nonDimensional true` and rpm and dm as read
    // (.C:229-234, unit VTP).
    else if (type == "fanPressure")
    {
        const auto* fan = dynamic_cast<const FanPressurePatchField*>(&bc);
        if (!fan)
        {
            refuseWrite(field, p, "the patch object is not interFoam's fanPressure");
        }
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "U");
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (UName != "U")
        {
            wordEntry(os, 8, "U", UName);
        }
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        wordEntry(os, 8, "rho", leafWord(*pd, "rho", "rho"));
        wordEntry(os, 8, "psi", leafWord(*pd, "psi", "none"));
        scalar gamma = 1;
        leafScalar(*pd, "gamma", gamma);
        scalarEntry(os, 8, "gamma", gamma, precision);
        listEntry(os, 8, "p0", fan->p0File(), precision);
        listEntry(os, 8, "value", value, precision);
        wordEntry(os, 8, "fanCurve", "table");
        os << "        fanCurveCoeffs\n        {\n";
        keyword(os, 12, "values");
        os << "\n" << fan->curve().size() << "\n(\n";
        for (const std::pair<scalar, scalar>& e : fan->curve())
        {
            os << "(" << fmt(e.first, precision) << " " << fmt(e.second, precision) << ")\n";
        }
        os << ")\n;\n";
        os << "        }\n";
        wordEntry(os, 8, "direction", fan->direction());
        if (fan->nonDimensional())
        {
            wordEntry(os, 8, "nonDimensional", "true");
            echoPatchEntries(os, *pd, {}, {"rpm", "dm"});
        }
    }
    // interfaceCompressionFvPatchScalarField.C:108-115: the type (fixedValue's (p, iF) base, .C:55-58, so no
    // patchType) and the value updateCoeffs last set
    else if (type == "interfaceCompression")
    {
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, "value", value, precision);
    }
    // THE GENERIC FAMILY (U14), run as its base class in a constant form (foam_field_reader.cuh finishGenericEntry),
    // written through its own write(): uniformFixedGradientFvPatchField.C:170-180 (fixedGradient's write, then
    // uniformGradient, then value), each PatchFunction1 in the ConstantField form
    else if (type == "uniformFixedGradient")
    {
        const std::vector<T>* grad = bc.refGradPtr();
        if (!grad)
        {
            refuseWrite(field, p, "a uniformFixedGradient patch object carries no gradient");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        listEntry(os, 8, "gradient", *grad, precision);
        listEntry(os, 8, "uniformGradient", *grad, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // uniformInletOutletFvPatchField.C:180-186: fvPatchField's write, [phi], uniformInletValue (a Function1: the
    // `constant` form), value
    else if (type == "uniformInletOutlet")
    {
        const std::vector<T>& ref = bc.refValues();
        if (ref.empty())
        {
            refuseWrite(field, p, "a uniformInletOutlet patch object carries no inflow value");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        keyword(os, 8, "uniformInletValue");
        os << "constant " << fmt(ref[0], precision) << ";\n";
        listEntry(os, 8, "value", value, precision);
    }
    // uniformMixedFvPatchField.C:247-266: fvPatchField's write, then the PatchFunction1s the file gave, then value
    else if (type == "uniformMixed")
    {
        const std::vector<scalar>* fraction = bc.valueFractionPtr();
        const std::vector<T>* grad = bc.refGradPtr();
        if (!fraction || !grad)
        {
            refuseWrite(field, p, "the patch object carries no valueFraction or no refGradient");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        const bool hasValue = pd->find("uniformValue") || pd->subDict("uniformValue");
        const bool hasGradient = pd->find("uniformGradient") || pd->subDict("uniformGradient");
        if (hasValue)
        {
            listEntry(os, 8, "uniformValue", bc.refValues(), precision);
        }
        if (hasGradient)
        {
            listEntry(os, 8, "uniformGradient", *grad, precision);
        }
        if (hasValue && hasGradient)
        {
            listEntry(os, 8, "uniformValueFraction", *fraction, precision);
        }
        listEntry(os, 8, "value", value, precision);
    }
    // scaledFixedValueFvPatchField.C:182-192: fvPatchField's write, scale, and the refValue condition's own write in a
    // block (a fixedValue: type and value); no value entry of its own. The patch holds scale*refValue, so refValue is
    // its value over the constant scale the reader took
    else if (type == "scaledFixedValue")
    {
        const std::vector<std::string>* sc = pd->find("scale");
        if (!sc || sc->empty() || sc->size() > 2)
        {
            refuseWrite(field, p, "its `scale` is not a constant, which brae does not write");
        }
        const scalar s = std::stod(sc->back());
        if (s == scalar(0))
        {
            refuseWrite(field, p, "its scale is zero, so its refValue cannot be recovered from the patch");
        }
        std::vector<T> ref(value.size());
        for (std::size_t i = 0; i < value.size(); ++i)
        {
            ref[i] = value[i] * (scalar(1) / s);
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        keyword(os, 8, "scale");
        os << "constant " << fmt(s, precision) << ";\n";
        os << "        refValue\n        {\n";
        wordEntry(os, 12, "type", "fixedValue");
        listEntry(os, 12, "value", ref, precision);
        os << "        }\n";
    }
    // fixedProfileFvPatchField.C:143-151: fvPatchField's write, the profile Function1, direction, origin, value. The
    // profile, direction and origin are inputs the run does not change: echoed as the case gave them
    else if (type == "fixedProfile")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        for (const char* k : {"profile", "direction", "origin"})
        {
            const std::vector<std::string>* toks = pd->find(k);
            if (!toks)
            {
                refuseWrite(field, p, std::string("its `") + k + "` is not a plain entry, which brae does not write");
            }
            keyword(os, 8, k);
            for (std::size_t i = 0; i < toks->size(); ++i)
            {
                os << (i ? " " : "") << (*toks)[i];
            }
            os << ";\n";
        }
        listEntry(os, 8, "value", value, precision);
    }
    // the wall velocities of unit U12 (half B). translatingWallVelocityFvPatchVectorField.C:120-125: fvPatchField's write
    // (type, [patchType]), U's writeData (`U constant v`), the value. partialSlipFvPatchField.C:200-214 and
    // fixedNormalSlipFvPatchField.C:181-194: fvPatchField's write, `writeValue true` when set, refValue and
    // valueFraction (partialSlip) or fixedValue (fixedNormalSlip), and the value only under writeValue
    else if (type == "translatingWallVelocity")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        constantFunction1Entry<vector>(
            os,
            field,
            p,
            *pd,
            "U",
            false,
            precision);
        listEntry(os, 8, "value", value, precision);
    }
    // rotatingPressureInletOutletVelocityFvPatchVectorField.C:127-136: fvPatchField's write (type, [patchType]: the
    // base's dictionary constructor runs readDict, pressureInletOutletVelocityFvPatchVectorField.C:82), phi always,
    // omega's writeData (`omega constant v`), the value. Built as the pressureInletOutletVelocity it derives from
    // (claimTangentialVelocity, inter_case_cpp.cu)
    else if (type == "rotatingPressureInletOutletVelocity")
    {
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        wordEntry(os, 8, "phi", leafWord(*pd, "phi", "phi"));
        constantFunction1Entry<vector>(
            os,
            field,
            p,
            *pd,
            "omega",
            false,
            precision);
        listEntry(os, 8, "value", value, precision);
    }
    // fixedNormalInletOutletVelocityFvPatchVectorField.C:180-194: fvPatchField's write (type, [patchType]: readDict runs,
    // :73), phi where it is not `phi`, fixTangentialInflow, the normalVelocity condition in its block (a fixedValue:
    // type, value), the value
    else if (type == "fixedNormalInletOutletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const auto* fn = dynamic_cast<const FixedNormalInletOutletVelocityPatchField*>(&bc);
            if (!fn)
            {
                refuseWrite(field, p, "it is not built as fixedNormalInletOutletVelocity");
            }
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            const std::string phiName = leafWord(*pd, "phi", "phi");
            if (phiName != "phi")
            {
                wordEntry(os, 8, "phi", phiName);
            }
            wordEntry(os, 8, "fixTangentialInflow", leafWord(*pd, "fixTangentialInflow", ""));
            os << "        normalVelocity\n        {\n";
            wordEntry(os, 12, "type", "fixedValue");
            listEntry(os, 12, "value", fn->normalVelocity(), precision);
            os << "        }\n";
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, "fixedNormalInletOutletVelocity is a vector condition");
        }
    }
    // fixedMeanFvPatchField.C:128-134 and fixedMeanOutletInletFvPatchField.C:139-145: fvPatchField's write (type,
    // [patchType]: the fixedValue and outletInlet dictionary constructors run readDict), meanValue's writeData (a
    // Constant: `meanValue constant <value>;`, Constant.C), value
    else if (type == "fixedMean" || type == "fixedMeanOutletInlet")
    {
        const auto* fm = dynamic_cast<const FixedMeanPatchField<T>*>(&bc);
        const auto* fmo = dynamic_cast<const FixedMeanOutletInletPatchField<T>*>(&bc);
        if ((type == "fixedMean" && !fm) || (type == "fixedMeanOutletInlet" && !fmo))
        {
            refuseWrite(field, p, "it is not built as the condition its entry names");
        }
        if (!(fm ? fm->meanUnheld() : fmo->meanUnheld()).empty())
        {
            refuseWrite(field, p, "its meanValue is not a constant");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        keyword(os, 8, "meanValue");
        os << "constant " << fmt(fm ? fm->meanValue() : fmo->meanValue(), precision) << ";\n";
        listEntry(os, 8, "value", value, precision);
    }
    // copiedFixedValueFvPatchScalarField.C:111-116: fvPatchField's write (type, [patchType]: fixedValue's dictionary
    // constructor runs readDict), sourceFieldName, value -- the copy its last updateCoeffs made
    else if (type == "copiedFixedValue")
    {
        const auto* cp = dynamic_cast<const CopiedFixedValuePatchField*>(&bc);
        if (!cp)
        {
            refuseWrite(field, p, "it is not built as copiedFixedValue");
        }
        baseEntries(
            os,
            field,
            p,
            *pd,
            type);
        wordEntry(os, 8, "sourceFieldName", cp->sourceFieldName());
        listEntry(os, 8, "value", value, precision);
    }
    // fixedShearStressFvPatchVectorField.C:129-134: fvPatchField's write (type, [patchType]: fixedValue's dictionary
    // constructor runs readDict), tau, value -- the value its last updateCoeffs set
    else if (type == "fixedShearStress")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const auto* fss = dynamic_cast<const FixedShearStressPatchField*>(&bc);
            if (!fss)
            {
                refuseWrite(field, p, "it is not built as fixedShearStress");
            }
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            keyword(os, 8, "tau");
            os << fmt(fss->tau0(), precision) << ";\n";
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, "fixedShearStress is a vector condition");
        }
    }
    // fluxCorrectedVelocityFvPatchVectorField.C:129-135 and pressureInletOutletParSlipVelocityFvPatchVectorField.C:
    // 159-168: fvPatchField's write (type, [patchType]), phi and rho where they differ from `phi` and `rho`, value
    else if (type == "fluxCorrectedVelocity" || type == "pressureInletOutletParSlipVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const bool built = type == "fluxCorrectedVelocity"
                ? dynamic_cast<const FluxCorrectedVelocityPatchField*>(&bc) != nullptr
                : dynamic_cast<const PressureInletOutletParSlipVelocityPatchField*>(&bc) != nullptr;
            if (!built)
            {
                refuseWrite(field, p, "it is not built as the condition its entry names");
            }
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            const std::string phiName = leafWord(*pd, "phi", "phi");
            const std::string rhoName = leafWord(*pd, "rho", "rho");
            if (phiName != "phi")
            {
                wordEntry(os, 8, "phi", phiName);
            }
            if (rhoName != "rho")
            {
                wordEntry(os, 8, "rho", rhoName);
            }
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, type + " is a vector condition");
        }
    }
    // pressurePIDControlInletVelocityFvPatchVectorField.C:334-357: fvPatchField's write (type, [patchType]), deltaP,
    // upstream, downstream, shapeFactor, p and rho where they differ from `p` and `none`, P, I, D, the controller's
    // error and errorIntegral as its last updateCoeffs left them (the dictionary's before the first), value
    else if (type == "pressurePIDControlInletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const auto* pid = dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(&bc);
            if (!pid)
            {
                refuseWrite(field, p, "it is not built as pressurePIDControlInletVelocity");
            }
            const PressurePIDControlInletVelocityPatchField::Controls& c = pid->controls();
            const PressurePIDControlInletVelocityPatchField::State& st = pid->state();
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            scalarEntry(os, 8, "deltaP", c.deltaP, precision);
            wordEntry(os, 8, "upstream", c.upstream);
            wordEntry(os, 8, "downstream", c.downstream);
            scalarEntry(os, 8, "shapeFactor", c.shapeFactor, precision);
            if (c.pName != "p")
            {
                wordEntry(os, 8, "p", c.pName);
            }
            if (c.rhoName != "none")
            {
                wordEntry(os, 8, "rho", c.rhoName);
            }
            scalarEntry(os, 8, "P", c.P, precision);
            scalarEntry(os, 8, "I", c.I, precision);
            scalarEntry(os, 8, "D", c.D, precision);
            scalarEntry(os, 8, "error", st.set ? st.error : c.error, precision);
            scalarEntry(os, 8, "errorIntegral", st.set ? st.errorIntegral : c.errorIntegral, precision);
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, "pressurePIDControlInletVelocity is a vector condition");
        }
    }
    // activeBaffleVelocityFvPatchVectorField.C:292-302 and activePressureForceBaffleVelocityFvPatchVectorField.C:370-383:
    // fvPatchField's write (type, [patchType]), p where it is not `p`, cyclicPatch, orientation (activeBaffleVelocity),
    // openingTime, maxOpenFractionDelta, the open fraction as the device loop's last update left it (the dictionary's
    // before the first), then minThresholdValue, forceBased and opening (activePressureForceBaffleVelocity, the two
    // Switches written as labels, bool.C:60-66), value. baffleActivated_ is not written.
    else if (type == "activeBaffleVelocity" || type == "activePressureForceBaffleVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const auto* ab = dynamic_cast<const ActiveBaffleVelocityPatchField*>(&bc);
            if (!ab)
            {
                refuseWrite(field, p, "it is not built as " + type);
            }
            const ActiveBaffleVelocityPatchField::Controls& c = ab->controls();
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            if (c.pName != "p")
            {
                wordEntry(os, 8, "p", c.pName);
            }
            wordEntry(os, 8, "cyclicPatch", c.cyclicPatch);
            if (!c.pressureForce)
            {
                wordEntry(os, 8, "orientation", std::to_string(c.orientation));
            }
            scalarEntry(os, 8, "openingTime", c.openingTime, precision);
            scalarEntry(os, 8, "maxOpenFractionDelta", c.maxOpenFractionDelta, precision);
            scalarEntry(os, 8, "openFraction", ab->state().set ? ab->state().openFraction : c.openFraction, precision);
            if (c.pressureForce)
            {
                scalarEntry(os, 8, "minThresholdValue", c.minThresholdValue, precision);
                wordEntry(os, 8, "forceBased", c.forceBased ? "1" : "0");
                wordEntry(os, 8, "opening", c.opening ? "1" : "0");
            }
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, type + " is a vector condition");
        }
    }
    // directionMixedFvPatchField.C:204-211: fvPatchField's write (type, [patchType]: transformFvPatchField's dictionary
    // constructor runs readDict, transformFvPatchField.C:58-67), refValue, refGradient, valueFraction, value. None of the
    // three changes after the constructor (no updateCoeffs of its own), so the patch object's are the file's.
    else if (type == "directionMixed")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const auto* dm = dynamic_cast<const DirectionMixedPatchField*>(&bc);
            if (!dm)
            {
                refuseWrite(field, p, "it is not built as directionMixed");
            }
            const std::vector<symmTensor>& vf = dm->directionValueFraction();
            bool uniformVf = !vf.empty();
            for (std::size_t i = 1; uniformVf && i < vf.size(); ++i)
            {
                uniformVf = vf[i].xx == vf[0].xx && vf[i].xy == vf[0].xy && vf[i].xz == vf[0].xz
                         && vf[i].yy == vf[0].yy && vf[i].yz == vf[0].yz && vf[i].zz == vf[0].zz;
            }
            if (!uniformVf)
            {
                refuseWrite(field, p, "its valueFraction is not uniform; brae writes a uniform symmTensor only");
            }
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            listEntry(os, 8, "refValue", dm->directionRefValue(), precision);
            listEntry(os, 8, "refGradient", dm->directionRefGrad(), precision);
            keyword(os, 8, "valueFraction");
            os << "uniform (" << fmt(vf[0].xx, precision) << " " << fmt(vf[0].xy, precision) << " "
               << fmt(vf[0].xz, precision) << " " << fmt(vf[0].yy, precision) << " " << fmt(vf[0].yz, precision)
               << " " << fmt(vf[0].zz, precision) << ");\n";
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, "directionMixed is carried on a vector field only");
        }
    }
    else if (type == "partialSlip" || type == "fixedNormalSlip")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const TransformSlipPatchField* slip = dynamic_cast<const TransformSlipPatchField*>(&bc);
            if (!slip)
            {
                refuseWrite(field, p, "the template names " + type + " but the patch object is not one");
            }
            const int wv = ofSwitchToken(leafWord(*pd, "writeValue", "false"));
            if (wv < 0)
            {
                refuseWrite(field, p, "`writeValue` is not a switch");
            }
            const bool writeValue = wv == 1;
            baseEntries(
                os,
                field,
                p,
                *pd,
                type);
            if (writeValue)
            {
                wordEntry(os, 8, "writeValue", "true");
            }
            if (slip->partial())
            {
                listEntry(os, 8, "refValue", *slip->slipReferencePtr(), precision);
                listEntry(os, 8, "valueFraction", *slip->slipFractionPtr(), precision);
            }
            else
            {
                listEntry(os, 8, "fixedValue", slip->fixedValue(), precision);
            }
            if (writeValue)
            {
                listEntry(os, 8, "value", value, precision);
            }
        }
        else
        {
            refuseWrite(field, p, type + " on a field that is not a velocity");
        }
    }
    // uniformTotalPressureFvPatchScalarField.C:222-232: type, [U], [phi], rho, psi, gamma, p0 (the Function1, echoed from
    // the start file's entry: it does not change in a run), value. rotatingTotalPressureFvPatchScalarField.C:125-129:
    // totalPressure's write (.C:238-248: [U], [phi], rho, psi, gamma, p0 the field, value), then omega, echoed the same way
    else if (type == "uniformTotalPressure" || type == "rotatingTotalPressure")
    {
        const bool rotating = type == "rotatingTotalPressure";
        if (rotating ? !dynamic_cast<const RotatingTotalPressurePatchField*>(&bc)
                     : !dynamic_cast<const TotalPressurePatchField<scalar>*>(&bc))
        {
            refuseWrite(field, p, "the patch object is not the total pressure it names");
        }
        // a Function1 entry token for token, with its `<key>Coeffs` or as its own dictionary
        const auto echo = [&](const std::string& key)
        {
            bool any = false;
            for (const auto& l : pd->leaves)
            {
                if (l.first != key)
                {
                    continue;
                }
                std::string tokens;
                for (const std::string& t : l.second)
                {
                    tokens += (tokens.empty() ? "" : " ") + t;
                }
                keyword(os, 8, key);
                os << tokens << ";\n";
                any = true;
            }
            for (const std::string& sub : {key, key + "Coeffs"})
            {
                for (const auto& sd : pd->subs)
                {
                    if (sd.first != sub)
                    {
                        continue;
                    }
                    os << "        " << sub << "\n        {\n";
                    for (const auto& l : sd.second.leaves)
                    {
                        std::string tokens;
                        for (const std::string& t : l.second)
                        {
                            tokens += (tokens.empty() ? "" : " ") + t;
                        }
                        os << "            " << l.first << " " << tokens << ";\n";
                    }
                    os << "        }\n";
                    any = true;
                }
            }
            if (!any)
            {
                refuseWrite(field, p, "its `" + key + "` is in no form this writer echoes");
            }
        };
        wordEntry(os, 8, "type", type);
        const std::string UName = leafWord(*pd, "U", "U");
        const std::string phiName = leafWord(*pd, "phi", "phi");
        if (UName != "U")
        {
            wordEntry(os, 8, "U", UName);
        }
        if (phiName != "phi")
        {
            wordEntry(os, 8, "phi", phiName);
        }
        wordEntry(os, 8, "rho", leafWord(*pd, "rho", "rho"));
        wordEntry(os, 8, "psi", leafWord(*pd, "psi", "none"));
        scalar gamma = 1;
        leafScalar(*pd, "gamma", gamma);
        scalarEntry(os, 8, "gamma", gamma, precision);
        // an inline table's outOfBounds and interpolationScheme, read from the patch dictionary (Function1New.C:121-132,
        // TableBase.C:69-86): echoed there, so a restart reads them again. Dropped, a restart from brae's write ran the
        // table clamped where the start ran it repeated
        const auto tableKeys = [&]()
        {
            for (const char* k : {"outOfBounds", "interpolationScheme"})
            {
                if (const std::vector<std::string>* v = leaf(*pd, k))
                {
                    std::string joined;
                    for (const std::string& t : *v)
                    {
                        joined += (joined.empty() ? "" : " ") + t;
                    }
                    wordEntry(os, 8, k, joined);
                }
            }
        };
        if (rotating)
        {
            listEntry(os, 8, "p0", bc.refValues(), precision);
            listEntry(os, 8, "value", value, precision);
            echo("omega");
            tableKeys();
        }
        else
        {
            echo("p0");
            tableKeys();
            listEntry(os, 8, "value", value, precision);
        }
    }
    // uniformDensityHydrostaticPressureFvPatchScalarField.C:139-146: type, rho, pRefValue, pRefPoint, value
    else if (type == "uniformDensityHydrostaticPressure")
    {
        const auto* h = dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(&bc);
        if (!h)
        {
            refuseWrite(field, p, "the patch object is not the hydrostatic pressure");
        }
        wordEntry(os, 8, "type", type);
        scalarEntry(os, 8, "rho", h->rho(), precision);
        scalarEntry(os, 8, "pRefValue", h->pRefValue(), precision);
        keyword(os, 8, "pRefPoint");
        os << fmt(h->pRefPoint(), precision) << ";\n";
        listEntry(os, 8, "value", value, precision);
    }
    // prghPressureFvPatchScalarField.C:165-171 (type, [rho], p, value), prghTotalPressureFvPatchScalarField.C:182-190
    // (type, [U], [phi], [rho], p0, value), alphaFixedPressureFvPatchScalarField.C:151-159 (type, p, value). The factory
    // refuses a rho, U or phi other than the default, so none is written
    else if (type == "prghPressure" || type == "prghTotalPressure" || type == "alphaFixedPressure")
    {
        const auto* pp = dynamic_cast<const PrghFixedPressurePatchField*>(&bc);
        if (!pp)
        {
            refuseWrite(field, p, "the patch object is not the p_rgh pressure condition");
        }
        wordEntry(os, 8, "type", type);
        listEntry(os, 8, type == "prghTotalPressure" ? "p0" : "p", pp->mappedP0(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // phaseHydrostaticPressureFvPatchScalarField.C:156-164: type, [phaseFraction], rho, pRefValue, pRefPoint, value --
    // fvPatchField's write, not mixed's, so no coefficients
    else if (type == "phaseHydrostaticPressure")
    {
        const auto* h = dynamic_cast<const PhaseHydrostaticPressurePatchField*>(&bc);
        if (!h)
        {
            refuseWrite(field, p, "the patch object is not the phase hydrostatic pressure");
        }
        wordEntry(os, 8, "type", type);
        if (h->phaseFraction() != "alpha")
        {
            wordEntry(os, 8, "phaseFraction", h->phaseFraction());
        }
        scalarEntry(os, 8, "rho", h->rho(), precision);
        scalarEntry(os, 8, "pRefValue", h->pRefValue(), precision);
        keyword(os, 8, "pRefPoint");
        os << fmt(h->pRefPoint(), precision) << ";\n";
        listEntry(os, 8, "value", value, precision);
    }
    // interstitialInletVelocityFvPatchVectorField.C:145-151: type, [alpha], inletVelocity, value
    else if (type == "interstitialInletVelocity")
    {
        const auto* iv = dynamic_cast<const InterstitialInletVelocityPatchField*>(&bc);
        if (!iv)
        {
            refuseWrite(field, p, "the patch object is not the interstitial inlet");
        }
        wordEntry(os, 8, "type", type);
        if (iv->alphaFieldName() != "alpha")
        {
            wordEntry(os, 8, "alpha", iv->alphaFieldName());
        }
        listEntry(os, 8, "inletVelocity", iv->inletVelocity(), precision);
        listEntry(os, 8, "value", value, precision);
    }
    // syringePressureFvPatchScalarField.C:231-248: type, Ap, Sp, VsI, tas, tae, tds, tde, psI, psi, ams, [phi], value
    else if (type == "syringePressure")
    {
        const auto* sp = dynamic_cast<const SyringePressurePatchField*>(&bc);
        if (!sp)
        {
            refuseWrite(field, p, "the patch object is not the syringe");
        }
        const SyringeState& st = sp->state();
        wordEntry(os, 8, "type", type);
        scalarEntry(os, 8, "Ap", st.Ap, precision);
        scalarEntry(os, 8, "Sp", st.Sp, precision);
        scalarEntry(os, 8, "VsI", st.VsI, precision);
        scalarEntry(os, 8, "tas", st.tas, precision);
        scalarEntry(os, 8, "tae", st.tae, precision);
        scalarEntry(os, 8, "tds", st.tds, precision);
        scalarEntry(os, 8, "tde", st.tde, precision);
        scalarEntry(os, 8, "psI", st.psI, precision);
        scalarEntry(os, 8, "psi", st.psi, precision);
        scalarEntry(os, 8, "ams", st.ams, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // plenumPressureFvPatchScalarField.C:305-325: type, gamma, R, supplyMassFlowRate, supplyTotalTemperature,
    // plenumVolume, plenumDensity, plenumTemperature, [rho], inletAreaRatio, inletDischargeCoefficient, [timeScale 0 not
    // written], [phi], [U], value
    else if (type == "plenumPressure")
    {
        const auto* pp = dynamic_cast<const PlenumPressurePatchField*>(&bc);
        if (!pp)
        {
            refuseWrite(field, p, "the patch object is not the plenum");
        }
        const PlenumState& st = pp->state();
        wordEntry(os, 8, "type", type);
        scalarEntry(os, 8, "gamma", st.gamma, precision);
        scalarEntry(os, 8, "R", st.R, precision);
        scalarEntry(os, 8, "supplyMassFlowRate", st.supplyMassFlowRate, precision);
        scalarEntry(os, 8, "supplyTotalTemperature", st.supplyTotalTemperature, precision);
        scalarEntry(os, 8, "plenumVolume", st.plenumVolume, precision);
        scalarEntry(os, 8, "plenumDensity", st.plenumDensity, precision);
        scalarEntry(os, 8, "plenumTemperature", st.plenumTemperature, precision);
        if (st.hasRho)
        {
            scalarEntry(os, 8, "rho", st.rho, precision);
        }
        scalarEntry(os, 8, "inletAreaRatio", st.inletAreaRatio, precision);
        scalarEntry(os, 8, "inletDischargeCoefficient", st.inletDischargeCoefficient, precision);
        listEntry(os, 8, "value", value, precision);
    }
    // the mapped family on U (inter_mapped_cpp.cuh), in the entries the shared writer gives the other solvers
    // (foam_field_writer.cuh), from OpenFOAM's write()s: mappedFixedValueFvPatchField.C:139-144, which the internal-value
    // pair's call (mappedFixedInternalValueFvPatchField.C:188-194, mappedFixedPushedInternalValueFvPatchField.C:115-121) --
    // fvPatchField's write, mappedPatchFieldBase::write (mappedPatchFieldBase.C:995-1015: `field` where it is not the
    // field's own, which brae refuses; setAverage and average when set; interpolationScheme on a nearestCell patch), value;
    // mappedFieldFvPatchField::write (.C:191-197) with mappedPatchBase::write's sampling (mappedPatchBase.C:2024-2090:
    // sampleMode, sampleRegion -- region0 where the entry gave none --, samplePatch, offsetMode and offset) before it;
    // mappedMixedFvPatchField::write (.C:234-239) mappedPatchFieldBase::write, weightField, then mixed's refValue,
    // refGradient, valueFraction, source and value (mixedFvPatchField.C:315-323), and mappedMixedField's the sampling
    // before it; mappedFlowRateFvPatchVectorField::write (.C:185-195) nbrPhi and value;
    // mappedVelocityFluxFixedValueFvPatchField::write (.C:232-240) `phi` where it is not phi, and the value;
    // outletMappedUniformInletFvPatchField::write (.C:423-461) the outlets with their constant offset and fraction
    // and the two history lists, empty without a timeDelay (.C:388-396), then the value. The inputs are echoed from the
    // start's entry; the state is the patch object's
    else if (type == "mapped" || type == "mappedField" || type == "mappedFixedInternalValue"
             || type == "mappedFixedPushedInternalValue" || type == "mappedMixed" || type == "mappedMixedField"
             || type == "mappedFlowRate" || type == "mappedVelocityFlux" || type == "outletMappedUniformInlet")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            // the entry's own keys, literally, the last occurrence, its tokens joined by a space (FoamDict::find falls
            // back to a regex key; see the factory's mapped branch)
            auto literalIn = [](const FoamDict& d, const char* key) -> std::string
            {
                std::string out;
                for (const auto& l : d.leaves)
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
                return out;
            };
            auto echo = [&](const char* key, const std::string& v)
            {
                if (!v.empty())
                {
                    wordEntry(os, 8, key, v);
                }
            };
            wordEntry(os, 8, "type", type);
            // CONTROL BRAE_CONTROL_MAPPED_WRITE_BARE=1: `type` and `value` alone, as a writer without these branches would
            // leave them -- the fail-proof of tests/bc_rows/rows_map.py's restart arms on interFoam, which re-read brae's
            // own write
            static const bool bare = std::getenv("BRAE_CONTROL_MAPPED_WRITE_BARE") != nullptr;
            if (!bare)
            {
                if (type == "mappedField" || type == "mappedMixedField")
                {
                    const std::string offset = literalIn(*pd, "offset");
                    echo("sampleMode", literalIn(*pd, "sampleMode"));
                    const std::string region = literalIn(*pd, "sampleRegion");
                    echo("sampleRegion", region.empty() ? std::string("region0") : region);
                    echo("samplePatch", literalIn(*pd, "samplePatch"));
                    // mappedPatchBase::write (.C:2045-2075): offsetMode and the one entry it reads, as the shared
                    // writer does
                    const std::string offsetMode = literalIn(*pd, "offsetMode");
                    const std::string offsets = literalIn(*pd, "offsets");
                    if (offsetMode == "normal")
                    {
                        echo("offsetMode", offsetMode);
                        echo("distance", literalIn(*pd, "distance"));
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
                    // ...and the AMI's requireMatch, which AMIInterpolation::write gives when it is false
                    // (AMIInterpolation.C:1321-1339): left out, a restart from this file ran the AMI with requireMatch true
                    echo("requireMatch", literalIn(*pd, "requireMatch"));
                }
                if (type == "mapped" || type == "mappedField" || type == "mappedFixedInternalValue"
                    || type == "mappedFixedPushedInternalValue" || type == "mappedMixed" || type == "mappedMixedField")
                {
                    // as the reader took it, through Switch (mappedPatchFieldBase.C:357-358)
                    const std::string on = literalIn(*pd, "setAverage");
                    if (FoamDict::switchWordsByHand() ? (on == "true" || on == "yes" || on == "on")
                                                      : (!on.empty() && FoamDict::switchAt(on, "setAverage",
                                                                                           pd->keyQuoted("setAverage"))))
                    {
                        echo("setAverage", "true");
                        echo("average", literalIn(*pd, "average"));
                    }
                    // as read, as the shared writer does: OpenFOAM writes it on a nearestCell sampler only
                    // (mappedPatchFieldBase.C:1010-1013), where its read requires it (:384-387, the sampler refuses its
                    // absence); mapped's mode is the mesh patch's, so its entry is echoed when the case gave it, and
                    // mappedField's own dictionary says its mode. A restart re-reads the scheme the case named
                    if (type == "mappedField")
                    {
                        if (literalIn(*pd, "sampleMode") == "nearestCell")
                        {
                            echo("interpolationScheme", literalIn(*pd, "interpolationScheme"));
                        }
                    }
                    else
                    {
                        echo("interpolationScheme", literalIn(*pd, "interpolationScheme"));
                    }
                }
                if (type == "mappedMixed" || type == "mappedMixedField")
                {
                    echo("weightField", literalIn(*pd, "weightField"));
                    const std::vector<scalar>* fraction = bc.valueFractionPtr();
                    if (!fraction)
                    {
                        refuseWrite(field, p, "the patch object carries no valueFraction");
                    }
                    const std::vector<T> zeros(static_cast<std::size_t>(p.size), T{});
                    const std::vector<T>* grad = bc.refGradPtr();
                    listEntry(os, 8, "refValue", bc.refValues(), precision);
                    listEntry(os, 8, "refGradient", grad ? *grad : zeros, precision);
                    listEntry(os, 8, "valueFraction", *fraction, precision);
                    listEntry(os, 8, "source", zeros, precision);
                }
                if (type == "mappedVelocityFlux" && !literalIn(*pd, "phi").empty() && literalIn(*pd, "phi") != "phi")
                {
                    echo("phi", literalIn(*pd, "phi"));
                }
                if (type == "mappedFlowRate")
                {
                    const std::string nbr = literalIn(*pd, "nbrPhi");
                    echo("nbrPhi", nbr.empty() ? std::string("phi") : nbr);
                }
                if (type == "outletMappedUniformInlet")
                {
                    const FoamDict* outlets = pd->subDict("outlets");
                    if (!outlets)
                    {
                        refuseWrite(field, p, "its `outlets` dictionary is missing");
                    }
                    // uniformValue, offset, fraction and timeDelay as their writeData writes them (.C:427-446), read
                    // again from the entry by the shared parser (Function1Of::write)
                    Function1Context ctx;
                    ctx.who = "boundaryField/" + p.name + " in " + sourcePath + ": ";
                    ctx.caseDir = std::filesystem::path(sourcePath).parent_path().parent_path().string();
                    const auto num = [&](std::ostream& o, scalar v) { o << fmt(v, precision); };
                    if (const auto uv = function1New<vector>("uniformValue", *pd, ctx, false))
                    {
                        uv->write(os, "uniformValue", "        ", num);
                    }
                    os << "        outlets\n        {\n";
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
                        // the outlet's history as the update left it (outletMapHistories), as UList::writeEntry writes
                        // it (UListIO.C:37-66): `List<T> 0()` empty, two or more entries all equal as OpenFOAM's uniform
                        // `N{v}` (:119-123, read back as N copies: TokenStream), `N(a b)` up to ten entries, one a line
                        // past that (foam_field_writer.cuh writes the other solvers' the same way). CONTROL
                        // BRAE_CONTROL_UNIFORM_LIST_SPLIT=1: equal entries as `N(v v)`, as before
                        const auto hit = outletMapHistories().find(outletMapKey(p.name, sub.first));
                        const OutletMapHistory none;
                        const OutletMapHistory& h = hit == outletMapHistories().end() ? none : hit->second;
                        auto history = [&](const char* key, const char* tag, const auto& v)
                        {
                            os << "                " << key << std::string(16 - std::strlen(key), ' ') << tag << " ";
                            if (binaryLists)
                            {
                                if (v.empty())
                                {
                                    os << "0;\n";
                                    return;
                                }
                                os << "\n" << v.size() << "\n(";
                                deferBytes(os, v);
                                os << ");\n";
                                return;
                            }
                            bool uniform = v.size() > 1 && !std::getenv("BRAE_CONTROL_UNIFORM_LIST_SPLIT");
                            for (std::size_t j = 1; uniform && j < v.size(); ++j)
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
                                os << v.size() << "{" << fmt(v[0], precision) << "};\n";
                                return;
                            }
                            if (v.size() <= kShortList)
                            {
                                os << v.size() << "(";
                                for (std::size_t j = 0; j < v.size(); ++j)
                                {
                                    if (j > 0)
                                    {
                                        os << " ";
                                    }
                                    os << fmt(v[j], precision);
                                }
                                os << ");\n";
                                return;
                            }
                            os << "\n" << v.size() << "\n(\n";
                            for (std::size_t j = 0; j < v.size(); ++j)
                            {
                                os << fmt(v[j], precision) << "\n";
                            }
                            os << ")\n;\n";
                        };
                        history("mapField", "List<vector>", h.field);
                        history("mapTime", "List<scalar>", h.time);
                        os << "            }\n";
                    }
                    os << "        }\n";
                }
            }
            listEntry(os, 8, "value", value, precision);
        }
        else
        {
            refuseWrite(field, p, type + " is written on U only");
        }
    }
    // timeVaryingMappedFixedValue (timeVaryingMappedFixedValueFvPatchField.C:194-202): fvPatchField's write, the
    // MappedFile's entries (MappedFile.C:774-819: fieldTable, points, mapMethod, setAverage, perturb, the filter pair,
    // offset), then the value the last update set. The entries are inputs the run does not change: echoed as the
    // start's file gives them; the boundaryData stays in constant/
    else if (type == "timeVaryingMappedFixedValue")
    {
        wordEntry(os, 8, "type", type);
        for (const char* k : {"fieldTable", "points", "mapMethod", "setAverage", "perturb", "filterRadius",
                              "filterSweeps", "offset"})
        {
            if (pd->subDict(k))
            {
                refuseWrite(field, p, std::string("its `") + k + "` is a dictionary, not written");
            }
            std::string joined;
            bool found = false;
            for (const auto& l : pd->leaves)
            {
                if (l.first == k)
                {
                    found = true;
                    joined.clear();
                    for (const std::string& t : l.second)
                    {
                        joined += (joined.empty() ? "" : " ") + t;
                    }
                }
            }
            if (found)
            {
                wordEntry(os, 8, k, joined);
            }
        }
        listEntry(os, 8, "value", value, precision);
    }
    // the synthetic-turbulence inlets: their write() (turbulentDFSEMInletFvPatchVectorField.C:987-1012: delta, the scalars
    // that differ from their defaults, the U, R and L PatchFunction1s; turbulentDigitalFilterInletFvPatchField.C:407-429:
    // mean and R, the AMI's entries, fsm, n, L, kernelType; turbulentInletFvPatchField.C:191-198: fluctuationScale,
    // referenceField, alpha) then the value the last draw set. Every entry but the value is an input the run does not
    // change: echoed from the start's file, token for token, as the shared writer does (foam_field_writer.cuh). The
    // generators are not written, as OpenFOAM writes none: a restart seeds them afresh
    else if (type == "turbulentDFSEMInlet" || type == "turbulentDigitalFilterInlet" || type == "turbulentInlet")
    {
        wordEntry(os, 8, "type", type);
        std::vector<const char*> keys;
        std::vector<const char*> subs;
        if (type == "turbulentDFSEMInlet")
        {
            keys = {"delta", "d", "kappa", "Uref", "Lref", "scale", "m", "nCellPerEddy", "writeEddies"};
            subs = {"U", "R", "L"};
        }
        else if (type == "turbulentDigitalFilterInlet")
        {
            keys = {"AMIMethod", "requireMatch", "reverseTarget", "lowWeightCorrection", "restartUncoveredSourceFace",
                    "fsm", "n", "L", "kernelType"};
            subs = {"mean", "R", "coordinateSystem"};
        }
        else
        {
            keys = {"fluctuationScale", "referenceField", "alpha"};
        }
        echoPatchEntries(os, *pd, keys, subs);
        if (type == "turbulentInlet" && !leaf(*pd, "alpha"))
        {
            // write() emits alpha whatever the dictionary said (turbulentInletFvPatchField.C:196): its default
            wordEntry(os, 8, "alpha", "0.1");
        }
        listEntry(os, 8, "value", value, precision);
    }
    else
    {
        refuseWrite(field, p, "its condition `" + type + "` has no transcribed write()");
    }
    os << "    }\n";
}

} // namespace


InterWriter::InterWriter(
    const std::string& caseDir,
    const std::string& startDir,
    const std::vector<FvPatch>& patches,
    const std::string& phase1Name)
  : caseDir_(caseDir),
    startDir_(startDir),
    patches_(patches),
    phase1_(phase1Name)
{
    const FoamDict cd = readDict(caseDir + "/system/controlDict");

    // Time::writeControlNames (Time.C:63-73). clockTime and cpuTime write on elapsed seconds, which no two
    // runs share; brae does not implement them and says so rather than never writing.
    control_ = cd.wordOr("writeControl", "timeStep");
    if (control_ != "timeStep" && control_ != "runTime" && control_ != "adjustable"
     && control_ != "adjustableRunTime" && control_ != "none")
    {
        throw std::runtime_error(
            "brae interFoam: controlDict's writeControl `" + control_ + "` is not written by brae -- "
            "timeStep, runTime, adjustable(RunTime) and none are. OpenFOAM's clockTime and cpuTime write "
            "on elapsed seconds (Time.C:1132-1160).");
    }
    // TimeIO.C:284-297: writeInterval, else writeFrequency, else fatal
    const bool haveInterval = cd.find("writeInterval") || cd.find("writeFrequency");
    if (control_ != "none" && !haveInterval)
    {
        throw std::runtime_error(
            "brae interFoam: controlDict has no writeInterval (nor writeFrequency). OpenFOAM stops on it "
            "(TimeIO.C:284-297).");
    }
    interval_ = cd.find("writeInterval") ? cd.scalarOr("writeInterval", scalar(0))
                                         : cd.scalarOr("writeFrequency", scalar(0));
    if (control_ == "timeStep" && interval_ < scalar(1))
    {
        throw std::runtime_error(
            "brae interFoam: `writeControl timeStep` with writeInterval " + fmt(interval_, 6)
            + " -- OpenFOAM stops on an interval below one step (TimeIO.C:286-293).");
    }
    if ((control_ == "runTime" || control_ == "adjustable" || control_ == "adjustableRunTime")
     && !(interval_ > scalar(0)))
    {
        throw std::runtime_error("brae interFoam: writeControl `" + control_ + "` needs a positive writeInterval.");
    }
    purge_ = std::max(0, cd.intOr("purgeWrite", 0));
    precision_ = cd.intOr("writePrecision", 6);
    // IOstreamOption::compressionEnum: Switch::find of the word, anything else warned and left off (IOstreamOption.C:
    // 165-195, TimeIO.C:392-398)
    const std::string comp = cd.wordOr("writeCompression", "off");
    if (FoamDict::switchWordsByHand())
    {
        compress_ = (comp == "on" || comp == "true" || comp == "yes" || comp == "compressed");
    }
    else
    {
        // get<word> (TimeIO.C:395-396): a number is not a word, and OpenFOAM stops (wordIO.C:66-80)
        if (FoamDict::notWordToken(comp))
        {
            throw std::runtime_error("brae interFoam: controlDict's `writeCompression " + comp + "` is a number. OpenFOAM "
                                     "reads the entry as a word and stops: \"Wrong token type - expected word, found\"");
        }
        const int sw = ofSwitchToken(comp);
        compress_ = sw == 1;
        if (sw < 0)
        {
            std::printf("  writeCompression '%s' is not a switch: OpenFOAM warns \"Unknown compression specifier\" "
                        "and writes uncompressed, as here\n", comp.c_str());
        }
    }
    // `writeFormat binary`: every field's scalar and vector lists, and the points, are written as their own
    // bytes (binaryLists, binaryFile). brae wrote ascii at writePrecision whatever the entry said until
    // 2026-10-07 -- readable, since OpenFOAM takes a file's format from its own header
    // (IOobjectReadHeader.C:51), but larger and not exact; five shipped tutorials ask for binary. And OpenFOAM
    // switches compression off for binary (TimeIO.C:392-420).
    //   BRAE_CONTROL_WRITE_BINARY_AS_ASCII=1: ascii again, with the notice it carried -- the gate's other arm.
    if (cd.wordOr("writeFormat", "ascii") == "binary")
    {
        compress_ = false;
        if (std::getenv("BRAE_CONTROL_WRITE_BINARY_AS_ASCII") != nullptr)
        {
            noticeApproximated(
                "controlDict writeFormat binary",
                "brae writes ascii at writePrecision " + std::to_string(precision_)
                    + ", labelled `format ascii;` so OpenFOAM reads it; not bit-exact as binary would be");
        }
        else
        {
            binary_ = true;
            std::printf("  write: writeFormat binary -- every field's lists and the points are written as their "
                        "own bytes; a file of labels (owner, faces, the levels) and a dictionary stay text, "
                        "labelled ascii\n");
        }
    }
    timeFormat_ = cd.wordOr("timeFormat", "general");
    if (timeFormat_ != "general" && timeFormat_ != "fixed" && timeFormat_ != "scientific")
    {
        throw std::runtime_error("brae interFoam: controlDict timeFormat `" + timeFormat_
                                 + "` -- OpenFOAM knows general, fixed and scientific (IOstreamOption.H:102-110).");
    }
    timePrecision_ = cd.intOr("timePrecision", 6);
    // Time's own two, as setControls leaves them: the step the run begins with (startDeltaT) in both
    deltaTSave_ = startDeltaT(cd, startDir, cd.scalarOr("deltaT", scalar(0)));
    deltaT0_ = deltaTSave_;

    if (const FoamDict* fns = cd.subDict("functions"))
    {
        if (!fns->subs.empty())
        {
            std::string names;
            for (const auto& s : fns->subs)
            {
                names += (names.empty() ? "" : ", ") + s.first;
            }
            noticeIgnored(
                "controlDict functions",
                "brae runs no function objects (" + names + "): their postProcessing/ output and the fields "
                "they write are not produced; the solution depends on them in the time step alone, where "
                "an object's adjustableRunTime write times trim it, and that is kept");
        }
    }

    // A RESTART continues OpenFOAM's time index and cumulative continuity error from the start directory
    // (Time.C:304-307, initContinuityErrs.H:40-52) -- the index is the case's, InterFields::startTimeIndex,
    // which the loops hand the write schedule -- and its step, the stored deltaT under adjustTimeStep
    // (startDeltaT above; the case reader takes the same number for the loops).
    const std::string startAlphaOld = startDir + "/alpha." + phase1Name + "_0";
    startHoldsAlphaOld_ = fs::exists(startAlphaOld) || fs::exists(startAlphaOld + ".gz");
    const std::string cce = startDir + "/uniform/cumulativeContErr";
    if (fs::exists(cce) || fs::exists(cce + ".gz"))
    {
        const FoamDict cd2 = readDict(fs::exists(cce) ? cce : cce + ".gz");
        cumulativeContErr_ = cd2.scalarOr("value", scalar(0));
    }
}

bool InterWriter::startHolds(const std::string& file) const
{
    const std::string path = startDir_ + "/" + file;
    return fs::exists(path) || fs::exists(path + ".gz");
}

void InterWriter::noteAlphaOldCreation(const GeometricField<scalar>& alpha1)
{
    if (oldLevelNoted_)
    {
        return;
    }
    oldLevelGrad_.assign(alpha1.boundary.size(), std::vector<scalar>());
    for (std::size_t pi = 0; pi < alpha1.boundary.size(); ++pi)
    {
        const fvPatchField<scalar>& bc = *alpha1.boundary[pi];
        if (bc.contactAngleTheta0() >= scalar(0) && bc.refGradPtr())
        {
            oldLevelGrad_[pi] = *bc.refGradPtr();
        }
    }
    oldLevelNoted_ = true;
}

void InterWriter::noteAlphaOldFromStart(
    const std::string& alphaName,
    const std::vector<FvPatch>& patches,
    label nCells)
{
    const FieldData<scalar> stored = readField<scalar>(startDir_ + "/" + alphaName + "_0");
    GeometricField<scalar> level = buildField<scalar>(stored, patches, nCells);
    // the patches' construction: see ConstantAlphaContactAnglePatchField::evaluate, its first call
    level.evaluateBoundary();
    oldLevelGrad_.assign(level.boundary.size(), std::vector<scalar>());
    for (std::size_t pi = 0; pi < level.boundary.size(); ++pi)
    {
        const fvPatchField<scalar>& bc = *level.boundary[pi];
        if (bc.contactAngleTheta0() >= scalar(0) && bc.refGradPtr())
        {
            oldLevelGrad_[pi] = *bc.refGradPtr();
        }
    }
    oldLevelNoted_ = true;
}

void InterWriter::refuseAtFirstWrite(
    const std::string& file,
    const std::string& why)
{
    refused_.emplace_back(file, why);
    std::fprintf(stderr, "brae interFoam: %s will not be written (%s) -- the run stops at its first write "
                         "time rather than leave it out\n", file.c_str(), why.c_str());
}

bool InterWriter::isWriteTime(
    label timeIndex,
    bool runTimeIndexMoved) const
{
    if (control_ == "timeStep")
    {
        // Time.C:1111-1113, on the ABSOLUTE index -- a restart continues it
        const label n = static_cast<label>(interval_);
        return (timeIndex % n) == 0;
    }
    if (control_ == "none")
    {
        return false;
    }
    return runTimeIndexMoved;
}

void InterWriter::stepTaken(scalar deltaT)
{
    // a write that failed behind the last steps stops the run here, at the first step boundary after it ended
    pollWrite();
    // Time::operator++ (Time.C:1059-1060): deltaT0_ = deltaTSave_; deltaTSave_ = deltaT_
    deltaT0_ = deltaTSave_;
    deltaTSave_ = deltaT;
}

void InterWriter::addContinuityError(
    scalar deltaT,
    const std::vector<scalar>& divPhi,
    const std::vector<scalar>& V)
{
    // continuityErrs.H: globalContErr = deltaT*contErr.weightedAverage(V) (DimensionedField.C
    // weightedAverage: gSum(V*f)/gSum(V) where gSum(V) > SMALL)
    scalar sumV = 0;
    scalar sumVf = 0;
    for (std::size_t c = 0; c < divPhi.size() && c < V.size(); ++c)
    {
        sumV += V[c];
        sumVf += V[c]*divPhi[c];
    }
    if (sumV > kSmall)
    {
        cumulativeContErr_ += deltaT*(sumVf/sumV);
    }
}

std::string InterWriter::timeName(
    scalar t,
    int precision) const
{
    // Time::timeName (Time.C:721-728)
    std::ostringstream buf;
    if (timeFormat_ == "fixed")
    {
        buf.setf(std::ios_base::fixed, std::ios_base::floatfield);
    }
    else if (timeFormat_ == "scientific")
    {
        buf.setf(std::ios_base::scientific, std::ios_base::floatfield);
    }
    buf.precision(precision);
    buf << t;
    return buf.str();
}

// WHICH FILES ARE BINARY under `writeFormat binary`: the ones whose lists are numbers -- a field of any kind,
// and a bare vectorField (points, points0). Their scalar and vector lists are the values' own bytes, exact.
// NOT the files of labels (owner, neighbour, faces, cellLevel, the zones), which this writer builds as text
// and labels `ascii`: an integer loses nothing as text, and OpenFOAM reads each file by its own header
// (IOobjectReadHeader.C:51). Nor a dictionary (uniform/time, a motion state), which holds no list.
bool InterWriter::binaryFile(const std::string& className) const
{
    if (!binary_)
    {
        return false;
    }
    // ...and a field's INTERNAL part alone -- `volScalarField::Internal`, which is V0 (fvMesh.C:306-318 reads it
    // back whenever the file is there): a DimensionedField, written in the time's format like any field. Its
    // name does not END in `Field`, so its header said ascii above a list written as bytes.
    const auto endsWith = [&](const std::string& tail)
    {
        return className.size() > tail.size()
            && className.compare(className.size() - tail.size(), tail.size(), tail) == 0;
    };
    //   BRAE_CONTROL_WRITE_V0_ASCII_HEADER=1: a gate's CONTROL, deliberately wrong -- `Field` alone.
    static const bool internalAsText = std::getenv("BRAE_CONTROL_WRITE_V0_ASCII_HEADER") != nullptr;
    const bool field = endsWith("Field") || (endsWith("Field::Internal") && !internalAsText);
    const bool geometric = className.compare(0, 3, "vol") == 0 || className.compare(0, 7, "surface") == 0
                        || className.compare(0, 5, "point") == 0;
    return field && (geometric || className == "vectorField");
}

std::string InterWriter::header(
    const std::string& className,
    const std::string& location,
    const std::string& object) const
{
    return header(className, location, object, "", "");
}

// ...with the two header entries a mesh file can carry (IOobjectWriteHeader.C:164-190): `note` between
// arch and class (owner and neighbour: polyMeshInitMesh.C:96-105), `meta` after object (a ZoneMesh with
// names: ZoneMesh.C:1058-1069, a dictionary re-emitted, so its list is `N ( a b )`).
std::string InterWriter::header(
    const std::string& className,
    const std::string& location,
    const std::string& object,
    const std::string& note,
    const std::string& metaNames) const
{
    std::ostringstream os;
    os << "/*--------------------------------*- C++ -*----------------------------------*\\\n"
          "| =========                 |                                                 |\n"
          "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n"
          "|  \\\\    /   O peration     | Version:  2412                                  |\n"
          "|   \\\\  /    A nd           | Website:  www.openfoam.com                      |\n"
          "|    \\\\/     M anipulation  |                                                 |\n"
          "\\*---------------------------------------------------------------------------*/\n"
          "FoamFile\n{\n"
          "    version     2.0;\n"
          "    format      " << (binaryFile(className) ? "binary" : "ascii") << ";\n"
          "    arch        \"LSB;label=32;scalar=64\";\n";
    if (!note.empty())
    {
        os << "    note        \"" << note << "\";\n";
    }
    os << "    class       " << className << ";\n";
    os << "    location    \"" << location << "\";\n";
    os << "    object      " << object << ";\n";
    if (!metaNames.empty())
    {
        os << "    meta\n    {\n        names           " << metaNames << ";\n    }\n";
    }
    os << "}\n// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n";
    return os.str();
}

void InterWriter::emit(
    const std::string& path,
    const std::string& text,
    bool compressible) const
{
    pending_.push_back(PendingFile{path, text, compressible});
}

namespace {

// one file onto the disk; `gz`: the run compresses and this file is one OpenFOAM compresses
void writeFileTo(
    const std::string& path,
    const std::string& text,
    bool gz)
{
    // fstreamPointers.C:147-170: a compressed write goes to <file>.gz and removes the plain file, and the
    // other way round, so a directory never holds both
    const std::string target = gz ? path + ".gz" : path;
    std::error_code ec;
    fs::remove(gz ? path : path + ".gz", ec);
    if (gz)
    {
        gzFile f = gzopen(target.c_str(), "wb");
        if (!f)
        {
            throw std::runtime_error("brae interFoam writer: cannot write " + target);
        }
        const int n = gzwrite(f, text.data(), static_cast<unsigned>(text.size()));
        gzclose(f);
        if (n != static_cast<int>(text.size()))
        {
            throw std::runtime_error("brae interFoam writer: short write to " + target);
        }
        return;
    }
    std::ofstream out(target, std::ios::binary);
    out << text;
    if (!out)
    {
        throw std::runtime_error("brae interFoam writer: cannot write " + target);
    }
}

}   // namespace

void InterWriter::writeFile(
    const std::string& path,
    const std::string& text,
    bool compressible) const
{
    writeFileTo(path, text, compress_ && compressible);
}

// motionScale: a pointScalarField made with the default `calculated` patch type, which a constraint patch turns
// into its own (pointPatchField::New), dimensionless, its internal field the cosine blend built on points0
// (sixDoFRigidBodyMotionSolver.C:116-149). Written in the run's own format: a binary run is refused at its first
// write (writeSixDoF), so nothing is written here for one.
void InterWriter::writeMotionScale(const SixDoFMeshMotion& sb) const
{
    if (binary_)
    {
        return;
    }
    const std::vector<scalar>& scale = sb.scale();
    const std::string location = fs::path(startDir_).filename().string();
    std::ostringstream os;
    os << header("pointScalarField", location, "motionScale");
    keyword(os, 0, "dimensions");
    os << "[0 0 0 0 0 0 0];\n\n";
    listEntry(os, 0, "internalField", scale, precision_);
    os << "\nboundaryField\n{\n";
    for (const FvPatch& p : patches_)
    {
        // pointPatchDist refuses a coupled patch (point_patch_dist_cpp.cu), so the constraint types left are
        // the uncoupled ones
        const bool constraint = p.type == "empty" || p.type == "symmetryPlane" || p.type == "symmetry"
                                || p.type == "wedge";
        os << "    " << p.name << "\n    {\n";
        wordEntry(os, 8, "type", constraint ? p.type : std::string("calculated"));
        os << "    }\n";
    }
    os << "}\n\n\n// ************************************************************************* //\n";
    writeFile(startDir_ + "/motionScale", os.str(), true);
}

// WHAT A WRITE LEAVES FOR THE OTHER THREAD: the files' text with a marker where each long list goes, the
// lists' values (copies -- see DeferredList), and the directories purgeWrite removes once the files exist.
// Nothing in it points into the solver's state or the writer's.
struct InterWriter::Job
{
    struct File
    {
        std::string path;
        std::string text;
        bool gz = false;
    };
    std::string dir;
    std::vector<File> files;
    std::vector<DeferredList> lists;
    std::vector<std::string> remove;
    // how many threads render the lists: 1 inside the step (the old path), several behind it
    unsigned threads = 1;
};

namespace {

// the job, run: each list rendered (the same `fmt` the in-step path uses, value by value), each file's
// markers replaced, then the directory -- which appears only now, every file of it built -- and the removals
template <typename JobT>
std::pair<double, double> flushJob(JobT& job)
{
    const auto t0 = std::chrono::steady_clock::now();
    // THE LISTS ARE RENDERED IN PIECES, SIDE BY SIDE. A piece is a run of one list's values and its text is
    // those values' lines, whoever renders it and when; a list's text is its pieces in order. MEASURED with one
    // thread: 370 ms a write on waveMakerPiston (56,000 cells) and 2.7 s on RAS/DTCHull (845,536), against
    // steps of 54 and 330 ms -- a write still in flight when the next one came made the solver wait.
    struct Piece
    {
        std::size_t list = 0;
        std::size_t from = 0;
        std::size_t to = 0;
        std::string text;
    };
    constexpr std::size_t kPieceValues = 16384;
    std::vector<Piece> pieces;
    for (std::size_t i = 0; i < job.lists.size(); ++i)
    {
        const DeferredList& d = job.lists[i];
        const std::size_t n = d.isVector ? d.vectors.size() : (d.aliased ? d.aliased->size() : d.scalars.size());
        for (std::size_t from = 0; from < n; from += kPieceValues)
        {
            pieces.push_back(Piece{i, from, std::min(n, from + kPieceValues), std::string()});
        }
    }
    std::atomic<std::size_t> nextPiece{0};
    std::exception_ptr failed;
    std::atomic<bool> anyFailed{false};
    const auto renderPieces = [&]()
    {
        try
        {
            for (std::size_t k = nextPiece.fetch_add(1); k < pieces.size(); k = nextPiece.fetch_add(1))
            {
                Piece& p = pieces[k];
                const DeferredList& d = job.lists[p.list];
                if (d.binary)
                {
                    // the values' own bytes: a vector is its three scalars side by side
                    static_assert(sizeof(vector) == 3*sizeof(scalar), "a vector is three scalars");
                    const char* bytes = d.isVector
                        ? reinterpret_cast<const char*>(d.vectors.data())
                        : reinterpret_cast<const char*>((d.aliased ? *d.aliased : d.scalars).data());
                    const std::size_t width = d.isVector ? sizeof(vector) : sizeof(scalar);
                    p.text.assign(bytes + p.from*width, (p.to - p.from)*width);
                    // BRAE_CONTROL_WRITE_BINARY_SHIFTED=1: a gate's CONTROL, deliberately wrong -- every
                    // piece's bytes moved up one scalar, the first taking the last's place: a file of the
                    // right size and the wrong values
                    static const bool shifted = std::getenv("BRAE_CONTROL_WRITE_BINARY_SHIFTED") != nullptr;
                    if (shifted && p.text.size() > sizeof(scalar))
                    {
                        std::rotate(p.text.begin(), p.text.begin() + sizeof(scalar), p.text.end());
                    }
                }
                else if (d.isVector)
                {
                    listLines(p.text, d.vectors, p.from, p.to, d.precision);
                }
                else
                {
                    listLines(p.text, d.aliased ? *d.aliased : d.scalars, p.from, p.to, d.precision);
                }
            }
        }
        catch (...)
        {
            if (!anyFailed.exchange(true))
            {
                failed = std::current_exception();
            }
        }
    };
    {
        std::vector<std::thread> others;
        for (unsigned t = 1; t < job.threads && t < pieces.size(); ++t)
        {
            others.emplace_back(renderPieces);
        }
        renderPieces();
        for (std::thread& t : others)
        {
            t.join();
        }
    }
    if (anyFailed)
    {
        std::rethrow_exception(failed);
    }
    std::vector<std::string> rendered(job.lists.size());
    for (Piece& p : pieces)
    {
        rendered[p.list] += p.text;
        p.text = std::string();
    }
    std::vector<int> used(job.lists.size(), 0);
    for (auto& f : job.files)
    {
        if (f.text.find(kMarkerOpen) == std::string::npos) continue;
        std::string out;
        std::size_t at = 0;
        while (true)
        {
            const std::size_t open = f.text.find(kMarkerOpen, at);
            if (open == std::string::npos)
            {
                out.append(f.text, at, std::string::npos);
                break;
            }
            const std::size_t close = f.text.find(kMarkerClose, open);
            const std::size_t index = close == std::string::npos
                                    ? job.lists.size()
                                    : static_cast<std::size_t>(std::strtoul(f.text.c_str() + open + 1, nullptr, 10));
            if (index >= job.lists.size())
            {
                throw std::runtime_error("brae interFoam writer: " + f.path + " holds a list marker with no list");
            }
            out.append(f.text, at, open - at);
            out += rendered[index];
            ++used[index];
            at = close + 1;
        }
        f.text.swap(out);
    }
    for (std::size_t i = 0; i < used.size(); ++i)
    {
        // a list built and not written, or written twice, is a file that is not what write() built
        if (used[i] != 1)
        {
            throw std::runtime_error("brae interFoam writer: list " + std::to_string(i) + " of " + job.dir
                                     + " went into " + std::to_string(used[i]) + " places, not one");
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    // BRAE_CONTROL_WRITE_FAIL_IN_BACKGROUND=1 fails here, every file built and none written -- the gate
    // asserts the run stops, says so, and leaves no time directory
    if (std::getenv("BRAE_CONTROL_WRITE_FAIL_IN_BACKGROUND") != nullptr)
    {
        throw std::runtime_error("brae interFoam writer: BRAE_CONTROL_WRITE_FAIL_IN_BACKGROUND fails " + job.dir
                                 + " with its " + std::to_string(job.files.size()) + " files built");
    }
    // every file is built: only now does the time directory appear
    for (const auto& f : job.files)
    {
        std::error_code ec;
        fs::create_directories(fs::path(f.path).parent_path(), ec);
        if (ec)
        {
            throw std::runtime_error("brae interFoam writer: cannot create the directory of " + f.path + ": "
                                     + ec.message());
        }
        writeFileTo(f.path, f.text, f.gz);
    }
    for (const std::string& d : job.remove)
    {
        std::error_code rec;
        fs::remove_all(d, rec);
    }
    const auto t2 = std::chrono::steady_clock::now();
    return {std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count()};
}

}   // namespace

// the write in flight, waited for: its times to the phase table, its exception to the caller
void InterWriter::settle()
{
    if (held_)
    {
        // (the aliased control: the job runs here, on the solver's thread, when the NEXT write or the end of
        // the run waits for it -- steps after it was built)
        const std::shared_ptr<Job> job = std::move(held_);
        held_.reset();
        flushJob(*job);
    }
    if (!inFlight_.valid()) return;
    const BackgroundTimes t = inFlight_.get();
    interPhase::charge("write (background, not the step's time): the lists formatted", t.lists, 1);
    interPhase::charge("write (background, not the step's time): the files to disk", t.disk, 1);
}

// ...and without waiting: only where it has ended (the control's held job stays held until something waits)
void InterWriter::pollWrite()
{
    if (inFlight_.valid() && inFlight_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
    {
        settle();
    }
}

void InterWriter::finish()
{
    settle();
}

InterWriter::~InterWriter()
{
    try
    {
        settle();
    }
    catch (const std::exception& e)
    {
        // a loop that returned without finish(), or one already unwinding: said, never dropped
        std::fprintf(stderr, "brae interFoam writer: a time directory was not written: %s\n", e.what());
        if (std::uncaught_exceptions() == 0)
        {
            std::terminate();
        }
    }
}

const InterWriter::Template& InterWriter::templateFor(const std::string& fieldName)
{
    auto it = templates_.find(fieldName);
    if (it != templates_.end())
    {
        return it->second;
    }
    Template t;
    std::string path = startDir_ + "/" + fieldName;
    if (!fs::exists(path) && fs::exists(path + ".gz"))
    {
        path += ".gz";
    }
    if (fs::exists(path))
    {
        const FoamDict d = readDict(path);
        if (const FoamDict* b = d.subDict("boundaryField"))
        {
            t.boundary = *b;
        }
        const std::vector<std::string>* dims = d.find("dimensions");
        if (dims)
        {
            std::string joined;
            for (const std::string& s : *dims)
            {
                joined += (joined.empty() ? "" : " ") + s;
            }
            // `[0 1 -1 0 0 0 0]` whatever the tokenizer did with the brackets
            std::string inner;
            for (char c : joined)
            {
                if (c != '[' && c != ']')
                {
                    inner += c;
                }
            }
            std::istringstream in(inner);
            std::string tok;
            std::string out;
            while (in >> tok)
            {
                out += (out.empty() ? "" : " ") + tok;
            }
            t.dimensions = "[" + out + "]";
        }
        t.present = true;
    }
    return templates_.emplace(fieldName, std::move(t)).first->second;
}

namespace {

template <typename T>
std::string volFieldText(
    const std::string& head,
    const std::string& dimensions,
    const std::string& field,
    const std::vector<T>& internal,
    const std::vector<FvPatch>& patches,
    const FoamDict* boundary,
    const std::vector<std::unique_ptr<fvPatchField<T>>>& bcs,
    const std::vector<std::vector<T>>* derived,
    const std::vector<std::vector<T>>* stored,
    const std::vector<std::vector<T>>* storedGradient,
    int precision,
    const std::string& sourcePath)
{
    std::ostringstream os;
    os << head;
    keyword(os, 0, "dimensions");
    os << dimensions << ";\n\n";
    listEntry(os, 0, "internalField", internal, precision);
    os << "\nboundaryField\n{\n";
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        const FoamDict* pd = boundary ? patchDict(*boundary, p) : nullptr;
        if (pi >= bcs.size() || !bcs[pi])
        {
            refuseWrite(field, p, "the solver holds no patch object for it");
        }
        volPatch(
            os,
            field,
            p,
            pd,
            *bcs[pi],
            derived ? &(*derived)[pi] : nullptr,
            stored ? &(*stored)[pi] : nullptr,
            (storedGradient && pi < storedGradient->size() && !(*storedGradient)[pi].empty())
                ? &(*storedGradient)[pi]
                : nullptr,
            precision,
            sourcePath);
    }
    os << "}\n\n\n// ************************************************************************* //\n";
    return os.str();
}

// A surface field's file: phi and alphaPhi0 (fluxes, `oriented`, DimensionedFieldIO.C:160-163), meshPhi
// (oriented too) and Uf (a surfaceVectorField, not oriented). Empty patches write their type alone
// (emptyFvsPatchField.C); every other patch its constraint type or `calculated` and the value
// (calculatedFvsPatchField.C, coupledFvsPatchField.C, wedgeFvsPatchField.C, symmetryPlaneFvsPatchField.C).
template <typename Field>
std::string surfaceFieldText(
    const std::string& head,
    const Field& f,
    const std::string& dimensions,
    bool oriented,
    const std::vector<FvPatch>& patches,
    int precision)
{
    std::ostringstream os;
    os << head;
    keyword(os, 0, "dimensions");
    os << dimensions << ";\n\n";
    if (oriented)
    {
        keyword(os, 0, "oriented");
        os << "oriented;\n\n";
    }
    listEntry(os, 0, "internalField", f.internal, precision);
    os << "\nboundaryField\n{\n";
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        os << "    " << p.name << "\n    {\n";
        if (p.type == "empty")
        {
            wordEntry(os, 8, "type", "empty");
        }
        else
        {
            const bool constraint = (p.type == "wedge" || p.type == "symmetryPlane" || p.type == "symmetry"
                                  || p.type == "cyclic" || isCyclicAMIFv(p.type) || p.type == "cyclicACMI");
            wordEntry(os, 8, "type", constraint ? constraintFieldType(p.type) : std::string("calculated"));
            const std::vector<typename std::decay<decltype(f.internal[0])>::type> none;
            listEntry(os, 8, "value", pi < f.boundary.size() ? f.boundary[pi] : none, precision);
        }
        os << "    }\n";
    }
    os << "}\n\n\n// ************************************************************************* //\n";
    return os.str();
}

// A volume field the scheme built itself -- CrankNicolson's ddt0: `calculated` with its value on every patch
// (DDt0Field's creating constructor takes the default patch type, CrankNicolsonDdtScheme.C:67-83), the
// type alone on an empty one. The constraint types are refused at start-up (registerUnwritten).
template <typename T>
std::string calculatedVolFieldText(
    const std::string& head,
    const std::string& dimensions,
    const std::string& field,
    const std::vector<T>& internal,
    const std::vector<std::vector<T>>& boundary,
    const std::vector<FvPatch>& patches,
    int precision)
{
    if (boundary.size() != patches.size())
    {
        throw std::runtime_error("brae interFoam writer: " + field + " holds no patch values");
    }
    // BRAE_CONTROL_CN_DDT0_CELLS_ONLY=1 writes the patches as the scheme's cells-only form left them, zero
    // -- the write gate's control on ddt0's patch half
    const bool cellsOnly = std::getenv("BRAE_CONTROL_CN_DDT0_CELLS_ONLY") != nullptr;
    std::ostringstream os;
    os << head;
    keyword(os, 0, "dimensions");
    os << dimensions << ";\n\n";
    listEntry(os, 0, "internalField", internal, precision);
    os << "\nboundaryField\n{\n";
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        os << "    " << p.name << "\n    {\n";
        if (p.type == "empty")
        {
            wordEntry(os, 8, "type", "empty");
        }
        else
        {
            wordEntry(os, 8, "type", "calculated");
            const std::vector<T> zero(cellsOnly ? boundary[pi].size() : 0, T{});
            listEntry(os, 8, "value", cellsOnly ? zero : boundary[pi], precision);
        }
        os << "    }\n";
    }
    os << "}\n\n\n// ************************************************************************* //\n";
    return os.str();
}

} // namespace

template <typename T>
std::string InterWriter::fieldText(
    const std::string& className,
    const std::string& location,
    const std::string& field,
    const std::string& templateName,
    const std::vector<T>& cells,
    const std::vector<std::unique_ptr<fvPatchField<T>>>& bcs,
    const std::vector<std::vector<T>>* derived,
    const std::vector<std::vector<T>>* stored,
    const std::vector<std::vector<T>>* storedGradient)
{
    const Template& t = templateFor(templateName);
    // a derived field takes the template's dimensions and nothing of its patches
    const FoamDict* boundary = (!derived && t.present) ? &t.boundary : nullptr;
    return volFieldText<T>(
        header(className, location, field),
        t.dimensions,
        field,
        cells,
        patches_,
        boundary,
        bcs,
        derived,
        stored,
        storedGradient,
        precision_,
        startDir_ + "/" + templateName);
}

template <typename T>
void InterWriter::probeConditions(
    const std::string& field,
    const GeometricField<T>& fld)
{
    if (!templateFor(field).present)
    {
        return;
    }
    try
    {
        fieldText<T>(
            "volField",
            "probe",
            field,
            field,
            std::vector<T>(),
            fld.boundary,
            nullptr,
            nullptr,
            nullptr);
    }
    catch (const std::runtime_error& e)
    {
        refuseAtFirstWrite(field, e.what());
    }
}

void InterWriter::write(const InterWriteState& s)
{
    if (!refused_.empty())
    {
        std::string list;
        for (const auto& r : refused_)
        {
            list += "\n  " + r.first + ": " + r.second;
        }
        throw std::runtime_error(
            "this is a write time, and OpenFOAM would write files brae does not write for "
            "this case:" + list + "\nStopping here rather than leave a time directory OpenFOAM could not "
            "restart from.");
    }
    if (!s.alpha1 || !s.U || !s.p_rgh || !s.p || !s.pBoundary || !s.phi || !s.alphaPhi0)
    {
        throw std::runtime_error("brae interFoam writer: a field the time directory needs was not handed in.");
    }

    // ONE WRITE AT A TIME: the one before is waited for (and what it threw is thrown here), so the directories
    // appear in order and no more than one time's text is ever held
    static const bool inStep = std::getenv("BRAE_CONTROL_WRITE_IN_STEP") != nullptr;
    // BRAE_CONTROL_WRITE_ALPHA_ALIASED=1 is a gate's CONTROL, deliberately wrong, where the loop hands alpha's
    // own cells (the host loop; the device loop hands a download that is gone a step later, and is left alone):
    // alpha's list is NOT copied and the job is run when the next write waits for it, so the file holds a
    // later step's alpha -- what a background write without its copies would do, made repeatable
    static const bool aliasControl = std::getenv("BRAE_CONTROL_WRITE_ALPHA_ALIASED") != nullptr;
    {
        interPhase::Nested waited("write: waiting for the write before");
        settle();
    }
    static bool said = false;
    if (!said)
    {
        said = true;
        std::printf(inStep
            ? "  write: a time directory is formatted and written inside the step (BRAE_CONTROL_WRITE_IN_STEP)\n"
            : "  write: a time directory's long lists are formatted and its files written in the background, "
              "while the next steps run; BRAE_CONTROL_WRITE_IN_STEP=1 does both inside the step\n");
        if (aliasControl && !inStep)
        {
            std::printf("  *** CONTROL MODE: alpha's list is not copied for the background write, which is made "
                        "at the next write. This run is deliberately wrong. ***\n");
        }
    }
    DeferredLists lists;
    const bool alphaIsLive = !s.alpha1Cells || s.alpha1Cells == &s.alpha1->internal;
    lists.alias = (aliasControl && !inStep && alphaIsLive) ? &s.alpha1->internal : nullptr;
    struct StopDeferring
    {
        ~StopDeferring()
        {
            deferring = nullptr;
        }
    } stopDeferring;
    // (a binary list's bytes always go through a marker, in the step too: binaryLists)
    deferring = (inStep && !binary_) ? nullptr : &lists;
    struct BinaryLists
    {
        ~BinaryLists()
        {
            binaryLists = false;
        }
    } stopBinaryLists;
    binaryLists = binary_;
    std::optional<interPhase::Nested> built;
    built.emplace("write: the files built (their long lists copied, not formatted)");

    // Time::operator++'s precision raise (Time.C:1189-1266): the name must read back as the previous time
    // plus the step, to within 10^-precision (or a tenth of the step, or SMALL)
    std::string name = timeName(s.time, timePrecision_);
    {
        const scalar oldTimeValue = s.time - s.deltaT;
        const scalar userDeltaT = s.time - (s.time - s.deltaT);
        const scalar timeTol =
            std::max(std::min(std::pow(scalar(10), -timePrecision_), scalar(0.1)*userDeltaT), kSmall);
        auto off = [&](const std::string& n)
        {
            const scalar v = static_cast<scalar>(std::strtod(n.c_str(), nullptr));
            return std::fabs(v - oldTimeValue - userDeltaT) > timeTol;
        };
        const int oldPrecision = timePrecision_;
        while (timePrecision_ < kMaxTimePrecision && off(name))
        {
            ++timePrecision_;
            name = timeName(s.time, timePrecision_);
        }
        if (timePrecision_ != oldPrecision)
        {
            std::fprintf(stderr, "brae interFoam: increased the timePrecision from %d to %d to distinguish "
                                 "between timeNames at time %s\n", oldPrecision, timePrecision_, name.c_str());
        }
    }

    const std::string dir = caseDir_ + "/" + name;
    pending_.clear();

    // uniform/time first, always ascii and never compressed (TimeIO.C:508-539)
    {
        std::ostringstream os;
        os << header("dictionary", name + "/uniform", "time");
        keyword(os, 0, "value");
        os << timeName(s.time, kMaxTimePrecision) << ";\n\n";
        keyword(os, 0, "name");
        os << "\"" << name << "\";\n\n";
        keyword(os, 0, "index");
        os << s.timeIndex << ";\n\n";
        scalarEntry(os, 0, "deltaT", s.deltaT, precision_);
        os << "\n";
        scalarEntry(os, 0, "deltaT0", deltaT0_, precision_);
        os << "\n\n// ************************************************************************* //\n";
        emit(dir + "/uniform/time", os.str(), false);
    }

    const std::string alphaName = "alpha." + phase1_;
    emit(
        dir + "/" + alphaName,
        fieldText<scalar>(
            "volScalarField",
            name,
            alphaName,
            alphaName,
            s.alpha1Cells ? *s.alpha1Cells : s.alpha1->internal,
            s.alpha1->boundary,
            nullptr,
            nullptr,
            nullptr),
        true);
    if (alphaOld_)
    {
        if (!s.alpha1OldCells || !s.alpha1OldBoundary || !s.alpha1SubCycleBoundary)
        {
            throw std::runtime_error(
                "brae interFoam writer: alpha is sub-cycled and the loop handed no old-level state for "
                + alphaName + "_0");
        }
        if (!oldLevelNoted_)
        {
            throw std::runtime_error(
                "brae interFoam writer: " + alphaName + "_0's creation state (the contact-angle gradient) was "
                "never recorded");
        }
        // The old level's patches after the step: the sub-cycle's storeOldTime force-copies alpha into
        // it at every sub-cycle, patches included (GeometricField.C:932), and ~subCycleField restores it
        // with `gf0_ = gf_0_` (subCycle.H:89-99) -- each patch's OWN operator=, which is
        //   a copy of the step's start on an assigning patch (fvPatchField.C:407-413),
        //   a NO-OP on the fixedValue and mixed families (fixedValueFvPatchField.H:202-204,
        //     mixedFvPatchField.H:303-305), which so keep the last sub-cycle's copy -- alpha as that
        //     sub-cycle began, MEASURED on laminar/waves/stokesI's waveAlpha inlet,
        //   inletOutlet's re-blend vf*refValue + (1 - vf)*start (inletOutletFvPatchField.C:143-152) with
        //     the old level's OWN valueFraction -- the dictionary constructor's 0 (:80), since nothing
        //     evaluates alpha's inletOutlet patches before the level is cloned (the first alpha1.oldTime(),
        //     subCycle.H:78) and every later store is values only (GeometricField.C:932). So it is a plain
        //     copy of the start, as on an assigning patch. (This writer first blended with the valueFraction
        //     brae pushes from the initial flux, which differs on any start with inflow there.)
        const std::vector<std::vector<scalar>>& start = *s.alpha1OldBoundary;
        // BRAE_CONTROL_ALPHA_OLD_START=1 takes the step's start on every patch -- this writer's first
        // form, 5.3e-03 off OpenFOAM on RAS/weirOverflow's variableHeightFlowRate inlet. The control
        // tests/interfoam_write_vs_openfoam.sh must go red on; never the default.
        const char* startOnly = std::getenv("BRAE_CONTROL_ALPHA_OLD_START");
        const bool controlStartOnly = startOnly && std::string(startOnly) == "1";
        const std::vector<std::vector<scalar>>& lastSub =
            controlStartOnly ? start : *s.alpha1SubCycleBoundary;
        std::vector<std::vector<scalar>> old(s.alpha1->boundary.size());
        for (std::size_t pi = 0; pi < old.size(); ++pi)
        {
            const fvPatchField<scalar>& bc = *s.alpha1->boundary[pi];
            if (!bc.coupled() && bc.bcCategory() == 3)
            {
                old[pi] = start[pi];
            }
            else if (!bc.coupled() && !bc.ofAssignmentWritesValue())
            {
                old[pi] = lastSub[pi];
            }
            else
            {
                old[pi] = start[pi];
            }
        }
        emit(
            dir + "/" + alphaName + "_0",
            fieldText<scalar>(
                "volScalarField",
                name,
                alphaName + "_0",
                alphaName,
                *s.alpha1OldCells,
                s.alpha1->boundary,
                nullptr,
                &old,
                &oldLevelGrad_),
            true);
    }
    emit(
        dir + "/U",
        fieldText<vector>(
            "volVectorField",
            name,
            "U",
            "U",
            s.UCells ? *s.UCells : s.U->internal,
            s.U->boundary,
            nullptr,
            nullptr,
            nullptr),
        true);
    emit(
        dir + "/p_rgh",
        fieldText<scalar>(
            "volScalarField",
            name,
            "p_rgh",
            "p_rgh",
            s.p_rghCells ? *s.p_rghCells : s.p_rgh->internal,
            s.p_rgh->boundary,
            nullptr,
            nullptr,
            nullptr),
        true);
    // p: NO_READ, AUTO_WRITE (createFields.H:91-102), `calculated` on every non-constraint patch, with
    // p_rgh's dimensions -- p_rgh's template, whose patch entries the derived values override
    // ...and on a coupled patch that writes a value, `p == p_rgh + rho*gh` (pEqn.H) is the sum's own cells
    // evaluated, as every field expression is (coupledLocalValue)
    std::vector<std::vector<scalar>> pPatchValues = *s.pBoundary;
    for (std::size_t pi = 0; pi < patches_.size() && pi < pPatchValues.size(); ++pi)
    {
        const FvPatch& q = patches_[pi];
        if (q.coupled && (isCyclicAMIFv(q.type) || q.type == "cyclicACMI")
            && std::getenv("BRAE_CONTROL_COUPLED_OPERAND_VALUES") == nullptr)
        {
            pPatchValues[pi] = coupledLocalValue(q, *s.p);
        }
    }
    emit(
        dir + "/p",
        fieldText<scalar>(
            "volScalarField",
            name,
            "p",
            "p_rgh",
            *s.p,
            s.p_rgh->boundary,
            &pPatchValues,
            nullptr,
            nullptr),
        true);
    emit(
        dir + "/phi",
        surfaceFieldText(
            header("surfaceScalarField", name, "phi"),
            *s.phi,
            "[0 3 -1 0 0 0 0]",
            true,
            patches_,
            precision_),
        true);
    const std::string aPhiName = "alphaPhi0." + phase1_;
    emit(
        dir + "/" + aPhiName,
        surfaceFieldText(
            header("surfaceScalarField", name, aPhiName),
            *s.alphaPhi0,
            "[0 3 -1 0 0 0 0]",
            true,
            patches_,
            precision_),
        true);

    if (s.turbulence && s.turbulence->on)
    {
        const InterTurbulence& tb = *s.turbulence;
        std::vector<std::pair<std::string, const GeometricField<scalar>*>> tf;
        tf.emplace_back("k", &tb.k);
        if (tb.model == InterRasModel::KEpsilon)
        {
            tf.emplace_back("epsilon", &tb.epsilon);
        }
        else if (tb.model == InterRasModel::KOmegaSST)
        {
            tf.emplace_back("omega", &tb.omega);
        }
        tf.emplace_back("nut", &tb.nut);
        for (const auto& e : tf)
        {
            emit(
                dir + "/" + e.first,
                fieldText<scalar>(
                    "volScalarField",
                    name,
                    e.first,
                    e.first,
                    e.second->internal,
                    e.second->boundary,
                    nullptr,
                    nullptr,
                    nullptr),
                true);
        }
    }

    // A solidBody-moved mesh. polyMesh/points: polyMesh::movePoints makes them AUTO_WRITE at the current
    // instance (polyMesh.C:1215, :1232-1233), a pointIOField of class vectorField, the list alone. meshPhi:
    // created at the first move (fvMesh.C:951-970) and written whenever it exists (fvMesh.C:1103-1105),
    // the swept volumes of the step's move over deltaT. Uf: createUfIfPresent.H's AUTO_WRITE face velocity,
    // correctUf's result after the last pressure corrector (pEqn.H:67).
    if (meshMotion_)
    {
        if (!s.Uf || !s.meshPhi || !s.points)
        {
            throw std::runtime_error("brae interFoam writer: a moving mesh handed no Uf, meshPhi or points");
        }
        emit(
            dir + "/Uf",
            surfaceFieldText(
                header("surfaceVectorField", name, "Uf"),
                *s.Uf,
                "[0 1 -1 0 0 0 0]",
                false,
                patches_,
                precision_),
            true);
        emit(
            dir + "/meshPhi",
            surfaceFieldText(
                header("surfaceScalarField", name, "meshPhi"),
                *s.meshPhi,
                "[0 3 -1 0 0 0 0]",
                true,
                patches_,
                precision_),
            true);
        std::ostringstream os;
        os << header("vectorField", name + "/polyMesh", "points") << "\n";
        bareVectorList(os, *s.points, precision_);
        os << "\n\n// ************************************************************************* //\n";
        emit(dir + "/polyMesh/points", os.str(), true);
    }

    // A displacementLaplacian motion's own fields. pointDisplacement: MUST_READ/AUTO_WRITE
    // (displacementMotionSolver.C:50-61), the total displacement from points0 after curPoints; its patches
    // write as pointPatchFields do -- fixedValue its value, zeroGradient and empty their type, waveMaker
    // every member and the value (waveMakerPointPatchVectorField.C:449-464), surfaceSlipDisplacement its entries
    // and no value. cellDisplacement: READ_IF_PRESENT/AUTO_WRITE (displacementLaplacianFvMotionSolver.C:71-84),
    // this step's Laplace solution; a value-fixing point patch makes its patch cellMotion (cellMotionBoundaryTypes),
    // type and value (cellMotionFvPatchField.C:126-131), surfaceSlipDisplacement its own slip, type and value, the
    // others keep their type.
    if (displacement_)
    {
        const DisplacementLaplacianFvMotionSolver* dm = s.displacement;
        if (!dm)
        {
            throw std::runtime_error("brae interFoam writer: a displacementLaplacian mesh handed no motion solver");
        }
        const auto& pps = dm->pointPatches();
        if (pps.size() != patches_.size())
        {
            throw std::runtime_error("brae interFoam writer: the point patches do not follow the mesh's patches");
        }
        using PT = DisplacementLaplacianFvMotionSolver::PointPatchType;
        // MUST_READ, so the dimensions are the start file's (displacementMotionSolver.C:50-61)
        const Template& pdt = templateFor("pointDisplacement");
        if (!pdt.present)
        {
            throw std::runtime_error("brae interFoam writer: the start time's pointDisplacement was not read");
        }
        std::ostringstream os;
        // the condition whose entries are being written, for the one kind the writer asks it for (motionText)
        const DisplacementPointPatchCondition* currentCondition = nullptr;
        // a point condition's own entries (PointPatchEntry), in the order its write() gives them
        auto writeEntries = [&](const std::vector<PointPatchEntry>& entries)
        {
            for (const PointPatchEntry& e : entries)
            {
                switch (e.kind)
                {
                    case PointPatchEntry::Kind::scalarValue:
                    {
                        scalarEntry(os, 8, e.keyword, e.s, precision_);
                        break;
                    }
                    case PointPatchEntry::Kind::vectorValue:
                    {
                        keyword(os, 8, e.keyword);
                        os << fmt(e.v, precision_) << ";\n";
                        break;
                    }
                    case PointPatchEntry::Kind::vectorList:
                    {
                        listEntry(os, 8, e.keyword, e.list, precision_);
                        break;
                    }
                    case PointPatchEntry::Kind::quotedText:
                    {
                        keyword(os, 8, e.keyword);
                        os << '"' << e.text << "\";\n";
                        break;
                    }
                    case PointPatchEntry::Kind::raw:
                    {
                        wordEntry(os, 8, e.keyword, e.text);
                        break;
                    }
                    case PointPatchEntry::Kind::block:
                    {
                        os << "        " << e.keyword << "\n        {\n" << e.text << "        }\n";
                        break;
                    }
                    case PointPatchEntry::Kind::motionText:
                    {
                        // sixDoFRigidBodyMotion::write at the run's precision, two levels in
                        const auto* six = dynamic_cast<const SixDoFRigidBodyDisplacementPointPatch*>(currentCondition);
                        if (!six)
                        {
                            throw std::runtime_error("brae interFoam writer: a body's entries from a condition "
                                                     "without a body");
                        }
                        os << six->motion().writeText(precision_, 2);
                        break;
                    }
                }
            }
        };
        os << header("pointVectorField", name, "pointDisplacement");
        keyword(os, 0, "dimensions");
        os << pdt.dimensions << ";\n\n";
        listEntry(os, 0, "internalField", dm->pointDisplacement(), precision_);
        os << "\nboundaryField\n{\n";
        for (std::size_t pi = 0; pi < pps.size(); ++pi)
        {
            const auto& pp = pps[pi];
            if (pp.name != patches_[pi].name)
            {
                refuseWrite("pointDisplacement", patches_[pi], "the point patch order is not the mesh's");
            }
            if (pp.dict && (leaf(*pp.dict, "patchType") || setsUseImplicit(*pp.dict)))
            {
                refuseWrite("pointDisplacement", patches_[pi], "it sets patchType or useImplicit, not written");
            }
            os << "    " << pp.name << "\n    {\n";
            if (pp.type == PT::fixedValue)
            {
                wordEntry(os, 8, "type", "fixedValue");
                listEntry(os, 8, "value", pp.value, precision_);
            }
            else if (pp.type == PT::zeroGradient || pp.type == PT::empty)
            {
                wordEntry(os, 8, "type", pp.type == PT::empty ? "empty" : "zeroGradient");
            }
            else if (pp.type == PT::prescribed)
            {
                // each condition's write(): pointPatchField::write's type, its own entries, and the value
                // (writeValueEntry) after them, or before them where fixedValuePointPatchField::write comes first
                // (displacement_point_patch_fields_cpp.cuh)
                const DisplacementPointPatchCondition* c = pp.prescribed.get();
                if (!c)
                {
                    refuseWrite("pointDisplacement", patches_[pi], "a prescribed point condition without its model");
                }
                const auto* sbm = dynamic_cast<const SolidBodyMotionDisplacementPointPatch*>(c);
                if (sbm && sbm->coeffsInline())
                {
                    refuseWrite("pointDisplacement", patches_[pi], "a solidBodyMotionDisplacement whose coefficients "
                                "are not in a <type>Coeffs block (writeData would write the whole patch dictionary)");
                }
                wordEntry(os, 8, "type", c->type());
                if (c->valueFirst())
                {
                    listEntry(os, 8, "value", pp.value, precision_);
                }
                currentCondition = c;
                writeEntries(c->entries());
                currentCondition = nullptr;
                if (!c->valueFirst())
                {
                    listEntry(os, 8, "value", pp.value, precision_);
                }
            }
            else if (pp.type == PT::surfaceSlip)
            {
                // pointPatchField::write's type and the condition's entries, no value
                // (surfaceSlipDisplacementPointPatchVectorField.C:475-501)
                if (!pp.surfaceSlip)
                {
                    refuseWrite("pointDisplacement", patches_[pi], "a surfaceSlipDisplacement without its model");
                }
                wordEntry(os, 8, "type", "surfaceSlipDisplacement");
                writeEntries(pp.surfaceSlip->entries());
            }
            else
            {
                const WaveMakerPointPatchVectorField* w = pp.waveMaker.get();
                scalar wavePhase = 0;
                if (!w || !pp.dict || !leafScalar(*pp.dict, "wavePhase", wavePhase))
                {
                    refuseWrite("pointDisplacement", patches_[pi], "a waveMaker without its model or wavePhase");
                }
                wordEntry(os, 8, "type", "waveMaker");
                wordEntry(os, 8, "motionType", w->motionTypeName());
                keyword(os, 8, "n");
                os << fmt(w->n(), precision_) << ";\n";
                scalarEntry(os, 8, "initialDepth", w->initialDepth(), precision_);
                scalarEntry(os, 8, "wavePeriod", w->wavePeriod(), precision_);
                scalarEntry(os, 8, "waveHeight", w->waveHeight(), precision_);
                scalarEntry(os, 8, "wavePhase", wavePhase, precision_);
                scalarEntry(os, 8, "waveAngle", w->waveAngle(), precision_);
                scalarEntry(os, 8, "startTime", w->startTime(), precision_);
                scalarEntry(os, 8, "rampTime", w->rampTime(), precision_);
                // a bool is written as a label (bool.C:60-66)
                keyword(os, 8, "secondOrder");
                os << (w->secondOrder() ? 1 : 0) << ";\n";
                keyword(os, 8, "nPaddle");
                os << w->nPaddle() << ";\n";
                listEntry(os, 8, "value", pp.value, precision_);
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
        emit(dir + "/pointDisplacement", os.str(), true);

        std::ostringstream oc;
        oc << header("volVectorField", name, "cellDisplacement");
        keyword(oc, 0, "dimensions");
        oc << "[0 1 0 0 0 0 0];\n\n";
        listEntry(oc, 0, "internalField", dm->cellDisplacement(), precision_);
        oc << "\nboundaryField\n{\n";
        const auto& cb = dm->cellDisplacementBoundary();
        for (std::size_t pi = 0; pi < pps.size(); ++pi)
        {
            const auto& pp = pps[pi];
            oc << "    " << pp.name << "\n    {\n";
            if (pp.fixesValue())
            {
                if (pi >= cb.size())
                {
                    refuseWrite("cellDisplacement", patches_[pi], "no cellMotion value for this patch");
                }
                wordEntry(oc, 8, "type", "cellMotion");
                listEntry(oc, 8, "value", cb[pi], precision_);
            }
            else if (pp.type == PT::surfaceSlip)
            {
                // surfaceSlipDisplacementFvPatchField::write: the slip's type, then the value
                // (surfaceSlipDisplacementFvPatchField.H:137-142)
                if (pi >= cb.size())
                {
                    refuseWrite("cellDisplacement", patches_[pi], "no slip value for this patch");
                }
                wordEntry(oc, 8, "type", "surfaceSlipDisplacement");
                listEntry(oc, 8, "value", cb[pi], precision_);
            }
            else
            {
                wordEntry(oc, 8, "type", pp.type == PT::empty ? "empty" : "zeroGradient");
            }
            oc << "    }\n";
        }
        oc << "}\n\n\n// ************************************************************************* //\n";
        emit(dir + "/cellDisplacement", oc.str(), true);
    }

    // A rigidBodyMotion's own state. pointDisplacement: the same MUST_READ/AUTO_WRITE field
    // (displacementMotionSolver.C:50-61), transformPoints(weight, points0) - points0 after
    // constrainDisplacement (rigidBodyMeshMotion.C:360-389). Its patches write as their pointPatchFields do:
    // fixedValue its stored value, which constrainDisplacement never changes (pointConstraints.C:395-429);
    // calculated and symmetryPlane their type alone (calculatedPointPatchField.H:50-59,
    // basicSymmetryPointPatchField.H:53-55). uniform/rigidBodyMotionState: rigidBodyMeshMotion::writeObject
    // forces ASCII and writes model_.state() -- motionState_, the step's solved state, never motionState0_
    // -- into an IOdictionary (rigidBodyMeshMotion.C:392-417): q, qDot, qDdot, t, deltaT
    // (rigidBodyModelStateIO.C:33-40), compressed as the run's writeCompression says (regIOobjectWrite.C:
    // 134-140). BRAE_CONTROL_RBSTATE_OLD=1 writes the state the step started from, for the gate's control.
    // sixDoFRigidBodyMotionSolver is a displacementMotionSolver too: the same pointDisplacement, transform(points0,
    // scale) - points0 after constrainDisplacement (sixDoFRigidBodyMotionSolver.C:286-294)
    if (rigidBody_ || sixDoF_)
    {
        const RigidBodyMeshMotion* rb = s.rigidBody;
        const SixDoFMeshMotion* sb = s.sixDoF;
        if ((rigidBody_ && !rb) || (sixDoF_ && !sb))
        {
            throw std::runtime_error("brae interFoam writer: a rigid body's mesh handed no motion solver");
        }
        const PointConstraints& pcAll = rb ? rb->pointConstraints() : sb->pointConstraints();
        const std::vector<vector>& pointDisplacement = rb ? rb->pointDisplacement() : sb->pointDisplacement();
        const auto& pcs = pcAll.patchConstraints();
        if (pcs.size() != patches_.size())
        {
            throw std::runtime_error("brae interFoam writer: the point patches do not follow the mesh's patches");
        }
        using Kind = PointPatchConstraint::Kind;
        // MUST_READ, so the dimensions are the start file's (displacementMotionSolver.C:50-61)
        const Template& pdt = templateFor("pointDisplacement");
        if (!pdt.present)
        {
            throw std::runtime_error("brae interFoam writer: the start time's pointDisplacement was not read");
        }
        std::ostringstream os;
        os << header("pointVectorField", name, "pointDisplacement");
        keyword(os, 0, "dimensions");
        os << pdt.dimensions << ";\n\n";
        listEntry(os, 0, "internalField", pointDisplacement, precision_);
        os << "\nboundaryField\n{\n";
        for (std::size_t pi = 0; pi < pcs.size(); ++pi)
        {
            const PointPatchConstraint& c = pcs[pi];
            if (c.name != patches_[pi].name)
            {
                refuseWrite("pointDisplacement", patches_[pi], "the point patch order is not the mesh's");
            }
            os << "    " << c.name << "\n    {\n";
            if (c.kind == Kind::fixedValue)
            {
                wordEntry(os, 8, "type", "fixedValue");
                // the stored Field, one value per patch point: `uniform v`, or an empty list when the
                // patch has no points (Field.C:727-748)
                listEntry(os, 8, "value", std::vector<vector>(c.meshPoints.size(), c.value), precision_);
            }
            else
            {
                wordEntry(os, 8, "type", c.kind == Kind::symmetryPlane ? "symmetryPlane" : "calculated");
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
        emit(dir + "/pointDisplacement", os.str(), true);
    }
    // uniform/sixDoFRigidBodyMotionState: sixDoFRigidBodyMotionSolver::writeObject writes motion_.state() -- the
    // step's solved state, never motionState0_ -- into an IOdictionary in the run's own stream format
    // (sixDoFRigidBodyMotionSolver.C:298-320; sixDoFRigidBodyMotionStateIO.C:33-41)
    if (sixDoF_)
    {
        std::ostringstream ob;
        ob << header("dictionary", name + "/uniform", "sixDoFRigidBodyMotionState");
        ob << s.sixDoF->stateText(precision_);
        ob << "\n// ************************************************************************* //\n";
        emit(dir + "/uniform/sixDoFRigidBodyMotionState", ob.str(), true);
    }
    if (rigidBody_)
    {
        const RigidBodyMeshMotion* rb = s.rigidBody;
        const RBD::ModelState& st =
            std::getenv("BRAE_CONTROL_RBSTATE_OLD") != nullptr ? rb->state0() : rb->state();
        std::ostringstream ob;
        ob << header("dictionary", name + "/uniform", "rigidBodyMotionState");
        for (const auto& entry : {std::make_pair("q", &st.q),
                                  std::make_pair("qDot", &st.qDot),
                                  std::make_pair("qDdot", &st.qDdot)})
        {
            keyword(ob, 0, entry.first);
            ob << dictScalarList(*entry.second, precision_) << ";\n\n";
        }
        // t and deltaT at writePrecision, as the tokens they are -- uniform/time writes the same double at
        // the maximum precision (TimeIO.C:528), this file does not
        keyword(ob, 0, "t");
        ob << dictToken(fmt(st.t, precision_), precision_) << ";\n\n";
        keyword(ob, 0, "deltaT");
        ob << dictToken(fmt(st.deltaT, precision_), precision_) << ";\n\n";
        ob << "\n// ************************************************************************* //\n";
        emit(dir + "/uniform/rigidBodyMotionState", ob.str(), true);
    }

    // A refining mesh (dynamicRefineFvMesh, hexRef8). hexRef8's own files at EVERY write -- writeObject
    // forces them to this instance and calls hexRef8::write whatever the mesh did (dynamicRefineFvMesh.C:
    // 1478-1491, hexRef8.C:5808-5825): cellLevel and pointLevel (labelList), level0Edge
    // (uniformDimensionedScalarField) and, while the history is active, refinementHistory -- which
    // operator<< COMPACTS first (refinementHistory.C), done by the driver on the live history before this
    // call. dumpLevel's volScalarField cellLevel beside them, every patch `calculated; value uniform 0`
    // (dynamicRefineFvMesh.C:1494-1519). From the first topology change on, the mesh itself
    // (polyMesh::updateMesh -> setInstance, AUTO_WRITE ever after): faces as a plain faceList in ascii
    // (CompactIOList.C:165-200), owner and neighbour with their `note`, boundary from the live patches, the
    // three zone lists, points, and a moving mesh's points0 (points0MotionSolver.C:152-218). Uf for a mesh
    // that only refines (createUfIfPresent.H: a dynamic mesh has one); a moving one writes it with meshPhi.
    if (refine_)
    {
        const InterAmr* amr = s.amr;
        const PrimitiveMesh* m = s.mesh;
        if (!amr || !m)
        {
            throw std::runtime_error("brae interFoam writer: a refining mesh handed no mesh or refinement state");
        }
        const std::string pm = name + "/polyMesh";
        const std::string end = "\n\n// ************************************************************************* //\n";
        const cpu::hexRef8::Levels& lv = amr->state.levels;
        const cpu::hexRef8::History& hist = amr->state.history;
        emit(dir + "/polyMesh/cellLevel", header("labelList", pm, "cellLevel") + labelListText(lv.cellLevel) + end,
             true);
        emit(dir + "/polyMesh/pointLevel", header("labelList", pm, "pointLevel") + labelListText(lv.pointLevel)
             + end, true);
        {
            std::ostringstream os;
            os << header("uniformDimensionedScalarField", pm, "level0Edge");
            keyword(os, 0, "dimensions");
            os << "[0 1 0 0 0 0 0];\n";
            keyword(os, 0, "value");
            os << fmt(amr->level0Edge, precision_) << ";\n\n" << end;
            emit(dir + "/polyMesh/level0Edge", os.str(), true);
        }
        if (hist.active)
        {
            std::vector<std::string> split;
            split.reserve(hist.parent.size());
            for (std::size_t i = 0; i < hist.parent.size(); ++i)
            {
                if (hist.parent[i] < -1)
                {
                    throw std::runtime_error("brae interFoam writer: the refinement history holds a freed entry; "
                                             "it must be compacted before it is written");
                }
                split.push_back(std::to_string(hist.parent[i]) + " " + labelListText(hist.addedCells[i]));
            }
            emit(dir + "/polyMesh/refinementHistory",
                 header("refinementHistory", pm, "refinementHistory") + "// splitCells\n" + compoundListText(split)
                 + "\n// visibleCells\n" + labelListText(hist.visibleCells) + end,
                 true);
        }
        if (amr->controls.dumpLevel)
        {
            std::ostringstream os;
            os << header("volScalarField", name, "cellLevel");
            keyword(os, 0, "dimensions");
            os << "[0 0 0 0 0 0 0];\n\n";
            listEntry(os, 0, "internalField", std::vector<scalar>(lv.cellLevel.begin(), lv.cellLevel.end()),
                      precision_);
            os << "\nboundaryField\n{\n";
            for (const FvPatch& p : patches_)
            {
                os << "    " << p.name << "\n    {\n";
                wordEntry(os, 8, "type", "calculated");
                listEntry(os, 8, "value", std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0)),
                          precision_);
                os << "    }\n";
            }
            os << "}\n" << end;
            emit(dir + "/cellLevel", os.str(), true);
        }
        if (amr->topoChanged)
        {
            // compoundListText's form, a face an element, built in one string
            std::string faces;
            faces.reserve(32*static_cast<std::size_t>(m->nFaces()) + 32);
            std::vector<label> verts;
            const bool oneLine = m->nFaces() <= 1;
            if (oneLine)
            {
                appendLabel(faces, m->nFaces());
                faces += '(';
            }
            else
            {
                faces += '\n';
                appendLabel(faces, m->nFaces());
                faces += "\n(";
            }
            for (label fi = 0; fi < m->nFaces(); ++fi)
            {
                verts.resize(static_cast<std::size_t>(m->faceSize(fi)));
                for (label k = 0; k < m->faceSize(fi); ++k)
                {
                    verts[static_cast<std::size_t>(k)] = m->faceVert(fi, k);
                }
                if (!oneLine)
                {
                    faces += '\n';
                }
                appendLabelList(faces, verts.data(), verts.size());
            }
            faces += oneLine ? ")" : "\n)\n";
            emit(dir + "/polyMesh/faces", header("faceList", pm, "faces") + faces + end, true);
            std::ostringstream note;
            note << "nPoints:" << m->nPoints() << "  nCells:" << m->nCells() << "  nFaces:" << m->nFaces()
                 << "  nInternalFaces:" << m->nInternalFaces();
            emit(dir + "/polyMesh/owner", header("labelList", pm, "owner", note.str(), "")
                 + labelListText(m->owner()) + end, true);
            emit(dir + "/polyMesh/neighbour", header("labelList", pm, "neighbour", note.str(), "")
                 + labelListText(m->neighbour()) + end, true);
            // polyBoundaryMesh::writeObject forces UNCOMPRESSED (polyBoundaryMesh.C)
            {
                std::ostringstream os;
                os << header("polyBoundaryMesh", pm, "boundary") << patches_.size() << "\n(\n";
                for (const FvPatch& p : patches_)
                {
                    os << "    " << p.name << "\n    {\n";
                    wordEntry(os, 8, "type", p.type);
                    // the read groups, and a wall's own type added to them (wallPolyPatch.C:57, addGroup)
                    std::vector<std::string> groups = p.inGroups;
                    if (p.type == "wall" && std::find(groups.begin(), groups.end(), "wall") == groups.end())
                    {
                        groups.push_back("wall");
                    }
                    if (!groups.empty())
                    {
                        // writeList(os, 0): flat, `N(a b)` (patchIdentifier.C:139-144)
                        std::string g = std::to_string(groups.size()) + "(";
                        for (std::size_t i = 0; i < groups.size(); ++i)
                        {
                            g += (i ? " " : "") + groups[i];
                        }
                        wordEntry(os, 8, "inGroups", g + ")");
                    }
                    wordEntry(os, 8, "nFaces", std::to_string(p.size));
                    wordEntry(os, 8, "startFace", std::to_string(p.start));
                    os << "    }\n";
                }
                os << ")" << end;
                emit(dir + "/polyMesh/boundary", os.str(), false);
            }
            // the zone lists (ZoneMesh.C:1155-1180): `0()` when empty; motorBike's empty pointZone as
            // N ( name { type; pointLabels List<label> 0(); } ), its names in the header's meta
            {
                const std::vector<std::pair<std::string, const std::vector<ZoneEntry>*>> kinds{
                    {"cellZones", &amr->cellZoneEntries},
                    {"faceZones", &amr->faceZoneEntries},
                    {"pointZones", &amr->pointZoneEntries}};
                for (const auto& kind : kinds)
                {
                    const std::vector<ZoneEntry>& zones = *kind.second;
                    if (zones.empty())
                    {
                        emit(dir + "/polyMesh/" + kind.first, header("regIOobject", pm, kind.first) + "0()" + end,
                             true);
                        continue;
                    }
                    std::string names = std::to_string(zones.size()) + " (";
                    std::ostringstream os;
                    os << zones.size() << "\n(";
                    for (const ZoneEntry& z : zones)
                    {
                        names += " " + z.name;
                        os << z.name << "\n{\n";
                        wordEntry(os, 4, "type", z.type);
                        wordEntry(os, 4, "pointLabels", "List<label> 0()");
                        os << "}\n";
                    }
                    os << ")";
                    emit(dir + "/polyMesh/" + kind.first,
                         header("regIOobject", pm, kind.first, "", names + " )") + os.str() + end, true);
                }
            }
            if (!refineMoves_)
            {
                std::ostringstream os;
                os << header("vectorField", pm, "points") << "\n";
                bareVectorList(os, m->points(), precision_);
                os << end;
                emit(dir + "/polyMesh/points", os.str(), true);
            }
            else
            {
                if (!s.points0)
                {
                    throw std::runtime_error("brae interFoam writer: a moving refining mesh handed no points0");
                }
                std::ostringstream os;
                os << header("vectorField", pm, "points0") << "\n";
                bareVectorList(os, *s.points0, precision_);
                os << end;
                emit(dir + "/polyMesh/points0", os.str(), true);
            }
        }
        if (!refineMoves_)
        {
            if (!s.Uf)
            {
                throw std::runtime_error("brae interFoam writer: a refining mesh handed no Uf");
            }
            emit(
                dir + "/Uf",
                surfaceFieldText(
                    header("surfaceVectorField", name, "Uf"),
                    *s.Uf,
                    "[0 1 -1 0 0 0 0]",
                    false,
                    patches_,
                    precision_),
                true);
        }
    }

    // rAU (initCorrectPhi.H:3-17): `rAU.ref() = 1.0/UEqn.A()` assigns the whole field (pEqn.H:4), and A()
    // is extrapolatedCalculated (fvMatrix.C:1314-1328), so every non-coupled patch holds its face cells'
    // values -- measured bit-exact on six cases. Constraint patches write their type alone.
    if (rAU_)
    {
        if (!s.rAU || s.rAU->empty())
        {
            throw std::runtime_error("brae interFoam writer: correctPhi handed no rAU");
        }
        const std::vector<scalar>& r = *s.rAU;
        std::ostringstream os;
        os << header("volScalarField", name, "rAU");
        keyword(os, 0, "dimensions");
        os << "[-1 3 1 0 0 0 0];\n\n";
        listEntry(os, 0, "internalField", r, precision_);
        os << "\nboundaryField\n{\n";
        for (const FvPatch& p : patches_)
        {
            os << "    " << p.name << "\n    {\n";
            // cyclic writes its type alone (cyclicFvPatchField.C:244-247 overrides coupled's value entry)
            if (p.type == "empty" || p.type == "wedge" || p.type == "symmetryPlane" || p.type == "symmetry"
                || p.type == "cyclic")
            {
                wordEntry(os, 8, "type", p.type);
            }
            else if (isCyclicAMIFv(p.type) && p.coupled)
            {
                // rAU.ref() = 1.0/UEqn.A() (pEqn.H:4) assigns the expression's patch values too, and on a
                // coupled patch those are the result's own cells evaluated (coupledLocalValue)
                // BRAE_CONTROL_COUPLED_OPERAND_VALUES=1 writes the operands' arithmetic instead -- the
                // reciprocal of A's patch value here, p_rgh_b + rho_b*gh_b for p -- for the write gate's control
                std::vector<scalar> v = coupledLocalValue(p, r);
                if (std::getenv("BRAE_CONTROL_COUPLED_OPERAND_VALUES") != nullptr)
                {
                    std::vector<scalar> aCells(r.size());
                    for (std::size_t c = 0; c < r.size(); ++c)
                    {
                        aCells[c] = scalar(1)/r[c];
                    }
                    v = coupledLocalValue(p, aCells);
                    for (scalar& x : v)
                    {
                        x = scalar(1)/x;
                    }
                }
                wordEntry(os, 8, "type", constraintFieldType(p.type));
                listEntry(os, 8, "value", v, precision_);
            }
            else if (isConstraintType(p.type))
            {
                refuseWrite("rAU", p, "a coupled patch's rAU is the coupled 1/A, which brae does not keep");
            }
            else
            {
                std::vector<scalar> v(p.faceCells.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = r[static_cast<std::size_t>(p.faceCells[i])];
                }
                wordEntry(os, 8, "type", "calculated");
                listEntry(os, 8, "value", v, precision_);
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
        emit(dir + "/rAU", os.str(), true);
    }

    // CRANKNICOLSON ON A MOVING MESH (RAS/floatingObject). The scheme's ddt0 fields live on the registry as
    // AUTO_WRITE GeometricFields (DDt0Field, CrankNicolsonDdtScheme.C:49-83) and are written whole. An
    // old-time level is written once it has an old level of its OWN (GeometricField::storeOldTime hands it
    // the parent's writeOpt only then, GeometricField.C:922-939), which is U, k and epsilon here -- the
    // three whose oldTime().oldTime() fvmDdt asks for; rho is not AUTO_WRITE and phi's old-old level is
    // never asked for on a moving mesh, where ddtCorr reads Uf. V0 is written because fvMesh::V00() makes it
    // AUTO_WRITE when it creates V00 ("If V00 is used then V0 should be stored for restart", fvMesh.C).
    // The dimensions are the operands' over time.
    if (crankNicolson_)
    {
        if (!s.cn || !s.cn->ddt0RhoU || !s.cn->ddtCorrU || !s.cn->ddtCorrUf || !s.cn->meshPhi0 || !s.cn->UOld
            || !s.cn->UOldBnd || !s.cn->V0)
        {
            throw std::runtime_error("brae interFoam writer: CrankNicolson on a moving mesh handed no state");
        }
        const InterWriteCrankNicolson& cn = *s.cn;
        if (!cn.ddt0RhoU->exists || !cn.ddtCorrU->exists || !cn.ddtCorrUf->exists || !cn.meshPhi0->exists)
        {
            throw std::runtime_error("brae interFoam writer: a CrankNicolson ddt0 field was never created; "
                                     "OpenFOAM creates all four in the first step");
        }
        emit(
            dir + "/ddt0(rho,U)",
            calculatedVolFieldText<vector>(
                header("volVectorField", name, "ddt0(rho,U)"),
                "[1 -2 -2 0 0 0 0]",
                "ddt0(rho,U)",
                cn.ddt0RhoU->internal,
                cn.ddt0RhoU->boundary,
                patches_,
                precision_),
            true);
        emit(
            dir + "/ddtCorrDdt0(U)",
            calculatedVolFieldText<vector>(
                header("volVectorField", name, "ddtCorrDdt0(U)"),
                "[0 1 -2 0 0 0 0]",
                "ddtCorrDdt0(U)",
                cn.ddtCorrU->internal,
                cn.ddtCorrU->boundary,
                patches_,
                precision_),
            true);
        emit(
            dir + "/ddtCorrDdt0(Uf)",
            surfaceFieldText(
                header("surfaceVectorField", name, "ddtCorrDdt0(Uf)"),
                *cn.ddtCorrUf,
                "[0 1 -2 0 0 0 0]",
                false,
                patches_,
                precision_),
            true);
        emit(
            dir + "/meshPhiCN_0",
            surfaceFieldText(
                header("surfaceScalarField", name, "meshPhiCN_0"),
                *cn.meshPhi0,
                "[0 3 -1 0 0 0 0]",
                true,
                patches_,
                precision_),
            true);
        emit(
            dir + "/U_0",
            fieldText<vector>(
                "volVectorField",
                name,
                "U_0",
                "U",
                *cn.UOld,
                s.U->boundary,
                nullptr,
                cn.UOldBnd,
                nullptr),
            true);
        if (cn.UfOld)
        {
            emit(
                dir + "/Uf_0",
                surfaceFieldText(
                    header("surfaceVectorField", name, "Uf_0"),
                    *cn.UfOld,
                    "[0 1 -1 0 0 0 0]",
                    false,
                    patches_,
                    precision_),
                true);
        }
        {
            std::ostringstream os;
            os << header("volScalarField::Internal", name, "V0");
            keyword(os, 0, "dimensions");
            os << "[0 3 0 0 0 0 0];\n\n";
            listEntry(os, 0, "value", *cn.V0, precision_);
            os << "\n\n// ************************************************************************* //\n";
            emit(dir + "/V0", os.str(), true);
        }
        if (s.turbulence && s.turbulence->on)
        {
            const InterTurbulence& tb = *s.turbulence;
            if (!tb.cn.ddt0K.exists || !tb.cn.ddt0Eps.exists)
            {
                throw std::runtime_error("brae interFoam writer: the closure's CrankNicolson ddt0 fields were "
                                         "never created; OpenFOAM creates both in the first step");
            }
            emit(
                dir + "/ddt0(k)",
                calculatedVolFieldText<scalar>(
                    header("volScalarField", name, "ddt0(k)"),
                    "[0 2 -3 0 0 0 0]",
                    "ddt0(k)",
                    tb.cn.ddt0K.internal,
                    tb.cn.ddt0K.boundary,
                    patches_,
                    precision_),
                true);
            emit(
                dir + "/ddt0(epsilon)",
                calculatedVolFieldText<scalar>(
                    header("volScalarField", name, "ddt0(epsilon)"),
                    "[0 2 -4 0 0 0 0]",
                    "ddt0(epsilon)",
                    tb.cn.ddt0Eps.internal,
                    tb.cn.ddt0Eps.boundary,
                    patches_,
                    precision_),
                true);
            emit(
                dir + "/k_0",
                fieldText<scalar>(
                    "volScalarField",
                    name,
                    "k_0",
                    "k",
                    tb.kOldStep,
                    tb.k.boundary,
                    nullptr,
                    &tb.kOldBnd,
                    nullptr),
                true);
            emit(
                dir + "/epsilon_0",
                fieldText<scalar>(
                    "volScalarField",
                    name,
                    "epsilon_0",
                    "epsilon",
                    tb.epsOldStep,
                    tb.epsilon.boundary,
                    nullptr,
                    &tb.epsOldBnd,
                    nullptr),
                true);
        }
    }

    // rDeltaT (createRDeltaT.H): AUTO_WRITE, 1/s, built on extrapolatedCalculated -- which the mesh's
    // constraint patches replace with their own type (fvPatchFieldNew.C:57-64). extrapolatedCalculated
    // writes calculated's type and value (calculatedFvPatchField.C:212-216), the face cells' values its
    // evaluate extrapolates (extrapolatedCalculatedFvPatchField.C:81-92) once setRDeltaT's
    // correctBoundaryConditions has run; a constraint patch writes as it does for any field.
    if (rDeltaT_)
    {
        if (!s.rDeltaT || s.rDeltaT->empty())
        {
            throw std::runtime_error("brae interFoam writer: local time stepping handed no rDeltaT");
        }
        const std::vector<scalar>& r = *s.rDeltaT;
        std::ostringstream os;
        os << header("volScalarField", name, "rDeltaT");
        keyword(os, 0, "dimensions");
        os << "[0 0 -1 0 0 0 0];\n\n";
        listEntry(os, 0, "internalField", r, precision_);
        os << "\nboundaryField\n{\n";
        for (const FvPatch& p : patches_)
        {
            os << "    " << p.name << "\n    {\n";
            if (p.type == "empty" || p.type == "wedge" || p.type == "symmetryPlane" || p.type == "symmetry"
                || p.type == "cyclic")
            {
                wordEntry(os, 8, "type", p.type);
            }
            else if (isConstraintType(p.type))
            {
                refuseWrite("rDeltaT", p, "its constraint type is not transcribed for rDeltaT");
            }
            else
            {
                std::vector<scalar> v(p.faceCells.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = r[static_cast<std::size_t>(p.faceCells[i])];
                }
                wordEntry(os, 8, "type", "extrapolatedCalculated");
                listEntry(os, 8, "value", v, precision_);
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
        emit(dir + "/rDeltaT", os.str(), true);
    }

    // uniform/waveProperties.<patch>: each wave model is an AUTO_WRITE IOdictionary (waveModel.C:252-263),
    // written by regIOobject with the run's format and compression (regIOobjectWrite.C:134-137); its header
    // class is the model's type (IOobjectWriteHeader.C:280-283). The body is the dictionary as the model
    // holds it -- the case's sub-dictionary merged over a restart's stored file -- then the computed
    // waterDepthRef when neither named it (waveModel.C:322-343). Only models that exist are written: one is
    // created at the first update that looks it up (waveModelNew.C:85-104). The models only READ their
    // lists (irregularMultiDirectionalWaveModel.C:268-271, streamFunctionWaveModel.C:231-232), so a list
    // entry is written as primitiveEntry writes any entry: its tokens, each re-emitted, joined by single
    // spaces on one line (primitiveEntryIO.C:280-314) -- `57 ( ( 15.367000000000001 ... ) ... )`.
    for (std::size_t pi = 0; waves_ && pi < waves_->model.size(); ++pi)
    {
        const waveModels::WaveModel* wm = waves_->model[pi].get();
        if (!wm)
        {
            continue;
        }
        const FoamDict& d = wm->dict();
        const std::string object = "waveProperties." + wm->patchName();
        if (!d.subs.empty())
        {
            throw std::runtime_error(
                "brae interFoam writer: " + object + " holds a sub-dictionary, which is not echoed");
        }
        std::ostringstream os;
        os << header(wm->type(), name + "/uniform", object);
        bool hasDepth = false;
        for (const auto& leafEntry : d.leaves)
        {
            // an entry with no tokens (`key;`) is a legal primitiveEntry, written as the keyword and `;`
            // (primitiveEntryIO.C:126-131, 280-307)
            hasDepth = hasDepth || leafEntry.first == "waterDepthRef";
            std::string value;
            for (const std::string& token : leafEntry.second)
            {
                value += (value.empty() ? "" : " ") + dictToken(token, precision_);
            }
            wordEntry(os, 0, leafEntry.first, value);
            os << "\n";
        }
        if (!hasDepth)
        {
            scalarEntry(os, 0, "waterDepthRef", wm->waterDepthRef(), precision_);
            os << "\n";
        }
        os << "\n// ************************************************************************* //\n";
        emit(dir + "/uniform/" + object, os.str(), true);
    }

    // uniform/cumulativeContErr (initContinuityErrs.H:40-52), and the function objects' state file,
    // empty because brae runs none
    {
        std::ostringstream os;
        os << header("uniformDimensionedScalarField", name + "/uniform", "cumulativeContErr");
        keyword(os, 0, "dimensions");
        os << "[0 0 0 0 0 0 0];\n";
        scalarEntry(os, 0, "value", cumulativeContErr_, precision_);
        os << "\n\n\n// ************************************************************************* //\n";
        emit(dir + "/uniform/cumulativeContErr", os.str(), true);
    }
    {
        std::ostringstream os;
        os << header("dictionary", name + "/uniform/functionObjects", "functionObjectProperties");
        os << "\n\n// ************************************************************************* //\n";
        emit(dir + "/uniform/functionObjects/functionObjectProperties", os.str(), true);
    }

    // BRAE_CONTROL_WRITE_REFUSE_LATE=1 refuses here, with every file built and none written -- the write
    // gate asserts it leaves no time directory. A case cannot reach this point refused: the start-up check
    // (refuseAtFirstWrite) mirrors every refusal above, so without the control the queue goes unwitnessed.
    if (std::getenv("BRAE_CONTROL_WRITE_REFUSE_LATE") != nullptr)
    {
        throw std::runtime_error("brae interFoam writer: BRAE_CONTROL_WRITE_REFUSE_LATE refuses " + dir
                                 + " after building its " + std::to_string(pending_.size()) + " files");
    }

    // every file is built. The job takes them, the lists' copies, and purgeWrite's removals (TimeIO.C:559-582:
    // the directories this run wrote, oldest removed past the limit, after this one is written; the start
    // directory and anything from before the run are never touched)
    deferring = nullptr;
    built.reset();
    const std::shared_ptr<Job> job = std::make_shared<Job>();
    job->dir = dir;
    job->lists = std::move(lists.lists);
    for (PendingFile& pf : pending_)
    {
        job->files.push_back(Job::File{std::move(pf.path), std::move(pf.text), compress_ && pf.compressible});
    }
    pending_.clear();
    written_.push_back(name);
    while (purge_ > 0 && static_cast<int>(written_.size()) > purge_)
    {
        job->remove.push_back(caseDir_ + "/" + written_.front());
        written_.pop_front();
    }
    if (inStep)
    {
        interPhase::Nested disk("write: the lists formatted and the files to disk, inside the step");
        flushJob(*job);
        return;
    }
    // BRAE_WRITE_THREADS=<n>: how many threads render the lists behind the solver (default: half the cores,
    // eight at most; 1 renders them one after another)
    {
        const char* asked = std::getenv("BRAE_WRITE_THREADS");
        const unsigned half = std::max(1u, std::thread::hardware_concurrency()/2);
        job->threads = asked ? static_cast<unsigned>(std::max(1, std::atoi(asked))) : std::min(8u, half);
    }
    if (lists.alias)
    {
        held_ = job;
        return;
    }
    inFlight_ = std::async(
        std::launch::async,
        [job]()
        {
            const std::pair<double, double> t = flushJob(*job);
            return BackgroundTimes{t.first, t.second};
        });
}

void registerUnwritten(
    InterWriter& w,
    const InterFields& f,
    const std::vector<FvPatch>& patches)
{
    const std::string a = f.alphaName;
    // the conditions: 16 types across the shipped interFoam tutorials have no transcribed write() yet
    // (contact angles, moving and rotating walls, waves, the permeable and porous pairs, the turbulent
    // inlets, variableHeightFlowRate, nutkRoughWallFunction, ...)
    w.probeConditions(a, f.alpha1);
    w.probeConditions("U", f.U);
    w.probeConditions("p_rgh", f.p_rgh);
    // k and nut are AUTO_WRITE under every closure brae carries (kEqn.C:92-98, eddyViscosity.C:60-69); LES
    // kEqn has no second scalar, and its filter width is NO_WRITE (LESdelta.C:51-57)
    if (f.turbulence.on)
    {
        w.probeConditions("k", f.turbulence.k);
        if (f.turbulence.model == InterRasModel::KOmegaSST)
        {
            w.probeConditions("omega", f.turbulence.omega);
        }
        else if (f.turbulence.model == InterRasModel::KEpsilon)
        {
            w.probeConditions("epsilon", f.turbulence.epsilon);
        }
        w.probeConditions("nut", f.turbulence.nut);
    }
    // A start directory holding a written field's `_0` level: OpenFOAM's read constructor takes it as AUTO_WRITE
    // (readOldTimeIfPresent, GeometricField.C:120, :131-160) and writes it at every write time. brae writes
    // only a sub-cycled alpha's, below; any other is refused by name rather than dropped.
    {
        std::vector<std::string> names{a, "U", "p_rgh"};
        if (f.turbulence.on)
        {
            names.insert(names.end(), {"k", "epsilon", "omega", "nut"});
        }
        for (const std::string& n : names)
        {
            if (n == a && f.alphaCtl.nAlphaSubCycles > 1)
            {
                continue;
            }
            if (w.startHolds(n + "_0"))
            {
                w.refuseAtFirstWrite(n + "_0", "the start directory holds it, and OpenFOAM reads it as an old-time "
                                               "level and writes it back at every write time");
            }
        }
    }
    // a sub-cycled alpha's old time is AUTO_WRITE (GeometricField::storeOldTime gives the level the
    // field's writeOpt once the sub-cycle has made it an old-old one, GeometricField.C:935-938) -- at every
    // write time, the first included. On a refining mesh OpenFOAM maps that level with the mesh
    // (MapGeometricFields: storeOldTimes, then the same cell mapper as alpha), so it is alpha as the mesh
    // update left it: the driver takes the level's copy after the update, not at the step's start.
    if (f.alphaCtl.nAlphaSubCycles > 1)
    {
        w.writeAlphaOld();
        // ...taken at the step's first mesh update. Under moveMeshOuterCorrectors a refining mesh updates again
        // at every corrector, and each change maps the restored old level anew (MapGeometricFields at the same
        // time index); that re-mapping is not carried, so the file is refused rather than written from the
        // first update alone.
        if (f.amr && f.amr->active && f.moveMeshOuterCorrectors)
        {
            w.refuseAtFirstWrite(a + "_0", "a sub-cycled alpha's old time on a refining mesh updated at every "
                                           "outer corrector (moveMeshOuterCorrectors), which OpenFOAM maps at "
                                           "each change");
        }
        // a restart whose start directory holds alpha_0 gives OpenFOAM's old level that FILE's contact-angle
        // gradient (readGradientEntry, alphaContactAngleTwoPhaseFvPatchScalarField.C:73-77). It was refused
        // here as not read; it is read now (noteAlphaOldFromStart), and
        // tests/interfoam_write/core/contact_angle_restart.sh holds the alpha_0 a restart writes.
        for (std::size_t pi = 0; w.startHoldsAlphaOld() && pi < f.alpha1.boundary.size(); ++pi)
        {
            if (f.alpha1.boundary[pi]->contactAngleTheta0() >= scalar(0))
            {
                w.noteAlphaOldFromStart(a, patches, static_cast<label>(f.alpha1.internal.size()));
                break;
            }
        }
    }
    if (f.ddtU == DdtScheme::CrankNicolson)
    {
        // WRITTEN on a moving mesh under kEpsilon's uniform lineage or no closure, which is what
        // RAS/floatingObject gates. Each other shape names the files OpenFOAM would write for IT.
        bool written = true;
        if (!f.dynamicMesh)
        {
            w.refuseAtFirstWrite(
                "ddt0(rho,U), ddtCorrDdt0(U), ddtCorrDdt0(phi), U_0, phi_0",
                "CrankNicolson's state on a mesh that does not move, whose flux forms "
                "(CrankNicolsonDdtScheme.C:1262-1322) are not gated in the writer");
            written = false;
        }
        if (f.turbulence.on && (f.turbulence.model != InterRasModel::KEpsilon || f.turbulence.variableDensity))
        {
            w.refuseAtFirstWrite(
                "the closure's ddt0 fields and old-time levels",
                "CrankNicolson under a closure other than kEpsilon's uniform lineage, whose written state is "
                "not gated");
            written = false;
        }
        if (f.amr && f.amr->active)
        {
            w.refuseAtFirstWrite(
                "ddt0(rho,U), ddtCorrDdt0(U), U_0",
                "CrankNicolson's state on a refining mesh, whose mapped patch values are not kept");
            written = false;
        }
        for (const FvPatch& p : w.patches())
        {
            if (p.type != "empty" && isConstraintType(p.type))
            {
                w.refuseAtFirstWrite(
                    "ddt0(rho,U), ddtCorrDdt0(U)",
                    "CrankNicolson's ddt0 fields on the " + p.type + " patch `" + p.name
                    + "`, whose patch form is not gated");
                written = false;
                break;
            }
        }
        if (written)
        {
            w.writeCrankNicolson();
        }
    }
    if (f.ddtU == DdtScheme::backward)
    {
        w.refuseAtFirstWrite("the old-old time levels", "backward keeps a second old-time level, whose written "
                                                        "form is not transcribed");
    }
    if (f.lts || f.ddtU == DdtScheme::localEuler)
    {
        w.writeRDeltaT();
    }
    // a dynamic mesh's state, by what moves it. A solidBody motion writes the mesh itself -- points, meshPhi,
    // Uf -- and nothing of its own. A refining mesh writes its topology and hexRef8's state too; the other
    // motion solvers their own fields. Each is refused by name until it is written.
    if (f.meshIsDynamic)
    {
        if (f.amr && f.amr->active)
        {
            // what the writer can echo, each alternative named here and not inside write(): the patch
            // types whose polyPatch::write is type/inGroups/nFaces/startFace alone (coupled, cyclic,
            // processor and generic add entries of their own, polyPatch.C:437-443), no physicalType (brae
            // does not keep it), and the zone forms an oracle holds -- `0()`, and motorBike's empty
            // pointZone. A zone with members, or a cell or face zone entry at all, is not written.
            std::string why;
            for (const FvPatch& p : w.patches())
            {
                if (p.type != "patch" && p.type != "wall")
                {
                    why = "patch `" + p.name + "` is `" + p.type + "`";
                }
            }
            std::ifstream boundaryIn(f.amr->polyMeshDir + "/boundary");
            const std::string boundaryText((std::istreambuf_iterator<char>(boundaryIn)),
                                           std::istreambuf_iterator<char>());
            if (boundaryText.find("physicalType") != std::string::npos)
            {
                why = "a patch sets physicalType";
            }
            if (!f.amr->cellZoneEntries.empty() || !f.amr->faceZoneEntries.empty())
            {
                why = "the mesh has cell or face zone entries";
            }
            for (const ZoneEntry& z : f.amr->pointZoneEntries)
            {
                if (z.type != "pointZone" || z.nMembers != 0 || z.extraKeys)
                {
                    why = "pointZone `" + z.name + "` has members or entries beyond its type";
                }
            }
            if (!why.empty())
            {
                w.refuseAtFirstWrite("polyMesh/{boundary,cellZones,faceZones,pointZones}", why + ", which the "
                                     "refining mesh's writer does not echo");
            }
            // the motion a refining mesh may also carry (dynamicRefineFvMesh is a
            // dynamicMotionSolverListFvMesh): its points, meshPhi and Uf, and points0 after a change
            const bool moves = f.dynamicMesh != nullptr;
            if (moves && !f.dynamicMesh->solidBodyOnly())
            {
                w.refuseAtFirstWrite("the motion solver's own state", "a refining mesh moved by a solver other "
                                     "than solidBody");
            }
            if (moves)
            {
                w.writeMeshMotion();
            }
            w.writeRefineMesh(moves);
        }
        else if (f.dynamicMesh && f.dynamicMesh->solidBodyOnly())
        {
            w.writeMeshMotion();
        }
        else if (f.dynamicMesh && f.dynamicMesh->displacement())
        {
            w.writeMeshMotion();
            w.writeDisplacement();
        }
        else if (f.dynamicMesh && f.dynamicMesh->rigidBody())
        {
            w.writeMeshMotion();
            w.writeRigidBody();
        }
        else if (f.dynamicMesh && f.dynamicMesh->sixDoF())
        {
            w.writeMeshMotion();
            w.writeSixDoF();
        }
        else
        {
            w.refuseAtFirstWrite("the motion solver's own state",
                                 "a dynamic mesh the writer does not know (dynamicMotionSolverFvMesh.C)");
        }
    }
    // correctPhi's rAU: written where every patch holds its face cells' value, is a type-only constraint
    // (cyclic included), or is a cyclicAMI the host loop coupled -- whose value is the coupled 1/A,
    // 1/(w*A_P + (1 - w)*A_N), evaluated at the write. Any other coupled patch's is not kept.
    if (f.correctPhi)
    {
        bool coupled = false;
        for (const FvPatch& p : w.patches())
        {
            coupled = coupled || (p.type != "empty" && p.type != "wedge" && p.type != "symmetryPlane"
                                  && p.type != "symmetry" && p.type != "cyclic"
                                  && !(isCyclicAMIFv(p.type) && p.coupled) && isConstraintType(p.type));
        }
        if (coupled)
        {
            w.refuseAtFirstWrite("rAU", "correctPhi's field on a coupled patch (the coupled 1/A)");
        }
        else
        {
            w.writeRAU();
        }
    }
    // the wave models' state files: written when every model's entry is one the writer can echo -- words,
    // numbers and lists of them. Not echoed, each named here rather than at the write: a sub-dictionary
    // (OpenFOAM writes a nested block, which no shipped wave tutorial holds and so nothing could gate), a
    // quoted string (the tokenizer drops the quotes), a uniform list `N{v}` (read as the list, which the
    // echo would write out), and a token OpenFOAM tokenizes differently (echoableToken).
    if (f.waves.any)
    {
        bool echoable = !f.waves.quotedString;
        for (std::size_t pi = 0; pi < f.waves.alphaPatch.size(); ++pi)
        {
            if (!f.waves.alphaPatch[pi] && !(pi < f.waves.UPatch.size() && f.waves.UPatch[pi]))
            {
                continue;
            }
            std::vector<const FoamDict*> dicts{f.waves.waveProperties.subDict(w.patches()[pi].name)};
            if (pi < f.waves.stored.size() && f.waves.stored[pi])
            {
                dicts.push_back(f.waves.stored[pi].get());
            }
            for (const FoamDict* d : dicts)
            {
                if (!d)
                {
                    continue;
                }
                echoable = echoable && d->subs.empty();
                // a uniform list `N{v}` reaches the leaf written out, `N ( v ... v )` (FoamDict::uniformLists)
                echoable = echoable && d->uniformLists.empty();
                for (const auto& leafEntry : d->leaves)
                {
                    echoable = echoable && leafEntry.first != "{" && leafEntry.first != "}";
                    for (const std::string& token : leafEntry.second)
                    {
                        echoable = echoable && echoableToken(token);
                    }
                }
            }
        }
        if (echoable)
        {
            w.writeWaveState(&f.waves);
        }
        else
        {
            w.refuseAtFirstWrite("uniform/waveProperties.<patch>", "a wave model's entry holds a "
                                 "sub-dictionary, a quoted string, a uniform `N{v}` list or a token OpenFOAM "
                                 "splits, which the writer does not echo");
        }
    }
}

std::vector<std::vector<scalar>> staticPressureBoundary(
    const GeometricField<scalar>& p_rgh,
    const std::vector<std::vector<scalar>>& rhoBnd,
    const std::vector<std::vector<scalar>>& ghfBoundary)
{
    std::vector<std::vector<scalar>> pb(p_rgh.boundary.size());
    for (std::size_t pi = 0; pi < p_rgh.boundary.size(); ++pi)
    {
        const std::vector<scalar>& prghB = p_rgh.boundary[pi]->value();
        pb[pi].assign(prghB.size(), scalar(0));
        for (std::size_t k = 0; k < prghB.size() && pi < rhoBnd.size() && k < rhoBnd[pi].size()
                                && pi < ghfBoundary.size() && k < ghfBoundary[pi].size(); ++k)
        {
            pb[pi][k] = prghB[k] + rhoBnd[pi][k]*ghfBoundary[pi][k];
        }
    }
    return pb;
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
