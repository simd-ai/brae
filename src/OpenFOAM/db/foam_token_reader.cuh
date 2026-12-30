#pragma once
// Minimal OpenFOAM ASCII reader. Strips the banner / comments and the FoamFile header
// dict, then exposes the payload as a flat token stream with typed cursor reads. Adjacent
// punctuation is split ( '3(0 1 2)' -> '3' '(' '0' '1' '2' ')' ), so polyMesh face lists
// and (x y z) point tuples parse uniformly. Sufficient for polyMesh + simple field files.
#include "cf_types.cuh"
#include <string>
#include <vector>
#include <utility>
#include <cstddef>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace brae {

// OpenFOAM's tokenizer rounds a scalar within VSMALL (1e-300) of zero to zero as it reads it (ISstream.C:782, readScalar ->
// readDouble, Scalar.C:104-109: `parsed >= -ScalarVSMALL && parsed <= ScalarVSMALL ? 0`; doubleScalar.H:64). Every read
// path that turns a case's text into a scalar takes it here: TokenStream::nextScalar, the dictionary's scalarOr and
// scalarListOr, the field reader's entries and the polyMesh points scan. CONTROL BRAE_CONTROL_SCALAR_UNDERFLOW_KEPT=1: the
// value as strtod reads it.
inline double foamRoundUnderflow(double parsed)
{
    static const bool underflowKept = std::getenv("BRAE_CONTROL_SCALAR_UNDERFLOW_KEPT") != nullptr;
    if (!underflowKept && parsed >= -1.0e-300 && parsed <= 1.0e-300)
    {
        return 0.0;
    }
    return parsed;
}

// One token OpenFOAM's tokenizer reads as a number: it starts with a digit, `.` or `-`, every character is one its number
// scan takes (digits, `+`, `-`, `.`, `e`, `E`, ISstream.C:712-745), and it reads whole as a label or a scalar
// (ISstream.C:765-790). A lone `-` is punctuation (ISstream.C:769-772), and so is a `+` before anything (:586-593).
inline bool isFoamNumberToken(const std::string& s)
{
    if (s.empty() || s == "-" || !((s[0] >= '0' && s[0] <= '9') || s[0] == '.' || s[0] == '-'))
    {
        return false;
    }
    for (const char c : s)
    {
        if (!((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E'))
        {
            return false;
        }
    }
    char* end = nullptr;
    std::strtod(s.c_str(), &end);
    return end != s.c_str() && *end == '\0';
}

// CONTROL BRAE_CONTROL_DICT_NUMBER_PREFIX=1: a number token read through its longest number prefix, as strtod and
// std::stoi read it, and no token refused for what follows its number, as before (foamReadScalar, foamReadLabel,
// refuseIllDefinedNumbers)
inline bool foamNumberPrefixKept()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_DICT_NUMBER_PREFIX") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_DICT_NUMBER_PREFIX INJECTED: a number token is read through its longest "
                        "number prefix; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// A token that starts as a number does (a digit, `.` or `-`, ISstream.C:712-715) and is not one number whole: OpenFOAM's
// tokenizer reads the number and then the rest as tokens of their own (`1/2` the number 1, `/` and 2, ISstream.C:
// 560-575), where brae's reader would take the prefix alone. Refused by name: `what` is the value being read. A `]` after
// the number is a dimension set's close (`0]`, the END_SQR punctuation after the number), which brae's tokenizer keeps
// glued and its readers take apart.
inline void refuseNumberPrefix(const std::string& token, const char* what)
{
    const std::size_t close = token.find_last_not_of(']');
    const std::string num = close == std::string::npos ? std::string() : token.substr(0, close + 1);
    if (!num.empty() && num != "-" && (std::isdigit(static_cast<unsigned char>(num[0])) || num[0] == '.'
                                       || num[0] == '-')
        && !isFoamNumberToken(num) && !foamNumberPrefixKept())
    {
        throw std::runtime_error("brae: `" + token + "` where " + what + " is read is not one number: OpenFOAM's "
                                 "tokenizer reads the number it starts with and the rest as tokens of their own "
                                 "(ISstream.C:560-575, :712-791), where brae would read the number alone. Refused.");
    }
}

// One token as OpenFOAM's readScalar reads it, for the paths that called std::stod: the same std::invalid_argument when the
// token starts with no number and std::out_of_range on an overflow, but no throw on an underflow. glibc's strtod flags a
// result below the smallest normal double with ERANGE too, so std::stod("1e-310") threw where OpenFOAM reads 0.
// A token that starts as a number and is not one number whole is refused (refuseNumberPrefix): strtod's prefix read
// took `1-3` as 1.
inline double foamReadScalar(const std::string& token)
{
    refuseNumberPrefix(token, "a scalar");
    const char* begin = token.c_str();
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(begin, &end);
    if (end == begin)
    {
        throw std::invalid_argument("stod");
    }
    if (errno == ERANGE && (parsed > 1.0 || parsed < -1.0))
    {
        throw std::out_of_range("stod");
    }
    return foamRoundUnderflow(parsed);
}

// One token as OpenFOAM's int32 read takes it (int32IO.C:74-149): a label token as it is, a scalar token rounded when it
// is integral within 1e-4 (`2.0`, `20e-1`: 2), else OpenFOAM stops, "Expected integral (int32), found non-integral
// value" (:122-140), or "value out-of-range" past 32 bits (:126-131); any other token stops it, "Wrong token type -
// expected label (int32), found ..." (:134-145). std::stoi read `20e-1` as 20 and `2.5` as 2.
inline int foamReadLabel(const std::string& token)
{
    if (foamNumberPrefixKept())
    {
        return std::stoi(token);
    }
    refuseNumberPrefix(token, "a label");
    if (!isFoamNumberToken(token))
    {
        throw std::runtime_error("brae: `" + token + "` where a label is read: OpenFOAM stops, \"Wrong token type - "
                                 "expected label (int32), found ...\" (int32IO.C:134-145). Refused.");
    }
    const double sval = std::strtod(token.c_str(), nullptr);
    const double parsed = std::round(sval);
    if (parsed < -2147483648.0 || parsed > 2147483647.0)
    {
        throw std::runtime_error("brae: `" + token + "` where a label is read: OpenFOAM stops, \"Expected integral "
                                 "(int32), value out-of-range\" (int32IO.C:126-131). Refused.");
    }
    if (std::abs(sval - parsed) > 1e-4)
    {
        throw std::runtime_error("brae: `" + token + "` where a label is read: OpenFOAM stops, \"Expected integral "
                                 "(int32), found non-integral value\" (int32IO.C:132-140). Refused.");
    }
    return static_cast<int>(parsed);
}

// foamReadLabel with strtol's speed on a token that is one label whole, for the list readers
inline int foamListLabel(const std::string& token)
{
    char* end = nullptr;
    const long v = std::strtol(token.c_str(), &end, 10);
    if (end != token.c_str() && *end == '\0' && v >= -2147483648L && v <= 2147483647L)
    {
        return static_cast<int>(v);
    }
    return foamReadLabel(token);
}

// Slurp a whole file, transparently handling gzip and resolving <base> -> <base>.gz when <base> is absent
// (OF writeCompression). maxBytes>0 stops early (header sniffing). Throws "cannot open" if neither exists.
std::vector<char> gzSlurp(const std::string& base, std::size_t maxBytes = 0);

// Format of a foam file ("ascii" or "binary") from its FoamFile header `format` entry.
std::string foamFormat(const std::string& path);
// The FoamFile header's `class` (volVectorField, surfaceScalarField, ...); empty when the header names none
std::string foamClass(const std::string& path);
// `//` and `/* */` comments removed, as OpenFOAM's lexer drops them
std::string stripFoamComments(const std::string& s);
// `text`, the dictionary file `path`'s, with its #include, #includeEtc and #sinclude expanded where they stand
std::string expandDictIncludes(const std::string& text, const std::string& path);
// OpenFOAM's tokenizer's numbers over `text`: the first it cannot read, or with `glued` the first with a word glued after
// it, or "" (foam_token_reader.cu); refuseIllDefinedNumbers stops on either, naming `path`
std::string foamIllDefinedNumber(const std::string& text, bool& glued);
void refuseIllDefinedNumbers(const std::string& text, const std::string& path);

// Binary polyMesh list readers (used when foamFormat(path) == "binary"). The boundary file
// is always an ASCII dictionary, so it uses TokenStream regardless of format.
std::vector<vector> readBinaryPoints(const std::string& path);
std::vector<label>  readBinaryLabelList(const std::string& path);

// A polyMesh labelList in EITHER format, which is the only way to read one safely: `owner`, `neighbour`,
// `cellLevel` and `pointLevel` are all written in the case's own writeFormat, and motorBike's controlDict
// says `binary`. This was file-static in primitive_mesh.cu serving owner and neighbour alone; the
// refinement-state reader needs the same two branches, and a second copy of a format switch is how the
// cellZones reader came to be ASCII-only.
std::vector<label>  readLabelListFile(const std::string& path);
void readBinaryCompactFaces(const std::string& path, std::vector<label>& offsets, std::vector<label>& verts);

// Binary constant/polyMesh/cellZones reader. cellZones is a MIXED file: the ZoneMesh structure
// (nZones, zone names, `{ type cellZone; cellLabels ... }`) is ASCII, but each zone's cellLabels
// list payload is a raw binary blob. The ASCII TokenStream mangles that blob, so binary meshes
// need this dedicated parser. Returns (zoneName -> cell labels) in file order.
std::vector<std::pair<std::string, std::vector<label>>> readBinaryCellZones(const std::string& path);

class TokenStream
{
public:
    // expandVars: also expand OpenFOAM in-file $variable macros (e.g. `Uinlet (0 1 0); ... $Uinlet`) after the
    // #include expansion. Off by default (mesh/polyMesh files have no macros and skip the cost); the field reader
    // turns it on so `0/` field files using $-macros parse like OF.
    explicit TokenStream(const std::string& path, bool expandVars = false);

    bool               eof()  const { return pos_ >= toks_.size(); }
    const std::string& peek() const;
    std::string        next();
    void               expect(const std::string& t);
    label              nextLabel();
    scalar             nextScalar();
    // A `#{ ... #}` verbatim block is one token, a placeholder word; this returns the block's raw text
    // (comments, quotes and `$` intact, delimiters excluded) for such a token, false for any other.
    bool               verbatim(const std::string& token, std::string& body) const;
    // OpenFOAM's uniform list `N{v}` reaches the readers written out as `N ( v ... v )`, N copies, the list
    // List::readList makes of it (foam_token_reader.cu, expandUniformList). True when the token at the cursor is
    // the `(` of such a list: for a writer that echoes a dictionary's text, which would otherwise echo the
    // written-out form where OpenFOAM's file holds `N{v}`.
    bool               uniformListAt() const;
    // whether the token at `i` was a quoted string, its quotes stripped (a string token, ISstream.C:597-613)
    bool               quotedAt(std::size_t i) const;
    // the sign, `-` or `+`, the token at `i` was written with apart from its number (`- 3`, `+3`), which it holds
    // applied (foam_token_reader.cu, joinSigns); 0 for any other token
    char               signAt(std::size_t i) const;
    // the cursor, and the token at `i` before it
    std::size_t        position() const { return pos_; }
    const std::string& tokenAt(std::size_t i) const { return toks_[i]; }

private:
    std::vector<std::string> toks_;
    std::vector<std::string> verbatim_;   // the raw bodies, indexed by the placeholder's number
    std::vector<std::size_t> uniformOpen_;   // positions in toks_ of each written-out uniform list's `(`, ascending
    std::vector<char>        quoted_;        // per token of toks_: a quoted string
    std::vector<char>        signs_;         // per token of toks_: the sign written apart from its number, or 0
    std::size_t              pos_ = 0;
};

} // namespace brae
