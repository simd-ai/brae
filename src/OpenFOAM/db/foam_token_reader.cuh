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

// One token as OpenFOAM's readScalar reads it, for the paths that called std::stod: the same std::invalid_argument when the
// token starts with no number and std::out_of_range on an overflow, but no throw on an underflow. glibc's strtod flags a
// result below the smallest normal double with ERANGE too, so std::stod("1e-310") threw where OpenFOAM reads 0.
inline double foamReadScalar(const std::string& token)
{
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
