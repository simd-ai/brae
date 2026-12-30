#pragma once
// Function1<Type>::New for brae: an entry of a dictionary read into the shared evaluator (Function1Of, function1.cuh) the
// way OpenFOAM v2412 selects and constructs it (Function1New.C:36-150):
//   * a dictionary entry `key { type <t>; ... }`: <t> from its `type`, the type built on that dictionary;
//   * a primitive entry whose first token is a word `key <t> ...;`: the type built on `keyCoeffs` when the dictionary
//     has one, else on the dictionary itself (optionalSubDict, Function1New.C:121-132);
//   * a primitive entry that starts with a value `key 1.5;` / `key (1 0 0);`: a constant of it;
//   * absent: refused as OpenFOAM refuses it ("Missing or invalid Function1 entry"), or null when not mandatory.
// Each type then looks up its own entries in the dictionary it was built on, as its constructor does -- Constant and
// Table look for `key` there first (Constant.C:56-80, Table.C:36-90), so `key table;` with a `keyCoeffs { values ...; }`
// takes the values. Every type of makeFunction1s.C is built; functionObjectValue and functionObjectTrigger (they read
// another function object's result) and coded (read by the callers that carry it, codedFunction1.cuh) are refused by
// name here.

#include "foam_dict.cuh"
#include "foam_token_reader.cuh"
#include "function1.cuh"
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {

// Where a Function1 is read: `who` prefixes every message ("patch 'inlet' of 0/U: "), caseDir expands <case>,
// <constant>, <system> and $FOAM_CASE in a file name (fileName::expand, stringOps::inplaceExpand)
struct Function1Context
{
    std::string who;
    std::string caseDir;
};

namespace function1Detail {

// a dictionary's own entry of that name, literally (keyType::LITERAL in every Function1 lookup)
inline const std::vector<std::string>* literalLeaf(
    const FoamDict& d,
    const std::string& key)
{
    const std::vector<std::string>* hit = nullptr;
    for (const auto& l : d.leaves)
    {
        if (l.first == key)
        {
            hit = &l.second;
        }
    }
    if (hit)
    {
        d.queried.insert(key);
    }
    return hit;
}

inline const FoamDict* literalSub(
    const FoamDict& d,
    const std::string& key)
{
    const FoamDict* hit = nullptr;
    for (const auto& s : d.subs)
    {
        if (s.first == key)
        {
            hit = &s.second;
        }
    }
    if (hit)
    {
        d.queried.insert(key);
    }
    return hit;
}

// the entry `key` of d, literally: of a value and a block of that name, the one written last (dictionary.C:641-670), or
// the block where brae does not know the order (`ordered` false)
struct LiteralEntry
{
    const std::vector<std::string>* leaf = nullptr;
    const FoamDict* sub = nullptr;
    bool ordered = true;
};

inline LiteralEntry literalEntry(
    const FoamDict& d,
    const std::string& key)
{
    LiteralEntry e;
    e.sub = literalSub(d, key);
    e.leaf = literalLeaf(d, key);
    if (e.sub && e.leaf)
    {
        const FoamDict::Answer a = d.answer(key, false);
        e.ordered = a.ordered;
        if (!a.ordered || a.block)
        {
            e.leaf = nullptr;
        }
        else
        {
            e.sub = nullptr;
        }
    }
    return e;
}

inline bool isNumberToken(const std::string& t)
{
    if (t.empty())
    {
        return false;
    }
    const char* b = t.c_str();
    char* e = nullptr;
    std::strtod(b, &e);
    return e != b && *e == '\0';
}

// a word token as ISstream makes one: not a number and not punctuation
inline bool isWordToken(const std::string& t)
{
    if (t.empty() || isNumberToken(t))
    {
        return false;
    }
    const char c = t[0];
    return c != '(' && c != ')' && c != '[' && c != ']' && c != '{' && c != '}' && c != ';' && c != ',';
}

// tokens read in order, with OpenFOAM's messages for what does not fit
class Cursor
{
public:
    Cursor(
        const std::vector<std::string>& toks,
        std::string where)
        : toks_(toks),
          where_(std::move(where))
    {
    }

    bool eof() const { return pos_ >= toks_.size(); }
    const std::string& peek() const
    {
        static const std::string none;
        return eof() ? none : toks_[pos_];
    }
    std::string next()
    {
        if (eof())
        {
            throw std::runtime_error("brae: " + where_ + ": attempt to read beyond EOF");
        }
        return toks_[pos_++];
    }
    void expect(const std::string& t)
    {
        const std::string got = next();
        if (got != t)
        {
            throw std::runtime_error("brae: " + where_ + ": expected `" + t + "`, found `" + got + "`");
        }
    }
    scalar nextScalar()
    {
        const std::string t = next();
        if (!isNumberToken(t))
        {
            throw std::runtime_error("brae: " + where_ + ": expected a number, found `" + t + "`");
        }
        return static_cast<scalar>(foamReadScalar(t));
    }
    label nextLabel()
    {
        const std::string t = next();
        if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos)
        {
            throw std::runtime_error("brae: " + where_ + ": expected a label, found `" + t + "`");
        }
        return static_cast<label>(std::stol(t));
    }
    // dictionary::checkITstream (dictionary.C:252-311): tokens left over after the value stop OpenFOAM
    void checkEnd()
    {
        if (!eof())
        {
            throw std::runtime_error("brae: " + where_ + ": excess tokens after the value, starting at `" + peek()
                                     + "` (dictionary::checkITstream, OpenFOAM stops)");
        }
    }
    const std::string& where() const { return where_; }

private:
    const std::vector<std::string>& toks_;
    std::size_t pos_ = 0;
    std::string where_;
};

template<class Type>
Type readValue(Cursor& c);

template<>
inline scalar readValue<scalar>(Cursor& c)
{
    return c.nextScalar();
}

template<>
inline vector readValue<vector>(Cursor& c)
{
    c.expect("(");
    vector v;
    v.x = c.nextScalar();
    v.y = c.nextScalar();
    v.z = c.nextScalar();
    c.expect(")");
    return v;
}

// a List<T> as List::readList takes it (ListIO.C:210-290): `( ... )` or `N ( ... )` with exactly N items (`N{v}` reaches
// here written out as `N ( v ... v )`, TokenStream::uniformListAt)
template<class Item, class ReadItem>
std::vector<Item> readList(
    Cursor& c,
    ReadItem readItem)
{
    std::vector<Item> out;
    long n = -1;
    if (!c.eof() && c.peek() != "(")
    {
        n = c.nextLabel();
    }
    c.expect("(");
    while (!c.eof() && c.peek() != ")")
    {
        out.push_back(readItem(c));
    }
    c.expect(")");
    if (n >= 0 && static_cast<long>(out.size()) != n)
    {
        throw std::runtime_error("brae: " + c.where() + ": a list of size " + std::to_string(n) + " holds "
                                 + std::to_string(out.size()) + " items (List::readList stops)");
    }
    return out;
}

// List<Tuple2<scalar, Type>>: every item `( x value )`
template<class Type>
std::vector<std::pair<scalar, Type>> readTableList(Cursor& c)
{
    return readList<std::pair<scalar, Type>>(c,
                                             [](Cursor& k)
                                             {
                                                 k.expect("(");
                                                 const scalar x = k.nextScalar();
                                                 const Type v = readValue<Type>(k);
                                                 k.expect(")");
                                                 return std::pair<scalar, Type>(x, v);
                                             });
}

// a file name's `$` name as getVariable reads it without a dictionary: `:-word`, `:+word`, else the environment's;
// empty stops OpenFOAM, "Unknown variable" (stringOps.C:294-325, :377-445)
inline std::string fileNameVariable(
    const std::string& name,
    const std::string& raw,
    const Function1Context& ctx,
    const std::string& caseDir)
{
    char alt = 0;
    std::size_t at = 0;
    for (std::size_t p = name.find(':'); p != std::string::npos && p + 1 < name.size(); p = name.find(':', p + 1))
    {
        if (name[p + 1] == '-' || name[p + 1] == '+')
        {
            alt = name[p + 1];
            at = p;
            break;
        }
    }
    const std::string lookup = alt ? name.substr(0, at) : name;
    std::string value;
    if (lookup == "FOAM_CASE")
    {
        value = caseDir;
    }
    else if (const char* env = std::getenv(lookup.c_str()))
    {
        value = env;
    }
    if (value.empty() ? alt == '-' : alt == '+')
    {
        value = name.substr(at + 2);
    }
    if (value.empty())
    {
        throw std::runtime_error("brae: " + ctx.who + "file name `" + raw + "` names $" + lookup + ", which "
                                 + (std::getenv(lookup.c_str()) ? "is empty" : "is not set") + (alt ? " with an empty "
                                 "word after `:" + std::string(1, alt) + "`" : std::string()) + ": OpenFOAM stops, "
                                 "\"Unknown variable '" + lookup + "'\" (stringOps.C:418-441)");
    }
    return value;
}

// the `$` at s[i], `i` moved past it: `${...}` expanded inside first, `$NAME` over alphanumerics . : _, a `$` before
// anything else kept, `${{` refused (stringOps.C:280-288, :458-605)
inline std::string fileNameDollar(
    const std::string& s,
    std::size_t& i,
    const std::string& raw,
    const Function1Context& ctx,
    const std::string& caseDir)
{
    if (i + 1 < s.size() && s[i + 1] == '{')
    {
        if (i + 2 < s.size() && s[i + 2] == '{')
        {
            throw std::runtime_error("brae: " + ctx.who + "file name `" + raw + "` holds a `${{` expression, which "
                                     "OpenFOAM evaluates (stringOps.C:470-476, :546-581); brae does not. Refused.");
        }
        std::string name;
        for (i += 2; i < s.size(); )
        {
            if (s[i] == '}')
            {
                ++i;
                return fileNameVariable(name, raw, ctx, caseDir);
            }
            if (s[i] == '$')
            {
                name += fileNameDollar(s, i, raw, ctx, caseDir);
                continue;
            }
            name += s[i++];
        }
        throw std::runtime_error("brae: " + ctx.who + "file name `" + raw + "` has an unclosed ${");
    }
    std::size_t e = i + 1;
    while (e < s.size() && (std::isalnum(static_cast<unsigned char>(s[e])) || s[e] == '.' || s[e] == ':' || s[e] == '_'))
    {
        ++e;
    }
    if (e == i + 1)
    {
        ++i;
        return "$";
    }
    const std::string name = s.substr(i + 1, e - i - 1);
    i = e;
    return fileNameVariable(name, raw, ctx, caseDir);
}

// stringOps.C:75-126 (expandLeadingTag), :186-219 (expandLeading): a <case>, <constant> or <system> tag at the start of
// the name only, and only before a `/` or the name's end, after its `$` names are expanded (stringOps.C:685); a tag
// anywhere else, or another tag, stays as written
inline std::string expandLeadingFileTag(
    const std::string& s,
    const std::string& caseDir)
{
    if (s.empty() || s[0] != '<')
    {
        return s;
    }
    const std::size_t close = s.find('>');
    if (close == std::string::npos || (close + 1 < s.size() && s[close + 1] != '/'))
    {
        return s;
    }
    const std::string tag = s.substr(1, close - 1);
    const std::string file = close + 1 < s.size() ? s.substr(close + 2) : std::string();
    std::string dir;
    if (tag == "case")
    {
        dir = caseDir;
    }
    else if (tag == "constant" || tag == "system")
    {
        dir = caseDir + "/" + tag;
    }
    else
    {
        return s;
    }
    return file.empty() ? dir : dir + "/" + file;
}

// a tag anywhere in a file name read as a leading one, before its `$` names, as brae read it before
inline bool fileNameTagsAnywhere()
{
    return dictControl("BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE", "a file name's <case>, <constant> and <system> are "
                       "expanded wherever they stand, before its `$` names");
}

// fileName::expand (string.C:173-177, stringOps.C:609-700): each `$` name as fileNameDollar reads it, `\$` kept, then a
// leading <case>, <constant> or <system> tag (expandLeadingFileTag) or ~ for HOME.
// CONTROL BRAE_CONTROL_FILE_NAME_VARIABLES_PLAIN=1: the `$` names as before
// CONTROL BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE=1: the tags expanded anywhere, before the `$` names, as before
inline std::string expandFileName(
    const std::string& raw,
    const Function1Context& ctx)
{
    std::string s = raw;
    const std::string caseDir = ctx.caseDir.empty() ? std::string(".") : ctx.caseDir;
    auto replaceAll = [&s](const std::string& a, const std::string& b)
    {
        std::size_t p = 0;
        while ((p = s.find(a, p)) != std::string::npos)
        {
            s.replace(p, a.size(), b);
            p += b.size();
        }
    };
    const bool anywhere = fileNameTagsAnywhere();
    if (anywhere)
    {
        replaceAll("<case>", caseDir);
        replaceAll("<constant>", caseDir + "/constant");
        replaceAll("<system>", caseDir + "/system");
    }
    std::string out;
    static const bool plain = std::getenv("BRAE_CONTROL_FILE_NAME_VARIABLES_PLAIN") != nullptr;
    if (plain && s.find('$') != std::string::npos)
    {
        std::printf("CONTROL BRAE_CONTROL_FILE_NAME_VARIABLES_PLAIN INJECTED: a file name's `$` names read as before; "
                    "this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    for (std::size_t i = 0; i < s.size() && !plain; )
    {
        if (s[i] != '$' || i + 1 >= s.size() || (i > 0 && s[i - 1] == '\\'))
        {
            out += s[i++];
            continue;
        }
        out += fileNameDollar(s, i, raw, ctx, caseDir);
    }
    for (std::size_t i = 0; i < s.size() && plain; ++i)
    {
        if (s[i] != '$')
        {
            out += s[i];
            continue;
        }
        std::string var;
        std::size_t j = i + 1;
        if (j < s.size() && s[j] == '{')
        {
            const std::size_t k = s.find('}', j);
            if (k == std::string::npos)
            {
                throw std::runtime_error("brae: " + ctx.who + "file name `" + raw + "` has an unclosed ${");
            }
            var = s.substr(j + 1, k - j - 1);
            i = k;
        }
        else
        {
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_'))
            {
                var += s[j];
                ++j;
            }
            i = j - 1;
        }
        if (var == "FOAM_CASE")
        {
            out += caseDir;
            continue;
        }
        const char* env = std::getenv(var.c_str());
        if (!env)
        {
            throw std::runtime_error("brae: " + ctx.who + "file name `" + raw + "` names $" + var + ", which is not set: "
                                     "OpenFOAM stops, \"Unknown variable '" + var + "'\" (stringOps.C:418-441)");
        }
        out += env;
    }
    if (!anywhere)
    {
        out = expandLeadingFileTag(out, caseDir);
    }
    if (!out.empty() && out[0] == '~')
    {
        const char* home = std::getenv("HOME");
        out = std::string(home ? home : "") + out.substr(1);
    }
    return out;
}

// the file's whole content as tokens (the FoamFile header and comments dropped, as ISstream reads a List from it)
inline std::vector<std::string> fileTokens(
    const std::string& path,
    const Function1Context& ctx)
{
    std::ifstream probe(path);
    if (!probe.good())
    {
        throw std::runtime_error("brae: " + ctx.who + "cannot open file " + path + " (Table.C:72-79 / TableFile.C:57-64: "
                                 "OpenFOAM stops)");
    }
    TokenStream ts(path);
    std::vector<std::string> toks;
    while (!ts.eof())
    {
        toks.push_back(ts.next());
    }
    return toks;
}

// TableBase::initialise (TableBase.C:113-138): empty, or a sample not above the one before, stops OpenFOAM
template<class Type>
void checkTable(const Function1Of<Type>& f)
{
    if (f.table.empty())
    {
        throw std::runtime_error("brae: " + f.who + "Table for entry " + f.name + " is invalid (empty) "
                                 "(TableBase.C:117-122)");
    }
    for (std::size_t i = 1; i < f.table.size(); ++i)
    {
        if (f.table[i].first <= f.table[i - 1].first)
        {
            throw std::runtime_error("brae: " + f.who + "`" + f.name + "`: out-of-order value "
                                     + std::to_string(f.table[i].first) + " at index " + std::to_string(i)
                                     + " (TableBase.C:124-137, OpenFOAM stops)");
        }
    }
}

// TableBase's own keys, from the dictionary the table is built on (TableBase.C:69-86)
template<class Type>
void readTableBase(
    Function1Of<Type>& f,
    const FoamDict& coeffs)
{
    const std::vector<std::string>* ob = literalLeaf(coeffs, "outOfBounds");
    const std::vector<std::string>* is = literalLeaf(coeffs, "interpolationScheme");
    f.keys = readTableKeys(ob && !ob->empty() ? ob->front() : std::string(),
                           is && !is->empty() ? is->front() : std::string(),
                           f.who + "`" + f.name + "`");
}

inline scalar scalarEntry(
    const FoamDict& d,
    const std::string& key,
    const std::string& where)
{
    const std::vector<std::string>* v = literalLeaf(d, key);
    if (!v)
    {
        throw std::runtime_error("brae: " + where + "Entry '" + key + "' not found in dictionary (OpenFOAM stops)");
    }
    Cursor c(*v, where + "entry '" + key + "'");
    const scalar s = c.nextScalar();
    c.checkEnd();
    return s;
}

inline scalar scalarEntryOr(
    const FoamDict& d,
    const std::string& key,
    scalar def,
    const std::string& where)
{
    return literalLeaf(d, key) ? scalarEntry(d, key, where) : def;
}

// CSV<Type>::read (CSV.C:94-191) on the file's raw lines, and readScalar's whole-string rule (a value with trailing
// characters other than white space stops OpenFOAM)
inline scalar csvScalar(
    const std::string& s,
    const std::string& where)
{
    const char* b = s.c_str();
    char* e = nullptr;
    const double d = std::strtod(b, &e);
    // past VGREAT (1e300) readScalar fails too (Scalar.C:98-118, doubleScalar.H:60)
    bool bad = e == b || d > 1.0e+300 || d < -1.0e+300;
    for (const char* p = e; !bad && *p; ++p)
    {
        bad = !std::isspace(static_cast<unsigned char>(*p));
    }
    if (bad)
    {
        throw std::runtime_error("brae: " + where + "csvFile: `" + s + "` is not a number (readScalar stops)");
    }
    return foamRoundUnderflow(d);
}

}   // namespace function1Detail

template<class Type>
std::shared_ptr<const Function1Of<Type>> function1New(
    const std::string& entryName,
    const FoamDict& dict,
    const Function1Context& ctx,
    bool mandatory = true);

namespace function1Detail {

// the constructor of each type, on the dictionary `coeffs` the selector chose (Function1New.C:146)
template<class Type>
std::shared_ptr<const Function1Of<Type>> construct(
    const std::string& modelType,
    const std::string& entryName,
    const FoamDict& coeffs,
    const Function1Context& ctx)
{
    auto f = std::make_shared<Function1Of<Type>>();
    f->name = entryName;
    f->who = ctx.who;
    const std::string where = ctx.who + "`" + entryName + "` (" + modelType + ")";
    const bool scalarType = std::is_same<Type, scalar>::value;
    if (modelType == "constant" || modelType == "uniform")
    {
        // Constant.C:56-80: `key constant v;` / `key v;` in the dictionary, else its `value`
        f->kind = Function1Kind::constant;
        if (const std::vector<std::string>* v = literalLeaf(coeffs, entryName))
        {
            Cursor c(*v, where);
            if (isWordToken(c.peek()))
            {
                c.next();
            }
            f->value_ = readValue<Type>(c);
            c.checkEnd();
        }
        else
        {
            const std::vector<std::string>* v2 = literalLeaf(coeffs, "value");
            if (!v2)
            {
                throw std::runtime_error("brae: " + where + ": Entry 'value' not found in dictionary (Constant.C:78)");
            }
            Cursor c(*v2, where + " value");
            f->value_ = readValue<Type>(c);
            c.checkEnd();
        }
        return f;
    }
    if (modelType == "zero")
    {
        f->kind = Function1Kind::zero;
        return f;
    }
    if (modelType == "one")
    {
        f->kind = Function1Kind::one;
        return f;
    }
    if (modelType == "none")
    {
        f->kind = Function1Kind::none;
        return f;
    }
    if (modelType == "table")
    {
        // Table.C:36-90: inline after the type word, else a `file`, else `values`
        f->kind = Function1Kind::table;
        readTableBase(*f, coeffs);
        if (const std::vector<std::string>* v = literalLeaf(coeffs, entryName))
        {
            Cursor c(*v, where);
            if (isWordToken(c.peek()))
            {
                c.next();
            }
            f->table = readTableList<Type>(c);
            c.checkEnd();
        }
        else if (const std::vector<std::string>* fn = literalLeaf(coeffs, "file"))
        {
            // fName_ (Table.C:58), which its writeData writes in place of the values (Table.C:113-120)
            f->fileName = fn->empty() ? std::string() : fn->front();
            const std::string path = expandFileName(f->fileName, ctx);
            const std::vector<std::string> toks = fileTokens(path, ctx);
            Cursor c(toks, where + " file " + path);
            f->table = readTableList<Type>(c);
        }
        else
        {
            const std::vector<std::string>* vals = literalLeaf(coeffs, "values");
            if (!vals)
            {
                throw std::runtime_error("brae: " + where + ": Entry 'values' not found in dictionary (Table.C:84-88)");
            }
            Cursor c(*vals, where + " values");
            f->table = readTableList<Type>(c);
            c.checkEnd();
        }
        checkTable(*f);
        return f;
    }
    if (modelType == "tableFile")
    {
        // TableFile.C:36-70
        f->kind = Function1Kind::table;
        f->tableType = "tableFile";
        readTableBase(*f, coeffs);
        const std::vector<std::string>* fn = literalLeaf(coeffs, "file");
        if (!fn || fn->empty())
        {
            throw std::runtime_error("brae: " + where + ": Entry 'file' not found in dictionary (TableFile.C:49)");
        }
        f->fileName = fn->front();
        const std::string path = expandFileName(fn->front(), ctx);
        const std::vector<std::string> toks = fileTokens(path, ctx);
        Cursor c(toks, where + " file " + path);
        f->table = readTableList<Type>(c);
        checkTable(*f);
        return f;
    }
    if (modelType == "csvFile")
    {
        // CSV.C:200-226 (the keys) and :94-191 (the read)
        f->kind = Function1Kind::table;
        f->tableType = "csvFile";
        readTableBase(*f, coeffs);
        const long nHeaderLine = static_cast<long>(scalarEntry(coeffs, "nHeaderLine", where + " "));
        const long refColumn = static_cast<long>(scalarEntry(coeffs, "refColumn", where + " "));
        std::vector<long> cols;
        {
            const std::vector<std::string>* cv = literalLeaf(coeffs, "componentColumns");
            if (!cv)
            {
                throw std::runtime_error("brae: " + where + ": Entry 'componentColumns' not found in dictionary");
            }
            Cursor c(*cv, where + " componentColumns");
            for (const label l : readList<label>(c, [](Cursor& k) { return k.nextLabel(); }))
            {
                cols.push_back(l);
            }
            c.checkEnd();
            if (static_cast<int>(cols.size()) != Function1Ops<Type>::n)
            {
                throw std::runtime_error("brae: " + where + ": componentColumns does not have the expected length "
                                         + std::to_string(Function1Ops<Type>::n) + " (CSV.C:64-72)");
            }
        }
        char separator = ',';
        if (const std::vector<std::string>* sv = literalLeaf(coeffs, "separator"))
        {
            if (!sv->empty() && !sv->front().empty())
            {
                separator = sv->front()[0];
            }
        }
        const std::vector<std::string>* mv = literalLeaf(coeffs, "mergeSeparators");
        if (!mv || mv->empty())
        {
            throw std::runtime_error("brae: " + where + ": Entry 'mergeSeparators' not found in dictionary (CSV.C:222)");
        }
        const bool mergeSeparators = coeffs.switchOr("mergeSeparators", false);
        const std::vector<std::string>* fn = literalLeaf(coeffs, "file");
        if (!fn || fn->empty())
        {
            throw std::runtime_error("brae: " + where + ": Entry 'file' not found in dictionary (CSV.C:223)");
        }
        f->fileName = fn->front();
        f->csvHeaderLines = nHeaderLine;
        f->csvRefColumn = refColumn;
        f->csvComponentColumns = cols;
        f->csvSeparator = separator;
        f->csvMergeSeparators = mergeSeparators;
        const std::string path = expandFileName(fn->front(), ctx);
        std::ifstream in(path);
        if (!in.good())
        {
            throw std::runtime_error("brae: " + where + ": Cannot open CSV file for reading: " + path
                                     + " (CSV.C:101-106)");
        }
        long maxEntry = refColumn;
        for (const long cc : cols)
        {
            maxEntry = std::max(maxEntry, cc);
        }
        std::string line;
        long lineNo = 0;
        for (long i = 0; i < nHeaderLine; ++i)
        {
            std::getline(in, line);
            ++lineNo;
        }
        while (in.good())
        {
            line.clear();
            std::getline(in, line);
            ++lineNo;
            std::vector<std::string> strings;
            std::size_t pos = 0;
            for (long n = 0; pos != std::string::npos && n <= maxEntry; ++n)
            {
                if (mergeSeparators)
                {
                    bool found = false;
                    while (!found)
                    {
                        const std::size_t nPos = line.find(separator, pos);
                        if (nPos != std::string::npos && nPos - pos == 0)
                        {
                            pos = nPos + 1;
                        }
                        else
                        {
                            found = true;
                        }
                    }
                }
                const std::size_t nPos = line.find(separator, pos);
                if (nPos == std::string::npos)
                {
                    strings.push_back(line.substr(pos));
                    pos = nPos;
                }
                else
                {
                    strings.push_back(line.substr(pos, nPos - pos));
                    pos = nPos + 1;
                }
            }
            if (strings.size() <= 1)
            {
                break;
            }
            if (static_cast<long>(strings.size()) <= maxEntry)
            {
                throw std::runtime_error("brae: " + where + ": Not enough columns near line " + std::to_string(lineNo)
                                         + " (CSV.C:168-175)");
            }
            const scalar x = csvScalar(strings[static_cast<std::size_t>(refColumn)], where + " ");
            Type v = Function1Ops<Type>::zero();
            for (int d = 0; d < Function1Ops<Type>::n; ++d)
            {
                Function1Ops<Type>::set(v,
                                        d,
                                        csvScalar(strings[static_cast<std::size_t>(cols[static_cast<std::size_t>(d)])],
                                                  where + " "));
            }
            f->table.emplace_back(x, v);
        }
        checkTable(*f);
        return f;
    }
    if (modelType == "polynomial")
    {
        // PolynomialEntry.C:65-100 and checkCoefficients (:31-58)
        f->kind = Function1Kind::polynomial;
        auto readPair = [](Cursor& k)
        {
            k.expect("(");
            const Type a = readValue<Type>(k);
            const Type b = readValue<Type>(k);
            k.expect(")");
            return std::pair<Type, Type>(a, b);
        };
        if (const std::vector<std::string>* v = literalLeaf(coeffs, entryName))
        {
            Cursor c(*v, where);
            if (isWordToken(c.peek()))
            {
                c.next();
            }
            f->coeffs = readList<std::pair<Type, Type>>(c, readPair);
            c.checkEnd();
        }
        else
        {
            const std::vector<std::string>* cv = literalLeaf(coeffs, "coeffs");
            if (!cv)
            {
                throw std::runtime_error("brae: " + where + ": Entry 'coeffs' not found in dictionary "
                                         "(PolynomialEntry.C:95-99)");
            }
            Cursor c(*cv, where + " coeffs");
            f->coeffs = readList<std::pair<Type, Type>>(c, readPair);
            c.checkEnd();
        }
        if (f->coeffs.empty())
        {
            throw std::runtime_error("brae: " + where + ": Invalid (empty) polynomial coefficients "
                                     "(PolynomialEntry.C:34-40)");
        }
        for (const auto& cf : f->coeffs)
        {
            scalar m2 = 0;
            for (int d = 0; d < Function1Ops<Type>::n; ++d)
            {
                const scalar e = Function1Ops<Type>::get(cf.second, d) + scalar(1);
                m2 += e*e;
            }
            if (std::sqrt(m2) < 1e-150)
            {
                f->canIntegrate = false;
                break;
            }
        }
        return f;
    }
    if (modelType == "sine" || modelType == "cosine" || modelType == "square")
    {
        // Sine.C:31-58, Square.C:31-44
        f->kind = modelType == "sine" ? Function1Kind::sine
                                      : (modelType == "cosine" ? Function1Kind::cosine : Function1Kind::square);
        Function1Context sub = ctx;
        sub.who = ctx.who + "`" + entryName + "` (" + modelType + "): ";
        f->t0 = scalarEntryOr(coeffs, "t0", 0, sub.who);
        f->amplitude = function1New<scalar>("amplitude", coeffs, sub, false);
        f->period = function1New<scalar>("period", coeffs, sub, false);
        if (!f->period)
        {
            f->frequency = function1New<scalar>("frequency", coeffs, sub, true);
        }
        f->scaleF = function1New<Type>("scale", coeffs, sub, true);
        f->level = function1New<Type>("level", coeffs, sub, true);
        if (modelType == "square")
        {
            // getOrDefaultCompat("mark", {{"markSpace", 2006}}, 1) (Square.C:41)
            if (literalLeaf(coeffs, "mark"))
            {
                f->mark = scalarEntry(coeffs, "mark", sub.who);
            }
            else
            {
                f->mark = scalarEntryOr(coeffs, "markSpace", 1, sub.who);
            }
            f->space = scalarEntryOr(coeffs, "space", 1, sub.who);
        }
        return f;
    }
    if (modelType == "scale")
    {
        // Scale.C:31-37 (read)
        f->kind = Function1Kind::scale;
        Function1Context sub = ctx;
        sub.who = ctx.who + "`" + entryName + "` (scale): ";
        f->scaleS = function1New<scalar>("scale", coeffs, sub, true);
        f->valueF = function1New<Type>("value", coeffs, sub, true);
        return f;
    }
    if (modelType == "inputValueMapper")
    {
        // InputValueMapper.C:47-87
        f->kind = Function1Kind::inputValueMapper;
        Function1Context sub = ctx;
        sub.who = ctx.who + "`" + entryName + "` (inputValueMapper): ";
        const std::vector<std::string>* mode = literalLeaf(coeffs, "mode");
        if (!mode || mode->empty())
        {
            throw std::runtime_error("brae: " + sub.who + "Entry 'mode' not found in dictionary (InputValueMapper.C:53)");
        }
        const std::string& m = mode->front();
        if (m == "none")
        {
            f->mapMode = 0;
        }
        else if (m == "function")
        {
            f->mapMode = 1;
            f->mapping = function1New<scalar>("function", coeffs, sub, true);
        }
        else if (m == "minMax")
        {
            f->mapMode = 2;
            f->mapMin = scalarEntry(coeffs, "min", sub.who);
            f->mapMax = scalarEntry(coeffs, "max", sub.who);
        }
        else
        {
            throw std::runtime_error("brae: " + sub.who + "mode `" + m + "` is not one of none, function, minMax "
                                     "(InputValueMapper.C:37-43, OpenFOAM stops)");
        }
        f->valueF = function1New<Type>("value", coeffs, sub, true);
        return f;
    }
    if (scalarType
        && (modelType == "linearRamp" || modelType == "quadraticRamp" || modelType == "halfCosineRamp"
            || modelType == "quarterSineRamp" || modelType == "quarterCosineRamp" || modelType == "step"))
    {
        // ramp::read (ramp.C:33-37): start defaults to 0, duration is required
        f->kind = modelType == "linearRamp" ? Function1Kind::linearRamp
                : modelType == "quadraticRamp" ? Function1Kind::quadraticRamp
                : modelType == "halfCosineRamp" ? Function1Kind::halfCosineRamp
                : modelType == "quarterSineRamp" ? Function1Kind::quarterSineRamp
                : modelType == "quarterCosineRamp" ? Function1Kind::quarterCosineRamp
                : Function1Kind::step;
        f->start = scalarEntryOr(coeffs, "start", 0, where + " ");
        f->duration = scalarEntry(coeffs, "duration", where + " ");
        return f;
    }
    if (modelType == "functionObjectValue" || modelType == "functionObjectTrigger")
    {
        throw std::runtime_error("brae: " + where + ": the " + modelType + " Function1 reads another function object's "
                                 "result (FunctionObjectValue.C, FunctionObjectTrigger.C); brae does not carry it");
    }
    if (modelType == "coded")
    {
        throw std::runtime_error("brae: " + where + ": a coded Function1 in this place is not carried by brae (the "
                                 "places that compile one read it themselves, codedFunction1.cuh)");
    }
    throw std::runtime_error("brae: " + ctx.who + "Unknown Function1 type " + modelType + " for " + entryName
                             + (scalarType ? std::string() : std::string(" (a vector Function1: the ramps and step are "
                                                                         "scalar only, makeScalarFunction1)"))
                             + " (Function1New.C:136-144, OpenFOAM stops)");
}

}   // namespace function1Detail

// Function1<Type>::New (Function1New.C:36-150) with keyType::LITERAL lookups
template<class Type>
std::shared_ptr<const Function1Of<Type>> function1New(
    const std::string& entryName,
    const FoamDict& dict,
    const Function1Context& ctx,
    bool mandatory)
{
    using namespace function1Detail;
    std::string modelType;
    const LiteralEntry entry = literalEntry(dict, entryName);
    if (!entry.ordered && !FoamDict::orderUnread())
    {
        throw std::runtime_error("brae: " + ctx.who + "`" + entryName + "` is written both as a value and as a block, of "
                                 "which OpenFOAM keeps the one written last (dictionary.C:641-670), and brae does not "
                                 "know which that is here. Refused.");
    }
    const FoamDict* coeffs = entry.sub;
    if (coeffs)
    {
        const std::vector<std::string>* t = literalLeaf(*coeffs, "type");
        if (!t || t->empty())
        {
            throw std::runtime_error("brae: " + ctx.who + "Entry 'type' not found in dictionary " + entryName
                                     + " (Function1New.C:56-66)");
        }
        modelType = t->front();
    }
    else if (const std::vector<std::string>* v = entry.leaf)
    {
        if (!v->empty() && isWordToken(v->front()))
        {
            modelType = v->front();
        }
        else
        {
            // a value: compatibility for reading a constant (Function1New.C:83-98)
            Cursor c(*v, ctx.who + "`" + entryName + "`");
            auto f = std::make_shared<Function1Of<Type>>();
            f->kind = Function1Kind::constant;
            f->name = entryName;
            f->who = ctx.who;
            f->value_ = readValue<Type>(c);
            return f;
        }
    }
    if (modelType.empty())
    {
        if (mandatory)
        {
            throw std::runtime_error("brae: " + ctx.who + "Missing or invalid Function1 entry: " + entryName
                                     + " (Function1New.C:104-114)");
        }
        return nullptr;
    }
    if (!coeffs)
    {
        coeffs = literalSub(dict, entryName + "Coeffs");
        if (!coeffs)
        {
            coeffs = &dict;
        }
    }
    return construct<Type>(modelType, entryName, *coeffs, ctx);
}

}   // namespace brae
