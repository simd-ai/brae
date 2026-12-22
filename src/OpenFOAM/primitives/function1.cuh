#pragma once
// Function1 -- OF src/OpenFOAM/primitives/functions/Function1.
//
// A Function1 is OF's "value that may depend on time": `constant`, `table`, `polynomial`, `csvFile`,
// expressions. Boundary conditions take them for exactly this reason -- uniformTotalPressure's p0,
// uniformFixedValue's uniformValue, flowRateInletVelocity's flowRate.
//
// brae evaluated only the constant forms and refused the rest BY NAME (see fv_patch_field.cuh). This
// adds `table`, which is what OpenFOAM's own transient tutorials actually use:
// pimpleFoam/RAS/TJunction ramps its outlet total pressure with
//     p0  table ((0 10) (1 40));
//
// SEMANTICS, taken from OF and not invented:
//   * interpolation: LINEAR between the bracketing entries (TableBase's default interpolationScheme).
//   * out of range:  CLAMP -- `bounds::repeatableBounding::CLAMP` is TableBase.C's default (line 76),
//                    so t below the first entry gives the first value and t above the last gives the
//                    last. NOT extrapolation, which would invent pressures the case never asked for.
//   * a single entry behaves as a constant.
//
// Only `table`, `constant` and `coded` are built here. Anything else keeps the existing named refusal
// rather than being approximated -- a polynomial silently run as a table is a different boundary
// condition.
//
// `coded` (OF Function1Types::CodedFunction1) is compiled at run time -- see codedFunction1.cuh. It is
// compiled on the FIRST value() rather than when the dictionary is parsed: the field reader re-reads
// files for the writer and the audits, and a parse is not OpenFOAM's construction. Copies share one
// compiled function, so a snippet's function-local static lives once, as it does in OpenFOAM's library.

#include "cf_types.cuh"
#include "codedFunction1.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <ostream>
#include <stdexcept>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace brae {

// TableBase's treatment of a time outside the table (bounds::repeatableBounding, TableBase.C:140-247) and its
// interpolation (interpolationWeights: linear, spline), read from the coefficients the table is built on: <key>Coeffs
// when the patch has one, else the patch dictionary itself (Function1New.C:121-132, TableBase.C:69-86). Shared by every
// scalar and vector table (Function1, VectorFunction1).
enum class TableBounding
{
    clamp,
    warn,
    error,
    repeat
};

struct TableKeys
{
    TableBounding bounding = TableBounding::clamp;
    bool          spline = false;
    bool defaults() const { return bounding == TableBounding::clamp && !spline; }
    bool operator==(const TableKeys& o) const { return bounding == o.bounding && spline == o.spline; }
};

inline const char* tableBoundingName(TableBounding b)
{
    switch (b)
    {
        case TableBounding::warn: return "warn";
        case TableBounding::error: return "error";
        case TableBounding::repeat: return "repeat";
        default: return "clamp";
    }
}

// the keys as a case writes them ("" where absent). An unknown outOfBounds is OpenFOAM's failsafe default, clamp with a
// warning (repeatableBoundingNames.getOrDefault(..., CLAMP, true), TableBase.C:70-78); an unknown interpolationScheme
// stops it (interpolationWeights::New, interpolationWeights.C:62-75)
inline TableKeys readTableKeys(
    const std::string& outOfBounds,
    const std::string& interpolationScheme,
    const std::string& who)
{
    TableKeys k;
    if (outOfBounds == "warn")
    {
        k.bounding = TableBounding::warn;
    }
    else if (outOfBounds == "error")
    {
        k.bounding = TableBounding::error;
    }
    else if (outOfBounds == "repeat")
    {
        k.bounding = TableBounding::repeat;
    }
    else if (!outOfBounds.empty() && outOfBounds != "clamp")
    {
        std::fprintf(stderr,
                     "brae NOTICE: %s: outOfBounds `%s` is not one of error, warn, clamp, repeat; OpenFOAM then takes "
                     "clamp (TableBase.C:70-78), as brae does\n",
                     who.c_str(),
                     outOfBounds.c_str());
    }
    if (interpolationScheme == "spline")
    {
        k.spline = true;
    }
    else if (!interpolationScheme.empty() && interpolationScheme != "linear")
    {
        throw std::runtime_error("brae: " + who + ": interpolationScheme `" + interpolationScheme + "` is not one of "
                                 "OpenFOAM's interpolationWeights (linear, spline), which stops on it.");
    }
    return k;
}

// TableBase::checkMinBounds / checkMaxBounds (TableBase.C:140-247) on the table's sample range [lo, hi]: true when the
// value is the first (below) or last (above) entry, else x moved into the range (repeat) or left as it is
inline int tableBound(
    TableBounding b,
    scalar lo,
    scalar hi,
    scalar& x,
    const char* who)
{
    for (int side = 0; side < 2; ++side)
    {
        const bool out = side == 0 ? x < lo : x > hi;
        if (!out)
        {
            continue;
        }
        if (b == TableBounding::error)
        {
            throw std::runtime_error(std::string("brae: ") + who + ": value (" + std::to_string(x) + ") "
                                     + (side == 0 ? "less than lower" : "greater than upper") + " bound ("
                                     + std::to_string(side == 0 ? lo : hi) + "), outOfBounds error "
                                     "(TableBase.C:154-160, :212-218)");
        }
        if (b == TableBounding::repeat)
        {
            x = std::fmod(x - lo, hi - lo) + lo;
            continue;
        }
        if (b == TableBounding::warn)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::fprintf(stderr,
                             "brae NOTICE: %s: value (%g) outside the table's bounds, continuing with the end entry "
                             "(outOfBounds warn, TableBase.C:162-171; said once)\n",
                             who,
                             (double)x);
            }
        }
        return side == 0 ? -1 : 1;
    }
    return 0;
}

// the weights interpolationWeights::valueWeights gives at x on the samples (linearInterpolationWeights.C:88-150,
// splineInterpolationWeights.C:89-218): up to four (index, weight) pairs, n of them
inline int tableWeights(
    const std::vector<scalar>& s,
    scalar x,
    bool spline,
    int* idx,
    scalar* w)
{
    const int n = static_cast<int>(s.size());
    // findLower: the last sample below x (ListOps), -1 when none
    int lo = -1;
    for (int i = 0; i < n; ++i)
    {
        if (s[static_cast<std::size_t>(i)] < x)
        {
            lo = i;
        }
    }
    if (lo == -1 || lo == n - 1)
    {
        idx[0] = lo == -1 ? 0 : n - 1;
        w[0] = 1;
        return 1;
    }
    const int hi = lo + 1;
    const scalar t0 = s[static_cast<std::size_t>(lo)];
    const scalar t1 = s[static_cast<std::size_t>(hi)];
    if (!spline || n <= 2)
    {
        idx[0] = lo;
        idx[1] = hi;
        w[0] = (t1 - x)/(t1 - t0);
        w[1] = scalar(1) - w[0];
        return 2;
    }
    const scalar mu = (x - t0)/(t1 - t0);
    const scalar w0 = 0.5*(mu*(-1 + mu*(2 - mu)));
    const scalar w1 = 0.5*(2 + mu*(mu*(-5 + mu*(3))));
    const scalar w2 = 0.5*(mu*(1 + mu*(4 + mu*(-3))));
    const scalar w3 = 0.5*(mu*mu*(-1 + mu));
    if (lo > 0 && hi < n - 1)
    {
        idx[0] = lo - 1;
        idx[1] = lo;
        idx[2] = hi;
        idx[3] = hi + 1;
        w[0] = w0;
        w[1] = w1;
        w[2] = w2;
        w[3] = w3;
        return 4;
    }
    if (lo > 0)
    {
        idx[0] = lo - 1;
        idx[1] = lo;
        idx[2] = hi;
        w[0] = w0;
        w[1] = w1 - w3;
        w[2] = w2 + 2*w3;
        return 3;
    }
    if (hi < n - 1)
    {
        idx[0] = lo;
        idx[1] = hi;
        idx[2] = hi + 1;
        w[0] = w1 + 2*w0;
        w[1] = w2 - w0;
        w[2] = w3;
        return 3;
    }
    idx[0] = lo;
    idx[1] = hi;
    w[0] = w1 + 2*w0 - w3;
    w[1] = w2 - w0 + 2*w3;
    return 2;
}

// Every Function1 form OpenFOAM v2412 registers for scalar and vector (makeFunction1s.C:54-77, the ramps by
// makeScalarFunction1 in each ramp's .C), as each type's value() and integrate() compute them. Built by function1New
// (function1_new.cuh) from the dictionary, the way Function1<Type>::New selects and constructs (Function1New.C:36-150).
// Type is scalar or vector. A form whose integrate() OpenFOAM leaves NotImplemented (Function1.C:77-82: the sine family,
// scale, the ramps) is refused by name when asked for one, as OpenFOAM stops on it.
enum class Function1Kind
{
    constant,
    zero,
    one,
    none,
    table,
    polynomial,
    sine,
    cosine,
    square,
    scale,
    inputValueMapper,
    linearRamp,
    quadraticRamp,
    halfCosineRamp,
    quarterSineRamp,
    quarterCosineRamp,
    step
};

template<class Type>
struct Function1Ops;

template<>
struct Function1Ops<scalar>
{
    static constexpr int n = 1;
    static scalar zero() { return 0; }
    static scalar one() { return 1; }
    static scalar get(const scalar& v, int) { return v; }
    static void set(scalar& v, int, scalar s) { v = s; }
    // TableBase's `t += w*y` (TableBase.C:287-291, :307-311) as the aarch64 GCC build of OpenFOAM v2412 computes it
    // (linuxARM64GccDPInt32Opt libOpenFOAM.so, md5 2e819330bc2d0e6ddc1600a83d3404f8, the GB10's package and the
    // library the gates' OpenFOAM loads): TableBase<double>::value is `fmul d0, d0, d1` for w0*v0, then in its loop
    // `fmadd d0, d2, d1, d0` (objdump at 0x2fd35c, 0x2fd384). The source has no fma: it is that build's contraction, so
    // this matches that build. Unfused, a table of (0 1) (0.5 3) at 0.3 is 2.1999999999999997 where it prints
    // 2.2000000000000002
    static void addProduct(scalar& t, scalar w, const scalar& y) { t = std::fma(w, y, t); }
};

template<>
struct Function1Ops<vector>
{
    static constexpr int n = 3;
    static vector zero() { return vector{0, 0, 0}; }
    static vector one() { return vector{1, 1, 1}; }
    static scalar get(const vector& v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : v.z); }
    // the same build's TableBase<Vector<double>>::value fuses each component too: `fmla v2.2d, v4.2d, v0.d[0]` for x
    // and y and `fmadd d1, d0, d3, d1` for z in its loop (objdump at 0x2f1a00, 0x2f1a04)
    static void addProduct(vector& t, scalar w, const vector& y)
    {
        t.x = std::fma(w, y.x, t.x);
        t.y = std::fma(w, y.y, t.y);
        t.z = std::fma(w, y.z, t.z);
    }
    static void set(vector& v, int c, scalar s)
    {
        if (c == 0)
        {
            v.x = s;
        }
        else if (c == 1)
        {
            v.y = s;
        }
        else
        {
            v.z = s;
        }
    }
};

template<class Type>
class Function1Of
{
public:
    using Ptr = std::shared_ptr<const Function1Of<Type>>;
    using ScalarPtr = std::shared_ptr<const Function1Of<scalar>>;

    Function1Kind kind = Function1Kind::constant;
    std::string name;   // the entry's name, for messages (function1Base::name())
    std::string who;    // the patch or dictionary it was read in, for messages

    // Constant / uniform (Constant.H), zero, one
    Type value_ = Function1Ops<Type>::zero();

    // Table / tableFile / csvFile (TableBase.H): the (x, value) pairs in the file's order, the bounds and the scheme
    std::vector<std::pair<scalar, Type>> table;
    TableKeys keys;
    std::string tableType = "table";   // table, tableFile or csvFile, for messages
    std::string fileName;              // a tableFile's or csvFile's `file` as the entry gives it (unexpanded), for its write
    // a csvFile's keys (CSV.C:200-226), for its write (CSV::writeEntries, CSV.C:243-260)
    long csvHeaderLines = 0;
    long csvRefColumn = 0;
    std::vector<long> csvComponentColumns;
    char csvSeparator = ',';
    bool csvMergeSeparators = false;

    // Polynomial (PolynomialEntry.H): (coefficient, exponent) pairs, componentwise for a vector
    std::vector<std::pair<Type, Type>> coeffs;
    bool canIntegrate = true;

    // Sine / cosine / square (Sine.H:117-140, Square.H:110-118)
    scalar t0 = 0;
    ScalarPtr amplitude;
    ScalarPtr period;
    ScalarPtr frequency;
    Ptr scaleF;
    Ptr level;
    scalar mark = 1;
    scalar space = 1;

    // Scale (Scale.H:96-100): a scalar Function1 times a Type Function1
    ScalarPtr scaleS;
    Ptr valueF;

    // InputValueMapper (InputValueMapper.H:150-170): mode none, function or minMax
    int mapMode = 0;   // 0 none, 1 function, 2 minMax
    ScalarPtr mapping;
    scalar mapMin = 0;
    scalar mapMax = 0;

    // ramp (ramp.H:85-99): start, duration
    scalar start = 0;
    scalar duration = 0;

    // Function1<Type>::constant(): a form whose value cannot change with x (Constant, Uniform, Zero, One; None too)
    bool constantInX() const
    {
        return kind == Function1Kind::constant || kind == Function1Kind::zero || kind == Function1Kind::one;
    }

    const char* typeName() const
    {
        switch (kind)
        {
            case Function1Kind::constant: return "constant";
            case Function1Kind::zero: return "zero";
            case Function1Kind::one: return "one";
            case Function1Kind::none: return "none";
            case Function1Kind::table: return tableType.c_str();
            case Function1Kind::polynomial: return "polynomial";
            case Function1Kind::sine: return "sine";
            case Function1Kind::cosine: return "cosine";
            case Function1Kind::square: return "square";
            case Function1Kind::scale: return "scale";
            case Function1Kind::inputValueMapper: return "inputValueMapper";
            case Function1Kind::linearRamp: return "linearRamp";
            case Function1Kind::quadraticRamp: return "quadraticRamp";
            case Function1Kind::halfCosineRamp: return "halfCosineRamp";
            case Function1Kind::quarterSineRamp: return "quarterSineRamp";
            case Function1Kind::quarterCosineRamp: return "quarterCosineRamp";
            case Function1Kind::step: return "step";
        }
        return "?";
    }

    Type value(scalar x) const
    {
        switch (kind)
        {
            case Function1Kind::constant:
                return value_;
            case Function1Kind::zero:
                return Function1Ops<Type>::zero();
            case Function1Kind::one:
                return Function1Ops<Type>::one();
            case Function1Kind::none:
                // NoneFunction1.C:48-55
                throw std::runtime_error("brae: " + who + "Function " + name + " is 'none' (NoneFunction1.C:50-52, "
                                         "OpenFOAM stops on it)");
            case Function1Kind::table:
                return tableValue(x);
            case Function1Kind::polynomial:
                return polynomialValue(x);
            case Function1Kind::sine:
            case Function1Kind::cosine:
            case Function1Kind::square:
                return sineValue(x);
            case Function1Kind::scale:
                // ScaleI.H:33-37
                return scaleS->value(x)*valueF->value(x);
            case Function1Kind::inputValueMapper:
                return mapperValue(x);
            default:
                return rampValue(x);
        }
    }

    Type integrate(
        scalar x1,
        scalar x2) const
    {
        switch (kind)
        {
            case Function1Kind::constant:
                // ConstantI.H:47-54
                return Type((x2 - x1)*value_);
            case Function1Kind::zero:
                return Function1Ops<Type>::zero();
            case Function1Kind::one:
                // OneConstant.H:119-122
                return (x2 - x1)*Function1Ops<Type>::one();
            case Function1Kind::table:
                return tableIntegrate(x1, x2);
            case Function1Kind::polynomial:
                return polynomialIntegrate(x1, x2);
            case Function1Kind::inputValueMapper:
                return mapperIntegrate(x1, x2);
            default:
                // Function1.C:77-82 (NotImplemented); NoneFunction1.C:77-84 for none
                throw std::runtime_error("brae: " + who + "Function1 `" + name + "` of type " + typeName()
                                         + " has no integrate() in OpenFOAM (Function1.C:77-82, NotImplemented), "
                                         "which stops on the call");
        }
    }

    // Function1<Type>::writeData as each type forms it, for a restart: `key constant v;` (Constant.C:116-122), `key zero;`,
    // `key polynomial N((c e) ...);` (PolynomialEntry.C:121-128), and for the others `key <type>;` then a `keyCoeffs`
    // block with the type's entries (Table.C:103-124 -- outOfBounds when not clamp, interpolationScheme when not linear,
    // then the values; Sine.C:73-106, Square.C:59-77, Scale.C:77-93, InputValueMapper.C:111-153, ramp.C:55-79), every
    // nested Function1 written the same way inside it. A tableFile is written with its `file` (TableFile.C:75-89), a
    // csvFile with its keys and its `file` (CSV.C:243-272). num writes one number.
    void write(
        std::ostream& os,
        const std::string& key,
        const std::string& indent,
        const std::function<void(std::ostream&, scalar)>& num) const
    {
        const auto val = [&](const Type& v)
        {
            if (Function1Ops<Type>::n == 1)
            {
                num(os, Function1Ops<Type>::get(v, 0));
                return;
            }
            os << '(';
            for (int d = 0; d < Function1Ops<Type>::n; ++d)
            {
                if (d)
                {
                    os << ' ';
                }
                num(os, Function1Ops<Type>::get(v, d));
            }
            os << ')';
        };
        const auto pad = [](const std::string& k)
        {
            return k + std::string(k.size() < 16 ? 16 - k.size() : 1, ' ');
        };
        const std::string in2 = indent + "    ";
        switch (kind)
        {
            case Function1Kind::constant:
                os << indent << pad(key) << "constant ";
                val(value_);
                os << ";\n";
                return;
            case Function1Kind::zero:
            case Function1Kind::one:
            case Function1Kind::none:
                os << indent << pad(key) << typeName() << ";\n";
                return;
            case Function1Kind::polynomial:
                os << indent << pad(key) << "polynomial\n" << indent << coeffs.size() << "(";
                for (std::size_t i = 0; i < coeffs.size(); ++i)
                {
                    os << (i ? " (" : "(");
                    val(coeffs[i].first);
                    os << ' ';
                    val(coeffs[i].second);
                    os << ')';
                }
                os << ");\n";
                return;
            default:
                break;
        }
        const bool tab = kind == Function1Kind::table;
        // CONTROL (tests/function1_forms_vs_openfoam.sh): every table written as `table` with its values inline, as if it
        // had no file name; the write gate must name the difference
        const char* inlineControl = std::getenv("BRAE_CONTROL_FUNCTION1_WRITE_INLINE");
        const bool fromFile = tab && !fileName.empty() && !(inlineControl && inlineControl[0] == '1');
        // TableFile::writeData (TableFile.C:75-89): `key tableFile;` and in keyCoeffs the table's keys then `file`, not
        // the values
        const bool tabFile = fromFile && tableType == "tableFile";
        // CSV::writeData (CSV.C:243-272): `key csvFile;` and in keyCoeffs the table's keys, nHeaderLine, refColumn,
        // componentColumns (a labelList, `N(a ...)`), separator (a string, quoted), mergeSeparators (a bool, written as a
        // label: bool.C:60-66) and file -- not the values
        const bool csv = fromFile && tableType == "csvFile";
        // Table::writeData (Table.C:103-124): a table read from a `file` writes that `file` in place of its values
        const bool tableFromFile = fromFile && tableType == "table";
        os << indent << pad(key) << (tabFile ? "tableFile" : csv ? "csvFile" : tab ? "table" : typeName()) << ";\n";
        os << indent << key << "Coeffs\n" << indent << "{\n";
        const auto sc = [&](const std::string& k, scalar v)
        {
            os << in2 << pad(k);
            num(os, v);
            os << ";\n";
        };
        if (tab)
        {
            if (keys.bounding != TableBounding::clamp)
            {
                os << in2 << pad("outOfBounds") << tableBoundingName(keys.bounding) << ";\n";
            }
            if (keys.spline)
            {
                os << in2 << pad("interpolationScheme") << "spline;\n";
            }
            if (tabFile || tableFromFile)
            {
                os << in2 << pad("file") << '"' << fileName << '"' << ";\n";
                os << indent << "}\n";
                return;
            }
            if (csv)
            {
                os << in2 << pad("nHeaderLine") << csvHeaderLines << ";\n";
                os << in2 << pad("refColumn") << csvRefColumn << ";\n";
                // two or more equal columns are written `N{c}` (UListIO.C:119-123), the rest on one line `N(a ...)`
                const bool uniformColumns = csvComponentColumns.size() > 1
                    && std::all_of(csvComponentColumns.begin(),
                                   csvComponentColumns.end(),
                                   [&](long c) { return c == csvComponentColumns.front(); });
                os << in2 << pad("componentColumns") << csvComponentColumns.size();
                if (uniformColumns)
                {
                    os << '{' << csvComponentColumns.front() << "};\n";
                }
                else
                {
                    os << "(";
                    for (std::size_t i = 0; i < csvComponentColumns.size(); ++i)
                    {
                        os << (i ? " " : "") << csvComponentColumns[i];
                    }
                    os << ");\n";
                }
                os << in2 << pad("separator") << '"' << csvSeparator << '"' << ";\n";
                os << in2 << pad("mergeSeparators") << (csvMergeSeparators ? 1 : 0) << ";\n";
                os << in2 << pad("file") << '"' << fileName << '"' << ";\n";
                os << indent << "}\n";
                return;
            }
            os << in2 << pad("values") << table.size() << "(";
            for (std::size_t i = 0; i < table.size(); ++i)
            {
                os << (i ? " (" : "(");
                num(os, table[i].first);
                os << ' ';
                val(table[i].second);
                os << ')';
            }
            os << ");\n";
        }
        else if (kind == Function1Kind::sine || kind == Function1Kind::cosine || kind == Function1Kind::square)
        {
            if (kind == Function1Kind::square)
            {
                if (mark != 1)
                {
                    sc("mark", mark);
                }
                if (space != 1)
                {
                    sc("space", space);
                }
            }
            if (t0 != 0)
            {
                sc("t0", t0);
            }
            if (amplitude)
            {
                amplitude->write(os, "amplitude", in2, num);
            }
            if (period)
            {
                period->write(os, "period", in2, num);
            }
            if (frequency)
            {
                frequency->write(os, "frequency", in2, num);
            }
            scaleF->write(os, "scale", in2, num);
            level->write(os, "level", in2, num);
        }
        else if (kind == Function1Kind::scale)
        {
            scaleS->write(os, "scale", in2, num);
            valueF->write(os, "value", in2, num);
        }
        else if (kind == Function1Kind::inputValueMapper)
        {
            os << in2 << pad("mode") << (mapMode == 1 ? "function" : (mapMode == 2 ? "minMax" : "none")) << ";\n";
            if (mapMode == 1)
            {
                mapping->write(os, "function", in2, num);
            }
            if (mapMode == 2)
            {
                sc("min", mapMin);
                sc("max", mapMax);
            }
            valueF->write(os, "value", in2, num);
        }
        else
        {
            sc("start", start);
            sc("duration", duration);
        }
        os << indent << "}\n";
    }

private:
    // TableBase::value (TableBase.C:270-294): checkMinBounds, checkMaxBounds, then the interpolator's weights
    Type tableValue(scalar x) const
    {
        const int side = tableBound(keys.bounding, table.front().first, table.back().first, x, typeName());
        if (side != 0)
        {
            return side < 0 ? table.front().second : table.back().second;
        }
        std::vector<scalar> s(table.size());
        for (std::size_t i = 0; i < s.size(); ++i)
        {
            s[i] = table[i].first;
        }
        int idx[4];
        scalar w[4];
        const int n = tableWeights(s, x, keys.spline, idx, w);
        Type t(w[0]*table[static_cast<std::size_t>(idx[0])].second);
        for (int i = 1; i < n; ++i)
        {
            Function1Ops<Type>::addProduct(t, w[i], table[static_cast<std::size_t>(idx[i])].second);
        }
        return t;
    }

    // findLower (ListOpsTemplates.C:937-975) with a predicate: the last index whose sample is less (or less-or-equal)
    // than x, -1 when there is none
    static int findLower(
        const std::vector<std::pair<scalar, Type>>& tab,
        scalar x,
        bool orEqual)
    {
        int lo = -1;
        for (std::size_t i = 0; i < tab.size(); ++i)
        {
            const bool below = orEqual ? tab[i].first <= x : tab[i].first < x;
            if (below)
            {
                lo = static_cast<int>(i);
            }
        }
        return lo;
    }

    // linearInterpolationWeights::integrationWeights(i, t) (linearInterpolationWeights.C:153-171)
    std::pair<scalar, scalar> segmentWeights(
        int i,
        scalar t) const
    {
        const scalar si = table[static_cast<std::size_t>(i)].first;
        const scalar sj = table[static_cast<std::size_t>(i) + 1].first;
        const scalar s = (t - si)/(sj - si);
        if (s < -1e-15 || s > 1 + 1e-15)
        {
            throw std::runtime_error("brae: " + who + "`" + name + "`: value outside the table segment "
                                     "(linearInterpolationWeights.C:162-167)");
        }
        const scalar d = sj - t;
        return std::pair<scalar, scalar>(d*0.5*(1 - s), d*0.5*(1 + s));
    }

    // TableBase::integrate (TableBase.C:297-313) on linearInterpolationWeights::integrationWeights
    // (linearInterpolationWeights.C:174-275). No bounds are applied: outside the table OpenFOAM stops, and so does brae.
    // The spline scheme has no integration weights (splineInterpolationWeights.H:97-107).
    Type tableIntegrate(
        scalar t1,
        scalar t2) const
    {
        if (keys.spline && table.size() > 2)
        {
            throw std::runtime_error("brae: " + who + "`" + name + "`: a spline table has no integrate() in OpenFOAM "
                                     "(splineInterpolationWeights.H:97-107, NotImplemented)");
        }
        // ROOTVSMALL (doubleScalar.H:62)
        const scalar rootVSmall = 1e-150;
        if (t2 < t1 - rootVSmall)
        {
            throw std::runtime_error("brae: " + who + "`" + name + "`: integration should be in positive direction "
                                     "(linearInterpolationWeights.C:183-189)");
        }
        const int i1 = findLower(table, t1, true);
        if (t2 <= t1 + rootVSmall)
        {
            return scalar(0)*table[static_cast<std::size_t>(i1 < 0 ? 0 : i1)].second;
        }
        const int i2 = findLower(table, t2, false);
        if (i1 == -1 || i2 == static_cast<int>(table.size()) - 1)
        {
            throw std::runtime_error("brae: " + who + "`" + name + "`: integrating outside the table is not "
                                     "implemented in OpenFOAM (linearInterpolationWeights.C:209-216), which stops");
        }
        const int nIdx = i2 - i1 + 2;
        std::vector<int> idx(static_cast<std::size_t>(nIdx));
        std::vector<scalar> w(static_cast<std::size_t>(nIdx), scalar(0));
        for (int i = i1 + 1; i <= i2; ++i)
        {
            const scalar d = table[static_cast<std::size_t>(i) + 1].first - table[static_cast<std::size_t>(i)].first;
            idx[static_cast<std::size_t>(i - i1)] = i;
            w[static_cast<std::size_t>(i - i1)] += 0.5*d;
            idx[static_cast<std::size_t>(i + 1 - i1)] = i + 1;
            w[static_cast<std::size_t>(i + 1 - i1)] += 0.5*d;
        }
        {
            const std::pair<scalar, scalar> a = segmentWeights(i1, t1);
            idx[0] = i1;
            idx[1] = i1 + 1;
            w[0] += a.first;
            w[1] += a.second;
        }
        {
            const std::pair<scalar, scalar> b = segmentWeights(i2, t2);
            idx[static_cast<std::size_t>(i2 - i1)] = i2;
            idx[static_cast<std::size_t>(i2 - i1 + 1)] = i2 + 1;
            w[static_cast<std::size_t>(i2 - i1)] += -b.first;
            w[static_cast<std::size_t>(i2 - i1 + 1)] += -b.second;
        }
        Type sum(w[0]*table[static_cast<std::size_t>(idx[0])].second);
        for (int i = 1; i < nIdx; ++i)
        {
            Function1Ops<Type>::addProduct(sum,
                                           w[static_cast<std::size_t>(i)],
                                           table[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])].second);
        }
        return sum;
    }

    // Polynomial::value (PolynomialEntry.C:145-160): y += cmptMultiply(c, cmptPow(one*x, e))
    Type polynomialValue(scalar x) const
    {
        Type y = Function1Ops<Type>::zero();
        for (const auto& c : coeffs)
        {
            Type term = Function1Ops<Type>::zero();
            for (int d = 0; d < Function1Ops<Type>::n; ++d)
            {
                Function1Ops<Type>::set(term,
                                        d,
                                        Function1Ops<Type>::get(c.first, d)*std::pow(x, Function1Ops<Type>::get(c.second, d)));
            }
            y += term;
        }
        return y;
    }

    // Polynomial::integrate (PolynomialEntry.C:163-197): zero when a coefficient's exponent is -1 (checkCoefficients)
    Type polynomialIntegrate(
        scalar x1,
        scalar x2) const
    {
        Type intx = Function1Ops<Type>::zero();
        if (!canIntegrate)
        {
            return intx;
        }
        for (const auto& c : coeffs)
        {
            Type term = Function1Ops<Type>::zero();
            for (int d = 0; d < Function1Ops<Type>::n; ++d)
            {
                const scalar e1 = Function1Ops<Type>::get(c.second, d) + scalar(1);
                const scalar q = Function1Ops<Type>::get(c.first, d)/e1;
                Function1Ops<Type>::set(term, d, q*(std::pow(x2, e1) - std::pow(x1, e1)));
            }
            intx += term;
        }
        return intx;
    }

    // Sine::cycle (SineI.H:31-42); VSMALL is doubleScalar.H:61's
    scalar cycle(scalar t) const
    {
        return frequency ? (t - t0)*frequency->value(t) : (t - t0)/(period->value(t) + 1e-300);
    }

    // sinValue, cosValue, squareValue (SineI.H:44-117); Square::value takes mark/(mark + space) (Square.H:172-175)
    Type sineValue(scalar t) const
    {
        // constant::mathematical::twoPi (mathematicalConstants.H:51)
        const scalar twoPi = 2*M_PI;
        const scalar amp = amplitude ? amplitude->value(t) : 1.0;
        scalar form = 0;
        if (kind == Function1Kind::sine)
        {
            form = std::sin(twoPi*cycle(t))*amp;
        }
        else if (kind == Function1Kind::cosine)
        {
            form = std::cos(twoPi*cycle(t))*amp;
        }
        else
        {
            const scalar posFrac = mark/(mark + space);
            const scalar cyc = cycle(t);
            form = ((cyc - std::floor(cyc)) < posFrac ? 1.0 : -1.0)*amp;
        }
        return form*scaleF->value(t) + level->value(t);
    }

    // InputValueMapper::value (InputValueMapperI.H:31-64)
    Type mapperValue(scalar t) const
    {
        if (mapMode == 1)
        {
            return valueF->value(mapping->value(t));
        }
        if (mapMode == 2)
        {
            return valueF->value(std::min(std::max(t, mapMin), mapMax));
        }
        return valueF->value(t);
    }

    // InputValueMapper::integrate (InputValueMapperI.H:67-110)
    Type mapperIntegrate(
        scalar x1,
        scalar x2) const
    {
        if (mapMode == 1)
        {
            return valueF->integrate(mapping->value(x1), mapping->value(x2));
        }
        if (mapMode == 2)
        {
            const scalar xlim0 = std::min(std::max(x1, mapMin), mapMax);
            const scalar xlim1 = std::min(std::max(x2, mapMin), mapMax);
            Type intValue = valueF->integrate(xlim0, xlim1);
            if (x1 < mapMin)
            {
                intValue += (std::min(mapMin, x2) - x1)*value(mapMin);
            }
            if (x2 > mapMax)
            {
                intValue += (x2 - std::max(mapMax, x1))*value(mapMax);
            }
            return intValue;
        }
        return valueF->integrate(x1, x2);
    }

    // ramp::linearRamp (ramp.H:101-104) and each ramp's value (linearRampI.H, quadraticRampI.H, halfCosineRampI.H,
    // quarterSineRampI.H, quarterCosineRampI.H, stepFunctionI.H); scalar only (makeScalarFunction1)
    Type rampValue(scalar t) const
    {
        const scalar pi = M_PI;
        const scalar lr = std::min(std::max((t - start)/duration, scalar(0)), scalar(1));
        scalar r = 0;
        switch (kind)
        {
            case Function1Kind::linearRamp:
                r = lr;
                break;
            case Function1Kind::quadraticRamp:
                r = lr*lr;
                break;
            case Function1Kind::halfCosineRamp:
                r = 0.5*(1 - std::cos(pi*lr));
                break;
            case Function1Kind::quarterSineRamp:
                r = std::sin(0.5*pi*lr);
                break;
            case Function1Kind::quarterCosineRamp:
                r = 1 - std::cos(0.5*pi*lr);
                break;
            default:
                r = (t < start || t > start + duration) ? 0 : 1;
                break;
        }
        return r*Function1Ops<Type>::one();
    }
};

class Function1
{
public:
    Function1() = default;

    static Function1 constant(scalar v)
    {
        Function1 f;
        f.entries_.emplace_back(scalar(0), v);
        return f;
    }

    // (t, value) pairs, in the order the dictionary lists them. A point whose t is not above the one before it stops
    // here as TableBase::initialise stops (TableBase.C:110-137, `out-of-order value: <t> at index <i>`, duplicates
    // included). This sorted the points, and ran a table OpenFOAM refuses. CONTROL BRAE_CONTROL_FUNCTION1_TABLE_SORT=1:
    // sorted, as it was
    static Function1 table(std::vector<std::pair<scalar, scalar>> pts)
    {
        Function1 f;
        static const bool sortControl = std::getenv("BRAE_CONTROL_FUNCTION1_TABLE_SORT") != nullptr;
        if (sortControl)
        {
            std::sort(pts.begin(),
                      pts.end(),
                      [](const std::pair<scalar, scalar>& a, const std::pair<scalar, scalar>& b)
                      {
                          return a.first < b.first;
                      });
        }
        for (std::size_t i = 1; i < pts.size(); ++i)
        {
            if (pts[i].first <= pts[i - 1].first)
            {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", static_cast<double>(pts[i].first));
                throw std::runtime_error(std::string("brae: a Function1 table: out-of-order value: ") + buf
                                         + " at index " + std::to_string(i) + " (TableBase.C:110-137, OpenFOAM "
                                         "stops on it)");
            }
        }
        f.entries_ = std::move(pts);
        f.xs_.reserve(f.entries_.size());
        for (const auto& e : f.entries_)
        {
            f.xs_.push_back(e.first);
        }
        return f;
    }

    // OpenFOAM's Polynomial (PolynomialEntry.C:147-160): sum_i coeffs[i].first * pow(x, coeffs[i].second), read as
    // `polynomial N((c e) ...)` (:76-89)
    static Function1 polynomial(std::vector<std::pair<scalar, scalar>> coeffs)
    {
        Function1 f;
        f.poly_ = std::move(coeffs);
        f.isPoly_ = true;
        return f;
    }

    static Function1 coded(CodedFunction1Spec spec)
    {
        Function1 f;
        f.coded_ = std::make_shared<CodedHolder>();
        f.coded_->spec = std::move(spec);
        return f;
    }

    // any form the shared parser builds (function1New, function1_new.cuh): the sine family, scale, inputValueMapper,
    // the ramps, tableFile, csvFile, a table in its dictionary forms, as OpenFOAM computes each. value() and
    // isConstant() answer from it; entries() is empty, so a writer echoes such an entry from the case's own text.
    static Function1 general(std::shared_ptr<const Function1Of<scalar>> g)
    {
        Function1 f;
        f.general_ = std::move(g);
        return f;
    }
    const Function1Of<scalar>* generalForm() const { return general_.get(); }

    bool empty() const { return entries_.empty() && !coded_ && !isPoly_ && !general_; }
    bool isCoded() const { return static_cast<bool>(coded_); }
    // The coded function's dictionary, for the writer to echo -- null for the other kinds.
    const CodedFunction1Spec* codedSpec() const { return coded_ ? &coded_->spec : nullptr; }
    // OpenFOAM's type name, for refusals.
    const char* typeName() const
    {
        if (general_)
        {
            return general_->typeName();
        }
        return coded_ ? "coded" : (isPoly_ ? "polynomial" : (entries_.size() > 1 ? "table" : "constant"));
    }
    bool isPolynomial() const { return isPoly_; }
    const std::vector<std::pair<scalar, scalar>>& polynomialCoeffs() const { return poly_; }
    // The (t, value) pairs, ascending in t, for a writer to echo the table (empty for a coded function).
    const std::vector<std::pair<scalar, scalar>>& entries() const { return entries_; }

    // True when every entry carries the same value, so value(t) is the same at every t. A driver that
    // samples the table once (the rhoSimpleFoam mirror seeds p0 at t = 0 and never refreshes it) can run
    // such a table exactly; anything else it must refuse rather than freeze at the first value.
    bool isConstant() const
    {
        // What a coded body returns is not known without running it at every time -- never constant.
        if (coded_) return false;
        if (general_)
        {
            return general_->constantInX();
        }
        if (isPoly_)
        {
            for (const auto& c : poly_)
            {
                if (c.second != scalar(0) && c.first != scalar(0)) return false;
            }
            return true;
        }
        for (const auto& e : entries_)
        {
            if (e.second != entries_.front().second) return false;
        }
        return true;
    }

    // outOfBounds and interpolationScheme where the table is built (TableKeys); clamp and linear until set
    void setTableKeys(const TableKeys& k)
    {
        keys_ = k;
    }
    const TableKeys& tableKeys() const { return keys_; }

    // OF TableBase::value(x) (TableBase.C:270-294): the bounds first, then the interpolation's weights
    // (linearInterpolationWeights.C:88-150: w0 = (t1 - x)/(t1 - t0), w1 = 1 - w0) summed as w0*v0, then fma(w1, v1, .) -- the
    // arithmetic the shared parser's table runs (Function1Of::tableValue), so an inline table read here and the same
    // table read by function1New give the same bits. The form this had, v0 + (v1 - v0)*(t - t0)/dt, differs in the last
    // bit wherever the interpolated value is not representable.
    scalar value(scalar t) const
    {
        if (general_)
        {
            // CONTROL BRAE_CONTROL_FUNCTION1_GENERAL_AT_ZERO=1: every form the shared parser read held at its value at
            // x = 0, a Function1 of time frozen at the start and one of the radius at the axis (the rows' fail-proof)
            static const bool atZero = std::getenv("BRAE_CONTROL_FUNCTION1_GENERAL_AT_ZERO") != nullptr;
            return general_->value(atZero ? scalar(0) : t);
        }
        if (coded_)
        {
            if (!coded_->fn) coded_->fn = std::make_unique<CodedFunction1>(coded_->spec);
            return coded_->fn->value(t);
        }
        if (isPoly_)
        {
            scalar y = 0;
            for (const auto& c : poly_)
            {
                y += c.first*std::pow(t, c.second);
            }
            return y;
        }
        if (entries_.empty()) return 0;
        if (entries_.size() == 1) return entries_.front().second;
        // CONTROL BRAE_CONTROL_FUNCTION1_TABLE_LERP=1: the form this path had, v0 + (v1 - v0)*(t - t0)/(t1 - t0), which
        // is not OpenFOAM's w0*v0 + w1*v1 in the last bit (test_function1_forms names the first time it differs)
        static const bool lerp = std::getenv("BRAE_CONTROL_FUNCTION1_TABLE_LERP") != nullptr;
        if (lerp && keys_.defaults() && t > entries_.front().first && t < entries_.back().first)
        {
            for (std::size_t i = 1; i < entries_.size(); ++i)
            {
                if (t <= entries_[i].first)
                {
                    const scalar t0 = entries_[i - 1].first;
                    const scalar t1 = entries_[i].first;
                    const scalar v0 = entries_[i - 1].second;
                    const scalar v1 = entries_[i].second;
                    return v0 + (v1 - v0)*(t - t0)/(t1 - t0);
                }
            }
        }
        return boundedValue(t);
    }

private:
    scalar boundedValue(scalar t) const
    {
        const int side = tableBound(keys_.bounding, entries_.front().first, entries_.back().first, t, typeName());
        if (side != 0)
        {
            return side < 0 ? entries_.front().second : entries_.back().second;
        }
        int idx[4];
        scalar w[4];
        const int n = tableWeights(xs_, t, keys_.spline, idx, w);
        scalar y = w[0]*entries_[static_cast<std::size_t>(idx[0])].second;
        for (int i = 1; i < n; ++i)
        {
            Function1Ops<scalar>::addProduct(y, w[i], entries_[static_cast<std::size_t>(idx[i])].second);
        }
        return y;
    }

    TableKeys keys_;
    struct CodedHolder
    {
        CodedFunction1Spec              spec;
        std::unique_ptr<CodedFunction1> fn;   // built on the first value()
    };
    std::vector<std::pair<scalar, scalar>> entries_;   // (t, value), ascending in t
    std::vector<scalar>                    xs_;        // a table's t, for tableWeights (set by table())
    std::vector<std::pair<scalar, scalar>> poly_;      // (coefficient, exponent), a polynomial's terms in order
    bool isPoly_ = false;
    std::shared_ptr<CodedHolder>           coded_;
    std::shared_ptr<const Function1Of<scalar>> general_;   // a form the shared parser built
};

}   // namespace brae
