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

    // (t, value) pairs, in the order the dictionary lists them. Sorted here so an unordered table
    // still interpolates correctly rather than silently producing nonsense between entries.
    static Function1 table(std::vector<std::pair<scalar, scalar>> pts)
    {
        Function1 f;
        std::sort(pts.begin(), pts.end(),
                  [](const std::pair<scalar,scalar>& a, const std::pair<scalar,scalar>& b)
                  { return a.first < b.first; });
        f.entries_ = std::move(pts);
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

    bool empty() const { return entries_.empty() && !coded_ && !isPoly_; }
    bool isCoded() const { return static_cast<bool>(coded_); }
    // The coded function's dictionary, for the writer to echo -- null for the other kinds.
    const CodedFunction1Spec* codedSpec() const { return coded_ ? &coded_->spec : nullptr; }
    // OpenFOAM's type name, for refusals.
    const char* typeName() const
    {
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

    // OF TableBase::value(x) (TableBase.C:270-294): the bounds first, then the interpolation's weights. Under clamp and
    // linear, linear between brackets and the end entries outside, as it always was here.
    scalar value(scalar t) const
    {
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
        if (!keys_.defaults())
        {
            return boundedValue(t);
        }
        if (t <= entries_.front().first) return entries_.front().second;   // CLAMP low
        if (t >= entries_.back().first)  return entries_.back().second;    // CLAMP high
        for (std::size_t i = 1; i < entries_.size(); ++i)
        {
            if (t <= entries_[i].first)
            {
                const scalar t0 = entries_[i-1].first, t1 = entries_[i].first;
                const scalar v0 = entries_[i-1].second, v1 = entries_[i].second;
                const scalar dt = t1 - t0;
                if (dt <= 0) return v1;                       // duplicate abscissae: take the later value
                return v0 + (v1 - v0)*(t - t0)/dt;
            }
        }
        return entries_.back().second;
    }

private:
    scalar boundedValue(scalar t) const
    {
        const int side = tableBound(keys_.bounding, entries_.front().first, entries_.back().first, t, typeName());
        if (side != 0)
        {
            return side < 0 ? entries_.front().second : entries_.back().second;
        }
        std::vector<scalar> s(entries_.size());
        for (std::size_t i = 0; i < s.size(); ++i)
        {
            s[i] = entries_[i].first;
        }
        int idx[4];
        scalar w[4];
        const int n = tableWeights(s, t, keys_.spline, idx, w);
        scalar y = w[0]*entries_[static_cast<std::size_t>(idx[0])].second;
        for (int i = 1; i < n; ++i)
        {
            y += w[i]*entries_[static_cast<std::size_t>(idx[i])].second;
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
    std::vector<std::pair<scalar, scalar>> poly_;      // (coefficient, exponent), a polynomial's terms in order
    bool isPoly_ = false;
    std::shared_ptr<CodedHolder>           coded_;
};

}   // namespace brae
