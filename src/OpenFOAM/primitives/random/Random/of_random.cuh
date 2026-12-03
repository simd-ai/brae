#pragma once
// OpenFOAM's Random (src/OpenFOAM/primitives/random/Random), host only: the generator a stochastic boundary condition
// draws from, so that brae, seeded as OpenFOAM is, draws the same numbers in the same order.
//
// provenance:
//   openfoam: src/OpenFOAM/primitives/random/Random/Rand48.H (the engine), Random.H/RandomI.H (scalar01: a
//             std::uniform_real_distribution<scalar> over the engine), Random.C:33-40 (constructor), :73-99 (GaussNormal),
//             RandomTemplates.C:60-71 (position, the vector form)
//   libstdc++: std::uniform_real_distribution<double>::operator() is generate_canonical<double, 53>(engine)*(b - a) + a
//             (bits/random.h), generate_canonical as libstdc++ 13 writes it (bits/random.tcc:3349-3381). Transcribed, not
//             called: the host compiler's own library is not the one OpenFOAM was built against, and the standard leaves
//             generate_canonical's algorithm open.
//   tests:    tests/pimple_dfm_inlet_vs_openfoam.sh, the instantaneous inlet of a digital-filter patch against OpenFOAM's,
//             both seeded from one pinned time(0)
#include "cf_types.cuh"
#include <cmath>
#include <cstdint>

namespace brae {

class OFRandom
{
public:
    // Random::Random(const label seedValue): seed_ and Rand48(seed_), a label converted to uint32_t
    explicit OFRandom(label seedValue)
        : seed_(seedValue)
    {
        reseed(static_cast<std::uint32_t>(seedValue));
    }

    label seed() const
    {
        return seed_;
    }

    // Rand48::raw()'s state step, std::linear_congruential_engine<uint64_t, 0x5DEECE66D, 0xB, 2^48>: x = (a*x + c) mod 2^48.
    // The product wraps modulo 2^64, a multiple of 2^48, so masking leaves the exact residue
    std::uint32_t next()
    {
        x_ = (UINT64_C(0x5DEECE66D)*x_ + UINT64_C(0xB)) & ((UINT64_C(1) << 48) - 1);
        // Rand48::operator(): the top 31 bits
        return static_cast<std::uint32_t>(x_ >> 17);
    }

    // RandomI.H scalar01(): uniform01_(generator_), a uniform_real_distribution on [0, 1) -- generate_canonical<double, 53>
    // over an engine of range 2^31 (min 0, max 0x7FFFFFFF), which takes m = 2 draws (random.tcc:3354-3361), then * 1 + 0
    scalar scalar01()
    {
        const long double r = 2147483648.0L;
        double sum = 0;
        double tmp = 1;
        for (int k = 2; k != 0; --k)
        {
            sum += double(next() - 0u)*tmp;
            tmp = static_cast<double>(tmp*r);
        }
        double ret = sum/tmp;
        if (ret >= 1.0)
        {
            ret = std::nextafter(1.0, 0.0);
        }
        return ret*(1.0 - 0.0) + 0.0;
    }

    // RandomTemplates.C:60-71, Random::position<Type>(start, end) for Type = vector (point): no specialisation exists
    // for it (Random.H:182-186 specialises scalar and label only), so the template runs -- value = start, then per
    // component in the order x, y, z, value[c] += scalar01()*(end[c] - start[c]): one scalar01 (two engine draws)
    // per component. pointToPointPlanarInterpolation.C:215-221 perturbs the boundaryData points with it.
    vector position(
        const vector& start,
        const vector& end)
    {
        vector value = start;
        value.x += scalar01()*(end.x - start.x);
        value.y += scalar01()*(end.y - start.y);
        value.z += scalar01()*(end.z - start.z);
        return value;
    }

    // Random.C:73-99, the polar method; the second value is cached for the next call
    scalar GaussNormal()
    {
        if (hasGaussSample_)
        {
            hasGaussSample_ = false;
            return gaussSample_;
        }
        scalar rsq;
        scalar v1;
        scalar v2;
        do
        {
            v1 = 2*scalar01() - 1;
            v2 = 2*scalar01() - 1;
            // Random.C writes sqr(v1) + sqr(v2). Where the compiler fuses a multiply into an add (GCC on aarch64,
            // -ffp-contract=fast by default), libOpenFOAM v2412 on the GB10 computes fma(v1, v1, v2*v2) (objdump of its
            // GaussNormal<scalar>), while this expression written plainly compiled to fma(v2, v2, v1*v1), with
            // sqr() too: one ulp in rsq, both Gaussians of that pair off (random_vs_openfoam's first run: g 6 and g 7).
            // Without fused multiply-add both are the plain sum.
#if defined(__FP_FAST_FMA)
            rsq = std::fma(v1, v1, v2*v2);
#else
            rsq = v1*v1 + v2*v2;
#endif
        } while (rsq >= 1 || rsq == 0);
        const scalar fac = std::sqrt(-2*std::log(rsq)/rsq);
        gaussSample_ = v1*fac;
        hasGaussSample_ = true;
        return v2*fac;
    }

private:
    // Rand48::seed(val): engine_.seed(convert(val)), convert = (uint64_t(val) << 16) | 0x330e; the engine's seed is that
    // value modulo 2^48 (it is never 0, so the c == 0 && s == 0 case does not arise)
    void reseed(std::uint32_t val)
    {
        x_ = ((static_cast<std::uint64_t>(val) << 16) | UINT64_C(0x330e)) & ((UINT64_C(1) << 48) - 1);
    }

    label         seed_;
    std::uint64_t x_ = 0;
    bool          hasGaussSample_ = false;
    scalar        gaussSample_ = 0;
};

} // namespace brae
