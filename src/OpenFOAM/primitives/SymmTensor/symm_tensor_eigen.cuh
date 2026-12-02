#pragma once
// OpenFOAM's eigen-decomposition of a symmTensor, host only: what turbulentDFSEMInlet's eddies orient themselves by
// (eddy.C: eigenValues(R), eigenVectors(R, lambda)).
//
// provenance:
//   openfoam: src/OpenFOAM/primitives/SymmTensor/symmTensor/symmTensor.C (eigenValues :97-150, eigenVector :152-315,
//             eigenVectors :317-337)
//             src/OpenFOAM/primitives/polynomialEqns/cubicEqn/cubicEqn.C (roots), quadraticEqn/quadraticEqn.C (roots),
//             linearEqn/linearEqnI.H (roots), Roots.H (the root sets and their order)
//             src/OpenFOAM/primitives/Scalar/doubleScalar/doubleScalar.H (SMALL 1e-15, ROOTSMALL 3e-8, VSMALL 1e-300,
//             VGREAT 1e+300), Scalar.H (sign: s >= 0 ? 1 : -1)
// Only the root VALUES are kept: eigenValues takes every root's value whatever its type (it warns for a non-real one), and
// a non-real or infinite root carries the value OpenFOAM gives it (0 for nan and the infinities, the real and imaginary
// parts for a complex pair).
#include "cf_types.cuh"
#include <algorithm>
#include <array>
#include <cmath>

namespace brae {
namespace ofEigen {

constexpr scalar SMALL_ = 1.0e-15;
constexpr scalar ROOTSMALL_ = 3.0e-8;
constexpr scalar VSMALL_ = 1.0e-300;
constexpr scalar VGREAT_ = 1.0e+300;

inline scalar signOf(scalar s)
{
    return (s >= 0) ? 1 : -1;
}

// linearEqn(a, b).roots(): the root of a*x + b
inline scalar linearRoot(
    scalar a,
    scalar b)
{
    if (std::fabs(a) < VSMALL_)
    {
        return 0;   // roots::nan, 0
    }
    if (std::fabs(b/VGREAT_) >= std::fabs(a))
    {
        return 0;   // roots::negInf or posInf, 0
    }
    return -b/a;
}

// quadraticEqn(a, b, c).roots()
inline std::array<scalar, 2> quadraticRoots(
    scalar a,
    scalar b,
    scalar c)
{
    if (std::fabs(a) < VSMALL_)
    {
        return {linearRoot(b, c), 0};   // Roots<2>(linearEqn(b, c).roots(), roots::nan, 0)
    }
    const scalar w = a*c;
    const scalar numDiscr = std::fma(-a, c, w) + std::fma(b, b/4, -w);
    const scalar discr = (std::fabs(numDiscr) > VSMALL_) ? numDiscr : 0;
    if (discr > 0)
    {
        const scalar x = -b/2 - signOf(b)*std::sqrt(discr);
        return {linearRoot(-a, x), linearRoot(-x, c)};
    }
    if (discr < 0)
    {
        return {-b/2/a, signOf(b)*std::sqrt(std::fabs(discr))/a};   // the complex pair's real and imaginary parts
    }
    const scalar r = linearRoot(a, b/2);
    return {r, r};
}

// cubicEqn(a, b, c, d).roots() (cubicEqn.C:34-176)
inline std::array<scalar, 3> cubicRoots(
    scalar a,
    scalar b,
    scalar c,
    scalar d)
{
    if (std::fabs(a) < VSMALL_)
    {
        const std::array<scalar, 2> q = quadraticRoots(b, c, d);
        return {q[0], q[1], 0};
    }
    const scalar w = a*c;
    const scalar p = -(std::fma(-a, c, w) + std::fma(b, b/3.0, -w));
    const scalar q = b*b*b*scalar(2)/27 - b*c*a/3 + d*a*a;
    const scalar numDiscr = p*p*p/27 + q*q/4;
    const scalar discr = (std::fabs(numDiscr) > VSMALL_) ? numDiscr : 0;
    const bool threeReal = discr < 0;
    const bool oneRealTwoComplex = discr > 0;
    const bool twoReal = (std::fabs(p) > std::sqrt(SMALL_)) && !(threeReal || oneRealTwoComplex);
    static const scalar sqrt3 = std::sqrt(3.0);
    scalar x = 0;
    if (threeReal)
    {
        const scalar wCbRe = -q/2;
        const scalar wCbIm = std::sqrt(-discr);
        const scalar wAbs = std::cbrt(std::hypot(wCbRe, wCbIm));
        const scalar wArg = std::atan2(wCbIm, wCbRe)/3;
        const scalar wRe = wAbs*std::cos(wArg);
        const scalar wIm = wAbs*std::sin(wArg);
        if (b > 0)
        {
            x = -wRe - std::fabs(wIm)*sqrt3 - b/3;
        }
        else
        {
            x = 2*wRe - b/3;
        }
    }
    else if (oneRealTwoComplex)
    {
        const scalar wCb = -q/2 - signOf(q)*std::sqrt(discr);
        const scalar wv = std::cbrt(wCb);
        const scalar t = wv - p/(3*wv);
        if (p + t*b < 0)
        {
            x = t - b/3;
        }
        else
        {
            const scalar xRe = -t/2 - b/3;
            const scalar xIm = sqrt3/2*(wv + p/3/wv);
            return {-a*d/(xRe*xRe + xIm*xIm), xRe, xIm};
        }
    }
    else if (twoReal)
    {
        if (q*b > 0)
        {
            x = -2*std::cbrt(q/2) - b/3;
        }
        else
        {
            x = std::cbrt(q/2) - b/3;
            const scalar r = linearRoot(-a, x);
            return {r, r, linearRoot(x*x, a*d)};
        }
    }
    else
    {
        const scalar r = linearRoot(a, b/3);
        return {r, r, r};
    }
    const std::array<scalar, 2> rest = quadraticRoots(-x*x, c*x + a*d, d*x);
    return {linearRoot(-a, x), rest[0], rest[1]};
}

// eigenValues(const symmTensor&) (symmTensor.C:97-150), ascending
inline vector eigenValues(const symmTensor& T)
{
    std::array<scalar, 3> e;
    if ((T.xy*T.xy + T.xz*T.xz + T.yz*T.yz) < ROOTSMALL_)
    {
        e = {T.xx, T.yy, T.zz};
        std::sort(e.begin(), e.end());
        return vector{e[0], e[1], e[2]};
    }
    const scalar b = - T.xx - T.yy - T.zz;
    const scalar c = T.xx*T.yy + T.xx*T.zz + T.yy*T.zz - T.xy*T.xy - T.yz*T.yz - T.xz*T.xz;
    const scalar d = - T.xx*T.yy*T.zz - T.xy*T.yz*T.xz - T.xz*T.yz*T.xy + T.xx*T.yz*T.yz + T.yy*T.xz*T.xz + T.zz*T.xy*T.xy;
    e = cubicRoots(1, b, c, d);
    std::sort(e.begin(), e.end());
    return vector{e[0], e[1], e[2]};
}

// eigenVector(T, eVal, standardBasis1, standardBasis2) (symmTensor.C:152-315). A = T - eVal*I is symmetric, so A.yx is A.xy
// and so on; the products are written in OpenFOAM's operand order
inline vector eigenVector(
    const symmTensor& T,
    scalar eVal,
    const vector& b1,
    const vector& b2)
{
    const scalar xx = T.xx - eVal;
    const scalar yy = T.yy - eVal;
    const scalar zz = T.zz - eVal;
    const scalar xy = T.xy;
    const scalar xz = T.xz;
    const scalar yz = T.yz;
    const scalar yx = xy;
    const scalar zx = xz;
    const scalar zy = yz;
    auto unit = [](const vector& v)
    {
        const scalar m = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        return vector{v.x/m, v.y/m, v.z/m};
    };
    {
        const scalar sd0 = yy*zz - yz*zy;
        const scalar sd1 = zz*xx - zx*xz;
        const scalar sd2 = xx*yy - xy*yx;
        const scalar m0 = std::fabs(sd0);
        const scalar m1 = std::fabs(sd1);
        const scalar m2 = std::fabs(sd2);
        if (m0 >= m1 && m0 >= m2 && m0 > SMALL_)
        {
            return unit(vector{1, (yz*zx - zz*yx)/sd0, (zy*yx - yy*zx)/sd0});
        }
        else if (m1 >= m2 && m1 > SMALL_)
        {
            return unit(vector{(xz*zy - zz*xy)/sd1, 1, (zx*xy - xx*zy)/sd1});
        }
        else if (m2 > SMALL_)
        {
            return unit(vector{(xy*yz - yy*xz)/sd2, (yx*xz - xx*yz)/sd2, 1});
        }
    }
    const scalar sd0 = yy*b1.z - yz*b1.y;
    const scalar sd1 = zz*b1.x - zx*b1.z;
    const scalar sd2 = xx*b1.y - xy*b1.x;
    const scalar m0 = std::fabs(sd0);
    const scalar m1 = std::fabs(sd1);
    const scalar m2 = std::fabs(sd2);
    if (m0 >= m1 && m0 >= m2 && m0 > SMALL_)
    {
        return unit(vector{1, (yz*b1.x - b1.z*yx)/sd0, (b1.y*yx - yy*b1.x)/sd0});
    }
    else if (m1 >= m2 && m1 > SMALL_)
    {
        return unit(vector{(b1.z*zy - zz*b1.y)/sd1, 1, (zx*b1.y - b1.x*zy)/sd1});
    }
    else if (m2 > SMALL_)
    {
        return unit(vector{(xy*b1.z - b1.y*xz)/sd2, (b1.x*xz - xx*b1.z)/sd2, 1});
    }
    return vector{b1.y*b2.z - b1.z*b2.y, b1.z*b2.x - b1.x*b2.z, b1.x*b2.y - b1.y*b2.x};
}

// eigenVectors(T, eVals) (symmTensor.C:317-331): the ROWS of the tensor are the eigenvectors (tensor(Ux, Uy, Uz))
inline std::array<vector, 3> eigenVectors(
    const symmTensor& T,
    const vector& eVals)
{
    vector Ux{1, 0, 0};
    vector Uy{0, 1, 0};
    vector Uz{0, 0, 1};
    Ux = eigenVector(T, eVals.x, Uy, Uz);
    Uy = eigenVector(T, eVals.y, Uz, Ux);
    Uz = eigenVector(T, eVals.z, Ux, Uy);
    return {Ux, Uy, Uz};
}

} // namespace ofEigen
} // namespace brae
