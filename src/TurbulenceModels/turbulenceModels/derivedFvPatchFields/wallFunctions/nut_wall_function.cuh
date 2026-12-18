#pragma once
// nutkWallFunction (OpenFOAM v2412, STEPWISE blender), turbulent viscosity nut at a wall.
//   yPlus = Cmu^0.25 * y * sqrt(k_nearWall) / nu       (y = near-wall distance)
//   nut   = (yPlus > yPlusLam) ? nu*yPlus*kappa/log(max(E*yPlus, 1+1e-4)) - nu : 0
// y is the near-wall distance (OF turbModel.y() = wallDist field), passed in by the caller.
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include <cmath>
#include <string>
#include <vector>

namespace brae {

// WHICH member of the family a patch carries. OpenFOAM keeps this on the nut PATCH FIELD and
// dispatches through the virtual calcNut() (nutWallFunctionFvPatchScalarField.C:182); brae reads the
// type at createFields, where the dictionary still has it, and carries this code. It lives here rather
// than in solver_controls.cuh so the turbulence closures can dispatch without pulling in a solver
// header -- and so the host closure, the device kernel and the legacy drivers cannot drift apart about
// what a case asked for. The integer values match wallProductionG0's existing `nutWall` codes.
// NutkRough is appended so the existing codes keep their values. The kOmegaSST closures carry it on both
// loops -- the host's correctNutField (kOmegaSST_cpp.cu) and the device's wallNutDispatchKernel (kOmegaSST.cu,
// through nutkRoughWallValue below); kEpsilon's reader refuses it before any closure is built.
// AtmNutk is appended the same way: the kOmegaSST closures carry it on both loops (atmNutkWallValue below).
// NutURough (nutURoughWallFunction), AtmNut (atmNutWallFunction) and AtmNutU (atmNutUWallFunction) are appended the same
// way; their one-face laws are nutURoughWallValue, atmNutWallValue and atmNutUWallValue below.
enum class NutWall
{
    Nutk = 0,
    Spalding = 1,
    Blended = 2,
    NutU = 3,
    LowRe = 4,
    NutkRough = 5,
    AtmNutk = 6,
    NutURough = 7,
    AtmNut = 8,
    AtmNutU = 9,
    Tabulated = 10
};
// fv_patch_field.cuh's factory writes these three codes into NutWallLawSpec::kind, which cannot see this enum
static_assert(static_cast<int>(NutWall::NutURough) == 7 && static_cast<int>(NutWall::AtmNut) == 8
              && static_cast<int>(NutWall::AtmNutU) == 9 && static_cast<int>(NutWall::NutU) == 3
              && static_cast<int>(NutWall::LowRe) == 4 && static_cast<int>(NutWall::Spalding) == 1
              && static_cast<int>(NutWall::Blended) == 2, "NutWallLawSpec::kind codes");

// THE SUBLAYER BLENDER (wallFunctionBlenders, OpenFOAM v2412): how a wall function joins its viscous and log-layer values.
// The codes are the order of OpenFOAM's Enum (wallFunctionBlenders.C:35-46). Each condition that reads one keeps it with
// its own default -- stepwise and n 4 for nutkWallFunction and nutUWallFunction (nutkWallFunctionFvPatchScalarField.C:216,
// nutUWallFunctionFvPatchScalarField.C:259), stepwise and n 2 for epsilonWallFunction (epsilonWallFunctionFvPatchScalar
// Field.C:413), binomial and n 2 for omegaWallFunction (omegaWallFunctionFvPatchScalarField.C:405) -- and only those four
// classes' own calculation uses it; their atmospheric and rough derivatives read it in the base constructor and never
// consult it (they override calcNut / calculate).
enum class WallBlend : int
{
    Stepwise = 0,
    Max = 1,
    Binomial = 2,
    Exponential = 3,
    Tanh = 4
};

// a patch's blender and its binomial exponent; kind -1 is "the condition's own default", which the consumer knows
struct WallBlender
{
    int    kind = -1;
    scalar n = -1;
};

// the `blending` word as wallFunctionBlenders' Enum reads it (wallFunctionBlenders.C:35-46); -1 for a word that is none of
// them, which OpenFOAM's getOrDefault refuses (FatalIOError)
inline int wallBlendOf(const std::string& w)
{
    if (w == "stepwise")
    {
        return static_cast<int>(WallBlend::Stepwise);
    }
    if (w == "max")
    {
        return static_cast<int>(WallBlend::Max);
    }
    if (w == "binomial")
    {
        return static_cast<int>(WallBlend::Binomial);
    }
    if (w == "exponential")
    {
        return static_cast<int>(WallBlend::Exponential);
    }
    if (w == "tanh")
    {
        return static_cast<int>(WallBlend::Tanh);
    }
    return -1;
}

inline const char* wallBlendName(int b)
{
    static const char* const names[] = {"stepwise", "max", "binomial", "exponential", "tanh"};
    return (b >= 0 && b <= 4) ? names[b] : "default";
}

// The four conditions whose calculation reads the blender, and each one's default (the constructors cited above)
inline bool readsWallBlender(const std::string& type)
{
    return type == "nutkWallFunction" || type == "nutUWallFunction" || type == "epsilonWallFunction"
        || type == "omegaWallFunction";
}

inline WallBlender defaultWallBlender(const std::string& type)
{
    WallBlender b;
    if (type == "omegaWallFunction")
    {
        b.kind = static_cast<int>(WallBlend::Binomial);
        b.n = scalar(2);
    }
    else if (type == "epsilonWallFunction")
    {
        b.kind = static_cast<int>(WallBlend::Stepwise);
        b.n = scalar(2);
    }
    else
    {
        b.kind = static_cast<int>(WallBlend::Stepwise);
        b.n = scalar(4);
    }
    return b;
}

// Foam::pow4, sqr(sqr(s)) (Scalar.H)
BRAE_HD inline scalar wallPow4(scalar s)
{
    const scalar s2 = s*s;
    return s2*s2;
}

// One face's blend of the viscous value `vis` and the log-layer value `logv` under every blender but stepwise, whose switch
// differs between the conditions and stays with the caller. Expression for expression the four conditions' own:
//     max          max(vis, logv)                                                     (Foam::max, a comparison)
//     binomial     pow(pow(vis, n) + pow(logv, n), 1/n)
//     exponential  vis*exp(-Gamma) + logv*exp(-1/(Gamma + ROOTVSMALL)),  Gamma = gA*pow4(y+)/(1 + gB*y+)
//     tanh         phi*(vis + logv) + (1 - phi)*pow(pow(vis, 1.2) + pow(logv, 1.2), 1/1.2),  phi = tanh(pow4(0.1*y+))
// gA, gB are 0.01, 5 in nutk (.C:135), nutU (.C:126) and omega (.C:286), and 0.001, 1 in epsilon (.C:290-291).
// ROOTVSMALL is doubleScalar's 1e-150
BRAE_HD inline scalar wallBlendValue(
    int    blend,
    scalar n,
    scalar yPlus,
    scalar vis,
    scalar logv,
    scalar gA,
    scalar gB)
{
    if (blend == static_cast<int>(WallBlend::Max))
    {
        return (vis > logv) ? vis : logv;
    }
    if (blend == static_cast<int>(WallBlend::Binomial))
    {
        return pow(pow(vis, n) + pow(logv, n), scalar(1)/n);
    }
    if (blend == static_cast<int>(WallBlend::Exponential))
    {
        const scalar Gamma = gA*wallPow4(yPlus)/(scalar(1) + gB*yPlus);
        const scalar invGamma = scalar(1)/(Gamma + scalar(1.0e-150));
        return vis*exp(-Gamma) + logv*exp(-invGamma);
    }
    // tanh (KAS:Eqs. 33-34)
    const scalar b1 = vis + logv;
    const scalar b2 = pow(pow(vis, scalar(1.2)) + pow(logv, scalar(1.2)), scalar(1.0)/scalar(1.2));
    const scalar phiTanh = tanh(wallPow4(scalar(0.1)*yPlus));
    return phiTanh*b1 + (scalar(1) - phiTanh)*b2;
}

// nutkWallFunction / nutUWallFunction's wall nut under a blender other than stepwise (nutkWallFunctionFvPatchScalarField.C:
// 104-165, nutUWallFunctionFvPatchScalarField.C:94-155): nutVis = nu_w, nutLog = nu_w*y+*kappa/log(max(E*y+, 1 + 1e-4)),
// blended, then `nutw -= nutVis` (.C:167, :157). yPlus is the condition's own: k-based for nutk (.C:68-71), calcYPlus's for
// nutU (nutUYPlus). Stepwise stays nutkWallFunctionValue / nutUWallValue, so a default case runs what it ran before
BRAE_HD inline scalar nutBlendedWallValue(
    int    blend,
    scalar n,
    scalar yPlus,
    scalar nu,
    scalar kappa,
    scalar E)
{
    const scalar nutLog = nu*yPlus*kappa/log(fmax(E*yPlus, scalar(1) + scalar(1e-4)));
    return wallBlendValue(blend, n, yPlus, nu, nutLog, scalar(0.01), scalar(5)) - nu;
}

// nutUWallFunction::calcYPlus on one face (nutUWallFunctionFvPatchScalarField.C:193-210): from yPlusLam,
// yp <- (kappaRe + yp)/(1 + log(E*yp)) while it moves by more than 0.01 yPlusLam, at most 10 passes; max(0, yp)
BRAE_HD inline scalar nutUYPlus(
    scalar magUp,
    scalar y,
    scalar nu,
    scalar kappa,
    scalar E,
    scalar yPlusLam)
{
    const scalar kappaRe = kappa*magUp*y/nu;
    scalar yp = yPlusLam;
    const scalar ryPlusLam = scalar(1.0)/yp;
    int iter = 0;
    scalar yPlusLast = scalar(0.0);
    do
    {
        yPlusLast = yp;
        yp = (kappaRe + yp)/(scalar(1.0) + log(E*yp));
    } while (fabs(ryPlusLam*(yp - yPlusLast)) > scalar(0.01) && ++iter < 10);
    return fmax(scalar(0), yp);
}

// nutTabulatedWallFunction's u+ table, a uniformInterpolationTable read from constant/<uPlusTable>
// (uniformInterpolationTable.C:66-76): data (at least two values, checkTable :33-43), x0, dx, log10 and bound (both false
// unless given). The values themselves sit in a device buffer beside it; n is their count.
struct UPlusTableCase
{
    scalar x0 = 0;
    scalar dx = 1;
    int    log10 = 0;
    int    bound = 0;
    int    n = 0;
};

// Where interpolateLog10 stops OpenFOAM with a FatalError (uniformInterpolationTable.C:147-216): returned by uPlusTableValue
// so a kernel can raise the same stop on the host
enum UPlusTableFault : int
{
    uPlusTableInRange = 0,
    uPlusTableBelow = 1,
    uPlusTableAbove = 2,
    uPlusTableNotPositive = 3,
    uPlusTablePastEnd = 4
};

// what OpenFOAM says where it stops on a fault (deviceBoundaryNutTabulated's messages, for a host loop)
inline std::string uPlusTableFaultText(int fault)
{
    if (fault == uPlusTableNotPositive)
    {
        return "Supplied value must be greater than 0 when in log10 mode (uniformInterpolationTable.C:205-210, where "
               "OpenFOAM stops)";
    }
    if (fault == uPlusTablePastEnd)
    {
        return "the Reynolds number reaches the table's last value, where OpenFOAM's interpolate reads the entry past the "
               "table's end (uniformInterpolationTable.C:173-175). Refusing rather than invent that value; extend the "
               "table.";
    }
    return std::string("Supplied value is ") + (fault == uPlusTableBelow ? "less than minimum" : "greater than maximum")
         + " table value (uniformInterpolationTable.C:155-170, where OpenFOAM stops; the table has no `bound true`)";
}

// uniformInterpolationTable::interpolateLog10 then interpolate (uniformInterpolationTable.C:147-216): log10(x) in log10 mode
// (x0 for x <= 0 when bound), clamped to [x0, xMax - SMALL*dx] when bound, else a fault outside [x0, xMax]; then the linear
// interpolation in the interval x falls in, label((x - x0)/dx). xMax = x0 + dx*(n - 1) (uniformInterpolationTableI.H:92).
BRAE_HD inline scalar uPlusTableValue(
    const UPlusTableCase& t,
    const scalar* data,
    scalar x,
    int& fault)
{
    fault = uPlusTableInRange;
    if (t.log10)
    {
        if (x > 0)
        {
            x = log10(x);
        }
        else if (t.bound)
        {
            x = t.x0;
        }
        else
        {
            fault = uPlusTableNotPositive;
            return scalar(0);
        }
    }
    const scalar xMax = t.x0 + t.dx * scalar(t.n - 1);
    if (t.bound)
    {
        // bound 2 is BRAE_CONTROL_UPLUS_TABLE_BOUND's clamp (readUPlusTable), inside the last interval so the run goes on
        // where OpenFOAM stops: deliberately wrong
        const scalar hi = xMax - (t.bound == 2 ? scalar(1.0e-6) : scalar(1.0e-15)) * t.dx;
        x = (x < t.x0) ? t.x0 : (hi < x) ? hi : x;
    }
    else if (x < t.x0)
    {
        fault = uPlusTableBelow;
        return scalar(0);
    }
    else if (x > xMax)
    {
        fault = uPlusTableAbove;
        return scalar(0);
    }
    const int i = static_cast<int>((x - t.x0) / t.dx);
    // x at xMax gives i = n - 1, whose upper neighbour OpenFOAM reads past the list's end (:173-175, List::operator[]
    // unchecked). bound's clamp to xMax - SMALL*dx does not prevent it: SMALL*dx is below xMax's last bit for any table
    // whose xMax exceeds about 1 (x0 0, dx 0.05, 141 values: (7 - 5e-17)/0.05 is 140.0, i = 140). Stopped here
    if (i + 1 >= t.n)
    {
        fault = uPlusTablePastEnd;
        return scalar(0);
    }
    const scalar xLo = t.x0 + scalar(i) * t.dx;
    return (x - xLo) / t.dx * (data[i + 1] - data[i]) + data[i];
}

// nutUTabulatedWallFunction::calcNut on one face (nutUTabulatedWallFunctionFvPatchScalarField.C:52-66):
// max(0, sqr(magUp/(u+(magUp*y/nuw) + ROOTVSMALL))/(magGradU + ROOTVSMALL) - nuw)
BRAE_HD inline scalar nutTabulatedValue(
    const UPlusTableCase& t,
    const scalar* data,
    scalar magUp,
    scalar magGradU,
    scalar y,
    scalar nuw,
    int& fault)
{
    const scalar uPlus = uPlusTableValue(t, data, magUp * y / nuw, fault);
    const scalar r = magUp / (uPlus + scalar(1.0e-150));
    const scalar nut = r * r / (magGradU + scalar(1.0e-150)) - nuw;
    return nut > scalar(0) ? nut : scalar(0);
}

// Single source of truth for the OF nutkWallFunction value (the log-law wall viscosity, 0 in the viscous sublayer).
// Shared by the host nutkWallFunction below AND the device wall kernels (kEpsilon wallFnKernel/boundaryNutKernel,
// kOmegaSST wallOmegaG0Kernel) so the wall-nut physics has ONE definition, not four copies. BRAE_HD (__host__
// __device__) so it compiles identically on both; log/fmax resolve to CUDA's libdevice on the GPU and glibc on the
// host, and those are NOT the same function to the last bit: MEASURED on 2,000,000 arguments from
// nutkRoughWallFunction's own range, the device differs from glibc in log on 972, sin on 114,965 and pow on
// 491,803 (sm_121, CUDA 13.0). A device wall nut therefore carries a last-bit difference from the host's on some
// faces, whatever its operand order. yPlus = Cmu^0.25 * y * sqrt(k_nearWall) / nu (see yPlusWall).
BRAE_HD inline scalar nutkWallFunctionValue(scalar yPlus, scalar nu, scalar yplLam, scalar kappa, scalar E)
{
    return (yPlus > yplLam) ? (nu * yPlus * kappa / log(fmax(E * yPlus, scalar(1.0 + 1e-4))) - nu) : scalar(0.0);
}
BRAE_HD inline scalar yPlusWall(scalar Cmu25, scalar y, scalar kNearWall, scalar nu) { return Cmu25 * y * sqrt(kNearWall) / nu; }

// nutkRoughWallFunction's calcNut for ONE face (nutkRoughWallFunctionFvPatchScalarField.C:58-127), for the device
// wall kernel, transcribed line by line from the gated HOST nutkRoughWallFunction (nut_wall_function.cu) -- NOT
// built from yPlusWall or nutkWallFunctionValue: its yPlus rounds as (Cmu25*sqrt(k))*y/nu, it has no yPlusLam
// switch, and its max/min are Foam::max/min's comparisons, which fmax is not on a NaN. Cs*KsPlus is ONE rounded
// product before the branch, as the host computes it (its object code: fmul, then fadd); __dmul_rn keeps nvcc from
// fusing it into the add that follows (unpinned, 3 of 37,750 synthetic faces in the KsPlus >= 90 regime differ
// from the host; pinned, none). The pow/sin/log above are libdevice's (see nutkWallFunctionValue): against the host
// on 400,000 synthetic faces, 580 differ, 579 of them in the 2.25-90 regime, worst 1.5e-13 relative -- a
// cancellation in nu*(yPlus*kappa/log(m) - 1) scaling a last-bit difference. `nutPrev` is the patch's stored value
// as correctNut is entered -- the
// previous call's output, or the file's before the first -- which the limiter is relative to. `Cmu25` is
// sqrt(sqrt(Cmu)), pow025 (Scalar.H:368-371), as the host forms it.
BRAE_HD inline scalar nutkRoughWallValue(
    scalar Cmu25,
    scalar kNearWall,
    scalar y,
    scalar nu,
    scalar nutPrev,
    scalar Ks,
    scalar Cs,
    scalar kappa,
    scalar E)
{
    const scalar uStar = Cmu25*sqrt(kNearWall);
    const scalar yPlus = uStar*y/nu;
    const scalar KsPlus = uStar*Ks/nu;
    scalar Edash = E;
    if (scalar(2.25) < KsPlus)
    {
#ifdef __CUDA_ARCH__
        const scalar csk = __dmul_rn(Cs, KsPlus);
#else
        const scalar csk = Cs*KsPlus;
#endif
        const scalar fn = (KsPlus < scalar(90.0))
            ? pow((KsPlus - scalar(2.25))/scalar(87.75) + csk, sin(scalar(0.4258)*(log(KsPlus) - scalar(0.811))))
            : (scalar(1.0) + csk);
        Edash /= fn;
    }
    const scalar limiting = (nutPrev > nu) ? nutPrev : nu;
    const scalar a = Edash*yPlus;
    const scalar m = (a > scalar(1+1e-4)) ? a : scalar(1+1e-4);
    const scalar v = nu*(yPlus*kappa/log(m) - scalar(1));
    const scalar lo = (v < 2*limiting) ? v : 2*limiting;
    return (lo > scalar(0.5)*limiting) ? lo : scalar(0.5)*limiting;
}

// One nutkRoughWallFunction face's entries for nutkRoughWallValue: its patch's wall coefficients (Cmu25 = pow025(Cmu), kappa,
// E; nutkRoughWallFunctionFvPatchScalarField.C:81-83) and its own Ks and Cs
struct NutkRoughFaceCase
{
    scalar Cmu25 = scalar(0.5477225575051661);
    scalar kappa = scalar(0.41);
    scalar E = scalar(9.8);
    scalar Ks = 0;
    scalar Cs = 0;
};

// atmNutkWallFunction's calcNut for ONE face, line by line (atmNutkWallFunctionFvPatchScalarField.C:89-103): uStar,
// then yPlus = uStar*y/nu, Edash = (y + z0)/z0, nut = nu*(yPlus*kappa/log(max(Edash, 1 + 1e-4)) - 1), and with
// boundNut max(nut, 0). No yPlusLam switch and no blending: calcNut consults neither. Cmu25 is pow025(Cmu)
// (Scalar.H:368-371), sqrt(sqrt(Cmu)), the patch's own Cmu; max is Foam::max's comparison.
BRAE_HD inline scalar atmNutkWallValue(
    scalar Cmu25,
    scalar kNearWall,
    scalar y,
    scalar nu,
    scalar z0,
    scalar kappa,
    bool boundNut)
{
    const scalar uStar = Cmu25*sqrt(kNearWall);
    const scalar yPlus = uStar*y/nu;
    const scalar Edash = (y + z0)/z0;
    const scalar m = (Edash > scalar(1 + 1e-4)) ? Edash : scalar(1 + 1e-4);
    const scalar nutw = nu*(yPlus*kappa/log(m) - scalar(1));
    if (boundNut)
    {
        return (nutw > scalar(0)) ? nutw : scalar(0);
    }
    return nutw;
}

// Foam::max and Foam::min on doubleScalars, as the laws below take them: comparisons, which fmax is not on a NaN
BRAE_HD inline scalar wfMax(
    scalar a,
    scalar b)
{
    return (a > b) ? a : b;
}

// kLowReWallFunction's coefficients for one face: the patch's wall coefficients (Cmu25 = pow025(Cmu), kappa, yPlusLam,
// wallFunctionCoefficients.C:73-79) and its own Ceps2, Ck, Bk and C (kLowReWallFunctionFvPatchScalarField.C:91-102,
// defaults 1.9, -0.416, 8.366 and 11). Plain data, one entry per boundary face where a driver carries the condition.
struct KLowReWallCase
{
    scalar Cmu25 = scalar(0.5477225575051661);
    scalar kappa = scalar(0.41);
    scalar yPlusLam = scalar(11.53);
    scalar Ceps2 = scalar(1.9);
    scalar Ck = scalar(-0.416);
    scalar Bk = scalar(8.366);
    scalar C = scalar(11.0);
};

// kLowReWallFunction::updateCoeffs for ONE face (kLowReWallFunctionFvPatchScalarField.C:171-192), line by line: uTau from
// the cell's k, yPlus = uTau*y/nuw, the log fit above yPlusLam and the viscous fit below, times uTau^2, then max(kw, SMALL)
// (:192, SMALL doubleScalar.H's 1e-15). The condition is a fixedValue whose value this sets where kEqn's fvMatrix is
// constructed (fvMatrix.C:396), from k's cells as they stand there.
BRAE_HD inline scalar kLowReWallValue(
    const KLowReWallCase& co,
    scalar kCell,
    scalar y,
    scalar nuw)
{
    const scalar uTau = co.Cmu25*sqrt(kCell);
    const scalar yPlus = uTau*y/nuw;
    scalar kw;
    if (yPlus > co.yPlusLam)
    {
        kw = co.Ck/co.kappa*log(yPlus) + co.Bk;
    }
    else
    {
        const scalar Cf = scalar(1.0)/((yPlus + co.C)*(yPlus + co.C)) + scalar(2.0)*yPlus/(co.C*co.C*co.C)
                        - scalar(1.0)/(co.C*co.C);
        kw = scalar(2400.0)/(co.Ceps2*co.Ceps2)*Cf;
    }
    kw *= uTau*uTau;
    return wfMax(kw, scalar(1e-15));
}

// atmEpsilonWallFunction::calculate for ONE face, its corner weight w included, expression for expression (atmEpsilon
// WallFunctionFvPatchScalarField.C:91-110): epsilon from the roughness length, w Cmu75 k^1.5/(kappa (y + z0)), and G from the
// STORED wall nut over the same length; under lowReCorrection a face below yPlusLam (yPlus from y alone, :91) takes
// w 2 k nuw/(y + z0)^2 and no G. Cmu25 = pow025(Cmu), Cmu75 = pow(Cmu, 0.75) (:63-64).
BRAE_HD inline void atmEpsilonWallFace(
    scalar w,
    scalar kCell,
    scalar y,
    scalar z0,
    scalar nuw,
    scalar nutw,
    scalar magGradUw,
    scalar Cmu25,
    scalar Cmu75,
    scalar kappa,
    scalar yPlusLam,
    bool   lowReCorrection,
    scalar& epsilonc,
    scalar& Gc)
{
    const scalar yPlus = Cmu25*y*sqrt(kCell)/nuw;
    epsilonc = w*Cmu75*pow(kCell, scalar(1.5))/(kappa*(y + z0));
    Gc = w*(nutw + nuw)*magGradUw*Cmu25*sqrt(kCell)/(kappa*(y + z0));
    if (lowReCorrection && yPlus < yPlusLam)
    {
        epsilonc = w*scalar(2.0)*kCell*nuw/((y + z0)*(y + z0));
        Gc = scalar(0);
    }
}

// atmOmegaWallFunction::calculate for ONE face, its corner weight w included, expression for expression (atmOmegaWallFunction
// FvPatchScalarField.C:85-100): omega = w sqrt(k)/(Cmu25 kappa (y + z0)) and G = w (nutw + nuw) |snGrad U| Cmu25 sqrt(k)/
// (kappa (y + z0)), nutw the STORED wall nut; no viscous branch, no blending and no yPlus switch, which omegaWallFunction's
// own calculate has
BRAE_HD inline void atmOmegaWallFace(
    scalar w,
    scalar kCell,
    scalar y,
    scalar z0,
    scalar nuw,
    scalar nutw,
    scalar magGradUw,
    scalar Cmu25,
    scalar kappa,
    scalar& omegac,
    scalar& Gc)
{
    omegac = w*sqrt(kCell)/(Cmu25*kappa*(y + z0));
    Gc = w*(nutw + nuw)*magGradUw*Cmu25*sqrt(kCell)/(kappa*(y + z0));
}

// nutURoughWallFunction's calcNut for ONE face (nutURoughWallFunctionFvPatchScalarField.C:38-80 with calcYPlus :83-216),
// line by line. yPlus comes from the patch's own fixed-point iteration: with a roughness height (> 0, :112) the extra term
// G of the law of the wall and its derivative in the regime KsPlus = yPlus*roughnessHeight/y*roughnessFactor falls in
// (:144-166), else the smooth form (:186-212); each stops when the step moves yPlus by no more than `tolerance` of
// yPlusLam, after `maxIter` passes, or (rough) when yPlus is not above VSMALL (:175-177, :207-208). Then nut =
// nuw*(yPlus^2/Re - 1) above yPlusLam, Re = magUp*y/nuw + ROOTVSMALL, and 0 below (:70-77). The constants c_1..c_4 are
// :115-118's. magUp = |U_cell - U_wall|; VSMALL and ROOTVSMALL are doubleScalar.H's 1e-300 and 1e-150.
BRAE_HD inline scalar nutURoughWallValue(
    scalar magUp,
    scalar y,
    scalar nuw,
    scalar kappa,
    scalar E,
    scalar yPlusLam,
    scalar roughnessHeight,
    scalar roughnessConstant,
    scalar roughnessFactor,
    int    maxIter,
    scalar tolerance)
{
    const scalar vSmall = scalar(1e-300);
    const scalar Re0 = magUp*y/nuw;
    const scalar kappaRe = kappa*Re0;
    scalar yp = yPlusLam;
    const scalar ryPlusLam = scalar(1.0)/yp;
    int iter = 0;
    scalar yPlusLast = scalar(0);
    if (roughnessHeight > scalar(0))
    {
        const scalar c_1 = scalar(1.0)/(scalar(90.0) - scalar(2.25)) + roughnessConstant;
        const scalar c_2 = scalar(2.25)/(scalar(90.0) - scalar(2.25));
        const scalar c_3 = scalar(2.0)*atan(scalar(1.0))/log(scalar(90.0)/scalar(2.25));
        const scalar c_4 = c_3*log(scalar(2.25));
        scalar dKsPlusdYPlus = roughnessHeight/y;
        dKsPlusdYPlus *= roughnessFactor;
        do
        {
            yPlusLast = yp;
            const scalar KsPlus = yp*dKsPlusdYPlus;
            scalar G = scalar(0);
            scalar yPlusGPrime = scalar(0);
            if (KsPlus >= scalar(90.0))
            {
                const scalar t_1 = scalar(1) + roughnessConstant*KsPlus;
                G = log(t_1);
                yPlusGPrime = roughnessConstant*KsPlus/t_1;
            }
            else if (KsPlus > scalar(2.25))
            {
                const scalar t_1 = c_1*KsPlus - c_2;
                const scalar t_2 = c_3*log(KsPlus) - c_4;
                const scalar sint_2 = sin(t_2);
                const scalar logt_1 = log(t_1);
                G = logt_1*sint_2;
                yPlusGPrime = (c_1*sint_2*KsPlus/t_1) + (c_3*logt_1*cos(t_2));
            }
            const scalar denom = scalar(1.0) + log(E*yp) - G - yPlusGPrime;
            if (fabs(denom) > vSmall)
            {
                yp = (kappaRe + yp*(scalar(1) - yPlusGPrime))/denom;
            }
        }
        while (fabs(ryPlusLam*(yp - yPlusLast)) > tolerance && ++iter < maxIter && yp > vSmall);
    }
    else
    {
        do
        {
            yPlusLast = yp;
            yp = (kappaRe + yp)/(scalar(1.0) + log(E*yp));
        }
        while (fabs(ryPlusLam*(yp - yPlusLast)) > tolerance && ++iter < maxIter);
    }
    const scalar yPlus = wfMax(scalar(0), yp);
    if (yPlusLam < yPlus)
    {
        const scalar Re = magUp*y/nuw + scalar(1e-150);
        return nuw*((yPlus*yPlus)/Re - scalar(1));
    }
    return scalar(0);
}

// atmNutWallFunction's calcNut for ONE face (atmNutWallFunctionFvPatchScalarField.C:88-109): Edash = (y + z0)/(z0 + z0Min),
// uStarU = magUp*kappa/log(max(Edash, 1 + SMALL)), uStarK = Cmu25*sqrt(k_cell), nut = max(uStarU*uStarK*y/max(magUp, SMALL)
// - nuw, 0). Cmu25 is pow025(Cmu) (:67), the patch's own Cmu and kappa (:67-68); SMALL is doubleScalar.H's 1e-15. No yPlusLam
// switch and no blending: calcNut consults neither.
BRAE_HD inline scalar atmNutWallValue(
    scalar magUp,
    scalar kNearWall,
    scalar y,
    scalar nuw,
    scalar z0,
    scalar z0Min,
    scalar Cmu25,
    scalar kappa)
{
    const scalar small = scalar(1e-15);
    const scalar Edash = (y + z0)/(z0 + z0Min);
    const scalar uStarU = magUp*kappa/log(wfMax(Edash, scalar(1) + small));
    const scalar uStarK = Cmu25*sqrt(kNearWall);
    const scalar tauw = uStarU*uStarK;
    return wfMax(tauw*y/(wfMax(magUp, small)) - nuw, scalar(0.0));
}

// atmNutUWallFunction's calcNut for ONE face (atmNutUWallFunctionFvPatchScalarField.C:57-96): magUpn the tangential part of
// U_cell - U_wall, |Up - (Up & nf) nf| (:57-59), Edash = (y + z0)/(z0 + 1e-4), uStar = magUpn*kappa/log(max(Edash,
// 1 + 1e-4)), nut = uStar^2/max(magUpn, 1e-6)*y - nuw, and max(nut, 0) under boundNut (:93-96).
BRAE_HD inline scalar atmNutUWallValue(
    scalar magUpn,
    scalar y,
    scalar nuw,
    scalar z0,
    scalar kappa,
    bool   boundNut)
{
    const scalar Edash = (y + z0)/(z0 + scalar(1e-4));
    const scalar uStar = magUpn*kappa/log(wfMax(Edash, scalar(1.0 + 1e-4)));
    const scalar nutw = (uStar*uStar)/wfMax(magUpn, scalar(1e-6))*y - nuw;
    if (boundNut)
    {
        return wfMax(nutw, scalar(0));
    }
    return nutw;
}

// atmNutkWallFunction (OpenFOAM atmosphericModels): atmospheric ROUGH-wall nut using surface roughness length z0.
// Same k-based friction velocity as nutk (yPlus = Cmu^0.25*sqrt(k)*y/nu) but the log uses the roughness blend
// Edash = (y+z0)/z0 instead of the smooth-wall E*yPlus, and there is no viscous-sublayer cut-off:
//   nut = nu*(yPlus*kappa/log(max(Edash, 1+1e-4)) - 1);  boundNut -> max(nut, 0)  (OF atmNutkWallFunction.C).
BRAE_HD inline scalar atmNutkWallFunctionValue(scalar yPlus, scalar y, scalar z0, scalar nu, scalar kappa, bool boundNut)
{
    // no floor on z0: OpenFOAM's has none (.C:96), and its z0 of 0 makes Edash infinite and the wall nut -nu
    const scalar Edash = (y + z0) / z0;
    const scalar nutw  = nu * (yPlus * kappa / log(fmax(Edash, scalar(1.0 + 1e-4))) - scalar(1.0));
    return boundNut ? fmax(nutw, scalar(0.0)) : nutw;
}
// atmNutkWallFunction on the k-based path's walls: whether the walls carry it (the nut patch TYPE), and the dictionary's z0
// and boundNut (atmNutkWallFunctionFvPatchScalarField.C:150-161). The law is selected by the type, not by z0 > 0: OpenFOAM
// reads a z0 within 1e-300 of zero as 0 (Scalar.C:104-109) and runs the law on it, Edash infinite and the wall nut -nu.
// On the bc_rows atmNutkWallFunction arm nut_walls_unbounded (z0 uniform 1e-300, OpenFOAM's 0) a selection by z0 > 0 runs
// nutkWallFunction's smooth law. CONTROL BRAE_CONTROL_ATM_SELECT_BY_Z0=1 (selectNutWall): by z0 > 0, as before
struct AtmNutkWall
{
    bool   on = false;
    scalar z0 = 0;
    bool   boundNut = false;
    // each boundary face's z0 on the device, where the driver hands them (a nonuniform list, a table of time): the boundary
    // nut kernel reads z0Bnd[face] in place of z0. Null: z0 on every face
    const scalar* z0Bnd = nullptr;
};

// Wall nut for the k-based family: atmNutkWallFunction (rough) on the walls that carry it, else nutkWallFunction (smooth
// log law)
BRAE_HD inline scalar kBasedWallNut(scalar yPlus, scalar y, AtmNutkWall atm, scalar nu, scalar yplLam, scalar kappa, scalar E)
{
    return atm.on ? atmNutkWallFunctionValue(yPlus, y, atm.z0, nu, kappa, atm.boundNut)
                  : nutkWallFunctionValue(yPlus, nu, yplLam, kappa, E);
}

// Velocity-based wall nut, SINGLE source of truth shared by the momentum wall kernels (spaldingNutKernel/
// blendedNutKernel) AND the near-wall production G0, so the wall shear and the k-production use the SAME nutw
// (exactly as OpenFOAM). magUp = |U_cell - U_wall|, magGradU = |snGrad U| = magUp*deltaCoeffs; nutSeed warm-starts
// the iteration (pass 0 for a cold start). BRAE_HD: identical on host + device.
//
// nutUSpaldingWallFunction, one face, OpenFOAM's calcUTau (nutUSpaldingWallFunctionFvPatchScalarField.C:105-180): Newton on
// Spalding's law from ut = sqrt((nutSeed + nu)*magGradU), nutSeed the patch's own nut as it stands (`nutw = *this`), while ut stays
// above ROOTVSMALL, a step moves uTau by more than `tolerance` of itself, and fewer than `iters` steps were taken. err is the last
// step's relative change (0 when the seed is not above ROOTVSMALL, as calcUTau leaves it). Expression for expression OpenFOAM's,
// sqr(kUu) taken first; ROOTVSMALL is doubleScalar.H's 1e-150
BRAE_HD inline scalar spaldingUTau(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed,
                                   scalar tolerance, int iters, scalar& err)
{
    const scalar rootVSmall = scalar(1e-150);
    err = scalar(0);
    scalar ut = sqrt((nutSeed + nu)*magGradU);
    if (!(rootVSmall < ut)) return scalar(0);
    int iter = 0;
    do
    {
        const scalar kUu = fmin(kappa*magUp/ut, scalar(50));
        const scalar fkUu = exp(kUu) - scalar(1) - kUu*(scalar(1) + scalar(0.5)*kUu);
        const scalar f = -ut*y/nu + magUp/ut + scalar(1.0)/E*(fkUu - scalar(1.0)/scalar(6.0)*kUu*(kUu*kUu));
        const scalar df = y/nu + magUp/(ut*ut) + scalar(1.0)/E*kUu*fkUu/ut;
        const scalar uTauNew = ut + f/df;
        err = fabs((ut - uTauNew)/ut);
        ut = uTauNew;
    }
    while (ut > rootVSmall && err > tolerance && ++iter < iters);
    return fmax(scalar(0), ut);
}

// nutUSpaldingWallFunction::calcNut, one face (nutUSpaldingWallFunctionFvPatchScalarField.C:52-90): nutw = max(0, uTau^2/(magGradU +
// ROOTVSMALL) - nu) with the patch's own `tolerance` and `maxIter` (OpenFOAM's defaults 0.01 and 10, .C:256-257), and, when the
// tolerance is not 0.01, the face KEEPS its seed if one step from it already moves uTau by less than the tolerance (.C:69-90).
// magUp = |U_cell - U_wall|, magGradU = |snGrad U|. SINGLE source of the law for the momentum wall kernels (spaldingNutKernel) and
// the host closure. brae stopped every Newton at 0.01 and 10 whatever the patch said, and had no keep branch: the official
// occDrivAerStaticMesh sets `tolerance 1e-9` on every car wall (brief 2026-11-11 #18, the execution audit). BRAE_HD: identical on
// host and device
BRAE_HD inline scalar spaldingNutValue(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed,
                                       scalar tolerance, int maxIter)
{
    scalar err = scalar(0);
    const scalar uTau = spaldingUTau(magUp, magGradU, y, nu, kappa, E, nutSeed, tolerance, maxIter, err);
    scalar nutw = fmax(scalar(0), uTau*uTau/(magGradU + scalar(1e-150)) - nu);
    if (tolerance != scalar(0.01))
    {
        scalar err1 = scalar(0);
        spaldingUTau(magUp, magGradU, y, nu, kappa, E, nutSeed, tolerance, 1, err1);
        if (err1 < tolerance) nutw = nutSeed;
    }
    return nutw;
}
// nutUWallFunction (OF nutUWallFunctionFvPatchScalarField, STEPWISE blender -- the default set by
// wallFunctionBlenders(dict, blenderType::STEPWISE, 4)).
//
// yPlus comes from a fixed-point iteration on the log law rather than a Newton solve for uTau:
//     kappaRe = kappa*magUp*y/nuw
//     yp <- (kappaRe + yp)/(1 + log(E*yp))     seeded at yPlusLam, tol 0.01/yPlusLam, at most 10 passes
// then
//     nutVis = nuw
//     nutLog = nuw*yPlus*kappa/log(max(E*yPlus, 1 + 1e-4))
//     nutw   = (yPlus > yPlusLam ? nutLog : nutVis) - nutVis
// The trailing subtraction is OF's `nutw -= nutVis`, so the viscous branch returns exactly 0 and the log
// branch returns the TURBULENT part only.
// yPlusLam: the fixed point of yPlusLam = log(E*yPlusLam)/kappa (OF wallFunctionCoefficients). One
// definition, shared by the nut wall functions and epsilonWallFunction's lowReCorrection branch.
scalar yPlusLam(scalar kappa, scalar E);

BRAE_HD inline scalar nutUWallValue(scalar magUp, scalar y, scalar nu, scalar kappa, scalar E, scalar yPlusLam)
{
    if (!(magUp > scalar(0)) || !(y > scalar(0)) || !(nu > scalar(0))) return scalar(0);
    const scalar kappaRe = kappa * magUp * y / nu;
    scalar yp = yPlusLam;
    const scalar ryPlusLam = scalar(1) / yPlusLam;
    for (int it = 0; it < 10; ++it)
    {
        const scalar last = yp;
        yp = (kappaRe + yp) / (scalar(1) + log(fmax(E * yp, scalar(1e-300))));
        if (fabs(ryPlusLam * (yp - last)) <= scalar(0.01)) break;
    }
    const scalar yPlus = fmax(scalar(0), yp);
    if (yPlus <= yPlusLam) return scalar(0);                       // viscous branch: nutVis - nutVis
    const scalar nutLog = nu * yPlus * kappa / log(fmax(E * yPlus, scalar(1) + scalar(1e-4)));
    return fmax(scalar(0), nutLog - nu);
}

// nutUWallFunction's wall nut under the patch's blender: stepwise (or the default, kind -1) is nutUWallValue, as before;
// any other blends the face's calcYPlus value (nutUWallFunctionFvPatchScalarField.C:57-58, :62-157)
BRAE_HD inline scalar nutUWallBlendedValue(
    WallBlender blend,
    scalar      magUp,
    scalar      y,
    scalar      nu,
    scalar      kappa,
    scalar      E,
    scalar      yPlusLam)
{
    if (blend.kind <= static_cast<int>(WallBlend::Stepwise))
    {
        return nutUWallValue(magUp, y, nu, kappa, E, yPlusLam);
    }
    return nutBlendedWallValue(blend.kind, blend.n, nutUYPlus(magUp, y, nu, kappa, E, yPlusLam), nu, kappa, E);
}

// nutkWallFunction's wall nut under the patch's blender, from the face's k-based y+ (nutkWallFunctionFvPatchScalarField.C:
// 68-71): stepwise (or the default) is nutkWallFunctionValue, as before
BRAE_HD inline scalar nutkWallBlendedValue(
    WallBlender blend,
    scalar      yPlus,
    scalar      nu,
    scalar      yplLam,
    scalar      kappa,
    scalar      E)
{
    if (blend.kind <= static_cast<int>(WallBlend::Stepwise))
    {
        return nutkWallFunctionValue(yPlus, nu, yplLam, kappa, E);
    }
    return nutBlendedWallValue(blend.kind, blend.n, yPlus, nu, kappa, E);
}

// nutUBlendedWallFunction: binomial n=4 blend of viscous/log velocity scales (OF, 10 iters, tol 1e-3, under-relaxed).
BRAE_HD inline scalar blendedNutValue(scalar magUp, scalar magGradU, scalar y, scalar nu, scalar kappa, scalar E, scalar nutSeed)
{
    scalar ut = sqrt((nutSeed + nu) * magGradU);   // warm seed
    if (ut > scalar(1e-300) && magGradU > scalar(1e-300) && magUp > scalar(1e-300))
    {
        scalar err = scalar(1e30);
        for (int it = 0; it < 10 && err > scalar(1e-3); ++it)
        {
            const scalar yPlus   = fmax(y * ut / nu, scalar(1e-300));
            const scalar uTauVis = magUp / yPlus;
            const scalar uTauLog = kappa * magUp / log(fmax(E * yPlus, scalar(1.0 + 1e-4)));
            const scalar v2 = uTauVis * uTauVis, l2 = uTauLog * uTauLog;
            const scalar utNew = sqrt(sqrt(v2*v2 + l2*l2));   // (uTauVis^4 + uTauLog^4)^(1/4)
            err = fabs(ut - utNew) / (ut + scalar(1e-300));
            ut  = scalar(0.5) * (ut + utNew);
        }
    }
    const scalar uTau = fmax(scalar(0.0), ut);
    return fmax(scalar(0.0), uTau*uTau / (magGradU + scalar(1e-300)) - nu);
}

// Shared near-wall production for the kEpsilon and kOmegaSST wall functions: compute nutw + |grad(U)|_wall and
// RETURN this face's turbulence-production contribution. The term is IDENTICAL for both models (this enforces
// that by construction, the komega wall kernel used to carry a hand-copy); each caller then adds only its
// distinct eps0 / omega0 term.
//
// It used to atomicAdd straight into G0[c]. It returns instead, so the caller -- which now owns a whole cell
// and iterates that cell's wall faces in a fixed order -- accumulates in a register and writes once. Same
// arithmetic, no atomics, and the result no longer depends on face scheduling order.
// nutWall: 0 = nutkWallFunction (k-based), 1 = nutUSpalding, 2 = nutUBlended (velocity-based),
// 3 = nutUWallFunction, 4 = nutLowRe (exactly zero) -- MUST match the
// momentum wall-shear choice (ctl.nutWall) so the near-wall production uses the same nutw OpenFOAM does.
__device__ inline scalar wallProductionG0(
    int c,
    int wf,
    scalar y,
    scalar dc,
    scalar kc,
    scalar invNwC,
    const scalar* wux,
    const scalar* wuy,
    const scalar* wuz,
    const scalar* Ux,
    const scalar* Uy,
    const scalar* Uz,
    scalar nu,
    scalar yplLam,
    scalar Cmu25,
    scalar kappa,
    scalar E,
    AtmNutkWall atm,     // on -> atmNutkWallFunction (rough) for the k-based path; off -> nutkWallFunction (smooth)
    int nutWall)
{
    const scalar dux = (wux[wf]-Ux[c])*dc, duy = (wuy[wf]-Uy[c])*dc, duz = (wuz[wf]-Uz[c])*dc;
    const scalar magG = sqrt(dux*dux + duy*duy + duz*duz);   // |snGrad U| = magGradU
    scalar nutw;
    if (nutWall == 4)                                        // nutLowReWallFunction: calcNut() is Zero,
        nutw = scalar(0.0);                                  // unconditionally (OF .C:38-42)
    else if (nutWall == 0)                                   // k-based: nutk (smooth) or atmNutk (rough, atm.on)
        nutw = kBasedWallNut(yPlusWall(Cmu25, y, kc, nu), y, atm, nu, yplLam, kappa, E);
    else if (nutWall == 3)                                   // nutUWallFunction (log-law yPlus, stepwise)
    {
        const scalar magUp = magG / fmax(dc, scalar(1e-300));
        nutw = nutUWallValue(magUp, y, nu, kappa, E, yplLam);
    }
    else                                                     // velocity-based: magUp = |U_cell - U_wall| = magG/dc
    {
        const scalar magUp = magG / fmax(dc, scalar(1e-300));
        // OPEN (brief 2026-11-11 #18, defect D2): omegaWallFunction and epsilonWallFunction read the STORED wall nut here
        // (turbModel.nut(patchi)); this recompute from a zero seed is the public legacy closure's own, so it takes OpenFOAM's
        // default controls, not the patch's. Callers that pass the stored nut (nutwStored) never reach it
        nutw = (nutWall == 1) ? spaldingNutValue(magUp, magG, y, nu, kappa, E, scalar(0.0), scalar(0.01), 10)
                              : blendedNutValue (magUp, magG, y, nu, kappa, E, scalar(0.0));
    }
    return invNwC * (nutw + nu) * magG * Cmu25 * sqrt(kc) / (kappa * y);
}

std::vector<scalar> nutkWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    scalar nu,
    scalar Cmu = 0.09,
    scalar kappa = 0.41,
    scalar E = 9.8,
    WallBlender blend = {});   // the patch's blender (nutkWallBlendedValue); kind -1, the default, stepwise

// PER-FACE nu. The incompressible lineage has one kinematic viscosity for the whole domain; the
// compressible one has mu(T)/rho, which differs face by face along a wall with a temperature gradient --
// and nutkWallFunction is written in terms of nu_w, the value AT the face, not a case constant. An
// overload rather than a changed signature so every existing caller keeps the scalar it already passes.
std::vector<scalar> nutkWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    const std::vector<scalar>& nuFace,
    scalar Cmu = 0.09,
    scalar kappa = 0.41,
    scalar E = 9.8,
    WallBlender blend = {});

// nutkRoughWallFunction::calcNut (nutkRoughWallFunctionFvPatchScalarField.C:58-127), HOST. NOT nutk with a
// modified E: it has no yPlusLam branch, it keeps the log law's `- 1` (the turbulent part only), and it is
// clamped to [0.5*L, 2*L] with L = max(the patch's PREVIOUS value, nuw) -- so it carries history, and the
// first call (validate) reads the case file's `value`. Every expression in OpenFOAM's order, which is not
// nutk's: yPlus is (uStar*y)/nuw with uStar = Cmu25*sqrt(k), where yPlusWall is ((Cmu25*y)*sqrt(k))/nu, and
// Cmu25 is pow025 = sqrt(sqrt(Cmu)) (Scalar.H:368-371). Ks and Cs are the patch's per-face fields.
std::vector<scalar> nutkRoughWallFunction(
    const FvPatch& wall,
    const std::vector<scalar>& y,
    const std::vector<scalar>& kInternal,
    const std::vector<scalar>& nuFace,
    const std::vector<scalar>& nutPrev,
    const std::vector<scalar>& Ks,
    const std::vector<scalar>& Cs,
    scalar Cmu,
    scalar kappa,
    scalar E);

// One NutURough / AtmNut / AtmNutU face's law and what it reads: the patch's wall coefficients (Cmu25 = pow025(Cmu), kappa,
// E, yPlusLam, wallFunctionCoefficients.C:73-79) and its own dictionary entries (NutWallLawSpec, fv_patch_field.cuh). Plain
// data, so a driver hands it to a kernel by value (one case-wide law) or as one entry per boundary face.
struct NutWallLawCase
{
    int    kind = static_cast<int>(NutWall::NutURough);
    scalar Cmu25 = scalar(0.5477225575051661);
    scalar kappa = scalar(0.41);
    scalar E = scalar(9.8);
    scalar yPlusLam = scalar(11.53);
    scalar roughnessHeight = 0;
    scalar roughnessConstant = 0;
    scalar roughnessFactor = 0;
    int    maxIter = 10;
    scalar tolerance = scalar(1.0e-4);
    scalar z0 = 0;
    scalar z0Min = scalar(1.0e-15);
    int    boundNut = 1;
    // nutUBlendedWallFunction's exponent (nutUBlendedWallFunctionFvPatchScalarField.C:173, 4 by default)
    scalar blendN = scalar(4);
    // nutUWallFunction's sublayer blender and its binomial exponent (wallFunctionBlenders; kind -1, its default, stepwise)
    int    wallBlend = -1;
    scalar wallBlendN = scalar(4);
};

// Face i's law on a nut patch field that carries one (nutWallLaw() not null): its wall coefficients and its entries.
// Cmu25 is pow025, sqrt(sqrt(Cmu)) (Scalar.H:368-371).
template <typename NutPatchField>
inline NutWallLawCase nutWallLawCaseOf(
    const NutPatchField& pf,
    std::size_t          i)
{
    const auto* spec = pf.nutWallLaw();
    const auto& co = pf.wallCoeffs();
    NutWallLawCase law;
    law.kind = spec->kind;
    law.Cmu25 = std::sqrt(std::sqrt(co.Cmu));
    law.kappa = co.kappa;
    law.E = co.E;
    law.yPlusLam = co.yPlusLam();
    law.roughnessHeight = spec->roughnessHeight;
    law.roughnessConstant = spec->roughnessConstant;
    law.roughnessFactor = spec->roughnessFactor;
    law.maxIter = static_cast<int>(spec->maxIter);
    law.tolerance = spec->tolerance;
    law.z0 = (i < spec->z0.size()) ? spec->z0[i] : scalar(0);
    law.z0Min = spec->z0Min;
    law.boundNut = spec->boundNut ? 1 : 0;
    law.blendN = spec->blendN;
    law.wallBlend = co.blend;
    law.wallBlendN = co.blendN;
    return law;
}

// The wall nut of such a face (or of a nutUWallFunction / nutLowReWallFunction one) from Up = U_cell - U_wall, the face's unit normal (atmNutU's tangential part), k in the
// face's cell (atmNut) and the face's y and nu_w
BRAE_HD inline scalar nutWallLawValue(
    const NutWallLawCase& law,
    scalar upx,
    scalar upy,
    scalar upz,
    scalar nx,
    scalar ny,
    scalar nz,
    scalar kCell,
    scalar y,
    scalar nuw)
{
    if (law.kind == static_cast<int>(NutWall::AtmNutU))
    {
        const scalar un = upx*nx + upy*ny + upz*nz;
        const scalar tx = upx - un*nx;
        const scalar ty = upy - un*ny;
        const scalar tz = upz - un*nz;
        return atmNutUWallValue(sqrt(tx*tx + ty*ty + tz*tz), y, nuw, law.z0, law.kappa, law.boundNut != 0);
    }
    if (law.kind == static_cast<int>(NutWall::LowRe))
    {
        // nutLowReWallFunction's calcNut is Zero (nutLowReWallFunctionFvPatchScalarField.C:38-42)
        return scalar(0);
    }
    const scalar magUp = sqrt(upx*upx + upy*upy + upz*upz);
    if (law.kind == static_cast<int>(NutWall::NutU))
    {
        WallBlender blend;
        blend.kind = law.wallBlend;
        blend.n = law.wallBlendN;
        return nutUWallBlendedValue(blend, magUp, y, nuw, law.kappa, law.E, law.yPlusLam);
    }
    if (law.kind == static_cast<int>(NutWall::AtmNut))
    {
        return atmNutWallValue(magUp, kCell, y, nuw, law.z0, law.z0Min, law.Cmu25, law.kappa);
    }
    return nutURoughWallValue(magUp,
                              y,
                              nuw,
                              law.kappa,
                              law.E,
                              law.yPlusLam,
                              law.roughnessHeight,
                              law.roughnessConstant,
                              law.roughnessFactor,
                              law.maxIter,
                              law.tolerance);
}

// nutUBlendedWallFunction, one face: calcUTau (nutUBlendedWallFunctionFvPatchScalarField.C:61-124) from ut =
// sqrt((nutSeed + nu_w)*magGradU), nutSeed the face's nut as calcNut is entered (`nutw = *this`, :95), while it is above
// ROOTVSMALL: at most 10 under-relaxed steps on the n-norm of the viscous and log friction velocities, stopping when one
// moves ut by no more than 1e-3 of itself; then calcNut (:36-61), max(0, sqr(uTau)/(magGradU + ROOTVSMALL) - nu_w). magUp is
// the TANGENTIAL part of U_cell - U_wall (:86-90). GREAT is doubleScalar.H's 1e15, ROOTVSMALL its 1e-150
BRAE_HD inline scalar nutUBlendedWallValue(
    scalar magUp,
    scalar magGradU,
    scalar y,
    scalar nuw,
    scalar kappa,
    scalar E,
    scalar n,
    scalar nutSeed)
{
    const scalar rootVSmall = scalar(1e-150);
    scalar ut = sqrt((nutSeed + nuw)*magGradU);
    if (fabs(ut) > rootVSmall)
    {
        scalar error = scalar(1e15);
        int iter = 0;
        while (iter++ < 10 && error > scalar(0.001))
        {
            const scalar yPlus = y*ut/nuw;
            const scalar uTauVis = magUp/yPlus;
            const scalar uTauLog = kappa*magUp/log(wfMax(E*yPlus, scalar(1) + scalar(1e-4)));
            const scalar utNew = pow(pow(uTauVis, n) + pow(uTauLog, n), scalar(1.0)/n);
            error = fabs(ut - utNew)/(ut + rootVSmall);
            ut = scalar(0.5)*(ut + utNew);
        }
    }
    return wfMax(scalar(0), ut*ut/(magGradU + rootVSmall) - nuw);
}

// The wall nut of a nutUSpaldingWallFunction or nutUBlendedWallFunction face, the two laws that start from the face's own
// nut (nutSeed, its value as calcNut is entered). Up = U_cell - U_wall; magGradU = mag(Uw.snGrad()), U's own patch
// snGrad, which on a fixedValue wall is deltaCoeffs*(U_wall - U_cell) (fvPatchField.C:219-223); n the face's unit normal.
// Spalding reads the whole |Up| (nutUSpaldingWallFunctionFvPatchScalarField.C:126) and its own maxIter and tolerance
// (:256-257); Blended the tangential part and its exponent
BRAE_HD inline scalar nutWallLawSeededValue(
    const NutWallLawCase& law,
    scalar upx,
    scalar upy,
    scalar upz,
    scalar nx,
    scalar ny,
    scalar nz,
    scalar magGradU,
    scalar y,
    scalar nuw,
    scalar nutSeed)
{
    if (law.kind == static_cast<int>(NutWall::Spalding))
    {
        return spaldingNutValue(sqrt(upx*upx + upy*upy + upz*upz),
                                magGradU,
                                y,
                                nuw,
                                law.kappa,
                                law.E,
                                nutSeed,
                                law.tolerance,
                                law.maxIter);
    }
    const scalar un = nx*upx + ny*upy + nz*upz;
    const scalar tx = upx - nx*un;
    const scalar ty = upy - ny*un;
    const scalar tz = upz - nz*un;
    return nutUBlendedWallValue(sqrt(tx*tx + ty*ty + tz*tz),
                                magGradU,
                                y,
                                nuw,
                                law.kappa,
                                law.E,
                                law.blendN,
                                nutSeed);
}

} // namespace brae
