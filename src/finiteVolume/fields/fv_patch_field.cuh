#pragma once
// brae::fvPatchField<T>, boundary-condition base + the core concrete types, mirroring
// OpenFOAM fvPatchField. evaluate() sets the boundary face VALUES from the internal field;
// snGrad() is the surface-normal gradient. Matrix-coupling coefficients (valueInternalCoeffs
// etc.) come with Phase 3 (assembly). Unsupported types throw, no silent fallback.
#include "cf_types.cuh"
#include "planar_interpolation.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field_mapper.cuh"
#include "wedge_patch.cuh"   // the axisymmetric constraint patch's rotation tensors
#include "foam_field_reader.cuh"
#include "cf_pstream.cuh"
#include "foam_dict.cuh"   // isCoupledInterfaceType
#include "patch_entry_lookup.cuh"   // findPatchDict: a patch's entry read again, as its field read takes it
#include "mapped_file_cpp.cuh"   // turbulentDigitalFilterInlet's mean and R
#include "turbulent_digital_filter_inlet_cpp.cuh"
#include "turbulent_dfsem_inlet_cpp.cuh"
#include "turbulent_inlet_cpp.cuh"
#include "mach_number_patch_fields.cuh"   // outletMachNumberPressure's and supersonicFreestream's entries
#include "nut_wall_function.cuh"          // UPlusTableCase: nutTabulatedWallFunction's table on its patch
#include <ctime>
#include <optional>
#include <limits>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace brae {

// OpenFOAM's wallFunctionCoefficients (wallFunctionCoefficients.C:60-79): Cmu, kappa, E and the yPlusLam
// they imply, read by EVERY wall-function patch field from ITS OWN dictionary entry -- nut's entry for
// the nut wall function, epsilon's entry for epsilonWallFunction, omega's for omegaWallFunction. A
// model-wide value is not what OpenFOAM runs: turbineSiting writes `kappa 0.4` on its terrain patches
// and 0.41 everywhere else. Item 16h-port. Defaults are OpenFOAM's when the entry writes none.
struct WallFunctionCoeffs
{
    scalar Cmu   = 0.09;
    scalar kappa = 0.41;
    scalar E     = 9.8;
    // omegaWallFunction's OWN beta1, read from the PATCH dictionary with its own default
    // (omegaWallFunctionFvPatchScalarField.C:404-409, `beta1_(dict.getOrDefault<scalar>("beta1", 0.075))`)
    // and used in omegaVis at :222. It is NOT the model's beta1: a case writing
    // `kOmegaSSTCoeffs { beta1 0.08; }` changes the EQUATION's blend and leaves the wall at 0.075, and
    // brae used the model's at the wall -- a silent substitution on any case that sets it.
    scalar beta1 = 0.075;
    // epsilonWallFunction's OWN `lowReCorrection`, read from the PATCH dictionary with its own
    // default (epsilonWallFunctionFvPatchScalarField.C:414,
    // `lowReCorrection_(dict.getOrDefault("lowReCorrection", false))`). It gates TWO things per face,
    // both on the patch's own flag: epsilon0 takes the VISCOUS branch where y+ < yPlusLam (:242), and
    // the wall production G0 is dropped ENTIRELY on such a face (:338, `!lowReCorrection_ ||
    // (yPlus > yPlusLam)`) rather than scaled.
    //
    // TRI-STATE, and deliberately: -1 means "this patch's flag was not filled, fall back to the
    // model-wide KEpsilonCoeffs::epsLowRe". Only the drivers that resolve it PER PATCH set 0 or 1;
    // the drivers that still collapse the switch to one flag for every wall leave it -1 and keep
    // exactly the answer they had. One field rather than a value plus a `set` bool, so the two
    // cannot disagree.
    signed char lowRe = -1;
    // the patch's sublayer blender and its binomial exponent (wallFunctionBlenders.C:58-83), resolved by the factory
    // (makePatchField) for the four conditions whose calculation reads it, each with its own default: a WallBlend code
    // (nut_wall_function.cuh). -1 on every other condition, and on a patch built outside the factory
    int    blend = -1;
    scalar blendN = -1;
    // wallFunctionCoefficients.C:40-52: ten fixed-point iterations of ypl = log(max(E ypl, 1))/kappa from 11.
    scalar yPlusLam() const
    {
        scalar ypl = 11.0;
        for (int i = 0; i < 10; ++i)
        {
            ypl = std::log(std::max(E * ypl, scalar(1))) / kappa;
        }
        return ypl;
    }
};

// fan (OF fanFvPatchField<scalar>, a uniformJump cyclic): a fan of zero thickness, its pressure rise read off the jump
// curve at every pressure assembly (fanFvPatchFields.C:45-161, calcFanJump, on the OWNER side only):
//     q = max(phi_p, 0)                                   (a mass flux is divided by rho first: not ported, refused)
//     velocity (default)   jump = jumpTable(q/magSf)                           per face
//     uniformVelocity      jump = jumpTable(sum((q/magSf)*magSf)/sum(magSf))   on every face
//     volumeFlowRate       jump = jumpTable(sum(q))                            on every face
//     nonDimensional       jump = FanNonDimensional's rise of jumpTable(FanNonDimensional's rate of sum(q)), every face
// then setJump (the other side reads its negative) and fixedJump's relax, off unless `relax` is set (refused).
// The jump starts at ZERO, whatever the file's `jump` says: fan's dictionary constructor hands needValue = false down to
// fixedJump (fanFvPatchField.C:63, uniformJumpFvPatchField.C:72), which then never reads `jump` and starts at Zero
// (fixedJumpFvPatchField.C:84-101).
//
// A fan's nonDimensional reading, shared by fan's mode nonDimensional (fanFvPatchFields.C:119-147) and fanPressure's
// nonDimensional (fanPressureFvPatchScalarField.C:184-212), unit VTP: rpm and dm Function1s of the time's output value
// (fanFvPatchField.C:111-115, fanPressureFvPatchScalarField.C:109-113); the flow rate made 120 Q over
// stabilise(pow3(pi dm) rpm, VSMALL) (Scalar.H:457-467), the curve read there, and its non-dimensional rise made
// pd pow4(pi) sqr(rpm dm)/1800. Each caller keeps its own order of operations: fanPressure divides 120 Q by the
// stabilised term (:192-197), fan multiplies Q by 120 over it (:129-137). CONTROL BRAE_CONTROL_FAN_NONDIMENSIONAL_
// UNSCALED=1: the curve read at Q and its value taken as the rise, rpm and dm left out, on fan and fanPressure alike
struct FanNonDimensional
{
    Function1 rpm;
    Function1 dm;

    static bool unscaled()
    {
        static const bool off = std::getenv("BRAE_CONTROL_FAN_NONDIMENSIONAL_UNSCALED") != nullptr;
        return off;
    }

    // stabilise(pow3(pi*meanDiam)*rpm, VSMALL), pow3(s) = s*sqr(s) (Scalar.H:344-347)
    static scalar stabilised(
        scalar rpm,
        scalar dm)
    {
        const scalar piDm = 3.14159265358979323846*dm;
        const scalar s = piDm*(piDm*piDm)*rpm;
        return s >= 0 ? s + planarInterp::ofVSMALL : s - planarInterp::ofVSMALL;   // doubleScalar.H VSMALL
    }

    // pd*pow4(pi)*sqr(rpm*dm)/1800, pow4(s) = sqr(sqr(s)) (Scalar.H:350-353); fan's sqr(meanDiam*rpm) is the same product
    static scalar rise(
        scalar pd,
        scalar rpm,
        scalar dm)
    {
        const scalar pi = 3.14159265358979323846;
        const scalar pi2 = pi*pi;
        const scalar rd = rpm*dm;
        return pd*(pi2*pi2)*(rd*rd)/1800.0;
    }
};

struct FanCurve
{
    enum class Mode { Velocity, UniformVelocity, VolFlowRate, NonDimensional };

    Function1           table;
    bool                hasTable = false;   // OpenFOAM reads `jumpTable` on the owner side only
    Mode                mode = Mode::Velocity;
    FanNonDimensional   nonDim;             // mode NonDimensional: rpm and dm (read on both sides)
    // the file's `jump`, which OpenFOAM does not read for a fan; kept for BRAE_CONTROL_FAN_FILE_JUMP alone
    std::vector<scalar> fileJump;
    // the entry names `rho thermo:rho`: the pair's rho_p is that field's (fanFvPatchFields.C:60-64 lookupPatchField
    // (rhoName_)), heRhoThermo's thermo:rho, not the solver's registered rho (DeviceSimpleSolver::formPairRhoThermo)
    bool                thermoRho = false;
    // the time rpm and dm are read at, db().time().timeOutputValue() (fanFvPatchFields.C:125-126): set by the driver
    // before each update (setPressureFamilyClock on a host-coupled pair, DeviceSimpleSolver::computeFanJump otherwise)
    scalar              time = 0;
    bool                timeSet = false;

    void setTime(scalar t)
    {
        time = t;
        timeSet = true;
    }

    std::vector<scalar> jump(
        const FvPatch& p,
        const std::vector<scalar>& phip) const
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (!hasTable)
        {
            throw std::runtime_error("brae: fan on patch '" + p.name + "' has no `jumpTable`, which OpenFOAM's uniformJump "
                                     "reads on the owner side.");
        }
        if (phip.size() < n)
        {
            throw std::runtime_error("brae: fan on patch '" + p.name + "' needs phi on every face of the patch; it was "
                                     "handed fewer.");
        }
        std::vector<scalar> q(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            q[i] = std::max(phip[i], scalar(0));
        }
        std::vector<scalar> out(n);
        // CONTROL BRAE_CONTROL_FAN_MODE_VELOCITY=1: every mode read as velocity, face by face (unit VTP)
        static const bool asVelocity = std::getenv("BRAE_CONTROL_FAN_MODE_VELOCITY") != nullptr;
        if (mode == Mode::Velocity || asVelocity)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                out[i] = table.value(q[i]/p.magSf[i]);
            }
        }
        else if (mode == Mode::UniformVelocity)
        {
            scalar area = 0;
            scalar sumUnA = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                area += p.magSf[i];
                sumUnA += (q[i]/p.magSf[i])*p.magSf[i];
            }
            const scalar v = table.value(sumUnA/area);
            std::fill(out.begin(), out.end(), v);
        }
        else if (mode == Mode::VolFlowRate)
        {
            scalar sumQ = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                sumQ += q[i];
            }
            const scalar v = table.value(sumQ);
            std::fill(out.begin(), out.end(), v);
        }
        else
        {
            if (!timeSet)
            {
                throw std::runtime_error("brae: fan on patch '" + p.name + "' in mode nonDimensional was updated before "
                                         "the driver gave it the step's time, which rpm and dm are read at.");
            }
            scalar sumQ = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                sumQ += q[i];
            }
            const scalar rpm = nonDim.rpm.value(time);
            const scalar dm = nonDim.dm.value(time);
            const bool unscaled = FanNonDimensional::unscaled();
            if (!unscaled)
            {
                sumQ *= (120.0/FanNonDimensional::stabilised(rpm, dm));
            }
            const scalar pdNonDim = table.value(sumQ);
            const scalar v = unscaled ? pdNonDim : FanNonDimensional::rise(pdNonDim, rpm, dm);
            std::fill(out.begin(), out.end(), v);
        }
        return out;
    }
};

// The other jump cyclics on p, carried by a driver that does not couple its host patches (DeviceSimpleSolver's: simpleFoam,
// pimpleFoam and rhoSimpleFoam) through a placeholder patch (JumpPlaceholderPatchField), as a fan's FanCurve is:
//   Fixed    fixedJump (fixedJumpFvPatchField.C:67-100): the owner's `jump`, read MUST_READ, and held. It is the jump
//            from the field's construction, so the first momentum predictor's grad(p) reads it
//   Uniform  uniformJump (uniformJumpFvPatchField.C:59-125): ZERO from construction (its dictionary constructor hands
//            needValue = false to fixedJump, which then reads no `jump`), and jumpTable(t) at every updateCoeffs: the
//            pressure assembly's fvMatrix constructor (fvMatrix.C:396)
//   Porous   porousBafflePressure (porousBafflePressureFvPatchField.C:52-197): zero from construction (the same
//            needValue = false, :60), and at every updateCoeffs
//                Un = phi_p/magSf (divided by rho_p under a mass flux), gAverage(Un) on every face under uniformJump
//                jump = -sign(Un)*(D*nu_p + I*0.5*|Un|)*|Un|*length, times rho_p on a pressure in Pa
// Only the OWNER reads its entries (fixedJumpFvPatchField.C:83-91, uniformJumpFvPatchField.C:73-76); the other side's
// jump is the owner's negated (jumpCyclicFvPatchField.C:104-108). The driver knows which side is the owner, the factory
// does not, so each side carries what its own entry gave and the driver checks the owner's.
struct JumpCyclicSpec
{
    enum class Kind { Fixed, Uniform, Porous };

    Kind                kind = Kind::Fixed;
    // Fixed: the file's `jump`, one value per face (empty when the entry has none)
    std::vector<scalar> fileJump;
    bool                hasJump = false;
    // Uniform: jumpTable, a Function1 of time
    Function1           table;
    bool                hasTable = false;
    // Porous: D and I (constant Function1s), length and uniformJump
    scalar              D = 0;
    scalar              I = 0;
    scalar              length = 0;
    bool                uniformJump = false;
    // fixedJumpAMI or uniformJumpAMI (Fixed or Uniform): the same jump over a cyclicAMI pair (jumpCyclicAMIFvPatchField)
    bool                ami = false;

    const char* typeName() const
    {
        if (ami)
        {
            return kind == Kind::Fixed ? "fixedJumpAMI" : "uniformJumpAMI";
        }
        return kind == Kind::Fixed ? "fixedJump" : kind == Kind::Uniform ? "uniformJump" : "porousBafflePressure";
    }
};

// porousBafflePressure's jump on the OWNER side (porousBafflePressureFvPatchField.C:130-182), the one law of the drivers
// that carry it on the device (DeviceSimpleSolver's pair on p, rhoCentralFoam's on T):
//     Un   = phi_p/magSf, divided by rho_p under a mass flux (:137-144); gAverage(Un), the plain mean of the faces'
//            values, on every face under uniformJump (:146-149)
//     jump = -sign(Un)*(D*nu_p + I*0.5*|Un|)*|Un|*length (:165-172), sign() OpenFOAM's: +1 at zero
//     jump *= rho_p on a field with the dimensions of pressure (:174-180); a kinematic p and T are not
// nup is turbModel.nu(patchi), the LAMINAR nu on the patch: mu_p/rho_p under a compressible closure
// (CompressibleTurbulenceModel.H:127-131). rhop is rho's patch value, read when massFlux or onPressure is set.
inline std::vector<scalar> porousBafflePressureJump(
    const JumpCyclicSpec& spec,
    const FvPatch& p,
    const std::vector<scalar>& phip,
    const std::vector<scalar>& rhop,
    const std::vector<scalar>& nup,
    bool massFlux,
    bool onPressure)
{
    const std::size_t n = static_cast<std::size_t>(p.size);
    if (phip.size() < n || nup.size() < n || ((massFlux || onPressure) && rhop.size() < n))
    {
        throw std::runtime_error("brae: porousBafflePressure on patch '" + p.name + "' needs phi, the laminar nu and "
                                 "(under a mass flux or on a pressure) rho on every face of the patch; it was handed "
                                 "fewer.");
    }
    std::vector<scalar> Un(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        Un[i] = phip[i]/p.magSf[i];
        if (massFlux)
        {
            Un[i] /= rhop[i];
        }
    }
    // CONTROL BRAE_CONTROL_POROUS_JUMP_PER_FACE=1: uniformJump left out, each face's jump from its own Un (unit VTP's
    // fail-proof, carried here when the drivers' own loops moved into this shared law)
    static const bool perFace = std::getenv("BRAE_CONTROL_POROUS_JUMP_PER_FACE") != nullptr;
    if (spec.uniformJump && n > 0 && !perFace)
    {
        scalar sum = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            sum += Un[i];
        }
        std::fill(Un.begin(), Un.end(), sum/static_cast<scalar>(n));
    }
    std::vector<scalar> J(n, scalar(0));
    for (std::size_t i = 0; i < n; ++i)
    {
        const scalar magUn = std::fabs(Un[i]);
        const scalar sgn = (Un[i] >= scalar(0)) ? scalar(1) : scalar(-1);
        J[i] = -sgn*(spec.D*nup[i] + spec.I*scalar(0.5)*magUn)*magUn*spec.length;
        if (onPressure)
        {
            J[i] *= rhop[i];
        }
    }
    return J;
}

// swirlFanVelocity (swirlFanVelocityFvPatchField, a fixedJump<vector> on U): the entries its constructor reads
// (swirlFanVelocityFvPatchField.C:144-176) and fixedJump's `jump` (fixedJumpFvPatchField.C:83-88). Its jump is formed
// on the owner side at every updateCoeffs (:242-250, calcFanJump :37-119):
//     deltaP    = |p_own - p_nbr|, the two sides' stored patch values of the field named `p` (divided by rho's under a
//                 mass flux)
//     axisHat   = gSum(nf*magSf)/gSum(magSf)
//     tanDir    = axisHat ^ (Cf - origin), divided by (|.| + SMALL)
//     magTangU  = deltaP/stabilise(fanEff*rEff*rpmToRads(rpm(t)), VSMALL), or per face with rEff the face's own radius
//                 between rInner and rOuter under useRealRadius (0 outside)
//     jump      = magTangU*tanDir
// Each side carries what its own entry gave; the driver checks the owner's (rpm and jump are read on the owner only).
struct SwirlFanSpec
{
    std::string         pName = "p";
    std::string         phiName = "phi";
    std::string         rhoName = "rho";
    vector              origin{0, 0, 0};
    bool                hasOrigin = false;
    Function1           rpm;
    bool                hasRpm = false;
    scalar              fanEff = 1;
    scalar              rEff = 0;
    scalar              rInner = 0;
    scalar              rOuter = 0;
    bool                useRealRadius = false;
    // the file's `jump`, one value per face (empty when the entry has none)
    std::vector<vector> fileJump;
    bool                hasJump = false;
};

// The owner side's entries swirlFanVelocityFvPatchField::write writes after fixedJump's (swirlFanVelocityFvPatchField.C:
// 253-282): phi, p and rho where they differ from their defaults, origin, rpm (Function1::writeData: `rpm constant <v>;`, or
// the inline table or polynomial), fanEff where it is not 1, and rInner and rOuter under useRealRadius (where not 0), else
// rEff (where not 0). Keywords padded to OpenFOAM's 16-column entry; numbers at `precision` digits.
inline std::string swirlFanWriteTail(
    const SwirlFanSpec& s,
    int precision)
{
    std::ostringstream os;
    os << std::setprecision(precision);
    const auto key = [&](const std::string& k)
    {
        std::string w = "        " + k;
        if (w.size() < 24)
        {
            w.resize(24, ' ');
        }
        else
        {
            w += ' ';
        }
        os << w;
    };
    if (s.phiName != "phi")
    {
        key("phi");
        os << s.phiName << ";\n";
    }
    if (s.pName != "p")
    {
        key("p");
        os << s.pName << ";\n";
    }
    if (s.rhoName != "rho")
    {
        key("rho");
        os << s.rhoName << ";\n";
    }
    key("origin");
    os << "(" << s.origin.x << " " << s.origin.y << " " << s.origin.z << ");\n";
    if (s.hasRpm && s.rpm.generalForm())
    {
        // a form the shared parser read: written as Function1::writeData writes it (Function1Of::write)
        s.rpm.generalForm()->write(os, "rpm", "        ", [](std::ostream& o, scalar v) { o << v; });
    }
    else if (s.hasRpm)
    {
        const Function1& f = s.rpm;
        if (f.isPolynomial() || f.entries().size() > 1)
        {
            const auto& pts = f.isPolynomial() ? f.polynomialCoeffs() : f.entries();
            key("rpm");
            os << (f.isPolynomial() ? "polynomial" : "table") << "\n        " << pts.size() << "(";
            for (std::size_t i = 0; i < pts.size(); ++i)
            {
                os << (i ? " (" : "(") << pts[i].first << " " << pts[i].second << ")";
            }
            os << ");\n";
        }
        else
        {
            key("rpm");
            os << "constant " << f.value(0) << ";\n";
        }
    }
    if (s.fanEff != 1)
    {
        key("fanEff");
        os << s.fanEff << ";\n";
    }
    if (s.useRealRadius)
    {
        key("useRealRadius");
        os << "true;\n";
        if (s.rInner != 0)
        {
            key("rInner");
            os << s.rInner << ";\n";
        }
        if (s.rOuter != 0)
        {
            key("rOuter");
            os << s.rOuter << ";\n";
        }
    }
    else if (s.rEff != 0)
    {
        key("rEff");
        os << s.rEff << ";\n";
    }
    return os.str();
}

// calcFanJump's geometry on the OWNER patch (swirlFanVelocityFvPatchField.C:60-69): axisHat = gSum(nf*magSf)/gSum(magSf),
// tanDir = axisHat ^ (Cf - origin) over (|.| + SMALL), SMALL = 1e-15 (doubleScalar.H), in face order; and the radius
// |Cf - origin| that useRealRadius reads (:76-78)
inline void swirlFanGeometry(
    const SwirlFanSpec& s,
    const FvPatch& q,
    std::vector<vector>& tanDir,
    std::vector<scalar>& rMag)
{
    vector sumN{0, 0, 0};
    scalar sumA = 0;
    for (label i = 0; i < q.size; ++i)
    {
        sumN += q.nf[static_cast<std::size_t>(i)]*q.magSf[static_cast<std::size_t>(i)];
        sumA += q.magSf[static_cast<std::size_t>(i)];
    }
    const vector axisHat = sumN/sumA;
    tanDir.resize(static_cast<std::size_t>(q.size));
    rMag.resize(static_cast<std::size_t>(q.size));
    for (label i = 0; i < q.size; ++i)
    {
        const std::size_t k = static_cast<std::size_t>(i);
        const vector d = q.Cf[k] - s.origin;
        const vector t = cross(axisHat, d);
        tanDir[k] = t/(mag(t) + scalar(1e-15));
        rMag[k] = mag(d);
    }
}

// calcFanJump's tangential velocity (swirlFanVelocityFvPatchField.C:40-117): deltaP = |p_owner - p_slave| face by face --
// divided by rho's patch value on the owner side under a mass flux (`rhoOwn`, :55-58) -- over stabilise(fanEff*rEff*
// rpmToRads(rpm(t)), VSMALL), or, under useRealRadius, over the face's own radius where rInner < r < rOuter, and zero
// elsewhere -- along tanDir. rpmToRads = rpm*pi/30 (unitConversion.H), stabilise(s, tol) = s + tol for s >= 0, else
// s - tol (Scalar.H), VSMALL = 1e-300 (doubleScalar.H)
inline std::vector<vector> swirlFanJump(
    const SwirlFanSpec& s,
    scalar t,
    const std::vector<scalar>& pOwn,
    const std::vector<scalar>& pNbr,
    const std::vector<vector>& tanDir,
    const std::vector<scalar>& rMag,
    const std::vector<scalar>* rhoOwn = nullptr)
{
    const scalar pi = scalar(3.14159265358979323846);
    const scalar vSmall = scalar(1e-300);
    const auto stabilise = [](scalar x, scalar tol)
    {
        return x >= 0 ? x + tol : x - tol;
    };
    const scalar rads = s.rpm.value(t)*pi/scalar(30);
    std::vector<vector> jump(tanDir.size());
    for (std::size_t k = 0; k < tanDir.size(); ++k)
    {
        scalar deltaP = std::abs(pOwn[k] - pNbr[k]);
        if (rhoOwn)
        {
            deltaP /= (*rhoOwn)[k];
        }
        scalar magTangU = 0;
        if (s.useRealRadius)
        {
            if (rMag[k] > s.rInner && rMag[k] < s.rOuter)
            {
                magTangU = deltaP/stabilise(s.fanEff*rMag[k]*rads, vSmall);
            }
        }
        else
        {
            magTangU = deltaP/stabilise(s.fanEff*s.rEff*rads, vSmall);
        }
        jump[k] = magTangU*tanDir[k];
    }
    return jump;
}

// declared with NutWallLawPatchField below; the base class hands out a pointer to it
struct NutWallLawSpec;

// z0 on an atmospheric wall function's patch (atmEpsilon, atmOmega, atmNutk, atmNut, atmNutU), a PatchFunction1 each of them
// evaluates at its faces and the current time, z0_->value(t) (atmNutkWallFunctionFvPatchScalarField.C:71-72,
// atmEpsilonWallFunctionFvPatchScalarField.C:68-69, atmOmegaWallFunctionFvPatchScalarField.C:66-67,
// atmNutWallFunctionFvPatchScalarField.C:73-74, atmNutUWallFunctionFvPatchScalarField.C:66-67): per face at the time the
// field was read, and the table of time when it is one (the drivers write its value at the current time into their device
// copy once a step)
struct AtmZ0
{
    std::vector<scalar> face;
    Function1 time;
    bool timed = false;
};

// A table-of-time z0 on one patch, for a driver: the run [start, start + count) of its device z0 array the patch's faces take,
// and the table. A table's value is one scalar at a time, so the drivers evaluate it once a step on the host and write it with
// one kernel (deviceApplyAtmZ0, device_kepsilon.cuh)
struct AtmZ0Slot
{
    label     start = 0;
    label     count = 0;
    Function1 fn;
};

// The three forms brae runs: a constant (ConstantField, uniform), a nonuniform list (ConstantField, one value per face) and a
// table of time (UniformValueField over Table), PatchFunction1New.C:93-108 and makePatchFunction1s.C. The field was read from
// its time's directory, whose name is the time OpenFOAM's start-up evaluation sees, so a table is evaluated there. Refused by
// name: a list of another size than the patch (Field.C:258-266's check), a table whose read time is not a time directory, and
// every other Function1 (polynomial, sine, csvFile, a table with another outOfBounds or interpolationScheme, ...).
template <typename T>
inline AtmZ0 atmZ0Faces(
    const FvPatch& p,
    const PatchFieldData<T>& d,
    const std::string& who)
{
    AtmZ0 out;
    const std::size_t n = static_cast<std::size_t>(p.size);
    if (d.hasAblZ0Values && d.unsupportedFunction1 == "z0 nonuniform")
    {
        if (d.ablZ0Values.size() != n)
        {
            throw std::runtime_error(who + "z0 is a nonuniform list of " + std::to_string(d.ablZ0Values.size())
                                     + " values for " + std::to_string(n) + " faces (OpenFOAM's Field size check, "
                                     "Field.C:258-266).");
        }
        out.face = d.ablZ0Values;
        // CONTROL BRAE_CONTROL_ATM_Z0_FIRST_FACE=1: the list's first value on every face, the uniform roughness a port that
        // reads one value runs. Deliberately wrong
        static const bool firstFace = std::getenv("BRAE_CONTROL_ATM_Z0_FIRST_FACE") != nullptr;
        if (firstFace && n > 0)
        {
            std::printf("  *** CONTROL MODE: %sz0's first value on every face. This run is deliberately wrong. ***\n",
                        who.c_str());
            out.face.assign(n, d.ablZ0Values.front());
        }
        return out;
    }
    if (d.hasAblZ0Table && d.unsupportedFunction1 == "z0 table")
    {
        const std::string& path = d.sourcePath;
        const std::size_t slash = path.find_last_of('/');
        const std::size_t before = (slash == std::string::npos || slash == 0) ? std::string::npos
                                                                               : path.find_last_of('/', slash - 1);
        const std::string dir = (slash == std::string::npos) ? std::string()
                              : path.substr(before == std::string::npos ? 0 : before + 1,
                                            slash - (before == std::string::npos ? 0 : before + 1));
        char* end = nullptr;
        const double t0 = dir.empty() ? 0.0 : std::strtod(dir.c_str(), &end);
        if (dir.empty() || end == dir.c_str() || *end != '\0')
        {
            throw std::runtime_error(who + "z0 is a table of time, read from `" + path + "`, whose directory names no time "
                                     "to evaluate it at; refused rather than guess the start time.");
        }
        out.time = d.ablZ0Table;
        out.timed = true;
        out.face.assign(n, d.ablZ0Table.value(static_cast<scalar>(t0)));
        return out;
    }
    if (d.unsupportedFunction1.rfind("z0", 0) == 0)
    {
        throw std::runtime_error(who + "`" + d.unsupportedFunction1 + "` -- brae reads z0 as a constant, a nonuniform list "
                                 "or a table of time (`table (...)`, or `table;` with z0Coeffs values, clamped and linear); "
                                 "refused rather than run another roughness.");
    }
    out.face.assign(n, d.ablZ0);
    return out;
}

// nutTabulatedWallFunction's uniformInterpolationTable as a driver read it from constant/<uPlusTable> (readUPlusTable)
// and attached it to the patch (NutTabulatedPatchField::attachUPlusTable): OpenFOAM's patch holds its table the same way
// (nutUTabulatedWallFunctionFvPatchScalarField.C:150-162)
struct NutTabulatedTable
{
    std::string name;
    UPlusTableCase table;
    std::vector<scalar> data;
};

// kLowReWallFunction's own entries (kLowReWallFunctionFvPatchScalarField.C:91-102): Ceps2 (getCheckOrDefault >= SMALL, 1.9),
// Ck (-0.416), Bk (8.366) and C (11); its Cmu, kappa and E are the patch's wallCoeffs()
struct KLowReSpec
{
    scalar Ceps2 = scalar(1.9);
    scalar Ck = scalar(-0.416);
    scalar Bk = scalar(8.366);
    scalar C = scalar(11.0);
};

template <typename T>
class fvPatchField
{
public:
    explicit fvPatchField(const FvPatch& p) : patch_(p), value_(p.size) {}
    virtual ~fvPatchField() = default;

    // Coupled (processor) patches post their exchange here; others no-op. The owning field
    // calls initEvaluate on all patches, then Pstream::waitAll(), then evaluate on all.
    virtual void initEvaluate(const std::vector<T>& /*internal*/) {}
    virtual void evaluate(const std::vector<T>& internal) = 0;
    virtual bool fixesValue() const = 0;

    // OpenFOAM fvPatchField::assignable() -- "may this patch's value be OVERWRITTEN by an assignment to
    // the field?". Defaults true; false for the fixedValue and mixed families
    // (fvPatchField.H:193, fixedValueFvPatchField.H:169, mixedFvPatchField.H:200). NOT for the
    // transform family: transformFvPatchField.H:120 answers TRUE, and symmetry, wedge and partialSlip
    // inherit that. brae answers false on a symmetry plane and a wedge anyway -- see those classes.
    //
    // This is NOT the same question as fixesValue(), and conflating them is a silent error:
    //   * slip / partialSlip are NOT assignable but do NOT fix a value;
    //   * inletOutlet derives from mixed but OVERRIDES assignable() back to TRUE
    //     (inletOutletFvPatchField.H:164); outletInlet derives from the same base and does not.
    // constrainHbyA (simpleFoam/pEqn.H:3) branches on assignable(); adjustPhi (pEqn.H:6) branches on
    // fixesValue(). Using one for the other changes which patches keep U's boundary value in HbyA.
    virtual bool assignable() const { return true; }
    // A DIFFERENT question from assignable(), and the one a whole-field ASSIGNMENT actually asks:
    // does OpenFOAM's `operator=` write this patch's value? `alpha1 = 0.5*alpha1 + 0.5*alpha10`
    // (VoF/alphaEqn.H:202) reaches each patch through its own VIRTUAL operator=:
    // GeometricBoundaryField::operator= forwards to FieldField::operator=, which assigns element by
    // element, and nothing on that path consults assignable() (GeometricBoundaryField.C). So what
    // decides is whether the type inherits the EMPTY operator= of fixedValueFvPatchField.H:202-204 or
    // mixedFvPatchField.H:303-305 -- a patch that does keeps whatever its last evaluate() left.
    //
    // Keying that on assignable() instead is wrong in both directions: a symmetry plane and a wedge
    // answer false here in brae (deliberately -- see those classes) where OpenFOAM assigns them, and
    // inletOutlet answers true while OpenFOAM's operator= is a re-blend rather than a copy
    // (inletOutletFvPatchField.C:143-152; exact as a copy only because its valueFraction is
    // 1 - pos0(phip), so 0 or 1). MEASURED on RAS/damBreakLeakage's host arm: keyed on assignable(),
    // the faithful assignment skips the two symmetry patches entirely -- they take neither the average
    // nor an evaluate -- and reads alpha 5.5577e-09 / U 4.5723e-06, the SAME number whichever patches
    // are named, because that skip is common to every arm. Keyed here, the same case reads alpha
    // 3.4528e-13 / U 4.9734e-12, which is the gate's own floor.
    virtual bool ofAssignmentWritesValue() const { return true; }
    // constrainPressure's dispatch (OF: isA<updateablePatchTypes::updateableSnGrad>, constrainPressure.C:62).
    // Only fixedFluxPressure overrides; the setter on anything else is a wiring error, not a no-op.
    // alphaContactAngle: theta0 in DEGREES, or < 0 on any other patch. interfaceProperties'
    // correctContactAngle finds its patches through this rather than through a dynamic_cast, so a
    // second contact-angle model (dynamic, temperature-dependent) is a new return value here and not
    // a new branch at every call site.
    virtual scalar contactAngleTheta0() const { return scalar(-1); }
    // ...and its angle in degrees on every face, which correctContactAngle asks for at every curvature pass
    // (alphaContactAngleTwoPhaseFvPatchScalarField::theta, interfaceProperties.C:72-75): theta0 on every face of a
    // constant angle. A moving one reads what the driver told it before the pass: U on the patch and in its face
    // cells, and the time.
    virtual std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const
    {
        return std::vector<scalar>(nHatp.size(), contactAngleTheta0());
    }
    virtual bool contactAngleNeedsTelling() const { return false; }
    virtual void tellContactAngle(
        const std::vector<vector>&,
        const std::vector<vector>&,
        scalar) {}
    // DOES evaluate() REPEAT: called again on the same cells, with the same flux told and nothing else told in
    // between, does it leave the value and the state the first call left? True for a class whose evaluate is a
    // function of the cells and of what the patch was told. FALSE BY DEFAULT -- a class nobody has answered for
    // is taken not to -- and false for one that reads its own last value or whose inputs the solver rewrites
    // between two evaluates (a contact angle's gradient, which interfaceProperties::correct() moves and which
    // its own `limit gradient` re-clamps against the value) -- and, for a class that extrapolates a `value`-less
    // entry at its first evaluate with cells, false until that evaluate has been made. Asked of alpha's patches
    // before the device alpha step leaves out the mixture.correct() that repeats its last corrector's
    // (device_inter_alpha_step.cu), which is after buildInterFields has evaluated every one of them.
    virtual bool evaluateRepeats() const { return false; }

    virtual bool updateableSnGrad() const { return false; }
    virtual void updateSnGrad(const std::vector<T>&)
    {
        throw std::runtime_error("brae: updateSnGrad called on patch '" + patch_.name +
                                 "', which is not an updateable-snGrad boundary condition.");
    }
    // Has updateSnGrad EVER been called? An updateable-snGrad patch KEEPS the gradient the last
    // constrainPressure gave it, and an explicit fvc::snGrad(p) between two pressure equations reads
    // exactly that -- so a caller that needs "a gradient" there may supply OpenFOAM's construction
    // value, zero, only while this is false. True on every patch that has no such gradient.
    virtual bool snGradEverSet() const { return true; }

    // Is this specifically an inletOutlet? adjustPhi (pEqn.H) branches on
    // `Up.fixesValue() && !isA<inletOutletFvPatchVectorField>(Up)` -- it needs BOTH questions, because
    // mixedFvPatchField::fixesValue() is TRUE (mixedFvPatchField.H:197) and inletOutlet inherits it, so
    // without the exclusion an inletOutlet outlet would be counted as a FIXED outflow and adjustPhi would
    // have nothing adjustable left to balance against.
    virtual bool isInletOutlet() const { return false; }

    // OpenFOAM's updateCoeffs() for a flux-conditional BC. inletOutlet sets valueFraction = neg(phi) from
    // the patch flux (inletOutletFvPatchField.C), which it reaches through the object registry; brae's
    // host path has no registry, so the SOLVER pushes the flux in once per iteration, exactly where
    // OpenFOAM would have looked it up. A no-op on every other patch type.
    virtual void updateFromFlux(const std::vector<scalar>& /*phip*/) {}

    // OF's flowRateInletVelocity RECOMPUTES its value in updateCoeffs, from the registered rho's PATCH
    // field -- not from the face cells, and not from `rhoInlet`, which is only the fallback for a solver
    // that registers no rho (flowRateInletVelocityFvPatchVectorField.C:updateCoeffs/updateValues):
    //     avgU = -flowRate/gSum(rho*magSf);   value = avgU*n      n = patch().nf(), OUTWARD
    // A patch that is not one does nothing here. `time` is db().time().timeOutputValue(), the argument
    // OpenFOAM hands the flow rate's Function1 (flowRate_->value(t)); a caller that has no time passes
    // nothing, and a time-dependent rate then refuses rather than being evaluated at an invented one.
    virtual void updateFromDensity(
        const std::vector<scalar>& /*rhop*/,
        scalar                     /*time*/ = std::numeric_limits<scalar>::quiet_NaN()) {}

    // OF's updateCoeffs() for the two patches whose value is a function of the patch VELOCITY:
    //   totalPressure                  p_b = p0 - 0.5*rho*neg(phi)*magSqr(U_b)
    //                                  (totalPressureFvPatchScalarField.C, psiName_ == "none" branch)
    //   pressureInletOutletVelocity    outflow extrapolates; inflow fixes only the TANGENTIAL component,
    //                                  so U_b = n*(n & U_cell)
    //
    // Neither is reachable from the field's own evaluate(): a scalar p patch cannot see U at all, and
    // piov needs the flux sign as well as the cell velocity. So the solver pushes them in, exactly where
    // OpenFOAM's updateCoeffs would have looked them up in the object registry -- the same arrangement
    // updateFromFlux and updateFromDensity already use.
    //
    // BOTH velocities are passed because OpenFOAM uses a DIFFERENT one for each: totalPressure's `Up` is
    // U's PATCH field, while piov's is patchInternalField(). Passing one for both would be wrong on
    // whichever it was not.
    //
    // This exists because both classes carried a comment saying the DEVICE recomputes their value each
    // step (see them below) and nothing on the host ever did, so each behaved as a read-and-hold seed
    // for an entire run. validation/rhoTP carries both, and diverged through the OF-mirror driver
    // (T 3.79e+38, U 3.09e+20) where OpenFOAM converges in 411 iterations.
    virtual void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& /*Ucell*/,
        const std::vector<scalar>& /*rhob*/) {}
    // DOES updateFromPatchVelocity READ `Ucell`? A caller that would gather the cells' velocity for every face of
    // every patch asks first: of the patch classes one reads it (pressureInletOutletVelocity, on a vector field).
    virtual bool readsPatchCellVelocity() const
    {
        return false;
    }
    // OpenFOAM's operator=(const fvPatchField&) where it OUTLIVES the evaluate after it: interFoam's
    // `U = HbyA + rAU()*fvc::reconstruct(...)` (pEqn.H), whose boundary value is the cells' new velocity (every term
    // of it is extrapolated on the patch), then U.correctBoundaryConditions() on the corrector where the patch is
    // still updated() from the momentum assembly, so the evaluate runs no updateCoeffs. A fixedValue class that
    // overrides operator= keeps what it was assigned there; mixed's evaluate re-forms its value, and fixedValue's
    // own operator= does nothing (fixedValueFvPatchField.H:204). `pif` is the patch's cells' velocity.
    virtual void assignFromCellsWhileUpdated(const std::vector<vector>& /*pif*/) {}

    // The CONSTRUCTION-time half of the same thing, and it is a different branch. OF's dict constructor
    // calls evaluate() -> updateCoeffs() only when the case supplies no `value`, so the inlet is already
    // at avgU*n before createFields.H builds phi from it. When the case DOES supply a `value` OF keeps it
    // verbatim and replaces it at the first momentum assembly instead. sbMatched gives no value;
    // angledDuct gives `uniform (0 0 0)`, which makes OF's first inlet mass flux exactly zero. Taking
    // either branch for both was measured at 303x on the convective boundaryCoeffs.
    // `time` is the start time -- OpenFOAM's constructor evaluates at timeOutputValue() then.
    virtual void updateAtConstruction(
        const std::vector<scalar>& /*rhop*/,
        scalar                     /*time*/ = std::numeric_limits<scalar>::quiet_NaN()) {}

    // THE FILE'S `value` UNTIL THE FIRST UPDATE, for a class whose evaluate() is OpenFOAM's updateCoeffs. OpenFOAM's
    // dictionary constructor of such a condition reads the `value` entry when there is one and evaluates only when there
    // is none (uniformNormalFixedValueFvPatchVectorField.C:60-63, rotatingWallVelocityFvPatchVectorField.C:63-67,
    // MappedFile through timeVaryingMappedFixedValueFvPatchField.C), and nothing evaluates a field as it is read
    // (GeometricField.C:500-535, readFields :53-73): createPhi's fvc::flux(U) and turbulence->validate()'s fvc::grad(U)
    // read the file's value, and the condition's own value replaces it at the first fvMatrix constructed on the field
    // (fvMatrix.C:396). A driver that has evaluated the field calls startFromValue() on every patch to put the file's
    // value back, builds its device boundary from that, and hands firstUpdateValues() to the device at the first
    // assembly (DeviceSimpleSolver::applyMappedStart). A class that keeps no file value, or has none, does nothing.
    virtual void startFromValue() {}
    virtual bool startPending() const { return false; }
    // the values the first update gives, while the file's value stands; the current value otherwise
    virtual const std::vector<T>& firstUpdateValues() const { return value_; }
    // A pending start whose first update moves the COEFFICIENTS and leaves the file's value standing until the field's
    // first evaluate: OpenFOAM's uniformFixedGradient and uniformMixed with a `value`. Their dictionary constructors bypass
    // the base class's (uniformFixedGradientFvPatchField.C:66 takes fixedGradientFvPatchField(p, iF), gradient_ zero at
    // fixedGradientFvPatchField.C:68-76; uniformMixedFvPatchField.C:70 takes mixedFvPatchField(p, iF, Foam::zero),
    // refValue, refGrad and valueFraction zero at mixedFvPatchField.C:97-110), read the value and evaluate only without one
    // (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C:111-118). updateCoeffs sets the coefficients
    // (uniformFixedGradientFvPatchField.C:131-151, uniformMixedFvPatchField.C:174-216) and does not touch the value, which
    // only evaluate() replaces (fixedGradientFvPatchField.C:182-195, mixedFvPatchField.C:232-250). So a driver that
    // honours this holds the value on the device past the first update, with the coefficients zero before it. A driver
    // that cannot must not call startFromValue (startMappedFromValue). Not firstUpdateValues: that is a fixed-value hook.
    virtual bool startHeldToEvaluate() const { return false; }
    // ...and whether startFromValue would start such a hold: the patch carries a `value` OpenFOAM keeps until the first
    // evaluate. For a driver that runs the hold on a field it does not hand over at an update (rhoSimpleFoam's T, through
    // the energy boundary), so it can start these patches and no other (startHeldFromValue)
    virtual bool keepsFileValue() const { return false; }

    // OF's turbulent inlets RECOMPUTE their refValue in updateCoeffs, from the patch fields as they stand
    // at that moment -- they do not carry the value the case file was written with:
    //   turbulentIntensityKineticEnergyInlet:      refValue = 1.5*intensity^2*magSqr(Up)
    //   turbulentMixingLengthDissipationRateInlet: refValue = (Cmu^0.75/mixingLength)*kp^1.5
    //   turbulentMixingLengthFrequencyInlet:       refValue = sqrt(kp)/(Cmu^0.25*mixingLength)
    // Any other patch does nothing here. `coeffDictCmu` is the turbulence model's coeffDict `Cmu` and
    // `coeffDictHasCmu` whether that dict carries one at all -- both inlets ask the MODEL first and fall
    // back to their own default only when it has no entry (see TurbulentInletPatchField).
    virtual void updateTurbulentInlet(
        const std::vector<vector>& /*Up*/,
        const std::vector<scalar>& /*kp*/,
        scalar                     /*coeffDictCmu*/,
        bool                       /*coeffDictHasCmu*/) {}

    // Laplacian/gradient matrix coupling: snGrad = gradientInternalCoeffs * phi_P
    // + gradientBoundaryCoeffs. Default (zeroGradient/empty/calculated) contributes nothing.
    virtual std::vector<T> gradientInternalCoeffs() const { return std::vector<T>(patch_.size, T{}); }
    virtual std::vector<T> gradientBoundaryCoeffs() const { return std::vector<T>(patch_.size, T{}); }

    // OF fvPatchField::snGrad() -- deltaCoeffs*(value - patchInternalField) on the base class
    // (fvPatchField.C), and a DIFFERENT expression on several derived ones, which is why this is a
    // virtual and not a formula at the call site.
    //
    // WHY IT CANNOT BE (value - patchInternalField)*deltaCoeffs EVERYWHERE. Those agree only while
    // `value` is the evaluate() of the coefficients the patch currently holds. OpenFOAM runs updateCoeffs
    // inside the fvMatrix constructor and evaluates only later, at the solve's correctBoundaryConditions,
    // so during an assembly a mixed patch holds a NEW valueFraction beside a value blended with the OLD
    // one -- and gaussGrad::correctBoundaryConditions (gaussGrad.C) asks for snGrad() right there,
    // mid-assembly. Rebuilt from OpenFOAM's own state, naca0012's freestreamVelocity inlet read a
    // boundary grad(U) 6.4e-04 out under the inline formula, the dev2 tensor with it, and fvc::div of
    // that tensor -- the explicit half of divDevRhoReff -- 3.0e-07 out, while the diagonal,
    // off-diagonals, internalCoeffs and boundaryCoeffs were all exact to 1e-15 (queue item 25).
    virtual std::vector<T> snGrad(const std::vector<T>& internal) const
    {
        const std::vector<T> pif = patchInternalField(internal);
        std::vector<T> r(static_cast<std::size_t>(patch_.size), T{});
        for (label i = 0; i < patch_.size; ++i)
            r[i] = patch_.deltaCoeffs[i] * (value_[i] - pif[i]);
        return r;
    }

protected:
    // snGrad rebuilt from the matrix coefficients, for the classes where OpenFOAM defines them to satisfy
    //     snGrad == gradientInternalCoeffs*patchInternalField + gradientBoundaryCoeffs
    // (mixed: gic = -vf*deltaCoeffs, gbc = vf*deltaCoeffs*refValue + (1-vf)*refGrad, so the sum is
    // mixedFvPatchField::snGrad's lerp exactly; directionMixed the same by construction). Reusing them
    // keeps ONE expression per class instead of a second copy free to drift from the one the laplacian is
    // gated on. NOT valid on the base/calculated family, whose coefficients are zero while their snGrad
    // is not -- hence a helper the classes opt into, not the default.
    std::vector<T> snGradFromCoeffs(const std::vector<T>& internal) const
    {
        const std::vector<T> pif = patchInternalField(internal);
        const std::vector<T> gic = gradientInternalCoeffs();
        const std::vector<T> gbc = gradientBoundaryCoeffs();
        std::vector<T> r(static_cast<std::size_t>(patch_.size), T{});
        for (label i = 0; i < patch_.size; ++i) r[i] = cmptMul(gic[i], pif[i]) + gbc[i];
        return r;
    }

public:

    // BC category for the on-device evaluator: 0 = extrapolated (zeroGradient/empty: value tracks the
    // internal cell, valueIC=1, gradIC=0); 1 = fixedValue (fixedValue/noSlip: value=ref, valueIC=0,
    // gradIC=-deltaCoeffs); 2 = calculated (value=ref but extrapolated coeffs).
    virtual int bcCategory() const { return 0; }
    // Is this an epsilonWallFunction? OpenFOAM's epsilon wall treatment keys on the BC TYPE, not on the
    // patch type: createAveragingWeights counts the adjacent faces whose epsilon field carries an
    // epsilonWallFunction, so a `wall` patch with a plain fixedValue or zeroGradient epsilon must NOT
    // contribute a wall constraint or an averaging weight. brae otherwise maps the type to zeroGradient
    // and would lose that distinction.
    virtual bool isTurbulenceWallFunction() const { return false; }
    // Is this nut patch a nutUSpaldingWallFunction? It reads as `calculated` to the matrix -- the value is
    // supplied, not derived from a gradient -- but a model's correctNut must NOT overwrite it with the
    // nut_ = f(nuTilda) field assignment: correctBoundaryConditions() lets the wall function recompute it
    // from Spalding's law, and for SpalartAllmaras (nuTilda fixedValue 0 at a wall) the assignment would
    // otherwise leave the wall with NO eddy viscosity at all.
    virtual bool isNutUSpalding() const { return false; }
    // nutUSpaldingWallFunction's Newton controls; any other patch asked for them is a caller's error
    virtual scalar nutUTolerance() const { throw std::logic_error("nutUTolerance: not a nutUSpaldingWallFunction patch"); }
    virtual label nutUMaxIter() const { throw std::logic_error("nutUMaxIter: not a nutUSpaldingWallFunction patch"); }
    // Is this nut patch a nutkRoughWallFunction? Its per-face Ks and Cs when it is, null otherwise: the
    // model's correctNut reads them, and the patch's own PREVIOUS value, to form the new wall nut.
    virtual const std::vector<scalar>* nutkRoughKs() const { return nullptr; }
    virtual const std::vector<scalar>* nutkRoughCs() const { return nullptr; }
    // Is this nut patch an atmNutkWallFunction? Its per-face z0 when it is, null otherwise, and its boundNut: the
    // kOmegaSST closures' correctNut reads them to form the wall nut (atmNutkWallFunctionFvPatchScalarField.C:44-103).
    virtual const std::vector<scalar>* atmNutkZ0() const { return nullptr; }
    virtual bool atmNutkBoundNut() const { return false; }
    // Is this nut patch a nutURoughWallFunction, atmNutWallFunction or atmNutUWallFunction? What its dictionary
    // constructor read when it is (NutWallLawSpec), null otherwise: the closures' correctNut reads it to form the wall nut.
    virtual const NutWallLawSpec* nutWallLaw() const { return nullptr; }
    // Is this nut patch a nutTabulatedWallFunction? Its uPlusTable's name when it is, null otherwise; and the table once a
    // driver whose closure evaluates it has attached one (null until then), which the closures' correctNut reads
    virtual const std::string* uPlusTableName() const { return nullptr; }
    virtual const NutTabulatedTable* nutTabulated() const { return nullptr; }
    // Is this k patch a kLowReWallFunction? Its own entries when it is, null otherwise: the closure sets the patch value
    // from them where kEqn is constructed (kLowReWallFunctionFvPatchScalarField.C:138-197).
    virtual const KLowReSpec* kLowReWall() const { return nullptr; }
    // Is this epsilon or omega patch an atmEpsilonWallFunction or atmOmegaWallFunction? Its per-face z0 when it is, null
    // otherwise: the wall treatment forms epsilon (omega) and G over y + z0 there (atmEpsilonWallFunctionFvPatchScalarField.C
    // :86-115, atmOmegaWallFunctionFvPatchScalarField.C:84-100).
    virtual const std::vector<scalar>* atmWallZ0() const { return nullptr; }
    // Is z0 on this atmospheric wall function's patch (any of the five) a table of time? The table when it is, null otherwise:
    // its per-face z0 above holds the value at the time the field was read, and the driver writes the value at the current
    // time into its device copy once a step (atmNutkWallFunctionFvPatchScalarField.C:71-72 evaluates z0_->value(t) at every
    // calcNut)
    virtual const Function1* atmZ0Time() const { return nullptr; }
    // The wall-function coefficients THIS patch carries (see WallFunctionCoeffs): set from the patch's
    // own dictionary by makePatchField, read by the model's wall treatment for the field it belongs to.
    const WallFunctionCoeffs& wallCoeffs() const { return wallCoeffs_; }
    // The NAME of the flux this condition's updateCoeffs looks up -- its `phi` entry, default "phi".
    // brae's conditions are TOLD their flux (updateFromFlux); this says which one the case asked for,
    // so a solver carrying more than one can hand over the right one or refuse the name.
    const std::string& fluxName() const { return fluxName_; }
    void setFluxName(const std::string& n) { fluxName_ = n; }
    void setWallCoeffs(const WallFunctionCoeffs& c) { wallCoeffs_ = c; }
    // The patch's REFERENCE value -- inletValue / outletValue / freestreamValue / refValue -- as opposed
    // to its current value(). For most BCs the two are the same object and this returns value(); the
    // read-and-hold family below overrides it. The device boundary builder needs the reference, because
    // that is what its mixed/inletOutlet evaluators blend TOWARDS; handing it value() only worked while
    // the two were kept identical, and stops working the moment a field carries the value OF wrote.
    virtual std::vector<T> refValues() const { return value_; }
    // wedge (axisymmetric constraint): the HALF-angle and FULL-angle rotation tensors, or null on every
    // other patch type. The device builder reads them to set the per-component valueFraction and to
    // recompute the rotated value each step.
    virtual const tensor* wedgeFaceT() const { return nullptr; }
    // A mixed patch whose valueFraction is the freestream family's flow-angle formula, recomputed at every updateCoeffs
    // (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119). A plain `mixed` keeps the
    // valueFraction its dictionary gave (mixedFvPatchField.C, updateCoeffs changes nothing)
    virtual bool freestreamValueFraction() const { return false; }
    // advective (AdvectivePatchField): a mixed patch whose refValue and valueFraction the driver rebuilds from the old-time
    // patch values and the flux at every updateCoeffs. A driver that does not is refused by name (frozen_bc_guard.cuh)
    virtual bool isAdvective() const { return false; }
    virtual const tensor* wedgeCellT() const { return nullptr; }
    // flowRateInletVelocity: the dict flow rate AS ONE NUMBER, for the drivers that take it once. A rate
    // that depends on time (a `coded` Function1) has no one number, and the patch refuses by name here --
    // the one place every such driver reads it -- rather than hand over a value it would then freeze.
    virtual scalar flowRateValue() const { return 0.0; }
    // ...and the rate OpenFOAM evaluates at every updateCoeffs, flowRate_->value(time), for the drivers
    // that carry the time (the rhoSimpleFoam OF-mirror arms). NaN time refuses on a time-dependent rate.
    virtual scalar flowRateAt(scalar /*time*/) const { return 0.0; }
    // OF uniformFixedValue::updateCoeffs on a patch whose uniformValue is an `expression` PatchFunction1
    // (uniformFixedValueFvPatchField.C updateCoeffs: operator==(refValueFunc_->value(t))): the expression
    // is evaluated over the registered fields AS THEY STAND and the result becomes the stored value. The
    // solver calls this where OpenFOAM's updateCoeffs runs -- for T, inside the energy conditions'
    // updateCoeffs (energy_boundary.cuh), once per iteration -- with the context standing in for the
    // object registry. A no-op on every other patch.
    virtual void updateFromPatchExpression(const PatchExprContext& /*ctx*/, scalar /*arg*/) {}
    // The expression itself: for the CUDA driver, which evaluates it on the host and pushes the result
    // to the device patch, and for the createFields refusal on fields whose updateCoeffs no brae step
    // reproduces. Null on every other patch.
    virtual const PatchExprFunction1* patchExpression() const { return nullptr; }
    // Is this a flowRateInletVelocity at all, and is its rate a MASS rate? bcCategory() answers neither:
    // it reports 9 for the mass form and a plain fixedValue 1 for the volumetric one, so a driver keying
    // on 9 builds no flow-rate mask for a volumetric inlet and never updates it -- measured on a
    // rhoSimpleFoam fixture as U 4.33e-03 against real OpenFOAM at iteration 1, with the inlet frozen at
    // 0/U's seed 50 where OpenFOAM computes 50.687834608. OpenFOAM recomputes BOTH forms every
    // updateCoeffs (flowRateInletVelocityFvPatchVectorField.C:201-237; the volumetric branch passes
    // one{} rather than skipping). The divisor is the only difference: gSum(rho*magSf) for a mass rate,
    // gSum(magSf) for a volumetric one.
    virtual bool isFlowRateInlet() const { return false; }
    virtual bool flowRateIsMass()  const { return true; }
    // OF's `rhoInlet`, default -VGREAT meaning "not given" (flowRateInletVelocityFvPatchVectorField.C:64).
    // It is the divisor ONLY where no rho field is registered -- i.e. on the incompressible solvers, where
    // updateCoeffs takes the .C:233 branch; with rho registered (rhoSimpleFoam) OpenFOAM ignores it, and
    // with neither it is a FatalError (.C:225-231).
    virtual scalar flowRateRhoInlet() const { return -1.0; }
    // Did the case file supply a `value`? OF's dict constructor keeps it when present and only evaluates
    // when absent (.C:93-97), so this says whether the patch is still carrying the file's seed.
    virtual bool flowRateHadValue() const { return false; }
    virtual const char* patchName() const { return ""; }
    // variableHeightFlowRateInletVelocity: a fixedValue the DRIVER refreshes where OpenFOAM's updateCoeffs
    // does, from the named phase field's STORED values on this patch. `alphaFieldName` is the `alpha` entry.
    virtual bool isVariableHeightFlowRateInlet() const { return false; }
    virtual const std::string& alphaFieldName() const { static const std::string none; return none; }
    virtual void updateFromAlphaPatch(const std::vector<scalar>&, scalar) {}
    // outletPhaseMeanVelocity: a mixed U condition whose updateCoeffs reads the phase field's STORED patch
    // values and U's own face CELLS at that instant (outletPhaseMeanVelocityFvPatchVectorField.C:130-163).
    // The driver calls it where OpenFOAM runs U's updateCoeffs; Sf and magSf are the mesh's whole arrays.
    virtual bool isOutletPhaseMeanVelocity() const { return false; }
    virtual void updatePhaseMean(
        const std::vector<scalar>&,
        const std::vector<T>&,
        const std::vector<vector>&,
        const std::vector<scalar>&)
    {
        throw std::runtime_error("brae: updatePhaseMean on a patch that is not an outletPhaseMeanVelocity.");
    }
    // variableHeightFlowRate: a mixed condition whose refValue follows the face CELL, so no loop that
    // uploads refValue once can carry it
    virtual bool isVariableHeightFlowRate() const { return false; }
    // DOES THIS CLASS'S updateCoeffs() END IN evaluate()? It decides whether the patch is still
    // `updated()` after a matrix assembly: fvMatrix's constructor runs updateCoeffs, which sets the flag,
    // and only an evaluate clears it. pressureInletOutletVelocity (and fixedNormalInletOutletVelocity,
    // fluxCorrectedVelocity) call directionMixed::evaluate() at the end of their updateCoeffs, so they
    // are never left updated; mixed, inletOutlet and the permeable wall are. See
    // PressureStepInput::uPatchesUpdatedAtEntry for what the flag then does to the first corrector.
    virtual bool updateCoeffsEvaluates() const { return false; }
    // The two permeable-wall conditions read the named phase field's STORED values on their own patch
    // at every updateCoeffs. brae's patches cannot look a field up: the driver hands the values over.
    virtual bool needsAlphaPatchValues() const { return false; }
    virtual void updateFromAlphaValues(const std::vector<scalar>&) {}
    // prghPermeableAlphaTotalPressure: refValue and valueFraction, which its updateSnGrad rebuilds from
    // rho, phi and U on the patch and gh at the face centres, just before it takes the gradient
    virtual bool isPrghPermeableAlphaTotalPressure() const { return false; }
    virtual void updatePermeableTotalPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const std::vector<scalar>&) {}
    // prghPressure, prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure: the updateCoeffs the
    // fvMatrix constructor runs at every p_rgh assembly (fvMatrix.C:396), from rho's, phi's and U's patch values as
    // they stand there, g and ghRef. The driver calls it there.
    virtual bool isPrghPressureFamily() const { return false; }
    virtual void updatePrghPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const vector&,
        scalar)
    {
        throw std::runtime_error("brae: updatePrghPressure on a patch that is not a p_rgh pressure condition.");
    }
    // interstitialInletVelocity: a fixedValue the driver refreshes where OpenFOAM's updateCoeffs runs, from the
    // named phase field's stored patch values (updateFromAlphaPatch, as variableHeightFlowRateInletVelocity's)
    virtual bool isInterstitialInletVelocity() const { return false; }

    // turbulentIntensityKineticEnergyInlet / turbulentMixingLengthDissipationRateInlet: which one, and
    // its coefficient (the intensity, or the mixing length). Exposed for the same reason
    // flowRateValue() is -- the DEVICE projection has to rebuild these per boundary face and cannot
    // reach into the patch object otherwise.
    //
    // Returning -1 rather than a valid kind on every other patch type matters: the device closure takes
    // these as MASKS, and a null mask is not "no such patch", it is silently no turbulent inlet at all
    // (see the note on KEpsilonInput). A caller that cannot tell the two apart cannot refuse.
    virtual int    turbulentInletKind() const { return -1; }
    virtual scalar turbulentInletCoefficient() const { return 0.0; }

    // symmetryPlane/symmetry needs PER-COMPONENT device categories for vectors (the wall-normal component
    // is reflected = fixedValue 0, the tangential components are zeroGradient). The device builder keys on
    // this flag + the face normal; scalars are plain zeroGradient so it is a no-op for them.
    virtual bool isSymmetry() const { return false; }
    // partialSlip and fixedNormalSlip (TransformSlipPatchField below), the two transform conditions that are
    // symmetry's projection plus a value: per face the slip fraction v, the reference R it pulls towards and the
    // normal speed un it imposes, value = (1 - v)*(I - nn).U_c + v*R + n*un. Null on every other patch (and on a
    // symmetry or slip, where v = un = 0), so the device's symmetry faces keep their own update untouched.
    virtual const std::vector<scalar>* slipFractionPtr() const { return nullptr; }
    virtual const std::vector<vector>* slipReferencePtr() const { return nullptr; }
    virtual const std::vector<scalar>* slipNormalSpeedPtr() const { return nullptr; }
    // fixedNormalInletOutletVelocity (FixedNormalInletOutletVelocityPatchField below): 1 with fixTangentialInflow false,
    // 2 with it true, 0 on every other patch. Its refValue, the normalVelocity's value, is slipReferencePtr().
    virtual int fixedNormalInletOutletMode() const { return 0; }

    // Convection/value matrix coupling: faceValue = valueInternalCoeffs * phi_P
    // + valueBoundaryCoeffs. Default (zeroGradient/empty/calculated) = (1, 0).
    virtual std::vector<T> valueInternalCoeffs() const { return std::vector<T>(patch_.size, tUniform<T>(1)); }
    virtual std::vector<T> valueBoundaryCoeffs() const { return std::vector<T>(patch_.size, T{}); }

    // Mixed (Robin) BC support for the device builder (bcCategory 5): the per-face valueFraction (null = not mixed)
    // and the freestream sign (true = velocity vf=0.5-0.5 U.n/|U|, false = pressure vf=0.5+0.5 U.n/|U|).
    virtual const std::vector<scalar>* valueFractionPtr() const { return nullptr; }
    // True where the dictionary constructor leaves valueFraction 1 on an inletOutlet-derived patch
    // (atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}FvPatchField.C: `valueFraction() = 1`), whose snGrad() before the
    // first updateCoeffs is then (refValue - patchInternalField)*deltaCoeffs; inletOutlet's own is 0
    // (inletOutletFvPatchField.C:78-79), and so is that snGrad. The construction state, whatever updates followed.
    virtual bool constructedFullyFixed() const { return false; }
    virtual bool mixedVelocitySign() const { return true; }
    // fixedGradient's prescribed normal gradient; null for every other BC, so the device refGrad stays 0
    // and zeroGradient behaves exactly as before.
    virtual const std::vector<T>* refGradPtr() const { return nullptr; }
    // pressureInletOutletVelocity's `tangentialVelocity` as the case gave it, once a solver has claimed
    // it (null everywhere else): the device builder refuses a patch that carries one.
    virtual const std::vector<T>* tangentialVelocityPtr() const { return nullptr; }
    // ...and the refValue OpenFOAM makes from it at construction, which is what the inflow value blends
    virtual const std::vector<T>* tangentialRefPtr() const { return nullptr; }

    const std::vector<T>& value() const { return value_; }
    // THE STATE A MESH CHANGE HAS TO MAP, for a gate to compare against OpenFOAM's own. Empty where the
    // type does not carry it, which is how OpenFOAM's dump writes a patch whose isA<> test misses -- so
    // an empty list here and there means the same thing rather than hiding a missing comparison.
    virtual std::vector<T> mappedRefValues() const { return {}; }
    virtual std::vector<scalar> mappedValueFraction() const { return {}; }
    virtual std::vector<T> mappedGradient() const { return {}; }
    virtual std::vector<T> mappedP0() const { return {}; }
    // ...and the setters a GATE needs. Everything a case writes for these is `uniform`, so a comparison
    // of the mapped state against OpenFOAM's passes whatever the mapping does -- measured: the
    // fail-proofs on mixed's valueFraction and totalPressure's p0 were both GREEN until the gate wrote a
    // per-face pattern into both sides first. These exist for that, and do nothing where the type has no
    // such state.
    virtual void setMappedRefValues(const std::vector<T>&) {}
    virtual void setMappedValueFraction(const std::vector<scalar>&) {}
    virtual void setMappedGradient(const std::vector<T>&) {}
    virtual void setMappedP0(const std::vector<T>&) {}
    void setValue(const std::vector<T>& v) { value_ = v; }   // e.g. nutkWallFunction writing nut at walls

    // Replace the value the patch HOLDS, not merely the one it currently exposes. OF's operator==(...)
    // on a fixedValue or calculated patch replaces the stored value, so a later evaluate() reproduces it.
    // setValue writes value_ ALONE, and both families rebuild value_ from their stored copy on the next
    // evaluate() -- which silently reverted a corrected flowRateInletVelocity inlet to the `rhoInlet`
    // seed, at a measured 24% of the case's prescribed mass flow. Use this whenever the new value has to
    // survive an evaluateBoundary().
    virtual void setStoredValues(std::vector<T> v) { value_ = std::move(v); }
    // fvPatchField::operator== -- the VALUE assigned on any class, bypassing whatever setStoredValues means
    // for it (the reference on the mixed and extrapolated families). GeometricField::relax reaches every
    // patch this way (GeometricField.C:1420); the next evaluate() recomputes the value as OpenFOAM's does.
    virtual void assignValue(std::vector<T> v) { value_ = std::move(v); }
    // Coupled-patch neighbour (halo) values for the matrix; non-coupled patches return value().
    virtual const std::vector<T>& patchNeighbourField() const { return value_; }

    // THE OF-MIRROR COUPLING (FvPatch::coupled, see fv_patch.cuh). coupled() is OpenFOAM's: the patch
    // takes its face value from the cell on the other side, its matrix boundaryCoeffs are INTERFACE
    // coefficients and never a source, and every interpolation across it starts from the two cells.
    // patchNeighbourField(internal) is LIVE -- gathered from the field it is handed, not from the last
    // evaluate() -- because that is what OpenFOAM's is, and it is where a jump enters: a jump cyclic's
    // is the neighbour cell's value LESS the jump (jumpCyclicFvPatchField.C, patchNeighbourField).
    virtual bool coupled() const { return false; }
    virtual std::vector<T> patchNeighbourField(const std::vector<T>& /*internal*/) const
    {
        throw std::runtime_error(
            "brae: patchNeighbourField(internal) asked of patch '" + patch_.name + "', which is not coupled.");
    }
    // The jump this SIDE subtracts from the neighbour cell, already signed (the owner's jump on the
    // owner, its negative on the other side); null on a patch without one. The interface update of a
    // linear solve applies it only when it is handed the field itself (jumpCyclicFvPatchFields.C,
    // "only apply jump to original field").
    virtual const std::vector<T>* coupledJump() const { return nullptr; }
    // Store the OWNER's jump; the other side negates it as it takes it.
    virtual void setOwnerJump(const std::vector<T>& /*ownerJump*/) {}
    // porousBafflePressure: the OWNER's jump, rebuilt from the flux, the laminar viscosity and the
    // density on its own patch -- what its updateCoeffs computes and setJump stores. The driver hands
    // the result to both sides through setOwnerJump, because in OpenFOAM the other side reads the
    // owner's (fixedJumpFvPatchField::jump()).
    virtual bool isPorousBafflePressure() const { return false; }
    virtual std::vector<scalar> porousBaffleJump(
        const std::vector<scalar>& /*phip*/,
        const std::vector<scalar>& /*nup*/,
        const std::vector<scalar>& /*rhop*/) const
    {
        return {};
    }
    // fan: its jump curve (FanCurve), from which the driver computes the OWNER's jump at every pressure assembly and hands
    // the other side its negative; null on every other patch field
    virtual const FanCurve* fanCurve() const { return nullptr; }
    // fixedJump, uniformJump and porousBafflePressure on a patch the driver does not couple on the host (JumpCyclicSpec);
    // null on every other patch field
    virtual const JumpCyclicSpec* jumpSpec() const { return nullptr; }
    // swirlFanVelocity on U (SwirlFanSpec); null on every other patch field
    virtual const SwirlFanSpec* swirlFanSpec() const { return nullptr; }
    const FvPatch&        patch() const { return patch_; }

    std::vector<T> patchInternalField(const std::vector<T>& internal) const
    {
        std::vector<T> pif(patch_.size);
        for (label i = 0; i < patch_.size; ++i)
            pif[i] = internal[patch_.faceCells[i]];
        return pif;
    }

    // fvPatchField<Type>::autoMap (fvPatchField.C:244-300). What a patch field does when the mesh under
    // it changes: map every face that has a source, and fill the ones that do NOT from the patch's own
    // internal field -- a zero-gradient fill, which is what fvPatchMapper's -1 entries get.
    //
    // A PATCH THAT WAS EMPTY takes the internal field outright (:250-257), without consulting the
    // addressing at all.
    //
    // `internal` is the field's NEW cell values, already mapped: OpenFOAM maps the internal field first
    // (MapGeometricFields does the internal field, then the boundary), so patchInternalField here reads
    // the new mesh's values through the new patch's faceCells.
    //
    // EVERY OVERRIDE BELOW CALLS THIS FIRST and then maps its own per-face state, exactly as OpenFOAM's
    // do -- and the state is mapped by mapFieldThrough, NOT by this, because only the VALUE gets the
    // zero-gradient fill (mixedFvPatchField.C:180-190 against fvPatchField.C:244).
    // IS THIS TYPE'S autoMap WRITTEN? False in the base, and true only where the class has been read
    // against OpenFOAM's own autoMap and its per-face state mapped with it. A mesh change over a patch
    // field that answers false is REFUSED by name rather than run with a stale or short state vector --
    // which is the defect this project keeps finding, and the reason the base cannot just map `value_`
    // and hope: every brae patch field that reads a member vector in its evaluate() needs that vector
    // mapped too, and OpenFOAM's own class is the authority for which ones those are.
    virtual bool autoMapComplete() const { return false; }

    virtual void autoMap(
        const FvPatchFieldMapping& pm,
        const std::vector<T>&      internal)
    {
        if (value_.empty())
        {
            value_.assign(static_cast<std::size_t>(patch_.size), T{});
            if (patch_.size) value_ = patchInternalField(internal);
            return;
        }
        mapFieldThrough(value_, pm, T{});
        if (!pm.hasUnmapped()) return;
        const std::vector<T> pif = patchInternalField(internal);
        if (pm.direct)
        {
            for (std::size_t i = 0; i < pm.directAddressing.size() && i < value_.size(); ++i)
            {
                if (pm.directAddressing[i] < 0) value_[i] = pif[i];
            }
            return;
        }
        for (std::size_t i = 0; i < pm.addressing.size() && i < value_.size(); ++i)
        {
            if (pm.addressing[i].empty()) value_[i] = pif[i];
        }
    }

protected:
    const FvPatch& patch_;
    std::vector<T> value_;
    WallFunctionCoeffs wallCoeffs_;
    std::string fluxName_ = "phi";
};

// fixedValue: value is prescribed (uniform or per-face).
template <typename T>
class FixedValuePatchField : public fvPatchField<T>
{
public:
    FixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals)
        : fvPatchField<T>(p), uniform_(uniform), uniformValue_(uval), values_(std::move(vals))
    {
        // A nonuniform patch whose list does not cover the patch used to read PAST the vector in
        // evaluate() -- found as a segfault when a fixture's fixedMean patch shipped no `value` entry.
        // OpenFOAM refuses the same file (fvPatchField reads "value" with readEntry, which fatals).
        if (!uniform_ && static_cast<label>(values_.size()) != p.size)
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (fixedValue family) has " +
                std::to_string(values_.size()) + " values for " + std::to_string(p.size) +
                " faces -- the file's `value` entry is missing or short. OpenFOAM refuses this too.");
    }
    void evaluate(const std::vector<T>&) override
    {
        for (label i = 0; i < this->patch_.size; ++i)
            this->value_[i] = uniform_ ? uniformValue_ : values_[i];
    }
    void setStoredValues(std::vector<T> v) override
    {
        uniform_ = false;
        values_  = std::move(v);
        evaluate({});
    }
    bool fixesValue() const override { return true; }
    // the stored value again
    bool evaluateRepeats() const override { return true; }
    bool assignable() const override { return false; }   // OF fixedValueFvPatchField.H:169
    // OF fixedValueFvPatchField.H:202-204 -- operator= is declared and EMPTY
    bool ofAssignmentWritesValue() const override { return false; }
    int  bcCategory() const override { return 1; }

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-this->patch_.deltaCoeffs[i]);
        return r;
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // deltaCoeffs * refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = (uniform_ ? uniformValue_ : values_[i]) * this->patch_.deltaCoeffs[i];
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); } // 0
    std::vector<T> valueBoundaryCoeffs() const override            // the fixed value
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = uniform_ ? uniformValue_ : values_[i];
        return r;
    }
    // OpenFOAM's fixedValue needs no autoMap of its own -- its VALUE is the field. brae keeps the file's
    // per-face list apart from the evaluated value, so the list is mapped here too or evaluate() reads a
    // stale one.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        if (!uniform_) mapFieldThrough(values_, pm, T{});
    }

private:
    bool           uniform_;
    T              uniformValue_;
    std::vector<T> values_;
};

// uniformFixedValue whose uniformValue is `{ type expression; ... }` (OF PatchFunction1Types::PatchExprField):
// a fixedValue whose per-face value is re-evaluated from the registered fields at every updateCoeffs.
// Seeded from the file's `value`, as OpenFOAM's constructor is when the entry carries one
// (uniformFixedValueFvPatchField.C dictionary constructor: readValueEntry, else evaluate()); the factory
// refuses the entry-less form rather than evaluating the expression at construction over fields brae
// has not built yet. Scalar only: the evaluator carries vectors no further than mag().
template <typename T>
class UniformFixedValueExprPatchField : public FixedValuePatchField<T>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly. The expression is per-PATCH; the per-face result
    // it writes is values_, which that base maps.
    UniformFixedValueExprPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        PatchExprSpec spec)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)), fn_(std::move(spec))
    {}
    void updateFromPatchExpression(const PatchExprContext& ctx, scalar arg) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            // operator== on a fixedValue patch replaces the STORED value (setStoredValues), which the
            // evaluate() that follows in OpenFOAM's Tw.evaluate() then exposes.
            this->setStoredValues(fn_.value(arg, ctx, this->patch_.size));
        }
    }
    const PatchExprFunction1* patchExpression() const override { return &fn_; }
private:
    PatchExprFunction1 fn_;
};

// totalPressure (incompressible, rho=none/psi=none): a fixedValue p whose value is recomputed each step from the patch
// velocity and the boundary flux:  p_b = p0 - 0.5*neg(phi_b)*magSqr(U_b)   (OF totalPressureFvPatchScalarField).
// Inflow (phi<0): p = p0 - 0.5|U|^2 (static = total - dynamic head); outflow (phi>=0): p = p0. The host build uses p0
// as the fixedValue base (value() = p0); the DEVICE recomputes the per-face refValue each step (deviceUpdateTotalPressure).
// bcCategory()=7 marks the face for the device builder. Pressure (scalar) only.
template <typename T>
class TotalPressurePatchField : public FixedValuePatchField<T>
{
public:
    // The VALUE and p0 arrive separately, as OpenFOAM's dictionary constructor keeps them: the patch
    // value is the `value` entry when the file carries one and p0 otherwise
    // (totalPressureFvPatchScalarField.C:69-73 readValueEntry, else operator=(p0_);
    // uniformTotalPressureFvPatchScalarField.C:70-75 the same). One slot used to serve both, seeded from
    // p0, so a RESTART from OpenFOAM's written directory started the inlet at p0 (100200 on rhoTP) where
    // OpenFOAM's continuation reads the written value (100094.86): the first momentum assembly after the
    // restart saw a different grad(p) and both arms read U 1.1e-01 against OpenFOAM at t = 2 (queue 20).
    TotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        T valueUval,
        std::vector<T> valueVals,
        bool p0Uniform,
        T p0Uval,
        std::vector<T> p0Vals)
        : FixedValuePatchField<T>(p, valueUniform, valueUval, valueVals)
    {
        // p0 from the CONSTRUCTOR'S OWN DATA -- never this->value(): value_ is filled by evaluate(),
        // which has not run at construction, so capturing it here stored an EMPTY p0 and every update
        // ran p = 0 - 0.5*rho*|U|^2 (measured -14.52 Pa on a 100050 Pa totalPressure inlet at
        // iteration 1 -- the whole rhoTP divergence, hidden because the DEVICE arm reads its own p0
        // buffer and the only tp gate ran that arm).
        p0_.resize(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
            p0_[static_cast<std::size_t>(i)] =
                p0Uniform ? p0Uval
                          : (static_cast<std::size_t>(i) < p0Vals.size() ? p0Vals[static_cast<std::size_t>(i)] : T{});
    }
    int bcCategory() const override { return 7; }                   // device: totalPressure (per-step refValue)
    // The REFERENCE this patch blends from is p0, not its current value: the device projection reads
    // refValues() into its p0 buffer (device_boundary.cuh), and value() is the written value on a restart.
    std::vector<T> refValues() const override { return p0_; }

    void updateFromFlux(const std::vector<scalar>& phip) override { phi_ = phip; }

    // OF totalPressureFvPatchScalarField::updateCoeffs, the psiName_ == "none" branch, which is the one a
    // compressible case takes unless it names psi:  operator==(p0p - 0.5*rho*(neg(phip))*magSqr(Up)).
    // neg(phi) is 1 for INFLOW (phi < 0) and 0 otherwise, so an outflow face sits at p0 exactly.
    void updateFromPatchVelocity(
        const std::vector<vector>& Ub,
        const std::vector<vector>& /*Ucell*/,
        const std::vector<scalar>& rhob) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const label n = this->patch_.size;
            if (n == 0 || p0_.empty()) return;
            std::vector<T> v(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const scalar p0 = i < (label)p0_.size() ? p0_[i] : p0_.back();
                const bool inflow = i < (label)phi_.size() && phi_[i] < scalar(0);
                scalar u2 = 0;
                if (inflow && i < (label)Ub.size())
                    u2 = Ub[i].x*Ub[i].x + Ub[i].y*Ub[i].y + Ub[i].z*Ub[i].z;
                // rho defaults to 1 when the caller supplies none, which is OF's INCOMPRESSIBLE form
                // (dimensions p/rho). A compressible caller must pass rho: the two differ by a factor of
                // rho, and on rhoTP that is ~1.2.
                const scalar rw = i < (label)rhob.size() ? rhob[i] : scalar(1);
                v[i] = p0 - scalar(0.5) * rw * (inflow ? scalar(1) : scalar(0)) * u2;
            }
            this->setStoredValues(std::move(v));
        }
    }

    // totalPressureFvPatchScalarField::autoMap (:161-168): the fixedValue base, then `p0_`. `phi_` is not
    // mapped by OpenFOAM and is not state: updateFromFlux overwrites it from the live flux at every
    // updateCoeffs, so it is only RESIZED here.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        FixedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(p0_, pm, T{});
        phi_.assign(static_cast<std::size_t>(this->patch_.size), scalar(0));
    }

    std::vector<T> mappedP0() const override { return p0_; }

    void setMappedP0(const std::vector<T>& v) override { p0_ = v; }

private:
    std::vector<T>      p0_;
    std::vector<scalar> phi_;
};

// surfaceNormalFixedValue / uniformNormalFixedValue (velocity U only): U_b = refValue * face_normal
// (OF surfaceNormalFixedValueFvPatchVectorField: refValue_*patch().nf()). refValue is a SCALAR (signed normal-velocity
// magnitude; <0 = inflow). A plain fixedValue once built, the normals are geometric, refValue is constant for steady;
// any time-`ramp`/Function1 is ignored (the converged value, ramp->1 at endTime). Vector field only. bcCategory()=1.
class SurfaceNormalFixedValuePatchField : public FixedValuePatchField<vector>
{
public:
    SurfaceNormalFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals)
        : FixedValuePatchField<vector>(p, false, vector{}, build(p, uniform, uval, vals)),
          refValue_(expand(p, uniform, uval, vals)) {}

    // THE PER-FACE SCALAR IS KEPT. OpenFOAM stores `refValue_` (a scalarField) and re-forms the vector as
    // `refValue_*patch().nf()` at EVERY updateCoeffs (surfaceNormalFixedValueFvPatchVectorField.C:155-166),
    // so its autoMap maps the SCALAR (`refValue_.autoMap(mapper)`, .C:131-135) and the normals come from
    // the patch as it then is.
    //
    // THIS CLASS USED TO DISCARD IT: build() multiplied by p.nf once at construction and kept only the
    // product, so the value could never be re-formed against a normal that had changed. Be exact about what
    // that costs, because the easy claim is the wrong one -- hexRef8 splits a boundary face into COPLANAR
    // children with the identical unit normal, so under pure refinement the mapped product and a re-formed
    // one are the same number and no refinement fixture can witness the difference. What the discarded
    // scalar cost is any change that MOVES the patch: a mesh whose points move gives every face a new nf,
    // and nothing here could rebuild the value from it. The evaluate() below is where OpenFOAM's
    // per-assembly re-form now lives, and that is what makes keeping the scalar worth anything.
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues evaluates, which lands back here; the inner call is the fixedValue's own
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(form());
        storing_ = false;
        // the update has replaced the file's value (startFromValue)
        startPending_ = false;
    }

    // uniformNormalFixedValue's `value` entry. OpenFOAM's dictionary constructor reads it and evaluates only without one
    // (uniformNormalFixedValueFvPatchVectorField.C:56-63, readValueEntry), so createPhi's flux and validate()'s grad(U)
    // read it, and the condition's refValue*nf replaces it at the first fvMatrix on U (fvMatrix.C:396). Never given for
    // surfaceNormalFixedValue: its constructor forms refValue*nf whatever the file says
    // (surfaceNormalFixedValueFvPatchVectorField.C:57-68). MEASURED on the bc_rows channel (uniformValue -12 against a
    // value (10 0 0)): simpleFoam p 6.6e-03 and pimpleFoam k 2.3e-04 from OpenFOAM at step 20 when the formed value
    // stood from the start, 2e-11 with the value entry set to the formed one (Arrhenius 6698956, 6700367).
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formed value from the start, as before.
    void setStartValue(std::vector<vector> v)
    {
        startValue_ = std::move(v);
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        firstUpdate_ = form();
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<vector>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }
    // the per-face scalar as it stands (refValue_ / refValueFunc_'s values), for a writer
    const std::vector<scalar>& normalRefValue() const { return refValue_; }
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        FixedValuePatchField<vector>::autoMap(pm, internal);
        // ZERO on an unmapped face, which is OpenFOAM's own choice rather than this port's: its mapping
        // constructor sets `refValue_(ptf.refValue_, mapper, pTraits<scalar>::zero)` (.C:70-95, with its own
        // comment on why), so such a face ends at 0*nf = 0 -- NOT at the internal value the base map would
        // otherwise leave. hexRef8 refinement is a direct map with no unmapped faces, so this branch is
        // reached only by another kind of change.
        mapFieldThrough(refValue_, pm, scalar(0));
        // AND NOTHING ELSE. The value is NOT re-formed here, because OpenFOAM does not re-form it here:
        // its autoMap maps value_ and refValue_ and stops, and the product is rebuilt at the next
        // updateCoeffs -- which is the evaluate() above. Re-forming inside the map would make brae's
        // post-map state differ from OpenFOAM's in exactly the window a mapper gate reads.
    }

private:
    static std::vector<scalar> expand(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        const std::vector<scalar>& vals)
    {
        std::vector<scalar> r(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            r[static_cast<std::size_t>(i)] =
                uniform ? uval : (i < (label)vals.size() ? vals[static_cast<std::size_t>(i)] : scalar(0));
        }
        return r;
    }
    static std::vector<vector> build(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        const std::vector<scalar>& vals)
    {
        std::vector<vector> v(p.size);
        for (label i = 0; i < p.size; ++i)
            v[i] = (uniform ? uval : (i < (label)vals.size() ? vals[i] : scalar(0))) * p.nf[i];
        return v;
    }

    std::vector<vector> form() const
    {
        std::vector<vector> v = formUnramped();
        if (ramped_)
        {
            for (vector& x : v)
            {
                x = x * rampFactor_;
            }
        }
        return v;
    }

public:
    // refValue*nf before the ramp: what the driver multiplies by ramp(t) at every update of U
    std::vector<vector> formUnramped() const
    {
        std::vector<vector> v(static_cast<std::size_t>(this->patch_.size));
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            v[k] = this->patch_.nf[k] * ((k < refValue_.size()) ? refValue_[k] : scalar(0));
        }
        return v;
    }
    // The `ramp` Function1's value at the time the driver evaluates it: OpenFOAM's constructor multiplies by
    // ramp(startTime) (surfaceNormalFixedValueFvPatchVectorField.C:63-65) and updateCoeffs by ramp(t), after
    // the product refValue*nf (tvalues.ref() *= ramp). The value is re-formed here at once.
    void setRampFactor(scalar f)
    {
        ramped_ = true;
        rampFactor_ = f;
        storing_ = true;
        this->setStoredValues(form());
        storing_ = false;
    }

private:
    bool storing_ = false;
    bool ramped_ = false;
    scalar rampFactor_ = 1;
    std::vector<scalar> refValue_;   // per face, as OpenFOAM keeps it
    std::vector<vector> startValue_;    // uniformNormalFixedValue's `value` entry, empty without one
    std::vector<vector> firstUpdate_;   // refValue*nf, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// flowRateInletVelocity (OF flowRateInletVelocityFvPatchVectorField). The default (extrapolateProfile
// false) branch is, verbatim from updateValues():
//
//     avgU = -flowRate / gSum(rho*patch().magSf());   operator==(avgU*n)      n = patch().nf() (OUTWARD)
//
// so a POSITIVE flow rate gives inflow, because n points out of the domain. Two branches, selected by
// which key the dict carries (updateCoeffs()):
//   volumetricFlowRate -> rho == 1, the sum is pure area and the value is GEOMETRIC (never changes);
//   massFlowRate       -> rho is the registered rho patch field, so the value moves with the solution
//                         and must be recomputed every outer iteration (bcCategory 9 does that).
// rhoInlet is NOT an override: OF uses it only when no rho field is registered. rhoSimpleFoam registers
// one, so it is the seed here and the live rho takes over on the first update.
class FlowRateInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly, and OpenFOAM overrides none either -- its members
    // are five per-patch numbers and words. The per-face profile is rebuilt from the rate, magSf and nf at
    // every assembly (flowRateInletVelocityFvPatchVectorField.C:196), and the density it needs is an
    // argument this class throws on rather than a told value it keeps.
    // The patch VALUE starts as the case's own `value` entry, exactly as OF does. OF's
    // flowRateInletVelocity is a fixedValue whose value is only replaced when updateCoeffs() first runs --
    // which happens when the momentum equation is assembled, i.e. AFTER createFields.H has already built
    // phi from the seeded field. On angledDuct (`value uniform (0 0 0)`, massFlowRate 0.1) that makes OF's
    // inlet mass flux EXACTLY 0 in the first momentum equation and -0.1 from the second onward (measured).
    //
    // brae used to compute avgU*n here, in the constructor, so its very first flux was already -0.1. Every
    // coefficient agreed (sum|iC| to 8 s.f., avgU to 5 s.f.) but the convective boundaryCoeffs did not:
    // OF's bC = -phi_b*U_b vanishes at iteration 1 while brae's did not, leaving sum|bC| 303x apart.
    //
    // A TIME-DEPENDENT RATE (a `coded` Function1) has no value to build with before a time is known, so
    // the placeholder is a zero inlet instead; the invariant on build() below is what makes that safe --
    // updateAtConstruction replaces it on the drivers that carry a time, and every other driver reads the
    // rate through flowRateValue(), which refuses.
    FlowRateInletVelocityPatchField(
        const FvPatch& p,
        Function1 flowRate,
        bool isMass,
        scalar rhoInlet,
        bool valueUniform,
        const vector& uniformValue,
        const std::vector<vector>& values)
        : FixedValuePatchField<vector>(
              p,
              // OF's dict constructor: if the case gives a `value`, that IS the starting field; if it does
              // not, OF calls evaluate() -> updateCoeffs() and starts from the computed avgU*n
              // (flowRateInletVelocityFvPatchVectorField.C). Both branches matter and they differ per case:
              // angledDuct gives `value uniform (0 0 0)` (so OF's first inlet flux is 0), squareBend gives
              // no value at all (so OF's first inlet flux is already -mdot). Taking only the first branch
              // segfaulted squareBend on an empty value list; taking only the second was the 303x bC error.
              (valueUniform || !values.empty()) ? valueUniform : false,
              uniformValue,
              (valueUniform || !values.empty())
                  ? values
                  : build(p, flowRate.isConstant() ? flowRate.value(0) : scalar(0), isMass, rhoInlet)),
          isMass_(isMass),
          flowRate_(std::move(flowRate)),
          rhoInlet_(rhoInlet),
          hadValue_(valueUniform || !values.empty())
    {}

    void updateAtConstruction(
        const std::vector<scalar>& rhop,
        scalar                     time = std::numeric_limits<scalar>::quiet_NaN()) override
    {
        if (hadValue_) return;      // OF keeps the case's `value` until the first momentum assembly
        updateFromDensity(rhop, time);
    }
    // 9 = flowRateInletVelocity: refValue recomputed per step from the live boundary rho (mass form only).
    // 9 stays the MASS form's category, because five drivers key on it to mean exactly that and only
    // the OF-mirror device path has been taught the volumetric divisor. isFlowRateInlet() is the
    // question a driver should ask; see the base class.
    int bcCategory() const override { return isMass_ ? 9 : 1; }
    scalar flowRateValue() const override
    {
        if (!flowRate_.isConstant())
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name + "': the flow rate is a `" +
                flowRate_.typeName() + "` Function1, which OpenFOAM evaluates at the current time at every "
                "updateCoeffs. This driver takes the rate as ONE number for the whole run; only the "
                "rhoSimpleFoam OF-mirror arms (BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda) evaluate it per "
                "iteration. Refusing rather than freezing it.");
        return flowRate_.value(0);
    }
    scalar flowRateAt(scalar time) const override
    {
        if (flowRate_.isConstant()) return flowRate_.value(0);
        if (time != time)
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name + "': the flow rate is a `" +
                flowRate_.typeName() + "` Function1 of time and the caller supplied no time. Refusing rather "
                "than evaluating it at an invented one.");
        return flowRate_.value(time);
    }
    bool isFlowRateInlet() const override { return true; }
    bool flowRateIsMass()  const override { return isMass_; }
    scalar flowRateRhoInlet() const override { return rhoInlet_; }
    // the registered field a mass rate divides by, `rho` unless the entry names one the driver carries (flowRateDensity)
    const std::string& densityField() const { return densityField_; }
    void setDensityField(const std::string& name) { densityField_ = name; }
    bool flowRateHadValue()   const override { return hadValue_; }
    const char* patchName()   const override { return this->patch_.name.c_str(); }

    // OF updateValues(rho), verbatim. Called where OpenFOAM calls updateCoeffs -- when the momentum
    // equation is assembled -- so the inlet moves with the solution instead of staying at the seed the
    // constructor built. The VOLUMETRIC branch is recomputed too: OF passes one{} rather than skipping,
    // which matters when a case supplies both `volumetricFlowRate` and a `value` that disagrees with it.
    void updateFromDensity(
        const std::vector<scalar>& rhop,
        scalar                     time = std::numeric_limits<scalar>::quiet_NaN()) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        // REFUSE rather than treat a missing density as 1. Silently using the volumetric form for a
        // massFlowRate inlet rescales the whole inlet by rho, which is the shape of the angledDuct defect.
        if (isMass_ && rhop.size() < static_cast<std::size_t>(n))
        {
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name
                + "': massFlowRate needs rho on every face of the patch, and was given fewer. "
                  "Refusing rather than falling back to a density this case did not ask for.");
        }
        scalar sumRhoA = 0.0;
        for (label i = 0; i < n; ++i)
        {
            sumRhoA += (isMass_ ? rhop[i] : scalar(1)) * this->patch_.magSf[i];
        }
        if (!(sumRhoA > 0.0))
        {
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name
                + "': gSum(rho*magSf) is not positive, so no inlet velocity can be formed from the "
                  "prescribed flow rate.");
        }
        // flowRate_->value(t) at THIS updateCoeffs (flowRateInletVelocityFvPatchVectorField.C:201-237).
        const scalar avgU = -flowRateAt(time) / sumRhoA;
        std::vector<vector> v(n);
        for (label i = 0; i < n; ++i) v[i] = avgU * this->patch_.nf[i];
        this->setStoredValues(std::move(v));
    }

private:
    bool      isMass_;
    Function1 flowRate_;
    // Kept, not just forwarded to build(): the DEVICE drivers need it, because on an incompressible solver
    // no rho field is registered and rhoInlet IS OpenFOAM's divisor (.C:233).
    scalar rhoInlet_ = -1.0;
    bool   hadValue_ = false;
    std::string densityField_ = "rho";

    static std::vector<vector> build(
        const FvPatch& p,
        scalar flowRate,
        bool isMass,
        scalar rhoInlet)
    {
        // gSum(rho*magSf). Volumetric -> rho = 1, which is what OpenFOAM uses too (one{}, .C:208-210),
        // so that branch is exact. Mass -> a PLACEHOLDER (rhoInlet if the case gave one, else 1),
        // because this runs while U is being read and no solver has registered a density yet, whereas
        // OpenFOAM's constructor evaluates against the rho createFields.H built before U.
        //
        // THE INVARIANT EVERY CONSUMER OWES: a mass-form placeholder must be REPLACED before it can
        // reach an answer, or the case must be REFUSED. The compressible drivers replace it (their
        // construction re-seed, and updateFlowRateInlets at every momentum assembly); the incompressible
        // ones refuse when there is no positive rhoInlet, which is exactly where OpenFOAM FatalErrors.
        // simpleFoam v2 did neither for a while -- no flow-rate code and no refusal -- and ran
        // validation/incFR at the file's seed, 3.28e-02 off OpenFOAM. Do not add a consumer that only
        // reads this.
        const scalar rhoSeed = (!isMass) ? scalar(1) : (rhoInlet > 0.0 ? rhoInlet : scalar(1));
        scalar sumRhoA = 0.0;
        for (label i = 0; i < p.size; ++i) sumRhoA += rhoSeed * p.magSf[i];
        const scalar avgU = (sumRhoA > 0.0) ? -flowRate / sumRhoA : scalar(0);
        std::vector<vector> v(p.size);
        for (label i = 0; i < p.size; ++i) v[i] = avgU * p.nf[i];
        return v;
    }
};

// timeVaryingMappedFixedValue: a fixedValue whose per-face value is the external boundaryData profile
// MAPPED onto the faces. The DEFAULT mapping is OF's PLANAR Delaunay interpolation
// (pointToPointPlanarInterpolation -- planar_interpolation.cuh transcribes the pipeline: the perturbation
// by the entry's `perturb`, geompack's triangulation, the nearest-feature weights);
// `mapMethod nearest` selects the matchPoints copy this class used to run for EVERYTHING. That
// substitution's old justification ("exact when the data is finer than the mesh") was FALSE on the
// case it named: pitzDailyExptInlet's 70 points are 35 y-stations duplicated at two z, OF
// interpolates linearly in y, nearest staircases to the closest station. A constant `offset` is added
// after mapping (MappedFile.C:743-747). bcCategory()=1. Scalar (k/epsilon) and vector (U).
template <typename T>
class TimeVaryingMappedPatchField : public FixedValuePatchField<T>
{
public:
    // `startValue` is the dictionary's `value`, empty when it has none. OpenFOAM's dictionary constructor takes it when
    // present and maps only at the first updateCoeffs (timeVaryingMappedFixedValueFvPatchField.C:69-76, `if
    // (!this->readValueEntry(dict)) evaluate()`), so until the field's first assembly every reader -- createPhi's flux, a
    // turbulence model's validate(), a `calculated` nut built from it, grad(p) in the first UEqn -- sees the file's
    // value. MEASURED on pimpleFoam/LES/surfaceMountedCube: its nuTilda inlet says `value $internalField`; mapping at
    // construction put the start-up inlet nut and so the first UEqn 2.2e-05 (U) from OpenFOAM, exact with the entry
    // removed (Arrhenius 6020932).
    // The patch is still CONSTRUCTED mapped, as before: a solver that never hands the mapped values over would otherwise
    // hold the file's value for good. A solver that does -- DeviceSimpleSolver, at each field's first update
    // (applyMappedStart) -- calls startFromValue() on the fields it builds, before anything reads them.
    // CONTROL BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1: startFromValue does nothing, the mapping at construction as before.
    // perturb: the entry's `perturb` (MappedFile.C:48; planarInterp::defaultPerturb when absent), which the planar
    // mapping perturbs the boundaryData points by before triangulating them
    // setAverage/average: the entry's setAverage and the values file's average (MappedFile.C:47, :370-374), the mapped
    // values scaled (or shifted) to it before the offset is added (MappedFile.C:697-747, enforceAverage)
    TimeVaryingMappedPatchField(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals,
        bool nearest,
        scalar perturb,
        bool hasOffset,
        const T& offset,
        const std::vector<T>& startValue = {},
        bool setAverage = false,
        const T& average = T{})
        : FixedValuePatchField<T>(p, false, T{},
                                  applyOffset(enforceAverage(p,
                                                             nearest ? mapNearest(p, pts, vals)
                                                                     : mapPlanar(p, pts, vals, perturb),
                                                             setAverage,
                                                             average),
                                              hasOffset, offset)),
          pts_(pts),
          vals_(vals),
          nearest_(nearest),
          perturb_(perturb),
          hasOffset_(hasOffset),
          offset_(offset),
          startValue_(startValue.size() == static_cast<std::size_t>(p.size) ? startValue : std::vector<T>()),
          setAverage_(setAverage),
          average_(average)
    {
    }

    // the file's value, standing until the first update, for a solver that hands the mapped values over then
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_MAPPED_AT_CONSTRUCTION") != nullptr;
        if (atConstruction || startValue_.empty() || startPending_)
        {
            return;
        }
        mapped_ = this->value();
        this->setStoredValues(startValue_);
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<T>& mappedValues() const { return startPending_ ? mapped_ : this->value(); }
    const std::vector<T>& firstUpdateValues() const override { return mappedValues(); }
    void takeMapped()
    {
        if (startPending_)
        {
            this->setStoredValues(mapped_);
            startPending_ = false;
        }
    }

    // THE SAMPLE TABLE IS KEPT so the profile can be re-interpolated at the CHILDREN's face centres,
    // which is what OpenFOAM's own autoMap achieves by throwing the interpolator away:
    // MappedFile<Type>::autoMap (MappedFile.C:228-248) maps the sample values and then
    // `filterFieldPtr_.reset(nullptr); mapperPtr_.reset(nullptr); sampleIndex_ = labelPair(-1,-1);`,
    // so the NEXT value() rebuilds pointToPointPlanarInterpolation against the patch as it then is.
    //
    // THIS CLASS USED TO RETAIN NOTHING. It interpolated once in the constructor, kept only the result,
    // and answered TRUE by inheriting FixedValuePatchField's autoMapComplete -- so a refinement gave each
    // child its parent's sampled value, a staircase of the parent's faces instead of the profile read at
    // the child's own centre. On a graded inlet profile (pitzDailyExptInlet is 35 y-stations) that is a
    // first-order error in exactly the direction refinement was asked to remove.
    // The re-interpolation is DEFERRED to the next evaluate, not done in the map, because that is where
    // OpenFOAM does it: autoMap resets the interpolator and the next value() -- reached from updateCoeffs --
    // rebuilds it. Doing it inside the map would make brae's post-map state differ from OpenFOAM's, which is
    // what a mapper gate reads. This flag is brae's mapperPtr_.
    // ...but the time table below is not re-interpolated through a mesh change: refused there
    bool autoMapComplete() const override { return !hasTimeTable(); }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        FixedValuePatchField<T>::autoMap(pm, internal);
        interpDirty_ = true;
    }

    // MORE THAN ONE boundaryData TIME. MappedFile<Type>::value(x) (MappedFile.C:655-757) maps each bracketing time's sample
    // values onto the faces (checkTable, :585-652, with the one interpolator built at :536-562) and interpolates them
    // linearly in x, the run's time (timeVaryingMappedFixedValueFvPatchField.C:171-190), beyond the last time holding the
    // last; then adds the offset (:743-747). setTimeTable maps every time once, on the patch as constructed, and puts the
    // value at the start time in place of the earliest time's (the dictionary constructor's evaluate() when the entry has
    // no `value`, timeVaryingMappedFixedValueFvPatchField.C:69-76; startFromValue still puts the file's `value` back). Only
    // a driver that calls valueAt at every update of the field may build one (the reader refuses the table elsewhere,
    // timeVaryingMappedTableFields).
    // averages: each time's file average under setAverage (MappedFile.C:370-374, sampleAverage_), empty without it
    void setTimeTable(
        const std::vector<scalar>& times,
        const std::vector<std::vector<T>>& sampleValues,
        scalar startTime,
        const std::vector<T>& averages = {})
    {
        if (times.size() != sampleValues.size() || times.size() < 2)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': a time table "
                                     "needs two or more times, each with its values.");
        }
        if (setAverage_ && averages.size() != times.size())
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': setAverage "
                                     "with a time table needs every time's average (MappedFile.C:370-374).");
        }
        times_ = times;
        averages_ = averages;
        faceValues_.clear();
        for (const std::vector<T>& v : sampleValues)
        {
            if (v.size() != pts_.size())
            {
                throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': a "
                                         "boundaryData time holds " + std::to_string(v.size()) + " values for "
                                         + std::to_string(pts_.size()) + " points (MappedFile.C:321-328 stops there).");
            }
            faceValues_.push_back(nearest_ ? mapNearest(this->patch_, pts_, v) : mapPlanar(this->patch_, pts_, v, perturb_));
        }
        this->setStoredValues(valueAt(startTime));
    }
    bool hasTimeTable() const
    {
        return times_.size() > 1;
    }
    // MappedFile::value(x) on the mapped table: instant::findRange (instant.C:60-94), the last time not above x and the next
    // one; below the first a fatal error (MappedFile.C:593-605); s = (x - beg)/(end - beg), (1 - s)*first + s*second,
    // field by field as OpenFOAM's operators round them; then the offset
    std::vector<T> valueAt(scalar x) const
    {
        label lo = -1;
        for (std::size_t k = 0; k < times_.size(); ++k)
        {
            if (x < times_[k])
            {
                break;
            }
            lo = static_cast<label>(k);
        }
        if (lo < 0)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': no sampling "
                                     "values at time " + std::to_string(x) + ", before the first boundaryData time "
                                     "(MappedFile.C:593-605 stops there).");
        }
        std::vector<T> fld;
        // the wanted average, interpolated as the values are (MappedFile.C:671-690)
        T wanted{};
        if (static_cast<std::size_t>(lo) + 1 >= times_.size())
        {
            fld = faceValues_[static_cast<std::size_t>(lo)];
            if (setAverage_)
            {
                wanted = averages_[static_cast<std::size_t>(lo)];
            }
        }
        else
        {
            const scalar beg = times_[static_cast<std::size_t>(lo)];
            const scalar end = times_[static_cast<std::size_t>(lo) + 1];
            const scalar s = (x - beg)/(end - beg);
            const std::vector<T>& a = faceValues_[static_cast<std::size_t>(lo)];
            const std::vector<T>& b = faceValues_[static_cast<std::size_t>(lo) + 1];
            fld.resize(a.size());
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                const T first = (scalar(1) - s)*a[i];
                const T second = s*b[i];
                fld[i] = first + second;
            }
            if (setAverage_)
            {
                const T first = (scalar(1) - s)*averages_[static_cast<std::size_t>(lo)];
                const T second = s*averages_[static_cast<std::size_t>(lo) + 1];
                wanted = first + second;
            }
        }
        return applyOffset(enforceAverage(this->patch_, std::move(fld), setAverage_, wanted), hasOffset_, offset_);
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (interpDirty_)
        {
            interpDirty_ = false;
            // both helpers read patch_.Cf, which is already the children's: the refine driver assigns the
            // new patch geometry before it maps the carried fields
            this->setStoredValues(
                applyOffset(enforceAverage(this->patch_,
                                           nearest_ ? mapNearest(this->patch_, pts_, vals_)
                                                    : mapPlanar(this->patch_, pts_, vals_, perturb_),
                                           setAverage_,
                                           average_),
                            hasOffset_,
                            offset_));
            return;   // setStoredValues evaluated already
        }
        FixedValuePatchField<T>::evaluate(internal);
    }

private:
    static std::vector<T> applyOffset(std::vector<T> v, bool has, const T& off)
    {
        if (has) for (T& x : v) x = x + off;
        return v;
    }
    static scalar magOf(const T& v)
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            return std::fabs(v);
        }
        else
        {
            return mag(v);
        }
    }
    // MappedFile<Type>::value's setAverage (MappedFile.C:697-740), on face values (faceValues true,
    // timeVaryingMappedFixedValueFvPatchField.C:58-66): averagePsi = gSum(magSf*fld)/gSum(magSf), the sums in face order as
    // gSum's; then fld scaled by mag(wanted)/mag(averagePsi), or, when mag(averagePsi) < VSMALL, shifted by
    // wanted - averagePsi. No half-average switch, unlike mappedPatchFieldBase's. CONTROL
    // BRAE_CONTROL_TVM_SET_AVERAGE_OFF=1: setAverage read and never applied (the fail-proof of
    // tests/bc_rows/rows_map.py's U_inlet_setAverage arm of timeVaryingMappedFixedValue_variants)
    static std::vector<T> enforceAverage(
        const FvPatch& p,
        std::vector<T> fld,
        bool setAverage,
        const T& wanted)
    {
        static const bool off = std::getenv("BRAE_CONTROL_TVM_SET_AVERAGE_OFF") != nullptr;
        if (!setAverage || off)
        {
            return fld;
        }
        if (p.magSf.size() < fld.size())
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + p.name + "': setAverage needs the "
                                     "patch's face areas.");
        }
        T sum{};
        scalar sumA = 0;
        for (std::size_t i = 0; i < fld.size(); ++i)
        {
            const T w = p.magSf[i]*fld[i];
            sum = sum + w;
        }
        for (std::size_t i = 0; i < fld.size(); ++i)
        {
            sumA += p.magSf[i];
        }
        const T averagePsi = sum/sumA;
        // doubleScalarVSMALL (doubleScalar.H)
        if (magOf(averagePsi) < 1.0e-300)
        {
            const T shift = wanted - averagePsi;
            for (T& x : fld)
            {
                x = x + shift;
            }
        }
        else
        {
            const scalar scale = magOf(wanted)/magOf(averagePsi);
            for (T& x : fld)
            {
                x = x*scale;
            }
        }
        return fld;
    }
    // MappedFile.C:537-549 (the boundaryData branch of checkTable, :491-562) builds the interpolator on the
    // patch's face centres; interpolate is pointToPointPlanarInterpolationTemplates.C:51-80, which reads one,
    // two or three stencil entries
    static std::vector<T> mapPlanar(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals,
        scalar perturb)
    {
        const std::vector<vector> dst(p.Cf.begin(), p.Cf.begin() + p.size);
        const std::vector<planarInterp::Weights> W = planarInterp::planarWeights(pts, dst, perturb);
        return planarInterp::interpolate(W, vals);
    }
    static std::vector<T> mapNearest(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals)
    {
        std::vector<T> v(p.size);
        for (label i = 0; i < p.size; ++i)
        {
            const vector& c = p.Cf[i];
            scalar best = 1e300;
            label bj = 0;
            for (std::size_t j = 0; j < pts.size(); ++j)
            {
                const scalar dx = c.x - pts[j].x, dy = c.y - pts[j].y, dz = c.z - pts[j].z;
                const scalar d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best)
                {
                    best = d2;
                    bj = (label)j;
                }
            }
            v[i] = vals.empty() ? T{} : vals[bj];
        }
        return v;
    }

    // the boundaryData sample table, kept for the re-interpolation above
    bool                interpDirty_ = false;
    std::vector<vector> pts_;
    std::vector<T>      vals_;
    bool                nearest_;
    scalar              perturb_;
    bool                hasOffset_;
    T                   offset_;
    std::vector<T>      startValue_;           // the dictionary's `value`, empty when it has none
    std::vector<T>      mapped_;               // the mapped values while the file's value stands (startPending_)
    bool                startPending_ = false;
    // setAverage and the single time's file average (the earliest time's; the table's are in averages_)
    bool                setAverage_ = false;
    T                   average_{};
    // the time table (setTimeTable): the boundaryData times, ascending, and each one's values mapped onto the faces
    std::vector<scalar>         times_;
    std::vector<std::vector<T>> faceValues_;
    std::vector<T>              averages_;
};

// startFromValue on every patch of a field's patch list (fvPatchField::startFromValue): the file's value back on each
// condition that reads it in OpenFOAM's dictionary constructor and that brae evaluated at construction --
// timeVaryingMappedFixedValue, uniformNormalFixedValue, rotatingWallVelocity -- until the solver's first update of
// the field. Only a driver that hands firstUpdateValues() over at that update may call it (DeviceSimpleSolver's two,
// simpleFoam and pimpleFoam); any other would hold the file's value for good.
template <typename T, typename PatchList>
inline void startMappedFromValue(PatchList& boundary)
{
    for (auto& pf : boundary)
    {
        static_cast<fvPatchField<T>*>(pf.get())->startFromValue();
    }
}

// startFromValue on the patches of a field that keep their file value until its first evaluate
// (fvPatchField::keepsFileValue: uniformFixedGradient, uniformMixed) and on no other: for a driver that holds those on a
// field whose mapped and normal-ramp starts it does not hand over (rhoSimpleFoam's T, held through the energy boundary)
template <typename T, typename PatchList>
inline void startHeldFromValue(PatchList& boundary)
{
    for (auto& pf : boundary)
    {
        fvPatchField<T>* f = static_cast<fvPatchField<T>*>(pf.get());
        if (f->keepsFileValue())
        {
            f->startFromValue();
        }
    }
}

// zeroGradient: boundary value == adjacent internal cell value.
template <typename T>
class ZeroGradientPatchField : public fvPatchField<T>
{
public:
    explicit ZeroGradientPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);
    }
    bool fixesValue() const override { return false; }
    // the cells' values again
    bool evaluateRepeats() const override { return true; }
    // OF zeroGradientFvPatchField::snGrad() returns a ZERO field (its .H), not a difference between a
    // stored value and the cell: identically zero even when the cell has moved since the last evaluate.
    std::vector<T> snGrad(const std::vector<T>&) const override
    {
        return std::vector<T>(static_cast<std::size_t>(this->patch_.size), T{});
    }
    // no per-face state: the base's map and its zero-gradient fill are the whole of it
    bool autoMapComplete() const override { return true; }

};

// fixedInternalValue: zeroGradient in every coefficient and evaluate (it derives from zeroGradientFvPatchField and adds
// one member, fixedInternalValueFvPatchField.H), and a manipulateMatrix that holds the patch's cells at their current
// values, `matrix.setValues(patch().faceCells(), patchInternalField())` (fixedInternalValueFvPatchField.C:93-101). Only an
// equation that calls fvMatrix::boundaryManipulate (fvMatrix.C:1267-1276) reaches it, and among the equations brae solves
// those are the epsilon and omega equations of the RAS models (kOmegaSSTBase.C:592, kEpsilon.C:267). Everywhere else it is
// zeroGradient exactly. A solver that takes it on epsilon or omega builds the cells' mask with fixedInternalValueCells and
// sets the values there itself; one that does not refuses it by name (refuseFixedInternalValue).
template <typename T>
class FixedInternalValuePatchField : public ZeroGradientPatchField<T>
{
public:
    explicit FixedInternalValuePatchField(const FvPatch& p) : ZeroGradientPatchField<T>(p) {}
};

// 1 on every cell next to one of the field's fixedInternalValue patches, 0 elsewhere: the cells its manipulateMatrix holds.
// Empty when the field has none. CONTROL BRAE_CONTROL_FIXED_INTERNAL_VALUE_UNHELD=1: empty always, the patches run as the
// zeroGradient they derive from (the rows' wrong form)
template <typename T, typename Boundary>
std::vector<label> fixedInternalValueCells(
    const Boundary& boundary,
    const std::vector<FvPatch>& fvp,
    label nCells)
{
    static const bool unheld = std::getenv("BRAE_CONTROL_FIXED_INTERNAL_VALUE_UNHELD") != nullptr;
    std::vector<label> mask;
    if (unheld)
    {
        return mask;
    }
    for (std::size_t pi = 0; pi < boundary.size() && pi < fvp.size(); ++pi)
    {
        if (dynamic_cast<const FixedInternalValuePatchField<T>*>(boundary[pi].get()) == nullptr)
        {
            continue;
        }
        if (mask.empty())
        {
            mask.assign(static_cast<std::size_t>(nCells), 0);
        }
        for (const label c : fvp[pi].faceCells)
        {
            mask[static_cast<std::size_t>(c)] = 1;
        }
    }
    return mask;
}

// A field's fixedInternalValue patch refused where its equation calls boundaryManipulate and the solver does not hold
// the cells: zeroGradient would stand in for OpenFOAM's setValues.
template <typename T, typename Boundary>
void refuseFixedInternalValue(
    const Boundary& boundary,
    const std::vector<FvPatch>& fvp,
    const std::string& field,
    const std::string& where)
{
    for (std::size_t pi = 0; pi < boundary.size() && pi < fvp.size(); ++pi)
    {
        if (dynamic_cast<const FixedInternalValuePatchField<T>*>(boundary[pi].get()) == nullptr)
        {
            continue;
        }
        throw std::runtime_error("brae: patch " + fvp[pi].name + " of " + field + " is fixedInternalValue, whose "
                                 "manipulateMatrix holds the patch's cells at their values in " + field + "'s equation "
                                 "(fixedInternalValueFvPatchField.C:93-101, through boundaryManipulate). " + where
                                 + " does not, and zeroGradient would stand in for it; refused.");
    }
}

// extrapolatedCalculated: a calculated patch whose value is the cell's, a zero gradient. Its dictionary constructor
// ignores `value` and extrapolates (extrapolatedCalculatedFvPatchField.C:54-58), and every evaluate extrapolates again
// before calculated's (:101-113); on nut that is what correctNut's nut_.correctBoundaryConditions() leaves on the patch.
// As a calculated patch it cannot take part in a matrix: calculatedFvPatchField.C:139-201 stops in each coefficient
// function, and so does this one.
template <typename T>
class ExtrapolatedCalculatedPatchField : public ZeroGradientPatchField<T>
{
public:
    using ZeroGradientPatchField<T>::ZeroGradientPatchField;
    std::vector<T> valueInternalCoeffs() const override
    {
        refuseCoeffs("valueInternalCoeffs");
    }
    std::vector<T> valueBoundaryCoeffs() const override
    {
        refuseCoeffs("valueBoundaryCoeffs");
    }
    std::vector<T> gradientInternalCoeffs() const override
    {
        refuseCoeffs("gradientInternalCoeffs");
    }
    std::vector<T> gradientBoundaryCoeffs() const override
    {
        refuseCoeffs("gradientBoundaryCoeffs");
    }

private:
    [[noreturn]] void refuseCoeffs(const char* what) const
    {
        throw std::runtime_error(
            std::string("brae: patch '") + this->patch_.name + "' is extrapolatedCalculated, and " + what + " cannot be "
            "called for a calculated patch field: the field cannot be solved for with this condition (OpenFOAM stops the "
            "same way, calculatedFvPatchField.C).");
    }
};

// epsilonWallFunction: a zeroGradient boundary value, with the near-wall CELL constrained separately by
// the turbulence model (setValues) and the production there replaced. The class exists only so the model
// can tell which patches carry it -- see isTurbulenceWallFunction above. omegaWallFunction maps here too.
template <typename T>
class EpsilonWallFunctionPatchField : public ZeroGradientPatchField<T>
{
public:
    // autoMap: TRUE from ZeroGradientPatchField, correctly -- this class adds a marker, no state. The
    // near-wall CELL constraint it stands for lives in the turbulence model, not the patch field.
    explicit EpsilonWallFunctionPatchField(const FvPatch& p) : ZeroGradientPatchField<T>(p) {}
    bool isTurbulenceWallFunction() const override { return true; }
    bool assignable() const override { return false; }   // OF: both derive from fixedValue (fixedValueFvPatchField.H:169)
};

// atmEpsilonWallFunction / atmOmegaWallFunction: epsilonWallFunction's and omegaWallFunction's shape (the wall cells
// constrained by the closure, the master/weights of the base class) with the roughness length z0, a PatchFunction1 OpenFOAM
// requires (atmEpsilonWallFunctionFvPatchScalarField.C:172, atmOmegaWallFunctionFvPatchScalarField.C:155), per face
template <typename T>
class AtmTurbulenceWallFunctionPatchField : public EpsilonWallFunctionPatchField<T>
{
public:
    AtmTurbulenceWallFunctionPatchField(
        const FvPatch& p,
        AtmZ0 z0)
        : EpsilonWallFunctionPatchField<T>(p),
          z0_(std::move(z0))
    {
    }
    // a mapped z0 would have to follow the faces (atmEpsilonWallFunctionFvPatchScalarField.C:228-248)
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* atmWallZ0() const override { return &z0_.face; }
    const Function1* atmZ0Time() const override { return z0_.timed ? &z0_.time : nullptr; }

private:
    AtmZ0 z0_;
};

// kLowReWallFunction: a fixedValue whose value the closure sets where kEqn is constructed, from k's cells, y and nu_w
// (kLowReWallFunctionFvPatchScalarField.C:138-197); between those it holds what it was given, the file's value at first
template <typename T>
class KLowReWallFunctionPatchField : public FixedValuePatchField<T>
{
public:
    KLowReWallFunctionPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        KLowReSpec spec)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          spec_(spec)
    {
    }
    const KLowReSpec* kLowReWall() const override { return &spec_; }

private:
    KLowReSpec spec_;
};

// fixedGradient: the normal gradient is prescribed, the value follows.
//     value = patchInternalField + gradient/deltaCoeffs        (fixedGradientFvPatchField.C:191)
// In the matrix it is EXACTLY zeroGradient plus a source: valueInternalCoeffs 1 and
// gradientInternalCoeffs 0 are the same as zeroGradient's, and only the boundary coefficients pick up the
// gradient (valueBoundaryCoeffs = g/deltaCoeffs, gradientBoundaryCoeffs = g -- .C:205,216,224,232). That is
// why the device side carries a per-face refGrad that is simply ZERO for zeroGradient: one code path, and
// every existing zeroGradient patch keeps its exact behaviour.
template <typename T>
class FixedGradientPatchField : public fvPatchField<T>
{
public:
    FixedGradientPatchField(const FvPatch& p, bool uniform, const T& g, const std::vector<T>& gs)
        : fvPatchField<T>(p), uniform_(uniform), gUniform_(g), gValues_(gs)
    {
        grad_.assign(static_cast<std::size_t>(p.size), T{});
        for (label i = 0; i < p.size; ++i)
            grad_[static_cast<std::size_t>(i)] =
                uniform_ ? gUniform_
                         : (static_cast<std::size_t>(i) < gValues_.size() ? gValues_[static_cast<std::size_t>(i)] : T{});
    }
    void evaluate(const std::vector<T>& internal) override
    {
        const std::vector<T> pif = this->patchInternalField(internal);
        this->value_.resize(pif.size());
        for (std::size_t i = 0; i < pif.size(); ++i)
            this->value_[i] = pif[i] + grad_[i] / this->patch_.deltaCoeffs[i];
        // the evaluate has replaced the file's value (startFromValue)
        startPending_ = false;
    }
    // uniformFixedGradient's `value` (finishGenericEntry gives the entry fixedGradient's type; the factory hands the value
    // over only under that genericType): the file's value until U's or p's first evaluate, the gradient zero until the
    // first update (fvPatchField::startHeldToEvaluate). MEASURED on the bc_rows channel (uniformGradient 100 on p's inlet,
    // value 0): simpleFoam p 1.588e-02 from OpenFOAM at step 20 with the evaluated value from the start, and OpenFOAM's own
    // plain fixedGradient on the same entries 4.9e-12 from that brae run (Arrhenius 6712045, a local v2412 run); held,
    // 3.0e-12 (6715969). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the evaluated value from the start, as before
    // (1.588e-02 again, 6715593).
    void setStartValue(std::vector<T> v)
    {
        startValue_ = std::move(v);
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        this->value_ = startValue_;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    bool startHeldToEvaluate() const override { return startPending_; }
    bool keepsFileValue() const override { return startValue_.size() == static_cast<std::size_t>(this->patch_.size); }
    bool fixesValue() const override { return false; }          // the VALUE is not fixed; the gradient is
    // cell + gradient/delta: repeats while nothing moves the gradient (a contact angle answers for itself)
    bool evaluateRepeats() const override { return true; }
    // OF fixedGradientFvPatchField::snGrad() returns gradient_ (its .H) -- the prescribed gradient, not
    // one re-derived from a value that may predate the last time the solver set it. fixedFluxPressure
    // derives from this and has its gradient overwritten by constrainPressure every assembly.
    std::vector<T> snGrad(const std::vector<T>&) const override { return grad_; }
    const std::vector<T>* refGradPtr() const override { return &grad_; }

    // THE BOUNDARY COEFFICIENTS, which this class described and did not implement. The comment above has
    // named them since it was written -- valueBoundaryCoeffs = g/deltaCoeffs, gradientBoundaryCoeffs = g,
    // citing fixedGradientFvPatchField.C -- while the class overrode only evaluate(), fixesValue() and
    // refGradPtr(), so both fell through to the BASE, which returns zeros and documents itself as
    // "Default (zeroGradient/empty/calculated) contributes nothing".
    //
    // The consequence was that on the HOST every fixedGradient patch was discretised as zeroGradient:
    // fvm::laplacian and fvc::snGrad build their patch contribution from exactly these two, so a
    // prescribed gradient reached the matrix nowhere. The DEVICE path has carried it correctly all along
    // through DeviceBoundary::refGrad and is gated against OpenFOAM at 1.3e-15
    // (validation/bc_vs_openfoam.sh), so the two lineages disagreed on the same boundary condition.
    //
    // OF: fixedGradientFvPatchField.C:216 and :232.
    std::vector<T> valueBoundaryCoeffs() const override
    {
        std::vector<T> v(static_cast<std::size_t>(this->patch_.size));
        for (label i = 0; i < this->patch_.size; ++i)
            v[static_cast<std::size_t>(i)] =
                grad_[static_cast<std::size_t>(i)] / this->patch_.deltaCoeffs[i];
        return v;
    }
    std::vector<T> gradientBoundaryCoeffs() const override { return grad_; }

    // OF writes `gradient() = ...` directly on the patch. gradientEnergy does it every updateCoeffs
    // (gradientEnergyFvPatchScalarField.C:111-116), rebuilding he's prescribed gradient from T's snGrad
    // and the CURRENT Cpv, so the energy boundary needs a public setter and not only
    // fixedFluxPressure's updateSnGrad(), which is gated behind updateableSnGrad().
    void setGradient(std::vector<T> g) { grad_ = std::move(g); }

protected:
    std::vector<T> grad_;   // writable by fixedFluxPressure's updateSnGrad

    // fixedGradientFvPatchField::autoMap (:106-113) maps the base and then `gradient_`. brae holds the
    // gradient twice -- the live one and the file's -- and both are read by evaluate().
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        mapFieldThrough(grad_, pm, T{});
        if (!gValues_.empty()) mapFieldThrough(gValues_, pm, T{});
    }

    std::vector<T> mappedGradient() const override { return grad_; }

    void setMappedGradient(const std::vector<T>& v) override { grad_ = v; gValues_ = v; }

private:
    bool uniform_;
    T gUniform_;
    std::vector<T> gValues_;
    std::vector<T> startValue_;   // uniformFixedGradient's `value`, empty otherwise
    bool startPending_ = false;
};

// fixedFluxPressure (OF fixedFluxPressureFvPatchScalarField): a fixedGradient p whose gradient the
// SOLVER sets every pressure assembly -- constrainPressure.C:60-77 computes
//     snGrad = (phiHbyA_b - rho_b*MRF.relative(Sf_b & U_b)) / (magSf_b * rhorAU_b)
// and hands it to updateSnGrad; the BC itself carries no formula. A driver that builds it and never
// calls updateSnGrad runs a stale (usually zero) gradient under this name, which OpenFOAM makes a
// FatalError ("updateSnGrad MUST be called before updateCoeffs()",
// fixedFluxPressureFvPatchScalarField.C:150-163) -- and so does this class, at coefficient time.
// It replaced a silent factory mapping to zeroGradient that the OF-mirror envelopes had to refuse
// around by substring. evaluate() stays unguarded on purpose: OF evaluates the construction-time
// gradient (the file's, or zero) before any solve, and so must brae's evaluateBoundary passes.
// constantAlphaContactAngle (OF alphaContactAngleTwoPhaseFvPatchScalarField + constantAlphaContactAngle):
// a fixedGradient alpha whose gradient interfaceProperties::correctContactAngle sets every curvature
// evaluation, exactly as constrainPressure sets fixedFluxPressure's. The BC itself carries no formula
// beyond theta0 and the LIMIT.
//
// THE LIMIT IS FOUR DIFFERENT evaluate() BODIES, not a safety net
// (alphaContactAngleTwoPhaseFvPatchScalarField.C:~150):
//
//   gradient      cap the gradient so the face value it implies stays in [0,1], BEFORE evaluating
//   zeroGradient  discard the contact angle's gradient entirely at evaluation time
//   alpha         evaluate, then clamp the resulting face VALUE
//   none          neither
//
// capillaryRise -- the only shipped tutorial with a contact angle -- says `limit gradient`. Defaulting
// to `none` would run the same theta0 through a different boundary, and the difference shows up as
// alpha creeping outside [0,1] at the wall, which reads as a MULES failure a long way from here.
//
// NOTE the limiter uses `*this` -- the patch value as it stands, from the PREVIOUS evaluation -- and
// not patchInternalField(). That is OpenFOAM's own expression and it is transcribed rather than
// tidied, because the two differ on the first evaluation of every step.
class ConstantAlphaContactAnglePatchField : public FixedGradientPatchField<scalar>
{
public:
    // autoMap: TRUE from FixedGradientPatchField, correctly. theta0 is per-patch; the gradient the contact
    // angle produces is written into that base's per-face grad_, which it maps.
    enum class Limit { none, gradient, zeroGradient, alpha };

    // WHAT THE FILE GIVES IT IS ITS `gradient`, where it has one, and never its `value`
    // (alphaContactAngleTwoPhaseFvPatchScalarField.C:61-83): the dictionary constructor reads the gradient
    // and evaluates the fixed gradient -- value = patchInternalField + gradient/deltaCoeffs -- or, with no
    // such entry, takes the cells' value and a zero gradient; constantAlphaContactAngle's own constructor
    // then calls the limiting evaluate() once (constantAlphaContactAngleFvPatchScalarField.C:56-60). A
    // directory OpenFOAM or brae WROTE holds the gradient, so a restart begins with the wall gradient the
    // run had, and the first curvature pass reads it (gaussGrad's patch correction takes snGrad()).
    // This took the file's `value` and a zero gradient: a restart began with a cold contact line.
    // `hasGradient` false: the file has no `gradient` entry (a tutorial's 0 directory).
    ConstantAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar theta0Deg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues,
        const std::string& typeName = "constantAlphaContactAngle")
        : FixedGradientPatchField<scalar>(
              p,
              hasGradient ? gradientUniform : true,
              hasGradient ? gradientValue : scalar(0),
              hasGradient ? gradientValues : std::vector<scalar>{}),
          theta0_(theta0Deg),
          limit_(parseLimit(limitWord, p.name, typeName))
    {
        this->value_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }

    scalar contactAngleTheta0() const override { return theta0_; }
    // the gradient is rewritten by every curvature pass, and `limit gradient` reads the value back
    bool evaluateRepeats() const override { return false; }

    void evaluate(const std::vector<scalar>& internal) override
    {
        // THE CONSTRUCTOR'S HALF, at the first call -- which is the case reader's evaluate of the field it
        // has just built, where OpenFOAM constructs the patch: the fixed gradient evaluated on the file's
        // gradient (or on none). The limiting body below is then the derived constructor's evaluate().
        if (!constructed_)
        {
            constructed_ = true;
            FixedGradientPatchField<scalar>::evaluate(internal);
        }
        const std::vector<scalar>& dc = this->patch_.deltaCoeffs;
        if (limit_ == Limit::gradient)
        {
            for (std::size_t i = 0; i < this->grad_.size(); ++i)
            {
                const scalar implied = this->value_[i] + this->grad_[i]/dc[i];
                const scalar clamped = implied < scalar(0) ? scalar(0)
                                     : (implied > scalar(1) ? scalar(1) : implied);
                this->grad_[i] = dc[i] * (clamped - this->value_[i]);
            }
        }
        else if (limit_ == Limit::zeroGradient)
        {
            std::fill(this->grad_.begin(), this->grad_.end(), scalar(0));
        }

        FixedGradientPatchField<scalar>::evaluate(internal);

        if (limit_ == Limit::alpha)
            for (scalar& v : this->value_)
                v = v < scalar(0) ? scalar(0) : (v > scalar(1) ? scalar(1) : v);
    }

private:
    static Limit parseLimit(
        const std::string& w,
        const std::string& patchName,
        const std::string& typeName)
    {
        // `limit` has no default: limitControlNames_.get("limit", dict)
        // (alphaContactAngleTwoPhaseFvPatchScalarField.C:71). A missing one ran as `none`.
        if (w.empty())
        {
            throw std::runtime_error(
                "brae: patch '" + patchName + "' is " + typeName + " and has no `limit`. OpenFOAM reads "
                "it with no default (alphaContactAngleTwoPhaseFvPatchScalarField.C:71) and stops; it is one of "
                "none, gradient, zeroGradient, alpha.");
        }
        if (w == "none")
        {
            return Limit::none;
        }
        if (w == "gradient")
        {
            return Limit::gradient;
        }
        if (w == "zeroGradient")
        {
            return Limit::zeroGradient;
        }
        if (w == "alpha")
        {
            return Limit::alpha;
        }
        throw std::runtime_error(
            "brae: patch '" + patchName + "' is " + typeName + " with `limit " + w +
            "`, which is not one of none/gradient/zeroGradient/alpha.");
    }

    scalar theta0_;
    Limit  limit_;
    // the dictionary constructor's evaluate has run -- see evaluate()
    bool   constructed_ = false;
};

// THE MOVING CONTACT ANGLES: alphaContactAngleTwoPhase's limit and gradient, as constantAlphaContactAngle's, with an
// angle of their own that interfaceProperties' correctContactAngle asks for at every curvature pass,
// acap.theta(U_.boundaryField()[patchi], nHatp) with nHatp the interface normal on the patch before the correction
// (interfaceProperties.C:72-75). What they read is told by the driver before every pass (tellContactAngle): U on the
// patch and in its face cells, and the time. contactAngleTheta0() stays the static angle, which is what the drivers
// ask it for: whether the patch IS a contact angle.
// CONTROL BRAE_CONTROL_CONTACT_ANGLE_STATIC=1: the static angle on every face (theta0, thetaT0), the rows' wrong form

// dynamicAlphaContactAngle (OF dynamicAlphaContactAngleFvPatchScalarField): theta0 + (thetaA - thetaR)*tanh(uwall/
// uTheta) on each face, uwall the face cells' velocity relative to the wall, in the wall's plane, along the interface
// normal's projection on it; theta0 alone where uTheta < SMALL (.C:117-146). theta0, uTheta, thetaA and thetaR are
// read with no default (.C:75-78).
class DynamicAlphaContactAnglePatchField : public ConstantAlphaContactAnglePatchField
{
public:
    DynamicAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar theta0Deg,
        scalar uTheta,
        scalar thetaADeg,
        scalar thetaRDeg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : ConstantAlphaContactAnglePatchField(
              p,
              theta0Deg,
              limitWord,
              hasGradient,
              gradientUniform,
              gradientValue,
              gradientValues,
              "dynamicAlphaContactAngle"),
          uTheta_(uTheta),
          thetaA_(thetaADeg),
          thetaR_(thetaRDeg)
    {
    }
    bool contactAngleNeedsTelling() const override { return true; }
    void tellContactAngle(
        const std::vector<vector>& Up,
        const std::vector<vector>& Uc,
        scalar) override
    {
        Up_ = Up;
        Uc_ = Uc;
    }
    std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const override
    {
        static const bool held = std::getenv("BRAE_CONTROL_CONTACT_ANGLE_STATIC") != nullptr;
        const std::size_t n = nHatp.size();
        const scalar theta0 = this->contactAngleTheta0();
        // OpenFOAM's SMALL in double precision (doubleScalar.H)
        const scalar small = scalar(1e-15);
        if (held || uTheta_ < small)
        {
            return std::vector<scalar>(n, theta0);
        }
        if (Up_.size() < n || Uc_.size() < n || this->patch_.nf.size() < n)
        {
            throw std::runtime_error("brae: dynamicAlphaContactAngle on patch '" + this->patch_.name + "' was not told "
                                     "U on the patch and in its face cells before the curvature pass.");
        }
        std::vector<scalar> theta(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& nf = this->patch_.nf[i];
            // Uwall = Up.patchInternalField() - Up; Uwall -= (nf & Uwall)*nf
            vector Uw{Uc_[i].x - Up_[i].x, Uc_[i].y - Up_[i].y, Uc_[i].z - Up_[i].z};
            const scalar nU = nf.x*Uw.x + nf.y*Uw.y + nf.z*Uw.z;
            Uw = vector{Uw.x - nU*nf.x, Uw.y - nU*nf.y, Uw.z - nU*nf.z};
            // nWall = nHat - (nf & nHat)*nf; nWall /= (mag(nWall) + SMALL)
            const vector& nh = nHatp[i];
            const scalar nN = nf.x*nh.x + nf.y*nh.y + nf.z*nh.z;
            vector nW{nh.x - nN*nf.x, nh.y - nN*nf.y, nh.z - nN*nf.z};
            const scalar d = std::sqrt(nW.x*nW.x + nW.y*nW.y + nW.z*nW.z) + small;
            nW = vector{nW.x/d, nW.y/d, nW.z/d};
            const scalar uwall = nW.x*Uw.x + nW.y*Uw.y + nW.z*Uw.z;
            theta[i] = theta0 + (thetaA_ - thetaR_)*std::tanh(uwall/uTheta_);
        }
        return theta;
    }
    scalar uTheta() const { return uTheta_; }
    scalar thetaA() const { return thetaA_; }
    scalar thetaR() const { return thetaR_; }

private:
    scalar uTheta_;
    scalar thetaA_;
    scalar thetaR_;
    std::vector<vector> Up_;
    std::vector<vector> Uc_;
};

// timeVaryingAlphaContactAngle (OF timeVaryingAlphaContactAngleFvPatchScalarField): thetaT0 before t0, thetaTe after
// te, and thetaT0 + (t - t0)*(thetaTe - thetaT0)/(te - t0) between, t the time's value (.C:104-128). t0, thetaT0, te
// and thetaTe are read with no default (.C:79-82). OpenFOAM's mapping constructor sets thetaTe_ from te_ (.C:65): a
// mapped patch (fvMeshSubset, decomposePar, reconstructPar, mapFields) ramps to te in degrees there. No serial
// interFoam run reaches that constructor (old-time levels take the copy constructor, .C:87-99, and a refinement maps
// the patch in place, MapGeometricFields.H:128), so brae carries no mapped form of it.
class TimeVaryingAlphaContactAnglePatchField : public ConstantAlphaContactAnglePatchField
{
public:
    TimeVaryingAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar t0,
        scalar thetaT0Deg,
        scalar te,
        scalar thetaTeDeg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : ConstantAlphaContactAnglePatchField(
              p,
              thetaT0Deg,
              limitWord,
              hasGradient,
              gradientUniform,
              gradientValue,
              gradientValues,
              "timeVaryingAlphaContactAngle"),
          t0_(t0),
          te_(te),
          thetaTe_(thetaTeDeg)
    {
    }
    bool contactAngleNeedsTelling() const override { return true; }
    void tellContactAngle(
        const std::vector<vector>&,
        const std::vector<vector>&,
        scalar time) override
    {
        time_ = time;
        told_ = true;
    }
    std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const override
    {
        static const bool held = std::getenv("BRAE_CONTROL_CONTACT_ANGLE_STATIC") != nullptr;
        const scalar thetaT0 = this->contactAngleTheta0();
        if (held)
        {
            return std::vector<scalar>(nHatp.size(), thetaT0);
        }
        if (!told_)
        {
            throw std::runtime_error("brae: timeVaryingAlphaContactAngle on patch '" + this->patch_.name + "' was not "
                                     "told the time before the curvature pass.");
        }
        const scalar t = time_;
        scalar theta0 = thetaT0;
        if (t < t0_)
        {
            theta0 = thetaT0;
        }
        else if (t > te_)
        {
            theta0 = thetaTe_;
        }
        else
        {
            theta0 = thetaT0 + (t - t0_)*(thetaTe_ - thetaT0)/(te_ - t0_);
        }
        return std::vector<scalar>(nHatp.size(), theta0);
    }
    scalar t0() const { return t0_; }
    scalar te() const { return te_; }
    scalar thetaTe() const { return thetaTe_; }

private:
    scalar t0_;
    scalar te_;
    scalar thetaTe_;
    scalar time_ = 0;
    bool told_ = false;
};

class FixedFluxPressurePatchField : public FixedGradientPatchField<scalar>
{
public:
    // autoMap: TRUE from FixedGradientPatchField, correctly. The gradient is TOLD here (constrainPressure
    // hands it over), but it is stored in the base's grad_ and mapped there, and constrainPressure re-tells
    // it at every pressure assembly before anything reads it.
    using FixedGradientPatchField<scalar>::FixedGradientPatchField;
    bool updateableSnGrad() const override { return true; }
    void updateSnGrad(const std::vector<scalar>& g) override
    {
        // OF guards re-entry with a per-timeIndex updated() flag; the mirror calls this exactly once
        // per assembly, so only the never-called refusal below is reproduced -- that is the failure
        // that actually occurs (a driver without constrainPressure).
        grad_ = g;
        everUpdated_ = true;
    }
    bool snGradEverSet() const override { return everUpdated_; }
    std::vector<scalar> valueInternalCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::valueInternalCoeffs(); }
    std::vector<scalar> valueBoundaryCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::valueBoundaryCoeffs(); }
    std::vector<scalar> gradientInternalCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::gradientInternalCoeffs(); }
    std::vector<scalar> gradientBoundaryCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::gradientBoundaryCoeffs(); }

private:
    void requireUpdated() const
    {
        if (!everUpdated_)
            throw std::runtime_error(
                "brae: fixedFluxPressure patch '" + this->patch_.name + "' reached the pressure "
                "assembly without updateSnGrad() -- this driver never ran constrainPressure, so the "
                "prescribed-flux gradient would be stale or zero under the boundary's name. OpenFOAM "
                "fatals identically (fixedFluxPressureFvPatchScalarField.C:150-163).");
    }
    bool everUpdated_ = false;
};

// fixedFluxExtrapolatedPressure (OF fixedFluxExtrapolatedPressureFvPatchScalarField): fixedFluxPressure in every member,
// its constructors the base's and nothing overridden (fixedFluxExtrapolatedPressureFvPatchScalarField.C:33-104). What
// tells the two apart is constrainHbyA, which asks for this type on p's patch and then leaves HbyA's own extrapolated
// value there where U fixes its value (constrainHbyA.C:56-67), so constrainPressure's gradient carries the cells' HbyA
// flux through the face. A driver asks constrainHbyATakesU below.
class FixedFluxExtrapolatedPressurePatchField : public FixedFluxPressurePatchField
{
public:
    FixedFluxExtrapolatedPressurePatchField(
        const FvPatch& p,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : FixedFluxPressurePatchField(p, gradientUniform, gradientValue, gradientValues)
    {
    }
};

// constrainHbyA's rule for one patch (constrainHbyA.C:56-67): HbyA takes U's patch value where U is not assignable
// and p is not fixedFluxExtrapolatedPressure there; everywhere else it keeps rAU*UEqn.H()'s, which is extrapolated (the
// cell's). CONTROL BRAE_CONTROL_FFEP_HBYA_U=1: U's value on fixedFluxExtrapolatedPressure's patches too, as
// fixedFluxPressure takes it
inline bool constrainHbyATakesU(
    const fvPatchField<vector>& U,
    const fvPatchField<scalar>& p)
{
    static const bool ffepAsFfp = std::getenv("BRAE_CONTROL_FFEP_HBYA_U") != nullptr;
    if (U.assignable()) return false;
    return ffepAsFfp || dynamic_cast<const FixedFluxExtrapolatedPressurePatchField*>(&p) == nullptr;
}

// noSlip: a fixedValue velocity wall whose value STARTS at zero -- which is not the same thing as a
// wall whose value IS zero, and the difference is not academic.
//
// OpenFOAM's noSlipFvPatchVectorField derives from fixedValueFvPatchVectorField with no updateCoeffs
// override, and fixedValue's coefficients are built from *this -- the LIVE patch value. MRFZone::
// correctBoundaryVelocity then writes Omega x (Cf - origin) onto exactly such patches with
// `Ubf[patchi] == pfld`, and operator== assigns the underlying Field whatever assignable() says (that
// is why OpenFOAM uses == there and not =). So under MRF the rotor wall genuinely MOVES.
//
// This class used to return a hardcoded zero from the base valueBoundaryCoeffs and re-zero value_ on
// every evaluate(), i.e. it baked in "this wall is stationary". Correct for every case that does not
// rotate, and wrong for every case that does: on mixerVessel2D it put 93.8% of the whole momentum
// residual on the rotor patch. For a wall that never gets assigned, value_ stays zero and every
// coefficient below is identical to what the hardcoded version produced.
template <typename T>
class NoSlipPatchField : public fvPatchField<T>
{
public:
    bool assignable() const override { return false; }   // OF fixedValueFvPatchField.H:169
    // OF noSlip derives fixedValue, whose operator= is EMPTY (fixedValueFvPatchField.H:202-204)
    bool ofAssignmentWritesValue() const override { return false; }
    explicit NoSlipPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    // fixedValue's evaluate does NOT re-establish the value -- the field IS the value. Zeroing here
    // would discard whatever correctBoundaryVelocity just wrote.
    void evaluate(const std::vector<T>&) override {}
    bool fixesValue() const override { return true; }
    int  bcCategory() const override { return 1; }

    // NEITHER noSlip NOR fixedValue OVERRIDES autoMap in OpenFOAM: noSlipFvPatchVectorField.H and
    // fixedValueFvPatchField.H declare none, so both take fvPatchField<Type>::autoMap
    // (fvPatchField.C:242-297) -- map the faces the mapper addresses, then fill the UNMAPPED ones with
    // the internal value. The value is all zeros here, so a split face's children are zero either way;
    // the fill only differs on a face with no old counterpart at all, which a refinement never makes.
    // The base does exactly that, so this only has to say the class is complete -- it holds no per-face
    // state beyond `value_`.
    //
    // WITHOUT IT EVERY 2-D damBreak-SHAPED ADAPTIVE CASE WAS REFUSED at `leftWall`, which is what a
    // must-run arm for the refinement refusal found.
    bool autoMapComplete() const override { return true; }

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-this->patch_.deltaCoeffs[i]);
        return r;
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // deltaCoeffs * the LIVE value
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = this->value_[i] * this->patch_.deltaCoeffs[i];
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); } // 0
    std::vector<T> valueBoundaryCoeffs() const override { return this->value_; }
};

// empty: 2D front/back. Value tracks the internal field (the out-of-plane component is zero,
// so it contributes nothing to in-plane fluxes); the discretisation ignores empty patches.
template <typename T>
class EmptyPatchField : public fvPatchField<T>
{
public:
    explicit EmptyPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);
    }
    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }

    // emptyFvPatchField::autoMap IS AN EMPTY BODY (emptyFvPatchField.H:140-144) because OpenFOAM's empty
    // patch field is constructed ZERO-SIZED on a patch that has faces (emptyFvPatchField.C:41): there is
    // nothing to carry. brae's is not zero-sized -- the base sizes value_ to the patch and evaluate()
    // fills it from the face cells, and both loops index it per face (the device's boundary builder reads
    // refValues()[i] for every face of every non-coupled patch). So what is complete HERE is the base's
    // own map, which keeps value_ at the new patch size.
    //
    // MEASURED, with an override that cleared value_ instead, as OpenFOAM's empty body suggests: the HOST
    // arm ran 2-D damBreak adaptively and agreed with OpenFOAM, because every host site guards on the
    // patch TYPE -- and the device arm SEGFAULTED in buildDeviceVectorBoundary, reading val[i] of a
    // 4,536-face patch whose value list was empty. The invariant is brae's, not OpenFOAM's, and it is the
    // one this class has to keep.
    //
    // WITHOUT COMPLETENESS AT ALL, every 2-D adaptive case was refused: damBreak's `defaultFaces` is an
    // empty patch, so a refining 2-D case stopped at "patch `defaultFaces` of a carried scalar field has
    // no autoMap yet". The 3-D fixture that gated unit 8e has no empty patch, which is why nothing saw it.
    bool autoMapComplete() const override { return true; }
};

// symmetryPlane / symmetry: a slip plane. For a SCALAR (p,k,epsilon,nut) the normal gradient is zero, so the
// boundary value == the adjacent internal cell value (identical to zeroGradient). For a VECTOR (U) the
// wall-normal component is reflected and the tangential components are mirrored: the boundary value is the
// tangential projection v - n(n.v) (OF basicSymmetry value = (v + (I-2nn)&v)/2 = v - n(n.v)), and the
// snGrad is -n(n.v)*deltaCoeffs. The matrix coupling (per-component fixedValue-0 on the normal axis,
// zeroGradient on the tangential axes) is applied on the device by buildDeviceVectorBoundary, which keys on
// isSymmetry() + the face normal. The vector specialisation below is axis-agnostic for value()/output.
template <typename T>
class SymmetryPlanePatchField : public fvPatchField<T>
{
public:
    // THIS RETURNS FALSE WHERE OPENFOAM'S RETURNS TRUE, deliberately, and the pair is why.
    //
    // OpenFOAM: symmetry and symmetryPlane are basicSymmetryFvPatchField -> transformFvPatchField,
    // whose assignable() is TRUE (transformFvPatchField.H:120) and which neither overrides; `slip`
    // is the same transform and DOES override it to false (slipFvPatchField.H:135-139), as
    // partialSlip does (partialSlipFvPatchField.H:167). So of the three BCs this class serves, only
    // slip is non-assignable there.
    //
    // WHAT assignable() DECIDES HERE is constrainHbyA (pEqn.H:3): HbyA's patch value is replaced by
    // U's on a NON-assignable patch. OpenFOAM does not need that on a symmetry patch because HbyA
    // CARRIES THE CONSTRAINT PATCH TYPE -- the field algebra keeps it -- so its own symmetry patch
    // evaluates to the tangential projection and the normal flux is zero. brae's HbyA has no patch
    // fields: `HbyAb[pi][i] = takeU ? ub[i] : HbyA[faceCells[i]]` (inter_peqn_cpp.cu, and the same
    // three lines in simpleFoam and rhoSimpleFoam), so the alternative here is the raw CELL value,
    // whose normal component is not zero.
    //
    // The two differences compose to the same number: `Sf & U_b` on a symmetry patch is zero, and so
    // is `Sf & (tangential HbyA)`, and the flux is the only thing HbyAb feeds. Correcting this one
    // alone is what a reading of the class hierarchy suggests, and it is wrong: MEASURED, with
    // assignable() returning OpenFOAM's true and the rest unchanged, RAS/damBreakLeakage reads U
    // 6.1507e-01, p_rgh 1.0143e+00, alpha 5.4567e-01 and LES/nozzleFlow2D fails with it -- the
    // spurious normal flux of an unprojected HbyA on every symmetry face.
    //
    // Lifting it means giving HbyA the constraint patch fields OpenFOAM gives it, in all four
    // solvers and both arms, and then this becomes `return slip_` -- which is why the flag is here.
    // tests/test_symmetry_assignable.cu pins the composition, so neither half moves alone.
    explicit SymmetryPlanePatchField(const FvPatch& p, bool slip = false)
        : fvPatchField<T>(p), slip_(slip) {}
    bool assignable() const override { return false; }

    // OF basicSymmetryFvPatchField. For a SCALAR the normal gradient is zero and this is zeroGradient,
    // which is what the base coefficients already give. For a VECTOR it is a TRANSFORM patch field and
    // neither the value nor the coefficients are the scalar ones:
    //
    //   evaluate:  value = (iF + transform(I - 2*sqr(n), iF))/2 = iF - (n & iF)*n   (the TANGENTIAL part)
    //   snGrad  =  (transform(I - 2*sqr(n), iF) - iF)*deltaCoeffs/2 = -(n & iF)*n*deltaCoeffs
    //
    // and, from transformFvPatchField.C with snGradTransformDiag = cmptMag(nf)
    // (basicSymmetryFvPatchField.C:121-126):
    //
    //   valueInternalCoeffs    =  1 - cmptMag(n)
    //   valueBoundaryCoeffs    =  value - cmptMultiply(valueInternalCoeffs, iF)
    //   gradientInternalCoeffs = -deltaCoeffs*cmptMag(n)
    //   gradientBoundaryCoeffs =  snGrad - cmptMultiply(gradientInternalCoeffs, iF)
    //
    // This class used to return the scalar value for every type and the BASE coefficients (1, 0, 0, 0),
    // so a slip patch on a vector field got the full internal velocity and a matrix contribution that
    // ignored the plane entirely. It is invisible to any gate that compares FIELDS, because OpenFOAM
    // writes no `value` for a transform patch; angledDuct's momentum coefficients found it at exactly
    // 1.0 on the slip patch with every other patch at 1e-14.
    void evaluate(const std::vector<T>& internal) override
    {
        pif_ = this->patchInternalField(internal);
        if constexpr (std::is_same<T, vector>::value)
        {
            this->value_.resize(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const vector& n = this->patch_.nf[i];
                const scalar nd = n.x*pif_[i].x + n.y*pif_[i].y + n.z*pif_[i].z;
                this->value_[i] = vector{ pif_[i].x - nd*n.x,
                                          pif_[i].y - nd*n.y,
                                          pif_[i].z - nd*n.z };
            }
        }
        else
        {
            this->value_ = pif_;                               // scalar: zeroGradient
        }
    }

    std::vector<T> valueInternalCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueInternalCoeffs();
        }
        else
        {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            r[i] = vector{ 1.0 - std::fabs(n.x), 1.0 - std::fabs(n.y), 1.0 - std::fabs(n.z) };
        }
        return r;
        }
    }

    std::vector<T> valueBoundaryCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueBoundaryCoeffs();
        }
        else
        {
        const std::vector<T> vic = valueInternalCoeffs();
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const T& p = pifAt(i);
            r[i] = vector{ this->value_[i].x - vic[i].x*p.x,
                           this->value_[i].y - vic[i].y*p.y,
                           this->value_[i].z - vic[i].z*p.z };
        }
        return r;
        }
    }

    std::vector<T> gradientInternalCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientInternalCoeffs();
        }
        else
        {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{ -dc*std::fabs(n.x), -dc*std::fabs(n.y), -dc*std::fabs(n.z) };
        }
        return r;
        }
    }

    std::vector<T> gradientBoundaryCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientBoundaryCoeffs();
        }
        else
        {
        const std::vector<T> gic = gradientInternalCoeffs();
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            const T& p = pifAt(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            const scalar nd = n.x*p.x + n.y*p.y + n.z*p.z;
            const vector sn { -nd*n.x*dc, -nd*n.y*dc, -nd*n.z*dc };   // snGrad
            r[i] = vector{ sn.x - gic[i].x*p.x, sn.y - gic[i].y*p.y, sn.z - gic[i].z*p.z };
        }
        return r;
        }
    }

    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    bool isSymmetry() const override { return true; }

    // OpenFOAM's symmetry/symmetryPlane chain (basicSymmetry -> transform -> fvPatchField) overrides no
    // autoMap and holds no per-face data: every normal is fetched live (basicSymmetryFvPatchField.C:106-115
    // calls patch().nf() on the spot), so fvPatchField<Type>::autoMap -- the value, plus a zero-gradient
    // fill on unmapped faces -- is the whole of it. brae's base map is that same code.
    //
    // pif_ is brae's own: OpenFOAM's coefficient methods call patchInternalField() themselves, brae's take
    // no arguments and read this cache. It is RECOMPUTED rather than mapped, because `internal` here is
    // already the new mapped cell field and patch_ the new patch, so the recompute is exact where a map
    // would zero-fill. Without it a grown patch reads its tail through pifAt's silent zero -- the
    // coefficients would be built against pif = 0 on every added face and nothing would say so.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        pif_ = this->patchInternalField(internal);
    }

private:
    // which of the three BCs this is: `slip` alone is not assignable (see the class note)
    bool slip_ = false;
    // The patch internal field, cached at evaluate(). OpenFOAM's coefficient methods call
    // patchInternalField() directly; brae's take no arguments, so it is kept here instead.
    std::vector<T> pif_;
    const T& pifAt(label i) const
    {
        static const T zero{};
        return (i < static_cast<label>(pif_.size())) ? pif_[i] : zero;
    }
};

// The vector case used to live here as an explicit specialization. It computed the right VALUE
// (v - n(n.v)) but nothing else, so it silently shadowed the in-class evaluate above -- which is the one
// that caches the patch internal field the four transform coefficients are built from. The value agreed
// with OpenFOAM while every coefficient was computed against a zero internal field: valueBoundaryCoeffs
// came out equal to value_ and gradientBoundaryCoeffs came out exactly zero. Kept as a comment because
// "the value is right so evaluate() is right" is what made this take a while to find.

// partialSlip and fixedNormalSlip (unit U12): the two transform conditions that are the symmetry projection plus a
// value, on a vector field. OpenFOAM v2412:
//
//   partialSlip      value = lerp((I - nn) & pif, refValue, valueFraction)      partialSlipFvPatchField.C:160-184
//                    snGradTransformDiag = vf*one + (1 - vf)*cmptMag(n)          :187-197
//   fixedNormalSlip  value = n (n & fixedValue) + (I - nn) & pif                fixedNormalSlipFvPatchField.C:148-168
//                    snGradTransformDiag = cmptMag(n)                           :171-178
//
// and transformFvPatchField's coefficients over that diagonal (transformFvPatchField.C:100-150): valueInternalCoeffs
// 1 - diag, valueBoundaryCoeffs value - cmptMultiply(vic, pif), gradientInternalCoeffs -deltaCoeffs*diag,
// gradientBoundaryCoeffs snGrad() - cmptMultiply(gic, pif). Both are NOT assignable (partialSlipFvPatchField.H:167,
// fixedNormalSlipFvPatchField.H:179): constrainHbyA puts U's patch value into HbyA, so the wall flux is
// v*(n & refValue) and (n & fixedValue) per unit area, which the symmetry projection's zero does not give for the second.
// One class holds both as value = (1 - v)*((I - nn) & pif) + v*R + n*un, partialSlip with un = 0 and fixedNormalSlip
// with v = 0, R = 0 and un = n & fixedValue; the device's symmetry update takes the same three per face.
class TransformSlipPatchField : public fvPatchField<vector>
{
public:
    TransformSlipPatchField(
        const FvPatch& p,
        bool partial,
        std::vector<scalar> fraction,
        std::vector<vector> reference,
        std::vector<vector> fixedValue)
        : fvPatchField<vector>(p),
          partial_(partial),
          fraction_(std::move(fraction)),
          reference_(std::move(reference)),
          fixedValue_(std::move(fixedValue))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (fraction_.size() != n || reference_.size() != n || fixedValue_.size() != n)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (" + typeName() + ") has an entry that is not one value per face.");
        }
        normalSpeed_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            normalSpeed_[i] = partial_ ? scalar(0) : dot(p.nf[i], fixedValue_[i]);
        }
    }

    // the value of either condition from the patch internal field
    void evaluate(const std::vector<vector>& internal) override
    {
        pif_ = this->patchInternalField(internal);
        this->value_ = transformedValue(pif_);
    }

    std::vector<vector> valueInternalCoeffs() const override
    {
        const std::vector<vector> diag = transformDiag();
        std::vector<vector> r(diag.size());
        for (std::size_t i = 0; i < diag.size(); ++i)
        {
            r[i] = vector{scalar(1) - diag[i].x, scalar(1) - diag[i].y, scalar(1) - diag[i].z};
        }
        return r;
    }
    std::vector<vector> valueBoundaryCoeffs() const override
    {
        const std::vector<vector> vic = valueInternalCoeffs();
        std::vector<vector> r(vic.size());
        for (std::size_t i = 0; i < vic.size(); ++i)
        {
            const vector& c = pifAt(i);
            r[i] = vector{this->value_[i].x - vic[i].x*c.x,
                          this->value_[i].y - vic[i].y*c.y,
                          this->value_[i].z - vic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> gradientInternalCoeffs() const override
    {
        const std::vector<vector> diag = transformDiag();
        std::vector<vector> r(diag.size());
        for (std::size_t i = 0; i < diag.size(); ++i)
        {
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{-dc*diag[i].x, -dc*diag[i].y, -dc*diag[i].z};
        }
        return r;
    }
    std::vector<vector> gradientBoundaryCoeffs() const override
    {
        const std::vector<vector> gic = gradientInternalCoeffs();
        const std::vector<vector> t = transformedValue(pif_);
        std::vector<vector> r(gic.size());
        for (std::size_t i = 0; i < gic.size(); ++i)
        {
            const vector& c = pifAt(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            const vector sn = (t[i] - c)*dc;
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        const std::vector<vector> t = transformedValue(c);
        std::vector<vector> r(t.size());
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            r[i] = (t[i] - c[i])*this->patch_.deltaCoeffs[i];
        }
        return r;
    }

    bool fixesValue() const override { return false; }
    bool assignable() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    bool isSymmetry() const override { return true; }
    const std::vector<scalar>* slipFractionPtr() const override { return &fraction_; }
    const std::vector<vector>* slipReferencePtr() const override { return &reference_; }
    const std::vector<scalar>* slipNormalSpeedPtr() const override { return &normalSpeed_; }

    bool partial() const { return partial_; }
    const std::vector<vector>& fixedValue() const { return fixedValue_; }

private:
    std::string typeName() const { return partial_ ? "partialSlip" : "fixedNormalSlip"; }

    // the evaluate() formula on a given patch internal field, in OpenFOAM's operation order
    std::vector<vector> transformedValue(const std::vector<vector>& c) const
    {
        std::vector<vector> v(c.size());
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            const vector& n = this->patch_.nf[i];
            // transform(I - sqr(n), c) = (I - nn) & c, row by row of the tensor
            const vector t{(scalar(1) - n.x*n.x)*c[i].x + (-n.x*n.y)*c[i].y + (-n.x*n.z)*c[i].z,
                           (-n.y*n.x)*c[i].x + (scalar(1) - n.y*n.y)*c[i].y + (-n.y*n.z)*c[i].z,
                           (-n.z*n.x)*c[i].x + (-n.z*n.y)*c[i].y + (scalar(1) - n.z*n.z)*c[i].z};
            if (partial_)
            {
                const scalar f = fraction_[i];
                v[i] = t*(scalar(1) - f) + reference_[i]*f;
            }
            else
            {
                v[i] = n*dot(n, fixedValue_[i]) + t;
            }
        }
        return v;
    }
    std::vector<vector> transformDiag() const
    {
        std::vector<vector> d(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < d.size(); ++i)
        {
            const vector& n = this->patch_.nf[i];
            const vector m{std::fabs(n.x), std::fabs(n.y), std::fabs(n.z)};
            if (partial_)
            {
                const scalar f = fraction_[i];
                d[i] = vector{f, f, f} + m*(scalar(1) - f);
            }
            else
            {
                d[i] = m;
            }
        }
        return d;
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    bool partial_;
    std::vector<scalar> fraction_;      // partialSlip's valueFraction (0 for fixedNormalSlip)
    std::vector<vector> reference_;     // partialSlip's refValue (0 for fixedNormalSlip)
    std::vector<vector> fixedValue_;    // fixedNormalSlip's fixedValue (0 for partialSlip)
    std::vector<scalar> normalSpeed_;   // n & fixedValue per face (0 for partialSlip)
    std::vector<vector> pif_;
};

// maxwellSlipU (rhoCentralFoam's BCs, librhoCentralFoam) where the solver does not build its own: a partialSlip whose
// valueFraction and refValue its updateCoeffs recomputes from the patch's mu, rho and psi (maxwellSlipUFvPatchVectorField.C:
// 148-192), which the driver does at those updates (DeviceSimpleSolver::updateMaxwellSlipU). Built as the partialSlip it is
// between them, from the constructor's state (:76-123): refValue and valueFraction as written beside a value, else the
// value and 1. It keeps the value it was read with: the first assembly's fvc::grad(U) reads it, nothing having evaluated U
class MaxwellSlipUPatchField : public TransformSlipPatchField
{
public:
    MaxwellSlipUPatchField(
        const FvPatch& p,
        std::vector<scalar> fraction,
        std::vector<vector> reference,
        std::vector<vector> Uwall,
        scalar accommodationCoeff,
        bool thermalCreep,
        std::vector<vector> value)
        : TransformSlipPatchField(
              p,
              true,
              std::move(fraction),
              std::move(reference),
              std::vector<vector>(static_cast<std::size_t>(p.size), vector{0, 0, 0})),
          Uwall_(std::move(Uwall)),
          accommodationCoeff_(accommodationCoeff),
          thermalCreep_(thermalCreep),
          value0_(std::move(value))
    {
    }

    const std::vector<vector>& Uwall() const { return Uwall_; }
    scalar accommodationCoeff() const { return accommodationCoeff_; }
    bool thermalCreep() const { return thermalCreep_; }
    const std::vector<vector>& readValue() const { return value0_; }

private:
    std::vector<vector> Uwall_;
    scalar accommodationCoeff_;
    bool thermalCreep_;
    std::vector<vector> value0_;
};

// translatingWallVelocity (unit U12): a fixedValue whose value is U(t) - n (n & U(t)) at every updateCoeffs
// (translatingWallVelocityFvPatchVectorField.C:102-117); the dictionary constructor reads no `value` and calls
// updateCoeffs (:47-60), so the patch starts at that value whatever the file says. U is a Function1 of time; brae
// takes its constant forms only (the factory refuses the others), so the value moves only with the normals.
class TranslatingWallVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    TranslatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& U)
        : FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, wallVelocity(p, U)),
          U_(U)
    {
        this->value_ = wallVelocity(p, U);
    }
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues stores and evaluates, which lands back here: the inner call is fixedValue's own
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(wallVelocity(this->patch_, U_));
        storing_ = false;
    }
    const vector& wallU() const { return U_; }

private:
    static std::vector<vector> wallVelocity(
        const FvPatch& p,
        const vector& U)
    {
        // CONTROL BRAE_CONTROL_TRANSLATING_WALL_UNPROJECTED=1: U itself, its normal component left in (the row's
        // wrong form, fixedValue at U): the bc_rows translatingWallVelocity rows, 7.0e-12 (simpleFoam) to 3.5e-14
        // (rhoCentralFoam) from OpenFOAM, go to their premise's distance, 1.96e+01 to 1.19e-01 (Arrhenius 6715930, 6715932)
        static const bool unprojected = std::getenv("BRAE_CONTROL_TRANSLATING_WALL_UNPROJECTED") != nullptr;
        std::vector<vector> v(static_cast<std::size_t>(p.size));
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            const vector& n = p.nf[i];
            v[i] = unprojected ? U : U - n*dot(n, U);
        }
        return v;
    }
    vector U_;
    bool storing_ = false;
};

// fixedNormalInletOutletVelocity (unit U12): a directionMixed whose refValue is its normalVelocity condition's value and
// whose valueFraction is n n, plus neg(phi)*(I - n n) where fixTangentialInflow is set
// (fixedNormalInletOutletVelocityFvPatchVectorField.C:155-176): the normal component fixed to the normalVelocity's
// everywhere, and the tangential ones extrapolated on outflow and, with fixTangentialInflow, fixed on inflow. Its
// updateCoeffs ends in evaluate (:174-175), as pressureInletOutletVelocity's does, so it takes the flux at the same
// instants and the device updates it in the same kernel (piovMask 2 or 3, deviceUpdatePressureInletOutletVelocity).
// directionMixed's evaluate, snGrad and transform diagonal sqrt|vf_kk| (directionMixedFvPatchField.C:139-201) over
// transformFvPatchField's coefficients (transformFvPatchField.C:100-150). Assignable (the .H:188 override; the base's
// is false, directionMixedFvPatchField.H:133) and fixing a value (directionMixedFvPatchField.H:130). The valueFraction
// is zero until the first updateCoeffs (.C:77): until the first flux the value is the file's, and the snGrad zero.
// normalVelocity is brae's fixedValue only, its value constant; the factory refuses any other.
class FixedNormalInletOutletVelocityPatchField : public fvPatchField<vector>
{
public:
    FixedNormalInletOutletVelocityPatchField(
        const FvPatch& p,
        bool fixTangentialInflow,
        std::vector<vector> normalVelocity,
        std::vector<vector> value)
        : fvPatchField<vector>(p),
          fixTangentialInflow_(fixTangentialInflow),
          normalVelocity_(std::move(normalVelocity))
    {
        this->value_ = std::move(value);
        if (normalVelocity_.size() != static_cast<std::size_t>(p.size)
            || this->value_.size() != static_cast<std::size_t>(p.size))
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (fixedNormalInletOutletVelocity): normalVelocity or value is not one "
                "vector per face.");
        }
    }

    int bcCategory() const override { return 6; }
    bool fixesValue() const override { return true; }
    bool assignable() const override { return true; }
    bool updateCoeffsEvaluates() const override { return true; }
    int fixedNormalInletOutletMode() const override
    {
        if (fixEveryComponent())
        {
            return 3;
        }
        return fixTangential() ? 2 : 1;
    }
    const std::vector<vector>* slipReferencePtr() const override { return &normalVelocity_; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        started_ = true;
    }

    void evaluate(const std::vector<vector>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        pif_ = this->patchInternalField(internal);
        if (!started_)
        {
            return;
        }
        for (std::size_t i = 0; i < pif_.size(); ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }

    // Its updateCoeffs ends in directionMixed's evaluate (.C:175-176), so the value moves at the momentum assembly too,
    // where interFoam's loops evaluate no patch: they hand the cells' velocity here instead
    // (updateVelocityPatchesFromCells), as they do pressureInletOutletVelocity's. Without it the first step's assembly
    // read the file's value: MEASURED on bc_rows interFoam/fixedNormalInletOutletVelocity, U 2.3e-04 from OpenFOAM at
    // step 20 (Arrhenius 6716119). CONTROL BRAE_CONTROL_FNIOV_NO_ASSEMBLY_EVALUATE=1: the update skipped, as before.
    void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& /*rhob*/) override
    {
        static const bool skip = std::getenv("BRAE_CONTROL_FNIOV_NO_ASSEMBLY_EVALUATE") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (skip || n == 0)
        {
            return;
        }
        if (Ucell.size() < n)
        {
            throw std::runtime_error(
                "brae fixedNormalInletOutletVelocity: patch `" + this->patch_.name + "` has " + std::to_string(n)
                + " faces and was handed the velocity of " + std::to_string(Ucell.size()) + " face cells.");
        }
        pif_.assign(Ucell.begin(), Ucell.begin() + static_cast<std::ptrdiff_t>(n));
        started_ = true;
        for (std::size_t i = 0; i < n; ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }
    bool readsPatchCellVelocity() const override
    {
        return true;
    }

    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        std::vector<vector> r(c.size(), vector{0, 0, 0});
        if (!started_)
        {
            return r;
        }
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            r[i] = (directionMixedValue(i, c[i]) - c[i])*this->patch_.deltaCoeffs[i];
        }
        return r;
    }
    std::vector<vector> valueInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            r[i] = vector{scalar(1) - d.x, scalar(1) - d.y, scalar(1) - d.z};
        }
        return r;
    }
    std::vector<vector> valueBoundaryCoeffs() const override
    {
        const std::vector<vector> vic = valueInternalCoeffs();
        std::vector<vector> r(vic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            r[i] = vector{this->value_[i].x - vic[i].x*c.x,
                          this->value_[i].y - vic[i].y*c.y,
                          this->value_[i].z - vic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> gradientInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{-dc*d.x, -dc*d.y, -dc*d.z};
        }
        return r;
    }
    std::vector<vector> gradientBoundaryCoeffs() const override
    {
        const std::vector<vector> gic = gradientInternalCoeffs();
        std::vector<vector> r(gic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            const vector sn = started_ ? (directionMixedValue(i, c) - c)*this->patch_.deltaCoeffs[i] : vector{0, 0, 0};
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }

    bool fixTangentialInflow() const { return fixTangentialInflow_; }
    const std::vector<vector>& normalVelocity() const { return normalVelocity_; }

private:
    // CONTROL BRAE_CONTROL_FNIOV_FLIP_TANGENTIAL=1: fixTangentialInflow read the other way (the row's wrong form), on the
    // host and on the device (fixedNormalInletOutletMode)
    bool fixTangential() const
    {
        static const bool flip = std::getenv("BRAE_CONTROL_FNIOV_FLIP_TANGENTIAL") != nullptr;
        return flip ? !fixTangentialInflow_ : fixTangentialInflow_;
    }
    // CONTROL BRAE_CONTROL_FNIOV_FIX_ALL=1: valueFraction I on every face whatever the flux, a fixedValue at normalVelocity's
    // value (the outflow arm's wrong form), on the host and on the device (mode 3, piovMask 4)
    static bool fixEveryComponent()
    {
        static const bool all = std::getenv("BRAE_CONTROL_FNIOV_FIX_ALL") != nullptr;
        return all;
    }
    // valueFraction = sqr(nf), += neg(phi)*(I - valueFraction) with fixTangentialInflow (.C:165-173), as a symmetric
    // tensor xx xy xz yy yz zz; zero before the first updateCoeffs
    void valueFraction(
        std::size_t i,
        scalar vf[6]) const
    {
        for (int k = 0; k < 6; ++k)
        {
            vf[k] = scalar(0);
        }
        if (!started_)
        {
            return;
        }
        const vector& n = this->patch_.nf[i];
        vf[0] = n.x*n.x;
        vf[1] = n.x*n.y;
        vf[2] = n.x*n.z;
        vf[3] = n.y*n.y;
        vf[4] = n.y*n.z;
        vf[5] = n.z*n.z;
        const bool inflow = i < phi_.size() && phi_[i] < scalar(0);
        if ((fixTangential() && inflow) || fixEveryComponent())
        {
            const scalar one = scalar(1);
            vf[0] = vf[0] + (one - vf[0]);
            vf[1] = vf[1] + (-vf[1]);
            vf[2] = vf[2] + (-vf[2]);
            vf[3] = vf[3] + (one - vf[3]);
            vf[4] = vf[4] + (-vf[4]);
            vf[5] = vf[5] + (one - vf[5]);
        }
    }
    // directionMixed's evaluate (directionMixedFvPatchField.C:164-172): (vf & refValue) + ((I - vf) & (pif + 0))
    vector directionMixedValue(
        std::size_t i,
        const vector& c) const
    {
        scalar vf[6];
        valueFraction(i, vf);
        const vector& R = normalVelocity_[i];
        const scalar one = scalar(1);
        const vector a{vf[0]*R.x + vf[1]*R.y + vf[2]*R.z,
                       vf[1]*R.x + vf[3]*R.y + vf[4]*R.z,
                       vf[2]*R.x + vf[4]*R.y + vf[5]*R.z};
        const vector b{(one - vf[0])*c.x + (-vf[1])*c.y + (-vf[2])*c.z,
                       (-vf[1])*c.x + (one - vf[3])*c.y + (-vf[4])*c.z,
                       (-vf[2])*c.x + (-vf[4])*c.y + (one - vf[5])*c.z};
        return a + b;
    }
    // directionMixedFvPatchField.C:180-201: sqrt(mag(vf_kk)) per component
    vector transformDiag(std::size_t i) const
    {
        scalar vf[6];
        valueFraction(i, vf);
        return vector{std::sqrt(std::fabs(vf[0])), std::sqrt(std::fabs(vf[3])), std::sqrt(std::fabs(vf[5]))};
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    bool fixTangentialInflow_;
    std::vector<vector> normalVelocity_;
    std::vector<scalar> phi_;
    std::vector<vector> pif_;
    bool started_ = false;
};

// wedge (OF wedgeFvPatchField) -- the AXISYMMETRIC constraint patch. The mesh is one cell thick in the
// azimuthal direction and the two bounding planes are related by a rotation about the symmetry axis, so
// the patch value is the CELL value ROTATED onto the patch plane:
//
//     value                  = transform(faceT, patchInternalField)
//     snGrad                 = (transform(cellT, pif) - pif)*0.5*deltaCoeffs
//     snGradTransformDiag_k  = 0.5*(1 - cellT_kk)                       [per component]
//     valueInternalCoeffs_k  = 1 - snGradTransformDiag_k
//     gradientInternalCoeffs_k = -deltaCoeffs*snGradTransformDiag_k
//
// FOR A SCALAR IT IS EXACTLY zeroGradient, and that is not an approximation: OF specialises
// wedgeFvPatchField<scalar> to return snGrad 0, value = pif and snGradTransformDiag 0 (a scalar has no
// direction to rotate). Only the VECTOR case carries the rotation -- which is why the coefficients above
// are per-component SCALARS with the cross-component coupling living entirely in the value.
template <typename T>
class WedgePatchField : public fvPatchField<T>
{
public:
    // ...and a WEDGE is assignable in OpenFOAM too -- wedgeFvPatchField derives from
    // transformFvPatchField and does not override assignable() (transformFvPatchField.H:120) -- and
    // false here for the same reason, and with the same measurement: see SymmetryPlanePatchField.
    bool assignable() const override { return false; }
    WedgePatchField(const FvPatch& p, const tensor& faceT, const tensor& cellT)
        : fvPatchField<T>(p), faceT_(faceT), cellT_(cellT) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);   // scalar: zeroGradient, exactly as OF
    }
    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    int  bcCategory() const override { return 0; }           // scalar: the device's zeroGradient
    const tensor* wedgeFaceT() const override { return &faceT_; }
    const tensor* wedgeCellT() const override { return &cellT_; }

    // declared for every T; specialised for vector below, where the rotation lives
    std::vector<T> snGrad(const std::vector<T>& internal) const override { return fvPatchField<T>::snGrad(internal); }
    std::vector<T> valueInternalCoeffs() const override { return fvPatchField<T>::valueInternalCoeffs(); }
    std::vector<T> valueBoundaryCoeffs() const override { return fvPatchField<T>::valueBoundaryCoeffs(); }
    std::vector<T> gradientInternalCoeffs() const override { return fvPatchField<T>::gradientInternalCoeffs(); }
    std::vector<T> gradientBoundaryCoeffs() const override { return fvPatchField<T>::gradientBoundaryCoeffs(); }

    // OpenFOAM's wedgeFvPatchField overrides no autoMap and holds NO member data at all: it re-fetches
    // the rotations off the polyPatch on every call (wedgeFvPatchField.C:127,144,153), so
    // fvPatchField<Type>::autoMap -- the value plus the zero-gradient fill -- is the whole of it.
    //
    // THE BASE MAP MUST RUN. The vector evaluate() below writes value_[i] for i < patch_.size without
    // resizing, and buildDeviceVectorBoundary reads one value per face; an override that left value_ short
    // would reproduce the empty-patch overrun above. The base map is what keeps it sized.
    //
    // pif_ is recomputed for the same reason as symmetry's, and here the stale-cache failure is LOUD in one
    // direction and silent in the other: the boundary-coefficient guards throw when pif_.size() !=
    // patch_.size (a grown patch), but pass on stale cell values when the size happens to be unchanged.
    //
    // faceT_/cellT_ are NOT re-derived. They are per-PATCH rotations taken from the normalised average of
    // patch_.nf, and hexRef8 splits a boundary face into coplanar children with the identical unit normal,
    // so refinement leaves that average unchanged. A mesh that MOVES its points is a different matter and
    // this snapshot would go stale there -- wedgePolyPatch::calcGeometry recomputes where brae holds a copy.
    // Re-deriving here is not the fix: wedgeGeometry throws on a degenerate patch, which would turn a
    // geometry surprise into an exception inside the mapper.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        pif_ = this->patchInternalField(internal);
    }

protected:
    tensor faceT_, cellT_;
    std::vector<T> pif_;
};

// vector: the rotation is real. value = faceT & U_cell.
template <> inline void WedgePatchField<vector>::evaluate(const std::vector<vector>& internal)
{
    // the patch internal field the boundary coefficients are built from, as of this evaluate
    pif_ = this->patchInternalField(internal);
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& v = internal[this->patch_.faceCells[i]];
        this->value_[i] = vector{faceT_.xx*v.x + faceT_.xy*v.y + faceT_.xz*v.z,
                                 faceT_.yx*v.x + faceT_.yy*v.y + faceT_.yz*v.z,
                                 faceT_.zx*v.x + faceT_.zy*v.y + faceT_.zz*v.z};
    }
}
// ...and a vector wedge is a MIXED (Robin) boundary per component, with valueFraction
// d_k = 0.5*(1 - cellT_kk) -- which reproduces OF's valueInternalCoeffs/gradientInternalCoeffs exactly
// (mixed gives 1 - vf and -deltaCoeffs*vf). Category 5 is the device's mixed slot.
template <> inline int WedgePatchField<vector>::bcCategory() const { return 5; }

// THE HOST'S FOUR COEFFICIENTS AND snGrad, for a vector. These were missing: the class overrode
// evaluate() alone, so the host operators assembled a vector wedge with the BASE class's coefficients
// -- valueInternalCoeffs 1, gradientInternalCoeffs 0, the zeroGradient ones -- while the device built
// the right ones from wedgeCellT() in its own mixed slot. No host gate had run a wedge until
// LES/nozzleFlow2D: every one of its 20603 cells touches the two wedge planes, and UEqn.A() came out
// 2e-05 low everywhere and 1.7e-04 low in the axis corner, against OpenFOAM's own dumped A().
// transformFvPatchField.C:95-136 and wedgeFvPatchField.C (snGrad, snGradTransformDiag):
//     d_k                    = 0.5*(1 - cellT_kk)
//     snGrad                 = (cellT & pif - pif)*0.5*deltaCoeffs
//     valueInternalCoeffs    = 1 - d
//     valueBoundaryCoeffs    = value - cmptMultiply(valueInternalCoeffs, pif)
//     gradientInternalCoeffs = -deltaCoeffs*d
//     gradientBoundaryCoeffs = snGrad - cmptMultiply(gradientInternalCoeffs, pif)
// pif is the CURRENT cell field; a caller evaluates the patch before it asks, as OpenFOAM's does.
namespace wedgeDetail
{
inline vector diagD(const tensor& cT)
{
    return vector{scalar(0.5)*(scalar(1) - cT.xx), scalar(0.5)*(scalar(1) - cT.yy), scalar(0.5)*(scalar(1) - cT.zz)};
}
inline vector rotate(
    const tensor& T,
    const vector& v)
{
    return vector{T.xx*v.x + T.xy*v.y + T.xz*v.z, T.yx*v.x + T.yy*v.y + T.yz*v.z, T.zx*v.x + T.zy*v.y + T.zz*v.z};
}
}   // namespace wedgeDetail

template <> inline std::vector<vector> WedgePatchField<vector>::snGrad(const std::vector<vector>& internal) const
{
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = internal[this->patch_.faceCells[i]];
        const vector rot = wedgeDetail::rotate(cellT_, pif);
        r[i] = (rot - pif)*(scalar(0.5)*this->patch_.deltaCoeffs[i]);
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::valueInternalCoeffs() const
{
    const vector d = wedgeDetail::diagD(cellT_);
    return std::vector<vector>(static_cast<std::size_t>(this->patch_.size),
                               vector{scalar(1) - d.x, scalar(1) - d.y, scalar(1) - d.z});
}
template <> inline std::vector<vector> WedgePatchField<vector>::gradientInternalCoeffs() const
{
    const vector d = wedgeDetail::diagD(cellT_);
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        r[i] = d*(-this->patch_.deltaCoeffs[i]);
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::valueBoundaryCoeffs() const
{
    if (pif_.size() != static_cast<std::size_t>(this->patch_.size))
        throw std::runtime_error(
            "brae: wedge patch '" + this->patch_.name + "' was asked for valueBoundaryCoeffs before it was ever evaluated.");
    const std::vector<vector> vic = valueInternalCoeffs();
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = pif_[static_cast<std::size_t>(i)];
        r[i] = vector{this->value_[i].x - vic[i].x*pif.x, this->value_[i].y - vic[i].y*pif.y,
                      this->value_[i].z - vic[i].z*pif.z};
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::gradientBoundaryCoeffs() const
{
    if (pif_.size() != static_cast<std::size_t>(this->patch_.size))
        throw std::runtime_error(
            "brae: wedge patch '" + this->patch_.name + "' was asked for gradientBoundaryCoeffs before it was ever evaluated.");
    const std::vector<vector> gic = gradientInternalCoeffs();
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = pif_[static_cast<std::size_t>(i)];
        const vector sn = (wedgeDetail::rotate(cellT_, pif) - pif)*(scalar(0.5)*this->patch_.deltaCoeffs[i]);
        r[i] = vector{sn.x - gic[i].x*pif.x, sn.y - gic[i].y*pif.y, sn.z - gic[i].z*pif.z};
    }
    return r;
}

// Shared storage + read-and-hold value() for the OF calculated / inletOutlet / outletInlet /
// pressureInletOutletVelocity / mixed family, they differ ONLY in which device category (bcCategory) claims the
// face; value_[i] is the same uniform-or-per-face read value (= refValue). Each OF-named subclass below stays a
// distinct type so OpenFOAM developers still read them 1:1 against OF's fvPatchField hierarchy.
template <typename T>
class ExtrapolatedValuePatchField : public fvPatchField<T>
{
public:
    ExtrapolatedValuePatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals)
        : fvPatchField<T>(p), uniform_(uniform), uniformValue_(uval), values_(std::move(vals)) { evaluate({}); }
    void evaluate(const std::vector<T>&) override                  // value() = the read value (OF calculated-style)
    {
        for (label i = 0; i < this->patch_.size; ++i)
            this->value_[i] = refValue(i);
    }
    std::vector<T> refValues() const override
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i) r[i] = refValue(i);
        return r;
    }
    bool fixesValue() const override { return false; }
protected:
    T refValue(label i) const { return uniform_ ? uniformValue_ : (values_.empty() ? T{} : values_[i]); }

public:
    // OF writes `this->refValue() = ...`; the turbulent inlets do it every updateCoeffs.
    void setRefValues(std::vector<T> v) { uniform_ = false; values_ = std::move(v); }
    // `values_` is what evaluate() writes the boundary from, so it is mapped beside the value. A UNIFORM
    // patch has none and needs none.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        if (!uniform_) mapFieldThrough(values_, pm, T{});
    }
    void setStoredValues(std::vector<T> v) override
    {
        setRefValues(std::move(v));
        evaluate({});
    }

protected:
    bool           uniform_;
    T              uniformValue_;
    std::vector<T> values_;
};

// calculated: value is read from file and kept (used by e.g. nut interior/empty patches).
template <typename T>
class CalculatedPatchField : public ExtrapolatedValuePatchField<T>
{
public:
    // autoMap: TRUE from ExtrapolatedValuePatchField, correctly. OpenFOAM's calculated has no data at all --
    // its value IS the field -- so mapping the value is the whole of it; brae maps values_ as well because it
    // keeps the file's per-face list apart from the evaluated value. This is the type every re-read of a
    // brae-written derived field comes back as, so it is the restart path's map, not the refine loop's.
    using ExtrapolatedValuePatchField<T>::ExtrapolatedValuePatchField;   // read-and-hold value(); OF calculatedFvPatchField
    int bcCategory() const override { return 2; }
};

// nutTabulatedWallFunction: a `calculated` value as far as the matrix is concerned (nutWallFunction's fixedValue base,
// whose operator= the field assignment does not reach), recomputed by the closure's correctNut from the table its driver
// attaches. Until one is attached nutTabulated() is null, and a closure that does not read it is refused by the factory
// (carriesNutTabulated)
template <typename T>
class NutTabulatedPatchField : public CalculatedPatchField<T>
{
public:
    NutTabulatedPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        const std::string& tableName)
        : CalculatedPatchField<T>(p, valueUniform, uniformValue, values),
          tableName_(tableName)
    {
    }
    const std::string* uPlusTableName() const override { return &tableName_; }
    const NutTabulatedTable* nutTabulated() const override { return attached_ ? &table_ : nullptr; }
    void attachUPlusTable(
        const UPlusTableCase& table,
        const std::vector<scalar>& data)
    {
        table_.name = tableName_;
        table_.table = table;
        table_.data = data;
        attached_ = true;
    }
private:
    std::string tableName_;
    bool attached_ = false;
    NutTabulatedTable table_;
};

// nutUSpaldingWallFunction: a `calculated` value as far as the matrix is concerned, but one the turbulence
// model has to recompute from the velocity every correctNut rather than overwrite. Same shape as the
// device's deviceBoundaryNutSpalding; this only makes the patch identifiable on the host.
template <typename T>
class NutUSpaldingPatchField : public CalculatedPatchField<T>
{
public:
    // autoMap: TRUE from ExtrapolatedValuePatchField via CalculatedPatchField, correctly: the Spalding
    // inversion is recomputed from U and y at every correct(), nothing per-face is kept here.
    using CalculatedPatchField<T>::CalculatedPatchField;
    // with the patch's own Newton controls (nutUSpaldingWallFunctionFvPatchScalarField.C:256-257), which every evaluation of the
    // law on this patch takes (spaldingNutValue)
    NutUSpaldingPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        scalar tolerance,
        label maxIter)
        : CalculatedPatchField<T>(p, valueUniform, uniformValue, values), tolerance_(tolerance), maxIter_(maxIter)
    {
    }
    bool isNutUSpalding() const override { return true; }
    scalar nutUTolerance() const override { return tolerance_; }
    label nutUMaxIter() const override { return maxIter_; }

private:
    scalar tolerance_ = 0.01;
    label maxIter_ = 10;
};

// nutkRoughWallFunction: a wall nut the model writes (setValue) at every correctNut, like nutkWallFunction,
// but one that CARRIES HISTORY -- calcNut limits the new value to [0.5, 2]*max(the previous value, nu_w)
// (nutkRoughWallFunctionFvPatchScalarField.C:101-114), and the first call reads the case file's `value`.
// So evaluate() keeps value_ rather than re-reading the file, as OpenFOAM's fixedValue-derived class does
// (its evaluate changes no value; only updateCoeffs' operator== does): an evaluate between two correctNuts
// must not reset the history. autoMap is NOT complete -- Ks, Cs and the history would need mapping, which
// OpenFOAM does (.C:211-235) and nothing here does -- so a refining mesh refuses it by name.
template <typename T>
class NutkRoughPatchField : public CalculatedPatchField<T>
{
public:
    NutkRoughPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        std::vector<scalar> Ks,
        std::vector<scalar> Cs)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)), Ks_(std::move(Ks)), Cs_(std::move(Cs))
    {}
    void evaluate(const std::vector<T>&) override {}
    // the base setter writes the file list and then evaluate()s it into value_; with evaluate() keeping
    // value_ that would store nothing, so the value is written here directly
    void setStoredValues(std::vector<T> v) override
    {
        this->setRefValues(v);
        this->value_ = std::move(v);
    }
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* nutkRoughKs() const override { return &Ks_; }
    const std::vector<scalar>* nutkRoughCs() const override { return &Cs_; }

private:
    std::vector<scalar> Ks_;
    std::vector<scalar> Cs_;
};

// atmNutkWallFunction: as far as the matrix and every evaluate are concerned the `calculated` patch it always was
// here, which the drivers that compute its wall nut themselves (simpleFoam's kBasedWallNut, from the reader's z0)
// keep reading. It also CARRIES what OpenFOAM's dictionary constructor reads (atmNutkWallFunctionFvPatchScalarField
// .C:150-160): z0, a PatchFunction1 brae reads as a uniform value and holds per face, and boundNut, so the kOmegaSST
// closures can run calcNut on the patch itself. autoMap is NOT complete -- z0 would need mapping (.C:192-203) -- so a
// refining mesh refuses it by name.
template <typename T>
class AtmNutkWallFunctionPatchField : public CalculatedPatchField<T>
{
public:
    AtmNutkWallFunctionPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        AtmZ0 z0,
        bool boundNut)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)),
          z0_(std::move(z0)),
          boundNut_(boundNut)
    {
    }
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* atmNutkZ0() const override { return &z0_.face; }
    const Function1* atmZ0Time() const override { return z0_.timed ? &z0_.time : nullptr; }
    bool atmNutkBoundNut() const override { return boundNut_; }

private:
    AtmZ0 z0_;
    bool boundNut_;
};

// What the dictionary constructors of the three velocity-based wall nuts read, with OpenFOAM's defaults:
//   nutURoughWallFunction  roughnessHeight, roughnessConstant, roughnessFactor (MUST_READ), maxIter 10, tolerance 1e-4
//                          (nutURoughWallFunctionFvPatchScalarField.C:277-281)
//   atmNutWallFunction     z0 (a PatchFunction1, MUST_READ), z0Min SMALL (atmNutWallFunctionFvPatchScalarField.C:165-174)
//   atmNutUWallFunction    z0 (MUST_READ), boundNut true (atmNutUWallFunctionFvPatchScalarField.C:152-153)
// `kind` is the NutWall code of nut_wall_function.cuh (7, 8, 9; 3, 4 for nutUWallFunction and nutLowReWallFunction, which
// read none of the entries here; 1 and 2 for nutUSpaldingWallFunction, maxIter 10 and tolerance 0.01 by default, and
// nutUBlendedWallFunction, blendN); z0 is the uniform value brae reads, per face.
// atmNutUWallFunction's boundNut as its dictionary constructor reads it, true by default
// (atmNutUWallFunctionFvPatchScalarField.C:152), for every driver that builds the law: the factory's NutWallLawSpec and
// the legacy drivers' NutWallLawCase (turbulence_setup.cuh). CONTROL BRAE_CONTROL_ATMNUTU_BOUNDNUT_DEFAULT=1: `boundNut
// false` runs as true, the wall nut bounded at zero where the law makes it negative (:93-96). Deliberately wrong
inline bool atmNutUBoundNut(
    bool has,
    bool value,
    const std::string& patch)
{
    const bool b = has ? value : true;
    static const bool asDefault = std::getenv("BRAE_CONTROL_ATMNUTU_BOUNDNUT_DEFAULT") != nullptr;
    if (asDefault && !b)
    {
        std::printf("  *** CONTROL MODE: atmNutUWallFunction on `%s` runs boundNut true, its default, where the case says "
                    "false. This run is deliberately wrong. ***\n", patch.c_str());
        return true;
    }
    return b;
}

struct NutWallLawSpec
{
    int    kind = 0;
    scalar roughnessHeight = 0;
    scalar roughnessConstant = 0;
    scalar roughnessFactor = 0;
    label  maxIter = 10;
    scalar tolerance = 1.0e-4;
    std::vector<scalar> z0;
    // z0 a table of time (atmZ0Faces): z0 above holds its value at the time the field was read
    Function1 z0Time;
    bool   z0Timed = false;
    scalar z0Min = 1.0e-15;
    bool   boundNut = true;
    // nutUBlendedWallFunction's exponent n, 4 by default (nutUBlendedWallFunctionFvPatchScalarField.C:173); kind 2
    scalar blendN = 4;
};

// The three of them: `calculated` to the matrix and to every evaluate, like nutUWallFunction, the closure writing the wall
// nut at each correctNut. None keeps history (each calcNut is a function of U, k and y alone). autoMap is NOT complete for
// the two atm ones -- z0 would need mapping -- so a refining mesh refuses them by name.
template <typename T>
class NutWallLawPatchField : public CalculatedPatchField<T>
{
public:
    NutWallLawPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        NutWallLawSpec spec)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)),
          spec_(std::move(spec))
    {
    }
    bool autoMapComplete() const override { return spec_.z0.empty(); }
    const NutWallLawSpec* nutWallLaw() const override { return &spec_; }
    const Function1* atmZ0Time() const override { return spec_.z0Timed ? &spec_.z0Time : nullptr; }

private:
    NutWallLawSpec spec_;
};

// nutUSpaldingWallFunction with its law said: NutUSpaldingPatchField (the SA closures' isNutUSpalding and the Newton
// controls) that also answers nutWallLaw() with kind 1 (NutWall::Spalding) and the same maxIter and tolerance, so a
// kOmegaSST closure that dispatches on the patch runs Spalding's law there. The law starts from the face's own nut
// (nutUSpaldingWallFunctionFvPatchScalarField.C:135, :145), so a closure writes it with setStoredValues: it has to
// survive every later evaluate, as OpenFOAM's operator== keeps it.
template <typename T>
class NutUSpaldingLawPatchField : public NutUSpaldingPatchField<T>
{
public:
    NutUSpaldingLawPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        scalar tolerance,
        label maxIter)
        : NutUSpaldingPatchField<T>(p, valueUniform, uniformValue, values, tolerance, maxIter)
    {
        spec_.kind = 1;
        spec_.tolerance = tolerance;
        spec_.maxIter = maxIter;
    }
    const NutWallLawSpec* nutWallLaw() const override { return &spec_; }

private:
    NutWallLawSpec spec_;
};

// mixed (Robin) BC, OF mixedFvPatchField (refGrad = 0). value = (1-vf)*internal + vf*refValue; the per-face
// valueFraction vf blends linearly between zeroGradient (vf=0) and fixedValue (vf=1) in BOTH the value and the
// matrix coeffs (gradientInternalCoeffs = -vf*dc, valueInternalCoeffs = 1-vf, etc.). freestreamVelocity /
// freestreamPressure are mixed with vf = 0.5 -/+ 0.5*(U.n)/|U| (continuous flow-angle blend, NOT the binary
// inletOutlet switch). OF mixedFvPatchField::fixesValue() == true -> references the pressure (needReference false).
// The valueFraction is NOT a constant for the freestream family: OF recomputes it every updateCoeffs from
// the flow angle, and updateMixedFreestream below is the host form of that (the device has
// deviceUpdateMixedFreestream). Leaving it at the seed 0.5 makes every far-field face a half-and-half
// blend regardless of whether it is inflow or outflow, which on a case whose whole far field is
// freestream -- airFoil2D -- measured 665x on the momentum residual and 3551x on pressure against
// OpenFOAM's own converged state.
template <typename T>
class MixedPatchField : public ExtrapolatedValuePatchField<T>     // value() = refValue (freestreamValue); base evaluate() sets it
{
public:
    bool assignable() const override { return false; }   // OF: mixed
    // OF mixedFvPatchField.H:303-305 -- operator= is declared and EMPTY. INHERITED by outletInlet and
    // by variableHeightFlowRate, which is the one alpha BC in the interFoam tutorials where this
    // differs from an evaluate: on an outflow face its valueFraction is 0, so mixed's evaluate would
    // return the cell value, and OpenFOAM instead keeps the POST-MULES one.
    // inletOutlet overrides assignable() back to true AND overrides operator= (a re-blend that is a
    // copy for a 0/1 valueFraction), so it does NOT inherit this false -- see its own class.
    bool ofAssignmentWritesValue() const override { return false; }
    MixedPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        bool velocitySign,
        // The freestream family (freestreamVelocity/freestreamPressure) is the one whose valueFraction
        // brae actually maintains -- see evaluate() for why that gates the blend.
        bool freestream = false,
        // The file's own `value` entry, per face, when it had one. OF's mixed constructor READS it and
        // does not re-evaluate, so a restart resumes with the field OpenFOAM wrote rather than with a
        // blend of a valueFraction no iteration has computed yet. refValue stays freestreamValue; only
        // value() carries this, which is why the device builder had to be taught to ask for the
        // reference explicitly (refValues()) instead of reading value().
        std::vector<T> readValue = {})
        : ExtrapolatedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          velocitySign_(velocitySign), freestream_(freestream), vf_(p.size, 0.5)
    {
        if (readValue.size() == static_cast<std::size_t>(p.size)) this->value_ = std::move(readValue);
    }
    bool fixesValue() const override { return true; }               // OF mixedFvPatchField::fixesValue() == true
    bool freestreamValueFraction() const override { return freestream_; }
    // the blend of the cells and the reference by a fraction updateFromFlux set: nothing of its own value
    bool evaluateRepeats() const override { return true; }
    int  bcCategory() const override { return 5; }                  // device: mixed (per-face valueFraction blend)

    // OF mixedFvPatchField::evaluate -- a BLEND, not the refValue:
    //     value = lerp(patchInternalField + refGrad/deltaCoeffs, refValue, valueFraction)
    // Taking refValue outright puts a far-field patch at freestreamValue everywhere instead of the field
    // OpenFOAM converges to; on airFoil2D its inlet p runs 0.74 to -1.77 across the patch, and the
    // pressure residual at OpenFOAM's own converged state was 17x worse without this.
    //
    // GATED ON `vfUpdated_`, and the reason is not caution. OF's evaluate calls updateCoeffs() FIRST, so
    // a blend is only defined once a real valueFraction has been computed for these faces. The freestream
    // family gets one from updateMixedFreestream, inletOutlet/outletInlet from updateFromFlux, a plain
    // `mixed` from its own dictionary at construction, and the `mixed` T patch basicThermo maps onto
    // mixedEnergy gets all three of refValue/refGrad/valueFraction rebuilt in ENERGY space every energy
    // assembly (energy_boundary.cuh, stage H3.3). An earlier version of this comment said brae carried no
    // such conversion and that blending without it measurably disagreed (mx_vs_openfoam, hotWall: OF
    // 467.8 against a blended 367.9); the conversion exists now and is gated at 0.0 against OpenFOAM's
    // own coefficients by tests/energy_bc_vs_openfoam.sh.
    void evaluate(const std::vector<T>& internal) override
    {
        // OF's evaluate calls updateCoeffs() FIRST, and for this family updateCoeffs IS the flow-angle
        // valueFraction -- so a blend is only defined once that has run. Until then (construction, and the
        // evaluateBoundary that follows a field read) the value stands as read: on a restart the file's
        // `value` is already OpenFOAM's converged blend, and re-blending it against the 0.5 seed threw it
        // away (restart_vs_openfoam, p L2rel 4.8e-03 against a 1e-03 bound).
        // The gate is `vfUpdated_`, NOT the family. What makes the blend defined is whether a REAL
        // valueFraction has been computed for these faces: the freestream family gets one from
        // updateMixedFreestream, and inletOutlet/outletInlet get one from updateFromFlux. The plain
        // `mixed`/mixedEnergy shape sets neither -- brae carries no thermo conversion for it -- so it
        // still falls through here and keeps the value as read, exactly as before.
        (void)freestream_;
        if (!vfUpdated_ || internal.empty()) return;

        const std::vector<T> pif = this->patchInternalField(internal);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            T inner = pif[i];
            if (!refGrad_.empty()) inner = inner + refGrad_[i] * (1.0 / this->patch_.deltaCoeffs[i]);
            this->value_[i] = inner * (1.0 - vf_[i]) + this->refValue(i) * vf_[i];
        }
        // the evaluate has replaced the file's value (startFromValue)
        startPending_ = false;
    }
    // uniformMixed's `value` (finishGenericEntry gives the entry mixed's type; the factory hands the value over only under
    // that genericType): the file's value until the field's first evaluate, refValue, refGrad and valueFraction zero until
    // the first update (fvPatchField::startHeldToEvaluate). MEASURED on the bc_rows channel (p's inlet, uniformValue 30,
    // uniformGradient 0, uniformValueFraction 0.3, value 30): simpleFoam p 4.649e-02 from OpenFOAM at step 20 with the
    // blend from the start (Arrhenius 6712045); held, 3.8e-11 (6715969). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the
    // blend from the start (4.649e-02 again, 6715593).
    void setStartValue(std::vector<T> v)
    {
        startValue_ = std::move(v);
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        this->value_ = startValue_;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    bool startHeldToEvaluate() const override { return startPending_; }
    bool keepsFileValue() const override { return startValue_.size() == static_cast<std::size_t>(this->patch_.size); }
    const std::vector<scalar>* valueFractionPtr() const override { return &vf_; }
    // mixedEnergy / an external-convection wall carries refGradient beside refValue. Stored per face and
    // handed to DeviceBoundary::refGrad through the same hook fixedGradient uses (B5); the kernels apply
    // OF's (1-vf) weight, so a mixed patch with refGradient 0 stays bit-identical to before.
    const std::vector<T>* refGradPtr() const override { return refGrad_.empty() ? nullptr : &refGrad_; }
    void setRefGrad(std::vector<T> g) { refGrad_ = std::move(g); }
    // A plain `mixed` patch STATES its valueFraction; only the freestream family recomputes it per step.
    // Recording that it HAS been recomputed is what licenses evaluate() to blend -- see there.
    void setValueFraction(std::vector<scalar> f)
    {
        vf_ = std::move(f);
        vfUpdated_ = true;
    }
    // A derived class's CONSTRUCTOR valueFraction -- OpenFOAM's `valueFraction() = 0` in its dictionary
    // constructor -- which snGrad() and the matrix coefficients read before the first update. It does NOT
    // license evaluate() to blend: OpenFOAM's constructors do not evaluate, so the value stays the file's.
    void seedValueFraction(scalar f)
    {
        vf_.assign(vf_.size(), f);
        ctorFullyFixed_ = (f == scalar(1));
    }
    bool constructedFullyFixed() const override { return ctorFullyFixed_; }
    bool mixedVelocitySign() const override { return velocitySign_; }
    // OF mixed coeffs with refGrad = 0 (host correctness; the device blends the same way in its kernels):
    // OF mixedFvPatchField::snGrad() = lerp(refGrad, (refValue - patchInternalField)*deltaCoeffs,
    // valueFraction) -- built here from the coefficients, which OF defines to sum to exactly that. THE
    // valueFraction IS THE CURRENT ONE, which is the whole point: value() still carries the blend of the
    // previous one until the next evaluate. See fvPatchField::snGrad above for what that cost on naca0012.
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        return this->snGradFromCoeffs(internal);
    }
    std::vector<T> gradientInternalCoeffs() const override        // -vf*deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-vf_[i] * this->patch_.deltaCoeffs[i]);
        return r;
    }
    // OF mixedFvPatchField.C: lerp(refGrad, deltaCoeffs*refValue, vf) = (1-vf)*refGrad + vf*dc*refValue.
    // The (1-vf)*refGrad half was missing here and from valueBoundaryCoeffs below, while evaluate() above
    // DID carry it -- so the patch VALUE was right and the coefficients it hands the matrix were not.
    // Measured against OpenFOAM's own dumped coefficients on validation/bcoeffBox's `mixed` patch:
    // 1.822e-01 before, machine precision after. The device path was already correct, so this was the
    // same host-only hole as FixedGradientPatchField's, in the class next door.
    std::vector<T> gradientBoundaryCoeffs() const override        // (1-vf)*refGrad + vf*deltaCoeffs*refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            r[i] = this->refValue(i) * (vf_[i] * this->patch_.deltaCoeffs[i]);
            if (!refGrad_.empty()) r[i] = r[i] + refGrad_[i] * (1.0 - vf_[i]);
        }
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override           // 1-vf
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(1.0 - vf_[i]);
        return r;
    }
    // OF: lerp(refGrad/deltaCoeffs, refValue, vf) = (1-vf)*refGrad/deltaCoeffs + vf*refValue.
    std::vector<T> valueBoundaryCoeffs() const override           // (1-vf)*refGrad/dc + vf*refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            r[i] = this->refValue(i) * vf_[i];
            if (!refGrad_.empty())
                r[i] = r[i] + refGrad_[i] * ((1.0 - vf_[i]) / this->patch_.deltaCoeffs[i]);
        }
        return r;
    }
protected:
    // PROTECTED, not private, so a derived flux-conditional patch can SEED the valueFraction without
    // going through setValueFraction() -- which also sets vfUpdated_, and that flag is what tells
    // evaluate() a real blend is available. Seeding through it would make the first evaluateBoundary()
    // after a field read blend against a fraction no iteration has computed, throwing away the value
    // OpenFOAM wrote on a restart. The seed is a starting point; vfUpdated_ is a statement about
    // whether the flow has been consulted, and the two are not the same thing.
    std::vector<scalar> vf_;            // per-face valueFraction (freestream seed 0.5; flux-conditional 0)
    // Read-only view of vfUpdated_ for the flux-conditional patches' construction-time extrapolation,
    // which must not overwrite a value once a real blend exists.
    bool valueFractionComputed() const { return vfUpdated_; }

    // mixedFvPatchField<Type>::autoMap (:180-190): the base, then refValue, refGrad and valueFraction.
    // brae's refValue lives in the ExtrapolatedValue base's `values_`, which that class maps.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        ExtrapolatedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(vf_, pm, scalar(0));
        if (!refGrad_.empty()) mapFieldThrough(refGrad_, pm, T{});
    }

    std::vector<T> mappedRefValues() const override { return this->refValues(); }
    std::vector<scalar> mappedValueFraction() const override { return vf_; }

    void setMappedRefValues(const std::vector<T>& v) override { this->setRefValues(v); }
    void setMappedValueFraction(const std::vector<scalar>& v) override { vf_ = v; }

private:
    bool                velocitySign_;  // true: vf=0.5-0.5 U.n/|U| (velocity); false: 0.5+0.5 ... (pressure)
    bool                freestream_;    // this class also serves the plain `mixed`/mixedEnergy shape
    bool                vfUpdated_ = false;   // has a real valueFraction been computed yet?
    bool                ctorFullyFixed_ = false;   // seedValueFraction(1): the constructor's valueFraction is 1

    std::vector<T> refGrad_;
    std::vector<T> startValue_;   // uniformMixed's `value`, empty otherwise
    bool           startPending_ = false;
};

// variableHeightFlowRate (OF variableHeightFlowRateFvPatchScalarField): the phase fraction at an inlet
// whose water level is free to move. A mixed condition, refGrad 0, that updateCoeffs rebuilds per face from
// the flux and the face CELL (variableHeightFlowRateFvPatchField.C:125-164):
//     phi < -SMALL   valueFraction 1, refValue = 0 where alpha_c < lowerBound, 1 where > upperBound,
//                    else alpha_c itself -- inflow carries in what the cell already holds, clipped
//     otherwise      valueFraction 0, refValue 0 -- zeroGradient
// It does NOT override assignable() (mixed: false). The dictionary constructor keeps the file's `value` or
// extrapolates the cell when there is none (:84-88), and seeds refValue, refGrad and valueFraction at 0.
// brae's patches cannot look the flux or the cell up: the flux arrives through updateFromFlux and the
// cell through evaluate(), which is where OpenFOAM's evaluate runs updateCoeffs too.
class VariableHeightFlowRatePatchField : public MixedPatchField<scalar>
{
public:
    // THE TOLD STATE IS MAPPED, and that is what makes this class complete. The three told-state patches
    // (this one, permeable-alpha U and prghPermeableAlpha p) each hold per-face values brae is HANDED
    // rather than able to look up, and each used to refuse a mesh change by name because a short one made
    // rebuild() return, leaving the mapped refValue and valueFraction of the PREVIOUS mesh standing under
    // this condition's own name.
    //
    // OpenFOAM has nothing to map here -- variableHeightFlowRateFvPatchField overrides no autoMap, because
    // its updateCoeffs LOOKS the flux and the cell up on the spot (.C:128-165) and so always has the new
    // mesh's. brae's equivalent is to map the told flux through the SAME addressing the phi field's own
    // patch arrays go through (mapSurfaceField, dynamic_refine_fv_mesh_cpp.cu:2119-2129: a direct copy with
    // a zero on an unmapped face), which is mapFieldThrough face for face, and to RECOMPUTE pif_ from the
    // `internal` handed here, which is already the new mapped cell field.
    //
    // A CLEAR WOULD BE WORSE THAN A MAP, not safer: it trips rebuild()'s own length guard and freezes the
    // mapped coefficients until the next push, which the driver does not guarantee before the next alpha
    // equation (the post-change pushFluxToPatches sits inside `if (f.correctPhi && !skipCorrectPhi)`).
    //
    // COARSENING was the direction nothing guarded: every guard is `size() < n`, so a SHRINKING patch left
    // a long stale vector that passed and decided refValue per face at old face indices with no diagnostic.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        pif_ = this->patchInternalField(internal);
        // NO rebuild() HERE. OpenFOAM's post-map state is the MAPPED refValue and valueFraction -- its
        // updateCoeffs runs at the next assembly, on the flux as it is THEN. Recomputing here would make
        // brae's mapped state differ from OpenFOAM's in exactly the window a mapper gate reads.
    }

    VariableHeightFlowRatePatchField(
        const FvPatch& p,
        scalar lowerBound,
        scalar upperBound,
        std::vector<scalar> readValue)
        : MixedPatchField<scalar>(p, /*uniform=*/false, scalar(0),
                                  std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0)),
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          lowerBound_(lowerBound),
          upperBound_(upperBound),
          extrapolatePending_(readValue.size() != static_cast<std::size_t>(p.size))
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool isVariableHeightFlowRate() const override { return true; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        rebuild();
    }
    // the first evaluate with cells may only extrapolate (a `value`-less entry); from the next on it repeats
    bool evaluateRepeats() const override { return !extrapolatePending_; }
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (!internal.empty())
        {
            pif_ = this->patchInternalField(internal);
            if (extrapolatePending_)
            {
                // extrapolateInternal() for a `value`-less entry, at the first evaluate that has the cells
                extrapolatePending_ = false;
                if (!this->valueFractionComputed())
                {
                    this->value_ = pif_;
                    return;
                }
            }
            rebuild();
        }
        MixedPatchField<scalar>::evaluate(internal);
    }

private:
    // updateCoeffs. SMALL is OpenFOAM's 1e-15 for a double scalar.
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (phi_.size() < n || pif_.size() < n) return;
        std::vector<scalar> ref(n, scalar(0));
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!(phi_[i] < scalar(-1e-15))) continue;
            const scalar a = pif_[i];
            ref[i] = (a < lowerBound_) ? scalar(0) : ((a > upperBound_) ? scalar(1) : a);
            vf[i] = scalar(1);
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    scalar lowerBound_;
    scalar upperBound_;
    bool extrapolatePending_;
    std::vector<scalar> phi_;
    std::vector<scalar> pif_;
};

// variableHeightFlowRateInletVelocity (OF ...InletVelocityFvPatchVectorField): a fixedValue that
// updateCoeffs rebuilds from the phase field's values ON THIS PATCH, clipped to [0, 1]
// (variableHeightFlowRateInletVelocityFvPatchVectorField.C:103-139):
//     avgU = -flowRate(t)/gSum(magSf*alpha_p),   U_p = n*avgU*alpha_p
// so the prescribed VOLUME rate of water enters through the wet part of the inlet only, whatever height
// that is. The constructor is fixedValue's: the file's `value`, mandatory, stands until the first
// updateCoeffs. brae's patch cannot look alpha up; the driver hands it over where OpenFOAM's updateCoeffs
// runs, the momentum assembly.
// outletPhaseMeanVelocity (outletPhaseMeanVelocityFvPatchVectorField.C:130-163): a mixed U condition that
// holds the outflow's PHASE-MEAN normal speed at Umean. Its updateCoeffs clips the named phase field's
// stored patch values to [0, 1], forms Uzgmean = gSum(alpha*(Sf & Uzg))/gSum(alpha*magSf) from the face
// cells Uzg AS THEY STAND, and sets ONE valueFraction for the patch:
//     Uzgmean >= Umean:  refValue = 0,                    valueFraction = 1 - Umean/Uzgmean
//     otherwise:         refValue = (Umean + Uzgmean)*nf, valueFraction = 1 - Uzgmean/Umean
// then mixed's evaluate blends. Everything else is mixed's: fixesValue true, assignable false, operator=
// empty. autoMap: TRUE from ExtrapolatedValuePatchField -- refValue and valueFraction are rebuilt at every
// updateCoeffs from the fields, and the read value is mapped as the base maps it.
class OutletPhaseMeanVelocityPatchField : public MixedPatchField<vector>
{
public:
    OutletPhaseMeanVelocityPatchField(
        const FvPatch& p,
        scalar Umean,
        std::string alphaName,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, true, vector{0, 0, 0}, {}, /*velocitySign=*/false, /*freestream=*/false,
                                  std::move(readValue)),
          Umean_(Umean),
          alphaName_(std::move(alphaName))
    {
        // outletPhaseMeanVelocityFvPatchVectorField.C, dictionary constructor: refValue 0, refGrad 0,
        // valueFraction 0 -- so snGrad() is 0 until the first updateCoeffs. MixedPatchField seeds 0.5.
        // MEASURED on RAS/DTCHull with `cache { grad(U); }`: kOmegaSST's validate forms grad(U) before that
        // update, gaussGrad's boundary correction takes this snGrad(), and the first UEqn reuses the
        // field; with 0.5 the outlet's boundary gradient was 1.7 off and p_rgh 5.5e-06, k 2.7e-02 against
        // OpenFOAM at the first step. Uncached, nothing reads the coefficients before the update.
        this->seedValueFraction(scalar(0));
    }
    bool isOutletPhaseMeanVelocity() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updatePhaseMean(
        const std::vector<scalar>& alphaPatch,
        const std::vector<vector>& internal,
        const std::vector<vector>& Sf,
        const std::vector<scalar>& magSf) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        if (alphaPatch.size() != static_cast<std::size_t>(n))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": the phase field `"
                + alphaName_ + "` has no values on this patch.");
        const std::vector<vector> Uzg = this->patchInternalField(internal);
        // gSum in face order, of alphap*(Sf & Uzg) and alphap*magSf; alphap = min(max(alpha, 0), 1)
        scalar sumFlux = 0;
        scalar sumArea = 0;
        for (label i = 0; i < n; ++i)
        {
            const std::size_t fi = static_cast<std::size_t>(this->patch_.start + i);
            scalar a = alphaPatch[static_cast<std::size_t>(i)];
            a = (a > scalar(0)) ? a : scalar(0);
            a = (a < scalar(1)) ? a : scalar(1);
            const vector& S = Sf[fi];
            const vector& u = Uzg[static_cast<std::size_t>(i)];
            sumFlux += a*(S.x*u.x + S.y*u.y + S.z*u.z);
            sumArea += a*magSf[fi];
        }
        if (!(sumArea > scalar(0)))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": no `" + alphaName_ + "` on "
                "the patch, so gSum(alpha*magSf) is 0 and OpenFOAM's phase mean is 0/0; refusing.");
        const scalar Uzgmean = sumFlux/sumArea;
        std::vector<vector> ref(static_cast<std::size_t>(n), vector{0, 0, 0});
        scalar vf;
        if (Uzgmean >= Umean_)
        {
            vf = 1.0 - Umean_/Uzgmean;
        }
        else
        {
            vf = 1.0 - Uzgmean/Umean_;
            const scalar s = Umean_ + Uzgmean;
            for (label i = 0; i < n; ++i)
            {
                // patch().nf() is Sf()/magSf(), formed here from the same arrays
                const std::size_t fi = static_cast<std::size_t>(this->patch_.start + i);
                const vector nf{Sf[fi].x/magSf[fi], Sf[fi].y/magSf[fi], Sf[fi].z/magSf[fi]};
                ref[static_cast<std::size_t>(i)] = vector{s*nf.x, s*nf.y, s*nf.z};
            }
        }
        if (!std::isfinite(vf))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": the valueFraction is not "
                "finite (Umean " + std::to_string(Umean_) + ", phase mean " + std::to_string(Uzgmean) + ").");
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::vector<scalar>(static_cast<std::size_t>(n), vf));
    }

private:
    scalar      Umean_;
    std::string alphaName_;
};

class VariableHeightFlowRateInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly -- and note the contrast with the SCALAR patch of
    // nearly the same name above, which needed its own map. This one DISCARDS the alpha it is handed (it is
    // a by-value argument, and a short one throws) and rebuilds the whole profile at every assembly;
    // the scalar one STORES its flux, which is what had to be mapped.
    VariableHeightFlowRateInletVelocityPatchField(
        const FvPatch& p,
        Function1 flowRate,
        std::string alphaName,
        bool valueUniform,
        const vector& uniformValue,
        const std::vector<vector>& values)
        : FixedValuePatchField<vector>(p, valueUniform, uniformValue, values),
          flowRate_(std::move(flowRate)),
          alphaName_(std::move(alphaName))
    {}
    bool isVariableHeightFlowRateInlet() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromAlphaPatch(
        const std::vector<scalar>& alphap,
        scalar time) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        if (alphap.size() < static_cast<std::size_t>(n))
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': needs the phase fraction on every face of the patch, and was given fewer.");
        if (!flowRate_.isConstant() && time != time)
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': the flow rate is a function of time and the caller supplied no time.");
        std::vector<scalar> a(static_cast<std::size_t>(n));
        scalar wetArea = 0;
        for (label i = 0; i < n; ++i)
        {
            a[i] = std::fmin(std::fmax(alphap[i], scalar(0)), scalar(1));
            wetArea += this->patch_.magSf[i] * a[i];
        }
        // OpenFOAM divides whatever the sum is; a dry inlet is a division by zero there and a refusal here
        if (!(wetArea > scalar(0)))
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': gSum(magSf*alpha) is not positive -- the inlet holds no water to carry the flow rate.");
        const scalar avgU = -flowRate_.value(flowRate_.isConstant() ? scalar(0) : time) / wetArea;
        std::vector<vector> v(static_cast<std::size_t>(n));
        for (label i = 0; i < n; ++i)
        {
            v[i] = this->patch_.nf[i] * (avgU * a[i]);
        }
        this->setStoredValues(std::move(v));
    }

private:
    Function1 flowRate_;
    std::string alphaName_;
};

// permeableAlphaPressureInletOutletVelocity (OF pressurePermeableAlphaInletOutletVelocityFvPatchVectorField,
// whose TypeName is the name above): a wall that is a WALL where it is wet and OPEN where it is dry. A
// mixed condition with a SCALAR valueFraction, refGrad 0 (.C:127-178):
//     refValue      = (phi/magSf)*n
//     valueFraction = neg(phi)
//     with `alpha`: valueFraction = max(pos(alpha_p - alphaMin), valueFraction), and refValue = 0 on
//                   every face where that is 1
// so a wet face, and any face the flux ENTERS through, holds U = 0, and a dry face the flux leaves
// through is zeroGradient. pos is STRICT in this OpenFOAM (Scalar.H:243, s > 0). The dictionary
// constructor reads `value` (mandatory) and seeds refValue 0, refGrad 0, valueFraction 1 (.C:86-90).
// assignable() is TRUE (.H:185), overriding mixed. phi is the VOLUMETRIC flux here; a mass flux would
// divide by rho and is refused where the patch is built.
// NOT PORTED: operator=(pvf), which stores lerp(pvf, n*(n & pvf), valueFraction) (.C:199-207). The one
// assignment interFoam makes to U is followed at once by U.correctBoundaryConditions() (pEqn.H:58-59),
// which replaces what it stored; the wall's U agrees with the `value` OpenFOAM writes to 1e-13.
class PermeableAlphaPressureInletOutletVelocityPatchField : public MixedPatchField<vector>
{
public:
    // THE TOLD STATE IS MAPPED -- see the note on variableHeightFlowRate above, which this follows. Both
    // the flux and the phase fraction go through the mapper the fields they came from go through: phi's
    // patch arrays by mapSurfaceField and alpha1's patch field by this same FvPatchFieldMapping, in the
    // scalar loop that runs BEFORE this vector one (dynamic_refine_fv_mesh_cpp.cu:2089-2113).
    //
    // OpenFOAM's pressurePermeableAlphaInletOutletVelocity overrides no autoMap either: its members are
    // four words and scalars (.H:107-116) and its updateCoeffs looks phi and alpha up every call
    // (.C:135,163-165). mixedFvPatchField::autoMap (mixedFvPatchField.C:198-209) is all it inherits.
    //
    // correctUphiBCs DOES NOT COVER THIS PATCH, so it is not re-told before the change is seen: it skips
    // `!Up.fixesValue()` (inter_correct_phi_cpp.cu:114) and a mixed field fixes no value.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        MixedPatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        if (!alpha_.empty()) mapFieldThrough(alpha_, pm, scalar(0));
        if (!rho_.empty())
        {
            mapFieldThrough(rho_, pm, scalar(0));
        }
        // NO rebuild() HERE, for the reason given on variableHeightFlowRate: OpenFOAM's post-map
        // coefficients are the mapped ones, and its updateCoeffs runs at the next assembly.
    }

    // OpenFOAM OVERRIDES operator= here too, so this does not inherit mixed's false
    // (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C): the assigned value is
    // lerp(rhs, n*(n & rhs), valueFraction()) -- the normal component alone where the fraction is 1.
    bool ofAssignmentWritesValue() const override { return true; }
    PermeableAlphaPressureInletOutletVelocityPatchField(
        const FvPatch& p,
        std::string alphaName,
        scalar alphaMin,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0},
                                  std::vector<vector>(static_cast<std::size_t>(p.size), vector{0, 0, 0}),
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          alphaName_(std::move(alphaName)),
          alphaMin_(alphaMin)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(1));
    }
    bool assignable() const override { return true; }
    bool needsAlphaPatchValues() const override { return alphaName_ != "none"; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        rebuild();
    }
    void updateFromAlphaValues(const std::vector<scalar>& alphap) override
    {
        alpha_ = alphap;
        rebuild();
    }
    // The MASS-flux form, for a solver whose phi is one (rhoCentralFoam): refValue (phi/(rho*magSf))*n with rho's
    // PATCH field as the solver holds it at this update (the .C's dimMass/dimTime branch, :142-147). Not reached
    // through updateFromFlux, which interFoam calls with its volumetric flux, nor through updateFromDensity, which
    // interFoam calls on every U patch for flowRateInletVelocity; the caller names this class.
    void updateFromMassFlux(
        const std::vector<scalar>& phip,
        const std::vector<scalar>& rhop)
    {
        if (rhop.size() != phip.size())
        {
            throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + this->patch_.name
                                     + ": the mass flux and rho's patch values are not one per face each.");
        }
        rho_ = rhop;
        phi_ = phip;
        rebuild();
    }

private:
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool withAlpha = alphaName_ != "none";
        if (phi_.size() < n || (withAlpha && alpha_.size() < n)) return;
        // CONTROL BRAE_CONTROL_PERMEABLE_RHO_DROPPED=1: a mass flux taken as the volumetric one, phi/magSf (the
        // .C's dimVolume/dimTime branch on the wrong flux) -- the one difference of the mass form
        static const bool rhoDropped = std::getenv("BRAE_CONTROL_PERMEABLE_RHO_DROPPED") != nullptr;
        const bool massFlux = !rho_.empty() && !rhoDropped;
        std::vector<vector> ref(n, vector{0, 0, 0});
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const scalar un = massFlux ? phi_[i] / (rho_[i] * this->patch_.magSf[f]) : phi_[i] / this->patch_.magSf[f];
            ref[i] = this->patch_.nf[f] * un;
            vf[i] = (phi_[i] < scalar(0)) ? scalar(1) : scalar(0);
            if (withAlpha)
            {
                const scalar cut = (alpha_[i] - alphaMin_ > scalar(0)) ? scalar(1) : scalar(0);
                vf[i] = std::fmax(cut, vf[i]);
                if (vf[i] == scalar(1))
                {
                    ref[i] = vector{0, 0, 0};
                }
            }
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    std::string alphaName_;
    scalar alphaMin_;
    std::vector<scalar> phi_;
    std::vector<scalar> alpha_;
    // rho's patch values of the mass-flux form (updateFromMassFlux); empty under a volumetric flux
    std::vector<scalar> rho_;
};

// THE PRESSURE-DRIVEN VELOCITY INLETS: the velocity a face takes from the flux the pressure solve leaves there.
//   pressureInletVelocity                fixedValue n*phi/magSf (pressureInletVelocityFvPatchVectorField.C:105-137)
//   pressureInletUniformVelocity         that, then nf*gSum(Sf & U_b)/gSum(magSf)
//                                        (pressureInletUniformVelocityFvPatchVectorField.C:93-107)
//   pressureDirectedInletVelocity        fixedValue inletDir*phi/((n & inletDir)*magSf)
//                                        (pressureDirectedInletVelocityFvPatchVectorField.C:138-164)
//   pressureDirectedInletOutletVelocity  mixed: refValue as the directed inlet's, valueFraction neg(phi)
//                                        (pressureDirectedInletOutletVelocityFvPatchVectorField.C:146-182)
//   pressureNormalInletOutletVelocity    mixed: refValue n*phi/magSf, valueFraction neg(phi)
//                                        (pressureNormalInletOutletVelocityFvPatchVectorField.C:112-148)
// with phi/(rho_b*...) under a mass flux. Every one is assignable (their .H:155, :137, :168, :169, :164), so
// constrainHbyA leaves HbyA's own extrapolated value on its faces (constrainHbyA.C:56-69). The two fixedValue kinds
// are carried as a mixed field whose valueFraction is 1, which gives fixedValue's four coefficients. The dictionary
// constructors read `value` MUST_READ; the inlet-outlet pair start from refValue = value, valueFraction 0
// (pressureDirectedInletOutletVelocityFvPatchVectorField.C:74-89, pressureNormalInletOutletVelocityFvPatchVectorField.C:
// 72-91), the fixedValue kinds from the value itself.
// The host side runs updateCoeffs when it is told the flux (updateFromFlux), as interFoam tells it: a volumetric flux.
// The SIMPLE-family device driver runs the same update on the device (DeviceSimpleSolver::updatePressureFluxU).
enum class PressureFluxKind : int
{
    Inlet = 1,
    InletUniform = 2,
    Directed = 3,
    DirectedInletOutlet = 4,
    NormalInletOutlet = 5
};

class PressureFluxVelocityPatchField : public MixedPatchField<vector>
{
public:
    // OpenFOAM's members are two words and, for the directed pair, inletDir_, which its mapping constructor maps
    // (pressureDirectedInletVelocityFvPatchVectorField.C:64); its updateCoeffs looks phi up every call
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        MixedPatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        if (!dir_.empty()) mapFieldThrough(dir_, pm, vector{0, 0, 0});
    }

    // every one overrides operator= (pressureInletVelocityFvPatchVectorField.C:150-156 and the others' own), so an
    // assignment writes the patch's value; its updateCoeffs replaces it at the next evaluate
    bool ofAssignmentWritesValue() const override { return true; }
    PressureFluxVelocityPatchField(
        const FvPatch& p,
        PressureFluxKind kind,
        std::vector<vector> direction,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, readValue,
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          kind_(kind),
          dir_(std::move(direction))
    {
        const bool io = kind == PressureFluxKind::DirectedInletOutlet || kind == PressureFluxKind::NormalInletOutlet;
        this->vf_.assign(static_cast<std::size_t>(p.size), io ? scalar(0) : scalar(1));
    }
    bool assignable() const override { return true; }
    PressureFluxKind kind() const { return kind_; }

    // the three fixedValue kinds' operator=, which the evaluate of a still-updated() patch leaves in place:
    //   pressureInletVelocity          n*(n & pvf)        (pressureInletVelocityFvPatchVectorField.C:152-158)
    //   pressureInletUniformVelocity   nf*gSum(Sf & pvf)/gSum(magSf)
    //                                                     (pressureInletUniformVelocityFvPatchVectorField.C:109-115)
    //   pressureDirectedInletVelocity  inletDir*(inletDir & pvf)
    //                                                     (pressureDirectedInletVelocityFvPatchVectorField.C:188-194)
    // The inlet-outlet pair are mixed: their evaluate re-forms the value, so the assignment is lost there. MEASURED on
    // the bc_rows interFoam fixture (momentumPredictor no, the top open to the atmosphere): with the assignment dropped
    // U on the top 6.6e-03 from OpenFOAM (pressureInletVelocity) and U 1.2e-05 (pressureInletUniformVelocity), with it
    // 3.2e-10 and 1.0e-10 (Arrhenius 6716068, 6716067).
    // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_ASSIGN_DROPPED=1: the assignment dropped, the assembly's value kept
    void assignFromCellsWhileUpdated(const std::vector<vector>& pif) override
    {
        static const bool dropped = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_ASSIGN_DROPPED") != nullptr;
        const bool io = kind_ == PressureFluxKind::DirectedInletOutlet || kind_ == PressureFluxKind::NormalInletOutlet;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (dropped || io || pif.size() != n)
        {
            return;
        }
        std::vector<vector> v(n, vector{0, 0, 0});
        if (kind_ == PressureFluxKind::InletUniform)
        {
            scalar flux = 0;
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label f = static_cast<label>(i);
                const vector Sf = this->patch_.nf[f]*this->patch_.magSf[f];
                flux += Sf.x*pif[i].x + Sf.y*pif[i].y + Sf.z*pif[i].z;
                area += this->patch_.magSf[f];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = (this->patch_.nf[static_cast<label>(i)]*flux)/area;
            }
        }
        else
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector a = kind_ == PressureFluxKind::Directed ? dir_[i] : this->patch_.nf[static_cast<label>(i)];
                v[i] = a*(a.x*pif[i].x + a.y*pif[i].y + a.z*pif[i].z);
            }
        }
        // valueFraction 1: the evaluate that follows leaves refValue, which is now the assigned value
        this->value_ = v;
        this->setRefValues(std::move(v));
    }
    // inletDirection per face, for the directed pair (empty for the others)
    const std::vector<vector>& direction() const { return dir_; }

    // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN=1: never rebuilt, the dictionary's state for the whole run (the same
    // control the device driver's update takes)
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        phi_ = phip;
        rebuild();
    }

private:
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (phi_.size() < n) return;
        const bool directed = kind_ == PressureFluxKind::Directed || kind_ == PressureFluxKind::DirectedInletOutlet;
        const bool io = kind_ == PressureFluxKind::DirectedInletOutlet || kind_ == PressureFluxKind::NormalInletOutlet;
        std::vector<vector> ref(n, vector{0, 0, 0});
        std::vector<scalar> vf(n, scalar(1));
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const vector nf = this->patch_.nf[f];
            if (directed)
            {
                const vector d = dir_[i];
                const scalar ndmagS = (nf.x*d.x + nf.y*d.y + nf.z*d.z)*this->patch_.magSf[f];
                ref[i] = (d*phi_[i])/ndmagS;
            }
            else
            {
                ref[i] = (nf*phi_[i])/this->patch_.magSf[f];
            }
            if (io)
            {
                vf[i] = (phi_[i] < scalar(0)) ? scalar(1) : scalar(0);
            }
        }
        // the patch's mean normal velocity on every face, nf*gSum(Sf & U_b)/gSum(magSf). Sf is nf*magSf here: the host
        // patch keeps no Sf, and the product differs from the mesh's Sf in the last bit
        if (kind_ == PressureFluxKind::InletUniform)
        {
            scalar flux = 0;
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label f = static_cast<label>(i);
                const vector Sf = this->patch_.nf[f]*this->patch_.magSf[f];
                flux += Sf.x*ref[i].x + Sf.y*ref[i].y + Sf.z*ref[i].z;
                area += this->patch_.magSf[f];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                ref[i] = (this->patch_.nf[static_cast<label>(i)]*flux)/area;
            }
        }
        // THE THREE fixedValue KINDS MOVE THEIR STORED VALUE HERE: their updateCoeffs ends in operator==
        // (pressureInletVelocityFvPatchVectorField.C:119, pressureInletUniformVelocityFvPatchVectorField.C:103,
        // pressureDirectedInletVelocityFvPatchVectorField.C:151), so the value fvc::grad(U) reads after the momentum
        // assembly is already the new flux's, where a mixed condition's stored value waits for the evaluate. MEASURED
        // on the bc_rows interFoam fixture (the top open to the atmosphere), pressureInletVelocity: U 4.5e-06 from
        // OpenFOAM with the value moved at the evaluate only, 3.2e-10 with it moved here (Arrhenius 6716068, 6716067).
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_VALUE_AT_EVALUATE=1: the stored value moves at the evaluate only
        static const bool atEvaluate = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_VALUE_AT_EVALUATE") != nullptr;
        if (!io && !atEvaluate)
        {
            this->value_ = ref;
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    PressureFluxKind kind_;
    std::vector<vector> dir_;
    std::vector<scalar> phi_;
};

// THE FLOW-RATE OUTLETS, AND flowRateInletVelocity's EXTRAPOLATED PROFILE: the cells' velocity, its normal component
// clipped to the patch's direction of flow and scaled to a flow rate -- or shifted, where the clipped profile carries half
// the rate or less -- its tangential component kept:
//   flowRateOutletVelocity         nUp = max(n & U_c, 0), the rate volumetricFlowRate|massFlowRate
//                                  (flowRateOutletVelocityFvPatchVectorField.C:143-182)
//   matchedFlowRateOutletVelocity  the same, the rate -gSum(rho_in*(Sf_in & U_in)) on the inletPatch's stored values
//                                  (matchedFlowRateOutletVelocityFvPatchVectorField.C:125-185)
//   flowRateInletVelocity with extrapolateProfile true
//                                  nUp = min(n & U_c, 0), the estimate and the shift negated
//                                  (flowRateInletVelocityFvPatchVectorField.C:162-191)
// with every sum weighted by rho_b under a mass rate: the registered rho's patch values, else the condition's constant
// rhoOutlet|rhoInlet (flowRateOutletVelocityFvPatchVectorField.C:192-217, flowRateInletVelocity...C:208-233). Each is a
// fixedValue whose updateCoeffs ends in operator==, carried as a mixed field of valueFraction 1 (fixedValue's four
// coefficients); none overrides assignable() or operator=, so constrainHbyA puts U_b on HbyA's faces and an assignment
// leaves the value. The value is read (MUST_READ for the rows brae takes: without one OpenFOAM evaluates from the cells at
// construction, which brae refuses) and stands until the first updateCoeffs, the momentum assembly. The driver hands the
// update its inputs: the cells' velocity, rho_b, and the matched outlet's rate (updateFromCells).
enum class ScaledProfileKind : int
{
    Outlet = 1,
    MatchedOutlet = 2,
    InletExtrapolated = 3
};

class ScaledProfileVelocityPatchField : public MixedPatchField<vector>
{
public:
    ScaledProfileVelocityPatchField(
        const FvPatch& p,
        ScaledProfileKind kind,
        scalar rate,
        bool mass,
        scalar rhoFallback,
        std::string inletPatch,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, readValue,
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          kind_(kind),
          rate_(rate),
          mass_(mass),
          rhoFallback_(rhoFallback),
          inletPatch_(std::move(inletPatch))
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(1));
    }
    bool autoMapComplete() const override { return true; }
    ScaledProfileKind kind() const { return kind_; }
    // the outlet's and the extrapolated inlet's rate (a constant Function1: the factory takes no other)
    scalar rate() const { return rate_; }
    // a mass rate, its sums weighted by rho_b
    bool mass() const { return mass_; }
    // rhoOutlet|rhoInlet, the density where no rho is registered; negative where the case gave none
    scalar rhoFallback() const { return rhoFallback_; }
    // the registered field a mass rate is weighted by, `rho` unless the entry names one the driver carries
    // (flowRateDensity)
    const std::string& densityField() const { return densityField_; }
    void setDensityField(const std::string& name) { densityField_ = name; }
    const std::string& inletPatch() const { return inletPatch_; }
    // the clipping direction: +1 an outlet's outflow, -1 the inlet's inflow
    scalar sign() const { return kind_ == ScaledProfileKind::InletExtrapolated ? scalar(-1) : scalar(1); }

    // updateCoeffs. `pif` the patch's cells' velocity; `rhoB` the registered rho's patch values, EMPTY where no rho is
    // registered; `rate` the rate this update matches (the matched outlet's from its inlet patch, rate() otherwise).
    // CONTROL BRAE_CONTROL_SCALED_PROFILE_U_FROZEN=1: never rebuilt, the file's value for the whole run
    void updateFromCells(
        const std::vector<vector>& pif,
        const std::vector<scalar>& rhoB,
        scalar rate)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (pif.size() != n || (mass_ && !rhoB.empty() && rhoB.size() != n))
        {
            throw std::runtime_error("brae: a flow-rate velocity patch was handed cell or density values of the wrong "
                                     "size");
        }
        std::vector<scalar> rho(n, scalar(1));
        if (mass_)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                rho[i] = rhoB.empty() ? rhoFallback_ : rhoB[i];
            }
        }
        const scalar s = sign();
        std::vector<vector> Up(n);
        std::vector<scalar> nUp(n);
        scalar estimated = 0;
        scalar rhoArea = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const vector nf = this->patch_.nf[f];
            const scalar un = nf.x*pif[i].x + nf.y*pif[i].y + nf.z*pif[i].z;
            Up[i] = pif[i] - nf*un;
            nUp[i] = s > 0 ? std::max(un, scalar(0)) : std::min(un, scalar(0));
            estimated += rho[i]*(this->patch_.magSf[f]*nUp[i]);
            rhoArea += rho[i]*this->patch_.magSf[f];
        }
        estimated = s*estimated;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (estimated > scalar(0.5)*rate)
            {
                nUp[i] *= (std::abs(rate)/std::abs(estimated));
            }
            else
            {
                nUp[i] += s*((rate - estimated)/rhoArea);
            }
            Up[i] = Up[i] + this->patch_.nf[static_cast<label>(i)]*nUp[i];
        }
        this->value_ = Up;
        this->setRefValues(std::move(Up));
    }

private:
    ScaledProfileKind kind_;
    scalar rate_;
    bool mass_;
    scalar rhoFallback_;
    std::string inletPatch_;
    std::string densityField_ = "rho";
};

// THE GEOMETRIC VELOCITY INLETS: a fixedValue formed from the faces' positions about an axis.
//   swirlInletVelocity          axial(r)*axisHat + radial(r)*rHat + tangential(r)*(axisHat ^ rHat), the Function1s of
//                               the radius r in the plane of rotation (swirlInletVelocityFvPatchVectorField.C:124-151)
//   cylindricalInletVelocity    ((omega*axisHat) ^ d) + axisHat*axial + radial*d/|d|, d the face centre's offset from
//                               the axis, omega = rpm*pi/30 (cylindricalInletVelocityFvPatchVectorField.C:125-150)
//   swirlFlowRateInletVelocity  (axisHat ^ omega*(Cf - origin)) + n*(-flowRate/gSum(magSf)) under a volumetric flux
//                               (swirlFlowRateInletVelocityFvPatchVectorField.C:145-198); origin and axis default to the
//                               patch's area-weighted centre and -gSum(Sf)/gSum(magSf) (.C:56-88)
// cylindrical's and swirlFlowRate's Function1s are of TIME (.C:135, :156); brae takes them constant only, which the
// factory enforces, so the formed value is the same at every update. swirlInlet's are of the radius alone. Each reads
// its `value` (fixedValueFvPatchField's dictionary constructor, MUST_READ), and OpenFOAM keeps it until the first
// updateCoeffs: the start-value mechanism of uniformNormalFixedValue (startFromValue below) carries that.
enum class GeometricInletKind : int
{
    Swirl = 1,
    Cylindrical = 2,
    SwirlFlowRate = 3
};

class GeometricInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    GeometricInletVelocityPatchField(
        const FvPatch& p,
        GeometricInletKind kind,
        vector origin,
        vector axis,
        std::map<std::string, Function1> f1,
        std::vector<vector> readValue)
        : FixedValuePatchField<vector>(p, false, vector{}, form(p, kind, origin, axis, f1)),
          kind_(kind),
          origin_(origin),
          axis_(axis),
          f1_(std::move(f1)),
          startValue_(std::move(readValue))
    {
    }

    // updateCoeffs' value at every evaluate; setStoredValues evaluates, which lands back here.
    // CONTROL BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED=1: the file's `value` for the whole run, the profile never formed
    void evaluate(const std::vector<vector>& internal) override
    {
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        static const bool unformed = std::getenv("BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED") != nullptr;
        storing_ = true;
        this->setStoredValues(unformed ? startValue_ : form(this->patch_, kind_, origin_, axis_, f1_));
        storing_ = false;
        startPending_ = false;
    }
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formed value from the start (uniformNormalFixedValue's control)
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        static const bool unformed = std::getenv("BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED") != nullptr;
        firstUpdate_ = unformed ? startValue_ : form(this->patch_, kind_, origin_, axis_, f1_);
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<vector>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }
    GeometricInletKind kind() const { return kind_; }
    // swirlFlowRateInletVelocity naming `rho thermo:rho`: its mass-flux update divides by that field's patch values
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:181-184 lookupPatchField(rhoName_)), heRhoThermo's thermo:rho
    bool thermoRho() const { return thermoRho_; }
    void setThermoRho(bool on) { thermoRho_ = on; }
    const vector& origin() const { return origin_; }
    const vector& axis() const { return axis_; }
    // swirlFlowRateInletVelocity's two terms, axisHat ^ omega*(Cf - origin) and n*avgU
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:159-170), for a driver whose flux is a mass flux: there the second is
    // divided by rho_b at every update (.C:181-184). The rate and rpm are constant in time (the factory's check)
    void swirlFlowRateTerms(
        std::vector<vector>& tangential,
        std::vector<vector>& normal) const
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        tangential.assign(n, vector{0, 0, 0});
        normal.assign(n, vector{0, 0, 0});
        if (kind_ != GeometricInletKind::SwirlFlowRate)
        {
            return;
        }
        const auto rate = f1_.find("flowRate");
        const auto rpm = f1_.find("rpm");
        scalar totArea = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            totArea += this->patch_.magSf[i];
        }
        const scalar avgU = -(rate == f1_.end() ? scalar(0) : rate->second.value(0))/totArea;
        const scalar omega = (rpm == f1_.end() ? scalar(0) : rpm->second.value(0))*M_PI/30.0;
        const vector axisHat = axis_/mag(axis_);
        for (std::size_t i = 0; i < n; ++i)
        {
            tangential[i] = cross(axisHat, omega*(this->patch_.Cf[i] - origin_));
            normal[i] = this->patch_.nf[i]*avgU;
        }
    }
    const std::map<std::string, Function1>& function1s() const { return f1_; }

    // swirlFlowRateInletVelocity's defaults, from the patch (.C:66-83): gSum(Cf*magSf)/gSum(magSf) and
    // -gSum(Sf)/gSum(magSf), summed in face order; Sf is nf*magSf, the host patch keeping no Sf
    static vector areaCentre(const FvPatch& p)
    {
        vector sum{0, 0, 0};
        scalar area = 0;
        for (label i = 0; i < p.size; ++i)
        {
            sum += p.Cf[static_cast<std::size_t>(i)]*p.magSf[static_cast<std::size_t>(i)];
            area += p.magSf[static_cast<std::size_t>(i)];
        }
        return sum/area;
    }
    static vector inwardAxis(const FvPatch& p)
    {
        vector sum{0, 0, 0};
        scalar area = 0;
        for (label i = 0; i < p.size; ++i)
        {
            sum += p.nf[static_cast<std::size_t>(i)]*p.magSf[static_cast<std::size_t>(i)];
            area += p.magSf[static_cast<std::size_t>(i)];
        }
        return (vector{0, 0, 0} - sum)/area;
    }

private:
    static std::vector<vector> form(
        const FvPatch& p,
        GeometricInletKind kind,
        const vector& origin,
        const vector& axis,
        const std::map<std::string, Function1>& f1)
    {
        auto fn = [&](const char* key, scalar x)
        {
            const auto it = f1.find(key);
            return it == f1.end() ? scalar(0) : it->second.value(x);
        };
        const std::size_t n = static_cast<std::size_t>(p.size);
        std::vector<vector> v(n, vector{0, 0, 0});
        const vector axisHat = axis/mag(axis);
        if (kind == GeometricInletKind::Swirl)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                vector r = p.Cf[i] - origin;
                r -= dot(axisHat, r)*axisHat;
                const scalar magr = mag(r);
                const vector rHat = r/magr;
                v[i] = fn("axialVelocity", magr)*axisHat + fn("radialVelocity", magr)*rHat
                     + fn("tangentialVelocity", magr)*cross(axisHat, rHat);
            }
        }
        else if (kind == GeometricInletKind::Cylindrical)
        {
            // constant in time (the factory's check): the value at t = 0 is the value at every t
            const scalar axial = fn("axialVelocity", 0);
            const scalar radial = fn("radialVelocity", 0);
            const scalar omega = fn("rpm", 0)*M_PI/30.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector r = p.Cf[i] - origin;
                const vector d = r - dot(axisHat, r)*axisHat;
                const vector tangVel = cross(omega*axisHat, d);
                v[i] = tangVel + axisHat*axial + (radial*d)/mag(d);
            }
        }
        else
        {
            scalar totArea = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                totArea += p.magSf[i];
            }
            const scalar avgU = -fn("flowRate", 0)/totArea;
            const scalar omega = fn("rpm", 0)*M_PI/30.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = cross(axisHat, omega*(p.Cf[i] - origin)) + p.nf[i]*avgU;
            }
        }
        return v;
    }

    bool thermoRho_ = false;
    GeometricInletKind kind_;
    vector origin_;
    vector axis_;
    std::map<std::string, Function1> f1_;
    bool storing_ = false;
    std::vector<vector> startValue_;    // the file's `value`
    std::vector<vector> firstUpdate_;   // the formed value, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// pressureInletOutletParSlipVelocity (unit U12): a mixed condition that lets the flow in with the cell's tangential
// velocity and the flux's normal one, and lets it out at zero gradient. Its updateCoeffs (.C:117-156) sets
//     refValue      = (I - nn) & pif + n*phi/magSf        (n*phi/(rho*magSf) under a mass flux)
//     valueFraction = neg(phi)
// and does NOT evaluate: the stored value moves at the next evaluate, which blends with that refValue whatever the cells
// have become since. The dictionary constructor reads `value` MUST_READ, and starts refValue at it and valueFraction at
// 0 (.C:83-86); assignment is fvPatchField's own (.C:172-178), and the patch is assignable (.H:165). Only the device
// drivers of simpleFoam, pimpleFoam and rhoSimpleFoam carry the update (DeviceSimpleSolver::updatePermeableU), from U's
// cells at the instant OpenFOAM's updateCoeffs reads them; the host classes' updateFromFlux has no cells to read and
// refuses by name.
class PressureInletOutletParSlipVelocityPatchField : public MixedPatchField<vector>
{
public:
    PressureInletOutletParSlipVelocityPatchField(
        const FvPatch& p,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p,
                                  /*uniform=*/false,
                                  vector{0, 0, 0},
                                  readValue,
                                  /*velocitySign=*/true,
                                  /*freestream=*/false,
                                  readValue)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool assignable() const override
    {
        return true;
    }
    bool ofAssignmentWritesValue() const override
    {
        return true;
    }
    void updateFromFlux(const std::vector<scalar>&) override
    {
        throw std::runtime_error(
            "brae: patch " + this->patch_.name + " is pressureInletOutletParSlipVelocity, whose update reads U's cells "
            "(.C:130-131), which this path does not hand it; only the device drivers of simpleFoam, pimpleFoam and "
            "rhoSimpleFoam carry it.");
    }
};

// prghPermeableAlphaTotalPressure (OF prghPermeableAlphaTotalPressureFvPatchScalarField): the pressure
// half of the same wall. A mixed condition that constrainPressure drives through updateSnGrad(snGradp),
// as it drives fixedFluxPressure (.C:151-212):
//     refValue      = p0 - 0.5*rho_p*neg(phi_p)*magSqr(U_p) - rho_p*((g & Cf) - ghRef)
//     refGrad       = snGradp
//     valueFraction = 1 - pos(alpha_p - alphaMin)            (left at 0 without an `alpha`)
// so a WET face takes the flux-consistent gradient a wall takes, and a DRY one the total pressure in
// p_rgh's terms. The dictionary constructor seeds refValue ONE, refGrad 0, valueFraction 0, and the
// value is the file's `value` or, without one, that refValue of 1 (.C:88-95).
class PrghPermeableAlphaTotalPressurePatchField : public MixedPatchField<scalar>
{
public:
    // THE TOLD STATE IS MAPPED, and this is the one of the three where OpenFOAM DOES override autoMap:
    // prghPermeableAlphaTotalPressureFvPatchScalarField::autoMap (.C:142-153) is
    // `mixedFvPatchField<scalar>::autoMap(m); if (p0_) p0_->autoMap(m);` -- the one extra member being a
    // PatchFunction1 for p0, which brae holds as a uniform scalar, so brae has nothing there to map. What
    // brae must map instead is alpha_, standing in for the lookup OpenFOAM's updateCoeffs does itself.
    //
    // NO rebuild() CALL: unlike the other two, refValue/refGrad/valueFraction here are re-told at every
    // pressure corrector (updatePermeableTotalPressure + updateSnGrad from the pEqn), and that path THROWS
    // by name on a short input rather than returning -- so refinement already failed closed. The hole this
    // closes is COARSENING, where a long stale alpha_ passed the length test and decided valueFraction per
    // face at old face indices.
    //
    // everUpdated_ SURVIVES THE MAP. MixedPatchField::autoMap maps a real refGrad_, so clearing the latch
    // would mark a genuine gradient as never-set; OpenFOAM leaves its own analogue curTimeIndex_ (.H:135)
    // untouched in autoMap for the same reason.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        if (!alpha_.empty()) mapFieldThrough(alpha_, pm, scalar(0));
    }

    PrghPermeableAlphaTotalPressurePatchField(
        const FvPatch& p,
        scalar p0,
        std::string alphaName,
        scalar alphaMin,
        std::vector<scalar> readValue)
        : MixedPatchField<scalar>(p, /*uniform=*/true, scalar(1), {}, /*velocitySign=*/false,
                                  /*freestream=*/false,
                                  readValue.size() == static_cast<std::size_t>(p.size)
                                      ? readValue
                                      : std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(1))),
          p0_(p0),
          alphaName_(std::move(alphaName)),
          alphaMin_(alphaMin)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool updateableSnGrad() const override { return true; }
    bool snGradEverSet() const override { return everUpdated_; }
    bool isPrghPermeableAlphaTotalPressure() const override { return true; }
    bool needsAlphaPatchValues() const override { return alphaName_ != "none"; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromAlphaValues(const std::vector<scalar>& alphap) override { alpha_ = alphap; }

    void updatePermeableTotalPressure(
        const std::vector<scalar>& rhop,
        const std::vector<scalar>& phip,
        const std::vector<vector>& Up,
        const std::vector<scalar>& ghp) override
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool withAlpha = alphaName_ != "none";
        if (rhop.size() < n || phip.size() < n || Up.size() < n || ghp.size() < n || (withAlpha && alpha_.size() < n))
            throw std::runtime_error(
                "brae: prghPermeableAlphaTotalPressure on patch '" + this->patch_.name + "' needs rho, phi, "
                "U and gh on every face of the patch" + (withAlpha ? ", and the phase fraction" : "")
                + "; it was handed fewer.");
        std::vector<scalar> ref(n);
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar inflow = (phip[i] < scalar(0)) ? scalar(1) : scalar(0);
            const scalar magSqrU = Up[i].x*Up[i].x + Up[i].y*Up[i].y + Up[i].z*Up[i].z;
            ref[i] = p0_ - scalar(0.5)*rhop[i]*inflow*magSqrU - rhop[i]*ghp[i];
            if (withAlpha)
            {
                vf[i] = scalar(1) - ((alpha_[i] - alphaMin_ > scalar(0)) ? scalar(1) : scalar(0));
            }
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }
    void updateSnGrad(const std::vector<scalar>& g) override
    {
        // CONTROL BRAE_CONTROL_PRGH_PERMEABLE_GRADIENT_ZERO=1: refGrad left at the constructor's 0, the gradient
        // constrainPressure hands it dropped -- without `alpha` (valueFraction 0, .C:74-76) the whole of the condition
        static const bool gradientZero = std::getenv("BRAE_CONTROL_PRGH_PERMEABLE_GRADIENT_ZERO") != nullptr;
        this->setRefGrad(gradientZero ? std::vector<scalar>(g.size(), scalar(0)) : g);
        everUpdated_ = true;
    }

private:
    scalar p0_;
    std::string alphaName_;
    scalar alphaMin_;
    std::vector<scalar> alpha_;
    bool everUpdated_ = false;
};

// prghPressure, prghTotalPressure and alphaFixedPressure: a fixedValue whose updateCoeffs turns a pressure into p_rgh
// at the patch, from rho's patch values as they stand there:
//   prghPressure        p  - rho_p*((g & Cf) - ghRef)                                (prghPressureFvPatchScalarField.C:136-162)
//   prghTotalPressure   p0 - 0.5*rho_p*neg(phi_p)*magSqr(U_p) - rho_p*((g & Cf) - ghRef)
//                                                                                    (prghTotalPressureFvPatchScalarField.C:142-179)
//   alphaFixedPressure  p  - rho_p*(g & Cf), no ghRef                    (alphaFixedPressureFvPatchScalarField.C:133-148)
// ghRef is g & (cmptMag(g)/mag(g))*hRef (prghPressureFvPatchScalarField.C:152-157), the case's. The dictionary
// constructors read p (p0) as a scalarField and the `value`, or take p (p0) without one (prghPressure...C:59-65,
// prghTotalPressure...C:62-68, alphaFixedPressure...C:73-79), so the file's value stands until the first update, which
// the fvMatrix constructor runs at every p_rgh assembly (fvMatrix.C:396). The driver calls updatePrghPressure there.
// CONTROL BRAE_CONTROL_PRGH_GH_DROPPED=1: the rho*gh term left out (the rows' wrong forms fixedValue and totalPressure)
class PrghFixedPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    enum class Form
    {
        Prgh,
        PrghTotal,
        AlphaFixed
    };

    PrghFixedPressurePatchField(
        const FvPatch& p,
        Form form,
        std::vector<scalar> pRef,
        std::vector<scalar> fileValue)
        : FixedValuePatchField<scalar>(
              p,
              false,
              scalar(0),
              fileValue.size() == static_cast<std::size_t>(p.size) ? fileValue : pRef),
          form_(form),
          p_(std::move(pRef))
    {
    }
    bool isPrghPressureFamily() const override { return true; }
    Form form() const { return form_; }

    void updatePrghPressure(
        const std::vector<scalar>& rhop,
        const std::vector<scalar>& phip,
        const std::vector<vector>& Up,
        const vector& g,
        scalar ghRef) override
    {
        static const bool ghDropped = std::getenv("BRAE_CONTROL_PRGH_GH_DROPPED") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool total = form_ == Form::PrghTotal;
        if (rhop.size() < n || p_.size() < n || (total && (phip.size() < n || Up.size() < n)))
        {
            throw std::runtime_error("brae: p_rgh patch '" + this->patch_.name + "' needs rho's patch values"
                                     + std::string(total ? ", phi and U" : "") + " on every face; it was handed fewer.");
        }
        std::vector<scalar> v(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& c = this->patch_.Cf[i];
            const scalar gCf = g.x*c.x + g.y*c.y + g.z*c.z;
            const scalar gh = ghDropped ? scalar(0) : (form_ == Form::AlphaFixed ? gCf : gCf - ghRef);
            if (total)
            {
                const scalar inflow = (phip[i] < scalar(0)) ? scalar(1) : scalar(0);
                const scalar magSqrU = Up[i].x*Up[i].x + Up[i].y*Up[i].y + Up[i].z*Up[i].z;
                v[i] = p_[i] - scalar(0.5)*rhop[i]*inflow*magSqrU - rhop[i]*gh;
            }
            else
            {
                v[i] = p_[i] - rhop[i]*gh;
            }
        }
        this->setStoredValues(std::move(v));
    }

    // p (p0) is mapped with the field (prghPressureFvPatchScalarField.C:118-131 autoMap/rmap), and written (:165-171)
    std::vector<scalar> mappedP0() const override { return p_; }
    void setMappedP0(const std::vector<scalar>& v) override { p_ = v; }
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        FixedValuePatchField<scalar>::autoMap(pm, internal);
        mapFieldThrough(p_, pm, scalar(0));
    }

private:
    Form form_;
    std::vector<scalar> p_;
};

// phaseHydrostaticPressure (OF phaseHydrostaticPressureFvPatchScalarField): a mixed condition whose updateCoeffs sets
//     valueFraction = clamp(alpha_p, 0, 1)
//     refValue      = pRefValue + rho*((g & Cf) - (g & pRefPoint))
// (.C:130-153), alpha the field its `phaseFraction` names (default `alpha`, .C:66), its stored patch values, and rho
// the condition's own constant. The dictionary constructor sets refValue to pRefValue, refGrad 0 and valueFraction 0,
// and the value is the file's or, without one, refValue (.C:71-81). The driver tells it the phase fraction
// (pushAlphaToPatches) and calls updatePrghPressure at every p_rgh assembly, where the fvMatrix constructor runs
// updateCoeffs (fvMatrix.C:396).
// CONTROL BRAE_CONTROL_PHASE_HYDROSTATIC_FRACTION_ZERO=1: valueFraction left at 0, zeroGradient everywhere (the
// row's wrong form)
class PhaseHydrostaticPressurePatchField : public MixedPatchField<scalar>
{
public:
    PhaseHydrostaticPressurePatchField(
        const FvPatch& p,
        std::string phaseFraction,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        std::vector<scalar> fileValue)
        : MixedPatchField<scalar>(
              p,
              true,
              pRefValue,
              {},
              false,
              false,
              fileValue.size() == static_cast<std::size_t>(p.size)
                  ? fileValue
                  : std::vector<scalar>(static_cast<std::size_t>(p.size), pRefValue)),
          phaseFraction_(std::move(phaseFraction)),
          rho_(rho),
          pRefValue_(pRefValue),
          pRefPoint_(pRefPoint)
    {
        // refGrad 0 is MixedPatchField's empty refGrad_
        this->seedValueFraction(scalar(0));
    }
    bool isPrghPressureFamily() const override { return true; }
    bool needsAlphaPatchValues() const override { return true; }
    const std::string& alphaFieldName() const override { return phaseFraction_; }
    void updateFromAlphaValues(const std::vector<scalar>& alphap) override { alpha_ = alphap; }

    void updatePrghPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const vector& g,
        scalar) override
    {
        static const bool fractionZero = std::getenv("BRAE_CONTROL_PHASE_HYDROSTATIC_FRACTION_ZERO") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (alpha_.size() < n)
        {
            throw std::runtime_error("brae: phaseHydrostaticPressure on patch '" + this->patch_.name + "' needs the "
                                     "phase fraction `" + phaseFraction_ + "` on every face; it was told fewer.");
        }
        const scalar gRef = g.x*pRefPoint_.x + g.y*pRefPoint_.y + g.z*pRefPoint_.z;
        std::vector<scalar> vf(n);
        std::vector<scalar> ref(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& c = this->patch_.Cf[i];
            const scalar gCf = g.x*c.x + g.y*c.y + g.z*c.z;
            vf[i] = fractionZero ? scalar(0) : std::fmin(std::fmax(alpha_[i], scalar(0)), scalar(1));
            ref[i] = pRefValue_ + rho_*(gCf - gRef);
        }
        this->setValueFraction(std::move(vf));
        this->setRefValues(std::move(ref));
    }
    const std::string& phaseFraction() const { return phaseFraction_; }
    scalar rho() const { return rho_; }
    scalar pRefValue() const { return pRefValue_; }
    const vector& pRefPoint() const { return pRefPoint_; }

    // OpenFOAM maps the mixed coefficients only (phaseHydrostaticPressureFvPatchScalarField.C has no autoMap); alpha_
    // stands in for the lookup its updateCoeffs makes, so it is mapped with the faces
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        if (!alpha_.empty())
        {
            mapFieldThrough(alpha_, pm, scalar(0));
        }
    }

private:
    std::string phaseFraction_;
    scalar rho_;
    scalar pRefValue_;
    vector pRefPoint_;
    std::vector<scalar> alpha_;
};

// interstitialInletVelocity (OF interstitialInletVelocityFvPatchVectorField): a fixedValue whose updateCoeffs sets
// inletVelocity/alpha_p, alpha the field its `alpha` names (default `alpha`, .C:75), its stored patch values
// (.C:131-142). The dictionary constructor reads the `value` (fixedValueFvPatchVectorField(p, iF, dict), .C:72), so
// the file's value stands until U's first updateCoeffs, the momentum assembly (fvMatrix.C:396), and createPhi's flux
// reads it. The driver calls updateFromAlphaPatch at every momentum assembly; U.correctBoundaryConditions() in between
// finds the phase fraction unchanged, so the stored value is OpenFOAM's there too.
// CONTROL BRAE_CONTROL_INTERSTITIAL_UNDIVIDED=1: inletVelocity, the division left out (the row's wrong form)
class InterstitialInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    InterstitialInletVelocityPatchField(
        const FvPatch& p,
        std::vector<vector> inletVelocity,
        std::string alphaName,
        std::vector<vector> fileValue)
        : FixedValuePatchField<vector>(p, false, vector{}, std::move(fileValue)),
          inletVelocity_(std::move(inletVelocity)),
          alphaName_(std::move(alphaName))
    {
    }
    bool isInterstitialInletVelocity() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }
    const std::vector<vector>& inletVelocity() const { return inletVelocity_; }

    void updateFromAlphaPatch(
        const std::vector<scalar>& alphap,
        scalar) override
    {
        static const bool undivided = std::getenv("BRAE_CONTROL_INTERSTITIAL_UNDIVIDED") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (alphap.size() < n || inletVelocity_.size() < n)
        {
            throw std::runtime_error("brae: interstitialInletVelocity on patch '" + this->patch_.name + "' needs the "
                                     "phase fraction `" + alphaName_ + "` on every face; it was given fewer.");
        }
        std::vector<vector> v(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& u = inletVelocity_[i];
            const scalar a = undivided ? scalar(1) : alphap[i];
            v[i] = vector{u.x/a, u.y/a, u.z/a};
        }
        this->setStoredValues(std::move(v));
    }

    // inletVelocity is mapped with the field (.C:105-125 autoMap/rmap)
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        FixedValuePatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(inletVelocity_, pm, vector{});
    }

private:
    std::vector<vector> inletVelocity_;
    std::string alphaName_;
};

// inletOutlet: flux-conditional mix (OF mixed, valueFraction = neg(phi), refValue = inletValue, refGrad = 0).
// Per face: inflow (phi<0) -> fixedValue = inletValue; outflow (phi>=0) -> zeroGradient. The host evaluate()
// does not see the flux; the DEVICE recomputes the per-face fixedValue|zeroGradient choice every iteration from
// the patch flux (deviceUpdateInletOutlet). value()/refValue = inletValue (also the rest-start boundary value);
// bcCategory()=3 marks the face inletOutlet for the device builder. (Device-resident solver path; the host CPU
// assembly path treats category 3 as its zeroGradient base default, see scope in PORTING_INLETOUTLET_BC.md.)
template <typename T>
class InletOutletPatchField : public MixedPatchField<T>   // value()/refValue = inletValue
{
public:
    // OpenFOAM OVERRIDES operator= here, so this does NOT inherit mixed's false
    // (inletOutletFvPatchField.C:143-152): value = valueFraction*refValue + (1-valueFraction)*rhs.
    // That is a plain copy of the right-hand side exactly when valueFraction is 0 or 1, which it
    // always is -- updateCoeffs sets it to 1 - pos0(phip). A fractional one would need the blend.
    bool ofAssignmentWritesValue() const override { return true; }
    // TRUE, and this is NOT an oversight in OpenFOAM. mixedFvPatchField::assignable() is false
    // (mixedFvPatchField.H:200), but inletOutletFvPatchField OVERRIDES it back to true
    // (inletOutletFvPatchField.H:163-164) -- "True: this patch field is altered by assignment".
    // outletInlet, which also derives from mixed, does NOT override and so really is false; the two
    // differ on purpose. Inferring this from the base class instead of reading the derived one made
    // constrainHbyA take U at every inletOutlet patch, which OpenFOAM does not do: measured on
    // rhoSimpleFoam's pcEqn, HbyA's boundary was 1.3e-03 out and the resulting phiHbyA 3.5e-03, while the
    // internal field was exact to 1.4e-15.
    bool assignable() const override { return true; }    // OF inletOutletFvPatchField.H:164
    bool isInletOutlet() const override { return true; }
    // The mixed base takes a velocity-sign flag and a freestream flag for the far-field family; neither
    // applies here, so the flux-conditional families get their own constructor and the valueFraction
    // comes from updateFromFlux instead.
    //
    // THE VALUE IS NOT THE inletValue. OpenFOAM's dictionary constructor (inletOutletFvPatchField.C:
    // refValue.assign("inletValue"), then `if (!readValueEntry(dict)) extrapolateInternal()`) keeps the
    // file's `value` when there is one and otherwise extrapolates the face cells; inletValue only ever
    // becomes the refValue. brae used inletValue for both, which a start from rest cannot see
    // (`inletValue $internalField` there, and the internal field is uniform) and a RESTART cannot miss:
    // squareBendLiqNoNewtonian restarted from OpenFOAM's own iteration 5 had U = (0 0 0) on all 400
    // outlet faces at the first assembly where OpenFOAM held the written values, and T = 300 where the
    // written T_b was the face cells' -- U 1.55e-05, T 5.64e-06, rho 4.60e-07 at the first restarted
    // iteration against OpenFOAM, the same digits with or without a viscosity model.
    //   readValue             the file's `value`, per face (empty = the entry is absent)
    //   extrapolateIfAbsent   absent `value` -> the face cells at the first evaluate that has them, as
    //                         extrapolateInternal(); false keeps the refValue (freestream's rule)
    InletOutletPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        std::vector<T> readValue = {},
        bool extrapolateIfAbsent = false)
        : MixedPatchField<T>(p, uniform, uval, std::move(vals), /*velocitySign=*/true, /*freestream=*/false,
                             readValue),
          extrapolatePending_(extrapolateIfAbsent && readValue.size() != static_cast<std::size_t>(p.size))
    {
        // SEED THE VALUE FRACTION AT ZERO, not at the mixed base's 0.5. That 0.5 is the FREESTREAM
        // seed -- a half-and-half flow-angle blend waiting for updateMixedFreestream -- and it is
        // meaningless for a flux-conditional patch, which is either fully zeroGradient or fully
        // fixedValue per face and never in between. Zero is the outflow branch, which is what this
        // patch behaved as before it became mixed, so a field whose flux has not been pushed in yet is
        // unchanged rather than half-fixed. Getting this wrong reports valueInternalCoeffs = 0.5 where
        // OpenFOAM has 1, which measured 2.8e-01 on the momentum internalCoeffs.
        this->vf_.assign(p.size, 0.0);
    }

    // inletOutletFvPatchField::updateCoeffs -- valueFraction = neg(phi): 1 where the flux ENTERS the
    // domain (fixedValue on inletValue), 0 where it leaves (zeroGradient). `neg`, not `1 - pos0`: they
    // agree everywhere except at phi exactly 0, where OpenFOAM takes the outflow branch.
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        std::vector<scalar> vf(this->patch_.size, 0.0);
        for (label i = 0; i < this->patch_.size && i < (label)phip.size(); ++i)
            vf[i] = (phip[i] < 0.0) ? 1.0 : 0.0;
        this->setValueFraction(std::move(vf));
    }
    // extrapolateInternal() for a `value`-less entry, done at the first evaluate that carries the internal
    // field -- construction time in OpenFOAM's sense, so only while no flux has reached the patch. Once one
    // has, the mixed blend is defined and is what OpenFOAM's evaluate gives.
    // the first evaluate with cells may only extrapolate (a `value`-less entry); from the next on it repeats
    bool evaluateRepeats() const override { return !extrapolatePending_; }
    void evaluate(const std::vector<T>& internal) override
    {
        if (extrapolatePending_ && !internal.empty())
        {
            extrapolatePending_ = false;
            if (!this->valueFractionComputed())
            {
                this->value_ = this->patchInternalField(internal);
                return;
            }
        }
        MixedPatchField<T>::evaluate(internal);
    }
    int bcCategory() const override { return 3; }                  // inletOutlet (device: per-face fixedValue|zeroGradient)

    // inletOutlet holds nothing per-face beyond mixed's three, and OpenFOAM gives it no autoMap of its
    // own for the same reason
    bool autoMapComplete() const override { return true; }

private:
    bool extrapolatePending_ = false;
};

// freestream whose free-stream value comes from a condition of its own, the `freestreamBC` sub-dictionary
// (freestreamFvPatchField.C:73-82): OpenFOAM builds that condition on the same patch (fvPatchField::New), and at every
// updateCoeffs evaluates it and takes its values as the refValue (:178-182) before inletOutlet's switch (:184). The patch's
// own value is the entry's `value`, which OpenFOAM requires in this form (:79-81, MUST_READ). The factory builds the
// sub-condition (makeFreestreamBC) and puts its evaluated values in the refValue; a timeVaryingMappedFixedValue with a
// boundaryData time table is re-evaluated by the driver at every update of the field (freestreamBCTableFields), as the
// same condition on the patch itself is.
template <typename T>
class FreestreamBCPatchField : public InletOutletPatchField<T>
{
public:
    FreestreamBCPatchField(
        const FvPatch& p,
        std::shared_ptr<fvPatchField<T>> sub,
        std::vector<T> refValue,
        std::vector<T> readValue,
        bool subEvaluated)
        : InletOutletPatchField<T>(p, false, T{}, std::move(refValue), std::move(readValue), false),
          sub_(std::move(sub)),
          subEvaluated_(subEvaluated)
    {
    }
    // the sub-condition as built: its entries for the writer, its evaluate for a driver that runs it at every update
    const fvPatchField<T>& freestreamBC() const { return *sub_; }
    // false under the factory's control, which holds the patch's value as the free stream: a driver then evaluates nothing
    bool subEvaluated() const { return subEvaluated_; }
    // the sub-condition is built on the patch as constructed: a mesh change maps it too in OpenFOAM (autoMap, :142-149),
    // which this class does not, so a mesh change is refused
    bool autoMapComplete() const override { return false; }

private:
    std::shared_ptr<fvPatchField<T>> sub_;
    bool subEvaluated_ = true;
};

// advective (advectiveFvPatchField.C): a mixed condition whose refValue and valueFraction updateCoeffs rebuilds at every
// assembly and at every evaluate that finds it not updated() (mixedFvPatchField.C:234-237), from the field's OLD-TIME
// patch values, the outflow speed w = max(phi_b/|Sf|, 0) (advectionSpeed, .C:151-166, :195) and the ddt scheme named for
// the FIELD (.C:180-183: mesh.ddtScheme(<field name>), the bare name, not ddt(<field>)):
//     alpha = w*deltaT*deltaCoeffs
//     Euler, CrankNicolson: refValue = U_0,                     valueFraction = 1/(1 + alpha)
//     backward:             refValue = (2*U_0 - 0.5*U_00)/1.5,  valueFraction = 1.5/(1.5 + alpha)
// and, with lInf > 0, a relaxation towards fieldInf with k = w*deltaT/lInf (.C:204-264). Any other scheme is fatal there
// (.C:259, :309). The device recomputes both (deviceUpdateAdvective, called by DeviceSimpleSolver); this class holds the
// dictionary constructor's state (.C:77-115): the value read, or the face cells without one, refValue = that value, refGrad 0 and
// valueFraction 0. A velocity on gpuPimpleFoam is the one ported use; the factory refuses it on any other field, and the
// drivers that do not maintain it refuse it by name (frozen_bc_guard.cuh).
// acousticWaveTransmissive (acousticWaveTransmissiveFvPatchField.C) is this class with a constant speed: its advectionSpeed()
// is the `advectiveSpeed` entry on every face (.C:103-107), its updateCoeffs advective's. constantSpeed() says which.
// interFoam's patches are updated on the host (its U hook): updateFromFlux keeps the flux the patch would look up,
// keepOldTimeValues the old-time level at the top of a step, and updateAdvectiveCoeffs forms refValue and valueFraction
// from them as the device kernel does (advectiveUpdateKernel), Euler's form only (the driver refuses the others).
template <typename T>
class AdvectivePatchField : public MixedPatchField<T>
{
public:
    AdvectivePatchField(
        const FvPatch& p,
        std::vector<T> readValue,
        scalar lInf,
        T fieldInf,
        bool constantSpeed = false,
        scalar speed = 0)
        : MixedPatchField<T>(p, /*uniform=*/false, T{}, readValue, /*velocitySign=*/true, /*freestream=*/false, readValue),
          lInf_(lInf),
          fieldInf_(fieldInf),
          constantSpeed_(constantSpeed),
          speed_(speed),
          extrapolatePending_(readValue.size() != static_cast<std::size_t>(p.size))
    {
        this->vf_.assign(p.size, 0.0);
    }
    // acousticWaveTransmissive: its advectionSpeed() is advectiveU_ on every face, the flux unread
    // (acousticWaveTransmissiveFvPatchField.C:103-107)
    bool constantSpeed() const
    {
        return constantSpeed_;
    }
    scalar advectiveSpeed() const
    {
        return speed_;
    }
    // the flux on the patch as OpenFOAM's advectionSpeed() would look it up (advectiveFvPatchField.C:153-154), handed over
    // by the driver (pushFluxToPatches)
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phiB_ = phip;
    }
    // field.oldTime().boundaryField()[patchi] (.C:186-191, :275): the patch values as the step starts, which the driver
    // takes at the top of each time step, before any update of the step
    void keepOldTimeValues()
    {
        old_ = this->value();
    }
    // updateCoeffs on the host, Euler's (and CrankNicolson's) form (.C:195-220, :269-278): w = max(advectionSpeed, 0),
    // alpha = w*deltaT*deltaCoeffs, then refValue and valueFraction, with the relaxation towards fieldInf where lInf > 0.
    // A volumetric flux only: the driver that calls it (interFoam's) has no mass-flux U patch. lInfIgnored is the lInf
    // arm's fail-proof (BRAE_CONTROL_ADVECTIVE_LINF_IGNORED)
    void updateAdvectiveCoeffs(
        scalar deltaT,
        bool lInfIgnored)
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (old_.size() != n)
        {
            throw std::runtime_error("brae: advective patch '" + this->patch_.name + "' reached its update before the "
                                     "step's old-time patch values were kept (keepOldTimeValues)");
        }
        if (!constantSpeed_ && phiB_.size() != n)
        {
            throw std::runtime_error("brae: advective patch '" + this->patch_.name + "' reached its update with no flux "
                                     "(updateFromFlux)");
        }
        std::vector<T> ref(n);
        std::vector<scalar> vf(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar speed = constantSpeed_ ? speed_ : phiB_[i]/this->patch_.magSf[i];
            const scalar w = (speed > scalar(0)) ? speed : scalar(0);
            const scalar wdt = w*deltaT;
            const scalar alpha = wdt*this->patch_.deltaCoeffs[i];
            if (lInf_ > 0 && !lInfIgnored)
            {
                const scalar k = wdt/lInf_;
                const T kf = k*fieldInf_;
                ref[i] = (old_[i] + kf)/(1.0 + k);
                vf[i] = (1.0 + k)/((1.0 + alpha) + k);
            }
            else
            {
                ref[i] = old_[i];
                vf[i] = 1.0/(1.0 + alpha);
            }
        }
        this->setRefValues(ref);
        this->setValueFraction(vf);
    }
    // -GREAT (-1e+15, doubleScalar.H:58) when the entry is absent (.C:89), which is no relaxation (`if (lInf_ > 0)`)
    scalar lInf() const
    {
        return lInf_;
    }
    const T& fieldInf() const
    {
        return fieldInf_;
    }
    bool isAdvective() const override
    {
        return true;
    }
    // extrapolateInternal() for a `value`-less entry (.C:92-95), at the first evaluate that carries the cells: refValue is
    // then the extrapolated value too (`this->refValue() = *this`)
    bool evaluateRepeats() const override
    {
        return !extrapolatePending_;
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (extrapolatePending_ && !internal.empty())
        {
            extrapolatePending_ = false;
            if (!this->valueFractionComputed())
            {
                this->value_ = this->patchInternalField(internal);
                this->setRefValues(this->value_);
                return;
            }
        }
        MixedPatchField<T>::evaluate(internal);
    }
    // lInf_ and fieldInf_ are uniform; refValue and valueFraction are rebuilt at the next updateCoeffs. The old-time patch
    // values the device keeps are not mapped, so a topological change is refused rather than run on unmapped levels
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    scalar lInf_;
    T      fieldInf_;
    bool   constantSpeed_ = false;
    scalar speed_ = 0;
    bool   extrapolatePending_ = false;
    std::vector<scalar> phiB_;
    std::vector<T>      old_;
};

// turbulentDigitalFilterInlet on a velocity (turbulentDigitalFilterInletFvPatchField.C): a fixedValue holding the value
// read until its first updateCoeffs, which initialises the generator (the box, its AMI) and then, at each new time index,
// replaces the value with the generator's (cpu::dfm::Generator). The driver calls it at the momentum assembly, where
// OpenFOAM's U boundary updates first in a step: DeviceSimpleSolver (pimpleFoam, simpleFoam, rhoSimpleFoam's default path),
// interFoam's loops and rhoCentralFoam's CUDA arm (TurbulentInletDraws); any other driver refuses it (frozen_bc_guard.cuh).
class TurbulentDigitalFilterInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentDigitalFilterInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::dfm::Generator> generator)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          generator_(std::move(generator))
    {
    }
    const std::shared_ptr<cpu::dfm::Generator>& generator() const
    {
        return generator_;
    }
    // the generator's box and its AMI belong to the patch as it is; a topological change is refused rather than run on
    // them (OpenFOAM's autoMap maps mean and R and keeps the box)
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::dfm::Generator> generator_;
};

// turbulentDFSEMInlet (turbulentDFSEMInletFvPatchVectorField.C): a fixedValue holding the value read until its first
// updateCoeffs, which seeds the eddies (cpu::dfsem::Generator); each new time index then convects them and replaces the value.
// Driven where the digital-filter inlet is, at the same point; refused elsewhere (frozen_bc_guard.cuh).
class TurbulentDFSEMInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentDFSEMInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::dfsem::Generator> generator)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          generator_(std::move(generator))
    {
    }
    const std::shared_ptr<cpu::dfsem::Generator>& generator() const
    {
        return generator_;
    }
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::dfsem::Generator> generator_;
};

// turbulentInlet on a vector field (turbulentInletFvPatchField.C; named apart from TurbulentInletPatchField, brae's class for
// the RAS intensity and mixing-length inlets): a fixedValue whose updateCoeffs, once a time index, blends
// the value it holds towards referenceField plus a random fluctuation (cpu::turbulentInlet::State). Driven where the DFSEM
// inlet is, at the same point; refused elsewhere (frozen_bc_guard.cuh).
class TurbulentFluctuationInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentFluctuationInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::turbulentInlet::State> state)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          state_(std::move(state))
    {
    }
    const std::shared_ptr<cpu::turbulentInlet::State>& state() const
    {
        return state_;
    }
    // the mapping constructor maps referenceField_ (.C:84-112): a refinement would have to as well
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::turbulentInlet::State> state_;
};

// mapped (mappedFixedValueFvPatchField, TypeName "mapped"): a fixedValue whose updateCoeffs sets the value to mappedField()
// (mappedPatchFieldBase.C:615-805) -- on a nearestCell mappedPatch the field's value in the cell holding each face centre
// plus the patch's offset, then, with setAverage, scaled (or shifted) to `average` over the patch's area. The sampling is
// the mesh patch's (polyMesh/boundary), which gpuPimpleFoam reads and drives on U; refused elsewhere (frozen_bc_guard.cuh).
class MappedFixedValuePatchField : public FixedValuePatchField<vector>
{
public:
    MappedFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          setAverage_(setAverage),
          average_(average)
    {
    }
    bool setAverage() const
    {
        return setAverage_;
    }
    const vector& average() const
    {
        return average_;
    }
    // `interpolationScheme` as the entry gives it, and whether it does. OpenFOAM reads it under sampleMode nearestCell
    // only (mappedPatchFieldBase.C:384-387, mandatory there), which the mesh patch decides for mapped: the solver's
    // sampler checks it where it knows the mode (mapped::interpolationSchemeOf, mapped_interpolation.cuh)
    void setInterpolationScheme(
        std::string scheme,
        bool given)
    {
        interpolationScheme_ = std::move(scheme);
        hasInterpolationScheme_ = given;
    }
    const std::string& interpolationScheme() const
    {
        return interpolationScheme_;
    }
    bool hasInterpolationScheme() const
    {
        return hasInterpolationScheme_;
    }

private:
    bool setAverage_ = false;
    vector average_{0, 0, 0};
    std::string interpolationScheme_;
    bool hasInterpolationScheme_ = false;
};

// The sampling a mappedPatchBase reads from a dictionary (mappedPatchBase.C:1322-1421), as the mesh reader keeps a
// mappedPatch's (PatchInfo, primitive_mesh.cuh): empty strings are keys the entry does not give, `other` the first key
// read that the samplers do not interpret (sampleWorld, coupleGroup, sampleDatabase, AMIMethod, ...), so a consumer
// refuses it by name. The three offset forms (.C:1382-1420): `offset` (uniform), `offsets` (nonuniform, one per face,
// read as the pointField it is) and `distance` (normal); which one applies is mapped::samplePoints's
struct MappedSampling
{
    std::string mode;
    std::string region;
    std::string patch;
    std::string offsetMode;
    vector      offset{0, 0, 0};
    bool        hasOffset = false;
    std::vector<vector> offsets;
    bool        hasOffsets = false;
    scalar      distance = 0;
    bool        hasDistance = false;
    std::string other;
    // the AMI's keys, which its constructor reads in every sampleMode and nearestPatchFaceAMI uses
    // (AMIInterpolation.C:562-564, advancingFrontAMI.C:496-523, faceAreaWeightAMI.C:599): requireMatch, and the first
    // of the others present, refused by name there (mapped::amiStencil)
    bool        requireMatch = true;
    std::string amiOther;
};

// A pointField entry as Field<vector>::assign reads it (Field.C:214-267): `uniform (x y z)` for every face, or
// `nonuniform List<vector> N(...)` of exactly the patch's size (a larger list is truncated only under
// allowConstructFromLargerSize, which mappedPatchBase does not set). Every other form is OpenFOAM's FatalIOError, refused
// here by name. `who` prefixes the refusal
inline std::vector<vector> readPointFieldEntry(
    const std::vector<std::string>& t,
    std::size_t n,
    const std::string& who,
    const std::string& key)
{
    if (t.empty() || (t.front() != "uniform" && t.front() != "nonuniform"))
    {
        throw std::runtime_error(who + "`" + key + "` must start with `uniform` or `nonuniform` (Field.C:214-267 stops "
                                 "on any other form).");
    }
    std::size_t k = 1;
    long declared = -1;
    if (t.front() == "nonuniform")
    {
        if (k < t.size() && t[k].rfind("List<", 0) == 0)
        {
            ++k;
        }
        if (k + 1 < t.size() && t[k] != "(" && t[k + 1] == "(")
        {
            declared = static_cast<long>(foamReadScalar(t[k]));
            ++k;
        }
    }
    std::vector<scalar> nums;
    for (; k < t.size(); ++k)
    {
        if (t[k] == "(" || t[k] == ")")
        {
            continue;
        }
        nums.push_back(static_cast<scalar>(foamReadScalar(t[k])));
    }
    if (nums.size() % 3 != 0 || (t.front() == "uniform" && nums.size() != 3))
    {
        throw std::runtime_error(who + "`" + key + "` does not read as vectors.");
    }
    std::vector<vector> out;
    for (std::size_t i = 0; i < nums.size(); i += 3)
    {
        out.push_back(vector{nums[i], nums[i + 1], nums[i + 2]});
    }
    if (t.front() == "uniform")
    {
        return std::vector<vector>(n, out.front());
    }
    if ((declared >= 0 && static_cast<std::size_t>(declared) != out.size()) || out.size() != n)
    {
        throw std::runtime_error(who + "`" + key + "`: Size " + std::to_string(out.size()) + " is not equal to the "
                                 "given value of " + std::to_string(n) + " (Field.C:253-262).");
    }
    return out;
}

// mappedField (mappedFieldFvPatchField, TypeName "mappedField"): mapped's update (mappedFieldFvPatchField.C:167-187,
// mappedPatchFieldBase::mappedField) with the sampling read from the condition's own dictionary
// (mappedFieldFvPatchField.C:47-58 constructs a mappedPatchBase from it) instead of the mesh patch's, so the mesh patch
// may be of any type. Run by the same sampler as mapped (DeviceSimpleSolver::mappedInletOf), on U.
class MappedFieldPatchField : public MappedFixedValuePatchField
{
public:
    MappedFieldPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average,
        MappedSampling sampling)
        : MappedFixedValuePatchField(p, uniform, uval, std::move(vals), setAverage, average),
          sampling_(std::move(sampling))
    {
    }
    const MappedSampling& sampling() const
    {
        return sampling_;
    }

private:
    MappedSampling sampling_;
};

// mappedFlowRate (mappedFlowRateFvPatchVectorField, TypeName "mappedFlowRate"): a fixedValue U whose updateCoeffs takes
// the flux `nbrPhi` on the faces the mappedPatch samples, U = -phi_nbr/magSf, and sets n*U, or n*U/rho_b where `phi` is a
// mass flux (.C:107-182). The mesh patch must be a mappedPatch (refCast at :119); the solver resolves the sampled faces and
// keeps the value (DeviceSimpleSolver::updateMappedFlowRateU)
class MappedFlowRatePatchField : public FixedValuePatchField<vector>
{
public:
    MappedFlowRatePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals))
    {
    }
};

// outletMappedUniformInlet (outletMappedUniformInletFvPatchField, TypeName "outletMappedUniformInlet"): a fixedValue whose
// updateCoeffs, once a time index, sets the patch uniform to the sum over its outlets of the outlet's flux-weighted mean
// value times `fraction` plus `offset` (the face-area mean, without either, when the outlet's net flux is not positive),
// plus `uniformValue` (.C:291-419). Carried on U with phi the solver's own; the solver keeps the value
// (DeviceSimpleSolver::updateOutletMappedU). Each outlet's history of (time, value) pairs is process state
// (outletMapHistories), seeded here from the file's mapField and mapTime.
class OutletMappedUniformInletPatchField : public FixedValuePatchField<vector>
{
public:
    struct Outlet
    {
        std::string name;
        // offsets_, fractions_ and timeDelays_ (.C:116-150, Function1::NewIfPresent), each evaluated at the update's
        // time (.C:326-374); null when absent: no offset, fraction 1, no delay
        std::shared_ptr<const Function1Of<scalar>> fraction;
        std::shared_ptr<const Function1Of<vector>> offset;
        std::shared_ptr<const Function1Of<scalar>> timeDelay;
        scalar fractionAt(scalar t) const
        {
            return fraction ? fraction->value(t) : scalar(1);
        }
        vector offsetAt(scalar t) const
        {
            return offset ? offset->value(t) : vector{0, 0, 0};
        }
        scalar timeDelayAt(scalar t) const
        {
            return timeDelay ? timeDelay->value(t) : scalar(0);
        }
    };
    OutletMappedUniformInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::vector<Outlet> outlets,
        std::shared_ptr<const Function1Of<vector>> uniformValue)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          outlets_(std::move(outlets)),
          uniformValue_(std::move(uniformValue))
    {
    }
    const std::vector<Outlet>& outlets() const
    {
        return outlets_;
    }
    // uniformValuePtr_ (.C:68-76, PatchFunction1::NewIfPresent): added to the outlets' sum at the update (.C:404-411);
    // null when absent
    const std::shared_ptr<const Function1Of<vector>>& uniformValue() const
    {
        return uniformValue_;
    }

private:
    std::vector<Outlet> outlets_;
    std::shared_ptr<const Function1Of<vector>> uniformValue_;
};

// mappedMixed (mappedMixedFvPatchField, TypeName "mappedMixed") and mappedMixedField (mappedMixedFieldFvPatchField,
// TypeName "mappedMixedField") on U: a mixed condition whose updateCoeffs sets refValue to the sampled patch's cells
// (mappedPatchFieldBase::mappedInternalField, mappedPatchFieldBase.C:819-850), refGrad to zero and valueFraction to
// nbrKDelta/(nbrKDelta + myKDelta), each side's patch deltaCoeffs times the weight field's cells when one is named
// (mappedPatchFieldBase.C:889-940; mappedMixedFvPatchField.C:178-215, mappedMixedFieldFvPatchField.C:136-173). The two
// differ in where the sampling comes from (the mesh patch, a mappedPatch; or the condition's own dictionary) and in their
// construction: mappedMixed reads `value` and keeps it, taking refValue = value, refGrad 0 and valueFraction 1 unless the
// file carries mixed's three entries (mappedMixedFvPatchField.C:73-89); mappedMixedField is mixed's dictionary
// constructor, the three entries required and the value their blend with the cells (mixedFvPatchField.C:113-137). The
// solver resolves the sampled faces and makes the update (DeviceSimpleSolver::updateMapped2U).
class MappedMixedPatchField : public MixedPatchField<vector>
{
public:
    MappedMixedPatchField(
        const FvPatch& p,
        std::vector<vector> refValue,
        std::vector<vector> readValue,
        std::vector<scalar> valueFraction,
        bool ownSampling,
        MappedSampling sampling,
        std::string weightField)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, std::move(refValue), /*velocitySign=*/true,
                                  /*freestream=*/false, std::move(readValue)),
          ownSampling_(ownSampling),
          sampling_(std::move(sampling)),
          weightField_(std::move(weightField))
    {
        if (ownSampling_)
        {
            // mixed's dictionary constructor evaluates at once (mixedFvPatchField.C:129-136): the blend at the first
            // evaluate with cells
            this->setValueFraction(std::move(valueFraction));
        }
        else
        {
            // mappedMixed's keeps the file's value (readValueEntry MUST_READ, no evaluate)
            this->vf_ = std::move(valueFraction);
        }
    }
    bool ownSampling() const
    {
        return ownSampling_;
    }
    const MappedSampling& sampling() const
    {
        return sampling_;
    }
    const std::string& weightField() const
    {
        return weightField_;
    }
    // the sampled patch's state is the solver's; a topological change would need it re-resolved
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    bool           ownSampling_ = false;
    MappedSampling sampling_;
    std::string    weightField_;
};

// mappedFixedInternalValue (mappedFixedInternalValueFvPatchField) and mappedFixedPushedInternalValue
// (mappedFixedPushedInternalValueFvPatchField) on U: mapped's update (mappedFixedValueFvPatchField.C:114-135), after which
// the first writes the sampled patch's cells into this patch's own cells (mappedFixedInternalValueFvPatchField.C:98-183,
// nearestCell a fatal error there) and the second this patch's new values into them
// (mappedFixedPushedInternalValueFvPatchField.C:98-111). An internal-field write from a boundary update: the solver makes
// both at U's updateCoeffs (DeviceSimpleSolver::updateMapped2U)
class MappedInternalValuePatchField : public MappedFixedValuePatchField
{
public:
    MappedInternalValuePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average,
        bool pushed)
        : MappedFixedValuePatchField(p, uniform, uval, std::move(vals), setAverage, average),
          pushed_(pushed)
    {
    }
    // true: mappedFixedPushedInternalValue (the patch's own values pushed); false: mappedFixedInternalValue (the sampled
    // patch's cells)
    bool pushed() const
    {
        return pushed_;
    }

private:
    bool pushed_ = false;
};

// mappedVelocityFlux (mappedVelocityFluxFixedValueFvPatchField, TypeName "mappedVelocityFlux"): a fixedValue U whose
// updateCoeffs takes the sampled patch's U values and overwrites this patch's face flux with the sampled patch's
// (mappedVelocityFluxFixedValueFvPatchField.C:141-229). The mesh patch must be a mappedPatch, not in nearestCell mode
// (.C:89-120); the solver resolves the sampled faces and makes the update (DeviceSimpleSolver::updateMapped2U)
class MappedVelocityFluxPatchField : public FixedValuePatchField<vector>
{
public:
    MappedVelocityFluxPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals))
    {
    }
};

// outletMappedUniformInletHeatAddition (outletMappedUniformInletHeatAdditionFvPatchField, src/thermoTools) on T: a
// fixedValue whose updateCoeffs sets the patch uniform to the outlet's flux-weighted mean T plus Q/(sum(phi)
// average(Cp)), clamped to [TMin, TMax], or to the outlet's area-weighted mean T when its net flux is not above SMALL
// (.C:123-188). Carried with Q a constant; the solver makes the update where the energy equation's fvMatrix constructor
// evaluates T's patch (DeviceSimpleSolver::updateTHeatAddition)
class OutletHeatAdditionPatchField : public FixedValuePatchField<scalar>
{
public:
    OutletHeatAdditionPatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals,
        std::string outletPatch,
        scalar Q,
        scalar TMin,
        scalar TMax)
        : FixedValuePatchField<scalar>(p, uniform, uval, std::move(vals)),
          outletPatch_(std::move(outletPatch)),
          Q_(Q),
          TMin_(TMin),
          TMax_(TMax)
    {
    }
    const std::string& outletPatch() const
    {
        return outletPatch_;
    }
    scalar Q() const
    {
        return Q_;
    }
    scalar TMin() const
    {
        return TMin_;
    }
    scalar TMax() const
    {
        return TMax_;
    }

private:
    std::string outletPatch_;
    scalar      Q_ = 0;
    scalar      TMin_ = 0;
    scalar      TMax_ = 5000;
};

// The two RAS inlets that derive from inletOutlet in OpenFOAM and recompute their refValue every
// updateCoeffs. They differ from a plain inletOutlet in exactly that: the flux switch is the base's, the
// inflow VALUE is not read from the case file but computed from the current U (for k) or the current k
// (for epsilon/omega). Reading the file's `value` and keeping it is what a solver does when it never calls
// updateCoeffs, and it leaves the inlet frozen at whatever state the case was written in.
//   turbulentIntensityKineticEnergyInletFvPatchScalarField.C:      refValue = 1.5*sqr(intensity)*magSqr(Up)
//   turbulentMixingLengthDissipationRateInletFvPatchScalarField.C: refValue = (Cmu^0.75/L)*pow(kp, 1.5)
//   turbulentMixingLengthFrequencyInletFvPatchScalarField.C:       refValue = sqrt(kp)/(Cmu^0.25*L)
//
// WHOSE Cmu. Queue item 13d read these as taking their own patch `Cmu`; the source says the model's
// comes first. The dissipation inlet reads a patch `Cmu` (default 0.09) at construction
// (...DissipationRateInlet...C:91) and then, every updateCoeffs, replaces it with the turbulence
// model's coeffDict entry when there is one (:149, `coeffDict().getOrDefault("Cmu", Cmu_)`; the header
// spells the precedence out at .H:84-85). The frequency inlet never reads a patch entry:
// `coeffDict().getOrDefault("Cmu", 0.09)` (...FrequencyInlet...C:137-138). Neither reads betaStar.
// kEpsilon's constructor ADDS Cmu to its coeffDict (kEpsilon.C:102-108 getOrAddToDict, which writes the
// default into the dict when absent, dimensionedType.C:389), so under kEpsilon the patch entry is dead
// and the inlet's Cmu is the model's; kOmegaSST adds none, so the omega inlet takes kOmegaSSTCoeffs
// { Cmu } or 0.09 -- brae handed it betaStar, which is 0.09 at the defaults and not otherwise. Measured
// on rhoSST at t=1 with kOmegaSSTCoeffs { Cmu 0.12; }: the inlet omega 399.30 where OpenFOAM writes
// 371.59 (7.5e-02), the field 1.73e-03; with { betaStar 0.11; }: 379.76 against 399.30 (4.9e-02), the
// field 1.21e-03 (tests/rho_turbinlet_cmu_vs_openfoam.sh).
template <typename T>
class TurbulentInletPatchField : public InletOutletPatchField<T>
{
public:
    // autoMap: TRUE from InletOutletPatchField -> MixedPatchField, correctly. All three OpenFOAM inlets this
    // serves hold per-patch scalars only and override no autoMap; refValue is rebuilt from U or k and
    // valueFraction from the flux at every assembly, and a short input throws. (OpenFOAM's OTHER
    // turbulentInlet -- the random-fluctuation one -- is a different class, unported, and it DOES need its
    // own map: turbulentInletFvPatchField.C:121-129 maps referenceField_ and leaves the RNG state alone.)
    enum Kind { intensityK, mixingLengthEpsilon, mixingLengthOmega };

    TurbulentInletPatchField(
        const FvPatch& p,
        bool           uniform,
        T              uval,
        std::vector<T> vals,
        Kind           kind,
        scalar         coefficient,
        scalar         patchCmu)
        : InletOutletPatchField<T>(p, uniform, uval, std::move(vals)),
          kind_(kind),
          coefficient_(coefficient),
          patchCmu_(patchCmu)
    {}

    // OpenFOAM's precedence, per inlet: the model's coeffDict entry when it has one, else the patch's
    // own (dissipation, :91/:149) or the literal 0.09 (frequency, :137-138).
    scalar effectiveCmu(
        scalar coeffDictCmu,
        bool   coeffDictHasCmu) const
    {
        if (coeffDictHasCmu) return coeffDictCmu;
        return (kind_ == mixingLengthEpsilon) ? patchCmu_ : scalar(0.09);
    }

    void updateTurbulentInlet(
        const std::vector<vector>& Up,
        const std::vector<scalar>& kp,
        scalar                     coeffDictCmu,
        bool                       coeffDictHasCmu) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const scalar Cmu = effectiveCmu(coeffDictCmu, coeffDictHasCmu);
            const bool fromU = (kind_ == intensityK);
            const std::size_t have = fromU ? Up.size() : kp.size();
            // REFUSE rather than fill what is missing with zeros. A short source array here would leave
            // part of the inlet at refValue = 0 -- a silent no-turbulence inlet, which is exactly the
            // kind of substitution that took four measurements to find the last time it happened.
            if (have < static_cast<std::size_t>(this->patch_.size))
            {
                throw std::runtime_error(
                    std::string("turbulent inlet on patch '") + this->patch_.name
                    + "': updateCoeffs needs " + (fromU ? "U" : "k")
                    + " on every face of the patch, and was given fewer. Refusing rather than "
                      "computing an inlet value from a field that is not there.");
            }
            std::vector<scalar> r(this->patch_.size, scalar{0});
            for (label i = 0; i < this->patch_.size; ++i)
            {
                if (fromU)
                {
                    r[i] = 1.5 * (coefficient_ * coefficient_) * magSqr(Up[i]);
                }
                else if (kind_ == mixingLengthEpsilon)
                {
                    r[i] = (std::pow(Cmu, 0.75) / coefficient_) * std::pow(kp[i], 1.5);
                }
                else
                {
                    r[i] = std::sqrt(kp[i]) / (std::pow(Cmu, 0.25) * coefficient_);
                }
            }
            this->setRefValues(std::move(r));
        }
        else
        {
            (void)Up;
            (void)kp;
            (void)coeffDictCmu;
            (void)coeffDictHasCmu;
        }
    }

    int    turbulentInletKind() const override { return static_cast<int>(kind_); }
    scalar turbulentInletCoefficient() const override { return coefficient_; }

private:
    Kind   kind_;
    scalar coefficient_;      // intensity, or mixingLength
    scalar patchCmu_;         // the dissipation inlet's own `Cmu` entry (default 0.09); see effectiveCmu
};


// outletInlet (freestreamPressure base): the flux-OPPOSITE of inletOutlet, outflow phi>=0 -> fixedValue(outletValue),
// inflow phi<0 -> zeroGradient. Device category 4 (oioMask). value() = outletValue (= refValue).
template <typename T>
class OutletInletPatchField : public MixedPatchField<T>   // value()/refValue = outletValue (= freestreamValue)
{
public:
    // autoMap: TRUE from MixedPatchField, correctly, and OpenFOAM derives it the same way (its only member
    // is phiName_). valueFraction comes from the flux at every assembly and the flux is not stored;
    // outletValue is the dictionary's, so it must be carried, and refValue is where the base carries it.
    // FALSE, and unlike inletOutlet this one really does inherit it: outletInletFvPatchField declares no
    // assignable() of its own, so mixedFvPatchField's false stands (mixedFvPatchField.H:200).
    bool assignable() const override { return false; }   // OF: outletInlet does NOT override mixed
    // The same construction rule as inletOutlet (outletInletFvPatchField.C: refValue from outletValue,
    // then readValueEntry or extrapolateInternal) -- see InletOutletPatchField.
    OutletInletPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        std::vector<T> readValue = {},
        bool extrapolateIfAbsent = false)
        : MixedPatchField<T>(p, uniform, uval, std::move(vals), /*velocitySign=*/true, /*freestream=*/false,
                             readValue),
          extrapolatePending_(extrapolateIfAbsent && readValue.size() != static_cast<std::size_t>(p.size))
    {
        // SEED THE VALUE FRACTION AT ZERO, not at the mixed base's 0.5. That 0.5 is the FREESTREAM
        // seed -- a half-and-half flow-angle blend waiting for updateMixedFreestream -- and it is
        // meaningless for a flux-conditional patch, which is either fully zeroGradient or fully
        // fixedValue per face and never in between. Zero is the outflow branch, which is what this
        // patch behaved as before it became mixed, so a field whose flux has not been pushed in yet is
        // unchanged rather than half-fixed. Getting this wrong reports valueInternalCoeffs = 0.5 where
        // OpenFOAM has 1, which measured 2.8e-01 on the momentum internalCoeffs.
        this->vf_.assign(p.size, 0.0);
    }

    // outletInletFvPatchField::updateCoeffs -- valueFraction = pos0(phi), the exact opposite switch.
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        std::vector<scalar> vf(this->patch_.size, 0.0);
        for (label i = 0; i < this->patch_.size && i < (label)phip.size(); ++i)
            vf[i] = (phip[i] >= 0.0) ? 1.0 : 0.0;
        this->setValueFraction(std::move(vf));
    }
    // extrapolateInternal() for a `value`-less entry -- see InletOutletPatchField::evaluate.
    // the first evaluate with cells may only extrapolate (a `value`-less entry); from the next on it repeats
    bool evaluateRepeats() const override { return !extrapolatePending_; }
    void evaluate(const std::vector<T>& internal) override
    {
        if (extrapolatePending_ && !internal.empty())
        {
            extrapolatePending_ = false;
            if (!this->valueFractionComputed())
            {
                this->value_ = this->patchInternalField(internal);
                return;
            }
        }
        MixedPatchField<T>::evaluate(internal);
    }
    int bcCategory() const override { return 4; }                  // outletInlet (device: per-face fixedValue|zeroGradient, opposite switch)

private:
    bool extrapolatePending_ = false;
};

// pressureInletOutletVelocity (OF directionMixedFvPatchVectorField): an outlet that allows backflow. Per face by the
// flux sign (valueFraction = neg(phi)*(I - n n); value = vf&refValue + (I-vf)&pif): outflow (phi>=0) -> zeroGradient
// (full extrapolation); inflow (phi<0) -> the TANGENTIAL velocity is fixed to refValue (default 0) while the NORMAL
// component is zeroGradient, so the pressure sets the inflow speed (value = n*(n.U_cell)). The DEVICE recomputes the
// per-face inflow value each step (deviceUpdatePressureInletOutletVelocity); bcCategory()=6 marks it. Vector-only.
// A `tangentialVelocity` entry is REFUSED by the factory for every solver; interFoam's host claims it and
// hands it over with setTangentialVelocity, and the device builder refuses a patch that carries one.
//
// THE MATRIX SIDE. directionMixed is a transform patch field, and its coefficients are not the
// zeroGradient ones this class used to inherit for every component: with
// snGradTransformDiag_k = sqrt|vf_kk| = neg(phi)*sqrt(1 - n_k^2) (directionMixedFvPatchField.C:180-200),
// transformFvPatchField.C:95-135 gives
//   valueInternalCoeffs_k    = 1 - d_k
//   valueBoundaryCoeffs_k    = value_k - (1 - d_k)*pif_k
//   gradientInternalCoeffs_k = -deltaCoeffs*d_k
//   gradientBoundaryCoeffs_k = snGrad_k - gradientInternalCoeffs_k*pif_k,   snGrad = (value - pif)*deltaCoeffs
// so on an axis-aligned inflow face the normal component is zeroGradient and each tangential one is a
// fixedValue 0 -- the diffusive coupling that holds the inflow normal to the patch. Extrapolating every
// component left the tangential momentum next to the inlet uncoupled from the patch; on rhoTP at t=1
// with the patch VALUES already OpenFOAM's that alone read U 9.8e-03 / p 6.4e-05 relL2 against OpenFOAM
// (host), and the inlet's written normal velocity 13.13 against 13.44.
template <typename T>
class PressureInletOutletVelocityPatchField : public ExtrapolatedValuePatchField<T>   // value() = written seed
{
public:
    // TRUE, and the derivation is a trap. pressureInletOutletVelocity derives from directionMixed, whose
    // assignable() is false (directionMixedFvPatchField.H:133) -- but OpenFOAM OVERRIDES it back to true
    // in the derived class (pressureInletOutletVelocityFvPatchVectorField.H:162, "True: this patch field
    // is altered by assignment"). Reading only the base is how this was got wrong.
    //
    // It is the SAME defect this file already carries a note about for inletOutlet, which is false in
    // `mixed` and true in inletOutletFvPatchField.H:164, and which cost 1.3e-03 on HbyA's boundary and
    // 3.5e-03 on phiHbyA until the pcEqn gate found it. constrainHbyA.C:56-69 assigns
    // HbyA_b = U_b only where !assignable(), so a wrong `false` here makes constrainHbyA overwrite HbyA
    // at every pressureInletOutletVelocity patch -- an outlet that is supposed to let the pressure set
    // its own inflow.
    bool assignable() const override { return true; }
    // pressureInletOutletVelocityFvPatchVectorField.C, updateCoeffs: its last line is
    // directionMixedFvPatchVectorField::evaluate()
    bool updateCoeffsEvaluates() const override { return true; }
    // TRUE AS WELL, and for the same reason: directionMixedFvPatchField.H:130 says so and the derived
    // class does not override it. correctUphiBCs (CorrectPhi) re-evaluates exactly the velocity patches
    // that fix a value and writes phi there from U_b & Sf; ddtCorr zeroes its coefficient on them; and
    // adjustPhi counts their outflow as fixed. This class answered false until correctPhi was ported,
    // and switching it moved nothing on the damBreak, waves or capillaryRise gates, host or device.
    bool fixesValue() const override { return true; }
    using ExtrapolatedValuePatchField<T>::ExtrapolatedValuePatchField;
    int bcCategory() const override { return 6; }                  // device: pressureInletOutletVelocity (outlet, adjustable flux)

    void updateFromFlux(const std::vector<scalar>& phip) override { phi_ = phip; }

    // The value is still the stored one (see updateFromPatchVelocity); evaluate() only caches the patch
    // internal field the transform coefficients below are built from, as SymmetryPlanePatchField does.
    // setStoredValues() re-evaluates with an EMPTY internal field (the value does not depend on it), so
    // the cache is refreshed only from a real one -- gathering from the empty one read past its end.
    void evaluate(const std::vector<T>& internal) override
    {
        if (!internal.empty()) pif_ = this->patchInternalField(internal);
        ExtrapolatedValuePatchField<T>::evaluate(internal);
    }

    std::vector<T> valueInternalCoeffs() const override           // 1 - d_k
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueInternalCoeffs();
        }
        else
        {
            std::vector<T> r(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const vector d = transformDiag(i);
                r[i] = vector{ 1.0 - d.x, 1.0 - d.y, 1.0 - d.z };
            }
            return r;
        }
    }

    std::vector<T> valueBoundaryCoeffs() const override           // value - (1 - d_k)*pif
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueBoundaryCoeffs();
        }
        else
        {
            const std::vector<T> vic = valueInternalCoeffs();
            std::vector<T> r(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const T& p = pifAt(i);
                r[i] = vector{ this->value_[i].x - vic[i].x*p.x,
                               this->value_[i].y - vic[i].y*p.y,
                               this->value_[i].z - vic[i].z*p.z };
            }
            return r;
        }
    }

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs*d_k
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientInternalCoeffs();
        }
        else
        {
            std::vector<T> r(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const vector d = transformDiag(i);
                const scalar dc = this->patch_.deltaCoeffs[i];
                r[i] = vector{ -dc*d.x, -dc*d.y, -dc*d.z };
            }
            return r;
        }
    }

    // OF directionMixedFvPatchField::snGrad() (directionMixedFvPatchField.C) =
    //     (transform(vf, refValue) + transform(I - vf, pif + refGrad/deltaCoeffs) - pif)*deltaCoeffs,
    // with this class's refValue = refGrad = 0 and vf = neg(phi)*(I - nn), Zero until the first
    // updateCoeffs (pressureInletOutletVelocityFvPatchVectorField.C:47-49, :95-99, :180). That is
    //     -neg(phi)*(pif - n*(n & pif))*deltaCoeffs
    // and it NEVER READS THE STORED VALUE. This returned snGradFromCoeffs, which is
    // (value - pif)*deltaCoeffs: the same number once the value has been refreshed from the cell, and a
    // different one before that. interFoam's waterChannel constructs kOmegaSST over an atmosphere whose
    // file value is (0 0 0) above cells moving at (1 0 0): OpenFOAM's correctNut reads a boundary
    // grad(U) with snGrad 0 there and writes nut = k/omega = 3.33e-02, and brae read a shear of 1/d and
    // wrote 3.7e-05 -- the patch 100% out, the first p_rgh residual of the run 7.1e-03 with it.
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return this->snGradFromCoeffs(internal);
        }
        else
        {
            const std::vector<T> pif = this->patchInternalField(internal);
            std::vector<T> r(static_cast<std::size_t>(this->patch_.size), T{});
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const bool inflow = i < static_cast<label>(phi_.size()) && phi_[i] < scalar(0);
                if (!inflow)
                {
                    continue;
                }
                const vector& nf = this->patch_.nf[i];
                const scalar dc = this->patch_.deltaCoeffs[i];
                if (!tangentialRef_.empty() && !controlDropRefFromSnGrad_)
                {
                    // directionMixedFvPatchField.C:139-153 with a refValue: refGrad is zero, so
                    // pif + refGrad/deltaCoeffs is pif exactly
                    const vector v = inflowValueWithRef(i, pif[i]);
                    r[i] = vector{ (v.x - pif[i].x)*dc, (v.y - pif[i].y)*dc, (v.z - pif[i].z)*dc };
                    continue;
                }
                const scalar nd = nf.x*pif[i].x + nf.y*pif[i].y + nf.z*pif[i].z;
                r[i] = vector{ -(pif[i].x - nd*nf.x)*dc, -(pif[i].y - nd*nf.y)*dc, -(pif[i].z - nd*nf.z)*dc };
            }
            return r;
        }
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // snGrad - gic_k*pif
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientBoundaryCoeffs();
        }
        else
        {
            const std::vector<T> gic = gradientInternalCoeffs();
            std::vector<T> r(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const T& p = pifAt(i);
                const scalar dc = this->patch_.deltaCoeffs[i];
                const vector sn { (this->value_[i].x - p.x)*dc,
                                  (this->value_[i].y - p.y)*dc,
                                  (this->value_[i].z - p.z)*dc };
                r[i] = vector{ sn.x - gic[i].x*p.x, sn.y - gic[i].y*p.y, sn.z - gic[i].z*p.z };
            }
            return r;
        }
    }

    // OF pressureInletOutletVelocityFvPatchVectorField::updateCoeffs -- valueFraction = neg(phi)*(I - nn).
    // OUTFLOW (phi >= 0) has valueFraction 0 and extrapolates entirely. INFLOW fixes only the TANGENTIAL
    // part to refValue. Without a tangentialVelocity refValue is zero and the value is the NORMAL
    // projection of the cell velocity, n*(n & U_cell) -- the pressure sets the inflow speed and the
    // tangential component is dropped. With one (claimed by interFoam, setTangentialVelocity) the value is
    // directionMixed's evaluate term for term, (vf & refValue) + ((I - vf) & pif); the refValue-free
    // arithmetic above is left exactly as it was, so no gated case without the entry moves.
    //
    // Written through setStoredValues rather than by overriding evaluate(), so this class behaves
    // EXACTLY as before for any caller that does not invoke the update. The incompressible lineage has
    // four piov fixtures (validation/piov, piov_of, piov_cf, simpleCar) and its device path computes
    // this itself; changing evaluate() would have altered their host behaviour as a side effect.
    void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& /*rhob*/) override
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const label n = this->patch_.size;
            if (n == 0) return;
            // A SHORT LIST IS REFUSED, where it used to be ignored: a caller that gathers the cells' velocity
            // only for a class that says it reads it (readsPatchCellVelocity, below) hands every other class
            // an empty one, and a patch of THIS class given one would keep its old value without a word.
            if (static_cast<label>(Ucell.size()) < n)
                throw std::runtime_error(
                    "brae pressureInletOutletVelocity: patch `" + this->patch_.name + "` has "
                    + std::to_string(n) + " faces and was handed the velocity of " + std::to_string(Ucell.size())
                    + " face cells. Its value is formed from them; a caller that does not gather them would "
                    "leave it frozen.");
            std::vector<T> v(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const bool inflow = i < (label)phi_.size() && phi_[i] < scalar(0);
                v[i] = valueAt(i, inflow, Ucell[i]);
            }
            this->setStoredValues(std::move(v));
        }
    }
    // The value at face i from the velocity x behind it, inflow or not as the flux an updateCoeffs read gave the
    // valueFraction: the evaluate above (x the face cell's velocity), and also this class's operator=
    // (pressureInletOutletVelocityFvPatchVectorField.C:205-213), transform(vf, refValue) + transform(I - vf, x), the
    // same arithmetic with x the assigned value. A mapped interpolation stencil reads the operator='s value at a
    // pressure corrector, with the flux of this patch's LAST updateCoeffs (interFoam, inter_mapped_cpp.cuh)
    vector valueAt(
        label i,
        bool inflow,
        const vector& x) const
    {
        if (!inflow)
        {
            return x;                                            // outflow: zeroGradient
        }
        if (!tangentialRef_.empty() && !controlDropRefFromValue_)
        {
            return inflowValueWithRef(i, x);
        }
        const vector& nf = this->patch_.nf[i];
        const scalar nd = nf.x*x.x + nf.y*x.y + nf.z*x.z;
        return vector{ nd*nf.x, nd*nf.y, nd*nf.z };              // inflow: normal component only
    }
    // the flux its last updateFromFlux handed it: what its valueFraction is formed from
    const std::vector<scalar>& flux() const
    {
        return phi_;
    }
    // ...and this is the class that reads `Ucell`, on a vector field
    bool readsPatchCellVelocity() const override
    {
        return std::is_same<T, vector>::value;
    }

    // pressureInletOutletVelocityFvPatchVectorField::autoMap (:160-170) maps directionMixed's refValue,
    // refGrad and valueFraction and then tangentialVelocity. Without a tangentialVelocity brae stores none
    // of those: its refValue and refGrad are identically zero and its valueFraction is rebuilt from the
    // flux at every updateCoeffs. `phi_` and `pif_` are that per-step input and the patch's internal
    // field. WITH one the refValue and the tangentialVelocity would have to be mapped too, which is not
    // ported: autoMapComplete() answers false and the topology change refuses.
    //
    // phi_ IS MAPPED, NOT ZEROED. It used to be resized to zeros on the argument that the next
    // updateFromFlux overwrites it first -- true on the interFoam path, where correctUphiBCs tells every
    // value-fixing U patch its flux before evaluating, but a call-ordering invariant nothing states. A
    // zeroed flux is not neutral: snGrad and transformDiag read `phi_[i] < 0` for inflow, so every face
    // would read as OUTFLOW (full zeroGradient, a zero transform diagonal) until the next tell. The map is
    // the same direct copy the phi field's own patch arrays take, so there is no window in which the two
    // disagree.
    bool autoMapComplete() const override { return tangentialVelocity_.empty(); }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        ExtrapolatedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        pif_ = this->patchInternalField(internal);
    }

    // pressureInletOutletVelocityFvPatchVectorField::setTangentialVelocity (:130-136), which the
    // dictionary constructor calls (:86-92) and nothing else does: refValue = tv - n*(n & tv) with the
    // patch normals AS THEY ARE NOW. It is never recomputed -- not by updateCoeffs, not by a mesh move --
    // so on a moving mesh OpenFOAM keeps the construction-time projection, and so does this.
    void setTangentialVelocity(std::vector<T> tv)
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            throw std::runtime_error(
                "brae: patch " + this->patch_.name + ": tangentialVelocity is a vector entry; "
                "pressureInletOutletVelocity is registered for fvPatchVectorField only (.C:220-224).");
        }
        else
        {
            const label n = this->patch_.size;
            if (static_cast<label>(tv.size()) != n)
            {
                throw std::runtime_error(
                    "brae: patch " + this->patch_.name + ": tangentialVelocity has "
                    + std::to_string(tv.size()) + " values for " + std::to_string((long)n) + " faces.");
            }
            tangentialRef_.resize(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const vector& nf = this->patch_.nf[i];
                const vector& t = tv[static_cast<std::size_t>(i)];
                // Vector::inner (VectorI.H:153-158), then n*s subtracted component by component
                const scalar s = nf.x*t.x + nf.y*t.y + nf.z*t.z;
                tangentialRef_[static_cast<std::size_t>(i)] =
                    vector{ t.x - nf.x*s, t.y - nf.y*s, t.z - nf.z*s };
            }
            tangentialVelocity_ = std::move(tv);
        }
    }
    const std::vector<T>* tangentialVelocityPtr() const override
    {
        return tangentialVelocity_.empty() ? nullptr : &tangentialVelocity_;
    }
    const std::vector<T>& tangentialRefValue() const { return tangentialRef_; }
    const std::vector<T>* tangentialRefPtr() const override
    {
        return tangentialRef_.empty() ? nullptr : &tangentialRef_;
    }
    // A GATE CONTROL, set only by interFoam's claim from BRAE_CONTROL_PIOV_TV: the refValue dropped from
    // the stored inflow value (`value`) or from snGrad alone (`sngrad`), so the gate can say which half it
    // witnesses. Never set on a normal run.
    void setTangentialControl(
        bool dropFromValue,
        bool dropFromSnGrad)
    {
        controlDropRefFromValue_ = dropFromValue;
        controlDropRefFromSnGrad_ = dropFromSnGrad;
    }

private:
    std::vector<scalar> phi_;
    // the case's tangentialVelocity and OpenFOAM's refValue made from it at construction; both empty
    // unless a solver claimed the entry
    std::vector<T>      tangentialVelocity_;
    std::vector<T>      tangentialRef_;
    bool                controlDropRefFromValue_ = false;
    bool                controlDropRefFromSnGrad_ = false;
    // directionMixedFvPatchField.C:157-175 on an INFLOW face, with vf = neg(phi)*(I - sqr(nf)) as
    // pressureInletOutletVelocityFvPatchVectorField.C:180 forms it (neg = 1 here):
    //     (vf & refValue) + ((I - vf) & pif)
    // sqr(n) = (nx*nx, nx*ny, nx*nz, ny*ny, ny*nz, nz*nz) (SymmTensorI.H:612-620), I - S negates the
    // off-diagonals (:679-687), and symmTensor & vector is row by row (SymmTensorI.H:779-787).
    vector inflowValueWithRef(label i, const T& pif) const
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return vector{};
        }
        else
        {
            const vector& n = this->patch_.nf[i];
            const vector& rv = tangentialRef_[static_cast<std::size_t>(i)];
            const scalar one = scalar(1);
            const scalar vxx = one*(one - n.x*n.x);
            const scalar vxy = one*(-(n.x*n.y));
            const scalar vxz = one*(-(n.x*n.z));
            const scalar vyy = one*(one - n.y*n.y);
            const scalar vyz = one*(-(n.y*n.z));
            const scalar vzz = one*(one - n.z*n.z);
            const scalar ixx = one - vxx;
            const scalar ixy = -vxy;
            const scalar ixz = -vxz;
            const scalar iyy = one - vyy;
            const scalar iyz = -vyz;
            const scalar izz = one - vzz;
            const vector a{ vxx*rv.x + vxy*rv.y + vxz*rv.z,
                            vxy*rv.x + vyy*rv.y + vyz*rv.z,
                            vxz*rv.x + vyz*rv.y + vzz*rv.z };
            const vector b{ ixx*pif.x + ixy*pif.y + ixz*pif.z,
                            ixy*pif.x + iyy*pif.y + iyz*pif.z,
                            ixz*pif.x + iyz*pif.y + izz*pif.z };
            return vector{ a.x + b.x, a.y + b.y, a.z + b.z };
        }
    }
    // The patch internal field, cached at evaluate() -- see SymmetryPlanePatchField for why.
    std::vector<T>      pif_;
    const T& pifAt(label i) const
    {
        static const T zero{};
        return (i < static_cast<label>(pif_.size())) ? pif_[i] : zero;
    }
    // snGradTransformDiag: neg(phi)*sqrt(1 - n_k^2) per component. Zero on an outflow face (every
    // component zeroGradient) and, on an axis-aligned inflow face, exactly 0 on the normal component
    // and 1 on the tangential ones.
    vector transformDiag(label i) const
    {
        const bool inflow = i < static_cast<label>(phi_.size()) && phi_[i] < scalar(0);
        if (!inflow) return vector{ 0.0, 0.0, 0.0 };
        const vector& n = this->patch_.nf[i];
        return vector{ std::sqrt(std::max(scalar(0), scalar(1) - n.x*n.x)),
                       std::sqrt(std::max(scalar(0), scalar(1) - n.y*n.y)),
                       std::sqrt(std::max(scalar(0), scalar(1) - n.z*n.z)) };
    }
};

// processor: rank<->rank coupled patch. The exchange receives the NEIGHBOUR cells' values (the
// halo, = patchNeighbourField, used by the matrix). If interpolation weights are set, value() is the
// COUPLED FACE value w*ownCell + (1-w)*neighbour (OpenFOAM coupledFvPatchField::evaluate), so the
// serial fvc operators (grad/flux/interpolate) treat a processor face like an internal face. Without
// weights, value() == the halo (the original behaviour). Mirrors OpenFOAM processor/coupled patch.
template <typename T>
class ProcessorFvPatchField : public fvPatchField<T>
{
public:
    ProcessorFvPatchField(
        const FvPatch& p,
        int neighbProcNo,
        int tag = 0)
        : fvPatchField<T>(p), neighbProcNo_(neighbProcNo), tag_(tag) {}

    void setWeights(std::vector<scalar> w) { weights_ = std::move(w); }

    // A processor patch contributes NOTHING to the matrix as a boundary, its coupling is added
    // as an interface (off-diagonal) separately. So all matrix coeffs are zero (overriding the
    // base valueInternalCoeffs default of 1), letting the serial fvm operators run on the local
    // mesh and produce the correct REAL-boundary coeffs while ignoring processor faces.
    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    // FALSE, inherited from the base, and named here so it is not read as an oversight: a processor patch
    // is PARALLEL, which this project does not work on until asked for by name. Nothing on the carried-field
    // path can build one (the factory has no processor branch), so this is a refusal that cannot be reached
    // rather than a gap in the port.
    bool autoMapComplete() const override { return false; }

    void initEvaluate(const std::vector<T>& internal) override
    {
        sendBuf_ = this->patchInternalField(internal);             // own interface cells
        halo_.resize(sendBuf_.size());                             // receive neighbour cells into halo_
        const int ns = static_cast<int>(sendBuf_.size() * (sizeof(T) / sizeof(scalar)));
        Pstream::irecv(reinterpret_cast<scalar*>(halo_.data()), ns, neighbProcNo_, tag_);
        Pstream::isend(reinterpret_cast<const scalar*>(sendBuf_.data()), ns, neighbProcNo_, tag_);
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (weights_.empty())   // value() = halo
        {
            this->value_ = halo_;
            return;
        }
        const std::vector<T> pif = this->patchInternalField(internal);
        this->value_.resize(halo_.size());
        for (std::size_t i = 0; i < halo_.size(); ++i)
            this->value_[i] = weights_[i] * pif[i] + (1.0 - weights_[i]) * halo_[i];  // coupled face value
    }
    bool fixesValue() const override { return false; }

    const std::vector<T>& patchNeighbourField() const override { return halo_; }

private:
    int                 neighbProcNo_;
    int                 tag_;
    std::vector<T>      sendBuf_;
    std::vector<T>      halo_;
    std::vector<scalar> weights_;
};

// cyclic: a periodic coupled patch. Like the processor patch but the neighbour cells are LOCAL (the
// owner cells of the matched neighbour faces, gathered from `internal`, no MPI). value() is the coupled
// face value w*ownCell + (1-w)*neighbour (with the transform applied to the neighbour for rotational
// cyclic), so the serial fvc operators treat a cyclic face like an internal face. The matrix coupling
// is added as an interface (off-diagonal), so all boundary matrix coeffs are zero. Mirrors OpenFOAM
// cyclicFvPatchField. forwardT = identity for translational periodicity.
template <typename T>
class CyclicFvPatchField : public fvPatchField<T>
{
public:
    CyclicFvPatchField(
        const FvPatch& p,
        std::vector<label> nbrFaceCells,
        std::vector<scalar> weights,
        tensor forwardT = tUniform<tensor>(0))
        : fvPatchField<T>(p), nbrFaceCells_(std::move(nbrFaceCells)), weights_(std::move(weights)),
          forwardT_(forwardT), hasTransform_(false) {}

    // Mark a rotational transform (forwardT applied to vector/tensor neighbour values).
    void setTransform(const tensor& fT)
    {
        forwardT_ = fT;
        hasTransform_ = true;
    }

    // FALSE, and the reason is on the MESH side, not the field's. OpenFOAM's cyclicFvPatchField overrides no
    // autoMap -- everything a cyclic reads (the neighbour addressing, the weights, the transform) lives on
    // the patch, which the mesh rebuilds -- so mapping the value would be the whole of it here too. What
    // brae cannot do is re-attach the coupling: nbrFaceCells_ is CELL addressing, which a per-face patch
    // mapper cannot carry, and weights_ is the geometry as of attachCyclicCoupling, which nothing re-runs
    // after a change. The refinement path refuses any coupled patch before a field is ever mapped
    // (dynamic_refine_fv_mesh_cpp.cu, faceConsistentRefinement: the 2:1 closure swaps cell levels across a
    // coupled patch), so answering true here would be both dead and a lie about the patch side.
    bool autoMapComplete() const override { return false; }

    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    void evaluate(const std::vector<T>& internal) override
    {
        const std::vector<T> pif = this->patchInternalField(internal);     // own cells
        halo_.resize(nbrFaceCells_.size());
        for (std::size_t i = 0; i < nbrFaceCells_.size(); ++i)
            halo_[i] = transformValue(internal[nbrFaceCells_[i]]);
        this->value_.resize(halo_.size());
        for (std::size_t i = 0; i < halo_.size(); ++i)
            this->value_[i] = weights_[i] * pif[i] + (1.0 - weights_[i]) * halo_[i];   // coupled face value
    }
    bool fixesValue() const override { return false; }

    const std::vector<T>& patchNeighbourField() const override { return halo_; }

private:
    // Apply the cyclic transform to a neighbour value (identity unless rotational; scalars never rotate).
    T transformValue(const T& v) const { return v; }

    std::vector<label>  nbrFaceCells_;
    std::vector<scalar> weights_;
    std::vector<T>      halo_;       // transformed neighbour cell values (= patchNeighbourField)
    tensor              forwardT_;
    bool                hasTransform_;
};

// Rotational transform specialisation for vectors (forwardT & v). Scalars/tensors handled inline above
// (scalar: no rotation; tensor: forwardT & v & forwardT^T, added with C4).
template <> inline vector CyclicFvPatchField<vector>::transformValue(const vector& v) const
{
    return hasTransform_ ? dot(v, transpose(forwardT_)) : v;   // transform(forwardT, v) = forwardT & v = v & forwardT^T
}

// cyclic, in the OF-mirror tree (OF cyclicFvPatchField, with jumpCyclicFvPatchField's jump folded in so
// that one class serves both): built only on a patch attachCyclicCoupling() has filled. Its value is
// coupledFvPatchField::evaluate's, w*pif + (1 - w)*pnf, and its four matrix coefficient sets are never
// read -- fvm::laplacian and fvm::div branch on FvPatch::coupled and build the interface coefficients
// from the scheme's weights and deltaCoeffs, as gaussLaplacianScheme and gaussConvectionScheme do.
// Translational only; attachCyclicCoupling refuses the rest.
template <typename T>
class CoupledCyclicPatchField : public fvPatchField<T>
{
public:
    explicit CoupledCyclicPatchField(const FvPatch& p)
        : fvPatchField<T>(p)
    {
        if (!p.coupled)
        {
            throw std::runtime_error(
                "brae: a coupled cyclic patch field was asked for on patch '" + p.name + "', whose "
                "coupling was never attached (attachCyclicCoupling).");
        }
        this->value_.assign(static_cast<std::size_t>(p.size), T{});
    }

    bool coupled() const override { return true; }
    bool fixesValue() const override { return false; }

    // FALSE for the same mesh-side reason as CyclicFvPatchField above. The FIELD half would be one line --
    // OpenFOAM's fixedJumpFvPatchField::autoMap (fixedJumpFvPatchField.C:217-225) is its base's map plus
    // `jump_.autoMap(m)` and brae has the same jump_ -- but everything evaluate() reads (patch_.weights,
    // patch_.deltaCoeffs, patch_.faceCells, patch_.owner) comes from attachCyclicCoupling, and a coupled
    // patch on a refining mesh is refused before any field is mapped.
    bool autoMapComplete() const override { return false; }

    std::vector<T> patchNeighbourField(const std::vector<T>& internal) const override
    {
        const FvPatch& p = this->patch_;
        std::vector<T> pnf(static_cast<std::size_t>(p.size));
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            pnf[i] = patchNeighbourValue(p, static_cast<label>(i), internal);
            if (!jump_.empty())
            {
                pnf[i] = pnf[i] - jump_[i];
            }
        }
        return pnf;
    }

    void evaluate(const std::vector<T>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        const FvPatch& p = this->patch_;
        const std::vector<T> pnf = patchNeighbourField(internal);
        this->value_.resize(pnf.size());
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            this->value_[i] = p.weights[i]*internal[p.faceCells[i]] + (scalar(1) - p.weights[i])*pnf[i];
        }
    }

    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    // coupledFvPatchField::snGrad(deltaCoeffs) = dc*(pnf - pif), with the patch's own 1/|delta|
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        const FvPatch& p = this->patch_;
        const std::vector<T> pnf = patchNeighbourField(internal);
        std::vector<T> sn(pnf.size());
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            sn[i] = p.deltaCoeffs[i]*(pnf[i] - internal[p.faceCells[i]]);
        }
        return sn;
    }

    const std::vector<T>* coupledJump() const override { return jump_.empty() ? nullptr : &jump_; }
    void setOwnerJump(const std::vector<T>& ownerJump) override
    {
        const FvPatch& p = this->patch_;
        // the other side of a cyclicAMI: its jump() is the owner's AMI-interpolated onto it
        // (fixedJumpAMIFvPatchField.C:113-133, interpolate over the owner's faces), negated in patchNeighbourField
        // (jumpCyclicAMIFvPatchField.C:126-130)
        if (!p.owner && !p.amiOffsets.empty())
        {
            for (const label f : p.amiNbrFaces)
            {
                if (f < 0 || static_cast<std::size_t>(f) >= ownerJump.size())
                {
                    throw std::runtime_error("brae: the jump handed to the cyclicAMI patch '" + p.name + "' has "
                                             + std::to_string(ownerJump.size()) + " values, and its AMI reads the "
                                             "owner's face " + std::to_string(f) + ".");
                }
            }
            jump_.assign(static_cast<std::size_t>(p.size), T{});
            for (label i = 0; i < p.size; ++i)
            {
                jump_[static_cast<std::size_t>(i)] = scalar(-1)*patchNeighbourFaceValue(p, i, ownerJump);
            }
            return;
        }
        jump_ = ownerJump;
        if (!p.owner)
        {
            for (T& j : jump_)
            {
                j = scalar(-1)*j;
            }
        }
    }

protected:
    std::vector<T> jump_;
};

// porousBafflePressure (OF porousBafflePressureFvPatchField, a fixedJump cyclic): the pressure drop of a
// porous baffle of zero thickness, Darcy-Forchheimer in the velocity NORMAL to it
// (porousBafflePressureFvPatchField.C:125-189):
//     Un   = phi_p/magSf                  (and gAverage(Un) on every face under `uniformJump`)
//     jump = -sign(Un)*(D*nu_p + I*0.5*|Un|)*|Un|*length
//     jump *= rho_p                       when the field has the dimensions of PRESSURE, as p_rgh has
// nu_p is the turbulence model's LAMINAR nu on the patch and rho_p the field named `rho`; both are the
// stored patch values of a cyclic, the two cells' interpolated. sign() is OpenFOAM's: +1 at zero. Only
// the OWNER side computes it (fixedJump::setJump is a no-op on the other), so this class returns the
// jump and the driver stores it on both sides.
class PorousBafflePressurePatchField : public CoupledCyclicPatchField<scalar>
{
public:
    PorousBafflePressurePatchField(
        const FvPatch& p,
        scalar D,
        scalar I,
        scalar length,
        bool uniformJump,
        const std::vector<scalar>& readJump)
        : CoupledCyclicPatchField<scalar>(p),
          D_(D),
          I_(I),
          length_(length),
          uniformJump_(uniformJump)
    {
        // the file's `jump`, which stands until the first pressure assembly replaces it. Each side
        // starts from its own entry; buildInterFields then gives the other side the owner's.
        this->setOwnerJump(readJump);
    }

    bool isPorousBafflePressure() const override { return true; }
    // FALSE inherited from CoupledCyclicPatchField, deliberately: the blocker is that base's coupling, not
    // this class's own state. D_/I_/length_/uniformJump_ are per-patch dictionary numbers and jump_ is the
    // base's, so there would be nothing extra to map even once a cyclic can be mapped at all.
    bool autoMapComplete() const override { return false; }

    std::vector<scalar> porousBaffleJump(
        const std::vector<scalar>& phip,
        const std::vector<scalar>& nup,
        const std::vector<scalar>& rhop) const override
    {
        const FvPatch& p = this->patch_;
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (phip.size() < n || nup.size() < n || rhop.size() < n)
        {
            throw std::runtime_error(
                "brae: porousBafflePressure on patch '" + p.name + "' needs phi, the laminar nu and rho on "
                "every face of the patch; it was handed fewer.");
        }
        std::vector<scalar> Un(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            Un[i] = phip[i]/p.magSf[i];
        }
        // CONTROL BRAE_CONTROL_POROUS_JUMP_PER_FACE=1: uniformJump left out, each face's jump from its own Un (unit VTP)
        static const bool perFace = std::getenv("BRAE_CONTROL_POROUS_JUMP_PER_FACE") != nullptr;
        if (uniformJump_ && n > 0 && !perFace)
        {
            scalar sum = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                sum += Un[i];
            }
            const scalar avg = sum/static_cast<scalar>(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                Un[i] = avg;
            }
        }
        std::vector<scalar> jump(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar magUn = std::fabs(Un[i]);
            const scalar sgn = (Un[i] >= scalar(0)) ? scalar(1) : scalar(-1);
            jump[i] = -sgn*(D_*nup[i] + I_*scalar(0.5)*magUn)*magUn*length_;
            jump[i] = jump[i]*rhop[i];
        }
        return jump;
    }

private:
    scalar D_;
    scalar I_;
    scalar length_;
    bool uniformJump_;
};

// fan on a COUPLED patch (a driver that called attachCyclicCoupling): the coupled cyclic, carrying its curve (FanCurve).
// No such driver maintains a fan's jump, and each refuses one at its read site (refuseFrozenPerStepBC).
class FanPatchField : public CoupledCyclicPatchField<scalar>
{
public:
    FanPatchField(
        const FvPatch& p,
        FanCurve curve)
        : CoupledCyclicPatchField<scalar>(p),
          curve_(std::move(curve))
    {
        this->setOwnerJump(std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0)));
    }

    const FanCurve* fanCurve() const override { return &curve_; }
    // FALSE, as porousBafflePressure's: the blocker is the coupled base's map, not this class's state
    bool autoMapComplete() const override { return false; }

    // the step's time, which mode nonDimensional reads rpm and dm at (setPressureFamilyClock)
    void setFanTime(scalar t)
    {
        curve_.setTime(t);
    }

private:
    FanCurve curve_;
};

// fixedJump or uniformJump on a pair the driver couples on the host (interFoam's): the base's jump_, from the owner's `jump`
// for fixedJump (MUST_READ, fixedJumpFvPatchField.C:83-88), zero for uniformJump until the first pressure assembly sets it
// from the table at the step's time (uniformJumpFvPatchField.C:111-125; setPressureFamilyClock gives the time, the driver's
// pressure assembly calls uniformJumpNow and stores the owner's jump on both sides, as it does porousBafflePressure's)
class JumpCyclicPatchField : public CoupledCyclicPatchField<scalar>
{
public:
    JumpCyclicPatchField(
        const FvPatch& p,
        JumpCyclicSpec spec)
        : CoupledCyclicPatchField<scalar>(p),
          spec_(std::move(spec))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        // a cyclicAMI's other side reads no entry and holds zero of its own size until the owner's jump is handed across
        // (the driver's setOwnerJump); interpolating its own zeros through the AMI would read the owner's face count
        if (!p.owner && !p.amiOffsets.empty())
        {
            this->jump_.assign(n, scalar(0));
            return;
        }
        this->setOwnerJump(spec_.hasJump && !jumpIgnored() ? spec_.fileJump : std::vector<scalar>(n, scalar(0)));
    }

    const JumpCyclicSpec* jumpSpec() const override { return &spec_; }
    // FALSE, as porousBafflePressure's: the blocker is the coupled base's map, not this class's state
    bool autoMapComplete() const override { return false; }

    void setJumpTime(scalar t)
    {
        time_ = t;
        timeSet_ = true;
    }

    // uniformJump's updateCoeffs on the owner: jumpTable at the time the driver gave.
    // CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1: the table at the first update's time, held
    std::vector<scalar> uniformJumpNow()
    {
        if (!timeSet_)
        {
            throw std::runtime_error("brae: uniformJump on patch '" + this->patch_.name + "' was updated before the "
                                     "driver gave it the step's time (setPressureFamilyClock).");
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
        if (!firstSet_)
        {
            firstTime_ = time_;
            firstSet_ = true;
        }
        const scalar v = jumpIgnored() ? scalar(0) : spec_.table.value(frozen ? firstTime_ : time_);
        return std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), v);
    }

    // CONTROL BRAE_CONTROL_JUMP_IGNORED=1: no jump on the pair, the plain cyclic (the bc rows' fail-proof)
    static bool jumpIgnored()
    {
        static const bool ignored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
        return ignored;
    }

private:
    JumpCyclicSpec spec_;
    scalar time_ = 0;
    bool timeSet_ = false;
    scalar firstTime_ = 0;
    bool firstSet_ = false;
};

// uniformJump's updateCoeffs on every host-coupled pair at a pressure assembly (fvMatrix's constructor runs it,
// fvMatrix.C:396): the owner's jump from its table, the other side the owner's, as the drivers store porousBafflePressure's
template <typename PatchList>
inline void updateUniformJumps(
    PatchList& boundary,
    const std::vector<FvPatch>& patches)
{
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        auto* jp = dynamic_cast<JumpCyclicPatchField*>(boundary[pi].get());
        if (!jp || !patches[pi].owner || jp->jumpSpec()->kind != JumpCyclicSpec::Kind::Uniform)
        {
            continue;
        }
        const std::vector<scalar> jump = jp->uniformJumpNow();
        boundary[pi]->setOwnerJump(jump);
        boundary[static_cast<std::size_t>(patches[pi].nbrPatch)]->setOwnerJump(jump);
    }
}

// fan on a patch the driver does NOT couple on the host -- gpuPimpleFoam's, whose device solver carries every cyclic pair
// (CyclicInterface) and the fan's jump with it (DeviceSimpleSolver::computeFanJump): the host placeholder a plain cyclic
// gets there (zeroGradient, isCoupledInterfaceType), carrying the curve
class FanPlaceholderPatchField : public ZeroGradientPatchField<scalar>
{
public:
    FanPlaceholderPatchField(
        const FvPatch& p,
        FanCurve curve)
        : ZeroGradientPatchField<scalar>(p),
          curve_(std::move(curve))
    {
    }

    const FanCurve* fanCurve() const override { return &curve_; }

private:
    FanCurve curve_;
};

// fixedJump, uniformJump or porousBafflePressure on a patch the driver does NOT couple on the host: the host placeholder a
// plain cyclic gets there (zeroGradient, isCoupledInterfaceType), carrying the jump's spec for the device solver, which
// carries the pair (DeviceSimpleSolver::computeFanJump). Built only for a driver that says it carries them
// (carriesJumpCyclic); every other refuses the type by name in the factory.
class JumpPlaceholderPatchField : public ZeroGradientPatchField<scalar>
{
public:
    JumpPlaceholderPatchField(
        const FvPatch& p,
        JumpCyclicSpec spec)
        : ZeroGradientPatchField<scalar>(p),
          spec_(std::move(spec))
    {
    }

    const JumpCyclicSpec* jumpSpec() const override { return &spec_; }

private:
    JumpCyclicSpec spec_;
};

// swirlFanVelocity on a pair the driver does NOT couple on the host: the host placeholder a plain cyclic's U gets there
// (zeroGradient), carrying the spec for DeviceSimpleSolver, which forms the jump and carries it in U's gradients and
// writes the patch. Built only for a driver that says it carries it (carriesSwirlFanVelocity).
class SwirlFanPlaceholderPatchField : public ZeroGradientPatchField<vector>
{
public:
    SwirlFanPlaceholderPatchField(
        const FvPatch& p,
        SwirlFanSpec spec)
        : ZeroGradientPatchField<vector>(p),
          spec_(std::move(spec))
    {
    }

    const SwirlFanSpec* swirlFanSpec() const override { return &spec_; }

private:
    SwirlFanSpec spec_;
};

// swirlFanVelocity on a pair the driver couples on the host (interFoam's): the coupled cyclic with its jump_ the
// owner's file `jump` from construction (fixedJumpFvPatchField.C:83-88; the other side takes the owner's negated
// through setOwnerJump), which the driver replaces at every updateCoeffs with the swirl it forms from the spec
class SwirlFanCoupledPatchField : public CoupledCyclicPatchField<vector>
{
public:
    SwirlFanCoupledPatchField(
        const FvPatch& p,
        SwirlFanSpec spec,
        const std::vector<vector>& startValue)
        : CoupledCyclicPatchField<vector>(p),
          spec_(std::move(spec))
    {
        if (p.owner && spec_.hasJump)
        {
            this->setOwnerJump(spec_.fileJump);
        }
        // the file's `value`, which stands until the first evaluate (fixedJumpFvPatchField.C:93-99, readValueEntry)
        if (!startValue.empty())
        {
            this->value_ = startValue;
        }
    }

    const SwirlFanSpec* swirlFanSpec() const override { return &spec_; }

private:
    SwirlFanSpec spec_;
};

// inletOutlet / totalPressure take their operating value from the inletValue slot, falling back to the plain `value`
// when inletValue is omitted. One accessor for that choice (returns a view; the referenced vector outlives the call).
template <typename T>
struct InletOrValue
{
    bool uniform;
    T uniformValue;
    const std::vector<T>& values;
};
template <typename T>
inline InletOrValue<T> inletOrValue(const PatchFieldData<T>& d)
{
    return d.hasInletValue ? InletOrValue<T>{d.inletUniform, d.inletUniformValue, d.inletValues}
                           : InletOrValue<T>{d.valueUniform, d.uniformValue,      d.values};
}

// rotatingWallVelocity (rotatingWallVelocityFvPatchVectorField.C updateCoeffs): the wall velocity of a
// solid rotation about `axis` through `origin`, less its component normal to the face,
//     Up = -omega*((Cf - origin) ^ axis/|axis|),   value = Up - n*(n & Up)
// A fixedValue whose updateCoeffs reassigns it from the patch's CURRENT face centres and normals; brae
// has no separate updateCoeffs for it, so every evaluate recomputes it, which with a constant omega is
// the same value wherever the geometry stands still. The dictionary constructor runs updateCoeffs when
// the file writes no `value` (:62-66), so the value exists from construction.
class RotatingWallVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly. The origin, axis and omega are per-patch; the
    // per-face velocity is recomputed from the CURRENT face centres and normals at every evaluate() below
    // (which is where brae puts what OpenFOAM does in updateCoeffs), so nothing per-face is carried.
    RotatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega)
        : FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, wallVelocity(p, origin, axis, omega)),
          origin_(origin),
          axis_(axis),
          omega_(omega)
    {
        this->value_ = wallVelocity(p, origin, axis, omega);
    }

    // ...AND THE FORM THAT STARTS FROM THE FILE'S OWN `value`, which is what OpenFOAM does when the entry is
    // there: `if (!this->readValueEntry(dict)) { updateCoeffs(); }`
    // (rotatingWallVelocityFvPatchVectorField.C:62-68) -- it reads the written value and does NOT compute, so
    // that value stands until the first updateCoeffs of the run. brae puts updateCoeffs in evaluate() below, and
    // a driver evaluates U as soon as it is built, so the value is put back by startFromValue() where the driver
    // hands the first update over at its first assembly (the two DeviceSimpleSolver drivers); any other driver
    // starts from the wall velocity, as it did. A written value used to be REFUSED by name, which stopped
    // RAS/mixerVesselAMI, whose `shaft` patch has one.
    RotatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega,
        bool fileUniform,
        const vector& fileUniformValue,
        std::vector<vector> fileValues)
        : FixedValuePatchField<vector>(p, fileUniform, fileUniformValue, fileValues),
          origin_(origin),
          axis_(axis),
          omega_(omega),
          startValue_(fileUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), fileUniformValue)
                                  : std::move(fileValues))
    {
    }
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues stores the new values and then evaluates, which lands back here: the inner
        // call is the fixedValue's own evaluate of the values just stored
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(wallVelocity(this->patch_, origin_, axis_, omega_));
        storing_ = false;
        // the update has replaced the file's value (startFromValue)
        startPending_ = false;
    }

    // The file's `value` until the first update (fvPatchField::startFromValue). MEASURED on the bc_rows channel (the top
    // wall turning, value (0 0 0)): simpleFoam p 3.3e-06 and pimpleFoam nut 1.6e-05 from OpenFOAM at step 20 with the
    // wall velocity from the start, 2e-11 with the value entry set to it (Arrhenius 6698956, 6700367).
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the wall velocity from the start, as before.
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        firstUpdate_ = wallVelocity(this->patch_, origin_, axis_, omega_);
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<vector>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }

private:
    bool storing_ = false;
    static std::vector<vector> wallVelocity(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega)
    {
        const vector a = axis/mag(axis);
        std::vector<vector> v(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            const vector up = (-omega)*cross(p.Cf[k] - origin, a);
            const vector& n = p.nf[k];
            v[k] = up - n*dot(n, up);
        }
        return v;
    }
    vector origin_;
    vector axis_;
    scalar omega_;
    std::vector<vector> startValue_;    // the `value` entry, empty when the file has none
    std::vector<vector> firstUpdate_;   // the wall velocity, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// THE PRESSURE FAMILY OF U11: what a driver must evaluate for the factory to build it. totalPressure's high-speed branch
// (psi named, totalPressureFvPatchScalarField.C:175-197), rotatingTotalPressure's rotation, plenumPressure's and
// syringePressure's state: each is carried by the drivers that evaluate it and refused by the factory on every other. A
// driver that carries one sets it while it builds its pressure (PressureFamilyScope), so a driver that does not is never
// handed one.
enum PressureFamilyCarried : unsigned
{
    carriesTotalPressurePsi = 1u,
    carriesRotatingTotalPressure = 2u,
    carriesPlenumPressure = 4u,
    carriesSyringePressure = 8u,
    // fixedJump, uniformJump and porousBafflePressure on a pair the driver does not couple on the host
    // (JumpPlaceholderPatchField): DeviceSimpleSolver carries their jump
    carriesJumpCyclic = 16u,
    // U10's conditions that read the mixture's rho, the phase fraction or g at every update -- prghPressure,
    // prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure on p_rgh, interstitialInletVelocity on U:
    // interFoam's loops update them (updatePrghPressure, updateFromAlphaPatch); no other driver does
    carriesPhaseConditions = 32u,
    // outletMachNumberPressure on p: its value from the patch's mean Mach number, p's old time and U's patch values at
    // every update (outletMachNumberPressureFvPatchScalarField.C:142-242), set by rhoSimpleFoam's DeviceSimpleSolver and
    // rhoCentralFoam's CUDA arm (mach_number_patch_fields.cuh)
    carriesOutletMachNumber = 64u,
    // the p this driver builds is kinematic (dimPressure/dimDensity: simpleFoam's, pimpleFoam's): totalPressure's
    // updateCoeffs takes its incompressible branch there and never reads psi (totalPressureFvPatchScalarField.C:203-207),
    // though the constructor still requires gamma once psi is named (:66). On a dimPressure p without
    // carriesTotalPressurePsi (interFoam's p_rgh) a named psi is looked up (:181) and refused
    carriesKinematicPressure = 128u
};

inline unsigned& pressureFamilyCarried()
{
    static unsigned carried = 0;
    return carried;
}

inline bool totalPressurePsiCarried()
{
    return (pressureFamilyCarried() & carriesTotalPressurePsi) != 0;
}

inline bool kinematicPressureBuilt()
{
    return (pressureFamilyCarried() & carriesKinematicPressure) != 0;
}

// the start time syringePressure's constructor evaluates its value at (db().time().value(), syringePressureFvPatch
// ScalarField.C:70), for the factory: set by PressureFamilyScope, and asked for only when a syringePressure is built --
// a caller may build its fields from a directory a time does not name (interfoam_createfields' restart-index copy)
inline std::function<scalar()>& pressureFamilyStartTimeOf()
{
    static std::function<scalar()> t;
    return t;
}

inline scalar pressureFamilyStartTime()
{
    if (!pressureFamilyStartTimeOf())
    {
        throw std::runtime_error("brae: the start time of a pressure-family condition was asked for outside a "
                                 "PressureFamilyScope");
    }
    return pressureFamilyStartTimeOf()();
}

struct PressureFamilyScope
{
    PressureFamilyScope(
        unsigned carried,
        scalar startTime)
    {
        pressureFamilyCarried() = carried;
        pressureFamilyStartTimeOf() = [startTime]()
        {
            return startTime;
        };
    }
    PressureFamilyScope(
        unsigned carried,
        std::function<scalar()> startTimeOf)
    {
        pressureFamilyCarried() = carried;
        pressureFamilyStartTimeOf() = std::move(startTimeOf);
    }
    ~PressureFamilyScope()
    {
        pressureFamilyCarried() = 0;
        pressureFamilyStartTimeOf() = nullptr;
    }
    PressureFamilyScope(const PressureFamilyScope&) = delete;
    PressureFamilyScope& operator=(const PressureFamilyScope&) = delete;
};

// THE THERMAL CONDITIONS OF U09 on T: wallHeatTransfer, externalWallHeatFluxTemperature, lumpedMassWallTemperature and
// totalFlowRateAdvectiveDiffusive (mixed), inletOutletTotalTemperature (inletOutlet) and totalTemperature (fixedValue). Each
// recomputes its coefficients at every update of T's patches from the turbulence model's kappaEff, the flux or U, which a
// driver does where its energy assembly runs (thermal_patch_fields.cuh). A driver that does claims them while it builds T
// (ThermalPatchScope); the factory refuses them by name everywhere else, which would hold the values they were built with.
inline bool& thermalPatchesCarried()
{
    static bool carried = false;
    return carried;
}

struct ThermalPatchScope
{
    ThermalPatchScope()
    {
        thermalPatchesCarried() = true;
    }
    ~ThermalPatchScope()
    {
        thermalPatchesCarried() = false;
    }
    ThermalPatchScope(const ThermalPatchScope&) = delete;
    ThermalPatchScope& operator=(const ThermalPatchScope&) = delete;
};

// maxwellSlipU on U, by the same rule: built only where a driver recomputes it (rhoSimpleFoam's, MaxwellSlipScope)
inline bool& maxwellSlipCarried()
{
    static bool carried = false;
    return carried;
}

struct MaxwellSlipScope
{
    MaxwellSlipScope()
    {
        maxwellSlipCarried() = true;
    }
    ~MaxwellSlipScope()
    {
        maxwellSlipCarried() = false;
    }
    MaxwellSlipScope(const MaxwellSlipScope&) = delete;
    MaxwellSlipScope& operator=(const MaxwellSlipScope&) = delete;
};

// THE MARSHAK CONDITIONS ON G, the P1 radiation model's incident radiation: MarshakRadiation and
// MarshakRadiationFixedTemperature (radiationModels' derivedFvPatchFields). Each recomputes refValue and valueFraction at
// every update from the patch temperature (or its own Trad), the model's gammaRad and the patch emissivity
// (MarshakRadiationFvPatchScalarField.C:121-165), which only the P1 model sets (radiationP1_cpp, which claims them while it
// reads G). The factory refuses them by name everywhere else, where they would hold the values they were built with.
inline bool& radiationPatchesCarried()
{
    static bool carried = false;
    return carried;
}

struct RadiationPatchScope
{
    RadiationPatchScope()
    {
        radiationPatchesCarried() = true;
    }
    ~RadiationPatchScope()
    {
        radiationPatchesCarried() = false;
    }
    RadiationPatchScope(const RadiationPatchScope&) = delete;
    RadiationPatchScope& operator=(const RadiationPatchScope&) = delete;
};

// externalWallHeatFluxTemperature: a mixed T that does not fix its value (externalWallHeatFluxTemperatureFvPatchScalar
// Field.H:255-258), so the thermo inverts its T_b from the solved energy (heRhoThermo.C:112-141, hePsiThermo.C the same)
// where every other mixed T keeps the evaluate of the energy assembly
class NonFixingMixedPatchField : public MixedPatchField<scalar>
{
public:
    using MixedPatchField<scalar>::MixedPatchField;
    bool fixesValue() const override { return false; }
};

// The rest of the thermal family of U09, refused by name with the reason: why each is refused; empty for any other type
inline std::string thermalRefusal(const std::string& t)
{
    const std::string coupled = "it couples T to the other side of a baffle through mappedPatchBase, the neighbour's T "
                                "and kappa sampled across the pair at every update; only rhoSimpleFoam's default path "
                                "and rhoCentralFoam's CUDA arm sample that neighbour in their energy (on T, the pair in "
                                "one mesh), and a sampleRegion of another mesh is a multi-region solver's "
                                "(chtMultiRegionFoam)";
    if (t == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
        || t == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>")
    {
        return "a 1-D solid across a baffle pair (thermalBaffle1DFvPatchScalarField.C:98-130, :333-420): " + coupled;
    }
    if (t == "compressible::turbulentTemperatureCoupledBaffleMixed")
    {
        return "a conjugate wall (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:109-117, :305-403): "
               + coupled;
    }
    if (t == "compressible::turbulentTemperatureRadCoupledMixed")
    {
        return "a conjugate wall with radiation (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:226-235, "
               ":447-776): " + coupled + "; and its qr needs a radiation model these solvers do not have";
    }
    if (t == "humidityTemperatureCoupledMixed")
    {
        return "a condensing conjugate wall (humidityTemperatureCoupledMixedFvPatchScalarField.C:241-250, :420-759): "
               + coupled + "; and it sets the gradient of the specie's mass fraction field, which a pureMixture "
               "thermo does not carry";
    }
    if (t == "outletMachNumberPressure")
    {
        return "its value is set at every update of p from the patch's mean Mach number, p's old time and the choked "
               "branch (outletMachNumberPressureFvPatchScalarField.C:142-242), which only rhoSimpleFoam's and "
               "rhoCentralFoam's drivers make";
    }
    if (t == "supersonicFreestream")
    {
        return "its refValue and valueFraction are set at every update of U, the far field turned by a Prandtl-Meyer "
               "expansion or an oblique wave from pInf, TInf and UInf (supersonicFreestreamFvPatchVectorField.C:155-285), "
               "which only rhoSimpleFoam's and rhoCentralFoam's drivers make";
    }
    if (t == "fixedRho")
    {
        return "rho_b = psi_b p_b on the solver's rho (rhoCentralFoam's BCs, fixedRhoFvPatchScalarField.C:100-113): "
               "only rhoSimpleFoam's default path carries it, on rho, where OpenFOAM holds the patch's value";
    }
    return "";
}

inline bool isThermalPatchType(const std::string& t)
{
    return t == "wallHeatTransfer" || t == "externalWallHeatFluxTemperature" || t == "lumpedMassWallTemperature"
        || t == "totalFlowRateAdvectiveDiffusive" || t == "inletOutletTotalTemperature" || t == "totalTemperature"
        || t == "smoluchowskiJumpT" || t == "fixedIncidentRadiation";
}

// THE COUPLED THERMAL CONDITIONS OF UNIT TBAF on T: each samples the other side of a baffle pair at every update of T's
// patches (thermal_patch_fields.cuh). Kept apart from isThermalPatchType: only rhoSimpleFoam's default path and
// rhoCentralFoam's CUDA arm (rhoCentralControls.cu sharedThermalT, thermal_coupling.cuh) carry these, inside a
// ThermalCouplingScope, and everywhere else the factory refuses them with thermalRefusal's reason, as before.
inline bool isThermalCouplingType(const std::string& t)
{
    return t == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
        || t == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>"
        || t == "compressible::turbulentTemperatureCoupledBaffleMixed"
        || t == "compressible::turbulentTemperatureRadCoupledMixed"
        || t == "humidityTemperatureCoupledMixed";
}

inline bool& thermalCouplingCarried()
{
    static bool carried = false;
    return carried;
}

struct ThermalCouplingScope
{
    ThermalCouplingScope()
    {
        thermalCouplingCarried() = true;
    }
    ~ThermalCouplingScope()
    {
        thermalCouplingCarried() = false;
    }
    ThermalCouplingScope(const ThermalCouplingScope&) = delete;
    ThermalCouplingScope& operator=(const ThermalCouplingScope&) = delete;
};

// fixedRho on the solver's rho, by the same rule: rhoSimpleFoam's default path reads its rho file inside a FixedRhoScope
// and holds the patch's value (DeviceSimpleSolver::setFixedRho); rhoCentralFoam refuses it (thermalRefusal)
inline bool& fixedRhoCarried()
{
    static bool carried = false;
    return carried;
}

struct FixedRhoScope
{
    FixedRhoScope()
    {
        fixedRhoCarried() = true;
    }
    ~FixedRhoScope()
    {
        fixedRhoCarried() = false;
    }
    FixedRhoScope(const FixedRhoScope&) = delete;
    FixedRhoScope& operator=(const FixedRhoScope&) = delete;
};

// THE PRESSURE FAMILY OF U11: the patch's own dictionary in the field file it was read from (PatchFieldData::sourcePath),
// for a condition whose entries the shared reader does not keep, found as the field's read found it (findPatchDict: the
// literal name, a literal group, then the patterns), and a key of it taken literally (FoamDict::find falls back to a regex
// key, and a written file's nonuniform lists can match one)
template <typename Patch>
inline FoamDict patchEntryDict(
    const std::string& sourcePath,
    const Patch& p,
    const std::string& who)
{
    if (sourcePath.empty())
    {
        throw std::runtime_error(who + "its field file is not known");
    }
    const FoamDict file = readDict(sourcePath);
    const FoamDict* bf = file.subDict("boundaryField");
    const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
    if (!e)
    {
        throw std::runtime_error(who + "no boundaryField entry in " + sourcePath);
    }
    return *e;
}

inline const std::vector<std::string>* literalEntry(
    const FoamDict& e,
    const std::string& key)
{
    const std::vector<std::string>* hit = nullptr;
    for (const auto& l : e.leaves)
    {
        if (l.first == key)
        {
            hit = &l.second;
        }
    }
    return hit;
}

// dict.get<scalar>(key): required, one number
inline scalar requiredScalarEntry(
    const FoamDict& e,
    const std::string& key,
    const std::string& who,
    const std::string& where)
{
    const std::vector<std::string>* v = literalEntry(e, key);
    if (!v || v->empty())
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
    }
    try
    {
        return std::stod(v->back());
    }
    catch (const std::exception&)
    {
        throw std::runtime_error(who + "entry '" + key + "' is not a number (" + where + ").");
    }
}

// a required vector entry, `(x y z)`
inline vector requiredVectorEntry(
    const FoamDict& e,
    const std::string& key,
    const std::string& who,
    const std::string& where)
{
    if (!literalEntry(e, key))
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
    }
    const std::vector<scalar> c = e.scalarListOr(key, {});
    if (c.size() != 3)
    {
        throw std::runtime_error(who + "entry '" + key + "' is not a vector of three components (" + where + ").");
    }
    return vector{c[0], c[1], c[2]};
}

// meshObjects::gravity: the case's constant/g, a uniformDimensionedVectorField read READ_MODIFIED, so OpenFOAM stops
// without the file (gravityMeshObject.C:44-56). The case is the field file's time directory's parent.
inline vector caseGravity(
    const std::string& sourcePath,
    const std::string& who)
{
    const std::string timeDir = sourcePath.substr(0, sourcePath.rfind('/'));
    const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
    const std::string path = caseDir + "/constant/g";
    std::ifstream probe(path);
    if (!probe.good())
    {
        throw std::runtime_error(who + "it reads g from " + path + ", which is not there; OpenFOAM's gravity mesh object "
                                 "requires the file (gravityMeshObject.C:44-56, READ_MODIFIED).");
    }
    const FoamDict gd = readDict(path);
    return requiredVectorEntry(gd, "value", who + "constant/g: ", "uniformDimensionedField");
}

// uniformDensityHydrostaticPressure (OF uniformDensityHydrostaticPressureFvPatchScalarField): a fixedValue whose
// updateCoeffs sets pRefValue + rho*((g & Cf) - (g & pRefPoint)) (:126-142), g the case's (caseGravity). The dictionary
// constructor reads rho, pRefValue and pRefPoint, all required, and the `value` entry, or evaluates without one
// (:60-69). The file's value stands until the first update: brae puts it back with startFromValue where a driver hands
// the first update over (DeviceSimpleSolver's drivers at the pressure assembly, rhoCentralFoam at :287's
// p.correctBoundaryConditions()), as rotatingWallVelocity's. On a moving mesh the value follows Cf at every evaluate.
// CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formula from the start (rotatingWallVelocity's control).
class UniformDensityHydrostaticPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    UniformDensityHydrostaticPressurePatchField(
        const FvPatch& p,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        const vector& g,
        std::vector<scalar> fileValues)
        : FixedValuePatchField<scalar>(
              p,
              false,
              scalar(0),
              fileValues.empty() ? hydrostatic(p, rho, pRefValue, pRefPoint, g) : fileValues),
          rho_(rho),
          pRefValue_(pRefValue),
          pRefPoint_(pRefPoint),
          g_(g),
          startValue_(std::move(fileValues))
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (storing_)
        {
            FixedValuePatchField<scalar>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(hydrostaticValues());
        storing_ = false;
        startPending_ = false;
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        firstUpdate_ = hydrostaticValues();
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<scalar>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }
    // what updateCoeffs sets, on the patch's current face centres
    std::vector<scalar> hydrostaticValues() const
    {
        return hydrostatic(this->patch_, rho_, pRefValue_, pRefPoint_, g_);
    }
    scalar rho() const { return rho_; }
    scalar pRefValue() const { return pRefValue_; }
    const vector& pRefPoint() const { return pRefPoint_; }

private:
    // pRefValue_ + rho_*((g.value() & patch().Cf()) - (g.value() & pRefPoint_)), in OpenFOAM's order
    static std::vector<scalar> hydrostatic(
        const FvPatch& p,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        const vector& g)
    {
        // CONTROL BRAE_CONTROL_HYDROSTATIC_PREF_ONLY=1: pRefValue alone, the rho*g term dropped. The start hold's control
        // does not move interFoam, which reads p_rgh's patch values first at the assembly that sets the formula (the
        // row's gate stayed at 4.5e-10 under it, Arrhenius 6726371)
        static const bool prefOnly = std::getenv("BRAE_CONTROL_HYDROSTATIC_PREF_ONLY") != nullptr;
        const scalar gRef = g.x*pRefPoint.x + g.y*pRefPoint.y + g.z*pRefPoint.z;
        std::vector<scalar> v(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            const scalar gCf = g.x*p.Cf[k].x + g.y*p.Cf[k].y + g.z*p.Cf[k].z;
            v[k] = prefOnly ? pRefValue : pRefValue + rho*(gCf - gRef);
        }
        return v;
    }
    scalar rho_;
    scalar pRefValue_;
    vector pRefPoint_;
    vector g_;
    bool storing_ = false;
    std::vector<scalar> startValue_;    // the `value` entry, empty when the file has none
    std::vector<scalar> firstUpdate_;   // the formula, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// A Function1<vector> of time (Function1<vector>::New): `constant (x y z)`, a bare `(x y z)`, or a `table` of (t (x y z))
// points -- inline, as `table;` with `<key>Coeffs { values ...; }` (how OpenFOAM writes it, Table.C:103-124), or as a
// `{ type table; values ...; }` dictionary -- under TableBase's defaults, clamp and linear (TableBase.C:72-86). Any other
// form is refused by name.
class VectorFunction1
{
public:
    static VectorFunction1 read(
        const FoamDict& e,
        const std::string& key,
        const std::string& who)
    {
        VectorFunction1 f;
        std::vector<std::string> toks;
        std::string type;
        const FoamDict* coeffs = nullptr;
        if (const std::vector<std::string>* v = literalEntry(e, key))
        {
            toks = *v;
            if (!toks.empty() && std::isalpha(static_cast<unsigned char>(toks.front()[0])))
            {
                type = toks.front();
                toks.erase(toks.begin());
            }
            if (type == "table" && toks.empty())
            {
                coeffs = e.subDict(key + "Coeffs");
            }
        }
        else if (const FoamDict* d = e.subDict(key))
        {
            type = d->wordOr("type", "");
            coeffs = d;
        }
        else
        {
            throw std::runtime_error(who + "Required entry '" + key + "' missing.");
        }
        // TableBase reads outOfBounds and interpolationScheme from the dictionary the table is built on (TableBase.C:69-86):
        // the `{ type table; ... }` entry itself, else <key>Coeffs, else (an inline table with no <key>Coeffs) the patch
        // dictionary (Function1New.C:121-132)
        const FoamDict* keysFrom = coeffs ? coeffs : e.subDict(key + "Coeffs");
        if (!keysFrom)
        {
            keysFrom = &e;
        }
        const auto word = [&](const char* k)
        {
            const std::vector<std::string>* o = literalEntry(*keysFrom, k);
            return (o && !o->empty()) ? o->front() : std::string();
        };
        // CONTROL BRAE_CONTROL_TABLE_KEYS_IGNORED=1 (applyTableKeys, foam_field_reader.cuh): clamped and linear, as before
        static const bool keysIgnored = std::getenv("BRAE_CONTROL_TABLE_KEYS_IGNORED") != nullptr;
        f.keys_ = keysIgnored ? TableKeys()
                              : readTableKeys(word("outOfBounds"), word("interpolationScheme"), who + "`" + key + "`");
        if (coeffs)
        {
            if (literalEntry(*coeffs, "file"))
            {
                throw std::runtime_error(who + "`" + key + "` sets `file`; brae carries the table's own values.");
            }
            const std::vector<std::string>* v = literalEntry(*coeffs, "values");
            if (!v)
            {
                throw std::runtime_error(who + "`" + key + "` is a table with no `values`.");
            }
            toks = *v;
        }
        std::vector<scalar> num;
        for (const std::string& t : toks)
        {
            std::string w;
            for (char c : t)
            {
                w += (c == '(' || c == ')') ? ' ' : c;
            }
            std::istringstream in(w);
            for (std::string x; in >> x;)
            {
                char* end = nullptr;
                const double d = std::strtod(x.c_str(), &end);
                if (!end || end == x.c_str() || *end != '\0')
                {
                    throw std::runtime_error(who + "`" + key + "` holds `" + x + "`, which brae does not read as a number "
                                             "of a constant vector or a table.");
                }
                num.push_back(static_cast<scalar>(d));
            }
        }
        if (type.empty() || type == "constant")
        {
            if (num.size() != 3)
            {
                throw std::runtime_error(who + "`" + key + "` is not a constant `(x y z)`.");
            }
            f.table_.emplace_back(scalar(0), vector{num[0], num[1], num[2]});
            return f;
        }
        if (type != "table")
        {
            throw std::runtime_error(who + "`" + key + "` is a `" + type + "` Function1; brae carries `constant` and "
                                     "`table` for it.");
        }
        // `N( ... )`: the list's size before its points
        if (num.size() % 4 == 1 && static_cast<std::size_t>(num.front())*4 == num.size() - 1)
        {
            num.erase(num.begin());
        }
        if (num.size() < 4 || num.size() % 4 != 0)
        {
            throw std::runtime_error(who + "`" + key + "` is not a table of (t (x y z)) points.");
        }
        for (std::size_t i = 0; i < num.size(); i += 4)
        {
            f.table_.emplace_back(num[i], vector{num[i + 1], num[i + 2], num[i + 3]});
            if (f.table_.size() > 1 && !(f.table_.back().first > f.table_[f.table_.size() - 2].first))
            {
                throw std::runtime_error(who + "`" + key + "`'s times do not increase; OpenFOAM's table stops on that.");
            }
        }
        return f;
    }

    // TableBase<vector>::value (TableBase.C:270-294) under clamp: the end values outside the table, the point itself on
    // one, else w0*y0 + w1*y1 with w0 = (t1 - t)/(t1 - t0), w1 = 1 - w0 (linearInterpolationWeights.C:136-148). Under
    // another outOfBounds or the spline, the shared table rules (tableBound, tableWeights)
    vector value(scalar t) const
    {
        if (table_.size() > 1 && !keys_.defaults())
        {
            const int side = tableBound(keys_.bounding, table_.front().first, table_.back().first, t, "table");
            if (side != 0)
            {
                return side < 0 ? table_.front().second : table_.back().second;
            }
            std::vector<scalar> smp(table_.size());
            for (std::size_t i = 0; i < smp.size(); ++i)
            {
                smp[i] = table_[i].first;
            }
            int idx[4];
            scalar w[4];
            const int n = tableWeights(smp, t, keys_.spline, idx, w);
            const vector& a = table_[static_cast<std::size_t>(idx[0])].second;
            vector v{w[0]*a.x, w[0]*a.y, w[0]*a.z};
            for (int i = 1; i < n; ++i)
            {
                const vector& b = table_[static_cast<std::size_t>(idx[i])].second;
                v.x += w[i]*b.x;
                v.y += w[i]*b.y;
                v.z += w[i]*b.z;
            }
            return v;
        }
        if (table_.size() == 1 || t <= table_.front().first)
        {
            return table_.front().second;
        }
        if (t >= table_.back().first)
        {
            return table_.back().second;
        }
        for (std::size_t i = 1; i < table_.size(); ++i)
        {
            if (t == table_[i].first)
            {
                return table_[i].second;
            }
            if (t < table_[i].first)
            {
                const scalar w0 = (table_[i].first - t)/(table_[i].first - table_[i - 1].first);
                const scalar w1 = scalar(1) - w0;
                const vector& a = table_[i - 1].second;
                const vector& b = table_[i].second;
                vector v{w0*a.x, w0*a.y, w0*a.z};
                v.x += w1*b.x;
                v.y += w1*b.y;
                v.z += w1*b.z;
                return v;
            }
        }
        return table_.back().second;
    }

    const TableKeys& tableKeys() const { return keys_; }

private:
    std::vector<std::pair<scalar, vector>> table_;
    TableKeys keys_;
};

// uniformTotalPressure (uniformTotalPressureFvPatchScalarField.C): totalPressure whose p0 is a Function1 of time, sampled
// at every updateCoeffs (:151). The drivers on DeviceSimpleSolver refresh their p0 buffer from the field's data
// (collectTimeVaryingP0); a driver that evaluates the patch object sets the time first (setTimeValue).
class UniformTotalPressurePatchField : public TotalPressurePatchField<scalar>
{
public:
    // p0's slot starts as totalPressure's does (the reader's p0), so a driver that samples the Function1 itself and never
    // calls setTimeValue (the rhoSimpleFoam mirror, DeviceSimpleSolver's tvP0_) reads what it read before. MEASURED with a
    // zero there: rho_p0_written_table_vs_openfoam's restart arms p 1.37 from OpenFOAM (Arrhenius 6726377)
    UniformTotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        bool p0Uniform,
        scalar p0Uval,
        std::vector<scalar> p0Vals,
        Function1 p0)
        : TotalPressurePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals), p0Uniform, p0Uval,
                                          std::move(p0Vals)),
          p0F_(std::move(p0))
    {
    }
    void setTimeValue(scalar t)
    {
        // CONTROL BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN=1: p0 as the patch was built with it (rhoCentralFoam's too)
        static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        this->setMappedP0(std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), p0F_.value(t)));
    }

private:
    Function1 p0F_;
};

// rotatingTotalPressure (rotatingTotalPressureFvPatchScalarField.C): totalPressure on U_b plus the rotation velocity
// om ^ (Cf - axisHat*(axisHat & Cf)), om = omega(t), axisHat = om/mag(om) (:101-122). p0 is totalPressure's field.
class RotatingTotalPressurePatchField : public TotalPressurePatchField<scalar>
{
public:
    RotatingTotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        bool p0Uniform,
        scalar p0Uval,
        std::vector<scalar> p0Vals,
        VectorFunction1 omega)
        : TotalPressurePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals), p0Uniform, p0Uval,
                                          std::move(p0Vals)),
          omega_(std::move(omega))
    {
    }
    void setTimeValue(scalar t) { time_ = t; }
    std::vector<vector> rotationVelocity() const
    {
        return rotationVelocity(this->patch_.Cf, this->patch_.size, omega_.value(time_));
    }
    // om ^ (patch().Cf() - axisHat*(axisHat & patch().Cf())), in OpenFOAM's order
    static std::vector<vector> rotationVelocity(
        const std::vector<vector>& Cf,
        label n,
        const vector& om)
    {
        const scalar magOm = std::sqrt(om.x*om.x + om.y*om.y + om.z*om.z);
        const vector a{om.x/magOm, om.y/magOm, om.z/magOm};
        std::vector<vector> r(static_cast<std::size_t>(n));
        for (label i = 0; i < n; ++i)
        {
            const vector& c = Cf[static_cast<std::size_t>(i)];
            const scalar ac = a.x*c.x + a.y*c.y + a.z*c.z;
            const vector d{c.x - a.x*ac, c.y - a.y*ac, c.z - a.z*ac};
            r[static_cast<std::size_t>(i)] = vector{om.y*d.z - om.z*d.y, om.z*d.x - om.x*d.z, om.x*d.y - om.y*d.x};
        }
        return r;
    }
    void updateFromPatchVelocity(
        const std::vector<vector>& Ub,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& rhob) override
    {
        // CONTROL BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION=1: U_b alone (the device solvers' control too)
        static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION") != nullptr;
        const std::vector<vector> rot = noRotation ? std::vector<vector>{} : rotationVelocity();
        std::vector<vector> Up(Ub.size());
        for (std::size_t i = 0; i < Ub.size(); ++i)
        {
            const vector& r = i < rot.size() ? rot[i] : vector{0, 0, 0};
            Up[i] = vector{Ub[i].x + r.x, Ub[i].y + r.y, Ub[i].z + r.z};
        }
        TotalPressurePatchField<scalar>::updateFromPatchVelocity(Up, Ucell, rhob);
    }
    const VectorFunction1& omega() const { return omega_; }

private:
    VectorFunction1 omega_;
    scalar time_ = 0;
};

// syringePressure's state and updateCoeffs (syringePressureFvPatchScalarField.C), for every driver that carries it: the
// syringe's volume Vs(t) (:148-184), and the mass it holds, ams, advanced at every updateCoeffs from the value it held at
// the start of the time index (:187-228)
struct SyringeState
{
    scalar Ap = 0, Sp = 0, VsI = 0, tas = 0, tae = 0, tds = 0, tde = 0, psI = 0, psi = 0;
    scalar ams = 0, ams0 = 0;
    long curTimeIndex = -1;

    scalar Vs(scalar t) const
    {
        if (t < tas)
        {
            return VsI;
        }
        else if (t < tae)
        {
            return VsI + 0.5*Ap*Sp*((t - tas)*(t - tas))/(tae - tas);
        }
        else if (t < tds)
        {
            return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(t - tae);
        }
        else if (t < tde)
        {
            return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(tds - tae) + Ap*Sp*(t - tds)
                 - 0.5*Ap*Sp*((t - tds)*(t - tds))/(tde - tds);
        }
        return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(tds - tae) + 0.5*Ap*Sp*(tde - tds);
    }
    // (psI*VsI + ams/psi)/Vs(t): the constructor's value (:70-71) and every update's (:223)
    scalar pressure(scalar t) const
    {
        return (psI*VsI + ams/psi)/Vs(t);
    }
    // :195-219: fluxTerm is sum((p_b*psi)*phi) of a volumetric flux, sum(phi) of a mass flux
    scalar update(
        long timeIndex,
        scalar t,
        scalar deltaT,
        scalar fluxTerm)
    {
        if (curTimeIndex != timeIndex)
        {
            ams0 = ams;
            curTimeIndex = timeIndex;
        }
        ams = ams0 + deltaT*fluxTerm;
        return pressure(t);
    }
};

// syringePressure (syringePressureFvPatchScalarField.C): a fixedValue whose dictionary constructor reads Ap, Sp, VsI,
// tas, tae, tds, tde, psI, psi and ams, all required, and sets the value from them at the start time -- the `value` entry
// is not read (:48-73). The state is advanced by the drivers that carry it (carriesSyringePressure).
class SyringePressurePatchField : public FixedValuePatchField<scalar>
{
public:
    SyringePressurePatchField(
        const FvPatch& p,
        const SyringeState& state,
        scalar startTime)
        : FixedValuePatchField<scalar>(p, true, state.pressure(startTime), {}),
          state_(state)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    SyringeState& state() { return state_; }
    const SyringeState& state() const { return state_; }
    // the step's time and deltaT, for a driver that holds the patch itself (interFoam); a new time is a new time index
    void setClock(
        scalar t,
        scalar deltaT)
    {
        if (t != time_)
        {
            ++clockIndex_;
        }
        time_ = t;
        deltaT_ = deltaT;
    }
    // updateCoeffs (:187-228) on phi's patch values as they stand: a volumetric flux weighs them with the face's own
    // value and psi
    void advance(
        const std::vector<scalar>& phi,
        bool massFlux)
    {
        // CONTROL BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN=1: the value the patch starts from, held (every driver's)
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::vector<scalar> pb = this->value();
        scalar fluxTerm = 0;
        for (std::size_t i = 0; i < pb.size() && i < phi.size(); ++i)
        {
            fluxTerm += massFlux ? phi[i] : (pb[i]*state_.psi)*phi[i];
        }
        const scalar ps = state_.update(clockIndex_, time_, deltaT_, fluxTerm);
        this->setStoredValues(std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), ps));
    }

private:
    SyringeState state_;
    scalar time_ = -std::numeric_limits<scalar>::max();
    scalar deltaT_ = 0;
    long clockIndex_ = 0;
};

// plenumPressure's state and updateCoeffs (plenumPressureFvPatchScalarField.C:179-301), for every driver that carries it.
// timeScale 0 only (the factory refuses another): then the value is p_new itself, lerp(p_old, p_new, 1) (:296-300),
// and p's old time is not read.
struct PlenumState
{
    scalar gamma = 0, R = 0, supplyMassFlowRate = 0, supplyTotalTemperature = 0, plenumVolume = 0;
    scalar plenumDensity = 0, plenumDensityOld = 1, plenumTemperature = 0, plenumTemperatureOld = 300;
    scalar rho = 1;
    bool hasRho = false;
    scalar inletAreaRatio = 1, inletDischargeCoefficient = 1;
    long timeIndex = -1;

    // :198-276, the plenum's density, temperature and pressure for this patch's mass flow rate out of it (-gSum(rho*phi)
    // of a volumetric flux, -gSum(phi) of a mass flux), returning the plenum pressure
    scalar advance(
        long index,
        scalar dt,
        scalar massFlowRate)
    {
        if (timeIndex != index)
        {
            timeIndex = index;
            plenumDensityOld = plenumDensity;
            plenumTemperatureOld = plenumTemperature;
        }
        const scalar cv = R/(gamma - 1);
        const scalar cp = R*gamma/(gamma - 1);
        plenumDensity = plenumDensityOld + (dt/plenumVolume)*(supplyMassFlowRate - massFlowRate);
        plenumTemperature = plenumTemperatureOld
                          + (dt/(plenumDensity*cv*plenumVolume))
                          * (supplyMassFlowRate*(cp*supplyTotalTemperature - cv*plenumTemperature)
                             - massFlowRate*R*plenumTemperature);
        return plenumDensity*R*plenumTemperature;
    }
    // :278-294, a face's new value from the plenum pressure, U_b, the face's current value and its flux
    scalar faceValue(
        scalar plenumPressure,
        const vector& U,
        scalar p,
        scalar phi) const
    {
        const vector Ur{U.x/inletAreaRatio, U.y/inletAreaRatio, U.z/inletAreaRatio};
        const scalar Ue = Ur.x*Ur.x + Ur.y*Ur.y + Ur.z*Ur.z;
        const scalar r = 1.0 - (gamma - 1.0)*Ue/(2.0*gamma*R*plenumTemperature);
        const scalar a = (1.0 - r)/(r*r*inletDischargeCoefficient*inletDischargeCoefficient);
        const scalar s = 2.0/(1.0 + std::sqrt(1.0 + 4.0*a));
        const scalar t = std::pow(s, gamma/(gamma - 1.0));
        const scalar w = (phi >= 0) ? scalar(1) : scalar(0);   // pos0(phi)
        // lerp(t*plenumPressure, max(p, plenumPressure), w), (1 - w)*a + w*b (Scalar.H:326-329)
        return (scalar(1) - w)*(t*plenumPressure) + w*std::max(p, plenumPressure);
    }
};

// plenumPressure (plenumPressureFvPatchScalarField.C): a fixedValue whose dictionary constructor reads its `value` and
// gamma, R, supplyMassFlowRate, supplyTotalTemperature, plenumVolume, plenumDensity, plenumTemperature,
// inletAreaRatio, inletDischargeCoefficient (required), rho and timeScale (optional) (:63-91). Advanced by the drivers
// that carry it (carriesPlenumPressure).
class PlenumPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    PlenumPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        const PlenumState& state)
        : FixedValuePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals)),
          state_(state)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    PlenumState& state() { return state_; }
    const PlenumState& state() const { return state_; }
    // the step's time and deltaT, for a driver that holds the patch itself (interFoam); a new time is a new time index
    void setClock(
        scalar t,
        scalar deltaT)
    {
        if (t != time_)
        {
            ++clockIndex_;
        }
        time_ = t;
        deltaT_ = deltaT;
    }
    // updateCoeffs (:179-301) on phi's and U's patch values as they stand; a volumetric flux needs `rho` and a mass flux
    // must not have it, as OpenFOAM stops otherwise (:213-243)
    void advance(
        const std::vector<scalar>& phi,
        const std::vector<vector>& U,
        bool massFlux)
    {
        if (massFlux == state_.hasRho)
        {
            throw std::runtime_error("brae: plenumPressure patch '" + this->patch_.name + "': " + (massFlux
                ? std::string("The density must be not specified when using a mass flux.")
                : std::string("The density must be specified when using a volumetric flux."))
                + " (plenumPressureFvPatchScalarField.C:213-243)");
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        std::vector<scalar> pb = this->value();
        // CONTROL BRAE_CONTROL_PLENUM_RHO_ONE=1: the volumetric flux weighted by 1, not by `rho` (unit VTP)
        static const bool rhoOne = std::getenv("BRAE_CONTROL_PLENUM_RHO_ONE") != nullptr;
        const scalar rho = rhoOne ? scalar(1) : state_.rho;
        scalar sum = 0;
        for (std::size_t i = 0; i < pb.size() && i < phi.size(); ++i)
        {
            sum += massFlux ? phi[i] : rho*phi[i];
        }
        const scalar plenumPressure = state_.advance(clockIndex_, deltaT_, -sum);
        for (std::size_t i = 0; i < pb.size() && i < phi.size() && i < U.size(); ++i)
        {
            pb[i] = state_.faceValue(plenumPressure, U[i], pb[i], phi[i]);
        }
        this->setStoredValues(pb);
    }

private:
    PlenumState state_;
    scalar time_ = -std::numeric_limits<scalar>::max();
    scalar deltaT_ = 0;
    long clockIndex_ = 0;
};

// outletMachNumberPressure on p: a fixedValue (outletMachNumberPressureFvPatchScalarField.H:118) holding the file's `value`
// until the first update, whose value every update sets from the patch's mean Mach number (.C:142-242). Built only for a
// driver that makes that update (carriesOutletMachNumber), with the dictionary constructor's entries (.C:58-76)
class OutletMachNumberPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    OutletMachNumberPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        const OutletMachNumberPressureCoeffs& coeffs)
        : FixedValuePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals)),
          coeffs_(coeffs)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    const OutletMachNumberPressureCoeffs& coeffs() const { return coeffs_; }

private:
    OutletMachNumberPressureCoeffs coeffs_;
};

// supersonicFreestream on U: a mixed (supersonicFreestreamFvPatchVectorField.H:96) constructed with refValue = the file's
// `value`, refGrad 0 and valueFraction 1 (.C:76-84), not evaluated; every update sets refValue and valueFraction from p's,
// psi's and T's patch values (.C:155-285). Built only for a driver that makes that update (carriesSupersonicFreestream)
class SupersonicFreestreamPatchField : public MixedPatchField<vector>
{
public:
    SupersonicFreestreamPatchField(
        const FvPatch& p,
        bool valueUniform,
        vector valueUval,
        std::vector<vector> valueVals,
        std::vector<vector> readValue,
        const SupersonicFreestreamCoeffs& coeffs)
        : MixedPatchField<vector>(p, valueUniform, valueUval, std::move(valueVals), /*velocitySign*/ true,
                                  /*freestream*/ false, std::move(readValue)),
          coeffs_(coeffs)
    {
        this->seedValueFraction(1);
    }
    const SupersonicFreestreamCoeffs& coeffs() const { return coeffs_; }

private:
    SupersonicFreestreamCoeffs coeffs_;
};

// the time the U11 conditions sample their Function1s at (db().time().timeOutputValue()), on a pressure's patches, for a
// driver that evaluates the patch objects
template <typename PatchList>
inline void setPressureFamilyTime(
    PatchList& boundary,
    scalar t)
{
    for (auto& b : boundary)
    {
        if (auto* u = dynamic_cast<UniformTotalPressurePatchField*>(b.get()))
        {
            u->setTimeValue(t);
        }
        if (auto* r = dynamic_cast<RotatingTotalPressurePatchField*>(b.get()))
        {
            r->setTimeValue(t);
        }
    }
}

// ...and, for syringePressure and plenumPressure, the step's deltaT beside it (their updateCoeffs integrate their state
// over deltaTValue(), syringePressureFvPatchScalarField.C:199, plenumPressureFvPatchScalarField.C:194)
template <typename PatchList>
inline void setPressureFamilyClock(
    PatchList& boundary,
    scalar t,
    scalar deltaT)
{
    setPressureFamilyTime(boundary, t);
    for (auto& b : boundary)
    {
        // ...and uniformJump's table on a host-coupled pair (JumpCyclicPatchField)
        if (auto* jp = dynamic_cast<JumpCyclicPatchField*>(b.get()))
        {
            jp->setJumpTime(t);
        }
        // ...and a fan's rpm and dm in mode nonDimensional on a host-coupled pair (FanPatchField)
        if (auto* fp = dynamic_cast<FanPatchField*>(b.get()))
        {
            fp->setFanTime(t);
        }
        if (auto* sp = dynamic_cast<SyringePressurePatchField*>(b.get()))
        {
            sp->setClock(t, deltaT);
        }
        if (auto* pp = dynamic_cast<PlenumPressurePatchField*>(b.get()))
        {
            pp->setClock(t, deltaT);
        }
    }
}

// fixedProfile's profile at x (see the factory's branch): a table linear between its bracketing points with the
// weights linearInterpolationWeights::valueWeights forms, (1 - w) v_i + w v_i+1, clamped outside; a polynomial term by
// term per component
template <typename T>
inline T genericProfileValue(
    const PatchFieldData<T>& d,
    scalar x)
{
    if (d.profileIsPolynomial)
    {
        T y{};
        for (const auto& term : d.profilePolynomial)
        {
            if constexpr (std::is_same_v<T, scalar>)
            {
                y = y + term.first * std::pow(x, term.second);
            }
            else if constexpr (std::is_same_v<T, vector>)
            {
                y.x = y.x + term.first.x * std::pow(x, term.second.x);
                y.y = y.y + term.first.y * std::pow(x, term.second.y);
                y.z = y.z + term.first.z * std::pow(x, term.second.z);
            }
            else
            {
                throw std::runtime_error("brae: fixedProfile's polynomial on patch " + d.name + " is carried for "
                                         "scalar and vector fields only.");
            }
        }
        return y;
    }
    const auto& tb = d.profileTable;
    // TableBase::value (TableBase.C:270-294): the table's own outOfBounds or the spline (:69-86), read where TableBase
    // reads them (applyTableKeys), then the interpolation's weights summed as OpenFOAM does -- w0*v0, then each further
    // w*v added (Function1Ops::addProduct: fused, as the aarch64 GCC build of OpenFOAM v2412 fuses it for a scalar and
    // for each component of a vector). The defaults' path this
    // had, (1 - w)*v0 + w*v1 with w = (x - x0)/(x1 - x0), is not linearInterpolationWeights' w0 = (x1 - x)/(x1 - x0)
    const int side = tableBound(d.profileKeys.bounding, tb.front().first, tb.back().first, x, "profile");
    if (side != 0)
    {
        return side < 0 ? tb.front().second : tb.back().second;
    }
    std::vector<scalar> smp(tb.size());
    for (std::size_t i = 0; i < smp.size(); ++i)
    {
        smp[i] = tb[i].first;
    }
    int idx[4];
    scalar w[4];
    const int n = tableWeights(smp, x, d.profileKeys.spline, idx, w);
    if constexpr (std::is_same_v<T, scalar> || std::is_same_v<T, vector>)
    {
        T y = w[0] * tb[static_cast<std::size_t>(idx[0])].second;
        for (int i = 1; i < n; ++i)
        {
            Function1Ops<T>::addProduct(y, w[i], tb[static_cast<std::size_t>(idx[i])].second);
        }
        return y;
    }
    else
    {
        throw std::runtime_error("brae: fixedProfile's table on patch " + d.name + " is carried for scalar "
                                 "and vector fields only.");
    }
}

// fixedProfile: a fixedValue whose face values are profile((dir & Cf) - origin), dir normalised, at construction and
// at every updateCoeffs (fixedProfileFvPatchField.C:72-88, :129-140) -- the same values every time on a static mesh.
// The `value` entry is not read (NO_READ, :71)
template <typename T>
inline std::unique_ptr<fvPatchField<T>> makeFixedProfile(
    const FvPatch& p,
    const PatchFieldData<T>& d)
{
    const scalar magDir = std::sqrt(d.profileDirection.x * d.profileDirection.x
                                    + d.profileDirection.y * d.profileDirection.y
                                    + d.profileDirection.z * d.profileDirection.z);
    if (magDir < scalar(1e-15))
        throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with a zero `direction`, which OpenFOAM "
                                 "stops on (fixedProfileFvPatchField.C:76-81).");
    const vector dir = d.profileDirection * (scalar(1) / magDir);
    if (!d.profileIsPolynomial)
    {
        if (d.profileTable.empty())
            throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with an empty table.");
        for (std::size_t i = 1; i < d.profileTable.size(); ++i)
        {
            if (!(d.profileTable[i].first > d.profileTable[i - 1].first))
                throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with a table whose x is not "
                                         "strictly ascending, which OpenFOAM's TableBase::check stops on.");
        }
    }
    // BRAE_CONTROL_FIXED_PROFILE_FLAT=1: a gate's CONTROL, deliberately wrong -- every face takes the profile at the
    // patch's first face, the variation along the patch left out
    static const bool flat = std::getenv("BRAE_CONTROL_FIXED_PROFILE_FLAT") != nullptr;
    std::vector<T> v(static_cast<std::size_t>(p.size));
    for (label i = 0; i < p.size; ++i)
    {
        const vector& c = p.Cf[flat ? 0 : i];
        const scalar x = dir.x * c.x + dir.y * c.y + dir.z * c.z - d.profileOrigin;
        v[i] = genericProfileValue<T>(d, x);
    }
    return std::make_unique<FixedValuePatchField<T>>(p, false, T{}, v);
}

// directionMixed (directionMixedFvPatchField): refValue, refGradient and a symmTensor valueFraction, read once by the
// dictionary constructor (.C:73-87), which evaluates the value from the cells there: `value` is not read
// (transformFvPatchField.C:58-67, NO_READ). No updateCoeffs of its own moves any of them. evaluate and snGrad
// (.C:136-175), the transform diagonal sqrt|vf_kk| (.C:178-199), transformFvPatchField's coefficients over it
// (transformFvPatchField.C:93-136); it fixes a value and is not assignable (directionMixedFvPatchField.H:130, 133). A
// vector field only (the factory refuses another). The host evaluates any valueFraction; the device builder carries
// a diagonal one whose entries are 0 or 1, where every component is a fixedValue or a fixedGradient
// (deviceVectorBoundaryArrays), and refuses any other by name.
class DirectionMixedPatchField : public fvPatchField<vector>
{
public:
    DirectionMixedPatchField(
        const FvPatch& p,
        std::vector<vector> refValue,
        std::vector<vector> refGrad,
        std::vector<symmTensor> valueFraction)
        : fvPatchField<vector>(p),
          refValue_(std::move(refValue)),
          refGrad_(std::move(refGrad)),
          valueFraction_(std::move(valueFraction))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (refValue_.size() != n || refGrad_.size() != n || valueFraction_.size() != n)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (directionMixed): refValue, refGradient or valueFraction is not one "
                "value per face.");
        }
        // until the first evaluate with cells: the refValue blend over a zero cell value, which no read reaches
        // before the drivers' first evaluateBoundary
        this->value_ = refValue_;
    }

    int bcCategory() const override { return 5; }
    bool fixesValue() const override { return true; }
    bool assignable() const override { return false; }

    void evaluate(const std::vector<vector>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        pif_ = this->patchInternalField(internal);
        for (std::size_t i = 0; i < pif_.size(); ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }
    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        std::vector<vector> r(c.size());
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            r[i] = (directionMixedValue(i, c[i]) - c[i])*this->patch_.deltaCoeffs[i];
        }
        return r;
    }
    std::vector<vector> valueInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            r[i] = vector{scalar(1) - d.x, scalar(1) - d.y, scalar(1) - d.z};
        }
        return r;
    }
    std::vector<vector> valueBoundaryCoeffs() const override
    {
        const std::vector<vector> vic = valueInternalCoeffs();
        std::vector<vector> r(vic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            r[i] = vector{this->value_[i].x - vic[i].x*c.x,
                          this->value_[i].y - vic[i].y*c.y,
                          this->value_[i].z - vic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> gradientInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{-dc*d.x, -dc*d.y, -dc*d.z};
        }
        return r;
    }
    std::vector<vector> gradientBoundaryCoeffs() const override
    {
        const std::vector<vector> gic = gradientInternalCoeffs();
        std::vector<vector> r(gic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            const vector sn = (directionMixedValue(i, c) - c)*this->patch_.deltaCoeffs[i];
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }

    const std::vector<vector>& directionRefValue() const { return refValue_; }
    const std::vector<vector>& directionRefGrad() const { return refGrad_; }
    const std::vector<symmTensor>& directionValueFraction() const { return valueFraction_; }

private:
    // .C:164-172: transform(vf, refValue) + transform(I - vf, pif + refGrad/deltaCoeffs), transform(S, v) = S & v
    vector directionMixedValue(
        std::size_t i,
        const vector& c) const
    {
        const symmTensor& f = valueFraction_[i];
        const vector& R = refValue_[i];
        const scalar dc = this->patch_.deltaCoeffs[i];
        const vector g{c.x + refGrad_[i].x/dc, c.y + refGrad_[i].y/dc, c.z + refGrad_[i].z/dc};
        const scalar one = scalar(1);
        const vector a{f.xx*R.x + f.xy*R.y + f.xz*R.z,
                       f.xy*R.x + f.yy*R.y + f.yz*R.z,
                       f.xz*R.x + f.yz*R.y + f.zz*R.z};
        const vector b{(one - f.xx)*g.x + (-f.xy)*g.y + (-f.xz)*g.z,
                       (-f.xy)*g.x + (one - f.yy)*g.y + (-f.yz)*g.z,
                       (-f.xz)*g.x + (-f.yz)*g.y + (one - f.zz)*g.z};
        return a + b;
    }
    // .C:178-199: sqrt(mag(vf_kk)) per component
    vector transformDiag(std::size_t i) const
    {
        const symmTensor& f = valueFraction_[i];
        return vector{std::sqrt(std::fabs(f.xx)), std::sqrt(std::fabs(f.yy)), std::sqrt(std::fabs(f.zz))};
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    std::vector<vector> refValue_;
    std::vector<vector> refGrad_;
    std::vector<symmTensor> valueFraction_;
    std::vector<vector> pif_;
};

// fixedMean's and fixedMeanOutletInlet's update over one patch (fixedMeanFvPatchField.C:106-124,
// fixedMeanOutletInletFvPatchField.C:115-133), in OpenFOAM's order: the area-weighted mean of the cells' values, then
// the values scaled by |meanValue|/|mean| (a scalar formed first) where |meanValue| > SMALL and |mean| > 0.5 |meanValue|,
// shifted by meanValue - mean otherwise. pif and out are the patch's faces; out may be pif.
inline scalar fixedMeanMagnitude(scalar v)
{
    return std::fabs(v);
}

inline scalar fixedMeanMagnitude(const vector& v)
{
    return mag(v);
}

template <typename T>
inline void fixedMeanValues(
    const T& meanValue,
    const scalar* magSf,
    const T* pif,
    label n,
    T* out)
{
    T sumV{};
    scalar sumA = 0;
    for (label i = 0; i < n; ++i)
    {
        sumV = sumV + magSf[i]*pif[i];
        sumA += magSf[i];
    }
    const T meanValuePsi = sumV/sumA;
    // BRAE_CONTROL_FIXED_MEAN_SHIFT_ONLY=1: a gate's CONTROL, deliberately wrong -- the shift branch on every update,
    // the scale never taken
    static const bool shiftOnly = std::getenv("BRAE_CONTROL_FIXED_MEAN_SHIFT_ONLY") != nullptr;
    if (!shiftOnly && fixedMeanMagnitude(meanValue) > scalar(1.0e-15)
        && fixedMeanMagnitude(meanValuePsi) > scalar(0.5)*fixedMeanMagnitude(meanValue))
    {
        const scalar s = fixedMeanMagnitude(meanValue)/fixedMeanMagnitude(meanValuePsi);
        for (label i = 0; i < n; ++i)
        {
            out[i] = pif[i]*s;
        }
    }
    else
    {
        const T shift = meanValue - meanValuePsi;
        for (label i = 0; i < n; ++i)
        {
            out[i] = pif[i] + shift;
        }
    }
}

// fixedMean (fixedMeanFvPatchField): a fixedValue whose updateCoeffs sets the cells' values held to an area-weighted
// mean (.C:98-127). Its dictionary constructor reads `value` as fixedValue's does and the meanValue Function1 (.C:46-56);
// nothing is evaluated at construction. The update is the driver's, at its field's updateCoeffs
// (DeviceSimpleSolver::updateFixedMeanU, and for the pressure updateFixedMean); between them it is the fixedValue it
// derives from.
template <typename T>
class FixedMeanPatchField : public FixedValuePatchField<T>
{
public:
    FixedMeanPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        T meanValue,
        std::string meanUnheld)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          meanValue_(meanValue),
          meanUnheld_(std::move(meanUnheld))
    {
    }
    const T& meanValue() const { return meanValue_; }
    // empty when meanValue is a constant brae holds; else "missing" or the Function1's form, for the driver that makes
    // the update to refuse by name with its field (DeviceSimpleSolver::setGenericUpdates)
    const std::string& meanUnheld() const { return meanUnheld_; }

private:
    T meanValue_;
    std::string meanUnheld_;
};

// fixedMeanOutletInlet (fixedMeanOutletInletFvPatchField): outletInlet with a refValue the cells' values held to an
// area-weighted mean at every updateCoeffs (.C:107-136), before outletInlet's switch valueFraction = pos0(phi)
// (outletInletFvPatchField.C:113-127). Built with outletInlet's (p, iF) constructor, `value` MUST_READ, refValue = value,
// refGrad 0 and valueFraction 0 (.C:47-65): no `outletValue` is read. The update is the driver's, as fixedMean's.
template <typename T>
class FixedMeanOutletInletPatchField : public OutletInletPatchField<T>
{
public:
    FixedMeanOutletInletPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        T meanValue,
        std::string meanUnheld)
        : OutletInletPatchField<T>(p, uniform, uval, vals,
                                   uniform ? std::vector<T>(static_cast<std::size_t>(p.size), uval) : vals),
          meanValue_(meanValue),
          meanUnheld_(std::move(meanUnheld))
    {
    }
    const T& meanValue() const { return meanValue_; }
    // as FixedMeanPatchField's
    const std::string& meanUnheld() const { return meanUnheld_; }

private:
    T meanValue_;
    std::string meanUnheld_;
};

// copiedFixedValue (libreactingMultiphaseSystem, copiedFixedValueFvPatchScalarField): a scalar fixedValue whose
// updateCoeffs copies another field's patch values, operator==(lookupPatchField(sourceFieldName)) (.C:95-108). Its
// dictionary constructor reads `value` and the mandatory `sourceFieldName` (.C:46-55). The copy is the driver's, at the
// field's updateCoeffs (DeviceSimpleSolver::updateCopiedK, from nut).
class CopiedFixedValuePatchField : public FixedValuePatchField<scalar>
{
public:
    CopiedFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals,
        std::string sourceFieldName)
        : FixedValuePatchField<scalar>(p, uniform, uval, std::move(vals)),
          sourceFieldName_(std::move(sourceFieldName))
    {
    }
    const std::string& sourceFieldName() const { return sourceFieldName_; }

private:
    std::string sourceFieldName_;
};

// fixedShearStress (fixedShearStressFvPatchVectorField, libturbulenceModels): a fixedValue whose dictionary constructor
// does not read `value` (NO_READ, .C:56) and starts it at the cells' values (extrapolateInternal, .C:59); its updateCoeffs
// sets U_b = tauHat*(tauHat & (tau0*(1/(deltaCoeffs*nuEff_b)) + U_c)), tauHat = tau0/(mag(tau0) + ROOTVSMALL), nuEff_b
// the momentum transport model's nuEff(patchi) (.C:99-126). The update is the driver's, at U's updateCoeffs
// (DeviceSimpleSolver::updateFixedShearStressU); the factory builds the patch only under a GenericUpdateScope naming it.
class FixedShearStressPatchField : public FixedValuePatchField<vector>
{
public:
    FixedShearStressPatchField(
        const FvPatch& p,
        vector tau0)
        : FixedValuePatchField<vector>(p, true, vector{0, 0, 0}, std::vector<vector>()),
          tau0_(tau0)
    {
    }
    // the first evaluate with the cells is the constructor's extrapolateInternal (.C:59); from then on the stored value
    void evaluate(const std::vector<vector>& internal) override
    {
        if (!extrapolated_ && !internal.empty())
        {
            extrapolated_ = true;
            setStoredValues(this->patchInternalField(internal));
            return;
        }
        FixedValuePatchField<vector>::evaluate(internal);
    }
    bool evaluateRepeats() const override { return extrapolated_; }
    const vector& tau0() const { return tau0_; }

private:
    vector tau0_;
    bool extrapolated_ = false;
};

// fluxCorrectedVelocity (fluxCorrectedVelocityFvPatchVectorField): a zeroGradient whose evaluate then replaces the
// normal component with the flux's, U_b = U_c - n*(n & U_c) + n*phi_b/magSf, n*phi_b/(rho_b*magSf) under a mass flux
// (.C:90-121). Its coefficients and snGrad are zeroGradient's, and so is its dictionary constructor: `value` is not
// read, the patch starts at its cells' values (.C:68-78). The flux part of the evaluate is the driver's, at every
// evaluate of U (DeviceSimpleSolver::updateFluxCorrectedU); the factory builds the patch only under a GenericUpdateScope
// naming it.
class FluxCorrectedVelocityPatchField : public ZeroGradientPatchField<vector>
{
public:
    explicit FluxCorrectedVelocityPatchField(const FvPatch& p) : ZeroGradientPatchField<vector>(p) {}
    // the host's evaluate is zeroGradient's alone; the value OpenFOAM's evaluate leaves is the driver's
    bool evaluateRepeats() const override { return false; }
};

// constant/polyMesh/faceZones of the case a field file was read from: zone name -> its face labels, in the file's order
// (faceZone's faceLabels). The flip map is not kept: faceZoneAverage (pressurePIDControlInletVelocityFvPatchVectorField-
// Templates.C:34-75) does not read it. A binary file is refused by name rather than mis-tokenised.
inline std::map<std::string, std::vector<label>> readCaseFaceZones(
    const std::string& sourcePath,
    const std::string& who)
{
    const std::string timeDir = sourcePath.substr(0, sourcePath.rfind('/'));
    const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
    const std::string path = caseDir + "/constant/polyMesh/faceZones";
    {
        std::ifstream f(path);
        if (!f.good())
        {
            throw std::runtime_error(who + "the case has no " + path + " (gzip and time-directory meshes are not read).");
        }
    }
    if (foamFormat(path) == "binary")
    {
        throw std::runtime_error(who + path + " is binary; brae reads an ascii faceZones file only.");
    }
    std::map<std::string, std::vector<label>> zones;
    TokenStream ts(path);
    const label nz = ts.nextLabel();
    ts.expect("(");
    for (label z = 0; z < nz; ++z)
    {
        const std::string name = ts.next();
        ts.expect("{");
        std::vector<label> faces;
        while (ts.peek() != "}")
        {
            const std::string key = ts.next();
            if (key == "faceLabels")
            {
                ts.next();   // List<label>
                const label n = ts.nextLabel();
                ts.expect("(");
                faces.resize(static_cast<std::size_t>(n));
                for (label i = 0; i < n; ++i)
                {
                    faces[static_cast<std::size_t>(i)] = ts.nextLabel();
                }
                ts.expect(")");
                ts.expect(";");
            }
            else
            {
                while (ts.peek() != ";")
                {
                    ts.next();
                }
                ts.expect(";");
            }
        }
        ts.expect("}");
        // BRAE_RENUMBER: the zone's faces as the run numbers them
        faceLabelsToRunOrder(faces, caseDir + "/constant/polyMesh");
        zones[name] = std::move(faces);
    }
    return zones;
}

// pressurePIDControlInletVelocity (pressurePIDControlInletVelocityFvPatchVectorField): a fixedValue whose updateCoeffs
// sets the uniform inflow -nf*(QTarget + P*error + I*errorIntegral + D*errorDifferential)/A, QTarget the flow rate a
// venturi between the faceZones `upstream` and `downstream` passes at `deltaP`, QMeasured the one at the drop measured
// between them (.C:211-332). Its dictionary constructor reads `value` and the controller's entries (.C:125-150): upstream,
// downstream, deltaP, P, I, D required; shapeFactor 0, p "p", phi "phi", rho "none", error 0 and errorIntegral 0 by
// default. Q is the flux of the value read. The update is the driver's (DeviceSimpleSolver::updatePIDControlU), which
// keeps the old-time state; the factory builds the patch only under a GenericUpdateScope naming it.
class PressurePIDControlInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    struct Controls
    {
        std::string upstream;
        std::string downstream;
        scalar deltaP = 0;
        scalar shapeFactor = 0;
        std::string pName = "p";
        std::string rhoName = "none";
        scalar P = 0;
        scalar I = 0;
        scalar D = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        std::vector<label> upstreamFaces;
        std::vector<label> downstreamFaces;
    };
    PressurePIDControlInletVelocityPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        Controls c)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          c_(std::move(c))
    {
    }
    const Controls& controls() const { return c_; }
    // The controller's state between updates, for a driver that keeps it on the patch (interFoam's U hook): the
    // dictionary constructor's (.C:146-150: Q the flux of the value read, error and errorIntegral read, the old ones
    // zero, the time index the construction's) until updateCoeffs rolls and sets it (.C:228-318). `set` is false until
    // the driver has formed the constructor's Q, which needs the faces' areas.
    struct State
    {
        scalar Q = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        scalar oldQ = 0;
        scalar oldError = 0;
        scalar oldErrorIntegral = 0;
        long timeIndex = 0;
        bool set = false;
    };
    State& state() { return s_; }
    const State& state() const { return s_; }

private:
    Controls c_;
    State s_;
};

// activeBaffleVelocity and activePressureForceBaffleVelocity (activeBaffleVelocityFvPatchVectorField,
// activePressureForceBaffleVelocityFvPatchVectorField): U zero on a wall whose faces a cyclic pair shares, and an open
// fraction that updateCoeffs moves once a time index -- by the sign of the pressure force across the pair, or once the
// pair's pressure difference has passed a threshold -- splitting the faces' starting areas between the wall
// (1 - fraction) and the pair (fraction). The dictionary constructors (activeBaffleVelocity...C:86-113,
// activePressureForceBaffleVelocity...C:88-126) read p ("p"), cyclicPatch, openFraction, openingTime and
// maxOpenFractionDelta, and orientation, or minThresholdValue, forceBased and opening; never the value (NO_READ, then
// operator=(Zero)). The update and the areas are the driver's (active_baffle_velocity_cpp.cuh); the factory builds the
// patch only under a GenericUpdateScope naming it.
class ActiveBaffleVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    struct Controls
    {
        bool pressureForce = false;
        std::string pName = "p";
        std::string cyclicPatch;
        label orientation = 0;
        scalar openFraction = 0;
        scalar openingTime = 0;
        scalar maxOpenFractionDelta = 0;
        scalar minThresholdValue = 0;
        bool forceBased = false;
        bool opening = false;
    };
    ActiveBaffleVelocityPatchField(
        const FvPatch& p,
        Controls c)
        : FixedValuePatchField<vector>(p, true, vector{0, 0, 0}, {}),
          c_(std::move(c))
    {
    }
    const Controls& controls() const { return c_; }
    // the open fraction as the driver's last update left it, for a driver that writes U's patches from the patch objects
    // (interFoam's writer): unset until the first update, when the dictionary's stands
    struct State
    {
        bool set = false;
        scalar openFraction = 0;
    };
    State& state() { return s_; }
    const State& state() const { return s_; }

private:
    Controls c_;
    State s_;
};

// The conditions above whose updates a driver makes (fixedMeanOutletInlet, copiedFixedValue, fixedShearStress,
// fluxCorrectedVelocity, and rotatingPressureInletOutletVelocity's refValue): the factory builds them only while a driver
// that makes the update holds a GenericUpdateScope naming them, so a driver that does not is never handed one to hold at
// its file value. fixedMean keeps its older rule: built as a fixedValue, refused by the drivers that do not maintain it
// (frozen_bc_guard.cuh).
enum GenericUpdateCarried : unsigned
{
    carriesFixedMeanOutletInlet = 1u,
    carriesCopiedFixedValue = 2u,
    carriesFixedShearStress = 4u,
    carriesFluxCorrectedVelocity = 8u,
    // rotatingPressureInletOutletVelocity built as the pressureInletOutletVelocity it derives from, its refValue the
    // rotation's tangential velocity: a driver whose pressureInletOutletVelocity update forms the directionMixed value
    // from that refValue (deviceUpdatePressureInletOutletVelocity's directionMixed form)
    carriesRotatingPiov = 16u,
    carriesPressurePIDControl = 32u,
    // swirlFanVelocity on U: a driver that forms its jump from the named pressure's two sides and carries it in U's
    // gradients and written patch (DeviceSimpleSolver's simpleFoam and pimpleFoam; interFoam's p_rgh)
    carriesSwirlFanVelocity = 64u,
    // supersonicFreestream on U: a mixed whose refValue and valueFraction its updateCoeffs sets from p's, psi's and T's
    // patch values (supersonicFreestreamFvPatchVectorField.C:155-285), set by rhoSimpleFoam's DeviceSimpleSolver and
    // rhoCentralFoam's CUDA arm (mach_number_patch_fields.cuh)
    carriesSupersonicFreestream = 128u,
    // activeBaffleVelocity and activePressureForceBaffleVelocity on U: a driver that moves the open fraction at U's
    // first update of a time index and the areas of the wall and the pair with it (DeviceSimpleSolver's three drivers,
    // interFoam's device loop, rhoCentralFoam's CUDA arm)
    carriesActiveBaffle = 256u
};

inline unsigned& genericUpdateCarried()
{
    static unsigned carried = 0;
    return carried;
}

struct GenericUpdateScope
{
    explicit GenericUpdateScope(unsigned carried)
        : previous_(genericUpdateCarried())
    {
        genericUpdateCarried() = carried;
    }
    ~GenericUpdateScope()
    {
        genericUpdateCarried() = previous_;
    }
    GenericUpdateScope(const GenericUpdateScope&) = delete;
    GenericUpdateScope& operator=(const GenericUpdateScope&) = delete;

private:
    unsigned previous_;
};

// The wall functions whose update lives in a turbulence closure: kLowReWallFunction sets k's wall value where kEqn is
// constructed, atmEpsilonWallFunction and atmOmegaWallFunction set the wall cells' epsilon (omega) and G over y + z0, and
// nutTabulatedWallFunction's nut comes from a table in constant/ that the driver reads. carriesNutkRough is read by the
// legacy drivers' wall-nut selector (selectNutWall) rather than the factory: the factory builds nutkRoughWallFunction for
// every driver, and those whose closures do not carry its history refuse it there.
// The factory builds them only while a driver whose closure makes that update holds a WallFunctionScope naming them; every
// other driver is refused by name at the read, rather than handed a fixedValue held at its file value or the smooth wall's
// epsilon (omega) under the atmospheric name.
enum WallFunctionCarried : unsigned
{
    carriesKLowRe = 1u,
    carriesAtmEpsilonOmega = 2u,
    carriesNutTabulated = 4u,
    carriesNutkRough = 8u,
    // the thermal conditions on alphat whose updateCoeffs runs at alphat_.correctBoundaryConditions() in correctNut
    // (alphat_wall_function.cuh): built as fixedValue patches whose value the closure sets
    carriesAlphatJayatilleke = 16u,
    carriesConvectiveHeatTransfer = 32u,
    // a sublayer blender other than the condition's own default on nutkWallFunction, nutUWallFunction, epsilonWallFunction
    // or omegaWallFunction (wallFunctionBlenders): carried by the closures that blend per face (makePatchField)
    carriesWallBlending = 64u
};

// The types above, by name, for `brae capabilities` and `brae check`: built only where a WallFunctionScope names them, which
// the three drivers DeviceSimpleSolver runs (simpleFoam, pimpleFoam, rhoSimpleFoam) open
inline bool isDeviceSimpleWallFunction(const std::string& t)
{
    return t == "kLowReWallFunction" || t == "atmEpsilonWallFunction" || t == "atmOmegaWallFunction"
        || t == "nutTabulatedWallFunction";
}

inline unsigned& wallFunctionCarried()
{
    static unsigned carried = 0;
    return carried;
}

struct WallFunctionScope
{
    explicit WallFunctionScope(unsigned carried)
        : previous_(wallFunctionCarried())
    {
        wallFunctionCarried() = carried;
    }
    ~WallFunctionScope()
    {
        wallFunctionCarried() = previous_;
    }
    WallFunctionScope(const WallFunctionScope&) = delete;
    WallFunctionScope& operator=(const WallFunctionScope&) = delete;

private:
    unsigned previous_;
};

template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchFieldImpl(const FvPatch& p, const PatchFieldData<T>& d);

// Every patch-field type makePatchFieldImpl has a branch for, and the one list of them: the factory refuses any other type
// before its chain, so this list is what the compiled factory takes, and `brae capabilities` / `brae check` print and consult
// it rather than a list of their own. tests/brae_patch_types_vs_factory.py holds the two equal (a branch whose name is missing
// here, or a name here with no branch, is a FAIL). A branch may still refuse a listed type on its entries -- totalPressure with
// psi, pressureInletOutletVelocity with tangentialVelocity, a non-constant Function1 -- or always
// (patchFieldTypesAlwaysRefused): those refusals stay in the branch, where `brae check --setup` reaches them.
// exprFixedValue and exprMixed are built only in a process whose driver evaluates their expressions at every update
// (setupExprBCs, expr_bc_setup.cuh): gpuSimpleFoam, gpuPimpleFoam and gpuRhoSimpleFoam set this before they read their
// fields. Anywhere else the patch would hold its file value for the run, so the factory refuses the type by name there.
inline bool& patchExpressionsEvaluated()
{
    static bool evaluated = false;
    return evaluated;
}

// CONTROL BRAE_CONTROL_FREESTREAM_SEED_HALF=1: freestreamVelocity's and freestreamPressure's valueFraction 0.5 until their
// first update, as MixedPatchField seeds it, in place of the dictionary constructors' 1 and 0 (the factory below); interFoam's
// seedFreestreamValueFraction and rhoCentralFoam's device seed take it too. The fail-proof of the freestream restart rows
inline bool freestreamSeedHalf()
{
    static const bool half = std::getenv("BRAE_CONTROL_FREESTREAM_SEED_HALF") != nullptr;
    if (half)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FREESTREAM_SEED_HALF): freestreamVelocity and freestreamPressure "
                                 "start from valueFraction 0.5\n");
        }
    }
    return half;
}

// The fields whose freestream patches' `freestreamBC` timeVaryingMappedFixedValue a driver re-evaluates at every update of the
// field when its boundaryData holds more than one time (OpenFOAM evaluates the sub-condition at every updateCoeffs,
// freestreamFvPatchField.C:178-182, and MappedFile::value interpolates the table in the run's time, MappedFile.C:655-757).
// A driver that does names them before it reads the field; anywhere else such a table is refused by name, since the
// refValue would hold its value at the start for the run.
inline std::vector<std::string>& freestreamBCTableFields()
{
    static std::vector<std::string> fields;
    return fields;
}

// The volScalarFields the running solver registers, for the conditions that look a density up by name and take a constant
// where the database has none (flowRateInletVelocityFvPatchVectorField.C:215-233, flowRateOutletVelocity...C:199-217).
// Each driver names them before it reads U: what OpenFOAM v2412's own solver held at every update of U's patches on the
// row fixtures (MEASURED locally, a codedFixedValue printing db().sortedNames("volScalarField"); each driver cites its
// list). Empty: the driver has not said, and a name other than `rho` or `none` is refused.
inline std::vector<std::string>& registeredScalarFields()
{
    static std::vector<std::string> names;
    return names;
}

// ...and the registered ones besides `rho` a driver hands these conditions' update as the density they name, its patch
// values at each update as OpenFOAM's registry holds them there (rhoSimpleFoam's thermo:rho under heRhoThermo,
// DeviceSimpleSolver::thermoRhoBoundary). Empty: only `rho`.
inline std::vector<std::string>& carriedDensityFields()
{
    static std::vector<std::string> names;
    return names;
}

// What a mass rate divides by: a positive constant, or the registered field whose patch values the driver hands it
struct FlowRateDensity
{
    scalar      constant = 0;
    std::string field = "rho";
};

// flowRateInletVelocity's and flowRateOutletVelocity's density under a mass rate: the registered volScalarField `rho` names
// (.C:215-221 and :199-205), or where the database has none the constant rhoInlet|rhoOutlet (.C:223-233 and :207-217).
// The constant, positive, where the name is one no solver field carries; else the field: the solver's registered `rho`
// (the driver's density, as before; also for `none`, the volumetric branch, .C:208 and :192, which reads none), or one the
// driver carries (carriedDensityFields). A constant c scales every sum the update forms (gSum(rho*magSf) = c gSum(magSf),
// gSum(rho*magSf*nUp) = c gSum(magSf*nUp), and the clip c E > 0.5 F is E > 0.5 F/c), so the caller builds the
// volumetric update at the rate F/c.
// A name brae cannot tell is unregistered is refused, never taken as the constant: the solver's own (the driver's list),
// a field the case's time directory holds, an old-time or previous-iteration copy (`_0`, `PrevIter`), a model-scoped or
// temporary field (`:` or `(`), and the transported fields of every turbulence and thermo model (a model the fixture
// did not run registers its own). MEASURED (local OpenFOAM v2412, tests/bc_rows/rows_vfuv.py): `rho rhoInf` with the
// constant against the default's registered rho on rhoSimpleFoam, interFoam and rhoCentralFoam. CONTROL
// BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO=1: such a name (a constant's or a carried field's) read as the default `rho`,
// which is the constant itself where the solver registers no rho (simpleFoam, pimpleFoam); CONTROL
// BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE=1: a constant's name read as `none`, the mass rate taken as a volumetric one.
inline FlowRateDensity flowRateDensity(
    const FvPatch& p,
    const PatchFieldData<vector>& d,
    scalar constant,
    const char* constantKey)
{
    FlowRateDensity out;
    if (!d.flowRateIsMass || d.flowRateRhoName.empty() || d.flowRateRhoName == "rho" || d.flowRateRhoName == "none")
    {
        return out;
    }
    const std::string& name = d.flowRateRhoName;
    const std::string who = "brae: " + d.type + " on patch " + p.name + " names `rho " + name + "`";
    static const bool asRho = std::getenv("BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO") != nullptr;
    const std::vector<std::string>& carried = carriedDensityFields();
    if (std::find(carried.begin(), carried.end(), name) != carried.end())
    {
        if (asRho)
        {
            std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO): %s on patch %s reads `rho %s` as "
                         "the default `rho`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
            return out;
        }
        out.field = name;
        return out;
    }
    const std::vector<std::string>& reg = registeredScalarFields();
    if (reg.empty())
    {
        throw std::runtime_error(who + "; this driver does not say which fields it registers, and OpenFOAM divides the "
                                 "mass rate by that field's patch values where the database holds one.");
    }
    static const std::vector<std::string> modelFields = {
        "p", "p_rgh", "T", "e", "h", "he", "k", "epsilon", "omega", "nut", "nuTilda", "nu", "kl", "kt", "ReThetat",
        "gammaInt", "v2", "f", "alphat", "mut", "rho", "psi", "mu", "alpha", "kappa", "Cp", "Cv", "gh", "c", "muEff",
        "rPsi", "rhoE", "nu1", "nu2", "nuSgs", "delta", "y", "yPlus", "G", "R"};
    bool known = std::find(reg.begin(), reg.end(), name) != reg.end()
              || std::find(modelFields.begin(), modelFields.end(), name) != modelFields.end()
              || name.find(':') != std::string::npos
              || name.find('(') != std::string::npos
              || (name.size() > 2 && name.compare(name.size() - 2, 2, "_0") == 0)
              || name.find("PrevIter") != std::string::npos
              || name.rfind("alpha.", 0) == 0;
    if (!known && !d.sourcePath.empty())
    {
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::path(d.sourcePath).parent_path();
        known = std::filesystem::exists(dir / name, ec) || std::filesystem::exists(dir / (name + ".gz"), ec);
    }
    if (known)
    {
        throw std::runtime_error(who + ", a field this solver registers or may register; OpenFOAM divides the mass rate "
                                 "by that field's patch values (flowRateInletVelocityFvPatchVectorField.C:215-221, "
                                 "flowRateOutletVelocityFvPatchVectorField.C:199-205), and brae hands this condition "
                                 "the solver's `rho` and the fields the driver carries only (carriedDensityFields).");
    }
    if (!(constant > 0))
    {
        throw std::runtime_error(who + ", which this solver does not register, and gives no positive " + constantKey
                                 + ": OpenFOAM stops at the first update (\"Did not find registered density field " + name
                                 + " and no constant density '" + constantKey + "' specified\", flowRateInletVelocity"
                                 "FvPatchVectorField.C:225-231, flowRateOutletVelocityFvPatchVectorField.C:209-215), or "
                                 "divides by zero at 0.");
    }
    if (asRho)
    {
        std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO): %s on patch %s reads `rho %s` as the "
                     "default `rho`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
        return out;
    }
    static const bool asNone = std::getenv("BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE") != nullptr;
    if (asNone)
    {
        std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE): %s on patch %s reads `rho %s` as "
                     "`none`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
        out.constant = 1;
        return out;
    }
    out.constant = constant;
    return out;
}

// ...and every one it built, by the field file it was read from and its patch: setupExprBCs refuses any it does not
// evaluate (a field it does not carry, or a file it cannot read the expressions from)
inline std::vector<std::pair<std::string, std::string>>& builtExprPatches()
{
    static std::vector<std::pair<std::string, std::string>> built;
    return built;
}

inline const std::vector<std::string>& patchFieldTypeNames()
{
    static const std::vector<std::string> names = {
        "acousticWaveTransmissive", "advective", "alphatJayatillekeWallFunction", "alphatWallFunction", "atmBoundaryLayerInletEpsilon", "atmBoundaryLayerInletK",
        "atmBoundaryLayerInletOmega", "atmBoundaryLayerInletVelocity", "atmNutkWallFunction", "calculated", "cellMotion",
        "codedFixedValue", "codedMixed", "exprFixedValue", "exprMixed", "compressible::alphatJayatillekeWallFunction", "compressible::alphatWallFunction",
        "convectiveHeatTransfer",
        "compressible::externalWallHeatFluxTemperature", "constantAlphaContactAngle", "cyclic", "cyclicACMI", "cyclicAMI",
        "cyclicPeriodicAMI", "cyclicSlip", "empty", "extrapolatedCalculated", "epsilonWallFunction", "externalWallHeatFluxTemperature", "fan", "fanPressure", "fixedEnergy", "freeSurfacePressure", "freeSurfaceVelocity",
        "fixedFluxPressure", "fixedGradient", "fixedMean", "fixedValue", "flowRateInletVelocity", "freestream",
        "freestreamPressure", "freestreamVelocity", "gradientEnergy", "inletOutlet", "kqRWallFunction", "mapped", "mixed", "mixedEnergy",
        "movingWallVelocity", "noSlip", "nutkRoughWallFunction", "nutkWallFunction", "nutLowReWallFunction",
        "nutUBlendedWallFunction", "nutUSpaldingWallFunction", "nutUWallFunction", "omegaWallFunction", "outletInlet",
        "outletPhaseMeanVelocity", "permeableAlphaPressureInletOutletVelocity", "porousBafflePressure",
        "pressureInletOutletVelocity", "prghPermeableAlphaTotalPressure", "rotatingWallVelocity", "slip",
        "surfaceNormalFixedValue", "symmetry", "symmetryPlane", "timeVaryingMappedFixedValue", "totalPressure",
        "turbulentDFSEMInlet", "turbulentDigitalFilterInlet", "turbulentInlet", "turbulentIntensityKineticEnergyInlet", "turbulentMixingLengthDissipationRateInlet",
        "turbulentMixingLengthFrequencyInlet", "uniformFixedValue", "uniformNormalFixedValue", "uniformTotalPressure",
        "variableHeightFlowRate", "variableHeightFlowRateInletVelocity", "wedge", "zeroGradient", "nonuniformTransformCyclic",
        // the generic family (U14): the first four reach the factory under their own name only in a form brae does not
        // evaluate (their constant forms arrive as their base classes, foam_field_reader.cuh finishGenericEntry)
        "uniformFixedGradient", "uniformInletOutlet", "uniformMixed", "scaledFixedValue", "fixedProfile",
        // the low-Re k wall value and the atmospheric epsilon and omega wall functions (unit WF2)
        "kLowReWallFunction", "atmEpsilonWallFunction", "atmOmegaWallFunction",
        // the pressure-driven velocity inlets (PressureFluxVelocityPatchField)
        "pressureInletVelocity", "pressureInletUniformVelocity", "pressureDirectedInletVelocity",
        "pressureDirectedInletOutletVelocity", "pressureNormalInletOutletVelocity",
        // the geometric velocity inlets (GeometricInletVelocityPatchField)
        "swirlInletVelocity", "cylindricalInletVelocity", "swirlFlowRateInletVelocity",
        // the flow-rate outlets (ScaledProfileVelocityPatchField)
        "flowRateOutletVelocity", "matchedFlowRateOutletVelocity",
        // the wall velocities of unit U12 (half B)
        "translatingWallVelocity", "partialSlip", "fixedNormalSlip", "rotatingPressureInletOutletVelocity",
        "fixedNormalInletOutletVelocity",
        "pressureInletOutletParSlipVelocity",
        // the velocity conditions whose update a driver makes, built only under a GenericUpdateScope naming them
        "fixedShearStress", "fluxCorrectedVelocity", "pressurePIDControlInletVelocity",
        // the generic family of unit gen3: the factory builds the second and third only under a GenericUpdateScope
        "fixedMeanOutletInlet", "copiedFixedValue", "directionMixed",
        // the pressure family (U11)
        "fixedFluxExtrapolatedPressure", "uniformDensityHydrostaticPressure", "rotatingTotalPressure", "plenumPressure",
        "syringePressure",
        // zeroGradient with a boundaryManipulate setValues (FixedInternalValuePatchField)
        "fixedInternalValue",
        // the velocity-based rough and atmospheric wall nuts (NutWallLawPatchField), and the tabulated one, refused by name
        "nutURoughWallFunction", "atmNutWallFunction", "atmNutUWallFunction", "nutTabulatedWallFunction",
        // the jump cyclics of unit U03 beside fan and porousBafflePressure (JumpCyclicSpec), and the two over a cyclicAMI pair
        "fixedJump", "uniformJump", "fixedJumpAMI", "uniformJumpAMI",
        // swirlFanVelocity, a vector fixedJump on U whose jump DeviceSimpleSolver and interFoam form (SwirlFanSpec)
        "swirlFanVelocity",
        // the opening baffles' wall velocity, built only under a GenericUpdateScope naming them (ActiveBaffleVelocityPatchField)
        "activeBaffleVelocity", "activePressureForceBaffleVelocity",
        // the mapped family beside `mapped` (unit U04), on U
        "mappedField", "mappedFlowRate", "outletMappedUniformInlet",
        // the thermal conditions on T (unit U09), built only where a driver recomputes them (thermalPatchesCarried);
        // externalWallHeatFluxTemperature is listed above
        "wallHeatTransfer", "lumpedMassWallTemperature", "totalFlowRateAdvectiveDiffusive", "inletOutletTotalTemperature",
        "fixedIncidentRadiation",
        "totalTemperature",
        // the P1 radiation model's conditions on G, built only while the model reads G (radiationPatchesCarried)
        "MarshakRadiation", "MarshakRadiationFixedTemperature",
        // rhoCentralFoam's own temperature jump (its BCs, librhoCentralFoam), here for rhoSimpleFoam; rhoCentralFoam builds
        // its own (rhoCentralCreateFields_cpp.cu)
        "smoluchowskiJumpT",
        // ...and its velocity slip on U, here for rhoSimpleFoam (MaxwellSlipScope); rhoCentralFoam builds its own
        "maxwellSlipU",
        // ...and the coupled ones (unit TBAF), built only under rhoSimpleFoam's default path and rhoCentralFoam's CUDA arm
        // on T (thermalCouplingCarried), and fixedRho on rhoSimpleFoam's rho (fixedRhoCarried); refused elsewhere with
        // thermalRefusal's reason
        "compressible::thermalBaffle1D<hConstSolidThermoPhysics>", "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>",
        "compressible::turbulentTemperatureCoupledBaffleMixed", "compressible::turbulentTemperatureRadCoupledMixed",
        "humidityTemperatureCoupledMixed", "fixedRho",
        // ...and the Mach-number pair, built only for rhoSimpleFoam's and rhoCentralFoam's drivers (carriesOutletMachNumber,
        // carriesSupersonicFreestream; mach_number_patch_fields.cuh), refused elsewhere with thermalRefusal's reason
        "outletMachNumberPressure", "supersonicFreestream",
        // ...and its other members (unit MAP2): the mixed pair, the two internal-value types and mappedVelocityFlux on U,
        // the heat-addition inlet on T
        "mappedMixed", "mappedMixedField", "mappedFixedInternalValue", "mappedFixedPushedInternalValue",
        "mappedVelocityFlux", "outletMappedUniformInletHeatAddition",
        // interFoam's multiphase conditions of unit U10
        "prghPressure", "prghTotalPressure", "alphaFixedPressure", "phaseHydrostaticPressure", "interstitialInletVelocity",
        "dynamicAlphaContactAngle", "timeVaryingAlphaContactAngle",
    };
    return names;
}

// Listed types whose branch always refuses (the type is named so its refusal can say why, not to run it)
inline const std::vector<std::string>& patchFieldTypesAlwaysRefused()
{
    static const std::vector<std::string> names = {"compressible::externalWallHeatFluxTemperature",
                                                   "freeSurfacePressure", "freeSurfaceVelocity"};
    return names;
}

inline bool isPatchFieldTypeName(const std::string& t)
{
    const std::vector<std::string>& n = patchFieldTypeNames();
    return std::find(n.begin(), n.end(), t) != n.end();
}

// Every patch field leaves here carrying the wall-function coefficients its own entry wrote (or
// OpenFOAM's defaults), whatever its type: only the wall treatments read them, and they read them from
// the field they belong to.
// ScaledProfileVelocityPatchField from a patch's data: the read value (OpenFOAM evaluates from the cells at construction
// without one -- flowRateOutletVelocityFvPatchVectorField.C:88-91, matchedFlowRateOutletVelocity...C:73-76,
// flowRateInletVelocity...C:94-97 -- which brae does not) and a constant rate (the outlet's and the extrapolated inlet's
// Function1 of time is evaluated at every updateCoeffs; brae holds a constant only)
inline std::unique_ptr<fvPatchField<vector>> makeScaledProfileVelocity(
    const FvPatch& p,
    const PatchFieldData<vector>& d,
    ScaledProfileKind kind,
    bool mass,
    scalar rhoFallback,
    scalar rateOverDensity = 1,
    const std::string& densityField = "rho")
{
    const std::string who = "brae: " + d.type + (kind == ScaledProfileKind::InletExtrapolated
                                                 ? std::string(" with extrapolateProfile") : std::string())
                          + " on patch " + p.name;
    if (!d.hasValue)
    {
        throw std::runtime_error(who + " gives no `value`; OpenFOAM then evaluates it from the cells at construction, "
                                 "which brae does not. Give the patch a value.");
    }
    std::vector<vector> readValue = d.valueUniform
                                  ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                  : d.values;
    if (readValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its value has " + std::to_string(readValue.size()) + " entries for "
                                 + std::to_string(p.size) + " faces.");
    }
    scalar rate = 0;
    if (kind != ScaledProfileKind::MatchedOutlet)
    {
        const Function1& f = d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1;
        if (!f.isConstant())
        {
            throw std::runtime_error(who + " gives its rate as a " + std::string(f.typeName()) + "; brae takes a "
                                     "constant rate here, where OpenFOAM evaluates the Function1 at every update.");
        }
        // a mass rate over a constant density (flowRateDensity): the volumetric update at the rate F/c
        rate = f.value(0) / rateOverDensity;
    }
    if (p.nf.size() != static_cast<std::size_t>(p.size) || p.magSf.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": the patch carries no face normals or areas.");
    }
    auto sp = std::make_unique<ScaledProfileVelocityPatchField>(p, kind, rate, mass, rhoFallback, d.inletPatchName,
                                                                std::move(readValue));
    sp->setDensityField(densityField);
    return sp;
}

// THE SUBLAYER BLENDER of one patch dictionary (wallFunctionBlenders.C:58-83). Every class derived from the four that read
// it reads `blending` and `n` in its base constructor: a word that is none of the five is refused there
// (Enum::getOrDefault, FatalIOError) and so is an `n` below zero (getCheckOrDefault with scalarMinMax::ge(0)), whether
// the class then uses them or not. Only nutkWallFunction, nutUWallFunction, epsilonWallFunction and omegaWallFunction use
// them (their calcNut / calculate); the derived atmospheric and rough classes override that and never do, so there the
// entries are checked and dropped, as OpenFOAM drops them. On the four, a blender other than the condition's default is
// run only by a driver whose closures blend per face (WallFunctionScope naming carriesWallBlending) and refused by name
// everywhere else. CONTROL BRAE_CONTROL_WALL_BLENDING_DEFAULT=1: every condition that names a blender other than its
// default runs its default; =<blender> (one of the five words): it runs that blender, with the default n, instead. The
// second form is for nutkWallFunction's and nutUWallFunction's `max`, which IS their stepwise default (yPlusLam is where
// nutVis and nutLog cross), so only another blender can tell a run that dropped it. Deliberately wrong
template <typename T>
WallBlender resolveWallBlender(const PatchFieldData<T>& d)
{
    const bool derived = d.type == "nutkRoughWallFunction" || d.type == "atmNutkWallFunction"
                      || d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction"
                      || d.type == "atmEpsilonWallFunction" || d.type == "atmOmegaWallFunction";
    const bool reads = readsWallBlender(d.type);
    if (!reads && !derived)
    {
        return WallBlender{};
    }
    const std::string who = "brae: boundaryField/" + d.name + " (" + d.type + ")";
    const int named = d.wfBlending.empty() ? -2 : wallBlendOf(d.wfBlending);
    if (named == -1)
    {
        throw std::runtime_error(who + " sets `blending " + d.wfBlending + "`, which is none of stepwise, max, binomial, "
                                 "exponential and tanh; OpenFOAM refuses it (wallFunctionBlenders.C:35-46, 68-74).");
    }
    if (d.hasWfBlendN && !(d.wfBlendN >= scalar(0)))
    {
        throw std::runtime_error(who + " sets `n " + std::to_string(d.wfBlendN) + "`; OpenFOAM requires n >= 0 "
                                 "(wallFunctionBlenders.C:75-81).");
    }
    if (!reads)
    {
        return WallBlender{};
    }
    const WallBlender def = defaultWallBlender(d.type);
    WallBlender b;
    b.kind = (named >= 0) ? named : def.kind;
    b.n = d.hasWfBlendN ? d.wfBlendN : def.n;
    static const char* const asDefault = std::getenv("BRAE_CONTROL_WALL_BLENDING_DEFAULT");
    const bool other = b.kind != def.kind || (b.kind == static_cast<int>(WallBlend::Binomial) && b.n != def.n);
    if (other && asDefault)
    {
        const int instead = wallBlendOf(asDefault);
        WallBlender c = def;
        if (instead >= 0)
        {
            c.kind = instead;
        }
        static bool said = false;
        if (!said)
        {
            std::printf("  *** CONTROL MODE: every wall function that names a blender runs %s instead. This run is "
                        "deliberately wrong. ***\n",
                        instead >= 0 ? wallBlendName(instead) : "its own default");
            said = true;
        }
        return c;
    }
    if (other && !(wallFunctionCarried() & carriesWallBlending))
    {
        throw std::runtime_error(who + " sets `blending " + std::string(wallBlendName(b.kind))
                                 + (b.kind == static_cast<int>(WallBlend::Binomial) ? "` with n " + std::to_string(b.n)
                                                                                     : std::string("`"))
                                 + "; this driver's closures run the condition's default only ("
                                 + wallBlendName(def.kind) + "), which through the buffer layer is another nut, epsilon "
                                 "or omega (wallFunctionBlenders.H). Refused rather than run the default.");
    }
    return b;
}

// freestream with a `freestreamBC` sub-dictionary and no freestreamValue (freestreamFvPatchField.C:73-82). OpenFOAM requires
// the patch's own `value` here (:81, readValueEntry MUST_READ) and builds the sub-condition with fvPatchField::New, any type
// its dictionary names. brae builds it with this factory and takes its evaluated values as the refValue, for the
// sub-conditions whose evaluate it forms here:
//  * fixedValue: evaluate() leaves its value as read (fixedValueFvPatchField.H: no updateCoeffs of its own);
//  * timeVaryingMappedFixedValue: MappedFile::value at the update's time (timeVaryingMappedFixedValueFvPatchField.C:
//    171-190), its boundaryData mapped once and held where it has one time (MappedFile.C:685-690), or a table the driver
//    interpolates at every update (freestreamBCTableFields).
// Any other sub-condition is refused by name: evaluating it needs the driver to run its updateCoeffs inside freestream's.
// CONTROL BRAE_CONTROL_FREESTREAM_BC_OUTER_VALUE=1: the refValue is the patch's own `value`, the sub-condition read and
// not evaluated (the fail-proof of tests/bc_rows/rows_vfuv.py's freestream-freestreamBC rows)
template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchField(const FvPatch& p, const PatchFieldData<T>& d);

template <typename T>
std::unique_ptr<fvPatchField<T>> makeFreestreamBC(
    const FvPatch& p,
    const PatchFieldData<T>& d)
{
    const std::string who = "brae: patch '" + p.name + "' is `freestream` with its free-stream value from a `freestreamBC` "
                            "sub-dictionary";
    if (!d.freestreamBC)
    {
        throw std::runtime_error(who + ", which brae cannot read (" + d.freestreamBCError + "); OpenFOAM builds the "
                                 "condition from it (freestreamFvPatchField.C:76-77).");
    }
    const PatchFieldData<T>& sd = *d.freestreamBC;
    if (!d.hasValue)
    {
        throw std::runtime_error(who + " and no `value`, which OpenFOAM then requires (freestreamFvPatchField.C:79-81, "
                                 "MUST_READ).");
    }
    std::vector<T> readValue;
    if (d.valueUniform)
    {
        readValue.assign(static_cast<std::size_t>(p.size), d.uniformValue);
    }
    else
    {
        readValue = d.values;
    }
    if (readValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its `value` holds " + std::to_string(readValue.size()) + " values for "
                                 + std::to_string(p.size) + " faces.");
    }
    if (sd.type != "fixedValue" && sd.type != "timeVaryingMappedFixedValue")
    {
        throw std::runtime_error(who + " naming `" + sd.type + "`. brae evaluates a fixedValue or a "
                                 "timeVaryingMappedFixedValue there; OpenFOAM runs any condition's updateCoeffs inside "
                                 "freestream's (freestreamFvPatchField.C:178-182), which brae does not for this one.");
    }
    std::shared_ptr<fvPatchField<T>> sub(makePatchField<T>(p, sd).release());
    // freestream's updateCoeffs evaluates the sub-condition before it takes its values (:178-181): a fixedValue's are
    // its entry's, a timeVaryingMappedFixedValue's the mapping (its dictionary `value` stands only until then). The
    // factory constructs neither evaluated, so its value() is still zero here: taken unevaluated, the refValue was 0 on
    // every face (Arrhenius 6838874, the U arms refused for a patch velocity of zero, k and T far from OpenFOAM)
    sub->evaluate(std::vector<T>());
    std::vector<T> refValue;
    if (const auto* tv = dynamic_cast<const TimeVaryingMappedPatchField<T>*>(sub.get()))
    {
        if (tv->hasTimeTable())
        {
            const std::size_t slash = d.sourcePath.rfind('/');
            const std::string field = slash == std::string::npos ? d.sourcePath : d.sourcePath.substr(slash + 1);
            bool claimed = false;
            for (const std::string& f : freestreamBCTableFields())
            {
                claimed = claimed || f == field;
            }
            if (!claimed)
            {
                throw std::runtime_error(who + " naming a timeVaryingMappedFixedValue with a boundaryData time table, "
                                         "which OpenFOAM interpolates in the run's time at every update "
                                         "(freestreamFvPatchField.C:178-182, MappedFile.C:655-757). This driver does "
                                         "not re-evaluate it on " + field + "; refusing rather than hold its value at "
                                         "the start.");
            }
        }
        // the start's mapped values (the table's at the start time): what the first update's evaluate gives where the
        // driver does not re-evaluate it, and its seed where it does
        refValue = tv->mappedValues();
    }
    else
    {
        refValue = sub->value();
    }
    if (refValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its `" + sd.type + "` gives " + std::to_string(refValue.size())
                                 + " values for " + std::to_string(p.size) + " faces.");
    }
    static const bool outerValue = std::getenv("BRAE_CONTROL_FREESTREAM_BC_OUTER_VALUE") != nullptr;
    if (outerValue)
    {
        static bool said = false;
        if (!said)
        {
            std::printf("  *** CONTROL MODE: freestream's freestreamBC is not evaluated, the patch's value stands as the "
                        "free stream. This run is deliberately wrong. ***\n");
            said = true;
        }
        refValue = readValue;
    }
    return std::make_unique<FreestreamBCPatchField<T>>(p, std::move(sub), std::move(refValue), std::move(readValue),
                                                      !outerValue);
}

template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchField(const FvPatch& p, const PatchFieldData<T>& d)
{
    std::unique_ptr<fvPatchField<T>> f = makePatchFieldImpl<T>(p, d);
    if (f)
    {
        // ...and the patch's own `lowReCorrection`, 0 or 1 rather than -1: the reader HAS the patch
        // dictionary here, so the flag is always known at this point. -1 is for the drivers that
        // never consult it -- see WallFunctionCoeffs::lowRe.
        WallFunctionCoeffs wc{d.wfCmu, d.wfKappa, d.wfE, d.wfBeta1, static_cast<signed char>(d.epsLowRe ? 1 : 0)};
        // CONTROL BRAE_CONTROL_WALL_LOWRE_OFF=1: every patch's lowReCorrection off, the log-layer epsilon and the wall
        // production on every face whatever the case says (epsilonWallFunctionFvPatchScalarField.C:242, :338).
        // Deliberately wrong
        static const bool lowReOff = std::getenv("BRAE_CONTROL_WALL_LOWRE_OFF") != nullptr;
        if (lowReOff && d.epsLowRe)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: every wall function's lowReCorrection is off. This run is deliberately "
                            "wrong. ***\n");
                said = true;
            }
            wc.lowRe = 0;
        }
        const WallBlender b = resolveWallBlender(d);
        wc.blend = b.kind;
        wc.blendN = b.n;
        f->setWallCoeffs(wc);
        // ...AND THE FLUX NAME ONLY FOR A CLASS THAT READS ONE. `fixedFluxPressure` has NO `phiName_`
        // member at all in v2412: its dictionary constructor reads the gradient and value entries and
        // nothing else (fixedFluxPressureFvPatchScalarField.C -- `readGradientEntry` / `readValueEntry`,
        // and there is no `phiName` anywhere in its .H or .C). So a `phi <name>;` beside it is DEAD TEXT
        // that OpenFOAM silently ignores, and three shipped tutorials write exactly that --
        // laminar/damBreakWithObstacle, laminar/oscillatingBox and RAS/motorBike all carry
        // `phi phiAbs;` on a fixedFluxPressure patch.
        // brae recorded it for EVERY patch field and then resolved it for every patch, so
        // `namedPatchFlux` refused those cases by name over an entry OpenFOAM never reads. That is
        // brae refusing a case OpenFOAM runs, which is the mirror image of a silent substitution and
        // just as wrong.
        // fixedFluxExtrapolatedPressure is the same class with the same entries (its .C reads nothing of its own)
        if (d.type != "fixedFluxPressure" && d.type != "fixedFluxExtrapolatedPressure") f->setFluxName(d.phiName);
    }
    return f;
}

// The factory's refusal of a type outside patchFieldTypeNames. The mapped family's members U04 refused here are in the list
// now (unit MAP2): a driver that does not update them refuses them by name at its read site (refuseFrozenPerStepBC)
inline std::string unsupportedPatchTypeMessage(
    const std::string& patchName,
    const std::string& type)
{
    return "brae: unsupported BC type '" + type + "' on patch " + patchName;
}

template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchFieldImpl(const FvPatch& p, const PatchFieldData<T>& d)
{
    // patchFieldTypeNames is the list of the branches below: a type outside it is refused here, with the message the end of the
    // chain gives (and gave alone before the list existed)
    if (!isPatchFieldTypeName(d.type)) throw std::runtime_error(unsupportedPatchTypeMessage(p.name, d.type));
    // THE ENERGY BOUNDARY FAMILY -- fixedEnergy, gradientEnergy, mixedEnergy -- handled by the three
    // branches they derive from. This is NOT a substitution. OpenFOAM's energy patch fields ARE their
    // base classes as far as the matrix is concerned:
    //     fixedEnergyFvPatchScalarField    : public fixedValueFvPatchScalarField
    //     gradientEnergyFvPatchScalarField : public fixedGradientFvPatchScalarField
    //     mixedEnergyFvPatchScalarField    : public mixedFvPatchScalarField
    // What each adds is an updateCoeffs() that recomputes its value, gradient or refValue from T through
    // the thermo -- so the COEFFICIENTS are the base class's, unchanged, and the numbers those coeffs are
    // built from are written to the file. OpenFOAM writes exactly the entries each base needs: `value`
    // for fixedEnergy, `gradient` for gradientEnergy, and refValue/refGradient/valueFraction for
    // mixedEnergy. Reading them is reading what OpenFOAM used.
    //
    // The solver does not reach this path: it derives he's boundary conditions from T's, which is the
    // same relation from the other side. This exists so a gate can read the `he` OpenFOAM WROTE --
    // test_rho_eeqn_cpp refused angledDuct with `unsupported BC type 'fixedEnergy'` and could not run on
    // any case whose inlet fixes a temperature, which is most of them.
    if constexpr (std::is_same_v<T, scalar>)
    {
        if (d.type == "constantAlphaContactAngle")
        {
            if (d.contactTheta0 < scalar(0))
                throw std::runtime_error(
                    "brae: patch " + p.name + " is constantAlphaContactAngle but has no `theta0`. "
                    "OpenFOAM reads it with get<scalar> and has no default; a contact angle nobody "
                    "chose would set the wall's wetting behaviour.");
            //   BRAE_CONTROL_CONTACT_ANGLE_GRADIENT_IGNORED=1: a gate's CONTROL, deliberately wrong -- the
            //   file's gradient dropped, so a restart begins with a zero wall gradient.
            static const bool gradientIgnored =
                std::getenv("BRAE_CONTROL_CONTACT_ANGLE_GRADIENT_IGNORED") != nullptr;
            return std::make_unique<ConstantAlphaContactAnglePatchField>(
                p,
                d.contactTheta0,
                d.contactLimit,
                d.hasGradient && !gradientIgnored,
                d.gradientUniform,
                d.gradientUniformValue,
                d.gradientValues);
        }
        // the moving contact angles (DynamicAlphaContactAnglePatchField, TimeVaryingAlphaContactAnglePatchField): their
        // scalars read with dict.get<scalar>, no default (dynamicAlphaContactAngleFvPatchScalarField.C:75-78,
        // timeVaryingAlphaContactAngleFvPatchScalarField.C:79-82), the limit and the gradient as the constant angle's
        if (d.type == "dynamicAlphaContactAngle" || d.type == "timeVaryingAlphaContactAngle")
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::string where = d.type + "FvPatchScalarField.C, no default";
            if (d.type == "dynamicAlphaContactAngle")
            {
                return std::make_unique<DynamicAlphaContactAnglePatchField>(
                    p,
                    requiredScalarEntry(e, "theta0", who, where),
                    requiredScalarEntry(e, "uTheta", who, where),
                    requiredScalarEntry(e, "thetaA", who, where),
                    requiredScalarEntry(e, "thetaR", who, where),
                    d.contactLimit,
                    d.hasGradient,
                    d.gradientUniform,
                    d.gradientUniformValue,
                    d.gradientValues);
            }
            return std::make_unique<TimeVaryingAlphaContactAnglePatchField>(
                p,
                requiredScalarEntry(e, "t0", who, where),
                requiredScalarEntry(e, "thetaT0", who, where),
                requiredScalarEntry(e, "te", who, where),
                requiredScalarEntry(e, "thetaTe", who, where),
                d.contactLimit,
                d.hasGradient,
                d.gradientUniform,
                d.gradientUniformValue,
                d.gradientValues);
        }
    }
    if (d.type == "fixedGradient" || d.type == "gradientEnergy")
    {
        if (!d.hasGradient)
            throw std::runtime_error("brae: patch " + p.name + " is fixedGradient but has no 'gradient' entry.");
        auto fg = std::make_unique<FixedGradientPatchField<T>>(p, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
        // uniformFixedGradient reads its `value` (uniformFixedGradientFvPatchField.C:74-81); plain fixedGradient does not
        // (NO_READ, fixedGradientFvPatchField.C:88) and evaluates at once (:91-94)
        if (d.genericType == "uniformFixedGradient" && d.hasValue)
        {
            if (d.valueUniform)
            {
                fg->setStartValue(std::vector<T>(static_cast<std::size_t>(p.size), d.uniformValue));
            }
            else if (d.values.size() == static_cast<std::size_t>(p.size))
            {
                fg->setStartValue(d.values);
            }
        }
        return fg;
    }
    if (d.type == "pressureInletOutletVelocity" && d.hasTangentialVelocity)
    {
        // OF: refValue = tangentialVelocity - n*(n & tangentialVelocity), i.e. the tangential component
        // is DRIVEN, not free (pressureInletOutletVelocityFvPatchVectorField.C:86-92, :130-136, formed once at
        // construction). interFoam claims the entry before the factory runs (inter_case_cpp.cu,
        // claimTangentialVelocity) and hands it to the built patch field. A driver whose update forms the
        // directionMixed value from the refValue (carriesRotatingPiov: simpleFoam's, pimpleFoam's and rhoSimpleFoam's
        // DeviceSimpleSolver, rhoCentralFoam's createFields) is handed it here, as rotatingPressureInletOutletVelocity's
        // refValue is below; every other caller keeps the refusal.
        if constexpr (std::is_same<T, vector>::value)
        {
            if (genericUpdateCarried() & carriesRotatingPiov)
            {
                const std::string who = "brae: patch " + p.name + " is pressureInletOutletVelocity with a "
                                        "`tangentialVelocity` ";
                auto piov = std::make_unique<PressureInletOutletVelocityPatchField<T>>(
                    p,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
                // Field::assign reads nothing for a patch with no faces (Field.C:216, `if (len)`), so neither the
                // entry's form nor its length can stop OpenFOAM there; the refValue it makes is empty
                if (p.size == 0)
                {
                    return piov;
                }
                if (d.tvUnparsed)
                {
                    throw std::runtime_error(who + "written before its `type`; brae's reader parses the entry only once "
                                             "it knows the patch is pressureInletOutletVelocity. Write `type` first.");
                }
                if (d.tvBare)
                {
                    throw std::runtime_error(who + "without `uniform` or `nonuniform`; OpenFOAM reads it as a "
                                             "vectorField and stops there (Field.C:254-259).");
                }
                std::vector<vector> tv;
                if (d.tvUniform)
                {
                    tv.assign(static_cast<std::size_t>(p.size), d.tvUniformValue);
                }
                else
                {
                    tv = d.tvValues;
                }
                // CONTROL BRAE_CONTROL_PIOV_TANGENTIAL_DROPPED=1: the entry read and dropped, a plain
                // pressureInletOutletVelocity with refValue zero -- the bc_rows tangential arm's wrong form
                static const bool dropped = std::getenv("BRAE_CONTROL_PIOV_TANGENTIAL_DROPPED") != nullptr;
                if (!dropped)
                {
                    // vectorField(name, dict, p.size()): a list of another length is a FatalIOError (Field.C), and
                    // setTangentialVelocity refuses it by name
                    piov->setTangentialVelocity(std::move(tv));
                }
                return piov;
            }
        }
        throw std::runtime_error(
            "brae: patch " + p.name + " is pressureInletOutletVelocity with a `tangentialVelocity` entry, "
            "which this solver does not apply -- it would silently run with zero tangential velocity. Only "
            "interFoam's host loop carries it.");
    }
    // totalPressure's p0 is a scalarField (totalPressureFvPatchScalarField.C:67), and OpenFOAM's Field reader takes
    // `uniform` or `nonuniform` and stops on anything else (Field.C:221-265). The reader takes a Function1's forms for
    // uniformTotalPressure, whose p0 is one; on totalPressure they ran a case OpenFOAM refuses (interFoam built the
    // patch at a table's first value and never ramped it). prghTotalPressure refuses the same below.
    if (d.type == "totalPressure" && d.hasP0 && d.totalRefKey != "p0")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " is totalPressure with a `p0` that is not `uniform` or `nonuniform`. OpenFOAM's "
            "totalPressure reads p0 as a field (totalPressureFvPatchScalarField.C:67) and stops on any other form "
            "(Field.C:221-265); a time-varying p0 is uniformTotalPressure's.");
    }
    // `table` is implemented (Function1::table + the solver's per-step p0 refresh), so it is not in
    // unsupportedFunction1 at all. Anything still recorded there -- polynomial, csvFile, expression --
    // is genuinely unevaluated and must stay named rather than silently frozen at its t=0 value.
    if ((d.type == "uniformTotalPressure" || d.type == "totalPressure") && !d.unsupportedFunction1.empty())
    {
        // Same rule as uniformFixedValue below: a time-varying p0 that brae cannot evaluate must be
        // named, not silently replaced by whatever `value` happens to hold -- that would run a
        // constant-pressure outlet where the case asked for a ramp.
        throw std::runtime_error(
            "brae: patch " + p.name + " is " + d.type + " with a non-constant p0 ('"
            + d.unsupportedFunction1 + "'). brae evaluates only `constant`/`uniform` Function1 entries, "
            "so the prescribed time variation would be lost. Replace p0 with a constant, or drive the "
            "case at fixed total pressure.");
    }
    if (d.hasABL && !d.unsupportedFunction1.empty())
    {
        // A time-varying atmBoundaryLayer entry (a wind rose, a ramped Uref). Reading past it would leave
        // brae on the DEFAULT for that parameter -- a silently different inlet profile, not a failure.
        throw std::runtime_error(
            "brae: patch " + p.name + " has " + d.type + " with a non-constant Function1 entry ('"
            + d.unsupportedFunction1 + "'). brae evaluates only `constant`/`uniform` Function1 entries, "
            "so the prescribed variation would be lost. Replace it with a constant.");
    }
    if (d.type == "uniformFixedValue" && d.hasPatchExpr)
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            if (!d.hasValue)
                throw std::runtime_error(
                    "brae: patch " + p.name + " has uniformFixedValue with an `expression` uniformValue and "
                    "no `value` entry. OpenFOAM evaluates the expression at construction there "
                    "(uniformFixedValueFvPatchField.C: extrapolateInternal, evaluate) over fields brae has "
                    "not built yet; refusing rather than seeding the patch with something else.");
            return std::make_unique<UniformFixedValueExprPatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values, d.patchExpr);
        }
        else
        {
            throw std::runtime_error(
                "brae: patch " + p.name + " has uniformFixedValue with an `expression` uniformValue on a "
                "non-scalar field. brae's expression evaluator carries vectors no further than mag(); "
                "refusing rather than substituting the patch's `value` entry.");
        }
    }
    if (d.type == "uniformFixedValue" && !d.unsupportedFunction1.empty())
    {
        // A non-constant uniformValue. Refusing rather than falling back to whatever `value` happens to
        // be present, which would look like a converged run at the wrong boundary value. "table" is also the mark the
        // reader leaves on any form it parsed into uniformValueTable (a sine, a scale, a tableFile, ...) for the drivers
        // that evaluate it at every update to clear: the refusal names the parsed form, not the mark
        const std::string form = d.hasUniformValueTable && d.unsupportedFunction1 == "table"
                                     ? std::string(d.uniformValueTable.typeName())
                                     : d.unsupportedFunction1;
        throw std::runtime_error(
            "brae: patch " + p.name + " has uniformFixedValue with a non-constant uniformValue ('" + form
            + "'), which this solver does not evaluate at every update. Running would silently substitute the patch's "
            "`value` entry, so it is refused. Replace it with a constant, or use codedFixedValue.");
    }
    // THE GENERIC FAMILY (U14) in a form brae does not evaluate. Its constant forms never get here: the reader gives
    // them their base class's type (foam_field_reader.cuh, finishGenericEntry), which they are exactly at every time.
    // A table, polynomial, sine, ... of time is a condition each driver would have to re-evaluate at every
    // updateCoeffs, and none does: refused by name rather than frozen at one value
    if (d.type == "uniformFixedGradient" || d.type == "uniformInletOutlet" || d.type == "uniformMixed"
     || d.type == "scaledFixedValue")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " is " + d.type + " with `" + d.unsupportedFunction1 + "`. brae evaluates this "
            "condition's Function1s in their constant forms only (constant, uniform, a bare value, a nonuniform list "
            "where OpenFOAM takes a PatchFunction1), and a scaledFixedValue's refValue as a plain fixedValue; a form "
            "that varies would be frozen at one value, so it is refused.");
    }
    // fixedProfile reaches the factory under its own name only without a form brae evaluates (finishGenericEntry gives
    // a complete one fixedValue's type; the fixedValue branch builds it, makeFixedProfile)
    if (d.type == "fixedProfile")
    {
        throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with `"
                                 + (d.unsupportedFunction1.empty() ? std::string("an incomplete entry")
                                                                   : d.unsupportedFunction1)
                                 + "`; brae evaluates a `table` or a `polynomial` profile, with `direction` and "
                                 "`origin` (both required, fixedProfileFvPatchField.C:72-74).");
    }
    // fixedMean: a fixedValue whose face values are the adjacent cell values, shifted or scaled so their
    // area-weighted mean equals `meanValue` (OF fixedMeanFvPatchField). Seeded from `value`; ONLY
    // gpuPimpleFoam recomputes it per step (collectFixedMean / collectFanPressure, and setupCodedBCs on
    // gpuSimpleFoam too for the coded pair). Every driver without those hooks must refuse at its READ
    // sites via frozen_bc_guard.cuh -- this factory cannot, because it does not know its caller, and
    // the earlier version of this comment claimed "the solver" did it unconditionally: the
    // unhonoured-contract pattern this tree keeps finding, with the freeze silent.
    if (d.type == "fixedMean" || d.type == "fixedMeanOutletInlet")
    {
        // meanValue is a Function1<Type> both constructors require (fixedMeanFvPatchField.C:54,
        // fixedMeanOutletInletFvPatchField.C:55); brae holds its constant form. Any other is carried as unheld and refused
        // by name, with the field, where a driver would make the update (DeviceSimpleSolver::setGenericUpdates,
        // collectFixedMean) or by the guard of a driver that does not (frozen_bc_guard.cuh)
        const std::string meanUnheld = !d.meanValueForm.empty() ? d.meanValueForm
                                     : !d.hasMeanValue          ? std::string("missing")
                                                                : std::string();
        // `value` is MUST_READ in both (fixedValueFvPatchField's dictionary constructor;
        // fixedMeanOutletInletFvPatchField.C:59)
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name + " has no `value`, which OpenFOAM "
                                     "requires.");
        }
        if (d.type == "fixedMean")
        {
            return std::make_unique<FixedMeanPatchField<T>>(
                p,
                d.valueUniform,
                d.uniformValue,
                d.values,
                d.meanValue,
                meanUnheld);
        }
        if (!(genericUpdateCarried() & carriesFixedMeanOutletInlet))
        {
            throw std::runtime_error(
                "brae: patch " + p.name + " is fixedMeanOutletInlet, whose refValue OpenFOAM holds to the cells' "
                "area-weighted mean at every updateCoeffs (fixedMeanOutletInletFvPatchField.C:107-136); this solver "
                "does not make that update on this field. Refusing rather than hold the patch at its file value.");
        }
        return std::make_unique<FixedMeanOutletInletPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            d.meanValue,
            meanUnheld);
    }
    if (d.type == "copiedFixedValue")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(genericUpdateCarried() & carriesCopiedFixedValue))
            {
                throw std::runtime_error(
                    "brae: patch " + p.name + " is copiedFixedValue, which copies " +
                    (d.sourceFieldName.empty() ? std::string("another field's") : "`" + d.sourceFieldName + "`'s")
                    + " patch values at every updateCoeffs (copiedFixedValueFvPatchScalarField.C:95-108); this "
                    "solver does not make that copy on this field. Refusing rather than hold the patch at its file "
                    "value.");
            }
            if (d.sourceFieldName.empty())
            {
                throw std::runtime_error("brae: copiedFixedValue on patch " + p.name + " has no `sourceFieldName`, "
                                         "which OpenFOAM requires (copiedFixedValueFvPatchScalarField.C:54).");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error("brae: copiedFixedValue on patch " + p.name + " has no `value`, which "
                                         "OpenFOAM requires.");
            }
            return std::make_unique<CopiedFixedValuePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                d.sourceFieldName);
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is copiedFixedValue on a field that is not a scalar; "
                                     "OpenFOAM declares it for scalar fields only "
                                     "(copiedFixedValueFvPatchScalarField.C:121-128).");
        }
    }
    if (d.type == "directionMixed")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            // refValue, refGradient and valueFraction are all read with Field(name, dict, size), which requires
            // them (directionMixedFvPatchField.C:82-84)
            if (!d.hasRefValue || !d.hasGradient || !d.hasDmVf)
            {
                throw std::runtime_error("brae: directionMixed on patch " + p.name + " lacks `refValue`, "
                                         "`refGradient` or `valueFraction`, which OpenFOAM requires "
                                         "(directionMixedFvPatchField.C:82-84).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            const auto perFace = [&](bool uniform, const auto& u, const auto& list, const char* what)
            {
                using V = std::decay_t<decltype(u)>;
                if (uniform)
                {
                    return std::vector<V>(n, u);
                }
                if (list.size() != n)
                {
                    throw std::runtime_error("brae: directionMixed on patch " + p.name + ": `" + what + "` has "
                                             + std::to_string(list.size()) + " values for " + std::to_string(n)
                                             + " faces.");
                }
                return std::vector<V>(list.begin(), list.end());
            };
            // BRAE_CONTROL_DIRECTION_MIXED_FIX_ALL=1: a gate's CONTROL, deliberately wrong -- valueFraction I on every
            // face, every component fixed at refValue (the bc row's wrong form)
            static const bool fixAll = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_FIX_ALL") != nullptr;
            std::vector<symmTensor> vf = perFace(d.dmVfUniform, d.dmVfUniformValue, d.dmVfValues, "valueFraction");
            if (fixAll)
            {
                vf.assign(n, symmTensor{1, 0, 0, 1, 0, 1});
            }
            return std::make_unique<DirectionMixedPatchField>(
                p,
                perFace(d.refValueUniform, d.refValueUniformValue, d.refValues, "refValue"),
                perFace(d.gradientUniform, d.gradientUniformValue, d.gradientValues, "refGradient"),
                std::move(vf));
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is directionMixed on a field that is not a vector; "
                                     "brae carries directionMixed on a vector field only.");
        }
    }
    if (d.type == "fixedValue" && d.hasProfile)
        return makeFixedProfile<T>(p, d);
    if (d.type == "fixedValue" || d.type == "uniformFixedValue" || d.type == "codedFixedValue"
     || d.type == "fixedEnergy")   // fixedEnergy: fixedValue on he -- see the energy-family note above
        // uniformFixedValue: steady constant = fixedValue. codedFixedValue: seed with `value`; the NVRTC device kernel
        // (device_coded_bc) OVERWRITES this patch's refValue each step from the compiled `code` snippet (the driver
        // parses the code + wires the solver's coded-BC apply). Building it as fixedValue makes buildField/buildDeviceBoundary succeed.
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    // codedMixed: OpenFOAM's dictionary constructor is mixed's (codedMixedFvPatchField.C:160-187, parent_bctype(p, iF,
    // dict)), which REQUIRES refValue, refGradient and valueFraction, does not read `value`, and evaluates the blend at
    // once (mixedFvPatchField.C:33-77 readMixedEntries with MUST_READ, :113-137). The snippet then runs at every
    // updateCoeffs on the three as they stand (the NVRTC kernel, device_coded_bc.cu), so they are the patch's state
    // from the start. This seeded the patch from `value` with a valueFraction of 0.5 and no refGradient, which the first
    // update overwrote only where the snippet set all three. CONTROL BRAE_CONTROL_CODED_MIXED_VALUE_SEED=1: that seed.
    if (d.type == "codedMixed")
    {
        static const bool valueSeed = std::getenv("BRAE_CONTROL_CODED_MIXED_VALUE_SEED") != nullptr;
        if (valueSeed)
        {
            return std::make_unique<MixedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, false);
        }
        if (!d.hasRefValue || !d.hasGradient || !d.hasValueFraction)
        {
            std::string missing;
            if (!d.hasRefValue) missing += " 'refValue'";
            if (!d.hasGradient) missing += " 'refGradient'";
            if (!d.hasValueFraction) missing += " 'valueFraction'";
            throw std::runtime_error("brae: codedMixed patch " + p.name + ": required entries" + missing + " missing "
                                     "(mixedFvPatchField.C:55-69, readMixedEntries).");
        }
        auto mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue, d.refValues,
                                                      /*velocitySign*/ true);
        std::vector<scalar> f(static_cast<std::size_t>(p.size), d.vfUniform ? d.vfUniformValue : scalar(0));
        if (!d.vfUniform)
        {
            for (std::size_t i = 0; i < f.size() && i < d.vfValues.size(); ++i)
            {
                f[i] = d.vfValues[i];
            }
        }
        mp->setValueFraction(std::move(f));
        std::vector<T> g(static_cast<std::size_t>(p.size), d.gradientUniform ? d.gradientUniformValue : T{});
        if (!d.gradientUniform)
        {
            for (std::size_t i = 0; i < g.size() && i < d.gradientValues.size(); ++i)
            {
                g[i] = d.gradientValues[i];
            }
        }
        mp->setRefGrad(std::move(g));
        return mp;
    }
    // exprFixedValue and exprMixed (exprFixedValueFvPatchField.C:80-149, exprMixedFvPatchField.C:83-247): fixedValue's and
    // mixed's patches, from the file, which DeviceSimpleSolver::evaluateExprBCs moves at every update from the expressions
    // (setupExprBCs reads them and refuses what it does not carry, `value` absent included)
    if (d.type == "exprFixedValue" || d.type == "exprMixed")
    {
        if (!patchExpressionsEvaluated())
        {
            throw std::runtime_error("brae: unsupported BC type '" + d.type + "' on patch " + p.name + ": this solver does "
                                     "not evaluate patch expressions at each update (exprFixedValueFvPatchField.C:187-223, "
                                     "exprMixedFvPatchField.C:285-383); simpleFoam, pimpleFoam and rhoSimpleFoam do, on p, "
                                     "k|nuTilda and epsilon|omega. Refusing rather than hold the patch at its file value.");
        }
        builtExprPatches().emplace_back(d.sourcePath, p.name);
        if (d.type == "exprFixedValue")
        {
            if (!d.hasValue)
            {
                throw std::runtime_error("brae: exprFixedValue patch " + p.name + " has no `value`: OpenFOAM starts from "
                                         "the patch internal field (exprFixedValueFvPatchField.C:130-139), which brae does "
                                         "not carry");
            }
            return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
        }
        // refValue, else `value` (exprMixedFvPatchField.C:181-206); refGradient, else Zero (:209-219); valueFraction, else
        // 1 (:221-228); then mixed's evaluate (:236-246), as MixedPatchField's
        std::unique_ptr<MixedPatchField<T>> mp;
        if (d.hasRefValue)
        {
            mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue, d.refValues,
                                                     /*velocitySign*/ true);
        }
        else if (d.hasValue)
        {
            mp = std::make_unique<MixedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, /*velocitySign*/ true);
        }
        else
        {
            throw std::runtime_error("brae: exprMixed patch " + p.name + " has no `refValue` or `value`: OpenFOAM starts "
                                     "from the patch internal field (exprMixedFvPatchField.C:192-206), which brae does not "
                                     "carry");
        }
        std::vector<scalar> f(static_cast<std::size_t>(p.size), scalar(1));
        if (d.hasValueFraction)
        {
            for (std::size_t i = 0; i < f.size(); ++i)
            {
                f[i] = d.vfUniform ? d.vfUniformValue : (i < d.vfValues.size() ? d.vfValues[i] : scalar(0));
            }
        }
        mp->setValueFraction(std::move(f));
        std::vector<T> g(static_cast<std::size_t>(p.size), T{});
        if (d.hasGradient)
        {
            for (std::size_t i = 0; i < g.size(); ++i)
            {
                g[i] = d.gradientUniform ? d.gradientUniformValue
                                         : (i < d.gradientValues.size() ? d.gradientValues[i] : T{});
            }
        }
        mp->setRefGrad(std::move(g));
        return mp;
    }
    if (d.type == "noSlip")          return std::make_unique<NoSlipPatchField<T>>(p);
    if (d.type == "zeroGradient")    return std::make_unique<ZeroGradientPatchField<T>>(p);
    if (d.type == "fixedInternalValue")
    {
        return std::make_unique<FixedInternalValuePatchField<T>>(p);
    }
    // fixedFluxPressure. The old mapping to zeroGradient leaned on the constrainHbyA cancellation --
    // at a NON-assignable-U patch phiHbyA_b == rho_b*(Sf&U_b) identically, so the gradient is exactly 0
    // -- which is real, but only where it holds: at an assignable-U patch (inletOutlet,
    // pressureInletOutletVelocity) the numerator does not cancel, and under MRF a wall's relative flux
    // does not either. Those cases ran zeroGradient under fixedFluxPressure's name. The class now
    // carries the gradient path and REFUSES at assembly on any driver that never runs constrainPressure.
    if (d.type == "fixedFluxPressure")
    {
        // OF seeds the gradient from the file entry when present, else extrapolates with Zero
        // (fixedFluxPressureFvPatchScalarField.C:55-63); either way the SOLVER overwrites it each
        // assembly through constrainPressure. Scalar (pressure) only.
        if constexpr (std::is_same_v<T, scalar>)
            return std::make_unique<FixedFluxPressurePatchField>(
                p,
                d.hasGradient ? d.gradientUniform : true,
                d.hasGradient ? d.gradientUniformValue : scalar(0),
                d.hasGradient ? d.gradientValues : std::vector<scalar>{});
        else
            throw std::runtime_error("brae: fixedFluxPressure on patch " + p.name + " is a scalar (pressure) BC.");
    }
    // uniformDensityHydrostaticPressure: rho, pRefValue and pRefPoint from the patch's own entry (the reader keeps none
    // of them: its `rho` is read as a field name), g from the case's constant/g
    if (d.type == "uniformDensityHydrostaticPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: uniformDensityHydrostaticPressure patch '" + p.name + "': ";
            const std::string where = "uniformDensityHydrostaticPressureFvPatchScalarField.C:60-64";
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const scalar rho = requiredScalarEntry(e, "rho", who, where);
            const scalar pRefValue = requiredScalarEntry(e, "pRefValue", who, where);
            const vector pRefPoint = requiredVectorEntry(e, "pRefPoint", who, where);
            const vector g = caseGravity(d.sourcePath, who);
            std::vector<scalar> fileValues;
            if (d.hasValue)
            {
                fileValues = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                            : d.values;
                if (fileValues.size() != static_cast<std::size_t>(p.size))
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(fileValues.size()) + " entries for "
                                             + std::to_string(p.size) + " faces.");
                }
            }
            return std::make_unique<UniformDensityHydrostaticPressurePatchField>(p, rho, pRefValue, pRefPoint, g,
                                                                                 std::move(fileValues));
        }
        else
        {
            throw std::runtime_error("brae: uniformDensityHydrostaticPressure on patch " + p.name + " is a scalar "
                                     "(pressure) BC.");
        }
    }
    // fixedFluxExtrapolatedPressure: fixedFluxPressure's dictionary constructor (its own .C:56-66 calls it), so the same
    // seed; the drivers' constrainHbyA tells it apart (constrainHbyATakesU)
    if (d.type == "fixedFluxExtrapolatedPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            return std::make_unique<FixedFluxExtrapolatedPressurePatchField>(
                p,
                d.hasGradient ? d.gradientUniform : true,
                d.hasGradient ? d.gradientUniformValue : scalar(0),
                d.hasGradient ? d.gradientValues : std::vector<scalar>{});
        }
        else
        {
            throw std::runtime_error("brae: fixedFluxExtrapolatedPressure on patch " + p.name + " is a scalar (pressure) "
                                     "BC.");
        }
    }
    // rotatingTotalPressure: totalPressure's dictionary constructor (its own .C:57-72 calls it) and omega, a
    // Function1<vector>; the rotation is evaluated by the drivers that carry it (carriesRotatingTotalPressure)
    if (d.type == "rotatingTotalPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: rotatingTotalPressure patch '" + p.name + "': ";
            if (!(pressureFamilyCarried() & carriesRotatingTotalPressure))
            {
                throw std::runtime_error(who + "this solver does not add the rotation velocity to U_b at the pressure "
                                         "update (rotatingTotalPressureFvPatchScalarField.C:101-122). Refusing rather than "
                                         "run it as totalPressure.");
            }
            // on a kinematic p psi is never read (totalPressureFvPatchScalarField.C:203-207): the case runs
            if (d.psiName != "none" && !totalPressurePsiCarried() && !kinematicPressureBuilt())
            {
                throw std::runtime_error(who + "it names psi '" + d.psiName + "' (the high-speed branch, "
                                         "totalPressureFvPatchScalarField.C:175-197), which this solver does not carry.");
            }
            // with psi named, gamma is required (totalPressureFvPatchScalarField.C:66, dict.get), on a kinematic p too:
            // the reader's default 1 would run the linearised form in place of the case's gas
            if (d.psiName != "none" && !d.gammaGiven)
            {
                throw std::runtime_error(who + "it names psi '" + d.psiName + "' without `gamma`, which OpenFOAM then "
                                         "requires (totalPressureFvPatchScalarField.C:66).");
            }
            if (!d.hasP0 || !d.hasInletValue)
            {
                throw std::runtime_error(who + "Required entry 'p0' missing (totalPressureFvPatchScalarField.C:67).");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            VectorFunction1 omega = VectorFunction1::read(e, "omega", who);
            const auto p0 = inletOrValue(d);
            if (d.hasValue)
            {
                return std::make_unique<RotatingTotalPressurePatchField>(
                    p, d.valueUniform, d.uniformValue, d.values, p0.uniform, p0.uniformValue, p0.values, std::move(omega));
            }
            return std::make_unique<RotatingTotalPressurePatchField>(
                p, p0.uniform, p0.uniformValue, p0.values, p0.uniform, p0.uniformValue, p0.values, std::move(omega));
        }
        else
        {
            throw std::runtime_error("brae: rotatingTotalPressure on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // syringePressure and plenumPressure: the dictionary's entries from the patch's own entry (the reader keeps none of
    // them), the state advanced by the drivers that carry them
    if (d.type == "syringePressure" || d.type == "plenumPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const bool syringe = d.type == "syringePressure";
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
            const std::string where = d.type + "FvPatchScalarField.C:" + (syringe ? "56-67" : "70-87");
            if (!(pressureFamilyCarried() & (syringe ? carriesSyringePressure : carriesPlenumPressure)))
            {
                throw std::runtime_error(who + "this solver does not advance its state at the pressure update ("
                                         + d.type + "FvPatchScalarField.C, updateCoeffs). Refusing rather than hold the "
                                         "patch at a fixed value.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const auto num = [&](const char* k)
            {
                return requiredScalarEntry(e, k, who, where);
            };
            const std::vector<std::string>* phiName = literalEntry(e, "phi");
            if (phiName && !phiName->empty() && phiName->front() != "phi")
            {
                throw std::runtime_error(who + "it names `phi " + phiName->front() + "`; brae hands it the solver's own "
                                         "`phi`.");
            }
            if (syringe)
            {
                SyringeState st;
                st.Ap = num("Ap");
                st.Sp = num("Sp");
                st.VsI = num("VsI");
                st.tas = num("tas");
                st.tae = num("tae");
                st.tds = num("tds");
                st.tde = num("tde");
                st.psI = num("psI");
                st.psi = num("psi");
                st.ams = num("ams");
                st.ams0 = st.ams;
                return std::make_unique<SyringePressurePatchField>(p, st, pressureFamilyStartTime());
            }
            const std::vector<std::string>* U = literalEntry(e, "U");
            if (U && !U->empty() && U->front() != "U")
            {
                throw std::runtime_error(who + "it names `U " + U->front() + "`; brae hands it the solver's own `U`.");
            }
            const std::vector<std::string>* ts = literalEntry(e, "timeScale");
            if (ts && !ts->empty() && std::stod(ts->back()) != 0)
            {
                throw std::runtime_error(who + "it sets `timeScale " + ts->back() + "`, which relaxes the value with p's "
                                         "old time (plenumPressureFvPatchScalarField.C:295-300); brae carries timeScale 0.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField's dictionary "
                                         "constructor, which plenumPressure's calls).");
            }
            PlenumState st;
            st.gamma = num("gamma");
            st.R = num("R");
            st.supplyMassFlowRate = num("supplyMassFlowRate");
            st.supplyTotalTemperature = num("supplyTotalTemperature");
            st.plenumVolume = num("plenumVolume");
            st.plenumDensity = num("plenumDensity");
            st.plenumTemperature = num("plenumTemperature");
            st.inletAreaRatio = num("inletAreaRatio");
            st.inletDischargeCoefficient = num("inletDischargeCoefficient");
            if (literalEntry(e, "rho"))
            {
                st.rho = num("rho");
                st.hasRho = true;
            }
            return std::make_unique<PlenumPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values, st);
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // uniformTotalPressure is totalPressure with a TIME-VARYING p0 -- OF's own class differs only in
    // that p0 comes from a Function1 (uniformTotalPressureFvPatchScalarField.C:149 samples it every
    // updateCoeffs). The face treatment is identical: p_b = p0 - 0.5*neg(phi)*magSqr(U). So it builds
    // the same patch field, and the solver refreshes p0 per step from the table.
    // fanPressure is totalPressure with p0 shifted by a fan curve: OF's updateCoeffs computes the patch
    // volumetric flow rate, looks up the pressure rise, and calls totalPressure::updateCoeffs(p0 - dir*pdFan)
    // (fanPressureFvPatchScalarField.C). The FACE treatment is identical, so it builds the same patch field
    // seeded with p0, and the solver shifts p0 per step. Same split as uniformTotalPressure above.
    if (d.type == "totalPressure" || d.type == "uniformTotalPressure" || d.type == "fanPressure")   // p0 read into the inletValue slot
    {
        // OF has three branches. Every driver runs the two that share one expression (kinematic, and the
        // compressible low-speed form with rho). The high-speed branch a named psi selects is different
        // physics, carried by rhoSimpleFoam (carriesTotalPressurePsi) and rhoCentralFoam (its own nozzle
        // update); anywhere else it is refused rather than approximated -- it would converge and be wrong at
        // the inlet. On a kinematic p (simpleFoam's, pimpleFoam's: kinematicPressureBuilt) OpenFOAM never reads psi
        // (totalPressureFvPatchScalarField.C:203-207) and the case runs the kinematic form, which brae does; interFoam's
        // p_rgh is dimPressure, where OpenFOAM looks the named psi up (:181) and stops on a field interFoam does not
        // register. With psi named, gamma is required (totalPressureFvPatchScalarField.C:66, uniformTotalPressure
        // FvPatchScalarField.C:67, dict.get; fanPressure's is totalPressure's), on a kinematic p too: the reader's
        // default 1 would run the linearised form in place of the case's gas, and OpenFOAM stops without it
        if (d.psiName != "none" && (totalPressurePsiCarried() || kinematicPressureBuilt()) && !d.gammaGiven)
        {
            throw std::runtime_error("brae: " + d.type + " with psi '" + d.psiName + "' on patch " + p.name
                                     + " has no `gamma`, which OpenFOAM then requires (totalPressureFvPatchScalarField"
                                     ".C:66).");
        }
        if (d.psiName != "none" && !totalPressurePsiCarried() && !kinematicPressureBuilt())
        {
            throw std::runtime_error(
                "brae: " + d.type + " with psi '" + d.psiName + "' on patch " + p.name +
                " selects OpenFOAM's high-speed branch (p0/(1+0.5*psi*gM1ByG*|U|^2)^(1/gM1ByG)), which this "
                "solver does not carry (rhoSimpleFoam and rhoCentralFoam do). Remove the psi entry to use the "
                "low-speed form, which brae reproduces exactly.");
        }
        // p0 from its own slot; the VALUE from the `value` entry when the file has one (a restart from
        // OpenFOAM's output always does), else from p0 -- totalPressureFvPatchScalarField.C:69-73.
        const auto p0 = inletOrValue(d);
        // uniformTotalPressure's p0 as the Function1 it is, for a driver that evaluates the patch object (interFoam's)
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (d.type == "uniformTotalPressure" && d.hasP0Function1)
            {
                if (d.hasValue)
                {
                    return std::make_unique<UniformTotalPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                            p0.uniform, p0.uniformValue, p0.values,
                                                                            d.p0Function1);
                }
                return std::make_unique<UniformTotalPressurePatchField>(p, p0.uniform, p0.uniformValue, p0.values,
                                                                        p0.uniform, p0.uniformValue, p0.values,
                                                                        d.p0Function1);
            }
        }
        if (d.hasValue)
            return std::make_unique<TotalPressurePatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values, p0.uniform, p0.uniformValue, p0.values);
        return std::make_unique<TotalPressurePatchField<T>>(
            p, p0.uniform, p0.uniformValue, p0.values, p0.uniform, p0.uniformValue, p0.values);
    }
    if (d.type == "permeableAlphaPressureInletOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasValue)
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                    " has no `value`, which OpenFOAM reads MUST_READ.");
            if (d.phiName != "phi")
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                    " names `phi " + d.phiName + "`. With a MASS flux its refValue is phi/(rho*magSf) "
                    "(the .C's dimMass/dimTime branch); brae carries the volumetric form only.");
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            return std::make_unique<PermeableAlphaPressureInletOutletVelocityPatchField>(
                p, d.vhAlphaName.empty() ? std::string("none") : d.vhAlphaName,
                d.hasAlphaMin ? d.alphaMin : scalar(1), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "swirlInletVelocity" || d.type == "cylindricalInletVelocity" || d.type == "swirlFlowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`, which OpenFOAM reads MUST_READ.");
            if (p.Cf.size() < static_cast<std::size_t>(p.size) || p.nf.size() < static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + ": the patch carries no face centres or normals to form it from.");
            const bool swirl = d.type == "swirlInletVelocity";
            const bool cylindrical = d.type == "cylindricalInletVelocity";
            std::vector<std::string> keys;
            if (swirl)
            {
                keys = {"axialVelocity", "radialVelocity", "tangentialVelocity"};
            }
            else if (cylindrical)
            {
                keys = {"axialVelocity", "radialVelocity", "rpm"};
            }
            else
            {
                keys = {"flowRate", "rpm"};
            }
            std::map<std::string, Function1> f1;
            for (const std::string& k : keys)
            {
                const auto bad = d.geomF1Unparsed.find(k);
                if (bad != d.geomF1Unparsed.end())
                    throw std::runtime_error(who + " gives `" + k + "` as `" + bad->second + "`; brae reads `constant`, "
                                             "a bare value, `table` and `polynomial` there.");
                const auto it = d.geomF1.find(k);
                if (it == d.geomF1.end())
                {
                    if (swirl && k == "tangentialVelocity" && d.tvUnparsed)
                        throw std::runtime_error(who + " gives `tangentialVelocity` before its `type`; brae reads it "
                                                 "after the type only.");
                    throw std::runtime_error(who + " has no `" + k + "`, which OpenFOAM requires (Function1::New).");
                }
                // the time Function1s are sampled at each updateCoeffs (cylindricalInletVelocity...C:135,
                // swirlFlowRateInletVelocity...C:156), which no driver here repeats for this patch
                if (!swirl && !it->second.isConstant())
                    throw std::runtime_error(who + " gives `" + k + "` as a " + it->second.typeName() + " of time; brae "
                                             "forms this condition once and takes constant Function1s only. Refusing "
                                             "rather than holding it at one time's value.");
                f1.emplace(k, it->second);
            }
            // swirlFlowRate looks phi up to tell a volumetric flux from a mass one (.C:168-190); brae's drivers that
            // accept it hand a volumetric one (frozen_bc_guard.cuh)
            if (!swirl && !cylindrical && d.phiName != "phi")
                throw std::runtime_error(who + " names `phi " + d.phiName + "`; brae reads the solver's `phi` only.");
            vector origin = d.geomOrigin;
            vector axis = d.geomAxis;
            if (swirl || cylindrical)
            {
                if (!d.hasGeomOrigin)
                    throw std::runtime_error(who + " has no `origin`, which OpenFOAM requires.");
                if (!d.hasGeomAxis)
                    throw std::runtime_error(who + " has no `axis`, which OpenFOAM requires.");
            }
            else
            {
                if (!d.hasGeomOrigin)
                {
                    origin = GeometricInletVelocityPatchField::areaCentre(p);
                }
                if (!d.hasGeomAxis)
                {
                    axis = GeometricInletVelocityPatchField::inwardAxis(p);
                }
            }
            // a zero axis is a division by zero in swirlInlet and cylindrical (axis_/mag(axis_)); swirlFlowRate leaves
            // its value untouched then (.C:152). Neither is carried.
            if (mag(axis) == scalar(0))
                throw std::runtime_error(who + " has a zero `axis`.");
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            if (readValue.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + " has a `value` of " + std::to_string(readValue.size())
                                         + " vectors for " + std::to_string(p.size) + " faces.");
            const GeometricInletKind kind = swirl ? GeometricInletKind::Swirl
                                          : (cylindrical ? GeometricInletKind::Cylindrical
                                                         : GeometricInletKind::SwirlFlowRate);
            auto made = std::make_unique<GeometricInletVelocityPatchField>(p, kind, origin, axis, std::move(f1),
                                                                           std::move(readValue));
            made->setThermoRho(kind == GeometricInletKind::SwirlFlowRate && d.flowRateRhoName == "thermo:rho");
            return made;
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "pressureInletVelocity" || d.type == "pressureInletUniformVelocity"
        || d.type == "pressureDirectedInletVelocity" || d.type == "pressureDirectedInletOutletVelocity"
        || d.type == "pressureNormalInletOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`, which OpenFOAM reads MUST_READ.");
            // the flux is looked up by name (its .C, lookupPatchField(phiName_)): brae's drivers hand it `phi` only
            if (d.phiName != "phi")
                throw std::runtime_error(who + " names `phi " + d.phiName + "`; brae hands this condition the "
                                         "solver's `phi` only.");
            // ...and under a mass flux it divides by the registered rho's patch values, looked up by `rho`
            if (d.flowRateRhoName != "rho")
                throw std::runtime_error(who + " names `rho " + d.flowRateRhoName + "`; brae divides a mass flux by "
                                         "the registered `rho` only.");
            const bool directed = d.type == "pressureDirectedInletVelocity"
                               || d.type == "pressureDirectedInletOutletVelocity";
            std::vector<vector> dir;
            if (directed)
            {
                if (!d.inletDirectionForm.empty())
                    throw std::runtime_error(who + " gives `inletDirection` starting `" + d.inletDirectionForm
                                             + "`; OpenFOAM reads a vectorField there (uniform or nonuniform).");
                if (!d.hasInletDirection)
                    throw std::runtime_error(who + " has no `inletDirection`, which OpenFOAM requires.");
                dir = d.inletDirectionUniform
                    ? std::vector<vector>(static_cast<std::size_t>(p.size), d.inletDirectionUniformValue)
                    : d.inletDirectionValues;
                if (dir.size() != static_cast<std::size_t>(p.size))
                    throw std::runtime_error(who + " has an `inletDirection` of " + std::to_string(dir.size())
                                             + " vectors for " + std::to_string(p.size) + " faces.");
            }
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            if (readValue.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + " has a `value` of " + std::to_string(readValue.size())
                                         + " vectors for " + std::to_string(p.size) + " faces.");
            const PressureFluxKind kind =
                d.type == "pressureInletVelocity" ? PressureFluxKind::Inlet
                : d.type == "pressureInletUniformVelocity" ? PressureFluxKind::InletUniform
                : d.type == "pressureDirectedInletVelocity" ? PressureFluxKind::Directed
                : d.type == "pressureDirectedInletOutletVelocity" ? PressureFluxKind::DirectedInletOutlet
                : PressureFluxKind::NormalInletOutlet;
            return std::make_unique<PressureFluxVelocityPatchField>(p, kind, std::move(dir), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "fan")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: fan on patch " + p.name;
            if (!d.fanUnsupported.empty())
                throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
            if (p.coupled && p.owner && !d.hasFanJumpTable)
                throw std::runtime_error(
                    who + " has no `jumpTable`, which OpenFOAM's uniformJump reads on the owner side.");
            // the mode as OpenFOAM's constructor resolves it, the older switches included (fanOperatingMode)
            const std::string mode = fanOperatingMode(d);
            FanCurve c;
            if (mode == "velocity")
                c.mode = FanCurve::Mode::Velocity;
            else if (mode == "uniformVelocity")
                c.mode = FanCurve::Mode::UniformVelocity;
            else if (mode == "volumeFlowRate")
                c.mode = FanCurve::Mode::VolFlowRate;
            else if (mode == "nonDimensional")
            {
                // rpm and dm, Function1s of time, required on both sides (Function1<scalar>::New, fanFvPatchField.C:
                // 111-115)
                c.mode = FanCurve::Mode::NonDimensional;
                for (const char* k : {"rpm", "dm"})
                {
                    const auto un = d.geomF1Unparsed.find(k);
                    if (un != d.geomF1Unparsed.end())
                        throw std::runtime_error(who + " in mode nonDimensional gives `" + std::string(k) + " "
                                                 + un->second + " ...`; brae reads a Function1 of time as `constant "
                                                 "<v>`, a bare value, an inline table or a polynomial.");
                    if (d.geomF1.find(k) == d.geomF1.end())
                        throw std::runtime_error(who + " in mode nonDimensional has no `" + std::string(k) + "`, which "
                                                 "OpenFOAM then requires (fanFvPatchField.C:111-115).");
                }
                c.nonDim.rpm = d.geomF1.at("rpm");
                c.nonDim.dm = d.geomF1.at("dm");
            }
            else
                throw std::runtime_error(
                    who + " names `mode " + mode + "`; OpenFOAM's are velocity, uniformVelocity, volumeFlowRate and "
                    "nonDimensional (fanFvPatchField.C:34-41).");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, are not ported.");
            if (d.phiName != "phi")
                throw std::runtime_error(
                    who + " names `phi " + d.phiName + "`. A MASS flux is divided by rho before the curve is read "
                    "(fanFvPatchFields.C:60-64); only the volumetric `phi` is ported.");
            // without `value` OpenFOAM's constructor evaluates the patch (fanFvPatchField.C:84-87), and the fan's jump
            // looks up `phi`, which the solver creates after p: OpenFOAM stops there
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch before "
                                         "`phi` exists and stops.");
            c.table = d.fanJumpTable;
            c.hasTable = d.hasFanJumpTable;
            c.thermoRho = d.flowRateRhoName == "thermo:rho";
            const std::size_t nf = static_cast<std::size_t>(p.size);
            c.fileJump.assign(nf, scalar(0));
            if (d.hasJump && d.jumpIsUniform)
                c.fileJump.assign(nf, d.jumpUniform);
            else if (d.hasJump && d.jumpValues.size() == nf)
                c.fileJump = d.jumpValues;
            if (p.coupled)
                return std::make_unique<FanPatchField>(p, std::move(c));
            return std::make_unique<FanPlaceholderPatchField>(p, std::move(c));
        }
        else
        {
            throw std::runtime_error("brae: fan on patch " + p.name + " is ported for a SCALAR field (p) only.");
        }
    }
    // fixedJumpAMI and uniformJumpAMI (jumpCyclicAMIFvPatchField): a jump cyclic over a cyclicAMI pair, carried on p by
    // DeviceSimpleSolver's drivers (carriesJumpCyclic) on the AMI pair they do not couple on the host, through a
    // placeholder with the spec, as fixedJump's is. Its jump is subtracted from the AMI-interpolated neighbour values
    // (jumpCyclicAMIFvPatchField.C:96-133) and from the matrix update's when the operand is the field
    // (jumpCyclicAMIFvPatchFields.C:44-95). interFoam couples the AMI pair on the host: there the jump is
    // JumpCyclicPatchField's, the other side the owner's AMI-interpolated (setOwnerJump), and its device step takes the
    // signed per-face jump into the pair's stencil (deviceLduViewPair).
    if (d.type == "fixedJumpAMI" || d.type == "uniformJumpAMI")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name;
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(pressureFamilyCarried() & carriesJumpCyclic))
            {
                throw std::runtime_error(
                    who + " is a jump cyclicAMI whose jump this driver does not carry: simpleFoam's, pimpleFoam's and "
                    "rhoSimpleFoam's default paths carry it on p (DeviceSimpleSolver), interFoam on p_rgh, and no other "
                    "driver does. Its jump is subtracted from the AMI-interpolated neighbour values "
                    "(jumpCyclicAMIFvPatchField.C:96-133) and from the AMI's matrix update "
                    "(jumpCyclicAMIFvPatchFields.C:44-95). Refused rather than run as the plain cyclicAMI.");
            }
            // the patch field refCasts its patch to a cyclicAMIFvPatch (jumpCyclicAMIFvPatchField.H cyclicAMIPatch()):
            // OpenFOAM stops at construction on any other
            if (p.coupled && p.type != "cyclicAMI")
            {
                throw std::runtime_error(who + " sits on a `" + p.type + "` patch; OpenFOAM's jump cyclicAMI refuses "
                                         "any patch but a cyclicAMI at construction. Refused.");
            }
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            JumpCyclicSpec s;
            s.ami = true;
            if (d.type == "fixedJumpAMI")
            {
                // the owner's `jump`, read MUST_READ (fixedJumpAMIFvPatchField.C:69-72) and held: the jump from the
                // field's construction
                s.kind = JumpCyclicSpec::Kind::Fixed;
                const std::size_t nf = static_cast<std::size_t>(p.size);
                if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                    throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.jumpValues.size())
                                             + " values on a patch of " + std::to_string(nf) + " faces.");
                s.hasJump = d.hasJump;
                if (d.hasJump)
                {
                    s.fileJump = d.jumpIsUniform ? std::vector<scalar>(nf, d.jumpUniform) : d.jumpValues;
                }
            }
            else
            {
                // zero from construction (the base constructor fixedJumpAMIFvPatchField(p, iF), :32-41), then the
                // owner's jumpTable(t) at every updateCoeffs (uniformJumpAMIFvPatchField.C:107-121)
                s.kind = JumpCyclicSpec::Kind::Uniform;
                if (!d.fanUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
                s.table = d.fanJumpTable;
                s.hasTable = d.hasFanJumpTable;
                // without a `value` the constructor evaluates the patch (:75-78), and coupledFvPatchField::evaluate runs
                // updateCoeffs first: the jump is the table at the start time from the field's construction
                if (!d.hasValue && d.hasFanJumpTable)
                {
                    s.hasJump = true;
                    s.fileJump.assign(static_cast<std::size_t>(p.size), d.fanJumpTable.value(pressureFamilyStartTime()));
                }
            }
            // a pair the driver couples on the host (interFoam's): the owner's entries checked here, the jump carried by
            // JumpCyclicPatchField, whose other side takes the owner's AMI-interpolated (setOwnerJump)
            if (p.coupled)
            {
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Fixed && !s.hasJump)
                {
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpAMIFvPatchField.C:71).");
                }
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Uniform && !s.hasTable)
                {
                    throw std::runtime_error(who + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                                             "(uniformJumpAMIFvPatchField.C:70-73).");
                }
                return std::make_unique<JumpCyclicPatchField>(p, std::move(s));
            }
            return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is a jump of a non-scalar field. A jump cyclicAMI is carried on p and p_rgh "
                                     "only; refused rather than run as the plain cyclicAMI.");
        }
    }
    if (d.type == "swirlFanVelocity")
    {
        const std::string who = "brae: swirlFanVelocity on patch " + p.name;
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!(genericUpdateCarried() & carriesSwirlFanVelocity))
            {
                throw std::runtime_error(
                    who + " is a vector fixedJump on U whose jump is a swirl formed from the pressure difference across "
                    "the pair at every updateCoeffs (swirlFanVelocityFvPatchField.C:37-119, :242-250). This driver does "
                    "not carry it: simpleFoam's, pimpleFoam's and rhoSimpleFoam's default paths (DeviceSimpleSolver) and "
                    "interFoam do.");
            }
            if (!d.swirlUnsupported.empty())
            {
                throw std::runtime_error(who + " has " + d.swirlUnsupported + ", which is not ported.");
            }
            // jumpCyclicFvPatchField refCasts its patch to a cyclicFvPatch (cyclicFvPatchField's constructor), which a
            // cyclicAMI is not: OpenFOAM stops at construction
            if (p.type != "cyclic")
            {
                throw std::runtime_error(who + " sits on a `" + p.type + "` patch; it is a jump cyclic, which OpenFOAM "
                                         "constructs on a cyclic only. Refused.");
            }
            const std::size_t nf = static_cast<std::size_t>(p.size);
            if (d.hasSwirlJump && !d.swirlJumpUniform && d.swirlJumpValues.size() != nf)
            {
                throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.swirlJumpValues.size())
                                         + " values on a patch of " + std::to_string(nf) + " faces.");
            }
            if (!d.valueUniform && d.hasValue && d.values.size() != nf)
            {
                throw std::runtime_error(who + " has a `value` of " + std::to_string(d.values.size())
                                         + " values on a patch of " + std::to_string(nf) + " faces.");
            }
            SwirlFanSpec s;
            s.pName = d.swirlPName;
            s.phiName = d.swirlPhiName;
            s.rhoName = d.swirlRhoName;
            s.rpm = d.swirlRpm;
            s.hasRpm = d.hasSwirlRpm;
            s.fanEff = d.swirlFanEff;
            s.rEff = d.swirlREff;
            s.rInner = d.swirlRInner;
            s.rOuter = d.swirlROuter;
            s.useRealRadius = d.swirlUseRealRadius;
            s.hasJump = d.hasSwirlJump;
            if (d.hasSwirlJump)
            {
                s.fileJump = d.swirlJumpUniform ? std::vector<vector>(nf, d.swirlJumpUniformValue) : d.swirlJumpValues;
            }
            // origin: the entry, else the patch's area-weighted centre, gSum(Cf*magSf)/gSum(magSf) in face order
            // (swirlFanVelocityFvPatchField.C:155-164)
            s.hasOrigin = d.hasSwirlOrigin;
            if (d.hasSwirlOrigin)
            {
                s.origin = d.swirlOrigin;
            }
            else if (nf > 0)
            {
                vector sumCf{0, 0, 0};
                scalar sumA = 0;
                for (std::size_t i = 0; i < nf; ++i)
                {
                    sumCf += p.Cf[i]*p.magSf[i];
                    sumA += p.magSf[i];
                }
                s.origin = sumCf/sumA;
            }
            // the owner's entries: `jump` MUST_READ (fixedJumpFvPatchField.C:83-88) and `rpm` (Function1::New without a
            // default, swirlFanVelocityFvPatchField.C:165-170); without a `value` the constructor evaluates the patch
            // (fixedJumpFvPatchField.C:93-99), whose updateCoeffs looks up `phi` before the solver has created it, and
            // OpenFOAM stops; a non-positive rEff stops OpenFOAM at the first updateCoeffs (:96-103)
            if (p.owner)
            {
                if (!s.hasJump)
                {
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpFvPatchField.C:87).");
                }
                if (!s.hasRpm)
                {
                    throw std::runtime_error(who + " has no `rpm`, which OpenFOAM reads on the owner side "
                                             "(swirlFanVelocityFvPatchField.C:165-170).");
                }
                if (!d.hasValue)
                {
                    throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch, "
                                             "whose updateCoeffs looks up `" + s.phiName + "` before the solver has "
                                             "created it, and stops (fixedJumpFvPatchField.C:93-99).");
                }
                if (!s.useRealRadius && s.rEff <= 0)
                {
                    throw std::runtime_error(who + " has rEff " + std::to_string(s.rEff) + "; OpenFOAM stops at the "
                                             "first updateCoeffs on a non-positive effective radius without "
                                             "useRealRadius (swirlFanVelocityFvPatchField.C:96-103).");
                }
            }
            if (p.coupled)
            {
                std::vector<vector> start;
                if (d.hasValue)
                {
                    start = d.valueUniform ? std::vector<vector>(nf, d.uniformValue) : d.values;
                }
                return std::make_unique<SwirlFanCoupledPatchField>(p, std::move(s), start);
            }
            return std::make_unique<SwirlFanPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is on a non-vector field; it is a fixedJump of a velocity "
                                     "(swirlFanVelocityFvPatchField.H). Refused.");
        }
    }
    // activeBaffleVelocity (activeBaffleVelocityFvPatchVectorField.C:86-113) and activePressureForceBaffleVelocity
    // (activePressureForceBaffleVelocityFvPatchVectorField.C:88-126): their dictionary constructors' entries, the value
    // zero whatever the file says
    if (d.type == "activeBaffleVelocity" || d.type == "activePressureForceBaffleVelocity")
    {
        const std::string who = "brae: U patch '" + p.name + "' (" + d.type + "): ";
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!(genericUpdateCarried() & carriesActiveBaffle))
            {
                throw std::runtime_error(
                    who + "its updateCoeffs rescales the face areas of its own wall and of its cyclic pair by the open "
                    "fraction once a time step (activeBaffleVelocityFvPatchVectorField.C:214-286, "
                    "activePressureForceBaffleVelocityFvPatchVectorField.C:242-354), which this solver does not do. "
                    "Refusing rather than hold the baffle at its starting areas.");
            }
            const bool pressureForce = d.type == "activePressureForceBaffleVelocity";
            const std::string where = pressureForce ? "activePressureForceBaffleVelocityFvPatchVectorField.C:88-126"
                                                    : "activeBaffleVelocityFvPatchVectorField.C:86-113";
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const auto word = [&](
                const std::string& key,
                bool required,
                const std::string& dflt) -> std::string
            {
                const std::vector<std::string>* v = literalEntry(e, key);
                if (!v || v->empty())
                {
                    if (required)
                    {
                        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
                    }
                    return dflt;
                }
                return v->back();
            };
            // dict.get<bool>: a Switch word or 0/1 (OpenFOAM writes the two as 0 and 1)
            const auto requiredBool = [&](const std::string& key) -> bool
            {
                const std::string v = word(key, true, "");
                try
                {
                    const std::vector<std::string>* lv = literalEntry(e, key);
                    return FoamDict::switchAt(v, key, lv && e.leafQuoted(lv), lv ? e.leafSign(lv) : 0);
                }
                catch (const std::exception& ex)
                {
                    throw std::runtime_error(who + ex.what() + " (" + where + ").");
                }
            };
            ActiveBaffleVelocityPatchField::Controls c;
            c.pressureForce = pressureForce;
            c.pName = word("p", false, "p");
            c.cyclicPatch = word("cyclicPatch", true, "");
            c.openFraction = requiredScalarEntry(e, "openFraction", who, where);
            c.openingTime = requiredScalarEntry(e, "openingTime", who, where);
            c.maxOpenFractionDelta = requiredScalarEntry(e, "maxOpenFractionDelta", who, where);
            if (pressureForce)
            {
                c.minThresholdValue = requiredScalarEntry(e, "minThresholdValue", who, where);
                c.forceBased = requiredBool("forceBased");
                c.opening = requiredBool("opening");
            }
            else
            {
                // dict.get<label>: a whole number
                const std::string o = word("orientation", true, "");
                std::size_t used = 0;
                long v = 0;
                try
                {
                    v = std::stol(o, &used);
                }
                catch (const std::exception&)
                {
                    used = 0;
                }
                if (used != o.size() || o.empty())
                {
                    throw std::runtime_error(who + "entry 'orientation' is not a label (" + where + ").");
                }
                c.orientation = static_cast<label>(v);
            }
            // the drivers that carry it hand it their own p; another name would be another field
            if (c.pName != "p")
            {
                throw std::runtime_error(who + "names `p " + c.pName + "`; brae hands it the solver's own p.");
            }
            return std::make_unique<ActiveBaffleVelocityPatchField>(p, std::move(c));
        }
        else
        {
            throw std::runtime_error(who + "it is a vector condition, on a velocity field.");
        }
    }
    if (d.type == "fixedJump" || d.type == "uniformJump")
    {
        // fixedJump and uniformJump (JumpCyclicSpec): a jump cyclic on p, carried by DeviceSimpleSolver on the pair its
        // driver does not couple on the host. A vector jump (fixedJump on U, say) is not carried by any driver.
        const std::string who = "brae: " + d.type + " on patch " + p.name;
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(pressureFamilyCarried() & carriesJumpCyclic))
            {
                throw std::runtime_error(
                    who + " is a jump cyclic whose jump this driver does not carry: simpleFoam's, pimpleFoam's and "
                    "rhoSimpleFoam's default paths carry it on p (DeviceSimpleSolver), interFoam on p_rgh, and no other "
                    "driver does. Refused rather than run as the plain cyclic.");
            }
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor "
                    "(fixedJumpFvPatchField.C:136-213), are not ported.");
            JumpCyclicSpec s;
            s.ami = false;          // a cyclic's jump (jumpCyclicFvPatchField); the AMI's are built above
            if (d.type == "fixedJump")
            {
                s.kind = JumpCyclicSpec::Kind::Fixed;
                const std::size_t nf = static_cast<std::size_t>(p.size);
                if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                    throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.jumpValues.size())
                                             + " values on a patch of " + std::to_string(nf) + " faces.");
                s.hasJump = d.hasJump;
                if (d.hasJump)
                {
                    s.fileJump = d.jumpIsUniform ? std::vector<scalar>(nf, d.jumpUniform) : d.jumpValues;
                }
            }
            else
            {
                s.kind = JumpCyclicSpec::Kind::Uniform;
                if (!d.fanUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
                s.table = d.fanJumpTable;
                s.hasTable = d.hasFanJumpTable;
                // without a `value` the constructor evaluates the patch (uniformJumpFvPatchField.C:77-80), and
                // coupledFvPatchField::evaluate runs updateCoeffs first: the jump is the table at the start time from
                // the field's construction, where with a `value` it is zero until the first updateCoeffs
                if (!d.hasValue && d.hasFanJumpTable)
                {
                    s.hasJump = true;
                    s.fileJump.assign(static_cast<std::size_t>(p.size), d.fanJumpTable.value(pressureFamilyStartTime()));
                }
            }
            // a pair the driver couples on the host (interFoam's): the owner's entries checked here, the device solver's
            // pair loop checks them for the placeholder
            if (p.coupled)
            {
                // fixedJump and uniformJump refCast the patch to a cyclicFvPatch (jumpCyclicFvPatchField), which a
                // cyclicAMI is not: OpenFOAM stops at construction
                if (p.type == "cyclicAMI")
                    throw std::runtime_error(who + " sits on a cyclicAMI patch; OpenFOAM's jump cyclic refuses it at "
                                             "construction (fixedJumpAMI and uniformJumpAMI are the AMI's). Refused.");
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Fixed && !s.hasJump)
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpFvPatchField.C:87).");
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Uniform && !s.hasTable)
                    throw std::runtime_error(who + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                                             "(uniformJumpFvPatchField.C:75).");
                return std::make_unique<JumpCyclicPatchField>(p, std::move(s));
            }
            return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is a jump of a non-scalar field. A jump cyclic is carried on p only "
                                     "(DeviceSimpleSolver); refused rather than run as the plain cyclic.");
        }
    }
    if (d.type == "porousBafflePressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: porousBafflePressure on patch " + p.name;
            // DeviceSimpleSolver's drivers (carriesJumpCyclic): the pair is carried on the device, the host patch a
            // placeholder with the spec. The checks below are the coupled path's, on the entries OpenFOAM reads.
            if (!p.coupled && (pressureFamilyCarried() & carriesJumpCyclic))
            {
                if (!d.baffleUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
                if (!d.hasBaffleD || !d.hasBaffleI || !d.hasBaffleLength)
                    throw std::runtime_error(
                        who + " needs `D`, `I` and `length`; OpenFOAM reads all three without a default "
                        "(porousBafflePressureFvPatchField.C:61-63).");
                // without `value` the constructor evaluates the patch (:66-71), whose updateCoeffs looks up `phi` and the
                // turbulence model, which the solver creates after p: OpenFOAM stops there
                if (!d.hasValue)
                    throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch "
                                             "before `phi` exists and stops.");
                if (d.hasJumpRelax || d.hasMinJump)
                    throw std::runtime_error(
                        who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, "
                        "are not ported.");
                if (d.phiName != "phi")
                    throw std::runtime_error(who + " names `phi " + d.phiName + "`; only the solver's `phi` is ported.");
                if (!d.flowRateRhoName.empty() && d.flowRateRhoName != "rho")
                    throw std::runtime_error(who + " names `rho " + d.flowRateRhoName + "`; only the solver's `rho` is "
                                             "ported.");
                JumpCyclicSpec s;
                s.kind = JumpCyclicSpec::Kind::Porous;
                s.ami = false;      // porousBafflePressure is a fixedJump, over a cyclic only
                s.D = d.baffleD;
                s.I = d.baffleI;
                s.length = d.baffleLength;
                s.uniformJump = d.uniformJump;
                return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
            }
            if (!p.coupled)
                throw std::runtime_error(
                    who + " needs the cyclic pair it sits on COUPLED, and this patch is not (its mesh type is `"
                    + p.type + "`, or the driver never attached the coupling). It is ported in interFoam's "
                    "host loop only; refused rather than run as a wall.");
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            if (!d.hasBaffleD || !d.hasBaffleI || !d.hasBaffleLength)
                throw std::runtime_error(
                    who + " needs `D`, `I` and `length`; OpenFOAM reads all three without a default "
                    "(porousBafflePressureFvPatchField.C:68-70).");
            if (p.owner && !d.hasJump)
                throw std::runtime_error(
                    who + " has no `jump` entry, which OpenFOAM reads MUST_READ on the owner side "
                    "(fixedJumpFvPatchField.C:75).");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, "
                    "are not ported.");
            if (d.phiName != "phi")
                throw std::runtime_error(
                    who + " names `phi " + d.phiName + "`. A MASS flux is divided by rho before the jump "
                    "is formed (porousBafflePressureFvPatchField.C:136-139); only the volumetric `phi` "
                    "is ported.");
            if (!d.flowRateRhoName.empty() && d.flowRateRhoName != "rho")
                throw std::runtime_error(
                    who + " names `rho " + d.flowRateRhoName + "`, and interFoam's density field is `rho`.");
            const std::size_t nf = static_cast<std::size_t>(p.size);
            if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                throw std::runtime_error(
                    who + " has a `jump` of " + std::to_string(d.jumpValues.size()) + " values on a patch of "
                    + std::to_string(nf) + " faces.");
            const std::vector<scalar> readJump = (d.hasJump && !d.jumpIsUniform)
                                               ? d.jumpValues
                                               : std::vector<scalar>(nf, d.jumpUniform);
            return std::make_unique<PorousBafflePressurePatchField>(p, d.baffleD, d.baffleI, d.baffleLength,
                                                                    d.uniformJump, readJump);
        }
        else
        {
            throw std::runtime_error("brae: porousBafflePressure on patch " + p.name + " is a SCALAR condition.");
        }
    }
    // U10: the p_rgh conditions that turn a pressure into p_rgh at the patch (PrghFixedPressurePatchField). p and p0 are
    // scalarFields, `uniform` or `nonuniform` (Field.C:214-267); prghPressure and prghTotalPressure name rho (and U,
    // phi) with defaults (prghPressureFvPatchScalarField.C:58, prghTotalPressureFvPatchScalarField.C:59-61);
    // alphaFixedPressure looks up `rho` (alphaFixedPressureFvPatchScalarField.C:141). brae hands them interFoam's own.
    if (d.type == "prghPressure" || d.type == "prghTotalPressure" || d.type == "alphaFixedPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it reads the mixture's rho and g at every update, which interFoam's "
                                         "p_rgh carries and this solver does not.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::vector<std::string> names = d.type == "prghTotalPressure"
                                                 ? std::vector<std::string>{"rho", "U", "phi"}
                                                 : (d.type == "prghPressure" ? std::vector<std::string>{"rho"}
                                                                             : std::vector<std::string>{});
            for (const std::string& k : names)
            {
                const std::vector<std::string>* w = literalEntry(e, k);
                if (w && !(w->size() == 1 && (*w)[0] == k))
                {
                    throw std::runtime_error(who + "it names `" + k + "` other than `" + k + "`; brae hands it "
                                             "interFoam's own " + k + " only.");
                }
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> pRef;
            if (d.type == "prghTotalPressure")
            {
                if (!d.hasP0)
                {
                    throw std::runtime_error(who + "Required entry 'p0' missing (prghTotalPressureFvPatchScalarField.C:59).");
                }
                if (d.totalRefKey != "p0")
                {
                    throw std::runtime_error(who + "`p0` is not `uniform` or `nonuniform`: it is a scalarField, and "
                                             "OpenFOAM stops on any other form (Field.C:214-267).");
                }
                pRef = d.inletUniform ? std::vector<scalar>(n, d.inletUniformValue) : d.inletValues;
            }
            else
            {
                if (d.prghPForm.empty())
                {
                    throw std::runtime_error(who + "Required entry 'p' missing (" + d.type + "FvPatchScalarField.C).");
                }
                if (d.prghPForm != "uniform" && d.prghPForm != "nonuniform")
                {
                    throw std::runtime_error(who + "`p` begins `" + d.prghPForm + "`: it is a scalarField, `uniform` or "
                                             "`nonuniform`, and OpenFOAM stops on any other form (Field.C:214-267).");
                }
                pRef = d.prghPForm == "uniform" ? std::vector<scalar>(n, d.prghP)
                                                : (d.prghPListUniform ? std::vector<scalar>(n, d.prghPListUniformValue)
                                                                      : d.prghPList);
            }
            if (pRef.size() != n)
            {
                throw std::runtime_error(who + "its pressure has " + std::to_string(pRef.size()) + " values for "
                                         + std::to_string(n) + " faces.");
            }
            std::vector<scalar> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            }
            const PrghFixedPressurePatchField::Form form =
                d.type == "prghPressure" ? PrghFixedPressurePatchField::Form::Prgh
                                         : (d.type == "prghTotalPressure" ? PrghFixedPressurePatchField::Form::PrghTotal
                                                                          : PrghFixedPressurePatchField::Form::AlphaFixed);
            return std::make_unique<PrghFixedPressurePatchField>(p, form, std::move(pRef), std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    // phaseHydrostaticPressure: phaseFraction (default `alpha`), rho, pRefValue and pRefPoint read with no default
    // (phaseHydrostaticPressureFvPatchScalarField.C:66-69)
    if (d.type == "phaseHydrostaticPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: phaseHydrostaticPressure on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it reads the phase fraction and g at every update, which interFoam's "
                                         "p_rgh carries and this solver does not.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::string where = "phaseHydrostaticPressureFvPatchScalarField.C:66-69";
            const std::vector<std::string>* pf = literalEntry(e, "phaseFraction");
            if (pf && pf->size() != 1)
            {
                throw std::runtime_error(who + "`phaseFraction` is not one word.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            }
            return std::make_unique<PhaseHydrostaticPressurePatchField>(
                p,
                pf ? (*pf)[0] : std::string("alpha"),
                requiredScalarEntry(e, "rho", who, where),
                requiredScalarEntry(e, "pRefValue", who, where),
                requiredVectorEntry(e, "pRefPoint", who, where),
                std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: phaseHydrostaticPressure on patch " + p.name
                                     + " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    // interstitialInletVelocity: `value` read (a fixedValue's dictionary constructor), inletVelocity a vectorField
    // and alpha (default `alpha`) (interstitialInletVelocityFvPatchVectorField.C:72-75)
    if (d.type == "interstitialInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: interstitialInletVelocity on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it divides by the phase fraction at every update, which interFoam's "
                                         "U carries and this solver does not.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue && n > 0)
            {
                throw std::runtime_error(who + "Required entry 'value' missing: it is constructed as a fixedValue, "
                                         "whose `value` is mandatory (interstitialInletVelocityFvPatchVectorField.C:72).");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::vector<std::string>* iv = literalEntry(e, "inletVelocity");
            if (!iv && n > 0)
            {
                throw std::runtime_error(who + "Required entry 'inletVelocity' missing "
                                         "(interstitialInletVelocityFvPatchVectorField.C:73).");
            }
            std::vector<vector> inletVelocity;
            if (iv)
            {
                if (iv->empty() || (*iv)[0] != "uniform")
                {
                    throw std::runtime_error(who + "`inletVelocity` is not `uniform (x y z)`; brae reads that form of "
                                             "the vectorField only.");
                }
                inletVelocity.assign(n, requiredVectorEntry(e, "inletVelocity", who, "a uniform vectorField"));
            }
            const std::vector<std::string>* an = literalEntry(e, "alpha");
            if (an && an->size() != 1)
            {
                throw std::runtime_error(who + "`alpha` is not one word.");
            }
            std::vector<vector> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<vector>(n, d.uniformValue) : d.values;
            }
            return std::make_unique<InterstitialInletVelocityPatchField>(
                p,
                std::move(inletVelocity),
                an ? (*an)[0] : std::string("alpha"),
                std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: interstitialInletVelocity on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "prghPermeableAlphaTotalPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!d.prghPUnsupported.empty())
                throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                    " gives `p` as `" + d.prghPUnsupported + "`. It is a PatchFunction1; brae reads "
                    "`uniform <value>` and a bare value, and refuses anything that varies.");
            if (!d.hasPrghP)
                throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                    " has no `p` entry, which OpenFOAM's PatchFunction1::New makes mandatory.");
            std::vector<scalar> readValue;
            if (d.hasValue)
            {
                readValue = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                           : d.values;
            }
            return std::make_unique<PrghPermeableAlphaTotalPressurePatchField>(
                p, d.prghP, d.vhAlphaName.empty() ? std::string("none") : d.vhAlphaName,
                d.hasAlphaMin ? d.alphaMin : scalar(1), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                                     " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    if (d.type == "outletPhaseMeanVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasOpmvUmean || d.vhAlphaName.empty())
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    " needs both `Umean` and `alpha` (OpenFOAM reads both without a default, "
                    "outletPhaseMeanVelocityFvPatchVectorField.C:74-75).");
            // OpenFOAM extrapolates the face cells when `value` is absent (.C:83-86), which this factory,
            // holding no cells, cannot; refused by name rather than started from zero
            if (!d.hasValue)
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    " has no `value`; OpenFOAM would start from the face cells, which brae's factory cannot.");
            std::vector<vector> v = d.valueUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                                   : d.values;
            if (v.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    ": its `value` has " + std::to_string(v.size()) + " entries for " + std::to_string(p.size)
                    + " faces.");
            return std::make_unique<OutletPhaseMeanVelocityPatchField>(p, d.opmvUmean, d.vhAlphaName, std::move(v));
        }
        else
        {
            throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "variableHeightFlowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasVhFlowRate || d.vhAlphaName.empty())
                throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                    " needs both `flowRate` and `alpha` (OpenFOAM reads both without a default).");
            if (!d.hasValue)
                throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                    " has no `value`. It is constructed as a fixedValue, whose `value` is mandatory.");
            return std::make_unique<VariableHeightFlowRateInletVelocityPatchField>(
                p, d.vhFlowRateFunction1, d.vhAlphaName, d.valueUniform, d.uniformValue, d.values);
        }
        else
        {
            throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "variableHeightFlowRate")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!d.hasLowerBound || !d.hasUpperBound)
                throw std::runtime_error("brae: variableHeightFlowRate on patch " + p.name +
                    " needs both `lowerBound` and `upperBound` (OpenFOAM reads both without a default).");
            std::vector<scalar> readValue;
            if (d.hasValue)
            {
                readValue = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                           : d.values;
            }
            return std::make_unique<VariableHeightFlowRatePatchField>(p, d.lowerBound, d.upperBound, readValue);
        }
        else
        {
            throw std::runtime_error("brae: variableHeightFlowRate on patch " + p.name +
                                     " is a PHASE-FRACTION condition and the field is not a scalar.");
        }
    }
    if (d.type == "flowRateOutletVelocity" || d.type == "matchedFlowRateOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (d.type == "flowRateOutletVelocity")
            {
                if (!d.hasFlowRate)
                {
                    throw std::runtime_error(who + " has neither 'volumetricFlowRate' nor 'massFlowRate' (OpenFOAM "
                                             "stops the same way, flowRateOutletVelocityFvPatchVectorField.C:79-85).");
                }
                // `rho <name>` this solver does not register: the constant rhoOutlet (.C:207-217); one it carries: that
                // field's patch values (.C:199-205)
                const FlowRateDensity rd = flowRateDensity(p, d, d.rhoOutlet, "rhoOutlet");
                if (rd.constant > 0)
                {
                    return makeScaledProfileVelocity(p, d, ScaledProfileKind::Outlet, false, d.rhoOutlet, rd.constant);
                }
                const bool isMass = d.flowRateIsMass && d.flowRateRhoName != "none";
                return makeScaledProfileVelocity(p, d, ScaledProfileKind::Outlet, isMass, d.rhoOutlet, 1, rd.field);
            }
            if (d.inletPatchName.empty())
            {
                throw std::runtime_error(who + " has no `inletPatch`, which OpenFOAM requires "
                                         "(matchedFlowRateOutletVelocityFvPatchVectorField.C:59).");
            }
            if (!d.matchedVolumetric && d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + " asks for density field '" + d.flowRateRhoName + "'; brae looks up "
                                         "the registered 'rho' only.");
            }
            return makeScaledProfileVelocity(p, d, ScaledProfileKind::MatchedOutlet, !d.matchedVolumetric, -1.0);
        }
        else throw std::runtime_error("brae: " + d.type + " is a velocity (vector) condition");
    }
    if (d.type == "flowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasFlowRate)
                throw std::runtime_error("brae: flowRateInletVelocity on patch " + p.name +
                    " has neither 'volumetricFlowRate' nor 'massFlowRate' (OF fails the same way).");
            // `rho none;` takes OpenFOAM's volumetric branch whatever the rate was called
            // (flowRateInletVelocityFvPatchVectorField.C:208: `volumetric_ || rhoName_ == "none"` -> updateValues(one{})).
            // `rho <name>` this solver does not register: the constant rhoInlet (.C:223-233), the volumetric update at
            // the rate F/rhoInlet; one the driver carries: that field's patch values (.C:215-221); any other registered
            // one is refused (flowRateDensity)
            const FlowRateDensity rd = flowRateDensity(p, d, d.rhoInlet, "rhoInlet");
            const scalar rhoConst = rd.constant;
            const bool isMass = d.flowRateIsMass && d.flowRateRhoName != "none" && !(rhoConst > 0);
            // `extrapolateProfile true`: the cells' profile scaled to the rate (ScaledProfileVelocityPatchField), for a
            // constant rate and a read value only
            if (d.extrapolateProfile)
            {
                return makeScaledProfileVelocity(p, d, ScaledProfileKind::InletExtrapolated, isMass, d.rhoInlet,
                                                 rhoConst > 0 ? rhoConst : scalar(1), rd.field);
            }
            if (rhoConst > 0)
            {
                const Function1 f = d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1;
                if (!f.isConstant())
                {
                    throw std::runtime_error("brae: flowRateInletVelocity on patch " + p.name + " gives its mass rate as "
                                             "a " + std::string(f.typeName()) + " over the constant rhoInlet of `rho "
                                             + d.flowRateRhoName + "`; brae takes a constant rate there.");
                }
                return std::make_unique<FlowRateInletVelocityPatchField>(
                    p,
                    Function1::constant(f.value(0) / rhoConst),
                    false,
                    d.rhoInlet,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
            }
            // The Function1 the reader built -- `constant` or `coded`. A PatchFieldData assembled by hand
            // (the harnesses) carries only the number, which is the constant it always meant.
            auto fr = std::make_unique<FlowRateInletVelocityPatchField>(
                p,
                d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1,
                isMass,
                d.rhoInlet,
                d.valueUniform,
                d.uniformValue,
                d.values);
            fr->setDensityField(rd.field);
            return fr;
        }
        else throw std::runtime_error("brae: flowRateInletVelocity is a velocity (vector) BC");
    }
    if (d.type == "surfaceNormalFixedValue" || d.type == "uniformNormalFixedValue")   // U_b = refValue(scalar) * n
    {
        // OF takes a full PatchFunction1 here, sampled every updateCoeffs
        // (surfaceNormalFixedValueFvPatchVectorField.C). The reader marks the forms brae cannot
        // evaluate; building past the mark used an EMPTY value array, so every face got U_b = 0*n --
        // a silent zero inlet. The class comment said "any Function1 is ignored" and nothing enforced
        // it: the unhonoured-contract pattern this tree keeps finding.
        if (d.unsupportedFunction1 == "ramp")
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " with a time `ramp`, which this driver does not "
                "apply at every update (only simpleFoam's default driver does, on surfaceNormalFixedValue). "
                "Running would hold U_b at refValue*n with no ramp.");
        if (!d.unsupportedFunction1.empty())
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " with a "
                + (d.type == "surfaceNormalFixedValue" ? "refValue" : "uniformValue") + " brae cannot "
                "evaluate ('" + d.unsupportedFunction1 + "'). Only uniform/constant/nonuniform forms "
                "are implemented; running would set U_b = 0*n on every face where the case prescribed "
                "a variation. Replace it with a constant.");
        // OF refuses the missing entry too (PatchFunction1::New reads it unconditionally); without
        // this the same zero-inlet substitution arrives through a typo instead of a table.
        if (!d.hasNormalRef)
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " without the "
                + (d.type == "surfaceNormalFixedValue" ? "refValue" : "uniformValue") + " entry "
                "OpenFOAM requires. Building would silently run U_b = 0.");
        if constexpr (std::is_same_v<T, vector>)
        {
            auto sn = std::make_unique<SurfaceNormalFixedValuePatchField>(p, d.normalRefUniform, d.normalRefUniformValue, d.normalRefValues);
            // uniformNormalFixedValue keeps its `value` entry until the first update (see setStartValue)
            if (d.type == "uniformNormalFixedValue" && d.hasValue)
            {
                if (d.valueUniform)
                {
                    sn->setStartValue(std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue));
                }
                else if (d.values.size() == static_cast<std::size_t>(p.size))
                {
                    sn->setStartValue(d.values);
                }
                else
                {
                    // readValueEntry assigns the list at the patch's size (fvPatchField.C:47-52, Field::assign), which
                    // fails on another
                    throw std::runtime_error("brae: uniformNormalFixedValue on patch " + p.name + " has a `value` of "
                                             + std::to_string(d.values.size()) + " values for "
                                             + std::to_string(p.size) + " faces. OpenFOAM refuses this too.");
                }
            }
            return sn;
        }
        else throw std::runtime_error("brae: surfaceNormalFixedValue/uniformNormalFixedValue is a velocity (vector) BC");
    }
    if (d.type == "timeVaryingMappedFixedValue")   // boundaryData profile mapped (planar by default) -> fixedValue
    {
        // Keys the steady scope cannot honour were MARKED by the reader; refusing here names them.
        if (!d.mapUnsupported.empty())
            throw std::runtime_error(
                "brae: timeVaryingMappedFixedValue on patch '" + p.name + "' uses `" +
                d.mapUnsupported + "`, which brae's steady mapping does not implement "
                "(MappedFile.C carries the semantics). Refusing rather than mapping a different "
                "profile under the case's keys.");
        // filter engages only as the PAIR (MappedFile.C:79-83); either key alone is inert in OF too.
        if (d.mapFilterSweeps >= 1 && d.mapFilterRadius > 0.0)
            throw std::runtime_error(
                "brae: timeVaryingMappedFixedValue on patch '" + p.name + "' engages the "
                "filterRadius/filterSweeps smoothing pair, which brae does not implement.");
        if (d.hasMapData)
        {
            // the dictionary's `value`, the start-up value OpenFOAM keeps until the first update (see the class)
            std::vector<T> startValue;
            if (d.hasValue && d.valueUniform)
            {
                startValue.assign(static_cast<std::size_t>(p.size), d.uniformValue);
            }
            else if (d.hasValue && d.values.size() == static_cast<std::size_t>(p.size))
            {
                startValue = d.values;
            }
            auto tv = std::make_unique<TimeVaryingMappedPatchField<T>>(
                p, d.mapPoints, d.mapValues, d.mapMethodNearest, d.mapPerturb, d.hasMapOffset, d.mapOffsetValue,
                startValue, d.mapSetAverage, d.mapAverage);
            // more than one boundaryData time, on a field whose driver interpolates it at every update (the reader read
            // the table only there, timeVaryingMappedTableFields)
            if (!d.mapTimes.empty())
            {
                tv->setTimeTable(d.mapTimes, d.mapTimeValues, d.mapStartTime, d.mapTimeAverages);
            }
            return tv;
        }
        // No mapped data: OF would FATAL here (the `value` entry is only the initial field, not a substitute for
        // boundaryData). Throw rather than silently degrade to fixedValue/zeroGradient -- masks a misconfigured case.
        throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + p.name +
            "' has no boundaryData (constant/boundaryData/" + p.name + "); OF requires it -- not falling back silently");
    }
    // The file's own `value`, expanded per face; empty when the entry is absent. The mixed family's
    // dictionary constructors keep it verbatim (readValueEntry) and it is NOT their refValue.
    auto readValueOf = [&]() -> std::vector<T>
    {
        if (!d.hasValue) return {};
        if (d.valueUniform) return std::vector<T>(p.size, d.uniformValue);
        if (d.values.size() == static_cast<std::size_t>(p.size)) return d.values;
        return {};
    };
    // inletOutlet, outletInlet and the freestream family keep their reference value in one slot here, but OpenFOAM's
    // dictionary constructors each read it under their own key -- Field<Type>("inletValue"), ("outletValue"),
    // freestreamValue (inletOutletFvPatchField.C, outletInletFvPatchField.C, freestreamFvPatchField.C:73-80,
    // freestreamPressure/VelocityFvPatch*Field.C) -- and stop on the others with "Required entry ... missing". The reader
    // put any of the three in the slot, so a patch carrying another type's key ran on it. Refused by name instead
    auto requireInletKey = [&](const char* want)
    {
        if (!d.inletKey.empty() && d.inletKey != want)
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `" + d.type + "`, whose reference value OpenFOAM reads from `" + want
                + "`, but it gives `" + d.inletKey + "`. OpenFOAM refuses that (Required entry '" + want + "' missing); "
                "refusing rather than reading it as the other key.");
    };
    // turbulentDigitalFilterInlet: the dictionary constructor (turbulentDigitalFilterInletFvPatchField.C:241-290 and
    // IntegralScaleBox.C:541-588) reads n, L, fsm, kernelType, an AMIMethod and the `mean` and `R` PatchFunction1s, and
    // seeds the box's Random with time(0). Its sub-dictionaries are not in PatchFieldData, so the entry is read again
    if (d.type == "turbulentDigitalFilterInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `turbulentDigitalFilterInlet` on a field that is not a velocity. brae "
                "ports the vector form only; refusing rather than freezing a scalar inlet.");
        }
        else
        {
            const std::string who = "brae: turbulentDigitalFilterInlet patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            cpu::dfm::Spec spec;
            // coordinateSystem (IntegralScaleBox.C:53-56): OpenFOAM writes the one it computed, so every restart carries
            // one. The cartesian type with an `axes` rotation is read as coordinateSystem::assign and axes::read do
            // (coordinateSystem.C:72-130, axesRotation.C:156-200); any other form is refused by name
            if (e->found("coordinateSystem") && !e->subDict("coordinateSystem"))
            {
                throw std::runtime_error(who + "a `coordinateSystem` given by name (a reference to a constant/"
                                         "coordinateSystems entry) is not ported.");
            }
            if (const FoamDict* cs = e->subDict("coordinateSystem"))
            {
                const std::string type = cs->wordOr("type", "cartesian");
                const FoamDict* rot = cs->subDict("rotation");
                if (type != "cartesian" || !rot || rot->wordOr("type", "") != "axes")
                {
                    throw std::runtime_error(who + "a `coordinateSystem` other than a cartesian one with an `axes` rotation "
                                             "sub-dictionary is not ported.");
                }
                auto vec = [&](const FoamDict* d, const char* key) -> std::optional<vector>
                {
                    if (!d->found(key))
                    {
                        return std::nullopt;
                    }
                    const std::vector<scalar> v = d->scalarListOr(key, {});
                    if (v.size() != 3)
                    {
                        throw std::runtime_error(who + "coordinateSystem entry `" + key + "` is not a vector");
                    }
                    return vector{v[0], v[1], v[2]};
                };
                const std::optional<vector> origin = vec(cs, "origin");
                spec.origin = origin ? *origin : vector{0, 0, 0};
                const std::optional<vector> e1 = vec(rot, "e1");
                const std::optional<vector> e2 = vec(rot, "e2");
                const std::optional<vector> e3 = vec(rot, "e3");
                const std::optional<vector> ax = vec(rot, "axis");
                const std::optional<vector> dir = vec(rot, "direction");
                if (e1 && e2)
                {
                    spec.axis1 = *e1;
                    spec.axis2 = *e2;
                    spec.order = 0;
                }
                else if (e2 && e3)
                {
                    spec.axis1 = *e2;
                    spec.axis2 = *e3;
                    spec.order = 1;
                }
                else if (e3 && e1)
                {
                    spec.axis1 = *e3;
                    spec.axis2 = *e1;
                    spec.order = 2;
                }
                else if (ax && dir)
                {
                    spec.axis1 = *ax;
                    spec.axis2 = *dir;
                    spec.order = 2;
                }
                else
                {
                    throw std::runtime_error(who + "coordinateSystem rotation: No entries of the type (e1, e2) or (e2, e3) "
                                             "or (e3, e1) found (axesRotation.C:195-199)");
                }
                spec.hasCsys = true;
            }
            if (e->wordOr("AMIMethod", "faceAreaWeightAMI") != "faceAreaWeightAMI")
            {
                throw std::runtime_error(who + "AMIMethod `" + e->wordOr("AMIMethod", "") + "`: brae ports "
                                         "faceAreaWeightAMI only.");
            }
            // AMIInterpolation's own entries, which the patch dictionary may carry (AMIInterpolation.C:556-570): the
            // defaults are the ported ones
            if (!e->switchOr("requireMatch", true) || !e->switchOr("reverseTarget", true)
             || e->scalarOr("lowWeightCorrection", -1) > 0 || !e->switchOr("restartUncoveredSourceFace", true))
            {
                throw std::runtime_error(who + "an AMI entry other than its default (requireMatch true, reverseTarget "
                                         "true, lowWeightCorrection off, restartUncoveredSourceFace true) is not ported.");
            }
            const std::vector<scalar> n = e->scalarListOr("n", {});
            if (n.size() != 2)
            {
                throw std::runtime_error(who + "`n` must be two labels (Vector2D<label>)");
            }
            spec.nx = static_cast<label>(n[0]);
            spec.ny = static_cast<label>(n[1]);
            const std::vector<scalar> L = e->scalarListOr("L", {});
            if (L.size() != 9)
            {
                throw std::runtime_error(who + "`L` must be a tensor (nine values) for a velocity");
            }
            for (int k = 0; k < 9; ++k)
            {
                spec.L[static_cast<std::size_t>(k)] = L[static_cast<std::size_t>(k)];
            }
            spec.fsm = e->switchOr("fsm", false);
            const std::string kernel = e->wordOr("kernelType", "Gaussian");
            if (kernel != "Gaussian" && kernel != "exponential")
            {
                throw std::runtime_error(who + "kernelType `" + kernel + "` is not one of Gaussian, exponential "
                                         "(IntegralScaleBox.C:38-42)");
            }
            spec.gaussian = kernel == "Gaussian";
            // <case>/<time>/<field>: the boundaryData is under <case>/constant, the start time is the directory's
            const std::string timeDir = d.sourcePath.substr(0, d.sourcePath.rfind('/'));
            const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
            scalar startTime = 0;
            try
            {
                startTime = std::stod(timeDir.substr(timeDir.rfind('/') + 1));
            }
            catch (...)
            {
                throw std::runtime_error(who + "the field is not read from a time directory (" + timeDir + ")");
            }
            // `mean` and `R` in any of PatchFunction1::New's forms: the input's sub-dictionaries, or OpenFOAM's write
            // (`mean mappedFile;` + `meanCoeffs`), which a restart reads
            const FoamDict& meanDict = cpu::mappedFile::mappedFileCoeffs(*e, "mean", who);
            const FoamDict& RDict = cpu::mappedFile::mappedFileCoeffs(*e, "R", who);
            const std::vector<vector> Cf(p.Cf.begin(), p.Cf.begin() + p.size);
            std::vector<vector> mean = cpu::mappedFile::faceValues<vector>(caseDir, p.name, "mean", meanDict, Cf,
                                                                           startTime);
            std::vector<symmTensor> R = cpu::mappedFile::faceValues<symmTensor>(caseDir, p.name, "R", RDict, Cf,
                                                                                startTime);
            // IntegralScaleBox.C:556, rndGen_(time(0)): the seed is the clock's second, a label.
            // CONTROL BRAE_CONTROL_DFM_SEED_OFFSET=1: the next second's
            static const bool seedOffset = std::getenv("BRAE_CONTROL_DFM_SEED_OFFSET") != nullptr;
            const label seed = static_cast<label>(std::time(nullptr)) + (seedOffset ? 1 : 0);
            auto gen = std::make_shared<cpu::dfm::Generator>(spec, seed, std::move(mean), std::move(R));
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<TurbulentDigitalFilterInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                           std::move(gen));
        }
    }
    // turbulentInlet: the dictionary constructor (turbulentInletFvPatchField.C:49-67) reads fluctuationScale (required, of the
    // field's type), referenceField (a Field entry, required) and alpha (default 0.1), seeds its Random at 0, and keeps the
    // file's value, or referenceField when there is none
    if (d.type == "turbulentInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `turbulentInlet` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: turbulentInlet patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            if (!e->found("fluctuationScale"))
            {
                throw std::runtime_error(who + "Required entry 'fluctuationScale' missing (dict.get, .C:59).");
            }
            const std::vector<scalar> fs = e->scalarListOr("fluctuationScale", {});
            if (fs.size() != 3)
            {
                throw std::runtime_error(who + "`fluctuationScale` is not a vector of three components.");
            }
            if (!d.hasInletValue || d.inletKey != "referenceField")
            {
                throw std::runtime_error(who + "Required entry 'referenceField' missing (Field constructor, .C:60).");
            }
            std::vector<vector> ref = d.inletUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.inletUniformValue)
                                                     : d.inletValues;
            if (static_cast<label>(ref.size()) != p.size)
            {
                throw std::runtime_error(who + "`referenceField` has " + std::to_string(ref.size()) + " values for "
                                         + std::to_string(p.size) + " faces.");
            }
            const scalar alpha = e->scalarOr("alpha", 0.1);
            auto state = std::make_shared<cpu::turbulentInlet::State>(vector{fs[0], fs[1], fs[2]}, ref, alpha);
            if (!d.hasValue)
            {
                return std::make_unique<TurbulentFluctuationInletPatchField>(p, false, vector{0, 0, 0}, std::move(ref), std::move(state));
            }
            return std::make_unique<TurbulentFluctuationInletPatchField>(p, d.valueUniform, d.uniformValue, d.values, std::move(state));
        }
    }
    // mapped: mappedFixedValueFvPatchField's dictionary constructor reads the value (fixedValue's, required), and
    // mappedPatchFieldBase's (.C:340-390) `field` (default the field's own name), setAverage (default false), `average`
    // (required with setAverage) and, on a nearestCell patch, `interpolationScheme`
    // mappedField reads the same entries (mappedFieldFvPatchField.C:47-58, the same mappedPatchFieldBase constructor) and
    // mappedPatchBase's sampling keys beside them (mappedPatchBase.C:1322-1421), read below
    // ...and so do mappedFixedInternalValue and mappedFixedPushedInternalValue, whose dictionary constructors are mapped's
    // (mappedFixedInternalValueFvPatchField.C:67-75, mappedFixedPushedInternalValueFvPatchField.C:67-75)
    if (d.type == "mapped" || d.type == "mappedField" || d.type == "mappedFixedInternalValue"
        || d.type == "mappedFixedPushedInternalValue")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `" + d.type + "` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            // the patch's own keys, literally: FoamDict::find falls back to a regex key, and a written file's leaves (the
            // nonuniform lists) can match one -- a restart from OpenFOAM's write found a `field` that is not there
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            // the field's name, an old-time level's as its field's: OpenFOAM writes U_0's mapped patch with `field U`
            // (mappedPatchFieldBase.C:998-1003, writeEntryIfDifferent against the level's own name), which a backward
            // restart reads beside U
            std::string fieldName = d.sourcePath.substr(d.sourcePath.rfind('/') + 1);
            while (fieldName.size() > 2 && fieldName.compare(fieldName.size() - 2, 2, "_0") == 0)
            {
                fieldName.resize(fieldName.size() - 2);
            }
            const std::vector<std::string>* fieldKey = literal("field");
            if (fieldKey && !fieldKey->empty() && fieldKey->front() != fieldName)
            {
                throw std::runtime_error(who + "it samples another field (`field " + fieldKey->front() + "`), which is "
                                         "not ported: only the patch's own field.");
            }
            // interpolationScheme: kept as given, checked by the solver's sampler where the sampleMode is known (OpenFOAM
            // reads it under nearestCell only, mappedPatchFieldBase.C:384-387; on a nearestPatchFace patch it is never read)
            const std::vector<std::string>* schemeKey = literal("interpolationScheme");
            if (schemeKey && schemeKey->empty())
            {
                throw std::runtime_error(who + "`interpolationScheme` has no value.");
            }
            const std::string scheme = schemeKey ? schemeKey->front() : std::string();
            const bool setAverage = literal("setAverage") ? e->switchOr("setAverage", false) : false;
            vector average{0, 0, 0};
            if (setAverage)
            {
                if (!literal("average"))
                {
                    throw std::runtime_error(who + "Required entry 'average' missing (getAverage, mappedPatchFieldBase.C:42-45).");
                }
                const std::vector<scalar> a = e->scalarListOr("average", {});
                if (a.size() != 3)
                {
                    throw std::runtime_error(who + "`average` is not a vector of three components.");
                }
                average = vector{a[0], a[1], a[2]};
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            if (d.type == "mappedField")
            {
                // mappedPatchBase's dictionary constructor (mappedPatchBase.C:1322-1421): sampleMode required (:1331),
                // sampleRegion and samplePatch optional, the offset by offsetMode or by which of offset/offsets is given
                // (:1382-1420). Keys the samplers do not interpret are kept to be refused by name there
                MappedSampling sm;
                const std::vector<std::string>* mode = literal("sampleMode");
                if (!mode || mode->empty())
                {
                    throw std::runtime_error(who + "Required entry 'sampleMode' missing (mappedPatchBase.C:1331).");
                }
                sm.mode = mode->front();
                if (const std::vector<std::string>* r = literal("sampleRegion"))
                {
                    sm.region = r->empty() ? std::string() : r->front();
                }
                if (const std::vector<std::string>* sp = literal("samplePatch"))
                {
                    sm.patch = sp->empty() ? std::string() : sp->front();
                }
                if (const std::vector<std::string>* om = literal("offsetMode"))
                {
                    sm.offsetMode = om->empty() ? std::string() : om->front();
                }
                if (literal("offset"))
                {
                    const std::vector<scalar> o = e->scalarListOr("offset", {});
                    if (o.size() != 3)
                    {
                        throw std::runtime_error(who + "`offset` is not a vector of three components.");
                    }
                    sm.offset = vector{o[0], o[1], o[2]};
                    sm.hasOffset = true;
                }
                // offsetMode nonuniform's pointField and normal's distance (mappedPatchBase.C:1392-1405), read here
                // and applied by mapped::samplePoints
                if (const std::vector<std::string>* os = literal("offsets"))
                {
                    sm.offsets = readPointFieldEntry(*os, static_cast<std::size_t>(p.size), who, "offsets");
                    sm.hasOffsets = true;
                }
                if (const std::vector<std::string>* ds = literal("distance"))
                {
                    if (ds->size() != 1)
                    {
                        throw std::runtime_error(who + "`distance` is not a scalar.");
                    }
                    sm.distance = static_cast<scalar>(foamReadScalar(ds->front()));
                    sm.hasDistance = true;
                }
                for (const char* k : {"sampleWorld", "coupleGroup", "sampleDatabase", "sampleDatabasePath",
                                      "AMIMethod", "reverseTarget", "flipNormals"})
                {
                    if (sm.other.empty() && literal(k))
                    {
                        sm.other = k;
                    }
                }
                if (sm.other.empty() && e->subDict("surface"))
                {
                    sm.other = "surface";
                }
                // the AMI's keys (MappedSampling)
                if (const std::vector<std::string>* rm = literal("requireMatch"))
                {
                    if (rm->size() != 1)
                    {
                        throw std::runtime_error(who + "`requireMatch` is not a switch.");
                    }
                    sm.requireMatch = FoamDict::switchAt(rm->front(), "requireMatch", e->leafQuoted(rm), e->leafSign(rm));
                }
                for (const char* k : {"lowWeightCorrection", "maxDistance2", "minCosAngle", "triMode",
                                      "areaNormalisationMode", "restartUncoveredSourceFace"})
                {
                    if (sm.amiOther.empty() && literal(k))
                    {
                        sm.amiOther = k;
                    }
                }
                auto out = std::make_unique<MappedFieldPatchField>(p, d.valueUniform, d.uniformValue, d.values, setAverage,
                                                                   average, std::move(sm));
                out->setInterpolationScheme(scheme, schemeKey != nullptr);
                return out;
            }
            if (d.type == "mappedFixedInternalValue" || d.type == "mappedFixedPushedInternalValue")
            {
                auto out = std::make_unique<MappedInternalValuePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                           setAverage, average,
                                                                           d.type == "mappedFixedPushedInternalValue");
                out->setInterpolationScheme(scheme, schemeKey != nullptr);
                return out;
            }
            auto out = std::make_unique<MappedFixedValuePatchField>(p, d.valueUniform, d.uniformValue, d.values, setAverage,
                                                                    average);
            out->setInterpolationScheme(scheme, schemeKey != nullptr);
            return out;
        }
    }
    // mappedMixed and mappedMixedField (unit MAP2), on U. Both read mappedPatchFieldBase's entries (mappedPatchFieldBase.C:
    // 340-390: `field`, setAverage with `average`, `interpolationScheme` under nearestCell) and `weightField`
    // (mappedMixedFvPatchField.C:73, mappedMixedFieldFvPatchField.C:63). mappedMixed reads `value` (required) and, when the
    // file has them, mixed's three entries; otherwise refValue = value, refGrad 0, valueFraction 1 (.C:79-89).
    // mappedMixedField is mixed's dictionary constructor, the three entries required and `value` not read
    // (mixedFvPatchField.C:113-137), and mappedPatchBase's sampling keys (mappedPatchBase.C:1322-1421) as mappedField's.
    // setAverage is read and has no effect: mappedInternalField, which both updates call, does not apply it
    // (mappedPatchFieldBase.C:819-850; it is mappedField's, .C:784-802)
    if (d.type == "mappedMixed" || d.type == "mappedMixedField")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `" + d.type + "` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            // the patch's own keys, literally, as mapped's branch reads them
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            std::string fieldName = d.sourcePath.substr(d.sourcePath.rfind('/') + 1);
            while (fieldName.size() > 2 && fieldName.compare(fieldName.size() - 2, 2, "_0") == 0)
            {
                fieldName.resize(fieldName.size() - 2);
            }
            const std::vector<std::string>* fieldKey = literal("field");
            if (fieldKey && !fieldKey->empty() && fieldKey->front() != fieldName)
            {
                throw std::runtime_error(who + "it samples another field (`field " + fieldKey->front() + "`), which is "
                                         "not ported: only the patch's own field.");
            }
            if (literal("setAverage") && e->switchOr("setAverage", false) && !literal("average"))
            {
                throw std::runtime_error(who + "Required entry 'average' missing (getAverage, mappedPatchFieldBase.C:42-45).");
            }
            const std::vector<std::string>* wf = literal("weightField");
            const std::string weightField = (wf && !wf->empty()) ? wf->front() : std::string();
            MappedSampling sm;
            if (d.type == "mappedMixedField")
            {
                // mappedPatchBase's dictionary constructor, as mappedField's branch reads it
                const std::vector<std::string>* mode = literal("sampleMode");
                if (!mode || mode->empty())
                {
                    throw std::runtime_error(who + "Required entry 'sampleMode' missing (mappedPatchBase.C:1331).");
                }
                sm.mode = mode->front();
                if (const std::vector<std::string>* r = literal("sampleRegion"))
                {
                    sm.region = r->empty() ? std::string() : r->front();
                }
                if (const std::vector<std::string>* sp = literal("samplePatch"))
                {
                    sm.patch = sp->empty() ? std::string() : sp->front();
                }
                if (const std::vector<std::string>* om = literal("offsetMode"))
                {
                    sm.offsetMode = om->empty() ? std::string() : om->front();
                }
                if (literal("offset"))
                {
                    const std::vector<scalar> o = e->scalarListOr("offset", {});
                    if (o.size() != 3)
                    {
                        throw std::runtime_error(who + "`offset` is not a vector of three components.");
                    }
                    sm.offset = vector{o[0], o[1], o[2]};
                    sm.hasOffset = true;
                }
                // offsetMode nonuniform's pointField and normal's distance (mappedPatchBase.C:1392-1405), read here
                // and applied by mapped::samplePoints
                if (const std::vector<std::string>* os = literal("offsets"))
                {
                    sm.offsets = readPointFieldEntry(*os, static_cast<std::size_t>(p.size), who, "offsets");
                    sm.hasOffsets = true;
                }
                if (const std::vector<std::string>* ds = literal("distance"))
                {
                    if (ds->size() != 1)
                    {
                        throw std::runtime_error(who + "`distance` is not a scalar.");
                    }
                    sm.distance = static_cast<scalar>(foamReadScalar(ds->front()));
                    sm.hasDistance = true;
                }
                for (const char* k : {"sampleWorld", "coupleGroup", "sampleDatabase", "sampleDatabasePath",
                                      "AMIMethod", "reverseTarget", "flipNormals"})
                {
                    if (sm.other.empty() && literal(k))
                    {
                        sm.other = k;
                    }
                }
                if (sm.other.empty() && e->subDict("surface"))
                {
                    sm.other = "surface";
                }
                // the AMI's keys (MappedSampling)
                if (const std::vector<std::string>* rm = literal("requireMatch"))
                {
                    if (rm->size() != 1)
                    {
                        throw std::runtime_error(who + "`requireMatch` is not a switch.");
                    }
                    sm.requireMatch = FoamDict::switchAt(rm->front(), "requireMatch", e->leafQuoted(rm), e->leafSign(rm));
                }
                for (const char* k : {"lowWeightCorrection", "maxDistance2", "minCosAngle", "triMode",
                                      "areaNormalisationMode", "restartUncoveredSourceFace"})
                {
                    if (sm.amiOther.empty() && literal(k))
                    {
                        sm.amiOther = k;
                    }
                }
            }
            // interpolationScheme: required under nearestCell (mappedPatchFieldBase.C:384-387), which neither update can
            // sample from (mappedInternalField takes samplePolyPatch(), and a nearestCell map distributes cells, not the
            // sampled patch's faces); the solver refuses that mode by name, so only the entry's form is checked here
            if (const std::vector<std::string>* sk = literal("interpolationScheme"))
            {
                if (sk->empty())
                {
                    throw std::runtime_error(who + "`interpolationScheme` has no value.");
                }
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            auto perFace = [&](bool uni, const vector& uval, const std::vector<vector>& vals)
            {
                std::vector<vector> out(n, uni ? uval : vector{0, 0, 0});
                if (!uni)
                {
                    if (vals.size() != n)
                    {
                        throw std::runtime_error(who + "a list entry holds " + std::to_string(vals.size()) + " values for "
                                                 + std::to_string(n) + " faces.");
                    }
                    out = vals;
                }
                return out;
            };
            std::vector<scalar> vf(n, scalar(1));
            if (d.hasValueFraction && !d.vfUniform && d.vfValues.size() != n)
            {
                throw std::runtime_error(who + "`valueFraction` holds " + std::to_string(d.vfValues.size()) + " values for "
                                         + std::to_string(n) + " faces.");
            }
            const bool mixedEntries = d.hasRefValue && d.hasGradient && d.hasValueFraction;
            // mixedFvPatchField::readMixedEntries (mixedFvPatchField.C:33-79): a refValue asks for the other two; under
            // mappedMixedField all three are required
            if ((d.hasRefValue || d.type == "mappedMixedField") && !mixedEntries)
            {
                throw std::runtime_error(who + "Required entries:" + (d.hasRefValue ? "" : " 'refValue'")
                                         + (d.hasGradient ? "" : " 'refGradient'")
                                         + (d.hasValueFraction ? "" : " 'valueFraction'")
                                         + " : missing (mixedFvPatchField.C:58-75).");
            }
            if (mixedEntries)
            {
                vf.assign(n, d.vfUniform ? d.vfUniformValue : scalar(0));
                if (!d.vfUniform)
                {
                    vf = d.vfValues;
                }
            }
            std::vector<vector> readValue;
            std::vector<vector> refValue;
            if (d.type == "mappedMixed")
            {
                if (!d.hasValue)
                {
                    throw std::runtime_error(who + "Required entry 'value' : missing (mappedMixedFvPatchField.C:75).");
                }
                readValue = perFace(d.valueUniform, d.uniformValue, d.values);
                refValue = mixedEntries ? perFace(d.refValueUniform, d.refValueUniformValue, d.refValues) : readValue;
            }
            else
            {
                refValue = perFace(d.refValueUniform, d.refValueUniformValue, d.refValues);
            }
            auto mp = std::make_unique<MappedMixedPatchField>(p, std::move(refValue), std::move(readValue), std::move(vf),
                                                              d.type == "mappedMixedField", std::move(sm), weightField);
            if (mixedEntries)
            {
                mp->setRefGrad(perFace(d.gradientUniform, d.gradientUniformValue, d.gradientValues));
            }
            return mp;
        }
    }
    // mappedVelocityFlux (mappedVelocityFluxFixedValueFvPatchField.C:81-121): fixedValue's dictionary constructor (`value`
    // required) and `phi` (default phi). The flux it overwrites is the one `phi` names, the solver's own flux: another name
    // is refused by name
    if (d.type == "mappedVelocityFlux")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `mappedVelocityFlux` on a field that is not a velocity, "
                                     "which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: mappedVelocityFlux patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            for (const auto& l : e->leaves)
            {
                if (l.first == "phi" && (l.second.empty() || l.second.front() != "phi"))
                {
                    throw std::runtime_error(who + "`phi " + (l.second.empty() ? "" : l.second.front()) + "` names a flux "
                                             "brae does not keep; only the solver's `phi`.");
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<MappedVelocityFluxPatchField>(p, d.valueUniform, d.uniformValue, d.values);
        }
    }
    // outletMappedUniformInletHeatAddition (outletMappedUniformInletHeatAdditionFvPatchField.C:83-97, src/thermoTools): on
    // T, fixedValue's dictionary constructor (`value` required), the Function1 Q (a constant ported: `Q <v>;` or `Q constant
    // <v>;`), outletPatch (required), phi (default phi; another name refused) and TMin, TMax (defaults 0 and 5000)
    if (d.type == "outletMappedUniformInletHeatAddition")
    {
        if constexpr (!std::is_same_v<T, scalar>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `outletMappedUniformInletHeatAddition` on a field that "
                                     "is not a scalar, which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: outletMappedUniformInletHeatAddition patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            if (d.sourcePath.substr(d.sourcePath.rfind('/') + 1) != "T")
            {
                throw std::runtime_error(who + "it is ported on the temperature T only.");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            auto number = [&](const std::string& key, const std::string& x) -> scalar
            {
                char* end = nullptr;
                const double v = std::strtod(x.c_str(), &end);
                if (end == x.c_str() || *end != '\0')
                {
                    throw std::runtime_error(who + "`" + key + "` is `" + x + "`, not a number; only a constant is "
                                             "ported.");
                }
                return static_cast<scalar>(v);
            };
            const std::vector<std::string>* op = literal("outletPatch");
            if (!op || op->empty())
            {
                throw std::runtime_error(who + "Required entry 'outletPatch' missing (.C:94).");
            }
            if (const std::vector<std::string>* ph = literal("phi"))
            {
                if (ph->empty() || ph->front() != "phi")
                {
                    throw std::runtime_error(who + "`phi` names a flux brae does not keep; only the solver's `phi`.");
                }
            }
            if (e->subDict("Q") || e->subDict("QCoeffs"))
            {
                throw std::runtime_error(who + "`Q` is a Function1 dictionary; only a constant is ported.");
            }
            const std::vector<std::string>* q = literal("Q");
            if (!q || q->empty())
            {
                throw std::runtime_error(who + "Required entry 'Q' missing (Function1<scalar>::New, .C:93).");
            }
            std::vector<std::string> qt = *q;
            if (qt.front() == "constant")
            {
                qt.erase(qt.begin());
            }
            if (qt.size() != 1)
            {
                throw std::runtime_error(who + "`Q` is not a constant Function1; only a constant is ported.");
            }
            const scalar Q = number("Q", qt.front());
            scalar TMin = 0;
            scalar TMax = 5000;
            if (const std::vector<std::string>* t = literal("TMin"))
            {
                TMin = number("TMin", t->empty() ? std::string() : t->front());
            }
            if (const std::vector<std::string>* t = literal("TMax"))
            {
                TMax = number("TMax", t->empty() ? std::string() : t->front());
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<OutletHeatAdditionPatchField>(p, d.valueUniform, d.uniformValue, d.values, op->front(),
                                                                  Q, TMin, TMax);
        }
    }
    // mappedFlowRate (mappedFlowRateFvPatchVectorField.C:65-77): fixedValue's dictionary constructor (`value` required) and
    // the names nbrPhi, phi and rho, defaults phi, phi and rho. The solver's flux is the one `phi` names (a volumetric or a
    // mass flux by the solver, .C:144-177) and its density field rho, so another name would read a field brae does not
    // keep: refused by name
    if (d.type == "mappedFlowRate")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `mappedFlowRate` on a field that is not a velocity, "
                                     "which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: mappedFlowRate patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            const std::pair<const char*, const char*> names[] = {
                {"nbrPhi", "phi"},
                {"phi", "phi"},
                {"rho", "rho"},
            };
            for (const auto& key : names)
            {
                for (const auto& l : e->leaves)
                {
                    if (l.first == key.first && (l.second.empty() || l.second.front() != key.second))
                    {
                        throw std::runtime_error(who + "`" + key.first + " " + (l.second.empty() ? "" : l.second.front())
                                                 + "` names a field brae does not keep; only `" + key.second + "` is "
                                                 "ported.");
                    }
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<MappedFlowRatePatchField>(p, d.valueUniform, d.uniformValue, d.values);
        }
    }
    // outletMappedUniformInlet (outletMappedUniformInletFvPatchField.C:57-169): fixedValue's dictionary constructor, an
    // optional uniformValue PatchFunction1, `phi` (default phi) and the `outlets` dictionary, one sub-dictionary per outlet
    // patch with optional Function1s offset, fraction and timeDelay and the stored mapField/mapTime lists. The Function1s
    // in every form the shared parser reads (function1New); uniformValue as a Function1 of time or a value
    // (UniformValueField.C:33-53; ConstantField for `uniform v`), a `nonuniform` one or a PatchFunction1-only type refused
    // by name; a `phi` other than phi refused
    if (d.type == "outletMappedUniformInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `outletMappedUniformInlet` on a field that is not a "
                                     "velocity: OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: outletMappedUniformInlet patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            auto literalIn = [](const FoamDict& dict, const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : dict.leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            Function1Context f1ctx;
            f1ctx.who = who;
            f1ctx.caseDir = std::filesystem::path(d.sourcePath).parent_path().parent_path().string();
            std::shared_ptr<const Function1Of<vector>> uniformValue;
            if (literalIn(*e, "uniformValue") || e->subDict("uniformValue"))
            {
                // PatchFunction1New.C:44-160: a value or `uniform v` is a ConstantField, a Function1 type a
                // UniformValueField; both are one value over the faces at a time, which the shared parser reads
                const std::string w = function1TypeWord(*e, "uniformValue");
                if (!w.empty() && !sharedFunction1Type(w))
                {
                    throw std::runtime_error(who + "`uniformValue " + w + "` is not ported: brae reads a uniformValue "
                                             "that is a Function1 of time or one value (" + std::string(w == "nonuniform"
                                             ? "a nonuniform ConstantField varies over the faces" : "a PatchFunction1 "
                                             "type of its own") + ").");
                }
                uniformValue = function1New<vector>("uniformValue", *e, f1ctx, true);
            }
            if (const std::vector<std::string>* ph = literalIn(*e, "phi"))
            {
                if (ph->empty() || ph->front() != "phi")
                {
                    throw std::runtime_error(who + "`phi` names a flux brae does not keep; only the solver's `phi`.");
                }
            }
            const FoamDict* outletsDict = e->subDict("outlets");
            if (!outletsDict || outletsDict->subs.empty())
            {
                // .C:85-92: a missing or empty outlets dictionary is a fatal error; a non-dictionary entry too (:106-111)
                throw std::runtime_error(who + "its `outlets` dictionary is missing or empty (outletMappedUniformInlet"
                                         "FvPatchField.C:85-92).");
            }
            if (!outletsDict->leaves.empty())
            {
                throw std::runtime_error(who + "the outlets entry `" + outletsDict->leaves.front().first + "` is not a "
                                         "dictionary (outletMappedUniformInletFvPatchField.C:106-111).");
            }
            std::vector<OutletMappedUniformInletPatchField::Outlet> outlets;
            for (const auto& sub : outletsDict->subs)
            {
                const FoamDict& od = sub.second;
                OutletMappedUniformInletPatchField::Outlet o;
                o.name = sub.first;
                f1ctx.who = who + "outlet '" + o.name + "': ";
                o.offset = function1New<vector>("offset", od, f1ctx, false);
                o.fraction = function1New<scalar>("fraction", od, f1ctx, false);
                o.timeDelay = function1New<scalar>("timeDelay", od, f1ctx, false);
                // the stored history (.C:152-164, DynamicList's getOrDefault), which OpenFOAM writes for every outlet,
                // empty or not (.C:447-454): `List<T> N(...)`, `N(...)` or `(...)`, the values scalars or (x y z)
                auto historyTokens = [&](const char* k, std::size_t width) -> std::vector<scalar>
                {
                    const std::vector<std::string>* h = literalIn(od, k);
                    std::vector<scalar> out;
                    if (!h)
                    {
                        return out;
                    }
                    std::vector<std::string> toks = *h;
                    if (!toks.empty() && toks.front().rfind("List<", 0) == 0)
                    {
                        toks.erase(toks.begin());
                    }
                    long count = -1;
                    if (!toks.empty() && toks.front() != "(")
                    {
                        char* end = nullptr;
                        count = std::strtol(toks.front().c_str(), &end, 10);
                        if (end == toks.front().c_str() || *end != '\0' || count < 0)
                        {
                            throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` is not a list brae "
                                                     "reads.");
                        }
                        toks.erase(toks.begin());
                    }
                    // the uniform form N{v}, which OpenFOAM writes for two or more equal entries (UListIO.C:119-123),
                    // arrives written out as N ( v ... v ) (TokenStream::uniformListAt) and reads as any other list
                    if (toks.empty() || toks.front() != "(" || toks.back() != ")")
                    {
                        if (toks.empty() && count == 0)
                        {
                            return out;
                        }
                        throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` is not a list brae "
                                                 "reads.");
                    }
                    for (std::size_t j = 1; j + 1 < toks.size(); ++j)
                    {
                        if (toks[j] == "(" || toks[j] == ")")
                        {
                            continue;
                        }
                        char* end = nullptr;
                        const double v = std::strtod(toks[j].c_str(), &end);
                        if (end == toks[j].c_str() || *end != '\0')
                        {
                            throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` holds `" + toks[j]
                                                     + "`, not a number.");
                        }
                        out.push_back(static_cast<scalar>(v));
                    }
                    if (out.size() % width != 0 || (count >= 0 && out.size() != static_cast<std::size_t>(count)*width))
                    {
                        throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` does not hold "
                                                 + (count >= 0 ? std::to_string(count) : std::string("whole"))
                                                 + " value(s) of " + std::to_string(width) + " component(s).");
                    }
                    return out;
                };
                const std::vector<scalar> mapTime = historyTokens("mapTime", 1);
                const std::vector<scalar> mapField = historyTokens("mapField", 3);
                if (mapTime.size()*3 != mapField.size())
                {
                    throw std::runtime_error(who + "outlet '" + o.name + "' stores " + std::to_string(mapTime.size())
                                             + " mapTime and " + std::to_string(mapField.size()/3) + " mapField "
                                             "entries, which interpolateXY reads past the end of.");
                }
                OutletMapHistory seed;
                seed.time = mapTime;
                for (std::size_t j = 0; j < mapTime.size(); ++j)
                {
                    seed.field.push_back(vector{mapField[3*j], mapField[3*j + 1], mapField[3*j + 2]});
                }
                // the first construction of the run's field from its file: a later one (a driver re-reading U) does not
                // rewind the history the solver has advanced
                outletMapHistories().emplace(outletMapKey(p.name, o.name), std::move(seed));
                outlets.push_back(std::move(o));
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<OutletMappedUniformInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                        std::move(outlets), std::move(uniformValue));
        }
    }
    // turbulentDFSEMInlet: the dictionary constructor (turbulentDFSEMInletFvPatchVectorField.C:655-698) reads the U, R and L
    // PatchFunction1s and the eddy box's scalars, each checked against its bound; the Random takes its default seed
    if (d.type == "turbulentDFSEMInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `turbulentDFSEMInlet` on a field that is not a "
                                     "velocity, which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: turbulentDFSEMInlet patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? findPatchDict(*bf, p) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            cpu::dfsem::Spec spec;
            if (!e->found("delta"))
            {
                throw std::runtime_error(who + "Required entry 'delta' missing (getCheck, .C:665).");
            }
            auto checked = [&](const char* key, scalar def, scalar lo) -> scalar
            {
                const scalar v = e->scalarOr(key, def);
                if (!(v >= lo))
                {
                    throw std::runtime_error(who + "`" + key + "` " + std::to_string(v) + " is below its bound "
                                             + std::to_string(lo) + " (getCheckOrDefault, .C:665-672).");
                }
                return v;
            };
            spec.delta = checked("delta", 0, 0);
            spec.d = checked("d", 1, 1.0e-15);
            spec.kappa = checked("kappa", 0.41, 0);
            spec.Uref = checked("Uref", 1, 1.0e-15);
            spec.Lref = checked("Lref", 1, 1.0e-15);
            spec.scale = checked("scale", 1, 0);
            spec.m = checked("m", 0.5, 0);
            spec.nCellPerEddy = e->intOr("nCellPerEddy", 5);
            if (e->switchOr("writeEddies", false))
            {
                std::printf("  NOTICE turbulentDFSEMInlet patch '%s': writeEddies is output only (the eddies' OBJ files); "
                            "brae does not write them.\n", p.name.c_str());
            }
            const std::string timeDir = d.sourcePath.substr(0, d.sourcePath.rfind('/'));
            const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
            scalar startTime = 0;
            try
            {
                startTime = std::stod(timeDir.substr(timeDir.rfind('/') + 1));
            }
            catch (...)
            {
                throw std::runtime_error(who + "the field is not read from a time directory (" + timeDir + ")");
            }
            const std::vector<vector> Cf(p.Cf.begin(), p.Cf.begin() + p.size);
            std::vector<vector> U = cpu::mappedFile::faceValues<vector>(
                caseDir, p.name, "U", cpu::mappedFile::mappedFileCoeffs(*e, "U", who), Cf, startTime);
            std::vector<symmTensor> R = cpu::mappedFile::faceValues<symmTensor>(
                caseDir, p.name, "R", cpu::mappedFile::mappedFileCoeffs(*e, "R", who), Cf, startTime);
            std::vector<scalar> L = cpu::mappedFile::faceValues<scalar>(
                caseDir, p.name, "L", cpu::mappedFile::mappedFileCoeffs(*e, "L", who), Cf, startTime);
            auto gen = std::make_shared<cpu::dfsem::Generator>(spec, std::move(U), std::move(R), std::move(L));
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<TurbulentDFSEMInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                   std::move(gen));
        }
    }
    // advective: the dictionary constructor (advectiveFvPatchField.C:77-115) reads lInf if present, then REQUIRES fieldInf and
    // stops on a negative lInf
    if (d.type == "advective")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `advective` on a field that is not a velocity. brae ports "
                "advectiveFvPatchField for U under gpuPimpleFoam only; refusing rather than running it as a mixed "
                "condition whose valueFraction nothing updates.");
        }
        else
        {
            const bool hasLInf = d.advLInf > -1e299;
            if (hasLInf && !d.hasAdvFieldInf)
            {
                throw std::runtime_error(
                    "brae: advective patch '" + p.name + "' has `lInf` and no `fieldInf`. OpenFOAM requires fieldInf "
                    "whenever lInf is given (advectiveFvPatchField.C:101-103, readEntry).");
            }
            if (hasLInf && d.advLInf < 0)
            {
                throw std::runtime_error(
                    "brae: advective patch '" + p.name + "' has lInf < 0, which OpenFOAM stops on (\"unphysical lInf "
                    "specified (lInf < 0)\", advectiveFvPatchField.C:106-114).");
            }
            return std::make_unique<AdvectivePatchField<T>>(p, readValueOf(), hasLInf ? d.advLInf : scalar(-1.0e+15),
                                                            d.advFieldInfT);
        }
    }
    // acousticWaveTransmissive: advective's dictionary constructor (acousticWaveTransmissiveFvPatchField.C:66-74 calls it,
    // so lInf, fieldInf and the value are read as advective reads them), then its REQUIRED advectiveSpeed (:73). Built where
    // advective is, on a velocity, and maintained by the same per-step update with the constant speed
    if (d.type == "acousticWaveTransmissive")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `acousticWaveTransmissive` on a field that is not a velocity. brae ports "
                "acousticWaveTransmissiveFvPatchField for U (gpuPimpleFoam, interFoam) and for p under rhoCentralFoam only; "
                "refusing rather than running it as a mixed condition whose valueFraction nothing updates.");
        }
        else
        {
            const bool hasLInf = d.advLInf > -1e299;
            if (!d.hasAdvSpeed)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has no `advectiveSpeed`, which OpenFOAM "
                    "requires (acousticWaveTransmissiveFvPatchField.C:73, dict.get).");
            }
            if (hasLInf && !d.hasAdvFieldInf)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has `lInf` and no `fieldInf`. OpenFOAM requires "
                    "fieldInf whenever lInf is given (advectiveFvPatchField.C:101-103, readEntry).");
            }
            if (hasLInf && d.advLInf < 0)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has lInf < 0, which OpenFOAM stops on "
                    "(\"unphysical lInf specified (lInf < 0)\", advectiveFvPatchField.C:105-113).");
            }
            return std::make_unique<AdvectivePatchField<T>>(p, readValueOf(), hasLInf ? d.advLInf : scalar(-1.0e+15),
                                                            d.advFieldInfT, /*constantSpeed=*/true, d.advSpeed);
        }
    }
    if (d.type == "inletOutlet")   // refValue = inletValue (fall back to value if inletValue omitted)
    {
        requireInletKey("inletValue");
        const auto v = inletOrValue(d);
        return std::make_unique<InletOutletPatchField<T>>(p, v.uniform, v.uniformValue, v.values,
                                                          readValueOf(), /*extrapolateIfAbsent=*/true);
    }
    // outletInlet: the same mixed BC with the flux test inverted -- outflow (phi >= 0) takes the
    // prescribed outletValue, inflow extrapolates. The class and its device category existed already;
    // nothing constructed it, so a case naming it was refused. (pimpleFoam/LES/NACA4412 uses it.)
    if (d.type == "outletInlet")
    {
        requireInletKey("outletValue");
        const auto v = inletOrValue(d);   // outletValue is read into the same slot
        return std::make_unique<OutletInletPatchField<T>>(p, v.uniform, v.uniformValue, v.values,
                                                          readValueOf(), /*extrapolateIfAbsent=*/true);
    }
    // turbulent-inlet BCs (inletOutlet-derived): inflow value computed from U/k by the solver (applyTurbulentInlets);
    // here we build an inletOutlet placeholder from the written `value` so buildField succeeds.
    if (d.type == "turbulentIntensityKineticEnergyInlet" || d.type == "turbulentMixingLengthDissipationRateInlet"
        || d.type == "turbulentMixingLengthFrequencyInlet")
    {
        // The file's `value` is the SEED only. OF recomputes refValue in updateCoeffs from the current U
        // or k, so the patch carries the rule and its coefficient rather than the written number.
        const bool ki = (d.type == "turbulentIntensityKineticEnergyInlet");
        const auto kind = ki ? TurbulentInletPatchField<T>::intensityK
                             : (d.type == "turbulentMixingLengthDissipationRateInlet"
                                ? TurbulentInletPatchField<T>::mixingLengthEpsilon
                                : TurbulentInletPatchField<T>::mixingLengthOmega);
        // OpenFOAM's own construction checks on the dissipation inlet: mixingLength >= SMALL (:89,
        // getCheck ge(SMALL)) and Cmu >= SMALL (:91, getCheckOrDefault) are FatalIOErrors there.
        if (kind == TurbulentInletPatchField<T>::mixingLengthEpsilon)
        {
            if (!(d.mixingLength >= 1e-15))
                throw std::runtime_error(
                    "brae: turbulentMixingLengthDissipationRateInlet on patch '" + d.name
                    + "': mixingLength must be >= SMALL (OpenFOAM refuses it at construction).");
            if (!(d.Cmu >= 1e-15))
                throw std::runtime_error(
                    "brae: turbulentMixingLengthDissipationRateInlet on patch '" + d.name
                    + "': Cmu must be >= SMALL (OpenFOAM refuses it at construction).");
        }
        return std::make_unique<TurbulentInletPatchField<T>>(
            p, d.valueUniform, d.uniformValue, d.values, kind, ki ? d.intensity : d.mixingLength, d.Cmu);
    }
    // base `freestream` (e.g. k/omega) derives from inletOutlet in OF -> BINARY flux switch (kept).
    // freestreamFvPatchField.C: `if (!readValueEntry(dict)) operator=(freestreamValue())` -- the file's
    // value when present, else the refValue (no extrapolation, unlike its inletOutlet base).
    if (d.type == "freestream" || d.type == "freestreamVelocity" || d.type == "freestreamPressure")
        requireInletKey("freestreamValue");
    // freestream without freestreamValue: OpenFOAM builds the `freestreamBC` sub-dictionary's condition and copies its
    // evaluated value into freestreamValue at every updateCoeffs (freestreamFvPatchField.C:59-82, :174-181); with
    // neither entry dict.subDict("freestreamBC") stops it (:76-77). With freestreamValue present the sub-dictionary is
    // never read (:59-71). brae does not build a condition inside another, and before this refusal it ran the switch
    // to a zero free stream.
    if (d.type == "freestream" && d.inletKey.empty())
    {
        if (d.hasFreestreamBC)
        {
            return makeFreestreamBC(p, d);
        }
        throw std::runtime_error(
            "brae: patch '" + p.name + "' is `freestream` with neither `freestreamValue` nor a `freestreamBC` "
            "sub-dictionary; OpenFOAM stops on it (freestreamFvPatchField.C:76-77, dict.subDict(\"freestreamBC\")).");
    }
    if (d.type == "freestream")
        return std::make_unique<InletOutletPatchField<T>>(p, d.inletUniform, d.inletUniformValue, d.inletValues,
                                                          readValueOf(), /*extrapolateIfAbsent=*/false);
    // freestreamVelocity / freestreamPressure derive from mixedFvPatchField in OF -> CONTINUOUS Robin blend
    // vf = 0.5 -/+ 0.5*(U.n)/|U| (flow-angle, not the binary switch). The device recomputes vf each step.
    // readValueOf: OF's mixed constructor keeps the file's `value` verbatim on read.
    // Until the first update, the valueFraction is the dictionary constructor's, which snGrad() and the matrix coefficients
    // read: 1 on freestreamVelocity (freestreamVelocityFvPatchVectorField.C:55), 0 on freestreamPressure
    // (freestreamPressureFvPatchScalarField.C:61); seedValueFraction keeps the file's value (no blend). The SIMPLE driver
    // reads p's before the first pressure assembly, in SIMPLEC's fvc::snGrad(p) (simpleFoam pEqn.H:14; device_simple_foam.cu,
    // deviceBCLaplacianCoeffs on dbP_), so a restart's first iteration took this class's 0.5. MEASURED on the VFUV
    // simpleFoam/freestream-freestreamBCtable restart (Arrhenius 6838874; local OpenFOAM v2412 on the kept case): the first
    // restarted iteration's momentum solve OpenFOAM's (Ux 0.209089, Uy 0.553808 initial residuals), the pressure's initial
    // residual 0.287587 against OpenFOAM's 0.383535, and 3.2e-01 off OpenFOAM's restart at step 20. U's is read by the
    // turbulence model's validate(), in fvc::grad(U)'s patch snGrad (device_simple_foam.cu, UbReadSn_). interFoam
    // (seedFreestreamValueFraction) and rhoCentralFoam (rhoCentralStep.cu) seeded these already.
    // CONTROL BRAE_CONTROL_FREESTREAM_SEED_HALF=1: 0.5 (freestreamSeedHalf).
    if (d.type == "freestreamVelocity")   // mixed, velocity sign (0.5 - 0.5 U.n/|U|)
    {
        auto mp = std::make_unique<MixedPatchField<T>>(
            p,
            d.inletUniform,
            d.inletUniformValue,
            d.inletValues,
            true,
            /*freestream*/ true,
            readValueOf());
        if (!freestreamSeedHalf())
        {
            mp->seedValueFraction(scalar(1));
        }
        return mp;
    }
    if (d.type == "freestreamPressure")   // mixed, pressure sign (0.5 + 0.5 U.n/|U|)
    {
        auto mp = std::make_unique<MixedPatchField<T>>(
            p,
            d.inletUniform,
            d.inletUniformValue,
            d.inletValues,
            false,
            /*freestream*/ true,
            readValueOf());
        if (!freestreamSeedHalf())
        {
            mp->seedValueFraction(scalar(0));
        }
        return mp;
    }
    // Plain `mixed` (Robin): refValue + refGradient + valueFraction, all given by the case. Unlike
    // freestream*/inletOutlet the valueFraction is FIXED, not recomputed from the flux, so the device does
    // not need a per-step update -- the seeded vf is the answer. This is the shape basicThermo maps a
    // `mixed` T patch onto (-> mixedEnergy), which is how an external-convection wall is written.
    if (d.type == "mixed" || d.type == "mixedEnergy")
    {
        if (!d.hasValueFraction)
            throw std::runtime_error(
                "brae: patch " + p.name + " is `mixed` but has no `valueFraction` entry. OF requires all "
                "three of refValue, refGradient and valueFraction; running with a guessed blend would "
                "silently solve a different boundary condition.");
        auto mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue,
                                                      d.refValues, /*velocitySign*/ true);
        {
            std::vector<scalar> f(static_cast<std::size_t>(p.size), d.vfUniform ? d.vfUniformValue : scalar(0));
            if (!d.vfUniform)
                for (std::size_t i = 0; i < f.size() && i < d.vfValues.size(); ++i) f[i] = d.vfValues[i];
            mp->setValueFraction(std::move(f));
        }
        if (d.hasGradient)
        {
            std::vector<T> g(static_cast<std::size_t>(p.size),
                             d.gradientUniform ? d.gradientUniformValue : T{});
            if (!d.gradientUniform)
                for (std::size_t i = 0; i < g.size() && i < d.gradientValues.size(); ++i) g[i] = d.gradientValues[i];
            mp->setRefGrad(std::move(g));
        }
        // uniformMixed reads its `value` (uniformMixedFvPatchField.C:111-118); plain mixed does not (NO_READ,
        // mixedFvPatchField.C:123) and evaluates at once (:129-136)
        if (d.genericType == "uniformMixed" && d.hasValue)
        {
            if (d.valueUniform)
            {
                mp->setStartValue(std::vector<T>(static_cast<std::size_t>(p.size), d.uniformValue));
            }
            else if (d.values.size() == static_cast<std::size_t>(p.size))
            {
                mp->setStartValue(d.values);
            }
        }
        return mp;
    }
    // pressureInletOutletVelocity (directionMixed): device recomputes the inflow normal-projection each step (cat 6).
    if (d.type == "pressureInletOutletVelocity")
        return std::make_unique<PressureInletOutletVelocityPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    if (d.type == "kqRWallFunction")      return std::make_unique<ZeroGradientPatchField<T>>(p); // zeroGradient wrapper
    // kLowReWallFunction: a fixedValue (its dictionary constructor reads `value`, fixedValueFvPatchField(p, iF, dict),
    // kLowReWallFunctionFvPatchScalarField.C:90) with Ceps2 >= SMALL (getCheckOrDefault, :91-99), Ck, Bk and C (:100-102).
    // The closure that carries it sets the value at kEqn; one that does not refuses the type by name.
    if (d.type == "kLowReWallFunction")
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const std::string who = "brae: kLowReWallFunction on patch " + p.name + ": ";
            if (!(wallFunctionCarried() & carriesKLowRe))
            {
                throw std::runtime_error(who + "this solver's turbulence closure does not set it (OpenFOAM sets the wall k "
                                         "from the low-Re fit at every kEqn, kLowReWallFunctionFvPatchScalarField.C:138-197); "
                                         "refusing rather than hold the file's value.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (a fixedValue's dictionary constructor "
                                         "reads it).");
            }
            if (!(d.kLowReCeps2 >= scalar(1e-15)))
            {
                throw std::runtime_error(who + "Ceps2 " + std::to_string(d.kLowReCeps2) + " is below SMALL, which "
                                         "OpenFOAM's getCheckOrDefault refuses (kLowReWallFunctionFvPatchScalarField.C:91-99).");
            }
            KLowReSpec spec;
            spec.Ceps2 = d.kLowReCeps2;
            spec.Ck = d.kLowReCk;
            spec.Bk = d.kLowReBk;
            spec.C = d.kLowReC;
            return std::make_unique<KLowReWallFunctionPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, spec);
        }
        else
        {
            throw std::runtime_error("brae: kLowReWallFunction on patch " + p.name + " of a non-scalar field.");
        }
    }
    // atmEpsilonWallFunction / atmOmegaWallFunction: the base wall function's shape with a roughness length z0, a
    // PatchFunction1 OpenFOAM requires (atmEpsilonWallFunctionFvPatchScalarField.C:172, atmOmegaWallFunction
    // FvPatchScalarField.C:155); a form brae does not read is named in unsupportedFunction1 and refused here
    if (d.type == "atmEpsilonWallFunction" || d.type == "atmOmegaWallFunction")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
        if (!(wallFunctionCarried() & carriesAtmEpsilonOmega))
        {
            throw std::runtime_error(who + "this solver's turbulence closure does not carry the roughness length's wall "
                                     "epsilon/omega and G (atmEpsilonWallFunctionFvPatchScalarField.C:37-116, "
                                     "atmOmegaWallFunctionFvPatchScalarField.C:37-101); refusing rather than run the smooth "
                                     "wall function under its name.");
        }
        if (!d.hasAblZ0)
        {
            throw std::runtime_error(who + "Required entry 'z0' : missing (a PatchFunction1 OpenFOAM requires).");
        }
        return std::make_unique<AtmTurbulenceWallFunctionPatchField<T>>(p, atmZ0Faces(p, d, who));
    }
    // boundary face = cell value; the near-wall constraint is applied by the turbulence model
    if (d.type == "epsilonWallFunction")  return std::make_unique<EpsilonWallFunctionPatchField<T>>(p);
    // omegaWallFunction: the same shape as epsilonWallFunction -- a zeroGradient boundary VALUE with the
    // near-wall cell constrained separately (deviceWallOmegaG0 + setValues). It must answer the wall-
    // function predicate for the same reason epsilon's does: the solver keys its wall treatment on the BC
    // TYPE, and mapping this to a bare ZeroGradientPatchField left every kOmegaSST case with NO wall
    // faces at all -- no wall nut, so the wall shear and everything downstream of it were wrong.
    if (d.type == "omegaWallFunction")    return std::make_unique<EpsilonWallFunctionPatchField<T>>(p);
    if (d.type == "nutkWallFunction")     return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    // nutkRoughWallFunction: Ks, Cs and `value` are all MUST_READ (Field.C:271-305; fixedValueFvPatchField.H
    // :105 via nutWallFunctionFvPatchScalarField.C:122), and `value` is load-bearing here -- it is the
    // previous nut the first calcNut limits against. A zero-face patch reads no Ks or Cs (Field.C:280-283).
    if (d.type == "nutkRoughWallFunction")
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const std::string who = "brae: nutkRoughWallFunction on patch " + p.name + ": ";
            if (!d.hasValue)
                throw std::runtime_error(who + "Required entry 'value' : missing -- OpenFOAM requires it, and it "
                                         "is the previous nut the first calcNut limits against.");
            if (!d.roughFormError.empty())
                throw std::runtime_error(who + "`" + d.roughFormError + "` -- Ks and Cs are scalarFields, "
                                         "`uniform <v>` or `nonuniform List<scalar> N (...)`; OpenFOAM stops on "
                                         "any other form (Field.C:213-268).");
            const std::size_t n = static_cast<std::size_t>(p.size);
            auto perFace = [&](bool has, bool uni, scalar uval, const std::vector<scalar>& vals, const char* key)
            {
                if (!has)
                {
                    if (n == 0) return std::vector<scalar>{};
                    throw std::runtime_error(who + "Required entry '" + std::string(key) + "' : missing.");
                }
                if (uni) return std::vector<scalar>(n, uval);
                if (vals.size() != n)
                    throw std::runtime_error(who + "`" + std::string(key) + "` has " + std::to_string(vals.size())
                                             + " values for " + std::to_string(n) + " faces.");
                return vals;
            };
            return std::make_unique<NutkRoughPatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values,
                perFace(d.hasRoughKs, d.roughKsUniform, d.roughKsUniformValue, d.roughKsValues, "Ks"),
                perFace(d.hasRoughCs, d.roughCsUniform, d.roughCsUniformValue, d.roughCsValues, "Cs"));
        }
        else
        {
            throw std::runtime_error("brae: nutkRoughWallFunction on patch " + p.name + " of a non-scalar field.");
        }
    }
    // alphatWallFunction: alphat_w = rho_w*nut_w/Prt, i.e. the SAME expression deviceAlphat applies in the
    // cells. Nothing is prescribed at the patch, so it is `calculated` exactly like the nut wall functions
    // -- the model writes the value. Without this row a real OF compressible case is refused at load,
    // because every rhoSimpleFoam tutorial with turbulence ships a 0/alphat.
    // OF v2412 registers this as "compressible::alphatWallFunction"; the unqualified spelling is NOT a
    // valid OF type (OF errors out on it). Both are accepted here so a hand-written case is not rejected
    // for a spelling OF would have caught anyway, but the qualified form is the one real cases use.
    if (d.type == "compressible::alphatWallFunction"
     || d.type == "alphatWallFunction")   return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    // alphatJayatillekeWallFunction is NOT the same condition: it adds a thermal-sublayer resistance
    // (the P-function) and gives a different wall heat flux. Accepting it as the simple form would run
    // and converge with the wrong wall heat transfer, so it is refused by name instead -- unless the driver's closure
    // sets it (WallFunctionScope naming carriesAlphatJayatilleke: compressible::alphatJayatillekeWallFunction, a fixedValue
    // whose dictionary constructor reads `value`, alphatJayatillekeWallFunctionFvPatchScalarField.C:170-184)
    if (d.type == "compressible::alphatJayatillekeWallFunction" && (wallFunctionCarried() & carriesAlphatJayatilleke))
    {
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: compressible::alphatJayatillekeWallFunction on patch " + p.name + ": Required "
                                     "entry 'value' : missing (a fixedValue's dictionary constructor reads it).");
        }
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    }
    if (d.type == "compressible::alphatJayatillekeWallFunction"
     || d.type == "alphatJayatillekeWallFunction")
    {
        throw std::runtime_error(
            "brae: alphatJayatillekeWallFunction is not implemented (patch " + p.name
            + "). It applies a thermal-sublayer P-function that brae does not have, so treating it as "
              "compressible::alphatWallFunction would give the wrong wall heat flux. Use that instead, or wait "
              "for the Jayatilleke port.");
    }
    // atmospheric rough-wall nut (z0); simpleFoam's device wall nut from deviceBoundaryNut with atmZ0>0, the kOmegaSST
    // closures' from the patch's own z0 and boundNut. z0 is a PatchFunction1 OpenFOAM requires (.C:160); a form brae
    // does not read (a table, a nonuniform list) is named in unsupportedFunction1 and refused here rather than run at
    // the reader's placeholder
    // convectiveHeatTransfer (thermoTools): a fixedValue whose dictionary constructor reads `value` and L
    // (convectiveHeatTransferFvPatchScalarField.C:67-78) and whose updateCoeffs sets a flat-plate heat-transfer
    // coefficient (:106-158). The closure that carries it on alphat (WallFunctionScope naming carriesConvectiveHeatTransfer)
    // reads L and sets the value; every other driver is refused by name rather than hold the file's value.
    if (d.type == "convectiveHeatTransfer")
    {
        if (!(wallFunctionCarried() & carriesConvectiveHeatTransfer))
        {
            throw std::runtime_error("brae: convectiveHeatTransfer on patch " + p.name + ": this solver does not evaluate "
                                     "it on this field (OpenFOAM recomputes the coefficient at every updateCoeffs, "
                                     "convectiveHeatTransferFvPatchScalarField.C:106-158); refusing rather than hold the "
                                     "file's value.");
        }
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: convectiveHeatTransfer on patch " + p.name + ": Required entry 'value' : "
                                     "missing (a fixedValue's dictionary constructor reads it).");
        }
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    }
    if (d.type == "atmNutkWallFunction")
    {
        return std::make_unique<AtmNutkWallFunctionPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            atmZ0Faces(p, d, "brae: atmNutkWallFunction on patch " + p.name + ": "),
            d.atmBoundNut);
    }
    // nutURoughWallFunction, atmNutWallFunction and atmNutUWallFunction: what each dictionary constructor reads (NutWallLawSpec),
    // a missing MUST_READ entry refused by name as OpenFOAM's dict.get refuses it. Which closures run the law is each driver's
    // own question; one that does not carries a refusal naming the type.
    if (d.type == "nutURoughWallFunction" || d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
        NutWallLawSpec spec;
        if (d.type == "nutURoughWallFunction")
        {
            spec.kind = 7;
            if (!d.hasRoughnessHeight || !d.hasRoughnessConstant || !d.hasRoughnessFactor)
            {
                throw std::runtime_error(who + "roughnessHeight, roughnessConstant and roughnessFactor are each required "
                                         "(nutURoughWallFunctionFvPatchScalarField.C:277-279, dict.get), as a number.");
            }
            spec.roughnessHeight = d.roughnessHeight;
            spec.roughnessConstant = d.roughnessConstant;
            spec.roughnessFactor = d.roughnessFactor;
            spec.maxIter = d.nutMaxIter;
            spec.tolerance = d.hasNutTolerance ? d.nutTolerance : scalar(1.0e-4);
        }
        else
        {
            spec.kind = (d.type == "atmNutWallFunction") ? 8 : 9;
            if (!d.hasAblZ0)
            {
                throw std::runtime_error(who + "Required entry 'z0' : missing (a PatchFunction1 OpenFOAM requires).");
            }
            AtmZ0 z0 = atmZ0Faces(p, d, who);
            spec.z0 = std::move(z0.face);
            spec.z0Time = std::move(z0.time);
            spec.z0Timed = z0.timed;
            if (d.hasZ0Min && d.z0Min < 0)
            {
                throw std::runtime_error(who + "z0Min " + std::to_string(d.z0Min) + " is below 0, which OpenFOAM's "
                                         "getCheckOrDefault refuses (atmNutWallFunctionFvPatchScalarField.C:167-171).");
            }
            spec.z0Min = d.hasZ0Min ? d.z0Min : scalar(1.0e-15);
            spec.boundNut = (d.type == "atmNutUWallFunction") ? atmNutUBoundNut(d.hasAtmBoundNut, d.atmBoundNut, p.name)
                                                               : (d.hasAtmBoundNut ? d.atmBoundNut : true);
        }
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
    // nutTabulatedWallFunction reads u+ from a uniformInterpolationTable in constant/ (uPlusTable, a MUST_READ word,
    // nutUTabulatedWallFunctionFvPatchScalarField.C:149, the table read at :150-162 and interpolated in log10 at :82), and
    // `value` through nutWallFunction's fixedValue base. A driver whose closure evaluates it reads the table (readUPlusTable)
    // and holds a WallFunctionScope naming it; every other driver is refused by name rather than run another velocity law.
    if (d.type == "nutTabulatedWallFunction")
    {
        if (!(wallFunctionCarried() & carriesNutTabulated))
        {
            throw std::runtime_error(
                "brae: nutTabulatedWallFunction on patch " + p.name + ": this solver's turbulence closure does not "
                "evaluate it (u+ from a uniformInterpolationTable in constant/). Refusing rather than run another wall "
                "law.");
        }
        if (d.uPlusTable.empty())
        {
            throw std::runtime_error("brae: nutTabulatedWallFunction on patch " + p.name + ": Entry 'uPlusTable' not "
                                     "found (a MUST_READ word, nutUTabulatedWallFunctionFvPatchScalarField.C:149).");
        }
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: nutTabulatedWallFunction on patch " + p.name + ": Required entry 'value' : "
                                     "missing (nutWallFunctionFvPatchScalarField's fixedValue base reads it).");
        }
        return std::make_unique<NutTabulatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, d.uPlusTable);
    }
    // SA wall nut. Device: deviceBoundaryNutSpalding. Host: the model's correctNut recomputes it -- see
    // isNutUSpalding, and SpalartAllmaras_cpp.cu for what taking the field assignment there costs.
    // ...and says its law (NutUSpaldingLawPatchField, kind 1) for the kOmegaSST closures that dispatch on the patch
    if (d.type == "nutUSpaldingWallFunction")
    {
        return std::make_unique<NutUSpaldingLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            d.nutTolerance,
            d.nutMaxIter);
    }
    // nutLowReWallFunction: OF calcNut()=0 (resolved viscous sublayer). cf's nutkWallFunction already yields nut=0 for
    // yPlus<yPlusLam, so on the low-Re mesh this BC is used on it is the same; nutUBlendedWallFunction is the same
    // log-law wall-nut family as nutk. Both -> Calculated (device wall nut from deviceBoundaryNut). Validated vs OF.
    // nutUWallFunction and nutLowReWallFunction also say which they are (NutWallLawSpec kind 3 and 4, NutWall::NutU and
    // ::LowRe), so a closure that dispatches on the patch -- the kOmegaSST host's correctNutField -- can tell them from
    // nutkWallFunction; the drivers that dispatch on the type they read keep doing so.
    if (d.type == "nutUWallFunction" || d.type == "nutLowReWallFunction")
    {
        NutWallLawSpec spec;
        spec.kind = (d.type == "nutUWallFunction") ? 3 : 4;
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
    // nutUBlendedWallFunction says its law too (kind 2, NutWall::Blended) with its own exponent n, 4 by default
    // (nutUBlendedWallFunctionFvPatchScalarField.C:173). The law starts from the face's own nut (:95, :103), so a closure
    // that runs it writes the value with setStoredValues.
    if (d.type == "nutUBlendedWallFunction")
    {
        NutWallLawSpec spec;
        spec.kind = 2;
        spec.blendN = d.hasWfBlendN ? d.wfBlendN : scalar(4);
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
    // cyclic: the device-resident solver couples it via appended internal faces (DeviceMesh), so the host patch
    // field is a no-op placeholder here (its value is unused; the FvPatch type "cyclic" drives the device skip).
    // ...EXCEPT in the OF-mirror tree, where the driver has attached the coupling to the mesh patch and
    // the host operators branch on it: there a cyclic is a real coupled patch field.
    // cyclicSlip and nonuniformTransformCyclic: cyclicFvPatchField with only a new TypeName (isCyclicAliasType)
    // the aliases spelled out, not isCyclicAliasType(d.type): tests/brae_patch_types_vs_factory.py reads the factory's
    // branches by their literal type names and holds patchFieldTypeNames to them
    if ((d.type == "cyclic" || d.type == "cyclicSlip" || d.type == "nonuniformTransformCyclic") && p.coupled)
    {
        return std::make_unique<CoupledCyclicPatchField<T>>(p);
    }
    // a coincident cyclicACMI pair the interFoam host loop coupled (cyclic_acmi_cpp): its AMI maps every
    // face onto its twin with weight 1, so cyclicACMIFvPatchField's value and coefficients are the
    // cyclic's, on the areas the mask scaled
    if (d.type == "cyclicACMI" && p.coupled)     return std::make_unique<CoupledCyclicPatchField<T>>(p);
    // a cyclicAMI pair the interFoam host loop coupled (cyclic_ami_cpp): coupledFvPatchField's value and
    // snGrad, with patchNeighbourField the AMI interpolate the patch's stencil carries.
    // cyclicPeriodicAMI is the entry geometric_field.cuh synthesises for a periodic AMI patch the field file
    // leaves out: OpenFOAM's setConstraintTypes takes such a patch through its cyclicAMI group, a
    // cyclicAMIFvPatchField (cyclicAMIFvPatch.C:41-48 gives the mesh patch a cyclicAMIFvPatch)
    if ((d.type == "cyclicAMI" || d.type == "cyclicPeriodicAMI") && p.coupled)
    {
        return std::make_unique<CoupledCyclicPatchField<T>>(p);
    }
    if (isCoupledInterfaceType(d.type))          return std::make_unique<ZeroGradientPatchField<T>>(p);
    if (d.type == "empty")           return std::make_unique<EmptyPatchField<T>>(p);
    if (d.type == "symmetryPlane" || d.type == "symmetry" || d.type == "slip")
        // slip = OF basicSymmetry, with assignable() false where symmetry's is true -- see the class
        return std::make_unique<SymmetryPlanePatchField<T>>(p, /*slip=*/d.type == "slip");
    if (d.type == "wedge")   // axisymmetric constraint: the geometry IS the boundary condition
    {
        const WedgeGeometry w = wedgeGeometry(p);
        return std::make_unique<WedgePatchField<T>>(p, w.faceT, w.cellT);
    }
    // cellMotion (OF cellMotionFvPatchField): the CELL-motion counterpart of a prescribed point motion.
    // It holds the value the motion solver put there, so as a boundary condition it is a fixedValue --
    // which is what OF's cellMotionBoundaryTypes maps a fixed point motion to. Appears in a written
    // cellMotionU<Cmpt> field, which a restart reads back.
    if (d.type == "cellMotion")      return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    if (d.type == "calculated")      return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    if (d.type == "extrapolatedCalculated")
    {
        return std::make_unique<ExtrapolatedCalculatedPatchField<T>>(p);
    }
    // atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega} (OpenFOAM atmBoundaryLayer.C, v2412): Richards-Hoxey log-law
    // profile evaluated per boundary face from the face-centre height z = Cf.zDir - d. Params come from
    // include/ABLConditions (foam_field_reader parses them). Each is an inletOutlet in OpenFOAM (the Velocity, K and
    // Epsilon classes derive from inletOutletFvPatchField): the profile is the refValue, the constructor seeds
    // valueFraction 1 and the patch value from the profile (or the file's `value` under initABL false), and updateCoeffs
    // switches each face on the flux sign, so a face the flow leaves by is zeroGradient. Built as a plain fixedValue, an
    // outflow face held the profile. CONTROL BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1: the fixedValue, as before.
    // u* = kappa|Uref|/ln((Zref+z0)/z0):
    //   U(z)=(u*/kappa)ln((z+z0)/z0)flowDir ; k=u*^2/sqrt(Cmu) ; eps=u*^3/(kappa(z+z0)) ; omega=u*/(sqrt(Cmu)kappa(z+z0)).
    // OF defaults C1=0,C2=1 -> k is height-constant.
    auto atmInlet = [&](std::vector<T> profile) -> std::unique_ptr<fvPatchField<T>>
    {
        static const bool fixedValueCtl = std::getenv("BRAE_CONTROL_ATM_INLET_FIXED_VALUE") != nullptr;
        if (fixedValueCtl)
        {
            return std::make_unique<FixedValuePatchField<T>>(p, false, T{}, std::move(profile));
        }
        std::vector<T> value = profile;
        if (!d.ablInit)
        {
            value = readValueOf();
            if (value.size() != static_cast<std::size_t>(p.size))
            {
                throw std::runtime_error("brae: " + d.type + " on patch '" + p.name + "' says initABL false but has "
                                         "no `value` to keep; OpenFOAM requires one there (IOobjectOption::MUST_READ).");
            }
        }
        auto pf = std::make_unique<InletOutletPatchField<T>>(p, false, T{}, std::move(profile), std::move(value),
                                                             /*extrapolateIfAbsent=*/false);
        pf->seedValueFraction(1.0);
        return pf;
    };
    // atmBoundaryLayer::flowDir() and zDir() (atmBoundaryLayer.C:129-162): the direction over its magnitude, OpenFOAM
    // stopping on a magnitude below SMALL. zDir was taken as given, so a zDir of (0 0 2) measured heights twice over
    const auto ablUnitDir = [](const vector& v, const char* key, const std::string& patch)
    {
        const scalar m = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        if (m < scalar(1e-15))
        {
            throw std::runtime_error("brae: patch '" + patch + "': magnitude of " + key + " = " + std::to_string(m)
                                     + " vector must be greater than zero (atmBoundaryLayer.C:129-162, OpenFOAM stops "
                                     "on it).");
        }
        return vector{v.x / m, v.y / m, v.z / m};
    };
    // z - groundMin - d + z0 of face i, unclamped as atmBoundaryLayer.C:223-265 takes it. CONTROL
    // BRAE_CONTROL_ABL_HEIGHT_CLAMP=1: the height clamped at 0, as before
    const auto ablHeight = [&](label i, const vector& zh, scalar groundMin) -> scalar
    {
        static const bool clampCtl = std::getenv("BRAE_CONTROL_ABL_HEIGHT_CLAMP") != nullptr;
        static bool said = false;
        if (clampCtl && !said)
        {
            said = true;
            std::printf("CONTROL BRAE_CONTROL_ABL_HEIGHT_CLAMP INJECTED: the atmospheric inlets' height is clamped at 0; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        const vector& c = p.Cf[i];
        scalar zr = c.x*zh.x + c.y*zh.y + c.z*zh.z - groundMin - d.ablD;
        if (clampCtl && zr < 0) zr = 0;
        const scalar h = zr + d.ablZ0;
        // at or below d - z0 OpenFOAM's U, k and epsilon are NaN (the log of h <= 0) and its omega is negative, which
        // brae's nut does not follow. CONTROL BRAE_CONTROL_ABL_HEIGHT_UNREFUSED=1: runs on there
        static const bool unrefusedCtl = std::getenv("BRAE_CONTROL_ABL_HEIGHT_UNREFUSED") != nullptr;
        if (h <= 0 && !unrefusedCtl)
        {
            throw std::runtime_error("brae: " + d.type + " on patch '" + p.name + "': face " + std::to_string(i)
                                     + " lies at or below d - z0 (z - d + z0 = " + std::to_string(h) + "), where "
                                     "OpenFOAM's profile takes the log of a non-positive number for U, k and epsilon "
                                     "and gives a negative omega (atmBoundaryLayer.C:218-265). Refused.");
        }
        if (h <= 0)
        {
            static bool saidRuns = false;
            if (!saidRuns)
            {
                saidRuns = true;
                std::printf("CONTROL BRAE_CONTROL_ABL_HEIGHT_UNREFUSED INJECTED: an atmospheric inlet face at or below "
                            "d - z0 runs; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
        }
        return h;
    };
    if (d.type == "atmBoundaryLayerInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const scalar kap = d.ablKappa, z0 = d.ablZ0;
            // Uref signed, as OpenFOAM takes it (atmBoundaryLayer.C:165-180); this took its magnitude
            const scalar Ustar = kap * d.ablUref / std::log((d.ablZref + z0) / z0);
            const vector fh = ablUnitDir(d.ablFlowDir, "flowDir", p.name);
            const vector zh = ablUnitDir(d.ablZDir, "zDir", p.name);
            // OF measures the profile from the PATCH's own lowest point, not from z = 0:
            //   Un = (Ustar/kappa)*log(((zDir & Cf) - groundMin - d + z0)/z0),  groundMin = zDir & ppMin
            // (atmBoundaryLayer.C:218-224). turbineSiting's terrain sits near z = 1000 m, so leaving
            // groundMin out replaces the boundary layer with the logarithm of the altitude -- a ~40%
            // error in the inlet velocity that still converges to a plausible-looking wind field.
            const scalar groundMin = p.ppMin.x*zh.x + p.ppMin.y*zh.y + p.ppMin.z*zh.z;
            std::vector<vector> vals(p.size);
            for (label i = 0; i < p.size; ++i)
            {
                const scalar Um = (Ustar / kap) * std::log(ablHeight(i, zh, groundMin) / z0);
                vals[i] = vector{fh.x*Um, fh.y*Um, fh.z*Um};
            }
            return atmInlet(std::move(vals));
        }
        else throw std::runtime_error("brae: atmBoundaryLayerInletVelocity is a velocity (vector) BC");
    }
    if (d.type == "atmBoundaryLayerInletK" || d.type == "atmBoundaryLayerInletEpsilon" || d.type == "atmBoundaryLayerInletOmega")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const scalar kap = d.ablKappa, z0 = d.ablZ0, Cmu = d.ablCmu;
            const scalar Ustar = kap * d.ablUref / std::log((d.ablZref + z0) / z0);   // signed (atmBoundaryLayer.C:165-180)
            const vector zh = ablUnitDir(d.ablZDir, "zDir", p.name);
            const bool isK = (d.type == "atmBoundaryLayerInletK"), isEps = (d.type == "atmBoundaryLayerInletEpsilon");
            // Same origin as the velocity above: zDir & boundBox(patch points).min().
            const scalar groundMin = p.ppMin.x*zh.x + p.ppMin.y*zh.y + p.ppMin.z*zh.z;
            std::vector<scalar> vals(p.size);
            for (label i = 0; i < p.size; ++i)
            {
                const scalar h = ablHeight(i, zh, groundMin);
                // The YGCJ factor sqrt(C1*log((z+z0)/z0) + C2) rides on k (atmBoundaryLayer.C:238-240)
                // and epsilon (:252-254) but NOT omega (:258-267). At the defaults C1=0, C2=1 it is
                // IEEE-exactly 1; the ygcj guard skips the multiply entirely there so the five green
                // turbineSiting gates stay bit-identical by construction.
                const bool   ygcj = (d.ablC1 != 0.0 || d.ablC2 != 1.0);
                const scalar fac  = ygcj ? std::sqrt(d.ablC1 * std::log(h / z0) + d.ablC2)
                                         : scalar(1);
                vals[i] = isK   ? fac * Ustar*Ustar / std::sqrt(Cmu)
                        : isEps ? fac * Ustar*Ustar*Ustar / (kap * h)
                                :       Ustar / (std::sqrt(Cmu) * kap * h);
            }
            return atmInlet(std::move(vals));
        }
        else throw std::runtime_error("brae: atmBoundaryLayerInlet{K,Epsilon,Omega} is a scalar BC");
    }
    // codedFixedValue is handled above (seeded as fixedValue; the NVRTC device kernel overwrites its refValue per step).
    // freeSurfacePressure (pa + interfaceTrackingFvMesh::freeSurfacePressureJump) and freeSurfaceVelocity (its gradient
    // freeSurfaceSnGradU): each only forwards to the interface-tracking mesh, and on any other mesh OpenFOAM's error branch is
    // an empty comment (freeSurfacePressureFvPatchScalarField.C:156, freeSurfaceVelocityFvPatchVectorField.C:107), so it runs
    // as a plain fixedValue or a zero gradient with nothing said. Refused by name on every mesh: brae has no interface tracking
    if (d.type == "freeSurfacePressure" || d.type == "freeSurfaceVelocity")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " uses " + d.type + ", OpenFOAM's interface-tracking free-surface condition: its "
            "value comes from interfaceTrackingFvMesh (the free surface moved with the mesh on the finite-area method), which "
            "brae does not implement. On another mesh OpenFOAM runs it as a plain "
            + std::string(d.type == "freeSurfacePressure" ? "fixedValue" : "zero gradient")
            + " without saying so; brae refuses it instead.");
    }
    // THE COUPLED THERMAL CONDITIONS (thermalCouplingCarried): built as the mixed patch they are between updates, holding
    // the `value` every one of their dictionary constructors requires (readValueEntry MUST_READ), with the constructors'
    // coefficients where the entry carries no mixed ones: refValue the value, refGrad 0, valueFraction 1 (turbulent
    // TemperatureCoupledBaffleMixedFvPatchScalarField.C:146-158, turbulentTemperatureRadCoupledMixedFvPatchScalarField.C
    // :300-310, humidityTemperatureCoupledMixedFvPatchScalarField.C:319-328), 0 for thermalBaffle1D (thermalBaffle1D
    // FvPatchScalarField.C:130-140). A written restart's refValue, refGradient and valueFraction (readMixedEntries) are not
    // read: neither rhoSimpleFoam nor rhoCentralFoam reads them before the first update replaces all three (rhoCentral
    // Foam.C:265 is T's first update in a step, and nothing before it reads e's or T's coefficients), and the value is
    // the file's.
    if (isThermalCouplingType(d.type) && thermalCouplingCarried())
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (readValueEntry MUST_READ).");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            if (value.size() != n)
            {
                throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                         + std::to_string(n) + " faces.");
            }
            auto mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            const bool baffle1D = d.type == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
                               || d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>";
            mp->seedValueFraction(baffle1D ? scalar(0) : scalar(1));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            mp->setStartValue(value);
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of a scalar T.");
        }
    }
    // fixedRho on the solver's rho (fixedRhoCarried): a fixedValue whose updateCoeffs sets psi_b p_b
    // (fixedRhoFvPatchScalarField.C:100-113). rhoSimpleFoam never updates rho's patches: `rho = thermo.rho()` is
    // GeometricField::operator=, which leaves a fixedValue patch as it is (fixedValueFvPatchField.H:202-216), and
    // rho.relax()'s operator== blends it with its own prevIter. So the patch holds the file's value for the whole run
    // (MEASURED, local OpenFOAM v2412 on the bc_rows rho fixture: the inlet's 1.5 written at iteration 20, where
    // `calculated` wrote thermo's 1.1589). Its value is required (fixedValueFvPatchField's MUST_READ)
    if (d.type == "fixedRho" && fixedRhoCarried())
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `fixedRho`: ";
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField MUST_READ).");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            if (value.size() != n)
            {
                throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                         + std::to_string(n) + " faces.");
            }
            // the names its updateCoeffs would look up: none is read on this path, but a case naming other fields
            // states a condition this driver does not run (fixedRhoFvPatchScalarField.C:73-75)
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::vector<std::string>* pn = literalEntry(e, "p");
            const std::vector<std::string>* psin = literalEntry(e, "psi");
            if ((pn && !(pn->size() == 1 && pn->front() == "p"))
                || (psin && !(psin->size() == 1 && psin->front() == "thermo:psi")))
            {
                throw std::runtime_error(who + "it names p or psi other than `p` and `thermo:psi`; this solver's are "
                                         "those. Refused.");
            }
            // ...evaluated here: the base's value is only set by evaluate(), and the driver seeds the registered rho's
            // boundary from value() before any evaluation (MEASURED: unevaluated, the inlet's rho_b was 0 and T NaN after the
            // first energy solve, Ekp's p_b/rho_b; Arrhenius 6801182)
            auto f = std::make_unique<FixedValuePatchField<scalar>>(p, false, scalar(0), value);
            f->evaluate({});
            return f;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `fixedRho`, a condition of a scalar rho.");
        }
    }
    // the rest of U09's family, refused by name with the reason (thermalRefusal)
    if (d.type == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
     || d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>"
     || d.type == "compressible::turbulentTemperatureCoupledBaffleMixed"
     || d.type == "compressible::turbulentTemperatureRadCoupledMixed"
     || d.type == "humidityTemperatureCoupledMixed" || d.type == "fixedRho")
    {
        throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`: " + thermalRefusal(d.type)
                                 + ". Refused.");
    }
    // outletMachNumberPressure (outletMachNumberPressureFvPatchScalarField.C:58-76): its entries, and the file's `value`,
    // which fixedValueFvPatchField's dictionary constructor requires; built for a driver that makes its update
    if (d.type == "outletMachNumberPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: outletMachNumberPressure patch '" + p.name + "': ";
            const std::string where = "outletMachNumberPressureFvPatchScalarField.C:58-76";
            if (!(pressureFamilyCarried() & carriesOutletMachNumber))
            {
                throw std::runtime_error(who + thermalRefusal(d.type) + ". Refused.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            OutletMachNumberPressureCoeffs c;
            c.pBack = requiredScalarEntry(e, "pBack", who, where);
            const auto optional = [&](const char* k)
            {
                return literalEntry(e, k) ? requiredScalarEntry(e, k, who, where) : scalar(0);
            };
            c.M = optional("M");
            c.c1 = optional("c1");
            c.A1 = optional("A1");
            c.relax = optional("relax");
            if (!literalEntry(e, "choked"))
            {
                throw std::runtime_error(who + "Required entry 'choked' missing (" + where + ").");
            }
            c.choked = e.switchOr("choked", false);
            // the fields it looks up by name (.C:70-72): this port hands it the solver's own
            const std::pair<const char*, const char*> names[] = {{"phi", "phi"}, {"rho", "rho"}, {"U", "U"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* w = literalEntry(e, nm.first);
                if (w && !w->empty() && w->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names `" + nm.first + " " + w->front() + "`; brae hands it the "
                                             "solver's own `" + nm.second + "`.");
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField's dictionary "
                                         "constructor, which outletMachNumberPressure's calls).");
            }
            return std::make_unique<OutletMachNumberPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values, c);
        }
        else
        {
            throw std::runtime_error("brae: outletMachNumberPressure on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // supersonicFreestream (supersonicFreestreamFvPatchVectorField.C:58-95): UInf, pInf, TInf and gamma, pInf >= SMALL, the
    // file's `value` as refValue; built for a driver that makes its update
    if (d.type == "supersonicFreestream")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: supersonicFreestream patch '" + p.name + "': ";
            const std::string where = "supersonicFreestreamFvPatchVectorField.C:58-95";
            if (!(genericUpdateCarried() & carriesSupersonicFreestream))
            {
                throw std::runtime_error(who + thermalRefusal(d.type) + ". Refused.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            SupersonicFreestreamCoeffs c;
            c.UInf = requiredVectorEntry(e, "UInf", who, where);
            c.pInf = requiredScalarEntry(e, "pInf", who, where);
            c.TInf = requiredScalarEntry(e, "TInf", who, where);
            c.gamma = requiredScalarEntry(e, "gamma", who, where);
            // the fields it looks up by name (.C:66-68): this port hands it the solver's own
            const std::pair<const char*, const char*> names[] = {{"T", "T"}, {"p", "p"}, {"psi", "thermo:psi"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* w = literalEntry(e, nm.first);
                if (w && !w->empty() && w->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names `" + nm.first + " " + w->front() + "`; brae hands it the "
                                             "solver's own `" + nm.second + "`.");
                }
            }
            // doubleScalar SMALL (.C:86-94)
            if (c.pInf < 1.0e-15)
            {
                throw std::runtime_error(who + "unphysical pInf specified (pInf <= 0.0) (supersonicFreestreamFvPatchVector"
                                         "Field.C:86-94).");
            }
            // without one OpenFOAM extrapolates the cells (extrapolateInternal, .C:72-75), which this port does not
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value` entry: OpenFOAM starts it from the cells (extrapolateInternal, "
                                         "supersonicFreestreamFvPatchVectorField.C:72-75), which this port does not carry. "
                                         "Refused.");
            }
            std::vector<vector> v = d.valueUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                                   : d.values;
            if (v.size() != static_cast<std::size_t>(p.size))
            {
                throw std::runtime_error(who + "its `value` has " + std::to_string(v.size()) + " entries for "
                                         + std::to_string(p.size) + " faces.");
            }
            return std::make_unique<SupersonicFreestreamPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                    std::move(v), c);
        }
        else
        {
            throw std::runtime_error("brae: supersonicFreestream on patch " + p.name + " is a vector (velocity) BC.");
        }
    }
    // THE THERMAL CONDITIONS OF U09 (thermalPatchesCarried): built as what they are between updates -- the mixed four as
    // mixed, inletOutletTotalTemperature as inletOutlet, totalTemperature as fixedValue -- each holding its `value`, which
    // OpenFOAM's dictionary constructors read (and the thermo is built on) until the first update (they do not evaluate
    // when the value is given). The coefficients they are built with stand only until that update, which replaces every
    // one before anything reads them; the driver sets them again at every update.
    // fixedIncidentRadiation (fixedIncidentRadiationFvPatchScalarField.C:67-85): a fixedGradient whose gradient the radiation
    // model's emissivity, qrIncident and kappa give at every update (:145-169). Built as a mixed condition of valueFraction 0,
    // whose value and snGrad are fixedGradient's, holding its `value` and `gradient` when both are given (:80); without
    // them OpenFOAM takes the face cells' values and a zero gradient at construction (:80-84), which brae does not
    if (d.type == "fixedIncidentRadiation")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!thermalPatchesCarried())
            {
                throw std::runtime_error(who + "its gradient follows the radiation model at every update of T's patches; "
                                         "only rhoSimpleFoam's default device path carries it, on T. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue || !d.hasGradient)
            {
                throw std::runtime_error(who + "it gives no `value` and `gradient` pair; OpenFOAM then evaluates it from the "
                                         "cells at construction (fixedIncidentRadiationFvPatchScalarField.C:80-84), which "
                                         "brae does not. Give the patch both.");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            std::vector<scalar> gradient = d.gradientUniform ? std::vector<scalar>(n, d.gradientUniformValue)
                                                             : d.gradientValues;
            if (value.size() != n || gradient.size() != n)
            {
                throw std::runtime_error(who + "its value or gradient has the wrong number of entries for " + std::to_string(n)
                                         + " faces.");
            }
            auto mp = std::make_unique<NonFixingMixedPatchField>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                 /*freestream*/ false, value);
            mp->seedValueFraction(scalar(0));
            mp->setRefGrad(gradient);
            mp->setStartValue(value);
            return mp;
        }
    }
    if (d.type == "wallHeatTransfer" || d.type == "externalWallHeatFluxTemperature"
     || d.type == "lumpedMassWallTemperature" || d.type == "totalFlowRateAdvectiveDiffusive"
     || d.type == "inletOutletTotalTemperature" || d.type == "totalTemperature" || d.type == "smoluchowskiJumpT")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!thermalPatchesCarried())
            {
                throw std::runtime_error(who + "OpenFOAM recomputes it at every update of T's patches from the turbulence "
                                         "model's kappaEff, the flux or U (thermoTools; totalTemperature, finiteVolume), and "
                                         "only rhoSimpleFoam's default device path and rhoCentralFoam's CUDA arm carry it on "
                                         "T; this solver or field would hold the values it was built with. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> value;
            if (d.hasValue)
            {
                value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
                if (value.size() != n)
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
            }
            if (d.type == "totalTemperature" || d.type == "inletOutletTotalTemperature")
            {
                if (!d.hasInletValue || d.totalRefKey != "T0")
                {
                    throw std::runtime_error(who + "Required entry 'T0' missing (totalTemperatureFvPatchScalarField.C:81).");
                }
                std::vector<scalar> T0 = d.inletUniform ? std::vector<scalar>(n, d.inletUniformValue) : d.inletValues;
                if (T0.size() != n)
                {
                    throw std::runtime_error(who + "its T0 has " + std::to_string(T0.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
                // without a value, T0 (totalTemperatureFvPatchScalarField.C:83-86, inletOutletTotalTemperature...C:91-94)
                if (value.empty())
                {
                    value = T0;
                }
                if (d.type == "totalTemperature")
                {
                    return std::make_unique<FixedValuePatchField<scalar>>(p, false, scalar(0), value);
                }
                // refValue T0 where OpenFOAM's constructor sets 0 (:89): the first update replaces it on every face before
                // anything reads it, and he(0) in the energy boundary's construction would be no temperature at all
                return std::make_unique<InletOutletPatchField<scalar>>(p, false, scalar(0), T0, value, false);
            }
            if (value.empty())
            {
                // totalFlowRateAdvectiveDiffusive takes its refValue 1 (.C:73-77); the others require one, or evaluate
                // from the cells at construction (wallHeatTransferFvPatchScalarField.C:79-82, smoluchowskiJumpTFvPatch
                // ScalarField.C:106-110), which brae does not
                if (d.type != "totalFlowRateAdvectiveDiffusive")
                {
                    throw std::runtime_error(who + "it gives no `value`; OpenFOAM "
                                             + std::string(d.type == "wallHeatTransfer" || d.type == "smoluchowskiJumpT"
                                                           ? "then evaluates it from the cells at construction, which brae "
                                                             "does not. Give the patch a value."
                                                           : "requires one (readValueEntry MUST_READ)."));
                }
                value.assign(n, scalar(1));
            }
            std::unique_ptr<MixedPatchField<scalar>> mp;
            if (d.type == "externalWallHeatFluxTemperature")
            {
                mp = std::make_unique<NonFixingMixedPatchField>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            }
            else
            {
                mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                               /*freestream*/ false, value);
            }
            // valueFraction 1 and refValue the value (externalWallHeatFluxTemperature without mixed entries,
            // lumpedMassWallTemperature), 0 for the other two (wallHeatTransferFvPatchScalarField.C:75-77,
            // totalFlowRateAdvectiveDiffusiveFvPatchScalarField.C:70-72)
            const bool fixed = d.type == "externalWallHeatFluxTemperature" || d.type == "lumpedMassWallTemperature";
            mp->seedValueFraction(fixed ? scalar(1) : scalar(0));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            mp->setStartValue(value);
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of a scalar T.");
        }
    }
    // THE MARSHAK CONDITIONS ON G (radiationPatchesCarried): built as the mixed condition their dictionary constructors
    // make -- refGrad 0, valueFraction 1 -- holding the value OpenFOAM's constructor leaves: MarshakRadiation's `value`, 0
    // without one (MarshakRadiationFvPatchScalarField.C:76-89). MarshakRadiationFixedTemperature's value is 4 sigma
    // Trad^4 (MarshakRadiationFixedTemperatureFvPatchScalarField.C:77-86), which the P1 model sets as it reads Trad.
    if (d.type == "MarshakRadiation" || d.type == "MarshakRadiationFixedTemperature")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!radiationPatchesCarried())
            {
                throw std::runtime_error(who + "OpenFOAM recomputes it at every update of G from the temperature, the P1 "
                                         "model's gammaRad and the patch emissivity (MarshakRadiationFvPatchScalarField.C:"
                                         "121-165), and only the P1 radiation model of rhoSimpleFoam carries it, on its G; "
                                         "this solver or field would hold the values it was built with. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> value(n, scalar(0));
            if (d.hasValue && d.type == "MarshakRadiation")
            {
                value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
                if (value.size() != n)
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
            }
            auto mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            mp->seedValueFraction(scalar(1));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of the scalar G.");
        }
    }
    if (d.type == "compressible::externalWallHeatFluxTemperature")
    {
        // OpenFOAM v2412 registers the condition as externalWallHeatFluxTemperature only (thermoTools'
        // makePatchTypeField); this older spelling is not a type it reads
        throw std::runtime_error(
            "brae: patch " + p.name + " uses compressible::externalWallHeatFluxTemperature, a spelling OpenFOAM v2412 "
            "does not register (its type is externalWallHeatFluxTemperature, which rhoSimpleFoam and rhoCentralFoam "
            "carry on T).");
    }
    // movingWallVelocity -- OF movingWallVelocityFvPatchVectorField. It IS a fixedValue: updateCoeffs()
    // does `vectorField::operator=(Uwall())` and then defers to fixedValueFvPatchVectorField, and on a
    // STATIC mesh (`if (mesh.moving())` is false) it never assigns at all and is exactly the `value`
    // entry. So the patch field is a plain fixedValue here; the solver overwrites its refValue each
    // step from movingWallVelocity() when the mesh moves, which is the same split OF uses.
    //
    // A case that declares it WITHOUT a moving mesh therefore behaves correctly by construction: no
    // move, no overwrite, the value entry stands -- which is what OF does.
    if (d.type == "movingWallVelocity")
    {
        const auto v = inletOrValue(d);
        return std::make_unique<FixedValuePatchField<T>>(p, v.uniform, v.uniformValue, v.values);
    }
    if (d.type == "rotatingWallVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!d.hasRwOmega || mag(d.rwAxis) <= scalar(0))
            {
                throw std::runtime_error(
                    "brae: rotatingWallVelocity on patch " + p.name + " needs `origin`, a non-zero `axis` and "
                    "`omega` (rotatingWallVelocityFvPatchVectorField.C:52-54).");
            }
            // A WRITTEN `value` IS HONOURED, as OpenFOAM honours it: readValueEntry succeeds, updateCoeffs is
            // NOT called, and the file's value stands until the first updateCoeffs of the run
            // (rotatingWallVelocityFvPatchVectorField.C:62-68). brae's evaluate() is that updateCoeffs, so the
            // value is seeded here and replaced there. It used to be refused, which stopped
            // RAS/mixerVesselAMI on both arms -- its `shaft` patch writes one.
            if (d.hasValue)
            {
                return std::make_unique<RotatingWallVelocityPatchField>(
                    p, d.rwOrigin, d.rwAxis, d.rwOmega, d.valueUniform, d.uniformValue, d.values);
            }
            return std::make_unique<RotatingWallVelocityPatchField>(p, d.rwOrigin, d.rwAxis, d.rwOmega);
        }
        else
        {
            throw std::runtime_error("brae: rotatingWallVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    // the wall velocities of unit U12 (half B): TranslatingWallVelocityPatchField and TransformSlipPatchField above
    if (d.type == "translatingWallVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!d.twUForm.empty())
            {
                throw std::runtime_error(
                    "brae: translatingWallVelocity on patch " + p.name + " gives `U` as `" + d.twUForm + " ...`. It is "
                    "a Function1 of time (translatingWallVelocityFvPatchVectorField.C:56, :110-111) and brae reads its "
                    "`constant` form only; refusing rather than holding a varying wall velocity fixed.");
            }
            if (!d.hasTwU)
            {
                throw std::runtime_error(
                    "brae: translatingWallVelocity on patch " + p.name + " has no `U` entry, which OpenFOAM requires "
                    "(translatingWallVelocityFvPatchVectorField.C:56).");
            }
            return std::make_unique<TranslatingWallVelocityPatchField>(p, d.twU);
        }
        else
        {
            throw std::runtime_error("brae: translatingWallVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    if (d.type == "fixedNormalInletOutletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: fixedNormalInletOutletVelocity on patch " + p.name + ": ";
            // fixTangentialInflow is dict.lookup (mandatory), normalVelocity dict.subDict (mandatory) and value
            // MUST_READ (fixedNormalInletOutletVelocityFvPatchVectorField.C:68-75)
            if (!d.hasFniovTangential)
            {
                throw std::runtime_error(who + "no `fixTangentialInflow`, which OpenFOAM requires (.C:68).");
            }
            if (!d.hasFniovNormal)
            {
                throw std::runtime_error(who + "no `normalVelocity` dictionary, which OpenFOAM requires (.C:69-72).");
            }
            if (d.fniovNormalType != "fixedValue" || !d.fniovNormalOther.empty())
            {
                throw std::runtime_error(
                    who + "its `normalVelocity` is `" + d.fniovNormalType + "`"
                    + (d.fniovNormalOther.empty() ? std::string() : " with `" + d.fniovNormalOther + "`")
                    + "; brae runs it with a plain fixedValue normalVelocity only, whose value does not move "
                    "(normalVelocity_->evaluate() at every updateCoeffs, .C:162).");
            }
            if (!d.hasFniovNormalValue)
            {
                throw std::runtime_error(who + "its fixedValue `normalVelocity` has no `value`.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value`, which OpenFOAM requires (readValueEntry MUST_READ, .C:74).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<vector> normal(n);
            std::vector<vector> value(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                normal[i] = d.fniovNormalUniform ? d.fniovNormalUniformValue : d.fniovNormalValues.at(i);
                value[i] = d.valueUniform ? d.uniformValue : d.values.at(i);
            }
            return std::make_unique<FixedNormalInletOutletVelocityPatchField>(
                p,
                d.fniovTangential,
                std::move(normal),
                std::move(value));
        }
        else
        {
            throw std::runtime_error(
                "brae: fixedNormalInletOutletVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    if (d.type == "pressureInletOutletParSlipVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: pressureInletOutletParSlipVelocity on patch " + p.name + ": ";
            // value MUST_READ (pressureInletOutletParSlipVelocityFvPatchVectorField.C:83)
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value`, which OpenFOAM requires (readValueEntry MUST_READ, .C:83).");
            }
            // phi and rho name the fields its updateCoeffs looks up (.C:79-80, :124, :139); the drivers that carry it
            // hand it their own flux and registered rho
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            if (d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + "names `rho " + d.flowRateRhoName + "`; brae hands it the registered rho.");
            }
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                : d.values;
            return std::make_unique<PressureInletOutletParSlipVelocityPatchField>(
                p,
                std::move(readValue));
        }
        else
        {
            throw std::runtime_error(
                "brae: pressureInletOutletParSlipVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    if (d.type == "rotatingPressureInletOutletVelocity")
    {
        // pressureInletOutletVelocity whose refValue is the tangential part of -omega ^ (Cf - axis (axis & Cf)), set at
        // construction (rotatingPressureInletOutletVelocityFvPatchVectorField.C:35-50, :92-94): the tangentialVelocity
        // the piov branch above builds for the drivers that carry it, and interFoam claims before the factory runs
        // (inter_case_cpp.cu, claimTangentialVelocity) and builds as that pressureInletOutletVelocity. A
        // `tangentialVelocity` entry of the rotating type's own is read by the base constructor (pressureInletOutlet
        // VelocityFvPatchVectorField.C:86-92) and overwritten by this refValue (:97), its write leaving it out
        // (:127-136): read and never used, so it is not parsed here either (foam_field_reader.cuh, tvUnparsed).
        // A driver whose update forms the directionMixed value from the refValue (carriesRotatingPiov: simpleFoam's,
        // pimpleFoam's and rhoSimpleFoam's DeviceSimpleSolver) is handed the same pressureInletOutletVelocity here,
        // the tangential velocity formed as interFoam's claim forms it.
        if constexpr (std::is_same<T, vector>::value)
        {
            if (genericUpdateCarried() & carriesRotatingPiov)
            {
                const std::string who = "brae: patch " + p.name + " is rotatingPressureInletOutletVelocity ";
                if (!d.rpOmegaForm.empty() || !d.hasRpOmega)
                {
                    throw std::runtime_error(
                        who + (d.hasRpOmega ? std::string("with `omega` as `") + d.rpOmegaForm + " ...`"
                                            : std::string("with no `omega`"))
                        + "; OpenFOAM requires it (Function1<vector>::New, .C:92) and brae reads its `constant (x y z)` "
                          "form only.");
                }
                if (!(mag(d.rpOmega) > scalar(0)))
                {
                    // OpenFOAM divides by mag(omega) unguarded (.C:41): the axis of a zero rate is undefined
                    throw std::runtime_error(who + "with a zero `omega`, whose axis OpenFOAM forms as omega/mag(omega) "
                                             "(.C:41).");
                }
                auto piov = std::make_unique<PressureInletOutletVelocityPatchField<T>>(
                    p,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
                // BRAE_CONTROL_ROTATING_PIOV_NO_ROTATION=1: the rotation left out, a plain pressureInletOutletVelocity --
                // the rows' wrong form (as interFoam's claim)
                static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_PIOV_NO_ROTATION") != nullptr;
                if (!noRotation && p.size > 0)
                {
                    const vector om = d.rpOmega;
                    const vector axisHat = om/mag(om);
                    std::vector<vector> tv(static_cast<std::size_t>(p.size));
                    for (std::size_t i = 0; i < tv.size(); ++i)
                    {
                        const vector& cf = p.Cf[i];
                        tv[i] = cross(om*scalar(-1), cf - axisHat*dot(axisHat, cf));
                    }
                    piov->setTangentialVelocity(std::move(tv));
                }
                return piov;
            }
        }
        throw std::runtime_error(
            "brae: patch " + p.name + " is rotatingPressureInletOutletVelocity, a pressureInletOutletVelocity with a "
            "tangential inflow velocity from `omega`, which this solver does not apply -- it would silently run with zero "
            "tangential velocity. Only interFoam and the drivers on DeviceSimpleSolver carry it.");
    }
    // fixedShearStress (fixedShearStressFvPatchVectorField.C:49-60): `tau` getOrDefault Zero, `value` not read
    if (d.type == "fixedShearStress")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (fixedShearStress): ";
            if (!(genericUpdateCarried() & carriesFixedShearStress))
            {
                throw std::runtime_error(who + "its value is recomputed from the momentum transport's nuEff on the patch "
                                         "and the cells at every updateCoeffs (fixedShearStressFvPatchVectorField.C:99-126), "
                                         "which this solver does not do. Refusing rather than hold the patch at its cells' "
                                         "values.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            vector tau0{0, 0, 0};
            if (literalEntry(e, "tau"))
            {
                tau0 = requiredVectorEntry(e, "tau", who, "fixedShearStressFvPatchVectorField.C:57");
            }
            return std::make_unique<FixedShearStressPatchField>(
                p,
                tau0);
        }
        else
        {
            throw std::runtime_error("brae: fixedShearStress is a vector condition (patch " + p.name + ").");
        }
    }
    // pressurePIDControlInletVelocity (pressurePIDControlInletVelocityFvPatchVectorField.C:125-150)
    if (d.type == "pressurePIDControlInletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (pressurePIDControlInletVelocity): ";
            if (!(genericUpdateCarried() & carriesPressurePIDControl))
            {
                throw std::runtime_error(who + "its inflow is recomputed by a PID controller on the pressure drop between "
                                         "two face zones at every updateCoeffs, with its error carried from one time step "
                                         "to the next (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332), which "
                                         "this solver does not do. Refusing rather than hold the patch at its file value.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const auto word = [&](
                const std::string& key,
                const std::string& dflt,
                bool required) -> std::string
            {
                const std::vector<std::string>* v = literalEntry(e, key);
                if (!v || v->empty())
                {
                    if (required)
                    {
                        throw std::runtime_error(who + "Required entry '" + key + "' missing (.C:" +
                                                 std::string(key == "upstream" ? "134" : "135") + ").");
                    }
                    return dflt;
                }
                return v->back();
            };
            const auto optionalScalar = [&](
                const std::string& key,
                scalar dflt) -> scalar
            {
                return literalEntry(e, key) ? requiredScalarEntry(e, key, who, "pressurePIDControlInletVelocity") : dflt;
            };
            PressurePIDControlInletVelocityPatchField::Controls c;
            c.upstream = word("upstream", "", true);
            c.downstream = word("downstream", "", true);
            c.deltaP = requiredScalarEntry(e, "deltaP", who, ".C:138");
            c.shapeFactor = optionalScalar("shapeFactor", 0);
            c.pName = word("p", "p", false);
            c.rhoName = word("rho", "none", false);
            c.P = requiredScalarEntry(e, "P", who, ".C:141");
            c.I = requiredScalarEntry(e, "I", who, ".C:142");
            c.D = requiredScalarEntry(e, "D", who, ".C:143");
            c.error = optionalScalar("error", 0);
            c.errorIntegral = optionalScalar("errorIntegral", 0);
            // CONTROL BRAE_CONTROL_PID_RESTART_STATE_UNREAD=1: a restart's error and errorIntegral left at zero (the restart
            // arm's control; a start from a file without them is unchanged)
            static const bool stateUnread = std::getenv("BRAE_CONTROL_PID_RESTART_STATE_UNREAD") != nullptr;
            if (stateUnread)
            {
                c.error = 0;
                c.errorIntegral = 0;
            }
            // the drivers that carry it hand it their own p and flux; another name would be another field
            if (c.pName != "p")
            {
                throw std::runtime_error(who + "names `p " + c.pName + "`; brae hands it the solver's own p.");
            }
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            const std::map<std::string, std::vector<label>> zones = readCaseFaceZones(d.sourcePath, who);
            const auto zoneFaces = [&](const std::string& name) -> std::vector<label>
            {
                const auto it = zones.find(name);
                if (it == zones.end())
                {
                    // mesh.faceZones()[name] stops on a zone that is not there (.C:40 of the Templates)
                    throw std::runtime_error(who + "faceZone '" + name + "' is not in constant/polyMesh/faceZones.");
                }
                return it->second;
            };
            c.upstreamFaces = zoneFaces(c.upstream);
            c.downstreamFaces = zoneFaces(c.downstream);
            return std::make_unique<PressurePIDControlInletVelocityPatchField>(
                p,
                d.valueUniform,
                d.uniformValue,
                d.values,
                std::move(c));
        }
        else
        {
            throw std::runtime_error("brae: pressurePIDControlInletVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    // fluxCorrectedVelocity (fluxCorrectedVelocityFvPatchVectorField.C:68-78): zeroGradient's dictionary constructor,
    // `phi` and `rho` getOrDefault "phi" and "rho"
    if (d.type == "fluxCorrectedVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (fluxCorrectedVelocity): ";
            if (!(genericUpdateCarried() & carriesFluxCorrectedVelocity))
            {
                throw std::runtime_error(who + "its evaluate replaces the normal component with the flux's at every "
                                         "evaluate (fluxCorrectedVelocityFvPatchVectorField.C:90-121), which this solver does "
                                         "not do. Refusing rather than run it as the zeroGradient it derives from.");
            }
            // phi and rho name the fields its evaluate looks up (.C:76-77, :104, :114); the drivers that carry it hand it
            // their own flux and registered rho
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            if (d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + "names `rho " + d.flowRateRhoName + "`; brae hands it the registered rho.");
            }
            return std::make_unique<FluxCorrectedVelocityPatchField>(p);
        }
        else
        {
            throw std::runtime_error("brae: fluxCorrectedVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    // maxwellSlipU (rhoCentralFoam's BCs), on a solver that does not build its own: built where the driver recomputes it
    // (MaxwellSlipScope, rhoSimpleFoam), from its dictionary constructor (maxwellSlipUFvPatchVectorField.C:76-123)
    if (d.type == "maxwellSlipU")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (maxwellSlipU): ";
            if (!maxwellSlipCarried())
            {
                throw std::runtime_error(who + "its valueFraction and refValue are recomputed from mu, rho and psi at "
                                         "every update (maxwellSlipUFvPatchVectorField.C:148-192), which this driver does "
                                         "not do; rhoSimpleFoam and rhoCentralFoam carry it. Refusing rather than hold the "
                                         "patch at the values it was built with.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p, who);
            const std::pair<const char*, const char*> names[] = {{"T", "T"}, {"rho", "rho"}, {"psi", "thermo:psi"},
                                                                 {"mu", "thermo:mu"}, {"tauMC", "tauMC"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* v = literalEntry(e, nm.first);
                if (v && !v->empty() && v->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names " + nm.first + " `" + v->front() + "`; this solver's is `"
                                             + nm.second + "`.");
                }
            }
            const scalar a = requiredScalarEntry(e, "accommodationCoeff", who, "maxwellSlipUFvPatchVectorField.C:91");
            if (std::fabs(a) < 1.0e-15 || std::fabs(a) > 2.0)
            {
                throw std::runtime_error(who + "unphysical accommodationCoeff_ specified(0 < accommodationCoeff_ <= 1) "
                                         "(maxwellSlipUFvPatchVectorField.C:96-106).");
            }
            // thermalCreep and curvature default on (:93-94). The curvature term reads tauMC (:182-189), a field only
            // rhoCentralFoam registers (rhoCentralFoam.C:221): OpenFOAM's rhoSimpleFoam stops at its first update with
            // "failed lookup of tauMC" (v2412, run 2026-12-15). Thermal creep (:170-180) the driver forms
            // (DeviceSimpleSolver::updateMaxwellSlipU)
            if (e.switchOr("curvature", true))
            {
                throw std::runtime_error(who + "curvature is on (its default): the term reads tauMC, which only "
                                         "rhoCentralFoam registers (rhoCentralFoam.C:221), so OpenFOAM's own run of this "
                                         "solver stops at the patch's first update (failed lookup of tauMC).");
            }
            const bool thermalCreep = e.switchOr("thermalCreep", true);
            // Uwall, a vectorField (:92): the uniform form, the one its write gives a uniform wall velocity
            const std::vector<std::string>* uw = literalEntry(e, "Uwall");
            std::vector<scalar> uwc;
            if (uw && uw->size() > 1 && uw->front() == "uniform")
            {
                std::string joined;
                for (std::size_t i = 1; i < uw->size(); ++i)
                {
                    joined += " " + (*uw)[i];
                }
                static const std::regex num(R"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)");
                for (std::sregex_iterator it(joined.begin(), joined.end(), num), end; it != end; ++it)
                {
                    uwc.push_back(foamReadScalar(it->str()));
                }
            }
            if (uwc.size() != 3)
            {
                throw std::runtime_error(who + "its Uwall is not `uniform (x y z)`, the only form this port reads.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "it has no `value`: OpenFOAM's constructor then leaves the patch's values "
                                         "unset (maxwellSlipUFvPatchVectorField.C:108-122).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            const bool both = d.hasRefValue && d.hasValueFraction;
            std::vector<vector> value(n);
            std::vector<scalar> fraction(n);
            std::vector<vector> reference(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                value[i] = d.valueUniform ? d.uniformValue : d.values.at(i);
                fraction[i] = both ? (d.vfUniform ? d.vfUniformValue : d.vfValues.at(i)) : scalar(1);
                reference[i] = both ? (d.refValueUniform ? d.refValueUniformValue : d.refValues.at(i)) : value[i];
            }
            return std::make_unique<MaxwellSlipUPatchField>(
                p,
                std::move(fraction),
                std::move(reference),
                std::vector<vector>(n, vector{uwc[0], uwc[1], uwc[2]}),
                a,
                thermalCreep,
                std::move(value));
        }
        else
        {
            throw std::runtime_error("brae: maxwellSlipU on patch " + p.name + " of a non-vector field.");
        }
    }
    if (d.type == "partialSlip" || d.type == "fixedNormalSlip")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::size_t n = static_cast<std::size_t>(p.size);
            const bool partial = d.type == "partialSlip";
            std::vector<scalar> fraction(n, scalar(0));
            std::vector<vector> reference(n, vector{0, 0, 0});
            std::vector<vector> fixedValue(n, vector{0, 0, 0});
            if (partial)
            {
                // valueFraction is MUST_READ (partialSlipFvPatchField.C:74); refValue LAZY_READ, zero when absent
                // (:73, :79-80)
                if (!d.hasValueFraction)
                {
                    throw std::runtime_error(
                        "brae: partialSlip on patch " + p.name + " has no `valueFraction`, which OpenFOAM requires "
                        "(partialSlipFvPatchField.C:74).");
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    fraction[i] = d.vfUniform ? d.vfUniformValue : d.vfValues.at(i);
                }
                if (d.hasRefValue)
                {
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        reference[i] = d.refValueUniform ? d.refValueUniformValue : d.refValues.at(i);
                    }
                }
            }
            else
            {
                if (!d.hasFnsValue)
                {
                    throw std::runtime_error(
                        "brae: fixedNormalSlip on patch " + p.name + " has no `fixedValue`, which OpenFOAM requires "
                        "(fixedNormalSlipFvPatchField.C:71).");
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    fixedValue[i] = d.fnsUniform ? d.fnsUniformValue : d.fnsValues.at(i);
                }
            }
            return std::make_unique<TransformSlipPatchField>(
                p,
                partial,
                std::move(fraction),
                std::move(reference),
                std::move(fixedValue));
        }
        else
        {
            // OpenFOAM instantiates both for every type; on a scalar the transform is the identity and the condition
            // a different one (a lerp to refValue, or the fixedValue's normal part of nothing), which brae does not build
            throw std::runtime_error(
                "brae: " + d.type + " on patch " + p.name + " of a non-vector field; brae builds it on a velocity "
                "only.");
        }
    }
    throw std::runtime_error("brae: unsupported BC type '" + d.type + "' on patch " + p.name);
}

// OF freestreamVelocity::updateCoeffs / freestreamPressure::updateCoeffs -- the host form.
//
//   velocity: valueFraction = 0.5 - 0.5*(Up & nf)/mag(Up)
//   pressure: valueFraction = 0.5 + 0.5*(Up & nf)/mag(Up)
//
// `Up` is the patch's CURRENT velocity, i.e. whatever the previous evaluate left there, so calling this
// before the field is re-evaluated reproduces OpenFOAM's own one-iteration lag. A face with no flow
// (mag(Up) == 0) is refused by name: OpenFOAM divides by mag(Up) unguarded
// (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119), and the 0.5 this
// kept there is a blend it never forms. CONTROL BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF=1: the 0.5, as before.
//
// Only patches that ARE mixed are touched; everything else is left alone.
template <typename T>
void updateMixedFreestream(
    std::vector<std::unique_ptr<fvPatchField<T>>>& boundary,
    const std::vector<std::vector<vector>>&        Ubnd,
    const std::vector<FvPatch>&                    patches)
{
    for (std::size_t pi = 0; pi < patches.size() && pi < boundary.size(); ++pi)
    {
        MixedPatchField<T>* mp = dynamic_cast<MixedPatchField<T>*>(boundary[pi].get());
        if (!mp) continue;
        // ONLY the freestream family, which is bcCategory 5. This used to be implied by the dynamic_cast
        // -- freestreamVelocity/freestreamPressure were the only mixed patches brae had -- and stopped
        // being implied when inletOutlet and outletInlet were reparented onto MixedPatchField to give
        // them the Robin coefficients. They are governed by the FLUX SIGN, a binary switch, not by the
        // continuous flow-angle blend below; applying this to them overwrites the valueFraction their own
        // updateFromFlux just set. Measured on sbMatched, whose outlet is inletOutlet: rAU 1.24e-02 and
        // the momentum internalCoeffs 2.76e-01 against OpenFOAM.
        if (mp->bcCategory() != 5) continue;
        if (pi >= Ubnd.size() || Ubnd[pi].size() != static_cast<std::size_t>(patches[pi].size)) continue;

        static const bool zeroUpHalf = std::getenv("BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF") != nullptr;
        const scalar sign = mp->mixedVelocitySign() ? -1.0 : 1.0;
        std::vector<scalar> vf(patches[pi].size, 0.5);
        for (label i = 0; i < patches[pi].size; ++i)
        {
            const vector& Up = Ubnd[pi][i];
            const scalar mu = mag(Up);
            if (mu > 0.0)
            {
                vf[i] = 0.5 + sign * 0.5 * dot(Up, patches[pi].nf[i]) / mu;
            }
            else if (!zeroUpHalf)
            {
                throw std::runtime_error(
                    "brae: " + std::string(mp->mixedVelocitySign() ? "freestreamVelocity" : "freestreamPressure")
                    + " on patch " + patches[pi].name + ": the patch velocity is zero on face " + std::to_string(i)
                    + ". OpenFOAM's valueFraction there divides by mag(Up) = 0 "
                    "(freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119), which it "
                    "does not guard; refused rather than taking 0.5.");
            }
        }
        mp->setValueFraction(std::move(vf));
    }
}

} // namespace brae
