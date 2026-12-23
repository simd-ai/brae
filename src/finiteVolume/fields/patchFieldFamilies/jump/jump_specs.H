// fv_patch_field.cuh, family jump:
//     the fan curve, the jump-cyclic, porous-baffle and swirl-fan specifications and laws
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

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

