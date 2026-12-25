// compressibleRAS_cpp.cu -- the case half of OpenFOAM's compressible RAS model (see the header).
#include "compressibleRAS_cpp.cuh"

#include "cell_wall_dist.cuh"
#include "foam_dict.cuh"
#include "solver_norm.cuh"   // refuseSolverNormNone
#include "foam_field_reader.cuh"
#include "fv_patch_field.cuh"
#include "near_wall_dist.cuh"
#include "nut_wall_function.cuh"   // NutWall, the kind the kOmegaSST device kernel dispatches on
#include "scheme_parse.cuh"
#include "turbulence_setup.cuh"   // readUPlusTable

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace brae {
namespace compressibleRAS {

namespace {

[[noreturn]] void refuse(const std::string& why)
{
    throw std::runtime_error("brae compressible RAS: " + why);
}

bool isConstraint(const std::string& t)
{
    return t == "empty" || t == "symmetryPlane" || t == "symmetry" || t == "wedge" || t == "slip";
}

// fvSchemes entry text for `key` in `block`, as OpenFOAM resolves it (ofSchemeStatement, below)
std::string scheme(const std::string& caseDir, const char* block, const std::string& key)
{
    return ofSchemeStatement(caseDir, block, key);
}

// div(phi,<field>): the forms the closure runs -- Gauss upwind, Gauss limitedLinear <k>, Gauss linearUpwind
// <grad>, each optionally `bounded`; anything else refused by name
DivScheme divScheme(const std::string& caseDir, const std::string& key)
{
    const std::string s = scheme(caseDir, "divSchemes", key);
    std::smatch m;
    DivScheme d;
    std::string rest = s;
    if (rest.rfind("bounded ", 0) == 0)
    {
        d.bounded = true;
        rest = rest.substr(8);
    }
    if (rest == "Gauss upwind") return d;
    if (std::regex_match(rest, m, std::regex(R"(Gauss limitedLinear ([0-9.eE+-]+))")))
    {
        d.limitedLinear = true;
        d.limiterCoeff = std::stod(m[1]);
        // limitedLinear.H:67-76: k is read with no default and OpenFOAM stops outside [0, 1]; the coefficient was
        // taken here whatever it was
        if (d.limiterCoeff < 0 || d.limiterCoeff > 1)
            refuse("fvSchemes resolves " + key + " to `" + s + "`: limitedLinear's coefficient should be >= 0 and <= 1 "
                   "(limitedLinear.H:67-76, where OpenFOAM stops with the same FatalIOError).");
        return d;
    }
    if (std::regex_match(rest, m, std::regex(R"(Gauss linearUpwind (\S+))")))
    {
        d.linearUpwind = true;
        // THE GRADIENT IT NAMES. linearUpwind.H's constructor builds gradScheme::New(mesh, mesh.gradScheme(name)):
        // the gradSchemes entry of that name, else the last pattern matching it, else `default`. This accepted any
        // name and ran the correction on an unlimited Gauss gradient, so `linearUpwind limited` beside
        // `limited cellLimited Gauss linear 1` ran unlimited. The closure carries Gauss linear, optionally cellLimited
        // (KOmegaSSTInput::luGradK); any other gradient is refused by name.
        d.luGradName = m[1];
        const std::string g = scheme(caseDir, "gradSchemes", d.luGradName);
        std::smatch gm;
        if (g == "Gauss linear")
        {
            d.luGradK = 0.0;
        }
        else if (std::regex_match(g, gm, std::regex(R"(cellLimited Gauss linear ([0-9.eE+-]+))")))
        {
            d.luGradK = std::stod(gm[1]);
            if (d.luGradK < 0 || d.luGradK > 1)
                refuse("fvSchemes gradSchemes resolves " + d.luGradName + " (the gradient " + key + "'s linearUpwind "
                       "names) to `" + g + "`: cellLimited's coefficient should be >= 0 and <= 1 (cellLimitedGrad.C).");
        }
        else
        {
            refuse("fvSchemes gradSchemes resolves " + d.luGradName + ", the gradient " + key + "'s `Gauss linearUpwind "
                   + d.luGradName + "` names, to `" + g + "`. linearUpwind's correction is ported with `Gauss linear` "
                   "and `cellLimited Gauss linear <k>` gradients; give the entry one of those.");
        }
        return d;
    }
    refuse("fvSchemes resolves " + key + " to `" + s + "`; ported: Gauss upwind, Gauss limitedLinear <k>, Gauss "
           "linearUpwind <grad>, each optionally bounded.");
}

SolveCtl solveCtl(const FoamDict& fv, const std::string& field)
{
    const FoamDict* sol = fv.subDict("solvers");
    const FoamDict* e = sol ? sol->subDict(field) : nullptr;   // literal, else the last matching regex key
    if (!e) refuse("fvSolution solvers has no entry for " + field + " (OpenFOAM stops at its first solve).");
    refuseSolverNormNone(e, field, "this RAS closure");
    if (e->wordOr("solver", "") != "smoothSolver")
        refuse("fvSolution solver for " + field + " is `" + e->wordOr("solver", "") + "`; ported: smoothSolver.");
    const std::string sm = e->wordOr("smoother", "");
    if (sm != "GaussSeidel" && sm != "symGaussSeidel")
        refuse("fvSolution smoother for " + field + " is `" + sm + "`; ported: GaussSeidel, symGaussSeidel.");
    SolveCtl c;
    c.tol = e->scalarOr("tolerance", 1e-6);
    c.relTol = e->scalarOr("relTol", 0);
    c.maxIter = e->intOr("maxIter", 1000);
    c.minIter = e->intOr("minIter", 0);
    c.nSweeps = e->intOr("nSweeps", 1);
    c.symmetric = (sm == "symGaussSeidel");
    return c;
}

std::vector<scalar> flat(GeometricField<scalar>& f, const std::vector<FvPatch>& patches)
{
    std::vector<scalar> out;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const std::vector<scalar>& v = f.boundary[pi]->value();
        for (label i = 0; i < patches[pi].size; ++i)
            out.push_back(static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : scalar(0));
    }
    return out;
}

} // namespace

std::string ofSchemeStatement(const std::string& caseDir, const std::string& block, const std::string& key)
{
    std::string body = fvSchemesBlock(readFvSchemesText(caseDir), block);
    if (!body.empty() && body[0] == '{') body.erase(0, 1);
    std::string lit, pat, def;
    bool haveLit = false, havePat = false, haveDef = false;
    std::size_t a = 0;
    while (a < body.size())
    {
        const std::size_t e = body.find(';', a);
        const std::string st = body.substr(a, e == std::string::npos ? std::string::npos : e - a);
        a = (e == std::string::npos) ? body.size() : e + 1;
        std::string norm;   // the statement's words, single-spaced
        for (char ch : st)
        {
            const bool ws = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
            if (ws) { if (!norm.empty() && norm.back() != ' ') norm += ' '; }
            else norm += ch;
        }
        while (!norm.empty() && norm.front() == ' ') norm.erase(0, 1);
        while (!norm.empty() && norm.back() == ' ') norm.pop_back();
        const std::size_t k = norm.find(' ');
        if (k == std::string::npos) continue;
        const std::string kw = norm.substr(0, k);
        const std::string val = norm.substr(k + 1);
        if (kw.size() > 1 && kw.front() == '"' && kw.back() == '"')
        {
            bool matches = false;
            try
            {
                matches = std::regex_match(key, compileFoamRegex(kw.substr(1, kw.size() - 2)));
            }
            catch (...)
            {
            }
            if (matches)
            {
                pat = val;   // the LAST matching pattern wins
                havePat = true;
            }
        }
        else if (kw == key)
        {
            lit = val;
            haveLit = true;
        }
        else if (kw == "default")
        {
            def = val;
            haveDef = true;
        }
    }
    if (haveLit) return lit;
    if (havePat) return pat;
    return haveDef ? def : std::string();
}

Case readCase(const std::string& caseDir, const std::string& startDir, const PrimitiveMesh& m, const FvGeometry& g,
              const std::vector<FvPatch>& patches, const GeometricField<vector>& U, bool lts,
              const FoamDict* fvSolution, const FoamDict* turbulenceProperties)
{
    Case c;
    std::string tpath = caseDir + "/constant/turbulenceProperties";
    if (!std::filesystem::exists(tpath)) tpath = caseDir + "/constant/momentumTransport";
    const FoamDict tpOwn = turbulenceProperties ? FoamDict{} : readDict(tpath);
    const FoamDict& tp = turbulenceProperties ? *turbulenceProperties : tpOwn;
    const std::string sim = tp.wordOr("simulationType", "");
    if (sim == "laminar")
    {
        const FoamDict* lam = tp.subDict("laminar");
        const std::string lm = lam ? lam->wordOr("model", lam->wordOr("laminarModel", "Stokes")) : "Stokes";
        if (lm != "Stokes")
            refuse("laminar model `" + lm + "`; ported: Stokes (laminarModel.C's default).");
        return c;
    }
    if (sim != "RAS")
        refuse("simulationType `" + sim + "`; ported: laminar and RAS (kOmegaSST). LES is not ported.");
    const FoamDict* ras = tp.subDict("RAS");
    if (!ras) refuse("simulationType RAS without a RAS dictionary.");
    // RASModel.C:140-144: getCompat<word>("model", {{"RASModel", -2006}})
    c.model = ras->found("model") ? ras->wordOr("model", "") : ras->wordOr("RASModel", "");
    if (c.model != "kOmegaSST")
        refuse("RAS model `" + c.model + "`; ported: kOmegaSST (milestone J).");
    if (!ras->switchOr("turbulence", true))
        refuse("RAS turbulence off: the model's correct() returns early and its nut stays the file's; not ported.");
    readKOmegaSSTCoeffs(ras, c.co);
    // decayControl (kOmegaSSTBase.C:449-468, setDecayControl): on, the omega equation gains beta*sqr(omegaInf) and the k
    // equation betaStar*omegaInf*kInf (:584, :609); off, OpenFOAM reads kInf and omegaInf and zeroes them, so the two
    // terms vanish. The closure carries neither term, and the switch was never read here: refused when on.
    {
        const FoamDict* kc = ras->optionalSubDict("kOmegaSSTCoeffs");
        if (kc->switchOr("decayControl", false))
            refuse("kOmegaSSTCoeffs sets `decayControl " + kc->wordOr("decayControl", "on") + "`. OpenFOAM then adds "
                   "beta*sqr(omegaInf) to the omega equation and betaStar*omegaInf*kInf to k's (kOmegaSSTBase.C:584, "
                   ":609); the closure carries neither term. Not ported yet; remove decayControl (its kInf and omegaInf "
                   "are zeroed when it is off).");
        kc->find("kInf");       // read and zeroed by OpenFOAM when decayControl is off (kOmegaSSTBase.C:463-467)
        kc->find("omegaInf");
    }
    // EddyDiffusivity::correctNut (EddyDiffusivity.C:36-38): Prt from the coeffDict, RASModel's
    // optionalSubDict(type + "Coeffs"), default 1.0
    const FoamDict* coeffs = ras->subDict("kOmegaSSTCoeffs");
    c.Prt = (coeffs ? coeffs : ras)->scalarOr("Prt", 1.0);
    c.on = true;

    // EVERY WALL FUNCTION'S OWN Cmu, kappa and E are applied per face on this closure: nut's (nutCmu25 .. nutYplLam below),
    // omega's and its beta1 (CompressibleRAS's fillEpsilonWallCoeffs), kLowRe's and alphatJayatilleke's per face. So the
    // reader no longer announces them as unhonoured, as it did on every rhoCentralFoam case that wrote one
    brae::perPatchWallCoeffsHonoured() = true;
    // the fields, MUST_READ (kOmegaSSTBase.C's k_ and omega_, eddyViscosity's nut_, EddyDiffusivity's alphat_)
    const label nC = m.nCells();
    auto read = [&](const char* name) {
        const std::string p = startDir + "/" + name;
        if (!std::filesystem::exists(p) && !std::filesystem::exists(p + ".gz"))
            refuse(std::string("the start time directory has no ") + name + " (MUST_READ for the RAS model).");
        return readField<scalar>(p);
    };
    const FieldData<scalar> kd = read("k"), wd = read("omega"), nd = read("nut"), ad = read("alphat");
    // `useImplicit true` (refuseUseImplicit has where OpenFOAM reads it): k's and omega's matrices assemble it at their
    // solves (kOmegaSSTBase.C:593, :618), so refused; nut and alphat are no matrix's solved field (correctNut assigns
    // nut, EddyDiffusivity.C:38 alphat), so inert. Read past before (unit VFUI)
    refuseUseImplicit(kd, "k", "rhoCentralFoam");
    refuseUseImplicit(wd, "omega", "rhoCentralFoam");
    refuseUseImplicit(nd, "nut", "rhoCentralFoam", nullptr, "nut is assigned by the model's correctNut, never solved");
    refuseUseImplicit(ad, "alphat", "rhoCentralFoam", nullptr,
                      "alphat is assigned by EddyDiffusivity::correctNut, never solved");
    // the patch types this port runs, field by field (OpenFOAM's own classes; the rest refused by name)
    auto check = [&](const FieldData<scalar>& fd, const char* name, const std::vector<std::string>& ok) {
        for (const FvPatch& p : patches)
        {
            const PatchFieldData<scalar>* d = findPatchEntry(fd, p);
            const std::string t = d ? d->type : (p.type == "empty" ? std::string("empty") : std::string());
            if (t.empty()) refuse(std::string(name) + " has no entry for patch '" + p.name + "'.");
            if (isConstraint(t) || isConstraint(p.type))
            {
                if (t != p.type && !(t == "slip" && p.type != "empty"))
                    refuse(std::string(name) + " patch '" + p.name + "' is `" + t + "` on a mesh patch of type `" + p.type
                           + "`.");
                continue;
            }
            bool hit = false;
            for (const std::string& o : ok) hit = hit || (t == o);
            if (!hit)
                refuse(std::string(name) + " patch '" + p.name + "' is `" + t + "`; ported here: " + [&] {
                    std::string s;
                    for (const std::string& o : ok) s += (s.empty() ? "" : ", ") + o;
                    return s;
                }() + ".");
            const bool wallFn = (t.find("WallFunction") != std::string::npos);
            if (wallFn && p.type != "wall")
                refuse(std::string(name) + " patch '" + p.name + "' is `" + t + "` on a mesh patch of type `" + p.type
                       + "` (OpenFOAM's wall functions require a wall patch: nutWallFunction::checkType).");
        }
    };
    // turbulentIntensityKineticEnergyInlet and turbulentMixingLengthFrequencyInlet: inletOutlet whose refValue the closure
    // forms from U's (k's) patch values at the equation's construction (KOmegaSST's turbInlet masks, compressibleRAS.cu);
    // atmBoundaryLayerInletK and atmBoundaryLayerInletOmega: inletOutlet whose refValue is the profile and whose
    // valueFraction starts at 1 (atmBoundaryLayerInletKFvPatchScalarField.C:54-79), the factory's InletOutletPatchField
    // seeded so, switched on the flux as inletOutlet is (the factory refuses a profile that varies in time)
    // copiedFixedValue: a fixedValue the closure copies nut's patch values into in the k equation's construction
    // (copiedFixedValueFvPatchScalarField.C:95-108; KOmegaSSTInput::copiedKMask), built under the scope below
    // kLowReWallFunction: a fixedValue the closure sets from the low-Re fit in the k equation's construction
    // (kLowReWallFunctionFvPatchScalarField.C:138-197; KOmegaSSTInput::kLowReMask), built under the scope below
    check(kd, "k", {"fixedValue", "zeroGradient", "inletOutlet", "kqRWallFunction", "turbulentIntensityKineticEnergyInlet",
                    "atmBoundaryLayerInletK", "copiedFixedValue", "kLowReWallFunction"});
    // fixedInternalValue: zeroGradient whose cells the omega equation holds (KOmegaSST::omegaFivMask_, kOmegaSSTBase.C:592)
    // atmOmegaWallFunction: omegaWallFunction's wall cells with the roughness length z0 in omega and G
    // (atmOmegaWallFunctionFvPatchScalarField.C:37-101), the shared wall treatment's atm branch (DeviceWallData::wfAtmZ0)
    check(wd, "omega", {"fixedValue", "zeroGradient", "inletOutlet", "omegaWallFunction", "fixedInternalValue",
                        "turbulentMixingLengthFrequencyInlet", "atmBoundaryLayerInletOmega", "atmOmegaWallFunction"});
    // nutUWallFunction, nutLowReWallFunction, nutURoughWallFunction, atmNutWallFunction and atmNutUWallFunction: the
    // patch's own law (NutWallLawSpec), which the kOmegaSST device kernel's wall-nut dispatch runs (nutWallLawValue)
    // nutTabulatedWallFunction: u+ from the patch's table (nutUTabulatedWallFunctionFvPatchScalarField.C:37-86) and
    // extrapolatedCalculated: the face cell's value (extrapolatedCalculatedFvPatchField.C:100-113), both set after the
    // closure's correctNut by the wrapper (KOmegaSST::correctNutPatches, compressibleRAS.cu)
    check(nd, "nut", {"calculated", "nutkWallFunction", "atmNutkWallFunction", "nutUWallFunction", "nutLowReWallFunction",
                      "nutURoughWallFunction", "atmNutWallFunction", "atmNutUWallFunction", "nutUSpaldingWallFunction",
                      "nutUBlendedWallFunction", "nutkRoughWallFunction", "nutTabulatedWallFunction",
                      "extrapolatedCalculated"});
    // compressible::alphatJayatillekeWallFunction and convectiveHeatTransfer: fixedValue patches whose value the wrapper
    // sets at alphat_.correctBoundaryConditions() (KOmegaSST::thermalAlphatPatches, compressibleRAS.cu)
    check(ad, "alphat", {"calculated", "compressible::alphatWallFunction", "compressible::alphatJayatillekeWallFunction",
                         "convectiveHeatTransfer"});
    {
        // the wall functions whose update this closure makes: kLowRe's wall k, atmOmega's wall cells, nutTabulated's
        // wall nut (fv_patch_field.cuh's WallFunctionScope), and the sublayer blenders of omega's and nut's wall functions,
        // which its kernels run per face (wallOmegaG0Kernel, wallNutDispatchKernel)
        WallFunctionScope walls(carriesKLowRe | carriesAtmEpsilonOmega | carriesNutTabulated | carriesWallBlending);
        {
            GenericUpdateScope carried(carriesCopiedFixedValue);
            c.k = buildField(kd, patches, nC);
        }
        c.omega = buildField(wd, patches, nC);
        c.nut = buildField(nd, patches, nC);
    }
    {
        WallFunctionScope thermalWalls(carriesAlphatJayatilleke | carriesConvectiveHeatTransfer);
        c.alphat = buildField(ad, patches, nC);
    }
    // each patch as its dictionary constructor leaves it: fixedValue its value, zeroGradient (kqRWallFunction) the
    // cells', calculated and inletOutlet the file's value (brae's patch classes evaluate to exactly that before any
    // flux switch) -- the stored values the solver's fields are given too (rhoCentralCreateFields_cpp.cu)
    for (GeometricField<scalar>* f : {&c.k, &c.omega, &c.nut, &c.alphat})
    {
        for (auto& b : f->boundary) b->initEvaluate(f->internal);
        for (auto& b : f->boundary) b->evaluate(f->internal);
    }
    c.kB = flat(c.k, patches);
    c.omegaB = flat(c.omega, patches);
    c.nutB = flat(c.nut, patches);
    c.alphatB = flat(c.alphat, patches);

    // wall distance: wallDist::New(mesh).y() (meshWave) for F1/F2; nearWallDist for the wall functions' y
    {
        const FoamDict fs = readDict(caseDir + "/system/fvSchemes");
        const FoamDict* wdd = fs.subDict("wallDist");
        const std::string method = wdd ? wdd->wordOr("method", "meshWave") : std::string("meshWave");
        if (method != "meshWave")
            refuse("fvSchemes wallDist method `" + method + "`; ported: meshWave.");
        c.yCell = cellWallDist(m, g, patches);
        c.kDiv = divScheme(caseDir, "div(phi,k)");
        c.omegaDiv = divScheme(caseDir, "div(phi,omega)");
        if (c.kDiv.limitedLinear != c.omegaDiv.limitedLinear || c.kDiv.limiterCoeff != c.omegaDiv.limiterCoeff
            || c.kDiv.linearUpwind != c.omegaDiv.linearUpwind || c.kDiv.bounded != c.omegaDiv.bounded)
            refuse("div(phi,k) and div(phi,omega) name different schemes; the closure carries one for both.");
        if (lts && (c.kDiv.bounded))
            refuse("a bounded div(phi,k|omega) under localEuler is not ported.");
        for (const char* gk : {"grad(k)", "grad(omega)", "grad(U)"})
            if (scheme(caseDir, "gradSchemes", gk) != "Gauss linear")
                refuse(std::string("fvSchemes resolves ") + gk + " to `" + scheme(caseDir, "gradSchemes", gk) + "`; ported: "
                       "Gauss linear.");
        // THE NAMES OpenFOAM's COMPRESSIBLE kOmegaSST ASKS FOR. fvm::laplacian(alpha*rho*DkEff(F1), k_)
        // (kOmegaSSTBase.C:576, :603) names its term after the diffusivity, and with alpha the geometricOneField of a
        // compressible model alpha*rho is rho itself (geometricOneFieldI.H), so the keys are laplacian((rho*DkEff),k)
        // and laplacian((rho*DomegaEff),omega). These were checked under the incompressible names DkEff and DomegaEff,
        // so an explicit entry under the real key was never seen and `default` decided both.
        std::string lapK, lapW;
        for (const char* lk : {"laplacian((rho*DkEff),k)", "laplacian((rho*DomegaEff),omega)"})
        {
            const std::string s = scheme(caseDir, "laplacianSchemes", lk);
            if (s != "Gauss linear corrected" && s != "Gauss linear orthogonal")
                refuse(std::string("fvSchemes resolves ") + lk + " to `" + s + "`; ported: Gauss linear corrected and "
                       "Gauss linear orthogonal.");
            (lapK.empty() ? lapK : lapW) = s;
        }
        if (lapK != lapW)
            refuse("fvSchemes resolves laplacian((rho*DkEff),k) to `" + lapK + "` and laplacian((rho*DomegaEff),omega) to `"
                   + lapW + "`; the closure carries one laplacian scheme for both equations.");
        c.correctedLaplacian = (lapK == "Gauss linear corrected");
        // fvm::ddt(alpha, rho, k_) and (..., omega_) (kOmegaSSTBase.C:574, :601): with a geometricOneField alpha the
        // names are ddt(rho,k) and ddt(rho,omega) (fvmDdt.C). Never checked: the closure runs the solver's own scheme,
        // Euler or, under LTS, localEuler -- refused when either names another, as the solver's own terms are.
        for (const char* dk : {"ddt(rho,k)", "ddt(rho,omega)"})
        {
            const std::string s = scheme(caseDir, "ddtSchemes", dk);
            if (s != (lts ? "localEuler" : "Euler"))
                refuse(std::string("fvSchemes resolves ") + dk + " to `" + s + "`; the closure runs the solver's " +
                       (lts ? "localEuler" : "Euler") + " here and no other scheme is ported for it.");
        }
        // compressibleTurbulenceModel::phi() = phi_/fvc::interpolate(rho) (compressibleTurbulenceModel.C:61-70), the
        // flux the closure convects with: `interpolate(rho)`, linear on the device (deviceInterpolate); never checked
        if (scheme(caseDir, "interpolationSchemes", "interpolate(rho)") != "linear")
            refuse("fvSchemes resolves interpolate(rho) to `" + scheme(caseDir, "interpolationSchemes", "interpolate(rho)")
                   + "`; the turbulence model's volumetric flux phi/interpolate(rho) is ported with `linear`.");
    }
    {
        const FoamDict fvOwn = fvSolution ? FoamDict{} : readDict(caseDir + "/system/fvSolution");
        const FoamDict& fv = fvSolution ? *fvSolution : fvOwn;
        c.kSolve = solveCtl(fv, "k");
        c.omegaSolve = solveCtl(fv, "omega");
        // relaxationFactors, as solution::read and relaxEquation take them (solution.C:62-136, :379-418): the
        // `equations` sub-dictionary, or -- when neither `fields` nor `equations` is there -- the block itself (the
        // backward-compatible flat form); a factor for the name (literal, else the last matching pattern), else
        // `default`, else no relaxation at all. Never read here: both equations ran unrelaxed whatever the case said.
        const FoamDict* rf = fv.subDict("relaxationFactors");
        const FoamDict* eq = rf ? rf->subDict("equations") : nullptr;
        const FoamDict* fl = rf ? rf->subDict("fields") : nullptr;
        const FoamDict* eqns = (eq || fl) ? eq : rf;
        auto factor = [&](const char* name, bool& on, scalar& value) {
            if (!eqns) return;
            const std::vector<std::string>* v = eqns->find(name);
            const char* which = name;
            if (!v)
            {
                v = eqns->find("default");
                which = "default";
            }
            if (!v) return;
            // a Function1 of time (solution.C:385-392); `constant <v>` and a plain number are the constant ones
            const bool plain = v->size() == 1;
            const bool constant = v->size() == 2 && (*v)[0] == "constant";
            char* end = nullptr;
            const std::string& num = plain ? (*v)[0] : (constant ? (*v)[1] : std::string());
            const double x = num.empty() ? 0.0 : std::strtod(num.c_str(), &end);
            if (num.empty() || !end || *end != '\0')
                refuse(std::string("fvSolution relaxationFactors gives `") + which + "` (the factor for " + name
                       + ") a value that is not a constant; OpenFOAM evaluates it as a Function1 of time "
                       "(solution.C:385-392), and only a constant factor is ported here.");
            on = true;
            value = static_cast<scalar>(x);
        };
        factor("k", c.relaxK, c.relaxKFactor);
        factor("omega", c.relaxOmega, c.relaxOmegaFactor);
    }

    // the per-face masks, flat in patch order (no coupled patch reaches here)
    const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, patches);
    c.wfPatch.assign(patches.size(), 0);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
        c.wfPatch[pi] = c.omega.boundary[pi]->isTurbulenceWallFunction() && patches[pi].type == "wall" ? 1 : 0;
    // atmOmegaWallFunction: each patch's z0, which buildDeviceWallData's walk takes (fillAtmWallZ0)
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const std::vector<scalar>* z0 = c.omega.boundary[pi]->atmWallZ0();
        if (!z0)
        {
            continue;
        }
        if (!c.wfPatch[pi])
        {
            refuse("omega patch '" + patches[pi].name + "' is atmOmegaWallFunction on a patch the wall treatment does not "
                   "walk.");
        }
        if (c.atmOmegaZ0.empty())
        {
            c.atmOmegaZ0.assign(patches.size(), std::vector<scalar>{});
        }
        c.atmOmegaZ0[pi] = *z0;
        if (const Function1* z0t = c.omega.boundary[pi]->atmZ0Time())
        {
            c.atmOmegaZ0Time.emplace_back(pi, *z0t);
        }
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        const PatchFieldData<scalar>* nde = findPatchEntry(nd, p);
        const PatchFieldData<scalar>* ade = findPatchEntry(ad, p);
        const std::string nt = nde ? nde->type : p.type;
        const std::string at = ade ? ade->type : p.type;
        const bool wf = c.wfPatch[pi] != 0;
        // kOmegaSSTBase's F1 is 1 on wall and empty patches (keyed on the mesh patch type, as wallDist is)
        const bool f1One = (p.type == "wall" || p.type == "empty");
        const WallFunctionCoeffs& nc = c.nut.boundary[pi]->wallCoeffs();
        // EddyDiffusivity::correctNut is a field assignment: a calculated alphat takes rho*nut/Prt with the model's
        // Prt; compressible::alphatWallFunction its own Prt (alphatWallFunctionFvPatchScalarField.C:125)
        const bool alphatWF = (at == "compressible::alphatWallFunction");
        const scalar aPrt = alphatWF ? (ade->Prt > 0 ? ade->Prt : scalar(0.85)) : c.Prt;
        const bool alphatAssign = alphatWF || at == "calculated";
        // compressible::alphatJayatillekeWallFunction: Prt, kappa, E (alphatJayatillekeWallFunctionFvPatchScalarField.C:
        // 179-181) and the yPlus nut's patch gives (:63-92). Only nutkWallFunction's yPlus is carried; any other nut
        // condition there is refused by name. Its magGradU is U's snGrad, formed as deltaCoeffs*(U_wall - U_cell): a wall
        // that fixes U's value
        const bool jay = (at == "compressible::alphatJayatillekeWallFunction");
        AlphatJayatillekeCase jayCase;
        if (jay)
        {
            if (nt != "nutkWallFunction")
                refuse("alphat patch '" + p.name + "' is compressible::alphatJayatillekeWallFunction over a nut patch of type `"
                       + nt + "`; the closure carries its yPlus from nutkWallFunction only (nutkWallFunction"
                       "FvPatchScalarField.C:243-292).");
            if (!U.boundary[pi]->fixesValue())
                refuse("alphat patch '" + p.name + "' is compressible::alphatJayatillekeWallFunction and its U condition does "
                       "not fix the value; the device forms mag(snGrad U) as deltaCoeffs*|U_wall - U_cell|.");
            jayCase.Prt = ade->Prt;
            jayCase.kappa = ade->hasWfKappa ? ade->wfKappa : scalar(0.41);
            jayCase.E = ade->hasWfE ? ade->wfE : scalar(9.8);
            // pow025 (Scalar.H:368-371) and yPlusLam of nut's patch coefficients (nutkWallFunction::yPlus,
            // nutkWallFunctionFvPatchScalarField.C:273-274)
            jayCase.nutCmu25 = std::sqrt(std::sqrt(nc.Cmu));
            jayCase.nutYPlusLam = nc.yPlusLam();
        }
        // convectiveHeatTransfer: L, a required scalar (convectiveHeatTransferFvPatchScalarField.C:77)
        const bool conv = (at == "convectiveHeatTransfer");
        scalar convL = 0;
        if (conv)
        {
            if (!ade->hasConvectiveL)
                refuse("alphat patch '" + p.name + "' is convectiveHeatTransfer with no scalar `L` (a required entry, "
                       "convectiveHeatTransferFvPatchScalarField.C:77).");
            convL = ade->convectiveL;
        }
        c.anyAlphatThermal = c.anyAlphatThermal || ((jay || conv) && p.size > 0);
        // copiedFixedValue on k copies the field its sourceFieldName names; this closure hands it nut's patch values,
        // the field lookupPatchField finds under `nut` (copiedFixedValueFvPatchScalarField.C:95-108)
        const auto* cp = dynamic_cast<const CopiedFixedValuePatchField*>(c.k.boundary[pi].get());
        const bool copied = cp != nullptr;
        if (cp && cp->sourceFieldName() != "nut")
            refuse("k patch '" + p.name + "' is copiedFixedValue from `" + cp->sourceFieldName() + "`; the closure copies "
                   "nut's patch values only.");
        c.anyCopiedK = c.anyCopiedK || (copied && p.size > 0);
        // kLowReWallFunction: the patch's wall coefficients (pow025(Cmu), kappa, yPlusLam) and its own Ceps2, Ck, Bk, C
        // (kLowReWallFunctionFvPatchScalarField.C:91-102, :163-165), with the model's near-wall y (turbModel.y(), :156)
        const KLowReSpec* kLowRe = c.k.boundary[pi]->kLowReWall();
        if (kLowRe && p.type != "wall")
            refuse("k patch '" + p.name + "' is kLowReWallFunction on a `" + p.type + "`; the near-wall y is measured on "
                   "walls only.");
        KLowReWallCase kLowReCase;
        if (kLowRe)
        {
            const WallFunctionCoeffs& kc = c.k.boundary[pi]->wallCoeffs();
            kLowReCase.Cmu25 = std::sqrt(std::sqrt(kc.Cmu));
            kLowReCase.kappa = kc.kappa;
            kLowReCase.yPlusLam = kc.yPlusLam();
            kLowReCase.Ceps2 = kLowRe->Ceps2;
            kLowReCase.Ck = kLowRe->Ck;
            kLowReCase.Bk = kLowRe->Bk;
            kLowReCase.C = kLowRe->C;
            c.anyKLowRe = c.anyKLowRe || p.size > 0;
        }
        // extrapolatedCalculated on nut: the face cell's value at every correctBoundaryConditions. CONTROL
        // BRAE_CONTROL_NUT_EXTRAPOLATED_AS_CALCULATED=1: the face assigned as a calculated one -- deliberately wrong
        static const bool extrapAsCalculated = std::getenv("BRAE_CONTROL_NUT_EXTRAPOLATED_AS_CALCULATED") != nullptr;
        const bool extrapNamed = (nt == "extrapolatedCalculated");
        if (extrapNamed && extrapAsCalculated)
        {
            std::printf("  *** CONTROL MODE: nut's extrapolatedCalculated patch '%s' is assigned as a calculated one. This "
                        "run is deliberately wrong. ***\n", p.name.c_str());
        }
        const bool extrap = extrapNamed && !extrapAsCalculated;
        c.anyNutExtrap = c.anyNutExtrap || (extrap && p.size > 0);
        // nutTabulatedWallFunction: magGradU is mag(Uw.snGrad()) (nutUTabulatedWallFunctionFvPatchScalarField.C:55),
        // which the device forms as deltaCoeffs*|U_cell - U_wall|, U's snGrad on a wall that fixes U's value only; and one
        // table serves every such patch (the device holds one)
        const bool tab = (nt == "nutTabulatedWallFunction");
        if (tab)
        {
            if (!wf)
                refuse("nut patch '" + p.name + "' is nutTabulatedWallFunction and omega's condition there is not a wall "
                       "function; the closure measures the wall faces' y where omega's wall function is.");
            if (!U.boundary[pi]->fixesValue())
                refuse("nut patch '" + p.name + "' is nutTabulatedWallFunction and its U condition does not fix the "
                       "value; the device forms mag(snGrad U) as deltaCoeffs*|U_cell - U_wall|, that condition's snGrad "
                       "only on a fixedValue wall.");
            if (!c.nutTableName.empty() && c.nutTableName != nde->uPlusTable)
                refuse("0/nut carries nutTabulatedWallFunction with different tables ('" + c.nutTableName + "' and '"
                       + nde->uPlusTable + "' on '" + p.name + "'); the closure carries one table.");
            c.nutTableName = nde->uPlusTable;
            c.anyNutTab = c.anyNutTab || p.size > 0;
        }
        // a table-of-time z0 on this nut patch: its boundary faces in atmNutk's z0 or in the laws, by the patch's type
        if (const Function1* z0t = c.nut.boundary[pi]->atmZ0Time())
        {
            AtmZ0Slot sl;
            sl.start = static_cast<label>(c.wfMask.size());
            sl.count = p.size;
            sl.fn = *z0t;
            (nt == "atmNutkWallFunction" ? c.atmNutkZ0Slots : c.nutLawZ0Slots).push_back(std::move(sl));
        }
        for (label i = 0; i < p.size; ++i)
        {
            c.wfMask.push_back(wf ? 1 : 0);
            c.f1One.push_back(f1One ? 1 : 0);
            c.yBnd.push_back(wf ? yW[pi][static_cast<std::size_t>(i)] : scalar(0));
            c.nutCalc.push_back((nt == "calculated" || (extrapNamed && extrapAsCalculated)) ? 1 : 0);
            // NutWall::Nutk, or AtmNutk on an atmNutkWallFunction patch (the kOmegaSST device kernel's wall-nut
            // dispatch carries its calcNut, atmNutkWallFunctionFvPatchScalarField.C:52-88, with the patch's z0 and
            // boundNut below)
            const std::vector<scalar>* z0 = (nt == "atmNutkWallFunction") ? c.nut.boundary[pi]->atmNutkZ0() : nullptr;
            const NutWallLawSpec* law = c.nut.boundary[pi]->nutWallLaw();
            // nutkRoughWallFunction: the kernel's rough branch (nutkRoughWallValue, nutkRoughWallFunctionFvPatchScalarField.C:
            // 58-127) from the patch's Ks and Cs (:179-180), limited against the wall nut as correctNut is entered
            const std::vector<scalar>* rKs = (nt == "nutkRoughWallFunction") ? c.nut.boundary[pi]->nutkRoughKs() : nullptr;
            const std::vector<scalar>* rCs = rKs ? c.nut.boundary[pi]->nutkRoughCs() : nullptr;
            if (rKs && !rCs)
            {
                refuse("nut patch '" + p.name + "' is nutkRoughWallFunction and its patch object carries no Cs.");
            }
            c.roughKs.push_back(rKs ? (*rKs)[static_cast<std::size_t>(i)] : scalar(0));
            c.roughCs.push_back(rCs ? (*rCs)[static_cast<std::size_t>(i)] : scalar(0));
            // pow025 (Scalar.H:368-371), as the host's nutkRoughWallFunction forms it
            c.roughCmu25.push_back(std::sqrt(std::sqrt(nc.Cmu)));
            c.anyRough = c.anyRough || rKs != nullptr;
            c.nutKind.push_back(rKs ? static_cast<label>(NutWall::NutkRough)
                                : law ? static_cast<label>(law->kind)
                                : z0 ? static_cast<label>(NutWall::AtmNutk) : static_cast<label>(NutWall::Nutk));
            // ...and the law of a nutURough / atmNut / atmNutU face, its entries and the patch's coefficients
            // ...and of a nutUSpalding / nutUBlended face, whose magGradU the kernel forms as deltaCoeffs*(U_wall - U_cell):
            // U's snGrad on a fixedValue wall only, so another U condition there is refused by name
            const bool seededFace = law && (law->kind == static_cast<int>(NutWall::Spalding)
                                            || law->kind == static_cast<int>(NutWall::Blended));
            if (seededFace && wf && !U.boundary[pi]->fixesValue())
            {
                refuse("nut patch '" + p.name + "' is `" + nt + "` and its U condition does not fix the value; the device "
                       "forms mag(snGrad U) as deltaCoeffs*(U_wall - U_cell), that condition's snGrad only on a fixedValue "
                       "wall.");
            }
            const bool lawFace = law && (law->kind == static_cast<int>(NutWall::NutURough)
                                         || law->kind == static_cast<int>(NutWall::AtmNut)
                                         || law->kind == static_cast<int>(NutWall::AtmNutU)
                                         || seededFace);
            c.nutLaw.push_back(lawFace ? nutWallLawCaseOf(*c.nut.boundary[pi], static_cast<std::size_t>(i))
                                       : NutWallLawCase{});
            c.anyNutLaw = c.anyNutLaw || lawFace;
            // nutkWallFunction / nutUWallFunction's blender (WallFunctionCoeffs::blend, -1 on another condition)
            c.nutBlend.push_back(nc.blend);
            c.nutBlendN.push_back(nc.blendN);
            c.anyNutBlend = c.anyNutBlend || nc.blend > static_cast<int>(WallBlend::Stepwise);
            c.atmZ0.push_back(z0 ? (*z0)[static_cast<std::size_t>(i)] : scalar(0));
            c.atmBoundNut.push_back((z0 && c.nut.boundary[pi]->atmNutkBoundNut()) ? 1 : 0);
            c.anyAtmNutk = c.anyAtmNutk || z0 != nullptr;
            c.nutCmu25.push_back(std::pow(nc.Cmu, 0.25));
            c.nutKappa.push_back(nc.kappa);
            c.nutE.push_back(nc.E);
            c.nutYplLam.push_back(nc.yPlusLam());
            c.copiedK.push_back(copied ? 1 : 0);
            c.kLowReMask.push_back(kLowRe ? 1 : 0);
            c.kLowReCo.push_back(kLowReCase);
            c.kLowReY.push_back(kLowRe ? yW[pi][static_cast<std::size_t>(i)] : scalar(0));
            c.nutExtrap.push_back(extrap ? 1 : 0);
            c.nutTab.push_back(tab ? 1 : 0);
            c.alphatMask.push_back(alphatAssign ? 1 : 0);
            c.alphatThermal.push_back(jay ? alphatThermalJayatilleke : (conv ? alphatThermalConvective : alphatThermalNone));
            c.alphatJay.push_back(jayCase);
            c.alphatConvL.push_back(convL);
            c.alphatPrt.push_back(aPrt);
            c.constraintFace.push_back(isConstraint(nt) || isConstraint(p.type) ? 1 : 0);
            c.bCell.push_back(p.faceCells[static_cast<std::size_t>(i)]);
        }
    }
    // the u+ table, as nutUTabulatedWallFunction's constructor reads it from constant/ (MUST_READ,
    // nutUTabulatedWallFunctionFvPatchScalarField.C:149-162)
    if (c.anyNutTab)
    {
        readUPlusTable(caseDir + "/constant/" + c.nutTableName, c.nutTableName, c.nutTable, c.nutTableData);
    }
    return c;
}

} // namespace compressibleRAS
} // namespace brae
