#pragma once
// k-omega SST model coefficients, shared by the device (device_komega_sst) and CPU paths. Defaults = OpenFOAM
// v2412 kOmegaSST defaults (kOmegaSSTBase.C constructor, getOrAddToDict values). Read from turbulenceProperties
// RAS.kOmegaSSTCoeffs (absent keys keep OF defaults). kappa/E are the wall-function coeffs (the omega/nut wall
// functions; OF reads them from the BC dicts, default 0.41/9.8); the wall functions' Cmu is CmuWall below. A
// default-constructed struct reproduces the OF defaults exactly, so callers that don't read a dict stay faithful.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include <cstdio>
#include <cstdlib>
#include <string>

namespace brae {

struct KOmegaSSTCoeffs
{
    // Foam::bound's lower bounds for k and omega, from the top level of the case's RAS or LES sub-dict
    // (RASModel.C:73-99, LESModel.C:82-111). See KEpsilonCoeffs for why they ride the coefficient struct.
    scalar kMin = 1e-15, omegaMin = 1e-15;
    // gradSchemes/grad(k) and grad(omega). CDkOmega is (2*alphaOmega2/omega)*(grad(k) & grad(omega)) and
    // F1 is built from it, so the blend between the k-omega and k-epsilon branches is only as right as
    // these gradients. OpenFOAM resolves each against its own gradSchemes entry -- aerofoilNACA0012 names
    // `cellLimited Gauss linear 1` for both while squareBend leaves them at the unlimited default, so a
    // fixture with only the latter cannot tell the two apart. 0 = unlimited.
    scalar gradKLimitK = 0.0;
    // The SCHEME those two entries name, when it is not Gauss: `leastSquares` (OpenFOAM's inverse-distance
    // least-squares fit, leastSquaresGrad.C), which the case gasMixing/injectorPipe and validation/rhoSST's
    // leastSquares variant set as `default`. Both fields carry one flag, as they carry one cellLimited
    // coefficient; a cellLimited <k> on top of it still applies, as cellLimitedGrad wraps any base scheme.
    bool   gradKLeastSq = false;
    scalar gradULimitK = 0.0;   // grad(U) cellLimited <k>: fvc::grad(U) in S2/GbyNu0 (kOmegaSSTBase.C:522) and correctNut (:132)
    // grad(U)'s BASE scheme, when the case's gradSchemes resolve it to leastSquares rather than Gauss
    // linear (the cellLimited coefficient above applies on top of either). fvc::grad(U) is taken by the
    // closure's production (kOmegaSSTBase.C:522, kEpsilon.C:237) and correctNut; a `default leastSquares`
    // reaches it, and the shared parser used to WARN and run Gauss (scheme_parse.cuh: "approximated as
    // Gauss linear"). Measured on validation/rhoSST restarted from OpenFOAM's iteration 5 under
    // `default leastSquares` with everything else exact: U 3.1e-05, k 2.4e-04, nut 1.3e-03 at iteration 6.
    bool   gradULeastSq = false;
    // The gradient `linearUpwind <name>` NAMES on div(phi,k)/div(phi,omega) -- OpenFOAM builds the
    // correction from mesh.gradScheme(<name>) (linearUpwind.C:61-68), which is NOT grad(k)/grad(omega):
    // squareBendLiq's `linearUpwind limited` resolves to `cellLimited Gauss linear 1` beside an
    // unlimited `default`. NEGATIVE means the caller did not resolve it, and the closure then uses
    // gradKLimitK -- the incompressible lineage's reading, under which its T3A gate was measured (T3A
    // names `grad(k)` etc., so the two coincide there). The compressible mirror resolves the named scheme.
    scalar luGradLimitK = -1.0;

    scalar alphaK1 = 0.85,     alphaK2 = 1.0;          // k diffusivity blend  (kOmegaSSTBase.C:263,272)
    scalar alphaOmega1 = 0.5,  alphaOmega2 = 0.856;    // omega diffusivity blend         (:281,290)
    scalar gamma1 = 5.0/9.0,   gamma2 = 0.44;          // production coeff blend          (:299,308)
    scalar beta1 = 0.075,      beta2 = 0.0828;         // omega destruction blend         (:317,326)
    scalar betaStar = 0.09;                            // k destruction / Cmu             (:335)
    scalar a1 = 0.31, b1 = 1.0, c1 = 10.0;             // nut limiter (a1,b1) + Pk cap c1 (:344,353,362)
    bool   F3 = false;                                 // F3 near-wall correction switch  (:371)
    scalar kappa = 0.41, E = 9.8;                      // wall-function coeffs (kappa, E)
    // THE WALL FUNCTIONS' OWN Cmu. OpenFOAM's nutkWallFunction, epsilonWallFunction and
    // omegaWallFunction all read wallCoeffs_.Cmu() -- the nut wall function patch's coefficient, default
    // 0.09 -- and never the model's (nutkWallFunctionFvPatchScalarField.C:43, epsilonWallFunction...C:192,
    // omegaWallFunction...C:191). brae handed them the MODEL's betaStar, which is the same number at the
    // defaults and a different one the moment a case changes it: rhoSST with betaStar 0.1 parted from
    // OpenFOAM at iteration 1 by omega 2.5e-02, all of it in the wall rows.
    scalar CmuWall = 0.09;
    // THE MIXING-LENGTH INLET's Cmu, which is a THIRD number. turbulentMixingLengthFrequencyInlet takes
    // `turbModel.coeffDict().getOrDefault<scalar>("Cmu", 0.09)` (turbulentMixingLengthFrequencyInlet-
    // FvPatchScalarField.C:137-138), and kOmegaSST's coeffDict carries a `Cmu` only when the case writes
    // one into kOmegaSSTCoeffs -- kOmegaSSTBase.C adds none; betaStar is a different key that the inlet
    // never reads. brae handed the inlet betaStar: equal at the defaults, and on rhoSST with
    // kOmegaSSTCoeffs { Cmu 0.12; } the inlet omega read 399.30 where OpenFOAM writes 371.59 (the field
    // 1.73e-03 at t=1), with { betaStar 0.11; } 379.76 against 399.30 (1.21e-03). CmuInDict records
    // whether the dict named it, which is what :137-138's getOrDefault asks.
    scalar Cmu = 0.09;
    bool   CmuInDict = false;
    // keys OpenFOAM never reads, for the controls only (BRAE_CONTROL_SST_DES_OLD_COEFFS, BRAE_CONTROL_SST_IDDES_OLD_COEFFS)
    scalar CDES1 = 0.78, CDES2 = 0.61;
    // kOmegaSSTDES and kOmegaSSTDDES (kOmegaSSTDES.C, kOmegaSSTDDES.C, v2412), from LES.optionalSubDict(type() + "Coeffs"):
    // CDES = F1 CDESkom + (1 - F1) CDESkeps (kOmegaSSTDES.C:211-225, .H:104-107); the DDES delay function's Cd1 and Cd2
    // (kOmegaSSTDDES.C:163-187, Cd1 22 under useSigma, which is refused) and its kappa (kOmegaSSTDES.C:202-206) -- the
    // model's own, which is not the wall function's (that one is the wall patch's, kappa and E above);
    // desShielded: DDES's fd, false for plain DES's min(lLES, lRAS).
    scalar CDESkom = 0.82, CDESkeps = 0.60;
    scalar Cd1 = 20.0, Cd2 = 3.0;
    scalar desKappa = 0.41;
    bool   desShielded = true;
    // kOmegaSSTIDDES's Cdt1 20, Cdt2 3, Cl 5, Ct 1.87, fe on (kOmegaSSTIDDES.C:160-204); IDDESDelta's Cw 0.15 (IDDESDelta.C:142-149)
    scalar Cdt1 = 20.0, Cl = 5.0, Ct = 1.87, Cw = 0.15;
    scalar Cdt2 = 3.0;
    bool   iddesFe = true;
};

// CONTROL BRAE_CONTROL_SST_IDDES_OLD_COEFFS=1: kOmegaSSTIDDES's old reads and length scale (the reader and the closure),
// and kOmegaSSTBase's GbyNu limit with them
inline bool sstIddesOldCoeffs()
{
    static const bool on = std::getenv("BRAE_CONTROL_SST_IDDES_OLD_COEFFS") != nullptr;
    return on;
}

// Read RAS.kOmegaSSTCoeffs into c (absent keys keep OF defaults). `ras` may be null (-> all defaults).
// The dict is RASModel.C:72's optionalSubDict: with no kOmegaSSTCoeffs sub-dictionary OpenFOAM reads the
// coefficients (and the omega inlet's Cmu, and Prt) from the RAS dictionary itself. The DES family names its own:
// LESModel.C:72 takes LES.optionalSubDict(type() + "Coeffs"), kOmegaSSTDDESCoeffs for kOmegaSSTDDES, so the caller
// passes `coeffsName` there.
inline void readKOmegaSSTCoeffs(const FoamDict* ras, KOmegaSSTCoeffs& c, const std::string& coeffsName = "kOmegaSSTCoeffs")
{
    const FoamDict* kc = ras ? ras->optionalSubDict(coeffsName) : nullptr;
    if (!kc) return;
    c.alphaK1 = kc->scalarOr("alphaK1", c.alphaK1);
    c.alphaK2 = kc->scalarOr("alphaK2", c.alphaK2);
    c.alphaOmega1 = kc->scalarOr("alphaOmega1", c.alphaOmega1);
    c.alphaOmega2 = kc->scalarOr("alphaOmega2", c.alphaOmega2);
    c.gamma1 = kc->scalarOr("gamma1", c.gamma1);
    c.gamma2 = kc->scalarOr("gamma2", c.gamma2);
    c.beta1  = kc->scalarOr("beta1",  c.beta1);
    c.beta2  = kc->scalarOr("beta2",  c.beta2);
    c.betaStar = kc->scalarOr("betaStar", c.betaStar);
    c.a1 = kc->scalarOr("a1", c.a1);
    c.b1 = kc->scalarOr("b1", c.b1);
    c.c1 = kc->scalarOr("c1", c.c1);
    // Switch::getOrAddToDict (kOmegaSSTBase.C:372-379)
    const std::string f3 = kc->wordOr("F3", c.F3 ? "true" : "false");
    c.F3 = FoamDict::switchWordsByHand() ? (f3 == "true" || f3 == "on" || f3 == "yes" || f3 == "1")
                                         : kc->literalSwitchOr("F3", c.F3);
    // kappa and E: kOmegaSSTBase reads neither (kOmegaSSTBase.C:260-430); its omega and nut wall functions take their own
    // patch's (omegaWallFunctionFvPatchScalarField.C:191-193, wallFunctionCoefficients.C:73-78), and a kappa or an E written
    // here is dead text. brae read both and ran them at every wall: the walls' kappa and E stay the patch defaults below,
    // and the dictionary's kappa is kept for the DES family alone, whose kOmegaSSTDES reads it from this same dictionary
    // (kOmegaSSTDES.C:202-206; kOmegaSSTIDDES's rd through it, kOmegaSSTIDDES.C:69). See tests/bc_rows/rows_wfcoeff.py.
    // CONTROL BRAE_CONTROL_WALL_COEFFS_MODEL=1: the dictionary's kappa and E at the walls, as before -- deliberately wrong
    c.desKappa = kc->scalarOr("kappa", c.desKappa);
    static const bool modelWide = std::getenv("BRAE_CONTROL_WALL_COEFFS_MODEL") != nullptr;
    if (modelWide)
    {
        c.kappa = kc->scalarOr("kappa", c.kappa);
        c.E = kc->scalarOr("E", c.E);
    }
    c.CmuInDict = kc->found("Cmu");
    c.Cmu = kc->scalarOr("Cmu", c.Cmu);
}

// decayControl with omegaInf != 0: both sources scale with omegaInf (kOmegaSSTBase.C:584, :609), so 0, its default, is
// off. CONTROL BRAE_CONTROL_SST_DECAY_ZERO_REFUSED=1: any omegaInf
inline bool sstDecayUncarried(const FoamDict& kc)
{
    // Switch::getOrAddToDict, a literal lookup (kOmegaSSTBase.C:408-416, Switch.C:174-182)
    if (!kc.literalSwitchOr("decayControl", false)) return false;
    static const bool zeroRefused = std::getenv("BRAE_CONTROL_SST_DECAY_ZERO_REFUSED") != nullptr;
    if (zeroRefused)
    {
        std::printf("CONTROL BRAE_CONTROL_SST_DECAY_ZERO_REFUSED INJECTED: decayControl is refused at any omegaInf; "
                    "this run refuses a case OpenFOAM runs\n");
        std::fflush(stdout);
        return true;
    }
    return kc.scalarOr("omegaInf", 0) != 0;
}

// kOmegaSSTLM's transition constants, OpenFOAM's defaults (kOmegaSSTLM.C:367-428). maxLambdaIter only sets
// where the lambda loop warns (kOmegaSSTLM.C:303-308).
struct KOmegaSSTLMCoeffs
{
    scalar ca1 = 2.0, ca2 = 0.06, ce1 = 1.0, ce2 = 50.0, cThetat = 0.03, sigmaThetat = 2.0, lambdaErr = 1e-6;
    int    maxLambdaIter = 10;
};

// From the model's coeffDict_, RAS.optionalSubDict("kOmegaSSTLMCoeffs") (RASModel.C:72), absent keys at the defaults.
// CONTROL BRAE_CONTROL_LM_COEFFS_DEFAULT=1: the defaults whatever the case writes
inline void readKOmegaSSTLMCoeffs(const FoamDict* ras, KOmegaSSTLMCoeffs& c)
{
    static const bool defaults = std::getenv("BRAE_CONTROL_LM_COEFFS_DEFAULT") != nullptr;
    if (defaults)
    {
        std::printf("CONTROL BRAE_CONTROL_LM_COEFFS_DEFAULT INJECTED: kOmegaSSTLM's transition constants are OpenFOAM's "
                    "defaults whatever kOmegaSSTLMCoeffs says; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
        return;
    }
    const FoamDict* d = ras ? ras->optionalSubDict("kOmegaSSTLMCoeffs") : nullptr;
    if (!d) return;
    c.ca1 = d->scalarOr("ca1", c.ca1);
    c.ca2 = d->scalarOr("ca2", c.ca2);
    c.ce1 = d->scalarOr("ce1", c.ce1);
    c.ce2 = d->scalarOr("ce2", c.ce2);
    c.cThetat = d->scalarOr("cThetat", c.cThetat);
    c.sigmaThetat = d->scalarOr("sigmaThetat", c.sigmaThetat);
    c.lambdaErr = d->scalarOr("lambdaErr", c.lambdaErr);
    c.maxLambdaIter = d->intOr("maxLambdaIter", c.maxLambdaIter);
}

} // namespace brae
