#pragma once
// thermo_types.cuh -- the thermophysical state carried alongside the flow fields, and the constants
// read once from constant/thermophysicalProperties.
//
// Split in two on purpose. ThermoCoeffs is a POD of dictionary constants, small enough to pass into a
// kernel by value, so the equation of state can be evaluated on the device without chasing pointers.
// DeviceThermo owns the per-cell fields the rest of the solver reads: the momentum predictor needs rho
// and mu, the pressure equation needs rho and psi, the energy equation needs alpha and he.
//
// Scope today is perfectGas + hConst + (const | Sutherland), which is why Cp is a constant here rather
// than a field. janaf makes Cp a function of T and would move it into DeviceThermo -- every consumer
// already goes through deviceThermoCorrect, so that change stays local to this subsystem.

#include "cf_types.cuh"
#include "device_buffer.cuh"

#include <cstdlib>

namespace brae {

// Which property model the case selected. The perfectGas path is the ONLY one the scalar coefficients
// below describe; the liquid path replaces Cp/mu/kappa/rho with per-cell correlations and leaves those
// scalars unused. Kept as an explicit enum rather than inferred from a combination of flags, because
// "which model is this" is a question every consumer asks and none of them should re-derive the answer.
enum class ThermoModel
{
    perfectGas,   // perfectGas + hConst + (const | sutherland). Cp/mu are the scalars in ThermoCoeffs.
    liquidH2O     // OF `properties liquid` + `mixture { H2O; }`. Cp/mu/kappa/rho are NSRDS(T) fields.
};

// Constants from constant/thermophysicalProperties. Passed to kernels by value.
struct ThermoCoeffs
{
    // perfectGas is the default so every existing case, test and hand-constructed ThermoCoeffs keeps
    // exactly the behaviour it has today without naming the field.
    ThermoModel model = ThermoModel::perfectGas;

    scalar R = 287.058;      // specific gas constant, R_universal/molWeight  [J/(kg K)]
    scalar Cp = 1005.0;      // heat capacity at constant pressure (hConst)   [J/(kg K)]
    scalar Hf = 0.0;         // heat of formation (OF hConstThermo Hc()). It belongs to the ABSOLUTE
                             // enthalpy Ha = Hs + Hc() only; the he that rhoSimpleFoam transports is the
                             // SENSIBLE one, so this must NOT appear in hConstTToHe. Kept because it is
                             // a real dictionary entry and a reader that dropped it would be lying.

    // OF hConstThermo: Hs = Cp*(T - Tref) + Href, both read from the `thermodynamics` sub-dict with
    // these defaults (hConstThermo.C:40-41 -- `Tref` defaults to Tstd, `Href` to 0).
    scalar Tref = 298.15;    // reference temperature of the sensible enthalpy  [K]
    scalar Href = 0.0;       // sensible enthalpy at Tref                       [J/kg]

    // energy sensibleInternalEnergy (OF "e") instead of sensibleEnthalpy ("h"). Every stock OF
    // rhoSimpleFoam tutorial uses e, so this is not an exotic option. It changes FOUR things, not one:
    //
    //   he      = Es = Hs - p/rho = Cv*T          (OF HtoEthermo.H; perfectGas p/rho = R*T)
    //   Cv      = Cp - CpMCv = Cp - R             (OF HtoEthermo.H + perfectGas::CpMCv)
    //   CpByCpv = gamma = Cp/Cv                   (OF sensibleInternalEnergy::CpByCpv)
    //   alphaEff= CpByCpv*(alpha + alphat)        (OF heThermo::alphaEff) -> scaled by gamma, NOT 1
    //   EEqn    += fvc::div(phi, 0.5|U|^2 + p/rho) rather than div(phi, 0.5|U|^2)  (OF EEqn.H)
    //
    // Missing the gamma on alphaEff would converge cleanly with a ~40% wrong thermal diffusivity.
    bool   internalEnergy = false;
    // heRhoThermo vs hePsiThermo. The ARITHMETIC is identical for perfectGas (rho == psi*p), which is why
    // brae accepts both -- but the TIMING is not, and rhoSimpleFoam depends on it. At the end of
    // pEqn.H/pcEqn.H OF does `rho = thermo.rho()` with NO thermo.correct(), and that returns:
    //     psiThermo::rho()  ->  p_*psi_        recomputed with the JUST-SOLVED p
    //     rhoThermo::rho()  ->  rho_           the STORED field, from before the pressure solve
    // So a heRhoThermo case carries a rho that lags the pressure by one outer iteration, and a
    // hePsiThermo case does not. Treating them alike makes rho wrong on every compressible tutorial that
    // uses heRhoThermo -- squareBend among them.
    bool   rhoThermoType = false;
    // NOTE: Cv is NOT stored. It is Cp - R by definition (perfectGas::CpMCv = R) and is derived on
    // demand by thermoCv(). A stored copy only has to be filled by one code path to be wrong in every
    // other -- a test or a future caller constructing ThermoCoeffs directly would keep a stale default.
    scalar Pr = 0.7;         // laminar Prandtl number, sets alpha = mu/Pr

    // transport: sutherland uses (As, Ts), const uses mu0 and ignores both
    scalar As = 1.4792e-06;  // Sutherland coefficient  [kg/(m s sqrt(K))]
    scalar Ts = 116.0;       // Sutherland temperature  [K]
    scalar mu0 = 1.8e-05;    // constant dynamic viscosity, used when sutherland is off  [Pa s]

    bool sutherland = true;  // false -> mu = mu0 everywhere

    // Bounds on rho and on the p the equation of state reads, applied after each update when the case's
    // SIMPLE dictionary names rhoMin/rhoMax/pMin (readCommonSolutionControls). Unnamed, there is no bound,
    // because OpenFOAM v2412 has none: heRhoThermo::calculate evaluates psi and rho from p and T as they
    // are (heRhoThermo.C:87-88, :121-122, :139-140), rhoSimpleFoam takes rho = thermo.rho() and relaxes it
    // (pEqn.H:105-109), and only pressureControl limits p, the field itself (pressureControl.C:231-253),
    // which brae does apart (deviceLimitPressure). The old defaults 1e-3 / 1e3 / 1e3 Pa held the equation
    // of state at 1000 Pa on a rarefied case at 10 Pa: rho 100x OpenFOAM's in every cell (rho R T =
    // 1000.0003) and U 0.30 from OpenFOAM's at iteration 20 (Arrhenius 6778223, rhoSimpleFoam/maxwellSlipU).
    // The same defaults held rho at 1e-03 where OpenFOAM's went to 9.36e-04 (bc row rhoSimpleFoam/mappedVelocityFlux,
    // T 2.5e+05 K by iteration 19). CONTROL BRAE_CONTROL_RHO_DEFAULT_BOUNDS=1 restores them (thermo_parse.cuh,
    // readCommonSolutionControls).
    scalar rhoMin = -1e300;
    scalar rhoMax = 1e300;
    scalar pMin = -1e300;

    // rho.relax() factor, fvSolution relaxationFactors.fields.rho. 1.0 = no relaxation.
    scalar relaxRho = 1.0;
    // ...and whether relaxationFactors/fields names rho or a default at all: then rho.relax() runs (solution.C:337-375),
    // factor 1 included, and its result re-evaluates a coupled patch from the cells (GeometricField.C:1094,
    // GeometricFieldFunctions.C:99), which is what rho's patch value on a cyclic pair holds afterwards
    bool rhoFieldRelaxed = false;

    // Turbulent Prandtl number, for alphat = rho*nut/Prt. OF's default is 1.0, NOT the 0.85 that is
    // conventional in the literature: EddyDiffusivity.C sets Prt_("Prt", dimless, 1.0, coeffDict()) and
    // only overrides it if the RAS/LES coeffs dict names it. Using 0.85 against an OF case that says
    // nothing gives a ~15% wall heat flux difference that still converges. Laminar cases never touch it
    // (nut = 0 -> alphat = 0). NOTE: the Prt inside a 0/alphat wall-function entry is the WALL
    // function's own, applied at walls only -- it is not this one.
    scalar Prt = 1.0;

    // CONTROL BRAE_CONTROL_THERMO_T_CLOSED_FORM=1 (thermo_parse.cuh): he -> T by the closed form, with no seed and so
    // neither of OpenFOAM's two stops in it (hConstHeToTFrom)
    bool heToTClosedForm = false;
};

// Per-cell thermophysical fields, sized nCells. Internal field only -- boundary values live in the
// DeviceBoundary of the field they belong to, exactly as p and U already do.
struct DeviceThermo
{
    int n = 0;                    // cells

    DeviceBuffer<scalar> T;       // temperature                        [K]
    DeviceBuffer<scalar> he;      // sensible enthalpy, the solved var  [J/kg]
    DeviceBuffer<scalar> rho;     // density                            [kg/m3]
    DeviceBuffer<scalar> psi;     // compressibility d(rho)/d(p)|T      [s2/m2]
    DeviceBuffer<scalar> mu;      // laminar dynamic viscosity          [Pa s]
    DeviceBuffer<scalar> alpha;   // laminar thermal diffusivity mu/Pr  [kg/(m s)]

    // Turbulent thermal diffusivity. Zero until the compressible turbulence models land; the energy
    // equation already reads alphaEff = alpha + alphat so that phase does not touch the EEqn.
    // OF keeps TWO densities and brae used to keep one. `rho` here is the SOLVER's field --
    // rhoSimpleFoam's own volScalarField, assigned once per outer iteration at the end of pEqn.H
    // (`rho = thermo.rho(); rho.relax();`) and read by the momentum/pressure equations. `rhoThermo` is the
    // THERMO's internal rho_, which heRhoThermo::calculate() rewrites on every thermo.correct().
    // Conflating them let calculate() overwrite the RELAXED solver rho mid-iteration, so a case with
    // `relaxationFactors/fields/rho 0.01` never actually relaxed: measured on angledDuct at iteration 2,
    // OF's rho spread was 0.002 and brae's 0.94.
    DeviceBuffer<scalar> rhoThermo;
    DeviceBuffer<scalar> alphat;

    // Density from the previous outer iteration, for rho.relax(). SIMPLE updates rho from a pressure
    // field that is itself only partly converged, so feeding the raw update straight into the next
    // momentum predictor makes the outer loop oscillate. OF relaxes rho for exactly this reason.
    DeviceBuffer<scalar> rhoPrev;

    // ---------------------------------------------------------------------------------------------
    // LIQUID PATH ONLY (ThermoModel::liquidH2O). Empty and unallocated on the perfectGas path, which
    // keeps its scalar ThermoCoeffs::Cp and its Pr-derived alpha untouched -- a gas case must not carry
    // nCells identical copies of 1005.0 for the sake of a uniform architecture.
    //
    // mu and rhoThermo are NOT here because they are already per-cell fields above and the liquid path
    // simply writes different values into them. Only Cp and kappa are genuinely new: the gas path holds
    // Cp as a scalar and never forms kappa at all (it goes straight to alpha = mu/Pr, whereas a liquid
    // has kappa(T) as its own correlation and alpha = kappa/Cp).
    DeviceBuffer<scalar> CpField;    // Cp(T)    [J/(kg K)]
    DeviceBuffer<scalar> kappa;      // kappa(T) [W/(m K)]

    void allocate(int nCells)
    {
        n = nCells;
        T.resize(n);
        he.resize(n);
        rho.resize(n);
        psi.resize(n);
        mu.resize(n);
        alpha.resize(n);
        rhoThermo.resize(n);
        alphat.resize(n);
        rhoPrev.resize(n);
        // a laminar run never writes alphat (deviceAlphat) and alphaEff reads it: zero, not what the block held.
        // CONTROL BRAE_CONTROL_THERMO_ALPHAT_UNSET=1: left unset, as before
        static const bool alphatUnset = std::getenv("BRAE_CONTROL_THERMO_ALPHAT_UNSET") != nullptr;
        if (n > 0 && !alphatUnset)
        {
            cudaCheck(cudaMemsetAsync(alphat.data(), 0, sizeof(scalar)*static_cast<std::size_t>(n), cudaStreamPerThread),
                      "alphat zero");
        }
    }

    // Called only when the case selected a liquid. Separate from allocate() so the gas path cannot
    // acquire these buffers by accident.
    void allocateLiquid()
    {
        CpField.resize(n);
        kappa.resize(n);
    }
};

} // namespace brae
