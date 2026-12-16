#pragma once
// The thermal conditions OpenFOAM's compressible turbulence models evaluate on alphat, one face at a time, so every
// driver that carries them runs the same expressions (host or device).
//
// provenance (OpenFOAM v2412):
//   src/thermoTools/derivedFvPatchFields/wallFunctions/alphatWallFunctions/alphatJayatillekeWallFunction/
//       alphatJayatillekeWallFunctionFvPatchScalarField.C:45-47 (maxExp_, tolerance_ 0.01, maxIters_ 10), :63-92 (yPlus),
//       :95-101 (Psmooth), :104-133 (yPlusTherm), :179-181 (Prt 0.85, kappa 0.41, E 9.8), :220-324 (updateCoeffs)
//   src/thermoTools/derivedFvPatchFields/convectiveHeatTransfer/convectiveHeatTransferFvPatchScalarField.C:106-158
//   src/TurbulenceModels/turbulenceModels/derivedFvPatchFields/wallFunctions/nutWallFunctions/nutkWallFunction/
//       nutkWallFunctionFvPatchScalarField.C:243-292 (yPlus, the form alphatJayatilleke reads from a nutkWallFunction nut)
//
// Both are fixedValue conditions whose updateCoeffs OpenFOAM runs at alphat_.correctBoundaryConditions(), the end of
// EddyDiffusivity::correctNut (EddyDiffusivity.C:37-40); `alphat_ = rho*nut/Prt` before it leaves a fixedValue patch alone
// (fixedValueFvPatchField.H:202-216, the assignment operators disabled). Both read alphat's own patch value as it was before
// the update: alphatJayatilleke in qDot (:259-263, "lagging alphatw"), convectiveHeatTransfer in alphaEff(patchi).
#include "cf_types.cuh"

#include <cmath>

namespace brae {

// one face's coefficients of compressible::alphatJayatillekeWallFunction, with the nutkWallFunction's on nut's patch that
// its yPlus reads (pow025(Cmu), yPlusLam: wallFunctionCoefficients.C:73-79)
struct AlphatJayatillekeCase
{
    scalar Prt = scalar(0.85);
    scalar kappa = scalar(0.41);
    scalar E = scalar(9.8);
    scalar nutCmu25 = scalar(0.5477225575051661);
    scalar nutYPlusLam = scalar(11.53);
};

// alphatJayatillekeWallFunction::Psmooth (:95-101)
BRAE_HD inline scalar alphatJayatillekePsmooth(scalar Prat)
{
    return 9.24*(pow(Prat, 0.75) - 1.0)*(1.0 + 0.28*exp(-0.007*Prat));
}

// alphatJayatillekeWallFunction::yPlusTherm (:104-133): Newton from 11, at most maxIters_ 10, stopping at tolerance_ 0.01;
// 0 when an iterate falls below VSMALL (doubleScalar.H: 1e-300)
BRAE_HD inline scalar alphatJayatillekeYPlusTherm(
    scalar P,
    scalar Prat,
    scalar kappa,
    scalar E)
{
    scalar ypt = 11;
    for (int iter = 0; iter < 10; ++iter)
    {
        const scalar f = ypt - (log(E*ypt)/kappa + P)/Prat;
        const scalar df = 1.0 - 1.0/(ypt*kappa*Prat);
        const scalar yptNew = ypt - f/df;
        if (yptNew < scalar(1.0e-300))
        {
            return 0;
        }
        else if (fabs(yptNew - ypt) < scalar(0.01))
        {
            return yptNew;
        }
        else
        {
            ypt = yptNew;
        }
    }
    return ypt;
}

// nutkWallFunction::yPlus on one face (nutkWallFunctionFvPatchScalarField.C:279-290): Cmu25*y*sqrt(k_c)/nu_w, and below
// yPlusLam y*sqrt(nuEff_w*|snGrad U|)/nu_w, nuEff_w = nut_w + nu_w (RASModel.H:250-253)
BRAE_HD inline scalar nutkWallYPlus(
    scalar Cmu25,
    scalar yPlusLam,
    scalar y,
    scalar kCell,
    scalar nuw,
    scalar nuEffw,
    scalar magGradUw)
{
    scalar yPlus = Cmu25*y*sqrt(kCell)/nuw;
    if (yPlusLam > yPlus)
    {
        yPlus = y*sqrt(nuEffw*magGradUw)/nuw;
    }
    return yPlus;
}

// compressible::alphatJayatillekeWallFunction::updateCoeffs on one face (:266-306): yPlus as nut's patch gives it, mu_w,
// alpha_w (the thermo's laminar alpha), rho_w, |U_c - U_w|, |U_w| and the heat flux qDot = alphaEff(alphat_w, patchi)*
// snGrad(he) with alphat_w as it was before this update (:259-263)
BRAE_HD inline scalar alphatJayatillekeValue(
    const AlphatJayatillekeCase& c,
    scalar yPlus,
    scalar y,
    scalar muw,
    scalar alphaw,
    scalar rhow,
    scalar magUp,
    scalar magUw,
    scalar qDot)
{
    const scalar vSmall = scalar(1.0e-300);
    const scalar uTau = yPlus/y*(muw/rhow);
    const scalar Pr = muw/alphaw;
    const scalar Prat = Pr/c.Prt;
    const scalar P = alphatJayatillekePsmooth(Prat);
    const scalar yPlusTherm = alphatJayatillekeYPlusTherm(P, Prat, c.kappa, c.E);
    scalar alphaEff = 0;
    if (yPlus < yPlusTherm)
    {
        const scalar A = qDot*rhow*uTau*y;
        const scalar B = qDot*Pr*yPlus;
        const scalar C = Pr*0.5*rhow*uTau*(magUp*magUp);
        alphaEff = A/(B + C + vSmall);
    }
    else
    {
        const scalar A = qDot*rhow*uTau*y;
        const scalar B = qDot*c.Prt*(1.0/c.kappa*log(c.E*yPlus) + P);
        const scalar magUc = uTau/c.kappa*log(c.E*yPlusTherm) - magUw;
        const scalar C = 0.5*rhow*uTau*(c.Prt*(magUp*magUp) + (Pr - c.Prt)*(magUc*magUc));
        alphaEff = A/(B + C + vSmall);
    }
    const scalar alphat = alphaEff - alphaw;
    // Foam::max(scalar(0), x): x when 0 is not greater
    return (scalar(0) > alphat) ? scalar(0) : alphat;
}

// convectiveHeatTransfer::updateCoeffs on one face (:125-153): kappa_w = Cp_w*alphaEff_w, Pr = mu_w*Cp_w/kappa_w,
// Re = rho_w*|U_c - U_w|*L/mu_w, and the flat plate's laminar (Re < 5e5) or turbulent coefficient. alphaEff_w is the
// turbulence model's alphaEff(patchi) = CpByCpv_w*(alpha_w + alphat_w) (heThermo.C:880-898), alphat_w the field's patch
// value before this update: on alphat the condition reads its own last value
BRAE_HD inline scalar convectiveHeatTransferValue(
    scalar L,
    scalar alphaEffw,
    scalar Cpw,
    scalar muw,
    scalar rhow,
    scalar magUp)
{
    const scalar kappaw = Cpw*alphaEffw;
    const scalar Pr = muw*Cpw/kappaw;
    const scalar Re = rhow*magUp*L/muw;
    if (Re < scalar(5.0e+05))
    {
        return 0.664*sqrt(Re)*cbrt(Pr)*kappaw/L;
    }
    return 0.037*pow(Re, scalar(0.8))*cbrt(Pr)*kappaw/L;
}

// Which thermal condition a boundary face of alphat carries, for the drivers' per-face kernels
enum AlphatThermalKind : int
{
    alphatThermalNone = 0,
    alphatThermalJayatilleke = 1,
    alphatThermalConvective = 2
};

// The rows' wrong forms, the fail-proofs of the two laws: alphatWallFunction's rho_w*nut_w/Prt in place of Jayatilleke's,
// and convectiveHeatTransfer held at its last value (BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION,
// BRAE_CONTROL_CONVECTIVE_HTC_FROZEN, read by each driver)
enum AlphatThermalControl : int
{
    alphatThermalControlNone = 0,
    alphatThermalControlJayatillekeAsWallFunction = 1,
    alphatThermalControlConvectiveFrozen = 2
};

// One face of alphat as alphat_.correctBoundaryConditions() leaves it at the end of EddyDiffusivity::correctNut
// (EddyDiffusivity.C:37-40), for the face's kind: the cell's U (Uc) and the face's (Uw), U's deltaCoeffs on the face
// (dcU), nearWallDist's y, the cell's k, rho_w the turbulence model's rho, mu_w and alpha_w the thermo's, nu_w = mu_w/rho_w,
// nut_w nut's patch value as correctNut has just set it, CpByCpv_w and Cp_w at (p_w, T_w), he's snGrad on the face, and
// alphat_w before this update (alphatOld), which both laws read. Both drivers call this one function.
BRAE_HD inline scalar alphatThermalFaceValue(
    int kind,
    const AlphatJayatillekeCase& jc,
    scalar convL,
    scalar Ucx,
    scalar Ucy,
    scalar Ucz,
    scalar Uwx,
    scalar Uwy,
    scalar Uwz,
    scalar dcU,
    scalar y,
    scalar kCell,
    scalar rhow,
    scalar muw,
    scalar nuw,
    scalar nutw,
    scalar alphaw,
    scalar CpByCpvw,
    scalar Cpw,
    scalar heSnGradw,
    scalar alphatOld,
    int control)
{
    // mag(Uw.patchInternalField() - Uw): Jayatilleke's magUp (:247), convectiveHeatTransfer's |Uc - Uw| (:143)
    const scalar upx = Ucx - Uwx;
    const scalar upy = Ucy - Uwy;
    const scalar upz = Ucz - Uwz;
    const scalar magUp = sqrt(upx*upx + upy*upy + upz*upz);
    // thermo.alphaEff(alphat_w, patchi) = CpByCpv*(alpha_w + alphat_w) (heThermo.C:880-898), alphat_w before the update:
    // convectiveHeatTransfer's turbModel.alphaEff(patchi) (:123) and Jayatilleke's qDot factor (:259-263)
    const scalar alphaEffw = CpByCpvw*(alphaw + alphatOld);
    if (kind == alphatThermalConvective)
    {
        if (control == alphatThermalControlConvectiveFrozen)
        {
            return alphatOld;
        }
        return convectiveHeatTransferValue(convL, alphaEffw, Cpw, muw, rhow, magUp);
    }
    if (control == alphatThermalControlJayatillekeAsWallFunction)
    {
        return rhow*nutw/jc.Prt;
    }
    // mag(Uw.snGrad()) on a face that fixes U: deltaCoeffs*(U_w - U_c), the laminar branch of nutkWallFunction::yPlus
    const scalar gx = dcU*(Uwx - Ucx);
    const scalar gy = dcU*(Uwy - Ucy);
    const scalar gz = dcU*(Uwz - Ucz);
    const scalar magGradUw = sqrt(gx*gx + gy*gy + gz*gz);
    const scalar yPlus = nutkWallYPlus(jc.nutCmu25, jc.nutYPlusLam, y, kCell, nuw, nutw + nuw, magGradUw);
    const scalar magUw = sqrt(Uwx*Uwx + Uwy*Uwy + Uwz*Uwz);
    const scalar qDot = alphaEffw*heSnGradw;
    return alphatJayatillekeValue(jc, yPlus, y, muw, alphaw, rhow, magUp, magUw, qDot);
}

} // namespace brae
