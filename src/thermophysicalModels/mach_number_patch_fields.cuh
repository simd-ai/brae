#pragma once
// mach_number_patch_fields.cuh -- the updateCoeffs of the two compressible far-field conditions that read the flow's Mach
// number, written as OpenFOAM v2412 evaluates them, for every driver that carries them (rhoSimpleFoam's DeviceSimpleSolver
// and rhoCentralFoam's CUDA arm, each at its own update points). On the host: a patch's faces are few, and the first law
// takes means over the patch.
//
//   outletMachNumberPressure   p: a fixedValue set from the patch's mean Mach number, from p.oldTime()'s, U's (relaxed
//                              with U.oldTime()'s), thermo.gamma()'s and rho's patch values; the choked branch holds M,
//                              the other takes it from pBack/ptot and the throat's c1, A1
//                              (src/thermoTools/derivedFvPatchFields/outletMachNumberPressure/
//                               outletMachNumberPressureFvPatchScalarField.C:58-76 dictionary constructor, :142-242
//                               updateCoeffs, :245-260 write)
//   supersonicFreestream       U: a mixed whose refValue is the free stream turned by a Prandtl-Meyer expansion or an
//                              oblique wave from p_b/pInf, valueFraction 1, or 0 (zeroGradient) where the turned outflow
//                              is subsonic
//                              (src/finiteVolume/fields/fvPatchFields/derived/supersonicFreestream/
//                               supersonicFreestreamFvPatchVectorField.C:58-95 dictionary constructor, :155-285
//                               updateCoeffs, :288-299 write)
//
// Each law takes the patch values OpenFOAM's updateCoeffs reads at the point the driver calls it, face by face in the
// patch's order, and writes what the update assigns. Every expression keeps OpenFOAM's operand order; gAverage and gSum
// are the serial sums in face order (FieldFunctions.C:647-668, sum's TFOR_ALL from Zero).
#include "cf_types.cuh"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// outletMachNumberPressureFvPatchScalarField's entries (.C:58-76): M and the throat's c1, A1 and relax default to 0, pBack
// and choked are required
struct OutletMachNumberPressureCoeffs
{
    scalar M = 0;
    scalar pBack = 0;
    scalar c1 = 0;
    scalar A1 = 0;
    bool choked = false;
    scalar relax = 0;
};

// gAverage over one patch, serial (FieldFunctions.C:647-668): the face-order sum over the count
inline scalar patchAverage(const std::vector<scalar>& f)
{
    scalar s = 0;
    for (const scalar v : f)
    {
        s += v;
    }
    return s/static_cast<scalar>(f.size());
}

// outletMachNumberPressureFvPatchScalarField::updateCoeffs (.C:142-242), face by face:
//     Ub = relax*UbOld + (1 - relax)*Ub                                  (:173-177)
//     Mb = mag(Ub)/sqrt(gamma*pb/rho)                                    (:183)
//     ptot = pb*pow(1 + (gamma - 1)/2*sqr(gAverage(Mb)), gamma/(gamma - 1))   (:185-188)
//     choked: M = M_ (> 0, else FatalError, :192-204)
//     else:   M = A1/(c1*gSum(magSf))*sqrt(2/(gamma - 1)*(pow(r, 2/gamma) - pow(r, (gamma + 1)/gamma))), r = pBack/ptot,
//             A1 and c1 nonzero (else FatalError), a warning where M < 0 or r >= 1 (:206-228)
//     pbNew = ptot/pow(1 + (gamma - 1)/2*sqr(gAverage(M)), gamma/(gamma - 1))   (:231-234)
//     pbNew = relax*pb + (1 - relax)*pbNew                               (:237)
// pb is p.oldTime()'s patch values (:157), UbOld U.oldTime()'s (:174), rho the named rho's (:181), gamma thermo.gamma()'s
// (:179). An empty patch returns nothing (gAverage of no faces warns and returns zero; nothing is assigned).
inline std::vector<scalar> outletMachNumberPressure(
    const OutletMachNumberPressureCoeffs& c,
    const std::string& who,
    const std::vector<scalar>& pb,
    const std::vector<vector>& UbNow,
    const std::vector<vector>& UbOld,
    const std::vector<scalar>& gamma,
    const std::vector<scalar>& rho,
    const std::vector<scalar>& magSf)
{
    const std::size_t n = pb.size();
    if (UbNow.size() != n || UbOld.size() != n || gamma.size() != n || rho.size() != n || magSf.size() != n)
    {
        throw std::runtime_error(who + "outletMachNumberPressure was handed patch values of the wrong size.");
    }
    if (n == 0)
    {
        return {};
    }
    std::vector<scalar> Mb(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        // Field operators, one per loop: relax_*UbOld and (1 - relax_)*Ub, then their sum (:177)
        const vector a = c.relax*UbOld[i];
        const vector b = (1 - c.relax)*UbNow[i];
        const vector Ub = a + b;
        Mb[i] = mag(Ub)/std::sqrt(gamma[i]*pb[i]/rho[i]);
    }
    const scalar MbAvg = patchAverage(Mb);
    std::vector<scalar> ptot(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        ptot[i] = pb[i]*(std::pow(1 + (gamma[i] - 1)/2*(MbAvg*MbAvg), gamma[i]/(gamma[i] - 1)));
    }
    std::vector<scalar> M(n, 1.0);
    if (c.choked)
    {
        if (c.M > 0.0)
        {
            M.assign(n, c.M);
        }
        else
        {
            throw std::runtime_error(who + "outletMachNumberPressure: Mach number is lower than zero; please specify M in "
                                     "the dictionary (outletMachNumberPressureFvPatchScalarField.C:196-203).");
        }
    }
    else
    {
        if (c.A1 == 0.0 || c.c1 == 0.0)
        {
            throw std::runtime_error(who + "outletMachNumberPressure: please enter values for A1 and c1 "
                                     "(outletMachNumberPressureFvPatchScalarField.C:208-212).");
        }
        scalar area = 0;
        for (const scalar s : magSf)
        {
            area += s;
        }
        bool warned = false;
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar r = c.pBack/ptot[i];
            M[i] = c.A1/(c.c1*area)
                  *std::sqrt(2/(gamma[i] - 1)*(std::pow(r, 2/gamma[i]) - std::pow(r, (gamma[i] + 1)/gamma[i])));
            if ((M[i] < 0 || r >= 1) && !warned)
            {
                // OpenFOAM's WarningInFunction, once a call here rather than once a face (.C:220-227)
                std::cerr << "--> brae warning: " << who << "outletMachNumberPressure: Mach number is lower than zero or "
                          << "pBack/ptot ratio is larger than one (outletMachNumberPressureFvPatchScalarField.C:220-227)"
                          << std::endl;
                warned = true;
            }
        }
    }
    const scalar MAvg = patchAverage(M);
    std::vector<scalar> pbNew(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        pbNew[i] = ptot[i]/(std::pow(1 + (gamma[i] - 1)/2*(MAvg*MAvg), gamma[i]/(gamma[i] - 1)));
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        // relax_*pb and (1 - relax_)*pbNew, then their sum (:237)
        const scalar a = c.relax*pb[i];
        const scalar b = (1 - c.relax)*pbNew[i];
        pbNew[i] = a + b;
    }
    return pbNew;
}

// supersonicFreestreamFvPatchVectorField's entries (.C:58-95): UInf, pInf, TInf and gamma required, pInf >= SMALL
struct SupersonicFreestreamCoeffs
{
    vector UInf{0, 0, 0};
    scalar pInf = 0;
    scalar TInf = 0;
    scalar gamma = 0;
};

// supersonicFreestreamFvPatchVectorField::updateCoeffs (.C:155-285), face by face, on the patch's cells' U (U), its unit
// normals (nf), and p's, psi's and T's patch values: refValue (Up) and valueFraction (vf)
inline void supersonicFreestream(
    const SupersonicFreestreamCoeffs& c,
    const std::string& who,
    const std::vector<vector>& U,
    const std::vector<vector>& nf,
    const std::vector<scalar>& pp,
    const std::vector<scalar>& ppsi,
    const std::vector<scalar>& pT,
    std::vector<vector>& Up,
    std::vector<scalar>& vf)
{
    const std::size_t n = U.size();
    if (nf.size() != n || pp.size() != n || ppsi.size() != n || pT.size() != n)
    {
        throw std::runtime_error(who + "supersonicFreestream was handed patch values of the wrong size.");
    }
    // `if (!size() || updated()) return;` (:157-160)
    if (n == 0)
    {
        return;
    }
    Up.resize(n);
    vf.resize(n);
    const scalar g = c.gamma;
    // R of the free stream from face 0 (:172)
    const scalar R = 1.0/(ppsi[0]*pT[0]);
    const scalar MachInf = mag(c.UInf)/std::sqrt(g*R*c.TInf);
    if (MachInf < 1.0)
    {
        throw std::runtime_error(who + "supersonicFreestream: the free stream's Mach number " + std::to_string(MachInf)
                                 + " is below 1 (supersonicFreestreamFvPatchVectorField.C:176-183).");
    }
    // valueFraction() = 1 (:186)
    vf.assign(n, 1.0);
    const vector UInfHat = c.UInf/mag(c.UInf);
    // Prandtl-Meyer function of the free stream (:210-213), atan(sqr(MachInf) - 1) as written
    const scalar nuMachInf = std::sqrt((g + 1)/(g - 1))*std::atan(std::sqrt((g - 1)/(g + 1)*(MachInf*MachInf - 1)))
                           - std::atan(MachInf*MachInf - 1);
    for (std::size_t f = 0; f < n; ++f)
    {
        // nnInfHat = UInfHat ^ nf, nHatInf = nnInfHat ^ UInfHat, Un = nHatInf*(nHatInf & U), Ut = U - Un (:194-207)
        const vector nnInfHat = cross(UInfHat, nf[f]);
        const vector nHatInf = cross(nnInfHat, UInfHat);
        const vector Un = nHatInf*dot(nHatInf, U[f]);
        const vector Ut = U[f] - Un;
        if (pp[f] >= c.pInf)
        {
            // outflow (:221-241)
            const scalar fpp = std::sqrt(MachInf*MachInf - 1)/(g*(MachInf*MachInf))*mag(Ut)*std::log(pp[f]/c.pInf);
            Up[f] = Ut + fpp*nHatInf;
            const scalar Mach = mag(Up[f])/std::sqrt(g/ppsi[f]);
            if (Mach <= 1)
            {
                // zero-gradient subsonic outflow
                Up[f] = U[f];
                vf[f] = 0;
            }
        }
        else
        {
            // inflow (:242-280): the boundary Mach number from constant total pressure
            const scalar Mach = std::sqrt((2/(g - 1))*(1 + ((g - 1)/2)*(MachInf*MachInf))
                                          *std::pow(pp[f]/c.pInf, (1 - g)/g)
                                          - 2/(g - 1));
            if (Mach > 1)
            {
                const scalar nuMachf = std::sqrt((g + 1)/(g - 1))*std::atan(std::sqrt((g - 1)/(g + 1)*(Mach*Mach - 1)))
                                     - std::atan(Mach*Mach - 1);
                const scalar fpp = (nuMachInf - nuMachf)*mag(Ut);
                Up[f] = Ut + fpp*nHatInf;
            }
            else
            {
                throw std::runtime_error(who + "supersonicFreestream: unphysical subsonic inflow has been generated on face "
                                         + std::to_string(f) + " (supersonicFreestreamFvPatchVectorField.C:270-279).");
            }
        }
    }
}

} // namespace brae
