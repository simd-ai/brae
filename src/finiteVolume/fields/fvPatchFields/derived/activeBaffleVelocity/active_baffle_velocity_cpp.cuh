#pragma once
// The opening baffles' updateCoeffs on the host, for a driver that keeps its own copy of the face areas and hands them to
// the device (DeviceSimpleSolver for simpleFoam, pimpleFoam and rhoSimpleFoam; interFoam's device loop).
//
// provenance:
//   openfoam: src/finiteVolume/fields/fvPatchFields/derived/activeBaffleVelocity/activeBaffleVelocityFvPatchVectorField.C
//                 :86-113 (the dictionary constructor: the starting areas of the wall, the pair and its neighbour),
//                 :214-289 (updateCoeffs), :292-302 (write)
//             src/finiteVolume/fields/fvPatchFields/derived/activePressureForceBaffleVelocity/
//                 activePressureForceBaffleVelocityFvPatchVectorField.C :88-126, :242-367, :370-383
//   brae:     ActiveBaffleVelocityPatchField (fv_patch_field.cuh) carries the entries; this file the state and the update
//
// What OpenFOAM does, once a time index (curTimeIndex_ against runTime.timeIndex(), at U's first updateCoeffs of the step,
// which the first fvMatrix of U's equation makes):
//   activeBaffleVelocity: forceDiff = sum p[pair cells]*|pair's starting Sf| - sum p[neighbour cells]*|neighbour's starting
//       Sf|, in face order (:237-249); openFraction += min(deltaT/openingTime, maxOpenFractionDelta)*orientation*sign(
//       forceDiff) (:251-260);
//   activePressureForceBaffleVelocity: the same sums with the pair's starting areas on both sides (:266-276), divided by the
//       pair's area unless forceBased (:278-281); the open fraction moves by min(deltaT/openingTime, maxOpenFractionDelta)
//       once |difference| > |minThresholdValue|, and at every step after the first that did (baffleActivated_, :299-312);
//   both: clamp to [1e-6, 1 - 1e-6], then the wall's areas (1 - f) times its starting areas and the pair's and its
//       neighbour's f times theirs, |Sf| taken from the result (:262-283, :313-361), f the open fraction (or 1 - it for an
//       activePressureForceBaffleVelocity with opening false, :320-323).
// The areas are written into the mesh's own faceAreas (the wall through its polyPatch slice, the pair through its fvPatch
// Sf, a slice of the same list), so every later read of the mesh's Sf and magSf in the step -- the gradients, the
// laplacians, the fluxes -- sees them. The cell volumes and centres, the weights and the delta coefficients stay as the
// mesh built them: a static mesh never recomputes them (surfaceInterpolation's are cleared by movePoints only).
// baffleActivated_ is not written (:370-383), so a restart tests the threshold again.
#include "cyclic_interface.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"
#include "geometric_field.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae
{
namespace activeBaffle
{

struct Baffle
{
    std::string type;          // activeBaffleVelocity or activePressureForceBaffleVelocity
    std::string name;          // the wall patch's name
    label wall = -1;           // the wall patch, its cyclic pair and the pair's neighbour (indices into fvp)
    label cyclic = -1;
    label nbr = -1;
    ActiveBaffleVelocityPatchField::Controls c;
    scalar openFraction = 0;
    long curTimeIndex = -1;    // the constructor's -1 (.C:111, :116)
    bool baffleActivated = false;
    std::vector<vector> initWallSf;
    std::vector<vector> initCyclicSf;
    std::vector<vector> nbrCyclicSf;
};

// Every U patch that is one of the two, with its pair, its neighbour and the starting areas: the dictionary constructor's
// p.Sf(), boundaryMesh()[cyclicPatchLabel_].Sf() and the neighbour's (activeBaffleVelocity...C:99-105,
// activePressureForceBaffleVelocity...C:115-124), i.e. the areas `g` holds before any update. The pair must be a cyclic
// (refCast<const cyclicFvPatch>, a FatalError otherwise) whose neighbour `cyclics` names.
inline std::vector<Baffle> collect(
    const std::vector<FvPatch>& fvp,
    const FvGeometry& g,
    const GeometricField<vector>& U,
    const std::vector<CyclicInterface>& cyclics)
{
    std::vector<Baffle> out;
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        const auto* ab = dynamic_cast<const ActiveBaffleVelocityPatchField*>(U.boundary[pi].get());
        if (!ab)
        {
            continue;
        }
        Baffle b;
        b.c = ab->controls();
        b.type = b.c.pressureForce ? "activePressureForceBaffleVelocity" : "activeBaffleVelocity";
        b.name = fvp[pi].name;
        b.wall = static_cast<label>(pi);
        const std::string who = "brae: U patch '" + b.name + "' (" + b.type + "): ";
        for (std::size_t pj = 0; pj < fvp.size(); ++pj)
        {
            if (fvp[pj].name == b.c.cyclicPatch)
            {
                b.cyclic = static_cast<label>(pj);
            }
        }
        if (b.cyclic < 0)
        {
            throw std::runtime_error(who + "its cyclicPatch '" + b.c.cyclicPatch + "' is not a patch of the mesh.");
        }
        if (fvp[static_cast<std::size_t>(b.cyclic)].type != "cyclic")
        {
            throw std::runtime_error(who + "its cyclicPatch '" + b.c.cyclicPatch + "' is a " +
                                     fvp[static_cast<std::size_t>(b.cyclic)].type + ", not a cyclic (the condition "
                                     "takes it as a cyclicFvPatch, activeBaffleVelocityFvPatchVectorField.C:100-105).");
        }
        for (const CyclicInterface& ci : cyclics)
        {
            if (ci.patch == b.cyclic)
            {
                b.nbr = ci.nbrPatch;
            }
        }
        if (b.nbr < 0)
        {
            throw std::runtime_error(who + "the cyclic '" + b.c.cyclicPatch + "' has no neighbour this solver couples.");
        }
        b.openFraction = b.c.openFraction;
        const auto starting = [&](
            label patch) -> std::vector<vector>
        {
            const FvPatch& P = fvp[static_cast<std::size_t>(patch)];
            std::vector<vector> sf(static_cast<std::size_t>(P.size));
            for (label i = 0; i < P.size; ++i)
            {
                sf[static_cast<std::size_t>(i)] = g.Sf()[static_cast<std::size_t>(P.start + i)];
            }
            return sf;
        };
        b.initWallSf = starting(b.wall);
        b.initCyclicSf = starting(b.cyclic);
        b.nbrCyclicSf = starting(b.nbr);
        // activePressureForceBaffleVelocity sums the neighbour's cells against the PAIR's areas, face for face (.C:274)
        if (b.c.pressureForce && b.initCyclicSf.size() < b.nbrCyclicSf.size())
        {
            throw std::runtime_error(who + "its neighbour has more faces than the pair, whose areas OpenFOAM reads at the "
                                     "neighbour's faces (activePressureForceBaffleVelocityFvPatchVectorField.C:272-276).");
        }
        out.push_back(std::move(b));
    }
    return out;
}

// The cells whose pressure an update reads, the pair's face cells and then the neighbour's, each in face order: the
// caller gathers p at them and hands the values to update() in this order.
inline std::vector<label> sideCells(
    const Baffle& b,
    const std::vector<FvPatch>& fvp)
{
    std::vector<label> cells(fvp[static_cast<std::size_t>(b.cyclic)].faceCells);
    const std::vector<label>& n = fvp[static_cast<std::size_t>(b.nbr)].faceCells;
    cells.insert(cells.end(), n.begin(), n.end());
    return cells;
}

// The open fraction the areas are split by: the fraction, or 1 - it for an activePressureForceBaffleVelocity that closes
// (activePressureForceBaffleVelocityFvPatchVectorField.C:320-323)
inline scalar areaFraction(
    const Baffle& b)
{
    return (b.c.pressureForce && !b.c.opening) ? 1 - b.openFraction : b.openFraction;
}

// clamp(openFraction, 1e-6, 1 - 1e-6) (Scalar.H:305-308)
inline scalar clampFraction(
    scalar v)
{
    const scalar lower = 1e-6;
    const scalar upper = 1 - 1e-6;
    return (v < lower) ? lower : (upper < v) ? upper : v;
}

// One updateCoeffs. `p` holds the pressure at sideCells(b), `timeIndex` and `deltaT` the step's runTime.timeIndex() and
// deltaTValue(). Returns true where the open fraction was evaluated, i.e. at the first call of a time index; the caller
// then sets the areas (setAreas). `frozen` keeps the fraction where it stands (the CONTROL of the rows: OpenFOAM's
// maxOpenFractionDelta 0).
inline bool update(
    Baffle& b,
    long timeIndex,
    scalar deltaT,
    const scalar* p,
    const std::vector<FvPatch>& fvp,
    bool frozen)
{
    if (b.curTimeIndex == timeIndex)
    {
        return false;
    }
    const std::vector<label>& cycCells = fvp[static_cast<std::size_t>(b.cyclic)].faceCells;
    const std::size_t nCyc = cycCells.size();
    const std::size_t nNbr = fvp[static_cast<std::size_t>(b.nbr)].faceCells.size();
    const scalar step = std::min(deltaT/b.c.openingTime, b.c.maxOpenFractionDelta);
    if (!b.c.pressureForce)
    {
        scalar forceDiff = 0;
        for (std::size_t i = 0; i < nCyc; ++i)
        {
            forceDiff += p[i]*mag(b.initCyclicSf[i]);
        }
        for (std::size_t i = 0; i < nNbr; ++i)
        {
            forceDiff -= p[nCyc + i]*mag(b.nbrCyclicSf[i]);
        }
        // Foam::sign: 1 for s >= 0, -1 otherwise (Scalar.H:236)
        const scalar s = (forceDiff >= 0) ? scalar(1) : scalar(-1);
        if (!frozen)
        {
            b.openFraction = b.openFraction + step*(static_cast<scalar>(b.c.orientation)*s);
        }
        b.openFraction = clampFraction(b.openFraction);
        std::printf("  %s %s: openFraction = %.17g\n", b.type.c_str(), b.name.c_str(), b.openFraction);
    }
    else
    {
        scalar valueDiff = 0;
        scalar area = 0;
        for (std::size_t i = 0; i < nCyc; ++i)
        {
            valueDiff += p[i]*mag(b.initCyclicSf[i]);
            area += mag(b.initCyclicSf[i]);
        }
        for (std::size_t i = 0; i < nNbr; ++i)
        {
            valueDiff -= p[nCyc + i]*mag(b.initCyclicSf[i]);
        }
        if (!b.c.forceBased)
        {
            const scalar vSmall = 1.0e-300;   // VSMALL, double precision
            valueDiff = valueDiff/(area + vSmall);
        }
        std::printf("  %s %s: %s (threshold) = %.17g(%.17g)\n", b.type.c_str(), b.name.c_str(),
                    b.c.forceBased ? "Force difference" : "Area-averaged pressure difference", valueDiff,
                    b.c.minThresholdValue);
        if (std::abs(valueDiff) > std::abs(b.c.minThresholdValue) || b.baffleActivated)
        {
            if (!frozen)
            {
                b.openFraction = b.openFraction + step;
            }
            b.baffleActivated = true;
        }
        b.openFraction = clampFraction(b.openFraction);
        std::printf("  %s %s: Open fraction = %.17g\n", b.type.c_str(), b.name.c_str(), b.openFraction);
    }
    b.curTimeIndex = timeIndex;
    return true;
}

// The update's areas into `g`, from the starting ones: the wall (1 - f) times its own, the pair and its neighbour f times
// theirs, |Sf| from the result (activeBaffleVelocityFvPatchVectorField.C:264-283; FvGeometry::setFaceArea takes mag(Sf))
inline void setAreas(
    const Baffle& b,
    const std::vector<FvPatch>& fvp,
    FvGeometry& g)
{
    const scalar f = areaFraction(b);
    const auto put = [&](
        label patch,
        scalar factor,
        const std::vector<vector>& start)
    {
        const FvPatch& P = fvp[static_cast<std::size_t>(patch)];
        for (label i = 0; i < P.size; ++i)
        {
            g.setFaceArea(P.start + i, factor*start[static_cast<std::size_t>(i)]);
        }
    };
    put(b.wall, 1 - f, b.initWallSf);
    put(b.cyclic, f, b.initCyclicSf);
    put(b.nbr, f, b.nbrCyclicSf);
}

// The entries write() emits after the type and before the value, in its order (activeBaffleVelocity...C:292-302,
// activePressureForceBaffleVelocity...C:370-383), each `key` padded as the writer pads (the caller's), numbers at the
// write precision; Switch entries as OpenFOAM's bool output writes them, 0 or 1.
template<class Key>
std::string writeEntries(
    const Baffle& b,
    int precision,
    const Key& key)
{
    std::ostringstream os;
    os << std::setprecision(precision);
    if (b.c.pName != "p")
    {
        os << key("p") << b.c.pName << ";\n";
    }
    os << key("cyclicPatch") << b.c.cyclicPatch << ";\n";
    if (!b.c.pressureForce)
    {
        os << key("orientation") << b.c.orientation << ";\n";
    }
    os << key("openingTime") << b.c.openingTime << ";\n";
    os << key("maxOpenFractionDelta") << b.c.maxOpenFractionDelta << ";\n";
    os << key("openFraction") << b.openFraction << ";\n";
    if (b.c.pressureForce)
    {
        os << key("minThresholdValue") << b.c.minThresholdValue << ";\n";
        os << key("forceBased") << (b.c.forceBased ? 1 : 0) << ";\n";
        os << key("opening") << (b.c.opening ? 1 : 0) << ";\n";
    }
    return os.str();
}

}   // namespace activeBaffle
}   // namespace brae
