#pragma once
// OpenFOAM's turbulentInlet on a vector field, the host state its updateCoeffs carries.
//
// provenance:
//   openfoam: src/finiteVolume/fields/fvPatchFields/derived/turbulentInlet/turbulentInletFvPatchField.C
//             (dictionary constructor :49-67: ranGen_(label(0)), fluctuationScale_ get<Type>, referenceField_ a Field entry
//             of the patch's size, alpha_ getOrDefault 0.1, curTimeIndex_ -1, the value read or else referenceField_;
//             updateCoeffs :116-152; write :156-163)
//             src/OpenFOAM/primitives/random/Random/RandomTemplates.C:35-44,75-78 (randomise01 = sample01: one scalar01 per
//             component, x then y then z)
//   tests:    tests/pimple_turbulent_inlet_vs_openfoam.sh
//
// ONCE A TIME INDEX (curTimeIndex_ != timeIndex), at the first updateCoeffs of the step -- the momentum assembly's fvMatrix
// constructor on pimpleFoam -- every face draws a random vector in [0,1)^3, in face order, and the value becomes
//     rmsCorr = sqrt(12*(2*alpha - alpha^2))/alpha
//     value   = (1 - alpha)*value + alpha*(ref + rmsCorr*cmptMultiply(random - 0.5, fluctuationScale)*|ref|)
// from the value the patch holds: the last step's, or on the first the file's. The generator is not written: a restart
// seeds it at 0 again, as OpenFOAM's does.
#include "cf_types.cuh"
#include "of_random.cuh"
#include <cmath>
#include <cstdlib>
#include <vector>

namespace brae {
namespace cpu {
namespace turbulentInlet {

struct State
{
    vector fluctuationScale{0, 0, 0};
    std::vector<vector> referenceField;
    scalar alpha = 0.1;
    OFRandom ranGen{0};
    long curTimeIndex = -1;

    State(
        const vector& scale,
        std::vector<vector> reference,
        scalar a)
        : fluctuationScale(scale),
          referenceField(std::move(reference)),
          alpha(a)
    {
    }

    // updateCoeffs on `value` (in/out, the patch's values) at OpenFOAM's time index; false when this index has drawn already
    bool update(
        long timeIndex,
        std::vector<vector>& value)
    {
        if (curTimeIndex == timeIndex)
        {
            return false;
        }
        // CONTROLS, for tests/pimple_turbulent_inlet_vs_openfoam.sh, each a plausible misreading of the source:
        // BRAE_CONTROL_TURBINLET_CMPT_MAJOR=1 draws every face's x, then every y, then every z (randomise01 fills one face's
        // components before the next face's); BRAE_CONTROL_TURBINLET_FROM_REFERENCE=1 blends from referenceField instead of the
        // value the patch holds
        static const bool cmptMajor = std::getenv("BRAE_CONTROL_TURBINLET_CMPT_MAJOR") != nullptr;
        static const bool fromReference = std::getenv("BRAE_CONTROL_TURBINLET_FROM_REFERENCE") != nullptr;
        const std::size_t n = value.size();
        std::vector<vector> randomField(n);
        if (cmptMajor)
        {
            for (std::size_t f = 0; f < n; ++f)
            {
                randomField[f].x = ranGen.scalar01();
            }
            for (std::size_t f = 0; f < n; ++f)
            {
                randomField[f].y = ranGen.scalar01();
            }
            for (std::size_t f = 0; f < n; ++f)
            {
                randomField[f].z = ranGen.scalar01();
            }
        }
        else
        {
            for (std::size_t f = 0; f < n; ++f)
            {
                randomField[f].x = ranGen.scalar01();
                randomField[f].y = ranGen.scalar01();
                randomField[f].z = ranGen.scalar01();
            }
        }
        if (fromReference)
        {
            value = referenceField;
        }
        const scalar rmsCorr = std::sqrt(12.0*(2.0*alpha - alpha*alpha))/alpha;
        for (std::size_t f = 0; f < n; ++f)
        {
            const vector& ref = referenceField[f];
            const scalar magRef = std::sqrt(ref.x*ref.x + ref.y*ref.y + ref.z*ref.z);
            // OpenFOAM's expression tree, term by term: cmptMultiply(randomField - 0.5*one, fluctuationScale), times rmsCorr,
            // times mag(referenceField), plus referenceField, times alpha, plus (1 - alpha)*patchField
            const vector fl{(randomField[f].x - 0.5)*fluctuationScale.x,
                            (randomField[f].y - 0.5)*fluctuationScale.y,
                            (randomField[f].z - 0.5)*fluctuationScale.z};
            const vector t{rmsCorr*fl.x*magRef, rmsCorr*fl.y*magRef, rmsCorr*fl.z*magRef};
            const vector u{ref.x + t.x, ref.y + t.y, ref.z + t.z};
            const scalar b = 1.0 - alpha;
            value[f] = vector{b*value[f].x + alpha*u.x, b*value[f].y + alpha*u.y, b*value[f].z + alpha*u.z};
        }
        curTimeIndex = timeIndex;
        return true;
    }
};

} // namespace turbulentInlet
} // namespace cpu
} // namespace brae
