#pragma once
// freestreamVelocity and freestreamPressure in interFoam: the valueFraction their updateCoeffs sets from the patch
// velocity, at the moments OpenFOAM runs it. Both loops call these; the device loop's hooks read the host patches.
//
//   freestreamVelocity  vf = 0.5 - 0.5*(Up & nf)/mag(Up), Up the patch's own stored value
//                       (freestreamVelocityFvPatchVectorField.C:97-108)
//   freestreamPressure  vf = 0.5 + 0.5*(Up & nf)/mag(Up), Up U's patch field as it stands
//                       (freestreamPressureFvPatchScalarField.C:109-121)
//
// When OpenFOAM runs them in interFoam:
//   - U's, from the fvMatrix constructor at the momentum assembly (fvMatrix.C:396), and from
//     U.correctBoundaryConditions() after each pressure corrector (pEqn.H:59) -- except after the first corrector of a
//     pass with no momentum predictor, where the patch is still updated() from the assembly and fvPatchField::evaluate
//     skips updateCoeffs (fvPatchField.C:336-345). The predictor solve's own correctBoundaryConditions is the same
//     still-updated case. Up is the stored value, which `U = HbyA + ...` does not touch: mixed's operator= is a no-op
//     (mixedFvPatchField.H:303-317).
//   - p_rgh's, from the fvMatrix constructor of p_rghEqn (fvm::laplacian), with U's patch values as they stand.

#include "fv_patch_field.cuh"
#include "geometric_field.cuh"

#include <stdexcept>
#include <string>
#include <vector>

namespace brae
{
namespace cpu
{
namespace interFoam
{

template <class T>
inline void updateFreestreamValueFraction(
    std::vector<std::unique_ptr<fvPatchField<T>>>& boundary,
    const GeometricField<vector>& U,
    const std::vector<FvPatch>& patches)
{
    for (std::size_t pi = 0; pi < patches.size() && pi < boundary.size(); ++pi)
    {
        MixedPatchField<T>* mp = dynamic_cast<MixedPatchField<T>*>(boundary[pi].get());
        if (!mp || !mp->freestreamValueFraction())
        {
            continue;
        }
        const std::vector<vector>& Up = U.boundary[pi]->value();
        const FvPatch& q = patches[pi];
        if (Up.size() != static_cast<std::size_t>(q.size))
        {
            throw std::runtime_error("brae interFoam: freestream patch `" + q.name + "` has no U patch values to "
                                     "take its valueFraction from.");
        }
        const scalar sign = mp->mixedVelocitySign() ? scalar(-1) : scalar(1);
        std::vector<scalar> vf(static_cast<std::size_t>(q.size));
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t f = static_cast<std::size_t>(i);
            const scalar mu = mag(Up[f]);
            // OpenFOAM divides by mag(Up) with no guard (.C:105, .C:118): a face at rest is 0/0, which its
            // floating-point trap stops on. brae's shared helper keeps 0.5 there; this loop does not invent one.
            if (!(mu > scalar(0)))
            {
                throw std::runtime_error("brae interFoam: freestream patch `" + q.name + "` has a face at rest (|U_b| "
                                         "= 0); its valueFraction divides by |U_b| and OpenFOAM stops there too.");
            }
            vf[f] = scalar(0.5) + sign*scalar(0.5)*dot(Up[f], q.nf[i])/mu;
        }
        mp->setValueFraction(std::move(vf));
    }
}

// The dictionary constructors' valueFraction, which the coefficients read until the first updateCoeffs:
// freestreamVelocity 1 (freestreamVelocityFvPatchVectorField.C:55), freestreamPressure 0
// (freestreamPressureFvPatchScalarField.C:61). It does not license a blend: the value stays the file's.
template <class T>
inline void seedFreestreamValueFraction(std::vector<std::unique_ptr<fvPatchField<T>>>& boundary)
{
    // the factory's seed's control (fv_patch_field.cuh, freestreamSeedHalf): 0.5 here too
    if (freestreamSeedHalf())
    {
        return;
    }
    for (std::size_t pi = 0; pi < boundary.size(); ++pi)
    {
        MixedPatchField<T>* mp = dynamic_cast<MixedPatchField<T>*>(boundary[pi].get());
        if (!mp || !mp->freestreamValueFraction())
        {
            continue;
        }
        mp->seedValueFraction(mp->mixedVelocitySign() ? scalar(1) : scalar(0));
    }
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
