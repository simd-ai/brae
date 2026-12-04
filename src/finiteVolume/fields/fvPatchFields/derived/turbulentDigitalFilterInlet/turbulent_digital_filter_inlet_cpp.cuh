#pragma once
// turbulentDigitalFilterInlet on a velocity: the digital-filter (DFM) and forward-stepwise (FSM) generators, host only.
//
// provenance:
//   openfoam: src/finiteVolume/fields/fvPatchFields/derived/turbulentDigitalFilterInlet/
//                 IntegralScaleBox/IntegralScaleBox.C (calcCoordinateSystem, calcBoundBox, calcDelta, calcSpans,
//                 calcKernel, calcBox, calcPatchPoints, calcPatchFaces, convert, calcC1, calcC2, updateC1C2, initialise,
//                 shift, refill, convolve, correlate)
//                 turbulentDigitalFilterInletFvPatchField.C (calcPatchNormal, initialisePatch, mapL, mapR, mapMean,
//                 updateCoeffs)
//             src/OpenFOAM/primitives/coordinate/rotation/axesRotation.C (axes::rotation, E3_E1)
//             src/OpenFOAM/primitives/coordinate/systems/coordinateSystem.C (localToGlobal, globalToLocal)
//             src/OpenFOAM/containers/Lists/ListOps/ListOpsTemplates.C (inplaceRotateList)
//             src/meshTools/AMIInterpolation/AMIInterpolation/AMIInterpolationTemplates.C (weightedSum)
//   brae:     of_random.cuh (Random), face_area_weight_ami_cpp.cuh (faceAreaWeightAMI, reverseTarget true)
//   tests:    tests/pimple_dfm_inlet_vs_openfoam.sh
//
// One generator per patch. Its random numbers come from a Random seeded with time(0) when the patch is constructed
// (IntegralScaleBox.C:556), and the box is not written: a restart draws a new one (turbulentDigitalFilterInlet's write,
// IntegralScaleBox::write). brae seeds the same way, so a gate that pins time() for both codes compares instantaneous
// inlets. Not ported, refused by the factory: a scalar field, a coordinateSystem entry, an AMIMethod other than
// faceAreaWeightAMI, a parallel run (every Pstream::master() branch is the serial one here).
#include "cf_types.cuh"
#include "face_area_weight_ami_cpp.cuh"
#include "of_random.cuh"
#include <array>
#include <vector>

namespace brae {
namespace cpu {
namespace dfm {

// The patch dictionary's own entries (IntegralScaleBox.C:556-570)
struct Spec
{
    label nx = 0;                    // n.x(): faces of the virtual plane along e2
    label ny = 0;                    // n.y(): along e3
    std::array<scalar, 9> L{};       // L, tensor order xx xy xz yx yy yz zx zy zz
    bool gaussian = true;            // kernelType Gaussian (the default) or exponential
    bool fsm = false;
    // `coordinateSystem` (IntegralScaleBox.C:53-56, coordinateSystem::NewIfPresent): a cartesian origin and an `axes`
    // rotation, as axes::read takes them (axesRotation.C:156-200): order 0 (e1, e2), 1 (e2, e3), 2 (e3, e1) or
    // (axis, direction). OpenFOAM writes the system it computed, so a restart reads one. Without it the system is computed
    // from the patch (calcCoordinateSystem)
    bool hasCsys = false;
    vector origin{0, 0, 0};
    vector axis1{0, 0, 0};
    vector axis2{0, 0, 0};
    int order = 2;
};

// The patch as the condition sees it
struct PatchData
{
    ami::Patch faces;                // its faces on the mesh points (the AMI's source)
    std::vector<vector> points;      // the points its faces use, once each (the bounding box)
    std::vector<vector> nf;          // unit normals, outward
    std::vector<vector> Sf;
    std::vector<scalar> magSf;
};

// IntegralScaleBox<vector>
class IntegralScaleBox
{
public:
    IntegralScaleBox(
        const Spec& spec,
        label seed);

    // initialise() (IntegralScaleBox.C:617-655): the coordinate system, bounding box, spacing, spans, kernels, the random
    // box, the virtual plane; for FSM, C1, C2 and a zero slice of patch size
    void initialise(
        const PatchData& p,
        scalar deltaT);

    std::vector<vector> convolve() const;
    void shift();
    void refill();
    // correlate(vectorField&) (IntegralScaleBox.C:850-866); C1 and C2 recomputed first under adjustTimeStep
    void correlate(
        std::vector<vector>& fld,
        scalar deltaT,
        bool adjustTimeStep);

    bool fsm() const
    {
        return spec_.fsm;
    }
    const std::vector<vector>& virtualPoints() const
    {
        return vPoints_;
    }
    const std::vector<std::vector<label>>& virtualFaces() const
    {
        return vFaces_;
    }

private:
    std::array<scalar, 9> convert(scalar deltaT) const;
    void calcC1C2(scalar deltaT);

    Spec spec_;
    OFRandom rnd_;
    // the coordinate system: its origin and its rotation's columns e1 e2 e3
    vector origin_{};
    vector e1_{};
    vector e2_{};
    vector e3_{};
    vector bbSpan_{};
    vector bbMin_{};
    scalar deltaX_ = 0;
    scalar deltaY_ = 0;
    std::array<label, 9> spans_{};
    std::array<std::vector<scalar>, 9> kernel_;
    std::array<std::vector<scalar>, 3> box_;
    std::vector<vector> vPoints_;
    std::vector<std::vector<label>> vFaces_;
    vector C1_{};
    vector C2_{};
    std::vector<vector> slice_;
};

// The patch condition: the box, its AMI onto the patch, the mean and the Reynolds stresses on the patch's faces
class Generator
{
public:
    Generator(
        const Spec& spec,
        label seed,
        std::vector<vector> mean,
        std::vector<symmTensor> R);

    // initialisePatch() (turbulentDigitalFilterInletFvPatchField.C:59-67)
    void initialise(
        const PatchData& p,
        scalar deltaT);

    bool initialised() const
    {
        return initialised_;
    }

    // updateCoeffs' new-time-index branch (turbulentDigitalFilterInletFvPatchField.C:388-397): zero, mapL, mapR, mapMean
    std::vector<vector> values(
        scalar deltaT,
        bool adjustTimeStep);

private:
    void mapL(std::vector<vector>& fld, scalar deltaT, bool adjustTimeStep);
    void mapR(std::vector<vector>& fld) const;
    void mapMean(std::vector<vector>& fld) const;

    IntegralScaleBox box_;
    std::vector<vector> mean_;
    std::vector<symmTensor> R_;
    ami::Weights ami_;
    vector patchNormal_{};
    std::vector<vector> Sf_;
    std::vector<scalar> magSf_;
    bool initialised_ = false;
};

// turbulentDFSEMInletFvPatchVectorField::checkStresses(const symmTensorField&) (.C:748-803): warnings, at most six faces
// reported; the text OpenFOAM prints
void checkStresses(const std::vector<symmTensor>& R);

} // namespace dfm
} // namespace cpu
} // namespace brae
