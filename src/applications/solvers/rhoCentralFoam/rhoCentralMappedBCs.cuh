#pragma once
// The mapped family on rhoCentralFoam's CUDA arm: mapped, mappedField, mappedFlowRate, outletMappedUniformInlet,
// mappedMixed, mappedMixedField, mappedFixedInternalValue, mappedFixedPushedInternalValue, mappedVelocityFlux and
// timeVaryingMappedFixedValue on U, outletMappedUniformInletHeatAddition on T. Where each face samples and the arithmetic
// of each update are mapped_patch_sampling.cuh's, shared with DeviceSimpleSolver; this file says WHEN rhoCentralFoam
// updates them and what each update reads at that point.
//
// provenance (OpenFOAM v2412):
//   applications/solvers/compressible/rhoCentralFoam/rhoCentralFoam.C:232 (U.correctBoundaryConditions()), :237-243 (the
//   viscous U solve), :265 (e.correctBoundaryConditions()), :273-280 (the e solve)
//   src/finiteVolume/fvMatrices/fvMatrix/fvMatrix.C:396 (the constructor's psi.boundaryFieldRef().updateCoeffs())
//   src/finiteVolume/fields/fvPatchFields/fvPatchField/fvPatchField.C (evaluate: updateCoeffs unless updated(), then
//   setUpdated(false)); src/OpenFOAM/fields/GeometricFields/GeometricField/GeometricBoundaryField.C (evaluate, patch order)
//   mappedFixedValueFvPatchField.C:114-135, mappedPatchFieldBase.C:615-805, 819-850 (mappedField, mappedInternalField)
//   mappedFieldFvPatchField.C:167-187, mappedFlowRateFvPatchVectorField.C:107-182
//   outletMappedUniformInletFvPatchField.C:291-419, mappedMixedFvPatchField.C:178-215
//   mappedMixedFieldFvPatchField.C:136-173, mappedFixedInternalValueFvPatchField.C:98-184
//   mappedFixedPushedInternalValueFvPatchField.C:98-111, mappedVelocityFluxFixedValueFvPatchField.C:141-229
//   timeVaryingMappedFixedValueFvPatchField.C:171-190
//   src/thermoTools/derivedFvPatchFields/outletMappedUniformInletHeatAddition/
//   outletMappedUniformInletHeatAdditionFvPatchField.C:123-188; fixedEnergyFvPatchScalarField.C:95-112
//
// WHERE THEY UPDATE. U's patches are updated at U.correctBoundaryConditions() after the explicit momentum (:232), one
// patch after another in the boundary's order (each patch's evaluate runs its updateCoeffs, then sets its value), and, on
// a viscous run, again at the U matrix's construction before the solve; the solve's own correctBoundaryConditions() only
// evaluates. So an update that reads ANOTHER patch's values reads, at :232, what that patch's last evaluate left when it
// comes later in the order (the step before's) and what :232 has just evaluated when it comes earlier; at the matrix's
// construction, what :232 left. Each update here is made at both points, with what OpenFOAM reads there, but:
//   outletMappedUniformInlet, once a time index (curTimeIndex_, .C:298): at :232 only;
//   the mixed pair and the nearestCell samplers read cells, which the two points share: made at both all the same.
// The internal-value pair writes U's cells inside its update. The U solve's fvm::ddt(rho, U) - fvc::ddt(rho, U) reads the
// cells after the construction's write whichever operand C++ evaluates first (a matrix constructor -- fvm::ddt's, or
// fvm::laplacian's when the operands go right to left -- runs before fvc::ddt reads), which is the U* the solve starts
// from here. An inviscid run has no U solve: there the energy at :264 reads the cells :232 wrote, which this solver's
// fused cell update has formed before :232; the pair is refused there (rhoCentralControls.cu).
// T's heat-addition inlet is updated inside fixedEnergy's updateCoeffs (Tw.evaluate()) at :265 and at the e matrix's
// construction, on the outlet's T_b as the last thermo.correct() left it: the step before's at :265, the first
// thermo.correct()'s (:266) at the construction. Its outlet must come after it in the order (refused otherwise).
#include "cf_types.cuh"
#include "device_boundary.cuh"
#include "device_buffer.cuh"
#include "fv_patch_field.cuh"
#include "mapped_interpolation.cuh"   // a nearestCell sampler's interpolationScheme
#include "rhoCentralControls.cuh"
#include "rhoCentralState.cuh"
#include "rhoCentralThermo.cuh"

#include <memory>
#include <string>
#include <vector>

namespace brae {
namespace gpu {
namespace rhoCentral {

using brae::rhoCentral::Case;
using brae::rhoCentral::GasCoeffs;
using brae::rhoCentral::PatchFields;

struct DeviceFields;

class MappedPatches
{
public:
    // resolves every mapped U patch's sampling and the heat-addition inlets' outlets on the case's mesh, refusing by name
    // what is not ported; dbU and dbT are the arm's built boundaries, checked to hold each patch as its base type
    MappedPatches(
        const Case& cs,
        const PatchFields& pf,
        const DeviceVectorBoundary& dbU,
        const DeviceBoundary& dbT);

    bool onU() const
    {
        return !u_.empty();
    }
    bool onT() const
    {
        return !t_.empty();
    }
    // U's mapped patches' updateCoeffs at U.correctBoundaryConditions() (:232, atConstruction false) or at the viscous U
    // matrix's construction (true): their refValue (the mixed pair's refGrad and valueFraction too) on dbU, the
    // internal-value pair's cells in F's U, mappedVelocityFlux's flux in phiB. time: runTime.timeOutputValue()
    void updateU(
        bool atConstruction,
        DeviceFields& F,
        DeviceBuffer<scalar>& phiB,
        DeviceVectorBoundary& dbU,
        scalar time);
    // the heat-addition inlets' updateCoeffs inside fixedEnergy's Tw.evaluate(): their refValue on dbT, from the outlet's
    // T_b, p_b (Cp) and phi as they stand
    void updateT(
        const DeviceFields& F,
        const DeviceBuffer<scalar>& phiB,
        DeviceBoundary& dbT,
        const GasCoeffs& gas);
    // the heat-addition inlets' faces (flat boundary indices): fixedEnergy forms he_b = he(p_b, T_b) there
    const DeviceBuffer<label>& heatFaces() const
    {
        return heatFaces_;
    }
    // the mixed pair's patches, whose write carries refValue, refGradient and valueFraction (mixedFvPatchField::write)
    struct Span
    {
        std::string name;
        label first = 0;
        label count = 0;
    };
    const std::vector<Span>& mixedSpans() const
    {
        return mixedSpans_;
    }

private:
    struct UPatch
    {
        enum Kind
        {
            Mapped,          // mapped, mappedField: nearestCell
            FlowRate,        // mappedFlowRate
            OutletMean,      // outletMappedUniformInlet
            TimeVarying,     // timeVaryingMappedFixedValue
            Mixed,           // mappedMixed, mappedMixedField
            InternalValue,   // mappedFixedInternalValue
            Pushed,          // mappedFixedPushedInternalValue
            VelocityFlux     // mappedVelocityFlux
        };
        Kind kind = Mapped;
        std::string name;
        label first = 0;
        label count = 0;
        // nearestCell: the cell each face samples, and its interpolationScheme's stencil (mapped_interpolation.cuh): the
        // cells and the boundary faces (flat indices) it reads, inactive for cell
        bool cellSampling = false;
        DeviceBuffer<label> sampleCells;
        std::shared_ptr<mapped::SampleInterpolation> interp;
        DeviceBuffer<label> stencilCells;
        DeviceBuffer<label> stencilFaces;
        // where its stencil cells and faces start in the pass's point snapshot (pointSampled)
        std::size_t snapCellAt = 0;
        std::size_t snapFaceAt = 0;
        // nearestPatchFace: the sampled faces (flat boundary indices) and their cells; nbrLater: the sampled patch is
        // this one or comes after it, so at :232 its value is the step before's
        DeviceBuffer<label> nbrFaces;
        DeviceBuffer<label> nbrCells;
        std::vector<label> nbrFacesHost;
        bool nbrLater = false;
        // a stencil (mappedField by nearestPatchFaceAMI or nearestFace, mappedMixedField by nearestPatchFaceAMI): the
        // nbr* lists (and the mixed pair's nbrDelta) hold one ENTRY each, face i reading entries [rowStart[i],
        // rowStart[i + 1]) weighted by rowW (none: zero)
        bool stencil = false;
        std::vector<label> rowStart;
        std::vector<scalar> rowW;
        bool setAverage = false;
        vector average{0, 0, 0};
        std::vector<scalar> magSf;
        // mappedFlowRate: this patch's unit normals
        std::vector<vector> nf;
        // the mixed pair: valueFraction nbrDelta/(nbrDelta + myDelta), the patches' deltaCoeffs; with a weightField (rho,
        // T, p or e) each side's deltaCoeffs times that field's cells there, recomputed at every update (myDelta,
        // nbrDelta, myCells)
        std::vector<scalar> valueFraction;
        std::string weightField;
        std::vector<scalar> myDelta;
        std::vector<scalar> nbrDelta;
        DeviceBuffer<label> myCells;
        // the internal-value pair: the cells written and the face each takes its value from (the last face on a cell)
        DeviceBuffer<label> writeCells;
        std::vector<label> writeFaces;
        // outletMappedUniformInlet: per outlet, its faces, area, fraction and offset; outletCells when the outlet comes
        // before this patch (its value at :232 is what :232 evaluated, its cells: zeroGradient required)
        std::vector<label> outletStart;
        std::vector<label> outletCount;
        std::vector<std::vector<scalar>> outletMagSf;
        // each outlet's Function1s (offset, fraction, timeDelay) and its history's key in outletMapHistories
        std::vector<OutletMappedUniformInletPatchField::Outlet> outlet;
        std::vector<std::string> historyKey;
        // the patch's uniformValue, null when absent
        std::shared_ptr<const Function1Of<vector>> uniformValue;
        std::vector<char> outletLater;
        std::vector<DeviceBuffer<label>> outletCells;
        // timeVaryingMappedFixedValue: the patch field (PatchFields outlives the arm), its table or its one mapping
        const TimeVaryingMappedPatchField<vector>* tv = nullptr;
    };
    struct TPatch
    {
        std::string name;
        label first = 0;
        label count = 0;
        label outletStart = 0;
        label outletCount = 0;
        std::vector<scalar> outletMagSf;
        scalar Q = 0;
        scalar TMin = 0;
        scalar TMax = 0;
    };

    std::vector<UPatch> u_;
    // THE PASS'S POINT FIELD: every point-scheme sampler's stencil values as they stood at the pass's first point-scheme
    // update, in one list (pointSampled); updateU starts a pass
    DeviceBuffer<label> pointSnapCells_;
    DeviceBuffer<label> pointSnapFaces_;
    std::vector<vector> pointSnapCv_;
    std::vector<vector> pointSnapFv_;
    int  pointSamplers_ = -1;
    bool pointSnapValid_ = false;
    std::vector<vector> pointSampled(
        const DeviceFields& F,
        UPatch& e);
    std::vector<TPatch> t_;
    DeviceBuffer<label> heatFaces_;
    std::vector<Span> mixedSpans_;
    bool outletDone_ = false;
    scalar outletTime_ = 0;
};

} // namespace rhoCentral
} // namespace gpu
} // namespace brae
