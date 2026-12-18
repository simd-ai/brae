#pragma once
// The mapped family on interFoam's U: mapped, mappedField, mappedFlowRate, outletMappedUniformInlet, mappedMixed,
// mappedMixedField, mappedFixedInternalValue, mappedFixedPushedInternalValue and mappedVelocityFlux. Where each face
// samples and the arithmetic of each update are mapped_patch_sampling.cuh's, shared with DeviceSimpleSolver
// (simpleFoam, pimpleFoam, rhoSimpleFoam) and rhoCentralFoam; this file says WHEN interFoam updates them and what each
// update reads there. The device loop's U hook makes the updates on the host patch objects it then uploads, and pushes
// the internal-value pair's cells and mappedVelocityFlux's flux to the device (inter_driver_device.cu); the host loop
// refuses the family at its start (inter_driver_cpp.cu).
//
// provenance (OpenFOAM v2412):
//   applications/solvers/multiphase/interFoam/UEqn.H:3-10 (the U matrix: its constructor runs
//   U.boundaryFieldRef().updateCoeffs(), fvMatrix.C:396), pEqn.H:11-12 (constrainHbyA), :54-56
//   (`U = HbyA + rAU*fvc::reconstruct(...)`, then U.correctBoundaryConditions())
//   src/finiteVolume/fields/fvPatchFields/fvPatchField/fvPatchField.C (evaluate: updateCoeffs unless updated(), then
//   updated_ = false); src/OpenFOAM/fields/GeometricFields/GeometricField/GeometricBoundaryField.C (evaluate in the
//   boundary's order; operator= through each patch's operator=)
//   derived/mappedFixedValue/mappedFixedValueFvPatchField.C:114-135, mappedField/mappedPatchFieldBase.C:615-850
//   derived/mappedField/mappedFieldFvPatchField.C:167-187, mappedFlowRate/mappedFlowRateFvPatchVectorField.C:107-182
//   derived/outletMappedUniformInlet/outletMappedUniformInletFvPatchField.C:291-419
//   derived/mappedMixed/mappedMixedFvPatchField.C:178-215, mappedMixedField/mappedMixedFieldFvPatchField.C:136-173
//   derived/mappedFixedInternalValue/mappedFixedInternalValueFvPatchField.C:98-184
//   derived/mappedFixedPushedInternalValue/mappedFixedPushedInternalValueFvPatchField.C:98-111
//   derived/mappedVelocityFluxFixedValue/mappedVelocityFluxFixedValueFvPatchField.C:141-229
//   derived/inletOutlet/inletOutletFvPatchField.C:114-127 (updateCoeffs), :143-152 (operator=)
//
// WHEN. updateCoeffs runs at the momentum assembly and at each corrector's U.correctBoundaryConditions() that finds the
// patch no longer updated(): not the first corrector of a pass with no predictor, nor the predictor solve's own
// evaluate (DeviceUBoundaryCall). outletMappedUniformInlet updates once a time index (curTimeIndex_, .C:298), at the
// step's first updateCoeffs: the assembly.
//
// WHAT EACH READS. The nearestCell samplers, the mixed pair's refValue and the internal-value pair's written cells read
// U's cells as they stand: the step's start at the assembly, the corrected cells at a corrector. The kinds that read
// the sampled patch's VALUES (mappedField's NEARESTPATCHFACE branch, mappedPatchFieldBase.C:696-724, which mapped, the
// internal-value pair and the pushed type call; mappedVelocityFlux's newUValues, .C:197-206) read
//   at the assembly: the value the sampled patch's last evaluate left (its updateCoeffs, before or after this one's in
//     the constructor's loop, does not move it for the two types carried);
//   at a corrector, a sampled patch AFTER this one in the boundary: the value pEqn.H's `U = HbyA + rAU*fvc::reconstruct
//     (...)` has just assigned through its operator=. Every operand's patch value there is its cell's -- UEqn.A() and
//     H() are extrapolatedCalculated (fvMatrix.C), constrainHbyA keeps an assignable patch's, fvc::reconstruct is
//     extrapolatedCalculated (fvcReconstruct.C) -- so the right-hand side is the corrected cell's: a zeroGradient patch
//     takes it (fvPatchField::operator=), an inletOutlet one valueFraction*inletValue + (1 - valueFraction)*cell with the
//     valueFraction ITS LAST updateCoeffs set (inletOutletFvPatchField.C:143-152), which noteFractions keeps before the
//     call's flux reaches the patch;
//   at a corrector, a sampled patch BEFORE this one: its evaluate, which has run -- the cell for zeroGradient, and for
//     inletOutlet the same blend with the valueFraction this corrector's flux has just given it.
// Other sampled types are refused by name. The valueFraction is neg(phi), 0 or 1, so either blend is one operand exactly.
// A nearestCell interpolationScheme other than cell reads the boundary faces around its stencil's points the same way:
// at the assembly their stored values, at a corrector a later pressureInletOutletVelocity's assignment (pEqn.H:58,
// pressureInletOutletVelocityFvPatchVectorField.C:205-213), and an earlier one's evaluate in the same pass on the flux
// as it stands (.C:170-184); see resolveStencilFaces.
//
// WRITES. The internal-value pair writes U's cells inside its update (UIndirectList over faceCells, the last face on a
// cell leaving its value): a patch evaluated before this one would read those cells before the write in OpenFOAM and
// after it here, so a patch with one of them before it in the boundary is refused. mappedVelocityFlux overwrites phi's
// boundary on its own faces with the sampled patch's flux (.C:222-224). Both go to the host field here and are handed
// back for the device.
//
// THE FIRST STEP OF A RUN. GeometricField::oldTime() is created inside fvm::ddt, after the constructor's updateCoeffs,
// so U_0 holds the internal-value pair's write there (GeometricField.C:945-976, EulerDdtScheme.C:437-470); the U hook
// writes it into the old level too at the run's first assembly (inter_driver_device.cu, mappedUOld), and the driver
// refuses the pair under a scheme with an old-old level.
//
// CONTROLS, each a fail-proof of tests/bc_rows/rows_map.py's interFoam rows, with DeviceSimpleSolver's and
// rhoCentralFoam's names:
//   BRAE_CONTROL_MAPPED_FROZEN=1                   mapped and mappedField never sampled, the file's `value` held
//   BRAE_CONTROL_MAPPED_SHIFT_ONLY=1               their setAverage always shifts, never scales
//   BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN=1         mappedFlowRate never updated
//   BRAE_CONTROL_OUTLET_MAPPED_FROZEN=1            outletMappedUniformInlet never updated
//   BRAE_CONTROL_MAPPED_MIXED_FROZEN=1             the mixed pair's coefficients never updated
//   BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN=1       the internal-value pair's cells never written
//   BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET=1  mappedVelocityFlux's flux never written
//   BRAE_CONTROL_MAPPED_SAMPLED_STORED=1           a corrector reads a later sampled patch's stored value (its last
//                                                  evaluate's), not the assignment's -- and so does a nearestCell
//                                                  interpolation stencil's pressureInletOutletVelocity face
//                                                  (resolveStencilFaces)
//   BRAE_CONTROL_MAPPED_OLD_BEFORE_WRITE=1         the run's first old level taken before the internal-value write
//                                                  (inter_driver_device.cu)
#include "mapped_patch_sampling.cuh"
#include "mapped_interpolation.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"
#include "geometric_field.cuh"
#include "primitive_mesh.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace brae
{
namespace cpu
{
namespace interFoam
{

class InterMappedU
{
public:
    // what an update changed beyond U's patch objects: U's cells (the internal-value pair) and phi's patch values
    // (mappedVelocityFlux), each already written into the host fields, for the caller to put on the device
    struct Writes
    {
        std::vector<label> cells;
        std::vector<vector> cellValues;
        // (patch index, its new flux values)
        std::vector<std::pair<std::size_t, std::vector<scalar>>> phi;
    };

    InterMappedU() = default;

    // U's patches of the family, their sampling resolved on the mesh as it is; what is not ported is refused by name
    InterMappedU(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U)
    {
        auto patchIndex = [&](const std::string& name) -> label
        {
            for (std::size_t q = 0; q < fvp.size(); ++q)
            {
                if (fvp[q].name == name)
                {
                    return static_cast<label>(q);
                }
            }
            return -1;
        };
        vfPrev_.resize(fvp.size());
        piovFluxPrev_.resize(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
        {
            const fvPatchField<vector>* b = U.boundary[pi].get();
            const auto* mm = dynamic_cast<const MappedMixedPatchField*>(b);
            const auto* iv = dynamic_cast<const MappedInternalValuePatchField*>(b);
            const auto* mf = dynamic_cast<const MappedFieldPatchField*>(b);
            const auto* mp = dynamic_cast<const MappedFixedValuePatchField*>(b);
            const auto* fr = dynamic_cast<const MappedFlowRatePatchField*>(b);
            const auto* om = dynamic_cast<const OutletMappedUniformInletPatchField*>(b);
            const auto* fx = dynamic_cast<const MappedVelocityFluxPatchField*>(b);
            if (!mm && !mp && !fr && !om && !fx)
            {
                continue;
            }
            const FvPatch& p = fvp[pi];
            const std::string type = mm ? (mm->ownSampling() ? "mappedMixedField" : "mappedMixed")
                                   : iv ? (iv->pushed() ? "mappedFixedPushedInternalValue" : "mappedFixedInternalValue")
                                   : mf ? "mappedField"
                                   : mp ? "mapped"
                                   : fr ? "mappedFlowRate"
                                   : om ? "outletMappedUniformInlet"
                                   : "mappedVelocityFlux";
            const std::string who = "brae interFoam: U patch '" + p.name + "' (" + type + "): ";
            Entry e;
            e.pi = pi;
            e.type = type;
            for (label i = 0; i < p.size; ++i)
            {
                e.magSf.push_back(g.magSf()[p.start + i]);
                e.nf.push_back(p.nf[static_cast<std::size_t>(i)]);
            }
            // the sampling: the mesh patch's (a mappedPatch), or the condition's own dictionary's
            // (mappedFieldFvPatchField.C:47-58, mappedMixedFieldFvPatchField.C:54-64)
            PatchInfo info = mapped::samplingOf(m.patches()[pi]);
            if (mf)
            {
                info = mapped::ownSampling(info, mf->sampling());
            }
            if (mm && mm->ownSampling())
            {
                info = mapped::ownSampling(info, mm->sampling());
            }
            const bool nearestCell = info.type == "mappedPatch" && info.mappedSampleMode == "nearestCell";
            // nearestPatchFace: the sampled faces and their cells
            // ...or, for mappedField by nearestPatchFaceAMI or nearestFace and mappedMixedField by nearestPatchFaceAMI, a
            // weighted stencil over one sampled patch (mapped::Stencil), its entries in the nbr* lists. mappedMixedField by
            // nearestFace is not: its update takes samplePolyPatch() (mappedPatchFieldBase.C:819-850), which stops without
            // a samplePatch (mappedPatchBaseI.H:70-78), and nearestFace stops with one (mappedPatchBase.C:524-529);
            // nearestPatchFaces refuses it by name
            const bool amiMode = info.mappedSampleMode == "nearestPatchFaceAMI";
            // ...and mapped by them through its mesh patch, mappedMixed by nearestPatchFaceAMI through its mesh patch, the
            // AMI's keys the mesh patch's (mapped::meshAmiKeys)
            // The internal-value pair by either through its mesh patch too: its face values mappedFixedValue's (the same
            // stencil), and mappedFixedInternalValue's cells the sampled patch's patchInternalField distributed by the same
            // map (mappedFixedInternalValueFvPatchField.C:137-170: AMI's interpolateToSource, mappedPatchBaseTemplates.C:
            // 36-46; nearestFace's every boundary face's cells). mappedVelocityFlux too: U and phi on the sampled patch (or
            // every boundary face, nearestFace) distributed by the map (mappedVelocityFluxFixedValueFvPatchField.C:166-213)
            const bool plainMapped = mp && !iv && !mf;
            const bool viaStencil = ((mf || plainMapped || iv || fx) && (amiMode || info.mappedSampleMode == "nearestFace"))
                                 || (mm && amiMode);
            auto sampleFaces = [&]()
            {
                std::vector<label> sampled;
                if (viaStencil)
                {
                    const bool own = mf || (mm && mm->ownSampling());
                    const MappedSampling ms = own ? (mf ? mf->sampling() : mm->sampling()) : mapped::meshAmiKeys(info);
                    const mapped::Stencil st = amiMode
                                             ? mapped::amiStencil(m, p, info, fvp, ms.requireMatch, ms.amiOther)
                                             : mapped::nearestFaceStencil(m, g, p, info, fvp);
                    if (st.patch < 0)
                    {
                        throw std::runtime_error(who + "no face's sample reads a boundary patch (every value zero); the "
                                                 "sampling is ported where one does. Refused.");
                    }
                    e.si = st.patch;
                    sampled = st.face;
                    e.stencil = true;
                    e.rowStart = st.start;
                    e.rowW = st.weight;
                }
                else
                {
                    sampled = mapped::nearestPatchFaces(m, g, p, info, fvp);
                    e.si = patchIndex(info.mappedSamplePatch);
                }
                const FvPatch& sp = fvp[static_cast<std::size_t>(e.si)];
                // one entry a face (nearestPatchFace), or the stencil's entries
                for (const label j : sampled)
                {
                    e.nbrFaces.push_back(j);
                    e.nbrCells.push_back(sp.faceCells[static_cast<std::size_t>(j)]);
                    e.nbrDelta.push_back(sp.deltaCoeffs[static_cast<std::size_t>(j)]);
                }
                e.nbrLater = e.si > static_cast<label>(pi);
            };
            // a sampled patch whose VALUES are read: zeroGradient or inletOutlet, the two whose value at each point
            // this file forms (see the header)
            auto requireValueType = [&](label si, const std::string& role)
            {
                const fvPatchField<vector>& sp = *U.boundary[static_cast<std::size_t>(si)];
                if (typeid(sp) == typeid(ZeroGradientPatchField<vector>))
                {
                    return SampledType::ZeroGradient;
                }
                if (typeid(sp) == typeid(InletOutletPatchField<vector>))
                {
                    return SampledType::InletOutlet;
                }
                throw std::runtime_error(who + "its " + role + " '" + fvp[static_cast<std::size_t>(si)].name + "' is not "
                                         "zeroGradient or inletOutlet on U: the value its update reads there is what that "
                                         "patch's last evaluate or pEqn.H's assignment through its operator= left, which "
                                         "this loop forms for those two only. Refused.");
            };
            if (mm)
            {
                e.kind = Kind::Mixed;
                if (nearestCell)
                {
                    throw std::runtime_error(who + "sampleMode nearestCell: its update takes the sampled patch's cells "
                                             "through samplePolyPatch() and a map built over cells "
                                             "(mappedPatchFieldBase.C:819-850), which OpenFOAM does not define for that "
                                             "mode; only nearestPatchFace is ported. Refused.");
                }
                // weightField: each side's deltaCoeffs times the named field's cells there (mappedPatchFieldBase.C:
                // 889-940). interFoam registers rho, the mixture's density (createFields.H), which the update reads as
                // the step's alpha left it (setWeightCells); another field is refused by name
                if (!mm->weightField().empty() && mm->weightField() != "rho")
                {
                    throw std::runtime_error(who + "`weightField " + mm->weightField() + "` is not ported on interFoam; "
                                             "only rho, the mixture density (mappedPatchFieldBase.C:889-940).");
                }
                e.weightField = mm->weightField();
                sampleFaces();
                // valueFraction = nbrKDelta/(nbrKDelta + myKDelta), each the patch's deltaCoeffs without a weightField
                // (mappedPatchFieldBase.C:889-940); geometry, fixed for a mesh that does not move
                for (std::size_t i = 0; i < e.nbrDelta.size() && !e.stencil; ++i)
                {
                    const scalar my = p.deltaCoeffs[i];
                    const scalar nbr = e.nbrDelta[i];
                    e.valueFraction.push_back(nbr/(nbr + my));
                    e.myDelta.push_back(my);
                    e.myCells.push_back(p.faceCells[i]);
                }
                // through a stencil: the sampled deltaCoeffs summed over each face's entries from zero
                // (mappedWeightField's distribute, mappedPatchFieldBase.C:889-940; interpolateToSource)
                for (std::size_t i = 0; i < static_cast<std::size_t>(p.size) && e.stencil; ++i)
                {
                    const scalar my = p.deltaCoeffs[i];
                    scalar nbr = 0;
                    for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                    {
                        nbr += e.rowW[static_cast<std::size_t>(q)]*e.nbrDelta[static_cast<std::size_t>(q)];
                    }
                    e.valueFraction.push_back(nbr/(nbr + my));
                }
            }
            else if (iv)
            {
                e.kind = iv->pushed() ? Kind::Pushed : Kind::InternalValue;
                e.setAverage = iv->setAverage();
                e.average = iv->average();
                if (nearestCell && iv->pushed())
                {
                    // mapped's own sampling, which the pushed type takes (mappedFixedPushedInternalValueFvPatchField.C:
                    // 104-105), and its interpolationScheme (mapped_interpolation.cuh)
                    e.sampleCells = mapped::nearestCells(m, g, p, info);
                    e.cellSampling = true;
                    e.interp.build(m, g, fvp, p, info, e.sampleCells,
                                   mapped::interpolationSchemeOf(iv->interpolationScheme(), iv->hasInterpolationScheme(),
                                                                 who),
                                   who);
                    resolveStencilFaces(U, e, fvp, who);
                }
                else
                {
                    if (nearestCell)
                    {
                        throw std::runtime_error(who + "Cannot apply nearestCell mapping mode (OpenFOAM stops on it, "
                                                 "mappedFixedInternalValueFvPatchField.C:123-134).");
                    }
                    sampleFaces();
                    e.sampledType = requireValueType(e.si, "samplePatch");
                }
                // the cells written, in face order as UIndirectList's assignment: the last face on a cell leaves its value
                std::vector<char> mine(static_cast<std::size_t>(m.nCells()), 0);
                for (label i = p.size - 1; i >= 0; --i)
                {
                    const label c = p.faceCells[static_cast<std::size_t>(i)];
                    if (!mine[static_cast<std::size_t>(c)])
                    {
                        e.writeCells.push_back(c);
                        e.writeFaces.push_back(i);
                    }
                    mine[static_cast<std::size_t>(c)] = 1;
                }
                for (std::size_t pj = 0; pj < pi; ++pj)
                {
                    if (fvp[pj].type == "empty")
                    {
                        continue;
                    }
                    for (const label c : fvp[pj].faceCells)
                    {
                        if (mine[static_cast<std::size_t>(c)])
                        {
                            throw std::runtime_error(who + "patch '" + fvp[pj].name + "', evaluated before it, has one of "
                                                     "its cells, which OpenFOAM's evaluate reads before this patch's "
                                                     "write and this loop's after it. Refused.");
                        }
                    }
                }
            }
            else if (mp)
            {
                // mapped and mappedField: nearestCell with its interpolationScheme (mapped_interpolation.cuh), or
                // nearestPatchFace, the sampled patch's values (mappedPatchFieldBase.C:696-724) as the pushed type reads
                // them
                e.kind = Kind::Mapped;
                e.setAverage = mp->setAverage();
                e.average = mp->average();
                if ((info.type == "mappedPatch" && info.mappedSampleMode == "nearestPatchFace") || viaStencil)
                {
                    sampleFaces();
                    e.sampledType = requireValueType(e.si, "samplePatch");
                }
                else
                {
                    e.sampleCells = mapped::nearestCells(m, g, p, info);
                    e.cellSampling = true;
                    e.interp.build(m, g, fvp, p, info, e.sampleCells,
                                   mapped::interpolationSchemeOf(mp->interpolationScheme(), mp->hasInterpolationScheme(),
                                                                 who),
                                   who);
                    resolveStencilFaces(U, e, fvp, who);
                }
            }
            else if (fr)
            {
                e.kind = Kind::FlowRate;
                sampleFaces();
            }
            else if (om)
            {
                e.kind = Kind::OutletMean;
                e.uniformValue = om->uniformValue();
                for (const OutletMappedUniformInletPatchField::Outlet& o : om->outlets())
                {
                    const label oi = patchIndex(o.name);
                    // .C:315-323: an outlet that is no patch of the mesh is a fatal error
                    if (oi < 0)
                    {
                        throw std::runtime_error(who + "unable to find outlet patch " + o.name + ".");
                    }
                    requireValueType(oi, "outlet");
                    Outlet q;
                    q.pi = static_cast<std::size_t>(oi);
                    q.f1 = o;
                    q.historyKey = outletMapKey(p.name, o.name);
                    const FvPatch& op = fvp[q.pi];
                    for (label i = 0; i < op.size; ++i)
                    {
                        q.magSf.push_back(g.magSf()[op.start + i]);
                    }
                    e.outlets.push_back(std::move(q));
                }
            }
            else
            {
                e.kind = Kind::VelocityFlux;
                if (nearestCell)
                {
                    throw std::runtime_error(who + "it can not be used in 'nearestCell' mode (OpenFOAM stops on it, "
                                             "mappedVelocityFluxFixedValueFvPatchField.C:110-120).");
                }
                sampleFaces();
                e.sampledType = requireValueType(e.si, "samplePatch");
            }
            entries_.push_back(std::move(e));
        }
    }

    bool empty() const
    {
        return entries_.empty();
    }

    // an internal-value patch, whose update writes U's cells
    bool writesCells() const
    {
        for (const Entry& e : entries_)
        {
            if (e.kind == Kind::InternalValue || e.kind == Kind::Pushed)
            {
                return true;
            }
        }
        return false;
    }

    // the patches carried, for a refusal's message
    std::string names(const std::vector<FvPatch>& fvp) const
    {
        std::string s;
        for (const Entry& e : entries_)
        {
            s += (s.empty() ? "" : ", ") + fvp[e.pi].name + " (" + e.type + ")";
        }
        return s;
    }

    // every sampled inletOutlet patch's valueFraction as its last updateCoeffs set it, kept at the top of a U hook call,
    // before that call's flux reaches the patch: what pEqn.H's assignment blends with (inletOutletFvPatchField.C:143-152);
    // and the flux of every pressureInletOutletVelocity patch a nearestCell interpolation reads, which its assignment's
    // valueFraction is made from (pressureInletOutletVelocityFvPatchVectorField.C:180, :205-213; resolveStencilFaces)
    void noteFractions(const GeometricField<vector>& U)
    {
        for (const Entry& e : entries_)
        {
            for (std::size_t j = 0; j < e.stencilAssigned.size(); ++j)
            {
                if (!e.stencilAssigned[j])
                {
                    continue;
                }
                const std::size_t q = static_cast<std::size_t>(e.interp.stencilPatches()[j]);
                const auto& piov = dynamic_cast<const PressureInletOutletVelocityPatchField<vector>&>(*U.boundary[q]);
                piovFluxPrev_[q] = piov.flux();
            }
        }
        for (const Entry& e : entries_)
        {
            if (e.sampledType != SampledType::InletOutlet)
            {
                continue;
            }
            const std::vector<scalar>* vf = U.boundary[static_cast<std::size_t>(e.si)]->valueFractionPtr();
            if (!vf)
            {
                throw std::runtime_error("brae interFoam: the inletOutlet patch a " + e.type + " U patch samples "
                                         "carries no valueFraction.");
            }
            vfPrev_[static_cast<std::size_t>(e.si)] = *vf;
        }
    }

    // each patch's updateCoeffs, in the boundary's order, at the momentum assembly (atAssembly) or at a corrector's
    // U.correctBoundaryConditions() that finds it no longer updated(). U's cells are the device's as they stand
    // (the hook's uDown), phiB phi's patch values (its pushFlux); timeIndex tells a new time index from the step's
    // later calls
    // the step's time, before the step's update calls
    void setTime(scalar t)
    {
        time_ = t;
    }

    // rho's cells, before each update call: a mixed pair's weightField rho reads them
    void setWeightCells(const std::vector<scalar>* rho)
    {
        rhoCells_ = rho;
    }

    Writes update(
        bool atAssembly,
        long timeIndex,
        GeometricField<vector>& U,
        std::vector<std::vector<scalar>>& phiB)
    {
        static const bool mappedFrozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
        static const bool shiftOnly = std::getenv("BRAE_CONTROL_MAPPED_SHIFT_ONLY") != nullptr;
        static const bool flowRateFrozen = std::getenv("BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN") != nullptr;
        static const bool outletFrozen = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_FROZEN") != nullptr;
        // CONTROL BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED=1: an outlet's timeDelay and stored history read and never
        // applied, its value at t taken as it is
        static const bool delayIgnored = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED") != nullptr;
        static const bool mixedFrozen = std::getenv("BRAE_CONTROL_MAPPED_MIXED_FROZEN") != nullptr;
        // CONTROL BRAE_CONTROL_MAPPED_WEIGHT_DROPPED=1 (DeviceSimpleSolver's name): the weightField read and not applied
        static const bool weightDropped = std::getenv("BRAE_CONTROL_MAPPED_WEIGHT_DROPPED") != nullptr;
        static const bool unwritten = std::getenv("BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN") != nullptr;
        static const bool phiUnset = std::getenv("BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET") != nullptr;
        static const bool sampledStored = std::getenv("BRAE_CONTROL_MAPPED_SAMPLED_STORED") != nullptr;
        static bool said = false;
        if (!said)
        {
            said = true;
            const char* which = mappedFrozen ? "BRAE_CONTROL_MAPPED_FROZEN"
                              : shiftOnly ? "BRAE_CONTROL_MAPPED_SHIFT_ONLY"
                              : flowRateFrozen ? "BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN"
                              : outletFrozen ? "BRAE_CONTROL_OUTLET_MAPPED_FROZEN"
                              : mixedFrozen ? "BRAE_CONTROL_MAPPED_MIXED_FROZEN"
                              : weightDropped ? "BRAE_CONTROL_MAPPED_WEIGHT_DROPPED"
                              : unwritten ? "BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN"
                              : phiUnset ? "BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET"
                              : sampledStored ? "BRAE_CONTROL_MAPPED_SAMPLED_STORED"
                              : nullptr;
            if (which)
            {
                std::printf("  *** CONTROL MODE (%s): a mapped U patch is updated wrongly. This run is deliberately "
                            "wrong. ***\n", which);
            }
        }
        Writes w;
        // a pass: the point field is made again at its first point-scheme update (cellSampled), and a
        // pressureInletOutletVelocity before a sampler evaluates on this pass's flux (stencilFaceValues)
        pointSnapValid_ = false;
        phiNow_ = &phiB;
        for (Entry& e : entries_)
        {
            fvPatchField<vector>& b = *U.boundary[e.pi];
            const std::size_t n = e.magSf.size();
            if (e.kind == Kind::Mapped)
            {
                if (mappedFrozen)
                {
                    continue;
                }
                // mappedPatchFieldBase::mappedField, NEARESTCELL with interpolationScheme cell (.C:630-694): each face the
                // sampled cell's value, another scheme its value at the sample point (.C:637-683); NEARESTPATCHFACE
                // (.C:696-724) the sampled patch's values; setAverage (.C:788-802); operator==
                // (mappedFixedValueFvPatchField.C:131)
                std::vector<vector> v = e.cellSampling ? cellSampled(U, e, atAssembly || sampledStored)
                                                       : sampledValues(e, atAssembly || sampledStored, U);
                // NEARESTPATCHFACEAMI (.C:696-724, interpolateToSource) and NEARESTFACE (.C:730-778): the entries'
                // values summed into the faces' before the average
                if (e.stencil)
                {
                    v = summed(e, v);
                }
                if (e.setAverage)
                {
                    mapped::setAverage(v, e.magSf, e.average, shiftOnly);
                }
                b.setStoredValues(std::move(v));
                continue;
            }
            if (e.kind == Kind::FlowRate)
            {
                if (flowRateFrozen)
                {
                    continue;
                }
                // mappedFlowRateFvPatchVectorField.C:136-157 on interFoam's volumetric phi: U = -phi_nbr/magSf, n*U
                const std::vector<scalar>& nbrPhi = phiB[static_cast<std::size_t>(e.si)];
                std::vector<vector> v(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar u = -nbrPhi[static_cast<std::size_t>(e.nbrFaces[i])]/e.magSf[i];
                    v[i] = vector{e.nf[i].x*u, e.nf[i].y*u, e.nf[i].z*u};
                }
                b.setStoredValues(std::move(v));
                continue;
            }
            if (e.kind == Kind::OutletMean)
            {
                // once a time index (.C:298): the step's assembly
                if (outletFrozen || !atAssembly || (e.updated && e.timeIndex == timeIndex))
                {
                    continue;
                }
                // each outlet's phi and its U values as they stand at the assembly: the last evaluate's; the value
                // through the outlet's history at the step's time (mapped::outletMappedDelayed)
                vector inletFld{0, 0, 0};
                for (const Outlet& o : e.outlets)
                {
                    const std::vector<vector>& ub = U.boundary[o.pi]->value();
                    std::vector<scalar> c[3];
                    for (const vector& x : ub)
                    {
                        c[0].push_back(x.x);
                        c[1].push_back(x.y);
                        c[2].push_back(x.z);
                    }
                    const std::vector<scalar>* const u[3] = {&c[0], &c[1], &c[2]};
                    const vector v = mapped::outletMappedValue(phiB[o.pi], u, 0, static_cast<label>(o.magSf.size()),
                                                               o.magSf, o.f1, time_);
                    if (delayIgnored)
                    {
                        inletFld = inletFld + v;
                        continue;
                    }
                    inletFld = inletFld + mapped::outletMappedDelayed(outletMapHistories()[o.historyKey], time_,
                                                                      o.f1.timeDelayAt(time_), v,
                                                                      "brae interFoam: outletMappedUniformInlet, outlet "
                                                                      "history " + o.historyKey);
                }
                // ...plus the uniformValue at t (.C:404-411)
                if (e.uniformValue)
                {
                    inletFld = inletFld + e.uniformValue->value(time_);
                }
                b.setStoredValues(std::vector<vector>(n, inletFld));
                e.updated = true;
                e.timeIndex = timeIndex;
                continue;
            }
            if (e.kind == Kind::Mixed)
            {
                if (mixedFrozen)
                {
                    continue;
                }
                // refValue the sampled patch's cells (mappedInternalField, .C:819-850), refGrad 0, valueFraction the
                // deltaCoeffs' weight (mappedMixedFvPatchField.C:178-215, mappedMixedFieldFvPatchField.C:136-173). The
                // value is left to the evaluate, as mixedFvPatchField::updateCoeffs leaves it
                auto* mix = dynamic_cast<MappedMixedPatchField*>(&b);
                mix->setRefValues(e.stencil ? summed(e, gatherCells(U, e.nbrCells)) : gatherCells(U, e.nbrCells));
                mix->setRefGrad(std::vector<vector>(n, vector{0, 0, 0}));
                if (!e.weightField.empty() && !weightDropped)
                {
                    // thisWeights = deltaCoeffs*rho's cells, nbrWeights the sampled patch's the same way
                    // (mappedPatchFieldBase.C:896-922), at every update, as rho moves with alpha
                    if (!rhoCells_ || rhoCells_->empty())
                    {
                        throw std::runtime_error("brae interFoam: a mappedMixed U patch weighs by rho, and its update "
                                                 "was handed no rho cells.");
                    }
                    std::vector<scalar> vf(n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const scalar my = e.myDelta[i]*(*rhoCells_)[static_cast<std::size_t>(e.myCells[i])];
                        const scalar nbr = e.nbrDelta[i]*(*rhoCells_)[static_cast<std::size_t>(e.nbrCells[i])];
                        vf[i] = nbr/(nbr + my);
                    }
                    mix->setValueFraction(vf);
                }
                else
                {
                    mix->setValueFraction(e.valueFraction);
                }
                continue;
            }
            // the internal-value pair and mappedVelocityFlux: the sampled cells (nearestCell) or the sampled patch's values,
            // through a stencil summed into the faces'
            std::vector<vector> v = e.cellSampling ? cellSampled(U, e, atAssembly || sampledStored)
                                                   : sampledValues(e, atAssembly || sampledStored, U);
            if (e.stencil)
            {
                v = summed(e, v);
            }
            if (e.setAverage)
            {
                mapped::setAverage(v, e.magSf, e.average, false);
            }
            // the flux, read whole before this patch's is written (.C:197-206 reads it before operator==)
            std::vector<scalar> nbrPhi;
            if (e.kind == Kind::VelocityFlux)
            {
                for (std::size_t i = 0; i < n && !e.stencil; ++i)
                {
                    nbrPhi.push_back(phiB[static_cast<std::size_t>(e.si)][static_cast<std::size_t>(e.nbrFaces[i])]);
                }
                // through a stencil the entries' fluxes summed from zero (interpolateToSource)
                for (std::size_t i = 0; i < n && e.stencil; ++i)
                {
                    scalar acc = 0;
                    for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                    {
                        const std::size_t a = static_cast<std::size_t>(q);
                        acc += e.rowW[a]*phiB[static_cast<std::size_t>(e.si)][static_cast<std::size_t>(e.nbrFaces[a])];
                    }
                    nbrPhi.push_back(acc);
                }
            }
            if ((e.kind == Kind::InternalValue || e.kind == Kind::Pushed) && !unwritten)
            {
                // UIndirectList<Type>(intFld, faceCells) = nbrIntFld (mappedFixedInternalValueFvPatchField.C:181-183:
                // the sampled patch's cells, taken before the write) or *this (mappedFixedPushedInternalValue
                // FvPatchField.C:108-110: the values just set)
                const std::vector<vector> src = e.kind != Kind::InternalValue ? v
                                              : (e.stencil ? summed(e, gatherCells(U, e.nbrCells)) : gatherCells(U, e.nbrCells));
                for (std::size_t j = 0; j < e.writeCells.size(); ++j)
                {
                    const vector x = src[static_cast<std::size_t>(e.writeFaces[j])];
                    U.internal[static_cast<std::size_t>(e.writeCells[j])] = x;
                    w.cells.push_back(e.writeCells[j]);
                    w.cellValues.push_back(x);
                }
            }
            b.setStoredValues(std::move(v));
            if (e.kind == Kind::VelocityFlux && !phiUnset)
            {
                // phi.boundaryFieldRef()[patch().index()] == newPhiValues (.C:222-224)
                phiB[e.pi] = nbrPhi;
                w.phi.emplace_back(e.pi, std::move(nbrPhi));
            }
        }
        return w;
    }

private:
    enum class Kind
    {
        Mapped,          // mapped, mappedField: nearestCell
        FlowRate,        // mappedFlowRate
        OutletMean,      // outletMappedUniformInlet
        Mixed,           // mappedMixed, mappedMixedField
        InternalValue,   // mappedFixedInternalValue
        Pushed,          // mappedFixedPushedInternalValue
        VelocityFlux     // mappedVelocityFlux
    };
    enum class SampledType
    {
        None,
        ZeroGradient,
        InletOutlet
    };
    struct Outlet
    {
        std::size_t pi = 0;
        // its Function1s (offset, fraction, timeDelay)
        OutletMappedUniformInletPatchField::Outlet f1;
        std::vector<scalar> magSf;
        // its history's key in outletMapHistories
        std::string historyKey;
    };
    struct Entry
    {
        Kind kind = Kind::Mapped;
        std::size_t pi = 0;
        std::string type;
        std::vector<scalar> magSf;
        std::vector<vector> nf;
        // nearestCell: the cell each face samples, and its interpolationScheme's stencil (inactive for cell); per
        // stencil boundary face, whether a corrector reads it as pressureInletOutletVelocity's assignment leaves it, and
        // its face cell (resolveStencilFaces)
        bool cellSampling = false;
        std::vector<label> sampleCells;
        mapped::SampleInterpolation interp;
        std::vector<char> stencilAssigned;
        std::vector<label> stencilFaceCell;
        // the stencil's cell and face values as they stood at the pass's first point-scheme update (cellSampled)
        std::vector<vector> snapCv;
        std::vector<vector> snapFv;
        // nearestPatchFace: the sampled patch, each face's sampled face within it and that face's cell and deltaCoeffs
        label si = -1;
        std::vector<label> nbrFaces;
        std::vector<label> nbrCells;
        std::vector<scalar> nbrDelta;
        bool nbrLater = false;
        // a stencil (mappedField by nearestPatchFaceAMI or nearestFace, mappedMixedField by nearestPatchFaceAMI): the nbr*
        // lists hold one ENTRY each, face i reading entries [rowStart[i], rowStart[i + 1]) weighted by rowW (none: zero)
        bool stencil = false;
        std::vector<label> rowStart;
        std::vector<scalar> rowW;
        SampledType sampledType = SampledType::None;
        bool setAverage = false;
        vector average{0, 0, 0};
        // the mixed pair's valueFraction, and with a weightField this side's deltaCoeffs and cells, to weigh at each update
        std::vector<scalar> valueFraction;
        std::string weightField;
        std::vector<scalar> myDelta;
        std::vector<label> myCells;
        // the internal-value pair: the cells written and the face each takes its value from
        std::vector<label> writeCells;
        std::vector<label> writeFaces;
        // outletMappedUniformInlet: its outlets, and the time index its last update was made at
        std::vector<Outlet> outlets;
        // outletMappedUniformInlet's uniformValue, null when absent
        std::shared_ptr<const Function1Of<vector>> uniformValue;
        bool updated = false;
        long timeIndex = 0;
    };
    // the step's time value (timeOutputValue, which outletMappedUniformInlet's history is kept in; setTime)
    scalar time_ = 0;
    // rho's cells as they stand for this update (setWeightCells), a mixed pair's weightField
    const std::vector<scalar>* rhoCells_ = nullptr;

    // THE STENCIL'S BOUNDARY FACES, as OpenFOAM holds them when this patch updates (interpolation<Type>::New builds the
    // point values then, volPointInterpolate.C:418-484, from U's cells and patch values as they stand: the cached
    // "volPointInterpolate(U)" is recomputed whenever U's event is newer, and both the fvMatrix constructor's
    // boundaryFieldRef() (fvMatrix.C:394-397) and correctBoundaryConditions() (GeometricField.C:1041-1050) renew it
    // before the first patch updates). Two kinds are ported:
    //   a fixed value (fixedValue and what derives from it, noSlip): its stored value, refused by name if it changes
    //     during the run (SampleInterpolation::values: a value its own updateCoeffs moves depends on the boundary's order);
    //   pressureInletOutletVelocity after this patch in the boundary: at the momentum assembly the value its last
    //     evaluate left, the stored one (its own updateCoeffs, which ends in an evaluate,
    //     pressureInletOutletVelocityFvPatchVectorField.C:170-184, comes after this patch's in the constructor's loop);
    //     at a corrector's U.correctBoundaryConditions() the value pEqn.H:58's `U = HbyA + ...` has just assigned
    //     through its operator= (.C:205-213), transform(vf, refValue) + transform(I - vf, the corrected cell's velocity)
    //     -- every operand's patch value there is its cell's (see the header) -- with the valueFraction of its LAST
    //     updateCoeffs, neg(phi)*(I - nn) (.C:180) on the flux that call read: noteFractions keeps it before this
    //     call's flux reaches the patch. Its updateCoeffs runs at every evaluate, as its evaluate leaves it not
    //     updated() (directionMixedFvPatchField.C:157-175, fvPatchField.C:336-345), so that flux is the previous U
    //     call's.
    //   pressureInletOutletVelocity BEFORE this patch in the boundary: the value its own updateCoeffs has just left, in
    //     the same pass -- at the assembly the fvMatrix constructor's loop and at a corrector correctBoundaryConditions'
    //     reach it first, and its updateCoeffs forms valueFraction = neg(phi)*(I - nn) from the flux as it stands then
    //     and ends in an evaluate (.C:170-184; directionMixedFvPatchField.C:157-175): transform(vf, refValue) +
    //     transform(I - vf, the face cell's velocity), valueAt on this pass's flux (the update's phiB). At the run's
    //     first assembly that is not the file's value.
    // Which of the two a face is goes by the patch that is updating (`at`), not this one: a stencil taken for the pass's
    // point field at an earlier patch's update (cellSampled) reads a pressureInletOutletVelocity between the two as one
    // after it. Refused by name: any other type.
    // CONTROL BRAE_CONTROL_MAPPED_SAMPLED_STORED=1 (the sampled patch's control, above): at a corrector the stencil's
    // pressureInletOutletVelocity faces after the updating patch read their stored value, the last evaluate's, not the
    // assignment's. CONTROL BRAE_CONTROL_MAPPED_PIOV_BEFORE_STORED=1: one before it reads its stored value too, the
    // evaluate of this pass not taken (the fail-proof of tests/bc_rows/rows_map3.py's mapped-piovBefore row)
    static void resolveStencilFaces(
        const GeometricField<vector>& U,
        Entry& e,
        const std::vector<FvPatch>& fvp,
        const std::string& who)
    {
        const mapped::SampleInterpolation& in = e.interp;
        e.stencilAssigned.clear();
        e.stencilFaceCell.clear();
        for (std::size_t j = 0; j < in.stencilPatches().size(); ++j)
        {
            const label q = in.stencilPatches()[j];
            const std::size_t qi = static_cast<std::size_t>(q);
            const fvPatchField<vector>* b = U.boundary[qi].get();
            const label fi = in.stencilPatchFaces()[j];
            e.stencilFaceCell.push_back(fvp[qi].faceCells[static_cast<std::size_t>(fi)]);
            if (dynamic_cast<const FixedValuePatchField<vector>*>(b) || dynamic_cast<const NoSlipPatchField<vector>*>(b))
            {
                e.stencilAssigned.push_back(0);
                continue;
            }
            if (dynamic_cast<const PressureInletOutletVelocityPatchField<vector>*>(b))
            {
                e.stencilAssigned.push_back(1);
                continue;
            }
            throw std::runtime_error(who + "its interpolation reads patch '" + fvp[qi].name + "', which is neither a "
                                     "fixed value nor a pressureInletOutletVelocity on U: the value OpenFOAM holds there "
                                     "when this patch updates is not formed for its type. Refused.");
        }
        e.interp.takeFaceValuesAsHeld(e.stencilAssigned);
    }

    // a nearestCell sampler's values: the sampled cells' (interpolationScheme cell), or the scheme's at each sample point
    // from U's cells and its patches' values as OpenFOAM holds them at this update (mappedPatchFieldBase.C:637-683,
    // mapped_interpolation.cuh; resolveStencilFaces). stored: the assembly, where every stencil face holds its stored
    // value. The stencil's points are OpenFOAM's point field, made once a pass at its first point-scheme update
    // (SampleInterpolation::values): every point-scheme sampler's stencil is taken then, and a later one's points read it.
    // CONTROL BRAE_CONTROL_MAPPED_POINTS_PER_PATCH=1: each sampler's points from the values at its own update, as before
    // (the fail-proof of tests/bc_rows/rows_map3.py's mapped-pointSnapshot rows)
    std::vector<vector> cellSampled(
        const GeometricField<vector>& U,
        Entry& e,
        bool stored)
    {
        static const bool perPatch = std::getenv("BRAE_CONTROL_MAPPED_POINTS_PER_PATCH") != nullptr;
        if (!e.interp.active())
        {
            return gatherCells(U, e.sampleCells);
        }
        std::vector<vector> cv;
        std::vector<vector> fv;
        stencilValues(U, e, stored, e.pi, cv, fv);
        int samplers = 0;
        for (const Entry& x : entries_)
        {
            samplers += x.cellSampling && x.interp.active() ? 1 : 0;
        }
        if (samplers < 2 || perPatch)
        {
            return e.interp.values(cv, fv);
        }
        if (!pointSnapValid_)
        {
            for (Entry& x : entries_)
            {
                if (x.cellSampling && x.interp.active())
                {
                    stencilValues(U, x, stored, e.pi, x.snapCv, x.snapFv);
                }
            }
            pointSnapValid_ = true;
        }
        return e.interp.values(cv, fv, &e.snapCv, &e.snapFv);
    }

    // U on a sampler's stencil cells and faces as they stand at the update of patch `at` (cellSampled;
    // resolveStencilFaces)
    std::vector<vector> stencilFaceValues(
        const GeometricField<vector>& U,
        const Entry& e,
        bool stored,
        std::size_t at) const
    {
        static const bool beforeStored = std::getenv("BRAE_CONTROL_MAPPED_PIOV_BEFORE_STORED") != nullptr;
        std::vector<vector> fv;
        for (std::size_t j = 0; j < e.interp.stencilPatches().size(); ++j)
        {
            const std::size_t pi = static_cast<std::size_t>(e.interp.stencilPatches()[j]);
            const std::size_t fi = static_cast<std::size_t>(e.interp.stencilPatchFaces()[j]);
            if (e.stencilAssigned[j] && pi < at && !beforeStored)
            {
                // a pressureInletOutletVelocity before the updating patch: its evaluate of this pass, on this pass's flux
                const auto& piov = dynamic_cast<const PressureInletOutletVelocityPatchField<vector>&>(*U.boundary[pi]);
                if (!phiNow_ || (*phiNow_)[pi].size() != static_cast<std::size_t>(U.boundary[pi]->value().size()))
                {
                    throw std::runtime_error("brae interFoam: the pressureInletOutletVelocity patch a mapped U patch's "
                                             "interpolation reads has no flux for this update.");
                }
                const vector& c = U.internal[static_cast<std::size_t>(e.stencilFaceCell[j])];
                fv.push_back(piov.valueAt(static_cast<label>(fi), (*phiNow_)[pi][fi] < scalar(0), c));
                continue;
            }
            if (!e.stencilAssigned[j] || stored)
            {
                fv.push_back(U.boundary[pi]->value()[fi]);
                continue;
            }
            // the corrector's assignment through pressureInletOutletVelocity's operator=, the valueFraction from the
            // flux of its last updateCoeffs (noteFractions)
            const auto& piov = dynamic_cast<const PressureInletOutletVelocityPatchField<vector>&>(*U.boundary[pi]);
            const std::vector<scalar>& phiLast = piovFluxPrev_[pi];
            if (phiLast.size() != static_cast<std::size_t>(U.boundary[pi]->value().size()))
            {
                throw std::runtime_error("brae interFoam: the pressureInletOutletVelocity patch a mapped U patch's "
                                         "interpolation reads has no flux kept for this corrector.");
            }
            const vector& c = U.internal[static_cast<std::size_t>(e.stencilFaceCell[j])];
            fv.push_back(piov.valueAt(static_cast<label>(fi), phiLast[fi] < scalar(0), c));
        }
        return fv;
    }

    void stencilValues(
        const GeometricField<vector>& U,
        const Entry& e,
        bool stored,
        std::size_t at,
        std::vector<vector>& cv,
        std::vector<vector>& fv) const
    {
        cv = gatherCells(U, e.interp.stencilCells());
        fv = stencilFaceValues(U, e, stored, at);
    }

    static std::vector<vector> gatherCells(
        const GeometricField<vector>& U,
        const std::vector<label>& cells)
    {
        std::vector<vector> v(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i)
        {
            v[i] = U.internal[static_cast<std::size_t>(cells[i])];
        }
        return v;
    }

    // a stencil's per-entry values summed over each face's entries, weight times value from zero, in entry order
    // (interpolateToSource, AMIInterpolationTemplates.C:34-80); a face with no entries reads zero (nearestFace's internal
    // and empty faces, mappedPatchFieldBase.C:730-778)
    static std::vector<vector> summed(
        const Entry& e,
        const std::vector<vector>& x)
    {
        const std::size_t n = e.rowStart.size() - 1;
        std::vector<vector> v(n, vector{0, 0, 0});
        for (std::size_t i = 0; i < n; ++i)
        {
            for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
            {
                const std::size_t a = static_cast<std::size_t>(q);
                const scalar w = e.rowW[a];
                v[i] = vector{v[i].x + w*x[a].x, v[i].y + w*x[a].y, v[i].z + w*x[a].z};
            }
        }
        return v;
    }

    // the sampled patch's values as this update reads them (see the header). stored: the value its last evaluate left
    std::vector<vector> sampledValues(
        const Entry& e,
        bool stored,
        const GeometricField<vector>& U) const
    {
        const fvPatchField<vector>& sp = *U.boundary[static_cast<std::size_t>(e.si)];
        const std::size_t n = e.nbrFaces.size();
        std::vector<vector> v(n);
        if (stored)
        {
            const std::vector<vector>& val = sp.value();
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = val[static_cast<std::size_t>(e.nbrFaces[i])];
            }
            return v;
        }
        const std::vector<scalar>* vf = nullptr;
        std::vector<vector> ref;
        if (e.sampledType == SampledType::InletOutlet)
        {
            // a later patch blends with the fraction its assignment ran with, an earlier one with its evaluate's
            vf = e.nbrLater ? &vfPrev_[static_cast<std::size_t>(e.si)] : sp.valueFractionPtr();
            ref = sp.refValues();
            if (!vf || vf->size() != ref.size())
            {
                throw std::runtime_error("brae interFoam: the mapped U patch's sampled inletOutlet patch has no "
                                         "valueFraction kept for this corrector.");
            }
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(e.nbrFaces[i]);
            const vector c = U.internal[static_cast<std::size_t>(e.nbrCells[i])];
            if (!vf)
            {
                v[i] = c;
                continue;
            }
            const scalar f = (*vf)[j];
            v[i] = vector{f*ref[j].x + (scalar(1) - f)*c.x, f*ref[j].y + (scalar(1) - f)*c.y,
                          f*ref[j].z + (scalar(1) - f)*c.z};
        }
        return v;
    }

    std::vector<Entry> entries_;
    // the pass's point field taken (cellSampled); update() starts a pass
    bool pointSnapValid_ = false;
    // per patch: an inletOutlet's valueFraction at the last noteFractions
    std::vector<std::vector<scalar>> vfPrev_;
    // per patch: a pressureInletOutletVelocity's flux at the last noteFractions, for a stencil that reads it
    std::vector<std::vector<scalar>> piovFluxPrev_;
    // phi's patch values at the update under way (update's phiB), for a pressureInletOutletVelocity a stencil reads
    // before the updating patch
    const std::vector<std::vector<scalar>>* phiNow_ = nullptr;
};

} // namespace interFoam
} // namespace cpu
} // namespace brae
