// rhoCentralMappedBCs.cu -- the mapped family on rhoCentralFoam's CUDA arm. See the header.
#include "rhoCentralMappedBCs.cuh"
#include "rhoCentralFlux.cuh"   // DeviceFields

#include "device_blas.cuh"   // deviceGatherIndexed
#include "device_buffer.cuh"
#include "mapped_patch_sampling.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <typeinfo>
#include <vector>

namespace brae {
namespace gpu {
namespace rhoCentral {

namespace {

constexpr int kTPB = 256;

// f[cells[i]] = v[i]: the internal-value pair's write into its patch's cells (the cells distinct, so no two threads meet)
__global__
void scatterCellsKernel(
    int n,
    const label* __restrict__ cells,
    const scalar* __restrict__ v,
    scalar* __restrict__ f)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    f[cells[i]] = v[i];
}

scalar& cmpt(
    vector& v,
    int k)
{
    return k == 0 ? v.x : (k == 1 ? v.y : v.z);
}

scalar cmpt(
    const vector& v,
    int k)
{
    return k == 0 ? v.x : (k == 1 ? v.y : v.z);
}

// (Ux, Uy, Uz)[idx[i]] for every i
std::vector<vector> gatherU(
    const DeviceBuffer<scalar>& ux,
    const DeviceBuffer<scalar>& uy,
    const DeviceBuffer<scalar>& uz,
    const DeviceBuffer<label>& idx)
{
    const DeviceBuffer<scalar>* u[3] = {&ux, &uy, &uz};
    std::vector<vector> v(idx.size(), vector{0, 0, 0});
    DeviceBuffer<scalar> s;
    for (int k = 0; k < 3; ++k)
    {
        deviceGatherIndexed(*u[k], idx, s);
        const std::vector<scalar> h = s.host();
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            cmpt(v[i], k) = h[i];
        }
    }
    return v;
}

// a stencil's per-entry values summed over each face's entries, weight times value from zero, in entry order
// (interpolateToSource, AMIInterpolationTemplates.C:34-80); a face with no entries reads zero (nearestFace's internal and
// empty faces, mappedPatchFieldBase.C:730-778)
template<class Entry>
std::vector<vector> stencilSum(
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

// a nearestCell sampler's values: the sampled cells' (interpolationScheme cell), or the scheme's at each sample point from
// U's cells and its boundary values as they stand (mappedPatchFieldBase.C:637-683, mapped_interpolation.cuh)
std::vector<vector> cellSampled(
    const DeviceFields& F,
    const DeviceBuffer<label>& sampleCells,
    const mapped::SampleInterpolation* interp,
    const DeviceBuffer<label>& stencilCells,
    const DeviceBuffer<label>& stencilFaces)
{
    if (!interp || !interp->active())
    {
        return gatherU(F.Ux, F.Uy, F.Uz, sampleCells);
    }
    const std::vector<vector> cv = gatherU(F.Ux, F.Uy, F.Uz, stencilCells);
    std::vector<vector> fv;
    if (stencilFaces.size() > 0)
    {
        fv = gatherU(F.UxB, F.UyB, F.UzB, stencilFaces);
    }
    return interp->values(cv, fv);
}

// U on a sampler's stencil cells and faces as they stand
void stencilValues(
    const DeviceFields& F,
    const DeviceBuffer<label>& stencilCells,
    const DeviceBuffer<label>& stencilFaces,
    std::vector<vector>& cv,
    std::vector<vector>& fv)
{
    cv = gatherU(F.Ux, F.Uy, F.Uz, stencilCells);
    fv.clear();
    if (stencilFaces.size() > 0)
    {
        fv = gatherU(F.UxB, F.UyB, F.UzB, stencilFaces);
    }
}

void putSlice(
    DeviceBuffer<scalar>& b,
    label first,
    const std::vector<scalar>& v,
    const char* what)
{
    if (v.empty()) return;
    cudaCheck(cudaMemcpy(b.data() + first, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice), what);
}

// a patch's new values into U's three refValue arrays at its faces (operator== in the fixedValue updates)
void putRefValue(
    DeviceVectorBoundary& dbU,
    label first,
    const std::vector<vector>& v,
    const char* what)
{
    std::vector<scalar> c(v.size());
    for (int k = 0; k < 3; ++k)
    {
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            c[i] = cmpt(v[i], k);
        }
        putSlice(dbU.comp[k].refValue, first, c, what);
    }
}

} // namespace

MappedPatches::MappedPatches(
    const Case& cs,
    const PatchFields& pf,
    const DeviceVectorBoundary& dbU,
    const DeviceBoundary& dbT)
{
    const std::vector<FvPatch>& fvp = cs.patches;
    const std::size_t np = fvp.size();
    const std::size_t nB = static_cast<std::size_t>(cs.nB);
    // the flat boundary layout: every patch in order, empty ones included (no coupled patch is accepted here)
    std::vector<label> first(np, 0);
    {
        label k0 = 0;
        for (std::size_t pi = 0; pi < np; ++pi)
        {
            first[pi] = k0;
            k0 += fvp[pi].size;
        }
    }
    auto patchIndex = [&](const std::string& name) -> label
    {
        for (std::size_t pi = 0; pi < np; ++pi)
        {
            if (fvp[pi].name == name)
            {
                return static_cast<label>(pi);
            }
        }
        return -1;
    };
    // the device boundary's base types, read when a mapped patch is found (most cases have none)
    std::vector<label> uType[3];
    for (std::size_t pi = 0; pi < np; ++pi)
    {
        const fvPatchField<vector>* b = pf.U.boundary[pi].get();
        const auto* tv = dynamic_cast<const TimeVaryingMappedPatchField<vector>*>(b);
        const auto* mm = dynamic_cast<const MappedMixedPatchField*>(b);
        const auto* iv = dynamic_cast<const MappedInternalValuePatchField*>(b);
        const auto* mp = dynamic_cast<const MappedFixedValuePatchField*>(b);
        const auto* mf = dynamic_cast<const MappedFieldPatchField*>(b);
        const auto* fr = dynamic_cast<const MappedFlowRatePatchField*>(b);
        const auto* om = dynamic_cast<const OutletMappedUniformInletPatchField*>(b);
        const auto* fx = dynamic_cast<const MappedVelocityFluxPatchField*>(b);
        if (!tv && !mm && !mp && !fr && !om && !fx)
        {
            continue;
        }
        const FvPatch& p = fvp[pi];
        const std::string type = tv ? "timeVaryingMappedFixedValue"
                               : mm ? (mm->ownSampling() ? "mappedMixedField" : "mappedMixed")
                               : iv ? (iv->pushed() ? "mappedFixedPushedInternalValue" : "mappedFixedInternalValue")
                               : mf ? "mappedField"
                               : mp ? "mapped"
                               : fr ? "mappedFlowRate"
                               : om ? "outletMappedUniformInlet"
                               : "mappedVelocityFlux";
        const std::string who = "brae rhoCentralFoam: U patch '" + p.name + "' (" + type + "): ";
        UPatch e;
        e.name = p.name;
        e.first = first[pi];
        e.count = p.size;
        for (label i = 0; i < p.size; ++i)
        {
            e.magSf.push_back(cs.g.magSf()[p.start + i]);
        }
        // the base type the device boundary must hold each face as: mixed (bcType 5) for the mixed pair, fixedValue (1)
        // for the rest, whose update sets refValue and whose evaluate returns it
        const label want = mm ? 5 : 1;
        for (int k = 0; k < 3; ++k)
        {
            if (uType[k].empty())
            {
                uType[k] = dbU.comp[k].bcType.host();
            }
            for (label i = 0; i < p.size; ++i)
            {
                if (uType[k][static_cast<std::size_t>(e.first + i)] != want)
                {
                    throw std::runtime_error(who + "a face the device boundary does not hold as the condition's base "
                                             "type (" + std::string(mm ? "mixed" : "fixedValue") + ").");
                }
            }
        }
        // the sampling: the mesh patch's (a mappedPatch), or the condition's own dictionary's (mappedFieldFvPatchField.C:
        // 47-58, mappedMixedFieldFvPatchField.C:54-64)
        PatchInfo info = mapped::samplingOf(cs.m.patches()[pi]);
        if (mf)
        {
            info = mapped::ownSampling(info, mf->sampling());
        }
        if (mm && mm->ownSampling())
        {
            info = mapped::ownSampling(info, mm->sampling());
        }
        const bool nearestCell = info.type == "mappedPatch" && info.mappedSampleMode == "nearestCell";
        // nearestPatchFace: the sampled faces, their cells, and whether the sampled patch's value at :232 is the step
        // before's (this patch or a later one) or what :232 has just evaluated (an earlier one)
        // ...or, for mappedField by nearestPatchFaceAMI or nearestFace and mappedMixedField by nearestPatchFaceAMI, a
        // weighted stencil over one sampled patch (mapped::Stencil), its entries in the nbr* lists. mappedMixedField by
        // nearestFace is not: its update takes samplePolyPatch() (mappedPatchFieldBase.C:819-850), which stops without a
        // samplePatch (mappedPatchBaseI.H:70-78), and nearestFace stops with one (mappedPatchBase.C:524-529);
        // nearestPatchFaces refuses it by name
        const bool amiMode = info.mappedSampleMode == "nearestPatchFaceAMI";
        // ...and mapped by them through its mesh patch, mappedMixed by nearestPatchFaceAMI through its mesh patch, the AMI's
        // keys the mesh patch's (mapped::meshAmiKeys)
        // The internal-value pair by either through its mesh patch too: its face values mappedFixedValue's (the same
        // stencil), and mappedFixedInternalValue's cells the sampled patch's patchInternalField distributed by the same map
        // (mappedFixedInternalValueFvPatchField.C:137-170: AMI's interpolateToSource, mappedPatchBaseTemplates.C:36-46;
        // nearestFace's every boundary face's cells). mappedVelocityFlux too: U and phi on the sampled patch (or every
        // boundary face, nearestFace) distributed by the map (mappedVelocityFluxFixedValueFvPatchField.C:166-213)
        const bool plainMapped = mp && !iv && !mf;
        const bool viaStencil = ((mf || plainMapped || iv || fx) && (amiMode || info.mappedSampleMode == "nearestFace"))
                             || (mm && amiMode);
        auto sampleFaces = [&]() -> label
        {
            std::vector<label> sampled;
            label si = -1;
            if (viaStencil)
            {
                const bool own = mf || (mm && mm->ownSampling());
                const MappedSampling ms = own ? (mf ? mf->sampling() : mm->sampling()) : mapped::meshAmiKeys(info);
                const mapped::Stencil st = amiMode
                                         ? mapped::amiStencil(cs.m, p, info, fvp, ms.requireMatch, ms.amiOther)
                                         : mapped::nearestFaceStencil(cs.m, cs.g, p, info, fvp);
                if (st.patch < 0)
                {
                    throw std::runtime_error(who + "no face's sample reads a boundary patch (every value zero); the "
                                             "sampling is ported where one does. Refused.");
                }
                si = st.patch;
                sampled = st.face;
                e.stencil = true;
                e.rowStart = st.start;
                e.rowW = st.weight;
            }
            else
            {
                sampled = mapped::nearestPatchFaces(cs.m, cs.g, p, info, fvp);
                si = patchIndex(info.mappedSamplePatch);
            }
            const FvPatch& sp = fvp[static_cast<std::size_t>(si)];
            std::vector<label> nc;
            // one entry a face (nearestPatchFace), or the stencil's entries
            for (const label j : sampled)
            {
                e.nbrFacesHost.push_back(first[static_cast<std::size_t>(si)] + j);
                nc.push_back(sp.faceCells[static_cast<std::size_t>(j)]);
            }
            e.nbrFaces.copyFrom(e.nbrFacesHost);
            e.nbrCells.copyFrom(nc);
            e.nbrLater = si >= static_cast<label>(pi);
            return si;
        };
        // the kinds that read the sampled patch's VALUES (mappedField's NEARESTPATCHFACE, mappedPatchFieldBase.C:696-724;
        // mappedVelocityFlux's, .C:197-206): from an earlier patch, :232 reads what :232 has just evaluated there, which
        // is its cells when it is zeroGradient; another type is refused by name
        auto requireEarlierZeroGradient = [&](label si)
        {
            if (si < static_cast<label>(pi)
                && typeid(*pf.U.boundary[static_cast<std::size_t>(si)]) != typeid(ZeroGradientPatchField<vector>))
            {
                throw std::runtime_error(who + "its samplePatch '" + fvp[static_cast<std::size_t>(si)].name + "' comes "
                                         "before it and is not zeroGradient on U: the value U.correctBoundaryConditions() "
                                         "(rhoCentralFoam.C:232) has just evaluated there is formed for a zeroGradient "
                                         "patch only. Refused.");
            }
        };
        if (tv)
        {
            e.kind = UPatch::TimeVarying;
            e.tv = tv;
        }
        else if (mm)
        {
            e.kind = UPatch::Mixed;
            if (nearestCell)
            {
                throw std::runtime_error(who + "sampleMode nearestCell: its update takes the sampled patch's cells through "
                                         "samplePolyPatch() and a map built over cells (mappedPatchFieldBase.C:819-850), "
                                         "which OpenFOAM does not define for that mode; only nearestPatchFace is ported. "
                                         "Refused.");
            }
            // weightField (mappedPatchFieldBase::mappedWeightField, .C:889-940): each side's deltaCoeffs times the named
            // volScalarField's cells there (lookupPatchField(...).patchInternalField()), looked up at the update. The
            // solver's own fields are ported (rho, T, p, e: rhoCentralFoam's createFields and its thermo's); any other name
            // is refused by name
            const std::string& wf = mm->weightField();
            if (!wf.empty() && wf != "rho" && wf != "T" && wf != "p" && wf != "e")
            {
                throw std::runtime_error(who + "`weightField " + wf + "` is not ported on rhoCentralFoam: only the solver's "
                                         "rho, T, p or e (mappedPatchFieldBase.C:889-940).");
            }
            e.weightField = wf;
            const label si = sampleFaces();
            const FvPatch& sp = fvp[static_cast<std::size_t>(si)];
            for (label i = 0; i < p.size && !e.stencil; ++i)
            {
                const label j = e.nbrFacesHost[static_cast<std::size_t>(i)] - first[static_cast<std::size_t>(si)];
                const scalar my = p.deltaCoeffs[static_cast<std::size_t>(i)];
                const scalar nbr = sp.deltaCoeffs[static_cast<std::size_t>(j)];
                e.valueFraction.push_back(nbr/(nbr + my));
                e.myDelta.push_back(my);
                e.nbrDelta.push_back(nbr);
            }
            if (e.stencil)
            {
                // nbrDelta one an entry; valueFraction from their sum over each face's entries from zero
                // (mappedWeightField's distribute, mappedPatchFieldBase.C:889-940; interpolateToSource)
                for (const label fl : e.nbrFacesHost)
                {
                    const label j = fl - first[static_cast<std::size_t>(si)];
                    e.nbrDelta.push_back(sp.deltaCoeffs[static_cast<std::size_t>(j)]);
                }
                for (label i = 0; i < p.size; ++i)
                {
                    const scalar my = p.deltaCoeffs[static_cast<std::size_t>(i)];
                    scalar nbr = 0;
                    for (label q = e.rowStart[static_cast<std::size_t>(i)]; q < e.rowStart[static_cast<std::size_t>(i) + 1];
                         ++q)
                    {
                        nbr += e.rowW[static_cast<std::size_t>(q)]*e.nbrDelta[static_cast<std::size_t>(q)];
                    }
                    e.valueFraction.push_back(nbr/(nbr + my));
                    e.myDelta.push_back(my);
                }
            }
            std::vector<label> mc(p.faceCells.begin(), p.faceCells.end());
            e.myCells.copyFrom(mc);
            for (int k = 0; k < 3; ++k)
            {
                if (dbU.comp[k].valueFraction.size() != nB || dbU.comp[k].refGrad.size() != nB)
                {
                    throw std::runtime_error(who + "U's mixed faces carry no valueFraction or refGrad on the device "
                                             "boundary.");
                }
            }
            mixedSpans_.push_back(Span{p.name, e.first, e.count});
        }
        else if (iv)
        {
            e.kind = iv->pushed() ? UPatch::Pushed : UPatch::InternalValue;
            e.setAverage = iv->setAverage();
            e.average = iv->average();
            if (nearestCell && iv->pushed())
            {
                // mapped's sampling, the pushed type's own (mappedFixedPushedInternalValueFvPatchField.C:104-105)
                e.sampleCells.copyFrom(mapped::nearestCells(cs.m, cs.g, p, info));
                e.cellSampling = true;
                // its interpolationScheme (mappedPatchFieldBase.C:384-387, mapped_interpolation.cuh): the stencil's
                // boundary faces must hold a fixed value, whose stored value is what OpenFOAM's interpolation reads
                // whichever patch :232 has evaluated first
                {
                    const MappedFixedValuePatchField& fld = *iv;
                    auto in = std::make_shared<mapped::SampleInterpolation>();
                    in->build(cs.m, cs.g, fvp, p, info, e.sampleCells.host(),
                              mapped::interpolationSchemeOf(fld.interpolationScheme(), fld.hasInterpolationScheme(), who),
                              who);
                    if (in->active())
                    {
                        std::vector<label> sf;
                        for (std::size_t j = 0; j < in->stencilPatches().size(); ++j)
                        {
                            const std::size_t q = static_cast<std::size_t>(in->stencilPatches()[j]);
                            const label at = first[q] + in->stencilPatchFaces()[j];
                            for (int k = 0; k < 3; ++k)
                            {
                                if (uType[k].empty())
                                {
                                    uType[k] = dbU.comp[k].bcType.host();
                                }
                                if (uType[k][static_cast<std::size_t>(at)] != 1)
                                {
                                    throw std::runtime_error(who + "its interpolation reads patch '" + fvp[q].name + "', "
                                                             "which does not hold a fixed value on U: what OpenFOAM reads "
                                                             "there depends on the boundary's evaluation order, which is "
                                                             "not ported for an interpolationScheme other than cell. "
                                                             "Refused.");
                                }
                            }
                            sf.push_back(at);
                        }
                        e.stencilCells.copyFrom(in->stencilCells());
                        e.stencilFaces.copyFrom(sf);
                        e.interp = std::move(in);
                    }
                }
            }
            else
            {
                if (nearestCell)
                {
                    throw std::runtime_error(who + "Cannot apply nearestCell mapping mode (OpenFOAM stops on it, "
                                             "mappedFixedInternalValueFvPatchField.C:123-134).");
                }
                requireEarlierZeroGradient(sampleFaces());
            }
            // the cells written, in face order as UIndirectList's assignment: the last face on a cell leaves its value
            std::vector<char> mine(static_cast<std::size_t>(cs.nC), 0);
            std::vector<label> wc;
            for (label i = p.size - 1; i >= 0; --i)
            {
                const label c = p.faceCells[static_cast<std::size_t>(i)];
                if (!mine[static_cast<std::size_t>(c)])
                {
                    wc.push_back(c);
                    e.writeFaces.push_back(i);
                }
                mine[static_cast<std::size_t>(c)] = 1;
            }
            e.writeCells.copyFrom(wc);
            // a patch evaluated before this one at :232 reads its cells before the write, this solver's evaluate after it
            // (every update here runs before U's evaluate): carried where no earlier patch has one of these cells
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
                        throw std::runtime_error(who + "patch '" + fvp[pj].name + "', evaluated before it, has one of its "
                                                 "cells, which OpenFOAM's evaluate reads before this patch's write and "
                                                 "this solver after it. Refused.");
                    }
                }
            }
        }
        else if (mp)
        {
            // mapped and mappedField: nearestCell with its interpolationScheme (mapped_interpolation.cuh), or
            // nearestPatchFace, the sampled patch's values (mappedPatchFieldBase.C:696-724) as the pushed type reads them
            e.kind = UPatch::Mapped;
            e.setAverage = mp->setAverage();
            e.average = mp->average();
            if ((info.type == "mappedPatch" && info.mappedSampleMode == "nearestPatchFace") || viaStencil)
            {
                requireEarlierZeroGradient(sampleFaces());
            }
            else
            {
                e.sampleCells.copyFrom(mapped::nearestCells(cs.m, cs.g, p, info));
                e.cellSampling = true;
                // its interpolationScheme (mappedPatchFieldBase.C:384-387, mapped_interpolation.cuh): the stencil's
                // boundary faces must hold a fixed value, whose stored value is what OpenFOAM's interpolation reads
                // whichever patch :232 has evaluated first
                {
                    const MappedFixedValuePatchField& fld = *mp;
                    auto in = std::make_shared<mapped::SampleInterpolation>();
                    in->build(cs.m, cs.g, fvp, p, info, e.sampleCells.host(),
                              mapped::interpolationSchemeOf(fld.interpolationScheme(), fld.hasInterpolationScheme(), who),
                              who);
                    if (in->active())
                    {
                        std::vector<label> sf;
                        for (std::size_t j = 0; j < in->stencilPatches().size(); ++j)
                        {
                            const std::size_t q = static_cast<std::size_t>(in->stencilPatches()[j]);
                            const label at = first[q] + in->stencilPatchFaces()[j];
                            for (int k = 0; k < 3; ++k)
                            {
                                if (uType[k].empty())
                                {
                                    uType[k] = dbU.comp[k].bcType.host();
                                }
                                if (uType[k][static_cast<std::size_t>(at)] != 1)
                                {
                                    throw std::runtime_error(who + "its interpolation reads patch '" + fvp[q].name + "', "
                                                             "which does not hold a fixed value on U: what OpenFOAM reads "
                                                             "there depends on the boundary's evaluation order, which is "
                                                             "not ported for an interpolationScheme other than cell. "
                                                             "Refused.");
                                }
                            }
                            sf.push_back(at);
                        }
                        e.stencilCells.copyFrom(in->stencilCells());
                        e.stencilFaces.copyFrom(sf);
                        e.interp = std::move(in);
                    }
                }
            }
        }
        else if (fr)
        {
            e.kind = UPatch::FlowRate;
            sampleFaces();
            for (label i = 0; i < p.size; ++i)
            {
                e.nf.push_back(p.nf[static_cast<std::size_t>(i)]);
            }
        }
        else if (om)
        {
            e.kind = UPatch::OutletMean;
            e.uniformValue = om->uniformValue();
            for (const OutletMappedUniformInletPatchField::Outlet& o : om->outlets())
            {
                const label oi = patchIndex(o.name);
                // .C:315-323: an outlet that is no patch of the mesh is a fatal error
                if (oi < 0)
                {
                    throw std::runtime_error(who + "unable to find outlet patch " + o.name + ".");
                }
                const FvPatch& op = fvp[static_cast<std::size_t>(oi)];
                e.outletStart.push_back(first[static_cast<std::size_t>(oi)]);
                e.outletCount.push_back(op.size);
                std::vector<scalar> a;
                for (label i = 0; i < op.size; ++i)
                {
                    a.push_back(cs.g.magSf()[op.start + i]);
                }
                e.outletMagSf.push_back(std::move(a));
                e.outlet.push_back(o);
                e.historyKey.push_back(outletMapKey(p.name, o.name));
                const bool later = oi >= static_cast<label>(pi);
                e.outletLater.push_back(later ? 1 : 0);
                DeviceBuffer<label> oc;
                if (!later)
                {
                    if (typeid(*pf.U.boundary[static_cast<std::size_t>(oi)]) != typeid(ZeroGradientPatchField<vector>))
                    {
                        throw std::runtime_error(who + "its outlet '" + op.name + "' comes before it and is not "
                                                 "zeroGradient on U: the value U.correctBoundaryConditions() "
                                                 "(rhoCentralFoam.C:232) has just evaluated there is formed for a "
                                                 "zeroGradient patch only. Refused.");
                    }
                    oc.copyFrom(std::vector<label>(op.faceCells.begin(), op.faceCells.end()));
                }
                e.outletCells.push_back(std::move(oc));
            }
        }
        else
        {
            e.kind = UPatch::VelocityFlux;
            if (nearestCell)
            {
                throw std::runtime_error(who + "it can not be used in 'nearestCell' mode (OpenFOAM stops on it, "
                                         "mappedVelocityFluxFixedValueFvPatchField.C:110-120).");
            }
            requireEarlierZeroGradient(sampleFaces());
        }
        u_.push_back(std::move(e));
    }
    // outletMappedUniformInletHeatAddition on T
    std::vector<label> tType;
    std::vector<label> heat;
    for (std::size_t pi = 0; pi < np; ++pi)
    {
        const auto* ha = dynamic_cast<const OutletHeatAdditionPatchField*>(pf.T.boundary[pi].get());
        if (!ha)
        {
            continue;
        }
        const FvPatch& p = fvp[pi];
        const std::string who = "brae rhoCentralFoam: T patch '" + p.name + "' (outletMappedUniformInletHeatAddition): ";
        const label oi = patchIndex(ha->outletPatch());
        // .C:139-146: an outlet that is no patch of the mesh is a fatal error
        if (oi < 0)
        {
            throw std::runtime_error(who + "Unable to find outlet patch " + ha->outletPatch() + ".");
        }
        // CONTROL BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_UNREFUSED=1: an outlet before it run on its last stored T, unrefused
        static const bool unrefused = [] {
            const bool c = std::getenv("BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_UNREFUSED") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_UNREFUSED INJECTED: a heat addition whose outlet "
                            "comes first runs unrefused; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        // CONTROL BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_BLANKET=1: every outlet before it refused, whatever its T type
        static const bool blanket = [] {
            const bool c = std::getenv("BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_BLANKET") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_RCF_HEAT_ADDITION_ORDER_BLANKET INJECTED: a heat addition whose outlet "
                            "comes first is refused whatever the outlet's T; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        // ...but a fixedValue, zeroGradient or fixedGradient outlet by its base type as read (uniformFixedGradient,
        // scaledFixedValue and fixedProfile included): its Tw.evaluate() is the T it
        // stores (fvPatchField.C:336-344, zeroGradientFvPatchField.C:96-105, fixedGradientFvPatchField.C:182-195)
        const std::string ot = static_cast<std::size_t>(oi) < cs.Ttype.size() ? cs.Ttype[static_cast<std::size_t>(oi)]
                                                                             : std::string();
        const bool plainFirst = !blanket && oi < static_cast<label>(pi)
                             && (ot == "fixedValue" || ot == "zeroGradient" || ot == "fixedGradient");
        if (oi <= static_cast<label>(pi) && !unrefused && !plainFirst)
        {
            throw std::runtime_error(who + "its outlet '" + ha->outletPatch() + "' does not come after it in the boundary: "
                                     "at e.correctBoundaryConditions() (rhoCentralFoam.C:265) and the e matrix's "
                                     "construction OpenFOAM then reads the outlet's T as its own Tw.evaluate() has just "
                                     "set it, which this port forms only for a fixedValue, zeroGradient or fixedGradient "
                                     "outlet. Refused.");
        }
        TPatch e;
        e.name = p.name;
        e.first = first[pi];
        e.count = p.size;
        const FvPatch& op = fvp[static_cast<std::size_t>(oi)];
        e.outletStart = first[static_cast<std::size_t>(oi)];
        e.outletCount = op.size;
        for (label i = 0; i < op.size; ++i)
        {
            e.outletMagSf.push_back(cs.g.magSf()[op.start + i]);
        }
        e.Q = ha->Q();
        e.TMin = ha->TMin();
        e.TMax = ha->TMax();
        if (tType.empty())
        {
            tType = dbT.bcType.host();
        }
        for (label i = 0; i < p.size; ++i)
        {
            if (tType[static_cast<std::size_t>(e.first + i)] != 1)
            {
                throw std::runtime_error(who + "a face the device boundary does not hold as fixedValue.");
            }
            heat.push_back(e.first + i);
        }
        t_.push_back(std::move(e));
    }
    if (!heat.empty())
    {
        heatFaces_.copyFrom(heat);
    }
}

// a nearestCell sampler's values (cellSampled), the stencil's points OpenFOAM's point field, made once a pass at its first
// point-scheme update (mapped::SampleInterpolation::values): every point-scheme sampler's stencil is taken then, and a later
// one's points read it, its cell and face values live. CONTROL BRAE_CONTROL_MAPPED_POINTS_PER_PATCH=1: each sampler's points
// from the values at its own update, as before (the fail-proof of tests/bc_rows/rows_map3.py's mapped-pointSnapshot rows)
std::vector<vector> MappedPatches::pointSampled(
    const DeviceFields& F,
    UPatch& e)
{
    static const bool perPatch = std::getenv("BRAE_CONTROL_MAPPED_POINTS_PER_PATCH") != nullptr;
    const mapped::SampleInterpolation* interp = e.interp.get();
    if (!interp || !interp->active())
    {
        return cellSampled(F, e.sampleCells, interp, e.stencilCells, e.stencilFaces);
    }
    if (pointSamplers_ < 0)
    {
        std::vector<label> cells;
        std::vector<label> faces;
        pointSamplers_ = 0;
        for (UPatch& x : u_)
        {
            if (!(x.cellSampling && x.interp && x.interp->active()))
            {
                continue;
            }
            x.snapCellAt = cells.size();
            x.snapFaceAt = faces.size();
            const std::vector<label> c = x.stencilCells.host();
            cells.insert(cells.end(), c.begin(), c.end());
            if (x.stencilFaces.size() > 0)
            {
                const std::vector<label> f = x.stencilFaces.host();
                faces.insert(faces.end(), f.begin(), f.end());
            }
            ++pointSamplers_;
        }
        pointSnapCells_.copyFrom(cells);
        pointSnapFaces_.copyFrom(faces);
    }
    if (pointSamplers_ < 2 || perPatch)
    {
        return cellSampled(F, e.sampleCells, interp, e.stencilCells, e.stencilFaces);
    }
    const std::size_t nc = e.stencilCells.size();
    const std::size_t nf = e.stencilFaces.size();
    if (!pointSnapValid_)
    {
        // the pass's first point-scheme update: the snapshot is what it reads
        stencilValues(F, pointSnapCells_, pointSnapFaces_, pointSnapCv_, pointSnapFv_);
        pointSnapValid_ = true;
        const std::vector<vector> cv(pointSnapCv_.begin() + e.snapCellAt, pointSnapCv_.begin() + e.snapCellAt + nc);
        const std::vector<vector> fv(pointSnapFv_.begin() + e.snapFaceAt, pointSnapFv_.begin() + e.snapFaceAt + nf);
        return interp->values(cv, fv);
    }
    std::vector<vector> cv;
    std::vector<vector> fv;
    stencilValues(F, e.stencilCells, e.stencilFaces, cv, fv);
    const std::vector<vector> pc(pointSnapCv_.begin() + e.snapCellAt, pointSnapCv_.begin() + e.snapCellAt + nc);
    const std::vector<vector> pf(pointSnapFv_.begin() + e.snapFaceAt, pointSnapFv_.begin() + e.snapFaceAt + nf);
    return interp->values(cv, fv, &pc, &pf);
}

// CONTROLS, the fail-proofs of the rows (tests/bc_rows/rows_map.py), read where this solver makes each update:
//   BRAE_CONTROL_MAPPED_FROZEN=1                 mapped and mappedField never sampled, the file's `value` held
//   BRAE_CONTROL_MAPPED_SHIFT_ONLY=1             their setAverage always shifts, never scales
//   BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN=1       mappedFlowRate never updated
//   BRAE_CONTROL_OUTLET_MAPPED_FROZEN=1          outletMappedUniformInlet never updated
//   BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED=1   its outlets' timeDelay and stored history read and never applied
//   BRAE_CONTROL_TVMAPPED_FROZEN=1               timeVaryingMappedFixedValue never updated: the file's `value` held
//   BRAE_CONTROL_MAPPED_MIXED_FROZEN=1           the mixed pair's coefficients never updated
//   BRAE_CONTROL_MAPPED_WEIGHT_DROPPED=1         the mixed pair's weightField read and not applied (deltaCoeffs alone)
//   BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN=1     the internal-value pair's cells never written
//   BRAE_CONTROL_MAPPED_VELOCITY_FLUX_FROZEN=1   mappedVelocityFlux's velocity never sampled, the file's `value` held
//   BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET=1  mappedVelocityFlux's flux never written
// The names but the velocity-flux freeze are DeviceSimpleSolver's (device_simple_foam.cu), the same defect in each solver
void MappedPatches::updateU(
    bool atConstruction,
    DeviceFields& F,
    DeviceBuffer<scalar>& phiB,
    DeviceVectorBoundary& dbU,
    scalar time)
{
    static const bool mappedFrozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
    static const bool shiftOnly = std::getenv("BRAE_CONTROL_MAPPED_SHIFT_ONLY") != nullptr;
    static const bool flowRateFrozen = std::getenv("BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN") != nullptr;
    static const bool outletFrozen = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_FROZEN") != nullptr;
    static const bool delayIgnored = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED") != nullptr;
    static const bool tvFrozen = std::getenv("BRAE_CONTROL_TVMAPPED_FROZEN") != nullptr;
    static const bool mixedFrozen = std::getenv("BRAE_CONTROL_MAPPED_MIXED_FROZEN") != nullptr;
    static const bool unwritten = std::getenv("BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN") != nullptr;
    static const bool fluxFrozen = std::getenv("BRAE_CONTROL_MAPPED_VELOCITY_FLUX_FROZEN") != nullptr;
    static const bool phiUnset = std::getenv("BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET") != nullptr;
    static const bool weightDropped = std::getenv("BRAE_CONTROL_MAPPED_WEIGHT_DROPPED") != nullptr;
    // the solver's phi (this step's, :195) and rho_b (the step before's :288), downloaded when an update reads them
    std::vector<scalar> phi;
    std::vector<scalar> rhoB;
    bool phiChanged = false;
    auto needPhi = [&]()
    {
        if (phi.empty())
        {
            phi = phiB.host();
        }
    };
    // a pass: the point field is made again at its first point-scheme update (pointSampled)
    pointSnapValid_ = false;
    for (UPatch& e : u_)
    {
        const std::size_t n = static_cast<std::size_t>(e.count);
        if (e.kind == UPatch::Mapped)
        {
            if (mappedFrozen)
            {
                continue;
            }
            // mappedPatchFieldBase::mappedField (.C:630-694, NEARESTCELL with interpolationScheme cell): each face the
            // sampled cell's value, another scheme its value at the sample point (.C:637-683); NEARESTPATCHFACE
            // (.C:696-724) the sampled patch's values, read as the pushed type reads them below; setAverage (.C:788-802)
            std::vector<vector> v;
            if (e.cellSampling)
            {
                v = pointSampled(F, e);
            }
            else if (!atConstruction && !e.nbrLater)
            {
                v = gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells);
            }
            else
            {
                v = gatherU(F.UxB, F.UyB, F.UzB, e.nbrFaces);
            }
            if (e.stencil)
            {
                v = stencilSum(e, v);
            }
            if (e.setAverage)
            {
                mapped::setAverage(v, e.magSf, e.average, shiftOnly);
            }
            putRefValue(dbU, e.first, v, "mapped values");
            continue;
        }
        if (e.kind == UPatch::FlowRate)
        {
            if (flowRateFrozen)
            {
                continue;
            }
            // mappedFlowRateFvPatchVectorField.C:136-157 under rhoCentralFoam's mass flux: U = -phi_nbr/magSf, then
            // n*U/rho_b, rho_b this patch's (lookupPatchField(rhoName_)); the matrix's construction repeats it on the same
            // phi and rho_b
            needPhi();
            if (rhoB.empty())
            {
                rhoB = F.rhoB.host();
            }
            std::vector<vector> v(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar U = -phi[static_cast<std::size_t>(e.nbrFacesHost[i])]/e.magSf[i];
                const vector nU{e.nf[i].x*U, e.nf[i].y*U, e.nf[i].z*U};
                const scalar r = rhoB[static_cast<std::size_t>(e.first) + i];
                v[i] = vector{nU.x/r, nU.y/r, nU.z/r};
            }
            putRefValue(dbU, e.first, v, "mappedFlowRate values");
            continue;
        }
        if (e.kind == UPatch::OutletMean)
        {
            // once a time index (.C:298): :232's update is the step's
            if (atConstruction || outletFrozen)
            {
                continue;
            }
            if (outletDone_ && outletTime_ == time)
            {
                continue;
            }
            needPhi();
            // each outlet's U_b as OpenFOAM reads it at :232: the step before's evaluate where the outlet comes later,
            // its cells (zeroGradient) where it comes earlier
            std::vector<scalar> ub[3] = {F.UxB.host(), F.UyB.host(), F.UzB.host()};
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                if (e.outletLater[o])
                {
                    continue;
                }
                const std::vector<vector> c = gatherU(F.Ux, F.Uy, F.Uz, e.outletCells[o]);
                for (int k = 0; k < 3; ++k)
                {
                    for (std::size_t i = 0; i < c.size(); ++i)
                    {
                        ub[k][static_cast<std::size_t>(e.outletStart[o]) + i] = cmpt(c[i], k);
                    }
                }
            }
            const std::vector<scalar>* const u[3] = {&ub[0], &ub[1], &ub[2]};
            // ...each through its outlet's history at the step's time (mapped::outletMappedDelayed)
            vector inletFld{0, 0, 0};
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                const vector v = mapped::outletMappedValue(phi, u, e.outletStart[o], e.outletCount[o], e.outletMagSf[o],
                                                           e.outlet[o], time);
                if (delayIgnored)
                {
                    inletFld = inletFld + v;
                    continue;
                }
                inletFld = inletFld + mapped::outletMappedDelayed(outletMapHistories()[e.historyKey[o]], time,
                                                                  e.outlet[o].timeDelayAt(time), v,
                                                                  "brae rhoCentralFoam: outletMappedUniformInlet patch '"
                                                                  + e.name + "'");
            }
            // ...plus the uniformValue at t (.C:404-411)
            if (e.uniformValue)
            {
                inletFld = inletFld + e.uniformValue->value(time);
            }
            putRefValue(dbU, e.first, std::vector<vector>(n, inletFld), "outletMappedUniformInlet values");
            continue;
        }
        if (e.kind == UPatch::TimeVarying)
        {
            if (tvFrozen)
            {
                continue;
            }
            // operator==(MappedFile::value(t)) at runTime.timeOutputValue() (.C:171-190): the table interpolated at the
            // run's time, or the one mapping a single boundaryData time gives
            const std::vector<vector> v = e.tv->hasTimeTable() ? e.tv->valueAt(time) : e.tv->mappedValues();
            if (v.size() != n)
            {
                throw std::runtime_error("brae rhoCentralFoam: timeVaryingMappedFixedValue patch '" + e.name + "': its "
                                         "mapping does not cover its faces.");
            }
            putRefValue(dbU, e.first, v, "timeVaryingMappedFixedValue values");
            continue;
        }
        if (e.kind == UPatch::Mixed)
        {
            if (mixedFrozen)
            {
                continue;
            }
            // refValue the sampled patch's cells (mappedInternalField), refGrad 0, valueFraction its deltaCoeffs' weight
            // (mappedMixedFvPatchField.C:178-215, mappedMixedFieldFvPatchField.C:136-173)
            const std::vector<vector> v = e.stencil ? stencilSum(e, gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells))
                                                    : gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells);
            putRefValue(dbU, e.first, v, "mappedMixed refValue");
            // ...and with a weightField, nbrKDelta/(nbrKDelta + myKDelta), KDelta each side's deltaCoeffs times the
            // field's cells as they stand at this update. CONTROL BRAE_CONTROL_MAPPED_WEIGHT_DROPPED=1: the deltaCoeffs
            // alone, the weightField read and not applied
            if (!e.weightField.empty() && !weightDropped)
            {
                const DeviceBuffer<scalar>& w = e.weightField == "rho" ? F.rho
                                              : e.weightField == "T" ? F.T
                                              : e.weightField == "p" ? F.p
                                              : F.e;
                const std::vector<vector> wMy = gatherU(w, w, w, e.myCells);
                const std::vector<vector> wNbr = gatherU(w, w, w, e.nbrCells);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar my = e.myDelta[i]*wMy[i].x;
                    scalar nbr = 0;
                    if (!e.stencil)
                    {
                        nbr = e.nbrDelta[i]*wNbr[i].x;
                    }
                    // through a stencil: each entry's deltaCoeffs times the field's cell there, summed from zero
                    for (label q = e.stencil ? e.rowStart[i] : 0; e.stencil && q < e.rowStart[i + 1]; ++q)
                    {
                        const std::size_t a = static_cast<std::size_t>(q);
                        nbr += e.rowW[a]*(e.nbrDelta[a]*wNbr[a].x);
                    }
                    e.valueFraction[i] = nbr/(nbr + my);
                }
            }
            const std::vector<scalar> zero(n, scalar(0));
            for (int k = 0; k < 3; ++k)
            {
                putSlice(dbU.comp[k].refGrad, e.first, zero, "mappedMixed refGrad");
                putSlice(dbU.comp[k].valueFraction, e.first, e.valueFraction, "mappedMixed valueFraction");
            }
            continue;
        }
        // the internal-value pair and mappedVelocityFlux: the sampled cells (nearestCell), or the sampled patch's values
        // -- its cells where it comes earlier and :232 has just evaluated it, else its value as the last evaluate left it.
        // Under the velocity-flux freeze the velocity is held and the flux below still written
        const bool sampled = !(e.kind == UPatch::VelocityFlux && fluxFrozen);
        if (sampled)
        {
            std::vector<vector> v;
            if (e.cellSampling)
            {
                v = pointSampled(F, e);
            }
            else if (!atConstruction && !e.nbrLater)
            {
                v = gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells);
            }
            else
            {
                v = gatherU(F.UxB, F.UyB, F.UzB, e.nbrFaces);
            }
            if (e.stencil)
            {
                v = stencilSum(e, v);
            }
            if (e.setAverage)
            {
                mapped::setAverage(v, e.magSf, e.average, false);
            }
            putRefValue(dbU, e.first, v, e.kind == UPatch::VelocityFlux ? "mappedVelocityFlux values" : "mapped U values");
            if ((e.kind == UPatch::InternalValue || e.kind == UPatch::Pushed) && !unwritten)
            {
                // UIndirectList<Type>(intFld, faceCells) = nbrIntFld (mappedFixedInternalValueFvPatchField.C:181-183, the
                // sampled patch's cells) or *this (mappedFixedPushedInternalValueFvPatchField.C:108-110)
                const std::vector<vector> c = e.kind != UPatch::InternalValue ? v
                                            : (e.stencil ? stencilSum(e, gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells))
                                                         : gatherU(F.Ux, F.Uy, F.Uz, e.nbrCells));
                DeviceBuffer<scalar>* u[3] = {&F.Ux, &F.Uy, &F.Uz};
                for (int k = 0; k < 3 && !e.writeFaces.empty(); ++k)
                {
                    std::vector<scalar> w(e.writeFaces.size());
                    for (std::size_t j = 0; j < e.writeFaces.size(); ++j)
                    {
                        w[j] = cmpt(c[static_cast<std::size_t>(e.writeFaces[j])], k);
                    }
                    DeviceBuffer<scalar> wd;
                    wd.copyFrom(w);
                    const int nw = static_cast<int>(w.size());
                    scatterCellsKernel<<<(nw + kTPB - 1)/kTPB, kTPB>>>(nw, e.writeCells.data(), wd.data(), u[k]->data());
                    cudaCheck(cudaGetLastError(), "mapped internal-value write");
                }
            }
        }
        if (e.kind == UPatch::VelocityFlux && !phiUnset)
        {
            // phi.boundaryFieldRef()[patch().index()] == newPhiValues (mappedVelocityFluxFixedValueFvPatchField.C:224):
            // the sampled patch's flux, read whole before it is written
            needPhi();
            std::vector<scalar> nbrPhi(n, scalar(0));
            for (std::size_t i = 0; i < n && !e.stencil; ++i)
            {
                nbrPhi[i] = phi[static_cast<std::size_t>(e.nbrFacesHost[i])];
            }
            // through a stencil the entries' fluxes summed from zero (interpolateToSource)
            for (std::size_t i = 0; i < n && e.stencil; ++i)
            {
                for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                {
                    const std::size_t a = static_cast<std::size_t>(q);
                    nbrPhi[i] += e.rowW[a]*phi[static_cast<std::size_t>(e.nbrFacesHost[a])];
                }
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                phi[static_cast<std::size_t>(e.first) + i] = nbrPhi[i];
            }
            phiChanged = true;
        }
    }
    if (!atConstruction)
    {
        bool anyOutlet = false;
        for (const UPatch& e : u_)
        {
            anyOutlet = anyOutlet || e.kind == UPatch::OutletMean;
        }
        if (anyOutlet)
        {
            outletDone_ = true;
            outletTime_ = time;
        }
    }
    if (phiChanged)
    {
        phiB.copyFrom(phi);
    }
}

// outletMappedUniformInletHeatAdditionFvPatchField::updateCoeffs (.C:123-188, mapped::heatAdditionT): the outlet's phi
// (this step's, :195), its T_b and p_b as they stand, Cp = thermo.Cp(p_b, T_b) on its faces; the inlet's refValue.
// CONTROL BRAE_CONTROL_HEAT_ADDITION_FROZEN=1: never updated, the file's `value` held (DeviceSimpleSolver's name)
void MappedPatches::updateT(
    const DeviceFields& F,
    const DeviceBuffer<scalar>& phiB,
    DeviceBoundary& dbT,
    const GasCoeffs& gas)
{
    static const bool frozen = std::getenv("BRAE_CONTROL_HEAT_ADDITION_FROZEN") != nullptr;
    if (t_.empty() || frozen)
    {
        return;
    }
    const std::vector<scalar> tb = F.TB.host();
    const std::vector<scalar> pb = F.pB.host();
    const std::vector<scalar> phi = phiB.host();
    for (const TPatch& e : t_)
    {
        std::vector<scalar> cp(static_cast<std::size_t>(e.outletCount));
        for (label i = 0; i < e.outletCount; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(e.outletStart + i);
            cp[static_cast<std::size_t>(i)] = brae::rhoCentral::gasCp(pb[k], tb[k], gas);
        }
        const scalar T = mapped::heatAdditionT(phi, tb, e.outletStart, e.outletCount, e.outletMagSf, cp, e.Q, e.TMin,
                                               e.TMax);
        putSlice(dbT.refValue, e.first, std::vector<scalar>(static_cast<std::size_t>(e.count), T),
                 "outletMappedUniformInletHeatAddition values");
    }
}

} // namespace rhoCentral
} // namespace gpu
} // namespace brae
