#pragma once
// The synthetic-turbulence inlets on a HOST velocity field, drawn once a time index: for the drivers that keep U's patch
// values on the host and hand them to the device at every update of U (interFoam's two loops, rhoCentralFoam's step).
// DeviceSimpleSolver::updateDfmInlets is the same glue for pimpleFoam's, simpleFoam's and rhoSimpleFoam's device paths.
//
// provenance:
//   openfoam: turbulentDigitalFilterInletFvPatchField.C:376-403 (updateCoeffs: the first call initialises the box and its
//                 AMI with the step's deltaT, IntegralScaleBox.C:617-655; each new time index draws the step's value)
//             turbulentDFSEMInletFvPatchVectorField.C:873-984 (updateCoeffs: curTimeIndex_ -1 seeds the eddies, each new time
//                 index convects them by deltaT and sums their fluctuations)
//             turbulentInletFvPatchField.C:149-189 (updateCoeffs: once a time index, the value it holds blended towards the
//                 reference plus a random fluctuation)
//   brae:     the three generators (cpu::dfm::Generator, cpu::dfsem::Generator, cpu::turbulentInlet::State), built by the
//             shared factory (fv_patch_field.cuh) with the patch field that carries them
//
// OpenFOAM's guard is curTimeIndex_ against db().time().timeIndex(): a patch draws at the first updateCoeffs of a new index
// and at no other. The draw becomes the patch's STORED value (setStoredValues), which every later evaluate re-assigns: set
// as the value only, the next evaluate put the file's back -- MEASURED on bc row interFoam/turbulentInlet (Arrhenius
// 6784319), the written inlet 5.4e-02 from OpenFOAM, exactly the frozen form's distance. The caller says the index and deltaT of the step whose updateCoeffs this is, at the point OpenFOAM's
// first runs in that step (U's momentum assembly in interFoam, U.correctBoundaryConditions() after the rhoU solve in
// rhoCentralFoam); every later call of the same index leaves the patch as it is.
#include "fv_patch_field.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "primitive_mesh.cuh"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class TurbulentInletDraws
{
public:
    TurbulentInletDraws() = default;

    // U's patches of the three types, each with the geometry its generator's first draw initialises from, as
    // DeviceSimpleSolver's constructor collects it (the patch's faces on the mesh points, the points they use once each,
    // normals, areas, face centres, deltaCoeffs)
    TurbulentInletDraws(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U)
    {
        for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
        {
            const fvPatchField<vector>* b = U.boundary[pi].get();
            Entry e;
            e.pi = pi;
            if (const auto* dfm = dynamic_cast<const TurbulentDigitalFilterInletPatchField*>(b))
            {
                e.dfm = dfm->generator();
                std::vector<char> used(m.points().size(), 0);
                e.dfmData.faces.points = &m.points();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const label f = fvp[pi].start + i;
                    std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                    for (label k = 0; k < m.faceSize(f); ++k)
                    {
                        const label pt = m.faceVert(f, k);
                        face[static_cast<std::size_t>(k)] = pt;
                        if (!used[static_cast<std::size_t>(pt)])
                        {
                            used[static_cast<std::size_t>(pt)] = 1;
                            e.dfmData.points.push_back(m.points()[static_cast<std::size_t>(pt)]);
                        }
                    }
                    e.dfmData.faces.faces.push_back(std::move(face));
                    e.dfmData.nf.push_back(fvp[pi].nf[i]);
                    e.dfmData.Sf.push_back(g.Sf()[f]);
                    e.dfmData.magSf.push_back(g.magSf()[f]);
                }
            }
            else if (const auto* dfsem = dynamic_cast<const TurbulentDFSEMInletPatchField*>(b))
            {
                e.dfsem = dfsem->generator();
                e.dfsemData.faces.points = &m.points();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const label f = fvp[pi].start + i;
                    std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                    for (label k = 0; k < m.faceSize(f); ++k)
                    {
                        face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
                    }
                    e.dfsemData.faces.faces.push_back(std::move(face));
                    e.dfsemData.nf.push_back(fvp[pi].nf[i]);
                    e.dfsemData.Sf.push_back(g.Sf()[f]);
                    e.dfsemData.magSf.push_back(g.magSf()[f]);
                    e.dfsemData.Cf.push_back(fvp[pi].Cf[i]);
                    e.dfsemData.deltaCoeffs.push_back(fvp[pi].deltaCoeffs[i]);
                }
            }
            else if (const auto* ti = dynamic_cast<const TurbulentFluctuationInletPatchField*>(b))
            {
                e.turbInlet = ti->state();
            }
            else
            {
                continue;
            }
            entries_.push_back(std::move(e));
        }
    }

    bool empty() const
    {
        return entries_.empty();
    }

    // whether patch pi is one of them
    bool draws(std::size_t pi) const
    {
        for (const Entry& e : entries_)
        {
            if (e.pi == pi)
            {
                return true;
            }
        }
        return false;
    }

    // the patch names, for a driver's refusal
    std::string names(const std::vector<FvPatch>& fvp) const
    {
        std::string out;
        for (const Entry& e : entries_)
        {
            out += (out.empty() ? "" : ", ") + fvp[e.pi].name;
        }
        return out;
    }

    // updateCoeffs at `timeIndex`: each patch that has not drawn for it draws now and takes the value. deltaT is the step's
    // (the digital filter's first draw sizes its time kernels by it, DFSEM convects its eddies by it); adjustTimeStep says
    // whether FSM's coefficients follow deltaT (IntegralScaleBox.C:466-473)
    void update(
        GeometricField<vector>& U,
        long timeIndex,
        scalar deltaT,
        bool adjustTimeStep)
    {
        for (Entry& e : entries_)
        {
            fvPatchField<vector>& b = *U.boundary[e.pi];
            if (e.turbInlet)
            {
                // the value the patch holds -- the last step's, on the first the file's -- blended in place
                std::vector<vector> v = b.value();
                if (e.turbInlet->update(timeIndex, v))
                {
                    b.setStoredValues(std::move(v));
                }
                continue;
            }
            if (e.lastIndex == timeIndex)
            {
                continue;
            }
            if (e.dfm)
            {
                if (!e.dfm->initialised())
                {
                    e.dfm->initialise(e.dfmData, deltaT);
                }
                b.setStoredValues(e.dfm->values(deltaT, adjustTimeStep));
            }
            else
            {
                if (!e.dfsem->initialised())
                {
                    e.dfsem->initialise(e.dfsemData);
                }
                b.setStoredValues(e.dfsem->values(deltaT));
            }
            e.lastIndex = timeIndex;
        }
    }

private:
    struct Entry
    {
        std::size_t pi = 0;
        std::shared_ptr<cpu::dfm::Generator> dfm;
        cpu::dfm::PatchData dfmData;
        std::shared_ptr<cpu::dfsem::Generator> dfsem;
        cpu::dfsem::PatchData dfsemData;
        std::shared_ptr<cpu::turbulentInlet::State> turbInlet;
        long lastIndex = -1;
    };
    std::vector<Entry> entries_;
};

} // namespace brae
