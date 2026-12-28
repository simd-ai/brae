#pragma once
// Device MRF, built from the VALIDATED cpu::MRF::Zone rather than from a second face classification.
//
// provenance:
//   openfoam: src/finiteVolume/cfdTools/general/MRF/MRFZone.C (setMRFFaces, makeRelativeRhoFlux)
//   brae:     src/finiteVolume/cfdTools/general/MRF/device_MRF.cu
//   tests:    tests/mrf_cuda_vs_openfoam.sh
//
// WHY NOT THE SHIPPED src/finiteVolume/cfdTools/MRF/device_mrf.cuh: it classifies internal faces as those
// with BOTH cells in the zone (OpenFOAM uses EITHER) and applies the same subtraction to every in-zone
// boundary face. OpenFOAM instead ZEROES the included faces -- the ones that move with the frame -- and
// subtracts only on the excluded ones. On mixerVessel2D the included faces carry a frame flux up to
// 1.28e-04, so the two are not the same arithmetic and the difference is measurable.
//
// Omega is constant and the geometry does not move, so the per-face frame flux is PRECOMPUTED rather than
// formed per call -- which the host does not do, and which is why an ADAPTIVE case has to rebuild these
// zones at every topology change and not merely re-point them at a renumbered cell list: frameFluxInt and
// frameFluxBnd are Omega x (Cf - origin) dotted with Sf, and a refined face has a new centre and a quarter
// of the area. interFoam's device driver re-runs buildDeviceMRFZone in its change branch for exactly that
// (inter_driver_device.cu, buildMrf). "Precomputed once" was true of this file until then.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "MRF_cpp.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"

#include <vector>

namespace brae {

struct DeviceMRFZone
{
    vector Omega{0, 0, 0};
    DeviceBuffer<label>  zoneCell;       // 1 in the zone, 0 outside (Coriolis)
    DeviceBuffer<scalar> frameFluxInt;   // (Omega x (Cf - origin)) & Sf, 0 off the zone's internal faces
    DeviceBuffer<scalar> frameFluxBnd;   // the same, on EXCLUDED boundary faces only
    DeviceBuffer<label>  zeroBnd;        // 1 on INCLUDED boundary faces: OF sets these to zero outright
    // MRFZone::zero's face set (MRFZoneTemplates.C:213-247), which is NOT the makeRelative one: it zeroes
    // the zone's internal faces and BOTH its included and excluded boundary faces.
    DeviceBuffer<label>  filterInt;
    DeviceBuffer<label>  filterBnd;
    bool active = false;
};

// skipCoupled: the boundary arrays leave out the coupled interface patches, for a driver whose boundary flux holds only
// the other patches (buildDeviceMesh's layout); its caller refuses a zone with faces on those patches
DeviceMRFZone buildDeviceMRFZone(
    const cpu::MRF::Zone&       z,
    const PrimitiveMesh&        m,
    const FvGeometry&           g,
    const std::vector<FvPatch>& patches,
    bool                        skipCoupled = false);

// MRFZoneList::DDt as UEqn.H adds it: src[c] -= V[c]*(Omega x U)_kk on the zone cells, per component.
void deviceMrfCoriolisZone(
    const std::vector<DeviceMRFZone>& zones,
    const DeviceBuffer<scalar>&       V,
    const DeviceBuffer<scalar>&       Ux,
    const DeviceBuffer<scalar>&       Uy,
    const DeviceBuffer<scalar>&       Uz,
    int                               cmpt,
    DeviceBuffer<scalar>&             src);

// MRFZoneList::zeroFilter(phi) -> MRFZone::zero (MRFZoneTemplates.C:213-247): the flux is set to Zero on
// the zone's internal faces and on its included AND excluded boundary faces.
void deviceMrfZeroFilter(
    const std::vector<DeviceMRFZone>& zones,
    DeviceBuffer<scalar>&             phiInt,
    DeviceBuffer<scalar>&             phiBnd);

// MRFZoneList::makeRelative(phi): subtract the frame flux on internal and excluded faces, ZERO the
// included ones.
void deviceMrfMakeRelative(
    const std::vector<DeviceMRFZone>& zones,
    DeviceBuffer<scalar>&             phiInt,
    DeviceBuffer<scalar>&             phiBnd);

} // namespace brae
