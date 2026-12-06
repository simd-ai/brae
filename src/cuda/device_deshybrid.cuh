#pragma once
// DEShybrid: the per-face blend of a low-dissipation and an upwind-biased convection scheme.
// See deshybrid_coeffs.cuh for the sensor OF defines and how it reduces to a deferred correction here.
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "deshybrid_coeffs.cuh"

namespace brae {

// sigma per CELL from the DES sensor. gradU is the OF-convention 9-component tensor (gradU[q*nC + c],
// q = 3i + j); the filter width is cbrt(V) (cubeRootVol), so the CELL VOLUMES come in directly.
void deviceDesHybridSigma(int nC, const DeviceBuffer<scalar>& gradU, const DeviceBuffer<scalar>& V,
                          const DeviceBuffer<scalar>& nut, scalar nu, const DesHybridCoeffs& co,
                          DeviceBuffer<scalar>& sigma, const DeviceBuffer<scalar>* delta = nullptr);

// DEShybrid's weights() on the internal faces, (1 - bf)*linear.weights() + bf*linearUpwind.weights() with
// bf = fvc::interpolate(sigma) and linearUpwind's weights upwind's, pos0(phi) (DEShybrid.H weights()): the
// implicit half of the blend, for deviceDivWeightedCoeffs.
void deviceDesHybridWeights(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& sigma,
    DeviceBuffer<scalar>& weights);

// The same on a coupled interface's faces, from bf there (fvc::interpolate(sigma) across the pair), the interface's
// own linear weights and its flux: (1 - bf)*w + bf*pos0(phi).
void deviceDesHybridInterfaceWeights(
    const DeviceBuffer<scalar>& bf,
    const DeviceBuffer<scalar>& w,
    const DeviceBuffer<scalar>& phi,
    DeviceBuffer<scalar>& weights);

// The explicit correction for one component on the internal faces, corr = div(phi * correction()), bf =
// interpolate(sigma). linearInMatrix (OpenFOAM's form, DEShybrid.H correction()): correction() = bf*luCorr, the
// linear half being in the matrix's weights (deviceDesHybridWeights). Otherwise the whole blend against an upwind
// matrix, (1-bf)*linCorr + bf*luCorr. gx/gy/gz are the gradient linearUpwind names, `field` the component solved for.
void deviceDesHybridCorr(
    const DeviceMesh& dm,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& sigma,
    const DeviceBuffer<scalar>& field,
    const DeviceBuffer<scalar>& gx,
    const DeviceBuffer<scalar>& gy,
    const DeviceBuffer<scalar>& gz,
    DeviceBuffer<scalar>& corr,
    bool linearInMatrix);

} // namespace brae
