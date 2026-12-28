#pragma once
// cf rotorDiskSource (Froude blade-element momentum), scoped to OF's common path: geometryMode specified, fixedTrim
// (theta0), no coning (Rcone = I), lookup profileModels + a bladeModel table, inletFlowType local|fixed|surfaceNormal.
// Per disk cell each iteration (OF rotorDiskSource::calculate): in the cylindrical frame (e1 radial, e2 azimuthal,
// e3 axis) Uc=(e1.U, e2.U, e3.U); Uc.x=0; Uc.y = r*omega - Uc.y; alphaEff = (theta0+twist) - atan2(-Uc.z, Uc.y);
// (Cd,Cl) from the profiles of the two blade sections bracketing r, weighted as the twist (rotorDiskSourceTemplates.C:
// 124-137); f = 0.5*|Uc|^2*chord*nBlades*area/r/(2pi); localForce=(0,-f*Cd, tip*f*Cl);
// force = transform(Rcyl, localForce) = -f*Cd*e2 + tip*f*Cl*e3; eqn -= force -> cf relaxSrc -= force.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include <vector>

namespace brae {

struct DeviceRotorDisk {
    bool   active = false;
    int    n = 0;                         // number of disk cells
    vector axis{0,1,0};                   // e3 (rotation axis, unit)
    scalar omega = 0, nBlades = 0, tipEffect = 1, rMax = 0, theta0 = 0;   // theta0 [rad] (collective)
    bool   localInflow = true; vector inletVel{0,0,0};   // inletFlowType local (use U[cell]) | fixed (inletVel)
    DeviceBuffer<label>  cells;           // disk cells (global indices)
    DeviceBuffer<scalar> e2x, e2y, e2z;   // azimuthal unit vector per cell
    DeviceBuffer<scalar> radius, area, twist, chord;   // per cell (twist [rad])
    // the lookup profiles, one table after another: alpha[rad] (sorted ascending), Cd, Cl; profStart[k] where profile k
    // starts, profStart[nProfiles] the end
    DeviceBuffer<scalar> pAlpha, pCd, pCl; int nProf = 0;
    DeviceBuffer<int>    profStart;
    // per disk cell: the profiles of the blade sections bracketing its radius and the weight of the second
    // (bladeModel::interpolate, bladeModel.C:177-191: i1, i2, invDr; profileID, profileModelList.C:79-111)
    DeviceBuffer<int>    prof1, prof2;
    DeviceBuffer<scalar> profW;
};

// Build the device rotor from the dict params + the host mesh geometry (cell centres + face areas for the disk area).
struct RotorDiskParams {                  // filled by readFvOptions
    bool   active = false;
    vector origin{0,0,0}, axis{0,1,0}, refDir{0,0,1};
    scalar omega = 0, tipEffect = 1, theta0 = 0; int nBlades = 0;
    bool   localInflow = true; vector inletVel{0,0,0};
    std::vector<label>  cells;
    std::vector<scalar> bladeR, bladeTwist, bladeChord;   // blade table (radius / twist[rad] / chord), sorted by radius
    std::vector<scalar> pAlpha, pCd, pCl;                 // the profile tables (alpha[rad] / Cd / Cl), each sorted by alpha
    std::vector<int>    profStart;                        // where each profile's table starts, then the end; empty: one
    std::vector<int>    bladeProfile;                     // each blade section's profile; empty: the first for every one
};

// OF bladeModel::interpolateWeights (bladeModel.C:43-82): the sections bracketing r and the second's weight
inline void rotorBladeWeights(scalar r, const std::vector<scalar>& R, int& i1, int& i2, scalar& w)
{
    const int m = static_cast<int>(R.size());
    i2 = 0;
    w = 0;
    if (m <= 1)
    {
        i1 = i2;
        return;
    }
    while (i2 < m && R[i2] < r) ++i2;
    if (i2 == 0)
    {
        i1 = i2;
    }
    else if (i2 == m)
    {
        i2 = m - 1;
        i1 = i2;
    }
    else
    {
        i1 = i2 - 1;
        w = (r - R[i1]) / (R[i2] - R[i1]);
    }
}

// the profile of blade section k: bladeProfile's, else the first
inline int rotorSectionProfile(const RotorDiskParams& p, int k)
{
    return k >= 0 && k < static_cast<int>(p.bladeProfile.size()) ? p.bladeProfile[k] : 0;
}

// profStart, a single table when the reader gave none
inline std::vector<int> rotorProfileStarts(const RotorDiskParams& p)
{
    return p.profStart.empty() ? std::vector<int>{0, static_cast<int>(p.pAlpha.size())} : p.profStart;
}

// cellC = cell centres, Sf = face area vectors, owner/neighbour = internal face addressing (for the disk area).
DeviceRotorDisk buildDeviceRotorDisk(const RotorDiskParams& p, const std::vector<vector>& cellC,
                                     const std::vector<vector>& Sf, const std::vector<label>& owner,
                                     const std::vector<label>& neighbour, label nInternalFaces);

// Compute the per-cell rotor body force (3 component buffers, 0 outside the disk) from the current U; the solver then
// does relaxSrc[comp] -= force[comp] (OF eqn -= force). nCells = full field size.
void deviceRotorForce(const DeviceRotorDisk& rd, int nCells,
                      const DeviceBuffer<scalar>& Ux, const DeviceBuffer<scalar>& Uy, const DeviceBuffer<scalar>& Uz,
                      DeviceBuffer<scalar>& fx, DeviceBuffer<scalar>& fy, DeviceBuffer<scalar>& fz);

} // namespace brae
