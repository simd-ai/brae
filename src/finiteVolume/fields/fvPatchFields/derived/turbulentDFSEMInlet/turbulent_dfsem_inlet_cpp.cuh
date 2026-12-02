#pragma once
// turbulentDFSEMInlet: the divergence-free synthetic-eddy inlet, host only.
//
// provenance:
//   openfoam: src/finiteVolume/fields/fvPatchFields/derived/turbulentDFSEMInlet/
//                 turbulentDFSEMInletFvPatchVectorField.C (initialisePatch, initialiseEddyBox, setNewPosition,
//                 initialiseEddies, convectEddies, uPrimeEddy, updateCoeffs, checkStresses)
//                 eddy/eddy.C (setScales, the constructor, uPrime), eddy/eddyI.H (epsi, epsilon, position, volume, move)
//             src/OpenFOAM/primitives/random/Random/Random.C (position<scalar>, position<label>),
//                 RandomTemplates.C (shuffle)
//             src/OpenFOAM/primitives/Barycentric2D/barycentric2D/barycentric2D.C (barycentric2D01)
//             src/OpenFOAM/meshes/primitiveShapes/triangle/triangleI.H (areaNormal, barycentricToPoint)
//   brae:     of_random.cuh, symm_tensor_eigen.cuh, face_area_weight_ami_cpp.cuh (faceTriangles: face::triangles)
//   tests:    tests/pimple_dfsem_inlet_vs_openfoam.sh
//
// The patch's Random is seeded with Random's default seed, 123456 (turbulentDFSEMInletFvPatchVectorField.C:680), so the
// eddies OpenFOAM draws are the same every run, and brae drawing in the same order gives the same inlet. The eddies are not
// written: a restart seeds them afresh from the same seed. Gamma2, the order in which an eddy tries its shape ratios, is a
// static list (eddy.C:34-35) that every eddy of every DFSEM patch shuffles in turn; brae keeps it process-wide as well.
// Serial only (the Pstream branches are the serial ones); a scalar field, a moving patch and writeEddies are refused.
#include "cf_types.cuh"
#include "face_area_weight_ami_cpp.cuh"
#include "of_random.cuh"
#include <array>
#include <vector>

namespace brae {
namespace cpu {
namespace dfsem {

// the dictionary's entries (turbulentDFSEMInletFvPatchVectorField.C:666-678), their defaults OpenFOAM's
struct Spec
{
    scalar delta = 0;
    scalar d = 1;
    scalar kappa = 0.41;
    scalar Uref = 1;
    scalar Lref = 1;
    scalar scale = 1;
    scalar m = 0.5;
    label nCellPerEddy = 5;
};

struct PatchData
{
    ami::Patch faces;                // the patch's faces on the mesh points
    std::vector<vector> nf;
    std::vector<vector> Sf;
    std::vector<scalar> magSf;
    std::vector<vector> Cf;
    std::vector<scalar> deltaCoeffs;
};

// a tensor in OpenFOAM's component order
struct T9
{
    scalar xx, xy, xz, yx, yy, yz, zx, zy, zz;
};

class Eddy
{
public:
    Eddy() = default;
    // eddy::eddy(patchFaceI, position0, x, sigmaX, R, rndGen) (eddy.C:123-170)
    Eddy(
        label patchFaceI,
        const vector& position0,
        scalar x,
        scalar sigmaX,
        const symmTensor& R,
        OFRandom& rnd);

    label patchFaceI() const
    {
        return patchFaceI_;
    }
    scalar x() const
    {
        return x_;
    }
    // pi*4.0/3.0*cmptProduct(sigma) (eddyI.H)
    scalar volume() const;
    void move(scalar dx)
    {
        x_ += dx;
    }
    // eddy::uPrime (eddy.C:189-203)
    vector uPrime(
        const vector& xp,
        const vector& n) const;

private:
    bool setScales(
        scalar sigmaX,
        label gamma2,
        const vector& e,
        const vector& lambda,
        vector& sigma,
        vector& alpha) const;

    label patchFaceI_ = -1;
    vector position0_{0, 0, 0};
    scalar x_ = 0;
    vector sigma_{0, 0, 0};
    vector alpha_{0, 0, 0};
    T9 Rpg_{1, 0, 0, 0, 1, 0, 0, 0, 1};
    scalar c1_ = -1;
    int dir1_ = 0;
};

class Generator
{
public:
    Generator(
        const Spec& spec,
        std::vector<vector> U,
        std::vector<symmTensor> R,
        std::vector<scalar> L);

    bool initialised() const
    {
        return initialised_;
    }
    // initialisePatch, initialiseEddyBox, initialiseEddies (updateCoeffs' first call)
    void initialise(const PatchData& p);
    // updateCoeffs' new-time-index branch (turbulentDFSEMInletFvPatchVectorField.C:880-950)
    std::vector<vector> values(scalar deltaT);
    label nEddy() const
    {
        return nEddy_;
    }

private:
    // setNewPosition(global): the triangle and a point in it, or -1
    label setNewPosition(
        bool global,
        vector& point);
    void initialiseEddies();
    void convectEddies(
        const vector& UBulk,
        scalar deltaT);

    Spec spec_;
    std::vector<vector> U_;
    std::vector<symmTensor> R_;      // divided by sqr(Uref)
    std::vector<scalar> L_;          // divided by Lref
    OFRandom rnd_;
    // the patch
    const std::vector<vector>* points_ = nullptr;
    std::vector<std::array<label, 4>> triFace_;   // the three points and the patch face
    std::vector<scalar> triCumulativeMagSf_;
    scalar patchArea_ = 0;
    vector patchNormal_{0, 0, 0};
    std::vector<vector> Sf_;
    std::vector<scalar> magSf_;
    std::vector<vector> Cf_;
    // the eddy box
    std::vector<scalar> sigmax_;
    scalar maxSigmaX_ = 0;
    scalar v0_ = 0;
    std::vector<Eddy> eddies_;
    label nEddy_ = 0;
    bool initialised_ = false;
};

// checkStresses (symmTensorField) for the DFSEM entry: OpenFOAM's warnings
void checkStresses(const std::vector<symmTensor>& R);

} // namespace dfsem
} // namespace cpu
} // namespace brae
