#pragma once
// The P1 radiation model on the device, as rhoSimpleFoam reaches it through the `radiation` fvOption (radiation.C:76-87):
// correct() solves the G equation every solverFreq calls (radiationModel.C:227-244), and Sh() is the energy source the
// fvOption adds to the EEqn before its relaxation (radiationModel.C:247-262).
//
// The model's reading, its refusals and its constants are the host reference's (radiationP1_cpp.cuh, held to an
// instrumented OpenFOAM P1 at machine precision by tests/test_radiation_p1_cpp.cu). This class carries the same
// arithmetic on device buffers: G, its patch values, qr's patch values and the G equation never leave the device inside
// a step; the host copies are the write's.
//
// What it takes from the host model: constantAbsorptionEmission and constantScatter only (the reader refuses the
// rest), so a, e, E, sigmaEff and gammaRad are uniform and held here as scalars. G's patches: MarshakRadiation,
// MarshakRadiationFixedTemperature, fixedValue, zeroGradient and empty; anything else on G is refused by name here.
// G's solver: PCG with DIC (deviceDICPCG, whose DIC sweep is OpenFOAM's bit for bit); GAMG and the smoothSolver are
// refused by name on this path.
#include "radiationP1_cpp.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_dilu.cuh"
#include "device_pcg.cuh"
#include "foam_field_reader.cuh"
#include "thermo_types.cuh"

#include <string>
#include <vector>

namespace brae {
namespace radiation {

class DeviceP1
{
public:
    // the host model as readP1Model left it (G read and its patches evaluated, qr read if present), G's file as read (the
    // patch types), the mesh
    DeviceP1(
        const P1Model& host,
        const FieldData<scalar>& Gfd,
        const PrimitiveMesh& m,
        const std::vector<FvPatch>& patches,
        const DeviceMesh& dm);

    // radiationModel::correct (radiationModel.C:227-244): calculate() on the first call and whenever timeIndex is a
    // multiple of solverFreq. T is thermo's T in the cells, Tb its patch values as this EEqn's assembly evaluated them,
    // flat over the uncoupled patches (DeviceMesh's boundary order). True when it solved.
    bool correct(
        long timeIndex,
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& T,
        const DeviceBuffer<scalar>& Tb);

    // P1::calculate (P1.C:207-247)
    void calculate(
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& T,
        const DeviceBuffer<scalar>& Tb);

    // EEqn == fvOptions(rho, he): the EEqn takes -Sh, diag -= Sh's diagonal and source -= Sh's source, where Sh =
    // Ru - fvm::Sp(4 Rp T^3/Cpv, he) - Rp T^3 (T - 4 he/Cpv) (radiationModel.C:247-262) on he as the solve starts and
    // Cpv = thermo.Cpv() in the cells (p, T)
    void subtractSh(
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& T,
        const DeviceBuffer<scalar>& he,
        const DeviceBuffer<scalar>& p,
        const ThermoCoeffs& thermo,
        DeviceBuffer<scalar>& diag,
        DeviceBuffer<scalar>& source) const;

    // the write's copies (P1.C: G and qr AUTO_WRITE, a_ AUTO_WRITE)
    std::vector<scalar> GCells() const;
    std::vector<scalar> GPatchValues() const;
    std::vector<scalar> qrPatchValues() const;
    // ...and qr's patch values on the device, which the thermal conditions naming qr read at their update
    const DeviceBuffer<scalar>& qrPatchDevice() const
    {
        return qrB_;
    }
    const std::vector<scalar>& qrCells() const
    {
        return qrCells_;
    }
    // a_ as the last calculate() left it (zero before the first, P1.C:81-93)
    scalar a() const
    {
        return aNow_;
    }
    const DeviceSolverPerf& performance() const
    {
        return perf_;
    }
    int solverFreq() const
    {
        return solverFreq_;
    }

    // the kinds of G's patch faces
    enum FaceKind
    {
        faceSkip = 0,
        faceZeroGradient = 1,
        faceFixedValue = 2,
        faceMarshak = 3,
        faceMarshakFixedTemperature = 4
    };

private:
    int nC_ = 0;
    int nIf_ = 0;
    int nB_ = 0;
    int solverFreq_ = 1;
    bool firstIter_ = true;
    // the model's uniform constants (constantAbsorptionEmission, constantScatter)
    scalar aValue_ = 0;
    scalar eValue_ = 0;
    scalar EValue_ = 0;
    scalar sigmaEff_ = 0;
    scalar gamma_ = 0;
    scalar sigma_ = 0;
    scalar aNow_ = 0;
    bool calculated_ = false;
    P1Numerics numerics_;
    // per boundary face (DeviceMesh's order): kind, patch deltaCoeffs, Ep of the patch's emissivity, Trad, the fixedValue
    DeviceBuffer<label> kind_;
    DeviceBuffer<scalar> dcB_;
    DeviceBuffer<scalar> Ep_;
    DeviceBuffer<scalar> Trad_;
    DeviceBuffer<scalar> refValue_;
    DeviceBuffer<scalar> valueFraction_;
    DeviceBuffer<scalar> Gb_;
    DeviceBuffer<scalar> qrB_;
    DeviceBuffer<scalar> zeroB_;
    // the cells
    DeviceBuffer<scalar> G_;
    std::vector<scalar> qrCells_;
    // the G equation
    DeviceBuffer<scalar> diag_;
    DeviceBuffer<scalar> upper_;
    DeviceBuffer<scalar> source_;
    DeviceBuffer<scalar> gx_;
    DeviceBuffer<scalar> gy_;
    DeviceBuffer<scalar> gz_;
    DeviceBuffer<scalar> corrFlux_;
    DeviceBuffer<scalar> corrDiv_;
    DeviceDilu dic_;
    DeviceSolverPerf perf_;
};

} // namespace radiation
} // namespace brae
