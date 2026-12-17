// NVRTC device-coded-BC core: compile a per-face snippet at runtime (nvrtc -> PTX -> driver-API load) and launch it on
// the GPU, verifying the exposed per-face API (position fx/fy/fz, time t, adjacent-cell U cx/cy/cz) and the offset
// indexing produce exactly the host-computed values. Proves the coded BC is fully device-resident (no host round-trip).
#include "device_coded_bc.cuh"
#include "device_buffer.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace brae;

int main()
{
    int fails = 0;
    auto chk = [&](const char* nm, double got, double exp, double tol) {
        const bool ok = std::fabs(got - exp) <= tol*std::fmax(1.0, std::fabs(exp));
        if (!ok) ++fails;
        std::printf("  %-40s got %.10g  exp %.10g  %s\n", nm, got, exp, ok ? "OK" : "FAIL");
    };
    auto flag = [&](const char* nm, bool ok) { if (!ok) ++fails; std::printf("  %-40s %s\n", nm, ok ? "OK" : "FAIL"); };

    const int nb = 6;   // boundary faces; faceCell = identity so the adjacent-cell U is indexed by face
    std::vector<scalar> cfx = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5};
    std::vector<scalar> cfy = {0.01, -0.02, 0.03, -0.04, 0.05, -0.06};
    std::vector<scalar> cfz(nb, 0.7);
    std::vector<scalar> ux(nb, 1.0);
    std::vector<scalar> uy = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    std::vector<scalar> uz(nb, 0.0);
    std::vector<label>  fc(nb); for (int i = 0; i < nb; ++i) fc[i] = i;

    DeviceBuffer<scalar> CfX, CfY, CfZ, Ux, Uy, Uz, refX, refY, refZ;
    DeviceBuffer<label>  faceCell;
    CfX.copyFrom(cfx); CfY.copyFrom(cfy); CfZ.copyFrom(cfz);
    Ux.copyFrom(ux); Uy.copyFrom(uy); Uz.copyFrom(uz);
    faceCell.copyFrom(fc);
    const scalar SENT = -999.0;
    refX.copyFrom(std::vector<scalar>(nb, SENT));
    refY.copyFrom(std::vector<scalar>(nb, SENT));
    refZ.copyFrom(std::vector<scalar>(nb, SENT));

    // A snippet exercising position (fx), time (t), and the adjacent-cell U (cy): out = (2*fx + t, cy, fz).
    std::printf("NVRTC compile of a per-face coded-BC snippet:\n");
    CodedBcKernel k;
    try { k = compileCodedVectorBc("unit", "out = make3(2.0*fx + t, cy, fz);"); }
    catch (const std::exception& e) { std::printf("  compile threw: %s\n", e.what()); return 1; }
    flag("compiled + module loaded (k.valid())", k.valid());

    const scalar t = 3.0;
    launchCodedVectorBc(k, 0, nb, t, 1.0, CfX, CfY, CfZ, Ux, Uy, Uz, faceCell, refX, refY, refZ);
    cudaDeviceSynchronize();
    auto rx = refX.host(), ry = refY.host(), rz = refZ.host();
    std::printf("device kernel output vs host formula (all %d faces, offset 0):\n", nb);
    for (int i = 0; i < nb; ++i) {
        char nm[40];
        std::snprintf(nm, sizeof nm, "face %d refX = 2*fx+t", i); chk(nm, rx[i], 2.0*cfx[i] + t, 1e-12);
        std::snprintf(nm, sizeof nm, "face %d refY = cy (adj U_y)", i); chk(nm, ry[i], uy[i], 1e-12);
        std::snprintf(nm, sizeof nm, "face %d refZ = fz", i); chk(nm, rz[i], cfz[i], 1e-12);
    }

    // offset indexing: launch over [2, 2+3) -> writes only faces 2,3,4; faces 0,1,5 keep the sentinel.
    refX.copyFrom(std::vector<scalar>(nb, SENT));
    launchCodedVectorBc(k, 2, 3, t, 1.0, CfX, CfY, CfZ, Ux, Uy, Uz, faceCell, refX, refY, refZ);
    cudaDeviceSynchronize();
    rx = refX.host();
    std::printf("offset/range indexing (launch [2,5), rest stays sentinel):\n");
    chk("face 2 written", rx[2], 2.0*cfx[2] + t, 1e-12);
    chk("face 4 written", rx[4], 2.0*cfx[4] + t, 1e-12);
    chk("face 0 untouched (sentinel)", rx[0], SENT, 1e-12);
    chk("face 5 untouched (sentinel)", rx[5], SENT, 1e-12);

    // OpenFOAM's API on the same kernel: this->db().time() (value and deltaTValue), this->patch().Cf(), operator==, and
    // a face whose snippet assigns nothing keeps its stored value (codedFixedValueFvPatchField.C:278-296: the redirected
    // field keeps its value between updates)
    std::printf("OpenFOAM API, codedFixedValue (time, deltaT, Cf, operator==, the stored value kept):\n");
    CodedBcKernel kof = compileCodedVectorBc("unitOf",
        "const scalar tt = this->db().time().value();\n"
        "const scalar dt = this->db().time().deltaTValue();\n"
        "if (this->patch().Cf().x > 0.25) { operator==(vector(tt, dt, this->patch().Cf().y)); }\n");
    refX.copyFrom(std::vector<scalar>(nb, SENT));
    refY.copyFrom(std::vector<scalar>(nb, SENT));
    refZ.copyFrom(std::vector<scalar>(nb, SENT));
    launchCodedVectorBc(kof, 0, nb, 2.5, 0.125, CfX, CfY, CfZ, Ux, Uy, Uz, faceCell, refX, refY, refZ);
    cudaDeviceSynchronize();
    rx = refX.host();
    ry = refY.host();
    rz = refZ.host();
    chk("face 4 value().x = time().value()", rx[4], 2.5, 1e-15);
    chk("face 4 value().y = time().deltaTValue()", ry[4], 0.125, 1e-15);
    chk("face 4 value().z = Cf().y", rz[4], cfy[4], 1e-15);
    chk("face 1 unassigned: stored x kept", rx[1], SENT, 1e-15);
    chk("face 1 unassigned: stored z kept", rz[1], SENT, 1e-15);

    // codedMixed in OpenFOAM's API: refValue(), refGrad(), valueFraction() and Zero, each face starting from its
    // stored three (codedMixedFvPatchField.C:221-290); a snippet setting refValue alone keeps the stored refGrad and
    // valueFraction
    std::printf("OpenFOAM API, codedMixed (refValue, refGrad, valueFraction, Zero, the stored state kept):\n");
    CodedBcKernel km = compileCodedMixedVectorBc("unitMixed",
        "const vector axis(0, 0, 1);\n"
        "this->refValue() = 2.0*this->patch().Cf() ^ axis;\n"
        "if (this->patch().Cf().x > 0.25) { this->refGrad() = Zero; this->valueFraction() = 0.25; }\n");
    DeviceBuffer<scalar> gX, gY, gZ, vX, vY, vZ;
    gX.copyFrom(std::vector<scalar>(nb, 7.0));
    gY.copyFrom(std::vector<scalar>(nb, 8.0));
    gZ.copyFrom(std::vector<scalar>(nb, 9.0));
    vX.copyFrom(std::vector<scalar>(nb, 0.6));
    vY.copyFrom(std::vector<scalar>(nb, 0.6));
    vZ.copyFrom(std::vector<scalar>(nb, 0.6));
    launchCodedMixedVectorBc(km, 0, nb, 0.0, 1.0, CfX, CfY, CfZ, Ux, Uy, Uz, faceCell, refX, refY, refZ, gX, gY, gZ, vX, vY,
                             vZ);
    cudaDeviceSynchronize();
    rx = refX.host();
    ry = refY.host();
    auto hgx = gX.host();
    auto hgz = gZ.host();
    auto hvx = vX.host();
    auto hvz = vZ.host();
    chk("face 2 refValue.x = 2*Cf.y", rx[2], 2.0 * cfy[2], 1e-15);
    chk("face 2 refValue.y = -2*Cf.x", ry[2], -2.0 * cfx[2], 1e-15);
    chk("face 4 refGrad.x = Zero", hgx[4], 0.0, 1e-15);
    chk("face 4 refGrad.z = Zero", hgz[4], 0.0, 1e-15);
    chk("face 4 valueFraction (x) set", hvx[4], 0.25, 1e-15);
    chk("face 4 valueFraction (z) set", hvz[4], 0.25, 1e-15);
    chk("face 1 refGrad.x stored kept", hgx[1], 7.0, 1e-15);
    chk("face 1 valueFraction stored kept", hvx[1], 0.6, 1e-15);

    // the scalar codedMixed: Zero and the stored state as above, and brae's `out` naming refValue's storage
    CodedBcKernel ks = compileCodedMixedScalarBc("unitMixedS", "this->refGrad() = Zero;\nout = 3.0*fy;\n");
    DeviceBuffer<scalar> fs, rs, gs, vs;
    fs.copyFrom(std::vector<scalar>(nb, 1.0));
    rs.copyFrom(std::vector<scalar>(nb, SENT));
    gs.copyFrom(std::vector<scalar>(nb, 5.0));
    vs.copyFrom(std::vector<scalar>(nb, 0.3));
    launchCodedMixedScalarBc(ks, 0, nb, 0.0, 1.0, CfX, CfY, CfZ, fs, faceCell, rs, gs, vs);
    cudaDeviceSynchronize();
    auto hrs = rs.host();
    auto hgs = gs.host();
    auto hvs = vs.host();
    chk("scalar face 3 refValue = out = 3*fy", hrs[3], 3.0 * cfy[3], 1e-15);
    chk("scalar face 3 refGrad = Zero", hgs[3], 0.0, 1e-15);
    chk("scalar face 3 valueFraction stored kept", hvs[3], 0.3, 1e-15);

    // a reduction is refused by name on the mixed kernel too
    bool threwReduction = false;
    try
    {
        compileCodedMixedVectorBc("red", "this->refValue() = gSum(this->patch().Cf())*1.0;");
    }
    catch (const std::exception&)
    {
        threwReduction = true;
    }
    flag("codedMixed reduction (gSum) refused", threwReduction);

    // a bad snippet must throw (the NVRTC compile-log path) so users get a real error, not silent wrong results.
    bool threw = false;
    try { compileCodedVectorBc("bad", "out = this_is_not_valid_cuda;"); } catch (const std::exception&) { threw = true; }
    flag("bad snippet throws NVRTC compile error", threw);

    std::printf("\n%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
