// kOmegaSSTIDDES's FDES = lRAS/dTilda: deviceKOmegaSSTIDDESdTildaFactor, the production kernel, against a host transcription
// of kOmegaSSTIDDES.C:93-130 with fe on and off. Below that, the control's old kernel deviceKOmegaSSTIDDESfactor:
//   lRAS = sqrt(k)/(betaStar*omega),  lLES = CDES*Delta,  CDES = F1*CDES1 + (1-F1)*CDES2,  Delta = min(max(Cw*y, Cw*hmax), hmax),
//   lIDDES = fdTilde*(1+fe)*lRAS + (1-fdTilde)*lLES,  fdTilde = max(1-fdt, fB),  fdt = 1 - tanh((Cdt1 rd_t)^3),
//   fB = min(2 exp(-9 alpha^2),1), alpha = 0.25 - y/hmax,  fe = max(fe1-1,0)*fe2, fe2 = 1 - max(ft,fl),
//   ft = tanh((Ct^2 rd_t)^3), fl = tanh((Cl^2 rd_l)^10),  rd_t/rd_l from nut/nu over |gradU| = sqrt(0.5(S^2+Omega^2)).
// Checks (a) the device kernel matches a host re-implementation, and (b) the physical limits by hand: deep near-wall
// (shielded) -> FDES=1 (RANS); free shear with lRAS>>lLES -> FDES>1 (LES, extra k destruction); the fe band ->
// lIDDES>lRAS -> FDES<1 (elevated stresses, reduced destruction).
#include "device_komega_sst.cuh"   // deviceKOmegaSSTIDDESdTildaFactor, deviceKOmegaSSTIDDESfactor
#include "komega_sst_coeffs.cuh"   // KOmegaSSTCoeffs
#include "device_buffer.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace brae;

static double hostFDES(const double g[9], double k, double om, double F1, double nut, double y, double hmax, double hwn, double nu,
                       const KOmegaSSTCoeffs& co)
{
    double g2 = 0; for (int q = 0; q < 9; ++q) g2 += g[q]*g[q];
    const double magGradU = std::fmax(std::sqrt(g2), 1e-300);
    const double lRAS = std::sqrt(std::fmax(k, 0.0))/std::fmax(co.betaStar*om, 1e-300);
    const double CDES = F1*co.CDES1 + (1.0 - F1)*co.CDES2;
    const double hm = std::fmax(hmax, 1e-300);
    const double delta = std::fmin(std::fmax(std::fmax(co.Cw*y, co.Cw*hm), hwn), hm);
    const double lLES = CDES*delta;
    const double kd2 = std::fmax(co.kappa*co.kappa*y*y, 1e-300);
    const double rdt = std::fmin(nut/(magGradU*kd2), 10.0);
    const double rdl = std::fmin(nu /(magGradU*kd2), 10.0);
    const double adt = co.Cdt1*rdt; const double fdt = 1.0 - std::tanh(adt*adt*adt);
    const double al = co.Cl*co.Cl*rdl; const double al2=al*al, al4=al2*al2, al8=al4*al4;
    const double fl = std::tanh(al8*al2);
    const double at = co.Ct*co.Ct*rdt; const double ft = std::tanh(at*at*at);
    const double fe2 = 1.0 - std::fmax(ft, fl);
    const double alpha = 0.25 - y/hm;
    const double fB = std::fmin(2.0*std::exp(-9.0*alpha*alpha), 1.0);
    const double fdTilde = std::fmax(1.0 - fdt, fB);
    const double fe1 = (alpha >= 0.0) ? 2.0*std::exp(-11.09*alpha*alpha) : 2.0*std::exp(-9.0*alpha*alpha);
    const double fe = std::fmax(fe1 - 1.0, 0.0)*fe2;
    const double lIDDES = std::fmax(fdTilde*(1.0 + fe)*lRAS + (1.0 - fdTilde)*lLES, 1e-300);
    return lRAS/lIDDES;
}

// OpenFOAM v2412's dTilda as written: lRAS, lLES, r (kOmegaSSTDES.C:58-72, :267-285), CDES on F1 (kOmegaSSTDES.H:104-107),
// delta (IDDESDelta.C:111-124), alpha, ft, fl, fdt (kOmegaSSTIDDES.C:52-88) and dTilda (:93-130); FDES = lRAS/dTilda
static double hostDTildaFDES(const double g[9], double k, double om, double F1, double nut, double y, double hmax, double hwn,
                             double nu, const KOmegaSSTCoeffs& co, bool feOn)
{
    const double SMALL = 1e-15;
    const auto lerp = [](double a, double b, double t) { return (1 - t)*a + t*b; };
    double g2 = 0; for (int q = 0; q < 9; ++q) g2 += g[q]*g[q];
    const double magGradU = std::sqrt(g2);
    const double ky = co.desKappa*y;
    const auto r = [&](double nur) { return std::fmin(nur/(std::fmax(magGradU, SMALL)*(ky*ky)), 10.0); };
    const double lRAS = std::sqrt(k)/(co.betaStar*om);
    const double CDES = F1*(co.CDESkom - co.CDESkeps) + co.CDESkeps;
    const double delta = std::fmin(std::fmax(std::fmax(co.Cw*y, co.Cw*hmax), hwn), hmax);
    const double lLES = CDES*delta;
    const double alpha = std::fmax(0.25 - y/hmax, -5.0);
    const double expTerm = std::exp(alpha*alpha);
    const double fB = std::fmin(2*std::pow(expTerm, -9.0), 1.0);
    const double fdt = 1 - std::tanh(std::pow(co.Cdt1*r(nut), co.Cdt2));
    const double fdTilda = std::fmax(1 - fdt, fB);
    if (feOn)
    {
        const double fe1 = 2*lerp(std::pow(expTerm, -9.), std::pow(expTerm, -11.09), alpha >= 0 ? 1.0 : 0.0);
        const double ft = std::tanh(std::pow(co.Ct*co.Ct*r(nut), 3));
        const double fl = std::tanh(std::pow(co.Cl*co.Cl*r(nu), 10));
        const double fe = std::fmax(fe1 - 1, 0.0)*(1 - std::fmax(ft, fl));
        return lRAS/std::fmax(fdTilda*(1 + fe)*lRAS + (1 - fdTilda)*lLES, SMALL);
    }
    return lRAS/std::fmax(lerp(lLES, lRAS, fdTilda), SMALL);
}

int main()
{
    int fails = 0;
    auto chk = [&](const char* nm, double got, double exp, double tol) {
        const bool ok = std::fabs(got - exp) <= tol*std::fmax(1.0, std::fabs(exp));
        if (!ok) ++fails;
        std::printf("  %-42s got %.10g  exp %.10g  %s\n", nm, got, exp, ok ? "OK" : "FAIL");
    };

    {
        // [0] near wall, r at its cap 10: RAS; [1] free shear, alpha at its floor -5: LES; [2], [3] the fe band, alpha >= 0
        // and < 0; [4] fdTilda from fdt, hwn the binding delta; [5] fdTilda from fB
        const int n = 6;
        const double nu = 1e-5;
        const double g[n][9] = {
            {0, 1000, 0, 0, 0, 0, 0, 0, 0}, {0, 100, 0, 0, 0, 0, 0, 0, 0}, {0, 5e5, 0, 0, 0, 0, 0, 0, 0},
            {0, 5e5, 0, 0, 0, 0, 0, 0, 0}, {100, 500, -200, 300, -100, 400, 50, -300, 150}, {0, 1000, 0, 0, 0, 0, 0, 0, 0}};
        const double kc[n] = {1.0, 1.0, 0.5, 0.5, 0.8, 0.3};
        const double omc[n] = {1000, 1.0, 100, 100, 50, 20};
        const double F1c[n] = {1.0, 0.0, 1.0, 1.0, 0.5, 0.3};
        const double nutc[n] = {1e-3, 1e-5, 1e-4, 1e-4, 5.5e-6, 1e-9};
        const double yc[n] = {1e-4, 1.0, 2e-4, 3e-4, 1e-3, 1.3e-3};
        const double hmaxc[n] = {1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 2e-3};
        const double hwnc[n] = {1e-3, 5e-4, 1e-3, 1e-3, 4e-4, 1e-4};
        std::vector<scalar> hg(9*n), hk(n), ho(n), hF1(n), hnt(n), hy(n), hh(n), hw(n);
        for (int c = 0; c < n; ++c)
        {
            hk[c] = kc[c]; ho[c] = omc[c]; hF1[c] = F1c[c]; hnt[c] = nutc[c]; hy[c] = yc[c]; hh[c] = hmaxc[c]; hw[c] = hwnc[c];
            for (int q = 0; q < 9; ++q) hg[q*n + c] = g[c][q];
        }
        DeviceBuffer<scalar> k, om, F1, gradU, nut, y, hmax, hwn;
        k.copyFrom(hk); om.copyFrom(ho); F1.copyFrom(hF1); gradU.copyFrom(hg); nut.copyFrom(hnt); y.copyFrom(hy);
        hmax.copyFrom(hh); hwn.copyFrom(hw);
        // the defaults, and SIK's coefficients of tests/pimple_des_step_vs_openfoam.sh (the model's kappa apart from the walls')
        KOmegaSSTCoeffs sik;
        sik.CDESkom = 0.9; sik.CDESkeps = 0.5; sik.desKappa = 0.38; sik.Cdt1 = 15; sik.Cdt2 = 2.5; sik.Cl = 4; sik.Ct = 2.2;
        const KOmegaSSTCoeffs sets[2] = {KOmegaSSTCoeffs(), sik};
        const char* setName[2] = {"defaults", "SIK"};
        for (int si = 0; si < 2; ++si)
        {
            std::vector<scalar> got[2];
            for (int on = 1; on >= 0; --on)
            {
                KOmegaSSTCoeffs co = sets[si];
                co.iddesFe = on != 0;
                DeviceBuffer<scalar> FDES;
                deviceKOmegaSSTIDDESdTildaFactor(n, k, om, F1, gradU, nut, y, hmax, hwn, nu, co, FDES);
                got[on] = FDES.host();
                std::printf("deviceKOmegaSSTIDDESdTildaFactor vs kOmegaSSTIDDES.C:93-130, %s, fe %s:\n", setName[si],
                            on ? "on" : "off");
                for (int c = 0; c < n; ++c)
                {
                    char nm[48];
                    std::snprintf(nm, sizeof nm, "cell %d FDES", c);
                    chk(nm, got[on][c], hostDTildaFDES(g[c], kc[c], omc[c], F1c[c], nutc[c], yc[c], hmaxc[c], hwnc[c], nu, co,
                                                       on != 0), 1e-12);
                }
            }
            std::printf("limits, %s:\n", setName[si]);
            chk("near wall: FDES = 1, fe on and off", std::fmax(std::fabs(got[1][0] - 1), std::fabs(got[0][0] - 1)), 0.0, 1e-12);
            chk("free shear: FDES > 1 (LES)", got[1][1] > 1 ? 1.0 : 0.0, 1.0, 0.0);
            chk("fe band: FDES < 1 with fe on, both sides", (got[1][2] < 0.99 && got[1][3] < 0.99) ? 1.0 : 0.0, 1.0, 0.0);
            chk("fe band: FDES = 1 with fe off", std::fmax(std::fabs(got[0][2] - 1), std::fabs(got[0][3] - 1)), 0.0, 1e-12);
            chk("blended cells: 1 < FDES, fe on = off", (got[1][4] > 1 && got[1][5] > 1
                && std::fabs(got[1][4] - got[0][4]) <= 1e-12*got[1][4] && std::fabs(got[1][5] - got[0][5]) <= 1e-12*got[1][5])
                ? 1.0 : 0.0, 1.0, 0.0);
        }
    }

    std::printf("the control's old kernel, deviceKOmegaSSTIDDESfactor (BRAE_CONTROL_SST_IDDES_OLD_COEFFS):\n");

    KOmegaSSTCoeffs co;   // betaStar=0.09, CDES1=0.78, CDES2=0.61, kappa=0.41, Cdt1=20, Cl=5, Ct=1.87, Cw=0.15
    const double nu = 1e-5;
    const int nC = 5;
    // [0]=deep near-wall (shielded RANS); [1]=free shear (LES, lRAS>>lLES); [2]=fe band (elevated stresses); [3]=generic;
    // [4]=hwn is the binding delta term (Cw*y,Cw*hmax < hwn < hmax) in a near-LES cell with small lRAS.
    double g[nC][9] = {
        {0,1000,0,  0,0,0,  0,0,0},
        {0,100,0,   0,0,0,  0,0,0},
        {0,495800,0,0,0,0,  0,0,0},
        {0.1,0.5,-0.2, 0.3,-0.1,0.4, 0.05,-0.3,0.15},
        {0,1e5,0,   0,0,0,  0,0,0},
    };
    double kc[nC]   = {1.0,  1.0,  0.5,  0.8,  1e-6};
    double omc[nC]  = {1000, 1.0,  100,  50,   100};
    double F1c[nC]  = {1.0,  0.0,  1.0,  0.5,  0.0};
    double nutc[nC] = {1e-3, 1e-5, 1e-3, 1e-4, 1e-5};
    double yc[nC]   = {1e-4, 1.0,  2e-4, 5e-3, 1e-3};
    double hmaxc[nC]= {1e-3, 1e-3, 1e-3, 2e-3, 1e-3};
    double hwnc[nC] = {1e-3, 5e-4, 1e-3, 1e-3, 6e-4};   // cell4: 0.15*y=1.5e-4, 0.15*hmax=1.5e-4 < hwn=6e-4 < hmax=1e-3 -> delta=hwn

    std::vector<scalar> hg(9*nC), hk(nC), ho(nC), hF1(nC), hnt(nC), hy(nC), hh(nC), hw(nC);
    for (int c = 0; c < nC; ++c) {
        hk[c]=kc[c]; ho[c]=omc[c]; hF1[c]=F1c[c]; hnt[c]=nutc[c]; hy[c]=yc[c]; hh[c]=hmaxc[c]; hw[c]=hwnc[c];
        for (int q = 0; q < 9; ++q) hg[q*nC + c] = g[c][q];
    }
    DeviceBuffer<scalar> k, om, F1, gradU, nut, y, hmax, hwn, FDES;
    k.copyFrom(hk); om.copyFrom(ho); F1.copyFrom(hF1); gradU.copyFrom(hg); nut.copyFrom(hnt); y.copyFrom(hy); hmax.copyFrom(hh); hwn.copyFrom(hw);
    deviceKOmegaSSTIDDESfactor(nC, k, om, F1, gradU, nut, y, hmax, hwn, nu, co, FDES);
    const auto d = FDES.host();

    std::printf("device kernel vs host IDDES factor (exact):\n");
    for (int c = 0; c < nC; ++c) {
        char nm[32]; std::snprintf(nm, sizeof nm, "cell %d FDES", c);
        chk(nm, d[c], hostFDES(g[c], kc[c], omc[c], F1c[c], nutc[c], yc[c], hmaxc[c], hwnc[c], nu, co), 1e-12);
    }

    std::printf("physical limits (by hand):\n");
    chk("deep near-wall (shielded) -> FDES=1", d[0], 1.0, 1e-12);
    chk("free shear -> FDES>1 (LES)",          (d[1] > 1.0) ? 1.0 : 0.0, 1.0, 0.0);
    chk("elevated-stress band -> FDES<1",      (d[2] < 1.0) ? 1.0 : 0.0, 1.0, 0.0);
    // hwn actually enters: cell4 differs from the hwn-omitted (hwn=0) length scale.
    chk("hwn changes FDES (vs hwn=0)", (std::fabs(d[4] - hostFDES(g[4], kc[4], omc[4], F1c[4], nutc[4], yc[4], hmaxc[4], 0.0, nu, co)) > 1e-3) ? 1.0 : 0.0, 1.0, 0.0);
    chk("all FDES > 0", (d[0]>0&&d[1]>0&&d[2]>0&&d[3]>0&&d[4]>0)?1.0:0.0, 1.0, 0.0);

    std::printf("\n%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
