// The digital-filter inlet's statistics (turbulent_digital_filter_inlet_cpp.cuh), against the targets it is given.
//
// The instantaneous inlet is gated against OpenFOAM's by tests/pimple_dfm_inlet_vs_openfoam.sh, with the clock pinned. This
// holds what that cannot see in four steps: over many steps the realised field carries the mean, the Reynolds stresses
// and the correlations it was asked for. A planar 1 x 1 patch of 32 x 32 faces, its virtual plane the same 32 x 32 (the
// AMI weights are then one: nothing is averaged away), mean (10 0 0), R a full symmetric tensor, L the time scale 0.01 s
// at deltaT 1e-3 and lateral lengths 0.1, 20000 steps after 200 discarded. Checked, averaged over the faces:
//   the mean, within 1 % of |mean| per component;
//   each of the six stresses, within 4 % of the largest (Rxx);
//   the time autocorrelation of u at lags 5, 10 and 20 steps, within 0.04 of the one the method implies: for DFM the
//   streamwise kernel's own, sum_k b_k b_(k+m) (the kernel read back from the formula the generator uses); for FSM C1^m;
//   the e2 correlation of u at lags 2 and 4 faces, within 0.04 of the e2 kernel's.
// Usage: test_dfm_statistics <DFM|FSM>; exit 0 when every check holds. tests/dfm_statistics.sh runs both forms, and the
// controls (BRAE_CONTROL_DFM_LUND_DIAGONAL, _NO_SHIFT, _FSM_NO_CORRELATE) that must make it fail.
#include "turbulent_digital_filter_inlet_cpp.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace brae;

namespace
{

constexpr scalar pi = 3.14159265358979323846;

// the Gaussian kernel calcKernel builds for a converted scale Ls (IntegralScaleBox.C:206-235)
std::vector<scalar> gaussianKernel(scalar Ls)
{
    const label n = static_cast<label>(std::ceil(Ls));
    std::vector<scalar> k(static_cast<std::size_t>(4*n + 1));
    scalar v = -2*scalar(n);
    scalar s = 0;
    for (scalar& e : k)
    {
        const scalar x = std::exp(-0.5*pi*v*v/scalar(n*n));
        e = x;
        s += x*x;
        v += 1;
    }
    for (scalar& e : k)
    {
        e /= std::sqrt(s);
    }
    return k;
}

scalar kernelCorrelation(const std::vector<scalar>& b, int m)
{
    scalar s = 0;
    for (std::size_t i = 0; i + static_cast<std::size_t>(m) < b.size(); ++i)
    {
        s += b[i]*b[i + static_cast<std::size_t>(m)];
    }
    return s;
}

} // namespace

int main(int argc, char* argv[])
{
    const bool fsm = argc > 1 && std::string(argv[1]) == "FSM";
    const int N = 32;
    const scalar dt = 1e-3;
    const int nSteps = 20000;
    const int nWarm = 200;
    std::vector<vector> points;
    for (int j = 0; j <= N; ++j)
    {
        for (int i = 0; i <= N; ++i)
        {
            points.push_back(vector{0, scalar(i)/N, scalar(j)/N});
        }
    }
    cpu::dfm::PatchData p;
    p.faces.points = &points;
    p.points = points;
    for (int j = 0; j < N; ++j)
    {
        for (int i = 0; i < N; ++i)
        {
            const label k = j*(N + 1) + i;
            // (y, z) -> (y, z + dz) -> (y + dy, z + dz) -> (y + dy, z): the normal -x, out of a domain at x > 0
            p.faces.faces.push_back({k, k + (N + 1), k + (N + 2), k + 1});
            p.nf.push_back(vector{-1, 0, 0});
            const scalar a = scalar(1)/(N*N);
            p.Sf.push_back(vector{-a, 0, 0});
            p.magSf.push_back(a);
        }
    }
    const std::size_t nF = p.magSf.size();
    cpu::dfm::Spec spec;
    spec.nx = N;
    spec.ny = N;
    spec.L = {0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
    spec.fsm = fsm;
    const vector mean{10, 0, 0};
    const symmTensor R{1.0, 0.3, 0.1, 0.8, 0.2, 0.6};
    cpu::dfm::Generator gen(spec, 1764600000, std::vector<vector>(nF, mean), std::vector<symmTensor>(nF, R));
    gen.initialise(p, dt);
    for (int s = 0; s < nWarm; ++s)
    {
        (void)gen.values(dt, false);
    }
    const int lags[3] = {5, 10, 20};
    const int maxLag = 20;
    std::vector<std::vector<vector>> hist;
    vector sum{0, 0, 0};
    scalar sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    scalar acf[3] = {0, 0, 0};
    scalar acf0 = 0;
    scalar scf[2] = {0, 0};
    scalar scf0 = 0;
    long nAcf = 0;
    for (int s = 0; s < nSteps; ++s)
    {
        std::vector<vector> u = gen.values(dt, false);
        for (std::size_t f = 0; f < nF; ++f)
        {
            sum = vector{sum.x + u[f].x, sum.y + u[f].y, sum.z + u[f].z};
            const vector d{u[f].x - mean.x, u[f].y - mean.y, u[f].z - mean.z};
            sxx += d.x*d.x;
            sxy += d.x*d.y;
            sxz += d.x*d.z;
            syy += d.y*d.y;
            syz += d.y*d.z;
            szz += d.z*d.z;
        }
        // e2 correlation of u' along a row (faces i and i + lag, same j)
        for (int j = 0; j < N; ++j)
        {
            for (int i = 0; i < N; ++i)
            {
                const scalar a = u[static_cast<std::size_t>(j*N + i)].x - mean.x;
                scf0 += a*a;
                const int l2[2] = {2, 4};
                for (int q = 0; q < 2; ++q)
                {
                    if (i + l2[q] < N)
                    {
                        scf[q] += a*(u[static_cast<std::size_t>(j*N + i + l2[q])].x - mean.x);
                    }
                }
            }
        }
        hist.push_back(std::move(u));
        if (static_cast<int>(hist.size()) > maxLag + 1)
        {
            hist.erase(hist.begin());
        }
        if (static_cast<int>(hist.size()) == maxLag + 1)
        {
            const std::vector<vector>& now = hist.back();
            for (std::size_t f = 0; f < nF; ++f)
            {
                const scalar a = now[f].x - mean.x;
                acf0 += a*a;
                for (int q = 0; q < 3; ++q)
                {
                    const std::vector<vector>& then = hist[hist.size() - 1 - static_cast<std::size_t>(lags[q])];
                    acf[q] += a*(then[f].x - mean.x);
                }
            }
            ++nAcf;
        }
    }
    const scalar n = scalar(nSteps)*scalar(nF);
    const vector m{sum.x/n, sum.y/n, sum.z/n};
    const scalar Rr[6] = {sxx/n, sxy/n, sxz/n, syy/n, syz/n, szz/n};
    const scalar Rt[6] = {R.xx, R.xy, R.xz, R.yy, R.yz, R.zz};
    int bad = 0;
    std::printf("%s, %d faces, %d steps\n", fsm ? "FSM" : "DFM", static_cast<int>(nF), nSteps);
    const scalar mt[3] = {mean.x, mean.y, mean.z};
    const scalar mr[3] = {m.x, m.y, m.z};
    for (int c = 0; c < 3; ++c)
    {
        const bool ok = std::fabs(mr[c] - mt[c]) <= 0.01*10;
        std::printf("  mean[%d]   %10.5f target %10.5f  %s\n", c, mr[c], mt[c], ok ? "ok" : "OFF");
        bad += ok ? 0 : 1;
    }
    const char* nm[6] = {"Rxx", "Rxy", "Rxz", "Ryy", "Ryz", "Rzz"};
    for (int c = 0; c < 6; ++c)
    {
        const bool ok = std::fabs(Rr[c] - Rt[c]) <= 0.04*R.xx;
        std::printf("  %s      %10.5f target %10.5f  %s\n", nm[c], Rr[c], Rt[c], ok ? "ok" : "OFF");
        bad += ok ? 0 : 1;
    }
    const scalar LsT = 0.01/dt;
    const std::vector<scalar> bT = gaussianKernel(LsT);
    const scalar C1 = std::exp(-0.25*pi/LsT);
    for (int q = 0; q < 3; ++q)
    {
        const scalar want = fsm ? std::pow(C1, lags[q]) : kernelCorrelation(bT, lags[q]);
        const scalar got = acf[q]/acf0;
        const bool ok = std::fabs(got - want) <= 0.04;
        std::printf("  rho_t(%2d)  %10.5f target %10.5f  %s\n", lags[q], got, want, ok ? "ok" : "OFF");
        bad += ok ? 0 : 1;
    }
    const std::vector<scalar> bY = gaussianKernel(0.1*N);
    const int l2[2] = {2, 4};
    for (int q = 0; q < 2; ++q)
    {
        // the pairs at lag l2 are (N - l2)/N of the faces: normalise by that share of the variance sum
        const scalar got = scf[q]/(scf0*scalar(N - l2[q])/scalar(N));
        const scalar want = kernelCorrelation(bY, l2[q]);
        const bool ok = std::fabs(got - want) <= 0.04;
        std::printf("  rho_y(%2d)  %10.5f target %10.5f  %s\n", l2[q], got, want, ok ? "ok" : "OFF");
        bad += ok ? 0 : 1;
    }
    (void)nAcf;
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
