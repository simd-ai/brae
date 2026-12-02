#include "turbulent_dfsem_inlet_cpp.cuh"
#include "symm_tensor_eigen.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace brae {
namespace cpu {
namespace dfsem {

namespace {

constexpr scalar pi = 3.14159265358979323846;
constexpr scalar ofROOTVSMALL = 1.0e-150;
constexpr label seedIterMax = 1000;

// eddy.C:34-35: the static list every eddy tries its shape ratios in and then shuffles, shared by every DFSEM patch
std::array<label, 8>& gamma2()
{
    static std::array<label, 8> g = {1, 2, 3, 4, 5, 6, 7, 8};
    return g;
}

// Random::position<scalar> (Random.C:109-116)
scalar positionScalar(
    OFRandom& rnd,
    scalar start,
    scalar end)
{
    return start + rnd.scalar01()*(end - start);
}

// Random::position<label> (Random.C:119-138)
label positionLabel(
    OFRandom& rnd,
    label start,
    label end)
{
    const label val = start + label(rnd.scalar01()*(end - start + 1));
    return std::min(val, end);
}

// Random::shuffle (RandomTemplates.C:82-89)
void shuffle(
    OFRandom& rnd,
    std::array<label, 8>& values)
{
    for (label posi = static_cast<label>(values.size()) - 1; posi > 0; --posi)
    {
        const label i = positionLabel(rnd, 0, posi);
        std::swap(values[static_cast<std::size_t>(i)], values[static_cast<std::size_t>(posi)]);
    }
}

scalar cmpt(const vector& v, int c)
{
    return c == 0 ? v.x : (c == 1 ? v.y : v.z);
}

scalar& cmptRef(vector& v, int c)
{
    return c == 0 ? v.x : (c == 1 ? v.y : v.z);
}

vector crossOf(const vector& a, const vector& b)
{
    return vector{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}

scalar magOf(const vector& v)
{
    return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
}

} // namespace

bool Eddy::setScales(
    scalar sigmaX,
    label gamma2v,
    const vector& e,
    const vector& lambda,
    vector& sigma,
    vector& alpha) const
{
    // eddy.C:37-93
    static const scalar gamma2VsC2[8] = {2, 1.875, 1.737, 1.75, 0.91, 0.825, 0.806, 1.5};
    const scalar gamma = std::sqrt(scalar(gamma2v));
    const scalar c2 = gamma2VsC2[gamma2v - 1];
    const int d1 = dir1_;
    const int d2 = (d1 + 1) % 3;
    const int d3 = (d1 + 2) % 3;
    cmptRef(sigma, d1) = sigmaX;
    cmptRef(sigma, d2) = cmpt(sigma, d1)/gamma;
    cmptRef(sigma, d3) = cmpt(sigma, d2);
    const vector sigma2{sigma.x*sigma.x, sigma.y*sigma.y, sigma.z*sigma.z};
    const scalar slos2 = lambda.x/sigma2.x + lambda.y/sigma2.y + lambda.z/sigma2.z;
    bool ok = true;
    for (int beta = 0; beta < 3; ++beta)
    {
        const scalar x = slos2 - 2*cmpt(lambda, beta)/cmpt(sigma2, beta);
        if (x < 0)
        {
            cmptRef(alpha, beta) = 0;
            ok = false;
        }
        else
        {
            cmptRef(alpha, beta) = cmpt(e, beta)*std::sqrt(x/(2*c2));
        }
    }
    return ok;
}

Eddy::Eddy(
    label patchFaceI,
    const vector& position0,
    scalar x,
    scalar sigmaX,
    const symmTensor& R,
    OFRandom& rnd)
    : patchFaceI_(patchFaceI),
      position0_(position0),
      x_(x)
{
    // the principal axes of R: lambda ascending, Rpg = eigenVectors(R, lambda).T(), whose COLUMNS are the eigenvectors
    const vector lambda = ofEigen::eigenValues(R);
    const std::array<vector, 3> E = ofEigen::eigenVectors(R, lambda);
    Rpg_ = T9{E[0].x, E[1].x, E[2].x, E[0].y, E[1].y, E[2].y, E[0].z, E[1].z, E[2].z};
    dir1_ = 2;
    // epsilon(rndGen) (eddyI.H): vector(epsi(rndGen), epsi(rndGen), epsi(rndGen)), three draws of sample01 > 0.5 ? 1 : -1.
    // The standard leaves the order of the three calls open. OpenFOAM v2412 as built takes them first argument first, the x
    // component first: MEASURED on planeChannel's DFSEM set-up against OpenFOAM, x first 5.0e-11 and z first 5.2e-01
    // (Arrhenius 5998902). CONTROL BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST=1: z first
    static const bool inOrder = std::getenv("BRAE_CONTROL_DFSEM_EPSILON_LAST_FIRST") == nullptr;
    auto epsi = [&rnd]()
    {
        return rnd.scalar01() > 0.5 ? scalar(1) : scalar(-1);
    };
    vector e;
    if (inOrder)
    {
        e.x = epsi();
        e.y = epsi();
        e.z = epsi();
    }
    else
    {
        e.z = epsi();
        e.y = epsi();
        e.x = epsi();
    }
    bool found = false;
    for (const label g2 : gamma2())
    {
        if (setScales(sigmaX, g2, e, lambda, sigma_, alpha_))
        {
            found = true;
            break;
        }
    }
    // cmptAv(sigma)/cmptProduct(sigma)*cmptMin(sigma)
    const scalar av = (sigma_.x + sigma_.y + sigma_.z)/3;
    const scalar prod = sigma_.x*sigma_.y*sigma_.z;
    const scalar mn = std::min(sigma_.x, std::min(sigma_.y, sigma_.z));
    c1_ = av/prod*mn;
    // CONTROL BRAE_CONTROL_DFSEM_NO_SHUFFLE=1: Gamma2 left in its order (and the seven draws not taken). It first sat in the
    // acceptance test itself, so every eddy was rejected and the seeding never ended (Arrhenius 6006371, gdb in
    // initialiseEddies)
    static const bool noShuffle = std::getenv("BRAE_CONTROL_DFSEM_NO_SHUFFLE") != nullptr;
    if (found)
    {
        if (!noShuffle)
        {
            shuffle(rnd, gamma2());
        }
    }
    else
    {
        patchFaceI_ = -1;
    }
}

scalar Eddy::volume() const
{
    return pi*4.0/3.0*(sigma_.x*sigma_.y*sigma_.z);
}

vector Eddy::uPrime(
    const vector& xp,
    const vector& n) const
{
    // r = cmptDivide(xp - position(n), sigma), position(n) = position0 + n*x
    const vector pos{position0_.x + n.x*x_, position0_.y + n.y*x_, position0_.z + n.z*x_};
    const vector r{(xp.x - pos.x)/sigma_.x, (xp.y - pos.y)/sigma_.y, (xp.z - pos.z)/sigma_.z};
    if (magOf(r) >= scalar(1))
    {
        return vector{0, 0, 0};
    }
    // rp = Rpg.T() & r
    const vector rp{Rpg_.xx*r.x + Rpg_.yx*r.y + Rpg_.zx*r.z,
                    Rpg_.xy*r.x + Rpg_.yy*r.y + Rpg_.zy*r.z,
                    Rpg_.xz*r.x + Rpg_.yz*r.y + Rpg_.zz*r.z};
    const vector q{sigma_.x*(1 - rp.x*rp.x), sigma_.y*(1 - rp.y*rp.y), sigma_.z*(1 - rp.z*rp.z)};
    const vector ra = crossOf(rp, alpha_);
    const vector up{q.x*ra.x, q.y*ra.y, q.z*ra.z};
    // c1*(Rpg & uPrimep)
    const vector g{Rpg_.xx*up.x + Rpg_.xy*up.y + Rpg_.xz*up.z,
                   Rpg_.yx*up.x + Rpg_.yy*up.y + Rpg_.yz*up.z,
                   Rpg_.zx*up.x + Rpg_.zy*up.y + Rpg_.zz*up.z};
    return vector{c1_*g.x, c1_*g.y, c1_*g.z};
}

Generator::Generator(
    const Spec& spec,
    std::vector<vector> U,
    std::vector<symmTensor> R,
    std::vector<scalar> L)
    : spec_(spec),
      U_(std::move(U)),
      R_(std::move(R)),
      L_(std::move(L)),
      rnd_(123456)
{
    // R_->value(t)/sqr(Uref_), checked at construction (turbulentDFSEMInletFvPatchVectorField.C:694-697)
    const scalar u2 = spec_.Uref*spec_.Uref;
    for (symmTensor& r : R_)
    {
        r = symmTensor{r.xx/u2, r.xy/u2, r.xz/u2, r.yy/u2, r.yz/u2, r.zz/u2};
    }
    checkStresses(R_);
}

void Generator::initialise(const PatchData& p)
{
    // initialisePatch() (turbulentDFSEMInletFvPatchVectorField.C:96-170)
    vector s{0, 0, 0};
    for (const vector& n : p.nf)
    {
        s = vector{s.x + n.x, s.y + n.y, s.z + n.z};
    }
    const scalar nF = static_cast<scalar>(p.nf.size());
    vector pn{-(s.x/nF), -(s.y/nF), -(s.z/nF)};
    scalar error = 0;
    for (const vector& n : p.nf)
    {
        const vector d{pn.x + n.x, pn.y + n.y, pn.z + n.z};
        error = std::max(error, d.x*d.x + d.y*d.y + d.z*d.z);
    }
    if (error > 1.0e-15)
    {
        std::printf("  NOTICE turbulentDFSEMInlet: the patch is not planar (turbulentDFSEMInletFvPatchVectorField.C:"
                    "103-108 warns the same)\n");
    }
    const scalar m = magOf(pn) + ofROOTVSMALL;
    patchNormal_ = vector{pn.x/m, pn.y/m, pn.z/m};
    points_ = p.faces.points;
    triFace_.clear();
    for (std::size_t f = 0; f < p.faces.faces.size(); ++f)
    {
        std::vector<std::vector<label>> tris;
        ami::faceTriangles(p.faces.faces[f], *points_, tris);
        for (const std::vector<label>& t : tris)
        {
            triFace_.push_back({t[0], t[1], t[2], static_cast<label>(f)});
        }
    }
    triCumulativeMagSf_.assign(1, scalar(0));
    scalar patchArea = 0;
    for (const auto& t : triFace_)
    {
        const vector& a = (*points_)[static_cast<std::size_t>(t[0])];
        const vector& b = (*points_)[static_cast<std::size_t>(t[1])];
        const vector& c = (*points_)[static_cast<std::size_t>(t[2])];
        const vector n = crossOf(vector{b.x - a.x, b.y - a.y, b.z - a.z}, vector{c.x - a.x, c.y - a.y, c.z - a.z});
        patchArea += magOf(vector{0.5*n.x, 0.5*n.y, 0.5*n.z});
        triCumulativeMagSf_.push_back(patchArea);
    }
    patchArea_ = patchArea;
    Sf_ = p.Sf;
    magSf_ = p.magSf;
    Cf_ = p.Cf;

    // initialiseEddyBox() (turbulentDFSEMInletFvPatchVectorField.C:173-200)
    const std::size_t n = magSf_.size();
    if (U_.size() != n || R_.size() != n || L_.size() != n || p.deltaCoeffs.size() != n)
    {
        throw std::runtime_error("brae: turbulentDFSEMInlet: U, R or L does not hold one value per face");
    }
    sigmax_.assign(n, scalar(0));
    maxSigmaX_ = -1.0e300;
    scalar sumA = 0;
    for (std::size_t f = 0; f < n; ++f)
    {
        const scalar L = L_[f]/spec_.Lref;
        const scalar cellDx = std::max(std::sqrt(magSf_[f]), 2/p.deltaCoeffs[f]);
        scalar sg = std::min(std::fabs(L), spec_.kappa*spec_.delta);
        sg = std::max(sg, scalar(spec_.nCellPerEddy)*cellDx);
        sigmax_[f] = sg;
        maxSigmaX_ = std::max(maxSigmaX_, sg);
        sumA += magSf_[f];
    }
    v0_ = 2*sumA*maxSigmaX_;

    initialiseEddies();
    initialised_ = true;
}

label Generator::setNewPosition(
    bool global,
    vector& point)
{
    // turbulentDFSEMInletFvPatchVectorField.C:255-321, serial: sumTriMagSf_ is (0, patchArea)
    label triI = -1;
    if (global)
    {
        const scalar areaFraction = positionScalar(rnd_, 0, patchArea_);
        const scalar sumTriMagSf[2] = {0, patchArea_};
        label proci = 0;
        for (int i = 1; i >= 0; --i)
        {
            if (areaFraction >= sumTriMagSf[i])
            {
                proci = i;
                break;
            }
        }
        if (proci == 0)
        {
            triI = 0;
            const scalar offset = sumTriMagSf[proci];
            for (label i = static_cast<label>(triCumulativeMagSf_.size()) - 1; i >= 0; --i)
            {
                if (areaFraction > triCumulativeMagSf_[static_cast<std::size_t>(i)] + offset)
                {
                    triI = i;
                    break;
                }
            }
        }
    }
    else
    {
        triI = 0;
        const scalar maxAreaLimit = triCumulativeMagSf_.back();
        const scalar areaFraction = positionScalar(rnd_, 0, maxAreaLimit);
        for (label i = static_cast<label>(triCumulativeMagSf_.size()) - 1; i >= 0; --i)
        {
            if (areaFraction > triCumulativeMagSf_[static_cast<std::size_t>(i)])
            {
                triI = i;
                break;
            }
        }
    }
    if (triI < 0)
    {
        return -1;
    }
    const auto& t = triFace_[static_cast<std::size_t>(triI)];
    // triangle::randomPoint: barycentric2D01 (two draws, reflected across the diagonal), then bary[0]*a + bary[1]*b + bary[2]*c
    scalar sv = rnd_.scalar01();
    scalar tv = rnd_.scalar01();
    if (sv + tv > 1)
    {
        sv = 1 - sv;
        tv = 1 - tv;
    }
    const scalar b0 = 1 - sv - tv;
    const vector& a = (*points_)[static_cast<std::size_t>(t[0])];
    const vector& b = (*points_)[static_cast<std::size_t>(t[1])];
    const vector& c = (*points_)[static_cast<std::size_t>(t[2])];
    point = vector{b0*a.x + sv*b.x + tv*c.x, b0*a.y + sv*b.y + tv*c.y, b0*a.z + sv*b.z + tv*c.z};
    return t[3];
}

void Generator::initialiseEddies()
{
    // turbulentDFSEMInletFvPatchVectorField.C:324-414
    eddies_.clear();
    scalar sumVolEddy = 0;
    scalar sumVolEddyAllProc = 0;
    while (sumVolEddyAllProc/v0_ < spec_.d)
    {
        bool search = true;
        label iter = 0;
        while (search && iter++ < seedIterMax)
        {
            vector pos;
            const label patchFaceI = setNewPosition(true, pos);
            if (patchFaceI != -1)
            {
                const scalar x = positionScalar(rnd_, -maxSigmaX_, maxSigmaX_);
                Eddy e(patchFaceI, pos, x, sigmax_[static_cast<std::size_t>(patchFaceI)],
                       R_[static_cast<std::size_t>(patchFaceI)], rnd_);
                if (e.patchFaceI() != -1)
                {
                    eddies_.push_back(e);
                    sumVolEddy += e.volume();
                    search = false;
                }
            }
        }
        sumVolEddyAllProc = sumVolEddy;
    }
    nEddy_ = static_cast<label>(eddies_.size());
    if (nEddy_ > 0)
    {
        std::printf("  Turbulent DFSEM patch: seeded %d eddies with total volume %g\n", static_cast<int>(nEddy_),
                    sumVolEddyAllProc);
    }
    else
    {
        std::printf("  WARNING turbulentDFSEMInlet: No eddies seeded - please check your set-up\n");
    }
}

void Generator::convectEddies(
    const vector& UBulk,
    scalar deltaT)
{
    // turbulentDFSEMInletFvPatchVectorField.C:417-475
    const scalar ub = UBulk.x*patchNormal_.x + UBulk.y*patchNormal_.y + UBulk.z*patchNormal_.z;
    for (Eddy& e : eddies_)
    {
        e.move(deltaT*ub);
        const scalar position0 = e.x();
        // CONTROL BRAE_CONTROL_DFSEM_NO_RECYCLE=1: an eddy that leaves the box is not reseeded
        static const bool noRecycle = std::getenv("BRAE_CONTROL_DFSEM_NO_RECYCLE") != nullptr;
        if (position0 > maxSigmaX_ && !noRecycle)
        {
            bool search = true;
            label iter = 0;
            while (search && iter++ < seedIterMax)
            {
                vector pos;
                const label patchFaceI = setNewPosition(false, pos);
                e = Eddy(patchFaceI, pos, position0 - std::floor(position0/maxSigmaX_)*maxSigmaX_,
                         sigmax_[static_cast<std::size_t>(patchFaceI)], R_[static_cast<std::size_t>(patchFaceI)], rnd_);
                if (e.patchFaceI() != -1)
                {
                    search = false;
                }
            }
        }
    }
}

std::vector<vector> Generator::values(scalar deltaT)
{
    if (!initialised_)
    {
        throw std::runtime_error("brae: turbulentDFSEMInlet: values() before initialise()");
    }
    const std::size_t n = magSf_.size();
    // UMean = U_->value(t)/Uref; UBulk = gSum(UMean*magSf)/(gSum(magSf) + ROOTVSMALL)
    std::vector<vector> U(n);
    vector sumUA{0, 0, 0};
    scalar sumA = 0;
    for (std::size_t f = 0; f < n; ++f)
    {
        U[f] = vector{U_[f].x/spec_.Uref, U_[f].y/spec_.Uref, U_[f].z/spec_.Uref};
        sumUA = vector{sumUA.x + U[f].x*magSf_[f], sumUA.y + U[f].y*magSf_[f], sumUA.z + U[f].z*magSf_[f]};
        sumA += magSf_[f];
    }
    const scalar den = sumA + ofROOTVSMALL;
    const vector UBulk{sumUA.x/den, sumUA.y/den, sumUA.z/den};
    convectEddies(UBulk, deltaT);
    const scalar c = spec_.scale*std::pow(10*v0_, spec_.m)/std::sqrt(scalar(nEddy_));
    for (std::size_t f = 0; f < n; ++f)
    {
        vector up{0, 0, 0};
        for (const Eddy& e : eddies_)
        {
            const vector u = e.uPrime(Cf_[f], patchNormal_);
            up = vector{up.x + u.x, up.y + u.y, up.z + u.z};
        }
        U[f] = vector{U[f].x + c*up.x, U[f].y + c*up.y, U[f].z + c*up.z};
    }
    // fCorr = gSum((UBulk & patchNormal)*magSf)/gSum(U & -Sf)
    const scalar ubn = UBulk.x*patchNormal_.x + UBulk.y*patchNormal_.y + UBulk.z*patchNormal_.z;
    scalar num = 0;
    scalar flux = 0;
    for (std::size_t f = 0; f < n; ++f)
    {
        num += ubn*magSf_[f];
        flux += U[f].x*(-Sf_[f].x) + U[f].y*(-Sf_[f].y) + U[f].z*(-Sf_[f].z);
    }
    // CONTROL BRAE_CONTROL_DFSEM_NO_FCORR=1: the flow rate left as the fluctuations make it
    static const bool noFCorr = std::getenv("BRAE_CONTROL_DFSEM_NO_FCORR") != nullptr;
    const scalar fCorr = noFCorr ? scalar(1) : num/flux;
    for (vector& u : U)
    {
        u = vector{u.x*fCorr, u.y*fCorr, u.z*fCorr};
    }
    return U;
}

void checkStresses(const std::vector<symmTensor>& R)
{
    constexpr int maxDiffs = 5;
    int nDiffs = 0;
    for (std::size_t i = 0; i < R.size(); ++i)
    {
        if (maxDiffs < nDiffs)
        {
            std::printf("  More than %d times Reynolds-stress realizability checks failed. Skipping further comparisons.\n",
                        maxDiffs);
            return;
        }
        const symmTensor& r = R[i];
        bool diff = false;
        if (r.xx < 0)
        {
            std::printf("  WARNING Reynolds stress at index %zu does not obey the constraint: Rxx >= 0\n", i);
            diff = true;
        }
        if ((r.xx*r.yy - r.xy*r.xy) < 0)
        {
            std::printf("  WARNING Reynolds stress at index %zu does not obey the constraint: Rxx*Ryy - sqr(Rxy) >= 0\n", i);
            diff = true;
        }
        const scalar d = r.xx*r.yy*r.zz + r.xy*r.yz*r.xz + r.xz*r.xy*r.yz
                       - r.xx*r.yz*r.yz - r.xy*r.xy*r.zz - r.xz*r.yy*r.xz;
        if (d < 0)
        {
            std::printf("  WARNING Reynolds stress at index %zu does not obey the constraint: det(R) >= 0\n", i);
            diff = true;
        }
        if (diff)
        {
            ++nDiffs;
        }
    }
}

} // namespace dfsem
} // namespace cpu
} // namespace brae
