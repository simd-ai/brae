#include "turbulent_digital_filter_inlet_cpp.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {
namespace cpu {
namespace dfm {

namespace {

constexpr scalar pi = 3.14159265358979323846;
constexpr scalar ofROOTVSMALL = 1.0e-150;

scalar magOf(const vector& v)
{
    return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
}

// Vector::normalise(): zero below ROOTVSMALL, else each component divided by the magnitude
vector normalised(const vector& v)
{
    const scalar s = magOf(v);
    if (s < ofROOTVSMALL)
    {
        return vector{0, 0, 0};
    }
    return vector{v.x/s, v.y/s, v.z/s};
}

scalar dotOf(const vector& a, const vector& b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

// Vector ^ Vector (VectorI.H)
vector crossOf(const vector& a, const vector& b)
{
    return vector{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}

scalar cmptOf(const vector& v, int c)
{
    return c == 0 ? v.x : (c == 1 ? v.y : v.z);
}

// gAverage(nf), serial: gSum over the faces, divided by their count
vector averageOf(const std::vector<vector>& v)
{
    vector s{0, 0, 0};
    for (const vector& x : v)
    {
        s.x += x.x;
        s.y += x.y;
        s.z += x.z;
    }
    const scalar n = static_cast<scalar>(v.size());
    return vector{s.x/n, s.y/n, s.z/n};
}

} // namespace

IntegralScaleBox::IntegralScaleBox(
    const Spec& spec,
    label seed)
    : spec_(spec),
      rnd_(seed)
{
    // IntegralScaleBox.C:571-587
    scalar minL = spec_.L[0];
    for (const scalar l : spec_.L)
    {
        minL = std::min(minL, l);
    }
    if (minL < ofROOTVSMALL)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: Integral scale set contains a very small input "
                                 "(IntegralScaleBox.C:573-579)");
    }
    if (std::min(spec_.nx, spec_.ny) <= 0)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: Number of faces on box inlet plane has non-positive "
                                 "input (IntegralScaleBox.C:581-587)");
    }
}

std::array<scalar, 9> IntegralScaleBox::convert(scalar deltaT) const
{
    // IntegralScaleBox.C:393-412: the streamwise time scales in time steps, the lateral lengths in plane cells
    std::array<scalar, 9> Ls = spec_.L;
    for (int dir = 0; dir < 3; ++dir)
    {
        Ls[dir] /= deltaT;
        Ls[dir + 3] /= deltaX_;
        Ls[dir + 6] /= deltaY_;
    }
    return Ls;
}

void IntegralScaleBox::calcC1C2(scalar deltaT)
{
    // calcC1, calcC2 (tensor L): the first row of the converted scales, Lxu Lxv Lxw
    const std::array<scalar, 9> Ls = convert(deltaT);
    constexpr scalar c1 = -0.25*pi;
    constexpr scalar c2 = -0.5*pi;
    C1_ = vector{std::exp(c1/Ls[0]), std::exp(c1/Ls[1]), std::exp(c1/Ls[2])};
    C2_ = vector{std::sqrt(scalar(1) - std::exp(c2/Ls[0])),
                 std::sqrt(scalar(1) - std::exp(c2/Ls[1])),
                 std::sqrt(scalar(1) - std::exp(c2/Ls[2]))};
}

void IntegralScaleBox::initialise(
    const PatchData& p,
    scalar deltaT)
{
    // the coordinate system: the dictionary's (coordinateSystem::NewIfPresent, IntegralScaleBox.C:53-56) or, without one,
    // calcCoordinateSystem() (IntegralScaleBox.C:57-95): the patch normal into the domain, the axis of its smallest
    // component made orthogonal to it, then cartesian(Zero, nf ^ e2, nf) -- axes(e3, e1), order E3_E1. Either way the
    // rotation is axes::rotation (axesRotation.C:68-153)
    vector axis1;
    vector axis2;
    int order;
    if (spec_.hasCsys)
    {
        origin_ = spec_.origin;
        axis1 = spec_.axis1;
        axis2 = spec_.axis2;
        order = spec_.order;
    }
    else
    {
        const vector avg = averageOf(p.nf);
        const vector nf = normalised(vector{-avg.x, -avg.y, -avg.z});
        int minCmpt = 0;
        scalar minMag = std::fabs(cmptOf(nf, 0));
        for (int c = 1; c < 3; ++c)
        {
            const scalar s = std::fabs(cmptOf(nf, c));
            if (s < minMag)
            {
                minMag = s;
                minCmpt = c;
            }
        }
        vector e2{0, 0, 0};
        if (minCmpt == 0)
        {
            e2.x = 1;
        }
        else if (minCmpt == 1)
        {
            e2.y = 1;
        }
        else
        {
            e2.z = 1;
        }
        const scalar nfe2 = dotOf(nf, e2);
        e2 = vector{e2.x - nfe2*nf.x, e2.y - nfe2*nf.y, e2.z - nfe2*nf.z};
        origin_ = vector{0, 0, 0};
        axis1 = crossOf(nf, e2);   // e3
        axis2 = nf;                // e1
        order = 2;
    }
    const scalar magAxis1 = magOf(axis1);
    if (magAxis1 < ofROOTVSMALL)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: Dominant coordinate axis cannot have zero length "
                                 "(axesRotation.C:78-84)");
    }
    const vector ax1{axis1.x/magAxis1, axis1.y/magAxis1, axis1.z/magAxis1};
    vector ax2 = axis2;
    if (magOf(axis2) < ofROOTVSMALL)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: a zero second axis, for which OpenFOAM guesses one "
                                 "(axesRotation.C:89-93); not ported");
    }
    const scalar a21 = dotOf(ax2, ax1);
    ax2 = vector{ax2.x - a21*ax1.x, ax2.y - a21*ax1.y, ax2.z - a21*ax1.z};   // removeCollinear
    const scalar magAxis2 = magOf(ax2);
    if (magAxis2 < 1.0e-15)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: axis1, axis2 appear to be co-linear; OpenFOAM "
                                 "guesses an axis (axesRotation.C:99-119), not ported");
    }
    ax2 = vector{ax2.x/magAxis2, ax2.y/magAxis2, ax2.z/magAxis2};
    if (order == 0)
    {
        e1_ = ax1;
        e2_ = ax2;
        e3_ = crossOf(ax1, ax2);
    }
    else if (order == 1)
    {
        e1_ = crossOf(ax1, ax2);
        e2_ = ax1;
        e3_ = ax2;
    }
    else
    {
        e1_ = ax2;
        e2_ = crossOf(ax1, ax2);
        e3_ = ax1;
    }

    // calcBoundBox(): the patch points in the local system, invTransform = (v & R), and their span and minimum
    bool first = true;
    vector lo{0, 0, 0};
    vector hi{0, 0, 0};
    for (const vector& gp : p.points)
    {
        // invTransform(rot, global - origin) = (v & R): each local component is v dotted with a column, in the order
        // Vector & Tensor sums it
        const vector g{gp.x - origin_.x, gp.y - origin_.y, gp.z - origin_.z};
        const vector l{g.x*e1_.x + g.y*e1_.y + g.z*e1_.z,
                       g.x*e2_.x + g.y*e2_.y + g.z*e2_.z,
                       g.x*e3_.x + g.y*e3_.y + g.z*e3_.z};
        if (first)
        {
            lo = l;
            hi = l;
            first = false;
        }
        else
        {
            lo = vector{std::min(lo.x, l.x), std::min(lo.y, l.y), std::min(lo.z, l.z)};
            hi = vector{std::max(hi.x, l.x), std::max(hi.y, l.y), std::max(hi.z, l.z)};
        }
    }
    bbSpan_ = vector{hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
    bbMin_ = lo;

    // calcDelta()
    deltaX_ = bbSpan_.y/static_cast<scalar>(spec_.nx);
    deltaY_ = bbSpan_.z/static_cast<scalar>(spec_.ny);

    const std::array<scalar, 9> Ls = convert(deltaT);
    const int j0 = spec_.fsm ? 3 : 0;

    // calcSpans() (IntegralScaleBox.C:129-158)
    const label slice[3] = {1, spec_.nx, spec_.ny};
    spans_.fill(1);
    for (int i = j0; i < 9; ++i)
    {
        const label n = static_cast<label>(std::ceil(Ls[i]));
        spans_[i] = slice[i/3] + 4*n;
    }

    // calcKernel() (IntegralScaleBox.C:162-246)
    for (int dir = 0; dir < 9; ++dir)
    {
        kernel_[dir] = std::vector<scalar>(1, scalar(1));
    }
    for (int dir = j0; dir < 9; ++dir)
    {
        const label n = static_cast<label>(std::ceil(Ls[dir]));
        const label twiceN = 4*n;
        std::vector<scalar>& k = kernel_[dir];
        k.assign(static_cast<std::size_t>(twiceN + 1), scalar(0));
        scalar v = -2*scalar(n);
        for (scalar& e : k)
        {
            e = v;
            v += 1;
        }
        std::vector<scalar> kTemp(k);
        scalar kSum = 0;
        const scalar C = -0.5*pi;
        // CONTROL BRAE_CONTROL_DFM_KERNEL_SWAPPED=1: the other kernel's formula
        static const bool kernelSwapped = std::getenv("BRAE_CONTROL_DFM_KERNEL_SWAPPED") != nullptr;
        if (spec_.gaussian != kernelSwapped)
        {
            const scalar nSqr = static_cast<scalar>(n*n);
            for (scalar& e : kTemp)
            {
                const scalar x = std::exp(C*(e*e)/nSqr);
                e = x*x;
            }
            scalar s = 0;
            for (const scalar e : kTemp)
            {
                s += e;
            }
            kSum = std::sqrt(s);
            for (scalar& e : k)
            {
                e = std::exp(C*(e*e)/nSqr)/kSum;
            }
        }
        else
        {
            const scalar nS = static_cast<scalar>(n);
            for (scalar& e : kTemp)
            {
                const scalar x = std::exp(C*std::fabs(e)/nS);
                e = x*x;
            }
            scalar s = 0;
            for (const scalar e : kTemp)
            {
                s += e;
            }
            kSum = std::sqrt(s);
            for (scalar& e : k)
            {
                e = std::exp(C*std::fabs(e)/nS)/kSum;
            }
        }
    }

    // calcBox() (IntegralScaleBox.C:250-286): each component's box filled in turn
    for (int dir = 0; dir < 3; ++dir)
    {
        const std::size_t sz = static_cast<std::size_t>(spans_[dir])*static_cast<std::size_t>(spans_[dir + 3])
                              *static_cast<std::size_t>(spans_[dir + 6]);
        if (sz > static_cast<std::size_t>(1e8))
        {
            std::printf("  NOTICE turbulentDigitalFilterInlet: Size of random-number set is relatively high: size = %zu. "
                        "Please consider to use the forward-stepwise method.\n", sz);
        }
        box_[dir].resize(sz);
        for (scalar& e : box_[dir])
        {
            e = rnd_.GaussNormal();
        }
    }

    // calcPatchPoints(), calcPatchFaces() (IntegralScaleBox.C:290-349): the virtual plane in local coordinates, then
    // globalPosition = (R & l) + origin
    vPoints_.clear();
    for (label j = 0; j <= spec_.ny; ++j)
    {
        for (label i = 0; i <= spec_.nx; ++i)
        {
            const vector l{bbMin_.x,
                           bbMin_.y + static_cast<scalar>(i)*deltaX_,
                           bbMin_.z + static_cast<scalar>(j)*deltaY_};
            const vector g{e1_.x*l.x + e2_.x*l.y + e3_.x*l.z,
                           e1_.y*l.x + e2_.y*l.y + e3_.y*l.z,
                           e1_.z*l.x + e2_.z*l.y + e3_.z*l.z};
            vPoints_.push_back(vector{g.x + origin_.x, g.y + origin_.y, g.z + origin_.z});
        }
    }
    vFaces_.clear();
    for (label j = 0; j < spec_.ny; ++j)
    {
        for (label i = 0; i < spec_.nx; ++i)
        {
            const label k = j*(spec_.nx + 1) + i;
            vFaces_.push_back({k, k + (spec_.nx + 1), k + (spec_.nx + 2), k + 1});
        }
    }

    if (spec_.fsm)
    {
        calcC1C2(deltaT);
        slice_.assign(p.nf.size(), vector{0, 0, 0});
    }
}

void IntegralScaleBox::shift()
{
    // inplaceRotateList(slice, sliceSpan): a right rotation by the span of one slice (ListOpsTemplates.C:1057-1075)
    for (int dir = 0; dir < 3; ++dir)
    {
        std::vector<scalar>& b = box_[dir];
        const label len = static_cast<label>(b.size());
        const label sliceSpan = spans_[dir + 3]*spans_[dir + 6];
        label n = (len - sliceSpan) % len;
        if (n < 0)
        {
            n += len;
        }
        // CONTROL BRAE_CONTROL_DFM_SHIFT_LEFT=1: the box rotated the other way, the newest slice made the oldest. The kernel
        // is symmetric, so this moves the instantaneous field and not its statistics. CONTROL BRAE_CONTROL_DFM_NO_SHIFT=1:
        // not rotated at all, the front slice alone renewed -- the time correlation lost
        static const bool shiftLeft = std::getenv("BRAE_CONTROL_DFM_SHIFT_LEFT") != nullptr;
        static const bool noShift = std::getenv("BRAE_CONTROL_DFM_NO_SHIFT") != nullptr;
        if (shiftLeft)
        {
            n = sliceSpan % len;
        }
        if (noShift)
        {
            n = 0;
        }
        std::rotate(b.begin(), b.begin() + n, b.end());
    }
}

void IntegralScaleBox::refill()
{
    // the front slice, from new random numbers, each component in turn (IntegralScaleBox.C:691-706)
    for (int dir = 0; dir < 3; ++dir)
    {
        std::vector<scalar>& b = box_[dir];
        const label sliceSpan = spans_[dir + 3]*spans_[dir + 6];
        for (label i = 0; i < sliceSpan; ++i)
        {
            b[static_cast<std::size_t>(i)] = rnd_.GaussNormal();
        }
    }
}

std::vector<vector> IntegralScaleBox::convolve() const
{
    // IntegralScaleBox.C:710-845, transcribed loop for loop: the sums run in OpenFOAM's order
    const label nOut = spec_.nx*spec_.ny;
    std::vector<vector> outFld(static_cast<std::size_t>(nOut), vector{0, 0, 0});
    for (int dir = 0; dir < 3; ++dir)
    {
        const std::vector<scalar>& in = box_[dir];
        std::vector<scalar> out(static_cast<std::size_t>(nOut), scalar(0));
        const std::vector<scalar>& kernel1 = kernel_[dir];
        const std::vector<scalar>& kernel2 = kernel_[dir + 3];
        const std::vector<scalar>& kernel3 = kernel_[dir + 6];
        const label szkernel1 = static_cast<label>(kernel1.size());
        const label szkernel2 = static_cast<label>(kernel2.size());
        const label szkernel3 = static_cast<label>(kernel3.size());
        const label sz1 = spans_[dir];
        const label sz2 = spans_[dir + 3];
        const label sz3 = spans_[dir + 6];
        const label sz23 = sz2*sz3;
        const label sz123 = sz1*sz23;
        const label validSlice2 = sz2 - (szkernel2 - 1);
        const label validSlice3 = sz3 - (szkernel3 - 1);

        // along the first direction (e2)
        std::vector<scalar> tmp(static_cast<std::size_t>(sz123), scalar(0));
        {
            const label filterCentre = szkernel2/2;
            const label endIndex = sz2 - filterCentre;
            label i0 = 0;
            label i1 = 0;
            for (label i = 0; i < sz1; ++i)
            {
                for (label j = 0; j < sz3; ++j)
                {
                    i1 += filterCentre;
                    for (label k = filterCentre; k < endIndex; ++k)
                    {
                        label q = 0;
                        for (label p = szkernel2 - 1; p >= 0; --p, ++q)
                        {
                            tmp[static_cast<std::size_t>(i1)] += in[static_cast<std::size_t>(i0 + q)]*kernel2[p];
                        }
                        ++i0;
                        ++i1;
                    }
                    i0 += 2*filterCentre;
                    i1 += filterCentre;
                }
            }
        }

        // along the second direction (e3)
        {
            const std::vector<scalar> tmp2(tmp);
            const label filterCentre = szkernel3/2;
            const label endIndex = sz3 - filterCentre;
            label i1 = 0;
            label i2 = 0;
            for (label i = 0; i < sz1; ++i)
            {
                const label sl = i*sz23;
                for (label j = 0; j < sz2; ++j)
                {
                    i1 = j + sl;
                    i2 = i1;
                    for (label k = 0; k < endIndex - filterCentre; ++k)
                    {
                        tmp[static_cast<std::size_t>(i1)] = 0;
                        for (label p = szkernel3 - 1, q = 0; p >= 0; --p, ++q)
                        {
                            tmp[static_cast<std::size_t>(i1)] += tmp2[static_cast<std::size_t>(i2 + q*sz2)]*kernel3[p];
                        }
                        i1 += sz2;
                        i2 += sz2;
                    }
                    i1 += (sz2 + filterCentre);
                    i2 += (sz2 + filterCentre);
                }
            }
        }

        // along the third direction (streamwise)
        {
            label i1 = (szkernel2 - 1)/2;
            label i2 = (szkernel2 - 1)/2;
            label i3 = 0;
            for (label i = 0; i < validSlice3; ++i)
            {
                for (label j = 0; j < validSlice2; ++j)
                {
                    scalar sum = 0;
                    i1 = i2 + j;
                    for (label k = szkernel1 - 1; k >= 0; --k)
                    {
                        sum += tmp[static_cast<std::size_t>(i1)]*kernel1[k];
                        i1 += sz23;
                    }
                    out[static_cast<std::size_t>(i3)] = sum;
                    ++i3;
                }
                i2 += sz2;
            }
        }

        for (label f = 0; f < nOut; ++f)
        {
            const scalar o = out[static_cast<std::size_t>(f)];
            vector& r = outFld[static_cast<std::size_t>(f)];
            if (dir == 0)
            {
                r.x = o;
            }
            else if (dir == 1)
            {
                r.y = o;
            }
            else
            {
                r.z = o;
            }
        }
    }
    return outFld;
}

void IntegralScaleBox::correlate(
    std::vector<vector>& fld,
    scalar deltaT,
    bool adjustTimeStep)
{
    // updateC1C2() (IntegralScaleBox.C:466-473)
    if (adjustTimeStep)
    {
        calcC1C2(deltaT);
    }
    // slice*C1 + fld*C2, component by component, then the result kept
    for (std::size_t i = 0; i < fld.size(); ++i)
    {
        const vector s = slice_[i];
        vector& f = fld[i];
        f = vector{s.x*C1_.x + f.x*C2_.x, s.y*C1_.y + f.y*C2_.y, s.z*C1_.z + f.z*C2_.z};
    }
    slice_ = fld;
}

Generator::Generator(
    const Spec& spec,
    label seed,
    std::vector<vector> mean,
    std::vector<symmTensor> R)
    : box_(spec, seed),
      mean_(std::move(mean)),
      R_(std::move(R))
{
    checkStresses(R_);
}

void Generator::initialise(
    const PatchData& p,
    scalar deltaT)
{
    // initialisePatch(): the box, the AMI from the patch (source) to the virtual plane (target), the patch normal
    box_.initialise(p, deltaT);
    ami::Patch tgt;
    tgt.faces = box_.virtualFaces();
    tgt.points = &box_.virtualPoints();
    ami_ = ami::faceAreaWeight(p.faces, tgt, nullptr, nullptr, /*reverseTarget=*/true);
    // calcPatchNormal() (turbulentDigitalFilterInletFvPatchField.C:36-55)
    const vector avg = averageOf(p.nf);
    vector patchNormal{-avg.x, -avg.y, -avg.z};
    scalar error = 0;
    for (const vector& n : p.nf)
    {
        const vector d{patchNormal.x + n.x, patchNormal.y + n.y, patchNormal.z + n.z};
        error = std::max(error, d.x*d.x + d.y*d.y + d.z*d.z);
    }
    if (error > 1.0e-15)
    {
        std::printf("  NOTICE turbulentDigitalFilterInlet: the patch is not planar (turbulentDigitalFilterInletFvPatchField.C:"
                    "44-51 warns the same)\n");
    }
    patchNormal_ = normalised(patchNormal);
    Sf_ = p.Sf;
    magSf_ = p.magSf;
    if (mean_.size() != magSf_.size() || R_.size() != magSf_.size())
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: the mean or R does not hold one value per face");
    }
    initialised_ = true;
}

void Generator::mapL(
    std::vector<vector>& fld,
    scalar deltaT,
    bool adjustTimeStep)
{
    const std::vector<vector> sourceFld = box_.convolve();
    box_.shift();
    box_.refill();
    // interpolateToSource with multiplyWeightedOp<plusEqOp>: each face's sum onto the zero it holds, in address order
    for (std::size_t f = 0; f < fld.size(); ++f)
    {
        const std::vector<label>& addr = ami_.srcAddress[f];
        const std::vector<scalar>& w = ami_.srcWeights[f];
        vector& x = fld[f];
        for (std::size_t i = 0; i < addr.size(); ++i)
        {
            const vector& y = sourceFld[static_cast<std::size_t>(addr[i])];
            const vector wy{w[i]*y.x, w[i]*y.y, w[i]*y.z};
            x = vector{x.x + wy.x, x.y + wy.y, x.z + wy.z};
        }
    }
    // CONTROL BRAE_CONTROL_DFM_FSM_NO_CORRELATE=1: the forward-stepwise method without its correlation to the last step
    static const bool noCorrelate = std::getenv("BRAE_CONTROL_DFM_FSM_NO_CORRELATE") != nullptr;
    if (box_.fsm() && !noCorrelate)
    {
        box_.correlate(fld, deltaT, adjustTimeStep);
    }
}

void Generator::mapR(std::vector<vector>& fld) const
{
    // the Lund-Wu-Squires transformation (KSJ:Eq. 5), then each face's fluctuation through it.
    // CONTROL BRAE_CONTROL_DFM_LUND_DIAGONAL=1: the stresses' off-diagonal dropped
    static const bool lundDiagonal = std::getenv("BRAE_CONTROL_DFM_LUND_DIAGONAL") != nullptr;
    for (std::size_t i = 0; i < fld.size(); ++i)
    {
        symmTensor r = R_[i];
        if (lundDiagonal)
        {
            r.xy = 0;
            r.xz = 0;
            r.yz = 0;
        }
        r.xx = std::sqrt(r.xx);
        r.xy /= r.xx;
        r.xz /= r.xx;
        r.yy = std::sqrt(r.yy - r.xy*r.xy);
        r.yz = (r.yz - r.xy*r.xz)/r.yy;
        r.zz = std::sqrt(r.zz - r.xz*r.xz - r.yz*r.yz);
        vector& u = fld[i];
        u.z = u.x*r.xz + u.y*r.yz + u.z*r.zz;
        u.y = u.x*r.xy + u.y*r.yy;
        u.x = u.x*r.xx;
    }
}

void Generator::mapMean(std::vector<vector>& fld) const
{
    // the flow-rate correction (KCX:Eq. 8): bulk = gSum(mean*magSf)/(gSum(magSf) + ROOTVSMALL),
    // correct = gSum((bulk & patchNormal)*magSf)/gSum(mean & -Sf)
    vector sumMA{0, 0, 0};
    scalar sumA = 0;
    for (std::size_t i = 0; i < mean_.size(); ++i)
    {
        const vector ma{mean_[i].x*magSf_[i], mean_[i].y*magSf_[i], mean_[i].z*magSf_[i]};
        sumMA = vector{sumMA.x + ma.x, sumMA.y + ma.y, sumMA.z + ma.z};
        sumA += magSf_[i];
    }
    const scalar den = sumA + ofROOTVSMALL;
    const vector bulk{sumMA.x/den, sumMA.y/den, sumMA.z/den};
    const scalar bn = dotOf(bulk, patchNormal_);
    scalar num = 0;
    scalar flux = 0;
    for (std::size_t i = 0; i < mean_.size(); ++i)
    {
        num += bn*magSf_[i];
        const vector mSf{-Sf_[i].x, -Sf_[i].y, -Sf_[i].z};
        flux += dotOf(mean_[i], mSf);
    }
    const scalar correct = num/flux;
    for (std::size_t i = 0; i < fld.size(); ++i)
    {
        vector& u = fld[i];
        u = vector{u.x + mean_[i].x, u.y + mean_[i].y, u.z + mean_[i].z};
        u = vector{u.x*correct, u.y*correct, u.z*correct};
    }
}

std::vector<vector> Generator::values(
    scalar deltaT,
    bool adjustTimeStep)
{
    if (!initialised_)
    {
        throw std::runtime_error("brae: turbulentDigitalFilterInlet: values() before initialise()");
    }
    std::vector<vector> fld(magSf_.size(), vector{0, 0, 0});
    mapL(fld, deltaT, adjustTimeStep);
    mapR(fld);
    mapMean(fld);
    return fld;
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

} // namespace dfm
} // namespace cpu
} // namespace brae
