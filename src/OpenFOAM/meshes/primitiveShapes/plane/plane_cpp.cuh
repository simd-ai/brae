#pragma once
// OpenFOAM's plane: a point (origin) and a unit normal, read from a dictionary in every form plane(dict) reads, and the
// two questions a searchablePlane asks of it -- the nearest point and the line intersection. The host reference.
//
// provenance:
//   openfoam: src/OpenFOAM/meshes/primitiveShapes/plane/plane.C:35-54 (makeUnitNormal), :57-87 (calcFromCoeffs),
//                 :90-117 (calcFromEmbeddedPoints), :177-235 (the dictionary constructor), :299-308 (normalIntersect)
//             src/OpenFOAM/meshes/primitiveShapes/plane/planeI.H:63-66 (nearestPoint)
//             src/OpenFOAM/meshes/primitiveShapes/plane/plane.H:261-264 (lineIntersect)
//             src/OpenFOAM/primitives/Scalar/Scalar.H:457-467 (stabilise)
//   tests:    tests/bc_rows/rows_point.py b_surface_displacement -- interFoam's surfaceDisplacement row, one arm per
//             planeType, against OpenFOAM v2412.
//
// EVERY OPERATION IN OpenFOAM's ORDER: the normal is divided by its magnitude component by component
// (Vector::operator/=), the origin of three embedded points is their sum over three, the intersection parameter is the
// signed distance over the stabilised projection of the line -- so a point a surface returns is OpenFOAM's to the bit.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class Plane
{
public:
    // plane(const dictionary&): `planeType` pointAndNormal, planeEquation or embeddedPoints, or none (then `point` and
    // `normal` in an optional pointAndNormalDict). `who` names the dictionary in a refusal
    static Plane fromDict(
        const FoamDict& d,
        const std::string& who)
    {
        Plane p;
        const std::string planeType = d.wordOr("planeType", "");
        if (planeType.empty())
        {
            // dict.optionalSubDict("pointAndNormalDict") (plane.C:187-192)
            const FoamDict& c = *d.optionalSubDict("pointAndNormalDict");
            p.origin_ = requiredPoint(c, "point", "", who);
            p.normal_ = requiredPoint(c, "normal", "", who);
            p.makeUnitNormal(who);
        }
        else if (planeType == "pointAndNormal")
        {
            // getCompat: the 1612 names basePoint and normalVector are read when the new ones are absent
            // (plane.C:196-201)
            const FoamDict* c = d.subDict("pointAndNormalDict");
            if (!c)
            {
                throw std::runtime_error(who + ": planeType pointAndNormal has no pointAndNormalDict; OpenFOAM reads "
                                         "it with subDict (plane.C:196).");
            }
            p.origin_ = requiredPoint(*c, "point", "basePoint", who);
            p.normal_ = requiredPoint(*c, "normal", "normalVector", who);
            p.makeUnitNormal(who);
        }
        else if (planeType == "planeEquation")
        {
            const FoamDict* c = d.subDict("planeEquationDict");
            if (!c)
            {
                throw std::runtime_error(who + ": planeType planeEquation has no planeEquationDict; OpenFOAM reads "
                                         "it with subDict (plane.C:205).");
            }
            p.calcFromCoeffs(
                requiredCoeff(*c, "a", who),
                requiredCoeff(*c, "b", who),
                requiredCoeff(*c, "c", who),
                requiredCoeff(*c, "d", who),
                who);
        }
        else if (planeType == "embeddedPoints")
        {
            const FoamDict* c = d.subDict("embeddedPointsDict");
            if (!c)
            {
                throw std::runtime_error(who + ": planeType embeddedPoints has no embeddedPointsDict; OpenFOAM reads "
                                         "it with subDict (plane.C:218).");
            }
            p.calcFromEmbeddedPoints(
                requiredPoint(*c, "point1", "", who),
                requiredPoint(*c, "point2", "", who),
                requiredPoint(*c, "point3", "", who),
                who);
        }
        else
        {
            throw std::runtime_error(who + ": invalid planeType `" + planeType + "`; OpenFOAM reads planeEquation, "
                                     "embeddedPoints and pointAndNormal (plane.C:228-233).");
        }
        return p;
    }

    const vector& normal() const
    {
        return normal_;
    }

    const vector& origin() const
    {
        return origin_;
    }

    // p - normal*((p - origin) & normal)
    vector nearestPoint(const vector& p) const
    {
        return p - normal_*dot(p - origin_, normal_);
    }

    // normalIntersect(start, dir): ((origin - start) & normal)/stabilise(dir & normal, VSMALL)
    scalar normalIntersect(
        const vector& pnt0,
        const vector& dir) const
    {
        const scalar d = dot(dir, normal_);
        const scalar denom = d >= 0 ? d + VSMALL_ : d - VSMALL_;
        return dot(origin_ - pnt0, normal_)/denom;
    }

private:
    // doubleScalarVSMALL (doubleScalar.H:64)
    static constexpr scalar VSMALL_ = 1.0e-300;

    static vector requiredPoint(
        const FoamDict& d,
        const std::string& key,
        const std::string& compat,
        const std::string& who)
    {
        std::string k = key;
        if (!d.find(k) && !compat.empty() && d.find(compat))
        {
            k = compat;
        }
        const std::vector<scalar> c = d.scalarListOr(k, {});
        if (!d.find(k) || c.size() != 3)
        {
            throw std::runtime_error(who + ": the plane's `" + key + "` is missing or not a point; OpenFOAM reads it "
                                     "with get<point> (plane.C:177-226).");
        }
        return vector{c[0], c[1], c[2]};
    }

    static scalar requiredCoeff(
        const FoamDict& d,
        const std::string& key,
        const std::string& who)
    {
        const std::vector<std::string>* t = d.find(key);
        if (!t || t->size() != 1)
        {
            throw std::runtime_error(who + ": planeEquationDict's `" + key + "` is missing or not a number; OpenFOAM "
                                     "reads it with get<scalar> (plane.C:207-213).");
        }
        return foamReadScalar(t->front());
    }

    // makeUnitNormal(caller, true): a normal shorter than VSMALL stops OpenFOAM
    void makeUnitNormal(const std::string& who)
    {
        const scalar magNormal = mag(normal_);
        if (magNormal < VSMALL_)
        {
            throw std::runtime_error(who + ": the plane's normal has zero length; OpenFOAM stops (plane.C:43-48).");
        }
        normal_ = normal_/magNormal;
    }

    void calcFromCoeffs(
        scalar a,
        scalar b,
        scalar c,
        scalar d,
        const std::string& who)
    {
        if (std::abs(a) > VSMALL_)
        {
            origin_ = vector{-d/a, 0, 0};
        }
        else if (std::abs(b) > VSMALL_)
        {
            origin_ = vector{0, -d/b, 0};
        }
        else if (std::abs(c) > VSMALL_)
        {
            origin_ = vector{0, 0, -d/c};
        }
        else
        {
            throw std::runtime_error(who + ": every plane coefficient a, b, c is zero; OpenFOAM stops "
                                     "(plane.C:78-83).");
        }
        normal_ = vector{a, b, c};
        makeUnitNormal(who);
    }

    void calcFromEmbeddedPoints(
        const vector& point1,
        const vector& point2,
        const vector& point3,
        const std::string& who)
    {
        origin_ = (point1 + point2 + point3)/scalar(3);
        const vector line12 = point1 - point2;
        const vector line23 = point2 - point3;
        if (mag(line12) < VSMALL_ || mag(line23) < VSMALL_ || mag(point3 - point1) < VSMALL_)
        {
            throw std::runtime_error(who + ": two of the plane's embedded points coincide; OpenFOAM stops "
                                     "(plane.C:102-112).");
        }
        normal_ = cross(line12, line23);
        makeUnitNormal(who);
    }

    vector normal_{0, 0, 0};
    vector origin_{0, 0, 0};
};

} // namespace brae
