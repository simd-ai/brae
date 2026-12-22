#include "sixdof_rigid_body_motion_cpp.cuh"

#include "fv_patch_field.cuh"
#include "septernion_cpp.cuh"
#include "spatial_algebra_cpp.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace brae {
namespace sixDoF {

namespace {

// OpenFOAM's double constants (doubleScalar.H:62-65)
constexpr scalar SMALL = 1.0e-15;
constexpr scalar ROOTSMALL = 3.0e-8;
constexpr scalar VSMALL = 1.0e-300;
constexpr scalar ROOTVSMALL = 1.0e-150;

const tensor IDENTITY{1, 0, 0, 0, 1, 0, 0, 0, 1};

// tensor & tensor and tensor & vector (TensorI.H:546-564, :1207-1214): RBD's transcription
tensor tdot(
    const tensor& a,
    const tensor& b)
{
    return RBD::tdot(a, b);
}

vector tdotv(
    const tensor& t,
    const vector& v)
{
    return RBD::tdotv(t, v);
}

// vector & tensor (TensorI.H:1225-1233)
vector vdott(
    const vector& v,
    const tensor& t)
{
    return dot(v, t);
}

// mag(tensor): sqrt of the nine squares summed in component order (VectorSpaceI.H:464-472)
scalar magT(const tensor& t)
{
    scalar ms = t.xx*t.xx;
    ms += t.xy*t.xy;
    ms += t.xz*t.xz;
    ms += t.yx*t.yx;
    ms += t.yy*t.yy;
    ms += t.yz*t.yz;
    ms += t.zx*t.zx;
    ms += t.zy*t.zy;
    ms += t.zz*t.zz;
    return std::sqrt(ms);
}

// Scalar.H:236-239 and :285-288
scalar signOf(scalar s)
{
    return (s >= 0) ? 1 : -1;
}

bool equalTo(
    scalar a,
    scalar b)
{
    return std::fabs(a - b) <= VSMALL;
}

// Vector::normalise(ROOTVSMALL) (VectorI.H:121-138)
vector normalised(const vector& v)
{
    const scalar s = mag(v);
    if (s < ROOTVSMALL)
    {
        return vector{0, 0, 0};
    }
    return v/s;
}

// Vector::removeCollinear (VectorI.H:143-147): v -= (v & unitVec)*unitVec
vector removeCollinear(
    const vector& v,
    const vector& unitVec)
{
    vector r = v;
    r -= dot(r, unitVec)*unitVec;
    return r;
}

// rotationTensor(n1, n2) (transform.H:50-81). s*I is a SphericalTensor, (1 - s)*sqr(n3)/magSqrN3 a SymmTensor --
// sqr(n3) its six products, scaled then divided component by component -- their sum adds s to the diagonal, and
// (n2*n1 - n1*n2) is the difference of two outer products, added last.
tensor rotationTensor(
    const vector& n1,
    const vector& n2)
{
    const scalar s = dot(n1, n2);
    const vector n3 = cross(n1, n2);
    const scalar magSqrN3 = magSqr(n3);
    if (magSqrN3 > SMALL)
    {
        const scalar f = 1 - s;
        const scalar sxx = f*(n3.x*n3.x)/magSqrN3;
        const scalar sxy = f*(n3.x*n3.y)/magSqrN3;
        const scalar sxz = f*(n3.x*n3.z)/magSqrN3;
        const scalar syy = f*(n3.y*n3.y)/magSqrN3;
        const scalar syz = f*(n3.y*n3.z)/magSqrN3;
        const scalar szz = f*(n3.z*n3.z)/magSqrN3;
        const tensor skewPart = outer(n2, n1) - outer(n1, n2);
        return tensor{
            (s + sxx) + skewPart.xx, sxy + skewPart.xy, sxz + skewPart.xz,
            sxy + skewPart.yx, (s + syy) + skewPart.yy, syz + skewPart.yz,
            sxz + skewPart.zx, syz + skewPart.zy, (s + szz) + skewPart.zz};
    }
    else if (s < 0)
    {
        // I + 2*n1*n2: (2*n1)*n2, the outer product of the scaled vector
        const tensor m = outer(2*n1, n2);
        return tensor{1 + m.xx, m.xy, m.xz, m.yx, 1 + m.yy, m.yz, m.zx, m.zy, 1 + m.zz};
    }
    return IDENTITY;
}

// rotationTensorX/Y/Z (sixDoFRigidBodyMotionI.H:31-70)
tensor rotationTensorX(scalar phi)
{
    return tensor{1, 0, 0, 0, std::cos(phi), -std::sin(phi), 0, std::sin(phi), std::cos(phi)};
}

tensor rotationTensorY(scalar phi)
{
    return tensor{std::cos(phi), 0, std::sin(phi), 0, 1, 0, -std::sin(phi), 0, std::cos(phi)};
}

tensor rotationTensorZ(scalar phi)
{
    return tensor{std::cos(phi), -std::sin(phi), 0, std::sin(phi), std::cos(phi), 0, 0, 0, 1};
}

// the numbers of an entry; `key` absent gives an empty list
std::vector<scalar> numbers(
    const FoamDict& d,
    const std::string& key)
{
    return d.scalarListOr(key, {});
}

vector requiredVector(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<scalar> c = numbers(d, key);
    if (!d.found(key) || c.size() != 3)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing or not a vector; OpenFOAM reads it with a "
                                 "mandatory lookup.");
    }
    return vector{c[0], c[1], c[2]};
}

vector optionalVector(
    const FoamDict& d,
    const std::string& key,
    const vector& deflt,
    const std::string& who)
{
    if (!d.found(key))
    {
        return deflt;
    }
    return requiredVector(d, key, who);
}

tensor requiredTensor(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<scalar> c = numbers(d, key);
    if (!d.found(key) || c.size() != 9)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing or not a tensor of nine components.");
    }
    return tensor{c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]};
}

tensor optionalTensor(
    const FoamDict& d,
    const std::string& key,
    const tensor& deflt,
    const std::string& who)
{
    if (!d.found(key))
    {
        return deflt;
    }
    return requiredTensor(d, key, who);
}

scalar requiredScalar(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    if (!t || t->size() != 1)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing or not a number; OpenFOAM reads it with a "
                                 "mandatory lookup.");
    }
    char* end = nullptr;
    const scalar v = std::strtod(t->front().c_str(), &end);
    if (end == t->front().c_str() || *end != '\0')
    {
        throw std::runtime_error(who + ": `" + key + " " + t->front() + "` is not a number.");
    }
    return v;
}

scalar optionalScalar(
    const FoamDict& d,
    const std::string& key,
    scalar deflt,
    const std::string& who)
{
    if (!d.found(key))
    {
        return deflt;
    }
    return requiredScalar(d, key, who);
}

std::string requiredWord(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    if (!t || t->size() != 1)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing; OpenFOAM reads it with get<word>.");
    }
    return t->front();
}

// Function1<scalar>::New(name, dict) for the forms brae's Function1 carries: a bare value, `constant <v>` and an
// inline `table ( (t v) ... )`. Anything else -- a dictionary form, a tableFile, a sine -- is refused by name.
Function1 readScalarFunction1(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    if (!t || t->empty())
    {
        if (d.subDict(key))
        {
            throw std::runtime_error(who + ": `" + key + "` is a Function1 given as a dictionary; brae carries a "
                                     "constant and an inline table there.");
        }
        throw std::runtime_error(who + ": `" + key + "` is missing; OpenFOAM reads it with Function1::New.");
    }
    const std::string& head = t->front();
    char* end = nullptr;
    const scalar bare = std::strtod(head.c_str(), &end);
    if (t->size() == 1 && end != head.c_str() && *end == '\0')
    {
        return Function1::constant(bare);
    }
    if (head == "constant" && t->size() == 2)
    {
        const std::string& tok = (*t)[1];
        char* tokEnd = nullptr;
        const scalar v = std::strtod(tok.c_str(), &tokEnd);
        if (tokEnd == tok.c_str() || *tokEnd != '\0')
        {
            throw std::runtime_error(who + ": `" + key + " constant " + tok + "` is not a number.");
        }
        return Function1::constant(v);
    }
    if (head == "table")
    {
        const std::vector<scalar> c = numbers(d, key);
        std::vector<scalar> body = c;
        // `N( ... )`: a list size before the pairs
        if (body.size() % 2 == 1)
        {
            body.erase(body.begin());
        }
        if (body.size() < 2)
        {
            throw std::runtime_error(who + ": `" + key + " table` holds no (t value) pairs.");
        }
        std::vector<std::pair<scalar, scalar>> pts;
        for (std::size_t i = 0; i + 1 < body.size(); i += 2)
        {
            pts.emplace_back(body[i], body[i + 1]);
        }
        return Function1::table(std::move(pts));
    }
    throw std::runtime_error(who + ": `" + key + " " + head + "` is a Function1 brae does not carry here; a constant "
                             "and an inline table are.");
}

// Ostream::writeKeyword (Ostream.C:67-93): indent, the keyword, then spaces to column 16 of the entry (at least one)
std::string keywordText(
    const std::string& key,
    int indentLevel)
{
    std::string s(static_cast<std::size_t>(4*indentLevel), ' ');
    s += key;
    std::size_t nSpaces = 1;
    if (key.size() < 16)
    {
        nSpaces = 16 - key.size();
    }
    s += std::string(nSpaces, ' ');
    return s;
}

// A token of a dictionary entry as OpenFOAM writes it back: a label (an integer literal) as given, a floating-point
// number at the stream's precision, anything else (a word, a bracket) as given
std::string tokenText(
    const std::string& tok,
    int precision)
{
    if (tok.empty())
    {
        return tok;
    }
    std::size_t i = (tok[0] == '-' || tok[0] == '+') ? 1 : 0;
    bool digits = i < tok.size();
    for (std::size_t k = i; k < tok.size(); ++k)
    {
        if (tok[k] < '0' || tok[k] > '9')
        {
            digits = false;
        }
    }
    if (digits)
    {
        return tok;
    }
    char* end = nullptr;
    const scalar v = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() && *end == '\0')
    {
        return formatScalar(v, precision);
    }
    return tok;
}

// a dictionary's entries, written as dictionary::writeEntries does (keyword, tokens, `;`), leaves then
// sub-dictionaries
std::string dictEntriesText(
    const FoamDict& d,
    int precision,
    int indentLevel)
{
    std::ostringstream os;
    for (const auto& leaf : d.leaves)
    {
        os << keywordText(leaf.first, indentLevel);
        bool firstTok = true;
        for (const std::string& t : leaf.second)
        {
            if (!firstTok)
            {
                os << ' ';
            }
            os << tokenText(t, precision);
            firstTok = false;
        }
        os << ";\n";
    }
    const std::string pad(static_cast<std::size_t>(4*indentLevel), ' ');
    for (const auto& sub : d.subs)
    {
        os << pad << sub.first << "\n" << pad << "{\n" << dictEntriesText(sub.second, precision, indentLevel + 1)
           << pad << "}\n";
    }
    return os.str();
}

std::string scalarEntryText(
    const std::string& key,
    scalar s,
    int precision,
    int indentLevel)
{
    return keywordText(key, indentLevel) + formatScalar(s, precision) + ";\n";
}

std::string vectorEntryText(
    const std::string& key,
    const vector& v,
    int precision,
    int indentLevel)
{
    return keywordText(key, indentLevel) + formatVector(v, precision) + ";\n";
}

std::string tensorEntryText(
    const std::string& key,
    const tensor& t,
    int precision,
    int indentLevel)
{
    return keywordText(key, indentLevel) + formatTensor(t, precision) + ";\n";
}

std::string wordEntryText(
    const std::string& key,
    const std::string& w,
    int indentLevel)
{
    return keywordText(key, indentLevel) + w + ";\n";
}

// Ostream::beginBlock / endBlock (Ostream.C:97-121)
std::string beginBlockText(
    const std::string& key,
    int indentLevel)
{
    const std::string pad(static_cast<std::size_t>(4*indentLevel), ' ');
    return pad + key + "\n" + pad + "{\n";
}

std::string endBlockText(int indentLevel)
{
    return std::string(static_cast<std::size_t>(4*indentLevel), ' ') + "}\n";
}

// Function1<scalar>::writeData for the two forms read: Constant (Constant.C:116-122) `name constant v;`, and an inline
// table, which Table<Type>::writeData (Table.C:103-123) writes as `name table;` and a `nameCoeffs` block with the
// values
std::string function1Text(
    const std::string& key,
    const Function1& f,
    const std::vector<std::string>& tokens,
    int precision,
    int indentLevel)
{
    if (tokens.empty() || tokens.front() != "table")
    {
        return keywordText(key, indentLevel) + "constant " + formatScalar(f.value(0), precision) + ";\n";
    }
    std::ostringstream os;
    os << keywordText(key, indentLevel) << "table;\n";
    os << beginBlockText(key + "Coeffs", indentLevel);
    // UList::writeList (UListIO.C): a Tuple2 is not contiguous, so a list of more than one pair goes over lines --
    // newline, size, newline, `(`, each pair on its own line, `)`, newline -- and one pair or none on the line
    const auto pairText = [&](const std::pair<scalar, scalar>& e)
    {
        return "(" + formatScalar(e.first, precision) + " " + formatScalar(e.second, precision) + ")";
    };
    os << keywordText("values", indentLevel + 1);
    if (f.entries().size() <= 1)
    {
        os << f.entries().size() << '(';
        for (const auto& e : f.entries())
        {
            os << pairText(e);
        }
        os << ");\n";
    }
    else
    {
        os << '\n' << f.entries().size() << "\n(";
        for (const auto& e : f.entries())
        {
            os << '\n' << pairText(e);
        }
        os << "\n)\n;\n";
    }
    os << endBlockText(indentLevel);
    return os.str();
}

const char* constraintTypeName(ConstraintType t)
{
    switch (t)
    {
        case ConstraintType::axis:
            return "axis";
        case ConstraintType::line:
            return "line";
        case ConstraintType::orientation:
            return "orientation";
        case ConstraintType::plane:
            return "plane";
        case ConstraintType::point:
            return "point";
    }
    return "";
}

const char* restraintTypeName(RestraintType t)
{
    switch (t)
    {
        case RestraintType::linearAxialAngularSpring:
            return "linearAxialAngularSpring";
        case RestraintType::linearSpring:
            return "linearSpring";
        case RestraintType::sphericalAngularSpring:
            return "sphericalAngularSpring";
        case RestraintType::tabulatedAxialAngularSpring:
            return "tabulatedAxialAngularSpring";
        case RestraintType::linearDamper:
            return "linearDamper";
        case RestraintType::sphericalAngularDamper:
            return "sphericalAngularDamper";
        case RestraintType::linearSpringDamper:
            return "linearSpringDamper";
        case RestraintType::softWall:
            return "softWall";
    }
    return "";
}

// sixDoFRigidBodyMotionConstraint::New (ConstraintNew.C:33-63) and each type's read()
Constraint readConstraint(
    const std::string& name,
    const FoamDict& d,
    const vector& initialCentreOfMass,
    const std::string& who)
{
    const std::string w = who + ": constraint " + name;
    const std::string type = requiredWord(d, "sixDoFRigidBodyMotionConstraint", w);
    Constraint c;
    c.name = name;
    if (type == "axis")
    {
        // axis.C:234-312
        c.type = ConstraintType::axis;
        c.axis = normalised(requiredVector(d, "axis", w));
        if (mag(c.axis) < VSMALL)
        {
            throw std::runtime_error(w + ": the entry 'axis' cannot have zero length.");
        }
        if (d.found("thetaUnits"))
        {
            const std::string units = requiredWord(d, "thetaUnits", w);
            if (units == "degrees")
            {
                c.degrees = true;
            }
            else if (units == "radians")
            {
                c.degrees = false;
            }
            else
            {
                throw std::runtime_error(w + ": the units of thetaUnits can be either degrees or radians.");
            }
            c.maxCWTheta = readScalarFunction1(d, "maxClockwiseTheta", w);
            c.maxCCWTheta = readScalarFunction1(d, "maxCounterclockwiseTheta", w);
            c.maxCWThetaTokens = *d.find("maxClockwiseTheta");
            c.maxCCWThetaTokens = *d.find("maxCounterclockwiseTheta");
            c.limited = true;
            c.refQ = optionalTensor(d, "referenceOrientation", IDENTITY, w);
            if (std::fabs(magT(c.refQ) - std::sqrt(3.0)) > ROOTSMALL)
            {
                throw std::runtime_error(w + ": the entry 'referenceOrientation' is not a rotation tensor.");
            }
        }
    }
    else if (type == "line")
    {
        // line.C:99-128
        c.type = ConstraintType::line;
        c.centreOfRotation = optionalVector(d, "centreOfRotation", initialCentreOfMass, w);
        c.direction = requiredVector(d, "direction", w);
        const scalar magDir = mag(c.direction);
        if (magDir > VSMALL)
        {
            c.direction = c.direction/magDir;
        }
        else
        {
            throw std::runtime_error(w + ": line direction has zero length.");
        }
    }
    else if (type == "orientation")
    {
        c.type = ConstraintType::orientation;
    }
    else if (type == "plane")
    {
        // plane.C:99-115: the normal is NOT normalised
        c.type = ConstraintType::plane;
        c.centreOfRotation = optionalVector(d, "centreOfRotation", initialCentreOfMass, w);
        c.normal = requiredVector(d, "normal", w);
    }
    else if (type == "point")
    {
        c.type = ConstraintType::point;
        c.centreOfRotation = optionalVector(d, "centreOfRotation", initialCentreOfMass, w);
    }
    else
    {
        throw std::runtime_error(w + ": unknown sixDoFRigidBodyMotionConstraint type " + type + "; OpenFOAM v2412 "
                                 "builds axis, line, orientation, plane and point.");
    }
    return c;
}

// sixDoFRigidBodyMotionRestraint::New (RestraintNew.C:33-62) and each type's read()
Restraint readRestraint(
    const std::string& name,
    const FoamDict& d,
    const std::string& caseDir,
    const std::string& who)
{
    const std::string w = who + ": restraint " + name;
    const std::string type = requiredWord(d, "sixDoFRigidBodyMotionRestraint", w);
    Restraint r;
    r.name = name;
    auto readRefQ = [&]()
    {
        r.refQ = optionalTensor(d, "referenceOrientation", IDENTITY, w);
        if (std::fabs(magT(r.refQ) - std::sqrt(3.0)) > ROOTSMALL)
        {
            throw std::runtime_error(w + ": referenceOrientation is not a rotation tensor.");
        }
    };
    auto readAxis = [&]()
    {
        r.axis = requiredVector(d, "axis", w);
        const scalar magAxis = mag(r.axis);
        if (magAxis > VSMALL)
        {
            r.axis = r.axis/magAxis;
        }
        else
        {
            throw std::runtime_error(w + ": axis has zero length.");
        }
    };
    if (type == "linearAxialAngularSpring")
    {
        // linearAxialAngularSpring.C:147-184
        r.type = RestraintType::linearAxialAngularSpring;
        readRefQ();
        readAxis();
        r.stiffness = requiredScalar(d, "stiffness", w);
        r.damping = requiredScalar(d, "damping", w);
    }
    else if (type == "linearSpring")
    {
        // linearSpring.C:108-122
        r.type = RestraintType::linearSpring;
        r.anchor = requiredVector(d, "anchor", w);
        r.refAttachmentPt = requiredVector(d, "refAttachmentPt", w);
        r.stiffness = requiredScalar(d, "stiffness", w);
        r.damping = requiredScalar(d, "damping", w);
        r.restLength = requiredScalar(d, "restLength", w);
    }
    else if (type == "sphericalAngularSpring")
    {
        // sphericalAngularSpring.C:121-143
        r.type = RestraintType::sphericalAngularSpring;
        readRefQ();
        r.stiffness = requiredScalar(d, "stiffness", w);
        r.damping = requiredScalar(d, "damping", w);
    }
    else if (type == "tabulatedAxialAngularSpring")
    {
        // tabulatedAxialAngularSpring.C:148-203
        r.type = RestraintType::tabulatedAxialAngularSpring;
        readRefQ();
        readAxis();
        r.moment = std::make_shared<InterpolationTable<scalar>>(d, caseDir, w);
        r.momentDict = d;
        const std::string angleFormat = requiredWord(d, "angleFormat", w);
        if (angleFormat == "degrees" || angleFormat == "degree")
        {
            r.convertToDegrees = true;
        }
        else if (angleFormat == "radians" || angleFormat == "radian")
        {
            r.convertToDegrees = false;
        }
        else
        {
            throw std::runtime_error(w + ": angleFormat must be degree, degrees, radian or radians.");
        }
        r.damping = requiredScalar(d, "damping", w);
    }
    else if (type == "linearDamper")
    {
        r.type = RestraintType::linearDamper;
        r.coeff = requiredScalar(d, "coeff", w);
    }
    else if (type == "sphericalAngularDamper")
    {
        r.type = RestraintType::sphericalAngularDamper;
        r.coeff = requiredScalar(d, "coeff", w);
    }
    else if (type == "linearSpringDamper")
    {
        // linearSpringDamper.C:53-63 (oldRestraintForce_ zero), :158-173. The anchor Function1 is built at the first
        // restrain() (:82-93); it is read here, which reads the same dictionary and refuses the same forms earlier.
        r.type = RestraintType::linearSpringDamper;
        r.refAttachmentPt = requiredVector(d, "refAttachmentPt", w);
        r.psi = optionalScalar(d, "psi", 1, w);
        r.wn = requiredScalar(d, "wn", w);
        r.restLength = requiredScalar(d, "restLength", w);
        r.numberOfChains = requiredScalar(d, "numberOfChains", w);
        r.frelax = optionalScalar(d, "frelax", 0.8, w);
        r.anchorFunction = std::make_shared<VectorFunction1>(VectorFunction1::read(d, "anchor", w + ": "));
    }
    else if (type == "softWall")
    {
        // softWall.C:112-129
        r.type = RestraintType::softWall;
        r.anchor = requiredVector(d, "anchor", w);
        r.refAttachmentPt = requiredVector(d, "refAttachmentPt", w);
        r.wallNormal = requiredVector(d, "wallNormal", w);
        r.psi = requiredScalar(d, "psi", w);
        r.C = requiredScalar(d, "C", w);
    }
    else
    {
        throw std::runtime_error(w + ": unknown sixDoFRigidBodyMotionRestraint type " + type + "; OpenFOAM v2412 "
                                 "builds linearAxialAngularSpring, linearSpring, sphericalAngularSpring, "
                                 "tabulatedAxialAngularSpring, linearDamper, sphericalAngularDamper, "
                                 "linearSpringDamper and softWall.");
    }
    return r;
}

// each constraint type's write() (the base writes nothing, ConstraintBase.C:73-74)
std::string constraintWriteText(
    const Constraint& c,
    int precision,
    int indentLevel)
{
    std::string s;
    switch (c.type)
    {
        case ConstraintType::axis:
        {
            // axis.C:315-346
            s += vectorEntryText("axis", c.axis, precision, indentLevel);
            if (c.limited)
            {
                s += wordEntryText("thetaUnits", c.degrees ? "degrees" : "radians", indentLevel);
                s += function1Text("maxClockwiseTheta", c.maxCWTheta, c.maxCWThetaTokens, precision, indentLevel);
                s += function1Text(
                    "maxCounterclockwiseTheta",
                    c.maxCCWTheta,
                    c.maxCCWThetaTokens,
                    precision,
                    indentLevel);
                s += tensorEntryText("referenceOrientation", c.refQ, precision, indentLevel);
            }
            break;
        }
        case ConstraintType::line:
        {
            s += vectorEntryText("centreOfRotation", c.centreOfRotation, precision, indentLevel);
            s += vectorEntryText("direction", c.direction, precision, indentLevel);
            break;
        }
        case ConstraintType::orientation:
        {
            break;
        }
        case ConstraintType::plane:
        {
            s += vectorEntryText("centreOfRotation", c.centreOfRotation, precision, indentLevel);
            s += vectorEntryText("normal", c.normal, precision, indentLevel);
            break;
        }
        case ConstraintType::point:
        {
            s += vectorEntryText("centreOfRotation", c.centreOfRotation, precision, indentLevel);
            break;
        }
    }
    return s;
}

// each restraint type's write()
std::string restraintWriteText(
    const Restraint& r,
    int precision,
    int indentLevel)
{
    std::string s;
    switch (r.type)
    {
        case RestraintType::linearAxialAngularSpring:
        {
            s += tensorEntryText("referenceOrientation", r.refQ, precision, indentLevel);
            s += vectorEntryText("axis", r.axis, precision, indentLevel);
            s += scalarEntryText("stiffness", r.stiffness, precision, indentLevel);
            s += scalarEntryText("damping", r.damping, precision, indentLevel);
            break;
        }
        case RestraintType::linearSpring:
        {
            s += vectorEntryText("anchor", r.anchor, precision, indentLevel);
            s += vectorEntryText("refAttachmentPt", r.refAttachmentPt, precision, indentLevel);
            s += scalarEntryText("stiffness", r.stiffness, precision, indentLevel);
            s += scalarEntryText("damping", r.damping, precision, indentLevel);
            s += scalarEntryText("restLength", r.restLength, precision, indentLevel);
            break;
        }
        case RestraintType::sphericalAngularSpring:
        {
            s += tensorEntryText("referenceOrientation", r.refQ, precision, indentLevel);
            s += scalarEntryText("stiffness", r.stiffness, precision, indentLevel);
            s += scalarEntryText("damping", r.damping, precision, indentLevel);
            break;
        }
        case RestraintType::tabulatedAxialAngularSpring:
        {
            // tabulatedAxialAngularSpring.C:206-226; interpolationTable::write (interpolationTable.C:160-168) and
            // tableReader::write (tableReader.C:72-75): file, outOfBounds, readerType only when not openFoam
            s += tensorEntryText("referenceOrientation", r.refQ, precision, indentLevel);
            s += vectorEntryText("axis", r.axis, precision, indentLevel);
            {
                // the name as given, unexpanded (interpolationTable.C:37-41), and quoted: a fileName goes to
                // Ostream::write(const std::string&)
                std::string file = r.momentDict.find("file")->front();
                if (file.size() < 2 || file.front() != '"' || file.back() != '"')
                {
                    file = "\"" + file + "\"";
                }
                s += wordEntryText("file", file, indentLevel);
            }
            {
                // bounds::repeatableBoundingNames (MinMax/bounds.C), the bounding the table was read with
                const char* names[] = {"error", "warn", "clamp", "repeat"};
                s += wordEntryText("outOfBounds", names[static_cast<int>(r.moment->bounding())], indentLevel);
            }
            s += wordEntryText("angleFormat", r.convertToDegrees ? "degrees" : "radians", indentLevel);
            s += scalarEntryText("damping", r.damping, precision, indentLevel);
            break;
        }
        case RestraintType::linearDamper:
        case RestraintType::sphericalAngularDamper:
        {
            s += scalarEntryText("coeff", r.coeff, precision, indentLevel);
            break;
        }
        case RestraintType::linearSpringDamper:
        {
            // linearSpringDamper.C:176-188: psi twice when it is not 1, and NO anchor -- a restart from these entries
            // cannot rebuild the anchor (OpenFOAM's own write)
            s += vectorEntryText("refAttachmentPt", r.refAttachmentPt, precision, indentLevel);
            s += scalarEntryText("psi", r.psi, precision, indentLevel);
            s += scalarEntryText("wn", r.wn, precision, indentLevel);
            s += scalarEntryText("restLength", r.restLength, precision, indentLevel);
            s += scalarEntryText("numberOfChains", r.numberOfChains, precision, indentLevel);
            if (r.psi != 1)
            {
                s += scalarEntryText("psi", r.psi, precision, indentLevel);
            }
            if (r.frelax != 0.8)
            {
                s += scalarEntryText("frelax", r.frelax, precision, indentLevel);
            }
            break;
        }
        case RestraintType::softWall:
        {
            s += vectorEntryText("anchor", r.anchor, precision, indentLevel);
            s += vectorEntryText("refAttachmentPt", r.refAttachmentPt, precision, indentLevel);
            s += vectorEntryText("wallNormal", r.wallNormal, precision, indentLevel);
            s += scalarEntryText("psi", r.psi, precision, indentLevel);
            s += scalarEntryText("C", r.C, precision, indentLevel);
            break;
        }
    }
    return s;
}

}   // namespace


std::string formatScalar(
    scalar s,
    int    precision)
{
    std::ostringstream os;
    os << std::setprecision(precision) << s;
    return os.str();
}


std::string formatVector(
    const vector& v,
    int           precision)
{
    return "(" + formatScalar(v.x, precision) + " " + formatScalar(v.y, precision) + " "
         + formatScalar(v.z, precision) + ")";
}


std::string formatTensor(
    const tensor& t,
    int           precision)
{
    const scalar c[9] = {t.xx, t.xy, t.xz, t.yx, t.yy, t.yz, t.zx, t.zy, t.zz};
    std::string s = "(";
    for (int i = 0; i < 9; ++i)
    {
        if (i)
        {
            s += " ";
        }
        s += formatScalar(c[i], precision);
    }
    return s + ")";
}


MotionState readMotionState(
    const FoamDict&    dict,
    const std::string& who)
{
    MotionState s;
    s.centreOfRotation = optionalVector(
        dict,
        "centreOfRotation",
        optionalVector(dict, "centreOfMass", vector{0, 0, 0}, who),
        who);
    s.Q = optionalTensor(dict, "orientation", IDENTITY, who);
    s.v = optionalVector(dict, "velocity", vector{0, 0, 0}, who);
    s.a = optionalVector(dict, "acceleration", vector{0, 0, 0}, who);
    s.pi = optionalVector(dict, "angularMomentum", vector{0, 0, 0}, who);
    s.tau = optionalVector(dict, "torque", vector{0, 0, 0}, who);
    return s;
}


void Constraint::setCentreOfRotation(vector& CofR) const
{
    if (type == ConstraintType::line || type == ConstraintType::plane || type == ConstraintType::point)
    {
        CofR = centreOfRotation;
    }
}


void Constraint::constrainTranslation(PointConstraint& pc) const
{
    switch (type)
    {
        case ConstraintType::line:
        {
            combine(pc, makePointConstraint(2, direction));
            break;
        }
        case ConstraintType::plane:
        {
            applyConstraint(pc, normal);
            break;
        }
        case ConstraintType::point:
        {
            combine(pc, makePointConstraint(3, vector{0, 0, 0}));
            break;
        }
        case ConstraintType::axis:
        case ConstraintType::orientation:
        {
            break;
        }
    }
}


void Constraint::constrainRotation(
    PointConstraint& pc,
    const Motion&    motion) const
{
    if (type == ConstraintType::orientation)
    {
        combine(pc, makePointConstraint(3, vector{0, 0, 0}));
        return;
    }
    if (type != ConstraintType::axis)
    {
        return;
    }
    // axis.C:117-231
    if (!limited)
    {
        combine(pc, makePointConstraint(2, axis));
        return;
    }
    // Calculate principal directions of the body
    const vector refDir = tdotv(rotationTensor(vector{1, 0, 0}, axis), vector{0, 1, 0});
    const vector oldDir = normalised(removeCollinear(tdotv(refQ, refDir), axis));
    const vector newDir = normalised(removeCollinear(tdotv(motion.orientation(), refDir), axis));

    // rotationSector (axis.C:54-68)
    label rotationSectorIndex = 0;
    {
        const scalar thetaDir = dot(cross(oldDir, newDir), axis);
        if (!equalTo(thetaDir, 0))
        {
            rotationSectorIndex = static_cast<label>(signOf(thetaDir));
        }
    }
    if (!rotationSectorIndex)
    {
        // The body resides at the reference orientation
        combine(pc, makePointConstraint(2, axis));
        return;
    }
    const bool rotationSector = (rotationSectorIndex == 1);

    // calcDir (axis.C:71-85)
    auto calcDir = [&](const vector& fm, bool sector)
    {
        const scalar fmDir = dot(axis, fm);
        if (equalTo(fmDir, 0))
        {
            return sector;
        }
        return static_cast<label>(signOf(fmDir)) == 1;
    };
    const bool angularMomentumDir = calcDir(motion.state().pi, rotationSector);
    const bool torqueDir = calcDir(motion.state().tau, rotationSector);

    // the rotation angle of the body wrt the reference orientation
    const scalar theta = std::fabs(std::acos(std::fmin(dot(oldDir, newDir), scalar(1))));

    // degToRad (unitConversion.H:48-51): deg*M_PI/180.0
    const scalar t = motion.time();
    const scalar cwLimit =
        degrees ? std::fabs(maxCWTheta.value(t)*M_PI/180.0) : std::fabs(maxCWTheta.value(t));
    const scalar ccwLimit =
        degrees ? std::fabs(maxCCWTheta.value(t)*M_PI/180.0) : std::fabs(maxCCWTheta.value(t));

    if ((rotationSector && (theta < ccwLimit)) || (!rotationSector && (theta < cwLimit)))
    {
        combine(pc, makePointConstraint(2, axis));
    }
    else
    {
        if (rotationSector == angularMomentumDir)
        {
            const scalar magPi = mag(motion.state().pi);
            if (equalTo(magPi, scalar(0)) && rotationSector != torqueDir)
            {
                combine(pc, makePointConstraint(2, axis));
            }
            else
            {
                // Constrain all rotational motions
                combine(pc, makePointConstraint(3, vector{0, 0, 0}));
            }
        }
        else
        {
            // If there is a difference between the directions of body rotation and of torque, release the body
            combine(pc, makePointConstraint(2, axis));
        }
    }
}


void Restraint::restrain(
    const Motion& motion,
    vector&       restraintPosition,
    vector&       restraintForce,
    vector&       restraintMoment) const
{
    switch (type)
    {
        case RestraintType::linearSpring:
        {
            // linearSpring.C:77-105
            restraintPosition = motion.transform(refAttachmentPt);
            vector r = restraintPosition - anchor;
            const scalar magR = mag(r);
            r = r/(magR + VSMALL);
            const vector v = motion.velocity(restraintPosition);
            restraintForce = ((-stiffness)*(magR - restLength))*r - (damping*dot(r, v))*r;
            restraintMoment = vector{0, 0, 0};
            break;
        }
        case RestraintType::linearDamper:
        {
            // linearDamper.C:73-89: restraintPosition is not set
            restraintForce = (-coeff)*motion.v();
            restraintMoment = vector{0, 0, 0};
            break;
        }
        case RestraintType::sphericalAngularDamper:
        {
            // sphericalAngularDamper.C:75-91: restraintPosition is not set
            restraintMoment = (-coeff)*motion.omega();
            restraintForce = vector{0, 0, 0};
            break;
        }
        case RestraintType::linearAxialAngularSpring:
        case RestraintType::tabulatedAxialAngularSpring:
        {
            // linearAxialAngularSpring.C:80-144, tabulatedAxialAngularSpring.C:82-145: the same directions
            const tensor R1 = rotationTensor(vector{1, 0, 0}, axis);
            vector refDir = tdotv(R1, vector{0, 1, 0});
            vector oldDir = tdotv(refQ, refDir);
            vector newDir = tdotv(motion.orientation(), refDir);
            if (std::fabs(dot(oldDir, axis)) > 0.95 || std::fabs(dot(newDir, axis)) > 0.95)
            {
                // Directions getting close to the axis, change reference
                refDir = tdotv(rotationTensor(vector{1, 0, 0}, axis), vector{0, 0, 1});
                oldDir = tdotv(refQ, refDir);
                newDir = tdotv(motion.orientation(), refDir);
            }
            // Removing any axis component from oldDir and newDir and normalising
            oldDir -= dot(axis, oldDir)*axis;
            oldDir = oldDir/(mag(oldDir) + VSMALL);
            newDir -= dot(axis, newDir)*axis;
            newDir = newDir/(mag(newDir) + VSMALL);

            scalar theta = std::fabs(std::acos(std::fmin(dot(oldDir, newDir), 1.0)));

            if (type == RestraintType::linearAxialAngularSpring)
            {
                // Temporary axis with sign information
                vector a = cross(oldDir, newDir);
                // Remove any component that is not along axis that may creep in
                a = dot(a, axis)*axis;
                const scalar magA = mag(a);
                if (magA > VSMALL)
                {
                    a = a/magA;
                }
                else
                {
                    a = vector{0, 0, 0};
                }
                // Damping of along axis angular velocity only
                restraintMoment = ((-stiffness)*theta)*a - (damping*dot(motion.omega(), a))*a;
            }
            else
            {
                // the sign of theta from the cross product of the directions with the axis
                theta *= signOf(dot(cross(oldDir, newDir), axis));
                scalar m = 0;
                if (convertToDegrees)
                {
                    // radToDeg (unitConversion.H:54-57): rad*180.0/M_PI
                    m = (*moment)(theta*180.0/M_PI);
                }
                else
                {
                    m = (*moment)(theta);
                }
                restraintMoment = m*axis - (damping*dot(motion.omega(), axis))*axis;
            }
            restraintForce = vector{0, 0, 0};
            restraintPosition = motion.centreOfRotation();
            break;
        }
        case RestraintType::sphericalAngularSpring:
        {
            // sphericalAngularSpring.C:78-118
            restraintMoment = vector{0, 0, 0};
            for (int cmpt = 0; cmpt < 3; ++cmpt)
            {
                vector ax{0, 0, 0};
                setComponent(ax, cmpt, 1);
                vector refDir{0, 0, 0};
                setComponent(refDir, (cmpt + 1) % 3, 1);
                vector newDir = tdotv(motion.orientation(), refDir);
                ax = tdotv(refQ, ax);
                refDir = tdotv(refQ, refDir);
                newDir -= dot(ax, newDir)*ax;
                restraintMoment += (-stiffness)*cross(refDir, newDir);
            }
            restraintMoment += (-damping)*motion.omega();
            restraintForce = vector{0, 0, 0};
            restraintPosition = motion.centreOfRotation();
            break;
        }
        case RestraintType::linearSpringDamper:
        {
            // linearSpringDamper.C:74-155
            const scalar t = motion.time();
            restraintPosition = motion.transform(refAttachmentPt);
            // Current axis of the spring
            const vector r = restraintPosition - anchorFunction->value(t);
            const vector rDir = r/(mag(r) + VSMALL);
            const vector v = motion.velocity(restraintPosition);
            const scalar m = motion.mass();
            restraintMoment = vector{0, 0, 0};
            if (mag(r) > restLength)
            {
                const scalar dampingCoeff = psi*2*m*wn/numberOfChains;
                const scalar stiffnessCoeff = (wn*wn)*m/numberOfChains;
                restraintForce =
                    frelax*(((-dampingCoeff)*dot(rDir, v))*rDir - (stiffnessCoeff*(mag(r) - restLength))*rDir)
                  + (1 - frelax)*oldRestraintForce;
                oldRestraintForce = restraintForce;
            }
            else
            {
                restraintForce = vector{0, 0, 0};
                oldRestraintForce = vector{0, 0, 0};
            }
            break;
        }
        case RestraintType::softWall:
        {
            // softWall.C:71-109
            restraintPosition = motion.transform(refAttachmentPt);
            restraintForce = vector{0, 0, 0};
            restraintMoment = vector{0, 0, 0};
            const vector r = restraintPosition - anchor;
            const vector v = motion.velocity(restraintPosition);
            const scalar d = dot(wallNormal/mag(wallNormal), r);
            const vector rDir = r/(mag(r) + VSMALL);
            const scalar m = motion.mass();
            const scalar wnC = 3.14/C;
            const scalar dampingCoeff = psi*2*wnC*m;
            const scalar stiffnessCoeff = (wnC*wnC)*m;
            if (d < 0)
            {
                restraintForce = ((-dampingCoeff)*dot(rDir, v) + stiffnessCoeff*d)*rDir;
                restraintMoment = cross(restraintPosition, restraintForce);
            }
            break;
        }
    }
}


Motion::Motion(
    const FoamDict&    dict,
    const FoamDict&    stateDict,
    scalar             time,
    const std::string& caseDir,
    const std::string& who)
:
    who_(who),
    time_(time)
{
    // the members in OpenFOAM's initialisation order (sixDoFRigidBodyMotion.C:104-135)
    motionState_ = readMotionState(stateDict, who);
    // getOrDefault("initialCentreOfMass", get<vector>("centreOfMass")): the default is evaluated first, so
    // centreOfMass is mandatory whatever initialCentreOfMass says
    const vector centreOfMass = requiredVector(dict, "centreOfMass", who);
    initialCentreOfMass_ = optionalVector(dict, "initialCentreOfMass", centreOfMass, who);
    initialCentreOfRotation_ = initialCentreOfMass_;
    initialQ_ = optionalTensor(
        dict,
        "initialOrientation",
        optionalTensor(dict, "orientation", IDENTITY, who),
        who);
    mass_ = requiredScalar(dict, "mass", who);
    {
        const std::vector<scalar> c = numbers(dict, "momentOfInertia");
        if (!dict.found("momentOfInertia") || c.size() != 3)
        {
            throw std::runtime_error(who + ": `momentOfInertia` is missing or not a diagTensor (xx yy zz).");
        }
        momentOfInertia_.xx = c[0];
        momentOfInertia_.yy = c[1];
        momentOfInertia_.zz = c[2];
    }
    aRelax_ = optionalScalar(dict, "accelerationRelaxation", 1, who);
    aDamp_ = optionalScalar(dict, "accelerationDamping", 1, who);
    report_ = dict.switchOr("report", false);
    updateConstraints_ = dict.switchOr("updateConstraints", false);

    // sixDoFSolver::New (sixDoFSolverNew.C:33-57)
    const FoamDict* solverDict = dict.subDict("solver");
    if (!solverDict)
    {
        throw std::runtime_error(who + ": no `solver` sub-dictionary; OpenFOAM reads it with subDict(\"solver\").");
    }
    solver_.dict = *solverDict;
    const std::string solverType = requiredWord(*solverDict, "type", who + ": solver");
    if (solverType == "symplectic")
    {
        solver_.type = SolverType::symplectic;
    }
    else if (solverType == "Newmark")
    {
        // Newmark.C:53-61
        solver_.type = SolverType::Newmark;
        solver_.gamma = optionalScalar(*solverDict, "gamma", 0.5, who + ": solver");
        const scalar g = solver_.gamma + 0.5;
        solver_.beta = std::fmax(0.25*(g*g), optionalScalar(*solverDict, "beta", 0.25, who + ": solver"));
    }
    else if (solverType == "CrankNicolson")
    {
        solver_.type = SolverType::CrankNicolson;
        solver_.aoc = optionalScalar(*solverDict, "aoc", 0.5, who + ": solver");
        solver_.voc = optionalScalar(*solverDict, "voc", 0.5, who + ": solver");
    }
    else
    {
        throw std::runtime_error(who + ": unknown sixDoFSolver type " + solverType + "; OpenFOAM v2412 builds "
                                 "symplectic, Newmark and CrankNicolson.");
    }

    addRestraints(dict, caseDir);

    // Set constraints and initial centre of rotation if different to the centre of mass
    addConstraints(dict);

    // If the centres of mass and rotation are different ...
    const vector R = initialCentreOfMass_ - initialCentreOfRotation_;
    if (magSqr(R) > VSMALL)
    {
        // ... correct the moment of inertia tensor using parallel axes theorem:
        // mass_*diag(I*magSqr(R) - sqr(R)), the SphericalTensor minus the SymmTensor's diagonal
        const scalar ms = magSqr(R);
        momentOfInertia_.xx += mass_*(ms - R.x*R.x);
        momentOfInertia_.yy += mass_*(ms - R.y*R.y);
        momentOfInertia_.zz += mass_*(ms - R.z*R.z);

        // ... and if the centre of rotation is not specified for motion state update it
        if (!stateDict.found("centreOfRotation"))
        {
            motionState_.centreOfRotation = initialCentreOfRotation_;
        }
    }

    // Save the old-time motion state
    motionState0_ = motionState_;
}


void Motion::addRestraints(
    const FoamDict&    dict,
    const std::string& caseDir)
{
    // sixDoFRigidBodyMotion.C:196-227: the sub-dictionary entries, in order; other entries are skipped
    const FoamDict* rd = dict.subDict("restraints");
    if (!rd)
    {
        return;
    }
    for (const auto& sub : rd->subs)
    {
        restraints_.push_back(readRestraint(sub.first, sub.second, caseDir, who_));
    }
}


void Motion::addConstraints(const FoamDict& dict)
{
    // sixDoFRigidBodyMotion.C:230-277
    const FoamDict* cd = dict.subDict("constraints");
    if (!cd)
    {
        return;
    }
    PointConstraint pct;
    PointConstraint pcr;
    for (const auto& sub : cd->subs)
    {
        constraints_.push_back(readConstraint(sub.first, sub.second, initialCentreOfMass_, who_));
        const Constraint& c = constraints_.back();
        c.setCentreOfRotation(initialCentreOfRotation_);
        c.constrainTranslation(pct);
        c.constrainRotation(pcr, *this);
    }
    tConstraints_ = constraintTransformation(pct);
    rConstraints_ = constraintTransformation(pcr);
}


void Motion::applyRestraints()
{
    // sixDoFRigidBodyMotion.C:35-71
    if (restraints_.empty())
    {
        return;
    }
    for (const Restraint& r : restraints_)
    {
        // Restraint position, force and moment
        vector rP{0, 0, 0};
        vector rF{0, 0, 0};
        vector rM{0, 0, 0};
        r.restrain(*this, rP, rF, rM);
        // Update the acceleration
        motionState_.a += rF/mass_;
        // Moments are returned in global axes, transforming to body local to add to torque
        motionState_.tau += tdotv(transpose(motionState_.Q), rM + cross(rP - centreOfRotation(), rF));
    }
}


void Motion::updateAcceleration(
    const vector& fGlobal,
    const vector& tauGlobal)
{
    // sixDoFRigidBodyMotion.C:280-307. The function-static is OpenFOAM's: once per PROCESS
    static bool first = true;

    // Save the previous iteration accelerations for relaxation
    const vector aPrevIter = motionState_.a;
    const vector tauPrevIter = motionState_.tau;

    // Calculate new accelerations
    motionState_.a = fGlobal/mass_;
    motionState_.tau = tdotv(transpose(motionState_.Q), tauGlobal);
    applyRestraints();

    // Relax accelerations on all but first iteration
    if (!first)
    {
        motionState_.a = aRelax_*motionState_.a + (1 - aRelax_)*aPrevIter;
        motionState_.tau = aRelax_*motionState_.tau + (1 - aRelax_)*tauPrevIter;
    }
    else
    {
        first = false;
    }
}


void Motion::updateConstraints()
{
    // sixDoFRigidBodyMotion.C:310-332
    if (!updateConstraints_)
    {
        return;
    }
    PointConstraint pct;
    PointConstraint pcr;
    for (const Constraint& c : constraints_)
    {
        c.setCentreOfRotation(initialCentreOfRotation_);
        c.constrainTranslation(pct);
        c.constrainRotation(pcr, *this);
    }
    tConstraints_ = constraintTransformation(pct);
    rConstraints_ = constraintTransformation(pcr);
}


std::pair<tensor, vector> Motion::rotate(
    const tensor& Q0,
    const vector& pi0,
    scalar        deltaT) const
{
    // sixDoFRigidBodyMotionI.H:73-106
    tensor Q = Q0;
    vector pi = pi0;

    tensor R = rotationTensorX(0.5*deltaT*pi.x/momentOfInertia_.xx);
    pi = vdott(pi, R);
    Q = tdot(Q, R);

    R = rotationTensorY(0.5*deltaT*pi.y/momentOfInertia_.yy);
    pi = vdott(pi, R);
    Q = tdot(Q, R);

    R = rotationTensorZ(deltaT*pi.z/momentOfInertia_.zz);
    pi = vdott(pi, R);
    Q = tdot(Q, R);

    R = rotationTensorY(0.5*deltaT*pi.y/momentOfInertia_.yy);
    pi = vdott(pi, R);
    Q = tdot(Q, R);

    R = rotationTensorX(0.5*deltaT*pi.x/momentOfInertia_.xx);
    pi = vdott(pi, R);
    Q = tdot(Q, R);

    return {Q, pi};
}


void Motion::solveSymplectic(
    const vector& fGlobal,
    const vector& tauGlobal,
    scalar        deltaT,
    scalar        deltaT0)
{
    // symplectic.C:64-97
    MotionState& s = motionState_;
    const MotionState& s0 = motionState0_;

    // First simplectic step: half-step for linear and angular velocities, update position and orientation
    s.v = tdotv(tConstraints_, s0.v + (aDamp_*0.5*deltaT0)*s0.a);
    s.pi = tdotv(rConstraints_, s0.pi + (aDamp_*0.5*deltaT0)*s0.tau);

    s.centreOfRotation = s0.centreOfRotation + deltaT*s.v;

    const std::pair<tensor, vector> Qpi = rotate(s0.Q, s.pi, deltaT);
    s.Q = Qpi.first;
    s.pi = tdotv(rConstraints_, Qpi.second);

    // Update the linear acceleration and torque
    updateAcceleration(fGlobal, tauGlobal);

    // Update the constraints to the object
    updateConstraints();

    // Second simplectic step: complete update of linear and angular velocities
    s.v += tdotv(tConstraints_, (aDamp_*0.5*deltaT)*s.a);
    s.pi += tdotv(rConstraints_, (aDamp_*0.5*deltaT)*s.tau);
}


void Motion::solveNewmark(
    const vector& fGlobal,
    const vector& tauGlobal,
    scalar        deltaT)
{
    // Newmark.C:73-118
    MotionState& s = motionState_;
    const MotionState& s0 = motionState0_;
    const scalar gamma = solver_.gamma;
    const scalar beta = solver_.beta;

    // Update the linear acceleration and torque
    updateAcceleration(fGlobal, tauGlobal);

    // Update the constraints to the object
    updateConstraints();

    // Correct linear velocity
    s.v = tdotv(tConstraints_, s0.v + (aDamp_*deltaT)*(gamma*s.a + (1 - gamma)*s0.a));

    // Correct angular momentum
    s.pi = tdotv(rConstraints_, s0.pi + (aDamp_*deltaT)*(gamma*s.tau + (1 - gamma)*s0.tau));

    // Correct position
    s.centreOfRotation =
        s0.centreOfRotation
      + tdotv(tConstraints_, deltaT*s0.v + (aDamp_*(deltaT*deltaT))*(beta*s.a + (0.5 - beta)*s0.a));

    // Correct orientation
    const vector piDeltaT =
        tdotv(rConstraints_, deltaT*s0.pi + (aDamp_*(deltaT*deltaT))*(beta*s.tau + (0.5 - beta)*s0.tau));
    const std::pair<tensor, vector> Qpi = rotate(s0.Q, piDeltaT, 1);
    s.Q = Qpi.first;
}


void Motion::solveCrankNicolson(
    const vector& fGlobal,
    const vector& tauGlobal,
    scalar        deltaT)
{
    // CrankNicolson.C:66-97
    MotionState& s = motionState_;
    const MotionState& s0 = motionState0_;
    const scalar aoc = solver_.aoc;
    const scalar voc = solver_.voc;

    // Update the linear acceleration and torque
    updateAcceleration(fGlobal, tauGlobal);

    // Update the constraints to the object
    updateConstraints();

    // Correct linear velocity
    s.v = tdotv(tConstraints_, s0.v + (aDamp_*deltaT)*(aoc*s.a + (1 - aoc)*s0.a));

    // Correct angular momentum
    s.pi = tdotv(rConstraints_, s0.pi + (aDamp_*deltaT)*(aoc*s.tau + (1 - aoc)*s0.tau));

    // Correct position
    s.centreOfRotation = s0.centreOfRotation + deltaT*(voc*s.v + (1 - voc)*s0.v);

    // Correct orientation
    const std::pair<tensor, vector> Qpi = rotate(s0.Q, voc*s.pi + (1 - voc)*s0.pi, deltaT);
    s.Q = Qpi.first;
}


void Motion::update(
    bool          firstIter,
    const vector& fGlobal,
    const vector& tauGlobal,
    scalar        deltaT,
    scalar        deltaT0)
{
    // sixDoFRigidBodyMotion.C:335-355. firstIter is handed to the solver and read by none of the three.
    (void)firstIter;
    switch (solver_.type)
    {
        case SolverType::symplectic:
        {
            solveSymplectic(fGlobal, tauGlobal, deltaT, deltaT0);
            break;
        }
        case SolverType::Newmark:
        {
            solveNewmark(fGlobal, tauGlobal, deltaT);
            break;
        }
        case SolverType::CrankNicolson:
        {
            solveCrankNicolson(fGlobal, tauGlobal, deltaT);
            break;
        }
    }
    // status() at Info's default precision (IOstream::defaultPrecision, 6)
    if (report_)
    {
        std::fputs(statusText(6).c_str(), stdout);
    }
}


vector Motion::omega() const
{
    // Q() & (inv(momentOfInertia_) & pi()): inv(diagTensor) is (1/xx, 1/yy, 1/zz) (DiagTensorI.H:132-144), and a
    // diagTensor & vector scales each component (:368-378)
    const vector bodyOmega{
        (1/momentOfInertia_.xx)*motionState_.pi.x,
        (1/momentOfInertia_.yy)*motionState_.pi.y,
        (1/momentOfInertia_.zz)*motionState_.pi.z};
    return tdotv(motionState_.Q, bodyOmega);
}


vector Motion::velocity(const vector& pt) const
{
    return cross(omega(), pt - centreOfRotation()) + motionState_.v;
}


vector Motion::transform(const vector& initialPoint) const
{
    return centreOfRotation()
         + tdotv(tdot(motionState_.Q, transpose(initialQ_)), initialPoint - initialCentreOfRotation_);
}


vector Motion::centreOfMass() const
{
    return transform(initialCentreOfMass_);
}


vector Motion::momentArm() const
{
    return centreOfMass() - motionState_.centreOfRotation;
}


std::vector<vector> Motion::transform(const std::vector<vector>& initialPoints) const
{
    std::vector<vector> out(initialPoints.size());
    const tensor QQ0 = tdot(motionState_.Q, transpose(initialQ_));
    for (std::size_t i = 0; i < initialPoints.size(); ++i)
    {
        out[i] = centreOfRotation() + tdotv(QQ0, initialPoints[i] - initialCentreOfRotation_);
    }
    return out;
}


std::vector<vector> Motion::transform(
    const std::vector<vector>& initialPoints,
    const std::vector<scalar>& scale) const
{
    // sixDoFRigidBodyMotion.C:383-426: the transformation septernion from the initial state
    const Septernion s(
        centreOfRotation() - initialCentreOfRotation_,
        Quaternion(tdot(transpose(motionState_.Q), initialQ_)));
    const Septernion I;

    std::vector<vector> points(initialPoints);
    for (std::size_t pointi = 0; pointi < points.size(); ++pointi)
    {
        // Move non-stationary points
        if (scale[pointi] > SMALL)
        {
            // Use solid-body motion where scale = 1
            if (scale[pointi] > 1 - SMALL)
            {
                points[pointi] = transform(initialPoints[pointi]);
            }
            // Slerp septernion interpolation
            else
            {
                const Septernion ss = slerp(I, s, scale[pointi]);
                // septernion::invTransformPoint (septernionI.H:98-101): t + r.invTransform(v)
                points[pointi] =
                    initialCentreOfRotation_
                  + (ss.t + ss.r.invTransform(initialPoints[pointi] - initialCentreOfRotation_));
            }
        }
    }
    return points;
}


std::string Motion::writeStateText(int precision) const
{
    // sixDoFRigidBodyMotionState::write(dictionary&) (StateIO.C:33-41): dict.add of each value. A primitive
    // entry holding a vector or tensor writes its components as a list with a space inside each bracket
    // (measured on OpenFOAM's own file: `centreOfRotation ( 0.25 -0.0121 0.125 );`), and the top-level
    // dictionary puts a blank line after every entry
    auto spaced = [&](const std::vector<scalar>& c)
    {
        std::string s = "(";
        for (scalar x : c)
        {
            s += " " + formatScalar(x, precision);
        }
        return s + " )";
    };
    auto vec = [&](const vector& v)
    {
        return spaced({v.x, v.y, v.z});
    };
    const tensor& Q = motionState_.Q;
    std::string s;
    s += keywordText("centreOfRotation", 0) + vec(motionState_.centreOfRotation) + ";\n\n";
    s += keywordText("orientation", 0) + spaced({Q.xx, Q.xy, Q.xz, Q.yx, Q.yy, Q.yz, Q.zx, Q.zy, Q.zz}) + ";\n\n";
    s += keywordText("velocity", 0) + vec(motionState_.v) + ";\n\n";
    s += keywordText("acceleration", 0) + vec(motionState_.a) + ";\n\n";
    s += keywordText("angularMomentum", 0) + vec(motionState_.pi) + ";\n\n";
    s += keywordText("torque", 0) + vec(motionState_.tau) + ";\n\n";
    return s;
}


std::string Motion::writeText(
    int precision,
    int indentLevel) const
{
    // sixDoFRigidBodyMotionIO.C:54-114
    const int L = indentLevel;
    std::string s;
    s += vectorEntryText("centreOfRotation", motionState_.centreOfRotation, precision, L);
    s += tensorEntryText("orientation", motionState_.Q, precision, L);
    s += vectorEntryText("velocity", motionState_.v, precision, L);
    s += vectorEntryText("acceleration", motionState_.a, precision, L);
    s += vectorEntryText("angularMomentum", motionState_.pi, precision, L);
    s += vectorEntryText("torque", motionState_.tau, precision, L);

    s += vectorEntryText("centreOfMass", initialCentreOfMass_, precision, L);
    s += tensorEntryText("initialOrientation", initialQ_, precision, L);
    s += scalarEntryText("mass", mass_, precision, L);
    s += keywordText("momentOfInertia", L) + "(" + formatScalar(momentOfInertia_.xx, precision) + " "
       + formatScalar(momentOfInertia_.yy, precision) + " " + formatScalar(momentOfInertia_.zz, precision) + ");\n";
    s += scalarEntryText("accelerationRelaxation", aRelax_, precision, L);
    s += scalarEntryText("accelerationDamping", aDamp_, precision, L);
    // a bool is written as a label (bool.C:60-66)
    s += wordEntryText("report", report_ ? "1" : "0", L);
    s += wordEntryText("updateConstraints", updateConstraints_ ? "1" : "0", L);

    if (!restraints_.empty())
    {
        s += beginBlockText("restraints", L);
        for (const Restraint& r : restraints_)
        {
            s += beginBlockText(r.name, L + 1);
            s += wordEntryText("sixDoFRigidBodyMotionRestraint", restraintTypeName(r.type), L + 2);
            s += restraintWriteText(r, precision, L + 2);
            s += endBlockText(L + 1);
        }
        s += endBlockText(L);
    }

    if (!constraints_.empty())
    {
        s += beginBlockText("constraints", L);
        for (const Constraint& c : constraints_)
        {
            s += beginBlockText(c.name, L + 1);
            s += wordEntryText("sixDoFRigidBodyMotionConstraint", constraintTypeName(c.type), L + 2);
            s += constraintWriteText(c, precision, L + 2);
            s += endBlockText(L + 1);
        }
        s += endBlockText(L);
    }

    // `os << indent << "solver"; solver_->write(os)`: the dictionary as given, as a block (dictionaryIO.C)
    s += std::string(static_cast<std::size_t>(4*L), ' ') + "solver\n";
    s += std::string(static_cast<std::size_t>(4*L), ' ') + "{\n";
    s += dictEntriesText(solver_.dict, precision, L + 1);
    s += endBlockText(L);
    return s;
}


std::string Motion::statusText(int precision) const
{
    // sixDoFRigidBodyMotion.C:358-367
    std::string s = "6-DoF rigid body motion\n";
    s += "    Centre of rotation: " + formatVector(centreOfRotation(), precision) + "\n";
    s += "    Centre of mass: " + formatVector(centreOfMass(), precision) + "\n";
    s += "    Orientation: " + formatTensor(orientation(), precision) + "\n";
    s += "    Linear velocity: " + formatVector(v(), precision) + "\n";
    s += "    Angular velocity: " + formatVector(omega(), precision) + "\n";
    return s;
}

} // namespace sixDoF
} // namespace brae
