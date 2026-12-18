// brae's sixDoFRigidBodyMotion library against REAL OpenFOAM's own, driven by the same prescribed force and moment
// history -- the library alone, no fluid and no mesh.
//
// THE ORACLE is tools/dumpSixDoFMotion: OpenFOAM's own sixDoFRigidBodyMotion constructed from the same dictionary,
// handed the force and moment its callers form, and asked to update. Its log carries, per corrector, the time, the
// time-step and the previous one, the force and moment handed in, the state, omega, the centre of mass and the moment
// arm, the transformed probe points (whole and slerped), a separate copy of each restraint evaluated at the updated
// state, and the constraint tensors as the library prints them; at the end, write() and status().
//
// WHAT IS COMPARED, per corrector of every step: the force and moment brae forms from the history and its own state
// (the callers' formula, so gravity's moment through brae's moment arm), and every quantity above, each relative to
// its own largest magnitude over the run. write() and status() at 17 digits as TEXT: the same words, brackets and
// padding, and numbers within the bound of their line's largest (where the numbers agree bitwise the text is
// byte-identical, and the check says so); with -writeAt, the patch's entries and the motion solver's state file as
// OpenFOAM wrote them, at the case's writePrecision.
//
// THE TIME, TIME-STEP AND PREVIOUS TIME-STEP are read from the oracle's update lines: Time's rules (deltaT0 is the
// previous step's, Time.C:1059-1060) belong to the solver driver, not to this library.
//
// CONTROLS (-control): the same run with one input changed must MISS the oracle by more than 1e3 times the bound,
// which is what shows the arm can see the thing the control removes:
//   noMoment    the history's moments zeroed
//   noForce     the history's forces zeroed and gravity dropped (the body frozen but for its restraints)
//   drop:<path> a sub-dictionary removed before construction (`restraints/axialSpring`, `constraints/zAxis`)
//   set:<k>=<v> a top-level entry replaced (`accelerationRelaxation=1`)
//
// usage: test_sixdof_motion_vs_openfoam -case <dir> -dict <file> [-subDict <name>] [-stateDict <file>]
//            -history <file> [-points <file>] [-g x,y,z] [-mode coupled|uncoupled] -oracle <log>
//            [-writeAt <step>] [-tol <relative>] [-control <name>]
#include "sixdof_rigid_body_motion_cpp.cuh"
#include "foam_dict.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace brae;

namespace {

int failures = 0;

void check(
    const std::string& what,
    bool ok)
{
    std::printf("  %s:   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string readFile(const std::string& path)
{
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<std::string> split(const std::string& s)
{
    std::istringstream is(s);
    std::vector<std::string> out;
    for (std::string w; is >> w;)
    {
        out.push_back(w);
    }
    return out;
}

// numbers of a line, with brackets as separators
std::vector<scalar> numbersOf(const std::string& s)
{
    std::string t = s;
    for (char& c : t)
    {
        if (c == '(' || c == ')') c = ' ';
    }
    std::vector<scalar> v;
    for (const std::string& w : split(t))
    {
        char* end = nullptr;
        const double d = std::strtod(w.c_str(), &end);
        if (end != w.c_str() && *end == '\0')
        {
            v.push_back(d);
        }
    }
    return v;
}

struct Load
{
    int corr = 0;
    scalar deltaT = 0;
    vector F{0, 0, 0};
    vector M{0, 0, 0};
};

std::vector<Load> readHistory(const std::string& path)
{
    std::vector<Load> h;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line))
    {
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream is(line);
        double c = 0;
        if (!(is >> c)) continue;
        Load l;
        l.corr = static_cast<int>(c);
        is >> l.deltaT >> l.F.x >> l.F.y >> l.F.z >> l.M.x >> l.M.y >> l.M.z;
        h.push_back(l);
    }
    return h;
}

// per quantity: the largest difference and the largest oracle magnitude over the run
struct Gap
{
    scalar diff = 0;
    scalar ref = 0;
    long   n = 0;
};

std::map<std::string, Gap> gaps;

void compare(
    const std::string& name,
    const std::vector<scalar>& b,
    const std::vector<scalar>& o)
{
    Gap& g = gaps[name];
    if (b.size() != o.size())
    {
        std::printf("  FAIL: %s has %zu values in brae, %zu in OpenFOAM\n", name.c_str(), b.size(), o.size());
        ++failures;
        return;
    }
    for (std::size_t i = 0; i < b.size(); ++i)
    {
        g.diff = std::fmax(g.diff, std::fabs(b[i] - o[i]));
        g.ref = std::fmax(g.ref, std::fabs(o[i]));
        ++g.n;
    }
}

void push(
    std::vector<scalar>& v,
    const vector& x)
{
    v.push_back(x.x);
    v.push_back(x.y);
    v.push_back(x.z);
}

void push(
    std::vector<scalar>& v,
    const tensor& t)
{
    for (scalar c : {t.xx, t.xy, t.xz, t.yx, t.yy, t.yz, t.zx, t.zy, t.zz})
    {
        v.push_back(c);
    }
}

// the text between two marker lines of the oracle log
std::string between(
    const std::string& log,
    const std::string& a,
    const std::string& b)
{
    const std::size_t i = log.find(a + "\n");
    const std::size_t j = log.find(b + "\n");
    if (i == std::string::npos || j == std::string::npos || j < i) return "";
    return log.substr(i + a.size() + 1, j - i - a.size() - 1);
}

// a line with every number replaced by `#`, and its numbers: the words, brackets and padding must be the same in both
// codes; the numbers may differ in the last place (OpenFOAM's g++ -O3 contracts a*b + c where brae's build may not)
std::string skeleton(
    const std::string& line,
    std::vector<scalar>& nums)
{
    static const std::regex number(R"([-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?)");
    std::string out;
    std::size_t last = 0;
    for (auto it = std::sregex_iterator(line.begin(), line.end(), number); it != std::sregex_iterator(); ++it)
    {
        out += line.substr(last, static_cast<std::size_t>(it->position()) - last) + "#";
        nums.push_back(std::strtod(it->str().c_str(), nullptr));
        last = static_cast<std::size_t>(it->position() + it->length());
    }
    return out + line.substr(last);
}

// two texts: byte-identical, or the same text with numbers within `tol` of the largest magnitude on their line
void compareText(
    const std::string& what,
    const std::string& b,
    const std::string& o,
    scalar tol)
{
    if (o.empty())
    {
        check(what + ": the oracle printed nothing", false);
        return;
    }
    if (b == o)
    {
        check(what + " byte-identical (" + std::to_string(o.size()) + " bytes)", true);
        return;
    }
    std::istringstream bs(b);
    std::istringstream os(o);
    std::string bl, ol;
    int line = 0;
    scalar worst = 0;
    while (true)
    {
        const bool hb = static_cast<bool>(std::getline(bs, bl));
        const bool ho = static_cast<bool>(std::getline(os, ol));
        ++line;
        if (!hb && !ho) break;
        std::vector<scalar> bn, on;
        if (!hb || !ho || skeleton(bl, bn) != skeleton(ol, on) || bn.size() != on.size())
        {
            std::printf("    line %d\n      brae:     '%s'\n      OpenFOAM: '%s'\n", line, hb ? bl.c_str() : "<end>",
                        ho ? ol.c_str() : "<end>");
            check(what + ": the text differs", false);
            return;
        }
        scalar scale = 0;
        for (scalar x : on) scale = std::fmax(scale, std::fabs(x));
        for (std::size_t i = 0; i < bn.size(); ++i)
        {
            const scalar d = std::fabs(bn[i] - on[i]);
            worst = std::fmax(worst, scale > 0 ? d/scale : d);
        }
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.3e", worst);
    check(what + " the same text, numbers within " + buf + " of their line's largest", worst <= tol);
}

// the body of an OpenFOAM-written dictionary file: what lies between the `// * * *` divider closing the header and the
// `// ***` divider closing the file, its leading and trailing blank lines (the dividers' own) dropped
std::string entriesOf(const std::string& text)
{
    const std::size_t a = text.find("// * * *");
    const std::size_t b = text.find("// ***");
    if (a == std::string::npos || b == std::string::npos || b < a) return "";
    std::string body = text.substr(text.find('\n', a) + 1, b - text.find('\n', a) - 1);
    while (!body.empty() && body.front() == '\n') body.erase(body.begin());
    while (!body.empty() && body.back() == '\n') body.pop_back();
    return body;
}

// remove `a/b` (a sub-dictionary of a sub-dictionary, or of the top level)
void dropPath(
    FoamDict& d,
    const std::string& path)
{
    const std::size_t slash = path.find('/');
    if (slash == std::string::npos)
    {
        for (std::size_t i = 0; i < d.subs.size(); ++i)
        {
            if (d.subs[i].first == path)
            {
                d.subs.erase(d.subs.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
        for (std::size_t i = 0; i < d.leaves.size(); ++i)
        {
            if (d.leaves[i].first == path)
            {
                d.leaves.erase(d.leaves.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
        std::printf("FAIL: control drop: no entry %s\n", path.c_str());
        std::exit(1);
    }
    const std::string head = path.substr(0, slash);
    for (auto& sub : d.subs)
    {
        if (sub.first == head)
        {
            dropPath(sub.second, path.substr(slash + 1));
            return;
        }
    }
    std::printf("FAIL: control drop: no sub-dictionary %s\n", head.c_str());
    std::exit(1);
}

}   // namespace


int main(int argc, char** argv)
{
    std::map<std::string, std::string> arg;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        arg[argv[i]] = argv[i + 1];
    }
    for (const char* need : {"-case", "-dict", "-history", "-oracle"})
    {
        if (!arg.count(need))
        {
            std::printf("usage: %s -case <dir> -dict <file> -history <file> -oracle <log> [...]\n", argv[0]);
            return 2;
        }
    }
    const std::string caseDir = arg["-case"];
    const std::string log = readFile(arg["-oracle"]);
    const scalar tol = arg.count("-tol") ? std::strtod(arg["-tol"].c_str(), nullptr) : 1e-13;
    const std::string control = arg.count("-control") ? arg["-control"] : "";
    const std::string mode = arg.count("-mode") ? arg["-mode"] : "coupled";
    vector g{0, 0, 0};
    if (arg.count("-g"))
    {
        std::string s = arg["-g"];
        for (char& c : s)
        {
            if (c == ',' || c == '(' || c == ')') c = ' ';
        }
        std::istringstream is(s);
        is >> g.x >> g.y >> g.z;
    }

    std::printf("== brae sixDoFRigidBodyMotion vs OpenFOAM: %s%s ==\n", arg["-oracle"].c_str(),
                control.empty() ? "" : (" [control " + control + "]").c_str());

    if (log.find("[brae] end") == std::string::npos)
    {
        std::printf("FAIL: the oracle log has no end marker; OpenFOAM did not complete\n");
        return 1;
    }

    FoamDict dict = readDict(arg["-dict"]);
    if (arg.count("-subDict"))
    {
        const FoamDict* sd = dict.subDict(arg["-subDict"]);
        if (!sd)
        {
            std::printf("FAIL: no sub-dictionary %s\n", arg["-subDict"].c_str());
            return 1;
        }
        FoamDict copy = *sd;
        dict = copy;
    }
    FoamDict stateDict = arg.count("-stateDict") ? readDict(arg["-stateDict"]) : dict;

    std::vector<Load> history = readHistory(arg["-history"]);
    if (control == "noMoment")
    {
        for (Load& l : history) l.M = vector{0, 0, 0};
    }
    else if (control == "noForce")
    {
        for (Load& l : history) l.F = vector{0, 0, 0};
        g = vector{0, 0, 0};
    }
    else if (control.rfind("drop:", 0) == 0)
    {
        dropPath(dict, control.substr(5));
        if (!arg.count("-stateDict")) dropPath(stateDict, control.substr(5));
    }
    else if (control.rfind("set:", 0) == 0)
    {
        const std::string kv = control.substr(4);
        const std::size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq);
        const std::vector<std::string> v = split(kv.substr(eq + 1));
        bool done = false;
        for (auto& leaf : dict.leaves)
        {
            if (leaf.first == k)
            {
                leaf.second = v;
                done = true;
            }
        }
        if (!done) dict.leaves.emplace_back(k, v);
        if (!arg.count("-stateDict")) stateDict = dict;
    }
    else if (!control.empty())
    {
        std::printf("FAIL: unknown control %s\n", control.c_str());
        return 1;
    }

    std::vector<vector> probes;
    std::vector<scalar> probeScale;
    if (arg.count("-points"))
    {
        std::ifstream in(arg["-points"]);
        vector p;
        scalar w;
        while (in >> p.x >> p.y >> p.z >> w)
        {
            probes.push_back(p);
            probeScale.push_back(w);
        }
    }

    // the oracle's lines, by kind, in order
    std::vector<std::vector<scalar>> oUpdate, oState, oDerived, oTransform, oScaled, oT, oR;
    std::vector<std::pair<std::string, std::vector<scalar>>> oRestraint;
    std::vector<scalar> oInertia;
    {
        std::istringstream is(log);
        std::string line;
        while (std::getline(is, line))
        {
            if (line.rfind("[brae] update ", 0) == 0) oUpdate.push_back(numbersOf(line.substr(14)));
            else if (line.rfind("[brae] state ", 0) == 0) oState.push_back(numbersOf(line.substr(13)));
            else if (line.rfind("[brae] derived ", 0) == 0) oDerived.push_back(numbersOf(line.substr(15)));
            else if (line.rfind("[brae] transform ", 0) == 0) oTransform.push_back(numbersOf(line.substr(17)));
            else if (line.rfind("[brae] transformScaled ", 0) == 0) oScaled.push_back(numbersOf(line.substr(23)));
            else if (line.rfind("[brae] inertia ", 0) == 0) oInertia = numbersOf(line.substr(15));
            else if (line.rfind("[brae] restraint ", 0) == 0)
            {
                const std::vector<std::string> w = split(line.substr(17));
                oRestraint.emplace_back(w.size() > 2 ? w[2] : "", numbersOf(line.substr(17)));
            }
            else if (line.rfind("Translational constraint tensor ", 0) == 0) oT.push_back(numbersOf(line.substr(32)));
            else if (line.rfind("Rotational constraint tensor ", 0) == 0) oR.push_back(numbersOf(line.substr(29)));
        }
    }
    // the start time: the oracle's first update time less its time-step. Constructed before anything else is checked,
    // so a dictionary brae refuses is reported as a refusal
    const scalar t0 = oUpdate.empty() ? 0 : oUpdate.front()[2] - oUpdate.front()[3];
    std::unique_ptr<sixDoF::Motion> motionPtr;
    try
    {
        motionPtr = std::make_unique<sixDoF::Motion>(dict, stateDict, t0, caseDir, "sixDoF test");
    }
    catch (const std::exception& e)
    {
        std::printf("brae refused: %s\n", e.what());
        return 1;
    }
    sixDoF::Motion& motion = *motionPtr;

    if (oUpdate.size() != history.size() || oState.size() != history.size())
    {
        std::printf("FAIL: the oracle made %zu updates for a history of %zu correctors\n", oUpdate.size(),
                    history.size());
        return 1;
    }

    std::vector<sixDoF::Restraint> restraintCopies = motion.restraints();

    // OpenFOAM prints the tensors at construction only when there is a `constraints` dictionary
    // (sixDoFRigidBodyMotion.C:237-277), and at every update when updateConstraints is on (:310-332)
    std::vector<std::vector<scalar>> bT, bR;
    if (dict.subDict("constraints"))
    {
        std::vector<scalar> t, r;
        push(t, motion.tConstraints());
        push(r, motion.rConstraints());
        bT.push_back(t);
        bR.push_back(r);
    }
    {
        const sixDoF::DiagTensor& I = motion.momentOfInertia();
        compare("inertia", {motion.mass(), I.xx, I.yy, I.zz}, oInertia);
    }

    std::size_t ri = 0;
    const std::size_t nOracleRestraints = oRestraint.size()/history.size();
    int stepI = 0;
    for (std::size_t k = 0; k < history.size(); ++k)
    {
        const Load& l = history[k];
        const std::vector<scalar>& u = oUpdate[k];
        // u: step corr t deltaT deltaT0 F M
        const scalar t = u[2];
        const scalar deltaT = u[3];
        const scalar deltaT0 = u[4];
        if (l.corr == 0)
        {
            motion.setTime(t);
            motion.newTime();
            ++stepI;
        }
        vector F;
        vector M;
        if (mode == "uncoupled")
        {
            // uncoupledSixDoFRigidBodyDisplacementPointPatchVectorField.C:177-184
            F = g*motion.mass();
            M = vector{0, 0, 0};
        }
        else
        {
            // sixDoFRigidBodyDisplacementPointPatchVectorField.C:239-246 (ramp 1)
            const scalar ramp = 1.0;
            F = ramp*(l.F + motion.mass()*g);
            M = ramp*(l.M + motion.mass()*cross(motion.momentArm(), g));
        }
        {
            std::vector<scalar> b{static_cast<scalar>(stepI), static_cast<scalar>(l.corr), t, deltaT, deltaT0};
            push(b, F);
            push(b, M);
            std::vector<scalar> o = u;
            compare("load F,M", std::vector<scalar>(b.begin() + 5, b.end()), std::vector<scalar>(o.begin() + 5, o.end()));
        }

        motion.update(l.corr == 0, F, M, deltaT, deltaT0);

        const sixDoF::MotionState& s = motion.state();
        const std::vector<scalar>& os = oState[k];
        auto slice = [&](const std::vector<scalar>& v, std::size_t a, std::size_t n)
        {
            return std::vector<scalar>(v.begin() + static_cast<std::ptrdiff_t>(a),
                                       v.begin() + static_cast<std::ptrdiff_t>(a + n));
        };
        {
            std::vector<scalar> b;
            push(b, s.centreOfRotation);
            compare("centreOfRotation", b, slice(os, 2, 3));
            b.clear();
            push(b, s.Q);
            compare("orientation Q", b, slice(os, 5, 9));
            b.clear();
            push(b, s.v);
            compare("velocity", b, slice(os, 14, 3));
            b.clear();
            push(b, s.a);
            compare("acceleration", b, slice(os, 17, 3));
            b.clear();
            push(b, s.pi);
            compare("angularMomentum", b, slice(os, 20, 3));
            b.clear();
            push(b, s.tau);
            compare("torque", b, slice(os, 23, 3));
        }
        {
            const std::vector<scalar>& od = oDerived[k];
            std::vector<scalar> b;
            push(b, motion.omega());
            compare("omega", b, slice(od, 2, 3));
            b.clear();
            push(b, motion.centreOfMass());
            compare("centreOfMass", b, slice(od, 5, 3));
            b.clear();
            push(b, motion.momentArm());
            compare("momentArm", b, slice(od, 8, 3));
        }
        if (!probes.empty())
        {
            std::vector<scalar> b;
            for (const vector& p : probes)
            {
                push(b, motion.transform(p));
            }
            compare("transform", b, slice(oTransform[k], 2, b.size()));
            b.clear();
            for (const vector& p : motion.transform(probes, probeScale))
            {
                push(b, p);
            }
            compare("transform scaled", b, slice(oScaled[k], 2, b.size()));
        }
        // the oracle's restraint lines of this corrector, by name: a control that drops a restraint leaves brae one
        // short, and is compared on the rest
        for (const sixDoF::Restraint& r : restraintCopies)
        {
            std::size_t hit = oRestraint.size();
            for (std::size_t j = ri; j < ri + nOracleRestraints && j < oRestraint.size(); ++j)
            {
                if (oRestraint[j].first == r.name) hit = j;
            }
            if (hit == oRestraint.size())
            {
                std::printf("FAIL: restraint %s has no line in the oracle's corrector %zu\n", r.name.c_str(), k);
                return 1;
            }
            vector rP{0, 0, 0};
            vector rF{0, 0, 0};
            vector rM{0, 0, 0};
            r.restrain(motion, rP, rF, rM);
            std::vector<scalar> b;
            push(b, rP);
            push(b, rF);
            push(b, rM);
            compare("restraint " + r.name, b, slice(oRestraint[hit].second, 2, 9));
        }
        ri += nOracleRestraints;
        const bool lastCorr = (k + 1 == history.size()) || (history[k + 1].corr == 0);
        if (lastCorr && arg.count("-writeAt") && stepI == std::atoi(arg["-writeAt"].c_str()) && control.empty())
        {
            // what the two callers write at this step, at the case's writePrecision: the point patch's
            // motion_.write(os) and the motion solver's uniform/sixDoFRigidBodyMotionState
            const std::string marker = "[brae] wrote ";
            const std::size_t at = log.find(marker);
            if (at == std::string::npos)
            {
                std::printf("  FAIL: -writeAt given but the oracle wrote nothing\n");
                ++failures;
            }
            else
            {
                const std::string timeName = split(log.substr(at + marker.size(), 64)).front();
                const int precision = readDict(caseDir + "/system/controlDict").intOr("writePrecision", 6);
                compareText(
                    "write() at " + timeName + ", writePrecision " + std::to_string(precision),
                    motion.writeText(precision, 0),
                    readFile(caseDir + "/" + timeName + "/sixDoFPatchEntries"),
                    tol);
                std::string stateText = motion.writeStateText(precision);
                while (!stateText.empty() && stateText.back() == '\n') stateText.pop_back();
                compareText(
                    "uniform/sixDoFRigidBodyMotionState at " + timeName,
                    stateText,
                    entriesOf(readFile(caseDir + "/" + timeName + "/uniform/sixDoFRigidBodyMotionState")),
                    tol);
            }
        }
        if (motion.updateConstraintsFlag())
        {
            std::vector<scalar> tt, rr;
            push(tt, motion.tConstraints());
            push(rr, motion.rConstraints());
            bT.push_back(tt);
            bR.push_back(rr);
        }
    }
    if (bT.size() != oT.size())
    {
        // no constraints at all: OpenFOAM prints nothing and both tensors are the identity
        if (!(oT.empty() && motion.constraints().empty()))
        {
            std::printf("  FAIL: %zu constraint tensors in brae, %zu printed by OpenFOAM\n", bT.size(), oT.size());
            ++failures;
        }
    }
    else
    {
        for (std::size_t i = 0; i < bT.size(); ++i)
        {
            compare("tConstraints", bT[i], oT[i]);
            compare("rConstraints", bR[i], oR[i]);
        }
    }

    // the verdict on the numbers
    scalar worst = 0;
    for (const auto& kv : gaps)
    {
        const Gap& gp = kv.second;
        const scalar rel = gp.ref > 0 ? gp.diff/gp.ref : gp.diff;
        worst = std::fmax(worst, rel);
        if (control.empty())
        {
            check(kv.first + ": max |brae - OF| / max |OF| = " + std::to_string(rel) + " (" + std::to_string(gp.n)
                  + " values, max |OF| " + std::to_string(gp.ref) + ")", rel <= tol);
        }
        else
        {
            std::printf("  %s: %.3e\n", kv.first.c_str(), rel);
        }
    }
    std::printf("  worst relative difference %.3e (bound %.1e)\n", worst, tol);

    if (!control.empty())
    {
        // a control must miss by far more than the bound: 1e3 times, with an absolute floor of 1e-8
        const scalar need = std::fmax(1e3*tol, 1e-8);
        char buf[128];
        std::snprintf(buf, sizeof buf, "control %s misses the oracle: worst %.3e > %.1e", control.c_str(), worst, need);
        check(buf, worst > need);
        std::printf("test_sixdof_motion_vs_openfoam: %d failure(s)\n", failures);
        return failures ? 1 : 0;
    }

    // write() and status() at 17 digits, as the oracle printed them through Info
    compareText("write()", motion.writeText(17, 0), between(log, "[brae] write-begin", "[brae] write-end"), tol);
    compareText("status()", motion.statusText(17), between(log, "[brae] status-begin", "[brae] status-end"), tol);

    std::printf("test_sixdof_motion_vs_openfoam: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
