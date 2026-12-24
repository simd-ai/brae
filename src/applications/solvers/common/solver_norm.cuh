#pragma once
// lduMatrix::solver's `norm`, read from the entry of the field it solves (lduMatrixSolver.C:203): `default` and
// `L1_scaled` divide every residual by one normFactor (:251-264), `none` by 1 (:246-249, :272-273), so the entry's
// `tolerance` then bounds the unscaled sum of |b - A psi|. Another name stops at the field's solve (Enum.C:258-262).
#include "foam_dict.cuh"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {

// BRAE_CONTROL_SOLVER_NORM_UNREAD=1: no reader takes `norm`, every solve is scaled and none is refused
inline bool solverNormUnread()
{
    static const bool on = []
    {
        const bool set = std::getenv("BRAE_CONTROL_SOLVER_NORM_UNREAD") != nullptr;
        if (set)
        {
            std::printf("CONTROL BRAE_CONTROL_SOLVER_NORM_UNREAD INJECTED: every solver entry's `norm` is ignored; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return set;
    }();
    return on;
}

// one entry's norm, as read; a name OpenFOAM does not have is kept and stops where the field is solved
struct SolverNorm
{
    bool none = false;
    std::string bad;
    bool noNorm() const
    {
        if (!bad.empty())
        {
            throw std::runtime_error(bad);
        }
        return none;
    }
};

inline SolverNorm readSolverNorm(
    const FoamDict* entry,
    const std::string& name)
{
    SolverNorm n;
    if (!entry || solverNormUnread())
    {
        return n;
    }
    const std::string w = entry->wordOr("norm", "default");
    if (w == "none")
    {
        n.none = true;
    }
    else if (w != "default" && w != "L1_scaled")
    {
        n.bad = "system/fvSolution/solvers/" + name + ": Lookup:norm enumeration " + w
              + " is not in enumeration: (none default L1_scaled)";
    }
    return n;
}

// a solve that divides by the normFactor whatever its entry says: `norm none` there is refused by name
inline void refuseSolverNormNone(
    const SolverNorm& n,
    const std::string& name,
    const std::string& where)
{
    if (n.noNorm())
    {
        throw std::runtime_error("solvers/" + name + " norm none: OpenFOAM tests this solve's residual unscaled "
                                 "(lduMatrixSolver.C:246-249); " + where + " divides it by the normFactor, so the "
                                 "entry is refused");
    }
}

inline void refuseSolverNormNone(
    const FoamDict* entry,
    const std::string& name,
    const std::string& where)
{
    refuseSolverNormNone(readSolverNorm(entry, name), name, where);
}

}   // namespace brae
