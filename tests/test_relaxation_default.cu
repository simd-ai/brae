// relaxationFactors' `default` and its flat form, for every factor brae reads outside the U and turbulence equations
// (src/OpenFOAM/matrices/solution/solution_relaxation.cuh).
//
// solution::relaxField and relaxEquation answer a name with its entry, literal or pattern, else the dictionary's
// `default` (solution.C:337-418); solution::read makes the flat form the equations' dictionary and its keys starting with
// p or rho the fields' (solution.C:62-136). brae read the p field factor, pFinal and the transonic p equation's factor,
// rhoSimpleFoam's rho field factor and energy equation factor, and a tracer's equation factor by name alone, and relaxed
// an unnamed energy equation by 0.7.
//
// CONTROL BRAE_CONTROL_RELAX_DEFAULT_PARTIAL=1: the lookups as they were; every leg marked (C) fails under it.
#include "foam_dict.cuh"
#include "linear_solver_setup.cuh"
#include "rho_simple_controls.cuh"
#include "scalar_transport_spec.cuh"
#include "thermo_parse.cuh"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace brae;

namespace {

int failures = 0;

void check(
    bool ok,
    const std::string& what)
{
    std::printf("  %s %s\n", ok ? "ok:  " : "FAIL:", what.c_str());
    if (!ok)
    {
        ++failures;
    }
}

FoamDict fvSolution(const std::string& relax)
{
    const std::string f = "test_relaxation_default.tmp";
    {
        std::ofstream o(f);
        o << "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
          << "solvers { s { solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0; } }\n"
          << relax << "\n";
    }
    const FoamDict d = readDict(f);
    std::filesystem::remove(f);
    return d;
}

DeviceSimpleControls simpleControls(const std::string& relax)
{
    DeviceSimpleControls c;
    readRelaxationFactors(fvSolution(relax), c);
    return c;
}

ThermoCoeffs rhoControls(const std::string& relax)
{
    ThermoCoeffs c;
    const FoamDict d = fvSolution(relax);
    readCommonSolutionControls(c, ".", &d);
    return c;
}

RhoSimpleControls heControls(
    const std::string& relax,
    bool internalEnergy)
{
    return readRhoSimpleControls(fvSolution(relax), internalEnergy);
}

tracer::TracerSolverControls tracerControls(const std::string& relax)
{
    return tracer::readTracerSolverControls(fvSolution(relax), "s");
}

} // namespace

int main()
{
    std::printf("== relaxationFactors: default and the flat form ==\n");

    // the p field: p.relax() and, on a last corrector, pFinal (GeometricField.C:1099-1114)
    {
        const DeviceSimpleControls c =
            simpleControls("relaxationFactors { fields { default 0.3; } equations { U 0.7; } }");
        check(c.relaxP == scalar(0.3), "(C) fields' default answers p");
        check(c.relaxPFinal == scalar(0.3), "(C) ...and pFinal, which no entry names");
    }
    {
        const DeviceSimpleControls c = simpleControls("relaxationFactors { fields { p 0.5; default 0.3; } }");
        check(c.relaxP == scalar(0.5), "the name before the default");
        check(c.relaxPFinal == scalar(0.3), "(C) pFinal takes the default, not p's factor");
    }
    {
        // the flat form: `default` starts with neither p nor rho, so it is the equations' alone (solution.C:88-101)
        const DeviceSimpleControls c = simpleControls("relaxationFactors { default 0.6; U 0.7; }");
        check(c.relaxP == scalar(1), "flat form: default is no field factor for p");
        check(c.relaxPFinal == scalar(1), "flat form: nor for pFinal");
        check(c.hasRelaxPEqn && c.relaxPEqn == scalar(0.6), "(C) flat form: default is the p equation's factor");
    }
    {
        // the flat form re-adds its p and rho keys as words: a pattern there is matched literally
        const DeviceSimpleControls c = simpleControls("relaxationFactors { \"p.*\" 0.4; U 0.7; }");
        check(c.relaxP == scalar(1), "(C) flat form: a pattern key starting with p is no pattern for the fields");
    }

    // the transonic p equation: pEqn.relax() (fvMatrix.C:1250-1263)
    {
        const DeviceSimpleControls c = simpleControls("relaxationFactors { equations { U 0.7; default 0.6; } }");
        check(c.hasRelaxPEqn, "(C) the equations' default names the p equation");
        check(c.relaxPEqn == scalar(0.6), "(C) ...with its factor");
    }
    {
        const DeviceSimpleControls c = simpleControls("relaxationFactors { equations { U 0.7; } fields { p 0.3; } }");
        check(!c.hasRelaxPEqn, "no p and no default in equations: the p equation is not relaxed");
    }

    // rhoSimpleFoam's rho field: rho.relax() (pEqn.H:109)
    {
        const ThermoCoeffs c = rhoControls("relaxationFactors { fields { p 0.3; default 0.5; } }");
        check(c.rhoFieldRelaxed && c.relaxRho == scalar(0.5), "(C) fields' default answers rho");
    }
    {
        const ThermoCoeffs c = rhoControls("relaxationFactors { p 0.3; rho 0.4; U 0.7; }");
        check(c.rhoFieldRelaxed && c.relaxRho == scalar(0.4), "(C) flat form: rho is a field factor");
    }
    {
        const ThermoCoeffs c = rhoControls("relaxationFactors { \".*\" 0.7; }");
        check(!c.rhoFieldRelaxed && c.relaxRho == scalar(1), "flat form: a catch-all pattern is no field factor");
    }
    {
        const ThermoCoeffs c = rhoControls("relaxationFactors { fields { p 0.3; } }");
        check(!c.rhoFieldRelaxed && c.relaxRho == scalar(1), "fields without rho or a default: rho not relaxed");
    }

    // rhoSimpleFoam's energy equation: EEqn.relax() under he's own name (fvMatrix.C:1250-1263)
    {
        const RhoSimpleControls rc = heControls("relaxationFactors { equations { U 0.7; default 0.5; } }", true);
        check(rc.relaxHe == scalar(0.5), "(C) equations' default answers e");
    }
    {
        const RhoSimpleControls rc = heControls("relaxationFactors { equations { U 0.7; h 0.6; } }", true);
        check(rc.relaxHe == scalar(0), "(C) an e case does not take h's factor: not relaxed");
    }
    {
        const RhoSimpleControls rc = heControls("relaxationFactors { equations { U 0.7; } }", false);
        check(rc.relaxHe == scalar(0), "(C) h named nowhere and no default: not relaxed (not 0.7)");
    }
    {
        const RhoSimpleControls rc = heControls("relaxationFactors { equations { \".*\" 0.9; default 0.5; } }", false);
        check(rc.relaxHe == scalar(0.9), "a pattern naming h before the default");
    }
    {
        const RhoSimpleControls rc = heControls("relaxationFactors { e 0.6; p 0.3; }", true);
        check(rc.relaxHe == scalar(0.6), "(C) flat form: e an equation factor");
    }

    // a scalarTransport tracer: relaxEquation(schemesField_) (scalarTransport.C:253-254)
    {
        const tracer::TracerSolverControls c = tracerControls("relaxationFactors { equations { U 0.7; default 0.4; } }");
        check(c.relax == scalar(0.4), "(C) equations' default answers the tracer");
    }
    {
        const tracer::TracerSolverControls c = tracerControls("relaxationFactors { s 0.8; }");
        check(c.relax == scalar(0.8), "(C) flat form: the tracer's equation factor");
    }

    // a factor that is not a constant is refused by name (solution.C:345-352, a Function1 of time)
    {
        bool refused = false;
        try
        {
            DeviceSimpleControls c;
            readRelaxationFactors(fvSolution("relaxationFactors { fields { p table ((0 0.3) (10 0.7)); } }"), c);
        }
        catch (const std::runtime_error& e)
        {
            refused = std::string(e.what()).find("not a constant factor") != std::string::npos;
        }
        catch (...)
        {
            // under the control the old read takes the table's last token as a number and its parse throws: not the
            // refusal, and the run goes on to report every leg (Arrhenius 6821405: it aborted here, exit 134)
        }
        check(refused, "(C) a Function1 table on p is refused by name");
    }

    std::printf(failures ? "== FAILED (%d) ==\n" : "== PASSED ==\n", failures);
    return failures ? 1 : 0;
}
