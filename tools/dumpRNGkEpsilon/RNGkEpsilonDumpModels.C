// Registers the instrumented RNGkEpsilon as a selectable compressible RAS model, so a case reaches it with
// `RASModel RNGkEpsilonDump;` and `libs ("libdumpRNGkEpsilon.so");` -- OpenFOAM's own model, its own equations,
// with writes added: the coefficients it read and, at the iteration BRAE_DUMP_STAGE_ITER names (default 1), divU, GbyNu,
// eta, R and epsilon's SuSp coefficient per cell, into <case>/rng_dump_<time>. Build: wmake libso here.
//
// What it found (2026-12-18): rhoSimpleFoam's RNGkEpsilon rows (tests/bc_rows/rows_wfcoeff.py) were 6.588e-05 from
// OpenFOAM at the model's defaults. OpenFOAM reads C3 0 (RNGkEpsilon.C:129-137); on the row's fixture divU reaches 0.199
// (rms 1.27e-02), so epsilon's SuSp coefficient ((2/3)C1 - C3)*rho*divU (:287) is not zero there, and brae's C3 -0.33
// made it 1.349 times OpenFOAM's. OpenFOAM itself run with C3 -0.33 lands 6.588e-05 from its default run, at nut's
// outlet: brae's gap to the digit. This instrumented model reproduces RNGkEpsilon to 0.
#include "turbulentFluidThermoModels.H"
#include "RNGkEpsilonDump.H"
makeRASModel(RNGkEpsilonDump);
