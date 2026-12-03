// Solve the Momentum equation

MRF.correctBoundaryVelocity(U);

tmp<fvVectorMatrix> tUEqn
(
    fvm::ddt(U) + fvm::div(phi, U)
  + MRF.DDt(U)
  + turbulence->divDevReff(U)
 ==
    fvOptions(U)
);
fvVectorMatrix& UEqn = tUEqn.ref();

static bool mDumped = false;
const bool mDumpHere = !mDumped && pimple.firstIter() && dumpPimple::active(runTime);
if (mDumpHere)
{
    dumpPimple::scalars(runTime, "of_D0", UEqn.diag());
    dumpPimple::vectors(runTime, "of_S0", UEqn.source());
}

UEqn.relax();

if (mDumpHere)
{
    dumpPimple::scalars(runTime, "of_DR", UEqn.diag());
    dumpPimple::vectors(runTime, "of_SR", UEqn.source());
    mDumped = true;
}

fvOptions.constrain(UEqn);

if (pimple.momentumPredictor())
{
    solve(UEqn == -fvc::grad(p));

    fvOptions.correct(U);
    if (pimple.firstIter() && dumpPimple::active(runTime))
    {
        dumpPimple::vectors(runTime, "of_Upred", U.primitiveField());
        dumpPimple::scalars(runTime, "of_A", UEqn.A()().primitiveField());
    }
}
