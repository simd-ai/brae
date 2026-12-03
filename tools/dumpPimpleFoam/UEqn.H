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

UEqn.relax();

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
