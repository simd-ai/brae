"""interFoam's start state under kOmegaSST: U's patches whose updateCoeffs evaluates, as validate() reads them (unit
INTERSTART). interFoam constructs the closure and calls validate() before any updateCoeffs of U's (createFields.H,
incompressibleInterPhaseTransportModel.C), so validate()'s grad(U) takes each patch's snGrad with its constructor's
valueFraction: Zero for pressureInletOutletVelocity (pressureInletOutletVelocityFvPatchVectorField.C:99) and for
fixedNormalInletOutletVelocity (fixedNormalInletOutletVelocityFvPatchVectorField.C:78), so that snGrad is zero, and the
calculated nut patch takes its S2 from it (kOmegaSST::correctNut). Told the flux, the face's valueFraction moves first.

  pressureInletOutletVelocity-inflowStartSST  the fixture's top opened (a patch, nut calculated, k and omega
                      zeroGradient) under its totalPressure, U's value there (0 -V 0) with V the inlet speed, so
                      every top face is inflow at the start, where told, the snGrad is the cells' tangential velocity
                      times -deltaCoeffs. Wrong: the value (0 0 0), the start no face takes flow in by. At V a fifth of
                      the inlet speed OpenFOAM tells the two apart by 2.1e-06 only
  fixedNormalInletOutletVelocity-SST  rows_vwall.py's inlet arms under kOmegaSST: with fixTangentialInflow true every
                      component is fixed on the inflow, and told, the snGrad is normalVelocity's lean times deltaCoeffs
  inletOutlet-kRestartSST  k's inlet inletOutlet at the inlet k, `value` 1, restarted at step 10: the restart's
                      constructor leaves valueFraction 0, so F1's patch snGrad of k is 0 there at its first step
                      (mixedFvPatchField.C:255-262), not the written inflow value's. Wrong: fixedValue at the inlet k

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_vwall


def b_piov_inflow_start(fx, base):
    """the top opened with pressureInletOutletVelocity at (0 -V 0), every face inflow at the start, V the inlet
    speed. Wrong: the value (0 0 0)"""
    v = rows.u_speed(fx)
    piov = 'type pressureInletOutletVelocity; value uniform (0 %r 0);'
    e = [('U', 'top', piov % -v), ('k', 'top', 'type zeroGradient;'), ('omega', 'top', 'type zeroGradient;'),
         ('nut', 'top', 'type calculated; value uniform 0;')]
    return [rows.arm('U_top', 'U', 'top', e, [('U', 'top', piov % 0.0)], {'top': 'patch'})]


def b_io_k_start(fx, base):
    """k's inlet inletOutlet at the inlet k, `value` 1. Wrong: fixedValue at the inlet k"""
    k = fixtures.turbulence_inlet(fx['fluid'])[0]
    io = 'type inletOutlet; inletValue uniform %r; value uniform 1;' % k
    wrong = [('k', 'inlet', 'type fixedValue; value uniform %r;' % k)]
    return [rows.arm('k_inlet', 'k', 'inlet', [('k', 'inlet', io)], wrong)]


TYPES = {
    'pressureInletOutletVelocity-inflowStartSST': ('ras', b_piov_inflow_start, 'interFoam', False),
    'inletOutlet-kRestartSST': ('ras', b_io_k_start, 'interFoam', True),
    'fixedNormalInletOutletVelocity-SST': ('ras', rows_vwall.b_fixed_normal_inlet_outlet, 'interFoam', False),
}
