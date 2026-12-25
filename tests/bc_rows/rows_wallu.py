"""U on a wall-type patch whose value is not fixed, beside the wall functions (unit WALLU). rows.py reads TYPES here
(unit_types).

epsilonWallFunction and omegaWallFunction form the near-wall cells' G from mag(Uw.snGrad()) at each turbulence correction
(epsilonWallFunctionFvPatchScalarField.C:331, omegaWallFunctionFvPatchScalarField.C:329). On a zeroGradient wall that is 0
(zeroGradientFvPatchField.H:136-139), whatever the cells do; the start's wall velocity held for the run gives |U_c - U_0|.
Each row puts U on the channel's top wall (type wall), k, epsilon or omega and nut the fixture's wall functions. Wrong:
noSlip there.

  zeroGradient-UWall*  U zeroGradient; on simpleFoam and pimpleFoam two more arms take nut calculated and nut
                       zeroGradient on that wall, where the second field's wall function still reads the wall's snGrad
  slip-UWallSST        (rhoCentralFoam) U slip, and partialSlip at a fraction 0.3: a transform patch's snGrad is formed
                       from its cells at each call (partialSlipFvPatchField.C:143-157)

rhoCentralFoam's rows run 50 steps: OpenFOAM against itself with the inlet speed moved by 1e-12 differs by 2.5e-12 there,
by 4.4e-06 at 100 steps and 2.0e-05 at the fixture's 200.
"""
import rows
import rows_lm
import rows_rkeheld

ZG = 'type zeroGradient;'
NUT = {'nutCalculated': 'type calculated; value uniform 0;', 'nutZeroGradient': ZG}
SUPERSONIC_STEPS = 50


def wall_arm(name, p, edits):
    return rows.arm(name, 'U', p, edits, [('U', p, 'type noSlip;')], {p: 'wall'})


def steps(fx, arms):
    return (arms, {'steps': SUPERSONIC_STEPS}) if fx['fluid'] == 'supersonic' else arms


def b_zg_wall(fx, base):
    """U zeroGradient on the top wall, the fixture's wall functions; on simpleFoam and pimpleFoam also with nut calculated
    and with nut zeroGradient there. Wrong: noSlip"""
    p = rows.wall(fx)
    arms = [wall_arm('U_' + p, p, [('U', p, ZG)])]
    if fx['fluid'] == 'incompressible':
        for name, entry in sorted(NUT.items()):
            arms.append(wall_arm('U_%s_%s' % (p, name), p, [('U', p, ZG), ('nut', p, entry)]))
    return steps(fx, arms)


def b_slip_wall(fx, base):
    """U slip on the top wall, and partialSlip at a fraction 0.3, the fixture's wall functions. Wrong: noSlip"""
    p = rows.wall(fx)
    return steps(fx, [wall_arm('U_' + p, p, [('U', p, 'type slip;')]),
                      wall_arm('U_%s_partialSlip' % p, p, [('U', p, 'type partialSlip; valueFraction uniform 0.3;')])])


INCOMPRESSIBLE = 'simpleFoam pimpleFoam'
TYPES = {
    'zeroGradient-UWall': ('ke', b_zg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam', False),
    'zeroGradient-UWallSST': ('ras', b_zg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam rhoCentralFoam', False),
    'zeroGradient-UWallRealizableKE': ('ke', rows_rkeheld.with_rke(b_zg_wall), INCOMPRESSIBLE, False),
    'zeroGradient-UWallLM': ('ras', rows_lm.under_lm(b_zg_wall), INCOMPRESSIBLE, False),
    'slip-UWallSST': ('ras', b_slip_wall, 'rhoCentralFoam', False),
}
