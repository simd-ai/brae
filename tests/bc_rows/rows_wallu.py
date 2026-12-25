"""U on a wall-type patch whose value is not noSlip's, beside the wall functions (unit WALLU). rows.py reads TYPES here
(unit_types).

epsilonWallFunction and omegaWallFunction form the near-wall cells' G from mag(Uw.snGrad()) at each turbulence correction
(epsilonWallFunctionFvPatchScalarField.C:331, omegaWallFunctionFvPatchScalarField.C:329). On a zeroGradient wall that is 0
(zeroGradientFvPatchField.H:136-139), whatever the cells do; the start's wall velocity held for the run gives |U_c - U_0|.
Each row puts U on the channel's top wall (type wall), k, epsilon or omega and nut the fixture's wall functions. Wrong:
noSlip there, but for the coded, ramp and fixedNormalSlip rows.

  zeroGradient-UWall*  U zeroGradient; on simpleFoam and pimpleFoam two more arms take nut calculated and nut
                       zeroGradient on that wall. With magGradUw 0 the wall's nut does not reach G, so those arms differ
                       only where nut itself does (realizableKE)
  zeroGradient-UWallSpalding*  (both walls) nut nutUSpaldingWallFunction, and nutUWallFunction, on both walls: the
                       drivers take one nut wall function for every wall
  fixedGradient-UWall* U fixedGradient (-2 U/H 0 0): its snGrad is the gradient (fixedGradientFvPatchField.H:204-207)
  inletOutlet-UWall*   (pimpleFoam) U inletOutlet, value the inlet speed: mixed's snGrad (mixedFvPatchField.C:255-263).
                       simpleFoam's switch flips between OpenFOAM's own runs (5.1e-04 kEpsilon, 2.2 kOmegaSST under a 1e-12
                       inlet move), so it has no row
  codedFixedValue-UWallTime*  U codedFixedValue moving the wall downstream at half the inlet speed times (1 + t/T), T the
                       run's length: fvPatchField's snGrad from the value at the call (fvPatchField.C:220-223). Wrong: the
                       snippet at the start's time
  surfaceNormalFixedValue-UWallRamp*  (simpleFoam, the driver that ramps it) an inflow of 5 % of the inlet speed through
                       the wall, its ramp a table from 0.5 to 1 over the run. Wrong: the ramp held at 0.5
  zeroGradient-UWallRNG  zeroGradient-UWall under RNGkEpsilon, which runs the kEpsilon closure's wall functions
  slip-UWallSST        (rhoCentralFoam) U slip, and partialSlip at a fraction 0.3: a transform patch's snGrad is formed
                       from its cells at each call (partialSlipFvPatchField.C:143-157)
  fixedNormalSlip-UWallSST  (rhoCentralFoam) U fixedNormalSlip drawing the flow out at 2 % of the inlet speed,
                       rows_vwall's arm: its snGrad from the cells at the call (fixedNormalSlipFvPatchField.C:136-145).
                       Wrong: slip

rhoCentralFoam's rows run 50 steps: OpenFOAM against itself with the inlet speed moved by 1e-12 differs by 2.5e-12 there,
by 4.4e-06 at 100 steps and 2.0e-05 at the fixture's 200. Its fixedGradient row runs 20: OpenFOAM against itself with
the wall's gradient moved by 1e-12 (relative) differs by 1.3e-13 to step 31, 4.1e-11 at 38, 1.1e-08 at 49 and 9.6e-09
at 50.
"""
import fixtures
import rows
import rows_lm
import rows_rkeheld
import rows_vwall
import rows_wfcoeff

ZG = 'type zeroGradient;'
NUT = {'nutCalculated': 'type calculated; value uniform 0;', 'nutZeroGradient': ZG}
NUT_U = {'nutUSpalding': 'type nutUSpaldingWallFunction; value uniform 0;', 'nutU': 'type nutUWallFunction; value uniform 0;'}
SUPERSONIC_STEPS = 50
FIXED_GRADIENT_SUPERSONIC_STEPS = 20


def wall_arm(name, p, edits):
    return rows.arm(name, 'U', p, edits, [('U', p, 'type noSlip;')], {p: 'wall'})


def steps(fx, arms, n=SUPERSONIC_STEPS):
    return (arms, {'steps': n}) if fx['fluid'] == 'supersonic' else arms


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


def b_fns_wall(fx, base):
    """U fixedNormalSlip on the top wall, drawing the flow out at 2 % of the inlet speed, the fixture's wall functions.
    Wrong: slip"""
    return steps(fx, rows_vwall.b_fixed_normal_slip(fx, base))


def b_zg_spalding(fx, base):
    """U zeroGradient on the top wall, nut nutUSpaldingWallFunction on both walls, and nutUWallFunction. Wrong: noSlip"""
    p = rows.wall(fx)
    return [wall_arm('U_%s_%s' % (p, name), p, [('U', p, ZG)] + [('nut', w, entry) for w in rows.walls(fx)])
            for name, entry in sorted(NUT_U.items())]


def b_fg_wall(fx, base):
    """U fixedGradient (-2 U/H 0 0) on the top wall, the fixture's wall functions. Wrong: noSlip"""
    p = rows.wall(fx)
    g = -2.0 * rows.u_speed(fx) / fixtures.H
    return steps(fx, [wall_arm('U_' + p, p, [('U', p, 'type fixedGradient; gradient uniform (%r 0 0);' % g)])],
                 FIXED_GRADIENT_SUPERSONIC_STEPS)


def b_io_wall(fx, base):
    """U inletOutlet on the top wall, inletValue zero and value the inlet speed, the fixture's wall functions. Wrong:
    noSlip"""
    p = rows.wall(fx)
    e = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);' % rows.u_speed(fx)
    return [wall_arm('U_' + p, p, [('U', p, e)])]


def coded_wall(fx, frozen):
    """the top wall's codedFixedValue: half the inlet speed downstream times (1 + t/T), T the run's length, or (frozen)
    the factor at the start's time, 1"""
    u = 0.5 * rows.u_speed(fx)
    n = SUPERSONIC_STEPS if fx['fluid'] == 'supersonic' else 20
    rate = 1.0 / (n * (fixtures.time_step(fx) if fx['transient'] else 1.0))
    factor = '1.0' if frozen else '1.0 + %r*this->db().time().value()' % rate
    return ('type codedFixedValue; value uniform (%r 0 0); name wallTime;\n'
            '        code\n'
            '        #{\n'
            '            operator==(vector(%r*(%s), 0, 0));\n'
            '        #};' % (u, u, factor))


def b_coded_wall(fx, base):
    """U codedFixedValue on the top wall, moving with time, the fixture's wall functions. Wrong: the snippet at the
    start's time"""
    p = rows.wall(fx)
    return steps(fx, [rows.arm('U_' + p, 'U', p, [('U', p, coded_wall(fx, False))], [('U', p, coded_wall(fx, True))],
                               {p: 'wall'})])


def snfv_ramp(fx, frozen):
    u = rows.u_speed(fx)
    ramp = 'ramp constant 0.5;' if frozen else 'ramp table ((0 0.5) (20 1));'
    return 'type surfaceNormalFixedValue; refValue uniform %r; %s value uniform (0 0 0);' % (-0.05 * u, ramp)


def b_snfv_ramp_wall(fx, base):
    """U surfaceNormalFixedValue on the top wall, an inflow ramped in time, the fixture's wall functions. Wrong: the ramp
    held at its start"""
    p = rows.wall(fx)
    return [rows.arm('U_' + p, 'U', p, [('U', p, snfv_ramp(fx, False))], [('U', p, snfv_ramp(fx, True))], {p: 'wall'})]


def under(model, builder):
    def b(fx, base):
        built = builder(fx, base)
        arms, extra = built if isinstance(built, tuple) else (built, {})
        extra = dict(extra)
        constant = dict(extra.get('constant') or {})
        constant['turbulenceProperties'] = rows_wfcoeff.turbulence_properties(model, '')
        extra['constant'] = constant
        return arms, extra
    b.__doc__ = builder.__doc__ + '. Under ' + model
    return b


INCOMPRESSIBLE = 'simpleFoam pimpleFoam'
TYPES = {
    'zeroGradient-UWall': ('ke', b_zg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam', False),
    'zeroGradient-UWallSST': ('ras', b_zg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam rhoCentralFoam', False),
    'zeroGradient-UWallRealizableKE': ('ke', rows_rkeheld.with_rke(b_zg_wall), INCOMPRESSIBLE, False),
    'zeroGradient-UWallLM': ('ras', rows_lm.under_lm(b_zg_wall), INCOMPRESSIBLE, False),
    'slip-UWallSST': ('ras', b_slip_wall, 'rhoCentralFoam', False),
    'fixedNormalSlip-UWallSST': ('ras', b_fns_wall, 'rhoCentralFoam', False),
    'zeroGradient-UWallSpalding': ('ke', b_zg_spalding, INCOMPRESSIBLE, False),
    'zeroGradient-UWallSpaldingSST': ('ras', b_zg_spalding, INCOMPRESSIBLE, False),
    'fixedGradient-UWall': ('ke', b_fg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam', False),
    'fixedGradient-UWallSST': ('ras', b_fg_wall, INCOMPRESSIBLE + ' rhoSimpleFoam rhoCentralFoam', False),
    'inletOutlet-UWall': ('ke', b_io_wall, 'pimpleFoam', False),
    'inletOutlet-UWallSST': ('ras', b_io_wall, 'pimpleFoam', False),
    'codedFixedValue-UWallTime': ('ke', b_coded_wall, INCOMPRESSIBLE + ' rhoSimpleFoam', False),
    'codedFixedValue-UWallTimeSST': ('ras', b_coded_wall, INCOMPRESSIBLE + ' rhoSimpleFoam rhoCentralFoam', False),
    'surfaceNormalFixedValue-UWallRamp': ('ke', b_snfv_ramp_wall, 'simpleFoam', False),
    'surfaceNormalFixedValue-UWallRampSST': ('ras', b_snfv_ramp_wall, 'simpleFoam', False),
    'zeroGradient-UWallRNG': ('ke', under('RNGkEpsilon', b_zg_wall), INCOMPRESSIBLE + ' rhoSimpleFoam', False),
}
