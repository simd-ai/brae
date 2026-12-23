"""realizableKE's validate() on U's held and start faces (unit RKEHELD). rows.py reads TYPES here (unit_types).

validate() runs correctNut on the fields as read (eddyViscosity.C:119-122, simpleFoam.C:92, pimpleFoam.C:110):
rCmu from fvc::grad(U) (realizableKE.C:92-98), which takes U's patch values as read for the cells' gradient and, on a
calculated nut patch, the patch's snGrad() under its constructor's coefficients for the normal part
(gaussGrad.C:144-172). A uniformMixed face with a `value` holds that value with zero coefficients until its first
evaluate (uniformMixedFvPatchField.C:110-118); inletOutlet's and pressureInletOutletVelocity's constructors leave
valueFraction 0 (inletOutletFvPatchField.C:77-79, pressureInletOutletVelocityFvPatchVectorField.C:95-96), so their
snGrad is 0 whatever the value read. The rows run the 'ke' fixture (nutkWallFunction walls, calculated inlet and outlet)
under realizableKE:

  uniformMixed-UHeldRealizableKE   rows_heldprev.py's two held U arms (all three entries; the gradient alone), each with
                                   `value uniform (0 0 0)`, and their wrong forms. Restarted at step 10
  inletOutlet-UStartRealizableKE   U's outlet inletOutlet (inletValue 0) whose `value` is not the cells': the flow
                                   leaving at 1.2 times their speed, and coming back at a fifth of it. Wrong: the value
                                   read as the inletValue
  pressureInletOutletVelocity-realizableKE   rows_vrow.py's opened top, value (0 0 0) over cells at the fixture's speed.
                                   Restarted at step 10
  freestreamVelocity-realizableKE  rows.py's free stream through the top, freestreamVelocity's constructor valueFraction 1
                                   (freestreamVelocityFvPatchVectorField.C:55). Restarted at step 10, where the value read
                                   is the last evaluate's blend
  uniformFixedGradient-UHeldRealizableKE   rows_gen.py's U arm: the outlet's `value uniform (0 0 0)` read, its gradient
                                   zero until the first update (uniformFixedGradientFvPatchField.C:66-80). Restarted at
                                   step 10
  fluxCorrectedVelocity-realizableKE   rows_vin.py's inlet arm and the same with `value uniform (0 0 0)`: zeroGradient's
                                   dictionary constructor starts the face at the cells whatever value is read
                                   (zeroGradientFvPatchField.C:53-56), and its snGrad is zero. Restarted at step 10
  outletInlet-UStartRealizableKE   U's outlet outletInlet at 0.8 of the speed, `value uniform (0 0 0)` and, second arm, no
                                   value; the constructor leaves valueFraction 0 and the value read
                                   (outletInletFvPatchField.C:71-84). Wrong: the start at the outletValue
  uniformMixed-UHeldRealizableKE-nutU, inletOutlet-UStartRealizableKE-nutU   the two rows above with nutUWallFunction on
                                   both walls, so the calculated faces' nut comes from a velocity-law wall's closure
"""
import rows
import rows_gen
import rows_heldprev
import rows_vin
import rows_vrow
import rows_wfcoeff


def with_rke(builder):
    def b(fx, base):
        built = builder(fx, base)
        arms, extra = built if isinstance(built, tuple) else (built, {})
        extra = dict(extra)
        constant = dict(extra.get('constant') or {})
        constant['turbulenceProperties'] = rows_wfcoeff.turbulence_properties('realizableKE', '')
        extra['constant'] = constant
        return arms, extra
    b.__doc__ = (builder.__doc__ or '') + '. Under realizableKE'
    return b


def b_inlet_outlet_start(fx, base):
    """U's outlet inletOutlet, inletValue 0, its `value` the flow leaving faster than the cells (1.2 times their speed)
    and, second arm, coming back at a fifth of it. Wrong: the value read as the inletValue, 0"""
    u = rows.u_speed(fx)
    io = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);'
    w = [('U', 'outlet', io % 0.0)]
    return [rows.arm('U_outlet_value', 'U', 'outlet', [('U', 'outlet', io % (1.2 * u))], w),
            rows.arm('U_outlet_backflow', 'U', 'outlet', [('U', 'outlet', io % (-0.2 * u))], w)]


def with_rke_nutu(builder):
    inner = with_rke(builder)

    def b(fx, base):
        arms, extra = inner(fx, base)
        wall = [('nut', p, 'type nutUWallFunction; value uniform 0;') for p in rows.walls(fx)]
        for a in arms:
            a['edits'] = wall + list(a['edits'])
        return arms, extra
    b.__doc__ = inner.__doc__ + ', nutUWallFunction on both walls'
    return b


def b_uniform_fixed_gradient_u(fx, base):
    """rows_gen.py's uniformFixedGradient U arm: the outlet held at `value uniform (0 0 0)`, gradient a fifth of the
    speed. Wrong: zeroGradient"""
    return [a for a in rows_gen.b_uniform_fixed_gradient(fx, base) if a['field'] == 'U']


def b_flux_corrected_value(fx, base):
    """rows_vin.py's fluxCorrectedVelocity inlet and the same with `value uniform (0 0 0)`, which the constructor does
    not keep. Wrong: zeroGradient"""
    s, _ = rows_vin.site(fx)
    e = rows_vin.pin(fx) + [('U', s, 'type fluxCorrectedVelocity; value uniform (0 0 0);')]
    return rows_vin.b_flux_corrected(fx, base) + [rows.arm('U_%s_value0' % s, 'U', s, e, [('U', s, 'type zeroGradient;')])]


def b_outlet_inlet_start(fx, base):
    """U's outlet outletInlet at 0.8 of the speed, starting at (0 0 0) and, without a `value`, at the cells'. Wrong: the
    start at the outletValue"""
    u = 0.8 * rows.u_speed(fx)
    oi = 'type outletInlet; outletValue uniform (%r 0 0);' % u
    wrong = [('U', 'outlet', oi + ' value uniform (%r 0 0);' % u)]
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', oi + ' value uniform (0 0 0);')], wrong),
            rows.arm('U_outlet_novalue', 'U', 'outlet', [('U', 'outlet', oi)], wrong)]


RKE = 'simpleFoam pimpleFoam'
TYPES = {
    'uniformMixed-UHeldRealizableKE': ('ke', with_rke(rows_heldprev.b_uniform_mixed_u), RKE, True),
    'inletOutlet-UStartRealizableKE': ('ke', with_rke(b_inlet_outlet_start), RKE, False),
    'pressureInletOutletVelocity-realizableKE': ('ke', with_rke(rows_vrow.b_piov), RKE, True),
    'freestreamVelocity-realizableKE': ('ke', with_rke(rows.b_freestream_velocity), RKE, True),
    'uniformFixedGradient-UHeldRealizableKE': ('ke', with_rke(b_uniform_fixed_gradient_u), RKE, True),
    'fluxCorrectedVelocity-realizableKE': ('ke', with_rke(b_flux_corrected_value), RKE, True),
    'outletInlet-UStartRealizableKE': ('ke', with_rke(b_outlet_inlet_start), RKE, False),
    'uniformMixed-UHeldRealizableKE-nutU': ('ke', with_rke_nutu(rows_heldprev.b_uniform_mixed_u), RKE, True),
    'inletOutlet-UStartRealizableKE-nutU': ('ke', with_rke_nutu(b_inlet_outlet_start), RKE, False),
}
