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
"""
import rows
import rows_heldprev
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


RKE = 'simpleFoam pimpleFoam'
TYPES = {
    'uniformMixed-UHeldRealizableKE': ('ke', with_rke(rows_heldprev.b_uniform_mixed_u), RKE, True),
    'inletOutlet-UStartRealizableKE': ('ke', with_rke(b_inlet_outlet_start), RKE, False),
    'pressureInletOutletVelocity-realizableKE': ('ke', with_rke(rows_vrow.b_piov), RKE, True),
    'freestreamVelocity-realizableKE': ('ke', with_rke(rows.b_freestream_velocity), RKE, True),
}
