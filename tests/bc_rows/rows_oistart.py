"""U's outletInlet with a start value other than its outletValue (unit OISTART). outletInlet's dictionary constructor
leaves valueFraction 0 and the file's `value`, or the cells' without one (outletInletFvPatchField.C:71-84); the first
momentum assembly's fvc::grad(U), linearUpwind's (linearUpwind.C:190) and divDevReff's (linearViscousStress.C:114), reads
that stored value as the patch's face value (surfaceInterpolationScheme.C:194, gaussGrad.C:100), although the assembly's
first fvMatrix has already switched the face to fixedValue (fvMatrix.C:396, outletInletFvPatchField.C:124). The bc rows'
outletInlet row puts it on p, and every U start there equals its outletValue.

  outletInlet-UStart  U's outlet outletInlet at 0.8 of the inlet speed, every outlet face outflow. Arm U_outlet: `value`
                      (0 0 0). Arm U_outlet_novalue: no `value`, so the cells' (the inlet speed). Wrong: `value` at the
                      outletValue, the start the device's fixedValue(outletValue) seed gives

rows.py reads TYPES here (unit_types).
"""
import rows


def b_outlet_inlet_ustart(fx, base):
    """U's outlet outletInlet at 0.8 of the inlet speed, starting at (0 0 0) and, without a `value`, at the cells'. Wrong:
    the start at the outletValue"""
    u = 0.8 * rows.u_speed(fx)
    oi = 'type outletInlet; outletValue uniform (%r 0 0);' % u
    wrong = [('U', 'outlet', oi + ' value uniform (%r 0 0);' % u)]
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', oi + ' value uniform (0 0 0);')], wrong),
            rows.arm('U_outlet_novalue', 'U', 'outlet', [('U', 'outlet', oi)], wrong)]


TYPES = {
    'outletInlet-UStart': ('any', b_outlet_inlet_ustart, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
}
