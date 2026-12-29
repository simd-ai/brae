"""The atmospheric boundary layer's directions and reference speed as OpenFOAM takes them (unit ABLFORM).
atmBoundaryLayer::flowDir() and zDir() return the direction over its magnitude (atmBoundaryLayer.C:129-162), and Ustar is
kappa Uref/log((Zref + z0)/z0) with Uref signed (:165-180). brae's factory took zDir as given and the magnitude of Uref.

  atmBoundaryLayerInlet*-zDirScaled  rows.py's atmospheric inlet (U, k, omega, epsilon on the inlet) with zDir (0 2 0):
                                     the heights measured along the unit y axis. Wrong: fixedValue at the fixture's
                                     inlet value, as rows.py's rows
  atmBoundaryLayerInletVelocity-negativeUref
                                     the velocity alone with flowDir (-1 0 0) and Uref the negative of rows.py's: Ustar
                                     negative, the profile along +x as rows.py's. Wrong: fixedValue at the fixture's
                                     inlet value

rows.py reads TYPES here (unit_types).
"""
import rows

ZDIR2 = 'flowDir (1 0 0); zDir (0 2 0); Uref %r; Zref 0.25; z0 uniform 0.01; d uniform 0;'
UNEG = 'flowDir (-1 0 0); zDir (0 1 0); Uref %r; Zref 0.25; z0 uniform 0.01; d uniform 0;'
KIND = {'U': 'atmBoundaryLayerInletVelocity', 'k': 'atmBoundaryLayerInletK', 'omega': 'atmBoundaryLayerInletOmega',
        'epsilon': 'atmBoundaryLayerInletEpsilon'}


def b_zdir(field):
    def b(fx, base):
        """the inlet's atmospheric profile with zDir (0 2 0). Wrong: fixedValue at the fixture's inlet value"""
        abl = ZDIR2 % rows.u_speed(fx)
        e = [(f, 'inlet', 'type %s; %s value %s;' % (t, abl, rows.base_value(base, f, 'inlet')))
             for f, t in KIND.items() if f in base]
        return [rows.arm(field + '_inlet', field, 'inlet', e,
                         [(field, 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, field, 'inlet'))])]
    return b


def b_negative_uref(fx, base):
    """the inlet velocity's profile from flowDir (-1 0 0) and a negative Uref. Wrong: fixedValue at the inlet value"""
    e = 'type atmBoundaryLayerInletVelocity; %s value %s;' % (UNEG % -rows.u_speed(fx), rows.base_value(base, 'U', 'inlet'))
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', e)],
                     [('U', 'inlet', 'type fixedValue; value %s;' % rows.base_value(base, 'U', 'inlet'))])]


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'atmBoundaryLayerInletVelocity-zDirScaled': ('ras', b_zdir('U'), ALL, False),
    'atmBoundaryLayerInletK-zDirScaled': ('ras', b_zdir('k'), ALL, False),
    'atmBoundaryLayerInletOmega-zDirScaled': ('ras', b_zdir('omega'), ALL, False),
    'atmBoundaryLayerInletEpsilon-zDirScaled': ('ke', b_zdir('epsilon'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam',
                                                False),
    'atmBoundaryLayerInletVelocity-negativeUref': ('ras', b_negative_uref, ALL, False),
}
