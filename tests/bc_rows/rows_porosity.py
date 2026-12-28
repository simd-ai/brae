"""explicitPorositySource on the default drivers, on the channel's upstream half (cellZone half), against OpenFOAM
v2412. rows.py reads TYPES here.

  fvOptions-porosity  DarcyForchheimer (simpleFoam, pimpleFoam) and fixedCoeff, each on its own: Darcy, isotropic and
                  anisotropic Forchheimer, fixedCoeff's alpha, beta and rhoRef, and an anisotropic alpha and beta with
                  negative components in a rotated coordinateSystem (angledDuctExplicitFixedCoeff's form). OpenFOAM takes
                  the explicit part from U as the equation was assembled (DarcyForchheimerTemplates.C:52-57); the device
                  solver read each component after the previous one was solved. Wrong: the source dropped. Under
                  BRAE_SIMPLEFOAM_V2 the fixedCoeff arms are refused by name (the rebuilt path ran them with no
                  resistance)
  fvOptions-porosityDarcyForchheimer  (rhoSimpleFoam) Darcy and Forchheimer, whose Cd OpenFOAM builds from the per-cell
                  laminar mu and density (DarcyForchheimer.C:195-209); the default driver's kernel took the kinematic
                  viscosity and density 1. Refused by name. Wrong: the source dropped
"""
import fixtures
import rows
import rows_semisp

L = fixtures.L

V2 = 'BRAE_SIMPLEFOAM_V2'
ZONES = {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': rows_semisp.half_zone()}}
AXES = 'coordinateSystem { origin (0 0 0); e1 (1 0 0); e2 (0 1 0); }'
ROTATED = 'coordinateSystem { origin (0 0 0); e1 (0.70710678 0.70710678 0); e2 (0 0 1); }'


def porous(model, coeffs):
    return rows_semisp.options('porous { type explicitPorositySource; explicitPorositySourceCoeffs { selectionMode '
                               'cellZone; cellZone half; type %s; %sCoeffs { %s } } }' % (model, model, coeffs))


def gate_arm(name, model, coeffs):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = porous(model, coeffs)
    a['wrong_system'] = rows_semisp.options('')
    return a


def darcy_forchheimer(f):
    return [('darcy', 'DarcyForchheimer', 'd (1e6 1e6 1e6); f (0 0 0); ' + AXES),
            ('forchheimer', 'DarcyForchheimer', 'd (0 0 0); f (%r %r %r); %s' % (f, f, f, AXES)),
            ('forchheimerAniso', 'DarcyForchheimer', 'd (0 0 0); f (%r 0 0); %s' % (f, AXES))]


def b_porosity(fx, base):
    """each model on its own, against OpenFOAM. Wrong: the source dropped"""
    f = 4.0 / L
    forms = [('fixedAlpha', 'fixedCoeff', 'alpha (50 50 50); beta (0 0 0); rhoRef 1; ' + AXES),
             ('fixedBeta', 'fixedCoeff', 'alpha (0 0 0); beta (%r %r %r); rhoRef 1; %s' % (f, f, f, AXES)),
             ('fixedRotated', 'fixedCoeff', 'alpha (50 -0.2 -0.2); beta (%r -0.2 -0.2); rhoRef 1; %s' % (f, ROTATED))]
    if fx['app'] == 'rhoSimpleFoam':
        forms.append(('fixedRhoRef', 'fixedCoeff', 'alpha (50 50 50); beta (0 0 0); rhoRef 1.3; ' + AXES))
    else:
        forms = darcy_forchheimer(f) + forms
    arms = [gate_arm(*form) for form in forms]
    if fx['app'] == 'simpleFoam':
        for a in arms:
            if a['name'].startswith('fixed'):
                a['refused_under'] = (V2, r"fvOptions declares `porous` \(explicitPorositySource, fixedCoeff\): OpenFOAM "
                                          r"adds Cd = rho\*\(alpha \+ beta\*\|U\|\) to UEqn")
    return arms, dict(ZONES)


def b_darcy_forchheimer_rho(fx, base):
    """(rhoSimpleFoam) DarcyForchheimer, refused by name on the default driver. Wrong: the source dropped"""
    arms = []
    for name, model, coeffs in darcy_forchheimer(4.0 / L)[:2]:
        a = gate_arm(name, model, coeffs)
        a['refused'] = (r"source 'porous' \(explicitPorositySource, DarcyForchheimer\): OpenFOAM builds Cd = mu\*D \+ "
                        r"rho\*\|U\|\*F from the per-cell laminar viscosity and density")
        arms.append(a)
    return arms, dict(ZONES)


TYPES = {
    'fvOptions-porosity': ('any', b_porosity, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvOptions-porosityDarcyForchheimer': ('any', b_darcy_forchheimer_rho, 'rhoSimpleFoam', False),
}

UNDER = {
    'simpleFoam/fvOptions-porosity': (V2, 'simpleFoamV2.cu builds its own porosity from the host reader'),
}
