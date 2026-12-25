"""The atmospheric boundary layer's height below the displacement d, and its start value (unit ABLHEIGHT).
atmBoundaryLayer measures the profile from z - groundMin - d + z0 with no clamp (atmBoundaryLayer.C:218-265): a face
centre below d but above d - z0 gives log((z - d + z0)/z0) < 0, a negative velocity and an omega or epsilon above the
value at z = d. brae's factory clamped z - d at 0, so such a face held the profile's value at z = d. The rows' channel
has its lowest inlet face centre at y = 0.015625 (16 cells over 0.5 m) and z0 0.01.

  atmBoundaryLayerInlet*-belowD    rows.py's atmospheric inlet with d 0.02 on the field's entry (the others at d 0), the
                                   lowest face's z - d + z0 0.005625: U -1.77 there, omega and epsilon 1.78 times the
                                   value at z = d; k with C1 0.5 (the YGCJ factor sqrt(C1 log((z - d + z0)/z0) + C2),
                                   :238-254), as k is height-constant at C1 0. Wrong: the field's profile with z - d
                                   clamped at 0, an inletOutlet on those values. The velocity's row runs kEpsilon, and
                                   kOmegaSST as -belowDSST (interFoam too), simpleFoam's with p solved tighter (TIGHT_P,
                                   below)
  atmBoundaryLayerInletK-belowDAll every entry with d 0.02, k's with C1 0.5. Wrong: every profile clamped as above.
                                   simpleFoam's row runs TIGHT_P and stops at step STEPS_ALL (below)
  atmBoundaryLayerInlet*-belowDminusZ0
                                   refusal: the field's entry with d 0.03, the lowest face's z - d + z0 -0.004375, the
                                   others at d 0. OpenFOAM v2412 measured there: U, k and epsilon NaN on the face (the
                                   log of a negative number; trapFpe traps nothing on aarch64), so simpleFoam writes nan
                                   in every field and pimpleFoam stops reading nan back from its solver data; omega alone
                                   runs, -2338 on the face and nut there 359 (simpleFoam) and 391 (pimpleFoam) at step
                                   20, where brae run on under the control gives 0.0064. brae refuses the face by name
  atmBoundaryLayerInlet*-initABLFalse
                                   rows.py's atmospheric inlet with the field's entry initABL false and its value the
                                   fixture's uniform inlet value: each constructor keeps the file's value until the
                                   first evaluate (atmBoundaryLayerInlet*FvPatchField.C, readValueEntry MUST_READ),
                                   the profile only its refValue. Wrong: initABL true, the value the profile. The
                                   velocity's row runs kOmegaSST only (-initABLFalseSST): validate()'s grad(U) reads the
                                   patch's snGrad, (refValue - U_c) deltaCoeffs at valueFraction 1
  atmBoundaryLayerInlet*-initABLFalseRestart
                                   rows.py's atmospheric inlet run to step 10 and restarted, each code from its own write,
                                   that write's field patch (initABL false) set to the fixture's uniform inlet value
                                   (the velocity's under kOmegaSST, -initABLFalseRestartSST). Wrong: fixedValue at that
                                   value. interFoam runs omega's two and k's under kOmegaSST (-initABLFalseSST): F1's
                                   patch snGrad is (refValue - cell) deltaCoeffs, k's at its constructor's valueFraction
                                   1 and omega's after its switch, not the stored value's (mixedFvPatchField.C:255-262).
                                   rhoSimpleFoam and rhoCentralFoam run omega's two and k's too, and k's restarted under
                                   kOmegaSST (-initABLFalseRestartSST, with interFoam); rhoCentralFoam the velocity's
                                   two, whose validate() takes grad(U) from the patch's stored value (gaussGrad.C:100)

simpleFoam's kOmegaSST run with the lowest face below d flows out of that face (U -1033 there at step 1) and carries
where a linear solve stops forward. OpenFOAM against itself with only its p solver changed, GAMG to PCG-DIC at the
fixture's tolerances, is 1.05e-08 apart at step 20 with the velocity's d 0.02 and 1.00e-07 with every entry's, where
brae is 1.08e-08 and 1.37e-07 from OpenFOAM, step for step the same growth (a hundredfold at step 3 in both). With p
solved by PCG-DIC to 1e-14 in both codes brae is 2.35e-10 and 1.68e-08 at step 20, and 2.38e-10 at step 8 with every
entry's; OpenFOAM's PCG-DIC there against its GAMG (stalled near 3e-13) is 4.69e-10, 1.49e-08 and 2.07e-10.
pimpleFoam's rows keep the fixture's solves: brae 4.6e-12 with every entry's, OpenFOAM's GAMG against PCG-DIC 4.9e-12

rows.py reads TYPES here (unit_types).
"""
import math
import os
import re

import fixtures
import rows

UREF_ZREF_Z0 = 'flowDir (1 0 0); zDir (0 1 0); Uref %r; Zref 0.25; z0 uniform 0.01; d uniform %r;%s'
Z0 = 0.01
ZREF = 0.25
KAPPA = 0.41
CMU = 0.09
D_BELOW = 0.02
C1_K = 0.5
KIND = {'U': 'atmBoundaryLayerInletVelocity', 'k': 'atmBoundaryLayerInletK', 'omega': 'atmBoundaryLayerInletOmega',
        'epsilon': 'atmBoundaryLayerInletEpsilon'}


def profile(field, uref, d, c1, y, clamp):
    """OpenFOAM's profile at height y (atmBoundaryLayer.C:165-265, groundMin 0: the inlet's lowest point), z - d
    clamped at 0 when `clamp`"""
    zr = y - d
    if clamp and zr < 0:
        zr = 0.0
    h = zr + Z0
    ustar = KAPPA * uref / math.log((ZREF + Z0) / Z0)
    ygcj = math.sqrt(c1 * math.log(h / Z0) + 1.0)
    if field == 'U':
        return (ustar / KAPPA * math.log(h / Z0), 0.0, 0.0)
    if field == 'k':
        return ustar * ustar / math.sqrt(CMU) * ygcj
    if field == 'epsilon':
        return ustar ** 3 / (KAPPA * h) * ygcj
    return ustar / (KAPPA * math.sqrt(CMU) * h)


def clamped(field, uref, d, c1):
    def entry(centres):
        v = fixtures.nonuniform([profile(field, uref, d, c1, c[1], True) for c in centres])
        return 'type inletOutlet; inletValue %s; value %s;' % (v, v)
    return entry


def b_below(field):
    def b(fx, base):
        """the field's atmospheric profile with d 0.02, the lowest face below d (k with C1 0.5), the others at d 0.
        Wrong: the field's profile with z - d clamped at 0"""
        uref = rows.u_speed(fx)
        c1 = C1_K if field == 'k' else 0.0
        e = []
        for f, t in KIND.items():
            if f in base:
                abl = UREF_ZREF_Z0 % ((uref, D_BELOW, ' C1 %r;' % c1 if c1 else '') if f == field else (uref, 0.0, ''))
                e.append((f, 'inlet', 'type %s; %s value %s;' % (t, abl, rows.base_value(base, f, 'inlet'))))
        return [rows.arm(field + '_inlet', field, 'inlet', e, [(field, 'inlet', clamped(field, uref, D_BELOW, c1))])]
    return b


# simpleFoam's p solve in the kOmegaSST rows below d (module doc): PCG-DIC, which reaches it in at most 80 iterations
# there where GAMG stalls near 3e-13; and the step every entry's row stops at
TIGHT_P = '1e-14'
STEPS_ALL = 8


def tight_p(fx, arms):
    """the arms, their wrong forms too, with the fixture's fvSolution but p solved by PCG-DIC to TIGHT_P"""
    s = fixtures.solution(fx, None, 'PCG')
    assert s.count('tolerance 1e-12;') == 1, 'the fixture\'s p tolerance moved'
    s = s.replace('tolerance 1e-12;', 'tolerance %s;' % TIGHT_P)
    for a in arms:
        a['system'] = dict(a.get('system') or {}, fvSolution=s)
    return arms


def b_below_sst(fx, base):
    """the velocity's atmospheric profile with d 0.02, the lowest face below d, the others at d 0, under kOmegaSST
    (simpleFoam's p solved to TIGHT_P). Wrong: the profile with z - d clamped at 0"""
    arms = b_below('U')(fx, base)
    return arms if fx['transient'] else tight_p(fx, arms)


def b_below_all(fx, base):
    """every entry's atmospheric profile with d 0.02, the lowest face below d, k's with C1 0.5 (simpleFoam's p solved
    to TIGHT_P, STEPS_ALL steps). Wrong: every profile with z - d clamped at 0"""
    uref = rows.u_speed(fx)
    e, w = [], []
    for f, t in KIND.items():
        if f in base:
            c1 = C1_K if f == 'k' else 0.0
            abl = UREF_ZREF_Z0 % (uref, D_BELOW, ' C1 %r;' % c1 if c1 else '')
            e.append((f, 'inlet', 'type %s; %s value %s;' % (t, abl, rows.base_value(base, f, 'inlet'))))
            w.append((f, 'inlet', clamped(f, uref, D_BELOW, c1)))
    arms = [rows.arm('k_inlet', 'k', 'inlet', e, w)]
    return arms if fx['transient'] else (tight_p(fx, arms), {'steps': STEPS_ALL})


def b_init_false(field):
    def b(fx, base):
        """the inlet's atmospheric profile, the field's entry initABL false with the fixture's uniform inlet value.
        Wrong: initABL true, the value the profile"""
        abl = UREF_ZREF_Z0 % (rows.u_speed(fx), 0.0, '')
        e = []
        for f, t in KIND.items():
            if f in base:
                init = ' initABL false;' if f == field else ''
                e.append((f, 'inlet', 'type %s; %s%s value %s;' % (t, abl, init, rows.base_value(base, f, 'inlet'))))
        w = [(field, 'inlet', 'type %s; %s value %s;' % (KIND[field], abl, rows.base_value(base, field, 'inlet')))]
        return [rows.arm(field + '_inlet', field, 'inlet', e, w)]
    return b


D_REFUSED = 0.03


def b_refused(field):
    def b(fx, base):
        """the field's atmospheric profile with d 0.03, its lowest face below d - z0, refused. Wrong: the profile with
        z - d clamped at 0"""
        uref = rows.u_speed(fx)
        e = [(f, 'inlet', 'type %s; %s value %s;' % (t, UREF_ZREF_Z0 % (uref, D_REFUSED if f == field else 0.0, ''),
                                                    rows.base_value(base, f, 'inlet')))
             for f, t in KIND.items() if f in base]
        a = rows.arm(field + '_inlet', field, 'inlet', e, [(field, 'inlet', clamped(field, uref, D_REFUSED, 0.0))])
        a['refused'] = r"%s on patch 'inlet': face 0 lies at or below d - z0" % KIND[field]
        return [a]
    return b


def patch_value(field, patch, value):
    """a restart_edit: the field's patch entry in the restart step's directory with `value` in place of its own"""
    def edit(tdir):
        path = os.path.join(tdir, field)
        text = open(path).read()
        m = re.compile(r'\b%s\s*\{' % re.escape(patch)).search(text, text.index('boundaryField'))
        end = text.index('}', m.end())
        block = re.sub(r'(?<![A-Za-z])value\s[^;]*;', 'value %s;' % value, text[m.end():end], count=1)
        open(path, 'w').write(text[:m.end()] + block + text[end:])
    return edit


def b_restart_off(field):
    def b(fx, base):
        """the inlet's atmospheric profile, restarted at step 10 with the field's patch value the fixture's uniform
        inlet value. Wrong: fixedValue at that value"""
        abl = UREF_ZREF_Z0 % (rows.u_speed(fx), 0.0, '')
        v = rows.base_value(base, field, 'inlet')
        e = [(f, 'inlet', 'type %s; %s value %s;' % (t, abl, rows.base_value(base, f, 'inlet')))
             for f, t in KIND.items() if f in base]
        a = rows.arm(field + '_inlet', field, 'inlet', e, [(field, 'inlet', 'type fixedValue; value %s;' % v)])
        a['restart_edit'] = patch_value(field, 'inlet', v)
        return [a]
    return b


SP = 'simpleFoam pimpleFoam'
RIR = 'rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'atmBoundaryLayerInletVelocity-belowD': ('ke', b_below('U'), SP, False),
    'atmBoundaryLayerInletVelocity-belowDSST': ('ras', b_below_sst, SP + ' interFoam', False),
    'atmBoundaryLayerInletK-belowD': ('ras', b_below('k'), SP, False),
    'atmBoundaryLayerInletK-belowDAll': ('ras', b_below_all, SP, False),
    'atmBoundaryLayerInletOmega-belowD': ('ras', b_below('omega'), SP, False),
    'atmBoundaryLayerInletEpsilon-belowD': ('ke', b_below('epsilon'), SP, False),
    'atmBoundaryLayerInletVelocity-belowDminusZ0': ('ras', b_refused('U'), SP, False),
    'atmBoundaryLayerInletK-belowDminusZ0': ('ras', b_refused('k'), SP, False),
    'atmBoundaryLayerInletOmega-belowDminusZ0': ('ras', b_refused('omega'), SP, False),
    'atmBoundaryLayerInletEpsilon-belowDminusZ0': ('ke', b_refused('epsilon'), SP, False),
    'atmBoundaryLayerInletK-initABLFalse': ('ke', b_init_false('k'), SP, False),
    'atmBoundaryLayerInletEpsilon-initABLFalse': ('ke', b_init_false('epsilon'), SP, False),
    'atmBoundaryLayerInletOmega-initABLFalse': ('ras', b_init_false('omega'), SP + ' ' + RIR, False),
    'atmBoundaryLayerInletVelocity-initABLFalseRestartSST': ('ras', b_restart_off('U'), SP + ' rhoCentralFoam', True),
    'atmBoundaryLayerInletK-initABLFalseRestart': ('ke', b_restart_off('k'), SP, True),
    'atmBoundaryLayerInletEpsilon-initABLFalseRestart': ('ke', b_restart_off('epsilon'), SP, True),
    'atmBoundaryLayerInletOmega-initABLFalseRestart': ('ras', b_restart_off('omega'), SP + ' ' + RIR, True),
    'atmBoundaryLayerInletVelocity-initABLFalseSST': ('ras', b_init_false('U'), SP + ' rhoCentralFoam', False),
    'atmBoundaryLayerInletK-initABLFalseSST': ('ras', b_init_false('k'), SP + ' ' + RIR, False),
    'atmBoundaryLayerInletK-initABLFalseRestartSST': ('ras', b_restart_off('k'), RIR, True),
}

# rhoSimpleFoam's forms (the rho fixtures), but the velocity's under kOmegaSST below d, where OpenFOAM stops (-belowDSSTStop)
RHO_FORMS = ('atmBoundaryLayerInletVelocity-belowD', 'atmBoundaryLayerInletK-belowD', 'atmBoundaryLayerInletOmega-belowD',
             'atmBoundaryLayerInletEpsilon-belowD', 'atmBoundaryLayerInletVelocity-belowDminusZ0',
             'atmBoundaryLayerInletK-belowDminusZ0', 'atmBoundaryLayerInletOmega-belowDminusZ0',
             'atmBoundaryLayerInletEpsilon-belowDminusZ0', 'atmBoundaryLayerInletK-initABLFalse',
             'atmBoundaryLayerInletEpsilon-initABLFalse', 'atmBoundaryLayerInletOmega-initABLFalse',
             'atmBoundaryLayerInletVelocity-initABLFalseRestartSST', 'atmBoundaryLayerInletK-initABLFalseRestart',
             'atmBoundaryLayerInletEpsilon-initABLFalseRestart', 'atmBoundaryLayerInletOmega-initABLFalseRestart',
             'atmBoundaryLayerInletVelocity-initABLFalseSST', 'atmBoundaryLayerInletK-initABLFalseSST')
for _t in RHO_FORMS:
    TYPES[_t] = TYPES[_t][:2] + (TYPES[_t][2] + ' rhoSimpleFoam',) + TYPES[_t][3:]

NEGATIVE_T0 = r'Negative initial temperature T0: (?P<value>-?\d+(?:\.\d*)?(?:e[-+]?\d+)?)'


def b_below_stop(fx, base):
    """the velocity's profile with d 0.02 under kOmegaSST: OpenFOAM v2412 stops at Time = 5 on cell 0's T after step 4,
    "Negative initial temperature T0: -34.972280349028402" (thermoI.H:55-60); brae must stop there with that message"""
    arms = b_below('U')(fx, base)
    for a in arms:
        a['stop'] = (NEGATIVE_T0, "species::thermo::T's negative initial temperature, from cell 0's T after step 4")
        a['stop_time'] = True
    return arms


TYPES['atmBoundaryLayerInletVelocity-belowDSSTStop'] = ('ras', b_below_stop, 'rhoSimpleFoam', False)


def b_below_step4(fx, base):
    """the stop row's case to step 4, where cell 0's rho is -6.2: k's and omega's SuSp terms split on the sign of the
    whole coefficient, rho in it (fvmSup.C:268-270). Wrong: the field's profile with z - d clamped at 0"""
    return b_below('U')(fx, base), {'steps': 4}


TYPES['atmBoundaryLayerInletVelocity-belowDSSTStep4'] = ('ras', b_below_step4, 'rhoSimpleFoam', False)


def b_below_ke(fx, base):
    """the velocity's profile with d 0.02 and Uref 7 times the fixture's under kEpsilon, to step 14, where 14 cells' rho is
    negative: k's and epsilon's SuSp split on the whole coefficient (fvmSup.C:268-270). Wrong: Uref 5 times, rho > 0"""
    def entries(scale):
        uref = rows.u_speed(fx) * scale
        return [(f, 'inlet', 'type %s; %s value %s;' % (t, UREF_ZREF_Z0 % (uref, D_BELOW if f == 'U' else 0.0, ''),
                                                      rows.base_value(base, f, 'inlet')))
                for f, t in KIND.items() if f in base]
    return [rows.arm('U_inlet', 'U', 'inlet', entries(UREF_KE_SCALE), entries(UREF_KE_WRONG))], {'steps': 14}


# OpenFOAM v2412 on that case: Uref 7 times stops at Time = 15, 5 times runs 20 steps with T above 62
UREF_KE_SCALE, UREF_KE_WRONG = 7, 5
TYPES['atmBoundaryLayerInletVelocity-belowDKEStep14'] = ('ke', b_below_ke, 'rhoSimpleFoam', False)
