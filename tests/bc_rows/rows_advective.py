"""The advective outlets of unit U08 (Phase 2): advective, acousticWaveTransmissive and waveTransmissive. rows.py reads
TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's, src/finiteVolume/fields/fvPatchFields/derived/.

THE CONDITION. advective is a mixed condition whose refValue and valueFraction updateCoeffs rebuilds from the field's
OLD-TIME patch values, the outflow speed w = max(advectionSpeed, 0) and the ddt scheme the field's own name looks up
(advective/advectiveFvPatchField.C:171-319): alpha = w*deltaT*deltaCoeffs, Euler and CrankNicolson refValue = f_b,old and
valueFraction 1/(1 + alpha). With lInf it relaxes towards fieldInf, k = w*deltaT/lInf (:204-265). The two others are
advective with another speed: acousticWaveTransmissive the constant advectiveSpeed
(acousticWaveTransmissive/acousticWaveTransmissiveFvPatchField.C:103-108), waveTransmissive phi_b[/rho_b]/|Sf| +
sqrt(gamma/psi_b) (waveTransmissive/waveTransmissiveFvPatchField.C:108-138).

THE FIXTURE SENDS A DISTURBANCE THROUGH THE OUTLET. The condition holds the patch at its old value against the cells, so
a fixture whose flow at the outlet stands still would leave it equal to zeroGradient. Each arm starts with a disturbance
upstream of the outlet that the run carries out through it: in pimpleFoam and interFoam a shear across the channel's
height downstream of mid-length (u (1 + a sin(2 pi y/H)), no net flux), in rhoCentralFoam a pressure pulse at x = 1.4 m
whose two acoustic waves (u + c, u - c) both reach the outlet within the 200 steps.

THE WRONG FORMS (the user's decision D5, 2026-12-14). The base arm's is zeroGradient, the advective condition with
an infinite speed (valueFraction 0, the patch the cells' value at once). The lInf arm's is the same condition without
lInf and fieldInf, the relaxation left out: the variant of phase2_bc_variants.csv (advectiveFvPatchField.C:101).

THE RESTART. Each row restarts both codes half way from their own writes: the old-time patch value the first restarted
step reads is the `value` written there. acousticWaveTransmissive's write() emits advectiveSpeed and the value only
(acousticWaveTransmissiveFvPatchField.C:111-117), so OpenFOAM's restart of the lInf arm runs WITHOUT the relaxation;
brae must write the same entries and so restart the same way.
"""
import math

import fixtures
import rows


def centres():
    """the fixture's cell centres in OpenFOAM's order (blockMesh: x fastest), the channel in the x-y plane"""
    out = []
    for j in range(fixtures.NY):
        for i in range(fixtures.NX):
            out.append(((i + 0.5) * fixtures.L / fixtures.NX, (j + 0.5) * fixtures.H / fixtures.NY))
    return out


def shear_u(u, x0, a):
    """U: u everywhere, and downstream of x0 u (1 + a sin(2 pi y/H)), a shear across the height that carries no net
    flux, so the projection leaves it and the flow carries it out through the outlet"""
    v = []
    for x, y in centres():
        ux = u * (1 + a * math.sin(2 * math.pi * y / fixtures.H)) if x >= x0 else u
        v.append((ux, 0.0, 0.0))
    return fixtures.nonuniform(v)


def pulse_p(p0, x0, width, a):
    """p: p0 (1 + a exp(-((x - x0)/width)^2)), a pulse whose two acoustic waves leave by the outlet"""
    return fixtures.nonuniform([p0 * (1 + a * math.exp(-((x - x0) / width) ** 2)) for x, _ in centres()])


# per fluid: the field the condition is put on, its value at the start, the internal field that carries the
# disturbance, the condition's relaxation (fieldInf, lInf) and acousticWaveTransmissive's speed. pimpleFoam: 10 m/s,
# alpha = w deltaT deltaCoeffs = 12*4e-3*40 = 1.9 for the acoustic speed, k = w deltaT/lInf = 0.1 a step. interFoam:
# 0.2 m/s, alpha 0.08, k 0.02 a step. rhoCentralFoam: u + c = 947 m/s, alpha 0.38, k 0.019 a step over 200 steps
TARGET = {
    'incompressible': dict(field='U', start='uniform (10 0 0)', internal=lambda: {'U': shear_u(10.0, 1.0, 0.3)},
                           fieldInf='(11 0 0)', lInf=0.5, speed=12.0),
    'twoPhase': dict(field='U', start='uniform (0.2 0 0)', internal=lambda: {'U': shear_u(0.2, 1.2, 0.5)},
                     fieldInf='(0.3 0 0)', lInf=0.1, speed=0.3),
    'supersonic': dict(field='p', start='uniform 100000', internal=lambda: {'p': pulse_p(1e5, 1.4, 0.15, 0.2)},
                       fieldInf='110000', lInf=0.5, speed=500.0),
}


def outlet_arms(fx, entry):
    """the base arm (the condition against zeroGradient) and the lInf arm (against the condition without the
    relaxation), `entry` the condition's own keywords before the relaxation's and the value"""
    t = TARGET[fx['fluid']]
    f = t['field']
    plain = 'type %s; value %s;' % (entry, t['start'])
    relaxed = 'type %s; fieldInf %s; lInf %r; value %s;' % (entry, t['fieldInf'], t['lInf'], t['start'])
    a = rows.arm(f + '_outlet', f, 'outlet', [(f, 'outlet', plain)], [(f, 'outlet', 'type zeroGradient;')])
    b = rows.arm(f + '_outlet_lInf', f, 'outlet', [(f, 'outlet', relaxed)], [(f, 'outlet', plain)])
    for x in (a, b):
        x['internal'] = t['internal']()
    return [a, b]


def b_advective(fx, base):
    """advective on the outlet, its speed the outflow phi_b/|Sf| (a mass flux over rho_b in rhoCentralFoam,
    advectiveFvPatchField.C:151-167). Wrong: zeroGradient; with lInf, the same without the relaxation"""
    return outlet_arms(fx, 'advective')


def b_acoustic(fx, base):
    """acousticWaveTransmissive on the outlet, its speed the constant advectiveSpeed
    (acousticWaveTransmissiveFvPatchField.C:103-108). Wrong: zeroGradient; with lInf, the same without the relaxation"""
    return outlet_arms(fx, 'acousticWaveTransmissive; advectiveSpeed %r' % TARGET[fx['fluid']]['speed'])


def b_wave_transmissive(fx, base):
    """waveTransmissive on p at the outlet, its speed phi_b/(rho_b |Sf|) + sqrt(gamma/psi_b)
    (waveTransmissiveFvPatchField.C:108-138), gamma the fixture's air's 1.4. Wrong: zeroGradient; with lInf, the same
    without the relaxation"""
    return outlet_arms(fx, 'waveTransmissive; gamma 1.4')


TYPES = {
    'advective': ('lam', b_advective, 'interFoam rhoCentralFoam', True),
    'acousticWaveTransmissive': ('lam', b_acoustic, 'pimpleFoam interFoam rhoCentralFoam', True),
    'waveTransmissive': ('lam', b_wave_transmissive, 'rhoCentralFoam', True),
}
