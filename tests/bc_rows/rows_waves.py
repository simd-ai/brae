"""interFoam's wave inlet conditions of WP1 (Phase 2, batch 3): a still tank 0.25 m deep with a StokesI paddle on the
inlet, as tutorials/multiphase/interFoam/laminar/waves/stokesI sets one up (constant/waveProperties, the inlet's waveAlpha
and waveVelocity). rows.py reads TYPES here (unit_types).

The channel lies in the x-z plane with gravity along -z (fixtures geometry 'xz'), as in every OpenFOAM wave tutorial:
waveModel.C:63-74 builds its local frame as tensor(x, y, z) and then maps points with its TRANSPOSE, which is the
identity under gravity along -z but turns the paddle upside down under gravity along -y (measured on the x-y channel:
water on the inlet's upper half, 447 m/s by step 20). The paddle's wave is 0.02 m high with a 0.5 s period and a
0.05 s ramp, so the 20 steps of 0.01 s see it rise; its active absorption reads the level from alpha at the paddle, so
both conditions act together. Each row's wrong form replaces only its own condition (the user's decision D5,
2026-12-14).
"""
import fixtures
import rows

DEPTH = 0.5 * fixtures.H

WAVE_PROPERTIES = fixtures.header('dictionary', 'waveProperties') + """
inlet
{
    alpha           alpha.water;
    waveModel       StokesI;
    nPaddle         1;
    waveHeight      0.02;
    waveAngle       0.0;
    rampTime        0.05;
    activeAbsorption yes;
    wavePeriod      0.5;
}
"""


# The outlet is a wall: the paddle drives no mean flow, so an open outlet's inletOutlet switched on fluxes of round-off
# size, and the two codes took opposite branches on 5 of its 16 faces (job 6704476: U 9.0e-5 on the outlet, the
# interior's U difference growing from 3e-9 at the paddle to 1e-7 at the outlet column, the inlet itself 1.9e-9).
CLOSED_OUTLET = [('U', 'outlet', 'type noSlip;'),
                 ('p_rgh', 'outlet', 'type fixedFluxPressure; value uniform 0;'),
                 ('alpha.water', 'outlet', 'type zeroGradient;')]


def wave_arm(name, field, wrong):
    a = rows.arm(name, field, 'inlet',
                 [('alpha.water', 'inlet', 'type waveAlpha; value uniform 0;'),
                  ('U', 'inlet', 'type waveVelocity; value uniform (0 0 0);')] + CLOSED_OUTLET,
                 wrong, {'outlet': 'wall'})
    a['internal'] = {'U': 'uniform (0 0 0)'}
    return a


def extra():
    return {'constant': {'waveProperties': WAVE_PROPERTIES}, 'set_box': (-1, -1, fixtures.L + 1, DEPTH),
            'geometry': 'xz'}


def b_wave_alpha(fx, base):
    """the paddle's alpha: water below the wave's surface on each inlet face (waveAlphaFvPatchScalarField.C). Wrong:
    zeroGradient, the tank's level carried to the inlet"""
    return [wave_arm('alpha_inlet', 'alpha.water', [('alpha.water', 'inlet', 'type zeroGradient;')])], extra()


def b_wave_velocity(fx, base):
    """the paddle's velocity: the StokesI orbital velocity under the wave, with active absorption
    (waveVelocityFvPatchVectorField.C). Wrong: the paddle held still, fixedValue zero"""
    return [wave_arm('U_inlet', 'U', [('U', 'inlet', 'type fixedValue; value uniform (0 0 0);')])], extra()


# restart: the wave model is a function of time, its ramp included (waveModel.C:349-404, timeCoeff), and carries the
# reference depth it measured from alpha at the start: it adds waterDepthRef to its own dictionary, which it writes
# under <time>/uniform and reads back on a restart (waveModel.C:253-262, :322-343), so a restart that measured the
# depth again from the restarted alpha would move the paddle's level
TYPES = {
    'waveAlpha': ('any', b_wave_alpha, 'interFoam', True),
    'waveVelocity': ('any', b_wave_velocity, 'interFoam', True),
}

# The wave rows run brae with the case's own p_rgh solver (BRAE_PRESSURE_CASE_SOLVER), which selects the linear solver
# only. On the default path brae solves p_rgh with its AMG-PCG and OpenFOAM with the case's PCG/DIC: two iterates of
# one system, both at tolerance 1e-12, which the free surface and the paddle's level feedback carry into U.
WHY = ('default path 5.6e-8 (U internal, largest on the free-surface row; the inlet 1.9e-9): brae\'s AMG-PCG and the '
       'case\'s PCG/DIC stop at different iterates of the same p_rgh system and the moving free surface carries the '
       'difference; with the case\'s solver 2.7e-12, the inlet 5.5e-15 (Arrhenius 6705077, 6705566)')
CASE_SOLVER = {
    'interFoam/waveAlpha': ('BRAE_PRESSURE_CASE_SOLVER', WHY),
    'interFoam/waveVelocity': ('BRAE_PRESSURE_CASE_SOLVER', WHY),
}
