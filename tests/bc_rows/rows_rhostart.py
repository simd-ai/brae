"""rhoSimpleFoam's turbulence starts at a size its fixture tells apart (unit RHOSTART). The incompressible fixtures' starts
(rows_oistart.py, rows_interstart.py) move rhoSimpleFoam's fields by less than the bound's 1e3 premise; a hundred times the
inlet value moves them by 1e-3 or more. The stored start is what the first assembly and the calculated nut patch read
(inletOutletFvPatchField.C:64-85, outletInletFvPatchField.C:71-84). Measured over 20 steps against OpenFOAM, the
default path and the OF-mirror (BRAE_RHOSIMPLEFOAM_MIRROR=1, =cuda):

  inletOutlet-kStartFarSST     k's inlet inletOutlet at the inlet k, `value` 100 times it. Wrong: fixedValue at the
                               inlet k. Premise 9.1e-04; default 2.1e-13, mirror 6.1e-12, cuda 6.7e-12
  inletOutlet-kRestartFarSST   the same restarted at step 10. Restart: default 2.4e-13, mirror 9.8e-11, cuda 9.8e-11
  inletOutlet-kStartFarKE      kStartFarSST under kEpsilon. Premise 7.6e-02; default 2.6e-13, mirror 1.9e-11, cuda
                               1.3e-11
  outletInlet-kStartFar        (kOmegaSST) k's outlet outletInlet at its inlet value, `value` 100 times it. Wrong: `value`
                               at the outletValue. Premise 3.0e-02; default 3.0e-13, mirror 6.7e-12, cuda 1.0e-11
  outletInlet-epsilonStartFar  (kEpsilon) the same on epsilon. Premise 8.3e-04; default 1.3e-12, mirror 4.0e-12, cuda
                               9.4e-12
  outletInlet-omegaFar         (kOmegaSST) omega's outlet outletInlet at 100 times its inlet value, `value` at the inlet
                               value or none. Wrong: zeroGradient. Premise 8.2e-01; default 3.1e-13, mirror 4.9e-12, cuda
                               6.5e-12

Not rows: under kEpsilon OpenFOAM aborts with k's outlet outletInlet started at 100 times its inlet value, and with
epsilon's outlet outletInlet at 100 times its inlet value. rows_oistart's outletInlet-kFar under kEpsilon passes on the
default path (1.3e-09) and misses on the mirrors at step 20 (1.0e-06, cuda 1.8e-06), each mirror step within 2.2e-11 of
OpenFOAM's one step from OpenFOAM's own fields, the default path's within 3.7e-13: the case amplifies a step's difference
about 1e4-fold over the 20 steps.

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_oistart


def b_io_k_far(fx, base):
    """k's inlet inletOutlet at the inlet k, `value` 100 times it. Wrong: fixedValue at the inlet k"""
    k = fixtures.turbulence_inlet(fx['fluid'])[0]
    io = 'type inletOutlet; inletValue uniform %r; value uniform %r;' % (k, 100 * k)
    return [rows.arm('k_inlet', 'k', 'inlet', [('k', 'inlet', io)],
                     [('k', 'inlet', 'type fixedValue; value uniform %r;' % k)])]


def b_omega_far(fx, base):
    """omega's outlet outletInlet at 100 times its inlet value, `value` at the inlet value or none. Wrong:
    zeroGradient"""
    omega = fixtures.turbulence_inlet(fx['fluid'])[1]
    oi = 'type outletInlet; outletValue uniform %r;' % (100 * omega)
    wrong = [('omega', 'outlet', 'type zeroGradient;')]
    return [rows.arm('omega_outlet', 'omega', 'outlet', [('omega', 'outlet', oi + ' value uniform %r;' % omega)], wrong),
            rows.arm('omega_outlet_novalue', 'omega', 'outlet', [('omega', 'outlet', oi)], wrong)]


R = 'rhoSimpleFoam'
TYPES = {
    'inletOutlet-kStartFarSST': ('ras', b_io_k_far, R, False),
    'inletOutlet-kRestartFarSST': ('ras', b_io_k_far, R, True),
    'inletOutlet-kStartFarKE': ('ke', b_io_k_far, R, False),
    'outletInlet-kStartFar': ('ras', rows_oistart.scalar_start('k', 100), R, False),
    'outletInlet-epsilonStartFar': ('ke', rows_oistart.scalar_start('epsilon', 100), R, False),
    'outletInlet-omegaFar': ('ras', b_omega_far, R, False),
}
