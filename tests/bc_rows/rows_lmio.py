"""kOmegaSSTLM's flux-switched transition outlets on the default path (unit LMIO): ReThetat's outlet, then gammaInt's, at
twice (half) the inlet's value, under rows_lm's fixture. OpenFOAM switches each face in its equation's fvMatrix
(kOmegaSSTLM.C:534, :570; fvMatrix.C:396), on the flux the last pEqn made, and writes the patch as the solve's evaluate
left it. Wrong: each outlet fixed at that value.

  inletOutlet-transitionOutflowLM  inletOutlet, `value` the cells', every face outflow from the start
  inletOutlet-transitionFlowFlipLM  the same with U starting at -1 m/s: the outlet's faces inflow at the start and
                      outflow from the first pEqn on
  inletOutlet-transitionValueFlipLM  the flip with `value` the inletValue, off the cells
  inletOutlet-transitionValueFlipSkewLM, inletOutlet-transitionOutflowSkewLM  the two on the sheared channel
  inletOutlet-transitionValueSkewLM  `value` the inletValue, every face outflow from the start, on the sheared channel
  inletOutlet-transitionRestartLM  the first row restarted from each code's own write
  freestream-transitionOutletLM, freestream-transitionOutletFlipLM  freestream at the outlet, no `value`, from the start
                      and from the flip
  uniformInletOutlet-transitionOutletLM  a constant uniformInletValue, `value` the cells'
  outletInlet-transitionOutletFlipLM  outletInlet, no `value`, from the flip. Wrong: zeroGradient

On the sheared channel the gradients of the corrected laplacian read each face's stored value, the file's until its
first evaluate, which the switch leaves (inletOutletFvPatchField.C:124).

CONTROLS BRAE_CONTROL_LM_WRITE_READ_VALUE=1 writes both fields' patches as read, BRAE_CONTROL_LM_IO_AT_MOMENTUM=1
switches them at the momentum assembly, on the previous iteration's flux, BRAE_CONTROL_LM_GRAD_AFTER_UPDATE=1 takes
the gradients from the switched evaluate, each as before.

rows.py reads TYPES here (unit_types).
"""
import rows
import rows_lm

PAIRS = (('ReThetat', rows_lm.RE_IN, 2 * rows_lm.RE_IN), ('gammaInt', rows_lm.GAMMA_IN, 0.5 * rows_lm.GAMMA_IN))


def fixed(cells, v):
    return 'type fixedValue; value uniform %r;' % v


def outlet_arms(entry, wrong=fixed):
    return [rows.arm(name + '_outlet', name, 'outlet', [(name, 'outlet', entry(cells, v))],
                     [(name, 'outlet', wrong(cells, v))]) for name, cells, v in PAIRS]


def flipped(arms):
    for a in arms:
        a['internal'] = {'U': 'uniform (-1 0 0)'}
    return arms


def io_cells(cells, v):
    return 'type inletOutlet; inletValue uniform %r; value uniform %r;' % (v, cells)


def io_value(cells, v):
    return 'type inletOutlet; inletValue uniform %r; value uniform %r;' % (v, v)


def freestream(cells, v):
    return 'type freestream; freestreamValue uniform %r;' % v


def b_io_outflow(fx, base):
    """ReThetat's, then gammaInt's, outlet inletOutlet, its `value` the cells', every face outflow. Wrong: fixed"""
    return outlet_arms(io_cells)


def b_io_flip(fx, base):
    """b_io_outflow's arms with U starting at -1 m/s. Wrong: fixed"""
    return flipped(outlet_arms(io_cells))


def b_io_value_flip(fx, base):
    """the outlet inletOutlet, its `value` the inletValue, U starting at -1 m/s. Wrong: fixed"""
    return flipped(outlet_arms(io_value))


def b_io_value_flip_skew(fx, base):
    """b_io_value_flip on the sheared channel. Wrong: fixed"""
    return b_io_value_flip(fx, base), {'geometry': 'skew'}


def b_io_value_skew(fx, base):
    """the outlet inletOutlet, its `value` the inletValue, every face outflow, on the sheared channel. Wrong: fixed"""
    return outlet_arms(io_value), {'geometry': 'skew'}


def b_io_outflow_skew(fx, base):
    """b_io_outflow on the sheared channel. Wrong: fixed"""
    return b_io_outflow(fx, base), {'geometry': 'skew'}


def b_freestream(fx, base):
    """the outlet freestream at that freestreamValue, no `value`. Wrong: fixed"""
    return outlet_arms(freestream)


def b_freestream_flip(fx, base):
    """b_freestream with U starting at -1 m/s. Wrong: fixed"""
    return flipped(outlet_arms(freestream))


def b_uniform_io(fx, base):
    """the outlet uniformInletOutlet, uniformInletValue constant, `value` the cells'. Wrong: fixed"""
    return outlet_arms(lambda c, v: 'type uniformInletOutlet; uniformInletValue constant %r; value uniform %r;' % (v, c))


def b_oi_flip(fx, base):
    """the outlet outletInlet at that outletValue, no `value`, U starting at -1 m/s. Wrong: zeroGradient"""
    return flipped(outlet_arms(lambda c, v: 'type outletInlet; outletValue uniform %r;' % v,
                               lambda c, v: 'type zeroGradient;'))


SP = 'simpleFoam pimpleFoam'
TYPES = {
    'inletOutlet-transitionOutflowLM': ('ras', rows_lm.under_lm(b_io_outflow), SP, False),
    'inletOutlet-transitionFlowFlipLM': ('ras', rows_lm.under_lm(b_io_flip), SP, False),
    'inletOutlet-transitionValueFlipLM': ('ras', rows_lm.under_lm(b_io_value_flip), SP, False),
    'inletOutlet-transitionValueFlipSkewLM': ('ras', rows_lm.under_lm(b_io_value_flip_skew), SP, False),
    'inletOutlet-transitionOutflowSkewLM': ('ras', rows_lm.under_lm(b_io_outflow_skew), SP, False),
    'inletOutlet-transitionValueSkewLM': ('ras', rows_lm.under_lm(b_io_value_skew), SP, False),
    'inletOutlet-transitionRestartLM': ('ras', rows_lm.under_lm(b_io_outflow), SP, True),
    'freestream-transitionOutletLM': ('ras', rows_lm.under_lm(b_freestream), SP, False),
    'freestream-transitionOutletFlipLM': ('ras', rows_lm.under_lm(b_freestream_flip), SP, False),
    'uniformInletOutlet-transitionOutletLM': ('ras', rows_lm.under_lm(b_uniform_io), SP, False),
    'outletInlet-transitionOutletFlipLM': ('ras', rows_lm.under_lm(b_oi_flip), SP, False),
}
