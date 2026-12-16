"""The synthetic-turbulence inlets of unit U07 (Phase 2): turbulentDFSEMInlet, turbulentDigitalFilterInlet and turbulentInlet
on U, each drawing a new inlet once a time index. rows.py reads TYPES here (unit_types); the RAS inlets on k and omega and the
atmospheric inlets are rows.py's own rows.

WHERE EACH ACTS. U on the channel's inlet, the inlet's fixedValue replaced. The two generators that read a profile read it
from constant/boundaryData/inlet through mappedFile `nearest` (the planeChannel tutorial's form), its sample points the
inlet's sixteen face centres, so every face reads one point exactly: the mean the fixture's inflow, R a 10 % intensity
(5 % at Mach 1.7) with a shear stress, anisotropic and realisable, and DFSEM's L.

THE CLOCK. Each draws at its first updateCoeffs of a new time index (turbulentDFSEMInletFvPatchVectorField.C:870-953,
turbulentDigitalFilterInletFvPatchField.C:376-403, turbulentInletFvPatchField.C:148-180): every SIMPLE iteration on the
steady solvers (simpleControl::loop runs runTime++), every step on the transient ones. DFM's time scales are converted by
deltaT (IntegralScaleBox.C:385-404), so its L's first row is two of the fixture's steps.

THE SEEDS. turbulentInlet's Random starts at 0 (turbulentInletFvPatchField.C:57) and DFSEM's at Random's default, 123456
(turbulentDFSEMInletFvPatchVectorField.C:680): both codes draw the same numbers every run. turbulentDigitalFilterInlet's box
is seeded with the clock's second, rndGen_(time(0)) (IntegralScaleBox.C:556), so OpenFOAM's own two runs differ: its rows
are comparable only with time() pinned in both codes (tests/time_pin.c through LD_PRELOAD, APPTAINERENV_LD_PRELOAD in a
container), as tests/pimple_dfm_inlet_vs_openfoam.sh pins it; row_gate.py pins it for these rows (the spec's time_pin).
Unpinned, its gate cannot pass.

THE RESTART. None of the three writes its generator: a restart seeds turbulentInlet at 0 again and reads the value written,
DFSEM seeds its eddies afresh, and the digital filter draws a new box (the same one under the pin). Each row restarts half
way, both codes from their own write.

THE WRONG FORMS (the user's decision D5, 2026-12-14). The base arm's: fixedValue at the patch's `value`, the draws never
made -- the frozen boundary refuseFrozenPerStepBC exists to stop. The digital filter's variants are arms of its row
(phase2_bc_variants.csv): kernelType exponential against the Gaussian default (IntegralScaleBox.C:551, the other
kernel's formula, :207-231), and fsm true against the digital filter (:567, the forward-stepwise correlation in place of
the streamwise convolution).
"""

import fixtures
import rows


def centres():
    """the inlet's face centres, in the order blockMesh writes them (y up the inlet, the one cell's mid-depth)"""
    return [(0.0, fixtures.H * (j + 0.5) / fixtures.NY, 0.5 * fixtures.D) for j in range(fixtures.NY)]


def listing(values):
    """a boundaryData file: a list, one point or value per line, as the planeChannel tutorial writes them"""
    out = []
    for v in values:
        if isinstance(v, tuple):
            out.append('(%s)' % ' '.join('%r' % c for c in v))
        else:
            out.append('%r' % v)
    return '%d\n(\n%s\n)\n' % (len(values), '\n'.join(out))


def intensity(fx):
    return 0.05 if fx['fluid'] == 'supersonic' else 0.1


def stresses(fx):
    """R at each sample point: (xx xy xz yy yz zz), the streamwise variance from the intensity, growing up the inlet"""
    u = rows.u_speed(fx)
    out = []
    for c in centres():
        s = (intensity(fx) * u) ** 2 * (0.6 + 0.8 * c[1] / fixtures.H)
        out.append((s, -0.3 * s, 0.0, 0.6 * s, 0.0, 0.5 * s))
    return out


def files(fx, length=None):
    """constant/boundaryData/inlet: the points, the mean U and R at time 0, and DFSEM's L"""
    u = rows.u_speed(fx)
    f = {'boundaryData/inlet/points': listing(centres()),
         'boundaryData/inlet/0/U': listing([(u, 0.0, 0.0)] * fixtures.NY),
         'boundaryData/inlet/0/R': listing(stresses(fx))}
    if length is not None:
        f['boundaryData/inlet/0/L'] = listing([length] * fixtures.NY)
    return f


def step(fx):
    """the fixture's deltaT: 1 on a steady solver"""
    return fixtures.time_step(fx) if fx['transient'] else 1.0


def mapped(table=None):
    return '{ type mappedFile; mapMethod nearest;%s }' % (' fieldTable %s;' % table if table else '')


def frozen(fx):
    return [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % rows.u_speed(fx))]


def b_dfsem(fx, base):
    """DFSEM on the inlet: eddies seeded in a box on the patch (delta 0.5, L 0.05, one cell per eddy, about five eddies),
    convected at the bulk velocity once a time index, their fluctuations summed at the face centres on the mean and the
    flow rate corrected (turbulentDFSEMInletFvPatchVectorField.C:870-953). Wrong: fixedValue at the inflow, never drawn"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type turbulentDFSEMInlet; delta 0.5; nCellPerEddy 1; U %s R %s L %s value uniform (%r 0 0);'
                        % (mapped(), mapped(), mapped(), u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, frozen(fx))], {'constant': files(fx, 0.05)}


def dfm_entry(fx, extra=''):
    """the digital filter on the inlet: a 16 x 4 virtual plane, its time scales two of the fixture's steps, its length
    scales two of the plane's cells (0.0625 m up the inlet, 0.025 m across it)"""
    u = rows.u_speed(fx)
    t = 2 * step(fx)
    lengths = (0.0625, 0.0625, 0.0625, 0.025, 0.025, 0.025)
    L = ' '.join('%r' % v for v in (t, t, t) + lengths)
    return ('type turbulentDigitalFilterInlet; n (16 4); L (%s); mean %s R %s %svalue uniform (%r 0 0);'
            % (L, mapped('U'), mapped(), extra, u))


def b_dfm(fx, base):
    """the digital filter on the inlet: a box of Gaussian random numbers filtered by Gaussian kernels sized from L, mapped
    onto the patch through a faceAreaWeightAMI and scaled by the Lund transform of R, once a time index
    (turbulentDigitalFilterInletFvPatchField.C:376-403). Its variants are arms: the exponential kernel, and the
    forward-stepwise method. Wrong: fixedValue at the inflow, never drawn; the variants' the default each replaces"""
    a = rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', dfm_entry(fx))], frozen(fx))
    k = rows.arm('U_inlet_exponential', 'U', 'inlet', [('U', 'inlet', dfm_entry(fx, 'kernelType exponential; '))],
                 [('U', 'inlet', dfm_entry(fx, 'kernelType Gaussian; '))])
    s = rows.arm('U_inlet_fsm', 'U', 'inlet', [('U', 'inlet', dfm_entry(fx, 'fsm true; '))],
                 [('U', 'inlet', dfm_entry(fx, 'fsm false; '))])
    return [a, k, s], {'constant': files(fx),
                       'time_pin': 'the box is seeded with the clock\'s second, rndGen_(time(0)) (IntegralScaleBox.C:556)'}


def b_turbulent_inlet(fx, base):
    """the inlet blended once a time index from the value it holds towards the reference plus a random fluctuation,
    value = (1 - alpha)*value + alpha*(ref + rmsCorr*cmptMultiply(random - 0.5, fluctuationScale)*|ref|)
    (turbulentInletFvPatchField.C:148-180), fluctuationScale the fixture's intensity in x and y. Wrong: fixedValue at the
    inflow, never drawn"""
    u = rows.u_speed(fx)
    i = intensity(fx)
    e = [('U', 'inlet', 'type turbulentInlet; referenceField uniform (%r 0 0); fluctuationScale (%r %r 0); alpha 0.1; '
                        'value uniform (%r 0 0);' % (u, i, i, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, frozen(fx))]


# pimpleFoam joined in unit IMAP: U07 listed the solvers whose inlets had no gate of their own, and pimpleFoam's three were
# gated by tests/pimple_dfsem_inlet_vs_openfoam.sh, pimple_dfm_inlet_vs_openfoam.sh and pimple_turbulent_inlet_vs_openfoam.sh
# on their own fixtures; its rows here pass with a fail-proof each (Arrhenius 6804998; 6805511, 6805512, 6805513)
SOLVERS = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

# type -> (closure, builder, the solvers it is gated in, restart): rows.py's TYPES form. Each restarts: the generator is not
# written, and what a restart draws is part of the condition (see THE RESTART above)
TYPES = {
    'turbulentDFSEMInlet': ('any', b_dfsem, SOLVERS, True),
    'turbulentDigitalFilterInlet': ('any', b_dfm, SOLVERS, True),
    'turbulentInlet': ('any', b_turbulent_inlet, SOLVERS, True),
}
