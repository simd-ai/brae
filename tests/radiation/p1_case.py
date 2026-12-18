"""The radiation P1 fixtures: the rhoSimpleFoam row-gate channel (tests/bc_rows/fixtures.py, 40 x 16 cells, kOmegaSST)
with OpenFOAM's `radiation` fvOption running the P1 model, written so that both the instrumented OpenFOAM run that
produces the oracle (tests/radiation/p1_oracle.sh, tools/dumpP1) and the gates read the same case.

THE RADIATION MATTERS. The bottom wall radiates at Trad = 1000 K (MarshakRadiationFixedTemperature), 4 sigma Trad^4 =
2.3e5 W/m2 against the 300-350 K gas, and the gas absorbs at 0.5 /m, so G and its source a G - 4 e sigma T^4 are far
from the gas's own emission and the energy equation feels them from the first iteration.

THE ARMS.
  orth   the channel as the rows run it (orthogonal: the laplacian's non-orthogonal correction is zero), scatter none,
         G: MarshakRadiation on the inlet and the top wall (from T's patch values), MarshakRadiationFixedTemperature
         on the bottom, zeroGradient on the outlet; boundaryRadiationProperties `lookup`, emissivity 0.6 on the top
         and 1 elsewhere
  skew   the same channel sheared into a parallelogram (the top edge moved 0.3 m downstream), so every internal face
         between two columns is non-orthogonal and `Gauss linear corrected` carries its explicit correction on G;
         constantScatter (sigma 0.3 /m, C 0.2) so gamma = 1/(3a + sigma (3 - C)); a fixedValue G on the outlet
Each runs the stock thermo of the fixture (heRhoThermo, hConst, perfectGas, sensibleInternalEnergy).

    python3 p1_case.py <arm> <case dir> [model]     model P1 (default) or P1Dump (the instrumented copy)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bc_rows'))
import fixtures  # noqa: E402

ARMS = {
    'orth': dict(skew=0.0, scatter=None,
                 G={'inlet': 'type MarshakRadiation; value uniform 0;',
                    'outlet': 'type zeroGradient;',
                    'top': 'type MarshakRadiation; value uniform 0;',
                    'bottom': 'type MarshakRadiationFixedTemperature; Trad uniform 1000; value uniform 0;'},
                 emissivity={'top': 0.6, 'bottom': 1.0, 'inlet': 1.0, 'outlet': 1.0}),
    'skew': dict(skew=0.3, scatter=(0.3, 0.2),
                 G={'inlet': 'type MarshakRadiation; value uniform 0;',
                    'outlet': 'type fixedValue; value uniform 2000;',
                    'top': 'type MarshakRadiation; value uniform 0;',
                    'bottom': 'type MarshakRadiationFixedTemperature; Trad uniform 1000; value uniform 0;'},
                 emissivity={'top': 0.6, 'bottom': 0.9, 'inlet': 1.0, 'outlet': 1.0}),
}

STEPS = 5
# the iterations the oracle keeps: the first (G as its conditions construct it) and the last
DUMP_ITERS = '1,5'


def radiation_properties(model, scatter):
    if scatter:
        sc = 'scatterModel constantScatter;\nconstantScatterCoeffs { sigma sigma [0 -1 0 0 0 0 0] %r; ' \
             'C C [0 0 0 0 0 0 0] %r; }\n' % scatter
    else:
        sc = 'scatterModel none;\n'
    return fixtures.header('dictionary', 'radiationProperties') + """
radiation on;
radiationModel %s;
solverFreq 1;
absorptionEmissionModel constantAbsorptionEmission;
constantAbsorptionEmissionCoeffs
{
    absorptivity    absorptivity    [0 -1 0 0 0 0 0] 0.5;
    emissivity      emissivity      [0 -1 0 0 0 0 0] 0.5;
    E               E               [1 -1 -3 0 0 0 0] 0;
}
%ssootModel none;
""" % (model, sc)


def boundary_radiation_properties(emissivity):
    body = ''
    for patch, e in emissivity.items():
        body += '%s\n{\n    type lookup;\n    emissivity %r;\n    absorptivity %r;\n}\n' % (patch, e, e)
    return fixtures.header('dictionary', 'boundaryRadiationProperties') + body


FV_OPTIONS = fixtures.header('dictionary', 'fvOptions') + """
radiation
{
    type    radiation;
    libs    (radiationModels);
}
"""


def write(arm, case, model='P1'):
    spec = ARMS[arm]
    fx = fixtures.FIXTURES['rho']
    fields = fixtures.base_fields(fx)
    fields['G'] = dict(cls='volScalarField', dims='[1 0 -3 0 0 0 0]', internal='uniform 0',
                       patches=dict(spec['G'], frontAndBack='type empty;'))
    tight = 'tolerance 1e-15; relTol 0; maxIter 2000;'
    extra_solution = None
    libs = ['"libdumpP1.so"'] if model == 'P1Dump' else None
    extra_constant = {
        'radiationProperties': radiation_properties(model, spec['scatter']),
        'boundaryRadiationProperties': boundary_radiation_properties(spec['emissivity']),
        'fvOptions': FV_OPTIONS,
    }
    fixtures.write_case(case, fx, fields, STEPS, [STEPS], None, extra_solution=extra_solution,
                        extra_constant=extra_constant, libs=libs)
    # G's own solver: PCG with DIC (the symmetric system P1.C:227-233 assembles), solved to the floor so that the
    # oracle's G is the system's solution and not a stopping point
    sol = os.path.join(case, 'system', 'fvSolution')
    text = open(sol).read()
    text = text.replace('solvers\n{\n', 'solvers\n{\n    G { solver PCG; preconditioner DIC; %s }\n' % tight, 1)
    open(sol, 'w').write(text)
    if spec['skew']:
        bm = os.path.join(case, 'system', 'blockMeshDict')
        text = open(bm).read()
        H = fixtures.H
        L = fixtures.L
        D = fixtures.D
        s = spec['skew']
        for x, z in ((0, 0), (L, 0), (L, D), (0, D)):
            old = '(%r %r %r)' % (x, H, z)
            new = '(%r %r %r)' % (x + s, H, z)
            assert old in text, old
            text = text.replace(old, new)
        open(bm, 'w').write(text)


if __name__ == '__main__':
    write(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'P1')
