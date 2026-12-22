#!/usr/bin/env python3
"""The performance case set: stock OpenFOAM v2412 tutorials, built for a fixed amount of work.

  perf_cases.py list [regex]
      the case ids, one a line, with solver, mesh and step count
  perf_cases.py build <out dir> [regex]
      each selected case built under <out dir>/<id>/ from $FOAM_TUTORIALS with OpenFOAM's own utilities (blockMesh,
      setFields, snappyHexMesh, ...), which must be on PATH; <out dir>/<id>/case.json records what was built. A case
      whose case.json is already there is kept, so one job meshes once for all its repeats.

WHAT A CASE IS. A tutorial as shipped, or its blockMesh refined by a factor on each block's cell counts, with only
the changes that make its work fixed and its timing clean:
  - controlDict: no function objects (they compute nothing the solver reads, and several need surfaces an Allrun.pre
    builds); startFrom startTime 0; a FIXED deltaT (adjustTimeStep no) and endTime = steps x deltaT, so every run of
    every build does the same number of steps; one write, at the end (writeInterval = steps), so no step inside the
    timed window carries a write; purgeWrite 0.
  - fvSolution: SIMPLE's residualControl emptied, so a steady case runs all its iterations whatever a build's
    residuals do (a build that converged sooner would otherwise look faster).
  - anything else is listed in the case's `changes`.
Everything else (schemes, linear solvers and their tolerances, boundary conditions, models) is the tutorial's.

WHY THESE CASES. One small and one larger (~1 M cells) case a solver, and among them the boundary conditions the
Phase 3 batches change: omegaWallFunction/nutkWallFunction walls under kOmegaSST (the wall-function coefficient
batch), a timeVaryingMappedFixedValue inlet (the mapped-update order), a moving mesh (cellMotion, mesh motion), a
rotating cyclicAMI under interFoam, SIMPLEC with transonic rhoSimpleFoam. Each case's `watches` says which.
"""
import json
import os
import re
import shutil
import subprocess
import sys


# id -> spec. `scale` multiplies each hex block's (nx ny nz); `dt` is the fixed deltaT (1 for a steady case);
# `warmup` is the number of steps left out before the timed window (graph capture, first-step uploads, the AMG
# hierarchy's first use); `mesh` the utilities run in order after the copy.
CASES = {
    'simple_exptinlet': {
        'solver': 'simpleFoam',
        'tutorial': 'incompressible/simpleFoam/pitzDailyExptInlet',
        'zero': '0',
        'steps': 600,
        'dt': 1,
        'warmup': 20,
        'mesh': ['blockMesh'],
        'watches': 'mapped-inlet update order (timeVaryingMappedFixedValue on U, k, epsilon); kEpsilon wall '
                   'functions (epsilonWallFunction, nutkWallFunction)',
        'why': 'the stock mapped-inlet simpleFoam case; small (12,225 cells), so per-iteration overheads (launches, '
               'host synchronisation, boundary evaluation) dominate and show',
    },
    'simple_bfs2d': {
        'solver': 'simpleFoam',
        'tutorial': 'incompressible/simpleFoam/backwardFacingStep2D',
        'zero': '0.orig',
        'steps': 600,
        'dt': 1,
        'warmup': 20,
        'mesh': ['blockMesh'],
        'watches': 'kOmegaSST omegaWallFunction and nutUBlendedWallFunction walls; SIMPLEC (consistent yes); LUST',
        'why': 'the stock kOmegaSST + SIMPLEC simpleFoam case, small (20,540 cells)',
    },
    'simple_pitzsst_1m': {
        'solver': 'simpleFoam',
        'tutorial': 'incompressible/simpleFoam/pitzDaily',
        'zero': '0',
        'scale': (9, 9, 1),
        'steps': 300,
        'dt': 1,
        'warmup': 20,
        'mesh': ['blockMesh'],
        'turbulence': 'kOmegaSST',
        'watches': 'kOmegaSST with the tutorial\'s own omegaWallFunction + nutkWallFunction walls at 1 M cells: the '
                   'wall-function coefficient batch, at a size where the device kernels and not the overheads '
                   'dominate',
        'why': 'pitzDaily refined 9 x 9 (990,225 cells), the size of the repository\'s pitzDaily-1M benchmark',
    },
    'pimple_movingcone': {
        'solver': 'pimpleFoam',
        'tutorial': 'incompressible/pimpleFoam/laminar/movingCone',
        'zero': '0',
        'steps': 600,
        'dt': 5e-06,
        'warmup': 20,
        'mesh': ['blockMesh'],
        'watches': 'mesh motion (velocityComponentLaplacian on cellMotionUx, uniformFixedValue piston motion, '
                   'movingWallVelocity, wedge, totalPressure): the cellMotion and mesh-motion batches',
        'why': 'the stock moving-mesh pimpleFoam case as shipped (its own deltaT and endTime, 600 steps, 1,900 cells)',
    },
    'pimple_pitz_1m': {
        'solver': 'pimpleFoam',
        'tutorial': 'incompressible/pimpleFoam/RAS/pitzDaily',
        'zero': '0',
        'scale': (9, 9, 1),
        'steps': 30,
        'dt': 1e-06,
        'warmup': 5,
        'mesh': ['blockMesh'],
        'watches': 'kEpsilon wall functions (epsilonWallFunction, nutkWallFunction) under PIMPLE at 1 M cells; the '
                   'pimpleFoam end-to-end batch',
        'why': 'pimpleFoam/RAS/pitzDaily refined 9 x 9 (990,225 cells), fixed deltaT 1e-6: OpenFOAM\'s own Courant '
               'number on the stock mesh at 1e-5 is 0.93 (measured), so 9 x finer needs 1e-6; at 1e-5 brae diverged '
               'at step 9 (Arrhenius job 6889803)',
    },
    'rhosimple_squarebend': {
        'solver': 'rhoSimpleFoam',
        'tutorial': 'compressible/rhoSimpleFoam/squareBend',
        'zero': '0.orig',
        'steps': 300,
        'dt': 1,
        'warmup': 50,
        'mesh': ['blockMesh'],
        'watches': 'SIMPLEC (consistent yes) with transonic yes; flowRateInletVelocity with turbulent inlet k and '
                   'epsilon; epsilonWallFunction, nutkWallFunction, compressible::alphatWallFunction',
        'why': 'the stock SIMPLEC rhoSimpleFoam case as meshed (112,000 cells). rhoSimpleFoam prints every 50th '
               'iteration, so its per-iteration time is a mean over each 50',
    },
    'rhosimple_squarebend_1m': {
        'solver': 'rhoSimpleFoam',
        'tutorial': 'compressible/rhoSimpleFoam/squareBend',
        'zero': '0.orig',
        'scale': (2, 2, 2),
        'steps': 200,
        'dt': 1,
        'warmup': 50,
        'mesh': ['blockMesh'],
        'watches': 'as rhosimple_squarebend, at 896,000 cells',
        'why': 'squareBend refined 2 x 2 x 2, the size of the repository\'s rhoSimpleFoam benchmark',
    },
    # the radiation port's cost: the P1 model on squareBend (G solved every iteration, MarshakRadiation on every
    # patch) with the walls an externalWallHeatFluxTemperature coefficient condition that reads the model's qr, and the
    # same case with `qr none`, whose difference is the qr gather and the condition's use of it
    'rhosimple_squarebend_p1_qr': {
        'solver': 'rhoSimpleFoam',
        'tutorial': 'compressible/rhoSimpleFoam/squareBend',
        'zero': '0.orig',
        'steps': 300,
        'dt': 1,
        'warmup': 50,
        'mesh': ['blockMesh'],
        'radiation': 'qr',
        'watches': 'the P1 model (G, PCG DIC, MarshakRadiation) and externalWallHeatFluxTemperature reading its qr on '
                   'the walls (the qr gather in the thermal update)',
        'why': 'rhosimple_squarebend with P1 radiation added and the walls at h 10 W/m2/K to 400 K, qr qr',
    },
    'rhosimple_squarebend_p1': {
        'solver': 'rhoSimpleFoam',
        'tutorial': 'compressible/rhoSimpleFoam/squareBend',
        'zero': '0.orig',
        'steps': 300,
        'dt': 1,
        'warmup': 50,
        'mesh': ['blockMesh'],
        'radiation': 'none',
        'watches': 'as rhosimple_squarebend_p1_qr, with qr none: the same model and condition without the qr read',
        'why': 'the reference rhosimple_squarebend_p1_qr is measured against',
    },
    'inter_dambreak': {
        'solver': 'interFoam',
        'tutorial': 'multiphase/interFoam/laminar/damBreak/damBreak',
        'zero': '0.orig',
        'steps': 300,
        'dt': 0.001,
        'warmup': 20,
        'mesh': ['blockMesh', 'setFields'],
        'watches': 'interFoam\'s device loop on the stock case: noSlip walls, fixedFluxPressure, and the atmosphere\'s '
                   'totalPressure, pressureInletOutletVelocity and inletOutlet',
        'why': 'damBreak as meshed (2,268 cells) at its own initial deltaT 1e-3, fixed: 300 steps, over which '
               'OpenFOAM\'s Courant number stays under 0.87 (measured; it passes the tutorial\'s maxCo 1 at 0.32 s)',
    },
    'inter_mixervesselami': {
        'solver': 'interFoam',
        'tutorial': 'multiphase/interFoam/RAS/mixerVesselAMI',
        'zero': '0.orig',
        'zero_after_mesh': True,
        'steps': 60,
        'dt': 2e-04,
        'warmup': 10,
        'block_replace': ('(50 50 100)', '(22 22 44)'),
        'geometry': 'mixerVesselAMI',
        'mesh': ['blockMesh', 'surfaceFeatureExtract', 'snappyHexMesh -overwrite', 'createBaffles -overwrite',
                 'mergeOrSplitBaffles -split -overwrite', '@zero', 'setFields'],
        'watches': 'a rotating cyclicAMI pair under interFoam (AMI weights recomputed every step, solidBody motion, '
                   'rotatingWallVelocity and movingWallVelocity, epsilonWallFunction, nutkWallFunction)',
        'why': 'RAS/mixerVesselAMI meshed as its Allrun.pre does with the background block (50 50 100) coarsened to '
               '(22 22 44), ~82,500 cells, as tests/interfoam_ami_vs_openfoam.sh meshes it; fixed deltaT 2e-4',
    },
    'inter_dambreak_1m': {
        'solver': 'interFoam',
        'tutorial': 'multiphase/interFoam/laminar/damBreak/damBreak',
        'zero': '0.orig',
        'scale': (20, 20, 1),
        'steps': 100,
        'dt': 1e-04,
        'warmup': 10,
        'mesh': ['blockMesh', 'setFields'],
        'watches': 'as inter_dambreak, at 907,200 cells',
        'why': 'damBreak refined 20 x 20, fixed deltaT 1e-4 (Courant number well under 1 over the 100 steps)',
    },
    'rhocentral_forwardstep': {
        'solver': 'rhoCentralFoam',
        'tutorial': 'compressible/rhoCentralFoam/forwardStep',
        'zero': '0',
        'steps': 8000,
        'dt': 5e-04,
        'warmup': 100,
        'mesh': ['blockMesh'],
        'watches': 'rhoCentralFoam\'s CUDA arm on the stock supersonic case (fixedValue inlet, inletOutlet and '
                   'zeroGradient outlet, symmetryPlane, slip obstacle)',
        'why': 'forwardStep as meshed (16,128 cells) to its own endTime 4, at a fixed deltaT 5e-4 (Courant 0.19 at '
               '0.5 s; the tutorial adjusts to maxCo 0.2). A step takes ~0.1 ms, so it runs 8000',
    },
    'rhocentral_forwardstep_1m': {
        'solver': 'rhoCentralFoam',
        'tutorial': 'compressible/rhoCentralFoam/forwardStep',
        'zero': '0',
        'scale': (8, 8, 1),
        'steps': 1000,
        'dt': 5e-05,
        'warmup': 20,
        'mesh': ['blockMesh'],
        'watches': 'as rhocentral_forwardstep, at 1,032,192 cells',
        'why': 'forwardStep refined 8 x 8, fixed deltaT 5e-5 (Courant ~0.13)',
    },
}


def select(pattern):
    """the case ids matching `pattern` (a regex searched in the id), in catalogue order"""
    rx = re.compile(pattern or '.')
    return [c for c in CASES if rx.search(c)]


def matching_brace(s, i):
    """the index just past the `}` that closes the `{` at s[i]"""
    depth = 0
    k = i
    while k < len(s):
        if s[k] == '{':
            depth += 1
        elif s[k] == '}':
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    raise ValueError('unbalanced braces')


def drop_block(s, key):
    """s without every top-level-or-nested `key { ... }` block"""
    while True:
        m = re.search(r'(?m)^\s*' + re.escape(key) + r'\s*\{', s)
        if not m:
            return s
        end = matching_brace(s, s.index('{', m.start()))
        s = s[:m.start()] + '\n' + s[end:]


def set_entry(s, key, value):
    """s with the top-level `key value;` set (replaced where it is, appended where it is not)"""
    rx = re.compile(r'(?m)^' + re.escape(key) + r'\s+[^;]*;')
    if rx.search(s):
        return rx.sub(key + ' ' + value + ';', s, count=1)
    return s.rstrip() + '\n' + key + ' ' + value + ';\n'


def fmt(x):
    """a time value written so OpenFOAM and brae read back exactly what was meant"""
    return '%.12g' % x


def edit_control(case, spec, changes):
    f = os.path.join(case, 'system', 'controlDict')
    s = open(f).read()
    s = drop_block(s, 'functions')
    end = spec['steps'] * spec['dt']
    for key, value in (('startFrom', 'startTime'),
                       ('startTime', '0'),
                       ('stopAt', 'endTime'),
                       ('endTime', fmt(end)),
                       ('deltaT', fmt(spec['dt'])),
                       ('writeControl', 'timeStep'),
                       ('writeInterval', str(spec['steps'])),
                       ('purgeWrite', '0')):
        s = set_entry(s, key, value)
    if re.search(r'(?m)^adjustTimeStep\s', s):
        s = set_entry(s, 'adjustTimeStep', 'no')
        changes.append('adjustTimeStep no (fixed deltaT %s)' % fmt(spec['dt']))
    changes.append('controlDict: functions removed; endTime %s (%d steps); one write, at the end'
                   % (fmt(end), spec['steps']))
    open(f, 'w').write(s)


def edit_solution(case, changes):
    f = os.path.join(case, 'system', 'fvSolution')
    s = open(f).read()
    m = re.search(r'(?m)^SIMPLE\s*\{', s)
    if m:
        a = s.index('{', m.start())
        b = matching_brace(s, a)
        inner = s[a:b]
        if 'residualControl' in inner:
            inner2 = drop_block(inner, 'residualControl')
            inner2 = inner2[:-1].rstrip() + '\n    residualControl\n    {\n    }\n}'
            s = s[:a] + inner2 + s[b:]
            changes.append('SIMPLE residualControl emptied (every iteration runs)')
    open(f, 'w').write(s)


def edit_blocks(case, spec, changes):
    f = os.path.join(case, 'system', 'blockMeshDict')
    s = open(f).read()
    if 'scale' in spec:
        sx, sy, sz = spec['scale']
        rx = re.compile(r'(hex\s*\([^)]*\)\s*(?:[A-Za-z_]\w*\s*)?)\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)')

        def scaled(m):
            return '%s(%d %d %d)' % (m.group(1), int(m.group(2)) * sx, int(m.group(3)) * sy, int(m.group(4)) * sz)
        s, n = rx.subn(scaled, s)
        if n == 0:
            raise RuntimeError('%s: no hex block counts to scale' % f)
        changes.append('blockMesh: every block\'s cell counts x (%d %d %d)' % (sx, sy, sz))
    if 'block_replace' in spec:
        old, new = spec['block_replace']
        if old not in s:
            raise RuntimeError('%s: the tutorial\'s block %s is not there' % (f, old))
        s = s.replace(old, new)
        changes.append('blockMesh: background block %s -> %s' % (old, new))
    open(f, 'w').write(s)


def edit_turbulence(case, spec, changes):
    if 'turbulence' not in spec:
        return
    for name in ('turbulenceProperties', 'momentumTransport'):
        f = os.path.join(case, 'constant', name)
        if not os.path.exists(f):
            continue
        s = open(f).read()
        s, n = re.subn(r'(?m)^(\s*RASModel\s+)\w+\s*;', r'\g<1>' + spec['turbulence'] + ';', s)
        if n != 1:
            raise RuntimeError('%s: expected one RASModel entry' % f)
        open(f, 'w').write(s)
        changes.append('RASModel %s' % spec['turbulence'])
        return
    raise RuntimeError('%s: no turbulenceProperties' % case)


RADIATION_PROPERTIES = """FoamFile { version 2.0; format ascii; class dictionary; object radiationProperties; }
radiation on;
radiationModel P1;
solverFreq 1;
absorptionEmissionModel constantAbsorptionEmission;
constantAbsorptionEmissionCoeffs
{
    absorptivity absorptivity [0 -1 0 0 0 0 0] 0.5;
    emissivity emissivity [0 -1 0 0 0 0 0] 0.5;
    E E [1 -1 -3 0 0 0 0] 0;
}
scatterModel none;
sootModel none;
"""

BOUNDARY_RADIATION_PROPERTIES = """FoamFile { version 2.0; format ascii; class dictionary; object boundaryRadiationProperties; }
inlet { type lookup; emissivity 1; absorptivity 0; }
outlet { type lookup; emissivity 1; absorptivity 0; }
walls { type lookup; emissivity 1; absorptivity 0; }
"""

FV_OPTIONS = """FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }
radiation { type radiation; libs (radiationModels); }
"""

G_FIELD = """FoamFile { version 2.0; format ascii; class volScalarField; object G; }
dimensions [1 0 -3 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type MarshakRadiation; value uniform 0; }
    outlet { type MarshakRadiation; value uniform 0; }
    walls { type MarshakRadiation; value uniform 0; }
}
"""


def add_radiation(case, spec, changes):
    """the P1 model, its G field and solver, and the walls' T an externalWallHeatFluxTemperature naming spec['radiation']
    as its qr"""
    qr = spec.get('radiation')
    if qr is None:
        return
    const = os.path.join(case, 'constant')
    open(os.path.join(const, 'radiationProperties'), 'w').write(RADIATION_PROPERTIES)
    open(os.path.join(const, 'boundaryRadiationProperties'), 'w').write(BOUNDARY_RADIATION_PROPERTIES)
    open(os.path.join(const, 'fvOptions'), 'w').write(FV_OPTIONS)
    open(os.path.join(case, '0', 'G'), 'w').write(G_FIELD)
    f = os.path.join(case, 'system', 'fvSolution')
    s = open(f).read()
    m = re.search(r'(?m)^solvers\s*\{', s)
    a = s.index('{', m.start())
    s = s[:a + 1] + '\n    G { solver PCG; preconditioner DIC; tolerance 1e-05; relTol 0.1; }\n' + s[a + 1:]
    open(f, 'w').write(s)
    f = os.path.join(case, '0', 'T')
    s = open(f).read()
    walls = ('type externalWallHeatFluxTemperature; mode coefficient; h uniform 10; Ta constant 400; '
             'kappaMethod fluidThermo; qr %s; value $internalField;' % qr)
    s, n = re.subn(r'"\(\?i\)\.\*walls"\s*\{[^}]*\}', 'walls { %s }' % walls, s)
    if n != 1:
        raise RuntimeError('perf_cases: %s has no single walls entry' % f)
    open(f, 'w').write(s)
    changes.append('P1 radiation (G PCG DIC, MarshakRadiation); walls T externalWallHeatFluxTemperature h 10 Ta 400, '
                   'qr %s' % qr)


def n_cells(case):
    """nCells from the owner file's header note, as blockMesh and snappyHexMesh write it"""
    f = os.path.join(case, 'constant', 'polyMesh', 'owner')
    with open(f, 'rb') as fh:
        head = fh.read(4096).decode('latin-1')
    m = re.search(r'nCells:\s*(\d+)', head)
    return int(m.group(1)) if m else None


def run_tool(case, command, log):
    with open(os.path.join(case, 'log.' + command.split()[0]), 'w') as out:
        rc = subprocess.call(command.split(), cwd=case, stdout=out, stderr=subprocess.STDOUT)
    if rc != 0:
        raise RuntimeError('%s: `%s` exited %d (log.%s)' % (case, command, rc, command.split()[0]))
    log.append(command)


def copy_zero(src, case, spec):
    zero = os.path.join(case, '0')
    if os.path.exists(zero):
        shutil.rmtree(zero)
    shutil.copytree(os.path.join(src, spec['zero']), zero)


def build(out, cid):
    spec = CASES[cid]
    tut = os.environ.get('FOAM_TUTORIALS')
    if not tut:
        raise RuntimeError('FOAM_TUTORIALS is not set (source OpenFOAM\'s bashrc)')
    src = os.path.join(tut, spec['tutorial'])
    case = os.path.join(out, cid)
    if os.path.exists(os.path.join(case, 'case.json')):
        return json.load(open(os.path.join(case, 'case.json')))
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(case)
    # constant and system only: an in-place tutorial run leaves time directories and a mesh beside them
    for d in ('constant', 'system'):
        shutil.copytree(os.path.join(src, d), os.path.join(case, d))
    mesh_dir = os.path.join(case, 'constant', 'polyMesh')
    if os.path.exists(mesh_dir):
        shutil.rmtree(mesh_dir)
    if not spec.get('zero_after_mesh'):
        copy_zero(src, case, spec)
    if 'geometry' in spec:
        shutil.copytree(os.path.join(tut, 'resources', 'geometry', spec['geometry']),
                        os.path.join(case, 'constant', 'triSurface'), dirs_exist_ok=True)
    changes = []
    edit_control(case, spec, changes)
    edit_solution(case, changes)
    edit_blocks(case, spec, changes)
    edit_turbulence(case, spec, changes)
    add_radiation(case, spec, changes)
    ran = []
    for command in spec['mesh']:
        if command == '@zero':
            copy_zero(src, case, spec)
            continue
        run_tool(case, command, ran)
    rec = dict(spec)
    rec['id'] = cid
    rec['cells'] = n_cells(case)
    rec['changes'] = changes
    rec['utilities'] = ran
    rec['tutorial_path'] = spec['tutorial']
    json.dump(rec, open(os.path.join(case, 'case.json'), 'w'), indent=1, default=list)
    return rec


def main(argv):
    if len(argv) >= 2 and argv[1] == 'list':
        for cid in select(argv[2] if len(argv) > 2 else None):
            s = CASES[cid]
            print('%-28s %-15s steps %-5d dt %-8s scale %s' % (cid, s['solver'], s['steps'], fmt(s['dt']),
                                                               s.get('scale', '-')))
        return 0
    if len(argv) >= 3 and argv[1] == 'build':
        out = argv[2]
        os.makedirs(out, exist_ok=True)
        bad = 0
        for cid in select(argv[3] if len(argv) > 3 else None):
            try:
                rec = build(out, cid)
                print('built %-28s %9s cells  %s' % (cid, rec['cells'], '; '.join(rec['changes'])), flush=True)
            except Exception as e:
                print('FAIL  %-28s %s' % (cid, e), flush=True)
                bad += 1
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
