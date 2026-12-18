"""Stage the sixDoF end-to-end fixtures from OpenFOAM's tutorials, for both codes.

    sixdof_e2e_stage.py floating <case> solver|patch|uncoupled
        interFoam RAS/floatingObject, already meshed (blockMesh, topoSet, subsetMesh -patch floatingObject, setFields):
        the cuboid on sixDoFRigidBodyMotion (the tutorial's own constant/dynamicMeshDict.sixDoF), or on displacementLaplacian
        with the body as the floatingObject patch's sixDoFRigidBodyDisplacement (or uncoupled) condition.
    sixdof_e2e_stage.py wing <case> solver|patch|uncoupled|static
        pimpleFoam RAS/wingMotion/wingMotion2D_pimpleFoam after the tutorial's own Allrun chain (snappyHexMesh, extrudeMesh,
        createPatch, simpleFoam, mapFields): the shipped sixDoFRigidBodyMotion, or the same body as the wing patch's
        sixDoFRigidBodyDisplacement (or uncoupledSixDoFRigidBodyDisplacement) under displacementLaplacian.

WHAT IS STAGED, and why, for both codes alike:
  floatingObject
    - `momentOfInertia` WRITTEN AS ITS VALUES, (0.3625 0.425 0.1625) = 15*diag(Ly^2+Lz^2, Lx^2+Lz^2, Lx^2+Ly^2)/12, and
      `mass 15` (the #eval of 500*0.3*0.2*0.5): the tutorial computes the inertia with #codeStream, which brae refuses
      by name. The literal values differ from the #codeStream's in the last digit, so both codes run the literal ones.
    - `ddt Euler`: the tutorial's CrankNicolson 0.5 on a deforming mesh is held separately
      (tests/interfoam_write_vs_openfoam.sh, arm X); this fixture is the body.
    - the pressure solves converged (pcorr 1e-11, p_rgh 1e-13, relTol 0, maxIter 500), as the rigidBodyMotion
      `floating` profile of tests/interfoam_moving_vs_openfoam.sh stages them, for the reason measured there: at the
      case's own tolerances the last iteration is where each code stops, not what it computes.
    - ten fixed steps of 5e-3, written every step at precision 18.
    - the patch form: `diffusivity inverseDistance (floatingObject)`, the cell displacement solved to 1e-13 by GAMG.
    - the uncoupled form: the line constraint turned vertical, (0 0 1), so gravity, the one load it reads, can move it.
  wingMotion2D_pimpleFoam
    - twenty fixed steps of 1e-5 (the tutorial's first step, held), written every five at precision 18: the tutorial
      runs to 5 s under maxCo 0.9, which is not a gate.
    - the `functions` block removed: sixDoFRigidBodyState and ensightWrite are post-processing that change no
      arithmetic, and neither is ported.
    - OpenFOAM runs it SERIALLY (the tutorial decomposes it).
    - every solve converged (tolerance 1e-12, relTol 0), as tests/pimple_moving_mesh_motion_vs_openfoam.sh stages its
      case: at the tutorial's tolerances (p relTol 0.01, pcorr 0.02) the last iteration is where each code stops, and
      brae's pressure is its AMG-PCG.
    - the uncoupled form: the body moves under its restraints and its initial angular momentum alone -- pimpleFoam
      registers no g, and the uncoupled condition takes the registry's g or zero.
    - the patch and uncoupled forms: laplacian(diffusivity,cellDisplacement) `Gauss linear corrected`, as the tutorial's
      default `Gauss linear limited corrected 0.5` is refused by name for the displacement equation; and both
      cellDisplacement entries at minIter 400, as OpenFOAM's GAMG otherwise stops after one cycle far from the
      displacement's solution (see wing()).
    - the static form: staticFvMesh, the same flow with no motion.
"""
import os
import re
import sys

FLOATING_BODY = """    centreOfMass    (0.5 0.45 0.35);
    mass            15;
    momentOfInertia (0.3625 0.425 0.1625);
    report          on;
    accelerationRelaxation 0.7;
    solver
    {
        type Newmark;
    }
    constraints
    {
        fixedLine
        {
            sixDoFRigidBodyMotionConstraint line;
            centreOfRotation (0.5 0.45 0.1);
            direction (0 1 0);
        }
        fixedAxis
        {
            sixDoFRigidBodyMotionConstraint axis;
            axis (0 1 0);
        }
    }
"""

# GAMG, the one solver brae ports for the displacement equation (DisplacementLaplacianFvMotionSolver refuses the others by
# name), solved as tight as the flow, as tests/bc_rows/rows_point.py stages it
CELL_DISPLACEMENT_SOLVE = """    "cellDisplacement.*"
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-13;
        relTol          0;
        maxIter         5000;
    }
"""


def rd(d, p):
    return open(os.path.join(d, p)).read()


def wr(d, p, t):
    open(os.path.join(d, p), 'w').write(t)


def set_controls(d, entries):
    c = rd(d, 'system/controlDict')
    for key, val in entries:
        c, k = re.subn(r'^(%s\s+)[^;]*;' % key, r'\g<1>%s;' % val, c, flags=re.M)
        if k == 0:
            c = c.replace('// ****', '%s %s;\n\n// ****' % (key, val), 1)
    wr(d, 'system/controlDict', c)


def add_cell_displacement_solve(d):
    fs = rd(d, 'system/fvSolution')
    assert 'solvers\n{' in fs, 'fvSolution has no solvers block'
    wr(d, 'system/fvSolution', fs.replace('solvers\n{', 'solvers\n{\n' + CELL_DISPLACEMENT_SOLVE, 1))


def patch_entry(type_name, body_text):
    lines = '\n'.join(('    ' + l) if l.strip() else '' for l in body_text.rstrip().splitlines())
    return ('{\n        type            %s;\n' % type_name) + lines + '\n        value           uniform (0 0 0);\n    }'


def floating(d, form):
    hdr = rd(d, 'constant/dynamicMeshDict').split('dynamicFvMesh')[0]
    if form == 'solver':
        dm = hdr + """dynamicFvMesh       dynamicMotionSolverFvMesh;

motionSolverLibs    (sixDoFRigidBodyMotion);

motionSolver        sixDoFRigidBodyMotion;

sixDoFRigidBodyMotionCoeffs
{
    patches         (floatingObject);
    innerDistance   0.05;
    outerDistance   0.35;
""" + FLOATING_BODY + "}\n"
    else:
        dm = hdr + """dynamicFvMesh       dynamicMotionSolverFvMesh;

motionSolverLibs    (sixDoFRigidBodyMotion fvMotionSolvers);

motionSolver        displacementLaplacian;

displacementLaplacianCoeffs
{
    diffusivity     inverseDistance (floatingObject);
}
"""
        t = 'sixDoFRigidBodyDisplacement' if form == 'patch' else 'uncoupledSixDoFRigidBodyDisplacement'
        body = FLOATING_BODY
        if form == 'uncoupled':
            # gravity alone moves the uncoupled body, and the tutorial's line constraint (along y) holds it against
            # gravity: MEASURED, the body did not move at all. The line turned vertical, the body falls
            body = body.replace('direction (0 1 0);', 'direction (0 0 1);')
            assert 'direction (0 0 1);' in body
        pd = rd(d, '0/pointDisplacement')
        pd, k = re.subn(r'(floatingObject\s*)\{[^}]*\}', lambda m: m.group(1) + patch_entry(t, body), pd)
        assert k == 1, 'floatingObject has no pointDisplacement entry'
        wr(d, '0/pointDisplacement', pd)
        add_cell_displacement_solve(d)
    wr(d, 'constant/dynamicMeshDict', dm)
    s = rd(d, 'system/fvSchemes')
    s, k = re.subn(r'default\s+CrankNicolson 0\.5;', 'default         Euler;', s)
    assert k == 1, 'floatingObject no longer ships CrankNicolson 0.5'
    wr(d, 'system/fvSchemes', s)
    f = rd(d, 'system/fvSolution')
    for old, new in [(r'tolerance\s+1e-0?5;', 'tolerance       1e-11;'),
                     (r'tolerance\s+1e-8;', 'tolerance       1e-13;'),
                     (r'relTol\s+0\.01;', 'relTol          0;'),
                     (r'maxIter\s+(20|100);', 'maxIter         500;')]:
        f, k = re.subn(old, new, f)
        assert k >= 1, 'floating: nothing matched %s' % old
    wr(d, 'system/fvSolution', f)
    set_controls(d, [('endTime', '0.05'), ('deltaT', '0.005'), ('writeControl', 'timeStep'), ('writeInterval', '1'),
                     ('writePrecision', '18'), ('adjustTimeStep', 'no'), ('writeFormat', 'ascii'),
                     ('writeCompression', 'off')])


def wing(d, form):
    c = rd(d, 'system/controlDict')
    c, k = re.subn(r'\nfunctions\s*\{.*?\n\}\n', '\n', c, flags=re.S)
    assert k == 1, 'wingMotion2D_pimpleFoam no longer has a functions block'
    wr(d, 'system/controlDict', c)
    set_controls(d, [('endTime', '2e-4'), ('deltaT', '1e-5'), ('writeControl', 'timeStep'), ('writeInterval', '5'),
                     ('writePrecision', '18'), ('adjustTimeStep', 'no'), ('timePrecision', '12')])
    f = rd(d, 'system/fvSolution')
    f, k = re.subn(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', f)
    assert k >= 4, 'wing: fewer tolerances than the tutorial ships'
    f = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', f)
    wr(d, 'system/fvSolution', f)
    if form in ('patch', 'uncoupled'):
        dm = rd(d, 'constant/dynamicMeshDict')
        hdr = dm.split('dynamicFvMesh')[0]
        body = dm[dm.index('mass '):dm.rindex('// ****')]
        wr(d, 'constant/dynamicMeshDict', hdr + """dynamicFvMesh   dynamicMotionSolverFvMesh;

motionSolverLibs (sixDoFRigidBodyMotion fvMotionSolvers);

motionSolver    displacementLaplacian;

displacementLaplacianCoeffs
{
    diffusivity     inverseDistance (wing);
}
""")
        pd = rd(d, '0/pointDisplacement')
        indented = '\n'.join(('    ' + l) if l.strip() else '' for l in body.strip().splitlines())
        t = 'sixDoFRigidBodyDisplacement' if form == 'patch' else 'uncoupledSixDoFRigidBodyDisplacement'
        pd, k = re.subn(r'(wing\s*)\{[^}]*\}', lambda m: m.group(1) + patch_entry(t, indented), pd)
        assert k == 1, 'wing has no pointDisplacement entry'
        wr(d, '0/pointDisplacement', pd)
        add_cell_displacement_solve(d)
        # ...and both displacement entries made to iterate: under the inverse-distance diffusivity OpenFOAM's GAMG stops
        # after ONE cycle at the normalised residual 8.9e-16, from a cellDisplacement 75 % from the converged one (meshPhi
        # 47 %); 50 cycles leave 1e-09, 400 are 3e-16 from 1500 (the GB10, one step). At one cycle each code's answer
        # is its own GAMG's first cycle, not the motion: brae's was 14 % from OpenFOAM's in meshPhi at the fifth step
        # (Arrhenius 6912782)
        fs = rd(d, 'system/fvSolution')
        fs, k = re.subn(r'((?:"cellDisplacement\.\*"|\bcellDisplacement)\s*\{[^}]*?)(\n\s*\})',
                        r'\g<1>\n        minIter         400;\g<2>', fs)
        assert k == 2, 'wing: the two cellDisplacement entries were not found'
        wr(d, 'system/fvSolution', fs)
        # the tutorial's laplacianSchemes default is `Gauss linear limited corrected 0.5`, which brae's displacement
        # equation refuses by name (only `Gauss linear corrected` is ported for it); the flow keeps the default
        s = rd(d, 'system/fvSchemes')
        s, k = re.subn(r'(laplacianSchemes\s*\{[^}]*?default[^;]*;)',
                       r'\g<1>\n    laplacian(diffusivity,cellDisplacement) Gauss linear corrected;', s)
        assert k == 1, 'wing has no laplacianSchemes default'
        wr(d, 'system/fvSchemes', s)
    if form == 'static':
        # no motion: the flow's own agreement on this mesh, the floor the moving forms are read against
        dm = rd(d, 'constant/dynamicMeshDict')
        wr(d, 'constant/dynamicMeshDict', dm.split('dynamicFvMesh')[0] + 'dynamicFvMesh   staticFvMesh;\n')


if __name__ == '__main__':
    what, case, form = sys.argv[1], sys.argv[2], sys.argv[3]
    {'floating': floating, 'wing': wing}[what](case, form)
