#!/usr/bin/env python3
"""Cut interFoam's boundary-condition regions out of runInterFoamDevice and buildInterFields, mechanically.

    split_interfoam_bc.py [--root DIR] [--dry-run]        split: write the fragments, rewrite the two parents
    split_interfoam_bc.py [--root DIR] --verify REV       the split tree inlined again is REV's two files, byte for byte
    split_interfoam_bc.py [--root DIR] --map              where each region is in the unsplit files, and what it holds

WHAT IT DOES. Each region of REGIONS below is a run of whole lines of inter_driver_device.cu (runInterFoamDevice) or
inter_case_cpp.cu (buildInterFields). The run is moved, verbatim, into its own fragment beside the parent
(<name>.H, a comment header and then the lines), and the parent gets one line in its place:

    <the region's indentation>#include "<name>.H"  // <title>

The fragment is included IN PLACE: its lines compile in the enclosing function's scope, as before. Nothing is
renamed, reordered, reindented or captured, so the translation unit the compiler sees is the same token for token.
tools/split/check_tu_identity.py is the proof of that on the real build: the preprocessed translation units of the
old and the new tree compared with their line markers taken out, and the objects' PTX, cubin, SASS and host code.
A fragment is <name>.H, not .cuh: it is code included in place, as OpenFOAM's solvers include UEqn.H, not a header;
brae's header search path (cmake/BraeSourceLayout.cmake) and the header audits take every .cuh for a header.

ANCHORS, NOT LINE NUMBERS. A region is found by its code, so the script can be re-run on a tree whose lines have
moved (a fix landed in one of these regions first, say). An anchor is a list of CODE lines -- a line that is
neither blank nor a `//` comment -- matched exactly (trailing blanks ignored) against consecutive code lines of the
file, comment lines between them skipped. Every anchor must match EXACTLY ONCE; a missing or ambiguous anchor, two
regions out of order or overlapping, a fragment that exists already, or a parent that already includes one is
refused (exit 2), and nothing is written.
  start  the region's first code line. The comment block directly above it (no blank line between) is the
         region's too: a comment belongs to the code under it.
  stop   the first code line AFTER the region. The comment block directly above it stays with it, and blank lines
         at the region's end stay in the parent.

THE SCRIPT CHECKS ITSELF before it writes: each fragment's header is comment lines only, and the new parent with
every include line replaced by its fragment's body is the old parent byte for byte. --verify asks the same of a
tree split earlier, against a revision's unsplit files (git show REV:<path>).

Exit 0 on success, 1 when --verify finds a difference, 2 on a refusal.
"""
import argparse
import os
import re
import subprocess
import sys

DIR = 'src/applications/solvers/interFoam'
DRIVER = DIR + '/inter_driver_device.cu'
CASE = DIR + '/inter_case_cpp.cu'
SCRIPT = 'tools/split/split_interfoam_bc.py'

# (parent, fragment name, title, start anchor, stop anchor, what the fragment holds) -- in each parent's order.
# The OpenFOAM instants are interFoam's (applications/solvers/multiphase/interFoam: interFoam.C, UEqn.H, pEqn.H,
# createFields.H; VoF/alphaEqnSubCycle.H, VoF/alphaEqn.H).
REGIONS = [
    (DRIVER, 'inter_device_bc_u_inlet_setup',
     "U's synthetic-turbulence inlets and the mapped family, built once",
     ['    TurbulentInletDraws turbulentInlets(m, g, fvp, f.U);'],
     ['    DevicePatchWave motionWave;'],
     """U's synthetic-turbulence inlets (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet) and the mapped
family's U updates (InterMappedU), built once before the time loop, with their refusals (a moving or refining mesh;
a mapped internal-value write under a ddt scheme with an old-old level). Their updates run in the U hook
(inter_device_bc_u_updates.H)."""),
    (DRIVER, 'inter_device_bc_masks',
     "the device step's per-face boundary masks",
     ['    std::vector<int> aFixes, aFlag, takeU, uFixes, uNamesRhoPhi;'],
     ['    DeviceBuffer<scalar> dPhiB(flattenPatches(f.phi.boundary, fvp));'],
     """The per-boundary-face masks the device step reads: alpha's fixesValue and its empty/wedge flags (MULES,
MULESTemplates.C), constrainHbyA's assignable test (constrainHbyA.C), U's fixesValue and the patches that name
rhoPhi; the flux U's inletOutlet switches read at the two driver-level sites; alpha's per-face fixes control.
Built before the time loop, rebuilt after a topology change."""),
    (DRIVER, 'inter_device_bc_flux_push',
     "the boundary flux the host patches are told",
     ['    DeviceBuffer<scalar> dPhiB(flattenPatches(f.phi.boundary, fvp));'],
     ['    scalar stepTime = 0;'],
     """The boundary flux the host patches are told before every hook updates or evaluates them (pushFlux: phi's
patches, the pair's own faces, rhoPhi's patches; OpenFOAM's flux-conditional patches look phi up at each
updateCoeffs), the run-by-run download that leaves an empty patch's list alone, and the absolute flux U's patches
read on a moving mesh at the corrector's U.correctBoundaryConditions() (pEqn.H:59, before makeRelative at :70).
Also declares the step's rhoPhi, localEuler and grad(U) cache buffers, which sit between them."""),
    (DRIVER, 'inter_device_bc_alpha_normal',
     "the boundary normal and the contact angles (mixture.correct())",
     ['    interfaceProps::NHatBoundaryStencil nHatStencil;'],
     ['    struct HooksEmptyPlan'],
     """The boundary normal the alpha hooks hand the device, with the moving contact angles told first
(tellContactAngles) and applied in the curvature pass: interfaceProperties::correct() inside mixture.correct(),
after each alpha correction (VoF/alphaEqn.H:154, :225) and after the sub-cycle (interFoam.C:154)."""),
    (DRIVER, 'inter_device_bc_hooks_empty',
     "the alpha and forces hooks' empty-patch plumbing",
     ['    struct HooksEmptyPlan'],
     ['    DeviceInterStepHooks H;'],
     """How the alpha and forces hooks leave an empty patch's entries on the GPU: the plan, the packing and run-by-run
uploads, the empty-face kernels, the bitwise check against the host's whole build and the poison control; alpha's
patch values up (evaluated, stored, relaxed), the mixture's boundary, the boundary normal up."""),
    (DRIVER, 'inter_device_bc_alpha_hooks',
     "alpha1's boundary through the alpha sub-cycle",
     ['    H.alpha.updateBoundary ='],
     ['    if (dyn)', '    {', '        H.alpha.subCycleVolumes ='],
     """alpha1's boundary at the alpha sub-cycle's instants (VoF/alphaEqnSubCycle.H, VoF/alphaEqn.H):
alpha1.correctBoundaryConditions() after the MULESCorr pre-solve (:122) and after each MULES solve (:210), the
relaxed corrector's assignment (:202), mixture.correct() (:154, :225) with the flux pushed first, the stored values
at the top of the step, the host state the repeat check reads, and waveAlpha's updateCoeffs at the sub-cycle's
clock."""),
    (DRIVER, 'inter_device_bc_alpha_div_coeffs',
     "alpha1's fvMatrix updateCoeffs and fvm::div's patch coefficients",
     ['    std::vector<std::vector<scalar>> divFluxBnd;'],
     ['    const DeviceVectorBoundary* uBoundaryBuiltIn = nullptr;'],
     """alpha1's fvMatrix constructor updateCoeffs (fvMatrix.C:396) at the MULESCorr pre-solve (VoF/alphaEqn.H:103-119):
interfaceCompression's and fixedMean's/fixedMeanOutletInlet's update, and fvm::div's patch coefficients from the
device's flux (an empty face's by a kernel)."""),
    (DRIVER, 'inter_device_bc_u_support',
     "the U hook's state and helpers",
     ['    const DeviceVectorBoundary* uBoundaryBuiltIn = nullptr;'],
     ['    H.updateUBoundary ='],
     """The U hook's state and helpers: which device boundary it last built whole, the empty-patch plan and the record
of a whole build made outside the hook, U down to the host in one block, the empty patches' host values and their
bitwise check, fixedShearStress's and pressurePIDControlInletVelocity's setup, nuEff on U's patches."""),
    (DRIVER, 'inter_device_bc_u_updates',
     "U's patch updates: the assembly and each U.correctBoundaryConditions()",
     ['        mappedU.noteFractions(f.U);'],
     ['        static const bool uBoundaryFull = std::getenv("BRAE_CONTROL_U_BOUNDARY_FULL") != nullptr;'],
     """The body of the U hook (H.updateUBoundary) up to the device boundary, at every DeviceUBoundaryCall: the
momentum assembly's updateCoeffs (the fvMatrix constructor, fvMatrix.C:396; UEqn.H:3-10), the predictor solve's
and each pressure corrector's U.correctBoundaryConditions() (UEqn.H:18-30, pEqn.H:59). In order: the flux to the
patches, U down, the swirl fan's jump, the per-type updateCoeffs (waves, synthetic-turbulence inlets,
outletPhaseMean, freestream, scaled profiles, advective, shear/parSlip/PID, mapped, coded), the evaluate, the time
tables and the pressure family's clock, the start values, the flow-rate and phase-fraction inlets, and
MRF.correctBoundaryVelocity (UEqn.H:1)."""),
    (DRIVER, 'inter_device_bc_u_device_boundary',
     "U's device boundary: refreshed or rebuilt, and the values out",
     ['        static const bool uBoundaryFull = std::getenv("BRAE_CONTROL_U_BOUNDARY_FULL") != nullptr;'],
     ['    };', '    H.interfaceForces ='],
     """The rest of the U hook: U's device boundary after the updates (the key, the state refreshed or the boundary
built whole), and the patch values out, an empty patch's mirrored on the GPU, with their bitwise checks."""),
    (DRIVER, 'inter_device_bc_interface_forces',
     "the forces hook at the momentum assembly",
     ['    H.interfaceForces ='],
     ['    static const bool pEmptyFromHost = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST") != nullptr;'],
     """The forces hook (H.interfaceForces), at the momentum assembly ahead of U's updateCoeffs: the opening baffles'
update, the surface-tension flux, snGrad(rho) and snGrad(p_rgh) with their patch faces (a contact-angle wall's
only route into the equations; UEqn.H:24-28, pEqn.H:28-34), the mixture's boundary on a coupled pair, nuEff's
patch values."""),
    (DRIVER, 'inter_device_bc_prgh_support',
     "the pressure hooks' switches and host runs",
     ['    static const bool pEmptyFromHost = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST") != nullptr;'],
     ['    H.pressure.pressureCoeffs ='],
     """The pressure hooks' switches and the runs of the device's boundary arrays the host's p_rgh patches are
copied in."""),
    (DRIVER, 'inter_device_bc_prgh_assembly_in',
     "p_rgh's assembly: its inputs down",
     ['        hookPart.emplace("p hook: the pair\'s flux, phiHbyA and rAUf of the boundary down");'],
     ['        hookPart.emplace("p hook: constrainPressure (the prescribed gradients)");'],
     """The first part of p_rgh's assembly hook (H.pressure.pressureCoeffs): the pair's flux, phiHbyA's and rAUf's
patch faces down, a run at a time."""),
    (DRIVER, 'inter_device_bc_prgh_updates',
     "p_rgh's patch updates: constrainPressure and the fvMatrix updateCoeffs",
     ['        hookPart.emplace("p hook: constrainPressure (the prescribed gradients)");'],
     ['        hookPart.emplace("p hook: the laplacian\'s patch coefficients (host)");',
      '        iC.resize(nBnd);', '        bC.resize(nBnd);'],
     """p_rgh's patch updates at each pressure assembly: constrainPressure (pEqn.H:39; fixedFluxPressure's gradient,
prghPermeableAlphaTotalPressure rebuilt inside it), and the fvMatrix constructor's updateCoeffs (fvMatrix.C:396,
pEqn.H:43-46): rAUf on the patches, the totalPressure family, syringePressure and plenumPressure, the prgh family,
the coded and expression patches, porousBafflePressure's, uniformJump's and fan's jumps."""),
    (DRIVER, 'inter_device_bc_prgh_assembly_out',
     "p_rgh's assembly: the laplacian's patch coefficients up",
     ['        hookPart.emplace("p hook: the laplacian\'s patch coefficients (host)");',
      '        iC.resize(nBnd);', '        bC.resize(nBnd);'],
     ['    };', '    H.pressure.boundaryValues = [&](const DeviceBuffer<scalar>& pr, DeviceBuffer<scalar>& bval)'],
     """The rest of p_rgh's assembly hook: fvm::laplacian's patch coefficients from the patches' gradient
coefficients, up a run at a time (an empty face's by a kernel), the bitwise check, and p_rgh's jump on the pair."""),
    (DRIVER, 'inter_device_bc_prgh_evaluate',
     "p_rgh's stored values, adjustPhi, p_rgh.correctBoundaryConditions()",
     ['    H.pressure.boundaryValues = [&](const DeviceBuffer<scalar>& pr, DeviceBuffer<scalar>& bval)'],
     ['    DeviceCyclic dCyc = buildDeviceCyclic(cyclics, g, fvp);'],
     """p_rgh's stored patch values for the corrected laplacian's grad(p_rgh) (H.pressure.boundaryValues), adjustPhi
(pEqn.H:24, H.pressure.adjustPhi), and p_rgh.correctBoundaryConditions() after the solve (pEqn.H:50, in
fvMatrix::solve; H.pressure.updateBoundary), the coded patches' evaluate in it."""),
    (DRIVER, 'inter_device_bc_swirl_pairs',
     "swirlFanVelocity's pairs and the file's jump",
     ['    swirlPairs = buildInterSwirlPairs(f, cyclics, dCyc, fvp);'],
     ['    DeviceBuffer<scalar> dAlphaPhiIf, dRhoPhiIf;'],
     """swirlFanVelocity on U: the pairs, and the device pair's U jump from the owner's file `jump`, read until U's first
updateCoeffs at the first momentum assembly."""),
    (DRIVER, 'inter_device_bc_active_baffles',
     "the opening baffles: refusals, side cells and their update",
     ['    std::vector<activeBaffle::Baffle> baffles = activeBaffle::collect(fvp, g, f.U, cyclics);'],
     ['    RunReport rep;'],
     """activeBaffleVelocity and activePressureForceBaffleVelocity on U: their refusals, the side cells and the wall's
place on the device's boundary, and baffleUpdate, which the forces hook calls at U's first fvMatrix of each time
step (the open fraction and the areas, refreshed in place on the device)."""),
    (CASE, 'inter_case_bc_read_refusals',
     "alpha's and U's files read, and their read-time refusals",
     ['    FieldData<scalar> alphaData = readField<scalar>(startDir + "/" + f.alphaName);'],
     ['    f.waves = readInterWaves(caseDir, startDir, alphaData, UData, patches, f.g, f.alphaName);'],
     """createFields.H's reads of the phase fraction and U (createFields.H:17-29, the mixture's alpha1 at :35): the
field files read, the registered names the flow-rate conditions look up, and the read-time refusals -- the
frozen-BC and expression guards, useImplicit, and U's types this loop does not carry on a moving mesh, under a
ddt scheme it does not port, or as an expression."""),
    (CASE, 'inter_case_bc_build_alpha_u',
     "the claimed conditions, alpha1's and U's patch fields built",
     ['    f.waves = readInterWaves(caseDir, startDir, alphaData, UData, patches, f.g, f.alphaName);'],
     ['    FieldData<scalar> prghData = readField<scalar>(startDir + "/p_rgh");'],
     """The conditions interFoam claims before the shared factory runs (the wave conditions, pressureInletOutletVelocity's
tangentialVelocity, interfaceCompression, a uniformFixedValue time table), alpha1's and U's patch fields built under
the scopes that tell the factory what this driver updates, the claimed conditions installed, and the
movingWallVelocity patches marked."""),
    (CASE, 'inter_case_bc_build_prgh',
     "p_rgh's file read, its refusals, its patch fields built",
     ['    FieldData<scalar> prghData = readField<scalar>(startDir + "/p_rgh");'],
     ['    {', '        auto readCoded = [&](const std::string& field,'],
     """createFields.H's p_rgh (createFields.H:3-15): the file read, fanPressure claimed, the frozen-BC, freestream,
expression and useImplicit guards, the patch fields built under the pressure family's scope, and the jump
conditions' starting values."""),
    (CASE, 'inter_case_bc_coded_specs',
     "the coded and expression patches' specs",
     ['    {', '        auto readCoded = [&](const std::string& field,'],
     ['    seedFreestreamValueFraction(f.p_rgh.boundary);'],
     """The coded patches of U and p_rgh and the expression patches of p_rgh: what each one's updates run, read from the
field files' text (inter_coded_bc_cpp.cuh)."""),
    (CASE, 'inter_case_bc_start_values',
     "the construction-time evaluates and start values",
     ['    seedFreestreamValueFraction(f.p_rgh.boundary);'],
     ['    f.phi = readPhiIfPresent(startDir, patches, m.nInternalFaces(),'],
     """What the fields' constructors leave on the patches: the freestream valueFraction and fanPressure installed,
alpha1's, U's and p_rgh's construction-time evaluates, fixedMean on alpha installed after its evaluate, alpha2's
patch values (twoPhaseMixture.C), the conditions that keep the file's value until their first update or evaluate,
and the p_rgh and contact-angle types refused on a moving or adaptive mesh."""),
    (CASE, 'inter_case_bc_coupled',
     "the coupled patches: refusals and the owner's jump",
     ['    {', '        const FvPatch* firstCoupled = nullptr;'],
     ['    ghField(f.g, f.ghRefValue, g.C(), f.gh);'],
     """The coupled patches: a coupled type whose coupling is not attached refused, the owner's jump handed to the other
side (p_rgh's fixedJump family, U's swirlFanVelocity) and p_rgh evaluated again, and every pairing of a coupled
patch with a part of interFoam not run across one refused by name."""),
]

PARENT_FUNCTION = {DRIVER: 'runInterFoamDevice', CASE: 'buildInterFields'}


class Refusal(Exception):
    pass


def is_code(line):
    s = line.strip()
    return bool(s) and not s.startswith('//')


def is_comment(line):
    return line.strip().startswith('//')


def find_anchor(lines, anchor, what):
    """the index of the first line of the one place `anchor` (code lines) matches, comment lines between skipped"""
    code = [i for i, l in enumerate(lines) if is_code(l)]
    want = [a.rstrip() for a in anchor]
    hits = []
    for k in range(len(code) - len(want) + 1):
        if all(lines[code[k + j]].rstrip() == want[j] for j in range(len(want))):
            hits.append(code[k])
    if not hits:
        raise Refusal('%s: the anchor is not in the file:\n    %s' % (what, '\n    '.join(want)))
    if len(hits) > 1:
        raise Refusal('%s: the anchor is ambiguous, at lines %s:\n    %s'
                      % (what, ', '.join(str(h + 1) for h in hits), '\n    '.join(want)))
    return hits[0]


def locate(lines, start, stop, what):
    """[first, last) of a region: its start anchor with the comment block above it, up to its stop anchor's comment
    block, blank lines at the end left out"""
    a = find_anchor(lines, start, what + ' (start)')
    while a > 0 and is_comment(lines[a - 1]):
        a -= 1
    b = find_anchor(lines, stop, what + ' (stop)')
    while b > 0 and is_comment(lines[b - 1]):
        b -= 1
    while b > a and not lines[b - 1].strip():
        b -= 1
    if b <= a:
        raise Refusal('%s: the stop anchor is not after the start anchor (lines %d and %d)' % (what, a + 1, b + 1))
    return a, b


def header(name, parent, title, doc):
    out = ['// %s.H -- %s' % (name, title),
           '//',
           '// PART OF %s (%s), INCLUDED IN PLACE inside it; not a standalone header.'
           % (PARENT_FUNCTION[parent], os.path.basename(parent))]
    out += ['// ' + l if l else '//' for l in doc.split('\n')]
    out += ['//',
            '// These lines were cut verbatim from %s by %s. They compile in the'
            % (os.path.basename(parent), SCRIPT),
            "// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the",
            '// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the',
            '// translation unit with an unsplit one.',
            '//',
            sentinel(parent)]
    return out


def sentinel(parent):
    """the header's last line: everything under it is the parent's, verbatim"""
    return '// ---- %s, verbatim ----' % os.path.basename(parent)


SENTINEL = re.compile(r'^// ---- [\w.]+, verbatim ----$')


def include_line(name, title, indent):
    return '%s#include "%s.H"  // %s' % (indent, name, title)


INCLUDE = re.compile(r'^\s*#include "([\w]+)\.H"  // .*$')


def inline(parent_lines, fragments):
    """the parent with every fragment include replaced by the fragment's body (its header dropped)"""
    out = []
    for l in parent_lines:
        m = INCLUDE.match(l)
        if m and m.group(1) in fragments:
            body = fragments[m.group(1)]
            k = next((i for i, x in enumerate(body) if SENTINEL.match(x)), None)
            if k is None:
                raise Refusal('fragment %s has no header sentinel' % m.group(1))
            out += body[k + 1:]
        else:
            out.append(l)
    return out


def read(root, rel):
    with open(os.path.join(root, rel), newline='') as fh:
        return fh.read()


def split_lines(text):
    if not text.endswith('\n'):
        raise Refusal('a file does not end in a newline; refusing to guess its last line')
    return text[:-1].split('\n')


def plan(root):
    """the new parents and the fragments, from the unsplit files; refuses as the docstring says"""
    names = [r[1] for r in REGIONS]
    if len(set(names)) != len(names):
        raise Refusal('two regions share a fragment name')
    texts = {}
    for parent in (DRIVER, CASE):
        texts[parent] = read(root, parent)
        if any(INCLUDE.match(l) for l in texts[parent].split('\n')):
            raise Refusal('%s already includes a fragment: it is split already' % parent)
    for n in names:
        p = os.path.join(root, DIR, n + '.H')
        if os.path.exists(p):
            raise Refusal('%s exists: the tree is split already (or a file is in the way)' % p)
    out = {}
    fragments = {}
    table = []
    for parent in (DRIVER, CASE):
        lines = split_lines(texts[parent])
        regions = [r for r in REGIONS if r[0] == parent]
        spans = []
        for (_, name, title, start, stop, doc) in regions:
            a, b = locate(lines, start, stop, '%s, region %s' % (parent, name))
            spans.append((a, b, name, title, doc))
        for (a1, b1, n1, _, _), (a2, b2, n2, _, _) in zip(spans, spans[1:]):
            if a2 < b1:
                raise Refusal('%s: regions %s (lines %d-%d) and %s (lines %d-%d) overlap or are out of order'
                              % (parent, n1, a1 + 1, b1, n2, a2 + 1, b2))
        new = []
        at = 0
        for (a, b, name, title, doc) in spans:
            new += lines[at:a]
            indent = re.match(r'^\s*', lines[a]).group(0)
            new.append(include_line(name, title, indent))
            body = header(name, parent, title, doc) + lines[a:b]
            fragments[name] = body
            table.append((parent, name, a + 1, b, title))
            at = b
        new += lines[at:]
        out[parent] = new
        # the self-check: every header line a comment, and the parent inlined again the old one byte for byte
        for (_, _, name, title, doc) in spans:
            h = header(name, parent, title, doc)
            if not all(is_comment(l) for l in h) or sum(1 for l in h if SENTINEL.match(l)) != 1 \
                    or not SENTINEL.match(h[-1]):
                raise Refusal('internal: fragment %s\'s header is not comment lines ending in its sentinel' % name)
        if '\n'.join(inline(new, fragments)) + '\n' != texts[parent]:
            raise Refusal('internal: %s split and inlined again is not the original' % parent)
    return out, fragments, table


def write(root, out, fragments):
    for name, body in fragments.items():
        with open(os.path.join(root, DIR, name + '.H'), 'w', newline='') as fh:
            fh.write('\n'.join(body) + '\n')
    for parent, lines in out.items():
        with open(os.path.join(root, parent), 'w', newline='') as fh:
            fh.write('\n'.join(lines) + '\n')


def verify(root, rev):
    """the split tree's parents, every fragment include inlined, against REV's files"""
    bad = 0
    names = [r[1] for r in REGIONS]
    fragments = {}
    for n in names:
        p = os.path.join(root, DIR, n + '.H')
        if not os.path.exists(p):
            print('MISSING   %s' % p)
            bad += 1
            continue
        fragments[n] = split_lines(read(root, os.path.join(DIR, n + '.H')))
    for parent in (DRIVER, CASE):
        want = subprocess.run(['git', '-C', root, 'show', '%s:%s' % (rev, parent)], check=True,
                              stdout=subprocess.PIPE).stdout.decode()
        lines = split_lines(read(root, parent))
        used = [INCLUDE.match(l).group(1) for l in lines if INCLUDE.match(l)]
        mine = [r[1] for r in REGIONS if r[0] == parent]
        if used != mine:
            print('INCLUDES  %s includes %s; the regions are %s' % (parent, used, mine))
            bad += 1
        got = '\n'.join(inline(lines, fragments)) + '\n'
        if got == want:
            print('SAME      %s, its %d fragments inlined, is %s:%s byte for byte (%d bytes)'
                  % (parent, len(mine), rev, parent, len(want)))
        else:
            g, w = got.split('\n'), want.split('\n')
            k = next((i for i in range(min(len(g), len(w))) if g[i] != w[i]), min(len(g), len(w)))
            print('DIFFERENT %s inlined differs from %s:%s first at line %d' % (parent, rev, parent, k + 1))
            bad += 1
    return 1 if bad else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument('--dry-run', action='store_true', help='locate and check everything, write nothing')
    ap.add_argument('--map', action='store_true', help='print the regions as they sit in the unsplit files')
    ap.add_argument('--verify', metavar='REV', help='check a split tree against REV\'s unsplit files')
    a = ap.parse_args(argv)
    if a.verify:
        return verify(a.root, a.verify)
    try:
        out, fragments, table = plan(a.root)
    except Refusal as e:
        print('split_interfoam_bc: REFUSED: %s' % e, file=sys.stderr)
        return 2
    for (parent, name, first, last, title) in table:
        print('%-34s %s:%d-%d (%d lines)  %s' % (name, os.path.basename(parent), first, last, last - first + 1,
                                                 title))
    if a.map or a.dry_run:
        return 0
    write(a.root, out, fragments)
    print('split_interfoam_bc: %d fragments written; the parents inlined again are the originals byte for byte'
          % len(fragments))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
