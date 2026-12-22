"""The atmospheric wall functions' roughness length z0 in its two other forms (unit WFZ0): a nonuniform list, one value per
face, and a Function1 of time. rows.py reads TYPES here (unit_types).

Every behaviour cited is OpenFOAM v2412's: src/atmosphericModels/derivedFvPatchFields/wallFunctions/ (ATM below),
src/meshTools/PatchFunction1/ (PF1 below).

THE ENTRY. atmEpsilonWallFunction, atmOmegaWallFunction, atmNutkWallFunction, atmNutWallFunction and
atmNutUWallFunction read z0 as a PatchFunction1 (ATM atmEpsilonWallFunctionFvPatchScalarField.C:172,
atmOmegaWallFunctionFvPatchScalarField.C:155, atmNutkWallFunctionFvPatchScalarField.C:161,
atmNutWallFunctionFvPatchScalarField.C:174, atmNutUWallFunctionFvPatchScalarField.C:153) and evaluate it at the patch's
faces and the time of each evaluation, z0_->value(t) (atmEpsilon .C:69, atmOmega .C:67, atmNutk .C:72, atmNut .C:74,
atmNutU .C:67). A primitive entry whose first word is `uniform` or `nonuniform` is a ConstantField, one value per face
(PF1 PatchFunction1/PatchFunction1New.C:93-108); a word naming a Function1 (table, polynomial, ...) is a
UniformValueField, the same value on every face at a time (PF1 makePatchFunction1s.C, addUniformValueFieldFunction1s;
UniformValueField/UniformValueField.C). Both write themselves back as they were read (ConstantField.C:314-331,
UniformValueField.C:104-112), so a restart evaluates the same function at its own time.

THE ARMS. z0_nonuniform: z0 along each wall from 0.002 at the inlet end to 0.05 at the outlet end, one value per face;
wrong: z0 uniform 0.01 everywhere. z0_table: z0 table from 0.002 at time 0 to 0.05 at the row's last step; wrong: z0
uniform 0.002, the table's value at the start. The restart half way runs the table from its write at that time.

FAIL-PROOFS. BRAE_CONTROL_ATM_Z0_FIRST_FACE=1 runs the list's first value on every face (the z0_nonuniform arms go red);
BRAE_CONTROL_ATM_Z0_FROZEN=1 holds the table at its value at the time the field was read (the z0_table arms go red).

WITNESS. The release (f89a1ac1) refused both forms by name on all 24 rows (Arrhenius 6891926, "`z0 nonuniform` -- brae
reads z0 as `uniform <v>`, `constant <v>` or a bare value"); with the forms read, run per face and written back, every arm
and its restart is within 1e-8 (largest 1.36e-09, interFoam's nut; Arrhenius 6892031) and both fail-proofs turn every arm
red (GATE and RESTART, 1.678e-02 and above; Arrhenius 6892032).
"""
import fixtures
import rows


def ramp(lo, hi):
    """z0 from lo to hi along x over the fixture's length, one value per face (row_gate.stage writes it once the mesh
    gives the faces' centres)"""
    def f(centres):
        x0 = min(c[0] for c in centres)
        x1 = max(c[0] for c in centres)
        span = (x1 - x0) or 1.0
        return [lo + (hi - lo)*(c[0] - x0)/span for c in centres]
    return f


def end_time(fx):
    """the time of the row's last step: steady solvers count iterations, transient ones seconds (rows.spec's steps)"""
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    return steps*fixtures.time_step(fx) if fx['transient'] else float(steps)


def b_z0(typ, field, value, extra=''):
    def b(fx, base):
        """the condition on every wall with z0 nonuniform along the wall, then with z0 a table of time. Wrong: z0 uniform
        at a value the other form passes through"""
        walls = rows.walls(fx)
        z = ramp(0.002, 0.05)

        def entry(z0):
            return 'type %s; %sz0 %s; value uniform %s;' % (typ, extra, z0, value)

        nonuniform = [(field, p, (lambda c: entry(fixtures.nonuniform(z(c))))) for p in walls]
        table = 'table ((0 0.002) (%r 0.05))' % end_time(fx)
        # the wrong form is a profile too: row_gate.stage writes every profile after the plain entries, so a plain wrong
        # entry would sit under the arm's own list
        arms = [rows.arm('z0_nonuniform', field, walls[0], nonuniform,
                         [(field, p, (lambda c: entry('uniform 0.01'))) for p in walls]),
                rows.arm('z0_table', field, walls[0], [(field, p, entry(table)) for p in walls],
                         [(field, p, entry('uniform 0.002')) for p in walls])]
        return arms
    return b


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
# rhoCentralFoam runs kOmegaSST alone (compressibleRAS_cpp.cu refuses every other RAS model): no epsilon field
KE = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam'

TYPES = {
    'atmEpsilonWallFunction-z0': ('ke', b_z0('atmEpsilonWallFunction', 'epsilon', 1), KE, True),
    'atmOmegaWallFunction-z0': ('ras', b_z0('atmOmegaWallFunction', 'omega', 1), ALL, True),
    'atmNutkWallFunction-z0': ('ras', b_z0('atmNutkWallFunction', 'nut', 0), ALL, True),
    'atmNutWallFunction-z0': ('ras', b_z0('atmNutWallFunction', 'nut', 0), ALL, True),
    'atmNutUWallFunction-z0': ('ras', b_z0('atmNutUWallFunction', 'nut', 0), ALL, True),
}
