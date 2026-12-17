"""Variant rows of compressible::turbulentTemperatureRadCoupledMixed's `useImplicit true` (Phase 2, item (f), unit VFUI):
rows.py reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's.

  compressible::turbulentTemperatureRadCoupledMixed-useImplicit
      useImplicit true (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:313-317), on rhoSimpleFoam and
      rhoCentralFoam: b_rad_implicit has what OpenFOAM does with it on these single-region solvers.
"""
import rows_tbaf
import rows_thermal
import rows_vtp


TTRCM = 'compressible::turbulentTemperatureRadCoupledMixed'


def b_rad_implicit(fx, base):
    """compressible::turbulentTemperatureRadCoupledMixed with useImplicit true. heThermo gives he's patch T's flag
    (heThermo.C:86), so the energy matrix's checkImplicit names an lduAssembly (fvMatrix.C:321-352) and its solve builds
    it (fvScalarMatrix.C:189-208). The assembly adds a face only where masterImplicit() holds
    (lduPrimitiveMeshAssemblyTemplates.C:58-104, :366-430), for a mapped wall owner(), mesh.name() < sampleRegion()
    (mappedWallPolyPatch.H:261-265, mappedPatchBaseI.H:301-304): false on both sides of a pair in one region
    (coupleGroupIdentifier.C:189). So the implicit patches only leave the matrix's boundary diagonal and source at the
    solve (global patch id -1, fvMatrix.C:122-221), mixedEnergy::manipulateMatrix adds nothing (an empty faceBoundMap,
    mixedEnergyFvPatchScalarField.C:166-242), and rhoSimpleFoam's EEqn.relax() still reads their internal coefficients
    (fvMatrix.C:1102-1246): a cell on such a face is solved with the relaxed diagonal less its coefficient. The source()
    the condition forms (:653-664) is read by that empty loop alone. Arms: T_plate_useImplicit, both sides;
    T_plate_useImplicit_master, the master alone (the slave keeps its coefficients); T_plate_useImplicit_function, both
    sides with the master's kappaMethod function (rows_thermal.kappa_function), whose temperatureCoupledBase::alpha is
    its alphaValue in that source() (temperatureCoupledBase.C:545-553). Wrong: each without useImplicit. A restart row:
    the flag is the patch's own entry, re-emitted from the case's (foam_field_writer.cuh) and read again

    MEASURED, local CPU OpenFOAM v2412 with lduPrimitiveMeshAssembly debug 3: rhoSimpleFoam both sides, patchMap
    7(0 1 2 3 4 -1 -1), "new Faces : 0", every bound map empty, the face map the identity; rhoCentralFoam the master
    alone, patchMap 7(0 1 2 3 4 -1 5), "new Faces : 0". Premise (local CPU OpenFOAM v2412):
      rhoSimpleFoam, iteration 20: _useImplicit 2.222e-03 (k bottom), _master 2.203e-03 (k bottom), _function 2.617e-03
      (k bottom).
      rhoCentralFoam, step 200: _useImplicit 1.736e-02 (p internal), _master 3.179e-02 (T plate_master), _function
      2.593e-02 (p internal).
    OpenFOAM against itself with the initial T moved by 1e-12 (_useImplicit): 3.3e-13 (rhoSimpleFoam, alphat outlet) and
    9.3e-13 (rhoCentralFoam, rho outlet). A nearby setting, _function with the master's kappaValue doubled (1.0 and
    400): 1.794e-03 (k plate_slave) and 3.863e-02 (rho bottom).
    Gate, restart and the fail-proofs BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF=1 (the faces kept, useImplicit false's
    form) and BRAE_CONTROL_USE_IMPLICIT_BEFORE_RELAX=1 (rhoSimpleFoam: the faces out before the relaxation): PENDING on
    Arrhenius (unavailable 2026-12-16)"""
    plain = rows_vtp.coupled_entry(TTRCM, 'kappaMethod fluidThermo;')
    implicit = rows_vtp.coupled_entry(TTRCM, 'kappaMethod fluidThermo;', 'useImplicit true; ')
    func = rows_vtp.coupled_entry(TTRCM, rows_thermal.kappa_function(fx))
    func_implicit = rows_vtp.coupled_entry(TTRCM, rows_thermal.kappa_function(fx), 'useImplicit true; ')
    both = rows_tbaf.plate_arm(fx, base, 'T_plate_useImplicit', 'mappedWall', implicit, plain)
    master = rows_tbaf.plate_arm(fx, base, 'T_plate_useImplicit_master', 'mappedWall', plain, plain)
    master['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, implicit) for x in master['edits']]
    function = rows_tbaf.plate_arm(fx, base, 'T_plate_useImplicit_function', 'mappedWall', implicit, plain)
    function['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, func_implicit)
                         for x in function['edits']]
    function['wrong'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, func) for x in function['wrong']]
    return [both, master, function], dict(rows_tbaf.PLATE)


TYPES = {
    TTRCM + '-useImplicit': ('any', b_rad_implicit, rows_tbaf.SOLVERS, True),
}
