"""Rows of unit DEFX (Phase 2): witnesses for five defects other units found and did not fix. rows.py reads TYPES here
(unit_types). Every behaviour cited is OpenFOAM v2412's.

alphatWallFunction-Prt (restart). compressible::alphatWallFunction writes its Prt where it differs from 0.85
(alphatWallFunctionFvPatchScalarField.C:131-136) and reads it back with that default (:76); brae's writer dropped it, so a
restart from brae's own write ran alphat_w = rho_w nut_w/0.85. The arm's walls take Prt 0.5; the restart compares each
code restarted from its own write.

fixedValue-rho (restart). rhoSimpleFoam reads 0/rho with its file's conditions (createFields.H:12-23); `rho =
thermo.rho()` (pEqn.H:105) leaves a fixedValue patch as it is (fixedValueFvPatchField.H:202-217) and rho.relax() blends
the held value with itself (GeometricField.C:1089-1096). brae assigned thermo's rho_b there, as on a calculated patch.

mappedWall-asWall. A mappedWall is a wall (mappedWallPolyPatch.H:60-63, mappedWallFvPatch.H:52-54): OpenFOAM's wall distance
(wallDist.C:145) and its wall functions' check (nutWallFunctionFvPatchScalarField.C:47) take it as one. The arm makes the
fixture's wall a mappedWall and keeps its wall conditions; brae ran it as a plain patch in simpleFoam, pimpleFoam and
interFoam (rhoSimpleFoam since unit TBAF).

relaxationFactors-default. solution::relaxField and relaxEquation fall back to the dictionary's `default`, and read the
flat form where neither `fields` nor `equations` is given (solution.C:62-136, :337-418). brae read p's field factor, the
transonic p equation's, rhoSimpleFoam's rho field and its energy equation by name alone, the energy equation then relaxed
by 0.7 where the case named nothing. Each arm names a factor through `default` (or the flat form) and its wrong form is
what brae ran.

THE WRONG FORMS are the forms the defect ran: the restart rows' wrong forms are the conditions' defaults (Prt 0.85; rho
calculated), the relaxation rows' the factor brae took in place of the default's.
"""
import re

import fixtures
import rows


# 1. compressible::alphatWallFunction's Prt through a restart

def b_alphat_prt(fx, base):
    """alphat on every wall rho_w nut_w/Prt with Prt 0.5 (alphatWallFunctionFvPatchScalarField.C:76, :125), the fixture's
    walls heated so T carries the wall's alphat. Wrong: Prt left at its default 0.85, which is what a restart from a write
    without the entry reads"""
    walls = rows.walls(fx)
    right = [('alphat', p, 'type compressible::alphatWallFunction; Prt 0.5; value uniform 0;') for p in walls]
    wrong = [('alphat', p, 'type compressible::alphatWallFunction; value uniform 0;') for p in walls]
    return [rows.arm('alphat_walls_Prt', 'alphat', walls[0], right, wrong)]


# 2. rhoSimpleFoam's 0/rho with a plain fixedValue patch

def rho_file(entry):
    return fixtures.header('volScalarField', 'rho') + """
dimensions [1 -3 0 0 0 0 0];
internalField uniform 1.16;
boundaryField
{
    inlet { %s }
    outlet { type calculated; value uniform 1.16; }
    top { type calculated; value uniform 1.16; }
    bottom { type calculated; value uniform 1.16; }
    frontAndBack { type empty; }
}
""" % entry


def b_fixed_value_rho(fx, base):
    """rho on the inlet a fixedValue of 1.5 where p/(R T) gives 1.16, held for the whole run. Wrong: calculated, thermo's
    rho_b (the patch brae ran). rhoSimpleFoam reads 0/rho when it is there (createFields.H:12-23, READ_IF_PRESENT); the
    fixture has none, so the row writes one beside the case's system files and copies it in after blockMesh"""
    a = rows.arm('rho_inlet', 'rho', 'inlet', [], [])
    a['system'] = {'rho.orig': rho_file('type fixedValue; value uniform 1.5;')}
    a['wrong_system'] = {'rho.orig': rho_file('type calculated; value uniform 1.5;')}
    return [a], {'mesh_utils': ['cp system/rho.orig 0/rho'], 'compare': sorted(base) + ['rho']}


# 3. a mappedWall is a wall

def b_mapped_wall(fx, base):
    """the fixture's wall a mappedWall (sampling the other wall, nearestPatchFace; no condition samples through it), its
    wall conditions as they are. Wrong: the same faces a plain patch, the wall functions' places taken by the conditions a
    non-wall takes (nut and alphat calculated, the turbulence fields zeroGradient), U at rest, T as it was: the wall
    distance and the wall functions without it"""
    p = rows.wall(fx)
    other = 'top' if p == 'bottom' else 'bottom'
    mapped = 'mappedWall; sampleMode nearestPatchFace; samplePatch %s' % other
    # the wall's temperature kept: the wrong form is the wall made a patch, not the wall made adiabatic
    wrong = [e for e in rows.open_patch(base, fx, p, 'type noSlip;') if e[0] != 'T']
    return [rows.arm('wall_mapped', 'U', p, [], wrong, {p: mapped}, {p: 'patch'})]


# 4. relaxation factors through `default` and the flat form

def fv_solution(fx, relax):
    """the fixture's fvSolution with its relaxationFactors replaced by `relax`"""
    text = fixtures.solution(fx, None)
    out, n = re.subn(r'relaxationFactors \{.*\}\n', lambda m: relax + '\n', text)
    if n != 1:
        raise SystemExit('rows_defx: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % n)
    return out


def relax_arm(fx, name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['system'] = {'fvSolution': fv_solution(fx, right)}
    a['wrong_system'] = {'fvSolution': fv_solution(fx, wrong)}
    return a


def b_relax_default(fx, base):
    """simpleFoam and pimpleFoam, arm p_default: p's field factor 0.7 through `fields { default 0.7; }` (p.relax(), pFinal
    on pimpleFoam's one outer corrector, GeometricField.C:1099-1114). Wrong: no field factor, p unrelaxed, what brae ran.
    rhoSimpleFoam, arm rho_default: rho's factor 0.5 through `default` (pEqn.H:109); wrong: rho 1, brae's unrelaxed rho.
    Arm p_default: p's 0.3 through `default`; wrong: p 0.2. What brae ran, p unrelaxed, does not run in OpenFOAM on this
    fixture (local v2412: rhoSimpleFoam aborts in the thermo at iteration 16), so the wrong form is the nearest factor that
    runs; brae unrelaxed is told from the condition by the gate, not the control. Arm e_default: the energy equation's 0.5 through the equations'
    `default` (EEqn.relax()); wrong: e 0.7, what brae took for an unnamed energy equation. Arm flat_rho: the flat form,
    rho 0.5 a field factor (solution.C:91-98); wrong: rho 1"""
    fluid = fx['fluid']
    if fluid == 'incompressible':
        eq = 'equations { ".*" 1; }' if fx['transient'] else 'equations { U 0.9; ".*" 0.9; }'
        return [relax_arm(fx, 'p_default', 'p', 'relaxationFactors { fields { default 0.7; } %s }' % eq,
                          'relaxationFactors { %s }' % eq)]
    eqs = 'equations { U 0.7; e 0.7; ".*" 0.7; }'
    named = 'U 0.7; k 0.7; omega 0.7; epsilon 0.7;'
    return [
        relax_arm(fx, 'rho_default', 'rho', 'relaxationFactors { fields { p 0.3; default 0.5; } %s }' % eqs,
                  'relaxationFactors { fields { p 0.3; rho 1; } %s }' % eqs),
        relax_arm(fx, 'p_default', 'p', 'relaxationFactors { fields { default 0.3; rho 1; } %s }' % eqs,
                  'relaxationFactors { fields { p 0.2; rho 1; } %s }' % eqs),
        relax_arm(fx, 'e_default', 'T', 'relaxationFactors { fields { p 0.3; rho 1; } equations { %s default 0.5; } }'
                  % named,
                  'relaxationFactors { fields { p 0.3; rho 1; } equations { %s e 0.7; default 0.5; } }' % named),
        relax_arm(fx, 'flat_rho', 'rho', 'relaxationFactors { p 0.3; rho 0.5; U 0.7; e 0.7; ".*" 0.7; }',
                  'relaxationFactors { p 0.3; rho 1; U 0.7; e 0.7; ".*" 0.7; }'),
    ], {'compare': sorted(base) + ['rho']}


TYPES = {
    'compressible::alphatWallFunction-Prt': ('ras', b_alphat_prt, 'rhoSimpleFoam rhoCentralFoam', True),
    'fixedValue-rho': ('any', b_fixed_value_rho, 'rhoSimpleFoam', True),
    'mappedWall-asWall': ('ras', b_mapped_wall, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'relaxationFactors-default': ('any', b_relax_default, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
}
