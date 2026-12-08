#!/usr/bin/env bash
# rhoSimpleFoam's default driver takes its boundary updates at OpenFOAM's points, iteration by iteration against OpenFOAM v2412.
#
# WHAT IT HOLDS. rhoSimpleFoam.C:75-87 runs UEqn, EEqn, pEqn (pcEqn) and turbulence->correct(); each boundary moves in the
# constructor or evaluate of its own field's equation (fvMatrix.C:396, fvPatchField.C:336-344). So k, epsilon and omega switch
# (inletOutlet, and the turbulent inlets derived from it) at the turbulence correction on the flux the pressure equation made,
# turbulentIntensityKineticEnergyInlet takes U's patch value and turbulentMixingLengthDissipationRateInlet k's, epsilon's
# before k's (kEpsilon.C:247, :273); pressureInletOutletVelocity evaluates after the momentum solve and after pEqn.H's
# U.correctBoundaryConditions(), and HbyA on it is constrainHbyA's; totalPressure moves at the pressure assembly with the
# registered rho, and p.relax() blends its value; alphatWallFunction's alphat_w = rho_w*nut_w/Prt takes the turbulence model's
# rho, the registered and relaxed one (alphatWallFunctionFvPatchScalarField.C:104-125). The default driver (rhoSimpleStep) took
# them all at the momentum assembly, from the flux the iteration started with, the inlets in their refValue form, and thermo's
# boundary rho. It now takes step()'s points (tests/simple_update_points_vs_openfoam.sh), and rhoSimpleFoam's own: an inletOutlet T
# keeps the value the EEqn's assembly gave it through thermo.correct() (mixedFvPatchField::fixesValue, hePsiThermo.C:73-85); the
# turbulence correction reads mu_b after the EEqn and nu_w = mu_b/rho_b with the registered rho; nut's written patch values are
# correctNut's; a heRhoThermo's registered rho_b comes from the p before the pressure solve (pEqn.H `rho = thermo.rho()`);
# pcEqn.H's `rho = thermo.rho()` assigns rho's patch values with its cells, which the SIMPLEC flux and the
# flowRateInletVelocity that U.correctBoundaryConditions() re-evaluates read; and
# with pressure limits set, p's patches evaluate again after the U correction (pEqn.H:102-105, pressureControl.C:231-258).
#
# THE CASES, each from its 0 for three iterations, every solve pinned (tolerance 1e-12, relTol 0, no residualControl, no
# function objects), written every iteration at writePrecision 17, both codes on the same blockMesh mesh:
#   S1  compressible/rhoSimpleFoam/squareBend as shipped (heRhoThermo, transonic, consistent, kEpsilon): its inlet's
#       turbulentIntensityKineticEnergyInlet and turbulentMixingLengthDissipationRateInlet, its outlet's inletOutlet U T k
#       epsilon; the inlet starts from a zero flux, so the switch point decides iteration 1. Its solves are pinned at
#       tolerance 1e-14 with maxIter 20000: at 1e-12 OpenFOAM's own answer at iterations 2-3 sits 2.5e-08 from its answer at
#       1e-14 (U 2.2e-08, k's outlet 2.5e-08), which is all of brae's distance from it there, while brae at 1e-14 is
#       5.0e-10 from OpenFOAM at 1e-14 on these fields (Arrhenius 6307919; OpenFOAM's run 455 s against 122 s)
#   S2  validation/rhoTI (hePsiThermo, kOmegaSST, a 700 K hotWall with compressible::alphatWallFunction), its rho relaxation
#       0.5 where it ships 1, so that the relaxed and thermo densities differ; the outlet's k, omega and T inletOutlet
#   S3  validation/rhoTP (laminar: totalPressure p and pressureInletOutletVelocity U on its inlet), rho relaxation 0.5 as S2
#   S4  validation/rhoKE (hePsiThermo, kEpsilon, a 700 K and a 300 K wall with alphatWallFunction), rho relaxation 0.5, its
#       inlet's k a turbulentIntensityKineticEnergyInlet whose file value (0.1) is not the inlet's 1.5 (0.05 |U|)^2 = 9.375
#       and its epsilon a turbulentMixingLengthDissipationRateInlet, so epsilon's inlet at iteration 1 reads which k it
#       takes; the outlet's k, epsilon and T inletOutlet. squareBend's heRhoThermo aside, every row on a psi thermo
#   S5  S4's case from rest through a totalPressure inlet (p0 100200 Pa) with pressureInletOutletVelocity U, its k and
#       epsilon inletOutlet there (inletValue 2 and 50, the cells 9.375 and 336.9): the flux the iteration starts with is
#       zero on the inlet, so k and epsilon switch to inflow only where OpenFOAM switches them, at the turbulence
#       correction on the pressure equation's flux
#   S6  S2's case (kOmegaSST) from rest the same way, k and omega inletOutlet on the inlet (inletValue 2 and 100)
# CHECKS, every entry (the internal field and every patch's written value, tests/pimple_entry_compare.py, each on its own
# scale; nut's patch entries on nut's internal scale) of the case's fields at 1, 2 and 3: rel <= BOUND.
# CONTROLS, each must go red:
#   BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY=1  the momentum assembly's points (S1, S3, S4)
#   BRAE_CONTROL_TURB_INLET_REFVALUE=1       the turbulent inlets' refValue form (S1, S4)
#   BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM=1   k and epsilon|omega switched at the momentum assembly (S5, S6)
#   BRAE_CONTROL_PIOV_ASSEMBLY_ONLY=1        pressureInletOutletVelocity switched at the assembly alone (S5, S6, whose inlet
#                                            flux is zero at the first assembly; S3's flows in from iteration 1 through an
#                                            axis-aligned inlet, so it cannot see the switch point: the control read the
#                                            arm's own 5.0e-12 there, Arrhenius 6306162)
#   BRAE_CONTROL_RHO_THERMO_BOUNDARY=1       thermo's boundary rho in alphat_w and totalPressure (S2, S3, S4)
#   BRAE_CONTROL_RHO_T_INLETOUTLET_POST_SOLVE=1      an inletOutlet T's patch value from the solved energy (S1, S4)
#   BRAE_CONTROL_RHO_TURB_THERMO_STATE=1             the turbulence model's mu_b, nu_w and rho_b from the step's top (S1, S4)
#   BRAE_CONTROL_NUT_BOUNDARY_LAG=1                  nut's patch values from the momentum assembly, not correctNut (S1, S4)
#   BRAE_CONTROL_HERHO_RHO_BOUNDARY_POST_SOLVE=1     a heRhoThermo's registered rho_b from the solved p (S1)
#   BRAE_CONTROL_RHO_P_LIMIT_NO_BC_EVAL=1            no p.correctBoundaryConditions() after pressureControl.limit (S3, S5)
#   BRAE_CONTROL_PCEQN_RHO_BOUNDARY_LAG=1            rho's patch values kept from the last tail where pcEqn.H's first line assigns
#                                                    thermo's (S1)
#   BRAE_CONTROL_FLOWRATE_ASSEMBLY_ONLY=1            flowRateInletVelocity not re-evaluated by the U correction's
#                                                    correctBoundaryConditions (S1)
#   BRAE_CONTROL_EKP_THERMO_RHO_BOUNDARY=1           Ekp's p/rho on the patches from thermo's rho_b at the current p_b, not the
#                                                    registered rho's (S1)
#   BRAE_CONTROL_RHO_FLUX_CELL_DENSITY=1             the first flux and flowRateInletVelocity's seed weighted by the cell's
#                                                    density, not rho's patch value (S3)
#   BRAE_CONTROL_RHO_NUT_BOUNDARY_ONE_USE=1          nut's patch values made at every momentum assembly, not held from the last
#                                                    correctNut (S2)
#   BRAE_CONTROL_SST_F1_CELL=1                       kOmegaSST's patch F1 from the cell, not mu_b/rho_b on the patch (S2)
#   BRAE_CONTROL_SIMPLEC_FLUX_RHO_LAG=1              the SIMPLEC flux's rho*(rAtU - rAU) from the previous tail's rho (S1)
#   BRAE_CONTROL_SST_F1_FRESH_SNGRAD=1               F1's patch half reads the coefficients' snGrad on an inlet face no
#                                                    updateCoeffs has reached, not 0 (S2: k's inlet at iteration 1)
#   BRAE_CONTROL_P_BOUNDARY_CELL_RHO=1               the pressure's boundary diffusivities rho_c rAtU_c, not rho_b rAtU_c (S1)
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_RUP_BOUND:-1e-8}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
# OpenFOAM's sweep order: this gate holds OpenFOAM's own trajectory (ctest sets it for every test; a direct run must too)
export BRAE_SIMPLE_CASE_SOLVER=1
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
BEND="$TROOT/compressible/rhoSimpleFoam/squareBend"
[ -d "$BEND/system" ] || { echo "SKIP: no rhoSimpleFoam/squareBend tutorial at $BEND"; exit 77; }
command -v rhoSimpleFoam > /dev/null 2>&1 || { echo "SKIP: rhoSimpleFoam not on PATH"; exit 77; }
W=${BRAE_RUP_KEEP:-$(mktemp -d)}
[ -n "${BRAE_RUP_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-100s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controls: three iterations written at full precision, no function objects; fvSolution: every solve tight, no residualControl;
# an optional rho relaxation
pin()   # <case> [rho relaxation] [tolerance, with maxIter 20000]
{
    python3 - "$1" "${2:-}" "${3:-}" <<'EOF'
import re, sys
c, rho, tol = sys.argv[1], sys.argv[2], sys.argv[3]
p = c + '/system/controlDict'
s = open(p).read()
if re.search(r'(?m)^functions', s):
    i = re.search(r'(?m)^functions', s).start()
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '3'), ('deltaT', '1'), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17'), ('writeCompression', 'off')):
    if re.search(r'(?m)^%s\s' % key, s):
        s = re.sub(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    else:
        s += '\n%s %s;\n' % (key.ljust(15), v)
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
t = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t)
if tol:
    t = re.sub(r'\bmaxIter\s+[^;]+;', '', t)
    t, n = re.subn(r'\btolerance\s+1e-12;', 'tolerance ' + tol + '; maxIter 20000;', t)
    assert n > 0, 'tolerance'
t = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', t)
t = re.sub(r'residualControl\s*\{[^}]*\}', '', t)
if rho:
    t, n = re.subn(r'(\brho\s+)[0-9.eE+-]+(\s*;)', r'\g<1>' + rho + r'\g<2>', t)
    assert n == 1, 'rho relaxation'
open(f, 'w').write(t)
EOF
}

# the measure over a comparison file: nut's patch entries on the larger of their own scale and nut's internal one; a
# missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
where = ''
for r in rows:
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[1] == 'nut' and r[2] != 'internal':
        sc = max(sc, internal.get((r[0], 'nut'), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    if rel > worst or not where:
        worst, where = max(worst, rel), '%s %s %s' % (r[0], r[1], r[2])
print('%.3e %s' % (worst, where))
EOF
}

ofrun() { ( cd "$1" && nice -n 10 rhoSimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }

# stage <name> <source> [rho relaxation] [tolerance]: a meshed, pinned case in $W/<name>
stage()
{
    local d="$W/$1"
    rm -rf "$d"
    mkdir -p "$d"
    cp -r "$2/0.orig" "$2/constant" "$2/system" "$d/"
    cp -r "$d/0.orig" "$d/0"
    ( cd "$d" && blockMesh > log.blockMesh 2>&1 ) || { echo "FAIL: blockMesh on $1"; tail -3 "$d/log.blockMesh"; exit 1; }
    pin "$d" "${3:-}" "${4:-}"
}

# arm <name> <fields>: OpenFOAM and brae on $W/<name>, every entry at 1-3
arm()
{
    local n=$1 fields=$2 m
    cp -r "$W/$n" "$W/$n.of"
    cp -r "$W/$n" "$W/$n.br"
    ofrun "$W/$n.of" || { say "$n: OpenFOAM runs" FAIL; tail -3 "$W/$n.of/log"; return; }
    [ -d "$W/$n.of/3" ] || { say "$n: OpenFOAM wrote iteration 3" FAIL; return; }
    if ! brrun "$W/$n.br" || [ ! -d "$W/$n.br/3" ]; then
        say "$n: brae runs three iterations" FAIL
        grep -v NOTICE "$W/$n.br/log" | tail -3 | sed 's/^/      /'
        return
    fi
    grep -q 'application rhoSimpleFoam -> rhoSimpleFoam (brae_rhoSimpleFoam)' "$W/$n.br/log" \
        || say "$n: the front door handed the case to brae_rhoSimpleFoam" FAIL
    grep -q 'BRAE_RHOSIMPLEFOAM_MIRROR' <(env) && say "$n: no BRAE_RHOSIMPLEFOAM_MIRROR in the environment" FAIL
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/$n.of" "$W/$n.br" 1,2,3 $fields > "$W/$n.cmp"
    sed 's/^/      /' "$W/$n.cmp"
    m=$(worst "$W/$n.cmp")
    python3 -c "import sys; sys.exit(0 if float('${m%% *}') <= float('$BOUND') else 1)" \
        && say "$n: every entry of ${fields// /,} at 1-3 within $BOUND (worst $m)" PASS \
        || say "$n: every entry of ${fields// /,} at 1-3 within $BOUND (worst $m)" FAIL
}

# control <name> <fields> <VARIABLE>: brae under BRAE_CONTROL_<VARIABLE>=1 must leave BOUND on <name>
control()
{
    local n=$1 fields=$2 c=$3 d="$W/$1.c-$3" m
    [ -d "$W/$n.of/3" ] || { say "control $c on $n: no OpenFOAM reference to go red against" FAIL; return; }
    cp -r "$W/$n" "$d"
    if ! brrun "$d" "BRAE_CONTROL_$c=1" || [ ! -d "$d/3" ]; then
        say "control $c on $n: brae ran" FAIL
        return
    fi
    # shellcheck disable=SC2086
    python3 "$CMP" "$W/$n.of" "$d" 1,2,3 $fields > "$d.cmp"
    m=$(worst "$d.cmp")
    python3 -c "import sys; sys.exit(0 if float('${m%% *}') > float('$BOUND') else 1)" \
        && say "control $c on $n goes red (worst $m)" PASS \
        || say "control $c on $n goes red (worst $m)" FAIL
}

echo "rho_update_points_vs_openfoam: rhoSimpleFoam's default driver, three pinned iterations from 0"

stage S1 "$BEND" "" 1e-14
grep -q 'turbulentIntensityKineticEnergyInlet' "$W/S1/0/k" && grep -q 'turbulentMixingLengthDissipationRateInlet' "$W/S1/0/epsilon" \
    || { echo "FAIL: squareBend's turbulent inlets moved -- the gate's premise moved"; exit 1; }
arm S1 "p U T k epsilon nut"
for c in RHO_UPDATE_POINTS_LEGACY TURB_INLET_REFVALUE RHO_T_INLETOUTLET_POST_SOLVE RHO_TURB_THERMO_STATE NUT_BOUNDARY_LAG \
         HERHO_RHO_BOUNDARY_POST_SOLVE PCEQN_RHO_BOUNDARY_LAG \
         FLOWRATE_ASSEMBLY_ONLY EKP_THERMO_RHO_BOUNDARY P_BOUNDARY_CELL_RHO SIMPLEC_FLUX_RHO_LAG; do
    control S1 "p U T k epsilon nut" $c
done

stage S2 "$ROOT/validation/rhoTI" 0.5
python3 - "$W/S2/0" <<'EOF'
import re, sys
d = sys.argv[1]
for f, v in (('k', '9.375'), ('omega', '400'), ('T', '300')):
    p = d + '/' + f
    s = open(p).read()
    s, n = re.subn(r'outlet\s*\{[^}]*\}', 'outlet { type inletOutlet; inletValue uniform %s; value uniform %s; }' % (v, v), s)
    assert n == 1, f
    open(p, 'w').write(s)
EOF
grep -q 'compressible::alphatWallFunction' "$W/S2/0/alphat" || { echo "FAIL: rhoTI's alphatWallFunction moved"; exit 1; }
arm S2 "p U T k omega nut"
for c in RHO_THERMO_BOUNDARY RHO_NUT_BOUNDARY_ONE_USE SST_F1_CELL SST_F1_FRESH_SNGRAD; do
    control S2 "p U T k omega nut" $c
done

stage S3 "$ROOT/validation/rhoTP" 0.5
grep -q 'pressureInletOutletVelocity' "$W/S3/0/U" && grep -q 'totalPressure' "$W/S3/0/p" \
    || { echo "FAIL: rhoTP's inlet moved"; exit 1; }
arm S3 "p U T"
for c in RHO_UPDATE_POINTS_LEGACY RHO_THERMO_BOUNDARY RHO_P_LIMIT_NO_BC_EVAL RHO_FLUX_CELL_DENSITY; do
    control S3 "p U T" $c
done

stage S4 "$ROOT/validation/rhoKE" 0.5
python3 - "$W/S4/0" <<'EOF'
import re, sys
d = sys.argv[1]
def patch(f, name, body):
    p = d + '/' + f
    s = open(p).read()
    s, n = re.subn(name + r'\s*\{[^}]*\}', name + ' { ' + body + ' }', s)
    assert n == 1, (f, name)
    open(p, 'w').write(s)
patch('k', 'inlet', 'type turbulentIntensityKineticEnergyInlet; intensity 0.05; value uniform 0.1;')
patch('epsilon', 'inlet', 'type turbulentMixingLengthDissipationRateInlet; mixingLength 0.005; value uniform 10;')
for f, v in (('k', '9.375'), ('epsilon', '336.9076'), ('T', '300')):
    patch(f, 'outlet', 'type inletOutlet; inletValue uniform %s; value uniform %s;' % (v, v))
EOF
grep -q 'compressible::alphatWallFunction' "$W/S4/0/alphat" || { echo "FAIL: rhoKE's alphatWallFunction moved"; exit 1; }
arm S4 "p U T k epsilon nut"
for c in RHO_UPDATE_POINTS_LEGACY TURB_INLET_REFVALUE RHO_THERMO_BOUNDARY RHO_T_INLETOUTLET_POST_SOLVE RHO_TURB_THERMO_STATE \
         NUT_BOUNDARY_LAG; do
    control S4 "p U T k epsilon nut" $c
done

# fromRest <case dir> <second field> <its inletValue>: U at rest, the inlet a totalPressure/pressureInletOutletVelocity pair, k and
# the second field inletOutlet on it
fromRest()
{
    python3 - "$1/0" "$2" "$3" <<'EOF'
import re, sys
d, second, sv = sys.argv[1:4]
def patch(f, name, body):
    p = d + '/' + f
    s = open(p).read()
    s, n = re.subn(r'\b' + name + r'\s*\{[^}]*\}', name + ' { ' + body + ' }', s)
    assert n == 1, (f, name)
    open(p, 'w').write(s)
p = d + '/U'
s = open(p).read()
s, n = re.subn(r'internalField\s+uniform\s+\([^)]*\)\s*;', 'internalField uniform (0 0 0);', s)
assert n == 1, 'U internalField'
open(p, 'w').write(s)
patch('U', 'inlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')
patch('p', 'inlet', 'type totalPressure; p0 uniform 100200; value uniform 100200;')
patch('k', 'inlet', 'type inletOutlet; inletValue uniform 2; value uniform 2;')
patch(second, 'inlet', 'type inletOutlet; inletValue uniform %s; value uniform %s;' % (sv, sv))
EOF
}

stage S5 "$ROOT/validation/rhoKE" 0.5
fromRest "$W/S5" epsilon 50 || { echo "FAIL: staging S5"; exit 1; }
arm S5 "p U T k epsilon nut"
for c in RHO_UPDATE_POINTS_LEGACY TURB_SWITCH_AT_MOMENTUM RHO_P_LIMIT_NO_BC_EVAL PIOV_ASSEMBLY_ONLY; do
    control S5 "p U T k epsilon nut" $c
done

stage S6 "$ROOT/validation/rhoTI" 0.5
fromRest "$W/S6" omega 100 || { echo "FAIL: staging S6"; exit 1; }
arm S6 "p U T k omega nut"
for c in RHO_UPDATE_POINTS_LEGACY TURB_SWITCH_AT_MOMENTUM PIOV_ASSEMBLY_ONLY; do
    control S6 "p U T k omega nut" $c
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
