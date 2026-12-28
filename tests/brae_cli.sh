#!/usr/bin/env bash
# The `brae` command line: --version, solvers, capabilities, check, run, and the rule for command words beside case directories.
#
#   brae_cli.sh <brae binary> <work dir> <source root> <build dir>
#
# CHECKS
#   --version, solvers and capabilities answer, and what they list is the compiled tables': every solver of the dispatch table,
#   every boundary-condition type of patchFieldTypeNames (read from the source here), JSON that parses, and every gate a
#   capability names as its validation is a registered test (ctest -N in <build dir>)
#   check on a real case (validation/pitzDailySST, simpleFoam) and on it made transient (pimpleFoam, Euler, PIMPLE 1-2-0): exit 0
#   or 1 and "verdict: SUPPORTED"
#   NEGATIVE CONTROLS, each a copy of the steady case with one setting changed, each must exit 2 and name what it refuses:
#     an application brae has no solver for; a boundary condition the factory has no branch for; a named but never implemented
#     one (externalWallHeatFluxTemperature); div(phi,U) vanLeerV; an snGrad scheme brae does not implement (faceCorrected); a RAS
#     model brae does not implement (v2f); `bounded backward` on pimpleFoam; `ddt(U) backward` beside `default Euler` on
#     pimpleFoam (its pair, `ddt(U) Euler`, is accepted); `grad(p) cellLimited leastSquares 1`, a limiter no grad(p) site
#     applies (its pairs, `default leastSquares` and `grad(T) leastSquares`, are accepted); a PIMPLE control pimpleFoam does
#     not read; an MRF zone over half an inletOutlet outlet, and one with no origin (the zone with the outlet nonRotating and
#     movingWallVelocity walls accepted); and a directory that is no case (exit 3)
#   command words beside case directories: a case directory called run, check, solvers or capabilities still runs as that case
#   on `brae <word>` (and brae says so), while `brae <word> -case ...` / `--json` is the command; `brae run -case D` refuses an
#   unknown application exactly as `brae -case D` does
#   check --setup on the steady case (a GPU): the solver sets the case up and stops before its first iteration
#   -parallel with no multi-GPU layer installed is refused, naming brae-mgpu
#   CONTROL `select` in fvSolution, each solver beside brae run directly: refused, as brae refuses it
#   fvOptions: an actuationDiskSource on a cellSet, the mesh with no cellZones file, and a steady source's time window that
#   covers the run are accepted; CONTROL a window that does not cover it is refused, as simpleFoam refuses it
#   validation/rhoBoxDF (rhoSimpleFoam, DarcyForchheimer): refused by name on the default driver; CONTROL accepted under
#   BRAE_RHOSIMPLEFOAM_MIRROR=1, the host mirror that applies it
#   memory (one GPU, a GPU visible): the steady case's line is ok; CONTROL its copy with an owner header claiming 200,000,000
#   cells (310 GiB at the measured 1,555 bytes a cell, past any GPU's memory) is refused, "does not fit on one GPU" (brief #15:
#   check called occDrivAerStaticMesh's 65.3M cells runnable on one GH200, where its first step ran out of memory)
set -u
BIN="${1:?brae binary}"
WORK="${2:?work dir}"
SRC="${3:?source root}"
BUILD="${4:?build dir}"
fail=0
pass=0
ok() { echo "ok:   $1"; pass=$((pass + 1)); }
bad() { echo "FAIL: $1 -- $2"; fail=$((fail + 1)); }
rm -rf "$WORK"
mkdir -p "$WORK"

# ---- --version, solvers, capabilities ----------------------------------------------------------------------------------------
"$BIN" --version > "$WORK/version.log" 2>&1
rc=$?
if [ $rc = 0 ] && grep -q "^brae [0-9]" "$WORK/version.log" && grep -q "commit" "$WORK/version.log" && grep -q "architectures" "$WORK/version.log"; then
    ok "--version: $(head -n 1 "$WORK/version.log")"
else
    bad "--version" "exit $rc: $(head -n 2 "$WORK/version.log" | tr '\n' ' ')"
fi
"$BIN" solvers > "$WORK/solvers.log" 2>&1
rc=$?
missing=""
for a in simpleFoam pimpleFoam rhoSimpleFoam interFoam; do grep -q "^  $a " "$WORK/solvers.log" || missing="$missing $a"; done
[ $rc = 0 ] && [ -z "$missing" ] && ok "solvers lists the four of the dispatch table" || bad "solvers" "exit $rc, missing:$missing"
"$BIN" capabilities --json > "$WORK/caps.json" 2> "$WORK/caps.err"
rc=$?
python3 - "$WORK/caps.json" "$SRC" "$BUILD" > "$WORK/caps.check" 2>&1 << 'PY'
import json, re, subprocess, sys
caps = json.load(open(sys.argv[1]))['capabilities']
src = open(sys.argv[2] + '/src/finiteVolume/fields/fv_patch_field.cuh').read()
a = src.index('inline const std::vector<std::string>& patchFieldTypeNames()')
table = re.findall(r'"([^"]+)"', src[a:src.index('return names;', a)])
listed = {c['name'] for c in caps if c['category'] == 'boundary condition'}
missing = [t for t in table if t not in listed]
cats = {c['category'] for c in caps}
need = {'solver', 'boundary condition', 'div scheme', 'snGrad', 'ddt', 'turbulence', 'linear solver', 'mesh', 'parallel', 'limitation'}
tests = set(subprocess.run(['ctest', '--test-dir', sys.argv[3], '-N'], capture_output=True, text=True).stdout.split())
gates = sorted({g for c in caps for g in c['gate'].split()})
absent = [g for g in gates if not any(t.endswith(g) or t == g for t in tests)]
bad_status = [c['name'] for c in caps if c['status'] not in ('validated', 'implemented', 'experimental', 'approximated', 'refused')]
validated_without_gate = [c['name'] for c in caps if c['status'] == 'validated' and not c['gate']]
print('entries %d, categories %d, boundary types %d of %d listed, gates %d, absent %s, missing %s, categories missing %s, '
      'bad status %s, validated without a gate %s' % (len(caps), len(cats), len(table) - len(missing), len(table), len(gates),
      absent, missing, sorted(need - cats), bad_status, validated_without_gate))
sys.exit(1 if (missing or absent or (need - cats) or bad_status or validated_without_gate) else 0)
PY
crc=$?
[ $rc = 0 ] && [ $crc = 0 ] && ok "capabilities --json: $(cat "$WORK/caps.check")" || bad "capabilities --json" "exit $rc: $(cat "$WORK/caps.check" "$WORK/caps.err" | head -n 4 | tr '\n' ' ')"
"$BIN" capabilities > "$WORK/caps.txt" 2>&1 && grep -q "^boundary condition" "$WORK/caps.txt" && grep -q "linearUpwindV" "$WORK/caps.txt" \
    && ok "capabilities (text) prints the groups" || bad "capabilities (text)" "$(head -n 3 "$WORK/caps.txt" | tr '\n' ' ')"

# ---- check on real cases -----------------------------------------------------------------------------------------------------
steady=$WORK/steady
cp -r "$SRC/validation/pitzDailySST" "$steady"
rm -rf "$steady"/[1-9]* "$steady/constant/polyMesh/.brae_"*
# the transient case: the steady one as pimpleFoam (no transient validation case ships a mesh), Euler, PIMPLE 1-2-0
transient=$WORK/transient
cp -r "$steady" "$transient"
python3 - "$transient" << 'PY2'
import re, sys
d = sys.argv[1]
def edit(path, pat, rep):
    s = open(path).read()
    s2 = re.sub(pat, rep, s, count=1)
    assert s2 != s, (path, pat)
    open(path, 'w').write(s2)
edit(d + '/system/controlDict', r'application\s+\w+;', 'application pimpleFoam;')
edit(d + '/system/controlDict', r'endTime\s+[^;]+;', 'endTime 0.0002;')
edit(d + '/system/controlDict', r'deltaT\s+[^;]+;', 'deltaT 0.0001;')
edit(d + '/system/fvSchemes', r'ddtSchemes\s*\{[^}]*\}', 'ddtSchemes { default Euler; }')
# the SIMPLE block replaced whole (its residualControl and consistent are no PIMPLE entries, which pimpleFoam refuses)
f = d + '/system/fvSolution'
s = open(f).read()
a = re.search(r'\bSIMPLE\b\s*\{', s)
assert a, 'no SIMPLE block'
depth = 0
k = a.end() - 1
while True:
    depth += {'{': 1, '}': -1}.get(s[k], 0)
    k += 1
    if depth == 0:
        break
s = s[:a.start()] + 'PIMPLE\n{\n    nOuterCorrectors 1;\n    nCorrectors 2;\n    nNonOrthogonalCorrectors 0;\n}' + s[k:]
open(f, 'w').write(s)
PY2
for c in steady transient; do
    "$BIN" check -case "$WORK/$c" > "$WORK/check-$c.log" 2>&1
    rc=$?
    if { [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "^verdict: SUPPORTED" "$WORK/check-$c.log"; then
        ok "check $c case: exit $rc, $(grep '^verdict' "$WORK/check-$c.log")"
    else
        bad "check $c case" "exit $rc: $(grep -E 'refused|error|verdict' "$WORK/check-$c.log" | head -n 3 | tr '\n' ' ')"
    fi
done
# a comment holding a "(" between the boundary file's header and its patch list is a comment, as OpenFOAM's lexer reads it:
# check took it for the list and said "lists no patch" (a reconstructed boundary file, 2026-11-10)
commented="$WORK/commented"
rm -rf "$commented"
cp -r "$steady" "$commented"
python3 - "$commented/constant/polyMesh/boundary" << 'PY3'
import sys
p = sys.argv[1]
s = open(p).read()
i = s.index('}', s.index('FoamFile')) + 1
open(p, 'w').write(s[:i] + '\n// a note (with parentheses) before the list\n/* and (another) */\n' + s[i:])
PY3
n=$(grep -cE '^\s+type\s' "$steady/constant/polyMesh/boundary")
"$BIN" check -case "$commented" > "$WORK/check-commented.log" 2>&1
rc=$?
grep -q "mesh .* $n patches" "$WORK/check-commented.log" && [ $rc -lt 2 ] \
    && ok "check reads a boundary file with a commented '(' before its list: $n patches" \
    || bad "commented boundary file" "exit $rc: $(grep -E 'mesh|verdict' "$WORK/check-commented.log" | tr '\n' ' ')"

# ---- NEGATIVE CONTROLS: each must exit 2 and name what it refuses ------------------------------------------------------------
control()   # <name> <expected word> <setup command run inside the copy>
{
    local d=$WORK/ctl-$1
    rm -rf "$d"
    cp -r "$steady" "$d"
    (cd "$d" && eval "$3")
    "$BIN" check -case "$d" > "$WORK/ctl-$1.log" 2>&1
    local rc=$?
    if [ $rc = 2 ] && grep -q -- "$2" "$WORK/ctl-$1.log" && grep -q "^verdict: REFUSED" "$WORK/ctl-$1.log"; then
        ok "CONTROL $1 refused (exit 2, names '$2')"
    else
        bad "CONTROL $1" "exit $rc, '$2' $(grep -c -- "$2" "$WORK/ctl-$1.log") times: $(tail -n 3 "$WORK/ctl-$1.log" | tr '\n' ' ')"
    fi
}
control application fooFoam "sed -i 's/^application .*/application fooFoam;/' system/controlDict"
control bc fancyInletVelocity "python3 -c \"import re;p='0/U';s=open(p).read();s=re.sub(r'type\s+fixedValue;','type fancyInletVelocity;',s,count=1);open(p,'w').write(s)\""
control bc-named externalWallHeatFluxTemperature "python3 -c \"import re;p='0/p';s=open(p).read();s=re.sub(r'type\s+zeroGradient;','type externalWallHeatFluxTemperature;',s,count=1);open(p,'w').write(s)\""
control div vanLeerV "python3 -c \"import re;p='system/fvSchemes';s=open(p).read();s2=re.sub(r'div\(phi,U\)[^;]*;','div(phi,U) bounded Gauss vanLeerV;',s);assert s2!=s;open(p,'w').write(s2)\""
control sngrad faceCorrected "python3 -c \"import re;p='system/fvSchemes';s=open(p).read();s2=re.sub(r'laplacianSchemes\s*\{[^}]*\}','laplacianSchemes { default Gauss linear faceCorrected; }',s);assert s2!=s;open(p,'w').write(s2)\""
control ras v2f "python3 -c \"import re;p='constant/turbulenceProperties';s=open(p).read();s2=re.sub(r'RASModel\s+\w+;','RASModel v2f;',s);assert s2!=s;open(p,'w').write(s2)\""
d=$WORK/ctl-ddt
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'ddtSchemes\s*\{[^}]*\}','ddtSchemes { default bounded backward; }',s);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/ctl-ddt.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "bounded backward" "$WORK/ctl-ddt.log" && ok "CONTROL ddt 'bounded backward' refused (exit 2)" \
    || bad "CONTROL ddt" "exit $rc: $(tail -n 3 "$WORK/ctl-ddt.log" | tr '\n' ' ')"
# a ddt term's own entry other than the default (`ddt(U) backward` beside `default Euler`) is refused by name: OpenFOAM runs
# that term on it (schemesLookupDetail.C:76-89) and pimpleFoam ran it on the default, reading past the entry. Its pair: the
# same entry equal to the default is accepted, so the refusal is the entry's scheme and not its presence
d=$WORK/ctl-ddtnamed
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'ddtSchemes\s*\{[^}]*\}','ddtSchemes { default Euler; ddt(U) backward; }',s);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/ctl-ddtnamed.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "ddt(U) backward" "$WORK/ctl-ddtnamed.log" && ok "CONTROL ddt 'ddt(U) backward' beside 'default Euler' refused (exit 2)" \
    || bad "CONTROL ddt named" "exit $rc: $(tail -n 3 "$WORK/ctl-ddtnamed.log" | tr '\n' ' ')"
d=$WORK/arm-ddtnamed-equal
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'ddtSchemes\s*\{[^}]*\}','ddtSchemes { default Euler; ddt(U) Euler; }',s);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/arm-ddtnamed-equal.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-ddtnamed-equal.log" \
    && ok "ddt 'ddt(U) Euler' beside 'default Euler' accepted (exit $rc, SUPPORTED)" \
    || bad "ddt named equal" "exit $rc: $(tail -n 3 "$WORK/arm-ddtnamed-equal.log" | tr '\n' ' ')"
# a least-squares gradient the device driver does not fit as the entry asks is refused by name: no site limits grad(p) here,
# so `grad(p) cellLimited leastSquares 1` is refused. Its pairs: `default leastSquares`, which the driver fits, is accepted, and
# so is leastSquares on a gradient the driver never takes (`grad(T)`)
d=$WORK/ctl-lsq
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'gradSchemes\s*\{[^}]*\}','gradSchemes { default leastSquares; grad(p) cellLimited leastSquares 1; }',s);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/ctl-lsq.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "grad(p) resolves to \`cellLimited leastSquares 1\`" "$WORK/ctl-lsq.log" && ok "CONTROL gradSchemes 'grad(p) cellLimited leastSquares 1' refused (exit 2)" \
    || bad "CONTROL leastSquares" "exit $rc: $(tail -n 3 "$WORK/ctl-lsq.log" | tr '\n' ' ')"
d=$WORK/arm-lsq-default
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'gradSchemes\s*\{[^}]*\}','gradSchemes { default leastSquares; }',s);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/arm-lsq-default.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-lsq-default.log" \
    && ok "gradSchemes 'default leastSquares' accepted (exit $rc, SUPPORTED)" \
    || bad "leastSquares default" "exit $rc: $(tail -n 3 "$WORK/arm-lsq-default.log" | tr '\n' ' ')"
d=$WORK/arm-lsq-unused
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSchemes';s=open(p).read();s2=re.sub(r'(gradSchemes\s*\{)',r'\1 grad(T) leastSquares;',s,count=1);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/arm-lsq-unused.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-lsq-unused.log" \
    && ok "gradSchemes 'grad(T) leastSquares' (no gradient of the driver's) accepted (exit $rc, SUPPORTED)" \
    || bad "leastSquares unused" "exit $rc: $(tail -n 3 "$WORK/arm-lsq-unused.log" | tr '\n' ' ')"
# a PIMPLE control pimpleFoam does not read is refused by name; the transient arm above (the controls it does read) is this
# control's pair: check refused that arm too while it audited the block without pimpleFoam's own reads of it (lc5, 2026-11-09)
d=$WORK/ctl-pimplekey
rm -rf "$d"
cp -r "$transient" "$d"
python3 -c "import re;p='$d/system/fvSolution';s=open(p).read();s2=re.sub(r'(PIMPLE\s*\{)',r'\1\n    fooControl yes;',s,count=1);assert s2!=s;open(p,'w').write(s2)"
"$BIN" check -case "$d" > "$WORK/ctl-pimplekey.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "PIMPLE/fooControl" "$WORK/ctl-pimplekey.log" && ok "CONTROL an unread PIMPLE control refused (exit 2, names PIMPLE/fooControl)" \
    || bad "CONTROL pimplekey" "exit $rc: $(tail -n 3 "$WORK/ctl-pimplekey.log" | tr '\n' ' ')"
mkdir -p "$WORK/notacase"
"$BIN" check -case "$WORK/notacase" > "$WORK/ctl-notacase.log" 2>&1
rc=$?
[ $rc = 3 ] && ok "CONTROL a directory with no controlDict: exit 3" || bad "CONTROL notacase" "exit $rc"

# a dynamicFvMesh brae does not implement, on the transient case: refused by check, as pimpleFoam's setup refuses it
ctl_dyn="$WORK/ctl-dynmesh"
rm -rf "$ctl_dyn"
cp -r "$transient" "$ctl_dyn"
printf 'FoamFile { version 2.0; format ascii; class dictionary; object dynamicMeshDict; }\ndynamicFvMesh dynamicMultiMotionSolverFvMesh;\n' \
    > "$ctl_dyn/constant/dynamicMeshDict"
"$BIN" check -case "$ctl_dyn" > "$WORK/ctl-dynmesh.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "dynamicMultiMotionSolverFvMesh" "$WORK/ctl-dynmesh.log" \
    && ok "CONTROL dynamicFvMesh dynamicMultiMotionSolverFvMesh refused by check (exit 2), as the solver refuses it" \
    || bad "CONTROL dynmesh" "exit $rc: $(tail -n 3 "$WORK/ctl-dynmesh.log" | tr '\n' ' ')"

# two active MRF zones on the steady case: simpleFoam rotates one and refuses a second, and check says so (occDrivAerRotMesh's
# RANS stage has four)
ctl_mrf="$WORK/ctl-mrf2"
rm -rf "$ctl_mrf"
cp -r "$steady" "$ctl_mrf"
printf 'FoamFile { version 2.0; format ascii; class dictionary; object MRFProperties; }\nMRF_A { cellZone zA; active yes; nonRotatingPatches (); origin (0 0 0); axis (0 0 1); omega 1; }\nMRF_B { cellZone zB; active yes; nonRotatingPatches (); origin (0 0 0); axis (0 0 1); omega 1; }\n' \
    > "$ctl_mrf/constant/MRFProperties"
"$BIN" check -case "$ctl_mrf" > "$WORK/ctl-mrf2.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "2 active zones (MRF_A, MRF_B)" "$WORK/ctl-mrf2.log" \
    && ok "CONTROL two active MRF zones refused by check (exit 2), as simpleFoam refuses them" \
    || bad "CONTROL mrf2" "exit $rc: $(tail -n 3 "$WORK/ctl-mrf2.log" | tr '\n' ' ')"

# simpleFoam's own MRF set-up, which check runs: a zone over the cells of half the outlet, an inletOutlet there, is refused as
# the solver refuses it, and so is a zone with no origin; the zone with the outlet nonRotating and movingWallVelocity walls runs
mrfcase()   # <dir> <nonRotatingPatches> <origin entry> <wall U entry>
{
    rm -rf "$1"
    cp -r "$steady" "$1"
    python3 - "$1" "$2" "$3" "$4" << 'PY6'
import re, sys
d, nonrot, origin, wall = sys.argv[1:5]
t = open(d + '/constant/polyMesh/owner').read()
t = re.sub(r'//[^\n]*', '', t[t.index('}', t.index('FoamFile')) + 1:])
m = re.search(r'(\d+)\s*\(', t)
owner = [int(x) for x in t[m.end():t.index(')', m.end())].split()]
o = re.search(r'outlet\s*\{[^}]*nFaces\s+(\d+);[^}]*startFace\s+(\d+);', open(d + '/constant/polyMesh/boundary').read())
n, s0 = int(o.group(1)), int(o.group(2))
cells = sorted(set(owner[s0:s0 + n // 2]))
open(d + '/constant/polyMesh/cellZones', 'w').write(
    'FoamFile { version 2.0; format ascii; class regIOobject; location "constant/polyMesh"; object cellZones; }\n'
    '1\n(\nrotor\n{\n    type cellZone;\n    cellLabels List<label> %d\n(\n%s\n)\n;\n}\n)\n' % (len(cells), '\n'.join(map(str, cells))))
open(d + '/constant/MRFProperties', 'w').write(
    'FoamFile { version 2.0; format ascii; class dictionary; object MRFProperties; }\n'
    'MRF1 { cellZone rotor; active yes; nonRotatingPatches (%s); %s axis (0 0 1); omega 10; }\n' % (nonrot, origin))
p = d + '/0/U'
s = open(p).read()
s2 = re.sub(r'(outlet\s*\{)[^}]*\}', r'\1 type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }', s)
for w in ('upperWall', 'lowerWall'):
    s2 = re.sub(r'(%s\s*\{)[^}]*\}' % w, r'\1 %s }' % wall, s2)
assert s2 != s
open(p, 'w').write(s2)
PY6
}
mrfcase "$WORK/ctl-mrfio" "" "origin (0.29 0 0);" "type noSlip;"
"$BIN" check -case "$WORK/ctl-mrfio" > "$WORK/ctl-mrfio.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "patch \`outlet\` has [0-9]* face(s) in the zone and U \`inletOutlet\` there" "$WORK/ctl-mrfio.log" \
    && grep -q "^verdict: REFUSED" "$WORK/ctl-mrfio.log" \
    && ok "CONTROL an MRF zone over half an inletOutlet outlet refused by check (exit 2), as simpleFoam refuses it" \
    || bad "CONTROL mrfio" "exit $rc: $(grep -E 'MRF|verdict' "$WORK/ctl-mrfio.log" | tr '\n' ' ')"
mrfcase "$WORK/ctl-mrforigin" "outlet" "" "type noSlip;"
"$BIN" check -case "$WORK/ctl-mrforigin" > "$WORK/ctl-mrforigin.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "zone \`MRF1\` has no \`origin\` of three components" "$WORK/ctl-mrforigin.log" \
    && grep -q "^verdict: REFUSED" "$WORK/ctl-mrforigin.log" \
    && ok "CONTROL an MRF zone with no origin refused by check (exit 2), as simpleFoam refuses it" \
    || bad "CONTROL mrforigin" "exit $rc: $(grep -E 'MRF|verdict' "$WORK/ctl-mrforigin.log" | tr '\n' ' ')"
mrfcase "$WORK/arm-mrf" "outlet" "origin (0.29 0 0);" "type movingWallVelocity; value uniform (0 0 0);"
"$BIN" check -case "$WORK/arm-mrf" > "$WORK/arm-mrf.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-mrf.log" \
    && grep -qE "\[ok +\] MRF +one rotating zone, cellZone rotor: [0-9]+ cells" "$WORK/arm-mrf.log" \
    && ok "the zone with the outlet nonRotating and movingWallVelocity walls accepted (exit $rc, SUPPORTED)" \
    || bad "mrf arm" "exit $rc: $(grep -E 'MRF|verdict' "$WORK/arm-mrf.log" | tr '\n' ' ')"

# fvOptions as the run takes them: an actuationDiskSource on a cellSet with no cellZones file, a steady window that
# covers the run [0, 2000], and a semiImplicitSource window inside it, which simpleFoam switches as OpenFOAM does, are
# accepted; a window simpleFoam does not switch (limitVelocity's) is refused by name
fvocase()   # <dir> <fvOptions entries>
{
    rm -rf "$1"
    cp -r "$steady" "$1"
    rm -f "$1/constant/polyMesh/cellZones"
    printf 'FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n%s\n' "$2" > "$1/constant/fvOptions"
}
fvocase "$WORK/arm-adset" "disk { type actuationDiskSource; selectionMode cellSet; cellSet disk; fields (U); diskDir (1 0 0); Cp 0.386; Ct 0.58; diskArea 0.001; monitorMethod points; monitorCoeffs { points ((0.1 0 0)); } }"
mkdir -p "$WORK/arm-adset/constant/polyMesh/sets"
printf 'FoamFile { version 2.0; format ascii; class cellSet; object disk; }\n3\n(\n100\n101\n102\n)\n' > "$WORK/arm-adset/constant/polyMesh/sets/disk"
"$BIN" check -case "$WORK/arm-adset" > "$WORK/arm-adset.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-adset.log" \
    && grep -qE "\[ok +\] fvOptions +1 source\(s\)" "$WORK/arm-adset.log" \
    && ok "an actuationDiskSource on a cellSet, no cellZones file: accepted (exit $rc, SUPPORTED)" \
    || bad "fvOptions cellSet disk" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/arm-adset.log" | tr '\n' ' ')"
WIN='m { type vectorSemiImplicitSource; selectionMode all; volumeMode specific; sources { U ((1 0 0) 0); } WINDOW }'
fvocase "$WORK/arm-wincover" "${WIN/WINDOW/timeStart 0; duration 1e6;}"
"$BIN" check -case "$WORK/arm-wincover" > "$WORK/arm-wincover.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-wincover.log" \
    && grep -qE "\[ok +\] fvOptions +1 source\(s\)" "$WORK/arm-wincover.log" \
    && ok "a steady source's time window covering the run: accepted (exit $rc, SUPPORTED)" \
    || bad "fvOptions covering window" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/arm-wincover.log" | tr '\n' ' ')"
fvocase "$WORK/arm-winpart" "${WIN/WINDOW/timeStart 1; duration 1;}"
"$BIN" check -case "$WORK/arm-winpart" > "$WORK/arm-winpart.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -q "verdict: SUPPORTED" "$WORK/arm-winpart.log" \
    && grep -qE "\[ok +\] fvOptions +1 source\(s\)" "$WORK/arm-winpart.log" \
    && ok "a steady semiImplicitSource's time window [1, 2]: accepted (exit $rc, SUPPORTED), as simpleFoam switches it" \
    || bad "fvOptions semi window" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/arm-winpart.log" | tr '\n' ' ')"
fvocase "$WORK/ctl-winpart" "lim { type limitVelocity; selectionMode all; max 100; timeStart 1; duration 1; }"
"$BIN" check -case "$WORK/ctl-winpart" > "$WORK/ctl-winpart.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "does not cover this run \[0.000000, 2000.000000\]" "$WORK/ctl-winpart.log" \
    && grep -q "^verdict: REFUSED" "$WORK/ctl-winpart.log" \
    && ok "CONTROL a steady limitVelocity's time window [1, 2] refused by check (exit 2), as simpleFoam refuses it" \
    || bad "CONTROL winpart" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/ctl-winpart.log" | tr '\n' ' ')"

# DarcyForchheimer on rhoSimpleFoam: OpenFOAM's Cd takes the per-cell mu and rho, which only the host mirror applies
dfc="$WORK/arm-rhodf"
rm -rf "$dfc"
cp -r "$SRC/validation/rhoBoxDF" "$dfc"
cp -r "$dfc/0.orig" "$dfc/0"
"$BIN" check -case "$dfc" > "$WORK/arm-rhodf.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "source 'porosity' (explicitPorositySource, DarcyForchheimer): OpenFOAM builds" "$WORK/arm-rhodf.log" \
    && grep -q "^verdict: REFUSED" "$WORK/arm-rhodf.log" \
    && ok "rhoSimpleFoam DarcyForchheimer refused by name on the default driver (exit 2)" \
    || bad "rhoSimpleFoam DarcyForchheimer" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/arm-rhodf.log" | tr '\n' ' ')"
BRAE_RHOSIMPLEFOAM_MIRROR=1 "$BIN" check -case "$dfc" > "$WORK/ctl-rhodf.log" 2>&1
rc=$?
{ [ $rc = 0 ] || [ $rc = 1 ]; } && grep -qE "\[ok +\] fvOptions +1 source\(s\)" "$WORK/ctl-rhodf.log" \
    && ok "CONTROL the same case under BRAE_RHOSIMPLEFOAM_MIRROR=1: fvOptions accepted (exit $rc)" \
    || bad "CONTROL rhoSimpleFoam DarcyForchheimer mirror" "exit $rc: $(grep -E -A2 'fvOptions|verdict' "$WORK/ctl-rhodf.log" | tr '\n' ' ')"

# `select` in fvSolution (solution.C:149-158): each solver installed beside brae refuses it when run directly
sel="$WORK/ctl-select"
rm -rf "$sel"
cp -r "$steady" "$sel"
printf 'select alt;\nalt\n{\n}\n' >> "$sel/system/fvSolution"
for exe in brae_pimpleFoam brae_rhoSimpleFoam brae_interFoam brae_rhoCentralFoam
do
    sib="$(dirname "$BIN")/$exe"
    if [ ! -x "$sib" ]
    then
        bad "CONTROL $exe select" "no $sib beside brae"
        continue
    fi
    "$sib" -case "$sel" > "$WORK/ctl-select-$exe.log" 2>&1
    rc=$?
    [ $rc != 0 ] && grep -q "system/fvSolution has \`select alt\`" "$WORK/ctl-select-$exe.log" \
        && ok "CONTROL $exe run directly refuses \`select\` in fvSolution (exit $rc)" \
        || bad "CONTROL $exe select" "exit $rc: $(tail -n 2 "$WORK/ctl-select-$exe.log" | tr '\n' ' ')"
done

# the multi-GPU mode with no multi-GPU layer installed: refused by name (`brae check -parallel` checks the execution mode the run
# will use, brief #15)
"$BIN" check -case "$steady" -parallel > "$WORK/ctl-parallel.log" 2>&1
rc=$?
[ $rc = 2 ] && grep -q "needs the multi-GPU layer, brae-mgpu" "$WORK/ctl-parallel.log" \
    && ok "CONTROL check -parallel with no brae-mgpu beside brae: refused (exit 2), naming brae-mgpu" \
    || bad "CONTROL check -parallel" "exit $rc: $(grep -E 'mode|verdict' "$WORK/ctl-parallel.log" | tr '\n' ' ')"

# one GPU's memory against the case's cell count (a GPU visible): the steady case fits, a header claiming 200M cells does not
if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1
then
    "$BIN" check -case "$steady" > "$WORK/mem-ok.log" 2>&1
    grep -qE '^  \[ok +\] memory +[0-9]+ cells: ' "$WORK/mem-ok.log" \
        && ok "memory: the steady case's line is ok ($(grep -m1 ' memory ' "$WORK/mem-ok.log" | cut -c22-80)...)" \
        || bad "memory ok" "$(grep -E ' memory |verdict' "$WORK/mem-ok.log" | tr '\n' ' ')"
    big="$WORK/big"
    rm -rf "$big"
    cp -r "$steady" "$big"
    python3 - "$big/constant/polyMesh/owner" << 'PY4'
import re, sys
p = sys.argv[1]
s = open(p, 'rb').read()
t = re.sub(rb'nCells:\s*\d+', b'nCells:200000000', s, count=1)
assert t != s, 'no nCells in the owner header'
open(p, 'wb').write(t)
PY4
    "$BIN" check -case "$big" > "$WORK/mem-big.log" 2>&1
    rc=$?
    [ $rc = 2 ] && grep -qE '^  \[refused\] memory +200000000 cells: .*does not fit on one GPU' "$WORK/mem-big.log" \
        && ok "CONTROL memory: 200M cells in the header refused on one GPU (exit 2)" \
        || bad "CONTROL memory" "exit $rc: $(grep -E ' memory |verdict' "$WORK/mem-big.log" | tr '\n' ' ')"
    # the measured case itself: occDrivAerStaticMesh's 65,334,765 cells ran out of a 95 GiB GH200 in its first step, so on a GPU
    # of 95 GiB or less check must refuse it (lc11 called it "within 20%": the 0.6 GiB outside the pool left out, 5121678)
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
    if [ "${mib:-0}" -le 97900 ]
    then
        python3 - "$big/constant/polyMesh/owner" << 'PY5'
import re, sys
p = sys.argv[1]
s = open(p, 'rb').read()
open(p, 'wb').write(re.sub(rb'nCells:\s*\d+', b'nCells:65334765', s, count=1))
PY5
        "$BIN" check -case "$big" > "$WORK/mem-65.log" 2>&1
        rc=$?
        [ $rc = 2 ] && grep -qE '^  \[refused\] memory +65334765 cells: .*does not fit on one GPU' "$WORK/mem-65.log" \
            && ok "memory: occDrivAerStaticMesh's 65.3M cells refused on this ${mib} MiB GPU, as its first step ran out (exit 2)" \
            || bad "memory 65.3M" "exit $rc: $(grep -E ' memory |verdict' "$WORK/mem-65.log" | tr '\n' ' ')"
    fi
else
    echo "note: no GPU visible: the memory arms are not run"
fi

# ---- command words beside case directories -----------------------------------------------------------------------------------
words=$WORK/words
mkdir -p "$words"
for w in run check solvers capabilities; do
    cp -r "$steady" "$words/$w"
    sed -i 's/^application .*/application fooFoamNamed'"$w"';/' "$words/$w/system/controlDict"
    (cd "$words" && "$BIN" "$w" > "$WORK/word-$w.log" 2>&1)
    if grep -q "fooFoamNamed$w" "$WORK/word-$w.log" && grep -q "is a case directory" "$WORK/word-$w.log"; then
        ok "a case directory called '$w': \`brae $w\` runs that case (and says so)"
    else
        bad "case directory '$w'" "$(head -n 3 "$WORK/word-$w.log" | tr '\n' ' ')"
    fi
done
(cd "$words" && "$BIN" capabilities --json > "$WORK/word-capsjson.log" 2>&1)
grep -q '"capabilities"' "$WORK/word-capsjson.log" && ok "beside a case called 'capabilities', \`brae capabilities --json\` is the command" \
    || bad "capabilities --json beside its case" "$(head -n 2 "$WORK/word-capsjson.log" | tr '\n' ' ')"
(cd "$words" && "$BIN" check -case run > "$WORK/word-checkrun.log" 2>&1)
grep -q "fooFoamNamedrun" "$WORK/word-checkrun.log" && grep -q "^verdict: REFUSED" "$WORK/word-checkrun.log" \
    && ok "\`brae check -case run\` checks the case called run" || bad "check -case run" "$(tail -n 2 "$WORK/word-checkrun.log" | tr '\n' ' ')"
"$BIN" run -case "$words/run" > "$WORK/run-cmd.log" 2>&1
rc1=$?
"$BIN" -case "$words/run" > "$WORK/run-plain.log" 2>&1
rc2=$?
if [ $rc1 = $rc2 ] && [ $rc1 != 0 ] && grep -q "fooFoamNamedrun" "$WORK/run-cmd.log" && grep -q "fooFoamNamedrun" "$WORK/run-plain.log"; then
    ok "\`brae run -case D\` refuses the unknown application as \`brae -case D\` does (exit $rc1)"
else
    bad "run -case" "exit $rc1 vs $rc2"
fi

# ---- check --setup (a GPU) and -parallel -------------------------------------------------------------------------------------
if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then
    "$BIN" check -case "$steady" --setup > "$WORK/setup.log" 2>&1
    rc=$?
    if [ $rc = 0 ] && grep -q "brae check --setup: simpleFoam set the case up completely" "$WORK/setup.log" && ! grep -q "^Time = 1$" "$WORK/setup.log"; then
        ok "check --setup: $(grep 'GPU memory in use' "$WORK/setup.log" | sed 's/.*GPU memory/GPU memory/')"
    else
        bad "check --setup" "exit $rc: $(grep -E 'setup|Time =|rror' "$WORK/setup.log" | head -n 3 | tr '\n' ' ')"
    fi
else
    echo "SKIP: check --setup (no GPU)"
fi
"$BIN" -case "$steady" -parallel > "$WORK/parallel.log" 2>&1
rc=$?
[ $rc != 0 ] && grep -q "brae-mgpu" "$WORK/parallel.log" && ok "-parallel without the multi-GPU layer is refused, naming brae-mgpu" \
    || bad "-parallel" "exit $rc: $(tail -n 2 "$WORK/parallel.log" | tr '\n' ' ')"

echo "== $pass passed, $fail failed"
[ "$fail" = 0 ] && echo PASS || echo FAIL
[ "$fail" = 0 ]
