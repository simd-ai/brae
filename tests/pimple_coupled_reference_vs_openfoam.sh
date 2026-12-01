#!/usr/bin/env bash
# The pressure reference of a closed domain with a cyclic or cyclicAMI pair, on pimpleFoam's device driver, against OpenFOAM
# v2412.
#
# WHAT IT HOLDS. A pressure system with no fixed-value patch is singular, and pEqn.setReference(pRefCell, pRefValue) adds
# diag()[ref] to the reference cell's diagonal and diag()[ref]*pRefValue to its source (fvMatrixSolve.C); diag() is the internal
# faces' sum, the boundary and interface coefficients being added only at the solve. pcorr's is setReference(0, 0)
# (CorrectPhi.C:106). With a cyclic or AMI pair brae instead shifted every diagonal by -1e-10 mean|diag|, which left the level
# free: on mixerVesselAMI2D its p at the reference cell went -26, -6875, -20564 over three steps where OpenFOAM's stays -1e-05
# (Arrhenius 5960846). Now the reference is OpenFOAM's, the increment taken from the internal faces' diagonal.
#
# THE ARMS, every solve tight:
#   C1  pimpleFoam/LES/periodicPlaneChannel (cyclic both ways, walls, WALE, meanVelocityForce, pRefCell 1001), meshed as
#       shipped, three steps at its deltaT 0.2. STAGED: ddtSchemes Euler, because the shipped backward with ddtCorr across a
#       cyclic pair is refused by name (brae does not carry the pair's flux two levels back).
#   A1  pimpleFoam/laminar/mixerVesselAMI2D (rotating rotor, cyclicAMI, closed vessel, pRefCell 0), its first step at deltaT
#       1e-3. ONLY the first step: from the second, brae applied ddtCorr across the plain cyclicAMI, which OpenFOAM does not
#       (U 6e-03 at step 2 with the reference right or wrong); that is held by tests/pimple_ami_coupling_vs_openfoam.sh.
#
# CHECKS: each entry of p (its level included), U and nut on the larger of its own scale and its field's internal one (a patch
# whose own values are round-off -- mixerVesselAMI2D's static `stator`, a movingWallVelocity at 1.7e-14 in OpenFOAM and 0 in
# brae -- reads 1.0 on its own scale; 5e-14 on U's), rel <= BOUND, but for the cyclicAMI patches' own entries: brae writes those as its input template gives them (`uniform 0`)
# where OpenFOAM writes the evaluated values, a writer gap of its own (open). CONTROL, which must exceed it on p: BRAE_CONTROL_REFERENCE_DIAGONAL_SHIFT=1 (the shift, as before), on both
# arms. MEASURED (Arrhenius 5960906, 5960972): C1 p 8.5e-05, U 9.6e-06, nut 3.3e-05, p at cell 1001 1e-16 against OpenFOAM's
# 1e-13; A1 p 1.6e-06, U 3.5e-06. The controls: C1 p 1.7e-01, A1 p 4.1. BOUND is one decade over the worst.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
BOUND=${BRAE_CREF_BOUND:-1e-3}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
command -v m4 > /dev/null 2>&1 || { echo "SKIP: no m4 (mixerVesselAMI2D's blockMeshDict is an m4 template)"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
PC="$TROOT/incompressible/pimpleFoam/LES/periodicPlaneChannel"
MX="$TROOT/incompressible/pimpleFoam/laminar/mixerVesselAMI2D/mixerVesselAMI2D"
[ -d "$PC/system" ] || { echo "SKIP: no pimpleFoam/LES/periodicPlaneChannel tutorial at $PC"; exit 77; }
[ -d "$MX/system" ] || { echo "SKIP: no pimpleFoam/laminar/mixerVesselAMI2D tutorial at $MX"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_CREF_KEEP:-$(mktemp -d)}
[ -n "${BRAE_CREF_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# controlDict: fixed deltaT, <n> steps written at full precision, no function objects; fvSolution: every solve tight
tighten()   # <case> <steps>
{
    python3 - "$1" "$2" <<'EOF'
import re, sys
c, n = sys.argv[1], int(sys.argv[2])
p = c + '/system/controlDict'
s = open(p).read()
dt = re.search(r'(?m)^deltaT\s+([^;]+);', s).group(1)
if '\nfunctions' in s:
    i = s.index('\nfunctions')
    j = s.index('{', i)
    d = 0
    for k in range(j, len(s)):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0:
            break
    s = s[:i] + s[k + 1:]
for key, v in (('startFrom', 'startTime'), ('startTime', '0'), ('endTime', '%.10g' % (n * float(dt))), ('writeControl', 'timeStep'),
               ('writeInterval', '1'), ('writeFormat', 'ascii'), ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
s, k = re.subn(r'(?m)^adjustTimeStep\s[^;]*;', 'adjustTimeStep  no;', s)
if k == 0:
    s += '\nadjustTimeStep  no;\n'
open(p, 'w').write(s)
f = c + '/system/fvSolution'
t = open(f).read()
i = t.index('solvers')
j = t.index('PIMPLE')
blk = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', t[i:j])
blk = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', blk)
blk = re.sub(r'(\bsolver\s+[^;]+;)', r'\g<1>\n        maxIter         5000;', blk)
open(f, 'w').write(t[:i] + blk + t[j:])
EOF
}

# ---- C1: periodicPlaneChannel, Euler (header)
mkdir -p "$W/C1"
cp -r "$PC/0.orig" "$PC/constant" "$PC/system" "$W/C1/"
( cd "$W/C1" && blockMesh > log.blockMesh 2>&1 && cp -r 0.orig 0 && rm -rf 0.orig ) \
    || { echo "FAIL: meshing periodicPlaneChannel"; tail -3 "$W/C1/log.blockMesh"; exit 1; }
grep -Eq 'pRefCell\s+1001;' "$W/C1/system/fvSolution" || { echo "FAIL: periodicPlaneChannel's pRefCell moved -- the premise moved"; exit 1; }
tighten "$W/C1" 3
python3 - "$W/C1/system/fvSchemes" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s, n = re.subn(r'(ddtSchemes\s*\{\s*default\s+)backward;', r'\1Euler;', s)
assert n == 1
open(p, 'w').write(s)
EOF
[ $? = 0 ] || { echo "FAIL: staging C1 (ddtSchemes)"; exit 1; }

# ---- A1: mixerVesselAMI2D, the first step (header)
mkdir -p "$W/A1"
cp -r "$MX/0.orig" "$MX/constant" "$MX/system" "$W/A1/"
( cd "$W/A1" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing mixerVesselAMI2D"; tail -3 "$W/A1"/log.*; exit 1; }
grep -Eq 'pRefCell\s+0;' "$W/A1/system/fvSolution" || { echo "FAIL: mixerVesselAMI2D's pRefCell moved -- the premise moved"; exit 1; }
tighten "$W/A1" 1

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
fields() { case $1 in C1) echo "p U nut";; *) echo "p U";; esac; }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd, ); }

# the gate's measure over a comparison file, "<all> <p>": each patch entry on the larger of its own scale and its field's
# internal one (header); the AMI patches' entries left out (brae writes the template's value there; header)
worst()
{
    python3 - "$1" <<'EOF'
import sys
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
pw = 0.0
for r in rows:
    if r[2].startswith('AMI'):
        continue
    d = float(r[r.index('max|a-b|') + 1])
    sc = float(r[r.index('max|ref|') + 1])
    if r[2] != 'internal':
        sc = max(sc, internal.get((r[0], r[1]), 0.0))
    rel = d / sc if sc > 0 else (0.0 if d == 0 else float('inf'))
    worst = max(worst, rel)
    if r[1] == 'p':
        pw = max(pw, rel)
print('%.3e %.3e' % (worst, pw))
EOF
}

for a in C1 A1; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $(fields $a) > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    read -r m mp < <(worst "$W/$a.cmp")
    if [ "$BOUND" = report ]; then
        say "$a: worst entry at $T, rel $m (p $mp) (report only)" INFO
    else
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$BOUND') else 1)" \
            && say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" PASS \
            || say "$a: every entry of $(fields $a | tr ' ' ',') at $T within $BOUND (worst $m)" FAIL
    fi
done

for a in C1 A1; do
    rm -rf "$W/$a-shift"
    cp -r "$W/$a" "$W/$a-shift"
    brrun "$W/$a-shift" "BRAE_CONTROL_REFERENCE_DIAGONAL_SHIFT=1" || { say "control REFERENCE_DIAGONAL_SHIFT on $a: brae ran" FAIL; continue; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-shift" "$(times "$W/$a-of")" $(fields $a) > "$W/$a-shift.cmp"
    read -r r rp < <(worst "$W/$a-shift.cmp")
    python3 -c "import sys; sys.exit(0 if '$rp' and float('$rp') > float('${BOUND/report/1e-3}') else 1)" \
        && say "control REFERENCE_DIAGONAL_SHIFT: $a's p goes red (rel $rp)" PASS \
        || say "control REFERENCE_DIAGONAL_SHIFT: $a's p goes red (rel ${rp:-none})" FAIL
done

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
