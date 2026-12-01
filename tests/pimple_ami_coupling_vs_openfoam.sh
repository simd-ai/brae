#!/usr/bin/env bash
# A plain cyclicAMI on pimpleFoam's device driver, coupled as OpenFOAM couples it, against OpenFOAM v2412.
#
# WHAT IT HOLDS. Five things OpenFOAM does at a cyclicAMI that brae did not:
#   - an untransformed pair is colocated: cyclicAMIPolyPatch takes a separation only under `transform translational` (its
#     separationVector), and every other transform but rotational -- noOrdering, unknown -- is "Assuming cyclic AMI pairs are
#     colocated" (cyclicAMIPolyPatch.C:240-275). brae shifted the target by the difference of the two patches' mean face
#     centres, which on rotatingFanInRoom's two differently faceted cylinders is (-8.5e-06, 5.3e-06, 1.37e-03): every face
#     within 5% of the cylinder's top and bottom edges took overlaps across the edge (coverage 0.934..1.151 against OpenFOAM's
#     0.9998..1.0256);
#   - no ddtCorr across a plain cyclicAMI: fvcDdtPhiCoeff zeroes the coupling coefficient on isA<cyclicAMIFvPatch>
#     (ddtScheme.C:175-184); a cyclicACMI, which is not one, keeps it. brae applied it on every interface face;
#   - OpenFOAM's weights: an untransformed pair takes cpu::ami::faceAreaWeight, the transcribed faceAreaWeightAMI, in place of
#     ami_interface.cuh's projected-polygon overlap, which was off OpenFOAM's AMIWeights by up to 3.0e-02 on rotatingFanInRoom
#     (the port: 6e-08, OpenFOAM's Float32);
#   - kOmegaSST's CDkOmega takes grad(k) and grad(omega) across the pair (fvc::grad interpolates a coupled face from both sides'
#     cells). brae's two gradients stopped at it, so beside the AMI a uniform field read a gradient of order value/h, F1 fell
#     to ~0 and omega took a source: 0.165 after one step where OpenFOAM's is 0.100;
#   - the patch's written `value` is its evaluated one (cyclicAMIFvPatchField::write, the last coupledFvPatchField::evaluate:
#     w*psi_own + (1 - w)*the AMI-interpolated neighbour). brae wrote the input template, `uniform 0`, where OpenFOAM's omega
#     on rotatingFanInRoom's AMI1 reaches 27.6.
#
# THE ARMS, every solve tight, three steps at each case's own deltaT, fixed:
#   M1  pimpleFoam/laminar/mixerVesselAMI2D (rotating rotor, matching AMI faces), as shipped
#   F1  pimpleFoam/RAS/rotatingFanInRoom (rotating fan in a cylinder AMI, kOmegaSST, fixedFluxPressure walls), meshed as its
#       Allrun.pre does (serially); its `relVelocity` function object removed from both codes (a field neither compares)
#   F2  F1's mesh laminar on a static mesh (staticFvMesh): the coupling with nothing else in the way
#
# CHECKS: each entry on the larger of its own scale and its field's internal one, rel <= the bound of its field's group, the
# cyclicAMI patches' own entries included. Each bound is about one
# decade over the worst measured: M1 p, U 1e-4; F1 p, U 3e-5 and k, omega, nut 2e-4; F2 p, U 1e-5.
# CONTROLS, each of which must exceed a bound of its arm: BRAE_CONTROL_AMI_DDTCORR_APPLIED=1 on M1 and F2 (ddtCorr on every
# interface face, as before), BRAE_CONTROL_AMI_INFERRED_SEPARATION=1 on F1 (the centroid shift, as before),
# BRAE_CONTROL_AMI_PROJECTED_WEIGHTS=1 on F1 and F2 (the projected-polygon weights, as before), BRAE_CONTROL_SST_CD_UNCOUPLED=1
# on F1 (CDkOmega's gradients without the pair, as before), BRAE_CONTROL_AMI_TEMPLATE_VALUES=1 on M1 (the template written, as
# before: U 2.0e-01, p 5.4e-01 on the AMI patches, Arrhenius 5974706).
# MEASURED (Arrhenius 5969958, with the weights opt-in): M1 U 8.4e-06, p 6.5e-06; F1 U 3.0e-06, p 2.6e-06, nut 1.4e-04, omega
# 1.7e-03; F2 U 1.3e-06, p 6.2e-07. With the projected weights: F1 U 1.0e-04, F2 U 6.3e-04 (also 5969958). Develop 28b7e6db
# (both earlier defects): M1 2.2e-01 (p), F1 2.5e-01 (nut) (5969609). With CDkOmega across the pair (Arrhenius 5970966): F1 nut
# 2.1e-05, omega 9.8e-06, k 5.2e-08; without (the control), omega 1.7e-03, nut 6.0e-04.
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, m4, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_AMIC_REPORT:-}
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
MX="$TROOT/incompressible/pimpleFoam/laminar/mixerVesselAMI2D/mixerVesselAMI2D"
FAN="$TROOT/incompressible/pimpleFoam/RAS/rotatingFanInRoom"
[ -d "$MX/system" ] || { echo "SKIP: no mixerVesselAMI2D tutorial at $MX"; exit 77; }
[ -d "$FAN/system" ] || { echo "SKIP: no rotatingFanInRoom tutorial at $FAN"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_AMIC_KEEP:-$(mktemp -d)}
[ -n "${BRAE_AMIC_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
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

# the gate's measure over a comparison file and a set of fields, "<worst> <worst p>": each patch entry on the larger of its own
# scale and its field's internal one (header), the AMI patches' own entries included
worst()
{
    python3 - "$@" <<'EOF'
import sys
want = set(sys.argv[2:])
lines = [l for l in open(sys.argv[1]) if l.strip() and not l.startswith('MAX')]
rows = [l.split() for l in lines if ' rel ' in l]
internal = {(r[0], r[1]): float(r[r.index('max|ref|') + 1]) for r in rows if r[2] == 'internal'}
# a missing file, an entry written on one side only, sizes that differ: no rel, and never a pass
worst = float('inf') if len(rows) != len(lines) or not rows else 0.0
pw = 0.0
for r in rows:
    if r[1] not in want:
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

# ---- M1: mixerVesselAMI2D as shipped
mkdir -p "$W/M1"
cp -r "$MX/0.orig" "$MX/constant" "$MX/system" "$W/M1/"
( cd "$W/M1" && m4 system/blockMeshDict.m4 > system/blockMeshDict && blockMesh > log.blockMesh 2>&1 && topoSet > log.topoSet 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing mixerVesselAMI2D"; tail -3 "$W/M1"/log.*; exit 1; }
tighten "$W/M1" 3

# ---- F1: rotatingFanInRoom, meshed serially as Allrun.pre does
mkdir -p "$W/F1/constant/triSurface"
cp -r "$FAN/0.orig" "$FAN/constant" "$FAN/system" "$W/F1/"
cp -r "$TROOT/resources/geometry/rotatingFanInRoom/." "$W/F1/constant/triSurface/"
( cd "$W/F1" && surfaceFeatureExtract > log.sfe 2>&1 && blockMesh > log.blockMesh 2>&1 && snappyHexMesh -overwrite > log.snappy 2>&1 \
    && rm -rf 0 && renumberMesh -overwrite > log.renumber 2>&1 && createPatch -overwrite > log.createPatch 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing rotatingFanInRoom"; tail -3 "$W/F1"/log.*; exit 1; }
sed -n '/^    AMI1$/,/^    }$/p' "$W/F1/constant/polyMesh/boundary" | grep -q 'transform *noOrdering;' \
    || { echo "FAIL: rotatingFanInRoom's AMI1 is not 'transform noOrdering' -- the premise moved"; exit 1; }
tighten "$W/F1" 3

# ---- F2: F1's staged case, laminar on a static mesh
cp -r "$W/F1" "$W/F2"
python3 - "$W/F2" <<'EOF'
import re, sys
c = sys.argv[1]
p = c + '/constant/dynamicMeshDict'
s, n = re.subn(r'(?m)^dynamicFvMesh\s+[^;]+;', 'dynamicFvMesh   staticFvMesh;', open(p).read())
assert n == 1
open(p, 'w').write(s)
p = c + '/constant/turbulenceProperties'
s, n = re.subn(r'(?m)^simulationType\s+[^;]+;', 'simulationType  laminar;', open(p).read())
assert n == 1
open(p, 'w').write(s)
EOF

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
groups() { case $1 in M1) echo "p,U:1e-4";; F1) echo "p,U:3e-5 k,omega,nut:2e-4";; F2) echo "p,U:1e-5";; esac; }
fields() { groups "$1" | tr ' ' '\n' | cut -d: -f1 | tr ',' ' ' | paste -sd' '; }
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | paste -sd, ); }
# exceeds <cmp> <arm>: prints each group over its bound as "<fields> <rel>"; nothing when every group is within
exceeds()
{
    local g f b m mp
    for g in $(groups "$2"); do
        f=${g%%:*}; b=${g##*:}
        # shellcheck disable=SC2046
        read -r m mp < <(worst "$1" $(echo "$f" | tr ',' ' '))
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$b') else 1)" || echo "$f $m"
    done
}

for a in M1 F1 F2; do
    cp -r "$W/$a" "$W/$a-of"
    cp -r "$W/$a" "$W/$a-br"
    ofrun "$W/$a-of" || { echo "FAIL: OpenFOAM $a"; tail -5 "$W/$a-of/log"; exit 1; }
    brrun "$W/$a-br" || { say "$a: brae runs" FAIL; grep -v NOTICE "$W/$a-br/log" | tail -3 | sed 's/^/      /'; continue; }
    T=$(times "$W/$a-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$a-of" "$W/$a-br" "$T" $(fields $a) > "$W/$a.cmp"
    sed 's/^/      /' "$W/$a.cmp"
    for g in $(groups $a); do
        f=${g%%:*}; b=${g##*:}
        # shellcheck disable=SC2046
        read -r m mp < <(worst "$W/$a.cmp" $(echo "$f" | tr ',' ' '))
        if [ -n "$REPORT" ]; then
            say "$a: worst entry of $f at $T, rel $m (report only)" INFO
        else
            python3 -c "import sys; sys.exit(0 if float('$m') <= float('$b') else 1)" \
                && say "$a: every entry of $f at $T within $b (worst $m)" PASS \
                || say "$a: every entry of $f at $T within $b (worst $m)" FAIL
        fi
    done
done

control()   # <name> <arm>
{
    local name=$1 arm=$2
    rm -rf "$W/$arm-$name"
    cp -r "$W/$arm" "$W/$arm-$name"
    brrun "$W/$arm-$name" "BRAE_CONTROL_$name=1" || { say "control $name on $arm: brae ran" FAIL; return; }
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/$arm-of" "$W/$arm-$name" "$(times "$W/$arm-of")" $(fields $arm) > "$W/$arm-$name.cmp"
    local over
    over=$(exceeds "$W/$arm-$name.cmp" "$arm" | paste -sd';')
    [ -n "$over" ] \
        && say "control $name: $arm goes red ($over)" PASS \
        || say "control $name: $arm goes red (every group within its bound)" FAIL
}
control AMI_DDTCORR_APPLIED M1
control AMI_DDTCORR_APPLIED F2
control AMI_INFERRED_SEPARATION F1
control AMI_PROJECTED_WEIGHTS F1
control AMI_PROJECTED_WEIGHTS F2
control SST_CD_UNCOUPLED F1
control AMI_TEMPLATE_VALUES M1

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
