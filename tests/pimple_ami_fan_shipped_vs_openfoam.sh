#!/usr/bin/env bash
# pimpleFoam/RAS/rotatingFanInRoom AS SHIPPED on pimpleFoam's device driver against OpenFOAM v2412: the case's own solver
# entries, adjustTimeStep and function objects, its first nine steps written each step.
#
# WHAT IT HOLDS. The case names smoothSolver symGaussSeidel for U, k and omega. OpenFOAM's sweep carries the cyclicAMI
# pair: at the top of every sweep the interface's contribution of the current iterate goes to the right-hand side
# (symGaussSeidelSmoother.C:116-132), the stopping rule is smoothSolver.C's. brae ran Jacobi-BiCGStab on any mesh with
# a coupled pair, the case's smoother substituted: after one step omega was 7.3% off OpenFOAM's in the cells along AMI2
# (0.2400 against 0.2237; Arrhenius 6895528), as OpenFOAM's own run with those fields by PBiCGStab is. With the pair
# carried by the sweep (Arrhenius 6896450): U 2.3e-06, k 1.0e-08, omega 2.5e-09 after one step, AMI2's omega 8.7e-10.
#
# CHECKS: each entry on the larger of its own scale and its field's internal one (pimple_ami_coupling_vs_openfoam.sh's
# measure), the AMI patches' own entries included, at the first five writes. At the sixth (t = 0.00238318) brae's omega
# leaves OpenFOAM's by 3.5e-03 in cell 128354 whichever solver U, k and omega take -- the same figure under BiCGStab
# against OpenFOAM's own PBiCGStab run (Arrhenius 6896001, 6896450) -- a second difference, not localised, that this
# gate does not hold.
# THE BOUNDS ARE OPENFOAM'S OWN SPREAD over the same writes, measured as this gate measures, against its run as shipped
# (Arrhenius 6896001): p by PCG with DIC at the case's tolerance and relTol, p and U 8.67e-05, k, omega and nut
# 8.46e-05 (6896001); p by PBiCGStab with diagonal, 3.76e-05 and 2.98e-05, and with DIC, 1.04e-04 and 1.93e-04
# (6896794); one ulp of U in cell 67410, 6.2e-14 and 1.3e-12 (6896001). Each bound is twice the largest.
# OpenFOAM with U, k and omega by PBiCGStab (what brae ran): p and U 3.1e-04, k, omega and nut 1.09e-01.
# RED ON p AND U, NOT LOCALISED: brae's p and U are 2.39e-04 (Arrhenius 6896514), the worst on the desk patch at the
# second write, where every OpenFOAM arm has its largest p spread too. brae's p there is Jacobi-BiCGStab across the
# non-conforming AMI1; OpenFOAM's own PBiCGStab-diagonal arm is 3.76e-05. k, omega and nut pass (3.78e-05).
# LOCALISED to where the p solves stop: with p and pcorr solved tight in both codes (PBiCGStab diagonal, 1e-12, relTol
# 0) and U, k and omega as shipped, brae is 6.1e-10 (p, U) and 1.9e-08 (k, omega, nut) from OpenFOAM over the same
# writes (Arrhenius 6897463); at the case's tolerance its p solves start from OpenFOAM's initial residuals to three
# digits and take 132-268 iterations where OpenFOAM's PBiCGStab-diagonal takes 202-315.
# CONTROL BRAE_CONTROL_INTERFACE_GS_BICGSTAB=1 (BiCGStab on a coupled mesh, as before) must exceed a bound: p and U
# 4.57e-04, k, omega and nut 1.09e-01 (Arrhenius 6896514).
# Labels: slow. Honours OFBASHRC; exits 77 without OpenFOAM, a GPU or the binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_BIN:-$ROOT/build/brae_pimpleFoam}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
CMP="$ROOT/tests/pimple_entry_compare.py"
REPORT=${BRAE_AMIF_REPORT:-}
PU=2.08e-04
KON=3.86e-04
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v nvidia-smi > /dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
TROOT="${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:-}}"
FAN="$TROOT/incompressible/pimpleFoam/RAS/rotatingFanInRoom"
[ -d "$FAN/system" ] || { echo "SKIP: no rotatingFanInRoom tutorial at $FAN"; exit 77; }
command -v pimpleFoam > /dev/null 2>&1 || { echo "SKIP: pimpleFoam not on PATH"; exit 77; }
W=${BRAE_AMIF_KEEP:-$(mktemp -d)}
[ -n "${BRAE_AMIF_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }

# the measure over a comparison file and a set of fields, "<worst> <worst p>": each patch entry on the larger of its own
# scale and its field's internal one, the AMI patches' own entries included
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

# ---- rotatingFanInRoom, meshed serially as Allrun.pre does, then run as shipped to 0.005 (nine steps), a write a step
mkdir -p "$W/F/constant/triSurface"
cp -r "$FAN/0.orig" "$FAN/constant" "$FAN/system" "$W/F/"
cp -r "$TROOT/resources/geometry/rotatingFanInRoom/." "$W/F/constant/triSurface/"
( cd "$W/F" && surfaceFeatureExtract > log.sfe 2>&1 && blockMesh > log.blockMesh 2>&1 && snappyHexMesh -overwrite > log.snappy 2>&1 \
    && rm -rf 0 && renumberMesh -overwrite > log.renumber 2>&1 && createPatch -overwrite > log.createPatch 2>&1 \
    && cp -r 0.orig 0 && rm -rf 0.orig ) || { echo "FAIL: meshing rotatingFanInRoom"; tail -3 "$W/F"/log.*; exit 1; }
sed -n '/^    AMI1$/,/^    }$/p' "$W/F/constant/polyMesh/boundary" | grep -q 'transform *noOrdering;' \
    || { echo "FAIL: rotatingFanInRoom's AMI1 is not 'transform noOrdering' -- the premise moved"; exit 1; }
python3 - "$W/F/system/fvSolution" <<'EOF' || { echo "FAIL: U, k and omega are not by smoothSolver symGaussSeidel -- the premise moved"; exit 1; }
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r'"\(U\|k\|omega\)"\s*\{([^}]*)\}', s)
sys.exit(0 if m and re.search(r'solver\s+smoothSolver;', m.group(1)) and re.search(r'smoother\s+symGaussSeidel;', m.group(1)) else 1)
EOF
python3 - "$W/F/system/controlDict" <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
for key, v in (('endTime', '0.005'), ('writeControl', 'timeStep'), ('writeInterval', '1'), ('writeFormat', 'ascii'),
               ('writePrecision', '17')):
    s, k = re.subn(r'(?m)^%s\s[^;]*;' % key, key.ljust(15) + ' ' + v + ';', s)
    assert k == 1, key
open(p, 'w').write(s)
EOF

ofrun() { ( cd "$1" && nice -n 10 pimpleFoam > log 2>&1 ); }
brrun() { local d=$1; shift; ( cd "$d" && env "$@" "$BIN" -case . > log 2>&1 ); }
groups() { echo "p,U:$PU k,omega,nut:$KON"; }
fields() { groups | tr ' ' '\n' | cut -d: -f1 | tr ',' ' ' | paste -sd' '; }
# the first five writes (header)
times() { ( cd "$1" && ls -d [0-9]* | grep -E '^[0-9.e+-]+$' | grep -v '^0$' | sort -g | head -5 | paste -sd, ); }

cp -r "$W/F" "$W/F-of"
cp -r "$W/F" "$W/F-br"
ofrun "$W/F-of" || { echo "FAIL: OpenFOAM"; tail -5 "$W/F-of/log"; exit 1; }
[ "$(times "$W/F-of" | tr ',' '\n' | wc -l)" = 5 ] || { echo "FAIL: OpenFOAM wrote fewer than five steps"; exit 1; }
if brrun "$W/F-br"
then
    T=$(times "$W/F-of")
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/F-of" "$W/F-br" "$T" $(fields) > "$W/F.cmp"
    sed 's/^/      /' "$W/F.cmp" | grep MAX
    for g in $(groups); do
        f=${g%%:*}; b=${g##*:}
        # shellcheck disable=SC2046
        read -r m mp < <(worst "$W/F.cmp" $(echo "$f" | tr ',' ' '))
        if [ -n "$REPORT" ]; then
            say "every entry of $f at $T, worst $m (report only)" INFO
        else
            python3 -c "import sys; sys.exit(0 if float('$m') <= float('$b') else 1)" \
                && say "every entry of $f at $T within $b (worst $m)" PASS \
                || say "every entry of $f at $T within $b (worst $m)" FAIL
        fi
    done
else
    say "brae runs the case as shipped" FAIL
    grep -v NOTICE "$W/F-br/log" | tail -3 | sed 's/^/      /'
fi

# CONTROL: BiCGStab on a coupled mesh, as before, must exceed a bound
rm -rf "$W/F-ctl"
cp -r "$W/F" "$W/F-ctl"
if brrun "$W/F-ctl" BRAE_CONTROL_INTERFACE_GS_BICGSTAB=1
then
    # shellcheck disable=SC2046
    python3 "$CMP" "$W/F-of" "$W/F-ctl" "$(times "$W/F-of")" $(fields) > "$W/F-ctl.cmp"
    over=""
    for g in $(groups); do
        f=${g%%:*}; b=${g##*:}
        # shellcheck disable=SC2046
        read -r m mp < <(worst "$W/F-ctl.cmp" $(echo "$f" | tr ',' ' '))
        python3 -c "import sys; sys.exit(0 if float('$m') <= float('$b') else 1)" || over="$over $f $m"
    done
    [ -n "$over" ] \
        && say "control INTERFACE_GS_BICGSTAB goes red ($over )" PASS \
        || say "control INTERFACE_GS_BICGSTAB goes red (every group within its bound)" FAIL
else
    say "control INTERFACE_GS_BICGSTAB: brae ran" FAIL
fi

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
