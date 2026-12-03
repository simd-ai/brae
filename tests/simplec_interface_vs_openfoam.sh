#!/usr/bin/env bash
# SIMPLEC (`consistent true`) across a COUPLED interface, on OpenFOAM's own basic/simpleFoam/implicitAMI
# tutorial, against real OpenFOAM.
#
# WHAT WAS WRONG. SIMPLEC replaces rAU with rAtU = 1/(1/rAU - H1) and adds a matching flux term
# (simpleFoam/pEqn.H):
#     rAtU     = 1.0/(1.0/rAU - UEqn.H1());
#     phiHbyA += fvc::interpolate(rAtU() - rAU)*fvc::snGrad(p)*mesh.magSf();
#     HbyA    -= (rAU - rAtU())*fvc::grad(p);
# Both of the first two reach a coupled patch in OpenFOAM and neither did in brae:
#
#   1. fvMatrix::H1() sums boundaryCoeffs over EVERY coupled patch. brae's row sum took the cyclic
#      interface and stopped there, so on a mesh coupled only by a cyclicAMI it was the internal faces
#      alone and rAtU came out too large at every interface cell.
#   2. The flux term is a surfaceScalarField whose coupled boundary values are evaluated like any other
#      patch's. brae built it with deviceMatrixFluxInternal (internal faces) and deviceMatrixFluxBoundary
#      (NON-coupled patches) -- a cyclic or cyclicAMI face is in neither list, so the interface flux never
#      received it at all.
#
# They are two halves of one consistency relation and neither is right alone: with only the first, the
# converged U on this case got WORSE (8.253e-02 -> 9.282e-02); with both, 1.692e-02.
#
# WHY IT SURVIVED. No case in validation/ combined SIMPLEC with a coupled interface -- every cyclic and
# AMI case there runs plain SIMPLE, and every SIMPLEC case is uncoupled. The whole path was unreachable.
#
# THE SHARP TEST is check 3, and it needs no converged comparison at all: seed brae with OpenFOAM's own
# converged U, p and phi and assemble ONE iteration. At OpenFOAM's steady state the true divergence is
# zero, so brae's continuity error there is a direct read of how inconsistent its pressure equation is --
# 0.128 before, 1.7e-03 after, while the momentum residual was 2.8e-07 the whole time and said so.
#
# Seeding phi matters and is not a detail: without it brae recomputes the flux from U and the comparison
# measures that instead. The first run of this investigation reported a bogus interface-coefficient
# mismatch for exactly that reason -- with phi seeded, brae's interface off-diagonal matches OpenFOAM's
# boundaryCoeffs to every digit.
# `useImplicit` IS STAGED OFF in both codes: implicitAMI's 0/p sets `useImplicit true` on its cyclicAMI patches, which OpenFOAM
# assembles implicitly and brae refuses by name (frozen_bc_guard.cuh, refuseUseImplicit); with the entry, OpenFOAM's iteration
# differs from brae's by ~1e-2 on that case (Arrhenius 6099438), which this gate's bounds had been absorbing.
set -u
SRC="${1:?implicitAMI case dir}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BRAE" ]                 || { echo "SKIP: no brae binary at $BRAE"; exit 77; }
[ -f "$OFBASHRC" ]             || { echo "SKIP: real OpenFOAM not available"; exit 77; }
SRC="$(cd "$SRC" && pwd)"
grep -q 'cyclicAMI' "$SRC/constant/polyMesh/boundary" \
    || { echo "FAIL: $SRC has no coupled interface -- this gate would test nothing"; exit 1; }
grep -qE 'consistent\s+(true|yes|on)' "$SRC/system/fvSolution" \
    || { echo "FAIL: $SRC does not ask for SIMPLEC, so nothing below exercises it"; exit 1; }

W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
command -v simpleFoam > /dev/null 2>&1 || { echo "SKIP: simpleFoam not on PATH"; exit 77; }

# <dir> <on|off>. div(phi,U) is forced to upwind in every run: the interface's div-scheme weight is a
# SEPARATE concern with its own gate (coupledinterfacescheme_vs_openfoam), and leaving the case's
# `Gauss linear` in would mix the two.
mkcase()   # <dir> <on|off> [iterations: a fixed count, every solve tight; default the 20000 to a steady state]
{
    cp -r "$SRC" "$1"
    rm -rf "$1"/[1-9]* "$1"/0.[0-9]* "$1"/log.* "$1"/postProcessing
    sed -i '/useImplicit/d' "$1"/0/*
    python3 - "$1" "$2" "${3:-}" <<'PY'
import re, sys
d, simplec, iters = sys.argv[1], sys.argv[2], sys.argv[3]
p = d + '/system/fvSchemes'; s = open(p).read()
s = re.sub(r'div\(phi,U\)\s+[^;]+;', 'div(phi,U)      bounded Gauss upwind;', s)
open(p, 'w').write(s)
p = d + '/system/fvSolution'; s = open(p).read()
s = re.sub(r'consistent\s+\w+;', 'consistent      %s;' % ('true' if simplec == 'on' else 'false'), s)
if iters:
    s = re.sub(r'(\btolerance\s+)[^;]+;', r'\g<1>1e-12;', s)
    s = re.sub(r'(\brelTol\s+)[^;]+;', r'\g<1>0;', s)
open(p, 'w').write(s)
c = d + '/system/controlDict'; s = open(c).read()
n = iters if iters else '20000'
s = re.sub(r'^endTime .*',        'endTime         %s;' % n, s, flags=re.M)
s = re.sub(r'^writeInterval .*',  'writeInterval   %s;' % n, s, flags=re.M)
s = re.sub(r'^writeFormat .*',    'writeFormat     ascii;', s, flags=re.M)
s = re.sub(r'^writePrecision .*', 'writePrecision  15;', s, flags=re.M)
open(c, 'w').write(s)
PY
}

for s in on off; do
    for it in "" 20; do
        mkcase "$W/of_$s$it" "$s" "$it"
        ( cd "$W/of_$s$it" && timeout 1800 simpleFoam > log.of 2>&1 ) \
            || { echo "FAIL: OpenFOAM did not run with SIMPLEC $s $it"; tail -5 "$W/of_$s$it/log.of"; exit 1; }
        mkcase "$W/brae_$s$it" "$s" "$it"
        ( cd "$W/brae_$s$it" && "$BRAE" . > run.log 2>&1 ) \
            || { echo "FAIL: brae refused or crashed with SIMPLEC $s $it"; tail -15 "$W/brae_$s$it/run.log"; exit 1; }
    done
done

# CHECK 3's case: brae seeded with OpenFOAM's converged state, ONE iteration, SIMPLEC on.
mkcase "$W/seed" "on"
cp "$W"/of_on/20000/U "$W"/of_on/20000/p "$W"/of_on/20000/phi "$W/seed/0/"
python3 - "$W/seed" <<'PY'
import re, sys
c = sys.argv[1] + '/system/controlDict'; s = open(c).read()
s = re.sub(r'^endTime .*',       'endTime         1;', s, flags=re.M)
s = re.sub(r'^writeInterval .*', 'writeInterval   1;', s, flags=re.M)
open(c, 'w').write(s)
PY
( cd "$W/seed" && "$BRAE" . > run.log 2>&1 ) \
    || { echo "FAIL: brae crashed on the seeded state"; tail -15 "$W/seed/run.log"; exit 1; }

rc=0
python3 - "$W" <<'PY'
import os, re, sys
import numpy as np
W = sys.argv[1]

def lastTime(d):
    ts = [x for x in os.listdir(d) if re.fullmatch(r'[0-9]+(\.[0-9]+)?', x) and x != '0']
    return None if not ts else max(ts, key=float)

def read(d, f):
    b = open(os.path.join(d, f), 'rb').read()
    m = re.search(rb'internalField\s+nonuniform\s+List<(scalar|vector)>\s*\n(\d+)\s*\n\(', b)
    if not m:
        m2 = re.search(rb'internalField\s+uniform\s+([^;]+);', b)
        return None if not m2 else np.array([[float(x) for x in re.findall(rb'[-+0-9.eE]+', m2.group(1))]])
    typ = m.group(1).decode(); n = int(m.group(2)); start = m.end()
    nc = 3 if typ == 'vector' else 1
    txt = b[start:].decode('latin-1')
    vals = re.findall(r'[-+0-9.eE]+', txt.split(')\n;')[0] if ')\n;' in txt else txt)
    return np.array([float(x) for x in vals[:n*nc]]).reshape(n, nc)

def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))

dirs = {}
for k in ('of_on', 'of_off', 'brae_on', 'brae_off', 'of_on20', 'of_off20', 'brae_on20', 'brae_off20'):
    t = lastTime(os.path.join(W, k))
    if t is None:
        print("  FAIL: %s wrote no result" % k); sys.exit(1)
    dirs[k] = os.path.join(W, k, t)

rc = 0
# 1. SIMPLEC ON -- the path that was broken. Bounds a decade above the measured (Arrhenius 6100341, useImplicit off in both
#    codes): U 2.4e-06, p 6.6e-08; the pre-fix run sat at U 8.253e-02. Check 2: U 1.1e-07, p 4.6e-08. Check 3: momentum
#    1.9e-07, pressure 8.6e-08, continuity 7.1e-05. With p's useImplicit left on in OpenFOAM, U was 1.7e-02 here.
print("  1. brae vs OpenFOAM, SIMPLEC on")
for f, bnd in (('U', 3e-05), ('p', 7e-07)):
    e = rel(read(dirs['brae_on'], f), read(dirs['of_on'], f))
    ok = e < bnd
    print("     %-8s L2 rel %.3e   %s" % (f, e, "ok" if ok else "FAIL (> %.0e)" % bnd))
    if not ok: rc = 1
# 2. SIMPLEC OFF -- untouched by this work and already agreed. Keeps a regression in the shared SIMPLE
#    path from being read as a SIMPLEC result.
print("  2. brae vs OpenFOAM, SIMPLEC off (the path that was never broken)")
for f, bnd in (('U', 2e-06), ('p', 5e-07)):
    e = rel(read(dirs['brae_off'], f), read(dirs['of_off'], f))
    ok = e < bnd
    print("     %-8s L2 rel %.3e   %s" % (f, e, "ok" if ok else "FAIL (> %.0e)" % bnd))
    if not ok: rc = 1
# 2b. ...and SIMPLEC must change what the iterations do, or checks 1 and 2 measure one algorithm twice. Two converged runs
#     cannot show it: SIMPLE and SIMPLEC share their steady state, and on this case the converged U differs by 1.1e-06 once
#     p's `useImplicit` is off in both (the 1e-04 that held before was the implicit coupling's). So at a fixed 20 iterations,
#     every solve tight, where the two algorithms take different paths -- and brae is held to OpenFOAM there too.
e = rel(read(dirs['of_on20'], 'U'), read(dirs['of_off20'], 'U'))
ok = e > 1e-04
print("  2b. OpenFOAM SIMPLEC on vs off after 20 iterations: U L2 rel %.3e   %s"
      % (e, "ok" if ok else "FAIL: identical, so SIMPLEC is not exercised"))
if not ok: rc = 1
# bounds a decade above the measured (Arrhenius 6101260): on U 2.6e-12, p 3.7e-12; off U 2.4e-12, p 8.3e-12; 2b 0.23
for lab, a, b, bnds in (('1i. brae vs OpenFOAM after 20 iterations, SIMPLEC on', 'brae_on20', 'of_on20', (('U', 9e-11), ('p', 9e-11))),
                        ('2i. brae vs OpenFOAM after 20 iterations, SIMPLEC off', 'brae_off20', 'of_off20', (('U', 9e-11), ('p', 9e-11)))):
    print("  " + lab)
    for f, bnd in bnds:
        e = rel(read(dirs[a], f), read(dirs[b], f))
        ok = e < bnd
        print("     %-8s L2 rel %.3e   %s" % (f, e, "ok" if ok else "FAIL (> %.0e)" % bnd))
        if not ok: rc = 1
sys.exit(rc)
PY
rc=$?

# 3. THE SHARP ONE. At OpenFOAM's converged state the divergence is zero, so brae's continuity error is a
#    direct measure of its own pressure-equation inconsistency -- no bound borrowed from a field diff.
CONT=$(grep 'continuity errors' "$W/seed/run.log" | head -1 | sed -n 's/.*sum local = \([0-9.e+-]*\).*/\1/p')
PRES=$(grep -E 'Solving for p' "$W/seed/run.log" | head -1 | sed -n 's/.*Initial residual = \([0-9.e+-]*\).*/\1/p')
MOM=$(grep -E 'Solving for Ux' "$W/seed/run.log" | head -1 | sed -n 's/.*Initial residual = \([0-9.e+-]*\).*/\1/p')
echo "  3. seeded at OpenFOAM's converged state: momentum $MOM  pressure $PRES  continuity $CONT"
python3 -c "
import sys
mom, pres, cont = float('$MOM'), float('$PRES'), float('$CONT')
ok = True
# The momentum equation was never the problem and must stay that way -- if it drifts, checks 1-2 would
# blame SIMPLEC for something that is not SIMPLEC.
if not mom < 2e-06:  print('     FAIL: momentum residual %.3e -- the UEqn no longer matches OpenFOAM' % mom); ok = False
else:                print('     momentum   %.3e  ok  (brae is at OpenFOAM steady state)' % mom)
if not pres < 9e-07: print('     FAIL: pressure residual %.3e (>9e-07; it was 3.4e-02 before this work)' % pres); ok = False
else:                print('     pressure   %.3e  ok' % pres)
if not cont < 8e-04: print('     FAIL: continuity error %.3e (>8e-04; it was 1.3e-01 before this work)' % cont); ok = False
else:                print('     continuity %.3e  ok' % cont)
sys.exit(0 if ok else 1)
" || rc=1

[ $rc -eq 0 ] && echo "  ok:   brae's SIMPLEC reaches the coupled interface"
exit $rc
