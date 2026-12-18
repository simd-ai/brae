#!/usr/bin/env bash
# brae's sixDoFRigidBodyMotion library (src/sixDoFRigidBodyMotion) against REAL OpenFOAM's own, the library alone.
#
# THE ORACLE is tools/dumpSixDoFMotion: OpenFOAM v2412's sixDoFRigidBodyMotion, built from a motion dictionary, handed
# the force and moment its callers form from a prescribed history (one line per corrector), and asked to update. It
# prints every quantity at every corrector at 17 digits, and write() and status() at the end. The arms, their
# coverage and their controls are listed in sixdof_motion_vs_openfoam.py.
#
# THE BOUND is relative, per quantity, to its largest magnitude over the run: 1e-13 (TOL). OpenFOAM's build (g++ -O3)
# contracts a*b + c into one rounding where brae's host build may pair the terms differently: the two can differ in the
# last place of a term, and the integration carries it, so the bound is not 0. Measured (2026-12-18, aarch64, all
# thirteen comparisons): arms A, G, I, J and K and both of A's restarts agree bitwise, the rest within 1.2e-15 (D).
# write() and status() are then byte-identical, or the same text with numbers apart in the 17th digit, which the
# text check reports. Every control must miss by more than 1e3 times the bound (with a floor of 1e-8); they miss by
# 1.5e-02 (D, the tabulated spring dropped) to 3.0. Fail-proofs, each a defect put in the library and taken out again:
# the relaxation applied on the first update too (B 2.5e-01), the Newmark beta clamp dropped (C 2.4e-04), a damper
# applied at the centre of rotation (C 9.4e-01), no parallel-axis term in xx (A 5.6e-04, F 5.0), the chain's force
# memory dropped (D 3.6e-01), the tabulated spring's sign of theta dropped (D 1.6e-01), the middle rotation by half
# its angle (A 4.8e-01, B 5.2e-02, E 1.0, K 9.0e-05).
#
# RESTARTS are brae's restart against OpenFOAM's restart from the same files. OpenFOAM's restart does not reproduce its
# own straight run, and the script REPORTS by how much without asserting it: the motion solver's with relaxation (B,
# 3.4e-03 of the largest state value), the point patch's with the centre of rotation off the centre of mass (A, 0.17),
# where the parallel-axis term is added twice; and the point patch cannot restart at all from a linearSpringDamper (D,
# the anchor is not written) or from a reference orientation written at 6 digits (B): both codes stop, naming it.
#
# WHAT IT DOES NOT CLAIM: no fluid force, no mesh -- the forces function object, the point patch conditions, the
# motion solver's point displacement and the solvers' write of the patch entries and the state file are later
# stages; the -writeAt comparison here is of the text those callers write, not of the callers.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BUILD:-$ROOT/build}/test_sixdof_motion_vs_openfoam"
OFBASHRC=${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}
TUT=${BRAE_OF_TUTORIALS:-/usr/lib/openfoam/openfoam2412/tutorials}

[ -x "$BIN" ]      || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 77; }
[ -f "$TUT/incompressible/pimpleFoam/RAS/wingMotion/wingMotion2D_pimpleFoam/constant/dynamicMeshDict" ] || {
    echo "SKIP: the wingMotion tutorial is not at $TUT"
    exit 77
}

W=${KEEP_W:-$(mktemp -d)}
[ -n "${KEEP_W:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"

set +u
# shellcheck disable=SC1091
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u

command -v dumpSixDoFMotion > /dev/null 2>&1 || {
    echo "SKIP: dumpSixDoFMotion not on PATH (wmake tools/dumpSixDoFMotion)"
    exit 77
}

TUT="$TUT" python3 "$ROOT/tests/sixdof_motion_vs_openfoam.py" "$BIN" "$W"
