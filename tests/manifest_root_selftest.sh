#!/usr/bin/env bash
# tools/of_manifest.py takes its OpenFOAM tree from FOAM_ROOT, else WM_PROJECT_DIR, else the default install. A tree
# that does not hold the curated paths must still stop the drift check with exit 2 and a PROVENANCE ERROR naming that
# tree -- the root's fallback must not turn a missing OpenFOAM into a skip or a pass.
#   argv: <repository root>
set -u
ROOT="${1:?repository root}"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
env -u FOAM_ROOT WM_PROJECT_DIR=/nonexistent/openfoam \
    python3 "$ROOT/tools/of_manifest.py" simpleFoam --check "$ROOT/manifest/simpleFoam.yaml" > "$W/out" 2> "$W/err"
rc=$?
if [ "$rc" = 2 ] && grep -q "PROVENANCE ERROR -- these OpenFOAM paths do not exist under /nonexistent/openfoam" "$W/err"
then
    echo "ok:   WM_PROJECT_DIR is the tree checked, and a tree without the paths stops the check (exit 2)"
    exit 0
fi
echo "FAIL: exit $rc, expected 2 with a PROVENANCE ERROR under /nonexistent/openfoam"
head -5 "$W/err"
exit 1
