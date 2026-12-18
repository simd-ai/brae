#!/usr/bin/env bash
# STAGE ONE STOCK TUTORIAL AS SHIPPED, for an end-to-end run (tests/e2e/run_case.sh).
#
#   stage.sh <setup> <destination>
#
# <setup> is a path under OpenFOAM's tutorials ($BRAE_OF_TUTORIALS, else $FOAM_TUTORIALS), or one of the staged
# variants the tutorials' own Allrun scripts make:
#   multiphase/interFoam/{laminar,RAS}/damBreak/damBreakFine   damBreak cloned and refined by the parent Allrun's
#                                                              setDamBreakFine (its sed lines, run as shipped)
#   <dir>/setups.orig/<name>                                   setups.orig/common with <name> laid over it, the copy
#                                                              the tutorial's dry_run_setup makes
# The case is meshed the way its Allrun meshes it, SERIALLY: the Allrun (and an Allrun.pre it calls) without its
# solver, with decomposePar / reconstructPar / redistributePar dropped and runParallel run as runApplication -- the
# write gate's stage_allrun recipe (tests/interfoam_write/lib.sh), stopped at the solver instead of pinned to two
# steps. Nothing about the physics, the schemes, the solvers, the time controls or the function objects changes.
# The ONE edit: writePrecision is raised to 15 where the case asks for fewer digits (six would put the written
# fields' round-off at 1e-6 and hide every comparison below it); it is recorded in <destination>/e2e_stage.txt.
#
# Needs an OpenFOAM shell (OFBASHRC sourced, or OpenFOAM's commands on PATH as wrappers) and python3.
set -u
setup=${1:?usage: stage.sh <setup> <destination>}
dest=${2:?usage: stage.sh <setup> <destination>}
TUT=${BRAE_OF_TUTORIALS:-${FOAM_TUTORIALS:?no OpenFOAM tutorials: set BRAE_OF_TUTORIALS or source OpenFOAM}}
[ ! -e "$dest" ] || { echo "stage.sh: $dest exists"; exit 2; }
fine=""
overlay=""
src="$TUT/$setup"
case $setup in
    */damBreak/damBreakFine)
        fine="$TUT/${setup%/damBreakFine}/Allrun"
        src="$TUT/${setup%Fine}"
        ;;
    */setups.orig/*)
        overlay="$TUT/$setup"
        src="$TUT/${setup%/setups.orig/*}/setups.orig/common"
        ;;
esac
[ -d "$src" ] || { echo "stage.sh: no tutorial at $src"; exit 2; }
mkdir -p "$(dirname "$dest")"
cp -rL "$src" "$dest" || exit 1
if [ -n "$overlay" ]
then
    # dry_run_setup in the tutorial's Allrun: common, then the setup's All* scripts, 0.orig, constant and system
    cp -fL "$overlay"/All* "$dest"/ 2> /dev/null
    for sub in 0.orig constant system
    do
        [ -d "$overlay/$sub" ] && mkdir -p "$dest/$sub" && cp -rfL "$overlay/$sub/." "$dest/$sub"
    done
fi
rm -rf "$dest"/processor* "$dest"/log.* "$dest"/postProcessing
cd "$dest" || exit 1
if [ -n "$fine" ]
then
    # the parent Allrun's own setDamBreakFine, extracted and run, then the steps it runs before its solver
    sed -n '/^setDamBreakFine *()/,/^}/p' "$fine" > e2e_fine.sh
    printf '%s\n' 'setDamBreakFine' >> e2e_fine.sh
    bash ./e2e_fine.sh || exit 1
fi
# The Allrun with its solver and its parallel bookkeeping taken out, and its canCompile guard made true (deleting the
# line left `if ! canCompile`'s then-branch dangling: incompressible/pimpleFoam/laminar/sloshing2D). Continuation lines are
# joined first: dropping the second half of `runParallel -s main \ redistributePar ...` left the first half
# continuing onto whatever line came next.
mesh_script()
{
    sed -e ':a' -e '/\\$/N' -e 's/\\\n//' -e 'ta' "$1" \
        | sed -E -e '/decomposePar|reconstructPar|reconstructParMesh|redistributePar|controlDict_nextWrite/d' \
                 -e 's/\bcanCompile\b/true/' -e '/^ *\.\/plot/d' \
                 -e 's/^( *)(runApplication|runParallel)( +-s +[^ ]+)? +(\$\(getApplication\)|interFoam|pimpleFoam)( .*)?$/\1exit 0/' \
                 -e 's/runParallel/runApplication/' \
                 -e 's#^( *)\./Allrun\.pre( .*)?$#\1bash ./Allrun.pre.e2e#'
}
if [ -f Allrun.pre ]
then
    mesh_script Allrun.pre > Allrun.pre.e2e
fi
if [ -n "$fine" ]
then
    printf '%s\n' '. ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions' 'restore0Dir' 'runApplication blockMesh' \
        'runApplication setFields' > Allrun.e2e
elif [ -f Allrun ]
then
    mesh_script Allrun > Allrun.e2e
elif [ -f Allrun.pre ]
then
    cp Allrun.pre.e2e Allrun.e2e
else
    printf '%s\n' '. ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions' 'restore0Dir' 'runApplication blockMesh' > Allrun.e2e
fi
bash ./Allrun.e2e > log.e2e_stage 2>&1
rc=$?
[ -d 0 ] || { [ -d 0.orig ] && cp -r 0.orig 0; }
if [ ! -f constant/polyMesh/owner ] && [ ! -f constant/polyMesh/owner.gz ]
then
    echo "stage.sh: $setup: no mesh after its Allrun's meshing steps (rc $rc; $dest/log.e2e_stage)"
    exit 1
fi
# a preparation step that failed (setFields, topoSet, a compiled utility...) leaves a case that is not the one shipped:
# no comparison is made on it. E2E_STAGE_TOLERANT=1 stages it anyway, for a run that only confirms a refusal, and
# says so in e2e_stage.txt.
fatal=$( { grep -l "FOAM FATAL\|FOAM aborting" log.*; ls log.* | grep -v '^log.e2e_stage$' | xargs grep -l "command not found"; } \
            2> /dev/null | sort -u | tr '\n' ' ')
if [ -n "$fatal" ]
then
    echo "stage.sh: $setup: a preparation step failed: $fatal"
    [ "${E2E_STAGE_TOLERANT:-0}" = 1 ] || exit 1
fi
E2E_STAGE_FATAL="$fatal" python3 - system/controlDict "$setup" <<'PY' || exit 1
import re, sys
path, setup = sys.argv[1], sys.argv[2]
s = open(path).read()
m = re.search(r'^(writePrecision\s+)(\d+)(\s*;)', s, re.M)
note = ''
if m is None:
    s = re.sub(r'^(writeFormat\s.*)$', r'\1\nwritePrecision  15;', s, count=1, flags=re.M)
    if 'writePrecision' not in s:
        s += '\nwritePrecision  15;\n'
    note = 'writePrecision (default 6) -> 15'
elif int(m.group(2)) < 15:
    note = 'writePrecision %s -> 15' % m.group(2)
    s = s[:m.start()] + m.group(1) + '15' + m.group(3) + s[m.end():]
else:
    note = 'writePrecision %s kept' % m.group(2)
open(path, 'w').write(s)
import os
fatal = os.environ.get('E2E_STAGE_FATAL', '').strip()
open('e2e_stage.txt', 'w').write('setup %s\n%s\n%s' % (setup, note, ('NOT AS SHIPPED, failed: %s\n' % fatal) if fatal else ''))
print('stage.sh: %s staged (%s)' % (setup, note))
PY
exit 0
