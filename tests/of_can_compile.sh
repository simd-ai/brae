# Sourced by the gates that run a tutorial's own Allrun / Allrun.pre (tests/interfoam_write/lib.sh,
# tests/tutorial_vs_openfoam.sh), with OpenFOAM's bashrc already sourced.
#
# ofCanCompile <script>...: when one of the tutorial's scripts asks RunFunctions' canCompile (it compiles dynamic code:
# floatingObject, bump2D, turbulentFlatPlate), ask it first, in the same environment, and fail naming its reason.
# The tutorials say `canCompile || exit 0`: without make, wmake and the C++ compiler wmake names on the PATH
# (RunFunctions, canCompile) the script ends with exit 0 and no mesh, and the gate reported only that OpenFOAM did not
# finish -- 14 gates on a machine whose OpenFOAM commands were container wrappers without wmake.
ofCanCompile()
{
    local s need=0
    for s in "$@"
    do
        [ -f "$s" ] && grep -q '^[^#]*\bcanCompile\b' "$s" && need=1
    done
    [ "$need" = 1 ] || return 0
    local why
    # set +u: the callers run under `set -u` and RunFunctions reads variables the bashrc may leave unset
    # (FOAM_LD_LIBRARY_PATH, line 29); the tutorial's own script runs it without -u
    why=$( ( set +u; . "${WM_PROJECT_DIR:?OpenFOAM not sourced}/bin/tools/RunFunctions" && canCompile ) 2>&1 ) && return 0
    echo "FAIL: the tutorial compiles dynamic code and OpenFOAM's canCompile refuses here: ${why:-no reason given}"
    echo "      (RunFunctions' canCompile needs make, wmake and the C++ compiler \`wmake -show-cxx\` names on the PATH)"
    return 1
}
