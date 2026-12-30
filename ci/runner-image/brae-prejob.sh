#!/bin/bash
# Job-started hook for the x86 brae runner image: builds the OpenFOAM instrument utilities
# (tools/*/Make: dumpPEqn, dumpKOmegaSST, liqref, ...) that the *_vs_openfoam gates look up in $FOAM_USER_APPBIN and
# $FOAM_USER_LIBBIN. The hook runs before actions/checkout, so it fetches the job's commit itself from the public
# repository, without any credential, and keys the build on the git trees of the utilities (each tools/<name> with a
# Make/), so a change elsewhere in tools/ (its scripts) reuses them.
# With the scaler's compiler cache mounted ($CCACHE_DIR, saved back only from trusted refs) the built utilities and
# the list of those that failed are kept there under that key, and restored instead of rebuilt.
set -euo pipefail
[ "${GITHUB_REPOSITORY:-}" = simd-ai/brae ] || exit 0
OF=/usr/lib/openfoam/openfoam2412
# the compilers of the toolchain overlay, not the image's stock GCC (whose x86-64 argument order differs)
case "$(g++ --version 2>/dev/null)" in
    *brae-ltr2*) ;;
    *) echo "::error::brae-prejob: g++ is not the toolchain overlay's ($(command -v g++ || echo none))"; exit 1 ;;
esac
set +u                        # OpenFOAM's bashrc reads unset variables (WM_PROJECT_DIR, line 177): -u would end us
source "$OF/etc/bashrc" > /dev/null || true
set -u
[ -n "${FOAM_USER_APPBIN:-}" ] || { echo "::error::brae-prejob: the OpenFOAM v2412 environment did not load"; exit 1; }
rules="$WM_DIR/rules/${WM_ARCH}${WM_COMPILER}/c++Opt"
grep -q -- '-fno-tree-slp-vectorize' "$rules" || { echo "::error::brae-prejob: $rules does not carry the GB10's CPU flags"; exit 1; }
work="$HOME/.cache/brae"
src="$work/tools-src"         # a fixed path, so that every rental builds the same binaries
stage="$work/tools-stage"
since="$work/tools-build.start"
trap 'rm -rf "$src" "$stage" "$since"' EXIT
rm -rf "$src" "$stage"
mkdir -p "$src"
git -C "$src" init -q
git -C "$src" fetch -q --depth 1 https://github.com/simd-ai/brae.git "$GITHUB_SHA"
tools_key() {   # $1: a git repository, $2: a commit: the trees of its tools/<name> that hold a Make/
    git -C "$1" ls-tree "$2" tools/ | while read -r _ type sha path; do
        [ "$type" = tree ] && git -C "$1" cat-file -e "$2:$path/Make" 2> /dev/null && echo "$sha $path"
    done | sha1sum | cut -c1-40
}
tree="$(tools_key "$src" FETCH_HEAD) $(sha1sum < "$rules" | cut -c1-12)"   # the sources and the flags
stamp="$work/tools-tree"
[ "$(cat "$stamp" 2>/dev/null)" = "$tree" ] && exit 0

cache=""
if [ -n "${CCACHE_DIR:-}" ] && [ -d "$CCACHE_DIR" ] && [ -w "$CCACHE_DIR" ]; then
    cache="$CCACHE_DIR/brae-tools"
    # the sources and the flags, the compiler, the OpenFOAM release and this script
    key=$( { echo "$tree"; g++ --version | sed -n 1p; cat "$OF/META-INFO/api-info" || true; sha1sum < "$0"; } \
        | sha1sum | cut -c1-16)
fi

report() {   # $1: what was done; $2: where from; uses $n and $failed
    if [ -n "$failed" ]; then
        # as on a machine without them: the gates that need one exit 77. The GB10 lacks the same ones (evalFunction1
        # does not compile against stock v2412).
        echo "::warning::brae-prejob: these OpenFOAM instrument utilities did not build:$failed"
        [ "$1" != built ] || { grep -E "error|Error" "$log" || true; } | head -20
    else
        echo "$tree" > "$stamp"
    fi
    echo "brae-prejob: $1 $(( n - $(wc -w <<< "$failed") )) of $n OpenFOAM instrument utilities${2:-} (tools tree $tree)"
}

restore() {
    rm -rf "$stage" && mkdir -p "$stage" && tar -C "$stage" -I zstd -xf "$cache/$key.tar.zst" \
        && [ -f "$stage/result" ] && mkdir -p "$FOAM_USER_APPBIN" "$FOAM_USER_LIBBIN" \
        && cp -a "$stage/appbin/." "$FOAM_USER_APPBIN/" && cp -a "$stage/libbin/." "$FOAM_USER_LIBBIN/" \
        && n=$(sed -n 1p "$stage/result") && failed=$(sed -n 2p "$stage/result") \
        && { touch "$cache/$key.tar.zst" || true; }
}

if [ -n "$cache" ] && [ -f "$cache/$key.tar.zst" ]; then
    if restore; then
        report restored " from the cache"
        exit 0
    fi
    echo "brae-prejob: the cached utilities ($key) could not be restored; building them"
fi

git -C "$src" checkout -q FETCH_HEAD -- tools
mkdir -p "$FOAM_USER_APPBIN" "$FOAM_USER_LIBBIN"
log="$work/tools-build.log"
: > "$log"
touch "$since"
build() {   # $1: the utility's directory, $2: parallel jobs
    local w=""
    if grep -qE '^LIB *=' "$1/Make/files"; then w=libso; fi
    (cd "$1" && wmake -j"$2" $w)
}
failed=""
jobs=${BRAE_PREJOB_JOBS:-$(nproc)}
for make in "$src"/tools/*/Make; do
    dir=$(dirname "$make")
    build "$dir" "$jobs" >> "$log" 2>&1 || failed="$failed $(basename "$dir")"
done
n=$(ls -d "$src"/tools/*/Make | wc -l)

store() {   # exactly what this build wrote, and what failed; the 3 newest keys are kept
    rm -rf "$stage" && mkdir -p "$stage/appbin" "$stage/libbin" "$cache" \
        && (cd "$FOAM_USER_APPBIN" && find . \( -type f -o -type l \) -newer "$since" -exec cp -a --parents {} "$stage/appbin/" \;) \
        && (cd "$FOAM_USER_LIBBIN" && find . \( -type f -o -type l \) -newer "$since" -exec cp -a --parents {} "$stage/libbin/" \;) \
        && printf '%s\n%s\n' "$n" "$failed" > "$stage/result" \
        && tar -C "$stage" -I 'zstd -T0' -cf "$cache/$key.tar.zst.part" . \
        && mv "$cache/$key.tar.zst.part" "$cache/$key.tar.zst" \
        && { ls -t "$cache"/*.tar.zst | tail -n +4 | xargs -r rm -f --; }
}
if [ -n "$cache" ]; then
    if [ -n "$failed" ]; then
        # a failure is cached only if a serial rebuild repeats it: a parallel build can run out of memory
        again=""
        for name in $failed; do
            build "$src/tools/$name" 1 >> "$log" 2>&1 || again="$again $name"
        done
        failed=$again
    fi
    store || { rm -f "$cache/$key.tar.zst.part"; echo "brae-prejob: the utilities could not be cached"; }
fi
report built
