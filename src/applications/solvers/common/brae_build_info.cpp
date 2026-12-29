// The facts `brae --version` reports from configure time, in a unit of their own: a compiler cache keys a unit on its
// -D flags, so a new commit recompiles this file and not the solver that prints them.

// The commit in a section of its own, at a fixed size: a build at another commit with the same code loads the same bytes
// everywhere else, and tools/ctest_cached.py leaves .brae_commit out of a binary's fingerprint
__attribute__((section(".brae_commit"), used)) static const char kBraeCommit[64] = BRAE_GIT_COMMIT;
__attribute__((section(".brae_commit"), used)) static const char kBraeCommitOrigin[16] = BRAE_COMMIT_ORIGIN;

const char* braeVersionString() { return BRAE_VERSION_STRING; }
const char* braeGitCommit() { return kBraeCommit; }
const char* braeCommitOrigin() { return kBraeCommitOrigin; }
const char* braeCudaArchs() { return BRAE_CUDA_ARCHS_STRING; }
