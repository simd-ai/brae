// The facts `brae --version` reports from configure time, in a unit of their own: a compiler cache keys a unit on its
// -D flags, so a new commit recompiles this file and not the solver that prints them.
const char* braeVersionString() { return BRAE_VERSION_STRING; }
const char* braeGitCommit() { return BRAE_GIT_COMMIT; }
const char* braeCommitOrigin() { return BRAE_COMMIT_ORIGIN; }
const char* braeCudaArchs() { return BRAE_CUDA_ARCHS_STRING; }
