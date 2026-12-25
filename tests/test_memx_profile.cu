// The memory profile (memx.cuh) and the standalone solvers' table "single", each case in a child process since a
// first read fixes the profile. CONTROL (b): a switch read before the registration, which must then be refused.
#include "memx.cuh"
#include "memory_profile_single.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using namespace brae;

namespace {

int failures = 0;

void check(
    bool ok,
    const char* what)
{
    std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
    {
        ++failures;
    }
}

// the case in a child process; its stdout comes back in `out`, its exit code is the result (0: every assertion held)
bool inChild(
    const std::function<bool()>& body,
    std::string& out)
{
    int fd[2];
    if (pipe(fd) != 0)
    {
        return false;
    }
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0)
    {
        close(fd[0]);
        dup2(fd[1], 1);
        bool ok = false;
        try
        {
            ok = body();
        }
        catch (const std::exception& e)
        {
            std::printf("unexpected exception: %s\n", e.what());
        }
        std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    close(fd[1]);
    out.clear();
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(fd[0], buf, sizeof buf)) > 0)
    {
        out.append(buf, static_cast<std::size_t>(n));
    }
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

const std::map<std::string, std::string> kTable = {
    {"BRAE_MEMX_ALLOC_SPLIT", "1"},
    {"BRAE_MEMX_ALLOC_SPLIT_MIB", "2"},
};

void clearEnv()
{
    unsetenv("BRAE_MEMX_PROFILE");
    unsetenv("BRAE_MEMX_VERBOSE");
    unsetenv("BRAE_MEMX_ALLOC_SPLIT");
    unsetenv("BRAE_MEMX_ALLOC_SPLIT_MIB");
    unsetenv("BRAE_MEMX_ALLOC_FIT");
    unsetenv("BRAE_MEMX_POOL_TRIM");
    unsetenv("BRAE_CONTROL_POOL_EXACT");
    unsetenv("BRAE_CONTROL_POOL_SHORT_CLASS");
}

bool contains(
    const std::string& s,
    const std::string& what)
{
    return s.find(what) != std::string::npos;
}

std::size_t count(
    const std::string& s,
    const std::string& what)
{
    std::size_t n = 0;
    for (std::size_t i = s.find(what); i != std::string::npos; i = s.find(what, i + what.size()))
    {
        ++n;
    }
    return n;
}

} // namespace

int main()
{
    clearEnv();
    std::string out;

    std::printf("(a) a table registered before the first read\n");
    const bool a = inChild([]()
    {
        memx::setDefaultProfile("single", kTable);
        return memx::profile() == "single"
            && memx::on("BRAE_MEMX_ALLOC_SPLIT")
            && memx::ask("BRAE_MEMX_ALLOC_SPLIT") == memx::Ask::Profile
            && memx::value("BRAE_MEMX_ALLOC_SPLIT_MIB") == "2"
            && std::string(memx::how("BRAE_MEMX_ALLOC_SPLIT")) == " (memory profile single)"
            && !memx::on("BRAE_MEMX_POOL_TRIM")
            && memx::value("BRAE_MEMX_POOL_TRIM").empty()
            && !memx::announce("BRAE_MEMX_ALLOC_SPLIT")
            && !memx::announce("BRAE_MEMX_ALLOC_SPLIT_MIB");
    }, out);
    check(a, "the switches of the table on, from the profile, under its name; one not in it off");
    check(count(out, "brae: NOTICE: memory profile single in force") == 1, "one line says the profile is in force");

    std::printf("(b) CONTROL: a switch read before the table is registered\n");
    const bool b = inChild([]()
    {
        memx::on("BRAE_MEMX_ALLOC_SPLIT");
        try
        {
            memx::setDefaultProfile("single", kTable);
        }
        catch (const std::logic_error& e)
        {
            std::printf("refused: %s\n", e.what());
            return !memx::on("BRAE_MEMX_ALLOC_SPLIT");
        }
        return false;
    }, out);
    check(b && contains(out, "a default profile set after a memory switch was read"),
          "the registration is refused, and the switch stays as the first read saw it (off)");

    std::printf("(c) BRAE_MEMX_PROFILE=off\n");
    const bool c = inChild([]()
    {
        setenv("BRAE_MEMX_PROFILE", "off", 1);
        registerMemoryProfileSingle("pimpleFoam");
        bool off = memx::profile() == "off";
        for (const auto& kv : memoryProfileSingle("pimpleFoam"))
        {
            off = off && !memx::on(kv.first.c_str()) && memx::value(kv.first.c_str()).empty();
        }
        return off && !detail::devicePool().splitOn() && !detail::devicePool().fitOn();
    }, out);
    check(c, "every switch of the table off, the pool's split off");
    check(!contains(out, "memory profile"), "and no line names the profile");

    std::printf("(d) a case its caller does not cover\n");
    const bool d1 = inChild([]()
    {
        setenv("BRAE_MEMX_ALLOC_SPLIT", "1", 1);
        memx::setDefaultProfile("single", kTable);
        try
        {
            memx::eligible("BRAE_MEMX_ALLOC_SPLIT", false, "the case is not covered");
        }
        catch (const std::runtime_error& e)
        {
            std::printf("refused: %s\n", e.what());
            return true;
        }
        return false;
    }, out);
    check(d1 && contains(out, "BRAE_MEMX_ALLOC_SPLIT=1: the case is not covered: refused"), "forced: refused by name");
    const bool d2 = inChild([]()
    {
        memx::setDefaultProfile("single", kTable);
        const bool first = memx::eligible("BRAE_MEMX_ALLOC_SPLIT", false, "the case is not covered");
        const bool again = memx::eligible("BRAE_MEMX_ALLOC_SPLIT", false, "the case is not covered");
        const bool covered = memx::eligible("BRAE_MEMX_ALLOC_SPLIT", true, "");
        return !first && !again && covered;
    }, out);
    check(d2, "from the profile: the default path where not covered, the switch where covered");
    check(count(out, "BRAE_MEMX_ALLOC_SPLIT (memory profile single) not taken: the case is not covered; the default path")
              == 1,
          "one notice names the switch, the profile and the reason");
    const bool d3 = inChild([]()
    {
        setenv("BRAE_CONTROL_POOL_EXACT", "1", 1);
        registerMemoryProfileSingle("simpleFoam");
        return !detail::devicePool().splitOn();
    }, out);
    check(d3 && contains(out, "BRAE_MEMX_ALLOC_SPLIT (memory profile single) not taken"),
          "the pool under its exact-size control: the profile's split falls back, with its notice");

    std::printf("(e) a profile the program did not register\n");
    const bool e = inChild([]()
    {
        setenv("BRAE_MEMX_PROFILE", "m5", 1);
        try
        {
            memx::setDefaultProfile("single", kTable);
        }
        catch (const std::runtime_error& ex)
        {
            std::printf("refused: %s\n", ex.what());
            return true;
        }
        return false;
    }, out);
    check(e && contains(out, "BRAE_MEMX_PROFILE=m5: this program's profiles are off and single"), "refused by name");
    const bool e2 = inChild([]()
    {
        setenv("BRAE_MEMX_PROFILE", "single", 1);
        memx::setDefaultProfile("single", kTable);
        return memx::on("BRAE_MEMX_ALLOC_SPLIT");
    }, out);
    check(e2, "its own name in the environment is taken");

    std::printf("(f) the private layer's registration\n");
    const bool f = inChild([]()
    {
        memx::setDefaultProfile("m5", kTable);
        memx::announce("BRAE_MEMX_ALLOC_SPLIT");
        memx::notice("BRAE_MEMX_ALLOC_SPLIT_MIB", "not taken: x; the default path");
        return memx::profile() == "m5" && std::string(memx::how("BRAE_MEMX_ALLOC_SPLIT")) == " (memory profile m5)";
    }, out);
    check(f && contains(out, "brae: NOTICE: memory profile m5 in force, each switch where its case is covered")
              && contains(out, "brae: NOTICE: BRAE_MEMX_ALLOC_SPLIT_MIB (memory profile m5) not taken: x; the default path"),
          "m5's lines as before");

    std::printf("(g) the public table\n");
    bool g = true;
    for (const char* s : {"simpleFoam", "pimpleFoam", "rhoSimpleFoam", "interFoam", "rhoCentralFoam"})
    {
        const auto t = memoryProfileSingle(s);
        const bool transient = std::strcmp(s, "pimpleFoam") == 0 || std::strcmp(s, "rhoCentralFoam") == 0;
        g = g && t.at("BRAE_MEMX_ALLOC_SPLIT") == "1" && t.at("BRAE_MEMX_ALLOC_SPLIT_MIB") == "2"
            && (t.count("BRAE_MEMX_POOL_TRIM") == 1) == transient;
    }
    check(g, "split blocks in all five, the pool's step end in pimpleFoam and rhoCentralFoam");
    bool unknown = false;
    try
    {
        memoryProfileSingle("icoFoam");
    }
    catch (const std::logic_error&)
    {
        unknown = true;
    }
    check(unknown, "a solver with no table is refused");
    const bool g2 = inChild([]()
    {
        registerMemoryProfileSingle("interFoam");
        return detail::devicePool().splitOn() && detail::devicePool().splitMinBytes() == (std::size_t(2) << 20);
    }, out);
    check(g2, "the pool made after the registration takes its split, at 2 MiB");

    std::printf(failures ? "FAIL: %d\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
