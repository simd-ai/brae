#pragma once

// Memory switches and the memory profile. A switch named in the environment is taken as set ("1" forces it, "0" or any
// other value turns it off; a non-boolean switch returns its value). A switch the environment does not name takes its
// value from the profile (BRAE_MEMX_PROFILE: off or m5), whose table a driver registers with its default before any
// switch is read; a program that registers none has every switch off unless named.
// A switch from the profile that does not cover the case falls back to the default path and says so once; a switch
// forced by the environment on such a case is refused by name.

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace brae
{
namespace memx
{

enum class Ask
{
    Off,
    Profile,
    Forced
};

struct State
{
    bool read = false;
    int rank = -1;
    std::set<std::string> told;
};

inline State& state()
{
    static State s;
    return s;
}

// the profile's table: the switch values a driver registers with setDefaultProfile. No public solver registers one, so
// in a public solver every switch is off unless the environment names it, whatever BRAE_MEMX_PROFILE says
inline std::map<std::string, std::string>& profileTable()
{
    static std::map<std::string, std::string> m;
    return m;
}

inline std::string profile()
{
    const char* e = std::getenv("BRAE_MEMX_PROFILE");
    const std::string p = e != nullptr ? e : "off";
    if (p != "off" && p != "m5") throw std::runtime_error("BRAE_MEMX_PROFILE=" + p + ": the profiles are off and m5");
    return p;
}

// a driver's own default profile and its table, before it reads any switch (a switch read earlier would have seen the
// other profile). BRAE_MEMX_PROFILE=off in the environment still turns the table off
inline void setDefaultProfile(
    const char* p,
    const std::map<std::string, std::string>& table)
{
    if (state().read) throw std::logic_error("brae memx: a default profile set after a memory switch was read");
    profileTable() = table;
    setenv("BRAE_MEMX_PROFILE", p, 0);
    profile();
}

inline void setRank(
    int r)
{
    state().rank = r;
}

inline bool fromProfile(
    const char* name)
{
    return std::getenv(name) == nullptr && profile() == "m5" && profileTable().count(name) != 0;
}

// the environment's value when it names the switch, else the profile's, else ""
inline std::string value(
    const char* name)
{
    state().read = true;
    const char* e = std::getenv(name);
    if (e != nullptr) return e;
    if (profile() != "m5") return "";
    const auto it = profileTable().find(name);
    return it == profileTable().end() ? "" : it->second;
}

inline Ask ask(
    const char* name)
{
    state().read = true;
    const char* e = std::getenv(name);
    if (e != nullptr) return std::string(e) == "1" ? Ask::Forced : Ask::Off;
    return value(name) == "1" ? Ask::Profile : Ask::Off;
}

inline bool on(
    const char* name)
{
    return ask(name) != Ask::Off;
}

// how a switch that is on was asked, for its announce line: "=1" from the environment, else " (memory profile m5)"
inline const char* how(
    const char* name)
{
    return ask(name) == Ask::Forced ? "=1" : " (memory profile m5)";
}

// whether a switch that is on prints its own announce line. A forced switch always does. A switch from the profile does
// only under BRAE_MEMX_VERBOSE=1; otherwise rank 0 prints one line for the whole profile, the first time a switch from it
// is taken, so a production run's log says the profile is in force without one line per switch
inline bool announce(
    const char* name)
{
    if (ask(name) == Ask::Forced) return true;
    const char* v = std::getenv("BRAE_MEMX_VERBOSE");
    if (v != nullptr && std::string(v) == "1") return true;
    if (state().rank <= 0 && state().told.insert("memory profile m5").second)
    {
        std::printf("brae: NOTICE: memory profile m5 in force, each switch where its case is covered "
                    "(BRAE_MEMX_PROFILE=off turns it off, BRAE_MEMX_VERBOSE=1 lists the switches)\n");
        std::fflush(stdout);
    }
    return false;
}

// one line per switch, from rank 0 (or every process before a driver names its rank)
inline void notice(
    const char* name,
    const std::string& text)
{
    if (state().rank > 0) return;
    if (!state().told.insert(name).second) return;
    std::printf("brae: NOTICE: %s (memory profile m5) %s\n", name, text.c_str());
    std::fflush(stdout);
}

// the same line from a rank whose own part made the decision (a part with no cells, say), so a fallback on another rank
// than 0 is reported too: any rank, once per name
inline void noticeOnRank(
    const char* name,
    const std::string& text)
{
    if (!state().told.insert(name).second) return;
    std::printf("brae: NOTICE: %s (memory profile m5) on rank %d: %s\n", name, state().rank, text.c_str());
    std::fflush(stdout);
}

// true where the switch acts here. Not covered: forced by the environment, refused by name; from the profile, the
// default path and one notice
inline bool eligible(
    const char* name,
    bool covered,
    const std::string& why)
{
    const Ask a = ask(name);
    if (a == Ask::Off) return false;
    if (covered) return true;
    if (a == Ask::Forced) throw std::runtime_error(std::string(name) + "=1: " + why + ": refused");
    notice(name, "not taken: " + why + "; the default path");
    return false;
}

} // namespace memx
} // namespace brae
