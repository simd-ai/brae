// OpenFOAM's own Random, as tests/test_of_random.cu prints brae's: sample01<scalar> and GaussNormal<scalar> are the
// specialisations defined in Random.C (Random.H:170-177), so both run the code compiled into libOpenFOAM, scalar01 and its
// standard library included. Built against OpenFOAM by tests/random_vs_openfoam.sh.
#include "Random.H"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{

void fold(std::uint64_t& h, double v)
{
    std::uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    for (int k = 0; k < 8; ++k)
    {
        h ^= (b >> (8*k)) & 0xffu;
        h *= UINT64_C(0x100000001b3);
    }
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: of_random_oracle <nGauss> <seed>...\n");
        return 2;
    }
    const long n = std::atol(argv[1]);
    for (int a = 2; a < argc; ++a)
    {
        const long seed = std::atol(argv[a]);
        Foam::Random rnd{Foam::label(seed)};
        std::uint64_t h = UINT64_C(0xcbf29ce484222325);
        std::printf("seed %ld\n", seed);
        for (int i = 0; i < 8; ++i)
        {
            const double u = rnd.sample01<Foam::scalar>();
            fold(h, u);
            std::printf("u %d %a\n", i, u);
        }
        for (long i = 0; i < n; ++i)
        {
            const double g = rnd.GaussNormal<Foam::scalar>();
            fold(h, g);
            if (i < 8 || i % 100000 == 0)
            {
                std::printf("g %ld %a\n", i, g);
            }
        }
        std::printf("hash %016llx\n", static_cast<unsigned long long>(h));
    }
    return 0;
}
