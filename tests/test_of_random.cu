// The sequence brae's OFRandom draws (of_random.cuh), printed as tests/of_random_oracle.C prints OpenFOAM's: per seed on the
// command line, 8 scalar01 values, then N GaussNormal values (N the first argument), each value's bits folded into an FNV-1a
// hash, with the first 8 Gaussians and every 100000th printed exactly (%a). tests/random_vs_openfoam.sh compares the two.
// CONTROL BRAE_CONTROL_RANDOM_ONE_DRAW=1: scalar01 from one engine draw (31 bits) instead of generate_canonical's two.
#include "of_random.cuh"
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
        std::fprintf(stderr, "usage: test_of_random <nGauss> <seed>...\n");
        return 2;
    }
    const long n = std::atol(argv[1]);
    const bool oneDraw = std::getenv("BRAE_CONTROL_RANDOM_ONE_DRAW") != nullptr;
    for (int a = 2; a < argc; ++a)
    {
        const long seed = std::atol(argv[a]);
        brae::OFRandom rnd(static_cast<brae::label>(seed));
        std::uint64_t h = UINT64_C(0xcbf29ce484222325);
        std::printf("seed %ld\n", seed);
        for (int i = 0; i < 8; ++i)
        {
            const double u = oneDraw ? double(rnd.next())/2147483648.0 : rnd.scalar01();
            fold(h, u);
            std::printf("u %d %a\n", i, u);
        }
        for (long i = 0; i < n; ++i)
        {
            const double g = rnd.GaussNormal();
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
