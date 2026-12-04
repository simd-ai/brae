/* time(): a fixed second, for the gates that compare a condition seeded from the clock (IntegralScaleBox.C:556,
 * rndGen_(time(0))) across two codes. Loaded with LD_PRELOAD into OpenFOAM and brae alike; BRAE_TIME_PIN is the second
 * (default 1764600000). */
#include <stdlib.h>
#include <time.h>

time_t time(time_t* t)
{
    const char* e = getenv("BRAE_TIME_PIN");
    const time_t v = e ? (time_t)atoll(e) : (time_t)1764600000;
    if (t)
    {
        *t = v;
    }
    return v;
}
