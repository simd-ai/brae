#pragma once
// geompack's dtris2 -- the Delaunay triangulation OpenFOAM's triSurfaceTools::delaunay2D calls -- and every
// routine it reaches, host only.
//
// provenance:
//   openfoam: src/meshTools/triSurface/triSurfaceTools/geompack/geompack.C (Barry Joe's GEOMPACK, as John
//             Burkardt's C++ port that OpenFOAM v2412 ships):
//                 d_epsilon :19-56, d_max :61-92, d2vec_permute :259-381, d2vec_sort_heap_index_a :384-511,
//                 diaedg :632-746, dtris2 :953-1298, i_max :1531-1563, i_min :1566-1598, i_modp :1601-1673,
//                 i_sign :1676-1712, i_wrap :1715-1784, ivec_indicator :2041-2075, lrline :2203-2285,
//                 perm_check :2288-2343, perm_inv :2346-2430, swapec :2612-2887, vbedg :3450-3628
//   brae:     planar_interpolation.cuh (pointToPointPlanarInterpolation) is the only caller
//
// TRANSCRIBED, NOT RE-DERIVED. The triangulation of a tied point set (a regular grid, a ladder of stations) is
// decided by the insertion order (a heap sort on (x, y)), by lrline's and diaedg's tolerances and by the order
// swapec pops its stack in. Any other Delaunay algorithm picks another of the equally valid triangulations, and
// the interpolated value follows the triangle. So every routine keeps OpenFOAM's 1-based indexing, its loop shape
// and its operation order. Only the error exits differ: geompack prints and calls exit(1) (or returns an error code
// that delaunay2D turns into a FatalError); brae throws, naming the routine.
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace geompack {

// geompack.C:19-56. The loop, not DBL_EPSILON: it is what OpenFOAM computes, and on IEEE double it is 2^-52
inline double d_epsilon()
{
    double r = 1.0;

    while (1.0 < 1.0 + r)
    {
        r = r/2.0;
    }

    return 2.0*r;
}

// geompack.C:61-92
inline double d_max(
    double x,
    double y)
{
    if (y < x)
    {
        return x;
    }
    else
    {
        return y;
    }
}

// geompack.C:1531-1563
inline int i_max(
    int i1,
    int i2)
{
    if (i2 < i1)
    {
        return i1;
    }
    else
    {
        return i2;
    }
}

// geompack.C:1566-1598
inline int i_min(
    int i1,
    int i2)
{
    if (i1 < i2)
    {
        return i1;
    }
    else
    {
        return i2;
    }
}

// geompack.C:1601-1673
inline int i_modp(
    int i,
    int j)
{
    int value;

    if (j == 0)
    {
        throw std::runtime_error("brae: geompack I_MODP called with J = 0 (geompack.C:1657-1663 exits)");
    }

    value = i % j;

    if (value < 0)
    {
        value = value + std::abs(j);
    }

    return value;
}

// geompack.C:1676-1712
inline int i_sign(int i)
{
    if (i < 0)
    {
        return (-1);
    }
    else
    {
        return 1;
    }
}

// geompack.C:1715-1784
inline int i_wrap(
    int ival,
    int ilo,
    int ihi)
{
    int jhi;
    int jlo;
    int value;
    int wide;

    jlo = i_min(ilo, ihi);
    jhi = i_max(ilo, ihi);

    wide = jhi + 1 - jlo;

    if (wide == 1)
    {
        value = jlo;
    }
    else
    {
        value = jlo + i_modp(ival - jlo, wide);
    }

    return value;
}

// geompack.C:2041-2075; a vector where geompack returns new int[n]
inline std::vector<int> ivec_indicator(int n)
{
    std::vector<int> a(static_cast<std::size_t>(n));
    int i;

    for (i = 0; i < n; i++)
    {
        a[static_cast<std::size_t>(i)] = i + 1;
    }

    return a;
}

// geompack.C:2288-2343
inline bool perm_check(
    int n,
    int p[])
{
    bool found;
    int i;
    int seek;

    for (seek = 1; seek <= n; seek++)
    {
        found = false;

        for (i = 0; i < n; i++)
        {
            if (p[i] == seek)
            {
                found = true;
                break;
            }
        }

        if (!found)
        {
            return false;
        }
    }

    return true;
}

// geompack.C:259-381
inline void d2vec_permute(
    int n,
    double a[],
    int p[])
{
    double a_temp[2];
    int i;
    int iget;
    int iput;
    int istart;

    if (!perm_check(n, p))
    {
        throw std::runtime_error("brae: geompack D2VEC_PERMUTE: the input array is not a permutation "
                                 "(geompack.C:317-324 exits)");
    }

    // Search for the next element of the permutation that has not been used.
    for (istart = 1; istart <= n; istart++)
    {
        if (p[istart-1] < 0)
        {
            continue;
        }
        else if (p[istart-1] == istart)
        {
            p[istart-1] = -p[istart-1];
            continue;
        }
        else
        {
            a_temp[0] = a[0+(istart-1)*2];
            a_temp[1] = a[1+(istart-1)*2];
            iget = istart;

            // Copy the new value into the vacated entry.
            for (;;)
            {
                iput = iget;
                iget = p[iget-1];

                p[iput-1] = -p[iput-1];

                if (iget < 1 || n < iget)
                {
                    throw std::runtime_error("brae: geompack D2VEC_PERMUTE: index out of range "
                                             "(geompack.C:354-359 exits)");
                }

                if (iget == istart)
                {
                    a[0+(iput-1)*2] = a_temp[0];
                    a[1+(iput-1)*2] = a_temp[1];
                    break;
                }
                a[0+(iput-1)*2] = a[0+(iget-1)*2];
                a[1+(iput-1)*2] = a[1+(iget-1)*2];
            }
        }
    }

    // Restore the signs of the entries.
    for (i = 0; i < n; i++)
    {
        p[i] = -p[i];
    }
}

// geompack.C:384-511: an indexed heap sort, ascending in x and then y. A heap sort is not stable, so the order of
// two equal points -- and with it the insertion order -- is this routine's, which is why it is transcribed
inline std::vector<int> d2vec_sort_heap_index_a(
    int n,
    double a[])
{
    double aval[2];
    int i;
    std::vector<int> indx;
    int indxt;
    int ir;
    int j;
    int l;

    if (n < 1)
    {
        return indx;
    }

    if (n == 1)
    {
        indx.assign(1, 1);
        return indx;
    }

    indx = ivec_indicator(n);

    l = n / 2 + 1;
    ir = n;

    for (;;)
    {
        if (1 < l)
        {
            l = l - 1;
            indxt = indx[l-1];
            aval[0] = a[0+(indxt-1)*2];
            aval[1] = a[1+(indxt-1)*2];
        }
        else
        {
            indxt = indx[ir-1];
            aval[0] = a[0+(indxt-1)*2];
            aval[1] = a[1+(indxt-1)*2];
            indx[ir-1] = indx[0];
            ir = ir - 1;

            if (ir == 1)
            {
                indx[0] = indxt;
                break;
            }
        }

        i = l;
        j = l + l;

        while (j <= ir)
        {
            if (j < ir)
            {
                if (a[0+(indx[j-1]-1)*2] < a[0+(indx[j]-1)*2]
                 || (a[0+(indx[j-1]-1)*2] == a[0+(indx[j]-1)*2]
                  && a[1+(indx[j-1]-1)*2] < a[1+(indx[j]-1)*2]))
                {
                    j = j + 1;
                }
            }

            if (aval[0] < a[0+(indx[j-1]-1)*2]
             || (aval[0] == a[0+(indx[j-1]-1)*2]
              && aval[1] < a[1+(indx[j-1]-1)*2]))
            {
                indx[i-1] = indx[j-1];
                i = j;
                j = j + j;
            }
            else
            {
                j = ir + 1;
            }
        }
        indx[i-1] = indxt;
    }

    return indx;
}

// geompack.C:2346-2430
inline void perm_inv(
    int n,
    int p[])
{
    int i;
    int i0;
    int i1;
    int i2;
    int is;

    if (n <= 0)
    {
        throw std::runtime_error("brae: geompack PERM_INV: N = " + std::to_string(n) + " (geompack.C:2372-2378 exits)");
    }

    if (!perm_check(n, p))
    {
        throw std::runtime_error("brae: geompack PERM_INV: the input array is not a permutation "
                                 "(geompack.C:2380-2387 exits)");
    }

    is = 1;

    for (i = 1; i <= n; i++)
    {
        i1 = p[i-1];

        while (i < i1)
        {
            i2 = p[i1-1];
            p[i1-1] = -i2;
            i1 = i2;
        }

        is = -i_sign(p[i-1]);
        p[i-1] = i_sign(is) * std::abs(p[i-1]);
    }

    for (i = 1; i <= n; i++)
    {
        i1 = -p[i-1];

        if (0 <= i1)
        {
            i0 = i;

            for (;;)
            {
                i2 = p[i1-1];
                p[i1-1] = i0;

                if (i2 < 0)
                {
                    break;
                }
                i0 = i1;
                i1 = i2;
            }
        }
    }
}

// geompack.C:632-746: +1 chooses diagonal 0-2, -1 diagonal 1-3, 0 cocircular; tol = 100 d_epsilon, relative to
// the edge lengths
inline int diaedg(
    double x0,
    double y0,
    double x1,
    double y1,
    double x2,
    double y2,
    double x3,
    double y3)
{
    double ca;
    double cb;
    double dx10;
    double dx12;
    double dx30;
    double dx32;
    double dy10;
    double dy12;
    double dy30;
    double dy32;
    double s;
    double tol;
    double tola;
    double tolb;
    int value;

    tol = 100.0 * d_epsilon();

    dx10 = x1 - x0;
    dy10 = y1 - y0;
    dx12 = x1 - x2;
    dy12 = y1 - y2;
    dx30 = x3 - x0;
    dy30 = y3 - y0;
    dx32 = x3 - x2;
    dy32 = y3 - y2;

    tola = tol * d_max(std::fabs(dx10),
                 d_max(std::fabs(dy10),
                 d_max(std::fabs(dx30), std::fabs(dy30))));

    tolb = tol * d_max(std::fabs(dx12),
                 d_max(std::fabs(dy12),
                 d_max(std::fabs(dx32), std::fabs(dy32))));

    ca = dx10 * dx30 + dy10 * dy30;
    cb = dx12 * dx32 + dy12 * dy32;

    if (tola < ca && tolb < cb)
    {
        value = -1;
    }
    else if (ca < -tola && cb < -tolb)
    {
        value = 1;
    }
    else
    {
        tola = d_max(tola, tolb);
        s = (dx10 * dy30 - dx30 * dy10) * cb
          + (dx32 * dy12 - dx12 * dy32) * ca;

        if (tola < s)
        {
            value = -1;
        }
        else if (s < -tola)
        {
            value = 1;
        }
        else
        {
            value = 0;
        }
    }

    return value;
}

// geompack.C:2203-2285: +1 right of, 0 on, -1 left of the directed line v1 -> v2 (shifted dv to the left); the
// tolerance is ABSOLUTE 1e-7 times the largest coordinate difference, which is what decides a near-collinear
// triple on a regular grid
inline int lrline(
    double xu,
    double yu,
    double xv1,
    double yv1,
    double xv2,
    double yv2,
    double dv)
{
    double dx;
    double dxu;
    double dy;
    double dyu;
    double t;
    double tol = 0.0000001;
    double tolabs;
    int value = 0;

    dx = xv2 - xv1;
    dy = yv2 - yv1;
    dxu = xu - xv1;
    dyu = yu - yv1;

    tolabs = tol * d_max(std::fabs(dx),
                   d_max(std::fabs(dy),
                   d_max(std::fabs(dxu),
                   d_max(std::fabs(dyu), std::fabs(dv)))));

    t = dy * dxu - dx * dyu + dv * std::sqrt(dx * dx + dy * dy);

    if (tolabs < t)
    {
        value = 1;
    }
    else if (-tolabs <= t)
    {
        value = 0;
    }
    else if (t < -tolabs)
    {
        value = -1;
    }

    return value;
}

// geompack.C:3450-3628: the boundary edges visible from (x, y), outside the current hull
inline void vbedg(
    double x,
    double y,
    int point_num,
    double point_xy[],
    int tri_num,
    int tri_vert[],
    int tri_nabe[],
    int* ltri,
    int* ledg,
    int* rtri,
    int* redg)
{
    (void)point_num;
    (void)tri_num;
    int a;
    double ax;
    double ay;
    int b;
    double bx;
    double by;
    bool done;
    int e;
    int l;
    int lr;
    int t;

    // Find the rightmost visible boundary edge using links, then possibly leftmost visible boundary edge using
    // triangle neighbor information.
    if (*ltri == 0)
    {
        done = false;
        *ltri = *rtri;
        *ledg = *redg;
    }
    else
    {
        done = true;
    }

    for (;;)
    {
        l = -tri_nabe[3*((*rtri)-1)+(*redg)-1];
        t = l / 3;
        e = 1 + l % 3;
        a = tri_vert[3*(t-1)+e-1];

        if (e <= 2)
        {
            b = tri_vert[3*(t-1)+e];
        }
        else
        {
            b = tri_vert[3*(t-1)+0];
        }

        ax = point_xy[2*(a-1)+0];
        ay = point_xy[2*(a-1)+1];

        bx = point_xy[2*(b-1)+0];
        by = point_xy[2*(b-1)+1];

        lr = lrline(x, y, ax, ay, bx, by, 0.0);

        if (lr <= 0)
        {
            break;
        }

        *rtri = t;
        *redg = e;
    }

    if (done)
    {
        return;
    }

    t = *ltri;
    e = *ledg;

    for (;;)
    {
        b = tri_vert[3*(t-1)+e-1];
        e = i_wrap(e-1, 1, 3);

        while (0 < tri_nabe[3*(t-1)+e-1])
        {
            t = tri_nabe[3*(t-1)+e-1];

            if (tri_vert[3*(t-1)+0] == b)
            {
                e = 3;
            }
            else if (tri_vert[3*(t-1)+1] == b)
            {
                e = 1;
            }
            else
            {
                e = 2;
            }
        }

        a = tri_vert[3*(t-1)+e-1];
        ax = point_xy[2*(a-1)+0];
        ay = point_xy[2*(a-1)+1];

        bx = point_xy[2*(b-1)+0];
        by = point_xy[2*(b-1)+1];

        lr = lrline(x, y, ax, ay, bx, by, 0.0);

        if (lr <= 0)
        {
            break;
        }
    }

    *ltri = t;
    *ledg = e;
}

// geompack.C:2612-2887: swap diagonals until every triangle holding the new vertex i is Delaunay; returns 8 on a
// stack overflow, as geompack does
inline int swapec(
    int i,
    int* top,
    int* btri,
    int* bedg,
    int point_num,
    double point_xy[],
    int tri_num,
    int tri_vert[],
    int tri_nabe[],
    int stack[])
{
    (void)tri_num;
    int a;
    int b;
    int c;
    int e;
    int ee;
    int em1;
    int ep1;
    int f;
    int fm1;
    int fp1;
    int l;
    int r;
    int s;
    int swap;
    int t;
    int tt;
    int u;
    double x;
    double y;

    // Determine whether triangles in stack are Delaunay, and swap diagonal edge of convex quadrilateral if not.
    x = point_xy[2*(i-1)+0];
    y = point_xy[2*(i-1)+1];

    for (;;)
    {
        if (*top <= 0)
        {
            break;
        }

        t = stack[(*top)-1];
        *top = *top - 1;

        if (tri_vert[3*(t-1)+0] == i)
        {
            e = 2;
            b = tri_vert[3*(t-1)+2];
        }
        else if (tri_vert[3*(t-1)+1] == i)
        {
            e = 3;
            b = tri_vert[3*(t-1)+0];
        }
        else
        {
            e = 1;
            b = tri_vert[3*(t-1)+1];
        }

        a = tri_vert[3*(t-1)+e-1];
        u = tri_nabe[3*(t-1)+e-1];

        if (tri_nabe[3*(u-1)+0] == t)
        {
            f = 1;
            c = tri_vert[3*(u-1)+2];
        }
        else if (tri_nabe[3*(u-1)+1] == t)
        {
            f = 2;
            c = tri_vert[3*(u-1)+0];
        }
        else
        {
            f = 3;
            c = tri_vert[3*(u-1)+1];
        }

        swap = diaedg(x,
                      y,
                      point_xy[2*(a-1)+0],
                      point_xy[2*(a-1)+1],
                      point_xy[2*(c-1)+0],
                      point_xy[2*(c-1)+1],
                      point_xy[2*(b-1)+0],
                      point_xy[2*(b-1)+1]);

        if (swap == 1)
        {
            em1 = i_wrap(e - 1, 1, 3);
            ep1 = i_wrap(e + 1, 1, 3);
            fm1 = i_wrap(f - 1, 1, 3);
            fp1 = i_wrap(f + 1, 1, 3);

            tri_vert[3*(t-1)+ep1-1] = c;
            tri_vert[3*(u-1)+fp1-1] = i;
            r = tri_nabe[3*(t-1)+ep1-1];
            s = tri_nabe[3*(u-1)+fp1-1];
            tri_nabe[3*(t-1)+ep1-1] = u;
            tri_nabe[3*(u-1)+fp1-1] = t;
            tri_nabe[3*(t-1)+e-1] = s;
            tri_nabe[3*(u-1)+f-1] = r;

            if (0 < tri_nabe[3*(u-1)+fm1-1])
            {
                *top = *top + 1;
                stack[(*top)-1] = u;
            }

            if (0 < s)
            {
                if (tri_nabe[3*(s-1)+0] == u)
                {
                    tri_nabe[3*(s-1)+0] = t;
                }
                else if (tri_nabe[3*(s-1)+1] == u)
                {
                    tri_nabe[3*(s-1)+1] = t;
                }
                else
                {
                    tri_nabe[3*(s-1)+2] = t;
                }

                *top = *top + 1;

                if (point_num < *top)
                {
                    return 8;
                }

                stack[(*top)-1] = t;
            }
            else
            {
                if (u == *btri && fp1 == *bedg)
                {
                    *btri = t;
                    *bedg = e;
                }

                l = -(3 * t + e - 1);
                tt = t;
                ee = em1;

                while (0 < tri_nabe[3*(tt-1)+ee-1])
                {
                    tt = tri_nabe[3*(tt-1)+ee-1];

                    if (tri_vert[3*(tt-1)+0] == a)
                    {
                        ee = 3;
                    }
                    else if (tri_vert[3*(tt-1)+1] == a)
                    {
                        ee = 1;
                    }
                    else
                    {
                        ee = 2;
                    }
                }

                tri_nabe[3*(tt-1)+ee-1] = l;
            }

            if (0 < r)
            {
                if (tri_nabe[3*(r-1)+0] == t)
                {
                    tri_nabe[3*(r-1)+0] = u;
                }
                else if (tri_nabe[3*(r-1)+1] == t)
                {
                    tri_nabe[3*(r-1)+1] = u;
                }
                else
                {
                    tri_nabe[3*(r-1)+2] = u;
                }
            }
            else
            {
                if (t == *btri && ep1 == *bedg)
                {
                    *btri = u;
                    *bedg = f;
                }

                l = -(3 * u + f - 1);
                tt = u;
                ee = fm1;

                while (0 < tri_nabe[3*(tt-1)+ee-1])
                {
                    tt = tri_nabe[3*(tt-1)+ee-1];

                    if (tri_vert[3*(tt-1)+0] == b)
                    {
                        ee = 3;
                    }
                    else if (tri_vert[3*(tt-1)+1] == b)
                    {
                        ee = 1;
                    }
                    else
                    {
                        ee = 2;
                    }
                }
                tri_nabe[3*(tt-1)+ee-1] = l;
            }
        }
    }
    return 0;
}

// geompack.C:953-1298: the Delaunay triangulation of point_num 2-D points. point_xy is sorted in place and restored
// before the return; tri_vert holds 1-based vertex numbers of the caller's (unsorted) order, counter-clockwise.
// Returns 0, or geompack's error code: 224 two points not "reasonably" distinct, 225 all points collinear,
// 8 a stack overflow
inline int dtris2(
    int point_num,
    double point_xy[],
    int* tri_num,
    int tri_vert[],
    int tri_nabe[])
{
    double cmax;
    int e;
    int error;
    int i;
    std::vector<int> indx;
    int j;
    int k;
    int l;
    int ledg;
    int lr;
    int ltri;
    int m;
    int m1;
    int m2;
    int n;
    int redg;
    int rtri;
    std::vector<int> stackStore(static_cast<std::size_t>(point_num));
    int* stack = stackStore.data();
    int t;
    double tol;
    int top;

    tol = 100.0 * d_epsilon();

    // Sort the vertices by increasing (x,y).
    indx = d2vec_sort_heap_index_a(point_num, point_xy);

    d2vec_permute(point_num, point_xy, indx.data());

    // Make sure that the data points are "reasonably" distinct.
    m1 = 1;

    for (i = 2; i <= point_num; i++)
    {
        m = m1;
        m1 = i;

        k = -1;

        for (j = 0; j <= 1; j++)
        {
            cmax = d_max(std::fabs(point_xy[2*(m-1)+j]),
                         std::fabs(point_xy[2*(m1-1)+j]));

            if (tol * (cmax + 1.0)
                < std::fabs(point_xy[2*(m-1)+j] - point_xy[2*(m1-1)+j]))
            {
                k = j;
                break;
            }
        }

        if (k == -1)
        {
            return 224;
        }
    }

    // Starting from points M1 and M2, search for a third point M that makes a "healthy" triangle (M1,M2,M)
    m1 = 1;
    m2 = 2;
    j = 3;

    for (;;)
    {
        if (point_num < j)
        {
            return 225;
        }

        m = j;

        lr = lrline(point_xy[2*(m-1)+0],
                    point_xy[2*(m-1)+1],
                    point_xy[2*(m1-1)+0],
                    point_xy[2*(m1-1)+1],
                    point_xy[2*(m2-1)+0],
                    point_xy[2*(m2-1)+1],
                    0.0);

        if (lr != 0)
        {
            break;
        }

        j = j + 1;
    }

    // Set up the triangle information for (M1,M2,M), and for any other triangles you created because points were
    // collinear with M1, M2.
    *tri_num = j - 2;

    if (lr == -1)
    {
        tri_vert[3*0+0] = m1;
        tri_vert[3*0+1] = m2;
        tri_vert[3*0+2] = m;
        tri_nabe[3*0+2] = -3;

        for (i = 2; i <= *tri_num; i++)
        {
            m1 = m2;
            m2 = i+1;
            tri_vert[3*(i-1)+0] = m1;
            tri_vert[3*(i-1)+1] = m2;
            tri_vert[3*(i-1)+2] = m;
            tri_nabe[3*(i-2)+0] = -3 * i;
            tri_nabe[3*(i-2)+1] = i;
            tri_nabe[3*(i-1)+2] = i - 1;
        }

        tri_nabe[3*(*tri_num-1)+0] = -3 * (*tri_num) - 1;
        tri_nabe[3*(*tri_num-1)+1] = -5;
        ledg = 2;
        ltri = *tri_num;
    }
    else
    {
        tri_vert[3*0+0] = m2;
        tri_vert[3*0+1] = m1;
        tri_vert[3*0+2] = m;
        tri_nabe[3*0+0] = -4;

        for (i = 2; i <= *tri_num; i++)
        {
            m1 = m2;
            m2 = i+1;
            tri_vert[3*(i-1)+0] = m2;
            tri_vert[3*(i-1)+1] = m1;
            tri_vert[3*(i-1)+2] = m;
            tri_nabe[3*(i-2)+2] = i;
            tri_nabe[3*(i-1)+0] = -3 * i - 3;
            tri_nabe[3*(i-1)+1] = i - 1;
        }

        tri_nabe[3*(*tri_num-1)+2] = -3 * (*tri_num);
        tri_nabe[3*0+1] = -3 * (*tri_num) - 2;
        ledg = 2;
        ltri = 1;
    }

    // Insert the vertices one at a time from outside the convex hull, determine visible boundary edges, and apply
    // diagonal edge swaps until Delaunay triangulation of vertices (so far) is obtained.
    top = 0;

    for (i = j+1; i <= point_num; i++)
    {
        m = i;
        m1 = tri_vert[3*(ltri-1)+ledg-1];

        if (ledg <= 2)
        {
            m2 = tri_vert[3*(ltri-1)+ledg];
        }
        else
        {
            m2 = tri_vert[3*(ltri-1)+0];
        }

        lr = lrline(point_xy[2*(m-1)+0],
                    point_xy[2*(m-1)+1],
                    point_xy[2*(m1-1)+0],
                    point_xy[2*(m1-1)+1],
                    point_xy[2*(m2-1)+0],
                    point_xy[2*(m2-1)+1],
                    0.0);

        if (0 < lr)
        {
            rtri = ltri;
            redg = ledg;
            ltri = 0;
        }
        else
        {
            l = -tri_nabe[3*(ltri-1)+ledg-1];
            rtri = l / 3;
            redg = (l % 3) + 1;
        }

        vbedg(point_xy[2*(m-1)+0],
              point_xy[2*(m-1)+1],
              point_num,
              point_xy,
              *tri_num,
              tri_vert,
              tri_nabe,
              &ltri,
              &ledg,
              &rtri,
              &redg);

        n = *tri_num + 1;
        l = -tri_nabe[3*(ltri-1)+ledg-1];

        for (;;)
        {
            t = l / 3;
            e = (l % 3) + 1;
            l = -tri_nabe[3*(t-1)+e-1];
            m2 = tri_vert[3*(t-1)+e-1];

            if (e <= 2)
            {
                m1 = tri_vert[3*(t-1)+e];
            }
            else
            {
                m1 = tri_vert[3*(t-1)+0];
            }

            *tri_num = *tri_num + 1;
            tri_nabe[3*(t-1)+e-1] = *tri_num;
            tri_vert[3*(*tri_num-1)+0] = m1;
            tri_vert[3*(*tri_num-1)+1] = m2;
            tri_vert[3*(*tri_num-1)+2] = m;
            tri_nabe[3*(*tri_num-1)+0] = t;
            tri_nabe[3*(*tri_num-1)+1] = *tri_num - 1;
            tri_nabe[3*(*tri_num-1)+2] = *tri_num + 1;
            top = top + 1;

            if (point_num < top)
            {
                return 8;
            }

            stack[top-1] = *tri_num;

            if (t == rtri && e == redg)
            {
                break;
            }
        }

        tri_nabe[3*(ltri-1)+ledg-1] = -3 * n - 1;
        tri_nabe[3*(n-1)+1] = -3 * (*tri_num) - 2;
        tri_nabe[3*(*tri_num-1)+2] = -l;
        ltri = n;
        ledg = 2;

        error = swapec(m, &top, &ltri, &ledg, point_num, point_xy, *tri_num, tri_vert, tri_nabe, stack);

        if (error != 0)
        {
            return error;
        }
    }

    // Now account for the sorting that we did.
    for (i = 0; i < 3; i++)
    {
        for (j = 0; j < *tri_num; j++)
        {
            tri_vert[i+j*3] = indx[static_cast<std::size_t>(tri_vert[i+j*3] - 1)];
        }
    }

    perm_inv(point_num, indx.data());

    d2vec_permute(point_num, point_xy, indx.data());

    return 0;
}

} // namespace geompack
} // namespace brae
