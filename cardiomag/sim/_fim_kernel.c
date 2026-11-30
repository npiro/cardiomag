/* Anisotropic eikonal on tetrahedra (see fim.py for the maths): label-correcting solver ordered by arrival
 * time (binary heap, stale entries skipped, nodes re-queued whenever their time decreases), with the exact
 * face / edge / vertex local updates of Fu, Kirby & Whitaker (2013). Compiled on first use by fim.py. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { double k; int64_t v; } item;
typedef struct { item *a; int64_t n, cap; } heap;

static int hpush(heap *h, double k, int64_t v) {
    if (h->n == h->cap) {
        int64_t cap = h->cap ? 2 * h->cap : 4096;
        item *a = (item *)realloc(h->a, (size_t)cap * sizeof(item));
        if (!a) return -1;
        h->a = a; h->cap = cap;
    }
    int64_t i = h->n++;
    while (i > 0) {
        int64_t p = (i - 1) / 2;
        if (h->a[p].k <= k) break;
        h->a[i] = h->a[p]; i = p;
    }
    h->a[i].k = k; h->a[i].v = v;
    return 0;
}

static item hpop(heap *h) {
    item top = h->a[0], last = h->a[--h->n];
    if (h->n == 0) return top;
    int64_t i = 0;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && h->a[c + 1].k < h->a[c].k) c++;
        if (h->a[c].k >= last.k) break;
        h->a[i] = h->a[c]; i = c;
    }
    h->a[i] = last;
    return top;
}

static inline double dot3(const double *u, const double *v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }

/* T_u + |a|_M, a = x_target - x_u, M = al I + be f f^T */
static inline double upd_vertex(double Tu, const double *a, double al, double be, const double *f) {
    if (!isfinite(Tu)) return INFINITY;
    double fa = dot3(a, f), d2 = al * dot3(a, a) + be * fa * fa;
    return Tu + sqrt(d2 > 0 ? d2 : 0);
}

/* interior minimum over the segment x_w + lam (x_u - x_w); a = x_target - x_w, e = x_u - x_w */
static inline double upd_edge(double Tu, double Tw, const double *a, const double *e, double al, double be,
                              const double *f) {
    if (!isfinite(Tu) || !isfinite(Tw)) return INFINITY;
    double fe = dot3(e, f), fa = dot3(a, f);
    double q = al * dot3(e, e) + be * fe * fe, bb = al * dot3(e, a) + be * fe * fa;
    double aMa = al * dot3(a, a) + be * fa * fa;
    if (!(q > 0)) return INFINITY;
    double t = Tu - Tw, s = t * t / q;
    if (!(s < 1.0)) return INFINITY;
    double r = aMa - bb * bb / q;
    if (r < 0) r = 0;
    double d = sqrt(r / (1.0 - s)), lam = (bb - d * t) / q;
    if (!(lam > 0.0 && lam < 1.0)) return INFINITY;
    return Tw + lam * t + d;
}

/* interior minimum over the triangle x_d + l1 e1 + l2 e2; a = x_target - x_d */
static inline double upd_face(double Tb, double Tc, double Td, const double *a, const double *e1, const double *e2,
                              double al, double be, const double *f) {
    if (!isfinite(Tb) || !isfinite(Tc) || !isfinite(Td)) return INFINITY;
    double f1 = dot3(e1, f), f2 = dot3(e2, f), fa = dot3(a, f);
    double Q11 = al * dot3(e1, e1) + be * f1 * f1, Q12 = al * dot3(e1, e2) + be * f1 * f2;
    double Q22 = al * dot3(e2, e2) + be * f2 * f2;
    double b1 = al * dot3(e1, a) + be * f1 * fa, b2 = al * dot3(e2, a) + be * f2 * fa;
    double aMa = al * dot3(a, a) + be * fa * fa;
    double det = Q11 * Q22 - Q12 * Q12;
    if (!(det > 0)) return INFINITY;
    double t1 = Tb - Td, t2 = Tc - Td;
    double s = (Q22 * t1 * t1 - 2 * Q12 * t1 * t2 + Q11 * t2 * t2) / det;
    if (!(s < 1.0)) return INFINITY;
    double bQb = (Q22 * b1 * b1 - 2 * Q12 * b1 * b2 + Q11 * b2 * b2) / det;
    double r = aMa - bQb;
    if (r < 0) r = 0;
    double d = sqrt(r / (1.0 - s)), y1 = b1 - d * t1, y2 = b2 - d * t2;
    double l1 = (Q22 * y1 - Q12 * y2) / det, l2 = (Q11 * y2 - Q12 * y1) / det;
    if (!(l1 > 0 && l2 > 0 && l1 + l2 < 1)) return INFINITY;
    return Td + l1 * t1 + l2 * t2 + d;
}

static const int FC[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};

static inline void sub3(double *o, const double *p, const double *q) { o[0] = p[0] - q[0]; o[1] = p[1] - q[1]; o[2] = p[2] - q[2]; }

static double tet_update(const double *x, const int64_t *v, int ai, const double *T, double al, double be,
                         const double *f) {
    int bi = FC[ai][0], ci = FC[ai][1], di = FC[ai][2];
    const double *xa = x + 3 * v[ai], *xb = x + 3 * v[bi], *xc = x + 3 * v[ci], *xd = x + 3 * v[di];
    double Tb = T[v[bi]], Tc = T[v[ci]], Td = T[v[di]];
    double ad[3], ab[3], ac[3], bd[3], cd[3], bc[3];
    sub3(ad, xa, xd); sub3(ab, xa, xb); sub3(ac, xa, xc); sub3(bd, xb, xd); sub3(cd, xc, xd); sub3(bc, xb, xc);
    double best = upd_face(Tb, Tc, Td, ad, bd, cd, al, be, f), c;
    if (best < INFINITY) return best;      /* convex objective: an interior stationary point is the global min */
    if ((c = upd_edge(Tb, Tc, ac, bc, al, be, f)) < best) best = c;
    if ((c = upd_edge(Tb, Td, ad, bd, al, be, f)) < best) best = c;
    if ((c = upd_edge(Tc, Td, ad, cd, al, be, f)) < best) best = c;
    if ((c = upd_vertex(Tb, ab, al, be, f)) < best) best = c;
    if ((c = upd_vertex(Tc, ac, al, be, f)) < best) best = c;
    if ((c = upd_vertex(Td, ad, al, be, f)) < best) best = c;
    return best;
}

static double tri_update(const double *x, const int64_t *v, int ai, const double *T, double al) {
    static const int TC[3][2] = {{1, 2}, {0, 2}, {0, 1}};
    static const double zero[3] = {0, 0, 0};
    int bi = TC[ai][0], ci = TC[ai][1];
    const double *xa = x + 3 * v[ai], *xb = x + 3 * v[bi], *xc = x + 3 * v[ci];
    double Tb = T[v[bi]], Tc = T[v[ci]];
    double ab[3], ac[3], bc[3];
    sub3(ab, xa, xb); sub3(ac, xa, xc); sub3(bc, xb, xc);
    double best = upd_edge(Tb, Tc, ac, bc, al, 0.0, zero), c;
    if ((c = upd_vertex(Tb, ab, al, 0.0, zero)) < best) best = c;
    if ((c = upd_vertex(Tc, ac, al, 0.0, zero)) < best) best = c;
    return best;
}

/* Returns the number of node pops (>= 0), or -1 on allocation failure. T (n) holds the stimuli on entry
 * (inf elsewhere) and the arrival times on exit. al/be per tet (NaN: element excluded). */
int64_t fim_solve(int64_t n, const double *x,
                  int64_t m, const int64_t *tets, const double *al, const double *be, const double *f,
                  const int64_t *tptr, const int64_t *tid,
                  int64_t k, const int64_t *tris, const int64_t *rptr, const int64_t *rid,
                  int64_t ne, const int64_t *edges, const int64_t *eptr, const int64_t *eid,
                  double a_fast, double *T, double tol) {
    heap h = {0};
    int64_t pops = 0;
    double s_fast = sqrt(a_fast);
    (void)m; (void)k; (void)ne;
    for (int64_t i = 0; i < n; i++)
        if (isfinite(T[i]) && hpush(&h, T[i], i)) { free(h.a); return -1; }
    while (h.n) {
        item it = hpop(&h);
        int64_t v = it.v;
        if (it.k > T[v]) continue;                                   /* stale entry */
        pops++;
        for (int64_t q = tptr[v]; q < tptr[v + 1]; q++) {
            int64_t t = tid[q];
            if (!(al[t] == al[t])) continue;                          /* excluded element */
            const int64_t *vs = tets + 4 * t;
            for (int ai = 0; ai < 4; ai++) {
                int64_t u = vs[ai];
                if (u == v) continue;
                double mo = INFINITY;                                 /* cannot improve u if it precedes its face */
                for (int j = 0; j < 4; j++) if (j != ai && T[vs[j]] < mo) mo = T[vs[j]];
                if (T[u] <= mo) continue;
                double c = tet_update(x, vs, ai, T, al[t], be[t], f + 3 * t);
                if (c < T[u] - tol) { T[u] = c; if (hpush(&h, c, u)) { free(h.a); return -1; } }
            }
        }
        for (int64_t q = rptr[v]; q < rptr[v + 1]; q++) {
            const int64_t *vs = tris + 3 * rid[q];
            for (int ai = 0; ai < 3; ai++) {
                int64_t u = vs[ai];
                if (u == v) continue;
                double c = tri_update(x, vs, ai, T, a_fast);
                if (c < T[u] - tol) { T[u] = c; if (hpush(&h, c, u)) { free(h.a); return -1; } }
            }
        }
        for (int64_t q = eptr[v]; q < eptr[v + 1]; q++) {
            const int64_t *vs = edges + 2 * eid[q];
            int64_t u = vs[0] == v ? vs[1] : vs[0];
            double d[3];
            sub3(d, x + 3 * u, x + 3 * v);
            double c = T[v] + sqrt(dot3(d, d)) * s_fast;
            if (c < T[u] - tol) { T[u] = c; if (hpush(&h, c, u)) { free(h.a); return -1; } }
        }
    }
    free(h.a);
    return pops;
}
