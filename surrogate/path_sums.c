/* Inner loop of the rough Bergomi label generator.  gcc -O3 -march=native -ffast-math -shared -fPIC -o path_sums.so path_sums.c -lm
   For paths p and both signs: V_0 = 1, V_i = exp(eta s Y_i - drift_i); A = sum sqrt(V_{i-1}) s dW_i, Q = sum V_{i-1} dt up to each maturity index.
   Y, dW are (m, n) float32; out A, Q are (2 m, nt) float64, sign + first.  xi scales out: A ~ sqrt(xi), Q ~ xi. */
#include <math.h>
void path_sums(const float *Y, const float *dW, const float *drift, float eta, float dt, int m, int n,
               const int *ix, int nt, double *A, double *Q) {
  for (int p = 0; p < m; p++) {
    const float *y = Y + (long)p * n, *w = dW + (long)p * n;
    for (int sg = 0; sg < 2; sg++) {
      const float he = (sg ? -0.5f : 0.5f) * eta, s = sg ? -1.f : 1.f;
      double a = s * w[0], q = dt;                       /* first cell: V = 1 */
      double *Ap = A + ((long)sg * m + p) * nt, *Qp = Q + ((long)sg * m + p) * nt;
      int i = 1;
      for (int j = 0; j < nt; j++) {
        float sa = 0.f, sq = 0.f;
        for (int k = i; k < ix[j]; k++) {
          float r = expf(he * y[k - 1] - 0.5f * drift[k - 1]);   /* sqrt(V_k) */
          sa += r * w[k]; sq += r * r;
        }
        a += (double)s * sa; q += (double)sq * dt;
        if (ix[j] > i) i = ix[j];
        Ap[j] = a; Qp[j] = q;
      }
    }
  }
}
