// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cmath>

namespace bagel {
namespace casopt {
// Common projected RFO solve after eigendecomposition. u holds eigenvectors
// by column, mu is ascending. gt and xeig are m-element scratch arrays.
// Preserve the host bisection order and hard-case conventions on CUDA.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void solve_projected_rfo(int m,const double* u,const double* mu,const double* prod,
                                double max_step,double* gt,double* xeig,double* vec,
                                double& lambda_out,double& eps_out,double& step_out) {
  double g2 = 0.0;
  for (int k = 0; k < m; ++k) {
    double s = 0.0;
    for (int i = 0; i < m; ++i) s += u[i+m*k] * prod[i];
    gt[k] = s;
    g2 += s * s;
  }
  const double gnorm = std::sqrt(g2);
  const double mu_min = mu[0];
  if (gnorm <= 1.0e-30) {
    if (mu_min < -1.0e-12) {
      // Strict zero-gradient negative-curvature hard case: step along u_0 to trust boundary
      const double delta = max_step;
      for (int i = 0; i < m; ++i) vec[i] = delta * u[i];
      lambda_out = 1.0;
      eps_out = mu_min;
      step_out = delta;
      return;
    }
    for (int i = 0; i < m; ++i) vec[i] = 0.0;
    lambda_out = 1.0;
    eps_out = 0.0;
    step_out = 0.0;
    return;
  }

  const double alpha_min = std::fmax(0.0, -mu_min);
  const double delta = max_step;

  // Helper: given alpha > alpha_min, compute ||x(alpha)||_2 and -g^T x(alpha)
  auto eval_alpha = [&](const double alpha, double& xnorm_out, double& mgx_out) {
    double x2 = 0.0;
    double mgx = 0.0;
    for (int k = 0; k < m; ++k) {
      const double d = mu[k] + alpha;
      if (d <= 1.0e-30) {
        if (std::fabs(gt[k]) > 0.0) {
          xnorm_out = 1.0e300;
          mgx_out = 1.0e300;
          return;
        }
        continue;
      }
      const double xk = -gt[k] / d;
      x2 += xk * xk;
      mgx += gt[k] * gt[k] / d;
    }
    xnorm_out = std::sqrt(x2);
    mgx_out = mgx;
  };

  // 1. Check for exact/near hard case at mu_min < 0 (gt near zero on lowest eigenspace)
  const double deg_tol = 1.0e-10 * std::fmax(1.0, std::fabs(mu[m - 1]));
  double gt_low2 = 0.0;
  for (int k = 0; k < m; ++k) {
    if (mu[k] <= mu_min + deg_tol) gt_low2 += gt[k] * gt[k];
  }
  bool hard_case = false;
  if (mu_min < -1.0e-12 && std::sqrt(gt_low2) <= 1.0e-9 * gnorm) {
    double xperp2 = 0.0;
    for (int k = 0; k < m; ++k) {
      if (mu[k] > mu_min + deg_tol) {
        const double d = mu[k] + alpha_min;
        const double xk = -gt[k] / d;
        xperp2 += xk * xk;
      }
    }
    if (std::sqrt(xperp2) < delta) {
      hard_case = true;
    }
  }

  for (int k=0;k<m;++k) xeig[k]=0.;
  double alpha = 0.0;
  double mgx = 0.0;

  if (hard_case) {
    // Exact saddle-point escape along negative curvature eigenvector u_0
    alpha = alpha_min;
    double xperp2 = 0.0;
    for (int k = 0; k < m; ++k) {
      if (mu[k] > mu_min + deg_tol) {
        const double d = mu[k] + alpha;
        xeig[k] = -gt[k] / d;
        xperp2 += xeig[k] * xeig[k];
        mgx += gt[k] * gt[k] / d;
      }
    }
    const double tau = std::sqrt(std::fmax(0.0, delta * delta - xperp2));
    xeig[0] = (gt[0] > 0.0) ? -tau : tau;
    mgx += std::fabs(gt[0]) * tau;
  } else {
    // 2. Solve unconstrained RFO (lambda = 1): phi1(alpha) = alpha - sum_k gt_k^2 / (mu_k + alpha) = 0
    double lo = alpha_min;
    double hi = alpha_min + gnorm + 1.0;
    for (int expand = 0; expand < 30; ++expand) {
      double xn = 0.0, mg = 0.0;
      eval_alpha(hi, xn, mg);
      if (hi - mg > 0.0) break;
      hi = alpha_min + 2.0 * (hi - alpha_min) + gnorm;
    }
    for (int it = 0; it < 70; ++it) {
      const double mid = 0.5 * (lo + hi);
      double xn = 0.0, mg = 0.0;
      eval_alpha(mid, xn, mg);
      if (mid - mg < 0.0) lo = mid;
      else hi = mid;
    }
    const double alpha_rfo = 0.5 * (lo + hi);
    double xnorm_rfo = 0.0, mgx_rfo = 0.0;
    eval_alpha(alpha_rfo, xnorm_rfo, mgx_rfo);

    if (xnorm_rfo <= delta) {
      alpha = alpha_rfo;
      mgx = mgx_rfo;
    } else {
      // 3. Enforce trust radius ||x(alpha)||_2 = delta via monotonic bisection on [alpha_rfo, hi_tr]
      double lo_tr = alpha_rfo;
      double hi_tr = std::fmax(alpha_rfo * 2.0 + 1.0e-12, alpha_min + gnorm / delta);
      for (int expand = 0; expand < 30; ++expand) {
        double xn = 0.0, mg = 0.0;
        eval_alpha(hi_tr, xn, mg);
        if (xn <= delta) break;
        hi_tr = alpha_min + 2.0 * (hi_tr - alpha_min);
      }
      for (int it = 0; it < 70; ++it) {
        const double mid = 0.5 * (lo_tr + hi_tr);
        double xn = 0.0, mg = 0.0;
        eval_alpha(mid, xn, mg);
        if (xn > delta) lo_tr = mid;
        else hi_tr = mid;
      }
      alpha = 0.5 * (lo_tr + hi_tr);
      double xn_final = 0.0;
      eval_alpha(alpha, xn_final, mgx);
    }

    for (int k = 0; k < m; ++k) {
      const double d = mu[k] + alpha;
      xeig[k] = (d > 1.0e-30) ? (-gt[k] / d) : 0.0;
    }
  }

  // Transform back to Krylov basis: vec_ = U * xeig
  double x2 = 0.0;
  for (int i = 0; i < m; ++i) {
    double s = 0.0;
    for (int k = 0; k < m; ++k) s += u[i+m*k] * xeig[k];
    vec[i] = s;
    x2 += s * s;
  }
  step_out = std::sqrt(x2);

  // Exact RFO lambda >= 1 and epsilon = -alpha / lambda so -lambda * epsilon == alpha
  if (mgx > 1.0e-30 && alpha > mgx) {
    lambda_out = std::fmax(1.0, std::sqrt(alpha / mgx));
  } else {
    lambda_out = 1.0;
  }
  eps_out = -alpha / lambda_out;
}
} // namespace casopt
} // namespace bagel
