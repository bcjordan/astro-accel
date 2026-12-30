#include "expanding_arc.h"

template <typename T> static void score(ARC_ARGS(T)) {
  if (!valid_window(dt, frames, count))
    return;
#pragma omp parallel for schedule(static) if (count >= 16)
  for (int k = 0; k < count; ++k) {
    Sector<T> s[sectors];
    Arc<T> results[sectors];
    for (int i = 0; i < sectors; ++i)
      s[i] = score_sector(psi, phi, dt, cosine, sine, bank + 5 * k, frames, i);
    for (int i = 0; i < sectors; ++i)
      results[i] = best_width(s, i);
    store_best(results, k, snr, fraction, width, start);
  }
}

extern "C" void expanding_arc_f64(ARC_ARGS(double)) { score(ARC_INPUTS); }
extern "C" void expanding_arc_f32(ARC_ARGS(float)) { score(ARC_INPUTS); }
