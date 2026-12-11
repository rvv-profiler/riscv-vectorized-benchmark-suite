/*************************************************************************
* Vectorized Axpy Kernel
* Author: Jesus Labarta
* Barcelona Supercomputing Center
*************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>

#ifdef USE_RISCV_VECTOR
#include <riscv_vector.h>
#include "../../common/vector_defines.h"
#include "../../../rave-ext/build/interfaces/rave_user_events.h"
#endif

#ifndef USE_RISCV_VECTOR

void axpy_serial(double a, double *dx, double *dy, int n) {
   int i;
   for (i=0; i<n; i++) {
      dy[i] += a*dx[i];
   }
}

#else

void axpy_vector(double a, double *dx, double *dy, int n) {
  int i;

  rave_begin_region("KERNEL");
  long gvl = _MMR_VSETVL_E64M1(n);
  
  for (i = 0; i < n;) {
    gvl = _MMR_VSETVL_E64M1(n - i);
    vfloat64m1_t v_dx = _MM_LOAD_f64(&dx[i], gvl);
    vfloat64m1_t v_dy = _MM_LOAD_f64(&dy[i], gvl);
    vfloat64m1_t v_res = _MM_MACC_VF_f64(v_dy, a, v_dx, gvl);
    _MM_STORE_f64(&dy[i], v_res, gvl);

    i += gvl;
  }
  rave_end_region("KERNEL");
}

#endif