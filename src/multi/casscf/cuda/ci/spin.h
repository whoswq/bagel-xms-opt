// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

namespace bagel { namespace gpu {

// Host pointers. Each target string maps to sign*(source+1) or zero.
// Maps contains all (i,j) alpha lookups followed by (j,i) beta lookups.
void ci_spin_expectations(int na,int nb,int pairs,int states,double diagonal,
                          const int* maps,const double* roots,double* expectations);

} }
