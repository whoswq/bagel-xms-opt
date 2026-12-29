// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/wide_store.h>
#include <src/cc/wide.h>
#include <src/cc/wide_diis.h>
#include <src/cc/solver.h>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bagel { namespace cc { namespace wide {

// The caller owns t and r, which may themselves be file-backed. No BLAS
// dimension is formed from the full number of amplitudes. If provided,
// shared_history contains all history columns. Its last two columns
// may overlap the beginning of the residual workspace.
template<class Residual>
void iterate_wide(Engine& engine,const Data& d,const Options& opt,double* t,double* r,
                  size_t ram_words,const std::string& scratch_dir,Solution& sol,Residual residual,
                  double* shared_history=nullptr) {
  using namespace std;
  const size_t o=d.o,v=d.v;
  const int depth=opt.history;
  if (!o || !v || !d.eps || !d.ovov || !t || !r || t==r || depth<1 || depth>16)
    throw invalid_argument("Invalid wide CCSD inputs or DIIS depth");
  const size_t limit=numeric_limits<ptrdiff_t>::max()/sizeof(double);
  if (o>limit/v || (o*v)>(limit-o*v)/(o*v))
    throw length_error("Wide CCSD amplitude size overflow");
  const size_t x=o*v,n=x+x*x,rows=o*x,columns=2*depth,packed=history_length(o,v);
  if (packed>limit/columns) throw length_error("Wide CCSD history size overflow");
  const double* eps=d.eps;
  if (!all_of(eps,eps+o+v,[](double e){return isfinite(e);}) ||
      !(*min_element(eps+o,eps+o+v)-*max_element(eps,eps+o)>1.e-10))
    throw runtime_error("Wide CCSD singular denominator or invalid RHF gap");

  // Adjacent columns hold an error and its Jacobi candidate. Partial
  // histories use the first slots, so populate these in RAM first.
  const size_t hot=min(columns,ram_words/packed);
  if (shared_history && hot!=columns)
    throw invalid_argument("Shared CCSD history requires all DIIS columns in RAM");
  Storage ram(shared_history ? 0 : hot*packed,false,scratch_dir),disk((columns-hot)*packed,true,scratch_dir);
  diis_detail::Columns history;
  auto& errors=history.errors;
  auto& candidates=history.candidates;
  constexpr size_t chunk=4096;
  const size_t strip=max(size_t(1),chunk/v);
  cout << "CC_WIDE_DIIS history=" << depth << " ram_vectors=" << hot << " disk_vectors=" << columns-hot
       << " vector_words=" << packed
       << " ram_bytes=" << hot*packed*sizeof(double) << " disk_bytes=" << (columns-hot)*packed*sizeof(double)
       << " chunk_words=" << chunk << " shared_history=" << bool(shared_history) << endl;

  fill_n(t,x,0.);
  #pragma omp parallel for schedule(static) if(n>=16384)
  for (size_t row=0;row<rows;++row) {
    const size_t i=row/x,j=row/v%o,a=row%v;
    const double e=eps[i]+eps[j]-eps[o+a];
    const double* direct=d.ovov+(i*v+a)*x+j*v;
    #pragma omp simd
    for (size_t b=0;b<v;++b)
      t[x+row*v+b]=direct[b]/(e-eps[o+b]);
  }

  double gram[16*16]={},weights[16],previous=0.;
  engine.begin_ccsd(d,opt.iteration_moduli);
  const bool reuse=shared_history && !engine.device_residual();
  int history_count=0;
  for (int iter=0;iter<opt.maxiter;++iter) {
    const int slot=history_count%depth,size=min(history_count+1,depth);
    if (!history_count)
      history.reset(depth,packed,hot,shared_history ? shared_history : ram.data(),disk.data());
    else if (reuse && history_count>=depth) history.recycle(slot,packed);
    residual(engine,d,t,r);
    double *candidate=candidates[slot],*error=errors[slot];
    for (size_t ia=0;ia<x;++ia) {
      candidate[ia]=r[ia]/(eps[ia/v]-eps[o+ia%v]);
      error[ia]=candidate[ia]-t[ia];
    }
    double column[16]={},corr=0.;
    for (int h=0;h<size;++h)
      for (size_t ia=0;ia<x;++ia) column[h]+=error[ia]*errors[h][ia];

    // Consume each strip of the newest error immediately. Stream through
    // older errors once to update just one symmetric Gram row and column.
    #pragma omp parallel for collapse(2) schedule(static) reduction(+:corr,column[:16]) if(n>=16384)
    for (size_t ij=0;ij<o*o;++ij) for (size_t first=0;first<v;first+=strip) {
      const size_t i=ij/o,j=ij%o;
      if (j>i) continue;
      const size_t offset=diis_detail::offset(o,v,i,j);
      const size_t last=min(first+strip,v);
      const bool diagonal=i==j;
      for (size_t a=first;a<last;++a) {
        const double e=eps[i]+eps[j]-eps[o+a];
        const double* direct=d.ovov+(i*v+a)*x+j*v;
        // Pair symmetry (ib|ja) = (ja|ib) keeps both b traversals contiguous.
        const double* exchange=d.ovov+(j*v+a)*x+i*v;
        const size_t row=offset+(diagonal ? pairs(a) : a*v);
        const size_t stop=diagonal ? a+1 : v;
        #pragma omp simd reduction(+:corr)
        for (size_t b=0;b<stop;++b) {
          const size_t k=x+(ij*v+a)*v+b,p=row+b;
          const double weight=diagonal && a==b ? 1. : 2.;
          candidate[p]=r[k]/(e-eps[o+b]);
          error[p]=candidate[p]-t[k];
          corr+=weight*(2*direct[b]-exchange[b])*(t[k]+t[i*v+a]*t[j*v+b]);
        }
      }
      for (int h=0;h<size;++h) {
        double dot=0.,unique=0.;
        if (diagonal) {
          for (size_t a=first;a<last;++a) {
            const size_t row=offset+pairs(a);
            #pragma omp simd reduction(+:dot)
            for (size_t b=0;b<a;++b) dot+=error[row+b]*errors[h][row+b];
            unique+=error[row+a]*errors[h][row+a];
          }
        } else {
          #pragma omp simd reduction(+:dot)
          for (size_t k=offset+first*v;k<offset+last*v;++k) dot+=error[k]*errors[h][k];
        }
        column[h]+=2.*dot+unique;
      }
    }
    for (int h=0;h<size;++h) {
      if (!isfinite(column[h])) throw runtime_error("Wide CCSD nonfinite DIIS product");
      gram[h*depth+slot]=gram[slot*depth+h]=column[h];
    }
    const double norm=sqrt(column[slot]),delta=corr-previous;
    if (!isfinite(corr) || !isfinite(norm) || !isfinite(delta))
      throw runtime_error("Wide CCSD nonfinite iterate");
    ostringstream line;
    line << setprecision(15) << "CC_ITER step=" << iter+1 << " corr=" << corr
         << " delta=" << delta << " norm=" << norm;
    cout << line.str() << endl;
    const bool converged=iter && abs(delta)<opt.threshold && norm<opt.norm_threshold;
    if (engine.refine(norm,opt.norm_threshold,converged)) {
      history_count=0;
      continue;
    }
    if (converged) {
      engine.end_ccsd();
      sol.corr=corr;
      sol.iterations=iter+1;
      return;
    }
    ++history_count;
    previous=corr;
    diis(size,slot,depth,gram,weights);
    auto mix=[&](double* dst,size_t start,size_t count) {
      fill_n(dst,count,0.);
      for (int h=0;h<size;++h) {
        const double w=weights[h];
        if (!w) continue;
        #pragma omp simd
        for (size_t k=0;k<count;++k) dst[k]+=w*candidates[h][start+k];
      }
    };
    mix(t,0,x);
    // Transpose the live strip into its partner while still in cache.
    // Each thread owns disjoint rows and the corresponding partner columns.
    #pragma omp parallel for collapse(2) schedule(static) if(n>=16384)
    for (size_t ij=0;ij<o*o;++ij) for (size_t first=0;first<v;first+=strip) {
      const size_t i=ij/o,j=ij%o;
      if (j>i) continue;
      const size_t last=min(v,first+strip);
      double* dst=t+x+ij*v*v;
      const size_t offset=diis_detail::offset(o,v,i,j);
      if (i==j) {
        for (size_t a=first;a<last;++a) {
          mix(dst+a*v,offset+pairs(a),a+1);
          for (size_t b=0;b<a;++b) dst[b*v+a]=dst[a*v+b];
        }
        continue;
      }
      mix(dst+first*v,offset+first*v,(last-first)*v);
      double* partner=t+x+(j*o+i)*v*v;
      for (size_t a0=first;a0<last;a0+=32)
        for (size_t b=0;b<v;++b)
          for (size_t a=a0;a<min(a0+32,last);++a) partner[b*v+a]=dst[a*v+b];
    }
  }
  throw runtime_error("CCSD did not converge. Skipping triples");
}

} } }
