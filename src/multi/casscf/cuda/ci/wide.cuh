// SPDX-License-Identifier: GPL-3.0-or-later
// One GPU graph in pair-major order, shared by all states.
#pragma once
#include "graph_base.cuh"
namespace wide {
constexpr unsigned mask=(1u<<22)-1;

struct Map {
  const unsigned *off,*link;
  const unsigned char* high;
  const double* lut;
  __device__ double value(unsigned t) const {
    return lut[(link[t]>>22)|((high[t]&127)<<10)];
  }
};

// Verify every ordered generator against the loaded table. Matching the
// dimensions and total edge count alone cannot establish the CSF ordering.
__global__ void verify(Map graph,int rows,int start,int count,int pair,bool reverse,
                       const uint64_t* offsets,const uint32_t* columns,const double* values,
                       int* mismatch) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  const int r=pair*rows+start+i;
  const uint64_t end=offsets[i+1]-offsets[0];
  uint64_t k=offsets[i]-offsets[0];
  for (unsigned j=graph.off[r];j<graph.off[r+1];++j) {
    if (bool(graph.high[j]&128)!=reverse) continue;
    if (k>=end || columns[k]!=(graph.link[j]&mask) ||
        !(fabs(values[k]-graph.value(j))<=1.e-12*fmax(1.,fabs(graph.value(j))))) {
      atomicExch(mismatch,1);
      return;
    }
    ++k;
  }
  if (k!=end) atomicExch(mismatch,1);
}

template<bool Write>
__global__ void expand(int n,int rows,const uint64_t* csf,guga::Tables t,const guga::Pair* pair,
                       unsigned* off,unsigned* links,unsigned char* high) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int a=blockIdx.y,x=a*rows+r;
  const auto [p,q,pp,qq]=pair[a];
  const uint64_t code=csf[r];
  const unsigned s=code&16383,d=(code>>14)&16383;
  const int l=((s>>p)&1)+2*((d>>p)&1),h=((s>>q)&1)+2*((d>>q)&1);
  unsigned pos=Write ? off[x] : 0;
  if (p==q) {
    if (l) {
      if (Write) { links[pos]=r|(unsigned(l)<<22); high[pos]=0; }
      ++pos;
    }
  } else {
    const int before=__popc(s&((1<<p)-1)),mid=__popc(s&((1<<q)-(2<<p)));
    int occ=0;
    if (Write)
      for (int j=n-1;j>=0;--j) occ=3*occ+((s>>j)&1)+2*((d>>j)&1);
    for (int rev=0;rev<=1;++rev) {
      const int u=l-1+rev,v=h+1-rev;
      if (u<0 || u>1 || v<1 || v>2) continue;
      const int k=__popc(s)+(rev ? 0 : 2*(u+1-v));
      const int key=((k+u)*2+v-1)*15*15*2+(before*15+mid)*2+rev;
      const unsigned row=t.pattern[key]+(code>>28);
      const unsigned begin=t.off[row],end=t.off[row+1];
      if (Write) {
        const unsigned base=t.base[occ+(rev ? pp-qq : qq-pp)];
        for (unsigned i=begin;i<end;++i) {
          const unsigned e=t.edge[i],id=e>>16;
          links[pos]=(base+(e&65535))|(id<<22);
          high[pos++]=(id>>10)|(rev<<7);
        }
      } else pos+=end-begin;
    }
  }
  if (!Write) off[x]=pos;
}

// Each nonzero link is used in both directions. Reuse B after the product
// to store the individual S_a W_a contributions; no second edge list.
enum class Task { project, ordered, back, diagonal };
template<Task mode>
__global__ void walk(int n,int rows,Map graph,const double* in,double* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  const int a=blockIdx.y,r=i+rows*a;
  double x=0.,y=0.;
  const unsigned end=graph.off[r+1];
  #pragma unroll 2
  for (unsigned j=graph.off[r];j<end;++j) {
    const unsigned c=graph.link[j]&mask;
    const double coeff=graph.value(j);
    if constexpr (mode==Task::diagonal) x+=coeff*coeff;
    else if constexpr (mode==Task::back) x+=coeff*in[c+a*rows];
    else if (mode==Task::ordered && (graph.high[j]&128)) y+=coeff*in[c];
    else x+=coeff*in[c];
  }
  if constexpr (mode==Task::ordered) {
    const int q=int(sqrtf(.25f+2.f*a)-.5f),p=a-q*(q+1)/2;
    out[i+rows*(p+q*n)]=x;
    if (p!=q) out[i+rows*(q+p*n)]=y;
  } else out[r]=x;
}

__device__ inline int occ(unsigned sd,int p) {
  return ((sd>>p)&1)+2*((sd>>(p+14))&1);
}
__global__ void diagonal(int rows,int pairs,const unsigned* group,const unsigned* spatial,
                         const double* squared,const double* h,const double* v,double* dst) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  const unsigned code=spatial[group[i]];
  double sum=0.;
  for (int a=0;a<pairs;++a) sum+=.5*squared[i+a*rows]*v[a+a*pairs];
  for (int a=0,p=0;a<pairs;++p,a+=p+1) {
    const int u=occ(code,p);
    sum+=u*h[a];
    for (int b=0,q=0;b<a;++q,b+=q+1) sum+=u*occ(code,q)*v[b+a*pairs];
  }
  dst[i]=sum;
}

__global__ void live(int rows,int pairs,const unsigned* off,unsigned char* active,unsigned char* len) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  int l=0;
  for (int a=1,d=2,step=3;a<pairs;++a) {
    if (a==d) { d+=step++; continue; }
    const int r=i+a*rows;
    if (off[r]<off[r+1]) active[i+rows*l++]=a;
  }
  len[i]=l;
}

// F and G only depend on the spatial occupation, not the spin path.
__global__ void terms(int groups,int p,const unsigned* spatial,const double* h,const double* v,
                      double* f,double* g) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,a=blockIdx.y;
  if (i>=groups) return;
  const unsigned sd=spatial[i];
  double left=0.,right=h[a];
  for (int d=0,j=0;d<p;++j,d+=j+1) {
    const double x=.5*occ(sd,j);
    left+=x*v[d+p*a];
    right+=x*v[a+p*d];
  }
  f[i+a*groups]=left;
  g[i+a*groups]=right;
}

constexpr int width=8;
__global__ void multiply(int rows,int groups,int p,const unsigned* __restrict__ group,
                         const unsigned char* __restrict__ active,const unsigned char* __restrict__ len,
                         const double* __restrict__ b,const double* __restrict__ c,
                         const double* __restrict__ v,const double* __restrict__ f,
                         double* __restrict__ w) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  const int start=blockIdx.y*width,limit=len[i];
  if (start>=limit) return;
  int col[width];
  double sum[width]={};
  #pragma unroll
  for (int j=0;j<width;++j) col[j]=active[i+rows*min(start+j,limit-1)];
  for (int k=0;k<limit;++k) {
    const int a=active[i+rows*k];
    const double x=b[i+rows*a];
    #pragma unroll
    for (int j=0;j<width;++j) sum[j]+=x*v[a+p*col[j]];
  }
  #pragma unroll
  for (int j=0;j<width;++j)
    if (start+j<limit) w[i+rows*col[j]]=.5*sum[j]+c[i]*f[group[i]+groups*col[j]];
}

__global__ void dot(int rows,int groups,int p,const unsigned* group,const double* b,
                    const double* g,double* w) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  double sum=0.;
  #pragma unroll 4
  for (int a=0;a<p;++a) sum+=b[i+a*rows]*g[group[i]+a*groups];
  w[i+p*rows]=sum;
  for (int d=0,step=2;d<p;d+=step++) w[i+d*rows]=0.;
}

__global__ void reduce(int rows,int pairs,const double* work,const double* one,double* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  double sum=0.;
  #pragma unroll 4
  for (int a=0;a<pairs;++a) sum+=work[i+rows*a];
  out[i]=sum+one[i];
}
} // namespace wide

struct WideSigma : CasCiSigma {
  struct {
    Buffer<unsigned> off,links;
    Buffer<double> lut;
    size_t bytes=0;
  } graph;
  Buffer<unsigned> group,spatial;
  Buffer<unsigned char> high,active,len;
  int n=0,groups=0;

  wide::Map map() const { return {graph.off.p,graph.links.p,high.p,graph.lut.p}; }
  size_t cache_cells() const { return 2*size_t(groups)*pairs; }

  bool setup_graph(int norb,int ne,int m,int roots,size_t nnz,bool graph_only=false) {
    const guga::WidePaths t(norb,ne);
    if (roots<1 || roots>3 || m<1 || t.csf.size()!=size_t(m) || m>(1<<22) ||
        nnz>UINT_MAX || t.lut.size()>65536) return false;
    n=norb; rows=m; capacity=1; pairs=n*(n+1)/2; rp=rows*pairs;
    const size_t before=device_traffic().live;
    {
      Buffer<guga::Pair> specs;
      vector<guga::Pair> list;
      for (int q=0,qq=1;q<n;++q,qq*=3)
        for (int p=0,pp=1;p<=q;++p,pp*=3) list.push_back({p,q,pp,qq});
      specs.upload(list);
      Buffer<uint64_t> csf;
      Buffer<unsigned> base,pattern,off,edge;
      csf.upload(t.csf); base.upload(t.base); pattern.upload(t.pattern);
      off.upload(t.off); edge.upload(t.edge);
      const guga::Tables tables{nullptr,base.p,pattern.p,off.p,edge.p};
      const dim3 grid((rows+127)/128,pairs);
      graph.off.resize(rp+1);
      wide::expand<false><<<grid,128>>>(n,rows,csf.p,tables,specs.p,graph.off.p,nullptr,nullptr);
      check(cudaGetLastError());
      if (guga::scan(graph.off)!=nnz) return false;
      graph.links.resize(nnz); high.resize(nnz);
      wide::expand<true><<<grid,128>>>(n,rows,csf.p,tables,specs.p,graph.off.p,graph.links.p,high.p);
      check(cudaGetLastError());
    }
    graph.lut.upload(t.lut);
    if (graph_only) {
      graph.bytes=device_traffic().live-before;
      return true;
    }
    vector<unsigned> distinct,id;
    id.reserve(rows);
    for (auto code:t.csf) {
      if (!(code>>28)) distinct.push_back(code&((1u<<28)-1));
      id.push_back(distinct.size()-1);
    }
    groups=distinct.size();
    group.upload(id); spatial.upload(distinct);
    sparse.setup(rows,pairs,nnz);
    off_pairs=pairs-n;
    active.resize(size_t(off_pairs)*rows); len.resize(rows);
    wide::live<<<(rows+127)/128,128>>>(rows,pairs,graph.off.p,active.p,len.p);
    check(cudaGetLastError());
    graph.bytes=device_traffic().live-before;
    h.resize(pairs); v.resize(pairs*(pairs+1));
    panels.resize(2*size_t(rp)+rows+1);
    std::printf("  WIDE_SIGMA groups=%d cache_bytes=%zu panel_bytes=%zu roots=%d tile=%d\n",
                groups,cache_cells()*sizeof(double),panels.count*sizeof(double),roots,capacity);
    return true;
  }

  bool matches(CiCsr ex) const {
    Buffer<uint64_t> offsets;
    Buffer<uint32_t> columns;
    Buffer<double> values;
    Buffer<int> mismatch;
    int failed=0;
    mismatch.upload(&failed,1);
    // Bounded staging on the device only. Reuse buffers across all pairs.
    for (int q=0;q<n;++q) for (int p=0;p<n;++p) {
      const int a=std::min(p,q),b=std::max(p,q),pair=a+b*(b+1)/2;
      const auto* off=ex.offsets+size_t(p+q*n)*rows;
      for (int start=0;start<rows;) {
        int count=std::min(rows-start,1<<20);
        while (count && off[start+count]-off[start]>(1u<<23)) count/=2;
        if (!count || off[start+count]>ex.nnz) return false;
        const size_t base=off[start],len=off[start+count]-base;
        offsets.upload(off+start,count+1);
        if (len) {
          columns.upload(ex.columns+base,len);
          values.upload(ex.values+base,len);
        }
        wide::verify<<<(count+127)/128,128>>>(map(),rows,start,count,pair,p>q,
            offsets.p,columns.p,values.p,mismatch.p);
        check(cudaGetLastError());
        start+=count;
      }
    }
    mismatch.download(&failed,1);
    return !failed;
  }

  bool setup_verified(int norb,int m,int roots,CiCsr ex,bool graph_only=false) {
    if (norb<2 || norb>14 || m<1 || m>(1<<22) || roots<1 || roots>3 ||
        !ex.nnz || ex.nnz>UINT_MAX || !ex.offsets || !ex.columns || !ex.values) return false;
    // Particle and hole spaces may have identical dimensions. Use the
    // number operator on CSF zero before checking every ordered row.
    double trace=0.;
    for (int i=0;i<norb;++i) {
      const int r=(i*norb+i)*m;
      if (ex.offsets[r+1]>ex.nnz) return false;
      for (auto j=ex.offsets[r];j<ex.offsets[r+1];++j)
        if (!ex.columns[j]) trace+=ex.values[j];
    }
    return trace>=0. && trace<=std::min(14,2*norb) && trace==std::round(trace) && !(int(trace)%2) &&
           setup_graph(norb,int(trace),m,roots,ex.nnz,graph_only) && matches(ex);
  }

  template<wide::Task mode>
  void walk(const double* c,double* out,cudaStream_t stream=0) const {
    wide::walk<mode><<<dim3((rows+127)/128,pairs),128,0,stream>>>(n,rows,map(),c,out);
    check(cudaGetLastError());
  }
  void prepare(int count,const double* c,double* out) const {
    if (count!=1) throw runtime_error("Streamed CI preparation expects one vector");
    walk<wide::Task::project>(c,out);
  }
  void ordered(int count,const double* c,double* out) const {
    if (count!=1) throw runtime_error("Streamed RDM expects one vector");
    walk<wide::Task::ordered>(c,out);
  }
  void diagonal(double* out) const {
    walk<wide::Task::diagonal>(nullptr,b());
    wide::diagonal<<<(rows+127)/128,128>>>(rows,pairs,group.p,spatial.p,b(),h.p,v.p,out);
    check(cudaGetLastError());
  }
  void apply(cublasHandle_t blas,int count,const double* c,double* out,bool compact=false) {
    const int blocks=(rows+127)/128;
    for (int s=0;s<count;++s,c+=rows,out+=rows) {
      prepare(1,c,b());
      if (compact) {
        if (refresh) {
          wide::terms<<<dim3((groups+127)/128,pairs),128>>>(
              groups,pairs,spatial.p,h.p,v.p,occupation.p,occupation.p+groups*pairs);
          refresh=false;
        }
        wide::multiply<<<dim3(blocks,(off_pairs+wide::width-1)/wide::width),128>>>(
            rows,groups,pairs,group.p,active.p,len.p,b(),c,v.p,occupation.p,w());
        wide::dot<<<blocks,128>>>(rows,groups,pairs,group.p,b(),occupation.p+groups*pairs,w());
      } else sparse.multiply(blas,rows,pairs,b(),v.p,w());
      walk<wide::Task::back>(w(),b());
      wide::reduce<<<blocks,128>>>(rows,pairs,b(),w()+rp,out);
      check(cudaGetLastError());
    }
  }
  void apply_prepared(cublasHandle_t,int,const double*,const double*,const double*,double*) {
    throw runtime_error("Streamed CI does not support coupled Schur panels");
  }
};
