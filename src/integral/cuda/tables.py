"""Generate Rys tables and angular-momentum-specialized Cartesian contractions."""
from pathlib import Path
import re

integral = Path(__file__).resolve().parents[1]
# (gg|i) and its first derivative require eight roots. The two-center
# case uses a dummy s. Keep the compact low-angular kernels specialized.
ao_max, aux_max = 4, 6
unrolled_ao, unrolled_aux = 3, 4
max_order = max(2*ao_max+aux_max+1, 2*aux_max)
print(f'static_assert(primary_lmax == {ao_max} && auxiliary_lmax == {aux_max}, "Rys table angular limits");')
for n in range(1, max_order//2+2):
    src = (integral / f'rys/_eriroot_{n}.cc').read_text()
    for name in ('ax', 'aw', 'x', 'w'):
        match = re.search(r'constexpr double ' + name + r'\[\d+\]\s*=\s*\{([^}]+)\}', src)
        assert match, (name, n)
        print(f'__device__ const double {name}{n}[] = {{{match[1]}}};')
    print(f'template<> struct Roots<{n}> {{')
    print('  __device__ static void get(double t, int r, double& root, double& weight) {')
    print(f'    interpolate<{n}>(t,r,ax{n},aw{n},x{n},w{n},root,weight);')
    print('  }\n};')


def projection(l):
    """Extract the exact BAGEL Cartesian-to-spherical transform for (l,s)."""
    if l < 2:
        return [f'source[{j}]' for j in range(2*l+1)]
    src = (integral / f'_carsph_{l}0.cc').read_text().split('void CCarSphList')[0]
    expr = re.findall(r'target\[\d+\]\s*=\s*([^;]+);', src)
    assert len(expr) == 2*l+1
    for key, val in re.findall(r'const double (c\d+) = ([^;]+);', src):
        expr = [re.sub(key + r'(?![0-9])', val, x) for x in expr]
    return expr


def cart(l):
    return [(l-y-z, y, z) for z in range(l+1) for y in range(l-z+1)]


def spherical_terms():
    """Pack sparse Cartesian terms for a runtime spherical component l*l+m."""
    offsets = [0]
    term = re.compile(r'([+-]?)(?:([0-9.]+(?:[Ee][+-]?\d+)?)\*)?source\[(\d+)\]')
    print('struct SphericalTerm { double factor; int x, y, z; };')
    print('__device__ const SphericalTerm spherical_terms[] = {')
    for l in range(max(ao_max, aux_max)+1):
        powers = cart(l)
        for expr in projection(l):
            expr = ''.join(expr.split())
            pos, count = 0, offsets[-1]
            while pos < len(expr):
                match = term.match(expr, pos)
                if not match:
                    raise ValueError(f'unsupported spherical term {expr[pos:]}')
                sign, number, index = match.groups()
                x, y, z = powers[int(index)]
                print(f'  {{{sign}{number or "1."}, {x}, {y}, {z}}},')
                pos = match.end()
                count += 1
            offsets.append(count)
    print('};')
    print('__device__ const int spherical_offsets[] = {'+', '.join(map(str, offsets))+'};')
    print('__device__ inline void wide_root(int n, double t, int r, double& u, double& w) {')
    print('  switch (n) {')
    for n in range(1, max_order//2+2):
        print(f'    case {n}: Roots<{n}>::get(t,r,u,w); break;')
    print('  }\n}')


def generate(a, b, c):
    # Factor separable spherical transformations one axis at a time. Only
    # intermediates needed by a nonzero coefficient enter the output graph.
    print(f'template<> struct Contract<{a},{b},{c}> {{')
    print('  template<bool Slice,class X,class Y,class Z> __device__ static __forceinline__ void add('
          'const X& x,const Y& y,const Z& z,double w,double* out,int component) {')
    dims = list(map(cart, (a, b, c)))
    cache = {}

    def build(ijk, stage):
        key = (ijk, stage)
        if key in cache:
            return cache[key]
        if stage == 0:
            powers = zip(*(dims[t][j] for t,j in enumerate(ijk)))
            return '*'.join(f'{axis}({i},{j},{k})' for axis,(i,j,k) in zip('xyz',powers))
        idx = stage-1
        def replace(m):
            return build(ijk[:idx]+(int(m[1]),)+ijk[idx+1:], idx)
        value = re.sub(r'source\[(\d+)\]', replace, projection_cache[idx][ijk[idx]])
        if not re.fullmatch(r'v\d+',value):
            name = f'v{len(cache)}'
            print(f'    const double {name} = {value};')
            value = name
        cache[key] = value
        return value

    projection_cache = list(map(projection, (a,b,c)))
    # Separate spherical components only after choosing the kernel. No
    # intermediate in the projection graph crosses an A-component boundary.
    for i in range(2*a+1):
        print(f'    if (!Slice || component == {i}) {{')
        for j in range(2*b+1):
            for k in range(2*c+1):
                value = build((i,j,k),3)
                index = (j*(2*a+1)+i)*(2*c+1)+k
                print(f'      out[Slice ? {j*(2*c+1)+k} : {index}] += w*{value};')
        print('    }')
    print('  }\n};')


spherical_terms()
cases = [(a,b,c) for a in range(unrolled_ao+1) for b in range(a+1) for c in range(unrolled_aux+1)]
print('#define DISPATCH_DERIVATIVE ' + ' '.join(f'LAUNCH({a},{b},{c})' for a,b,c in cases))
cases += [(a,0,c) for a in range(unrolled_ao+1,unrolled_aux+1) for c in range(unrolled_aux+1)]
print('#define DISPATCH_ERI ' + ' '.join(f'LAUNCH({a},{b},{c})' for a,b,c in cases))
core = [(a,b,0) for a in range(ao_max+1) for b in range(a+1)]
cases += [abc for abc in core if abc not in cases]
for abc in cases:
    generate(*abc)
print('#define DISPATCH_CORE ' + ' '.join(f'LAUNCH({a},{b})' for a,b,c in core))
