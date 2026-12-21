#!/usr/bin/env python3
"""Compare generated C++11 code with original SMITH tasks on tiny dense blocks."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import caspt2
    from .generate import ROOT, HEADER, generate
else:
    import caspt2
    from generate import ROOT, HEADER, generate


def original(queues, bodies, bindings):
    tasks = [t for q in queues for t in caspt2.topo_tasks(q['tasks']) if t['kind'] != 'reset']
    ids = [1] + [t['tid'] for t in tasks]
    shim = Path(__file__).with_name('test_blocks.h').read_text()
    shim = shim.replace('/* DECLARATIONS */', '\n'.join('void run%d();' % i for i in ids))
    lines = [shim, 'namespace reference {']
    for i in ids:
        lines.append('void Task::run%d() {' % i + bodies[i] + '}')
    lines.append('void execute(Data& data, double e0, bool diagonal, std::vector<Index>* ranges) {')
    lines.append('  Task(data,e0,ranges,"xxxx",{"Gamma92","rdm0","rdm1","rdm2"}).run1();')
    for t in tasks:
        tid = t['tid']
        names = ','.join(json.dumps(x) for x in bindings[tid])
        guard = 'if (diagonal) ' if t['guard'] == 'diagonal_only' else ''
        lines.append('  %sTask(data,e0,ranges,"%s",{%s}).run%d();' %
                     (guard, ''.join(t['out_spaces']), names, tid))
    lines.append('}\n} // namespace reference')
    return '\n'.join(lines) + '\n'


MAIN = r"""
int main() {
  using namespace reference;
  std::mt19937 rng(111);
  std::uniform_real_distribution<double> random(-1.0, 1.0);
  std::map<std::string, double> worst;
  int count = 0;
  for (auto dims : {std::vector<int>{2,3,4}, {3,2,5}, {1,1,1}})
    for (bool diagonal : {false, true})
      for (bool reset : {false, true})
        for (double e0 : {0.0, 0.37, -1.25}) {
          const int nc = dims[0], nx = dims[1], na = dims[2];
          std::vector<Index> ranges[3] = {{{'c', nc}}, {{'x', nx}}, {{'a', na}}};
          Data data, generated;
          auto random_block = [&](const std::string& name) {
            std::size_t size = 1;
            for (char s : name.substr(name.find('_') + 1))
              size *= dims.at(std::string("cxa").find(s));
            Block values(size);
            for (auto& v : values) v = random(rng);
            return values;
          };
          std::vector<const double*> inputs;
          std::vector<double*> outputs;
          for (auto name : input_names) {
            data[name] = random_block(name);
            inputs.push_back(data[name].data());
          }
          if (diagonal) data["rdm0_"][0] = 1.0;
          else if (e0 == 0.0) data["rdm0_"][0] = 0.0;
          for (auto name : output_names) {
            generated[name] = random_block(name);
            outputs.push_back(generated[name].data());
            data[name] = generated[name];
            if (reset) std::fill(data[name].begin(), data[name].end(), 0.0);
          }
          execute(data, e0, diagonal, ranges);
          const auto& one = data.at("rdm1_xx");
          const auto& two = data.at("rdm2_xxxx");
          Block g(two.size()), h(two.size()), grouped(two.size());
          bagel::mrpt::gamma92(nx, data.at("rdm0_")[0], one.data(), two.data(), g.data());
          compare("Gamma92", g, data.at("Gamma92_xxxx"), worst["Gamma92"]);
          for (int p = 0; p < nx; ++p)
            for (int q = 0; q < nx; ++q)
              for (int r = 0; r < nx; ++r)
                for (int s = 0; s < nx; ++s)
                  grouped[p+nx*(q+nx*(r+nx*s))] = two[p+nx*(r+nx*(q+nx*s))];
          bagel::mrpt::hrdm2(nx, one.data(), grouped.data(), h.data());
          compare("hrdm2", h, holes(nx, one, grouped), worst["hrdm2"]);
          caspt2_dense(nc, nx, na, e0, diagonal, reset, inputs.data(), outputs.data());
          for (auto name : output_names)
            compare(name, generated.at(name), data.at(name), worst[name.substr(0,1)]);
          ++count;
        }
  std::cout << count << " cases, " << output_names.size() << " output sectors per case\n";
  for (auto v : worst) std::cout << v.first << " max_abs " << std::setprecision(5) << v.second << "\n";
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smith-src', type=Path, help='unmodified src/smith directory')
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true', help='enable ASan and UBSan')
    args = parser.parse_args()
    if HEADER.read_text() != generate():
        raise SystemExit('stale MRPT generated.h')
    queues, bodies, bindings = caspt2.archives(args.smith_src, with_reference=True)
    sizes = {q['queue']: len(q['tasks']) for q in queues}
    if sizes != {'caspt2_normq': 23, 'caspt2_sourceq': 32, 'caspt2_residualq': 173}:
        raise ValueError('unexpected upstream task counts: %s' % sizes)
    reference = original(queues, bodies, bindings)
    print('tasks', sizes, flush=True)
    for budget, peak, products in [(None, None, 22), (0, 0, 0), (512, 480, 5)]:
        cache = caspt2.ProductCache((2, 3, 4), budget) if budget is not None else None
        code, inputs, outputs, saved = caspt2.generate(queues, cache)
        if cache and (cache.peak != peak or cache.peak > budget):
            raise ValueError('retained storage regression')
        print('cache budget', budget, 'eliminated products', saved, flush=True)
        if saved != products:
            raise ValueError('unexpected retained products')
        verify(args, code + reference, inputs, outputs)


def verify(args, code, inputs, outputs):
    if len(outputs) != 27:
        raise ValueError('unexpected output sector count or CSE regression')
    for name, sectors in [('input', inputs), ('output', outputs)]:
        code += 'const std::vector<std::string> %s_names = {%s};\n' % (
            name, ','.join(json.dumps(s) for s in sectors))
    with tempfile.TemporaryDirectory() as tmp:
        exe = str(Path(tmp) / 'verify')
        flags = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all'] if args.sanitize else []
        subprocess.run([args.cxx, *flags, '-std=c++11', '-Wall', '-Wextra', '-Werror', '-pedantic',
                        '-I', str(ROOT), '-x', 'c++', '-', '-o', exe],
                       input=(code + MAIN).encode(), check=True)
        subprocess.run([exe], check=True)


if __name__ == '__main__':
    main()
