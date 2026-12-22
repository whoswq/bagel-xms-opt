"""Build a fixed-reference SMITH/CUDA replay package from the clean CPU build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from experiment import ROOT, build_info, require, save

HERE = Path(__file__).resolve().parent


def run(*cmd):
    subprocess.run(cmd, check=True)


def cxx_settings(build):
    make = (build/'src/Makefile').read_text()
    read = lambda key: re.search(r'^'+key+r' = (.*)$', make, re.M)[1].split()
    cppflags = []
    for inc in read('CPPFLAGS'):
        require(inc.startswith('-I'), 'expected Boost include directory')
        cppflags.extend(['-isystem', inc[2:]])
    cxx = read('CXX')+read('CXXFLAGS')+['-fPIC', '-DHAVE_CONFIG_H', '-DBAGEL_CUDA',
                                        '-I'+str(build), '-I'+str(ROOT)]+cppflags
    return cxx, read('LDFLAGS')+read('LIBS')


def compile_probe(args, package):
    build, work, nv = args.build, args.out, args.runtime
    sources = (build/'sources').read_text().splitlines()
    host = [f for f in sources if f.startswith(('src/smith/', 'src/ci/fci/'))
            and 'BAGEL_CUDA' in (ROOT/f).read_text()]
    require({Path(f).stem for f in host} == {'smith', 'moint', 'spinfreebase', 'denom',
            'CASPT2', 'dvec', 'fci_rdm'}, 'review host dispatch changes')
    cpu = [build/'objs'/(f.replace('/', '_')+'.o') for f in sources if f not in host]
    lib = work/'cpu.a'
    run('ar', 'rcs', lib, *cpu)
    cxx, libs = cxx_settings(build)
    sections = ['-ffunction-sections', '-fdata-sections']
    nvcc = [args.cuda/'bin/nvcc', '-std=c++14', '-ccbin=g++', '-arch=sm_90', '-O3', '-I'+str(ROOT)]
    nvinc = ['-I'+str(nv/s/'include') for s in ('cuda_runtime', 'cublas', 'cusolver', 'cusparse')]
    commands = []
    for f in host:
        switches = sections if f.startswith('src/ci/') else []
        commands.append(cxx+switches+['-c', ROOT/f, '-o', work/(Path(f).name+'.o')])
    # Current CASPT2 residuals share a dispatcher with the gradient build.
    if (ROOT/'src/grad/cas_response.cu').is_file():
        commands.append(nvcc+['-Xcompiler=-fPIC', '--default-stream', 'per-thread', *nvinc,
                              '-c', ROOT/'src/grad/cas_response.cu', '-o', work/'response.cu.o'])
    for k in ('subspace', 'residual', 'k2ext', 'rdm', 'fock', 'denominator'):
        switches = [] if k == 'rdm' else ['--default-stream', 'per-thread']
        switches += ['-DBAGEL_CUSOLVER', *nvinc] if k == 'denominator' else ['-I'+str(args.cublas_include)]
        commands.append(nvcc+['-Xcompiler=-fPIC']+switches+['-c', ROOT/'src/smith/caspt2/cuda'/(k+'.cu'),
                                                        '-o', work/(k+'.cu.o')])
    for f in ('multi/casscf/cuda/casscf.cu', 'multi/casscf/cuda/ci/ci.cu', 'pt2/nevpt2/cuda/gram.cu'):
        commands.append(nvcc+['-Xcompiler=-fPIC,-ffunction-sections,-fdata-sections', '-DBAGEL_CUSOLVER']
                        +nvinc+['-c', ROOT/'src'/f, '-o', work/(Path(f).name+'.o')])
    commands.append(cxx+['-I'+str(args.cuda/'include'), '-c', HERE/'gpu_probe.cc', '-o', work/'batch.o'])
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda c: run(*c), commands))
    binary = package/'probe'
    nvlibraries = ['-L'+str(nv/s/'lib') for s in ('cuda_runtime', 'cublas', 'cusolver')]
    run('mpicxx', '-Wl,--gc-sections', '-Wl,-z,defs', '-s', '-o', binary,
        *(cmd[-1] for cmd in commands), lib, *nvlibraries,
        '-l:libcudart.so.12', '-l:libcublas.so.12', '-l:libcusolver.so.11', *libs)
    run('patchelf', '--set-rpath', '$ORIGIN/lib', binary)


def dependencies(package):
    """Ship the CPU libraries. CUDA libraries come from the destination image."""
    dest = package/'lib'
    dest.mkdir()
    text = subprocess.check_output(['ldd', '-r', package/'probe'], text=True)
    require(not re.search('not found|undefined symbol', text), 'unresolved ELF dependency')
    paths = dict(re.findall(r'^\s*(\S+) => (/\S+)', text, re.M))
    for name, path in paths.items():
        if name.startswith(('libmkl_', 'libiomp', 'libboost_', 'libmpi.', 'libstdc++', 'libgcc_s')):
            shutil.copy2(path, dest/name)
    # MKL loads the vector ISA implementation at runtime. run.sh requests AVX2.
    for name in ('libmkl_avx2.so.2', 'libmkl_vml_avx2.so.2'):
        shutil.copy2(Path(paths['libmkl_core.so.2']).parent/name, dest/name)
    shutil.copy2('/usr/lib/x86_64-linux-gnu/libnuma.so.1', dest/'libnuma.so.1')
    (dest/'libnuma.so').symlink_to('libnuma.so.1')


def populate(args, package):
    shutil.copy2(HERE/'run.sh', package/'run.sh')
    (package/'run.sh').chmod(0o755)
    for entry in json.loads((args.cases/'energies.json').read_text())['results']:
        name = entry['case']
        active = entry['reference']['nact']
        folder = package/name
        folder.mkdir()
        shutil.copy2(args.cases/name/'ref.archive', folder/'ref.archive')
        a, b = entry['samples'][0]['xms']['energies_Eh']
        (folder/'expected').write_text(f'{a} {b}\n')
        run(sys.executable, '-B', ROOT/'tools/csf_table/generate_bgcsf.py',
            '--norb', str(active), '--nelec', str(active), '--out', folder/'cas.bgcsf')
        for mode in ('cpu', 'cpu-csf', 'gpu-det', 'gpu-csf', 'audit-csf'):
            options = json.loads((args.cases/name/'smith.json').read_text())
            method = options['smith']
            if mode.endswith('csf'):
                method.update(ci_basis='csf', csf_table='cas.bgcsf')
            if not mode.startswith('cpu'):
                method['smith_opt'].update(gpu_df=True, gpu_residual=True, gpu_subspace=True,
                    gpu_rdm=mode.endswith('csf'), gpu_verify=mode.startswith('audit'), ozaki='off')
            save(folder/(mode+'.json'), options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'cases', 'cuda', 'runtime', 'cublas-include', 'out'):
        parser.add_argument('--'+key, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    prior = json.loads((args.cases/'energies.json').read_text())['build']
    require(prior['last_src'] == build_info(args.build)['last_src'], 'changed CPU source')
    dirs = [str(args.runtime/mod/'lib') for mod in ('cuda_runtime', 'cublas', 'cusolver',
                                                   'cusparse', 'nvjitlink')]
    os.environ['LD_LIBRARY_PATH'] = ':'.join(dirs+[os.environ.get('LD_LIBRARY_PATH', '')])
    args.out.mkdir()
    package = args.out/'package'
    package.mkdir()
    compile_probe(args, package)
    dependencies(package)
    populate(args, package)
    run('tar', '--owner=0', '--group=0', '-czf', args.out/'xms-sm90.tar.gz', '-C', args.out, 'package')
