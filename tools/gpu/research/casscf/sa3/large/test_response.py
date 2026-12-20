"""Cross-check the projected response against all 1764 singlet eigenvectors."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stability'))
from roots import SA3
from response import response


def check(path):
    solver = SA3(path)
    rng = np.random.default_rng(7)
    h = .03*rng.standard_normal((8,8))
    h = h+h.T+np.diag(.2*np.arange(8))
    b = .01*rng.standard_normal((8,8,9))
    b = b+b.swapaxes(0,1)
    v = np.einsum('ijP,klP->ijkl',b,b)
    w,z,ham,_ = solver.solve(h,v,True)
    for count in (2, 3):
        ref = 0.
        for i in range(count):
            b = np.stack([op @ z[:,i] for op in solver.ops])
            u = (b @ z[:,count:]) / np.sqrt(w[count:] - w[i])
            ref += 2. / count * (u @ u.T)
        direct = response(ham,w,z[:,:5],solver.ops,count)
        error = np.linalg.norm(ref-direct)/np.linalg.norm(ref)
        if not error<1.e-11:
            raise ValueError(f'Invalid CI response {error}')
        print(f'SA{count} response vs explicit spectrum, relative Frobenius error',error)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table',type=Path)
    check(p.parse_args().table)
