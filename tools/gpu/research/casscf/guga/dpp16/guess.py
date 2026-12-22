"""Small, spin-complete starting model. Only the initial vectors use the model."""
import numpy as np
from scipy.linalg import eigh

with open('model.bin','rb') as f:
    m = int(np.fromfile(f,'<i4',1)[0])
    idx = np.fromfile(f,'<i4',m)
    mat = np.fromfile(f,'<f8',m*m).reshape(m,m)
if np.linalg.norm(mat-mat.T) > 1.e-12*np.linalg.norm(mat):
    raise ValueError("Non-Hermitian starting model")
e,q = eigh(mat,subset_by_index=[0, min(m,64)-1])
print("model eigenvalues", e[:8].tolist())
# Spread a small component over other sectors in case of crossing with
# a higher CISD state. Keep five well-conditioned independent columns.
rng = np.random.default_rng(4711)
c = q[:,:5] + .02*q[:,5:]@rng.standard_normal((q.shape[1]-5,5))
c = np.linalg.qr(c)[0]
with open('guess.bin','xb') as out:
    np.asarray([m],dtype='<i4').tofile(out)
    idx.tofile(out)
    c.T.copy().tofile(out)
