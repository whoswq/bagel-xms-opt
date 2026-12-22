"""Generate a fresh GPU DF-RHF / AVAS / SA-CASSCF input."""
from pathlib import Path
import json
import runpy

here=Path(__file__).resolve().parent
runpy.run_path(str(here/'inputs.py'))
data=json.loads(Path('seed.json').read_text())
cas=data['bagel'][-1]
del cas['dpp_export']
cas.update(maxiter=200,nact=16,nclosed=62,nstate=5)
cas['casscf_opt'].update(optimizer_model='orbital_ah',orbital_extrapolation=False,
                         adaptive_fci_thresh=False)
Path('full.json').write_text(json.dumps(data,indent=2)+'\n')
