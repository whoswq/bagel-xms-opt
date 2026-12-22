"""Estimate the smallest useful DF reservation from two previous probes."""
from pathlib import Path
import re
import sys


def measure(log):
    text = log.read_text()
    if 'CAS_FINAL ' not in text or 'EXCEPTION' in text or 'CUDA_CASSCF OzakiII' not in text:
        raise ValueError("Expected a completed run with double panel budgeting")
    def read(marker):
        row, = re.findall(r'^  '+marker+r' (.*)$',text,re.M)
        return {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)\b',row)}
    return read('DF_PANEL'),read('CI_DF_BUDGET')


def reservation(plain, joint):
    base,old=plain
    small,new=joint
    if base['claim'] or new['claim']!=small['claim'] or base['selected']!=small['original'] or any(
            old[k]!=new[k] for k in ('cap','ci','df','cache')):
        raise ValueError("Unequal controls")
    missing=old['live']+old['ci']+old['df']+old['cache']-old['cap']
    if missing<=0:
        return 0
    row,remain=divmod(base['bytes'],base['selected'])
    if remain or not row or small['bytes']!=row*small['selected'] or (
            old['live']-new['live']!=base['bytes']-small['bytes']):
        raise ValueError("Cache changes prevent linear interpolation")
    # One physical AO slice costs one row. The Ozaki layout reserves two.
    target=base['selected']-(missing+row-1)//row
    if target<small['selected']:
        raise ValueError("Neither trial provides enough space")
    claim=small['claim']-2*row*(target-small['selected'])
    return max(0,(claim+(1<<20)-1)//(1<<20))


if __name__=='__main__':
    print(reservation(*[measure(Path(a)) for a in sys.argv[1:]]))
