#!/usr/bin/env python3
"""Extend the ABCD diagnostic driver to three states without changing the solver."""
from pathlib import Path
import runpy


def generate():
    helpers = runpy.run_path(str(Path(__file__).resolve().parents[2] / "abcd/generate.py"))
    cc = helpers["solver"]()
    replace = helpers["replace"]
    cc = replace(cc, "nstate_!=2 || !packed_df.ready", "nstate_!=3 || !packed_df.ready")
    cc = replace(cc, "ABCD requires SA2", "ABCD requires SA3")
    cc = replace(cc, '<< " " << energy_[1] << endl;',
                 '<< " " << energy_[1] << " " << energy_[2] << endl;')
    gap = '<< " gap=" << fci_->energy(1)-fci_->energy(0) << endl;'
    if cc.count(gap) != 2:
        raise ValueError("Check ABCD macro and final energy records")
    cc = cc.replace(gap, '''<< " energy2=" << fci_->energy(2)
           << " gap=" << fci_->energy(1)-fci_->energy(0)
           << " gap20=" << fci_->energy(2)-fci_->energy(0)
           << " gap21=" << fci_->energy(2)-fci_->energy(1) << endl;''')
    cc = replace(cc, "  initial.close();", '''  initial.close();
  {
    Overlap overlap(geom_);
    ofstream out;
    out.exceptions(ios::badbit | ios::failbit);
    out.open("snapshots/overlap.bin",ios::binary);
    out.write(reinterpret_cast<const char*>(overlap.data()),overlap.size()*sizeof(double));
    out.close();
  }''')
    cc = replace(cc, '    dump("final");', '''    dump("final");
    ofstream full;
    full.exceptions(ios::badbit | ios::failbit);
    full.open("final.bin",ios::binary);
    full.write(reinterpret_cast<const char*>(coeff_->data()),coeff_->size()*sizeof(double));
    full.close();''')
    return "#include <src/mat1e/overlap.h>\n" + cc


if __name__ == "__main__":
    print(generate())
