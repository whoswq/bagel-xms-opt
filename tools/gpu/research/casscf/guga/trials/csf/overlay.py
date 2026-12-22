"""Replace the two permanent projection CSR maps with shared spin blocks."""


def transform(code: str) -> str:
    def edit(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f'Unexpected CI source at {old}')
        code = code.replace(old, new)

    edit('struct DeviceCI final : CasCI {',
         '#include "trials/csf/blocks.cuh"\n\nstruct DeviceCI final : CasCI {\n  csf_blocks::Device maps;')
    edit('''    to_csf.upload(rows,compress_map);
    to_det.upload(ndet,expand_map);''',
         '''    if (!maps.upload(rows,ndet,compress_map,expand_map)) {
      to_csf.upload(rows,compress_map);
      to_det.upload(ndet,expand_map);
    }''')
    edit('    to_csf.apply(states,ndet,det.p,csf.p);',
         '''    if (maps.rows.p) maps.apply<true>(states,rows,ndet,det.p,csf.p);
    else to_csf.apply(states,ndet,det.p,csf.p);''')
    edit('    to_det.apply(states,rows,csf.p,det.p);',
         '''    if (maps.rows.p) maps.apply<false>(states,rows,ndet,csf.p,det.p);
    else to_det.apply(states,rows,csf.p,det.p);''')
    # A transported search direction uses the same two maps.
    if 'dav.carried+=' in code:
        edit('      to_det.apply(dav.saved,rows,dav.products.p,det.p);',
             '''      if (maps.rows.p) maps.apply<false>(dav.saved,rows,ndet,dav.products.p,det.p);
      else to_det.apply(dav.saved,rows,dav.products.p,det.p);''')
        edit('      to_csf.apply(dav.saved,ndet,det.p,dav.products.p);',
             '''      if (maps.rows.p) maps.apply<true>(dav.saved,rows,ndet,det.p,dav.products.p);
      else to_csf.apply(dav.saved,ndet,det.p,dav.products.p);''')
    return code
