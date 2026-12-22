"""Enable the production shared maps for a private operator."""


def transform(code: str) -> str:
    flag = 'false' if 'compact_maps=false;' in code else 'per_root'
    marker = f'bool compact_maps={flag};'
    if code.count(marker) != 1:
        raise ValueError('Expected one map policy')
    return code.replace(marker, 'bool compact_maps=true;')
