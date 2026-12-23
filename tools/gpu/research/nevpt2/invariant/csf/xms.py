"""Run the stock XMS comparator using a saved reference and standard SMITH block."""
import argparse
import ctypes as ct
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    fn = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL).native_xms
    fn.argtypes = [ct.c_char_p, ct.c_char_p]
    fn.restype = ct.c_int
    return fn(bytes(args.reference / "ref"), b"smith.json")


if __name__ == "__main__":
    raise SystemExit(main())
