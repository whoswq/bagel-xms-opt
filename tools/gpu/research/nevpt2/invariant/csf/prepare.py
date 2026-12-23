"""Run a standard four-block GPU CASSCF and export native CSF columns."""
import argparse
import ctypes as ct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--xms", action="store_true", help="also export ref.archive for SMITH")
    args = parser.parse_args()
    if Path("roots.bin").exists() or (args.xms and Path("ref.archive").exists()):
        parser.error("use a fresh working directory with input.json")
    fn = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL).native_reference
    fn.argtypes = [ct.c_char_p] * 3
    fn.restype = ct.c_int
    return fn(b"input.json", b"roots.bin", b"ref" if args.xms else None)


if __name__ == "__main__":
    raise SystemExit(main())
