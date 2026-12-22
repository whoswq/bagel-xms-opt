"""Build and test both distributions in addition to the manuscript."""
import argparse
import gzip
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

root = Path(__file__).resolve().parent
rep = root / "reproduce"
paper_figs = ["benchmark", "whitening"]
figs = paper_figs + ["reference", "cancellation", "moduli", "metric", "trajectory", "series"]
article = "df-rhf-precision.pdf"
source = "arxiv-source.tar.gz"
bundle = "reproduction.zip"


def run(where, *cmd):
    r = subprocess.run(cmd, cwd=where, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(r.stdout.decode(errors="replace")[-4000:] + "\nFailed: " + " ".join(cmd))
    return r.stdout


def analyze(where):
    for name in ("analyze", "products", "series", "plot"):
        run(where, sys.executable, "-B", "scripts/" + name + ".py")


def check_tex(where):
    log = (where / "main.log").read_text(errors="replace")
    issues = re.findall(r"^.*(?:Warning:|Overfull |Underfull |Missing character:|^!).*$", log, re.M)
    if issues:
        sys.exit("\n".join(issues))


def contents(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def public_bytes(p):
    data = p.read_bytes()
    plain = gzip.decompress(data) if p.suffix == ".gz" else data
    if p.suffix not in {".png", ".pdf"} and re.search(
        rb"/(?:home|tmp)/|(?:\d{1,3}\.){3}\d{1,3}:\d+", plain
    ):
        sys.exit(f"Check local identifiers in {p.name}")
    return data


def pack(build, *, paper_only):
    names = ["main.tex", "references.bib", "main.bbl"]
    names += ["reproduce/results/" + k + ".tex" for k in ("benchmark", "products", "crosscheck", "series")]
    names += ["reproduce/figures/" + k + ".pdf" for k in paper_figs]
    with gzip.GzipFile(filename=str(build / source), mode="wb", mtime=0) as gz:
        with tarfile.open(mode="w", fileobj=gz) as tf:
            for name in names:
                data = public_bytes((build if name == "main.bbl" else root) / name)
                item = tarfile.TarInfo(name)
                item.size = len(data)
                tf.addfile(item, BytesIO(data))

    files = ["README.md", "requirements.txt"]
    files += ["scripts/" + k + ".py" for k in ("analyze", "plot", "products", "series")]
    panels = ("ox", "ox1", "ox4", "oxdz", "nap", "napdz", "tpe")
    files += ["inputs/products/" + k + ".csv.gz" for k in panels]
    files += [
        "inputs/" + name
        for name in (
            "Oxazole.xyz",
            "TPE.xyz",
            "columns.csv",
            "controls.json",
            "metric.json",
            "molecules.json",
            "runs.json",
            "series.json",
            "setup.json",
            "sources.json",
            "subspaces.json",
        )
    ]
    files += ["results/" + name for name in contents(rep / "results")]
    files += [f"figures/{k}.{ext}" for k in figs for ext in ("pdf", "png")]
    manifest = rep / "FILES.txt"
    if paper_only:
        if manifest.read_text().splitlines() != sorted(files):
            sys.exit("Saved reproduction files differ from FILES.txt")
    else:
        manifest.write_text("\n".join(sorted(files)) + "\n")
    with zipfile.ZipFile(build / bundle, "w") as z:
        for name in sorted(files + ["FILES.txt"]):
            item = zipfile.ZipInfo("reproduce/" + name)
            item.external_attr = 0o100644 << 16
            z.writestr(item, public_bytes(rep / name), compress_type=zipfile.ZIP_DEFLATED)


def test_archives(build, *, paper_only):
    src, fresh = build / "source", build / "fresh"
    src.mkdir()
    with tarfile.open(build / source) as f:
        f.extractall(src, filter="data")
    for _ in range(3):
        run(src, "pdflatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex")
    check_tex(src)

    def extract_text(folder):
        return run(folder, "pdftotext", "-layout", "main.pdf", "-")

    if extract_text(build) != extract_text(src):
        sys.exit("Source archive changed the text of the manuscript")
    print("Source archive passed three pdfLaTeX passes without BibTeX. Manuscript text matches.")
    with zipfile.ZipFile(build / bundle) as f:
        f.extractall(build)
    supplied = build / "reproduce"
    expected = (supplied / "FILES.txt").read_text().splitlines()
    if contents(supplied) != sorted(expected + ["FILES.txt"]):
        sys.exit("Reproduction package file list differs")
    for name in expected + ["FILES.txt"]:
        if (supplied / name).read_bytes() != (rep / name).read_bytes():
            sys.exit(f"Packaged file differs from working copy: {name}")
    if paper_only:
        print("Reproduction package matches the saved files. No analysis or plotting performed.")
        return
    for sub in ("inputs", "scripts"):
        shutil.copytree(supplied / sub, fresh / sub)
    analyze(fresh)
    for sub in ("results", "figures"):
        a, b = supplied / sub, fresh / sub
        names = contents(a)
        if names != contents(b):
            sys.exit(f"File list changed in {sub}")
        for name in names:
            if (a / name).read_bytes() != (b / name).read_bytes():
                sys.exit(f"Rebuilt file differs from archive: {name}")
        print(f"All {len(names)} files in {sub} reproduced byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper-only", action="store_true",
        help="Compile and check both archives using the existing results and figures.",
    )
    args = parser.parse_args()
    if not args.paper_only:
        analyze(rep)
    # Keep the output path relative to the manuscript for BibTeX.
    with tempfile.TemporaryDirectory(prefix="build-", dir=root) as folder:
        build = Path(folder)
        tex = ("pdflatex", f"-output-directory={build.name}", "-interaction=nonstopmode",
               "-halt-on-error", "main.tex")
        run(root, *tex)
        run(root, "bibtex", f"{build.name}/main")
        for _ in range(3):
            run(root, *tex)
        check_tex(build)
        pack(build, paper_only=args.paper_only)
        test_archives(build, paper_only=args.paper_only)
        (build / "main.pdf").replace(root / article)
        for name in (source, bundle):
            (build / name).replace(root / name)
    print("Verified the paper and both archives.")
