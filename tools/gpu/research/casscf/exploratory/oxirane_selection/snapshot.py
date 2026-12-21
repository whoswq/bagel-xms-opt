"""Export converged orbitals in separate runs. These runs are never timed as benchmarks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import launch, environment, read_log


def snapshots(exe, output, sources):
    env = environment("0")
    output.mkdir()
    for src in sources:
        gpu = "-gpu-" in src.name
        job, original = read_log(src, gpu=gpu)
        dest = output / src.name
        launch(exe, job, dest, env, Path("../.gpu0.lock"))
        _, data = read_log(dest, gpu=gpu)
        if data["states_Eh"] != original["states_Eh"] or data["rhf_Eh"] != original["rhf_Eh"]:
            raise ValueError(f"Snapshot energies changed for {src}")
        print(dest, (dest / "converged.bin").stat().st_size, flush=True)


if __name__ == "__main__":
    snapshots(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), list(map(Path, sys.argv[3:])))
