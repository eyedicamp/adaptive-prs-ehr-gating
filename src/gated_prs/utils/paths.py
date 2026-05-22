from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Find project root by searching for `configs/` or `pyproject.toml`."""
    start = start or Path.cwd()
    start = start.resolve()
    for p in [start, *start.parents]:
        if (p / "configs").exists() or (p / "pyproject.toml").exists():
            return p
    return start


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    preds_dir: Path
    plots_dir: Path
    calib_dir: Path
    figs_dir: Path

    @staticmethod
    def from_root(root: Path, run_name: str) -> "RunPaths":
        run_dir = root / "outputs" / "runs" / run_name
        preds_dir = run_dir / "preds"
        plots_dir = run_dir / "plots"
        calib_dir = run_dir / "calibration"
        figs_dir = run_dir / "figs"
        for d in [run_dir, preds_dir, plots_dir, calib_dir, figs_dir]:
            d.mkdir(parents=True, exist_ok=True)
        return RunPaths(
            run_dir=run_dir,
            preds_dir=preds_dir,
            plots_dir=plots_dir,
            calib_dir=calib_dir,
            figs_dir=figs_dir,
        )
