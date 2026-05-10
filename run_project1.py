from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    project_root = repo_root / "project1_trading_backtest"
    target_script = project_root / "main.py"
    mpl_dir = project_root / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    venv_python = project_root / "venv" / "bin" / "python"
    if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execvpe(
            str(venv_python),
            [str(venv_python), str(target_script), *sys.argv[1:]],
            os.environ.copy(),
        )

    sys.path.insert(0, str(project_root))
    old_cwd = Path.cwd()
    os.chdir(project_root)
    try:
        runpy.run_path(str(target_script), run_name="__main__")
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
