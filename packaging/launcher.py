"""Entry point for the frozen Windows build (PyInstaller).

The workspace runs the engine as `<python> -m pcg ...` child processes. Frozen, sys.executable
is this exe, so those children arrive here as `BPM_Analyzer.exe -m pcg ...`: drop the `-m pcg`
and hand the rest to the CLI, the same as `python -m pcg` would.
"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()  # batch analysis uses a ProcessPoolExecutor
    argv = sys.argv[1:]
    if argv[:2] == ["-m", "pcg"]:
        argv = argv[2:]
    from pcg.cli import main

    sys.exit(main(argv))
