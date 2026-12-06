# Optional EXE of `mira-gui` (MI-95, GUI-E8)

Status: **built 2026-12-06** on the development PC (smoke test passed, see below); the test protocol on a PC
without Python is still open. The standard delivery stays the uv environment (GUI-E8); the EXE is only for viewing
files (no hardware, no DHM service).

## Build

Run from the folder that holds the repositories (`Code/`); the build environment and the output stay outside the
repository:

```bash
py -3.14 -m venv _exe_build/venv-mira
_exe_build/venv-mira/Scripts/python -m pip install ./nfqt "./MIRA[gui,io]" pyinstaller
_exe_build/venv-mira/Scripts/pyinstaller --noconfirm --windowed --name mira-gui \
    --distpath _exe_build/dist --workpath _exe_build/work --specpath _exe_build/spec \
    --collect-submodules mira.gui --collect-data mira \
    MIRA/tools/exe/mira_gui.py
```

- The entry is `tools/exe/mira_gui.py` (absolute import); `src/mira/gui/__main__.py` imports relatively and cannot
  be a frozen entry script.
- pip needs Windows paths (`C:/…`), not Git-Bash paths (`/c/…`), for local packages with extras.
- Harmless build warnings: `pyqtgraph.opengl` (no PyOpenGL) and the hidden import `scipy.special._cdflib`.

## Build of 2026-12-06

| Item | Value |
|---|---|
| PC / OS | development PC, Windows 11 Home 10.0.26300 |
| Python / PyInstaller / PySide6 | 3.14.10 / 6.22.3 / 6.12.1 |
| Output | `Code/_exe_build/dist/mira-gui/` (399 MB), archive `mira-gui.zip` (168 MB) |
| SHA-256 of `mira-gui.zip` | `09b1134d60cd9408f6bd45d7f3059925276fd7d63de4882c1787c98f885ad037` |
| SHA-256 of `mira-gui.exe` (launcher only) | `180d55eaee54e0437e7a8f856b2624db437815d7091d2ecac8b736a4e83a7416` |
| Smoke test | started on the build PC, main window "MIRA" open after 25 s, no error dialog |

The archive is the deliverable (the launcher needs the `_internal` folder next to it); the folder is not versioned.

## Test protocol (to fill in on the target PC)

| # | Step | Expected | Result |
|---|---|---|---|
| 1 | Start `mira-gui.exe` on a PC without Python | main window with the tabs Deviation, Registration, Surface | |
| 2 | Open a height map (`.npy` / `.tif`) in the Surface tab | map shown, parameters computed | |
| 3 | Move the λc / λs lines in the PSD plot | lines cannot cross, form fields follow | |
| 4 | Open a stored `LayerProduct` / `DeviationReport` (copy of an `experiment.h5`) | map, statistics, histogram | |
| 5 | Registration Inspector with two exported frames | shift shown, overlay updates | |
| 6 | Close and restart | window layout and recent files restored, nothing opened automatically | |

Record date, PC, Windows version, EXE size and the results in `WORKLOG.md`.
