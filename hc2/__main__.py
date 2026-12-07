"""Command line.

python -m hc2 batch <folder> --session settings.json [--out DIR] [--no-figures]
python -m hc2 analyze <file> [--session settings.json] [--out DIR]
python -m hc2 session-template settings.json
python -m hc2 synth <folder>
python -m hc2 gui [--port 8501]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXPORT_DIR = "Exported results"  # same as hc2.export.EXPORT_DIR (not imported: keeps the CLI start light)


def unique_tags(files: list[Path]) -> dict[Path, str]:
    """Dataset tag per file; files with the same stem get their extension appended."""
    from .io import default_tag

    tags = {f: default_tag(f) for f in files}
    counts: dict[str, int] = {}
    for t in tags.values():
        counts[t] = counts.get(t, 0) + 1
    for f, t in list(tags.items()):
        if counts[t] > 1:
            tags[f] = f"{t}_{f.suffix.lstrip('.').lower()}"
    return tags


def _analyze_one(path: Path, settings, outdir: Path, figures: bool, tag: str | None = None) -> int:
    from .export import export_all
    from .pipeline import analyse_file

    s = settings.__class__.from_dict(settings.to_dict())  # fresh copy per file
    s.tag = tag  # None = from the file name, so outputs never overwrite each other
    try:
        a = analyse_file(path, s)
    except Exception as exc:
        print(f"  ERROR {path.name}: {exc}")
        return 1
    files = export_all(a, outdir / a.tag, figures=figures)
    print(f"  {path.name}: {a.kind}, {len(a.blocks.blocks)} blocks, {len(a.fits)} fits -> {len(files)} files "
          f"in {outdir / a.tag}")
    for w in a.warnings():
        print(f"    ! {w}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hc2", description="Hc2 analysis of PPMS transport data")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("batch", help="analyse every .csv/.dat file in a folder with the same settings")
    b.add_argument("folder")
    b.add_argument("--session", help="session JSON with the settings (default: built-in defaults)")
    b.add_argument("--out", help="output folder (default: <folder>/Exported results)")
    b.add_argument("--no-figures", action="store_true")

    a = sub.add_parser("analyze", help="analyse one file")
    a.add_argument("file")
    a.add_argument("--session")
    a.add_argument("--out")
    a.add_argument("--no-figures", action="store_true")

    t = sub.add_parser("session-template", help="write a session file with the default settings")
    t.add_argument("path")

    sy = sub.add_parser("synth", help="write synthetic example data")
    sy.add_argument("folder")

    g = sub.add_parser("gui", help="start the Streamlit GUI on localhost")
    g.add_argument("--port", default="8501")
    g.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    args = ap.parse_args(argv)
    from .session import Settings

    if args.cmd in ("batch", "analyze"):
        settings = Settings.load(args.session) if args.session else Settings()
        figures = not args.no_figures
        if args.cmd == "batch":
            from .io import list_data_files

            folder = Path(args.folder)
            out = Path(args.out) if args.out else folder / EXPORT_DIR
            files = list_data_files(folder)
            if not files:
                print(f"no .csv or .dat files in {folder}")
                return 1
            print(f"{len(files)} files -> {out}")
            tags = unique_tags(files)
            errors = sum(_analyze_one(f, settings, out, figures, tags[f]) for f in files)
            return 1 if errors else 0
        f = Path(args.file)
        out = Path(args.out) if args.out else f.parent / EXPORT_DIR
        return _analyze_one(f, settings, out, figures)

    if args.cmd == "session-template":
        p = Settings().save(args.path)
        print(f"wrote {p}")
        return 0

    if args.cmd == "synth":
        from .synth import write_examples

        for p in write_examples(args.folder):
            print(f"wrote {p}")
        return 0

    if args.cmd == "gui":
        import threading
        import webbrowser

        root = Path(__file__).resolve().parent.parent
        app = root / "app" / "hc2_app.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "localhost",
               "--server.port", str(args.port), "--server.headless", "true",
               "--browser.gatherUsageStats", "false", "--global.developmentMode", "false"]
        url = f"http://localhost:{args.port}"
        if not args.no_browser:
            threading.Timer(2.5, lambda: webbrowser.open(url)).start()
        print(f"Hc2 GUI on {url}  (Ctrl+C to stop)")
        # run from the repository folder so .streamlit/config.toml is used
        return subprocess.call(cmd, cwd=root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
