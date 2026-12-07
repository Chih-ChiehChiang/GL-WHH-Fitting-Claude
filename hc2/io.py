"""Reading PPMS data files (CSV export or native .dat) into a tidy table.

Internal units: temperature in K, field in tesla, resistance in ohm.
"""
from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

OE_PER_T = 1.0e4

# Column-name patterns (matched case-insensitively against the start of the name).
_T_PREFIXES = ("temperature",)
_H_PREFIXES = ("magnetic field", "field")
_TIME_PREFIXES = ("time stamp", "timestamp", "time")
_RES_PATTERNS = (
    re.compile(r"^bridge\s*(\d+)\s*resistance", re.I),
    re.compile(r"^resistance\s*ch\s*(\d+)", re.I),
    re.compile(r"^ch\s*(\d+)\s*resistance", re.I),
)
_EXC_PATTERNS = (
    re.compile(r"^bridge\s*(\d+)\s*excitation", re.I),
    re.compile(r"^excitation\s*ch\s*(\d+)", re.I),
    re.compile(r"^ch\s*(\d+)\s*excitation", re.I),
)


@dataclass
class Channel:
    """One measurement channel (one PPMS bridge = one sample)."""

    key: str  # stable internal key, e.g. "Ch2"
    name: str  # display name, user-renamable
    r_col: str  # source column for resistance
    exc_col: str | None = None  # source column for excitation, if present


@dataclass
class PPMSData:
    """A loaded data file.

    ``df`` always has columns ``T`` (K), ``H`` (T) and, if present, ``time`` (s),
    plus ``R_<key>`` and ``I_<key>`` (excitation, source units) per channel.
    Rows keep the original file order; ``row`` is the original row number.
    """

    path: Path
    df: pd.DataFrame
    channels: dict[str, Channel]
    raw_columns: list[str]
    field_unit: str
    notes: list[str] = field(default_factory=list)

    @property
    def tag(self) -> str:
        return default_tag(self.path)

    def rename_channels(self, names: dict[str, str]) -> None:
        for key, name in names.items():
            if key in self.channels and name:
                self.channels[key].name = str(name)


def default_tag(path: str | Path) -> str:
    """Dataset tag used as a prefix for every output file."""
    stem = Path(path).stem
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")
    return tag or "dataset"


def _find_col(columns: list[str], prefixes: tuple[str, ...]) -> str | None:
    low = [c.strip().lower() for c in columns]
    for p in prefixes:
        for c, lc in zip(columns, low):
            if lc.startswith(p):
                return c
    return None


def _find_numbered(columns: list[str], patterns) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in columns:
        for pat in patterns:
            m = pat.match(c.strip())
            if m:
                out.setdefault(f"Ch{int(m.group(1))}", c)
                break
    return out


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _table_text(text: str) -> tuple[str, list[str]]:
    """Return the CSV table part of the file (after ``[Data]`` for .dat files)."""
    notes = []
    lines = text.splitlines()
    for i, line in enumerate(lines[:5000]):
        if line.strip().lower() == "[data]":
            notes.append("PPMS .dat header found; table read after [Data].")
            return "\n".join(lines[i + 1 :]), notes
    return text, notes


def field_scale(col_name: str) -> tuple[float, str]:
    """Factor converting the field column to tesla, and the detected unit."""
    m = re.search(r"\(([^)]*)\)", col_name)
    unit = (m.group(1).strip() if m else "Oe").lower()
    if unit in ("t", "tesla"):
        return 1.0, "T"
    if unit in ("kOe".lower(),):
        return 0.1, "kOe"
    if unit in ("mt",):
        return 1e-3, "mT"
    return 1.0 / OE_PER_T, "Oe"


def load_ppms(path: str | Path) -> PPMSData:
    """Load a PPMS CSV export or native .dat file."""
    path = Path(path)
    text, notes = _table_text(_read_text(path))
    df_raw = pd.read_csv(_io.StringIO(text), sep=",", skipinitialspace=True, low_memory=False)
    df_raw.columns = [str(c).strip() for c in df_raw.columns]
    cols = list(df_raw.columns)

    t_col = _find_col(cols, _T_PREFIXES)
    h_col = _find_col(cols, _H_PREFIXES)
    if t_col is None or h_col is None:
        raise ValueError(
            f"{path.name}: could not find temperature and magnetic-field columns "
            f"(found: {cols[:12]}...)"
        )
    time_col = _find_col(cols, _TIME_PREFIXES)
    r_cols = _find_numbered(cols, _RES_PATTERNS)
    e_cols = _find_numbered(cols, _EXC_PATTERNS)
    if not r_cols:
        raise ValueError(f"{path.name}: no 'Bridge N Resistance' columns found.")

    scale, unit = field_scale(h_col)
    num = lambda c: pd.to_numeric(df_raw[c], errors="coerce")  # noqa: E731
    out = pd.DataFrame({"row": np.arange(len(df_raw)), "T": num(t_col), "H": num(h_col) * scale})
    if time_col is not None:
        out["time"] = num(time_col)

    channels: dict[str, Channel] = {}
    for key in sorted(r_cols, key=lambda k: int(k[2:])):
        r = num(r_cols[key])
        if r.notna().sum() == 0:
            notes.append(f"{key}: resistance column is empty; skipped.")
            continue
        out[f"R_{key}"] = r
        exc = e_cols.get(key)
        if exc is not None:
            out[f"I_{key}"] = num(exc)
        channels[key] = Channel(key=key, name=key, r_col=r_cols[key], exc_col=exc)

    n0 = len(out)
    out = out[out["T"].notna() & out["H"].notna()].reset_index(drop=True)
    if len(out) < n0:
        notes.append(f"{n0 - len(out)} rows without temperature or field were ignored.")
    return PPMSData(path=path, df=out, channels=channels, raw_columns=cols, field_unit=unit, notes=notes)


def list_data_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in (".csv", ".dat") and p.is_file()]
    return files


# --- pasted tables (H-T points copied from a spreadsheet, Origin or a text file) -------

FIELD_UNITS = {"T": 1.0, "mT": 1e-3, "kOe": 0.1, "Oe": 1e-4}
TEMP_UNITS = {"K": 1.0, "mK": 1e-3}


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def parse_text_table(text: str) -> pd.DataFrame:
    """Columns pasted as text: tab, semicolon, comma or whitespace separated, with an
    optional header row. Mostly numeric columns become floats (empty or text cells NaN);
    other columns stay text (e.g. a sample or criterion name)."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Nothing pasted.")
    head = "\n".join(lines[:5])
    sep = "\t" if "\t" in head else ";" if ";" in head else "," if "," in head else None
    rows = [[c.strip() for c in (ln.split(sep) if sep else ln.split())] for ln in lines]
    header: list[str] = []
    # header: the first row has text where the next row has a number (a text column such as
    # a sample name does not make a data row a header)
    if len(rows) > 1 and any(c and not _is_number(c) and i < len(rows[1]) and _is_number(rows[1][i])
                             for i, c in enumerate(rows[0])):
        header, rows = rows[0], rows[1:]
    n = max(len(r) for r in rows)
    if n < 2:
        raise ValueError("Need at least two columns (temperature and field).")
    names, seen = [], set()
    for i in range(n):
        nm = header[i] if i < len(header) and header[i] else f"column {i + 1}"
        while nm in seen:
            nm += "'"
        seen.add(nm)
        names.append(nm)
    df = pd.DataFrame([r + [""] * (n - len(r)) for r in rows], columns=names)
    for c in df.columns:
        num = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
        if num.notna().sum() >= max(1, 0.5 * (df[c] != "").sum()):
            df[c] = num
    return df


def points_from_table(df: pd.DataFrame, t_col: str, h_col: str, t_unit: str = "K", h_unit: str = "T",
                      group_col: str | None = None, name: str = "pasted", t_err_col: str | None = None,
                      h_err_col: str | None = None) -> pd.DataFrame:
    """H-T points table (same columns as Analysis.points) from a pasted table. Fields are
    taken as |H|; each value of ``group_col`` becomes its own criterion (fitted separately).
    Optional error columns (same units as T and H) become sigma_T_in and sigma_H_in."""
    T = pd.to_numeric(df[t_col], errors="coerce").to_numpy(float) * TEMP_UNITS[t_unit]
    H = np.abs(pd.to_numeric(df[h_col], errors="coerce").to_numpy(float)) * FIELD_UNITS[h_unit]
    groups = df[group_col].astype(str).to_numpy() if group_col else np.full(len(df), name, dtype=object)
    p = pd.DataFrame({"channel": "pasted", "channel_name": name, "source": "pasted", "criterion": groups,
                      "T": T, "H": H, "setpoint": np.nan, "branch": "pasted", "curve_id": "pasted",
                      "point_id": [f"row {i + 1}" for i in range(len(df))], "resolution": np.nan, "flags": ""})
    for col, unit, out in ((t_err_col, TEMP_UNITS[t_unit], "sigma_T_in"), (h_err_col, FIELD_UNITS[h_unit], "sigma_H_in")):
        p[out] = (np.abs(pd.to_numeric(df[col], errors="coerce").to_numpy(float)) * unit if col
                  else np.full(len(df), np.nan))
    return p[np.isfinite(p["T"]) & np.isfinite(p["H"])].reset_index(drop=True)
