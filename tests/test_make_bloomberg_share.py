# All numbers below are made up; no Bloomberg data.
"""Tests for scripts/data/make_bloomberg_share.py: the team data pack (folder, Excel, CSV, README, machine/ copies,
zip).

The CSV and the team numbers JSON are made up and written to tmp_path. The script's paths are monkeypatched to
tmp_path, so the real data folder and share/ are never touched.
"""

import importlib.util
import json
import zipfile
from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from sim.bloomberg import expected_columns

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "att"
# Weekdays from 2020-01-02 to 2023-01-03: covers the 2022 and the 2020 placeholder periods, so the coverage check
# passes with the placeholder anchors too.
DAYS = pd.bdate_range("2020-01-02", "2023-01-03").strftime("%Y-%m-%d").tolist()
FOLDER = "att_4p35_2029_bloomberg_2020-01-02_2023-01-03"


def load_script():
    """Import scripts/data/make_bloomberg_share.py as a module."""
    spec = importlib.util.spec_from_file_location(
        "make_bloomberg_share", ROOT / "scripts" / "data" / "make_bloomberg_share.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


share = load_script()


def write_csv(path: Path, blank_row: int | None = None) -> Path:
    """Write made-up engine-format rows for every day in DAYS. `blank_row` blanks px_last on that row."""
    header = expected_columns(PREFIX)
    lines = [",".join(header)]
    for i, day in enumerate(DAYS):
        last = "" if i == blank_row else "99.25"
        lines.append(",".join([day, "99.0", "99.5", last, "0.0500", "0.0100", "0.0050"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_json(path: Path) -> Path:
    """Write made-up team numbers: one period covering DAYS and made-up reported results."""
    doc = {
        "description": "made up test numbers",
        "periods": {"Test period": {"start": "2020-01-02", "end": "2022-12-30",
                                    "anchor_date": "2020-01-02", "anchor_spread": 0.0100}},
        "reported": {"Test period": {"unhedged_return": 0.02, "hedged_return": 0.01, "variance_cut": 0.5,
                                     "futures_offset": 0.4, "yield_variance_removed": 0.3}},
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Point the script at made-up files in tmp_path and return them."""
    csv = write_csv(tmp_path / "att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv")
    js = write_json(tmp_path / "finance_team_bloomberg_anchors.json")
    share_dir = tmp_path / "share"
    monkeypatch.setattr(share, "CSV_PATH", csv)
    monkeypatch.setattr(share, "JSON_PATH", js)
    monkeypatch.setattr(share, "SHARE_DIR", share_dir)
    return {"csv": csv, "json": js, "share": share_dir, "folder": share_dir / FOLDER}


def test_build_writes_pack_files(paths):
    """A full run writes the folder with README, Excel, CSV and machine/ copies, and the zip."""
    assert share.main([]) == 0
    folder = paths["folder"]
    for name in ["README.txt", "att_4p35_2029_daily.xlsx", "att_4p35_2029_daily.csv",
                 "machine/att_4p35_2029_bloomberg_2020-01-02_2025-01-02.csv",
                 "machine/finance_team_bloomberg_anchors.json"]:
        assert (folder / name).is_file(), name
    assert (paths["share"] / f"{FOLDER}.zip").is_file()


def test_machine_copies_are_exact(paths):
    """The machine/ files are byte-for-byte copies of the files the scripts read."""
    share.main([])
    assert (paths["folder"] / "machine" / paths["csv"].name).read_bytes() == paths["csv"].read_bytes()
    assert (paths["folder"] / "machine" / paths["json"].name).read_bytes() == paths["json"].read_bytes()


def test_unit_conversion():
    """Decimals become percent for yields (0.0512 -> 5.12) and bp for spreads (0.0108 -> 108)."""
    index = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], name="date")
    data = pd.DataFrame({"px_bid": [99.0, None], "px_ask": [99.5, 99.6], "px_last": [99.25, 99.3],
                         "ytm": [0.0512, 0.0513], "zspread": [0.0108, 0.0109], "cds_5y": [0.0050, 0.0051]},
                        index=index)
    table = share.daily_table(data)
    assert list(table.columns) == share.DAILY_COLUMNS
    assert table["Yield to maturity (%)"].iloc[0] == pytest.approx(5.12)
    assert table["Z-spread (bp)"].iloc[0] == pytest.approx(108.0)
    assert table["5Y CDS (bp)"].iloc[0] == pytest.approx(50.0)
    assert pd.isna(table["Bid price (per 100)"].iloc[1])  # blank bid stays blank


def test_sheet_names_and_formatting(paths):
    """The workbook has the four sheets, bold headers, a frozen top row and yyyy-mm-dd dates."""
    share.main([])
    wb = openpyxl.load_workbook(paths["folder"] / "att_4p35_2029_daily.xlsx")
    assert wb.sheetnames == ["About", "Daily data", "Fields", "Team anchors"]
    ws = wb["Daily data"]
    assert ws.freeze_panes == "A2"
    assert ws["A1"].font.bold
    assert [ws.cell(row=1, column=j).value for j in range(1, 8)] == share.DAILY_COLUMNS
    assert ws["A2"].value == datetime(2020, 1, 2)
    assert ws["A2"].number_format == "yyyy-mm-dd"
    assert ws["E2"].value == pytest.approx(5.0)  # 0.0500 decimal -> 5.000 %
    assert ws["F2"].value == pytest.approx(100.0)  # 0.0100 -> 100.0 bp
    assert ws.column_dimensions["A"].width >= 10


def test_team_anchors_sheet(paths):
    """Team anchors shows the anchor spread in bp and the reported results."""
    share.main([])
    ws = openpyxl.load_workbook(paths["folder"] / "att_4p35_2029_daily.xlsx")["Team anchors"]
    assert [ws.cell(row=2, column=j).value for j in range(1, 6)] == \
        ["Period", "Start", "End", "Anchor date", "Anchor spread (bp)"]
    assert ws["E3"].value == pytest.approx(100.0)
    values = {ws.cell(row=r, column=2).value: ws.cell(row=r, column=3).value for r in range(1, ws.max_row + 1)}
    assert values["unhedged_return"] == pytest.approx(0.02)


def test_missing_json_skips_anchors(paths):
    """Without the team numbers JSON the pack has no Team anchors sheet and no JSON copy."""
    paths["json"].unlink()
    assert share.main([]) == 0
    folder = paths["folder"]
    wb = openpyxl.load_workbook(folder / "att_4p35_2029_daily.xlsx")
    assert "Team anchors" not in wb.sheetnames
    assert not (folder / "machine" / "finance_team_bloomberg_anchors.json").exists()
    assert "not included" in (folder / "README.txt").read_text(encoding="utf-8")


def test_missing_csv_exits_1(paths):
    """A missing CSV prints a message, returns 1 and writes nothing."""
    paths["csv"].unlink()
    assert share.main([]) == 1
    assert not paths["share"].exists()


def test_bad_csv_exits_1(paths):
    """A CSV that fails the checks (a blank price) returns 1 and writes no zip."""
    write_csv(paths["csv"], blank_row=10)
    assert share.main([]) == 1
    assert not paths["share"].exists() or not list(paths["share"].glob("*.zip"))


def test_zip_contains_every_file(paths):
    """The zip holds every file in the folder, under the folder's name."""
    share.main([])
    folder = paths["folder"]
    expected = sorted(f"{FOLDER}/{p.relative_to(folder).as_posix()}" for p in folder.rglob("*") if p.is_file())
    with zipfile.ZipFile(paths["share"] / f"{FOLDER}.zip") as zf:
        assert sorted(zf.namelist()) == expected
        assert len(expected) == 5


def test_pulled_by_and_on_in_readme(paths):
    """The pull details from the command line go into the README; the default is "not recorded"."""
    share.main([])
    readme = (paths["folder"] / "README.txt").read_text(encoding="utf-8")
    assert "Pulled by: not recorded" in readme and "Pulled on: not recorded" in readme

    share.main(["--pulled-by", "Test Person", "--pulled-on", "2026-12-07"])
    readme = (paths["folder"] / "README.txt").read_text(encoding="utf-8")
    assert "Pulled by: Test Person" in readme
    assert "Pulled on: 2026-12-07" in readme


def test_licence_note_on_about_sheet(paths):
    """The licence line is on the About sheet and in the README."""
    share.main([])
    wb = openpyxl.load_workbook(paths["folder"] / "att_4p35_2029_daily.xlsx")
    cells = [c.value for row in wb["About"].iter_rows() for c in row]
    assert share.LICENCE in cells
    assert share.LICENCE in (paths["folder"] / "README.txt").read_text(encoding="utf-8")


def test_rerun_removes_stale_files(paths):
    """A second run clears files left in the folder by an earlier build."""
    share.main([])
    stale = paths["folder"] / "old_leftover.txt"
    stale.write_text("old", encoding="utf-8")
    share.main([])
    assert not stale.exists()


def test_bad_pulled_on_rejected():
    """--pulled-on must be a real yyyy-mm-dd date."""
    with pytest.raises(SystemExit):
        share.parse_args(["--pulled-on", "2026-13-01"])
    with pytest.raises(SystemExit):
        share.parse_args(["--pulled-on", "2026/12/07"])
    assert share.parse_args(["--pulled-on", "2026-12-07"]).pulled_on == "2026-12-07"
