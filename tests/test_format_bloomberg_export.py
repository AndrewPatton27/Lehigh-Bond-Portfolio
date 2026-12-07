# All numbers below are made up; no Bloomberg data.
"""Tests for scripts/data/format_bloomberg_export.py: the command-line helper that turns a Bloomberg export into the
CSV the sim reads.

The export is made up and written to tmp_path. The default output path is not tested, because it lives in the repo's
data/raw folder.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sim.bloomberg import expected_columns, load_bond_data

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    """Import scripts/data/format_bloomberg_export.py as a module."""
    spec = importlib.util.spec_from_file_location(
        "format_bloomberg_export", ROOT / "scripts" / "data" / "format_bloomberg_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_export(dates):
    """A made-up Bloomberg export for the given business days, in the Excel add-in's column names."""
    return pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "PX_BID": 100.0,
        "PX_ASK": 101.0,
        "PX_LAST": 100.5,
        "YLD_YTM_MID": 5.0,  # percent
        "Z_SPRD_MID": 100.0,  # bp
        "CDS_5Y": 50.0,  # bp
    })


def test_main_writes_a_csv_the_loader_accepts(tmp_path, capsys):
    script = load_script()
    dates = pd.bdate_range("2020-01-02", "2022-12-30")
    export = made_up_export(dates)
    # a non-trading row with no data at all, the kind Excel BDH can produce: it must be dropped
    export = pd.concat([export, pd.DataFrame([{"date": "2020-01-04"}])], ignore_index=True)
    export = export.iloc[::-1].reset_index(drop=True)  # unsorted on purpose: the output must be sorted
    src = tmp_path / "export.csv"
    export.to_csv(src, index=False)
    out_path = tmp_path / "att.csv"

    script.main([str(src), str(out_path)])

    written = pd.read_csv(out_path)
    assert list(written.columns) == expected_columns("att")
    assert len(written) == len(dates)  # the all-blank row is gone
    assert written["date"].is_monotonic_increasing
    assert written["att_ytm"].iloc[0] == pytest.approx(0.05)
    assert written["att_zspread"].iloc[0] == pytest.approx(0.01)
    assert written["att_cds_5y"].iloc[0] == pytest.approx(0.005)
    assert str(out_path) in capsys.readouterr().out

    loaded = load_bond_data(out_path, "att", {"2022": ("2022-01-03", "2022-12-30"),
                                              "March 2020": ("2020-03-02", "2020-03-31")})
    assert len(loaded) == len(dates)
    assert np.isfinite(loaded["ytm"]).all()


def test_valid_export_leaves_no_temp_file(tmp_path):
    script = load_script()
    export = made_up_export(pd.bdate_range("2020-01-02", "2022-12-30"))
    src = tmp_path / "export.csv"
    export.to_csv(src, index=False)
    out_path = tmp_path / "att.csv"

    script.main([str(src), str(out_path)])

    assert out_path.exists()
    assert list(tmp_path.glob("*.tmp.csv")) == []


def test_main_rejects_an_export_missing_a_column(tmp_path, capsys):
    script = load_script()
    export = made_up_export(pd.bdate_range("2020-01-02", "2020-01-10")).drop(columns="CDS_5Y")
    src = tmp_path / "export.csv"
    export.to_csv(src, index=False)
    out_path = tmp_path / "att.csv"

    with pytest.raises(SystemExit) as exit_info:
        script.main([str(src), str(out_path)])

    assert exit_info.value.code == 1
    printed = capsys.readouterr().out
    assert printed.startswith("Export not valid:")
    assert "CDS_5Y" in printed
    assert not out_path.exists()
    assert list(tmp_path.glob("*.tmp.csv")) == []


def test_missing_export_path_exits_with_failure(tmp_path, capsys):
    script = load_script()
    with pytest.raises(SystemExit) as exit_info:
        script.main([str(tmp_path / "no_such_export.csv"), str(tmp_path / "att.csv")])
    assert exit_info.value.code == 1
    assert "Export failed" in capsys.readouterr().out
