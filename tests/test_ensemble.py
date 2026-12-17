"""Ensemble tests using only synthetic, held-out predictions."""
import sys

import numpy as np
import pandas as pd
import pytest

from lmdsurv.ensemble import (
    combine_predictions,
    ensemble_files,
    main,
    rank_normalise,
    survival_at,
)


def member():
    return pd.DataFrame({
        "patient_id": ["P3", "P1", "P2"],
        "partition": "honest_broker", "fold": -1, "role": "hb", "seed": 0, "model": "lmdsurv",
        "time": [100.0, 500.0, 400.0], "event": [1, 0, 1],
        "entry": [132.0, 164.0, 180.0], "dt": [135.0, 157.0, 160.0],
        "risk": [10.0, -5.0, 0.0],
        "surv_30": [0.9, 0.99, 0.95], "surv_365.25": [0.5, 0.9, 0.7],
        "surv_730.5": [0.3, 0.8, 0.6],
    })


def test_cli_combines_aligned_members(tmp_path, monkeypatch, capsys):
    a = member()
    b = a.assign(
        risk=[0.2, 0.1, 0.1], seed=1, partition="hb",
        surv_30=[0.8, 0.97, 0.9],
        **{"surv_365.25": [0.6, 0.8, 0.6], "surv_730.5": [0.2, 0.7, 0.5]},
    ).iloc[::-1, ::-1]
    files = [tmp_path / "member1.parquet", tmp_path / "member2.parquet"]
    for path, table in zip(files, (a, b), strict=True):
        table.to_parquet(path, index=False)
    output = tmp_path / "results" / "ensemble.parquet"
    monkeypatch.setattr(sys, "argv", ["ensemble", "--output", str(output), *map(str, files)])
    main()
    assert "2 members for 3 patients" in capsys.readouterr().out
    out = pd.read_parquet(output)
    assert out["patient_id"].tolist() == ["P1", "P2", "P3"]
    assert (out["n_members"] == 2).all()
    np.testing.assert_allclose(out["surv_365.25"], [0.85, 0.65, 0.55])
    np.testing.assert_allclose(out["risk"], [0.125, 0.375, 1.0])
    np.testing.assert_allclose(out["risk_member_sd"], [0.25 / np.sqrt(2)] * 2 + [0])
    np.testing.assert_allclose(out["risk_mean_1y"], 1 - out["surv_365.25"])
    pd.testing.assert_frame_equal(out, combine_predictions([a, b]))
    with pytest.raises(FileExistsError):
        ensemble_files(files, files[0])
    with pytest.raises(ValueError, match="repeated"):
        ensemble_files(files + files, tmp_path / "other.parquet")


def test_outer_fold_single_member_and_interpolation():
    table = member().assign(partition="development", fold=0, role="test")
    out = combine_predictions([table], strict=True)
    assert out["risk"].tolist() == [0.0, 0.5, 1.0]
    np.testing.assert_allclose(out["risk_member_sd"], 0)
    np.testing.assert_allclose(rank_normalise([0.0]), [0.5])
    np.testing.assert_allclose(survival_at(table, [0, 30, 350, 365.25])[0], [1, 0.9, 0.9, 0.5])
    # Non-strict library calls retain the shared-grid behaviour.
    common = combine_predictions([table, table.drop(columns="surv_730.5")])
    assert "surv_730.5" not in common


@pytest.mark.parametrize(("column", "bad", "message"), [
    ("patient_id", None, "missing patient_id"),
    ("patient_id", "P1", "duplicated"),
    ("patient_id", "Other", "different patients"),
    ("event", 3, "binary"),
    ("event", 0, "disagrees"),
    ("time", -1.0, "nonnegative"),
    ("time", 100.01, "disagrees"),
    ("entry", 99.0, "disagrees"),
    ("dt", 1.0, "disagrees"),
    ("fold", 1, "one partition"),
    ("partition", "development", "one partition"),
    ("role", "inner_val", "held-out"),
    ("risk", np.nan, "finite"),
    ("risk", np.inf, "finite"),
    ("surv_30", np.nan, "finite"),
    ("surv_30", 1.1, "probabilities"),
    ("surv_30", 0.4, "non-increasing"),
    ("surv_730.5", -0.01, "probabilities"),
])
def test_reject_invalid_rows(column, bad, message):
    a = member()
    b = a.copy()
    b.loc[0, column] = bad
    with pytest.raises(ValueError, match=message):
        combine_predictions([a, b], strict=True)


def test_reject_different_targets_and_grids():
    a = member()
    b = a.assign(partition="development", role="test", fold=2)
    with pytest.raises(ValueError, match="fold"):
        combine_predictions([b, b.assign(fold=3)], strict=True)
    with pytest.raises(ValueError, match="partition"):
        combine_predictions([a.assign(fold=1)], strict=True)
    with pytest.raises(ValueError, match="grid"):
        combine_predictions([a, a.drop(columns="surv_30")], strict=True)
    with pytest.raises(ValueError, match="unique"):
        combine_predictions([a.assign(**{"surv_30.0": a["surv_30"]})], strict=True)
    with pytest.raises(ValueError, match="missing columns"):
        combine_predictions([a.drop(columns="event")], strict=True)
    with pytest.raises(ValueError, match="empty"):
        combine_predictions([a.iloc[:0]], strict=True)
    with pytest.raises(ValueError, match="one-year"):
        combine_predictions([a.drop(columns=["surv_365.25", "surv_730.5"])], strict=True)


def test_cli_failure_does_not_publish(tmp_path, monkeypatch, capsys):
    path = tmp_path / "validation.parquet"
    output = tmp_path / "output.parquet"
    member().assign(role="inner_val").to_parquet(path)
    monkeypatch.setattr(sys, "argv", ["ensemble", "--output", str(output), str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "held-out" in capsys.readouterr().err
    assert not output.exists()
