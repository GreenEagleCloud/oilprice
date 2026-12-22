"""Tests der Mehrjahresprüfung: Jahresgrenzen, Embargo, Kennzahlen, Freigaberegel."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backtest  # noqa: E402
import hw_training_pipeline as weekly  # noqa: E402
import training_pipeline as tp  # noqa: E402
from model_contract import DELTA_TARGET, LEVEL_TARGET, ContractError  # noqa: E402

HORIZON = pd.Timedelta(days=7)


def _frame(start: str, end: str) -> pd.DataFrame:
    """Tagesreihe, deren Wochenänderung im Kalenderjahr exakt bekannt ist."""
    dates = pd.date_range(start, end, freq="D")
    price = 80.0 + np.arange(len(dates)) * 0.01
    delta = np.where(dates.month <= 6, 2.0, -2.0)
    return pd.DataFrame(
        {"date": dates, "current_price": price, DELTA_TARGET: delta, LEVEL_TARGET: price + delta}
    )


def _folds(frame: pd.DataFrame, **kwargs):
    return backtest.yearly_folds(frame["date"], frame["date"] + HORIZON, **kwargs)


def _run(frame: pd.DataFrame, fit_predict, **kwargs):
    return backtest.run_backtest(
        frame,
        _folds(frame, **kwargs),
        fit_predict,
        level_target=LEVEL_TARGET,
        price_col="current_price",
    )


def _result(skills: dict[int, tuple[float, float]]) -> backtest.BacktestResult:
    """Ergebnis aus {Jahr: (Modellfehler, Fehler von 'Preis bleibt gleich')}."""
    return backtest.BacktestResult(
        test=pd.DataFrame(),
        predicted_delta=np.array([]),
        by_year={
            year: {"rows": 365, "level_mse": m, "persistence_mse": p, "skill": m / p}
            for year, (m, p) in skills.items()
        },
    )


# ------------------------------------------------------------ Aufteilung ----
def test_no_training_label_reaches_the_test_year():
    frame = _frame("2010-01-01", "2020-12-31")
    for fold in _folds(frame):
        train, test = frame.loc[fold.train], frame.loc[fold.test]
        assert set(test["date"].dt.year) == {fold.year}
        assert (train["date"] + HORIZON).max() < test["date"].min()
        # Nur das Embargo fehlt: Der letzte nutzbare Tag liegt 8 Tage vor dem 1. Januar.
        assert train["date"].max() == pd.Timestamp(fold.year, 1, 1) - pd.Timedelta(days=8)


def test_the_last_ten_years_are_used_oldest_first():
    years = [f.year for f in _folds(_frame("2003-01-01", "2026-12-22"))]
    assert years == list(range(2017, 2027))


def test_boundaries_do_not_move_from_day_to_day():
    """Der Fehler des Einzelschnitts: Ein Tag mehr Daten verschob Training und Test."""
    today = _frame("2010-01-01", "2026-12-21")
    tomorrow = _frame("2010-01-01", "2026-12-22")
    for a, b in zip(_folds(today), _folds(tomorrow), strict=True):
        assert a.year == b.year
        assert a.train.sum() == b.train.sum()


def test_a_year_that_has_just_started_is_not_judged_yet():
    january = _frame("2010-01-01", "2026-01-31")
    assert _folds(january)[-1].year == 2025
    assert _folds(_frame("2010-01-01", "2026-04-15"))[-1].year == 2026


def test_too_little_history_is_rejected():
    with pytest.raises(ContractError, match="Testjahre"):
        _folds(_frame("2022-01-01", "2026-06-30"))


def test_folds_follow_the_row_order_of_the_frame():
    frame = _frame("2010-01-01", "2020-12-31")
    shuffled = frame.sample(frac=1.0, random_state=1)
    for fold in _folds(shuffled):
        assert set(shuffled.loc[fold.test, "date"].dt.year) == {fold.year}


def test_dates_in_utc_give_the_same_folds():
    frame = _frame("2010-01-01", "2020-12-31")
    utc = frame.assign(date=frame["date"].dt.tz_localize("UTC"))
    for a, b in zip(_folds(frame), _folds(utc), strict=True):
        assert a.year == b.year
        assert (a.train == b.train).all() and (a.test == b.test).all()


def test_missing_dates_and_impossible_labels_are_rejected():
    frame = _frame("2010-01-01", "2020-12-31")
    with pytest.raises(ContractError, match="ohne Datum"):
        backtest.yearly_folds(frame["date"].where(frame.index > 0), frame["date"] + HORIZON)
    with pytest.raises(ContractError, match="endet vor"):
        backtest.yearly_folds(frame["date"], frame["date"] - HORIZON)


# ------------------------------------------------------------- Kennzahlen ----
def test_predicting_no_change_scores_exactly_one():
    result = _run(_frame("2010-01-01", "2020-12-31"), lambda train, test: np.zeros(len(test)))
    assert result.skill == pytest.approx(1.0)
    assert result.years_better == 0
    assert backtest.promotion_gate(result)[0] is False


def test_a_perfect_model_is_promoted():
    result = _run(_frame("2010-01-01", "2020-12-31"), lambda train, test: test[DELTA_TARGET])
    assert result.skill == pytest.approx(0.0)
    assert result.years_better == len(result.by_year)
    assert backtest.promotion_gate(result)[0] is True


def test_overall_skill_equals_the_skill_over_all_rows():
    """Jahre mit weniger Zeilen dürfen nicht gleich schwer wiegen."""
    frame = _frame("2010-01-01", "2020-05-31")
    rng = np.random.default_rng(3)
    result = _run(frame, lambda train, test: rng.normal(0.0, 1.0, len(test)))
    truth = result.test[LEVEL_TARGET] - result.test["current_price"]
    expected = ((truth - result.predicted_delta) ** 2).sum() / (truth**2).sum()
    assert result.skill == pytest.approx(expected)
    assert result.skill == pytest.approx(
        tp.score_predictions(result.test, result.predicted_delta)["skill_vs_persistence"]
    )


# --------------------------------------------------------------- Freigabe ----
def test_one_lucky_year_does_not_carry_the_promotion():
    lucky = _result({2021: (1.1, 1.0), 2022: (10.0, 100.0), 2023: (1.1, 1.0), 2024: (1.1, 1.0)})
    assert lucky.skill < 1.0
    ok, reason = backtest.promotion_gate(lucky)
    assert ok is False
    assert "1 von 4 Jahren" in reason


def test_half_of_the_years_is_not_enough():
    assert not backtest.promotion_gate(
        _result({2021: (0.5, 1.0), 2022: (0.5, 1.0), 2023: (1.1, 1.0), 2024: (1.1, 1.0)})
    )[0]
    assert backtest.promotion_gate(
        _result({2021: (0.5, 1.0), 2022: (0.5, 1.0), 2023: (0.5, 1.0), 2024: (1.1, 1.0)})
    )[0]


def test_many_good_years_do_not_hide_a_disaster():
    result = _result({2021: (0.9, 1.0), 2022: (900.0, 100.0), 2023: (0.9, 1.0), 2024: (0.9, 1.0)})
    assert result.years_better == 3
    assert backtest.promotion_gate(result)[0] is False


# ------------------------------------------------------------ Wochenmodell ----
def test_weekly_backtest_trains_only_on_the_past(monkeypatch):
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(X["date"].max())

        def predict(self, X):
            assert X["date"].min() - seen[-1] > HORIZON
            return np.zeros(len(X))

    monkeypatch.setattr(weekly, "build_model", lambda X: Spy())
    frame = _frame("2010-01-01", "2020-12-31")
    folds = _folds(frame)
    result = weekly.backtest_weekly_model(frame, ["current_price", "date"], folds)
    assert len(seen) == len(folds) == len(result.by_year)
