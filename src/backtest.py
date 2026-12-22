"""Bewertung über mehrere Jahre (Walk-forward) und die Freigaberegel beider Modelle.

Warum nicht mehr ein einzelner 80/20-Schnitt
--------------------------------------------
Der Schnitt nach Datum wandert mit jedem neuen Tag weiter. Ab dem 17.12.2026 lag er im
Energiepreisschock vom Februar/März 2022: Das Training endete mit Wochenänderungen von
+9 bis +46 CHF, und derselbe Code, der am Vortag freigegeben wurde, fiel durch. Umgekehrt
bestand das Vorwärtsmodell vorher nur, weil der Schnitt günstig lag. Ein einzelner Schnitt
misst also vor allem, wo er liegt.

Hier wird jedes der letzten `BACKTEST_YEARS` Kalenderjahre einmal vorhergesagt, jeweils mit
einem Modell, das nur die Zeit davor kennt. Die Grenzen liegen fest auf dem 1. Januar und
verschieben sich nicht von Tag zu Tag.

Das Embargo steht nur in `yearly_folds`: Eine Trainingszeile zählt erst, wenn ihr ganzes
Label-Fenster vor dem Testjahr abgeschlossen ist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from model_contract import MAX_SKILL_VS_PERSISTENCE, MIN_TRAIN_ROWS, ContractError

# Zehn Jahre enthalten ruhige und bewegte Phasen (2020, 2022).
BACKTEST_YEARS = 10
# Mit weniger Jahren sagt "in mehr als der Hälfte der Jahre besser" nichts aus.
MIN_BACKTEST_YEARS = 3
# Ein angebrochenes Jahr zählt erst, wenn es genug Tage hat. Sonst entscheidet im Januar
# eine Handvoll Tage über ein ganzes Jahr der Bewertung.
MIN_DAYS_PER_YEAR = 90


@dataclass(frozen=True)
class YearFold:
    """Ein Testjahr. Die Masken beziehen sich auf die Zeilenreihenfolge des Frames."""

    year: int
    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class BacktestResult:
    """Vorhersagen aller Testjahre plus Kennzahlen je Jahr."""

    test: pd.DataFrame
    predicted_delta: np.ndarray
    by_year: dict[int, dict]

    @property
    def skill(self) -> float:
        """Modellfehler geteilt durch den Fehler von "Preis bleibt gleich", über alle Zeilen."""
        rows = np.array([v["rows"] for v in self.by_year.values()], dtype="float64")
        model = np.array([v["level_mse"] for v in self.by_year.values()])
        persistence = np.array([v["persistence_mse"] for v in self.by_year.values()])
        return _ratio(float((rows * model).sum()), float((rows * persistence).sum()))

    @property
    def years_better(self) -> int:
        return sum(v["skill"] < MAX_SKILL_VS_PERSISTENCE for v in self.by_year.values())


def _ratio(model_error: float, persistence_error: float) -> float:
    if persistence_error == 0.0:
        # "Preis bleibt gleich" war perfekt: Das lässt sich höchstens erreichen.
        return 1.0 if model_error == 0.0 else float("inf")
    return model_error / persistence_error


def _naive(dates: pd.Series) -> pd.Series:
    """Datumswerte ohne Zeitzone; Hopsworks liefert sie je nach Lesepfad in UTC."""
    dates = pd.to_datetime(dates).reset_index(drop=True)
    return dates.dt.tz_convert(None) if dates.dt.tz is not None else dates


def yearly_folds(
    anchor: pd.Series, label_end: pd.Series, years: int = BACKTEST_YEARS
) -> list[YearFold]:
    """Die letzten `years` Testjahre, ältestes zuerst.

    anchor     Tag, an dem die Vorhersage gemacht wird (`date` bzw. `origin_date`)
    label_end  letzter Tag, den das Label der Zeile braucht
    """
    anchor, label_end = _naive(anchor), _naive(label_end)
    if anchor.isna().any() or label_end.isna().any():
        raise ContractError("Zeilen ohne Datum lassen sich keinem Testjahr zuordnen")
    if (label_end < anchor).any():
        raise ContractError("ein Label endet vor dem Tag, an dem die Vorhersage gemacht wird")

    row_year = anchor.dt.year
    days_per_year = anchor.dt.normalize().groupby(row_year).nunique()

    folds: list[YearFold] = []
    for year in sorted(days_per_year.index, reverse=True):
        if days_per_year[year] < MIN_DAYS_PER_YEAR:
            continue
        train = (label_end < pd.Timestamp(int(year), 1, 1)).to_numpy()
        if train.sum() < MIN_TRAIN_ROWS:
            break  # noch ältere Jahre haben noch weniger Vorgeschichte
        folds.append(YearFold(int(year), train, (row_year == year).to_numpy()))
        if len(folds) == years:
            break
    if len(folds) < MIN_BACKTEST_YEARS:
        raise ContractError(
            f"nur {len(folds)} Testjahre mit genug Daten, nötig sind {MIN_BACKTEST_YEARS}"
        )
    return folds[::-1]


def run_backtest(
    frame: pd.DataFrame,
    folds: list[YearFold],
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    *,
    level_target: str,
    price_col: str,
) -> BacktestResult:
    """Trainiert je Testjahr ein Modell und sammelt dessen Vorhersagen.

    `fit_predict(train, test)` gibt die vorhergesagte Änderung gegenüber `price_col` zurück.
    """
    tests, deltas, by_year = [], [], {}
    for fold in folds:
        train, test = frame.loc[fold.train], frame.loc[fold.test]
        delta = np.asarray(fit_predict(train, test), dtype="float64")
        price = test[price_col].to_numpy(dtype="float64")
        truth = test[level_target].to_numpy(dtype="float64")
        level_mse = float(np.mean((truth - price - delta) ** 2))
        persistence_mse = float(np.mean((truth - price) ** 2))
        by_year[fold.year] = {
            "rows": int(len(test)),
            "level_mse": level_mse,
            "persistence_mse": persistence_mse,
            "skill": _ratio(level_mse, persistence_mse),
        }
        tests.append(test)
        deltas.append(delta)
    return BacktestResult(
        test=pd.concat(tests, ignore_index=True),
        predicted_delta=np.concatenate(deltas),
        by_year=by_year,
    )


def promotion_gate(result: BacktestResult) -> tuple[bool, str]:
    """Freigabe nur, wenn das Modell insgesamt UND in mehr als der Hälfte der Jahre besser ist.

    Die zweite Bedingung verhindert, dass ein einziges bewegtes Jahr den Gesamtwert trägt.
    """
    years = len(result.by_year)
    ok = result.skill < MAX_SKILL_VS_PERSISTENCE and result.years_better * 2 > years
    return ok, (
        f"Skill {result.skill:.3f} (nötig < {MAX_SKILL_VS_PERSISTENCE}), "
        f"besser als 'Preis bleibt gleich' in {result.years_better} von {years} Jahren "
        f"(nötig mehr als die Hälfte)"
    )


def report(result: BacktestResult) -> str:
    """Tabelle je Testjahr für das Job-Log."""
    lines = [
        f"  {year}: {v['rows']:6d} Zeilen, MSE {v['level_mse']:8.2f}, "
        f"'Preis bleibt gleich' {v['persistence_mse']:8.2f}, Skill {v['skill']:.3f}"
        for year, v in result.by_year.items()
    ]
    return "\n".join(lines)


def log_to_mlflow(result: BacktestResult, gate_ok: bool) -> None:
    """Schreibt Gesamtwert, Jahreswerte und Entscheid in den laufenden MLflow-Run."""
    import mlflow

    mlflow.log_param("evaluation", "walk_forward_years")
    mlflow.log_param("backtest_years", ",".join(str(y) for y in result.by_year))
    mlflow.log_metric("skill_vs_persistence", result.skill)
    mlflow.log_metric("backtest_years_better", result.years_better)
    for year, values in result.by_year.items():
        mlflow.log_metric(f"skill_{year}", values["skill"])
    mlflow.log_metric("promotion_gate", 1 if gate_ok else 0)


def summary(result: BacktestResult) -> dict:
    """Kurzfassung für den Vertrag im Modell-Artefakt."""
    return {
        "skill_vs_persistence": result.skill,
        "years_better": result.years_better,
        "skill_by_year": {str(y): v["skill"] for y, v in result.by_year.items()},
    }
