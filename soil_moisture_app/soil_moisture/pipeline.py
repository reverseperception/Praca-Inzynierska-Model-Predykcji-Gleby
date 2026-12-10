"""
Potok obliczeń: trening modeli, walidacja wsteczna i prognoza dla wszystkich głębokości.

Moduł łączy dane (:mod:`data_loader`), modele (:mod:`models`) i wskaźniki
(:mod:`metrics`) w jedną operację ``run_forecast`` zwracającą komplet
wyników w postaci obiektu :class:`ForecastBundle`.

Gwarancja braku wycieku danych
------------------------------
Pomiary z okresu prognozy (``dane2.csv``) trafiają do funkcji ``run_forecast``
jako argument ``actual``, lecz modele otrzymują z niego **wyłącznie indeks dat**
(``actual.index``). Wartości pomiarów są używane dopiero po wygenerowaniu
prognozy – do obliczenia wskaźników dokładności.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as cfg
from .metrics import compute_metrics
from .models import create_forecaster

# Sygnatura funkcji raportującej postęp: (ukończone, wszystkie, opis etapu)
ProgressCallback = Callable[[int, int, str], None]


@dataclass
class ForecastBundle:
    """Komplet wyników jednego uruchomienia prognozy.

    Attributes
    ----------
    model_name : str
        Nazwa użytego modelu.
    hist, actual : DataFrame
        Dobowe dane historyczne (trening) i rzeczywiste (okres prognozy,
        używane tylko do oceny).
    forecast, lower, upper : DataFrame
        Prognoza oraz przedział niepewności (te same indeksy co ``actual``).
        Szerokość przedziału wynika z błędu walidacji wstecznej na danych
        historycznych: ``prognoza ± CI_Z · RMSE_walidacji``.
    results : dict
        Wskaźniki dokładności względem pomiarów z okresu prognozy – dla każdej
        głębokości oraz łącznie (klucz ``config.OVERALL_KEY``).
    backtest : dict
        Wskaźniki walidacji wstecznej (ostatni rok danych historycznych
        prognozowany modelem uczonym na wcześniejszych latach) – w tej samej
        strukturze co ``results``. Niezależna od ``dane2.csv`` ocena modelu.
    """

    model_name: str
    hist: pd.DataFrame
    actual: pd.DataFrame
    forecast: pd.DataFrame
    lower: pd.DataFrame
    upper: pd.DataFrame
    results: Dict[str, Dict[str, float]]
    backtest: Dict[str, Dict[str, float]]

    @property
    def depths(self) -> List[str]:
        """Etykiety głębokości pomiarowych w kolejności kolumn."""
        return list(self.hist.columns)


def run_forecast(hist: pd.DataFrame, actual: pd.DataFrame, model_name: str,
                 progress: Optional[ProgressCallback] = None) -> ForecastBundle:
    """Wykonuje prawdziwą prognozę wielokrokową dla okresu ``actual.index``.

    Dla każdej głębokości:

    1. **Walidacja wsteczna** – model uczony na danych historycznych bez
       ostatnich ``BACKTEST_DAYS`` dni prognozuje ten ostatni okres; powstaje
       niezależna od ``dane2.csv`` ocena jakości i szerokość przedziału niepewności.
    2. **Prognoza końcowa** – model uczony na całej historii prognozuje dni
       ``actual.index`` (otrzymuje tylko daty).
    3. Dopiero po prognozie liczone są wskaźniki względem ``actual``.
    """
    progress = progress or (lambda *_: None)
    depths = [c for c in hist.columns if c in actual.columns]
    hist, actual = hist[depths], actual[depths]
    target_index = actual.index          # modele widzą wyłącznie daty, nie pomiary
    total = 2 * len(depths)

    forecast, lower, upper = {}, {}, {}
    backtest = {}
    bt_actual, bt_pred = [], []
    for i, depth in enumerate(depths):
        series = hist[depth].dropna()

        progress(2 * i, total, f"głębokość {depth}: walidacja wsteczna")
        train, test = series.iloc[:-cfg.BACKTEST_DAYS], series.iloc[-cfg.BACKTEST_DAYS:]
        bt_forecast = create_forecaster(model_name).fit(train).predict(test.index)
        backtest[depth] = compute_metrics(test.values, bt_forecast)
        bt_actual.append(test.values)
        bt_pred.append(bt_forecast)
        half_width = cfg.CI_Z * backtest[depth]["RMSE"]

        progress(2 * i + 1, total, f"głębokość {depth}: prognoza końcowa")
        mean = create_forecaster(model_name).fit(series).predict(target_index)
        forecast[depth] = np.clip(mean, cfg.MOISTURE_MIN, cfg.MOISTURE_MAX)
        lower[depth] = np.clip(mean - half_width, cfg.MOISTURE_MIN, cfg.MOISTURE_MAX)
        upper[depth] = np.clip(mean + half_width, cfg.MOISTURE_MIN, cfg.MOISTURE_MAX)
    progress(total, total, "")

    backtest[cfg.OVERALL_KEY] = compute_metrics(np.concatenate(bt_actual), np.concatenate(bt_pred))

    # Ocena względem pomiarów rzeczywistych – dopiero po wygenerowaniu prognozy.
    forecast_df = pd.DataFrame(forecast, index=target_index)
    results = {d: compute_metrics(actual[d].values, forecast_df[d].values) for d in depths}
    results[cfg.OVERALL_KEY] = compute_metrics(actual.values.ravel(), forecast_df.values.ravel())

    return ForecastBundle(
        model_name=model_name, hist=hist, actual=actual, forecast=forecast_df,
        lower=pd.DataFrame(lower, index=target_index),
        upper=pd.DataFrame(upper, index=target_index),
        results=results, backtest=backtest,
    )
