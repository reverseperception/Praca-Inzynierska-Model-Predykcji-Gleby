"""
Modele prognostyczne wilgotności gleby.

Tryb prognozowania: prawdziwa prognoza wielokrokowa
---------------------------------------------------
Model uczy się wyłącznie na szeregu historycznym (``dane1.csv``, 2017–2024),
a następnie generuje prognozę dla całego, kolejnego okresu **bez dostępu do
jakichkolwiek pomiarów z tego okresu**. Gwarantuje to sygnatura interfejsu:

* ``fit(y)``          – dostaje szereg treningowy,
* ``predict(index)``  – dostaje wyłącznie *daty* prognozowanego okresu.

Metoda ``predict`` nie ma jak „zobaczyć” rzeczywistych pomiarów, więc wyciek
danych z okresu weryfikacyjnego jest wykluczony z konstrukcji.

Czego można oczekiwać od takiej prognozy
----------------------------------------
Bez znajomości przyszłej pogody model odtwarza sezonowość roczną (i ewentualnie
trend wieloletni). Krótkookresowe wahania – skoki po opadach i szybkie
wysychanie – zależą od deszczu, którego nie da się przewidzieć z samej
historii wilgotności, dlatego krzywa prognozy jest gładka. Gdy rok prognozy
jest wyraźnie suchszy lub wilgotniejszy od średniej z lat treningowych,
współczynnik R² może być ujemny (stała średnia z tego roku byłaby lepsza).
Taki wynik jest uczciwą miarą trudności zadania, a nie błędem programu.
"""

import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import config as cfg


def fourier_terms(index: pd.DatetimeIndex, harmonics: int = cfg.FOURIER_HARMONICS,
                  period: float = cfg.ANNUAL_PERIOD_DAYS) -> np.ndarray:
    """Buduje regresory Fouriera opisujące sezonowość roczną.

    Dla ``k = 1..K`` tworzone są kolumny ``sin(2πk·t/P)`` i ``cos(2πk·t/P)``,
    gdzie ``t`` to numer dnia, a ``P`` – długość roku. Kilka harmonicznych
    pozwala odwzorować nieregularny (niesinusoidalny) roczny cykl wilgotności
    bardziej oszczędnie niż 365 zmiennych zero-jedynkowych.
    """
    t = (index - pd.Timestamp("2000-01-01")).days.values.astype(float)
    columns = []
    for k in range(1, harmonics + 1):
        columns.append(np.sin(2 * np.pi * k * t / period))
        columns.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(columns)


class BaseForecaster(ABC):
    """Abstrakcyjny interfejs modelu prognostycznego jednej głębokości."""

    def __init__(self):
        self._train_end = None

    def fit(self, y: pd.Series) -> "BaseForecaster":
        """Estymuje parametry na szeregu dobowym ``y`` (indeks czasowy)."""
        self._train_end = y.index[-1]
        self._fit(y)
        return self

    def predict(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Zwraca prognozę dla dni ``index`` (muszą następować po okresie treningowym).

        Model otrzymuje wyłącznie daty – nie ma dostępu do pomiarów z okresu
        prognozy. Dni pomijane w ``index`` (luki) są obsługiwane przez
        prognozowanie całego horyzontu i wybranie żądanych pozycji.
        """
        horizon = (index - self._train_end).days.values   # 1 = dzień po końcu treningu
        if horizon.min() < 1:
            raise ValueError("Prognozowane daty muszą następować po okresie treningowym.")
        full_index = pd.date_range(self._train_end + pd.Timedelta(days=1), periods=int(horizon.max()))
        return self._forecast(full_index)[horizon - 1]

    @abstractmethod
    def _fit(self, y: pd.Series) -> None:
        """Implementacja treningu."""

    @abstractmethod
    def _forecast(self, future_index: pd.DatetimeIndex) -> np.ndarray:
        """Prognoza dla kolejnych, ciągłych dni ``future_index``."""


class SarimaxForecaster(BaseForecaster):
    """Regresja harmoniczna z błędami ARMA (SARIMAX).

    Model ma postać::

        y_t = c + Σ_k [a_k·sin(2πkt/P) + b_k·cos(2πkt/P)] (+ β·t) + η_t,
        η_t ~ ARMA(p, q)

    Część regresyjna odwzorowuje roczny cykl sezonowy (oraz opcjonalnie
    liniowy trend wieloletni), a ARMA modeluje utrzymujące się odchylenia od
    cyklu. W prognozie długoterminowej wpływ ARMA wygasa po kilkunastu dniach
    i prognoza zbliża się do wyznaczonej przez regresję krzywej sezonowej
    (z trendem lub bez).

    Parameters
    ----------
    use_trend : bool
        Czy dołączyć liniowy trend wieloletni. Ekstrapolacja trendu na kolejny
        rok bywa ryzykowna – jej przydatność weryfikuje walidacja wsteczna.
    """

    def __init__(self, use_trend: bool):
        super().__init__()
        self.use_trend = use_trend
        self._origin = None
        self._result = None

    def _regressors(self, index: pd.DatetimeIndex) -> np.ndarray:
        X = fourier_terms(index)
        if self.use_trend:
            trend_years = (index - self._origin).days.values / cfg.ANNUAL_PERIOD_DAYS
            X = np.column_stack([X, trend_years])
        return X

    def _fit(self, y: pd.Series) -> None:
        self._origin = y.index[0]
        model = SARIMAX(y.values, exog=self._regressors(y.index),
                        order=cfg.SARIMAX_ORDER, trend="c")
        with warnings.catch_warnings():
            # Ostrzeżenia o wartościach startowych/zbieżności są typowe dla
            # długich szeregów dobowych i nie wpływają na użyteczność modelu.
            warnings.simplefilter("ignore")
            self._result = model.fit(disp=False, maxiter=200)

    def _forecast(self, future_index: pd.DatetimeIndex) -> np.ndarray:
        forecast = self._result.get_forecast(steps=len(future_index),
                                             exog=self._regressors(future_index))
        return np.asarray(forecast.predicted_mean)


class HoltWintersForecaster(BaseForecaster):
    """Wygładzanie wykładnicze Holta-Wintersa z sezonowością addytywną.

    Model utrzymuje poziom ``l_t`` oraz 365-dniowy wzorzec sezonowy ``s_t``::

        ŷ_{t+h} = l_t + s_{t+h-m·⌈h/m⌉}
        l_t = α·(y_t − s_{t-m}) + (1 − α)·l_{t-1}
        s_t = γ·(y_t − l_{t-1}) + (1 − γ)·s_{t-m}

    Prognoza na rok do przodu to ostatni oszacowany poziom plus wzorzec
    sezonowy z ostatniego cyklu. Przy dużym α poziom odzwierciedla głównie
    ostatnie obserwacje, a przy małym γ wzorzec bywa bliski „zeszłorocznemu” –
    stąd model jest wrażliwy na nietypowy ostatni rok.
    """

    def __init__(self):
        super().__init__()
        self._result = None

    def _fit(self, y: pd.Series) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._result = ExponentialSmoothing(
                y.values, trend=None, seasonal="add",
                seasonal_periods=cfg.HOLT_WINTERS_PERIOD,
                initialization_method="estimated",
            ).fit(optimized=True)

    def _forecast(self, future_index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray(self._result.forecast(len(future_index)))


class ClimatologyForecaster(BaseForecaster):
    """Klimatologia sezonowa – model odniesienia (ang. *baseline*).

    Prognoza dla danego dnia to średnia wilgotność z tego samego dnia roku
    w latach treningowych, wygładzona kołową średnią kroczącą (koniec roku
    płynnie łączy się z początkiem). Model nie zależy od kolejności lat i nie
    ekstrapoluje trendu; stanowi punkt odniesienia dla pozostałych modeli.
    """

    def __init__(self):
        super().__init__()
        self._climatology = None

    def _fit(self, y: pd.Series) -> None:
        mean_by_day = pd.Series(y.values).groupby(y.index.dayofyear.values).mean()
        mean_by_day = mean_by_day.reindex(range(1, 367)).interpolate(limit_direction="both")

        # Okno kołowe: dokładamy 30 dni z obu końców, wygładzamy i obcinamy.
        padded = pd.concat([mean_by_day.iloc[-30:], mean_by_day, mean_by_day.iloc[:30]])
        smoothed = padded.rolling(cfg.CLIMATOLOGY_SMOOTHING_DAYS, center=True, min_periods=1).mean()
        self._climatology = pd.Series(smoothed.values[30:-30], index=mean_by_day.index)

    def _forecast(self, future_index: pd.DatetimeIndex) -> np.ndarray:
        return self._climatology.reindex(future_index.dayofyear).values


def create_forecaster(model_name: str) -> BaseForecaster:
    """Fabryka modeli: zwraca nowy, niewytrenowany model o podanej nazwie."""
    factories = {
        cfg.MODEL_SARIMAX_TREND: lambda: SarimaxForecaster(use_trend=True),
        cfg.MODEL_SARIMAX: lambda: SarimaxForecaster(use_trend=False),
        cfg.MODEL_HOLT_WINTERS: HoltWintersForecaster,
        cfg.MODEL_CLIMATOLOGY: ClimatologyForecaster,
    }
    try:
        return factories[model_name]()
    except KeyError:
        raise ValueError(f"Nieznany model: {model_name!r}") from None
