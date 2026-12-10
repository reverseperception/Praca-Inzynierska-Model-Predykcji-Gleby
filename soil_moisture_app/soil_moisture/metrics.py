"""
Wskaźniki dokładności prognoz oraz słowna ocena jakości modelu.
"""

from typing import Dict

import numpy as np


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Oblicza zestaw wskaźników dopasowania prognozy do pomiarów.

    Zwracane wskaźniki (błąd = prognoza − rzeczywistość):

    * **MAE**   – średni błąd bezwzględny, ``mean(|e|)``; w jednostkach m³/m³,
    * **RMSE**  – pierwiastek błędu średniokwadratowego, ``sqrt(mean(e²))``;
      silniej karze duże pomyłki niż MAE,
    * **R2**    – współczynnik determinacji ``1 − SS_res / SS_tot``; 1 oznacza
      idealne dopasowanie, 0 – jakość równą stałej średniej, wartości ujemne –
      model gorszy od średniej,
    * **Bias**  – błąd systematyczny ``mean(e)`` (dodatni = zawyżanie),
    * **Corr**  – współczynnik korelacji Pearsona,
    * **MAE%**  – MAE względem średniej wilgotności rzeczywistej [%].
    """
    error = predicted - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    ss_res = float(np.sum((actual - predicted) ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(actual, predicted)[0, 1]) if np.std(predicted) > 0 else float("nan")
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": float(np.mean(error)),
        "Corr": corr,
        "MAE%": mae / float(np.mean(actual)) * 100,
    }


def rate_quality(r2: float, mae_percent: float) -> str:
    """Przypisuje słowną ocenę jakości prognozy.

    Ocena łączy dwa kryteria – dopasowanie dynamiki (R²) oraz błąd względny
    (MAE jako % średniej wilgotności) – i wymaga spełnienia obu progów:

    ============  =======  ==========
    Ocena         R² ≥     MAE% <
    ============  =======  ==========
    Doskonała     0,90     10
    Bardzo dobra  0,75     15
    Dobra         0,50     25
    Umiarkowana   0,00     –
    Słaba         < 0,00   –
    ============  =======  ==========
    """
    if np.isnan(r2):
        return "Brak danych"
    if r2 >= 0.90 and mae_percent < 10:
        return "Doskonała"
    if r2 >= 0.75 and mae_percent < 15:
        return "Bardzo dobra"
    if r2 >= 0.50 and mae_percent < 25:
        return "Dobra"
    if r2 >= 0.0:
        return "Umiarkowana"
    return "Słaba"
