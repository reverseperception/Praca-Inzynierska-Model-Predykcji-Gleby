"""
Konfiguracja aplikacji.

Moduł gromadzi wszystkie stałe współdzielone między warstwami programu
(dane, modele, wizualizacja, GUI), dzięki czemu zmiana wyglądu lub
hiperparametrów modeli wymaga edycji tylko jednego miejsca.
"""

import sys

import matplotlib

# ---------------------------------------------------------------------------
# Paleta barw interfejsu i wykresów
# ---------------------------------------------------------------------------
COLORS = {
    "bg":        "#F1F5F9",   # tło okna
    "card":      "#FFFFFF",   # karty / wykresy
    "header":    "#0F2A43",   # nagłówek (granat)
    "header2":   "#1B4B72",
    "accent":    "#0EA5A4",   # turkus
    "accent_d":  "#0B7F7E",
    "text":      "#1E293B",
    "muted":     "#64748B",
    "grid":      "#E2E8F0",
    "hist":      "#3B82F6",   # dane historyczne  - niebieski
    "forecast":  "#F97316",   # prognoza          - pomarańczowy (przerywana)
    "actual":    "#10B981",   # dane rzeczywiste  - zielony
    "ci":        "#FDBA74",   # przedział ufności
    "cut":       "#DC2626",   # czerwona linia pionowa
    "good":      "#16A34A",
    "warn":      "#F59E0B",
    "bad":       "#DC2626",
}

# Kolor przypisany do słownej oceny jakości modelu (patrz metrics.rate_quality).
QUALITY_COLORS = {
    "Doskonała":    COLORS["good"],
    "Bardzo dobra": "#65A30D",
    "Dobra":        "#CA8A04",
    "Umiarkowana":  COLORS["warn"],
    "Słaba":        COLORS["bad"],
    "Brak danych":  COLORS["muted"],
}

UI_FONT = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"

# ---------------------------------------------------------------------------
# Modele prognostyczne
# ---------------------------------------------------------------------------
MODEL_SARIMAX_TREND = "SARIMAX + Fourier + trend"
MODEL_SARIMAX = "SARIMAX + Fourier (bez trendu)"
MODEL_HOLT_WINTERS = "Holt-Winters (sezonowy)"
MODEL_CLIMATOLOGY = "Klimatologia sezonowa"

MODELS = [MODEL_SARIMAX_TREND, MODEL_SARIMAX, MODEL_HOLT_WINTERS, MODEL_CLIMATOLOGY]

# Model domyślny wybrany walidacją wsteczną WYŁĄCZNIE na danych historycznych
# (prognozy roczne dla 2022, 2023 i 2024 uczone na latach wcześniejszych):
# najniższy średni MAE i najwyższy średni R². Pomiary z 2025 r. nie brały udziału w wyborze.
DEFAULT_MODEL = MODEL_HOLT_WINTERS

# Hiperparametry modeli
SARIMAX_ORDER = (2, 0, 1)        # (p, d, q) składnika ARMA reszt regresji
FOURIER_HARMONICS = 4            # liczba par sin/cos opisujących sezonowość roczną
ANNUAL_PERIOD_DAYS = 365.25      # okres sezonowości rocznej [dni]
HOLT_WINTERS_PERIOD = 365        # długość cyklu sezonowego w dniach
CLIMATOLOGY_SMOOTHING_DAYS = 15  # okno wygładzania średniej dobowej z wielolecia
CI_Z = 1.96                      # mnożnik błędu walidacji wstecznej dla przedziału ~95%
BACKTEST_DAYS = 365              # długość okresu walidacji wstecznej (ostatni rok danych historycznych)
MOISTURE_MIN, MOISTURE_MAX = 0.0, 0.7   # fizycznie dopuszczalny zakres [m³/m³]

# Klucz w słowniku wyników odpowiadający metrykom liczonym dla wszystkich głębokości łącznie
OVERALL_KEY = "ALL"

# ---------------------------------------------------------------------------
# Elementy interfejsu
# ---------------------------------------------------------------------------
HISTORY_WINDOWS = {
    "Ostatnie 6 miesięcy": 183,
    "Ostatni rok": 365,
    "Ostatnie 2 lata": 730,
    "Cała historia (2017–2024)": None,
}

MONTHS_PL = ["Sty", "Lut", "Mar", "Kwi", "Maj", "Cze",
             "Lip", "Sie", "Wrz", "Paź", "Lis", "Gru"]

DATA_FILE_HISTORY = "dane1.csv"
DATA_FILE_ACTUAL = "dane2.csv"


def apply_matplotlib_style() -> None:
    """Ustawia globalny styl matplotlib spójny z paletą aplikacji."""
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "axes.titleweight": "bold",
        "axes.titlecolor": COLORS["text"],
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "figure.facecolor": COLORS["card"],
        "axes.facecolor": "#FBFDFF",
    })
