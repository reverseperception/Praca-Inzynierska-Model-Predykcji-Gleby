"""
soil_moisture – aplikacja do prognozowania wilgotności gleby szeregami czasowymi.

Pakiet składa się z modułów o rozłącznych odpowiedzialnościach:

* ``config``       – stałe: paleta barw, nazwy modeli, hiperparametry,
* ``data_loader``  – wczytywanie i wstępne przetwarzanie plików CSV (Open-Meteo),
* ``models``       – modele prognostyczne (SARIMAX, Holt-Winters, klimatologia),
* ``metrics``      – wskaźniki dokładności (MAE, RMSE, R²) i ocena jakości,
* ``pipeline``     – orkiestracja: trening modeli dla wszystkich głębokości,
* ``plots``        – rysowanie wykresów (czysty matplotlib, bez zależności od GUI),
* ``widgets``      – komponenty wielokrotnego użytku dla Tkintera,
* ``gui``          – okno główne aplikacji (Tkinter).
"""

__version__ = "2.0.0"
