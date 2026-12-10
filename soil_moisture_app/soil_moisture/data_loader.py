"""
Wczytywanie i wstępne przetwarzanie danych.

Obsługiwany jest format CSV eksportowany przez Open-Meteo: blok metadanych
(współrzędne, strefa czasowa), pusta linia, a następnie tabela z kolumną
``time`` i kolumnami wilgotności gleby dla kolejnych warstw (np.
``soil_moisture_0_to_1cm (m³/m³)``).
"""

import os
import re
from typing import Optional

import pandas as pd


def short_label(column: str) -> str:
    """Skraca nazwę kolumny Open-Meteo do czytelnej etykiety głębokości.

    Przykład: ``'soil_moisture_0_to_1cm (m³/m³)'`` -> ``'0–1 cm'``.
    Nazwy niepasujące do wzorca są zwracane bez zmian.
    """
    match = re.search(r"(\d+)_to_(\d+)cm", column)
    return f"{match.group(1)}–{match.group(2)} cm" if match else column


def load_open_meteo_csv(path: str) -> pd.DataFrame:
    """Wczytuje plik CSV Open-Meteo i zwraca ramkę danych godzinowych.

    Funkcja lokalizuje wiersz nagłówka tabeli (zaczynający się od ``time``),
    pomijając blok metadanych, parsuje znaczniki czasu na indeks
    ``DatetimeIndex`` i skraca nazwy kolumn do etykiet głębokości.

    Parameters
    ----------
    path : str
        Ścieżka do pliku CSV.

    Returns
    -------
    pandas.DataFrame
        Dane godzinowe (kolumny = głębokości, wartości w m³/m³); brakujące
        pomiary są zapisane jako NaN.

    Raises
    ------
    ValueError
        Gdy w pliku nie znaleziono nagłówka tabeli ``time``.
    """
    with open(path, "r", encoding="utf-8-sig") as handle:
        lines = handle.readlines()
    try:
        header_row = next(i for i, line in enumerate(lines) if line.lower().startswith("time"))
    except StopIteration:
        raise ValueError(f"Plik „{os.path.basename(path)}” nie zawiera kolumny 'time' "
                         "– oczekiwano formatu Open-Meteo.") from None

    frame = pd.read_csv(path, skiprows=header_row, encoding="utf-8-sig", parse_dates=["time"])
    frame = frame.set_index("time").sort_index()
    frame.columns = [short_label(c) for c in frame.columns]
    return frame.apply(pd.to_numeric, errors="coerce")


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Agreguje dane godzinowe do średnich dobowych.

    Modele pracują na szeregach dobowych: redukuje to szum pomiarowy oraz
    wielkość zadania (365 zamiast 8760 punktów rocznie). Ewentualne luki
    (np. brak pomiaru o północy pierwszego dnia) są uzupełniane interpolacją
    liniową.
    """
    daily = hourly.resample("D").mean()
    return daily.interpolate(limit_direction="both")


def find_data_file(name: str, project_root: Optional[str] = None) -> str:
    """Szuka pliku z danymi w typowych lokalizacjach.

    Kolejność przeszukiwania: katalog główny projektu, jego podkatalog
    ``data/`` oraz bieżący katalog roboczy. Gdy plik nie zostanie znaleziony,
    zwracana jest ścieżka w katalogu projektu (użytkownik może ją zmienić w GUI).
    """
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = (
        os.path.join(root, name),
        os.path.join(root, "data", name),
        os.path.join(os.getcwd(), name),
    )
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]
