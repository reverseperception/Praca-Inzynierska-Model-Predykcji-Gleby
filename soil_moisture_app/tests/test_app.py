import pandas as pd
import pytest
from matplotlib.figure import Figure

from soil_moisture.data_loader import load_open_meteo_csv, to_daily
from soil_moisture.metrics import compute_metrics, rate_quality
from soil_moisture.pipeline import run_forecast
from soil_moisture.plots import draw_accuracy_summary


# Test 1 - Sprawdzenie poprawnego wczytania danych i przeliczenia na srednie dobowe
def test_poprawny_przeplyw_csv(tmp_path):
    plik = tmp_path / "dane.csv"
    plik.write_text(
        "latitude,longitude\n53.17,17.74\n\n"
        "time,soil_moisture_0_to_1cm (m³/m³)\n"
        "2024-01-01T00:00,0.200\n"
        "2024-01-01T12:00,0.300\n",
        encoding="utf-8",
    )

    godzinowe = load_open_meteo_csv(str(plik))
    dobowe = to_daily(godzinowe)

    assert len(dobowe) == 1
    assert round(dobowe.iloc[0]["0–1 cm"], 2) == 0.25


# Test 2 -  Sprawdzenie wykrywania skrajnych odchyleń
def test_wykrywanie_skrajnych_odchylen():
    rzeczywiste = pd.Series([0.08, 0.09, 0.07, 0.08]).values
    prognoza = pd.Series([0.28, 0.29, 0.27, 0.28]).values

    metryki = compute_metrics(rzeczywiste, prognoza)
    ocena = rate_quality(metryki["R2"], metryki["MAE%"])

    assert metryki["R2"] < 0
    assert ocena == "Słaba"


# Test 3 - Sprawdzenie odporności na błędny plik (braki NaN, tekst zamiast liczby, brak kolumny time)
def test_uszkodzony_plik_csv(tmp_path):
    plik = tmp_path / "bledny.csv"
    plik.write_text(
        "time,soil_moisture_0_to_1cm (m³/m³)\n"
        "2024-01-01T00:00,NaN\n"
        "2024-01-01T06:00,blad\n"
        "2024-01-01T12:00,0.240\n",
        encoding="utf-8",
    )

    dobowe = to_daily(load_open_meteo_csv(str(plik)))
    assert round(dobowe.iloc[0]["0–1 cm"], 2) == 0.24

    pusty_naglowek = tmp_path / "bez_time.csv"
    pusty_naglowek.write_text("kolumna1,kolumna2\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_open_meteo_csv(str(pusty_naglowek))


# Test 4 - Sprawdzenie obslugi nieistniejacego pliku oraz nieznanej nazwy modelu

def test_nieistniejacy_plik_i_zly_model():
    with pytest.raises(FileNotFoundError):
        load_open_meteo_csv("brak_pliku.csv")

    daty_hist = pd.date_range("2023-01-01", periods=400, freq="D")
    historia = pd.DataFrame({"0–1 cm": [0.25] * 400}, index=daty_hist)

    daty_test = pd.date_range("2024-02-05", periods=10, freq="D")
    rzeczywiste = pd.DataFrame({"0–1 cm": [0.25] * 10}, index=daty_test)

    with pytest.raises(ValueError):
        run_forecast(historia, rzeczywiste, "ZlyModel")


# Test 5 - Sprawdzenie pelnej prognozy i wygenerowania wykresu wynikowego bez GUI
def test_prognoza_i_wykres_wynikowy():
    daty_hist = pd.date_range("2023-01-01", periods=400, freq="D")
    historia = pd.DataFrame({"0–1 cm": [0.25] * 400}, index=daty_hist)

    daty_test = pd.date_range("2024-02-05", periods=30, freq="D")
    rzeczywiste = pd.DataFrame({"0–1 cm": [0.25] * 30}, index=daty_test)

    wynik = run_forecast(historia, rzeczywiste, "Klimatologia sezonowa")

    wykres = Figure()
    draw_accuracy_summary(wykres, wynik)

    assert len(wynik.forecast) == 30
    assert len(wykres.axes) == 2