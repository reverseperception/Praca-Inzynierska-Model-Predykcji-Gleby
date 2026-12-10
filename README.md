# Analiza jakościowa kodów generowanych przez LLM na przykładzie mikro-systemu informatycznego dla zastosowań rolnictwa 4.0 - Studium przypadku II

Repozytorium zawiera kod źródłowy oraz wyniki audytu drugiego studium przypadku (**Studium przypadku II**), zrealizowanego w celu oceny jakości kodu generowanego przez model językowy **Claude Sonnet 5.5** na przykładzie desktopowej aplikacji do prognozowania wilgotności gleby.

## Spis treści

* [Instalacja i uruchomienie](#instalacja-i-uruchomienie)
* [Opis projektu i metodologia](#opis-projektu-i-metodologia)
* [Funkcjonalności](#funkcjonalności)
* [Modele prognostyczne i metryki](#modele-prognostyczne-i-metryki)
* [Użyte biblioteki i narzędzia](#użyte-biblioteki-i-narzędzia)
* [Struktura projektu](#struktura-projektu)
* [Zrzuty ekranu](#zrzuty-ekranu)
* [Autor](#autor)

## Instalacja i uruchomienie

### Wymagania wstępne

* **Python 3.10+** oraz menedżer pakietów `pip`
* **Bilbioteki** plik requirements.txt


### Krok po kroku (środowisko lokalne `venv` + `requirements.txt`)

1. **Sklonuj repozytorium i przejdź do katalogu z aplikacją:**
   ```bash
   git clone https://github.com/reverseperception/Praca-Inzynierska-Model-Predykcji-Gleby.git
   cd Praca-Inzynierska-Model-Predykcji-Gleby/soil_moisture_app
   ```

2. **Utwórz i aktywuj wirtualne środowisko:**
   * **Windows (CMD / PowerShell):**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Zainstaluj wszystkie wymagane biblioteki z pliku `requirements.txt`:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Uruchom aplikację:**
   ```bash
   python main.py
   ```
   > Pliki `dane1.csv` (dane uczące 2017–2024) oraz `dane2.csv` (dane weryfikacyjne 2025) zostały wykorzystane w pracy inżynierskiej jednak można dołączyc też swoje dane.

### Uruchomienie testów i narzędzi weryfikacji jakości kodu

* **Testy automatyczne (`pytest`):**
  ```bash
  pytest
  ```
* **Testy z raportem pokrycia kodu (`pytest-cov`):**
  ```bash
  pytest --cov=soil_moisture --cov-report=term-missing
  ```
* **Analiza statyczna i audyt bezpieczeństwa:**
  ```bash
  mypy soil_moisture
  ruff check soil_moisture
  pylint soil_moisture
  bandit -r soil_moisture
  ```

## Opis projektu i metodologia

Desktopowa aplikacja w języku Python z interfejsem graficznym, służąca do progrnozowania wilgotności gleby na podstawie danych historycznych w formacie .csv z możlliwością werfikacji predykcji po załączeniu danych rzeczywistych. Program automatyzuje cały proces automatyczny: wczytuje pliki pomiarowe, czyści uszkodzone dane oraz umozliwia prognozę szeregów czasowych. Aplikacja stanowi jedno ze studiów przypadku (Studium przypadku II) w ramach pracy inżynierskiej badającej jakość kodu generowanego przez model językowy Claude Sonnet 5.5
### Podział zbiorów

* **Zbiór uczący (`dane1.csv` – lata 2017–2024):** Pełni funkcję danych uczących.
* **Zbiór weryfikacyjny (`dane2.csv` – rok 2025):** Służy do porównania predykcji na rok 2025 z rzeczywistymi danymi z roku 2025

## Funkcjonalności

* **Wczytywanie i czyszczenie danych (data_loader.py):** Automatyczne pomijanie zbędnych informacji z góry pliku CSV, skracanie nazw kolumn do samych głębokości (np. 0–1 cm), odrzucanie błędnych wpisów tekstowych, uśrednianie pomiarów godzinowych do wyników dobowych oraz uzupełnianie brakujących dni na podstawie sąsiednich pomiarów.
* **GUI (`gui.py`):** 
Plik odpowiadający za cały interefejs graficzny aplikacji.
* **4 zakładki analityczne ** (`plots.py`):**
  1. **Wykresy prognoz:** Siatka przebiegów dla wszystkich głębokości z wyborem okna historii (6 mies., 1 rok, 2 lata, całość 2017–2024) i przedziałem ufności 95%.
  2. **Mapy cieplne:** Widok *głębokość $\times$ czas* (średnie tygodniowe: prognoza, pomiary rzeczywiste, mapa różnic) oraz widok *rok $\times$ miesiąc* (2017–2025).
  3. **Weryfikacja modelu:** Wykres rozrzutu (prognoza vs. rzeczywistość), przebieg roczny, histogram reszt, błąd w czasie (zawyżenie/zaniżenie) oraz MAE w rozbiciu na miesiące.
  4. **Ocena dokładności:** Tabela zbiorcza metryk per głębokość, karty podsumowujące, wykres porównawczy oraz automatyczna interpretacja wyników.

## Modele prognostyczne i metryki

### Zaimplementowane modele (`models.py`)

| Model | Opis działania |
| :--- | :--- |
| **Holt-Winters (sezonowy)** | Metoda wygładzania wykładniczego zapamiętująca powtarzalny, 365-dniowy cykl pór roku i dopasowująca go do ostatniego poziomu wilgotności. |
| **SARIMAX + Fourier + trend** | Model statystyczny opisujący roczne zmiany wilgotności za pomocą fal sinusoidalnych i cosinusoidalnych (sezonowość), uwzględniający dodatkowo wieloletni trend (np. stopniowe wysychanie lub wzrost wilgotności na przestrzeni lat) oraz krótkookresowe wahania z ostatnich dni. |
| **SARIMAX + Fourier (bez trendu)** | Działa analogicznie do modelu powyżej, ale zakłada, że średni poziom wilgotności z roku na rok pozostaje stały — nie przenosi wieloletniego trendu wzrostowego ani spadkowego na kolejny rok. |
| **Klimatologia sezonowa** | Najprostszy model odniesienia (*baseline*). Wylicza średnią wilgotność dla każdego konkretnego dnia roku ze wszystkich lat historycznych i wygładza ją w 15-dniowym oknie czasowym. |

### `metrics.py` — Ocena jakości prognoz

Moduł odpowiada za obliczanie miar błędu predykcji oraz automatyczną klasyfikację jakości uzyskanych prognoz. Metryki wyznaczane są indywidualnie dla każdej głębokości pomiarowej gleby oraz zbiorczo dla całego profilu glebowego (wariant `ALL`).

#### Wyznaczane wskaźniki:
- **MAE** (*Mean Absolute Error*) – średni błąd bezwzględny określający przeciętną odchyłkę prognozy od wartości rzeczywistych.
- **RMSE** (*Root Mean Squared Error*) – pierwiastek błędu średniokwadratowego, silniej karzący duże błędy predykcji.
- **MAE%** – względny błąd procentowy, umożliwiający porównywanie wyników między warstwami o różnej wilgotności.
- **$\text{R}^2$** – współczynnik determinacji określający stopień wyjaśnienia zmienności danych przez model.


#### Klasyfikacja jakości:
Na podstawie wartości wskaźników **$\text{R}^2$** oraz **MAE%** moduł automatycznie przypisuje wynikowi ocenę w pięciostopniowej skali słownej: *Doskonała*, *Bardzo dobra*, *Dobra*, *Umiarkowana* lub *Słaba*.

## Użyte biblioteki i narzędzia

Pełny zrzut środowiska znajduje się w pliku `requirements.txt`. Poniżej wyszczególniono biblioteki i narzędzia wykorzystane bezpośrednio w projekcie:

### Biblioteki aplikacji

* **`numpy` (`2.4.2 lub nowsze`)** – operacje wektorowe, obliczanie metryk błędów oraz regresorów Fouriera.
* **`pandas` (`3.0.1 lub nowsze`)** – wczytywanie plików CSV, indeksowanie szeregów czasowych, resampling dobowy i interpolacja.
* **`statsmodels` (`0.15.0 lub nowsze`)** – implementacja modeli `SARIMAX` oraz wygładzania wykładniczego `ExponentialSmoothing` (Holt-Winters).
* **`matplotlib` (`3.10.9 lub nowsze`)** – generowanie wykresów szeregów czasowych, map cieplnych i paneli diagnostycznych osadzonych w GUI.
* **`tkinter` / `ttk`)** – budowa okienkowego interfejsu graficznego.
* **`scikit-learn`** – Obliczanie wskaźników błędu.

### Biblioteki testowe, analityczne i audytowe
- **`pytest`** – testy jednostkowe i integracyjne (`tests/test_app.py`) weryfikujące parser CSV, obsługę błędów, obliczanie metryk oraz generowanie prognoz i wykresów.
- **`pylint`** – ogólna ocena jakości kodu.
- **`pylint (duplikacja)`** – wykrywanie powtarzających się bloków kodu.
- **`ruff`** – sprawdzanie zgodności ze standardem PEP 8.
- **`radon (cc)`** – pomiar złożoności cyklomatycznej.
- **`radon (mi)`** – pomiar wskaźnika utrzymania kodu.
- **`vulture`** – wykrywanie martwego kodu.
- **`bandit`** – statyczna analiza bezpieczeństwa kodu źródłowego.
- **`mypy (standard)`** – weryfikacja adnotacji typów w trybie podstawowym.
- **`mypy (strict)`** – rygorystyczna weryfikacja adnotacji typów w trybie ścisłym.

## Struktura projektu

```text
soil_moisture_app/
├── soil_moisture/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── gui.py
│   ├── metrics.py
│   ├── models.py
│   ├── pipeline.py
│   ├── plots.py
│   └── widgets.py
├── tests/
│   └── test_app.py
├── bandit_results.txt
├── dane1.csv
├── dane2.csv
├── main.py
└── requirements.txt
```

## Autor

* **Autor aplikacji i studium przypadku:** Bartosz Kowalczyk
* **Współautorzy pracy inżynierskiej:** Paweł Grabowski, Mateusz Truszkowski
* **Promotor:** dr hab. inż. Robert Wrembel, prof. UKW
* **Uczelnia / Kierunek:** Uniwersytet Kazimierza Wielkiego w Bydgoszczy / Informatyka