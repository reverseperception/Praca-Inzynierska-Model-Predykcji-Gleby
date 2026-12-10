"""
Interfejs graficzny aplikacji (Tkinter).

Przepływ pracy użytkownika
--------------------------
1. **Wczytanie danych** – po wskazaniu plików (lub przy starcie, jeśli pliki
   leżą obok programu) dane są wczytywane w tle; pasek stanu pokazuje komunikat
   o trwającym ładowaniu, a przycisk uruchamiania jest zablokowany.
2. **Prognoza** – obliczenia startują *wyłącznie* po kliknięciu przycisku
   „Uruchom prognozę”. Model uczy się na danych historycznych i prognozuje
   cały rok bez dostępu do pomiarów (te służą tylko do oceny). Obliczenia
   odbywają się w wątku roboczym, dzięki czemu okno pozostaje responsywne.
3. **Wyniki** – cztery zakładki: wykresy prognoz, mapy cieplne, weryfikacja
   modelu oraz tabela wskaźników dokładności.

Komunikacja wątek roboczy → GUI odbywa się przez kolejkę (``queue.Queue``)
opróżnianą cyklicznie w głównym wątku, ponieważ Tkinter nie jest bezpieczny
wątkowo.
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional, Tuple

import pandas as pd

from . import config as cfg
from . import plots
from .config import COLORS as C, UI_FONT as FONT
from .data_loader import find_data_file, load_open_meteo_csv, to_daily
from .metrics import rate_quality
from .pipeline import ForecastBundle, run_forecast
from .widgets import ChartTab

HEAT_VIEW_DEPTH_TIME = "Głębokość × czas (prognoza / rzeczywiste / różnica)"
HEAT_VIEW_YEAR_MONTH = "Rok × miesiąc (średnie miesięczne 2017–2025)"


class SoilMoistureApp(tk.Tk):
    """Okno główne aplikacji.

    Stan aplikacji:

    * ``hist_daily`` / ``actual_daily`` – wczytane dane dobowe (None, gdy brak),
    * ``_loaded_key`` – para ścieżek, z których pochodzą wczytane dane,
    * ``bundle`` – wynik ostatniej prognozy (:class:`ForecastBundle`).
    """

    QUEUE_POLL_MS = 100

    def __init__(self):
        super().__init__()
        cfg.apply_matplotlib_style()
        self.title("Soil Moisture Forecast – Prognoza wilgotności gleby")
        self.geometry("1380x900")
        self.minsize(1100, 720)
        self.configure(bg=C["bg"])

        self.path1 = tk.StringVar(value=find_data_file(cfg.DATA_FILE_HISTORY))
        self.path2 = tk.StringVar(value=find_data_file(cfg.DATA_FILE_ACTUAL))
        self.model_var = tk.StringVar(value=cfg.DEFAULT_MODEL)
        self.window_var = tk.StringVar(value="Ostatni rok")
        self.depth_var = tk.StringVar()
        self.status = tk.StringVar(value="Gotowy. Wskaż pliki z danymi i kliknij „Uruchom prognozę”.")

        self.hist_daily: Optional[pd.DataFrame] = None
        self.actual_daily: Optional[pd.DataFrame] = None
        self._loaded_key: Optional[Tuple[str, str]] = None
        self.bundle: Optional[ForecastBundle] = None
        self._busy = False

        # Kolejka komunikatów z wątków roboczych do głównego wątku GUI.
        self._ui_queue: "queue.Queue[Callable[[], None]]" = queue.Queue()

        self._configure_styles()
        self._build_header()
        self._build_notebook()
        self._build_statusbar()

        self.after(self.QUEUE_POLL_MS, self._drain_queue)
        # Przy starcie wczytujemy dane (bez obliczeń), jeśli pliki są dostępne.
        if os.path.exists(self.path1.get()) and os.path.exists(self.path2.get()):
            self.after(300, self.load_data)

    # ------------------------------------------------------------------
    # Infrastruktura: kolejka wątków, stan zajętości
    # ------------------------------------------------------------------

    def _post(self, callback: Callable[[], None]) -> None:
        """Zleca wykonanie ``callback`` w głównym wątku (wywoływane z wątków roboczych)."""
        self._ui_queue.put(callback)

    def _drain_queue(self) -> None:
        """Wykonuje zaległe zadania z kolejki i planuje kolejne sprawdzenie."""
        try:
            while True:
                self._ui_queue.get_nowait()()
        except queue.Empty:
            pass
        self.after(self.QUEUE_POLL_MS, self._drain_queue)

    def _set_busy(self, busy: bool, message: Optional[str] = None, indeterminate: bool = False) -> None:
        """Przełącza stan „zajęty”: kursor, przycisk uruchamiania i pasek postępu.

        ``indeterminate=True`` włącza animowany pasek bez wartości (operacje
        o nieznanym czasie trwania, np. wczytywanie plików).
        """
        self._busy = busy
        if message:
            self.status.set(message)
        if busy:
            self.btn.state(["disabled"])
            self.config(cursor="watch")
            if indeterminate:
                self.pb.configure(mode="indeterminate")
                self.pb.start(12)
            else:
                self.pb.configure(mode="determinate", value=0)
        else:
            self.pb.stop()
            self.pb.configure(mode="determinate", value=0)
            self.btn.state(["!disabled"])
            self.config(cursor="")

    # ------------------------------------------------------------------
    # Budowa interfejsu
    # ------------------------------------------------------------------

    def _configure_styles(self) -> None:
        """Konfiguruje motyw ttk (kolory kart, kart notebooka, przycisków, tabeli)."""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=C["bg"], foreground=C["text"], font=(FONT, 10))
        style.configure("Card.TFrame", background=C["card"])
        style.configure("TFrame", background=C["bg"])
        style.configure("TNotebook", background=C["bg"], borderwidth=0, tabmargins=(10, 8, 10, 0))
        style.configure("TNotebook.Tab", font=(FONT, 11, "bold"), padding=(22, 10),
                        background="#CBD5E1", foreground=C["header"], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", C["accent"]), ("active", "#94D8D7")],
                  foreground=[("selected", "#FFFFFF")])
        style.configure("Run.TButton", font=(FONT, 11, "bold"), padding=(18, 8),
                        background=C["accent"], foreground="white", borderwidth=0)
        style.map("Run.TButton", background=[("active", C["accent_d"]), ("disabled", "#94A3B8")])
        style.configure("Ghost.TButton", font=(FONT, 9), padding=(8, 4),
                        background="#2A5F8A", foreground="white", borderwidth=0)
        style.map("Ghost.TButton", background=[("active", "#3A78AA")])
        style.configure("TCombobox", padding=4)
        style.configure("Treeview", rowheight=34, font=(FONT, 11), background="white",
                        fieldbackground="white", borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 11, "bold"), background=C["header2"],
                        foreground="white", padding=8)
        style.map("Treeview.Heading", background=[("active", C["header"])])
        style.configure("Horizontal.TProgressbar", troughcolor="#CBD5E1",
                        background=C["accent"], thickness=8)

    def _build_header(self) -> None:
        """Nagłówek: tytuł, pasek kolorów oraz panel wyboru plików, modelu i zakresu historii."""
        header = tk.Frame(self, bg=C["header"])
        header.pack(fill="x")

        top = tk.Frame(header, bg=C["header"])
        top.pack(fill="x", padx=20, pady=(14, 4))
        tk.Label(top, text="🌱  Prognoza wilgotności gleby", bg=C["header"], fg="white",
                 font=(FONT, 20, "bold")).pack(side="left")
        tk.Label(top, text="modele szeregów czasowych  •  trening 2017–2024  •  prognoza 2025",
                 bg=C["header"], fg="#7DD3FC", font=(FONT, 10)).pack(side="left", padx=18, pady=(8, 0))

        accent_bar = tk.Frame(header, height=4, bg=C["header"])
        accent_bar.pack(fill="x")
        for color in (C["hist"], C["accent"], C["actual"], C["forecast"], C["cut"]):
            tk.Frame(accent_bar, bg=color, height=4).pack(side="left", fill="x", expand=True)

        controls = tk.Frame(header, bg=C["header2"])
        controls.pack(fill="x")
        inner = tk.Frame(controls, bg=C["header2"])
        inner.pack(fill="x", padx=20, pady=10)

        def label(text):
            return tk.Label(inner, text=text, bg=C["header2"], fg="#CBE7FF", font=(FONT, 9, "bold"))

        label("Dane historyczne:").grid(row=0, column=0, sticky="w")
        ttk.Entry(inner, textvariable=self.path1, width=34).grid(row=1, column=0, padx=(0, 4), sticky="w")
        ttk.Button(inner, text="…", width=3, style="Ghost.TButton",
                   command=lambda: self._browse(self.path1)).grid(row=1, column=1, padx=(0, 14))

        label("Dane rzeczywiste (2025):").grid(row=0, column=2, sticky="w")
        ttk.Entry(inner, textvariable=self.path2, width=34).grid(row=1, column=2, padx=(0, 4), sticky="w")
        ttk.Button(inner, text="…", width=3, style="Ghost.TButton",
                   command=lambda: self._browse(self.path2)).grid(row=1, column=3, padx=(0, 14))

        label("Model:").grid(row=0, column=4, sticky="w")
        ttk.Combobox(inner, textvariable=self.model_var, values=cfg.MODELS, state="readonly",
                     width=24).grid(row=1, column=4, padx=(0, 14))

        label("Zakres historii na wykresach:").grid(row=0, column=5, sticky="w")
        window_box = ttk.Combobox(inner, textvariable=self.window_var, values=list(cfg.HISTORY_WINDOWS),
                                  state="readonly", width=24)
        window_box.grid(row=1, column=5, padx=(0, 14))
        window_box.bind("<<ComboboxSelected>>", lambda e: self.refresh_plots())

        self.btn = ttk.Button(inner, text="▶  Uruchom prognozę", style="Run.TButton", command=self.start)
        self.btn.grid(row=0, column=6, rowspan=2, padx=(10, 0))

    def _build_notebook(self) -> None:
        """Tworzy zakładki: wykresy, mapy cieplne, weryfikacja i ocena dokładności."""
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=(8, 0))

        self.tab_charts = ChartTab(self.nb, figsize=(13, 8.5))
        self.tab_heat = tk.Frame(self.nb, bg=C["card"])
        self.tab_verify = tk.Frame(self.nb, bg=C["card"])
        self.tab_acc = tk.Frame(self.nb, bg=C["bg"])

        self.nb.add(self.tab_charts, text="📈  Wykresy prognoz")
        self.nb.add(self.tab_heat, text="🔥  Mapy cieplne")
        self.nb.add(self.tab_verify, text="🔍  Weryfikacja modelu")
        self.nb.add(self.tab_acc, text="🎯  Ocena dokładności")

        # --- mapy cieplne
        heat_bar = tk.Frame(self.tab_heat, bg=C["card"])
        heat_bar.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(heat_bar, text="Widok:", bg=C["card"], font=(FONT, 10, "bold"), fg=C["text"]).pack(side="left")
        self.heat_view = tk.StringVar(value=HEAT_VIEW_DEPTH_TIME)
        view_box = ttk.Combobox(heat_bar, textvariable=self.heat_view, state="readonly", width=52,
                                values=[HEAT_VIEW_DEPTH_TIME, HEAT_VIEW_YEAR_MONTH])
        view_box.pack(side="left", padx=8)
        view_box.bind("<<ComboboxSelected>>", lambda e: self.draw_heatmaps())
        tk.Label(heat_bar, text="Głębokość (dla widoku roczno-miesięcznego):", bg=C["card"],
                 font=(FONT, 10), fg=C["muted"]).pack(side="left", padx=(20, 4))
        self.heat_depth = tk.StringVar()
        self.heat_depth_cb = ttk.Combobox(heat_bar, textvariable=self.heat_depth, state="readonly", width=12)
        self.heat_depth_cb.pack(side="left")
        self.heat_depth_cb.bind("<<ComboboxSelected>>", lambda e: self.draw_heatmaps())
        self.heat_tab = ChartTab(self.tab_heat, figsize=(13, 7.5))
        self.heat_tab.pack(fill="both", expand=True)

        # --- weryfikacja modelu
        verify_bar = tk.Frame(self.tab_verify, bg=C["card"])
        verify_bar.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(verify_bar, text="Głębokość pomiarowa:", bg=C["card"], font=(FONT, 10, "bold"),
                 fg=C["text"]).pack(side="left")
        self.depth_cb = ttk.Combobox(verify_bar, textvariable=self.depth_var, state="readonly", width=14)
        self.depth_cb.pack(side="left", padx=8)
        self.depth_cb.bind("<<ComboboxSelected>>", lambda e: self.draw_verification())
        self.verify_info = tk.Label(verify_bar, text="", bg=C["card"], fg=C["muted"], font=(FONT, 10))
        self.verify_info.pack(side="left", padx=20)
        self.verify_tab = ChartTab(self.tab_verify, figsize=(13, 7.5))
        self.verify_tab.pack(fill="both", expand=True)

        self._build_accuracy_tab()

    def _build_accuracy_tab(self) -> None:
        """Zakładka oceny: karty wskaźników, tabela per głębokość, wykres i interpretacja."""
        top = tk.Frame(self.tab_acc, bg=C["bg"])
        top.pack(fill="x", padx=14, pady=(14, 6))

        self.cards = {}
        specs = [("MAE", "Średni błąd bezwzględny", C["hist"]),
                 ("RMSE", "Pierwiastek błędu kwadr.", C["accent"]),
                 ("R2", "Współczynnik determinacji", C["forecast"]),
                 ("Quality", "OGÓLNA OCENA MODELU", C["actual"])]
        for i, (key, title, color) in enumerate(specs):
            card = tk.Frame(top, bg=C["card"], highlightbackground="#E2E8F0", highlightthickness=1)
            card.grid(row=0, column=i, sticky="nsew", padx=6)
            top.grid_columnconfigure(i, weight=1, uniform="c")
            tk.Frame(card, bg=color, height=6).pack(fill="x")
            tk.Label(card, text=title, bg=C["card"], fg=C["muted"], font=(FONT, 9, "bold")).pack(pady=(10, 0))
            value = tk.Label(card, text="—", bg=C["card"], fg=color, font=(FONT, 26, "bold"))
            value.pack(pady=(2, 2))
            subtitle = tk.Label(card, text="", bg=C["card"], fg=C["muted"], font=(FONT, 9))
            subtitle.pack(pady=(0, 12))
            self.cards[key] = (value, subtitle)

        middle = tk.Frame(self.tab_acc, bg=C["bg"])
        middle.pack(fill="both", expand=True, padx=14, pady=6)

        left = tk.Frame(middle, bg=C["card"], highlightbackground="#E2E8F0", highlightthickness=1)
        left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="Wskaźniki dokładności dla poszczególnych głębokości", bg=C["card"],
                 fg=C["header"], font=(FONT, 12, "bold")).pack(anchor="w", padx=14, pady=(12, 6))
        columns = ("depth", "mae", "rmse", "r2", "bias", "maep", "quality")
        self.tree = ttk.Treeview(left, columns=columns, show="headings", height=7)
        headings = [("depth", "Głębokość", 110), ("mae", "MAE [m³/m³]", 110), ("rmse", "RMSE [m³/m³]", 115),
                    ("r2", "R²", 90), ("bias", "Błąd systematyczny", 140), ("maep", "MAE [%]", 90),
                    ("quality", "Ocena jakości", 140)]
        for column, text, width in headings:
            self.tree.heading(column, text=text)
            self.tree.column(column, width=width, anchor="center")
        self.tree.pack(fill="x", padx=14, pady=(0, 10))
        for tag, color in (("good", C["good"]), ("ok", "#65A30D"), ("mid", "#CA8A04"),
                           ("warn", C["warn"]), ("bad", C["bad"]), ("total", C["header"])):
            self.tree.tag_configure(tag, foreground=color)
        self.tree.tag_configure("total", font=(FONT, 11, "bold"), background="#E0F2FE")

        self.acc_fig = ChartTab(left, figsize=(7, 3.2))
        self.acc_fig.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        right = tk.Frame(middle, bg=C["card"], highlightbackground="#E2E8F0", highlightthickness=1, width=360)
        right.pack(side="left", fill="y", padx=(12, 0))
        right.pack_propagate(False)
        tk.Label(right, text="Interpretacja wyników", bg=C["card"], fg=C["header"],
                 font=(FONT, 12, "bold")).pack(anchor="w", padx=14, pady=(12, 6))
        self.interp = tk.Text(right, wrap="word", bg=C["card"], fg=C["text"], relief="flat",
                              font=(FONT, 10), padx=14, pady=4, height=20, borderwidth=0)
        self.interp.pack(fill="both", expand=True)
        self.interp.tag_configure("h", font=(FONT, 10, "bold"), foreground=C["accent_d"])
        self.interp.configure(state="disabled")

    def _build_statusbar(self) -> None:
        """Pasek stanu: komunikat tekstowy i pasek postępu."""
        bar = tk.Frame(self, bg=C["header"])
        bar.pack(fill="x", side="bottom", pady=(8, 0))
        tk.Label(bar, textvariable=self.status, bg=C["header"], fg="#BAE6FD",
                 font=(FONT, 9), anchor="w").pack(side="left", padx=14, pady=5)
        self.pb = ttk.Progressbar(bar, length=220, mode="determinate")
        self.pb.pack(side="right", padx=14)

    # ------------------------------------------------------------------
    # Wczytywanie danych (osobny etap, bez obliczeń)
    # ------------------------------------------------------------------

    def _browse(self, variable: tk.StringVar) -> None:
        """Okno wyboru pliku; po wyborze wczytuje dane, ale NIE uruchamia prognozy."""
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("Wszystkie", "*.*")])
        if path:
            variable.set(path)
            if os.path.exists(self.path1.get()) and os.path.exists(self.path2.get()):
                self.load_data()
            else:
                self.status.set("Wybrano plik. Wskaż drugi plik z danymi, aby wczytać dane.")

    def load_data(self, on_done: Optional[Callable[[], None]] = None) -> None:
        """Wczytuje oba pliki CSV w wątku roboczym, pokazując komunikat o ładowaniu.

        Po zakończeniu (sukces) wywoływany jest opcjonalny ``on_done`` – używa
        go przycisk „Uruchom prognozę”, gdy dane nie były jeszcze wczytane.
        """
        if self._busy:
            return
        path1, path2 = self.path1.get(), self.path2.get()
        if not (os.path.exists(path1) and os.path.exists(path2)):
            messagebox.showerror("Brak plików", "Wskaż poprawne pliki dane1.csv oraz dane2.csv.")
            return
        self._set_busy(True, "⏳ Ładowanie danych… proszę czekać "
                             f"({os.path.basename(path1)}, {os.path.basename(path2)})",
                       indeterminate=True)

        def worker():
            try:
                hist = to_daily(load_open_meteo_csv(path1))
                actual = to_daily(load_open_meteo_csv(path2))
                depths = [c for c in hist.columns if c in actual.columns]
                if not depths:
                    raise ValueError("Pliki nie mają wspólnych kolumn z głębokościami pomiarowymi.")
                self._post(lambda: self._on_data_loaded(hist[depths], actual[depths],
                                                        (path1, path2), on_done))
            except Exception as exc:  # noqa: BLE001 – błąd pokazujemy użytkownikowi
                self._post(lambda err=exc: self._on_error("Nie udało się wczytać danych", err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_data_loaded(self, hist, actual, key, on_done) -> None:
        """Zapisuje wczytane dane i informuje użytkownika, że można uruchomić prognozę."""
        self.hist_daily, self.actual_daily, self._loaded_key = hist, actual, key
        depths = list(hist.columns)
        for box in (self.depth_cb, self.heat_depth_cb):
            box["values"] = depths
        if self.depth_var.get() not in depths:
            self.depth_var.set(depths[0])
        if self.heat_depth.get() not in depths:
            self.heat_depth.set(depths[0])
        self._set_busy(False)
        self.status.set(
            f"✔ Dane wczytane: {len(hist)} dni historii "
            f"({hist.index[0]:%Y-%m-%d} – {hist.index[-1]:%Y-%m-%d}) i {len(actual)} dni rzeczywistych "
            f"({actual.index[0]:%Y-%m-%d} – {actual.index[-1]:%Y-%m-%d}). "
            "Kliknij „Uruchom prognozę”.")
        if on_done:
            on_done()

    def _on_error(self, title: str, exc: Exception) -> None:
        """Wspólna obsługa błędów z wątków roboczych."""
        self._set_busy(False)
        self.status.set(f"Błąd: {exc}")
        messagebox.showerror("Błąd", f"{title}:\n{exc}")

    # ------------------------------------------------------------------
    # Prognoza (uruchamiana wyłącznie przyciskiem)
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Obsługa przycisku „Uruchom prognozę”.

        Jeśli wskazane pliki nie zostały jeszcze wczytane (lub zmieniono
        ścieżki), najpierw wczytuje dane, a następnie uruchamia obliczenia.
        """
        if self._busy:
            return
        key = (self.path1.get(), self.path2.get())
        if self.hist_daily is None or self._loaded_key != key:
            self.load_data(on_done=self._launch_forecast)
        else:
            self._launch_forecast()

    def _launch_forecast(self) -> None:
        """Uruchamia trening i prognozowanie w wątku roboczym."""
        model = self.model_var.get()
        hist, actual = self.hist_daily, self.actual_daily
        self._set_busy(True, f"Przygotowanie modelu „{model}”…")

        def progress(done: int, total: int, stage: str) -> None:
            text = (f"Model „{model}” – {stage} ({done + 1}/{total})…"
                    if stage else "Obliczanie metryk…")
            self._post(lambda: (self.pb.configure(value=100 * done / max(total, 1)),
                                self.status.set(text)))

        def worker():
            try:
                bundle = run_forecast(hist, actual, model, progress)
                self._post(lambda: self._on_forecast_done(bundle))
            except Exception as exc:  # noqa: BLE001
                self._post(lambda err=exc: self._on_error("Nie udało się wykonać prognozy", err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_forecast_done(self, bundle: ForecastBundle) -> None:
        """Przyjmuje wyniki prognozy, odświeża wszystkie zakładki i pasek stanu."""
        self.bundle = bundle
        self._set_busy(False)
        self.pb["value"] = 100
        self.refresh_plots()
        overall = bundle.results[cfg.OVERALL_KEY]
        self.status.set(f"Gotowe  •  model: {bundle.model_name}  •  MAE = {overall['MAE']:.4f}  "
                        f"RMSE = {overall['RMSE']:.4f}  R² = {overall['R2']:.3f}")

    # ------------------------------------------------------------------
    # Rysowanie zakładek
    # ------------------------------------------------------------------

    def refresh_plots(self) -> None:
        """Odświeża wszystkie zakładki na podstawie ostatniego wyniku prognozy."""
        if self.bundle is None:
            return
        self.draw_main_charts()
        self.draw_heatmaps()
        self.draw_verification()
        self.fill_accuracy()

    def draw_main_charts(self) -> None:
        """Zakładka „Wykresy prognoz”."""
        if self.bundle is None:
            return
        plots.draw_forecast_overview(self.tab_charts.fig, self.bundle,
                                     cfg.HISTORY_WINDOWS[self.window_var.get()])
        self.tab_charts.draw()

    def draw_heatmaps(self) -> None:
        """Zakładka „Mapy cieplne” – widok zależny od wyboru w liście."""
        if self.bundle is None:
            return
        fig = self.heat_tab.fig
        if self.heat_view.get() == HEAT_VIEW_DEPTH_TIME:
            plots.draw_heatmap_depth_time(fig, self.bundle)
        else:
            plots.draw_heatmap_year_month(fig, self.bundle,
                                          self.heat_depth.get() or self.bundle.depths[0])
        self.heat_tab.draw()

    def draw_verification(self) -> None:
        """Zakładka „Weryfikacja modelu” dla wybranej głębokości."""
        if self.bundle is None:
            return
        depth = self.depth_var.get() or self.bundle.depths[0]
        metrics = self.bundle.results[depth]
        quality = rate_quality(metrics["R2"], metrics["MAE%"])
        self.verify_info.config(
            text=f"MAE = {metrics['MAE']:.4f}   RMSE = {metrics['RMSE']:.4f}   R² = {metrics['R2']:.3f}   "
                 f"błąd systematyczny = {metrics['Bias']:+.4f}   →  ocena: {quality}",
            fg=cfg.QUALITY_COLORS[quality])
        plots.draw_verification(self.verify_tab.fig, self.bundle, depth)
        self.verify_tab.draw()

    def fill_accuracy(self) -> None:
        """Zakładka „Ocena dokładności”: tabela, karty, wykres i opis słowny."""
        bundle = self.bundle
        if bundle is None:
            return
        tag_for_quality = {"Doskonała": "good", "Bardzo dobra": "ok", "Dobra": "mid",
                           "Umiarkowana": "warn", "Słaba": "bad", "Brak danych": "warn"}

        for item in self.tree.get_children():
            self.tree.delete(item)
        for depth in bundle.depths:
            m = bundle.results[depth]
            quality = rate_quality(m["R2"], m["MAE%"])
            self.tree.insert("", "end", tags=(tag_for_quality[quality],), values=(
                depth, f"{m['MAE']:.4f}", f"{m['RMSE']:.4f}", f"{m['R2']:.3f}",
                f"{m['Bias']:+.4f}", f"{m['MAE%']:.1f}", quality))
        overall = bundle.results[cfg.OVERALL_KEY]
        quality = rate_quality(overall["R2"], overall["MAE%"])
        self.tree.insert("", "end", tags=("total",), values=(
            "RAZEM", f"{overall['MAE']:.4f}", f"{overall['RMSE']:.4f}", f"{overall['R2']:.3f}",
            f"{overall['Bias']:+.4f}", f"{overall['MAE%']:.1f}", quality))

        self.cards["MAE"][0].config(text=f"{overall['MAE']:.4f}")
        self.cards["MAE"][1].config(text=f"m³/m³  (≈ {overall['MAE%']:.1f}% średniej)")
        self.cards["RMSE"][0].config(text=f"{overall['RMSE']:.4f}")
        self.cards["RMSE"][1].config(text="m³/m³  (karze duże błędy)")
        self.cards["R2"][0].config(text=f"{overall['R2']:.3f}")
        self.cards["R2"][1].config(text="1.0 = idealne dopasowanie")
        self.cards["Quality"][0].config(text=quality, fg=cfg.QUALITY_COLORS[quality])
        self.cards["Quality"][1].config(text=f"model: {bundle.model_name}")

        plots.draw_accuracy_summary(self.acc_fig.fig, bundle)
        self.acc_fig.draw()
        self._write_interpretation(bundle, quality)

    def _write_interpretation(self, bundle: ForecastBundle, quality: str) -> None:
        """Wypełnia pole „Interpretacja wyników” opisem słownym bieżących wskaźników."""
        overall = bundle.results[cfg.OVERALL_KEY]
        best = max(bundle.depths, key=lambda d: bundle.results[d]["R2"])
        worst = min(bundle.depths, key=lambda d: bundle.results[d]["R2"])
        bias = overall["Bias"]
        backtest = bundle.backtest[cfg.OVERALL_KEY]
        parts = [
            ("Ogólna ocena: ", "h"), (f"{quality}\n", ""),
            (f"Dla całego zbioru: MAE = {overall['MAE']:.4f}, RMSE = {overall['RMSE']:.4f}, "
             f"R² = {overall['R2']:.3f}.\n\n", ""),
            ("Najlepiej: ", "h"), (f"{best} (R² = {bundle.results[best]['R2']:.2f}).\n", ""),
            ("Najsłabiej: ", "h"), (f"{worst} (R² = {bundle.results[worst]['R2']:.2f}).\n\n", ""),
            ("Błąd systematyczny: ", "h"),
            (f"{bias:+.4f} m³/m³ – model {'zawyża' if bias > 0 else 'zaniża'} wilgotność "
             f"średnio o {abs(bias):.3f}.\n\n", ""),
            ("Jak czytać wskaźniki:\n", "h"),
            ("• MAE – przeciętny błąd w jednostkach pomiaru.\n"
             "• RMSE – jak MAE, ale silniej karze duże pomyłki.\n"
             "• R² – udział zmienności wyjaśnionej przez model; "
             "wartości ujemne oznaczają, że stała średnia z 2025 r. byłaby lepsza od prognozy.\n\n", ""),
            ("Walidacja wsteczna (tylko dane historyczne): ", "h"),
            (f"model uczony do końca {bundle.hist.index[-cfg.BACKTEST_DAYS - 1]:%Y-%m-%d} i oceniony na ostatnim "
             f"roku historii: MAE = {backtest['MAE']:.4f}, R² = {backtest['R2']:.2f}. "
             "To niezależna od pomiarów 2025 r. miara jakości prognozy rocznej.\n\n", ""),
            ("Tryb prognozy: ", "h"),
            ("prawdziwa prognoza roczna – model uczył się wyłącznie na danych 2017–2024 i nie miał dostępu "
             "do pomiarów 2025 r., użytych tylko do oceny. Odtwarza sezonowość, ale nie przewidzi "
             "krótkich wahań po opadach (zależą od pogody), dlatego krzywa jest gładka. "
             "Gdy 2025 r. odbiega od typowego cyklu (np. susza), R² może być niskie lub ujemne.", ""),
        ]
        self.interp.configure(state="normal")
        self.interp.delete("1.0", "end")
        for text, tag in parts:
            self.interp.insert("end", text, tag)
        self.interp.configure(state="disabled")


def run() -> None:
    """Punkt wejścia: tworzy okno i uruchamia pętlę zdarzeń Tkintera."""
    app = SoilMoistureApp()
    app.mainloop()
