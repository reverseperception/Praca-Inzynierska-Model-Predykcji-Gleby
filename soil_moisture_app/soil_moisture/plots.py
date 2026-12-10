"""
Wykresy aplikacji (wyłącznie matplotlib, bez zależności od Tkintera).

Każda funkcja ``draw_*`` przyjmuje obiekt :class:`matplotlib.figure.Figure`
oraz komplet wyników (:class:`~soil_moisture.pipeline.ForecastBundle`),
czyści figurę i rysuje na niej zawartość jednej zakładki. Dzięki temu
wykresy można testować i zapisywać do pliku niezależnie od okna GUI.

Konwencja kolorystyczna: dane historyczne – niebieskie, prognoza –
pomarańczowa linia przerywana, pomiary rzeczywiste – zielone, początek
okresu prognozy – czerwona linia pionowa.
"""

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import COLORS as C, MONTHS_PL, OVERALL_KEY, QUALITY_COLORS
from .metrics import rate_quality
from .pipeline import ForecastBundle


def style_axes(ax) -> None:
    """Ujednolicony wygląd osi: bez górnej i prawej ramki, małe etykiety."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def draw_forecast_overview(fig: Figure, bundle: ForecastBundle, history_days) -> None:
    """Zakładka „Wykresy prognoz”: siatka 3×2 z wykresem dla każdej głębokości.

    Szósty panel zawiera legendę oraz ogólną ocenę modelu. ``history_days``
    określa, ile ostatnich dni danych historycznych pokazać (``None`` = całość).
    """
    fig.clear()
    n_depths = len(bundle.depths)
    cut = bundle.forecast.index[0]
    hist = bundle.hist if history_days is None else bundle.hist.iloc[-history_days:]

    axes = fig.subplots(3, 2, sharex=False).ravel()
    for ax, depth in zip(axes, bundle.depths):
        style_axes(ax)
        ax.plot(hist.index, hist[depth], color=C["hist"], lw=1.4, label="Dane historyczne")
        ax.fill_between(bundle.forecast.index, bundle.lower[depth], bundle.upper[depth],
                        color=C["ci"], alpha=0.35, lw=0)
        ax.plot(bundle.actual.index, bundle.actual[depth], color=C["actual"], lw=1.7,
                label="Rzeczywiste 2025")
        ax.plot(bundle.forecast.index, bundle.forecast[depth], color=C["forecast"], lw=1.9,
                ls="--", label="Prognoza 2025")
        ax.axvline(cut, color=C["cut"], lw=2.0, zorder=5)
        m = bundle.results[depth]
        ax.set_title(f"Głębokość {depth}", fontsize=11, loc="left", pad=6)
        ax.text(0.99, 0.96, f"MAE {m['MAE']:.3f}  •  RMSE {m['RMSE']:.3f}  •  R² {m['R2']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=C["text"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.92))
        ax.set_ylabel("m³/m³", fontsize=8)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    # Panel dodatkowy: legenda + ogólna ocena jakości modelu.
    ax = axes[n_depths] if n_depths < len(axes) else axes[-1]
    ax.clear()
    ax.axis("off")
    handles = [
        Line2D([0], [0], color=C["hist"], lw=2.2, label="Dane historyczne (2017–2024)"),
        Line2D([0], [0], color=C["forecast"], lw=2.2, ls="--", label="Prognoza modelu (2025)"),
        Line2D([0], [0], color=C["actual"], lw=2.2, label="Pomiary rzeczywiste (2025)"),
        Patch(fc=C["ci"], alpha=0.5, label="Przedział ufności 95% prognozy"),
        Line2D([0], [0], color=C["cut"], lw=2.2, label="Początek okresu prognozy"),
    ]
    ax.legend(handles=handles, loc="upper center", fontsize=8.5, frameon=True,
              facecolor="white", edgecolor="#CBD5E1", title="Legenda", title_fontsize=10,
              bbox_to_anchor=(0.5, 1.04))
    overall = bundle.results[OVERALL_KEY]
    quality = rate_quality(overall["R2"], overall["MAE%"])
    ax.text(0.5, -0.07, f"Model: {bundle.model_name}", ha="center", fontsize=10,
            color=C["muted"], transform=ax.transAxes)
    ax.text(0.5, 0.03, f"Ogólna ocena: {quality}  (R² = {overall['R2']:.2f})", ha="center",
            fontsize=11, fontweight="bold", color=QUALITY_COLORS[quality], transform=ax.transAxes)

    fig.suptitle("Prognoza wilgotności gleby na rok 2025 vs. pomiary rzeczywiste",
                 fontsize=14, fontweight="bold", color=C["header"], y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))


def draw_heatmap_depth_time(fig: Figure, bundle: ForecastBundle) -> None:
    """Mapy cieplne głębokość × czas: prognoza, pomiary i ich różnica.

    Dla czytelności dane agregowane są do średnich tygodniowych. Różnica
    (rzeczywiste − prognoza) używa skali dywergentnej wyśrodkowanej na zerze.
    """
    fig.clear()
    depths = bundle.depths
    predicted = bundle.forecast.resample("W").mean().T
    observed = bundle.actual.resample("W").mean().T
    difference = observed - predicted
    vmin = min(predicted.values.min(), observed.values.min())
    vmax = max(predicted.values.max(), observed.values.max())
    limit = max(abs(difference.values).max(), 1e-3)

    axes = fig.subplots(3, 1, sharex=True)
    x = mdates.date2num(predicted.columns.to_pydatetime())
    extent = [x[0], x[-1], len(depths) - 0.5, -0.5]
    titles = ["Prognoza modelu", "Pomiary rzeczywiste", "Różnica (rzeczywiste − prognoza)"]
    for i, (ax, title, matrix) in enumerate(zip(axes, titles, (predicted, observed, difference))):
        ax.grid(False)
        if i < 2:
            image = ax.imshow(matrix.values, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax,
                              extent=extent, interpolation="nearest")
        else:
            image = ax.imshow(matrix.values, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit,
                              extent=extent, interpolation="nearest")
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels(depths, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        colorbar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.035)
        colorbar.set_label("m³/m³", fontsize=8)
        colorbar.ax.tick_params(labelsize=8)
    axes[-1].xaxis_date()
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.suptitle("Mapy cieplne wilgotności gleby 2025 (średnie tygodniowe)", fontsize=14,
                 fontweight="bold", color=C["header"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def draw_heatmap_year_month(fig: Figure, bundle: ForecastBundle, depth: str) -> None:
    """Mapa cieplna rok × miesiąc: średnie miesięczne wilgotności dla jednej głębokości.

    Dolne dwa wiersze to pomiary i prognoza dla roku prognozy; czerwona linia
    oddziela je od lat historycznych.
    """
    fig.clear()
    series = pd.concat([bundle.hist[depth], bundle.actual[depth]])
    table = series.groupby([series.index.year, series.index.month]).mean().unstack()

    forecast_year = bundle.actual.index[0].year
    labels = [f"{year} (rzecz.)" if year == forecast_year else str(year) for year in table.index]
    predicted_monthly = bundle.forecast[depth].groupby(bundle.forecast.index.month).mean()
    table.loc["prognoza"] = predicted_monthly.reindex(range(1, 13)).values
    labels.append(f"{forecast_year} (prognoza)")
    table.index = labels

    ax = fig.add_subplot(111)
    ax.grid(False)
    image = ax.imshow(table.values, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(12))
    ax.set_xticklabels(MONTHS_PL)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index)
    mean_value = np.nanmean(table.values)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.values[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if value > mean_value + 0.02 else C["text"])
    ax.axhline(len(table) - 2.5, color=C["cut"], lw=2.5)
    colorbar = fig.colorbar(image, ax=ax, pad=0.015)
    colorbar.set_label("Średnia wilgotność [m³/m³]")
    ax.set_title(f"Średnie miesięczne wilgotności gleby – głębokość {depth}", fontsize=13,
                 fontweight="bold", color=C["header"])
    fig.tight_layout()


def draw_verification(fig: Figure, bundle: ForecastBundle, depth: str) -> None:
    """Zakładka „Weryfikacja modelu”: pięć wykresów diagnostycznych dla jednej głębokości.

    Panele: (1) prognoza vs rzeczywistość z linią idealnej zgodności,
    (2) przebieg w roku prognozy z przedziałem ufności, (3) histogram błędów,
    (4) błąd w czasie (zawyżenie/zaniżenie), (5) MAE w poszczególnych miesiącach.
    """
    fig.clear()
    actual, predicted = bundle.actual[depth], bundle.forecast[depth]
    error = predicted - actual
    metrics = bundle.results[depth]
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax)
    scatter = ax.scatter(actual, predicted, c=actual.index.dayofyear, cmap="turbo", s=14,
                         alpha=0.8, edgecolor="none")
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], color=C["cut"], lw=1.6, ls="--", label="Idealna zgodność")
    ax.set_xlabel("Rzeczywiste [m³/m³]", fontsize=9)
    ax.set_ylabel("Prognoza [m³/m³]", fontsize=9)
    ax.set_title("Prognoza vs rzeczywiste", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("dzień roku", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[0, 1:])
    style_axes(ax)
    ax.fill_between(actual.index, bundle.lower[depth], bundle.upper[depth], color=C["ci"],
                    alpha=0.35, lw=0, label="Przedział 95%")
    ax.plot(actual.index, actual, color=C["actual"], lw=1.8, label="Rzeczywiste")
    ax.plot(predicted.index, predicted, color=C["forecast"], lw=1.8, ls="--", label="Prognoza")
    ax.set_title("Przebieg w roku 2025", loc="left", fontsize=10)
    ax.set_ylabel("m³/m³", fontsize=9)
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax = fig.add_subplot(gs[1, 0])
    style_axes(ax)
    ax.hist(error, bins=30, color=C["accent"], alpha=0.85, edgecolor="white")
    ax.axvline(0, color=C["cut"], lw=1.6)
    ax.axvline(error.mean(), color=C["forecast"], lw=1.6, ls="--", label=f"średnia {error.mean():+.3f}")
    ax.set_title("Rozkład błędów (prognoza − rzeczywiste)", loc="left", fontsize=10)
    ax.set_xlabel("błąd [m³/m³]", fontsize=9)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    style_axes(ax)
    ax.fill_between(error.index, 0, error, where=error >= 0, color=C["forecast"], alpha=0.7,
                    lw=0, label="zawyżona")
    ax.fill_between(error.index, 0, error, where=error < 0, color=C["hist"], alpha=0.7,
                    lw=0, label="zaniżona")
    ax.axhline(0, color=C["text"], lw=0.8)
    ax.set_title("Błąd prognozy w czasie", loc="left", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    ax = fig.add_subplot(gs[1, 2])
    style_axes(ax)
    monthly_mae = error.abs().groupby(error.index.month).mean()
    ax.bar(monthly_mae.index, monthly_mae.values,
           color=matplotlib.colormaps["viridis"](np.linspace(0.15, 0.9, len(monthly_mae))))
    ax.axhline(metrics["MAE"], color=C["cut"], lw=1.5, ls="--", label=f"MAE roczne {metrics['MAE']:.3f}")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS_PL, fontsize=7)
    ax.set_title("MAE w poszczególnych miesiącach", loc="left", fontsize=10)
    ax.legend(fontsize=8)

    fig.suptitle(f"Weryfikacja modelu – głębokość {depth}", fontsize=14, fontweight="bold",
                 color=C["header"])
    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.06, right=0.98)


def draw_accuracy_summary(fig: Figure, bundle: ForecastBundle) -> None:
    """Wykres słupkowy MAE i RMSE (oś lewa) oraz linia R² (oś prawa) wg głębokości."""
    fig.clear()
    depths = bundle.depths
    r2_values = [bundle.results[d]["R2"] for d in depths]

    ax = fig.add_subplot(111)
    style_axes(ax)
    x = np.arange(len(depths))
    ax.bar(x - 0.2, [bundle.results[d]["MAE"] for d in depths], 0.38, color=C["hist"], label="MAE")
    ax.bar(x + 0.2, [bundle.results[d]["RMSE"] for d in depths], 0.38, color=C["accent"], label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(depths, fontsize=9)
    ax.set_ylabel("m³/m³", fontsize=9)

    ax2 = ax.twinx()
    ax2.plot(x, r2_values, color=C["forecast"], marker="o", lw=2.2, label="R²")
    ax2.axhline(0, color=C["muted"], lw=0.8, ls=":")
    # Dolna granica osi R² dopasowana do danych (obejmuje ewentualne wartości ujemne).
    ax2.set_ylim(min(0.0, min(r2_values) - 0.1), 1.05 if max(r2_values) > 0.2 else 0.2)
    ax2.set_ylabel("R²", fontsize=9, color=C["forecast"])
    ax2.grid(False)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, fontsize=8, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.set_title("MAE, RMSE i R² wg głębokości", loc="left", fontsize=10)
    fig.tight_layout()
