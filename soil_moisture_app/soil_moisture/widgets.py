"""
Komponenty Tkintera wielokrotnego użytku.
"""

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .config import COLORS as C


class ChartTab(ttk.Frame):
    """Ramka osadzająca figurę matplotlib wraz z paskiem narzędzi nawigacji.

    Atrybut ``fig`` udostępnia figurę funkcjom z modułu :mod:`plots`; po
    narysowaniu zawartości należy wywołać :meth:`draw`.
    """

    def __init__(self, master, figsize=(12, 8)):
        super().__init__(master, style="Card.TFrame")
        self.fig = Figure(figsize=figsize, dpi=100, facecolor=C["card"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)

        toolbar_frame = tk.Frame(self, bg=C["card"])
        toolbar_frame.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.config(background=C["card"])
        for child in self.toolbar.winfo_children():
            try:
                child.config(background=C["card"])
            except tk.TclError:
                pass  # niektóre widgety paska narzędzi nie mają opcji „background”
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def draw(self) -> None:
        """Planuje odświeżenie płótna po zmianie zawartości figury."""
        self.canvas.draw_idle()
