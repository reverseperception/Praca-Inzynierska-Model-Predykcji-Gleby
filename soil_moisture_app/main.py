#!/usr/bin/env python3
"""Punkt wejścia aplikacji „Prognoza wilgotności gleby”.

Uruchomienie::

    python main.py

Pliki ``dane1.csv`` (dane historyczne 2017–2024) i ``dane2.csv`` (pomiary
z 2025 r.) umieść obok tego pliku lub w podkatalogu ``data/`` – zostaną
wczytane automatycznie przy starcie. Można je też wskazać w oknie programu.
"""

from soil_moisture.gui import run

if __name__ == "__main__":
    run()
