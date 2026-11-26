"""Estrae i dati dei fondi dai dataset Morningstar del sito e li salva in CSV (cartella dati/).

Si esegue una sola volta (o quando si vuole aggiornare la fotografia dei dati):
    python strumenti/estrai_dati.py "<cartella del sito>"

Il modello legge SOLO i CSV prodotti qui: non dipende dal sito in fase di calcolo.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent


# --- 1. Lettura dei dataset ---------------------------------------------------
# I file del sito sono PHP che restituiscono un JSON racchiuso fra <<<'DATA' e DATA;
def leggi_dataset(file: Path) -> dict:
    testo = file.read_text(encoding="utf-8")
    m = re.search(r"<<<'DATA'\n(.*)\nDATA;", testo, re.S)
    if not m:
        raise ValueError(f"Formato inatteso in {file}")
    return json.loads(m.group(1))


def main(cartella_sito: str) -> None:
    sito = Path(cartella_sito)
    confronto = leggi_dataset(sito / "confronto-fondi-allianz-data.php")
    frontiera = leggi_dataset(sito / "frontiera-efficiente-data.php")

    # --- 2. Anagrafica e statistiche (fotografia Morningstar) -----------------
    # r12..r120 = rendimenti annualizzati in % (netti dei costi), sd = dev. standard a 3 anni in %,
    # alpha/beta Morningstar = rispetto all'indice della categoria (non confrontabili fra categorie).
    colonne_c = confronto["cols"]
    extra = {r[colonne_c.index("isin")]: dict(zip(colonne_c, r)) for r in confronto["rows"]}
    colonne_f = frontiera["cols"]
    righe = [dict(zip(colonne_f, r)) for r in frontiera["rows"]]

    anagrafica = RADICE / "dati" / "fondi_anagrafica.csv"
    campi = ["isin", "name", "house", "cat", "stars", "r12", "r36", "r60", "r120", "ter", "sd", "dist",
             "eurView", "ms_alpha", "ms_beta"]
    with open(anagrafica, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(campi)
        for r in righe:
            e = extra.get(r["isin"], {})
            w.writerow([r["isin"], r["name"], r["house"], r["cat"], r["stars"], r["r12"], r["r36"], r["r60"],
                        r["r120"], r["ter"], r["sd"], r["dist"], r["eurView"], e.get("alpha"), e.get("beta")])

    # --- 3. Storico dei prezzi ------------------------------------------------
    # y = ln(prezzo alla data / prezzo all'ultima data): una colonna per data (dalla piu' recente).
    prezzi = RADICE / "dati" / "fondi_prezzi.csv"
    with open(prezzi, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["isin"] + frontiera["dates"])
        for r in righe:
            w.writerow([r["isin"]] + ["" if v is None else v for v in r["y"]])

    print(f"{len(righe)} fondi -> {anagrafica.name}, {prezzi.name} (dati al {frontiera['asOf']})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python strumenti/estrai_dati.py <cartella del sito>")
    main(sys.argv[1])
