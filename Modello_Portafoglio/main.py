"""Punto di ingresso del modello di teoria del portafoglio con soli titoli rischiosi.

Esempi:
    python main.py                               # tutte le fasi
    python main.py --fase 3 4                    # solo alcune fasi
    python main.py --veloce                      # meno simulazioni, per prove rapide
    python main.py --set stime.base_rendimento=r60 --set stime.modello_covarianza=indice_singolo
"""
from __future__ import annotations

import argparse
import sys
import time

from motore import configurazione, contesto, grafici
from fasi import fase1_stime, fase2_due_titoli, fase3_frontiera, fase4_beta

FASI = {1: fase1_stime, 2: fase2_due_titoli, 3: fase3_frontiera, 4: fase4_beta}

# Riduzioni applicate con --veloce: stesse analisi, meno simulazioni.
VELOCE = {
    "fase3.n_portafogli_casuali": 4000,
    "fase4.estrazioni_per_dimensione": 300,
    "frontiera.punti": 30,
}


def main():
    # La console di Windows non usa UTF-8 di default: senza questo i simboli escono corrotti.
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Teoria del portafoglio con soli titoli rischiosi")
    ap.add_argument("--fase", type=int, nargs="*", choices=sorted(FASI), help="fasi da eseguire (default: tutte)")
    ap.add_argument("--config", help="file di parametri alternativo (default: parametri.toml)")
    ap.add_argument("--set", action="append", default=[], metavar="CHIAVE=VALORE",
                    help="sovrascrive un parametro, es. --set vincoli.vendite_allo_scoperto=false")
    ap.add_argument("--veloce", action="store_true", help="riduce il numero di simulazioni")
    args = ap.parse_args()

    # 1. Parametri: file + eventuali modifiche da riga di comando.
    cfg = configurazione.carica(args.config)
    if args.veloce:
        cfg = configurazione.con_modifiche(cfg, VELOCE)
    cfg = configurazione.applica_da_cli(cfg, args.set)

    # 2. Stime comuni, poi le fasi richieste.
    grafici.applica_stile()
    rep = grafici.Report(cfg)
    try:
        ctx = contesto.costruisci(cfg)
    except ValueError as errore:   # parametri o dati non validi: messaggio leggibile, senza traceback
        sys.exit(str(errore))
    for n in args.fase or sorted(FASI):
        inizio = time.perf_counter()
        FASI[n].esegui(ctx, rep)
        print(f"\n[fase {n} completata in {time.perf_counter() - inizio:.1f} s]")

    file = rep.scrivi()
    print(f"\nReport scritto in {file}")


if __name__ == "__main__":
    main()
