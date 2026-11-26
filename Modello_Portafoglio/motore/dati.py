"""Lettura dei CSV dei fondi e selezione dell'universo di investimento."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .configurazione import percorso


# --- 1. Lettura -------------------------------------------------------------
def anagrafica(cfg: dict) -> pd.DataFrame:
    """Una riga per fondo: rendimenti annualizzati (%), volatilita' a 3 anni (%), costi, categoria."""
    return pd.read_csv(percorso(cfg, cfg["dati"]["file_anagrafica"])).set_index("isin")


def prezzi(cfg: dict) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Matrice fondi x date di y = ln(P_data / P_ultima). Date dalla piu' recente alla meno recente."""
    df = pd.read_csv(percorso(cfg, cfg["dati"]["file_prezzi"])).set_index("isin")
    return df, pd.to_datetime(df.columns)


# --- 2. Universo di investimento --------------------------------------------
# Si verificano tutte le condizioni prima di stimare: ISIN esistente, statistiche presenti,
# storico disponibile e volatilita' da titolo rischioso.
def seleziona(cfg: dict, isin: list[str] | None = None) -> pd.DataFrame:
    an = anagrafica(cfg)
    isin = isin or cfg["universo"]["isin"]
    mancanti = [i for i in isin if i not in an.index]
    if mancanti:
        raise ValueError(f"ISIN non presenti in {cfg['dati']['file_anagrafica']}: {mancanti}")
    sel = an.loc[isin].copy()
    base = cfg["stime"]["base_rendimento"]
    if base != "serie" and sel[base].isna().any():
        raise ValueError(f"Rendimento '{base}' mancante per: {list(sel.index[sel[base].isna()])}")
    if sel["sd"].isna().any():
        raise ValueError(f"Volatilita' Morningstar mancante per: {list(sel.index[sel['sd'].isna()])}")
    rischiosi = sel["sd"] / 100 >= cfg["universo"]["volatilita_minima"]
    if not rischiosi.all():
        raise ValueError("Fondi quasi privi di rischio (sotto universo.volatilita_minima): "
                         f"{list(sel.index[~rischiosi])}")
    etichette = cfg["universo"]["etichette"]
    sel["etichetta"] = etichette if len(etichette) == len(isin) else [n[:28] for n in sel["name"]]
    return sel


def universo_ampio(cfg: dict, categoria: str) -> list[str]:
    """Tutti i fondi di una macro-categoria con storico completo e volatilita' disponibile."""
    an = anagrafica(cfg)
    y, _ = prezzi(cfg)
    completi = y.index[y.notna().all(axis=1)]
    ok = an.loc[an.index.intersection(completi)]
    ok = ok[ok["cat"].str.split(" ").str[0].eq(categoria) & ok["sd"].notna()
            & (ok["sd"] / 100 >= cfg["universo"]["volatilita_minima"])]
    return list(ok.index)


def nome_breve(testo: str) -> str:
    return testo.split(" - ")[-1][:40]


def matrice_prezzi(cfg: dict, isin: list[str]) -> tuple[np.ndarray, pd.DatetimeIndex]:
    y, date = prezzi(cfg)
    mancanti = [i for i in isin if i not in y.index]
    if mancanti:
        raise ValueError(f"Storico dei prezzi assente per: {mancanti}")
    return y.loc[isin].to_numpy(dtype=float), date
