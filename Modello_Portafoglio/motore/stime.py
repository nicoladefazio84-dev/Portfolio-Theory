"""Stima dei parametri di input: rendimenti attesi mu, volatilita' sigma, correlazioni, Sigma, beta.

Il dataset non contiene una serie regolare di rendimenti mensili: per ogni fondo c'e' il prezzo a
15 date (dal 2016 a oggi) separate da intervalli diversi (da una settimana a cinque anni). Le
correlazioni si stimano quindi con lo stesso metodo del simulatore "frontiera efficiente" del sito:
  1. si prendono le date in cui TUTTI i fondi hanno un prezzo (periodi identici per tutti);
  2. per ogni periodo si calcola la variazione del log-prezzo;
  3. si toglie la deriva proporzionale alla durata del periodo (il rendimento medio del fondo);
  4. si divide per la radice della durata: ogni periodo diventa uno shock "mensile" comparabile;
  5. si correlano gli shock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GIORNI_MESE = 30.4375


# --- 1. Shock normalizzati ----------------------------------------------------
def shock_normalizzati(Y: np.ndarray, date: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce z (fondi x periodi) in unita' mensili e la durata dei periodi in mesi."""
    comuni = ~np.isnan(Y).any(axis=0)
    Yc = Y[:, comuni]
    dc = date[comuni]
    mesi = -np.diff(dc.values).astype("timedelta64[D]").astype(float) / GIORNI_MESE   # date decrescenti
    variazioni = Yc[:, :-1] - Yc[:, 1:]                       # ln(P_dopo / P_prima) per ogni periodo
    deriva = (Yc[:, 0] - Yc[:, -1]) / mesi.sum()              # log-rendimento medio mensile del fondo
    z = (variazioni - deriva[:, None] * mesi[None, :]) / np.sqrt(mesi)[None, :]
    return z, mesi


# --- 2. Correlazioni e volatilita' dagli shock ----------------------------------
def correlazioni(z: np.ndarray) -> np.ndarray:
    """rho_ij = sum(z_i z_j) / sqrt(sum z_i^2 sum z_j^2)  (gli shock hanno gia' media nulla)."""
    prodotti = z @ z.T
    norme = np.sqrt(np.diag(prodotti))
    rho = prodotti / np.outer(norme, norme)
    np.fill_diagonal(rho, 1.0)
    return np.clip(rho, -1.0, 1.0)


def volatilita_serie(z: np.ndarray, periodi_per_anno: int) -> np.ndarray:
    """Volatilita' annua dagli shock mensili: si perde un grado di liberta' per la deriva stimata."""
    varianza_mensile = (z**2).sum(axis=1) / (z.shape[1] - 1)
    return np.sqrt(varianza_mensile * periodi_per_anno)


def rendimento_serie(Y: np.ndarray, date: pd.DatetimeIndex) -> np.ndarray:
    """Rendimento annuo composto sull'intero storico disponibile di ogni fondo."""
    out = np.empty(len(Y))
    for i, y in enumerate(Y):
        ok = ~np.isnan(y)
        anni = (date[ok][0] - date[ok][-1]).days / 365.25
        out[i] = np.expm1((y[ok][0] - y[ok][-1]) / anni)
    return out


# --- 3. Parametri del modello ---------------------------------------------------
@dataclass
class Stime:
    mu: np.ndarray            # rendimenti attesi annui (aritmetici)
    mu_geometrico: np.ndarray # rendimenti annui composti di partenza
    sigma: np.ndarray         # volatilita' annue
    rho: np.ndarray           # matrice di correlazione
    Sigma: np.ndarray         # matrice di covarianza
    z: np.ndarray             # shock mensili normalizzati
    mesi: np.ndarray          # durata dei periodi
    sigma_serie: np.ndarray   # volatilita' stimate dallo storico (per confronto)


def stima(cfg: dict, anagrafica: pd.DataFrame, Y: np.ndarray, date: pd.DatetimeIndex) -> Stime:
    st = cfg["stime"]
    z, mesi = shock_normalizzati(Y, date)
    rho = correlazioni(z)
    sigma_serie = volatilita_serie(z, st["periodi_per_anno"])

    # 3a. Volatilita': Morningstar (36 rendimenti mensili) oppure dallo storico irregolare.
    sigma = anagrafica["sd"].to_numpy() / 100 if st["fonte_volatilita"] == "morningstar" else sigma_serie

    # 3b. Rendimento atteso: annualizzato passato (composto) e conversione in media aritmetica.
    if st["base_rendimento"] == "serie":
        g = rendimento_serie(Y, date)
    else:
        g = anagrafica[st["base_rendimento"]].to_numpy() / 100
    mu = g + 0.5 * sigma**2 if st["converti_in_media_aritmetica"] else g.copy()

    # 3c. Sigma = D rho D  con D = diag(sigma).
    Sigma = rho * np.outer(sigma, sigma)
    return Stime(mu=mu, mu_geometrico=g, sigma=sigma, rho=rho, Sigma=Sigma, z=z, mesi=mesi, sigma_serie=sigma_serie)


# --- 4. Modello di mercato (indice singolo) --------------------------------------
@dataclass
class ModelloMercato:
    beta: np.ndarray
    rho_m: np.ndarray          # correlazione di ogni fondo con il mercato
    sigma_m: float
    sigma_eps: np.ndarray      # volatilita' specifica (residua)
    Sigma: np.ndarray          # covarianza implicita: beta beta' sigma_M^2 + diag(sigma_eps^2)
    z_mercato: np.ndarray      # shock mensili del mercato (per la regressione)


def modello_mercato(z_fondi: np.ndarray, sigma: np.ndarray, z_mercato: np.ndarray, sigma_m: float) -> ModelloMercato:
    """beta_i = rho_iM sigma_i / sigma_M, rischio specifico = sigma_i^2 - beta_i^2 sigma_M^2."""
    rho_m = (z_fondi @ z_mercato) / np.sqrt((z_fondi**2).sum(axis=1) * (z_mercato**2).sum())
    beta = rho_m * sigma / sigma_m
    var_eps = np.maximum(sigma**2 - beta**2 * sigma_m**2, 0.0)
    Sigma = np.outer(beta, beta) * sigma_m**2 + np.diag(var_eps)
    return ModelloMercato(beta=beta, rho_m=rho_m, sigma_m=sigma_m, sigma_eps=np.sqrt(var_eps), Sigma=Sigma,
                          z_mercato=z_mercato)
