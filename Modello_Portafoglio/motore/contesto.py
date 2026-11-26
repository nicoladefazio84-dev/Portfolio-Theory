"""Contesto condiviso fra le fasi: universo, stime dei parametri e modello di mercato.

Ogni fase parte da qui, cosi' tutte usano le stesse stime di mu e Sigma.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import dati, portafoglio, stime, validazione


@dataclass
class Contesto:
    cfg: dict
    universo: pd.DataFrame      # anagrafica dei fondi scelti (con colonna 'etichetta')
    etichette: list[str]
    stime: stime.Stime
    mercato: stime.ModelloMercato
    mu: np.ndarray              # rendimenti attesi usati dal modello
    Sigma: np.ndarray           # matrice di covarianza usata dal modello
    date: pd.DatetimeIndex

    @property
    def n(self) -> int:
        return len(self.mu)

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.Sigma))

    def rng(self, seme_extra: int = 0) -> np.random.Generator:
        return np.random.default_rng([self.cfg["simulazione"]["seme"], seme_extra])


def _mercato(cfg, universo, st, Y, date) -> stime.ModelloMercato:
    """Proxy del mercato: un fondo indicato per ISIN oppure il portafoglio equiponderato."""
    proxy = cfg["mercato"]["proxy"]
    if proxy == "equiponderato":
        w = np.full(len(st.mu), 1 / len(st.mu))
        sigma_m = float(np.sqrt(w @ st.Sigma @ w))
        rho_m = (st.Sigma @ w) / (st.sigma * sigma_m)
        beta = rho_m * st.sigma / sigma_m
        var_eps = np.maximum(st.sigma**2 - beta**2 * sigma_m**2, 0.0)
        return stime.ModelloMercato(beta=beta, rho_m=rho_m, sigma_m=sigma_m, sigma_eps=np.sqrt(var_eps),
                                    Sigma=np.outer(beta, beta) * sigma_m**2 + np.diag(var_eps),
                                    z_mercato=st.z.mean(axis=0))
    # Fondo proxy: shock calcolati sulle STESSE date dei fondi dell'universo.
    Y_m, _ = dati.matrice_prezzi(cfg, [proxy])
    z_tutti, _ = stime.shock_normalizzati(np.vstack([Y, Y_m]), date)
    an = dati.anagrafica(cfg)
    if cfg["stime"]["fonte_volatilita"] == "morningstar":
        sigma_m = float(an.loc[proxy, "sd"]) / 100
    else:
        sigma_m = float(stime.volatilita_serie(z_tutti[-1:], cfg["stime"]["periodi_per_anno"])[0])
    return stime.modello_mercato(z_tutti[:-1], st.sigma, z_tutti[-1], sigma_m)


def costruisci(cfg: dict) -> Contesto:
    # 0. Parametri coerenti, altrimenti un unico errore con tutti i problemi.
    validazione.valida(cfg)
    # 1. Universo e storico dei prezzi.
    universo = dati.seleziona(cfg)
    Y, date = dati.matrice_prezzi(cfg, list(universo.index))
    # 2. Stime di mu, sigma, correlazioni e Sigma.
    st = stime.stima(cfg, universo, Y, date)
    # 3. Modello di mercato rispetto al proxy scelto.
    mm = _mercato(cfg, universo, st, Y, date)
    # 4. Matrice di covarianza usata nelle analisi.
    Sigma = st.Sigma if cfg["stime"]["modello_covarianza"] == "campionaria" else mm.Sigma
    if np.linalg.eigvalsh(Sigma).min() <= 0:
        raise ValueError("Matrice di covarianza non definita positiva: ridurre l'universo o cambiare stima")
    return Contesto(cfg=cfg, universo=universo, etichette=list(universo["etichetta"]), stime=st,
                    mercato=mm, mu=st.mu, Sigma=Sigma, date=date)


def frontiera_libera(ctx: Contesto, punti: int | None = None, rendimenti=None):
    """Punti della frontiera di Markowitz senza vincoli di segno (formula chiusa)."""
    k = portafoglio.costanti(ctx.mu, ctx.Sigma)
    if rendimenti is None:
        fr = ctx.cfg["frontiera"]
        punti = punti or fr["punti"]
        ampiezza = ctx.mu.max() - k.mu_gmv
        rendimenti = np.linspace(k.mu_gmv - (1 + fr["estensione_rendimenti"]) * ampiezza,
                                 ctx.mu.max() + fr["estensione_rendimenti"] * ampiezza, punti)
    return rendimenti, np.sqrt(portafoglio.varianza_frontiera(rendimenti, k)), k
