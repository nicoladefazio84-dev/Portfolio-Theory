"""Matematica della teoria del portafoglio con soli titoli rischiosi (Markowitz, 1952).

Tutte le funzioni sono "pure": ricevono mu, Sigma e pesi e restituiscono numeri.
Le formule seguono la dispensa del laboratorio (stessa notazione).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


# =============================================================================
#  1. RENDIMENTI E STATISTICHE DI UN TITOLO
# =============================================================================
def rendimenti_da_prezzi(prezzi) -> np.ndarray:
    """R_t = P_t / P_(t-1) - 1  (rendimenti semplici)."""
    p = np.asarray(prezzi, dtype=float)
    return p[1:] / p[:-1] - 1.0


def statistiche(r) -> dict:
    """Media campionaria, varianza e volatilita' con divisore n-1 (stimatore corretto)."""
    r = np.asarray(r, dtype=float)
    return {"media": float(r.mean()), "varianza": float(r.var(ddof=1)), "volatilita": float(r.std(ddof=1))}


def annualizza(media, volatilita, periodi_per_anno):
    """La media scala con il tempo, la volatilita' con la radice del tempo (varianze additive)."""
    return media * periodi_per_anno, volatilita * np.sqrt(periodi_per_anno)


# =============================================================================
#  2. PORTAFOGLIO: RENDIMENTO E RISCHIO
# =============================================================================
def rendimento(w, mu):
    """mu_P = w' mu   (funziona anche con una matrice di pesi, una riga per portafoglio)."""
    return np.asarray(w) @ np.asarray(mu)


def varianza(w, Sigma):
    """sigma_P^2 = w' Sigma w   (vettorizzata su piu' portafogli)."""
    w = np.atleast_2d(w)
    v = np.einsum("ij,jk,ik->i", w, Sigma, w)
    return v if v.size > 1 else float(v[0])


def volatilita(w, Sigma):
    return np.sqrt(varianza(w, Sigma))


def due_titoli(w, mu1, mu2, s1, s2, rho):
    """Rendimento e volatilita' con quota w nel titolo 1 e 1-w nel titolo 2."""
    w = np.asarray(w, dtype=float)
    mu = w * mu1 + (1 - w) * mu2
    var = w**2 * s1**2 + (1 - w) ** 2 * s2**2 + 2 * w * (1 - w) * rho * s1 * s2
    return mu, np.sqrt(np.maximum(var, 0.0))


def gmv_due_titoli(s1, s2, rho):
    """Peso di minima varianza nel titolo 1: w* = (s2^2 - rho s1 s2) / (s1^2 + s2^2 - 2 rho s1 s2)."""
    denominatore = s1**2 + s2**2 - 2 * rho * s1 * s2
    if np.isclose(denominatore, 0.0):
        raise ValueError("Titoli perfettamente correlati con la stessa volatilita': minimo non unico")
    return (s2**2 - rho * s1 * s2) / denominatore


# =============================================================================
#  3. FRONTIERA DI MARKOWITZ IN FORMA CHIUSA (pesi di segno qualsiasi)
# =============================================================================
@dataclass
class CostantiFrontiera:
    A: float    # 1' Sigma^-1 1
    B: float    # 1' Sigma^-1 mu
    C: float    # mu' Sigma^-1 mu
    D: float    # A C - B^2  (> 0 se i rendimenti attesi non sono tutti uguali)

    @property
    def mu_gmv(self):
        return self.B / self.A

    @property
    def sigma_gmv(self):
        return np.sqrt(1.0 / self.A)


def costanti(mu, Sigma) -> CostantiFrontiera:
    """Si risolvono sistemi lineari invece di invertire Sigma: piu' stabile numericamente."""
    mu = np.asarray(mu, dtype=float)
    uno = np.ones_like(mu)
    inv_uno = np.linalg.solve(Sigma, uno)
    inv_mu = np.linalg.solve(Sigma, mu)
    A, B, C = uno @ inv_uno, uno @ inv_mu, mu @ inv_mu
    return CostantiFrontiera(A=float(A), B=float(B), C=float(C), D=float(A * C - B**2))


def pesi_gmv(Sigma):
    """w_GMV = Sigma^-1 1 / (1' Sigma^-1 1)."""
    x = np.linalg.solve(Sigma, np.ones(len(Sigma)))
    return x / x.sum()


def pesi_rendimento_fissato(mu0, mu, Sigma):
    """Minima varianza per rendimento mu0: w = Sigma^-1 [ (C - B mu0)/D 1 + (A mu0 - B)/D mu ]."""
    k = costanti(mu, Sigma)
    uno = np.ones(len(mu))
    combinazione = (k.C - k.B * mu0) / k.D * uno + (k.A * mu0 - k.B) / k.D * np.asarray(mu)
    return np.linalg.solve(Sigma, combinazione)


def varianza_frontiera(mu_p, k: CostantiFrontiera):
    """Equazione della frontiera: sigma_P^2 = (A mu_P^2 - 2 B mu_P + C) / D."""
    mu_p = np.asarray(mu_p, dtype=float)
    return (k.A * mu_p**2 - 2 * k.B * mu_p + k.C) / k.D


def rendimenti_rischio_fissato(sigma0, k: CostantiFrontiera):
    """Rischio fissato: mu = (B +/- sqrt(D (A sigma0^2 - 1))) / A. Il '+' e' il ramo efficiente."""
    discriminante = k.D * (k.A * sigma0**2 - 1.0)
    if discriminante < 0:
        raise ValueError(f"sigma0 = {sigma0:.4f} e' inferiore alla volatilita' minima {k.sigma_gmv:.4f}")
    radice = np.sqrt(discriminante)
    return (k.B - radice) / k.A, (k.B + radice) / k.A


# =============================================================================
#  4. PORTAFOGLI CASUALI (regione ammissibile)
# =============================================================================
def portafogli_casuali(n_portafogli, n_titoli, rng, vendite_allo_scoperto=False, peso_min=-1.0, peso_max=2.0):
    """Matrice (n_portafogli, n_titoli) di pesi che sommano a 1.

    Long-only: distribuzione di Dirichlet(1,...,1), cioe' uniforme sul simplesso.
    Con vendite allo scoperto: si aggiunge al punto del simplesso uno spostamento casuale a
    somma nulla (la somma dei pesi resta 1) e si scartano i pesi fuori da [peso_min, peso_max].
    """
    w = rng.dirichlet(np.ones(n_titoli), size=n_portafogli)
    if not vendite_allo_scoperto:
        return w
    raccolti = []
    while sum(len(x) for x in raccolti) < n_portafogli:
        scala = rng.uniform(0.0, 1.0, size=(n_portafogli, 1))
        spostamento = rng.standard_normal((n_portafogli, n_titoli)) * scala
        spostamento -= spostamento.mean(axis=1, keepdims=True)           # somma nulla
        candidati = rng.dirichlet(np.ones(n_titoli), size=n_portafogli) + spostamento
        validi = np.all((candidati >= peso_min) & (candidati <= peso_max), axis=1)
        raccolti.append(candidati[validi])
    return np.concatenate(raccolti)[:n_portafogli]


# =============================================================================
#  5. FRONTIERA CON VINCOLO DI NON NEGATIVITA' (ottimizzazione numerica)
# =============================================================================
def _minimizza_varianza(Sigma, vincoli, limiti, w0, tolleranza):
    risultato = minimize(lambda w: w @ Sigma @ w, w0, jac=lambda w: 2 * Sigma @ w, method="SLSQP",
                         bounds=limiti, constraints=vincoli, options={"ftol": tolleranza, "maxiter": 500})
    if not risultato.success:
        raise RuntimeError(f"Ottimizzazione non riuscita: {risultato.message}")
    return risultato.x


def gmv_long_only(Sigma, tolleranza=1e-12):
    n = len(Sigma)
    vincoli = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    return _minimizza_varianza(Sigma, vincoli, [(0, 1)] * n, np.full(n, 1 / n), tolleranza)


def frontiera_long_only(mu, Sigma, rendimenti_obiettivo, tolleranza=1e-12):
    """Per ogni mu0: min w'Sigma w  con  w'mu = mu0, somma = 1, w >= 0  (SLSQP).

    Si parte dalla soluzione del punto precedente (warm start): la frontiera e' continua.
    Restituisce (pesi, volatilita').
    """
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    pesi, w0 = [], np.full(n, 1 / n)
    for mu0 in rendimenti_obiettivo:
        vincoli = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
                   {"type": "eq", "fun": lambda w, m=mu0: w @ mu - m, "jac": lambda w: mu}]
        w0 = _minimizza_varianza(Sigma, vincoli, [(0, 1)] * n, w0, tolleranza)
        pesi.append(np.clip(w0, 0, None) / np.clip(w0, 0, None).sum())
    pesi = np.array(pesi)
    return pesi, volatilita(pesi, Sigma)


# =============================================================================
#  6. CONTRIBUTI AL RISCHIO E BETA
# =============================================================================
def contributi_rischio(w, Sigma):
    """Quota della varianza dovuta a ogni titolo: w_i (Sigma w)_i / (w' Sigma w). Somma = 1."""
    w = np.asarray(w, dtype=float)
    marginale = Sigma @ w
    return w * marginale / (w @ marginale)


def beta(r_titolo, r_mercato):
    """beta = Cov(R_i, R_M) / Var(R_M): pendenza della retta di regressione del titolo sul mercato."""
    r_i, r_m = np.asarray(r_titolo, float), np.asarray(r_mercato, float)
    return float(np.cov(r_i, r_m, ddof=1)[0, 1] / r_m.var(ddof=1))


def scomposizione_rischio(beta_i, sigma_i, sigma_m):
    """Var(R_i) = beta^2 sigma_M^2 (sistematico) + sigma_eps^2 (specifico)."""
    sistematico = beta_i**2 * sigma_m**2
    return sistematico, np.maximum(sigma_i**2 - sistematico, 0.0)
