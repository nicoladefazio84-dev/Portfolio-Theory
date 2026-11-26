"""FASE 4 - Beta, rischio sistematico e rischio specifico.

4.1 Beta di ogni fondo rispetto al mercato (pendenza della regressione) e verifica beta = rho sigma_i / sigma_M
4.2 Scomposizione del rischio: sistematico beta^2 sigma_M^2 + specifico sigma_eps^2
4.3 Beta di portafoglio come media ponderata dei beta
4.4 Diversificazione del rischio specifico: portafogli equiponderati di n fondi
4.5 Modello di mercato (indice singolo) contro covarianza campionaria
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from motore import dati, grafici as gr, portafoglio as P, stime
from motore.contesto import Contesto

FASE = "fase4"


def _riscala(z, sigma):
    """Shock mensili riportati alla volatilita' annua scelta: stessa forma, scala coerente con sigma."""
    rms = np.sqrt((z**2).sum(axis=-1, keepdims=True) / (z.shape[-1] - 1))
    return z / rms * np.asarray(sigma).reshape(-1, 1)


# =============================================================================
#  4.1 - 4.2 BETA E SCOMPOSIZIONE DEL RISCHIO
# =============================================================================
def beta_fondi(ctx: Contesto, rep: gr.Report):
    mm = ctx.mercato
    rep.titolo(f"4.1 Beta rispetto al mercato ({ctx.cfg['mercato']['etichetta_proxy']})", 3)
    x = _riscala(mm.z_mercato[None, :], [mm.sigma_m])[0]
    y = _riscala(ctx.stime.z, ctx.sigma)
    pendenze = (y @ x) / (x @ x)                       # regressione senza intercetta (shock a media nulla)
    sist, spec = P.scomposizione_rischio(mm.beta, ctx.sigma, mm.sigma_m)
    tab = pd.DataFrame({
        "beta (rho s_i / s_M)": [f"{b:.3f}" for b in mm.beta],
        "pendenza regressione": [f"{b:.3f}" for b in pendenze],
        "correlazione col mercato": [f"{r:.2f}" for r in mm.rho_m],
        "rischio sistematico": [f"{s / ctx.sigma[i]**2:.0%}" for i, s in enumerate(sist)],
        "rischio specifico": [f"{s / ctx.sigma[i]**2:.0%}" for i, s in enumerate(spec)],
        "beta Morningstar*": [f"{b:.2f}" if pd.notna(b) else "n.d." for b in ctx.universo["ms_beta"]],
    }, index=pd.Index(ctx.etichette, name="fondo"))
    rep.tabella(tab)
    rep.testo(f"Volatilita' del mercato sigma_M = {mm.sigma_m:.2%}. *Il beta Morningstar e' calcolato rispetto "
              "all'indice della categoria di ciascun fondo: non e' confrontabile fra fondi di categorie diverse.")

    # --- Regressione per il fondo con beta piu' alto e piu' basso -------------------
    scelti = [int(mm.beta.argmax()), int(mm.beta.argmin())]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, i in zip(axs, scelti):
        a.scatter(x, y[i], s=40, color=gr.colore(i), zorder=3, label="shock dei periodi (normalizzati)")
        xx = np.linspace(x.min(), x.max(), 50)
        a.plot(xx, pendenze[i] * xx, color=gr.INCHIOSTRO, lw=1.5, label=f"retta: beta = {pendenze[i]:.2f}")
        a.axhline(0, color=gr.ASSE, lw=1)
        a.axvline(0, color=gr.ASSE, lw=1)
        a.set_xlabel("shock del mercato")
        a.set_ylabel(f"shock di {ctx.etichette[i]}")
        a.set_title(f"{ctx.etichette[i]}: correlazione {mm.rho_m[i]:.2f}")
        a.legend(fontsize=8)
    rep.figura(fig, FASE, "41_regressione_beta", "Il beta e' la pendenza della retta di regressione del fondo sul mercato")

    rep.titolo("4.2 Rischio sistematico e rischio specifico", 3)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    yy = np.arange(ctx.n)
    ax.barh(yy, sist, color=gr.colore(0), label="sistematico  beta^2 sigma_M^2", height=0.6)
    ax.barh(yy, spec, left=sist, color=gr.colore(3), label="specifico  sigma_eps^2", height=0.6,
            edgecolor=gr.SUPERFICIE, linewidth=1)
    ax.set_yticks(yy, ctx.etichette, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("varianza annua")
    ax.set_title("Scomposizione della varianza di ogni fondo")
    ax.legend(fontsize=8)
    rep.figura(fig, FASE, "42_scomposizione", "Var(R_i) = beta_i^2 sigma_M^2 + sigma_eps,i^2")


# =============================================================================
#  4.3 BETA DI PORTAFOGLIO
# =============================================================================
def beta_portafoglio(ctx: Contesto, rep: gr.Report):
    mm = ctx.mercato
    rep.titolo("4.3 Beta di portafoglio", 3)
    obiettivo = float(np.median(ctx.mu))
    casi = {
        "GMV long-only": P.gmv_long_only(ctx.Sigma),
        "equiponderato": np.full(ctx.n, 1 / ctx.n),
        f"efficiente long-only mu = {obiettivo:.1%}": P.frontiera_long_only(ctx.mu, ctx.Sigma, [obiettivo])[0][0],
        f"solo {ctx.etichette[int(ctx.mu.argmax())]}": np.eye(ctx.n)[int(ctx.mu.argmax())],
    }
    righe = {}
    for nome, w in casi.items():
        b = float(w @ mm.beta)
        var_tot = P.varianza(w, mm.Sigma)
        righe[nome] = {"beta_P = somma w_i beta_i": f"{b:.3f}", "sigma_P": f"{P.volatilita(w, ctx.Sigma):.2%}",
                       "quota sistematica (modello di mercato)": f"{b**2 * mm.sigma_m**2 / var_tot:.0%}"}
    rep.tabella(pd.DataFrame(righe).T)


# =============================================================================
#  4.4 DIVERSIFICAZIONE DEL RISCHIO SPECIFICO
# =============================================================================
def diversificazione(ctx: Contesto, rep: gr.Report):
    f4 = ctx.cfg["fase4"]
    categoria = f4["categoria_universo_ampio"]
    isin = dati.universo_ampio(ctx.cfg, categoria)
    rep.titolo(f"4.4 Diversificazione del rischio specifico ({len(isin)} fondi '{categoria}')", 3)

    # 4.4a Stime per tutto l'universo ampio rispetto allo stesso mercato.
    proxy = ctx.cfg["mercato"]["proxy"]
    tutti = isin + ([proxy] if proxy != "equiponderato" and proxy not in isin else [])
    Y, date = dati.matrice_prezzi(ctx.cfg, tutti)
    z, _ = stime.shock_normalizzati(Y, date)
    sigma = dati.anagrafica(ctx.cfg).loc[tutti, "sd"].to_numpy() / 100
    if proxy == "equiponderato":
        z_m, sigma_m = z.mean(axis=0), float(np.sqrt(np.mean(stime.correlazioni(z) * np.outer(sigma, sigma))))
    else:
        k = tutti.index(proxy)
        z_m, sigma_m = z[k], sigma[k]
    n_amp = len(isin)
    mm = stime.modello_mercato(z[:n_amp], sigma[:n_amp], z_m, sigma_m)
    S_camp = stime.correlazioni(z[:n_amp]) * np.outer(sigma[:n_amp], sigma[:n_amp])

    # 4.4b Portafogli equiponderati di n fondi estratti a caso.
    g = ctx.rng(44)
    p_lo, p_hi = gr.percentili(ctx.cfg)
    righe, curve = [], {"campionaria": [], "indice singolo": [], "sistematico": []}
    for n in f4["dimensioni"]:
        idx = np.array([g.choice(n_amp, n, replace=False) for _ in range(f4["estrazioni_per_dimensione"])])
        var_camp = S_camp[idx[:, :, None], idx[:, None, :]].mean(axis=(1, 2))      # w = 1/n
        beta_medio = mm.beta[idx].mean(axis=1)
        sistematico = beta_medio**2 * sigma_m**2
        specifico = (mm.sigma_eps[idx] ** 2).mean(axis=1) / n                      # residui incorrelati
        var_si = sistematico + specifico
        for nome, v in (("campionaria", var_camp), ("indice singolo", var_si), ("sistematico", sistematico)):
            curve[nome].append(np.quantile(np.sqrt(v), [p_lo, 0.5, p_hi]))
        righe.append({"n": n, "sigma (covarianza campionaria)": f"{np.median(np.sqrt(var_camp)):.2%}",
                      "sigma (indice singolo)": f"{np.median(np.sqrt(var_si)):.2%}",
                      "quota specifica (indice singolo)": f"{np.median(specifico / var_si):.0%}"})
    rep.tabella(pd.DataFrame(righe).set_index("n"))
    dims = np.array(f4["dimensioni"])
    eps2 = float(np.mean(mm.sigma_eps**2))
    pavimento = float(np.mean(mm.beta) ** 2 * sigma_m**2)
    rep.testo(f"Rischio specifico medio del singolo fondo sigma_eps = {np.sqrt(eps2):.2%}; pavimento sistematico "
              f"beta_medio * sigma_M = {np.sqrt(pavimento):.2%}. Con la covarianza campionaria il rischio si ferma piu' in "
              "alto: i residui dei fondi azionari sono correlati fra loro (fattori regionali e settoriali).")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, (nome, col) in enumerate((("campionaria", gr.colore(0)), ("indice singolo", gr.colore(1)))):
        q = np.array(curve[nome])
        ax.fill_between(dims, q[:, 0], q[:, 2], color=col, alpha=0.12, linewidth=0)
        ax.plot(dims, q[:, 1], color=col, marker="o", ms=5,
                label=f"covarianza {nome}: mediana e banda {p_lo:.0%}-{p_hi:.0%}")
    nn = np.linspace(1, dims.max(), 200)
    ax.plot(nn, np.sqrt(pavimento + eps2 / nn), color=gr.TENUE, ls=":", lw=1.5, label="teoria: sqrt(beta^2 sigma_M^2 + sigma_eps^2 / n)")
    ax.axhline(np.sqrt(pavimento), color=gr.CRITICO, ls="--", lw=1.2, label="pavimento sistematico")
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("numero di fondi nel portafoglio equiponderato")
    ax.set_ylabel("volatilita' del portafoglio")
    ax.set_title("Il rischio specifico si diversifica, quello sistematico no")
    ax.legend(fontsize=8)
    rep.figura(fig, FASE, "43_diversificazione", "Var(eps_P) = sigma_eps^2 / n tende a zero; beta_P^2 sigma_M^2 resta")


# =============================================================================
#  4.5 MODELLO DI MERCATO CONTRO COVARIANZA CAMPIONARIA
# =============================================================================
def confronto_modelli(ctx: Contesto, rep: gr.Report):
    rep.titolo("4.5 Frontiera con modello di mercato e con covarianza campionaria", 3)
    obiettivi = np.linspace(ctx.mu.min(), ctx.mu.max(), ctx.cfg["frontiera"]["punti"])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    righe = {}
    for k, (nome, Sigma) in enumerate((("covarianza campionaria", ctx.stime.Sigma),
                                       ("modello di mercato (indice singolo)", ctx.mercato.Sigma))):
        _, sig = P.frontiera_long_only(ctx.mu, Sigma, obiettivi)
        ax.plot(sig, obiettivi, color=gr.colore(k), ls="-" if k == 0 else "--", label=nome)
        w = P.gmv_long_only(Sigma)
        righe[nome] = {"sigma GMV long-only": f"{P.volatilita(w, Sigma):.2%}",
                       "pesi GMV": ", ".join(f"{e} {p:.0%}" for e, p in zip(ctx.etichette, w) if p > 0.005)}
    for i, et in enumerate(ctx.etichette):
        ax.plot(ctx.sigma[i], ctx.mu[i], "o", ms=7, color=gr.colore(i), zorder=5)
        ax.annotate(et, (ctx.sigma[i], ctx.mu[i]), xytext=(6, -3), textcoords="offset points", fontsize=7)
    ax.xaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("volatilita' sigma_P")
    ax.set_ylabel("rendimento atteso mu_P")
    ax.set_title("Frontiera long-only con due stime di Sigma")
    ax.legend(fontsize=8)
    rep.figura(fig, FASE, "44_confronto_modelli", "Il modello a un fattore ignora le correlazioni fra i residui")
    rep.tabella(pd.DataFrame(righe).T)


def esegui(ctx: Contesto, rep: gr.Report):
    rep.titolo("FASE 4 - Beta, rischio sistematico e rischio specifico")
    beta_fondi(ctx, rep)
    beta_portafoglio(ctx, rep)
    diversificazione(ctx, rep)
    confronto_modelli(ctx, rep)
