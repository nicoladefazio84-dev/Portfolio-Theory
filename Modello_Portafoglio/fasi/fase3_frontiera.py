"""FASE 3 - Molti titoli rischiosi: regione ammissibile e frontiera efficiente.

3.1 Portafogli casuali: regione ammissibile con e senza vendite allo scoperto
3.2 Frontiera di Markowitz in forma chiusa (A, B, C, D) e portafoglio di minima varianza globale
3.3 Rendimento fissato e rischio fissato: i due problemi equivalenti
3.4 Frontiera long-only (ottimizzazione numerica), composizione e contributi al rischio
3.5 Sensibilita' della frontiera alle correlazioni stimate
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from motore import contesto as cx, grafici as gr, portafoglio as P
from motore.contesto import Contesto

FASE = "fase3"


def _assi(ax, titolo=None):
    ax.xaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("volatilita' sigma_P")
    ax.set_ylabel("rendimento atteso mu_P")
    if titolo:
        ax.set_title(titolo)


def _titoli(ax, ctx, etichette=True):
    for i, et in enumerate(ctx.etichette):
        ax.plot(ctx.sigma[i], ctx.mu[i], "o", ms=8, color=gr.colore(i), mec=gr.SUPERFICIE, mew=1.5, zorder=5)
        if etichette:
            ax.annotate(et, (ctx.sigma[i], ctx.mu[i]), xytext=(6, -3), textcoords="offset points", fontsize=7, zorder=6)


def _frontiera_lo(ctx: Contesto, Sigma=None):
    """Frontiera long-only completa: rendimenti obiettivo dal minimo al massimo dei titoli."""
    Sigma = ctx.Sigma if Sigma is None else Sigma
    obiettivi = np.linspace(ctx.mu.min(), ctx.mu.max(), ctx.cfg["frontiera"]["punti"])
    pesi, sig = P.frontiera_long_only(ctx.mu, Sigma, obiettivi, ctx.cfg["frontiera"]["tolleranza_ottimizzatore"])
    return obiettivi, sig, pesi


# =============================================================================
#  3.1 PORTAFOGLI CASUALI
# =============================================================================
def regione_ammissibile(ctx: Contesto, rep: gr.Report):
    rep.titolo("3.1 Portafogli casuali e regione ammissibile", 3)
    c = ctx.cfg
    n = c["fase3"]["n_portafogli_casuali"]
    W_lo = P.portafogli_casuali(n, ctx.n, ctx.rng(31))
    W_sc = P.portafogli_casuali(n, ctx.n, ctx.rng(32), True, c["vincoli"]["peso_minimo"], c["vincoli"]["peso_massimo"])
    w_gmv, w_gmv_lo = P.pesi_gmv(ctx.Sigma), P.gmv_long_only(ctx.Sigma)

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for a, W, titolo, wg, nome in ((axs[0], W_lo, "Pesi w_i >= 0 (long-only)", w_gmv_lo, "GMV long-only"),
                                   (axs[1], W_sc, f"Pesi fra {c['vincoli']['peso_minimo']:g} e {c['vincoli']['peso_massimo']:g}",
                                    w_gmv, "GMV senza vincoli")):
        a.scatter(P.volatilita(W, ctx.Sigma), P.rendimento(W, ctx.mu), s=2, alpha=0.25, color=gr.colore(0), linewidths=0)
        _titoli(a, ctx, etichette=a is axs[0])
        a.plot(P.volatilita(wg, ctx.Sigma), wg @ ctx.mu, "D", ms=10, color=gr.colore(1), label=nome, zorder=7)
        _assi(a, titolo)
        a.legend(fontsize=8, loc="lower right")
    axs[1].set_ylabel("")
    rep.figura(fig, FASE, "31_regione_ammissibile",
               f"{gr.intero(n)} portafogli casuali: con le vendite allo scoperto la regione si allarga")
    rep.testo(f"Long-only: rischio minimo fra i portafogli casuali {P.volatilita(W_lo, ctx.Sigma).min():.2%}, "
              f"GMV long-only {P.volatilita(w_gmv_lo, ctx.Sigma):.2%}; senza vincoli GMV {P.volatilita(w_gmv, ctx.Sigma):.2%}.")
    return W_lo


# =============================================================================
#  3.2 - 3.3 FRONTIERA ANALITICA, GMV, RENDIMENTO E RISCHIO FISSATI
# =============================================================================
def frontiera_analitica(ctx: Contesto, rep: gr.Report, W_lo):
    rep.titolo("3.2 Frontiera di Markowitz in forma chiusa e portafoglio GMV", 3)
    fr = ctx.cfg["frontiera"]
    mu_f, sig_f, k = cx.frontiera_libera(ctx)
    rep.tabella(pd.DataFrame({"valore": {
        "A = 1' Sigma^-1 1": f"{k.A:,.3f}", "B = 1' Sigma^-1 mu": f"{k.B:,.4f}",
        "C = mu' Sigma^-1 mu": f"{k.C:,.4f}", "D = AC - B^2": f"{k.D:,.3f}",
        "mu_GMV = B/A": f"{k.mu_gmv:.3%}", "sigma_GMV = sqrt(1/A)": f"{k.sigma_gmv:.3%}"}}))

    # --- Rendimento fissato mu0 e rischio fissato sigma0 ---------------------------
    mu0 = float(ctx.mu.mean()) if fr["rendimento_obiettivo"] == "auto" else float(fr["rendimento_obiettivo"])
    sig0 = 1.5 * k.sigma_gmv if fr["volatilita_obiettivo"] == "auto" else float(fr["volatilita_obiettivo"])
    w_mu0 = P.pesi_rendimento_fissato(mu0, ctx.mu, ctx.Sigma)
    mu_basso, mu_alto = P.rendimenti_rischio_fissato(sig0, k)
    w_gmv, w_gmv_lo = P.pesi_gmv(ctx.Sigma), P.gmv_long_only(ctx.Sigma)
    portafogli = {
        "GMV senza vincoli": w_gmv,
        "GMV long-only": w_gmv_lo,
        f"rendimento fissato {mu0:.1%}": w_mu0,
        f"rischio {sig0:.1%}, ramo efficiente": P.pesi_rendimento_fissato(mu_alto, ctx.mu, ctx.Sigma),
        f"rischio {sig0:.1%}, ramo inefficiente": P.pesi_rendimento_fissato(mu_basso, ctx.mu, ctx.Sigma),
    }
    tab = pd.DataFrame({nome: [f"{x:.1%}" for x in w] + [f"{w @ ctx.mu:.2%}", f"{P.volatilita(w, ctx.Sigma):.2%}"]
                        for nome, w in portafogli.items()},
                       index=pd.Index(ctx.etichette + ["mu_P", "sigma_P"], name="peso")).T
    rep.titolo("3.3 Rendimento fissato e rischio fissato", 3)
    rep.testo(f"mu0 = {mu0:.2%} (media dei rendimenti attesi); sigma0 = {sig0:.2%} (1,5 volte la volatilita' del GMV). "
              f"A parita' di rischio sigma0 i rendimenti compatibili sono {mu_basso:.2%} e {mu_alto:.2%}: un investitore "
              "razionale sceglie il ramo efficiente.")
    rep.tabella(tab)

    lo_mu, lo_sig, _ = _frontiera_lo(ctx)
    efficiente = mu_f >= k.mu_gmv
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.scatter(P.volatilita(W_lo, ctx.Sigma), P.rendimento(W_lo, ctx.mu), s=2, alpha=0.15, color=gr.TENUE,
               linewidths=0, label="portafogli casuali long-only")
    ax.plot(sig_f[efficiente], mu_f[efficiente], color=gr.colore(0), label="frontiera efficiente (pesi liberi)")
    ax.plot(sig_f[~efficiente], mu_f[~efficiente], color=gr.colore(0), ls="--", lw=1.5, label="ramo inefficiente")
    ax.plot(lo_sig, lo_mu, color=gr.colore(2), label="frontiera long-only (numerica)")
    _titoli(ax, ctx)
    ax.plot(k.sigma_gmv, k.mu_gmv, "D", ms=10, color=gr.colore(1), label="GMV", zorder=7)
    ax.plot([sig0, sig0], [mu_basso, mu_alto], color=gr.colore(7), ls=":", lw=1.5)
    ax.plot([sig0] * 2, [mu_basso, mu_alto], "s", ms=8, color=gr.colore(7), label=f"rischio fissato {sig0:.1%}", zorder=7)
    ax.plot(P.volatilita(w_mu0, ctx.Sigma), mu0, "^", ms=10, color=gr.colore(6), label=f"rendimento fissato {mu0:.1%}", zorder=7)
    ax.set_xlim(0, max(ctx.sigma.max(), 0.05) * 1.25)
    _assi(ax, "Frontiera di Markowitz: pesi liberi e pesi non negativi")
    ax.legend(fontsize=8, loc="upper left")
    rep.figura(fig, FASE, "32_frontiera", "Frontiera in forma chiusa, frontiera long-only e problemi a vincolo fissato")
    return lo_mu, lo_sig


# =============================================================================
#  3.4 FRONTIERA LONG-ONLY: COMPOSIZIONE E CONTRIBUTI AL RISCHIO
# =============================================================================
def composizione(ctx: Contesto, rep: gr.Report):
    rep.titolo("3.4 Frontiera long-only: composizione e contributi al rischio", 3)
    w_lo = P.gmv_long_only(ctx.Sigma)
    mu_lo = float(w_lo @ ctx.mu)
    obiettivi = np.linspace(mu_lo, ctx.mu.max(), ctx.cfg["frontiera"]["punti"])
    pesi, sig = P.frontiera_long_only(ctx.mu, ctx.Sigma, obiettivi, ctx.cfg["frontiera"]["tolleranza_ottimizzatore"])
    attivi = (pesi > 0.005).sum(axis=1)
    rep.testo(f"Lungo il ramo efficiente long-only (da {mu_lo:.2%} a {ctx.mu.max():.2%}) il numero di fondi con peso "
              f"> 0,5% passa da {attivi[0]} a {attivi[-1]}: i vincoli w_i = 0 diventano attivi via via.")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.stackplot(sig, pesi.T, colors=[gr.colore(i) for i in range(ctx.n)], labels=ctx.etichette,
                 edgecolor=gr.SUPERFICIE, linewidth=0.6)
    ax.set_xlim(sig.min(), sig.max())
    ax.set_ylim(0, 1)
    ax.grid(False)                    # la griglia sopra le aree impilate disturba la lettura
    ax.xaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("volatilita' del portafoglio efficiente")
    ax.set_ylabel("peso")
    ax.set_title("Composizione dei portafogli sulla frontiera efficiente long-only")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    rep.figura(fig, FASE, "33_composizione", "Dal GMV al portafoglio di massimo rendimento i pesi si concentrano")

    # --- Contributi al rischio: GMV long-only e portafoglio efficiente intermedio ------
    meta = len(obiettivi) // 2
    casi = {"GMV long-only": w_lo, f"efficiente con mu = {obiettivi[meta]:.1%}": pesi[meta],
            "equiponderato": np.full(ctx.n, 1 / ctx.n)}
    righe = {}
    fig, axs = plt.subplots(1, len(casi), figsize=(13, 4), sharey=True)
    for a, (nome, w) in zip(axs, casi.items()):
        rc = P.contributi_rischio(w, ctx.Sigma)
        y = np.arange(ctx.n)
        a.barh(y + 0.2, w, height=0.38, color=gr.colore(0), label="peso")
        a.barh(y - 0.2, rc, height=0.38, color=gr.colore(1), label="contributo al rischio")
        a.set_yticks(y, ctx.etichette, fontsize=8)
        a.invert_yaxis()
        a.axvline(0, color=gr.ASSE, lw=1)
        a.xaxis.set_major_formatter(FuncFormatter(gr.percento))
        a.set_title(f"{nome}\nsigma = {P.volatilita(w, ctx.Sigma):.2%}", fontsize=10)
        righe[nome] = {et: f"{p:.1%} / {c:.1%}" for et, p, c in zip(ctx.etichette, w, rc)}
    axs[0].legend(fontsize=8)
    rep.figura(fig, FASE, "34_contributi_rischio", "Peso e contributo al rischio: i titoli volatili e correlati pesano piu' del loro peso")
    rep.testo("Peso / contributo alla varianza per fondo:")
    rep.tabella(pd.DataFrame(righe))


# =============================================================================
#  3.5 SENSIBILITA' ALLE CORRELAZIONI STIMATE
# =============================================================================
def _correlazioni_spostate(rho, delta):
    """rho + delta fuori diagonale, riportata a una correlazione valida (autovalori >= 0)."""
    r = np.clip(rho + delta, -0.99, 0.99)
    np.fill_diagonal(r, 1.0)
    autovalori, vettori = np.linalg.eigh(r)
    r = vettori @ np.diag(np.maximum(autovalori, 1e-6)) @ vettori.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)


def sensibilita(ctx: Contesto, rep: gr.Report):
    d = ctx.cfg["fase3"]["variazione_correlazioni"]
    rep.titolo(f"3.5 Sensibilita' della frontiera alle correlazioni (+/- {d:g})", 3)
    righe = {}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, (nome, delta) in enumerate((("stimate", 0.0), (f"+{d:g}", d), (f"-{d:g}", -d))):
        Sigma = _correlazioni_spostate(ctx.stime.rho, delta) * np.outer(ctx.sigma, ctx.sigma)
        mu_lo, sig_lo, _ = _frontiera_lo(ctx, Sigma)
        w_g = P.gmv_long_only(Sigma)
        ax.plot(sig_lo, mu_lo, color=[gr.colore(0), gr.colore(7), gr.colore(2)][k], ls="-" if delta == 0 else "--",
                label=f"correlazioni {nome}")
        righe[f"correlazioni {nome}"] = {"sigma GMV long-only": f"{P.volatilita(w_g, Sigma):.2%}",
                                         "mu GMV long-only": f"{w_g @ ctx.mu:.2%}",
                                         "fondi nel GMV (> 0,5%)": int((w_g > 0.005).sum())}
    _titoli(ax, ctx)
    _assi(ax, "Frontiera long-only con correlazioni stimate e spostate")
    ax.legend(fontsize=8)
    rep.figura(fig, FASE, "35_sensibilita", "Correlazioni piu' alte spostano la frontiera verso destra: meno diversificazione")
    rep.tabella(pd.DataFrame(righe).T)
    w = P.pesi_gmv(ctx.Sigma)
    rep.testo(f"Nota: il GMV senza vincoli ha pesi fra {w.min():.0%} e {w.max():.0%}. Con correlazioni elevate fra "
              "titoli simili la formula chiusa sfrutta piccole differenze stimate con errore: e' il motivo pratico "
              "per cui si impongono vincoli w_i >= 0.")


def esegui(ctx: Contesto, rep: gr.Report):
    rep.titolo("FASE 3 - Molti titoli rischiosi: regione ammissibile e frontiera efficiente")
    W_lo = regione_ammissibile(ctx, rep)
    frontiera_analitica(ctx, rep, W_lo)
    composizione(ctx, rep)
    sensibilita(ctx, rep)
