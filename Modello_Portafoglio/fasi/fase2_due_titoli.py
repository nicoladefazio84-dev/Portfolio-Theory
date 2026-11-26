"""FASE 2 - Due titoli rischiosi e diversificazione.

2.1 Curva rischio-rendimento della coppia scelta e portafoglio di minima varianza
2.2 Effetto della correlazione (rho = 1, 0,5, 0, -0,5, -1)
2.3 Beneficio della diversificazione: volatilita' del portafoglio contro media delle volatilita'
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from motore import grafici as gr, portafoglio as P
from motore.contesto import Contesto

FASE = "fase2"


def _coppia(ctx: Contesto):
    i, j = ctx.cfg["fase2"]["coppia"]
    return (i, j, ctx.mu[i], ctx.mu[j], ctx.sigma[i], ctx.sigma[j], ctx.stime.rho[i, j],
            ctx.etichette[i], ctx.etichette[j])


def curva_coppia(ctx: Contesto, rep: gr.Report):
    i, j, m1, m2, s1, s2, rho, n1, n2 = _coppia(ctx)
    rep.titolo(f"2.1 Due titoli: {n1} e {n2}", 3)
    w = np.linspace(0, 1, ctx.cfg["fase2"]["griglia_pesi"])
    mu_p, sig_p = P.due_titoli(w, m1, m2, s1, s2, rho)

    # --- Minima varianza: formula chiusa e minimo numerico sulla griglia --------
    w_star = P.gmv_due_titoli(s1, s2, rho)
    w_amm = float(np.clip(w_star, 0, 1))          # minimo ammissibile se si impone 0 <= w <= 1
    mu_s, sig_s = P.due_titoli(w_amm, m1, m2, s1, s2, rho)
    k = sig_p.argmin()
    rep.tabella(pd.DataFrame({"valore": {
        f"mu {n1} / {n2}": f"{m1:.2%} / {m2:.2%}",
        f"sigma {n1} / {n2}": f"{s1:.2%} / {s2:.2%}",
        "correlazione stimata": f"{rho:.3f}",
        f"w* con formula (quota in {n1})": f"{w_star:.4f}",
        "w con minimo sulla griglia": f"{w[k]:.2f}",
        "volatilita' minima": f"{sig_s:.2%} (titolo meno rischioso: {min(s1, s2):.2%})",
        "rendimento del portafoglio di minima varianza": f"{mu_s:.2%}",
    }}))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(sig_p, mu_p, color=gr.colore(0), label=f"combinazioni (rho = {rho:.2f})")
    for wv in (0.0, 0.25, 0.5, 0.75, 1.0):
        m, s = P.due_titoli(wv, m1, m2, s1, s2, rho)
        ax.plot(s, m, "o", ms=6, color=gr.colore(0))
        ax.annotate(f"w={wv:.2f}", (s, m), xytext=(6, -4), textcoords="offset points", fontsize=7, color=gr.INCHIOSTRO_2)
    ax.plot(sig_s, mu_s, "D", ms=9, color=gr.colore(1), label=f"minima varianza (w* = {w_amm:.2f})")
    ax.annotate(n1, (s1, m1), xytext=(8, 4), textcoords="offset points", fontsize=8)
    ax.annotate(n2, (s2, m2), xytext=(8, -10), textcoords="offset points", fontsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("volatilita' sigma_P")
    ax.set_ylabel("rendimento atteso mu_P")
    ax.set_title(f"Portafogli con due titoli: w in {n1}, 1-w in {n2}")
    ax.legend()
    rep.figura(fig, FASE, "21_coppia", "Curva delle combinazioni della coppia e portafoglio di minima varianza")


def effetto_correlazione(ctx: Contesto, rep: gr.Report):
    i, j, m1, m2, s1, s2, rho_stimato, n1, n2 = _coppia(ctx)
    rep.titolo("2.2 Effetto della correlazione", 3)
    w = np.linspace(0, 1, ctx.cfg["fase2"]["griglia_pesi"])
    livelli = ctx.cfg["fase2"]["correlazioni_confronto"]
    righe = []
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for k, rho in enumerate(livelli):
        mu_p, sig_p = P.due_titoli(w, m1, m2, s1, s2, rho)
        axs[0].plot(sig_p, mu_p, color=gr.colore(k), label=f"rho = {rho:g}")
        axs[1].plot(w, sig_p, color=gr.colore(k), label=f"rho = {rho:g}")
        try:
            w_star = float(np.clip(P.gmv_due_titoli(s1, s2, rho), 0, 1))
        except ValueError:
            w_star = float(w[sig_p.argmin()])
        righe.append({"rho": f"{rho:g}", "w* (vincolato in [0,1])": f"{w_star:.3f}",
                      "volatilita' minima": f"{P.due_titoli(w_star, m1, m2, s1, s2, rho)[1]:.3%}"})
    mu_e, sig_e = P.due_titoli(w, m1, m2, s1, s2, rho_stimato)
    axs[0].plot(sig_e, mu_e, color=gr.INCHIOSTRO, ls="--", lw=1.5, label=f"stimata ({rho_stimato:.2f})")
    axs[1].plot(w, sig_e, color=gr.INCHIOSTRO, ls="--", lw=1.5, label=f"stimata ({rho_stimato:.2f})")
    rep.tabella(pd.DataFrame(righe).set_index("rho"))
    axs[0].set_xlabel("volatilita' sigma_P")
    axs[0].set_ylabel("rendimento atteso mu_P")
    axs[0].set_title("Piano (sigma, mu): la curva si piega verso sinistra al calare di rho")
    axs[1].set_xlabel(f"quota w in {n1}")
    axs[1].set_ylabel("volatilita' sigma_P")
    axs[1].set_title("sigma_P(w): parabola (in varianza) sempre convessa")
    for a in axs:
        a.yaxis.set_major_formatter(FuncFormatter(gr.percento))
        a.legend(fontsize=8)
    axs[0].xaxis.set_major_formatter(FuncFormatter(gr.percento))
    rep.figura(fig, FASE, "22_correlazioni", "Con rho = -1 esiste una combinazione a rischio nullo")
    w0 = P.gmv_due_titoli(s1, s2, -1.0)
    rep.testo(f"Con rho = -1 il rischio si annulla per w = s2 / (s1 + s2) = {w0:.3f}.")


def beneficio_diversificazione(ctx: Contesto, rep: gr.Report):
    i, j, m1, m2, s1, s2, rho, n1, n2 = _coppia(ctx)
    rep.titolo("2.3 Beneficio della diversificazione", 3)
    w = np.linspace(0, 1, ctx.cfg["fase2"]["griglia_pesi"])
    _, sig_p = P.due_titoli(w, m1, m2, s1, s2, rho)
    media = w * s1 + (1 - w) * s2              # caso rho = 1: nessun beneficio
    beneficio = media - sig_p
    k = beneficio.argmax()
    rep.testo(f"Beneficio massimo per w = {w[k]:.2f}: volatilita' {sig_p[k]:.2%} contro la media ponderata "
              f"{media[k]:.2%} (riduzione di {beneficio[k]:.2%} punti, {beneficio[k] / media[k]:.0%} del rischio).")

    # Beneficio per tutte le coppie dell'universo a pesi uguali (50/50).
    coppie = []
    for a in range(ctx.n):
        for b in range(a + 1, ctx.n):
            _, s50 = P.due_titoli(0.5, ctx.mu[a], ctx.mu[b], ctx.sigma[a], ctx.sigma[b], ctx.stime.rho[a, b])
            m50 = 0.5 * (ctx.sigma[a] + ctx.sigma[b])
            coppie.append((ctx.stime.rho[a, b], 1 - s50 / m50))
    coppie = np.array(coppie)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    axs[0].plot(w, media, color=gr.TENUE, ls="--", label="media ponderata delle volatilita' (rho = 1)")
    axs[0].plot(w, sig_p, color=gr.colore(0), label=f"volatilita' del portafoglio (rho = {rho:.2f})")
    axs[0].fill_between(w, sig_p, media, color=gr.colore(0), alpha=0.12, linewidth=0, label="beneficio")
    axs[0].set_xlabel(f"quota w in {n1}")
    axs[0].yaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[0].set_title(f"{n1} e {n2}")
    axs[0].legend(fontsize=8)
    axs[1].plot(coppie[:, 0], coppie[:, 1], "o", ms=7, color=gr.colore(2))
    rr = np.linspace(-1, 1, 200)
    axs[1].plot(rr, 1 - np.sqrt((1 + rr) / 2), color=gr.TENUE, ls=":", label="due titoli con uguale volatilita'")
    axs[1].set_xlabel("correlazione della coppia")
    axs[1].set_ylabel("riduzione del rischio (portafoglio 50/50)")
    axs[1].yaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[1].set_title("Tutte le coppie dell'universo: meno correlazione, piu' beneficio")
    axs[1].legend(fontsize=8)
    rep.figura(fig, FASE, "23_beneficio", "La diversificazione riduce il rischio solo se rho < 1, e tanto piu' quanto rho e' basso")


def esegui(ctx: Contesto, rep: gr.Report):
    rep.titolo("FASE 2 - Due titoli rischiosi e diversificazione")
    curva_coppia(ctx, rep)
    effetto_correlazione(ctx, rep)
    beneficio_diversificazione(ctx, rep)
