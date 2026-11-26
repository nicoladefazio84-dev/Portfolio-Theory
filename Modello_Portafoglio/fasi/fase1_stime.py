"""FASE 1 - Rendimenti, rischio e stima dei parametri.

1.1 Esercizi numerici della dispensa risolti dal motore (verifica)
1.2 Universo dei fondi: rendimento atteso e volatilita' di ogni titolo rischioso
1.3 Covarianza e correlazione stimate dallo storico dei prezzi
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from motore import dati, grafici as gr, portafoglio as P
from motore.contesto import Contesto

FASE = "fase1"


# =============================================================================
#  1.1 ESERCIZI DELLA DISPENSA
# =============================================================================
def risolvi_esercizi(es: dict) -> dict:
    """Risultati degli esercizi numerici della dispensa che non richiedono il titolo certo."""
    out = {}
    # Esercizio 1: rendimenti, media, varianza, volatilita' mensili e annualizzate.
    r = P.rendimenti_da_prezzi(es["prezzi_es1"])
    s = P.statistiche(r)
    mu_a, sig_a = P.annualizza(s["media"], s["volatilita"], 12)
    out["es1"] = {"rendimenti": r, **s, "media_annua": mu_a, "volatilita_annua": sig_a, "sempre_positivi": bool((r > 0).all())}
    # Esercizi 2 e 4: due titoli, minima varianza con formula e su griglia.
    (m1, m2), (s1, s2), rho = es["mu_due"], es["sigma_due"], es["rho_due"]
    w = np.round(np.arange(0, 1.0001, 0.1), 10)
    mu_p, sig_p = P.due_titoli(w, m1, m2, s1, s2, rho)
    w_star = P.gmv_due_titoli(s1, s2, rho)
    griglia = np.linspace(0, 1, 100001)
    _, sig_g = P.due_titoli(griglia, m1, m2, s1, s2, rho)
    mu_star, sig_star = P.due_titoli(w_star, m1, m2, s1, s2, rho)
    out["es2"] = {"w": w, "mu": mu_p, "sigma": sig_p}
    out["es4"] = {"w_formula": w_star, "w_griglia": griglia[sig_g.argmin()], "sigma_min": float(sig_star), "mu_min": float(mu_star)}
    # Esercizio 3: rischio nullo con rho = -1.
    w_m1 = P.gmv_due_titoli(s1, s2, -1.0)
    out["es3"] = {"w_rischio_nullo": w_m1, "sigma": float(P.due_titoli(w_m1, m1, m2, s1, s2, -1.0)[1])}
    # Esercizio 5: tre titoli in forma matriciale.
    mu3, S3, w5 = np.array(es["mu_tre"]), np.array(es["sigma_tre"]), np.array(es["pesi_es5"])
    out["es5"] = {"mu": float(P.rendimento(w5, mu3)), "varianza": P.varianza(w5, S3), "sigma": float(P.volatilita(w5, S3)),
                  "somma_pesi": float(w5.sum())}
    # Esercizio 7 e 17: GMV, costanti A, B, C, D e portafoglio a rendimento fissato.
    k = P.costanti(mu3, S3)
    w_gmv = P.pesi_gmv(S3)
    w17 = P.pesi_rendimento_fissato(es["mu0_es17"], mu3, S3)
    out["es7"] = {"pesi": w_gmv, "mu": float(w_gmv @ mu3), "sigma": float(P.volatilita(w_gmv, S3)),
                  "tutti_positivi": bool((w_gmv > 0).all())}
    out["es17"] = {"A": k.A, "B": k.B, "C": k.C, "D": k.D, "mu_gmv": k.mu_gmv, "sigma_gmv": k.sigma_gmv, "pesi": w17,
                   "verifica_mu": float(w17 @ mu3), "verifica_somma": float(w17.sum())}
    # Esercizio 18: rischio fissato, due rami della frontiera.
    basso, alto = P.rendimenti_rischio_fissato(es["sigma0_es18"], k)
    out["es18"] = {"mu_inefficiente": basso, "mu_efficiente": alto,
                   "pesi_inefficiente": P.pesi_rendimento_fissato(basso, mu3, S3),
                   "pesi_efficiente": P.pesi_rendimento_fissato(alto, mu3, S3)}
    # Esercizio 10: beta come pendenza della regressione.
    ri, rm = np.array(es["titolo_es10"]), np.array(es["mercato_es10"])
    cov = float(np.cov(ri, rm, ddof=1)[0, 1])
    corr = float(np.corrcoef(ri, rm)[0, 1])
    b = P.beta(ri, rm)
    out["es10"] = {"cov": cov, "var_m": float(rm.var(ddof=1)), "beta": b, "corr": corr,
                   "beta_da_corr": corr * ri.std(ddof=1) / rm.std(ddof=1), "pendenza_ols": float(np.polyfit(rm, ri, 1)[0])}
    return out


def esercizi(ctx: Contesto, rep: gr.Report):
    rep.titolo("1.1 Esercizi numerici della dispensa risolti dal motore", 3)
    e = risolvi_esercizi(ctx.cfg["esercizi"])

    def pc(x, d=2):
        return f"{x:.{d}%}"

    righe = [
        ("1", "rendimenti mensili", ", ".join(pc(x) for x in e["es1"]["rendimenti"])),
        ("1", "media / volatilita' mensili", f"{pc(e['es1']['media'], 3)} / {pc(e['es1']['volatilita'], 3)}"),
        ("1", "media / volatilita' annualizzate", f"{pc(e['es1']['media_annua'])} / {pc(e['es1']['volatilita_annua'])}"),
        ("1", "rendimenti sempre positivi?", "no" if not e["es1"]["sempre_positivi"] else "si'"),
        ("3", "rho = -1: peso a rischio nullo", f"w = {e['es3']['w_rischio_nullo']:.4f}, sigma = {e['es3']['sigma']:.1e}"),
        ("4", "w* con formula / su griglia", f"{e['es4']['w_formula']:.5f} / {e['es4']['w_griglia']:.5f}"),
        ("4", "volatilita' e rendimento minimi", f"{pc(e['es4']['sigma_min'], 3)} / {pc(e['es4']['mu_min'], 3)}"),
        ("5", "mu_P, sigma_P (w = 0,4 0,3 0,3)", f"{pc(e['es5']['mu'])} / {pc(e['es5']['sigma'], 3)}"),
        ("7", "pesi GMV", ", ".join(f"{x:.4f}" for x in e["es7"]["pesi"])),
        ("7", "mu / sigma GMV", f"{pc(e['es7']['mu'], 3)} / {pc(e['es7']['sigma'], 3)}"),
        ("17", "A, B, C, D", ", ".join(f"{e['es17'][k]:.4f}" for k in "ABCD")),
        ("17", "pesi w(mu0 = 10%)", ", ".join(f"{x:.4f}" for x in e["es17"]["pesi"])),
        ("17", "verifica w'mu e somma pesi", f"{pc(e['es17']['verifica_mu'])} / {e['es17']['verifica_somma']:.4f}"),
        ("18", "sigma0 = 12%: rendimenti dei due rami", f"{pc(e['es18']['mu_inefficiente'], 3)} (inefficiente) / {pc(e['es18']['mu_efficiente'], 3)} (efficiente)"),
        ("10", "Cov, Var(R_M), beta", f"{e['es10']['cov']:.6f}, {e['es10']['var_m']:.6f}, {e['es10']['beta']:.4f}"),
        ("10", "beta = rho s_i/s_M = pendenza OLS", f"{e['es10']['beta_da_corr']:.4f} = {e['es10']['pendenza_ols']:.4f}"),
    ]
    rep.tabella(pd.DataFrame(righe, columns=["esercizio", "grandezza", "risultato"]).set_index("esercizio"))

    # Grafico dell'esercizio 2: punti nel piano (sigma, mu) per w = 0, 0,1, ..., 1.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(e["es2"]["sigma"], e["es2"]["mu"], color=gr.colore(0), marker="o", ms=6)
    for w, x, y in zip(e["es2"]["w"], e["es2"]["sigma"], e["es2"]["mu"]):
        ax.annotate(f"w={w:.1f}", (x, y), xytext=(5, -3), textcoords="offset points", fontsize=7, color=gr.INCHIOSTRO_2)
    ax.plot(e["es4"]["sigma_min"], e["es4"]["mu_min"], "D", ms=9, color=gr.colore(1), label="minima varianza (w*)")
    ax.xaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.yaxis.set_major_formatter(FuncFormatter(gr.percento))
    ax.set_xlabel("volatilita' sigma_P")
    ax.set_ylabel("rendimento atteso mu_P")
    ax.set_title("Esercizi 2 e 4: due titoli, quota w nel primo")
    ax.legend()
    rep.figura(fig, FASE, "11_esercizio_due_titoli", "Il portafoglio meno rischioso non coincide con il titolo meno rischioso")
    return e


# =============================================================================
#  1.2 UNIVERSO E STATISTICHE DEI SINGOLI FONDI
# =============================================================================
def universo(ctx: Contesto, rep: gr.Report):
    cfg, st = ctx.cfg, ctx.stime
    rep.titolo("1.2 Universo dei titoli rischiosi e statistiche dei singoli fondi", 3)
    u = ctx.universo
    base = cfg["stime"]["base_rendimento"]
    rep.testo(f"Rendimento atteso: base '{base}'"
              + (" convertita in media aritmetica (g + sigma^2/2)" if cfg["stime"]["converti_in_media_aritmetica"] else "")
              + f"; volatilita': '{cfg['stime']['fonte_volatilita']}'; periodi comuni per le correlazioni: {len(st.mesi)}.")
    tab = pd.DataFrame({
        "ISIN": u.index, "categoria": u["cat"].str[:30].to_numpy(),
        "rend. composto": [f"{x:.2%}" for x in st.mu_geometrico],
        "mu (aritmetico)": [f"{x:.2%}" for x in ctx.mu],
        "sigma Morningstar": [f"{x / 100:.2%}" for x in u["sd"]],
        "sigma dallo storico": [f"{x:.2%}" for x in st.sigma_serie],
        "TER": [f"{x:.2f}%" if pd.notna(x) else "n.d." for x in u["ter"]],
    }, index=pd.Index(ctx.etichette, name="fondo"))
    rep.tabella(tab)

    # --- Storico dei prezzi (base 100 alla prima data comune) --------------------
    Y, date = dati.matrice_prezzi(cfg, list(u.index))
    comuni = ~np.isnan(Y).any(axis=0)
    indice = 100 * np.exp(Y[:, comuni] - Y[:, comuni][:, [-1]])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for i, et in enumerate(ctx.etichette):
        axs[0].plot(date[comuni], indice[i], color=gr.colore(i), marker="o", ms=3, lw=1.5, label=et)
    axs[0].set_title("Prezzo dei fondi (base 100) alle date disponibili")
    axs[0].legend(fontsize=7, ncol=2)
    # --- Rischio e rendimento dei singoli titoli -----------------------------------
    for i, et in enumerate(ctx.etichette):
        axs[1].plot(ctx.sigma[i], ctx.mu[i], "o", ms=9, color=gr.colore(i))
        axs[1].annotate(et, (ctx.sigma[i], ctx.mu[i]), xytext=(6, -3), textcoords="offset points", fontsize=7)
    axs[1].xaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[1].yaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[1].set_xlabel("volatilita' annua")
    axs[1].set_ylabel("rendimento atteso annuo")
    axs[1].set_title("I titoli rischiosi nel piano (sigma, mu)")
    rep.figura(fig, FASE, "12_universo", "Storico dei prezzi e posizione dei singoli fondi nel piano rischio-rendimento")


# =============================================================================
#  1.3 COVARIANZE E CORRELAZIONI
# =============================================================================
def correlazioni(ctx: Contesto, rep: gr.Report):
    st = ctx.stime
    rep.titolo("1.3 Covarianza e correlazione", 3)
    rho = st.rho
    fuori = rho[np.triu_indices(ctx.n, 1)]
    i_min, j_min = [x[fuori.argmin()] for x in np.triu_indices(ctx.n, 1)]
    i_max, j_max = [x[fuori.argmax()] for x in np.triu_indices(ctx.n, 1)]
    rep.testo(f"Correlazione media {fuori.mean():.2f}; minima {fuori.min():.2f} ({ctx.etichette[i_min]} - "
              f"{ctx.etichette[j_min]}); massima {fuori.max():.2f} ({ctx.etichette[i_max]} - {ctx.etichette[j_max]}).")
    rep.testo("Durata dei periodi usati (mesi): " + ", ".join(f"{m:.1f}" for m in st.mesi))

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    im = axs[0].imshow(rho, cmap=gr.DIVERGENTE.reversed(), vmin=-1, vmax=1)
    axs[0].set_xticks(range(ctx.n), ctx.etichette, rotation=45, ha="right", fontsize=8)
    axs[0].set_yticks(range(ctx.n), ctx.etichette, fontsize=8)
    axs[0].grid(False)
    for i in range(ctx.n):
        for j in range(ctx.n):
            axs[0].text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(rho[i, j]) > 0.6 else gr.INCHIOSTRO)
    axs[0].set_title("Matrice di correlazione stimata")
    fig.colorbar(im, ax=axs[0], shrink=0.8)
    # Volatilita' Morningstar (36 mesi) contro volatilita' stimata dallo storico irregolare.
    lim = [0, max(ctx.universo["sd"].max() / 100, st.sigma_serie.max()) * 1.15]
    axs[1].plot(lim, lim, color=gr.ASSE, lw=1, ls="--", label="bisettrice")
    for i, et in enumerate(ctx.etichette):
        axs[1].plot(ctx.universo["sd"].iloc[i] / 100, st.sigma_serie[i], "o", ms=8, color=gr.colore(i))
        axs[1].annotate(et, (ctx.universo["sd"].iloc[i] / 100, st.sigma_serie[i]), xytext=(5, -3),
                        textcoords="offset points", fontsize=7)
    axs[1].xaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[1].yaxis.set_major_formatter(FuncFormatter(gr.percento))
    axs[1].set_xlabel("volatilita' Morningstar (3 anni)")
    axs[1].set_ylabel("volatilita' dallo storico 2016-2026")
    axs[1].set_title("Due stime della volatilita'")
    axs[1].legend()
    rep.figura(fig, FASE, "13_correlazioni", "Correlazioni stimate e confronto fra le due stime della volatilita'")


def esegui(ctx: Contesto, rep: gr.Report):
    rep.titolo("FASE 1 - Rendimenti, rischio e stima dei parametri")
    esercizi(ctx, rep)
    universo(ctx, rep)
    correlazioni(ctx, rep)
