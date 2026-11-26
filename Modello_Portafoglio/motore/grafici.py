"""Stile grafico comune, salvataggio delle figure e raccolta del report.

Palette categoriale validata per daltonismo (ordine fisso, mai ciclato),
scala sequenziale a una tinta (blu) e divergente blu <-> rosso con punto medio grigio.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")      # nessuna finestra: i grafici vengono salvati su file
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .configurazione import percorso

# --- 1. Colori ---------------------------------------------------------------
SERIE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SUPERFICIE = "#fcfcfb"
INCHIOSTRO = "#0b0b0b"
INCHIOSTRO_2 = "#52514e"
TENUE = "#898781"
GRIGLIA = "#e1e0d9"
ASSE = "#c3c2b7"
CRITICO = "#d03b3b"
BLU = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQUENZIALE = LinearSegmentedColormap.from_list("seq_blu", BLU)
DIVERGENTE = LinearSegmentedColormap.from_list(
    "div_blu_rosso", ["#e34948", "#f0a3a0", "#f0efec", "#86b6ef", "#1c5cab"])


def colore(i: int) -> str:
    return SERIE[i % len(SERIE)]


def norma_divergente(valori):
    """Centro della scala divergente esattamente sullo zero (pareggio)."""
    v = np.nanmax(np.abs(valori))
    return TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)


# --- 2. Stile matplotlib -----------------------------------------------------
def applica_stile():
    plt.rcParams.update({
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
        "axes.edgecolor": ASSE, "axes.labelcolor": INCHIOSTRO_2, "axes.titlecolor": INCHIOSTRO,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRIGLIA, "grid.linewidth": 0.6,
        "xtick.color": TENUE, "ytick.color": TENUE, "text.color": INCHIOSTRO,
        "axes.prop_cycle": matplotlib.cycler(color=SERIE),
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 100,
        "figure.constrained_layout.use": True,   # niente sovrapposizioni fra titoli e pannelli
    })


def euro(x, _=None):
    segno = "-" if x < 0 else ""
    return f"{segno}€{abs(x):,.0f}".replace(",", ".")


def intero(x):
    """Intero con separatore delle migliaia all'italiana (1.000)."""
    return f"{x:,.0f}".replace(",", ".")


def percento(x, _=None):
    """Percentuale senza decimali se intera, altrimenti con uno (evita etichette ripetute)."""
    return f"{x:.0%}" if abs(round(x * 100) - x * 100) < 1e-9 else f"{x:.1%}"


def percentili(cfg: dict) -> tuple[float, float]:
    """Percentili basso e alto usati in bande e tabelle ([presentazione] in parametri.toml)."""
    p = cfg["presentazione"]
    return p["percentile_basso"], p["percentile_alto"]


def bande(cfg: dict) -> tuple:
    """Quantili per un ventaglio: banda esterna da parametri, interna 25-75%, mediana."""
    lo, hi = percentili(cfg)
    return (lo, 0.25, 0.5, 0.75, hi)


def fan_chart(ax, x, matrice, col, etichetta, quantili=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """Mediana + banda interna ed esterna di una matrice (scenari x tempo)."""
    q = np.quantile(matrice, quantili, axis=0)
    ax.fill_between(x, q[0], q[-1], color=col, alpha=0.12, linewidth=0,
                    label=f"{etichetta} {quantili[0]:.0%}-{quantili[-1]:.0%}")
    ax.fill_between(x, q[1], q[-2], color=col, alpha=0.25, linewidth=0,
                    label=f"{etichetta} {quantili[1]:.0%}-{quantili[-2]:.0%}")
    ax.plot(x, q[2], color=col, label=f"{etichetta} mediana")


# --- 3. Salvataggio e report -------------------------------------------------
class Report:
    """Raccoglie testi, tabelle e figure di tutte le fasi in output/REPORT.md."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cartella = percorso(cfg, cfg["simulazione"]["cartella_output"])
        self.cartella.mkdir(parents=True, exist_ok=True)
        self.righe: list[str] = []

    def titolo(self, testo, livello=2):
        self.righe += ["", "#" * livello + " " + testo, ""]
        print(f"\n{'=' * 78}\n{testo}\n{'=' * 78}" if livello <= 2 else f"\n--- {testo} ---")

    def testo(self, testo):
        self.righe.append(testo)
        print(testo)

    def tabella(self, df, formato="{:,.4g}"):
        import pandas as pd
        df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        testo_df = df.map(lambda v: formato.format(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v))
        intestazione = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
        separatore = "|" + "---|" * (len(df.columns) + 1)
        corpo = ["| " + " | ".join([str(i)] + list(r)) + " |" for i, r in zip(df.index, testo_df.values)]
        self.righe += ["", intestazione, separatore, *corpo, ""]
        print(df.to_string(float_format=lambda v: formato.format(v)))

    def figura(self, fig, fase: str, nome: str, didascalia: str = ""):
        cartella = self.cartella / fase
        cartella.mkdir(parents=True, exist_ok=True)
        file = cartella / f"{nome}.png"
        fig.savefig(file, dpi=self.cfg["simulazione"]["dpi"], bbox_inches="tight")
        if self.cfg["simulazione"]["mostra_grafici"]:
            plt.show()
        plt.close(fig)
        self.righe += ["", f"![{didascalia or nome}]({fase}/{nome}.png)", f"*{didascalia}*" if didascalia else ""]
        print(f"   [grafico] {file.relative_to(self.cartella.parent)}")
        return file

    def scrivi(self, nome="REPORT.md"):
        file = Path(self.cartella) / nome
        file.write_text("# Teoria del portafoglio con soli titoli rischiosi: risultati\n" + "\n".join(self.righe), encoding="utf-8")
        return file
