"""Controllo dei parametri prima di qualsiasi calcolo: segnala TUTTI i problemi insieme."""
from __future__ import annotations

OPZIONI = {
    "stime.base_rendimento": {"r36", "r60", "r120", "serie"},
    "stime.fonte_volatilita": {"morningstar", "serie"},
    "stime.modello_covarianza": {"campionaria", "indice_singolo"},
    "fase4.categoria_universo_ampio": {"Azionari", "Obbligazionari", "Bilanciati", "Alternativi"},
}

POSITIVI = ["stime.periodi_per_anno", "frontiera.punti", "fase2.griglia_pesi", "fase3.n_portafogli_casuali",
            "fase4.estrazioni_per_dimensione"]


def _leggi(cfg, chiave):
    nodo = cfg
    for parte in chiave.split("."):
        if not isinstance(nodo, dict) or parte not in nodo:
            raise KeyError(chiave)
        nodo = nodo[parte]
    return nodo


def _numero(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def errori(cfg: dict) -> list[str]:
    e: list[str] = []

    def prendi(chiave):
        try:
            return _leggi(cfg, chiave)
        except KeyError:
            e.append(f"{chiave}: chiave mancante")
            return None

    # --- 1. Opzioni a scelta chiusa ---------------------------------------------
    for chiave, ammessi in OPZIONI.items():
        v = prendi(chiave)
        if v is not None and v not in ammessi:
            e.append(f"{chiave} = {v!r}: valori ammessi {sorted(ammessi)}")

    # --- 2. Conteggi positivi ----------------------------------------------------
    for chiave in POSITIVI:
        v = prendi(chiave)
        if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            e.append(f"{chiave} = {v!r}: deve essere un intero positivo")

    # --- 3. Universo -------------------------------------------------------------
    isin = prendi("universo.isin") or []
    if len(isin) < 3:
        e.append("universo.isin: servono almeno 3 fondi per la frontiera a molti titoli")
    if len(set(isin)) != len(isin):
        e.append("universo.isin: ISIN ripetuti")
    etichette = prendi("universo.etichette")
    if etichette and len(etichette) != len(isin):
        e.append("universo.etichette: una per ISIN, oppure lista vuota")
    coppia = prendi("fase2.coppia")
    if coppia is not None and (len(coppia) != 2 or coppia[0] == coppia[1]
                               or not all(isinstance(i, int) and 0 <= i < len(isin) for i in coppia)):
        e.append("fase2.coppia: due indici diversi dell'universo (da 0 a n-1)")
    rho = prendi("fase2.correlazioni_confronto") or []
    if not all(_numero(r) and -1.0 <= r <= 1.0 for r in rho):
        e.append("fase2.correlazioni_confronto: valori fra -1 e 1")

    # --- 4. Vincoli e valori numerici --------------------------------------------
    pmin, pmax = prendi("vincoli.peso_minimo"), prendi("vincoli.peso_massimo")
    if _numero(pmin) and _numero(pmax) and not pmin < 0 < 1 < pmax:
        e.append("vincoli: serve peso_minimo < 0 e peso_massimo > 1 per le vendite allo scoperto")
    for chiave in ("frontiera.rendimento_obiettivo", "frontiera.volatilita_obiettivo"):
        v = prendi(chiave)
        if v is not None and v != "auto" and not _numero(v):
            e.append(f"{chiave} = {v!r}: usare \"auto\" oppure un numero")
    vm = prendi("universo.volatilita_minima")
    if vm is not None and not (_numero(vm) and vm >= 0):
        e.append("universo.volatilita_minima deve essere >= 0")
    var_rho = prendi("fase3.variazione_correlazioni")
    if var_rho is not None and not (_numero(var_rho) and 0 <= var_rho < 1):
        e.append("fase3.variazione_correlazioni deve stare in [0, 1)")
    dims = prendi("fase4.dimensioni") or []
    if not dims or not all(isinstance(d, int) and d >= 1 for d in dims):
        e.append("fase4.dimensioni: interi >= 1")
    pr = cfg.get("presentazione", {})
    if _numero(pr.get("percentile_basso")) and _numero(pr.get("percentile_alto")):
        if not 0 < pr["percentile_basso"] < 0.5 < pr["percentile_alto"] < 1:
            e.append("presentazione: percentile_basso in (0, 0,5) e percentile_alto in (0,5, 1)")
    return e


def valida(cfg: dict) -> None:
    problemi = errori(cfg)
    if problemi:
        raise ValueError("Parametri non validi in parametri.toml:\n  - " + "\n  - ".join(problemi))
