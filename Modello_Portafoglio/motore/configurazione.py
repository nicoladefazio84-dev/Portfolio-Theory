"""Caricamento dei parametri (parametri.toml) e gestione delle modifiche.

Tutti i moduli ricevono un dizionario annidato `cfg`. Le analisi di sensibilita'
non modificano mai `cfg` in place: creano una copia con `con_modifiche`.
"""
from __future__ import annotations

import ast
import copy
import tomllib
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent


# --- 1. Lettura del file -----------------------------------------------------
# Si legge il TOML (libreria standard, nessuna dipendenza esterna) e si
# ricordano i percorsi relativi rispetto alla cartella del progetto.
def carica(percorso: str | Path | None = None) -> dict:
    percorso = Path(percorso) if percorso else RADICE / "parametri.toml"
    with open(percorso, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_radice"] = str(RADICE)
    return cfg


# --- 2. Accesso e modifica con chiavi puntate --------------------------------
# "gmdb.attiva" -> cfg["gmdb"]["attiva"]. Comodo per le sensibilita' e per la CLI.
def leggi(cfg: dict, chiave: str):
    nodo = cfg
    for parte in chiave.split("."):
        nodo = nodo[parte]
    return nodo


def imposta(cfg: dict, chiave: str, valore) -> None:
    parti = chiave.split(".")
    nodo = cfg
    for parte in parti[:-1]:
        if parte not in nodo:
            raise KeyError(f"Sezione inesistente nei parametri: '{chiave}'")
        nodo = nodo[parte]
    if parti[-1] not in nodo:
        raise KeyError(f"Parametro inesistente: '{chiave}'")
    nodo[parti[-1]] = valore


def con_modifiche(cfg: dict, modifiche: dict) -> dict:
    """Copia profonda di cfg con alcune chiavi sostituite (cfg originale intatto)."""
    nuovo = copy.deepcopy(cfg)
    for chiave, valore in modifiche.items():
        imposta(nuovo, chiave, valore)
    return nuovo


# --- 3. Interpretazione dei valori passati da riga di comando ----------------
# "--set cliente.eta=60" arriva come testo: lo si converte nel tipo giusto
# (numero, booleano, lista) e si lascia come stringa tutto il resto.
def interpreta_valore(testo: str):
    minuscolo = testo.strip().lower()
    if minuscolo in ("true", "vero", "si"):
        return True
    if minuscolo in ("false", "falso", "no"):
        return False
    try:
        return ast.literal_eval(testo)
    except (ValueError, SyntaxError):
        return testo


def applica_da_cli(cfg: dict, assegnazioni: list[str]) -> dict:
    modifiche = {}
    for a in assegnazioni or []:
        if "=" not in a:
            raise ValueError(f"Formato atteso chiave=valore, ricevuto: '{a}'")
        k, v = a.split("=", 1)
        modifiche[k.strip()] = interpreta_valore(v)
    return con_modifiche(cfg, modifiche)


def percorso(cfg: dict, relativo: str) -> Path:
    return Path(cfg["_radice"]) / relativo
