"""Esecuzione completa delle quattro fasi con poche simulazioni."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from motore import configurazione as C
from motore import contesto, grafici
from fasi import fase1_stime, fase2_due_titoli, fase3_frontiera, fase4_beta

RIDOTTO = {"fase3.n_portafogli_casuali": 500, "fase4.estrazioni_per_dimensione": 50, "frontiera.punti": 15,
           "fase4.dimensioni": [1, 5, 20]}


class TestEsecuzioneCompleta(unittest.TestCase):
    def test_quattro_fasi(self):
        with tempfile.TemporaryDirectory() as cartella:
            cfg = C.con_modifiche(C.carica(), {**RIDOTTO, "simulazione.cartella_output": cartella})
            grafici.applica_stile()
            rep = grafici.Report(cfg)
            ctx = contesto.costruisci(cfg)
            with contextlib.redirect_stdout(io.StringIO()):
                for fase in (fase1_stime, fase2_due_titoli, fase3_frontiera, fase4_beta):
                    fase.esegui(ctx, rep)
            self.assertTrue(rep.scrivi().exists())
            for nome in ("fase1", "fase2", "fase3", "fase4"):
                self.assertTrue(any((Path(cartella) / nome).glob("*.png")), nome)


if __name__ == "__main__":
    unittest.main()
