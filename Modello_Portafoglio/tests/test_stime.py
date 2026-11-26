"""Stimatori su periodi irregolari, selezione dell'universo, contesto e controllo dei parametri."""
import unittest

import numpy as np
import pandas as pd

from motore import configurazione as C
from motore import contesto, dati, stime, validazione


def _storico(rendimenti_mensili, volatilita, rho, seme=7, mesi=None):
    """Prezzi simulati alle date del dataset reale (stessi intervalli irregolari)."""
    _, date = dati.prezzi(C.carica())
    durate = -np.diff(date.values).astype("timedelta64[D]").astype(float) / stime.GIORNI_MESE
    g = np.random.default_rng(seme)
    L = np.linalg.cholesky(rho)
    k = len(rendimenti_mensili)
    variazioni = np.array([np.asarray(rendimenti_mensili) * d + np.sqrt(d) * (L @ g.standard_normal(k))
                           * np.asarray(volatilita) for d in durate]).T
    Y = np.concatenate([np.zeros((k, 1)), -np.cumsum(variazioni, axis=1)], axis=1)
    return Y, date


class TestStimatori(unittest.TestCase):
    def test_deriva_costante_da_shock_nulli(self):
        Y, date = _storico([0.01, 0.005], [0.0, 0.0], np.eye(2))
        z, mesi = stime.shock_normalizzati(Y, date)
        np.testing.assert_allclose(z, 0.0, atol=1e-12)
        self.assertEqual(z.shape[1], len(date) - 1)

    def test_correlazione_valida(self):
        Y, date = _storico([0.0] * 3, [0.04, 0.03, 0.05], np.array([[1, .6, .2], [.6, 1, .1], [.2, .1, 1]]))
        z, _ = stime.shock_normalizzati(Y, date)
        r = stime.correlazioni(z)
        np.testing.assert_allclose(np.diag(r), 1.0)
        np.testing.assert_allclose(r, r.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(r).min(), -1e-10)

    def test_titoli_identici_correlazione_uno(self):
        Y, date = _storico([0.01], [0.04], np.eye(1))
        z, _ = stime.shock_normalizzati(np.vstack([Y, 2 * Y]), date)
        self.assertAlmostEqual(stime.correlazioni(z)[0, 1], 1.0)

    def test_volatilita_in_media_corretta(self):
        # Su molte simulazioni la volatilita' stimata dai periodi irregolari torna quella vera.
        stimate = [stime.volatilita_serie(stime.shock_normalizzati(*_storico([0.0], [0.04], np.eye(1), seme=s))[0], 12)[0]
                   for s in range(400)]
        self.assertAlmostEqual(np.sqrt(np.mean(np.square(stimate))), 0.04 * np.sqrt(12), delta=0.01)

    def test_modello_mercato_riproduce_le_varianze(self):
        g = np.random.default_rng(8)
        z = g.normal(size=(4, 14))
        sigma = np.array([0.1, 0.15, 0.05, 0.2])
        mm = stime.modello_mercato(z, sigma, z[0] + 0.1 * g.normal(size=14), 0.12)
        np.testing.assert_allclose(np.diag(mm.Sigma), sigma**2)
        np.testing.assert_allclose(mm.beta, mm.rho_m * sigma / 0.12)


class TestDatiEContesto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = C.carica()
        cls.ctx = contesto.costruisci(cls.cfg)

    def test_universo_e_stime(self):
        self.assertEqual(self.ctx.n, len(self.cfg["universo"]["isin"]))
        self.assertGreater(np.linalg.eigvalsh(self.ctx.Sigma).min(), 0)
        np.testing.assert_allclose(self.ctx.sigma, self.ctx.universo["sd"].to_numpy() / 100)
        # Conversione in media aritmetica: mu = g + sigma^2 / 2
        np.testing.assert_allclose(self.ctx.mu, self.ctx.stime.mu_geometrico + 0.5 * self.ctx.sigma**2)

    def test_isin_inesistente(self):
        with self.assertRaises(ValueError):
            dati.seleziona(C.con_modifiche(self.cfg, {"universo.isin": ["XX0000000000"] * 3, "universo.etichette": []}))

    def test_fondo_privo_di_rischio_escluso(self):
        an = dati.anagrafica(self.cfg)
        monetario = an[(an["sd"] < 0.5) & an["r120"].notna()].index[0]
        isin = self.cfg["universo"]["isin"][:3] + [monetario]
        with self.assertRaises(ValueError):
            dati.seleziona(C.con_modifiche(self.cfg, {"universo.isin": isin, "universo.etichette": []}))

    def test_indice_singolo_alternativo(self):
        ctx = contesto.costruisci(C.con_modifiche(self.cfg, {"stime.modello_covarianza": "indice_singolo"}))
        np.testing.assert_allclose(ctx.Sigma, ctx.mercato.Sigma)


class TestValidazione(unittest.TestCase):
    def setUp(self):
        self.cfg = C.carica()

    def test_default_valido(self):
        self.assertEqual(validazione.errori(self.cfg), [])

    def test_errori_raccolti(self):
        cattivo = C.con_modifiche(self.cfg, {"stime.base_rendimento": "r999", "fase2.coppia": [0, 0],
                                             "universo.isin": ["A", "B"], "universo.etichette": []})
        e = validazione.errori(cattivo)
        self.assertTrue(any("base_rendimento" in x for x in e))
        self.assertTrue(any("coppia" in x for x in e))
        self.assertTrue(any("almeno 3" in x for x in e))


if __name__ == "__main__":
    unittest.main()
