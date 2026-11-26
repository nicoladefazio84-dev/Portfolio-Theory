"""Esercizi della dispensa: il motore deve riprodurre i risultati calcolati a mano."""
import unittest

import numpy as np

from fasi.fase1_stime import risolvi_esercizi
from motore import configurazione as C
from motore import portafoglio as P


class TestEserciziDispensa(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.es = C.carica()["esercizi"]
        cls.r = risolvi_esercizi(cls.es)

    def test_es1_rendimenti_e_annualizzazione(self):
        atteso = np.array([3 / 100, -2 / 103, 5 / 101, 2 / 106, -1 / 108, 5 / 107])
        np.testing.assert_allclose(self.r["es1"]["rendimenti"], atteso)
        self.assertAlmostEqual(self.r["es1"]["media"], atteso.mean())
        self.assertAlmostEqual(self.r["es1"]["volatilita"], np.sqrt(((atteso - atteso.mean()) ** 2).sum() / 5))
        self.assertAlmostEqual(self.r["es1"]["media_annua"], 12 * atteso.mean())
        self.assertAlmostEqual(self.r["es1"]["volatilita_annua"], np.sqrt(12) * self.r["es1"]["volatilita"])
        self.assertFalse(self.r["es1"]["sempre_positivi"])

    def test_es2_esempio_rendimento(self):
        # Dispensa: mu1 = 8%, mu2 = 14%, w = 0,4 -> 11,6%
        mu, _ = P.due_titoli(0.4, 0.08, 0.14, 0.1, 0.2, 0.3)
        self.assertAlmostEqual(float(mu), 0.116)

    def test_es4_minima_varianza(self):
        # w* = (0,04 - 0,3*0,1*0,2) / (0,01 + 0,04 - 2*0,3*0,1*0,2) = 0,034 / 0,038
        self.assertAlmostEqual(self.r["es4"]["w_formula"], 0.034 / 0.038, places=12)
        self.assertAlmostEqual(self.r["es4"]["w_griglia"], 0.034 / 0.038, places=4)
        w = 0.034 / 0.038
        var = w**2 * 0.01 + (1 - w) ** 2 * 0.04 + 2 * w * (1 - w) * 0.3 * 0.1 * 0.2
        self.assertAlmostEqual(self.r["es4"]["sigma_min"], np.sqrt(var))

    def test_es3_rischio_nullo(self):
        self.assertAlmostEqual(self.r["es3"]["w_rischio_nullo"], 0.2 / 0.3)
        self.assertAlmostEqual(self.r["es3"]["sigma"], 0.0, places=12)

    def test_es5_tre_titoli(self):
        self.assertAlmostEqual(self.r["es5"]["mu"], 0.4 * 0.06 + 0.3 * 0.10 + 0.3 * 0.15)
        w, S = np.array(self.es["pesi_es5"]), np.array(self.es["sigma_tre"])
        somma = sum(w[i] * w[j] * S[i][j] for i in range(3) for j in range(3))
        self.assertAlmostEqual(self.r["es5"]["varianza"], somma)

    def test_es7_gmv(self):
        S = np.array(self.es["sigma_tre"])
        w = self.r["es7"]["pesi"]
        self.assertAlmostEqual(w.sum(), 1.0)
        # Condizione del primo ordine: Sigma w e' proporzionale al vettore di uni.
        g = S @ w
        np.testing.assert_allclose(g, np.full(3, g[0]))
        self.assertTrue(self.r["es7"]["tutti_positivi"])

    def test_es17_frontiera_analitica(self):
        e = self.r["es17"]
        self.assertAlmostEqual(e["D"], e["A"] * e["C"] - e["B"] ** 2)
        self.assertAlmostEqual(e["verifica_mu"], 0.10)
        self.assertAlmostEqual(e["verifica_somma"], 1.0)
        self.assertAlmostEqual(e["mu_gmv"], self.r["es7"]["mu"])
        self.assertAlmostEqual(e["sigma_gmv"], self.r["es7"]["sigma"])

    def test_es18_rischio_fissato(self):
        S = np.array(self.es["sigma_tre"])
        for chiave in ("pesi_inefficiente", "pesi_efficiente"):
            self.assertAlmostEqual(float(np.sqrt(P.varianza(self.r["es18"][chiave], S))), 0.12)
        self.assertGreater(self.r["es18"]["mu_efficiente"], self.r["es18"]["mu_inefficiente"])

    def test_es10_beta(self):
        e = self.r["es10"]
        self.assertAlmostEqual(e["beta"], e["cov"] / e["var_m"])
        self.assertAlmostEqual(e["beta"], e["beta_da_corr"])
        self.assertAlmostEqual(e["beta"], e["pendenza_ols"])


if __name__ == "__main__":
    unittest.main()
