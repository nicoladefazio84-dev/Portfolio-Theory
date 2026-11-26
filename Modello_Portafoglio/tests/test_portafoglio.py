"""Proprieta' matematiche del motore: frontiera, GMV, vincoli, contributi al rischio, beta."""
import unittest

import numpy as np

from motore import portafoglio as P


def _caso(n=5, seme=1):
    """Universo casuale ma ben condizionato: covarianza da fattori + rumore."""
    g = np.random.default_rng(seme)
    F = g.normal(size=(n, 2)) * 0.1
    Sigma = F @ F.T + np.diag(g.uniform(0.005, 0.02, n))
    mu = g.uniform(0.0, 0.12, n)
    return mu, Sigma


class TestFrontiera(unittest.TestCase):
    def setUp(self):
        self.mu, self.S = _caso()
        self.k = P.costanti(self.mu, self.S)

    def test_costanti_e_gmv(self):
        self.assertGreater(self.k.D, 0)
        w = P.pesi_gmv(self.S)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertAlmostEqual(float(w @ self.mu), self.k.mu_gmv)
        self.assertAlmostEqual(float(P.volatilita(w, self.S)), self.k.sigma_gmv)

    def test_gmv_e_davvero_il_minimo(self):
        w_gmv = P.pesi_gmv(self.S)
        W = P.portafogli_casuali(20000, len(self.mu), np.random.default_rng(2), True, -2, 3)
        self.assertTrue(np.all(P.varianza(W, self.S) >= P.varianza(w_gmv, self.S) - 1e-12))

    def test_rendimento_fissato(self):
        for mu0 in (self.k.mu_gmv, 0.05, 0.2):
            w = P.pesi_rendimento_fissato(mu0, self.mu, self.S)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertAlmostEqual(float(w @ self.mu), mu0)
            self.assertAlmostEqual(P.varianza(w, self.S), float(P.varianza_frontiera(mu0, self.k)))

    def test_rischio_fissato_due_rami(self):
        s0 = 1.4 * self.k.sigma_gmv
        basso, alto = P.rendimenti_rischio_fissato(s0, self.k)
        self.assertAlmostEqual((basso + alto) / 2, self.k.mu_gmv)    # rami simmetrici rispetto al GMV
        for m in (basso, alto):
            self.assertAlmostEqual(float(np.sqrt(P.varianza_frontiera(m, self.k))), s0)
        with self.assertRaises(ValueError):
            P.rendimenti_rischio_fissato(0.5 * self.k.sigma_gmv, self.k)

    def test_frontiera_long_only(self):
        obiettivi = np.linspace(self.mu.min(), self.mu.max(), 15)
        pesi, sig = P.frontiera_long_only(self.mu, self.S, obiettivi)
        self.assertTrue(np.all(pesi >= 0))
        np.testing.assert_allclose(pesi.sum(axis=1), 1.0)
        np.testing.assert_allclose(pesi @ self.mu, obiettivi, atol=1e-7)
        # Con un vincolo in piu' il rischio non puo' diminuire rispetto alla frontiera libera.
        libera = np.sqrt(P.varianza_frontiera(obiettivi, self.k))
        self.assertTrue(np.all(sig >= libera - 1e-7))
        # Nessun portafoglio long-only casuale sta a sinistra della frontiera long-only.
        W = P.portafogli_casuali(20000, len(self.mu), np.random.default_rng(3))
        frontiera = np.interp(W @ self.mu, obiettivi, sig)
        self.assertTrue(np.all(P.volatilita(W, self.S) >= frontiera - 1e-3))

    def test_gmv_long_only(self):
        w = P.gmv_long_only(self.S)
        self.assertTrue(np.all(w >= -1e-10))
        self.assertGreaterEqual(P.varianza(w, self.S), P.varianza(P.pesi_gmv(self.S), self.S) - 1e-12)


class TestPortafogliCasuali(unittest.TestCase):
    def test_vincoli_rispettati(self):
        g = np.random.default_rng(4)
        lo = P.portafogli_casuali(5000, 6, g)
        np.testing.assert_allclose(lo.sum(axis=1), 1.0)
        self.assertTrue(np.all(lo >= 0))
        sc = P.portafogli_casuali(5000, 6, g, True, -1.0, 2.0)
        np.testing.assert_allclose(sc.sum(axis=1), 1.0)
        self.assertTrue(np.all((sc >= -1.0) & (sc <= 2.0)))
        self.assertTrue((sc < 0).any())


class TestRischioEBeta(unittest.TestCase):
    def test_contributi_sommano_a_uno_e_al_gmv_valgono_il_peso(self):
        mu, S = _caso()
        w = np.random.default_rng(5).dirichlet(np.ones(len(mu)))
        self.assertAlmostEqual(P.contributi_rischio(w, S).sum(), 1.0)
        # Al GMV il contributo marginale e' uguale per tutti: contributo = peso.
        w_gmv = P.pesi_gmv(S)
        np.testing.assert_allclose(P.contributi_rischio(w_gmv, S), w_gmv)

    def test_scomposizione_rischio(self):
        sist, spec = P.scomposizione_rischio(np.array([0.8, 1.2]), np.array([0.15, 0.2]), 0.12)
        np.testing.assert_allclose(sist + spec, [0.15**2, 0.2**2])

    def test_beta_di_portafoglio_lineare(self):
        g = np.random.default_rng(6)
        m = g.normal(0, 0.04, 200)
        R = np.column_stack([1.3 * m + g.normal(0, 0.02, 200), 0.5 * m + g.normal(0, 0.03, 200)])
        w = np.array([0.6, 0.4])
        b = np.array([P.beta(R[:, i], m) for i in range(2)])
        self.assertAlmostEqual(P.beta(R @ w, m), float(w @ b))


if __name__ == "__main__":
    unittest.main()
