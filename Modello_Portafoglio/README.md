# Teoria del portafoglio con soli titoli rischiosi

Modello in Python puro che applica la teoria di Markowitz (dispensa *"Teoria del portafoglio"* del
laboratorio) a fondi reali della gamma Allianz Bank. Ogni valore e' un parametro in `parametri.toml`;
rendimenti attesi, volatilita' e correlazioni sono **stimati dai dati** in `dati/`.

Ambito: soli titoli rischiosi. Il titolo privo di rischio, lo Sharpe ratio, il portafoglio tangente,
la CAL/CML e il CAPM non fanno parte del modello.

## Avvio rapido

```
pip install -r requirements.txt
python main.py                 # tutte le fasi (~10 secondi)
python main.py --veloce        # meno simulazioni
python main.py --fase 3        # una sola fase
python main.py --set stime.base_rendimento=r60 --set stime.modello_covarianza=indice_singolo
python -m unittest -v          # 31 test, ~10 secondi
```

I grafici finiscono in `output/fase1`..`output/fase4`, il riepilogo in `output/REPORT.md`.

## Dati

| file | contenuto |
|---|---|
| `dati/fondi_anagrafica.csv` | 2.353 fondi: categoria, rendimenti annualizzati a 1/3/5/10 anni, volatilita' a 3 anni, TER, alpha e beta Morningstar |
| `dati/fondi_prezzi.csv` | ln(prezzo / prezzo al 30/10/2026) a 15 date dal 2016 al 2026 |

Fonte: dataset Morningstar dei simulatori "confronto fondi" e "frontiera efficiente" di teamsalvador.it,
estratti con `python strumenti/estrai_dati.py "<cartella del sito>"`. Il modello legge solo i CSV.

> **I due CSV non sono nel repository**: i dati Morningstar sono soggetti a licenza e non possono
> essere ridistribuiti. Per eseguire il modello servono i dataset di partenza: si generano i CSV con
> `strumenti/estrai_dati.py` e si mettono in `dati/` (sono gia' esclusi da `.gitignore`).

## Come si stimano mu e Sigma

- **Rendimento atteso**: rendimento annualizzato passato (`r36`, `r60`, `r120` o `serie`), convertito in
  media aritmetica con `g + sigma^2/2` (la teoria usa E[R], Morningstar pubblica rendimenti composti).
- **Volatilita'**: deviazione standard Morningstar a 3 anni (36 rendimenti mensili) o stima dallo storico.
- **Correlazioni**: dallo storico dei prezzi, che ha periodi irregolari (da una settimana a cinque anni):
  si toglie a ogni periodo la deriva proporzionale alla durata e lo si divide per la radice della
  durata, poi si correlano gli shock (stesso metodo del simulatore "frontiera efficiente").
- **Sigma**: `D rho D` (campionaria) oppure modello di mercato `beta beta' sigma_M^2 + diag(sigma_eps^2)`.

## Fasi

| fase | contenuto | capitoli della dispensa |
|---|---|---|
| 1 | esercizi numerici della dispensa, universo, volatilita', correlazioni | prezzi e rendimenti, covarianza |
| 2 | due titoli, minima varianza, effetto della correlazione, beneficio della diversificazione | due attivita', diversificazione |
| 3 | portafogli casuali, frontiera in forma chiusa (A, B, C, D), GMV, rendimento e rischio fissati, frontiera long-only, contributi al rischio, sensibilita' | molte attivita', frontiera efficiente, vincoli sui pesi |
| 4 | beta come regressione, rischio sistematico e specifico, beta di portafoglio, diversificazione 1/n su 909 fondi | beta, rischio sistematico e specifico |

## Struttura

```
main.py                  avvio, riga di comando, report
parametri.toml           tutte le ipotesi e i dati degli esercizi
motore/
  portafoglio.py         matematica di Markowitz (formule della dispensa)
  stime.py               stima di mu, sigma, correlazioni, modello di mercato
  dati.py                lettura dei CSV e selezione dell'universo
  contesto.py            stime condivise fra le fasi
  validazione.py         controllo dei parametri prima dei calcoli
  configurazione.py      lettura e modifica dei parametri
  grafici.py             stile, palette, report
fasi/                    fase1_stime, fase2_due_titoli, fase3_frontiera, fase4_beta
tests/                   test automatici (unittest)
strumenti/estrai_dati.py estrazione dei dati dal sito (una tantum)
```

## Limiti

- Lo storico ha 14 periodi comuni di durata molto diversa: le correlazioni sono stime con errore
  non trascurabile (la fase 3.5 ne misura l'effetto spostandole di +/- 0,2).
- I rendimenti attesi sono rendimenti passati: la frontiera descrive il passato, non promette il futuro.
- La volatilita' Morningstar copre gli ultimi 3 anni, il rendimento la finestra scelta (fino a 10 anni).
- Il beta Morningstar e' rispetto all'indice della categoria; quello del modello rispetto a un unico
  proxy di mercato, quindi solo il secondo e' confrontabile fra fondi.
