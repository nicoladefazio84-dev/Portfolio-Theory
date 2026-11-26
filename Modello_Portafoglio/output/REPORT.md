# Teoria del portafoglio con soli titoli rischiosi: risultati

## FASE 1 - Rendimenti, rischio e stima dei parametri


### 1.1 Esercizi numerici della dispensa risolti dal motore


| esercizio | grandezza | risultato |
|---|---|---|
| 1 | rendimenti mensili | 3.00%, -1.94%, 4.95%, 1.89%, -0.93%, 4.67% |
| 1 | media / volatilita' mensili | 1.940% / 2.861% |
| 1 | media / volatilita' annualizzate | 23.29% / 9.91% |
| 1 | rendimenti sempre positivi? | no |
| 3 | rho = -1: peso a rischio nullo | w = 0.6667, sigma = 0.0e+00 |
| 4 | w* con formula / su griglia | 0.89474 / 0.89474 |
| 4 | volatilita' e rendimento minimi | 9.787% / 8.632% |
| 5 | mu_P, sigma_P (w = 0,4 0,3 0,3) | 9.90% / 10.604% |
| 7 | pesi GMV | 0.7423, 0.1462, 0.1115 |
| 7 | mu / sigma GMV | 7.588% / 9.352% |
| 17 | A, B, C, D | 114.3360, 8.6763, 0.8744, 24.6922 |
| 17 | pesi w(mu0 = 10%) | 0.4052, 0.2707, 0.3241 |
| 17 | verifica w'mu e somma pesi | 10.00% / 1.0000 |
| 18 | sigma0 = 12%: rendimenti dei due rami | 4.094% (inefficiente) / 11.083% (efficiente) |
| 10 | Cov, Var(R_M), beta | 0.000543, 0.000400, 1.3571 |
| 10 | beta = rho s_i/s_M = pendenza OLS | 1.3571 = 1.3571 |


![Il portafoglio meno rischioso non coincide con il titolo meno rischioso](fase1/11_esercizio_due_titoli.png)
*Il portafoglio meno rischioso non coincide con il titolo meno rischioso*

### 1.2 Universo dei titoli rischiosi e statistiche dei singoli fondi

Rendimento atteso: base 'r120' convertita in media aritmetica (g + sigma^2/2); volatilita': 'morningstar'; periodi comuni per le correlazioni: 14.

| fondo | ISIN | categoria | rend. composto | mu (aritmetico) | sigma Morningstar | sigma dallo storico | TER |
|---|---|---|---|---|---|---|---|
| Az. USA | LU0933100637 | Azionari USA Large Cap Blend | 13.10% | 14.09% | 14.10% | 12.51% | 1.30% |
| Az. Euro | LU0178439310 | Azionari Area Euro Large Cap | 8.94% | 9.57% | 11.19% | 11.89% | 1.30% |
| Az. Emergenti | LU0293313671 | Azionari Paesi Emergenti | 8.19% | 9.20% | 14.20% | 13.21% | 3.00% |
| Az. Giappone | LU0348753244 | Azionari Altro | 11.00% | 12.08% | 14.70% | 10.65% | 2.55% |
| Materie prime | LU0542500375 | Materie Prime - Generiche | 4.23% | 5.65% | 16.83% | 14.68% | 1.55% |
| Obbl. Corporate | LU1145633407 | Obbligazionari Corporate EUR | 0.41% | 0.48% | 3.64% | 5.36% | 1.09% |
| Obbl. High Yield | LU0482909909 | Obbligazionari High Yield EUR | 2.19% | 2.26% | 3.64% | 4.53% | 1.35% |
| Obbl. Governativi | IT0000384062 | Obbligazionari Governativi Glo | -1.69% | -1.56% | 5.18% | 5.19% | n.d. |


![Storico dei prezzi e posizione dei singoli fondi nel piano rischio-rendimento](fase1/12_universo.png)
*Storico dei prezzi e posizione dei singoli fondi nel piano rischio-rendimento*

### 1.3 Covarianza e correlazione

Correlazione media 0.38; minima -0.03 (Materie prime - Obbl. Governativi); massima 0.80 (Obbl. Corporate - Obbl. High Yield).
Durata dei periodi usati (mesi): 0.2, 0.8, 2.0, 3.0, 1.1, 2.9, 2.0, 1.0, 23.0, 1.0, 23.0, 1.0, 59.0, 1.0

![Correlazioni stimate e confronto fra le due stime della volatilita'](fase1/13_correlazioni.png)
*Correlazioni stimate e confronto fra le due stime della volatilita'*

## FASE 2 - Due titoli rischiosi e diversificazione


### 2.1 Due titoli: Az. USA e Materie prime


|  | valore |
|---|---|
| mu Az. USA / Materie prime | 14.09% / 5.65% |
| sigma Az. USA / Materie prime | 14.10% / 16.83% |
| correlazione stimata | 0.246 |
| w* con formula (quota in Az. USA) | 0.6154 |
| w con minimo sulla griglia | 0.62 |
| volatilita' minima | 12.04% (titolo meno rischioso: 14.10%) |
| rendimento del portafoglio di minima varianza | 10.85% |


![Curva delle combinazioni della coppia e portafoglio di minima varianza](fase2/21_coppia.png)
*Curva delle combinazioni della coppia e portafoglio di minima varianza*

### 2.2 Effetto della correlazione


| rho | w* (vincolato in [0,1]) | volatilita' minima |
|---|---|---|
| 1 | 1.000 | 14.104% |
| 0.5 | 0.672 | 13.138% |
| 0 | 0.587 | 10.810% |
| -0.5 | 0.559 | 7.663% |
| -1 | 0.544 | 0.000% |


![Con rho = -1 esiste una combinazione a rischio nullo](fase2/22_correlazioni.png)
*Con rho = -1 esiste una combinazione a rischio nullo*
Con rho = -1 il rischio si annulla per w = s2 / (s1 + s2) = 0.544.

### 2.3 Beneficio della diversificazione

Beneficio massimo per w = 0.52: volatilita' 12.17% contro la media ponderata 15.41% (riduzione di 3.24% punti, 21% del rischio).

![La diversificazione riduce il rischio solo se rho < 1, e tanto piu' quanto rho e' basso](fase2/23_beneficio.png)
*La diversificazione riduce il rischio solo se rho < 1, e tanto piu' quanto rho e' basso*

## FASE 3 - Molti titoli rischiosi: regione ammissibile e frontiera efficiente


### 3.1 Portafogli casuali e regione ammissibile


![20.000 portafogli casuali: con le vendite allo scoperto la regione si allarga](fase3/31_regione_ammissibile.png)
*20.000 portafogli casuali: con le vendite allo scoperto la regione si allarga*
Long-only: rischio minimo fra i portafogli casuali 3.66%, GMV long-only 3.35%; senza vincoli GMV 2.54%.

### 3.2 Frontiera di Markowitz in forma chiusa e portafoglio GMV


|  | valore |
|---|---|
| A = 1' Sigma^-1 1 | 1,553.064 |
| B = 1' Sigma^-1 mu | 16.3262 |
| C = mu' Sigma^-1 mu | 2.1887 |
| D = AC - B^2 | 3,132.595 |
| mu_GMV = B/A | 1.051% |
| sigma_GMV = sqrt(1/A) | 2.537% |


### 3.3 Rendimento fissato e rischio fissato

mu0 = 6.47% (media dei rendimenti attesi); sigma0 = 3.81% (1,5 volte la volatilita' del GMV). A parita' di rischio sigma0 i rendimenti compatibili sono -2.98% e 5.08%: un investitore razionale sceglie il ramo efficiente.

|  | Az. USA | Az. Euro | Az. Emergenti | Az. Giappone | Materie prime | Obbl. Corporate | Obbl. High Yield | Obbl. Governativi | mu_P | sigma_P |
|---|---|---|---|---|---|---|---|---|---|---|
| GMV senza vincoli | 15.9% | -53.8% | -2.0% | 3.5% | 7.3% | -152.2% | 220.4% | 60.8% | 1.05% | 2.54% |
| GMV long-only | 0.0% | 0.0% | 0.0% | 0.0% | 4.5% | 34.3% | 52.2% | 9.0% | 1.45% | 3.35% |
| rendimento fissato 6.5% | 45.1% | -65.9% | -19.0% | 18.3% | 12.0% | -230.6% | 305.9% | 34.2% | 6.47% | 4.58% |
| rischio 3.8%, ramo efficiente | 37.6% | -62.8% | -14.6% | 14.5% | 10.8% | -210.5% | 283.9% | 41.0% | 5.08% | 3.81% |
| rischio 3.8%, ramo inefficiente | -5.9% | -44.7% | 10.6% | -7.5% | 3.9% | -93.9% | 156.9% | 80.6% | -2.98% | 3.81% |


![Frontiera in forma chiusa, frontiera long-only e problemi a vincolo fissato](fase3/32_frontiera.png)
*Frontiera in forma chiusa, frontiera long-only e problemi a vincolo fissato*

### 3.4 Frontiera long-only: composizione e contributi al rischio

Lungo il ramo efficiente long-only (da 1.45% a 14.09%) il numero di fondi con peso > 0,5% passa da 4 a 1: i vincoli w_i = 0 diventano attivi via via.

![Dal GMV al portafoglio di massimo rendimento i pesi si concentrano](fase3/33_composizione.png)
*Dal GMV al portafoglio di massimo rendimento i pesi si concentrano*

![Peso e contributo al rischio: i titoli volatili e correlati pesano piu' del loro peso](fase3/34_contributi_rischio.png)
*Peso e contributo al rischio: i titoli volatili e correlati pesano piu' del loro peso*
Peso / contributo alla varianza per fondo:

|  | GMV long-only | efficiente con mu = 7.9% | equiponderato |
|---|---|---|---|
| Az. USA | 0.0% / 0.0% | 29.3% / 50.7% | 12.5% / 19.1% |
| Az. Euro | 0.0% / 0.0% | 0.0% / 0.0% | 12.5% / 16.4% |
| Az. Emergenti | 0.0% / 0.0% | 0.0% / 0.0% | 12.5% / 21.7% |
| Az. Giappone | 0.0% / 0.0% | 20.2% / 30.1% | 12.5% / 17.5% |
| Materie prime | 4.5% / 4.5% | 5.1% / 3.8% | 12.5% / 15.5% |
| Obbl. Corporate | 34.3% / 34.3% | 0.0% / 0.0% | 12.5% / 2.9% |
| Obbl. High Yield | 52.2% / 52.2% | 45.4% / 15.5% | 12.5% / 3.9% |
| Obbl. Governativi | 9.0% / 9.0% | 0.0% / 0.0% | 12.5% / 3.0% |


### 3.5 Sensibilita' della frontiera alle correlazioni (+/- 0.2)


![Correlazioni piu' alte spostano la frontiera verso destra: meno diversificazione](fase3/35_sensibilita.png)
*Correlazioni piu' alte spostano la frontiera verso destra: meno diversificazione*

|  | sigma GMV long-only | mu GMV long-only | fondi nel GMV (> 0,5%) |
|---|---|---|---|
| correlazioni stimate | 3.35% | 1.45% | 4 |
| correlazioni +0.2 | 3.53% | 1.39% | 3 |
| correlazioni -0.2 | 2.79% | 1.66% | 5 |

Nota: il GMV senza vincoli ha pesi fra -152% e 220%. Con correlazioni elevate fra titoli simili la formula chiusa sfrutta piccole differenze stimate con errore: e' il motivo pratico per cui si impongono vincoli w_i >= 0.

## FASE 4 - Beta, rischio sistematico e rischio specifico


### 4.1 Beta rispetto al mercato (Mercato (Az. Globale))


| fondo | beta (rho s_i / s_M) | pendenza regressione | correlazione col mercato | rischio sistematico | rischio specifico | beta Morningstar* |
|---|---|---|---|---|---|---|
| Az. USA | 1.205 | 1.205 | 0.98 | 95% | 5% | 1.02 |
| Az. Euro | 0.730 | 0.730 | 0.75 | 56% | 44% | 0.96 |
| Az. Emergenti | 0.763 | 0.763 | 0.61 | 38% | 62% | 0.88 |
| Az. Giappone | 0.651 | 0.651 | 0.51 | 26% | 74% | 1.00 |
| Materie prime | 0.299 | 0.299 | 0.20 | 4% | 96% | n.d. |
| Obbl. Corporate | 0.133 | 0.133 | 0.42 | 17% | 83% | 0.97 |
| Obbl. High Yield | 0.156 | 0.156 | 0.49 | 24% | 76% | 0.99 |
| Obbl. Governativi | 0.117 | 0.117 | 0.26 | 7% | 93% | 1.04 |

Volatilita' del mercato sigma_M = 11.42%. *Il beta Morningstar e' calcolato rispetto all'indice della categoria di ciascun fondo: non e' confrontabile fra fondi di categorie diverse.

![Il beta e' la pendenza della retta di regressione del fondo sul mercato](fase4/41_regressione_beta.png)
*Il beta e' la pendenza della retta di regressione del fondo sul mercato*

### 4.2 Rischio sistematico e rischio specifico


![Var(R_i) = beta_i^2 sigma_M^2 + sigma_eps,i^2](fase4/42_scomposizione.png)
*Var(R_i) = beta_i^2 sigma_M^2 + sigma_eps,i^2*

### 4.3 Beta di portafoglio


|  | beta_P = somma w_i beta_i | sigma_P | quota sistematica (modello di mercato) |
|---|---|---|---|
| GMV long-only | 0.151 | 3.35% | 38% |
| equiponderato | 0.507 | 7.21% | 76% |
| efficiente long-only mu = 7.4% | 0.536 | 6.73% | 80% |
| solo Az. USA | 1.205 | 14.10% | 95% |


### 4.4 Diversificazione del rischio specifico (909 fondi 'Azionari')


| n | sigma (covarianza campionaria) | sigma (indice singolo) | quota specifica (indice singolo) |
|---|---|---|---|
| 1 | 13.99% | 13.99% | 55% |
| 2 | 12.51% | 12.29% | 40% |
| 3 | 12.02% | 11.55% | 31% |
| 5 | 11.65% | 11.01% | 22% |
| 8 | 11.17% | 10.51% | 16% |
| 10 | 11.14% | 10.37% | 13% |
| 15 | 10.91% | 10.09% | 10% |
| 20 | 10.82% | 9.94% | 8% |
| 30 | 10.74% | 9.82% | 5% |
| 40 | 10.69% | 9.75% | 4% |
| 50 | 10.66% | 9.73% | 3% |

Rischio specifico medio del singolo fondo sigma_eps = 12.58%; pavimento sistematico beta_medio * sigma_M = 9.57%. Con la covarianza campionaria il rischio si ferma piu' in alto: i residui dei fondi azionari sono correlati fra loro (fattori regionali e settoriali).

![Var(eps_P) = sigma_eps^2 / n tende a zero; beta_P^2 sigma_M^2 resta](fase4/43_diversificazione.png)
*Var(eps_P) = sigma_eps^2 / n tende a zero; beta_P^2 sigma_M^2 resta*

### 4.5 Frontiera con modello di mercato e con covarianza campionaria


![Il modello a un fattore ignora le correlazioni fra i residui](fase4/44_confronto_modelli.png)
*Il modello a un fattore ignora le correlazioni fra i residui*

|  | sigma GMV long-only | pesi GMV |
|---|---|---|
| covarianza campionaria | 3.35% | Materie prime 4%, Obbl. Corporate 34%, Obbl. High Yield 52%, Obbl. Governativi 9% |
| modello di mercato (indice singolo) | 2.62% | Materie prime 1%, Obbl. Corporate 41%, Obbl. High Yield 40%, Obbl. Governativi 19% |
