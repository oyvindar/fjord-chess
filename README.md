# Fjord ♟

**En sjakkmotor utviklet fra en materialmodell i NumPy til et residualnettverk med 96 137 trenbare parametere, taktisk søk og UCI.**

[Spill i Colab](Fjord_Spill.ipynb) · [Installasjon](docs/BRUK.md) · [Motor](fjord.py) · [Trening](tren.py) · [Turnering](turnering.py) · [Partier](resultater/)

## Hvorfor taper hvit dronningen?

![Hvit kan slå bonden på g7 med dronningen, men løperen på f8 dekker feltet.](docs/dronningfellen.svg)

Etter `8. Qxg7` gir nettverket hvit **+0,7696**. Svart har svaret `8...Bxg7`. Ett halvtrekk senere er vurderingen **−0,4779**. I begge tilfellene er fortegnet sett fra hvit. Nettverket har de samme vektene gjennom hele forsøket.

Hvor mye må vi regne for å oppdage feilen? Kjør [eksempel.py](eksempel.py) med standardvektene. Dybde er antall ordinære halvtrekk fra roten. Q1 tillater i tillegg ett frivillig taktisk trekk og svar på sjakk.

| Søk | Valgt trekk | Verdi ved roten | Nettverkskall |
|---|---|---:|---:|
| Dybde 1 | Qxg7 | +0,7696 | 43 |
| Dybde 1 med Q1 | Qxa7 | +0,5601 | 46 |
| Dybde 2 | Be3 | +0,6201 | 157 |
| Dybde 3 | Ng4 | +0,6962 | 1 444 |

Tre ekstra kall var nok til å unngå fellen i dette eksemplet. Verdiene i tabellen gjelder trekket hver metode valgte. De måler forventet evaluering under ulike søkeregler og kan ikke leses som vinnersannsynligheter.

## Kjør prosjektet

**Uten lokal installasjon.** Last ned [Fjord_Spill.ipynb](Fjord_Spill.ipynb), åpne den i Google Colab og kjør alle cellene. Modellvektene er innebygd. Skriv `e2e4` i feltet over brettet. Velg reservefeltet i del 4 hvis kontrollene mangler.

**Lokalt.** Fra repoets rot med Python 3.12 i et virtuelt miljø kan du kjøre følgende. Se [Windows og Linux](docs/BRUK.md) for oppsett.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python eksempel.py
python spill.py --tid 1
```

| Jeg vil … | Kommando |
|---|---|
| prøve NumPy-utledningene | `python grunnlag.py` |
| starte UCI-prosessen | `python fjord.py` |
| teste treningsløkken | `python tren.py --prove` |
| trene begge modeller | `python tren.py --epoker 8` |
| spille seks åpningspar | `python turnering.py --par 6 --dybde 1` |
| gi begge 250 ms per trekk | `python turnering.py --par 12 --tid 0.25` |
| analysere lagrede resultater | `python statistikk.py resultater/dybde1/partier.csv` |

## Leseguide

1. [Stillinger og informasjon](#stillinger-og-informasjon)
2. [Fra materiale til regresjon](#fra-materiale-til-regresjon)
3. [Derivasjon og trening](#derivasjon-og-trening)
4. [Konvolusjon og residualnett](#konvolusjon-og-residualnett)
5. [Data og validering](#data-og-validering)
6. [Negamax og beskjæring](#negamax-og-beskjæring)
7. [Gjenbruk og taktisk søk](#gjenbruk-og-taktisk-søk)
8. [Tidsstyring og optimering](#tidsstyring-og-optimering)
9. [Turnering og statistikk](#turnering-og-statistikk)
10. [Kodekart og begrensninger](#kodekart-og-begrensninger)

## Stillinger og informasjon

En stilling $s$ omfatter brikker, trekkrett og regeltilstand. Vi bruker $N$ eksempler som rader, $d$ egenskaper og kolonnevektorer for prediksjoner. I søk betyr $d$ gjenværende dybde. Et halvtrekk er ett trekk av én spiller.

### Fra fem differanser til 18 kanaler

Materialvektoren $m(s)$ teller hvite minus svarte bønder, springere, løpere, tårn og dronninger. En enkel modell er

$$
M(s)=m(s)^\top w,\qquad w=(1,3,3,5,9)^\top.
$$

En ekstra hvit dronning gir $+9$. Kongene håndteres gjennom reglene. Skal vi oppdage en gaffel eller binding, trenger vi også plasseringene.

| Kanal i `board_to_tensor` | Betydning | Koding |
|---|---|---|
| 0–5 | Hvite brikker, i rekkefølgen P N B R Q K | 1 på brikkens felt |
| 6–11 | Svarte brikker i samme rekkefølge | 1 på brikkens felt |
| 12 | Hvit i trekket | 64 like biter |
| 13–16 | Kort og lang rokaderett, hvit så svart | 64 like biter per rett |
| 17 | En passant-målfelt | Høyst én ener |

For brikketype $t\in\{1,\ldots,6\}$ og hvitindikator $u$ er kanalen $t-1+6(1-u)$. Med nullbaserte koordinater er raden $7-\mathrm{rank}$ og kolonnen $\mathrm{file}$. Etter `e4` flyttes en ener i kanal 0 fra $(6,4)$ til $(4,4)$. Kanal 12 nullstilles, og e3 markeres i kanal 17 selv om svart ikke kan slå en passant.

For én tensor $X$ er $\sum_{c=0}^{11}X_{cij}\leq1$ på hvert felt. Summen over brikkekanalene er 32 i startstillingen. De øvrige kanalene skal holdes utenfor brikketellingen.

```python
assert np.all(X[:12].sum(axis=0) <= 1)
m = (X[:5].astype(float) - X[6:11]).sum(axis=(1, 2))
```

Konverter før subtraksjon for å unngå at negative differanser slår rundt i `uint8`. En batch med 256 brett har form $(256,18,8,8)$ og krever 1,125 MiB som `float32`. Utflating bevarer batchaksen og gir 1 152 tall per brett, mot 768 med bare brikkekanaler.

### Hva kan aldri læres fra materiale alene?

Anta at to stillinger har samme materialvektor og fasit $+1$ og $-1$ med lik sannsynlighet. En deterministisk modell må gi samme svar $a$ på begge. Derfor blir

$$
\tfrac12(a-1)^2+\tfrac12(a+1)^2=a^2+1\geq1.
$$

Dette er et eksempel på Bayes-risiko. Skriv $Z=\phi(S)$ og $\mu(Z)=\mathbb E[Y\mid Z]$. Utvid kvadratet rundt $\mu$. Kryssleddet forsvinner fordi den betingede forventningen til residualen er null.

$$
\mathbb E[(Y-f(Z))^2]=\mathbb E[\operatorname{Var}(Y\mid Z)]+\mathbb E[(\mu(Z)-f(Z))^2].
$$

Materialet $M_0=m(S)$ er en funksjon av hele tensoren $X$. Loven om total varians gir da

$$
R^*(M_0)-R^*(X)=\mathbb E[\operatorname{Var}(\mathbb E[Y\mid X]\mid M_0)]\geq0.
$$

Ulikheten er streng hvis den indre betingede forventningen varierer med positiv sannsynlighet innen en materialgruppe. Mer informasjon kan senke optimal risiko. Med endelig treningsmengde kan en større modell likevel generalisere dårligere. Gruppevis MSE beregnet med samme data til tilpasning og evaluering er optimistisk, særlig når mange grupper bare har ett eksempel.

## Fra materiale til regresjon

I [grunnlag.py](grunnlag.py) lager vi syntetiske materialdifferanser og prøver å finne tilbake til kjente vekter. Her er $X$ designmatrisen. Vi bruker skala $c=10$ i øvelsen.

$$
Z=Xw+b,\qquad A=\tanh(Z/c),\qquad L=\frac1N\lVert A-Y\rVert_2^2.
$$

Positiv $b$ flytter vurderingen i hvits favør. I et datasett med parene $(x,y)$ og $(-x,-y)$ kansellerer bidragene til biasgradienten ved $b=0$. Den deriverte er størst ved null og nærmer seg null i metning.

$$
G_Z=\frac{2}{Nc}(A-Y)\odot(1-A^2),\qquad
\nabla_w L=X^\top G_Z,\qquad \partial_b L=\mathbf1^\top G_Z.
$$

Gradient descent tar steget $\theta\gets\theta-\eta\nabla L$. Med $x=2$, $y=1$, $w=0.1$, $b=0$, $c=1$ og $\eta=0.1$ blir $A\approx0.1974$, de to gradientene omtrent $-3.0855$ og $-1.5427$, og tapet faller fra omtrent 0,6442 til 0,0629 etter ett steg.

### Når finnes det en lukket løsning?

Anta $Y=\tanh((Xw^*+\varepsilon)/c)$ og kjent skala. For komponenter i $(-1,1)$ får vi $r=c\operatorname{arctanh}(Y)=Xw^*+\varepsilon$. Ved full kolonnerang er Gram-matrisen positiv definit og

$$
\widehat w=(X^\top X)^{-1}X^\top r
=w^*+(X^\top X)^{-1}X^\top\varepsilon.
$$

Når $\mathbb E[\varepsilon\mid X]=0$ og $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2I$, følger det ved linearitet og regelen $\operatorname{Cov}(Au)=A\operatorname{Cov}(u)A^\top$ at

$$
\mathbb E[\widehat w\mid X]=w^*,\qquad
\operatorname{Cov}(\widehat w\mid X)=\sigma^2(X^\top X)^{-1}.
$$

Bruk `np.linalg.lstsq` til selve beregningen. Nær $\pm1$ forsterker inversen avrundingsfeil med faktoren $c/(1-Y^2)$. Ekte partiutfall på endepunktene har ingen endelig invers. MSE på $Y$ og på $r$ gir ulike vektinger av feil. Generelt er $\mathbb E[\tanh U]\ne\tanh(\mathbb E[U])$, men symmetri om null gir likhet også ved positiv varians.

## Derivasjon og trening

### Et skjult lag fra bunnen av

Med $d$ innganger, $h$ skjulte nevroner og $k$ utganger er antallet parametere $dh+h+hk+k$. Øvelsen med $(d,h,k)=(5,8,1)$ har 57 parametere. Uten skjult aktivering kan vi slå lagene sammen til $W=W_1W_2$ og $b=b_1W_2+b_2$.

$$
Z_1=XW_1+b_1,\quad H=\tanh Z_1,\quad Z_2=HW_2+b_2,\quad A=\tanh(Z_2/c).
$$

For $L=\lVert A-Y\rVert_F^2/N$ gir kjerneregelen, med $G_i=\partial L/\partial Z_i$,

$$
\begin{aligned}
G_2&=\tfrac{2}{Nc}(A-Y)\odot(1-A^2), &
\nabla_{W_2}L&=H^\top G_2,\\
G_1&=(G_2W_2^\top)\odot(1-H^2), &
\nabla_{W_1}L&=X^\top G_1.
\end{aligned}
$$

Biasgradientene er summene over batchaksen $\mathbf1^\top G_i$. `mean` over alle $Nk$ komponenter krever en ekstra faktor $1/k$. Vi regner ut alle gradienter før vi oppdaterer vektene. Hvis alle vekter og bias starter på null, er både $H$ og $G_1$ null. Utgangsbias kan fremdeles endres. Tilfeldige vekter bryter symmetrien.

I matriseform følger regelen fra $R=XW-Y$ og $dL=2\operatorname{tr}(R^\top X\,dW)/N$. Koeffisienten i Frobenius-indreproduktet er $2X^\top R/N$.

### Numerisk kontroll og automatisk derivasjon

Sentral differanse for parameter $j$ er

$$
D_j(h)=\frac{L(\theta+he_j)-L(\theta-he_j)}{2h}.
$$

Taylor-leddene av første orden i feilen kansellerer. En modell for totalfeilen er $C_1h^2+C_2\epsilon/h$. Ved å derivere får vi $h^*=(C_2\epsilon/(2C_1))^{1/3}$, omtrent $4.81\cdot10^{-6}$ for enhetskonstanter i dobbel presisjon. Kontroller med $\lVert g-D\rVert_F/(\lVert g\rVert_F+\lVert D\rVert_F+10^{-12})$. Unngå knekkpunkter i ReLU under testen.

For $P$ parametere trenger vi $2P$ fremoverpasseringer. Bakoverpropagering bruker én fremover- og én bakoverpassering. Arbeidet per passering avhenger fortsatt av modellstørrelsen.

For $F(x,y)=(x^2+y,xy,\sin x)$ og $v=(1,2,3)$ returnerer `backward(v)` produktet $J_F^\top v=\nabla(v^\top F)$. Ved $(1,2)$ får vi $(6+3\cos1,3)$. Gradientene akkumuleres, så treningsløkken nullstiller dem før neste oppdatering.

Andreordenseksemplet $f=x^4+x^2y^2+y^4$ gir

$$
H_f=\begin{pmatrix}12x^2+2y^2&4xy\\4xy&2x^2+12y^2\end{pmatrix},
\quad\det H_f=24x^4+132x^2y^2+24y^4.
$$

Begge diagonalene og determinanten er ikke-negative. Dermed er funksjonen konveks. Dette argumentet gjelder eksemplet og gir ingen tilsvarende garanti for tapet i hele sjakknettet.

### Mini-batcher og lik vekt per parti

For en fast parameterverdi, la $g_i=\nabla\ell_i$ og $\Sigma=N^{-1}\sum_i(g_i-\bar g)(g_i-\bar g)^\top$. En uniform batch med $B$ uavhengige trekk har forventning $\bar g$ og kovarians $\Sigma/B$. Uten tilbakelegging har ulike trekk krysskovarians $-\Sigma/(N-1)$. Summerer vi de $B$ diagonalleddene og $B(B-1)$ kryssleddene, får vi

$$
\operatorname{Cov}(\widehat g_B)=\frac{N-B}{N-1}\frac{\Sigma}{B}.
$$

Ved $B=N$ forsvinner variasjonen. Formelen gjelder et fast sett gradienter. Når vektene endres etter hver batch i en stokket epoke, er de neste gradientene avhengige av tidligere oppdateringer.

For å la hvert parti telle likt kan hver stilling få vekt $\alpha_i=1/n_{g(i)}$, der $n_g$ er antall beholdte stillinger i partiet. Med $S=\sum_i\alpha_i$ og uniforme trekk med tilbakelegging er

$$
L=\frac1S\sum_i\alpha_i\ell_i,\qquad
\widehat g=\frac{N}{BS}\sum_{j=1}^B\alpha_{I_j}g_{I_j}.
$$

Forventningen til ett summand er $S\nabla L/N$. Normaliserer vi i stedet med vektsummen i den enkelte batchen, kan vi få skjevhet. Med $B=1$, vekter $(1,3)$ og gradienter $(0,4)$ blir forventningen 2, mens riktig gradient er 3. De tidlige forsøkene studerer vekting. [tren.py](tren.py) bruker vanlig MSE per valgt stilling.

### Dropout, normalisering og AdamW

For uavhengige masker $M_j\sim\mathrm{Bernoulli}(1-p)$ er $\tilde x_j=M_jx_j/(1-p)$. Da er $\mathbb E[\tilde x_j]=x_j$ og variansen $px_j^2/(1-p)$. Bias–varians-identiteten gir i lineær regresjon

$$
\mathbb E L_\mathrm{drop}=\frac{\lVert Y-Xw\rVert^2}{N}
+\frac{p}{1-p}\sum_j w_j^2\left(\frac1N\sum_i x_{ij}^2\right).
$$

Når alle andreordensmomentene er 1, får vi ridge-straff med koeffisient $p/(1-p)$ under denne tapskonvensjonen. Ikke-lineære mellomlag bryter den enkle utledningen.

Batchnormalisering regner kanalvis $\gamma(x-\mu)/\sqrt{v+\epsilon}+\beta$. Under trening estimeres momentene fra batchen. I `eval()` bruker modellen lagrede momenter og slår av dropout.

AdamW vedlikeholder $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ og $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Del på henholdsvis $1-\beta_1^t$ og $1-\beta_2^t$ for å korrigere for nullstart. Oppdateringen med frikoblet vektforfall er

$$
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
$$

## Konvolusjon og residualnett

### Hvordan oppdage en springergaffel?

Et filter med $C$ inngangskanaler beregner krysskorrelasjon. La $s$ være steglengden og $p$ nullutfyllingen. Sett inn null utenfor brettet.

$$
Z_{fij}=b_f+\sum_{c,m,n}K_{fcmn}X_{c,si+m-p,sj+n-p}.
$$

Antall radposisjoner er $\lfloor(H+2p-k_h)/s\rfloor+1$. Tilsvarende gjelder bredden. Et $3\times3$-filter uten utfylling gir $6\times6$ på et sjakkbrett. Med $p=1$ og $s=1$ beholdes alle åtte radene. Et $1\times1$-filter er en delt affin transformasjon $Wx_{ij}+b$ av kanalene på hvert felt.

ReLU er $\max(0,z)$ med derivert 1 for positive og 0 for negative argumenter. I null bruker vi subgradient 0. To eksempler viser hva ett filter kan gjøre.

- Et vertikalt filter $(1,1)^\top$ med bias $-1$ på bondekanalen finner to direkte tilstøtende bønder av samme farge.
- Et $5\times5$-filter har tre enere. Hvit springer i sentrum, svart konge to rader opp og én til venstre, svart dronning to opp og én til høyre. Bias $-2$ og ReLU gir 1 bare når alle tre er til stede. [grunnlag.py](grunnlag.py) tester e4, d6 og f6. Andre orienteringer krever flere mønstre.

### Fra lineær operator til bakoverpassering

Uten bias er $T_K$ lineær i inngangen. Med bias er den affin. På en $3\times3$-inngang gir filteret med rader $(a,b)$ og $(c,d)$ følgende matrise etter radvis utflating.

$$
M_K=\begin{pmatrix}
a&b&0&c&d&0&0&0&0\\
0&a&b&0&c&d&0&0&0\\
0&0&0&a&b&0&c&d&0\\
0&0&0&0&a&b&0&c&d
\end{pmatrix}.
$$

Her er 20 strukturelle nuller og fire delte vekter. Hvis $G=\nabla_Z L$ og vi bytter indekser til $r=i+m$, $q=j+n$ i $\langle T_KX,G\rangle_F$, får vi for enhetssteg uten padding

$$
\begin{aligned}
(\nabla_X L)_{crq}&=(T_K^*G)_{crq}=\sum_{f,m,n}K_{fcmn}G_{f,r-m,q-n},\\
(\nabla_K L)_{fcmn}&=\sum_{i,j}G_{fij}X_{c,i+m,j+n},\qquad
(\nabla_b L)_f=\sum_{i,j}G_{fij}.
\end{aligned}
$$

Her er $G$ null utenfor sitt område. Delte vekter mottar gradientbidrag fra alle posisjoner og, ved batchtrening, alle eksemplene.

### Modellen som spiller

Ti ledd med lokal derivert 0,2 og enhetsvekt gir $0.2^{10}=1.024\cdot10^{-7}$. En residualkobling $y=x+F(x)$ har jakobimatrise $I+J_F$, slik at gradienten har en direkte vei gjennom summen. Fjord har ReLU inne i blokken og ingen ny aktivering rett etter summen.

| Del | Utdata per stilling | Trenbare parametere |
|---|---|---:|
| Konvolusjon 18 → 32 og batchnormalisering | 32 × 8 × 8 | 5 248 |
| Fire blokker med to konvolusjoner og to normaliseringer hver | 32 × 8 × 8 | 74 240 |
| 1 × 1 fra 32 til 4 med normalisering | 4 × 8 × 8 | 136 |
| Utflating og lineært lag | 64 | 16 448 |
| Dropout 0,3 og utgangslag | 1 | 65 |
| **Sum** | | **96 137** |

En konvolusjon uten bias har $C_\mathrm{out}C_\mathrm{in}k_hk_w$ vekter. Batchnormalisering tilfører to trenbare tall per kanal. De ni $3\times3$-lagene gir et teoretisk reseptivt felt med side $1+9(3-1)=19$, avgrenset av brettet. Utflatingen beholder informasjon om feltenes identitet.

$$
V_\theta(s)=\tanh\left(\frac{M(s)}{7.5646}+f_\theta(X_s)\right).
$$

Det siste lineære laget starter med vekter og bias lik null. Dermed gir den første fremoverpasseringen materialmodellen. Under trening lærer nettverket en korreksjon før tanh. Brikkeverdiene er faste. Se [hybridforsøket](notebooks/Sjakk_29_Hybrid.ipynb) og [residualforsøket](notebooks/Sjakk_31_ResNet.ipynb).

## Data og validering

Råpartiene kommer fra [Lichess, januar 2013](https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst). [Oppgave 32](notebooks/Sjakk_32_Stockfish.ipynb) trekker stillinger, evaluerer fra hvits perspektiv og lagrer motorresultatene. [Oppsett](resultater/oppsett.json) og [treningshistorikk](resultater/historikk.csv) følger med.

- **Partiutfall** er $Y\in\{-1,0,1\}$ for svart seier, remis og hvit seier. Forventningen er $P(\text{hvit vinner})-P(\text{svart vinner})$.
- **Lærersignal** kommer fra Stockfish 16 med budsjett 5 000 søkenoder per stilling. For sentibondeverdien $u$ brukes $\tanh(u/400)$. Matt kodes med fortegnet til mattverdien. Skalaen 400 her er uavhengig av Elo-modellen.
- **Inndeling** gjøres etter parti. Med tilfeldig deling av halvtrekk kan naboer med samme resultat lekke mellom gruppene. Arkivet har 80 000 treningsstillinger og 10 000 valideringsstillinger. Valideringssettet er ikke et urørt sluttsett.

Begge målene trenes med samme initialisering og batchrekkefølge, læringsrate 0,001, AdamW-forfall 0,0001 og normalt batchstørrelse 256. Tabellen viser siste av åtte epoker.

| Treningsmål | MSE mot Stockfish | MSE mot partiutfall |
|---|---:|---:|
| Partiutfall | 0,18197 | 0,79418 |
| Stockfish | 0,13796 | 0,78110 |

Sammenlign modellene innen én kolonne. Ved åttende epoke er feilen mot læreren omtrent 24,2 % lavere med Stockfish-trening. Lavere valideringsfeil sier ikke alene hvor mange partier motoren vil vinne.

### Paret bootstrap

La $D_g$ være forskjellen i gjennomsnittlig kvadratfeil mellom modell A og B i parti $g$. Trekk $G$ hele partier med tilbakelegging og beregn $\bar D^*$ for hver repetisjon. Kvantilene 2,5 og 97,5 prosent gir et persentilintervall. En positiv differanse favoriserer B.

$$
P(g\text{ utelatt})=(1-1/G)^G\to e^{-1},\qquad
\operatorname{Var}^*(\bar D^*)=\frac1{G^2}\sum_g(D_g-\bar D)^2.
$$

Omtrent 63,2 % av partiene er unike per bootstraputvalg ved stor $G$. Standardfeilen avtar som $1/\sqrt G$ under uavhengighet og endelig varians. Ti ganger mindre usikkerhet krever da omtrent hundre ganger så mange partier.

## Negamax og beskjæring

### Fra hvits perspektiv til spilleren i trekket

La $c(s)=1$ for hvit i trekket og $-1$ for svart. Minimax $V_d$ maksimerer for hvit og minimerer for svart. Definer $N_d=c(s)V_d$. For et lovlig trekk $a$ skriver vi $s'=T(s,a)$. Siden $c(s')=-c(s)$ og $-\min x=\max(-x)$, gir induksjon i dybden

$$
N_0(s)=c(s)V_\theta(s),\qquad
N_d(s)=\max_{a\in A(s)}[-N_{d-1}(T(s,a))].
$$

Negasjonen gjelder verdien av hvert kandidatvalg. Bare et optimalt trekk oppnår foreldrenodens verdi. Terminaltesten kommer før dybdetesten. Remis gir 0 og matt for spilleren i trekket gir $-2$, utenfor intervallet til nettverket. Alle sikre mattseire får samme score.

### Hvorfor er et kutt trygt?

I en MAX-node kan flere alternativer bare øke maksimum. Så snart en kandidat når $\beta$, har en MIN-forfader et minst like godt alternativ. I en MIN-node gjelder det omvendte for $\alpha$. Et barn i Negamax får vinduet $(-\beta,-\alpha)$ fordi multiplikasjon med $-1$ snur rekkefølgen.

I håndeksemplet er hver rad en MIN-node med to MAX-barn. Roten tar maksimum av radverdiene.

| Node | Bladpar | Eksakt verdi | Hva søket vet ved rekkefølge A, B, C |
|---|---|---:|---|
| A | (3,5), (6,9) | 5 | Etter 6 trenger vi ikke lese 9 |
| B | (1,2), (0,−1) | 0 | Etter første par er verdien høyst 2 |
| C | (7,4), (8,6) | 7 | Etter 8 trenger vi ikke lese 6 |

Rotverdien er 7. Vi undersøker 8 av 12 blader. Rekkefølgen C, A, B krever 7. Sortering prioriterer forvandlinger, slag og sjakk. Den har en egen kostnad, og kan gi flere besøk i enkelte stillinger.

### Hvor mange blader kreves?

For et komplett tre med perfekt rekkefølge lar vi $P_d,C_d,A_d$ telle blader i henholdsvis hovedvariant, kuttnode og node der alle barn må undersøkes. Start med 1 ved dybde null. Da er

$$
P_d=P_{d-1}+(b-1)C_{d-1},\qquad C_d=A_{d-1},\qquad A_d=bC_{d-1}.
$$

Altså er $C_d=b^{\lfloor d/2\rfloor}$. Ved å summere partalls- og oddetallsleddene får vi

$$
P_d=b^{\lceil d/2\rceil}+b^{\lfloor d/2\rfloor}-1.
$$

Ved $b=35,d=8$ blir dette 3 001 249 mot 2 251 875 390 625 blader for fullt søk. Dette er et idealisert regnestykke. I verste fall er kostnaden fortsatt av orden $b^d$.

## Gjenbruk og taktisk søk

### Hvilken verdi kan lagres?

Trekkrekkefølgene `Nf3 Nf6 g3` og `g3 Nf6 Nf3` gir samme nettverksinput, men forskjellige halvtrekkstellere. Et nettverk i evalueringsmodus kan gjenbruke den statiske vurderingen etter terminaltesten. Verdien av et deltre kan også avhenge av dybde, gjentakelser og avstand til automatisk remis.

[Oppgave 36](notebooks/Sjakk_36_Transposisjoner.ipynb) viser begge teknikkene. `tt_sok` bruker en konservativ nøkkel med FEN, trekkspor siden siste nullstilling av halvtrekkstelleren og gjenværende dybde. Opprett en ny tabell ved bytte av rot eller modell. For vinduet $(\alpha_0,\beta_0)$ etter oppslag og før trekkløkken gjelder følgende ved returnert verdi $v$.

| Tilfelle | Garanti | Bruk ved neste søk |
|---|---|---|
| $v\leq\alpha_0$ | UPPER, $N_d\leq v$ | $\beta\gets\min(\beta,v)$ |
| $v\geq\beta_0$ | LOWER, $N_d\geq v$ | $\alpha\gets\max(\alpha,v)$ |
| Ellers | EXACT, $N_d=v$ | Returner direkte |

Hvis $\alpha\geq\beta$ etter innsnevring, kan vi kutte. B i eksemplet over viser hva som kan gå galt ved å lagre 2 som eksakt når den virkelige verdien er 0.

En million rå tensorer krever 1 152 MB som `uint8`, 144 MB bitpakket eller 8 MB for bare 64-bits fingeravtrykk. Det siste krever håndtering av mulige kollisjoner. Tallene utelater verdier og tabelloverhead.

### Amdahls lov

Dersom andelen $p$ av tiden går til nettverket og vi sparer andelen $h$ av disse kallene uten oppslagskostnad, blir $T_{\rm ny}/T=(1-p)+(1-h)p=1-ph$. Akselerasjonen er $1/(1-ph)$. Ved $p=0.95$ og $h=0.5$ er den omtrent 1,90 ganger, med øvre grense 20 når $h$ går mot 1.

### Når skal søket stoppe?

Horisontproblemet oppstår når en evaluering tas midt i en taktisk sekvens. La $E=c(s)V_\theta(s)$ og $C(s)$ være slag og forvandlinger. I rolige, ikke-terminale noder setter vi $Q_0=E$. For $k>0$ bruker vi

$$
Q_k(s)=\max\left(\{E(s)\}\cup\{-Q_{k-1}(T(s,a)):a\in C(s)\}\right).
$$

Stand pat betyr at den statiske vurderingen er et alternativ til å utvide søket. Den velger ikke et bestemt rolig trekk. Vi får $Q_k\ge E$ i denne modellen, og $E\ge\beta$ tillater kutt. Ved trekktvang kan alle virkelige trekk forverre stillingen.

Er spilleren i sjakk, undersøker `qs` alle lovlige svar uten å bruke et frivillig taktisk steg. Da faller stand pat bort. Terminaltesten er alltid først. En sikkerhetsgrense på 64 rekursive steg avbryter svært lange sekvenser. `q=None` slår av utvidelsen, mens `q=0` fortsatt behandler sjakksvar.

Uten beskjæring og tvungne svar er antall statiske vurderinger ved hoveddybde $d$, taktisk forgrening $c>1$ og budsjett $q$ lik

$$
b^d\sum_{j=0}^q c^j=b^d\frac{c^{q+1}-1}{c-1}.
$$

Med $b=35,c=4,d=q=3$ får vi 3 644 375 vurderinger inkludert stoppunktene og 2 744 000 blader på største dybde. Ordinær dybde 6 ville gitt 1 838 265 625 blader.

### Hvorfor kan dypere utvidelse gi lavere verdi?

I den forenklede rekursjonen uten sjakk definerer vi $\mathcal T f$ ved å sette $f$ inn for $Q_{k-1}$. Negasjonen gir $f\leq g\Rightarrow\mathcal T f\geq\mathcal T g$. Dermed bevarer $\mathcal T^2$ ordningen. Fra $Q_0\leq Q_2\leq Q_1$ følger

$$
Q_0\leq Q_2\leq Q_4\leq\cdots\leq Q_5\leq Q_3\leq Q_1.
$$

En kjede med ett slag og ett gjenslag og statiske verdier $(0,-1,-1)$ gir rotverdiene $(0,1,0)$. På et endelig asyklisk tre møtes følgene når hele treet er dekket. Siden differansen mellom to maksima er begrenset av den største komponentvise differansen, er $\lVert\mathcal Tf-\mathcal Tg\rVert_\infty\leq\lVert f-g\rVert_\infty$. Dette alene gir ingen streng kontraksjon eller generell fikspunktgaranti.

## Tidsstyring og optimering

### Iterativ fordypning

Vi søker dybde 1, 2, 3 og videre. Bare fullførte runder får erstatte valgt trekk. Før første fullførte runde finnes et lovlig reservetrekk. Ved tidsavbrudd kaster vi `TidenUte`. Hvert `finally` trekker tilbake sitt eget trekk. Å returnere 0 ved avbrudd ville innført en falsk remisvurdering.

For et komplett tre er merkostnaden ved å gjenta grunnere søk gitt av

$$
\frac{\sum_{k=1}^d b^k}{b^d}=\frac{b}{b-1}(1-b^{-d})\longrightarrow\frac b{b-1}.
$$

Ekstrakostnaden er asymptotisk $1/(b-1)$, altså 2,94 % for $b=35$ og 100 % for $b=2$. Tidligere beste trekk kan gi tidligere kutt, men også dårligere sortering. I dronningfellen krevde direkte dybde 3 uten Q 1 444 kall, iterativt søk 1 644 og iterativt søk med forrige beste rottrekk først 1 666.

Med $N_d\approx Cb_{\rm eff}^d$ estimerer vi veksten med $N_d/N_{d-1}$. Målingene 43, 157 og 1 444 gir geometrisk gjennomsnitt $\sqrt{1444/43}=5.795$ og anslag 8 368 ved dybde 4. Vi målte 9 796. Effektiv forgrening varierer mellom dybder og stillinger.

### Hvor sannsynlig er det at neste runde blir ferdig?

Som regneøvelse modellerer vi $T_k=Cb^k\exp(\varepsilon_k)$ med uavhengig normalstøy med varians $\sigma^2$ på log-skala. Da er $y_k=\log T_k=x_k^\top\beta+\varepsilon_k$ med $x_k=(1,k)^\top$ og $\beta=(\log C,\log b)^\top$. Samme minste kvadraters estimator som tidligere gjelder.

$$
\mathbb E[T_*]=e^{x_*^\top\beta+\sigma^2/2},\qquad
P(T_*\le R)=\Phi\left(\frac{\log R-x_*^\top\beta}{\sigma}\right).
$$

Med kjente parametere krever 95 % sannsynlighet $R\geq\exp(x_*^\top\beta+1.645\sigma)$. Med $n>2$ observasjoner, fast design og estimert residualstandardavvik $s$ er en ensidig 95 % prediksjonsgrense

$$
U=\exp\left(x_*^\top\widehat\beta+t_{0.95,n-2}s\sqrt{1+x_*^\top(X^\top X)^{-1}x_*}\right).
$$

Faktoren 1 under roten tar med neste observasjons egen støy. Få dybder, avhengighet og tidsavbrutte runder kan gjøre modellen upålitelig. Fjord bruker i dag en direkte tidsfrist.

### Klokke med tilleggstid

Med gjenværende tid $T_k$, anslått $n$ egne trekk og tillegg $I$ bruker vi ideelt $t_k=T_k/n+\lambda I$. Etter trekket har vi

$$
T_{k+1}=(1-1/n)T_k+(1-\lambda)I,\qquad
T_k=T^*+(T_0-T^*)(1-1/n)^k,\quad T^*=n(1-\lambda)I.
$$

Med $T_0=180,n=30,I=2,\lambda=0.7$ er første budsjett 7,4 sekunder og fikspunktet 18 sekunder. For fast $n>1$ avtar avviket geometrisk. UCI-koden legger inn en sikkerhetsmargin og begrenser tenketiden til det som er igjen før tillegget mottas.

### Hvordan kunne motoren prioritere vanskelige trekk?

Anta kjente positive vekter $a_i$ og et budsjett $T>0$. Maksimer $\sum_i a_i\log(1+t_i)$ under $\sum_i t_i\le T$ og $t_i\ge0$. Hessianen har diagonalelementer $-a_i/(1+t_i)^2$ og null ellers. Streng konkavitet gir et entydig optimum.

$$
\mathcal L=\sum_i a_i\log(1+t_i)-\lambda(\sum_i t_i-T)+\sum_i\mu_i t_i.
$$

KKT krever $a_i/(1+t_i)-\lambda+\mu_i=0$, ikke-negative multiplikatorer, gjennomførbarhet og komplementær slakkhet $\mu_i t_i=0$, $\lambda(\sum_i t_i-T)=0$. Hele budsjettet brukes fordi nytten øker.

$$
t_i^*=\max(0,a_i/\lambda-1),\qquad \sum_i t_i^*=T.
$$

For $(1,2,5,10)$ og 60 sekunder er $\lambda=18/64$ og tidene $(23,55,151,311)/9$ sekunder. Hyppige skifter i beste trekk kan være en kandidat for $a_i$. Denne strategien er ikke aktiv i motoren.

## Turnering og statistikk

### Hva endret Q1?

Begge motorer bruker samme nettverk. Vi bytter farger i hver åpning. Q1 utvider taktiske sekvenser, mens basisvarianten stopper etter ordinær dybde. Turneringskoden kaller motorfunksjonene direkte. Ved 180 spilte halvtrekk etter åpningen settes resultatet til remis. Ingen av de 16 partiene nådde grensen.

| Oppsett | Q1 seier / remis / tap | Tid per trekk uten Q | Tid per trekk Q1 | Data |
|---|---:|---:|---:|---|
| Dybde 1, seks åpningspar | 12 / 0 / 0 | 13,57 ms | 42,61 ms | [CSV](resultater/dybde1/partier.csv) · [PGN](resultater/dybde1/fjord.pgn) |
| 250 ms, to åpningspar | 4 / 0 / 0 | 250,71 ms | 250,62 ms | [CSV](resultater/tid_250ms/partier.csv) · [PGN](resultater/tid_250ms/fjord.pgn) |

Ved fast dybde brukte Q1 omtrent 3,14 ganger så lang tid. Ved lik tid nådde basisvarianten i gjennomsnitt hoveddybde 2,07 og Q1 nådde 1,50. Q1 vant likevel alle fire. Se [dybdelogg](resultater/tid_250ms/trekk.csv). Antall kall inkluderer bare fullførte runder ved tidsstyring. Veggklokken inkluderer også arbeid som ble avbrutt.

**Tolkning.** Dette er små, håndplukkede åpningsutvalg. Begge tidsforsøkets åpninger inngår også i dybdeforsøket. Å slå sammen resultatene som 16 uavhengige observasjoner ville skjult både avhengigheten og forskjellen på tidsvilkår. Prosjektet har foreløpig ingen kalibrering mot en ekstern ratingliste.

### Fra poengandel til Elo

La $W,D,L$ telle seire, remiser og tap for Q1. Poengandelen er $\hat p=(W+D/2)/(W+D+L)$. Sett $\Delta=R_{\rm Q1}-R_{\rm basis}$ og $\gamma=\ln(10)/400$. Den logistiske Elo-modellen gir

$$
p=\frac1{1+10^{-\Delta/400}}=\frac1{1+e^{-\gamma\Delta}},
\quad\frac{p}{1-p}=10^{\Delta/400},
\quad\Delta=400\log_{10}\frac{p}{1-p}.
$$

Bytte av fortegn gir $p(-\Delta)=1-p(\Delta)$. For $p=0.5,0.6,0.75,0.9,0.99$ blir forskjellene omtrent 0, 70, 191, 382 og 798 Elo. Ved 0 eller 1 finnes ingen endelig invers. Full score i utvalget gir derfor ingen endelig estimert styrkeforskjell med denne formelen.

### Maksimum likelihood og Fisher-informasjon

For å utlede en enkel usikkerhetsmodell antar vi nå uavhengige partier uten remis. Da er $Y_i\sim\mathrm{Bernoulli}(p)$, $W=\sum_iY_i$ og $N=W+L$. Likelihood er proporsjonal med $p^W(1-p)^{N-W}$. Siden $p'=\gamma p(1-p)$ finner vi

$$
\begin{aligned}
\ell&=W\log p+(N-W)\log(1-p),\\
\ell'&=\gamma(W-Np),\\
\ell''&=-N\gamma^2p(1-p).
\end{aligned}
$$

For $0<W<N$ har log-likelihood et unikt maksimum ved $\hat p=W/N$. Når $W=N$ er den strengt voksende for alle endelige $\Delta$. Fisher-informasjonen er $\mathcal I=-\mathbb E\ell''=N\gamma^2p(1-p)$. Cramér–Rao gir $\operatorname{Var}(\widehat\Delta)\ge1/\mathcal I$ for regulære forventningsrette estimatorer. Den asymptotiske standardfeilen til maksimum likelihood-estimatoren i det indre er

$$
\mathrm{SE}\approx\frac1{\gamma\sqrt{Np(1-p)}}.
$$

For en tilnærmet feilmargin på 50 Elo ved 95 % konfidens trenger vi $N\geq(1.96/(50\gamma))^2/[p(1-p)]$. Informasjonen per parti er størst ved $p=0.5$. Dette motiverer å velge jevnsterke motstandere. Normaltilnærmingen kan være dårlig nær endepunktene.

### Hvor mye evidens gir seks åpningspar?

Under en nullhypotese med uavhengige avgjorte par og like sannsynlige retninger er sannsynligheten for seks parseire av seks $2^{-6}=0.015625$. Tosidig fortegnstest gir 0,03125. To parseire av to gir tosidig 0,5. Den andre testen har svært lav oppløsning. Åpningene er ikke trukket tilfeldig fra en definert populasjon.

[statistikk.py](statistikk.py) trekker hele åpningspar i bootstrap. Når alle par har identisk poengandel, blir alle bootstraputvalg like. Et slikt intervall fanger ikke usikkerheten om nye åpninger.

### Bayesiansk regneeksempel ved full score

Under den forenklede Bernoulli-modellen gir en uniform $\mathrm{Beta}(1,1)$-prior og likelihood $p^W(1-p)^L$ en posterior

$$
p\mid W,L\sim\mathrm{Beta}(W+1,L+1),\qquad
\mathbb E[p\mid W,L]=\frac{W+1}{W+L+2}.
$$

Ved 12 seire er forventningen $13/14$. Transformert gir det omtrent 446 Elo. For $\mathrm{Beta}(13,1)$ er fordelingsfunksjonen $p^{13}$, så intervallet for $p$ går fra $0.025^{1/13}$ til $0.975^{1/13}$. Transformasjon av endepunktene gir omtrent 194 til 1 084 Elo. Dette illustrerer hvor bredt intervallet blir under modellantagelsene. Det er ingen ekstern rating av Fjord.

Log-odds er ikke lineær. Skriver vi $\psi$ for den logaritmiske deriverte av gammafunksjonen, er posteriorgjennomsnittet av ratingforskjellen

$$
\mathbb E[\Delta\mid W,L]=\frac{400}{\ln10}[\psi(W+1)-\psi(L+1)].
$$

Det følger ved å derivere logaritmen til beta-integralet med hensyn på de to formparameterne og trekke fra. For 12–0 gir dette omtrent 539 Elo. Forskjellen fra 446 viser at forventning og transformasjon vanligvis ikke kan bytte rekkefølge.

## Kodekart og begrensninger

| Arbeid | Inngang |
|---|---|
| Matt, grunnmodeller og CNN | [01](notebooks/Sjakk_01.ipynb) · [CNN](notebooks/Sjakk_CNN_Colab.ipynb) · [NumPy](grunnlag.py) |
| Hybridmodell, ResNet, lærersignal | [29](notebooks/Sjakk_29_Hybrid.ipynb) · [31](notebooks/Sjakk_31_ResNet.ipynb) · [32](notebooks/Sjakk_32_Stockfish.ipynb) |
| Trekkvalg, søk og gjenbruk | [33–34](notebooks/Sjakk_34_Trekkvalg.ipynb) · [35](notebooks/Sjakk_35_AlphaBeta.ipynb) · [36](notebooks/Sjakk_36_Transposisjoner.ipynb) |
| Taktikk og tidsstyring | [37](notebooks/Sjakk_37_Quiescence.ipynb) · [38](notebooks/Sjakk_38_Iterativ_fordypning.ipynb) |
| UCI og spill | [39 UCI](notebooks/Sjakk_39_UCI.ipynb) · [39 med felt](notebooks/Sjakk_39_Spill.ipynb) · [terminal](spill.py) |
| Måling | [40](notebooks/Sjakk_40_Turnering.ipynb) · [råresultater](resultater/) · [eldre kjøringer](eksperimenter/) |
| Kontroll | [enhetstester](test_fjord.py) · [arbeidsflyt](.github/workflows/test.yml) |

**UCI.** Kjør `python fjord.py` som en egen prosess. Klienten skriver `uci`, `isready`, `position startpos moves e2e4` og `go movetime 500` på hver sin linje. Motoren svarer med blant annet `uciok`, `readyok` og `bestmove`. Trekk sendes i koordinatformat. `flush=True` tømmer utbufferen. Hovedtråden kan motta `stop` mens søketråden arbeider på en brettkopi. Et delt `Event` signaliserer avbrudd, og `join` venter til arbeidet er avsluttet.

**Avgrensning.** Den tidsstyrte motoren bruker Q1 og iterativ fordypning. Transposisjonstabellen er et separat forsøk. Fjord håndterer automatisk remis, men krever ikke remis ved tre repetisjoner eller 50 trekk. Pondering og Chess960 er ikke implementert. Se [brukerveiledningen](docs/BRUK.md) for hvordan du prøver andre vekter og gjentar forsøkene.

