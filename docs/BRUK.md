# Fjord · fra NumPy til spillbar sjakkmotor

## Spill med én fil
Åpne **Fjord_Spill.ipynb** i Google Colab og kjør alle cellene. Vektene er innebygd. Velg Ditt trekk, skriv e2e4 og trykk Spill trekk. Bruk reservefeltet i del 4 hvis widgetene mangler. Velg farge og sekunder før du trykker Nytt parti. Last ned PGN fra filmappen før Colab-økten avsluttes.

## Lokal start på Windows
Pakk ut hele ZIP-filen. Åpne PowerShell i mappen fjord-chess, der du finner denne filen. Bruk gjerne Python 3.12. Første installasjon krever internett og plass til PyTorch. Spill, turnering og trening på lagrede data fungerer deretter lokalt.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe spill.py
```

På macOS og Linux kan du bruke `python3 -m venv .venv`, deretter `source .venv/bin/activate` og `python -m pip install -r requirements.txt`. I kommandoene under betyr python tolken i miljøet ditt. På Windows kan du bruke hele stien som over.

| Kommando | Hva du får |
|---|---|
| `python grunnlag.py` | Estimerte brikkeverdier, minste kvadrater, bakoverpropagering, gradienttest og en springergaffel i NumPy |
| `python spill.py --svart --tid 1` | Spill svart i terminalen. Brettet vises fra hvits side. Skriv e5 eller e7e5, angre eller stopp. PGN lagres ved avslutning |
| `python fjord.py` | UCI-motor som venter på tekstkommandoer. Prøv uci, isready, position startpos, go movetime 500 og quit på hver sin linje. Vent på bestmove før quit |
| `python tren.py --prove` | Kort test med inntil 256 rader fra hver gruppe |
| `python tren.py --epoker 8` | Tren to nye nett på 80 000 stillinger og valider på 10 000. Vekter og CSV lagres i en ny trening_-mappe |
| `python turnering.py --par 6 --dybde 1` | Tolv partier ved fast hoveddybde |
| `python turnering.py --par 12 --tid 0.25` | 24 partier med byttede farger og lik tid per trekk. Øk tiden ved manglende fullført runde |
| `python statistikk.py fjord40_EKSEMPEL/partier.csv` | Erstatt fjord40_EKSEMPEL med mappen som ble laget. Poeng, relativ Elo og usikkerhet |

## Fra trening til motor
I modeller/ ligger originalarkivet. Behold det pakket og med samme navn. Det inneholder stillinger.csv, historikk, oppsett, prediksjoner og vektene sf.pt og resultat.pt. Kilden var partier fra Lichess i januar 2013. Stockfish 16 evaluerte stillinger med 5 000 noder som budsjett. Målet er fra hvits perspektiv. Modellens verdi er ikke en vinnersannsynlighet.

Fjord laster sf.pt automatisk. For å prøve et nytrent nett i PowerShell, sett `$env:FJORD_VEKTER = "C:\sti\til\sf.pt"` før du starter spill.py eller turnering.py. Fjern valget med `Remove-Item Env:FJORD_VEKTER`. Bruk vekter med samme arkitektur. Den selvstendige spillnotebooken bruker alltid den medfølgende modellen.

## Les koden i denne rekkefølgen
1. grunnlag.py samler og gjenskaper de sentrale øvelsene fra chatten. De 13 originale notebookene ligger i notebooks/. Det finnes ikke én originalfil per oppgavenummer.
2. Sjakk_01 og Sjakk_CNN_Colab dekker matt, datasett, CNN og regularisering. Sjakk_29 og 31 sammenligner hybridmodell og residualblokker.
3. Sjakk_32 viser rådata, Stockfish og trening. Den laster ned data og krever Stockfish. Bruk tren.py for de ferdige dataene. Sjakk_34 dekker også oppgave 33.
4. Sjakk_35–38 dekker Negamax, alfa–beta, transposisjoner, taktisk søk og tidsstyring. I fjord.py er tt_sok en separat referanseimplementasjon. Den tidsstyrte motoren bruker iterativ fordypning, trekksortering og Q1 uten tabell.
5. Sjakk_39_UCI og Sjakk_39_Spill viser to tidligere grensesnitt. Bruk Fjord_Spill.ipynb i hovedmappen for å spille. Sjakk_40_Turnering automatiserer oppgave 40 i Colab. Når eldre notebooker ber om den store ZIP-filen, velg filen i modeller/. Flere notebooker har egne installasjonsceller og kan kreve andre biblioteker eller eksterne data.
6. eksperimenter/ har tidligere treningsarkiver og to turneringsarkiver. dybde1.zip har 12 partier og tid_250ms.zip har fire. Alle sammenligner to varianter av Fjord. Ekstern Elo er ikke målt. Tall fra få valgte åpninger må tolkes med varsomhet.

## Kontroll
Kjør `python -m unittest -v` med originalvektene. Testene dekker representasjon, dronningfelle, søkegrenser, kontrollert avbrudd og matt i ett via UCI. Tidsmålinger og enkelte trekk kan endre seg med maskinvare og bibliotekversjoner. Motoren støtter vanlig sjakk og automatisk remis. Krav på remis, Chess960 og pondering er ikke implementert.
