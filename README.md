# Soppsted

**[soppsted.com](https://soppsted.com)** er et åpent soppkart for hele Fastlands-Norge. Kartet viser hvor 16 vanlige matsopper pleier å vokse og hvordan værforholdene er dag for dag, med en privat dagbok som kun lagres i din egen nettleser.

[![Skjermbilde av Soppsted med soppsoner og stedsrapport](docs/soppsted-preview.png)](https://soppsted.com)

> **Viktig:** Kartet sier bare hvor skogen ser lovende ut for en art, aldri om soppen du finner kan spises. Flere giftige arter vokser på de samme stedene som matsoppene. Få funnene sjekket i [Digital soppkontroll](https://digitalsoppkontroll.no/) hvis du er usikker.

## Hva er dette?

Soppsted kombinerer åpne norske data om skog, berggrunn, terreng og vær for å regne ut to ting:

- **Voksested:** Hvor godt skogen passer for en art sammenlignet med resten av norsk skog, regnet ut for 126 448 km² skog i ruter på 25 til 40 meter.
- **Forhold:** Hvordan været slår ut dag for dag for 626 værpunkter i hele landet, fra 2022 til 2026 og ni dager fram i tid.

I tillegg kan du registrere egne funn og bomturer i en lokal dagbok for å se hvor ofte kartet treffer på dine turer.

Og ja, selve nettsiden er skrevet i [Blood](https://github.com/anomalyco/blood). Når man først lager et norsk soppkart i romjula, var det jo helt naturlig å velge et splitter nytt programmeringsspråk som nesten ingen har brukt i produksjon ennå.

## Slik henger det sammen

```
Åpne data                     Python (offline)                    Cloudflare R2 (EU)
NIBIO, NGU, Kartverket,  ──►  trener modeller og bygger      ──►  9 PMTiles-arkiver og
NVE, GBIF, OSM mfl.           kartfliser (src/soppsted/)          én værfil per år
                                                                         │
                                                                         ▼
                              Nettleseren din                ◄──  Cloudflare Pages
                              blander kart, vær og dagbok         statisk side (web/)
```

Alle kartfliser og værserier regnes ut på forhånd og ligger som statiske filer på Cloudflare R2. Selve nettsiden kjører lokalt i nettleseren med Blood (kompilert til WebAssembly) og MapLibre GL JS, helt uten egen backend og innenfor gratisnivået til Cloudflare.

| Mappe | Innhold |
|---|---|
| [`web/`](web/README.md) | Nettsiden: Blood-kode, JavaScript for kartet, bygg og deploy |
| `src/soppsted/` | Datainnhenting, modelltrening og eksport av kart- og værfiler |
| `tests/` | Tester for Python-delen |
| [`docs/`](docs/design.md) | Designnotater og skjermbilde |
| `outputs/norway/` | Manifestet, valideringsrapporten og stistatistikk (de store kartfilene er ikke med i git) |

## Kjør nettsiden lokalt

Du trenger [Blood](https://github.com/anomalyco/blood) 0.0.25, `wasm-ld` fra LLVM (`brew install lld` på Mac, pakken `lld` på Linux) og [Bun](https://bun.sh).

```sh
./web/scripts/build.sh
bun web/scripts/preview.mjs     # http://127.0.0.1:4173
```

Du trenger verken Python eller lokale kartdata for å kjøre nettsiden. Byggeskriptet laster automatisk ned `timing_2026.bin` hvis den mangler, og kartet strømmer resten fra `data.soppsted.com`.

## Kjør ML- og kartpipelinen (Python)

Dette trengs bare hvis du vil trene modellene på nytt eller generere kartfilene selv. Du trenger [uv](https://docs.astral.sh/uv/), [tippecanoe](https://github.com/felt/tippecanoe) og [rclone](https://rclone.org/), rundt 60 GB ledig diskplass og en del tålmodighet. Alle datakilder er åpne og krever ingen API-nøkler.

```sh
uv sync

# 1. Hent funn, terreng og vær
uv run soppsted fetch
# 2. Tren modellene og kjør validering mot 2026, Øst-Agder og Nord-Norge
uv run soppsted train
# 3. Eksporter tidsmodellen og klimanormaler til JSON
uv run python -m soppsted.timing_export
# 4. Bygg PMTiles for veier, stier og parkering
uv run python -m soppsted.national_trails_pmtiles
# 5. Samle alle kartkilder på et felles 40-metersrutenett
uv run python -m soppsted.ingest.national_grid40 geo dtm forest dtwcov dtw twi aef
# 6. Skår og pakk habitat- og stedsflisene
uv run python -m soppsted.national_tiles calibrate
uv run python -m soppsted.national_tiles blocks
uv run python -m soppsted.national_tiles pack
# 7. Treslag fra NIBIO SR16
uv run python -m soppsted.national_trees
# 8. Eksporter daglige værgrid, varsel og manifest
uv run python -m soppsted.national_timing_export
# 9. Last opp til Cloudflare R2 og verifiser filene
uv run python -m soppsted.national_upload
```

- Steg 5 og 6 fortsetter der de slapp hvis kjøringen avbrytes. Mellomlageret i `data/processed/national/tile_cache/` tar rundt 40 GB og kan slettes når arkivene er pakket.
- Skal du bare oppdatere 9-dagersvarselet, holder det å kjøre steg 8 og 9 med `--live-only`.
- Steg 9 leser `R2_BUCKET`, `R2_ENDPOINT`, `R2_ACCESS_KEY_ID` og `R2_SECRET_ACCESS_KEY` fra miljøet eller `~/.config/soppsted/r2.env`.
- Nye arter legges alltid sist i `TARGET_SPECIES` i `config.py`, fordi rekkefølgen brukes som artsindeks i modellen og datafilene.

Testene kjøres med `uv run pytest tests`. Tester som avhenger av de store, ucommitete datafilene hopper over seg selv når filene mangler.

## Modellen

```
log sopp(sted, dag) = h(sted) + g(vær, årstid, fuktklasse)
```

- **`h` (voksested):** Én modell per art. Den trenes på å skille funn av arten fra funn av andre bakkeboende sopper, slik at den lærer preferansene til arten i stedet for bare å lære hvor folk pleier å gå tur.
- **`g` (forhold):** Én felles modell for alle 16 artene. Den sammenligner funnstedet på funndagen med samme sted i andre år og andre uker, basert på en enkel jordvannsmodell med 22 mm humus og 120 mm rotsone.

## Hvor godt treffer den?

Modellene er trent på 22 596 funn av de 16 artene og 9 860 bakgrunnsfunn fra 2017 til 2025. Funnene fra 2026 er holdt helt utenfor treningen. Tallene under er AUC (hvor ofte modellen rangerer et ekte funnsted eller riktig tidspunkt høyere enn sammenligningen, der 0,5 er ren gjetning og 1,0 er perfekt):

| Test | Median for artene | Svakest | Best |
|---|---|---|---|
| Voksested, sesongen 2026 | 0,78 | 0,60 (steinsopp) | 0,89 (fåresopp) |
| Voksested, Øst-Agder uten lokale funn i treningen | 0,68 | 0,53 (kantarell) | 0,76 (sandsopp) |
| Voksested, Nord-Norge uten lokale funn i treningen (13 arter) | 0,70 | 0,56 (smørsopp) | 0,80 (traktkantarell) |
| Riktig uke, sesongen 2026 | 0,67 | 0,58 (kantarell) | 0,76 (sandsopp) |
| Riktig år, sesongen 2026 | 0,56 | 0,44 (blomkålsopp) | 0,67 (sandsopp) |

Modellen treffer ganske godt på voksested og brukbart på hvilken uke soppen kommer, mens det å skille gode soppår fra dårlige fortsatt er nært gjetning. Etter første testrunde på 2026 tok vi årsnedbør ut av habitatmodellen (den ga Vestlandet kunstig høye verdier) og kjørte testen på nytt. Full tabell med usikkerhet per art ligger på [soppsted.com/metode](https://soppsted.com/metode/) og i [`backtest_report_v2.json`](outputs/norway/backtest_report_v2.json).

## Artene

Kantarell, steinsopp, traktkantarell, blek piggsopp, svart trompetsopp, gul trompetsopp, rimsopp, granmatriske, brunskrubb, rødskrubb, rødgul piggsopp, sandsopp, smørsopp, furumatriske, fåresopp og blomkålsopp.

## Personvern

Dagboken lagres kun lokalt i nettleseren din (`localStorage`) og sendes ikke til noen server. Siden har ingen innlogging, ingen informasjonskapsler og ingen sporing. Karttjenestene ser kun hvilket utsnitt nettleseren henter, slik alle nettkart fungerer. Mer informasjon står på [soppsted.com/personvern](https://soppsted.com/personvern/).

## Lisens

Kildekoden er lisensiert under [GNU AGPL-3.0](LICENSE) (bruker du koden til å drifte en egen tjeneste eller app, må du dele kildekoden videre under samme lisens). Datasett, karttjenester, skrifter og tredjepartsbiblioteker beholder sine egne lisenser, se [THIRD_PARTY.md](THIRD_PARTY.md).
