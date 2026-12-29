# Soppsted

**[soppsted.com](https://soppsted.com)** er et åpent soppkart for hele Fastlands-Norge. Kartet viser hvor 16 vanlige matsopper pleier å vokse og hvordan værforholdene er dag for dag, med en privat dagbok som kun lagres i din egen nettleser.

[![Skjermbilde av Soppsted med soppsoner og stedsrapport](docs/soppsted-preview.png)](https://soppsted.com)

> **Viktig:** Kartet sier bare hvor skogen ser lovende ut for en art, aldri om soppen du finner kan spises. Flere giftige arter vokser på de samme stedene som matsoppene. Få funnene sjekket i [Digital soppkontroll](https://digitalsoppkontroll.no/) hvis du er usikker.

## Hva er dette?

Soppsted bruker åpne norske data om skog, berggrunn, terreng og vær til å regne ut to ting:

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
| `outputs/norway/` | Manifestet, testrapportene for versjon 2 og 3 og stistatistikk (de store kartfilene er ikke med i git) |

## Kjør nettsiden lokalt

Du trenger [Blood](https://github.com/anomalyco/blood) 0.0.25, `wasm-ld` fra LLVM (`brew install lld` på Mac, pakken `lld` på Linux) og [Bun](https://bun.sh).

```sh
./web/scripts/build.sh
bun web/scripts/preview.mjs     # http://127.0.0.1:4173
```

Du trenger verken Python eller lokale kartdata for å kjøre nettsiden. Byggeskriptet laster ned `timing_2026.bin` (under 2 MB) hvis den mangler, og kartet strømmer resten fra `data.soppsted.com`.

## Kjør ML- og kartpipelinen (Python)

Dette trengs bare hvis du vil trene modellene på nytt eller generere kartfilene selv. Du trenger [uv](https://docs.astral.sh/uv/), [tippecanoe](https://github.com/felt/tippecanoe) og [rclone](https://rclone.org/), rundt 70 GB ledig diskplass og en del tålmodighet. Alle datakilder er åpne og krever ingen API-nøkler.

```sh
uv sync

# 1. Hent skogmasken og stedsflisene, som ikke endrer seg når modellen gjør det
for f in site_meta site_extra site_terrain; do
  curl -fo outputs/norway/$f.pmtiles https://data.soppsted.com/$f.pmtiles
done
# 2. Hent funn, terreng og vær, og tren forrige versjon (v2), som v3 blir målt mot
uv run soppsted fetch
uv run soppsted train
# 3. Hent skogdata fra NIBIO SR16
uv run python -m soppsted.ingest.sr16
# 4. Hent alle bakgrunnsfunnene fra GBIF, trekk utvalget og slå opp vær, terreng og skog for hvert funn
uv run python -m soppsted.ingest.gbif_v3
uv run python -m soppsted.enrich_v3
# 5. Tren og test voksested og tidspunkt mot v2
uv run python -m soppsted.model_v3
uv run python -m soppsted.timing_eval_v3
# 6. Samle modellene i én fil og skriv testrapporten
uv run python -m soppsted.release_v3 bundle
uv run python -m soppsted.release_v3 report
# 7. Bygg PMTiles for veier, stier og parkering, og for treslag
uv run python -m soppsted.national_trails_pmtiles
uv run python -m soppsted.national_trees
# 8. Samle kartkildene på et felles 40-metersrutenett
uv run python -m soppsted.ingest.national_grid40 geo dtm forest naturskog dtwcov dtw twi aef
# 9. Gi hver skogrute poeng, regn ut prosentilene for hele landet og pakk flisene
uv run python -m soppsted.national_tiles calibrate
uv run python -m soppsted.national_tiles score
uv run python -m soppsted.national_tiles quantiles
uv run python -m soppsted.national_tiles blocks
uv run python -m soppsted.national_tiles pack
# 10. Flytt det nye inn i outputs/norway, og eksporter værfiler, varsel og manifest
cp outputs/norway_v3/hab_group*.pmtiles outputs/norway_v3/backtest_report_v3.json outputs/norway/
uv run python -m soppsted.national_timing_export
# 11. Last opp til Cloudflare R2 og sjekk filene
uv run python -m soppsted.national_upload
```

- Steg 8 og 9 fortsetter der de slapp hvis kjøringen avbrytes. Mellomlageret i `data/processed/national/tile_cache/` tar rundt 40 GB og kan slettes når arkivene er pakket.
- Skal du bare oppdatere 9-dagersvarselet, holder det å kjøre `national_timing_export` og `national_upload` med `--live-only`.
- Opplastingen leser `R2_BUCKET`, `R2_ENDPOINT`, `R2_ACCESS_KEY_ID` og `R2_SECRET_ACCESS_KEY` fra miljøet eller `~/.config/soppsted/r2.env`. Værfilene lagres gzippet, så ett år er på under 2 MB. Kartarkivene må ligge ukomprimert, fordi nettleseren henter små utsnitt av dem.
- Nye arter legges alltid sist i `TARGET_SPECIES` i `config.py`, fordi rekkefølgen brukes som artsindeks i modellen og datafilene.

Testene kjøres med `uv run pytest tests`. Tester som avhenger av de store, ucommitete datafilene hopper over seg selv når filene mangler.

## Modellen

```
log sopp(sted, dag) = h(sted) + g(vær, årstid, fuktklasse)
```

- **`h` (voksested):** Én modell per art. Den lærer å skille funn av arten fra funn av andre bakkeboende sopper, så den lærer hva arten liker og ikke bare hvor folk går tur.
- **`g` (forhold):** Én felles modell for alle 16 artene. Den lærer først når på året hver art kommer, og deretter hva været gjør fra eller til. Været går gjennom en enkel jordvannsmodell med 22 mm humus og 120 mm rotsone.

Dette er nytt i versjon 3:

- **Skogen slik den er:** Alder, høyde, grunnflate, kronedekning, bonitet og treslag kommer fra NIBIO SR16. Skog som er hogd siden noen fant soppen, teller ikke med.
- **Ryddigere sammenligning:** Vi henter alle bakgrunnsfunnene fra GBIF og trekker tilfeldig. Forrige versjon fikk for mange fra starten av hver måned. DNA-spor fra jordprøver og sopp som vokser på ved, er tatt ut.
- **Prosentiler for hele skogen:** «Topp 10 %» er regnet ut fra alle de 107,75 millioner skogrutene i kartet, vektet etter areal.
- **1,0× betyr det samme overalt:** Tallet er målt mot en gjennomsnittlig sesongdag for arten på stedet. I september ligger det derfor ofte over 1.

## Hvor godt treffer den?

Modellene er trent på 21 961 funn av de 16 artene og 14 143 bakgrunnsfunn fra 2017 til 2025. Tallene under viser hvor ofte modellen gir et ekte funnsted eller riktig tidspunkt høyere poeng enn sammenligningen. 0,5 er ren gjetning, og 1,0 er feilfritt.

| Test | Median for artene | Forrige versjon | Svakest | Best |
|---|---|---|---|---|
| Voksested, steder utenfor treningen | 0,73 | 0,72 | 0,59 (steinsopp) | 0,85 (fåresopp) |
| Voksested, Øst-Agder uten lokale funn i treningen | 0,66 | 0,68 | 0,57 (kantarell) | 0,80 (blomkålsopp) |
| Voksested, Nord-Norge uten lokale funn i treningen (13 arter) | 0,70 | 0,66 | 0,57 (steinsopp) | 0,84 (traktkantarell) |
| Voksested, sesongen 2026 | 0,76 | 0,76 | 0,60 (steinsopp) | 0,86 (blomkålsopp) |
| Riktig uke, år utenfor treningen | 0,75 | 0,74 | 0,69 (blek piggsopp) | 0,80 (smørsopp) |
| Riktig år, to år utenfor treningen | 0,56 | 0,57 | 0,52 (blek piggsopp) | 0,61 (steinsopp og svart trompetsopp) |

Kartet treffer ganske godt på voksested, og modellen finner ofte riktig uke. Å skille gode soppår fra dårlige for landet som helhet er fortsatt nært gjetning. Der er versjon 3 ikke bedre enn versjon 2.

To ting du bør vite om tallene:

- **Versjon 3 nådde ikke alle kravene våre.** Før testene bestemte vi at voksested måtte øke med minst 0,015 og riktig uke med minst 0,020. Resultatet ble 0,0149 og 0,0195 (medianen av det hver art gikk opp). Etter våre egne regler skulle vi da ha beholdt versjon 2. Vi tok versjon 3 i bruk likevel, fordi 16 og 14 av 16 arter ble bedre og usikkerheten ligger klart over null. Den avgjørelsen tok vi etter at tallene var klare.
- **2026 er en kontroll.** Funnene derfra er ikke brukt i treningen, men vi hadde sett resultatene for 2026 da vi laget versjon 3. Den første uavhengige testen blir sesongen 2027.

Tall med usikkerhet for hver art ligger på [soppsted.com/metode](https://soppsted.com/metode/) og i [`backtest_report_v3.json`](outputs/norway/backtest_report_v3.json).

## Artene

Kantarell, steinsopp, traktkantarell, blek piggsopp, svart trompetsopp, gul trompetsopp, rimsopp, granmatriske, brunskrubb, rødskrubb, rødgul piggsopp, sandsopp, smørsopp, furumatriske, fåresopp og blomkålsopp.

## Personvern

Dagboken lagres kun lokalt i nettleseren din (`localStorage`) og sendes ikke til noen server. Siden har ingen innlogging, ingen informasjonskapsler og ingen sporing. Karttjenestene ser kun hvilket utsnitt nettleseren henter, slik alle nettkart fungerer. Mer informasjon står på [soppsted.com/personvern](https://soppsted.com/personvern/).

## Lisens

Kildekoden er lisensiert under [GNU AGPL-3.0](LICENSE) (bruker du koden til å drifte en egen tjeneste eller app, må du dele kildekoden videre under samme lisens). Datasett, karttjenester, skrifter og tredjepartsbiblioteker beholder sine egne lisenser, se [THIRD_PARTY.md](THIRD_PARTY.md).
