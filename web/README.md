# Nettsiden

[soppsted.com](https://soppsted.com) er bygget med [Blood](https://github.com/anomalyco/blood) (kompilert til WebAssembly uten eksterne importer) og MapLibre GL JS. Lesesidene `/metode/` og `/personvern/` er ren statisk HTML uten JavaScript. Hele `dist` er på rundt 2,8 MB, siden selve kartarkivene strømmes fra `data.soppsted.com`.

## Bygg og test

Du trenger Blood 0.0.25, `wasm-ld` (`brew install lld`, eller pakken `lld` på Linux) og Bun. Kjør alt fra denne mappen, og bare én `blood`-kommando om gangen, for to samtidige avbryter hverandre.

```sh
export PATH="$HOME/.blood/bin:$PATH"

scripts/build.sh                        # henter data, bygger wasm og dist
bun scripts/preview.mjs                 # http://127.0.0.1:4173, med de samme HTTP-hodene som i drift
bun test ./scripts/verify.test.mjs      # sjekker dist og kjører den ferdige wasm-filen

blood check --all-errors && blood lint && blood test
```

`build.sh` kjører `sync-data.sh` først. Skriptet kopierer manifestet og testrapporten fra `../outputs/norway` og laster ned `timing_2026.bin` hvis du mangler den, eller hvis manifestet er nyere enn filen du lastet ned. `blood test` leser de samme filene, så bygg én gang før du tester. `verify.test.mjs` leser kartarkivene fra `../outputs/norway`, eller fra `data.soppsted.com` når de ikke ligger der.

`blood-lint.json` slår av to regler og lister typene fra `vendor/blood-web` som ikke kan kopieres.

## Publiser

```sh
scripts/deploy-cf.sh
```

Skriptet bygger, tester og publiserer til Cloudflare Pages. Det bruker `CLOUDFLARE_API_TOKEN`, eller nøkkelen i `~/.config/soppsted/cloudflare.json`. Skal du publisere et annet sted, setter du adressen selv: `scripts/build.sh dist https://example.no`.

Nye data krever ikke nytt bygg. Nettleseren henter manifestet ferskt ved hvert besøk.

## Mappene

| Mappe | Innhold |
|---|---|
| `core` | Det soppfaglige: arter, filter, varmekart, værfiler, avstander og dagbok. Rører verken disk eller nett |
| `island` | Kartsiden: tilstand, visning, skjema og sesongkurve. Bygges til wasm |
| `site` | Sidene, teksten, CSS-en og programmet som skriver `dist` |
| `probe` | Kjernen bygd til wasm, bare for testene |
| `js` | Kartet, se under |
| `public` | Filer som kopieres rett til `dist` |
| `scripts` | Bygg, forhåndsvisning, tester og deploy. `share-image.mjs` tegner `og-image.png` |
| `vendor/blood-web` | Rammeverket, se [VENDORED.md](vendor/blood-web/VENDORED.md) |

### Skriptene i `js`

| Fil | Innhold |
|---|---|
| `map-bridge.js` | Kartet, knappene i det og meldingene til og fra øya |
| `panel.js` | Drag, fokus og høyde på panelet. Trykker bare på øyas egne knapper |
| `sheet.js` | Hvor panelet på mobil stopper når du slipper det |
| `map-style.js` | Bakgrunnskart, veier og stier |
| `street-map.js` | Gjør Liberty-stilen fra OpenFreeMap om til bakgrunnskartet «Kart» |
| `places.js` | Stedssøk, hurtigliste, «Hele Norge» og «Min posisjon» |
| `norway.js` | Manifestet, værfilene og hvilket vær som gjelder hvor |
| `tiles.js` | Flisene i minnet, fakta om et punkt og «Beste flekker» |
| `rasters.js` | PNG-dekoding, filter, poeng og utjevning |
| `heat-layer.js` | Tegner soppsonene med WebGL2, også over 3D-terrenget |
| `png-worker.js` | Henter og pakker ut fliser i egne tråder |
| `archive.js` | Åpner PMTiles-arkivene |

Tre ting det er lett å snuble i:

- **Skript får en hash i navnet når de bygges.** Hashen dekker også alt skriptet laster. Skriv derfor navnet på et annet skript som `"./navn.js"`, med doble anførselstegn, ellers finner ikke bygget det.
- **`archive.js` må bruke `no-store`.** Alle flisene i et arkiv er utsnitt av samme fil, og Chrome lar bare én forespørsel om gangen skrive til en fil i mellomlageret. Med mellomlager tok 16 fliser rundt fire sekunder, uten tok de 0,3.
- **En ny flistjener må inn i `TILE_HOSTS`** i `site/main.blood`, ellers stopper sikkerhetsreglene (CSP) den.

Skriptene regner ut farger, filter og vær selv for å tegne raskt. `verify.test.mjs` prøver de formlene mot kjernen.

## Samspill mellom WebAssembly og kartet

WASM-øya håndterer tilstand, arter, filtre og dagbok, mens `map-bridge.js` styrer MapLibre-kartet og laster data fra R2. Øya skriver attributter på `<html>`, og broen svarer gjennom skjulte felt og `change`-hendelser.

| Fra øya | Innhold |
|---|---|
| `data-sopp-view` | `art\|serie\|dag`. En serie er et år eller `live_9d` |
| `data-sopp-filter` | Filtrene i rasterverdier, fra `Filter.encode_for_view` i `core/filter.blood` |
| `data-sopp-look` | `stil\|styrke\|veier\|stier`. Veier og stier er `auto` til noen velger |
| `data-sopp-cells` | `serie\|c1,c2;serie\|c3`: værpunktene øya trenger tidsserier for |
| `data-sopp-spots` | Én linje `lat,lon,funn,navn` per sted i dagboken |
| `data-sopp-pick` | `lat,lon` for det åpne punktet, eller `lat,lon,zoom` for å fly dit |
| `data-sopp-form` | `open` når «Registrer sopp» er åpen, `pointing` mens noen peker i kartet |
| `data-sopp-locate` | Finn posisjonen til den som bruker siden |
| `data-sopp-retry` | Hent manifestet og værfilene på nytt |

| Til øya | Innhold |
|---|---|
| `#sopp-country` | Manifestet som tekst. Tomt betyr at det ikke kunne hentes |
| `#sopp-series` | `serie\|celle=hex;celle=hex`. Tomt betyr at værfilen ikke kunne hentes |
| `#sopp-place` | `lat,lon,zoom,navn` når kartet har stoppet |
| `#sopp-pick` | `lat,lon,flagg,klasse,dybde_cm,kalk,høyde_m,sti_m,sol,naturskog,h0..h{N-1},furu,lauv,gran,kartlagt`. −1 betyr ikke hentet |
| `#sopp-hotspots` | `lat,lon,daa,habitat,sti_m` for hver av de beste flekkene, skilt med `\|` |
| `#sopp-coverage` | `skogruter,pct25,pct5`: hvor mye av skogen i utsnittet som er i topp 25 og 5 % i Norge. Tomt lenger ut enn zoom 8 og ved færre enn 200 skogruter |
| `#sopp-overlays` | `veier,stier` slik kartet viser dem, `0` eller `1` |
| `#sopp-not-located` | Hvorfor posisjonen ikke ble funnet |
| `#sopp-diary` | Dagboken slik en annen fane nettopp lagret den |
| `#sopp-sheet` | Høyden mobilpanelet ble sluppet i. Kommer fra `panel.js` |

## Slik tegnes sonene

- **Soner** jevner ut andelen ruter i topp 25, 10 og 5 % over naboene, og tegner omrisset der minst 36 % av skogen rundt når grensen. En enkelt god rute får ikke egen sone. «Topp 2 %» har ingen egen farge, men viser bare skogen over den grensen.
- **Mykt** fargelegger den utjevnede poengsummen.
- **Rutenett** viser hver rute som den er.

Forholdene bestemmer hvor sterkt sonene lyser (`intensity` i `tiles.js`). En gjennomsnittlig sesongdag for arten på stedet er 1,0× og gir 0,42 av full styrke. 2,0× gir 0,66, og 4,0× gir full styrke. Ordene i panelet følger samme tall: «Gode forhold» fra 1,5× og «Svært gode forhold» fra 3,0× (`verdict` i `island/draw.blood`).

Været glir fra ett værpunkt til det neste på kartet. Panelet, kurven og fakta om et punkt bruker det nærmeste.

## Dagboken

Dagboken ligger i `localStorage` under nøkkelen `soppsted.dagbok`, i tekstformatet `soppsted-dagbok 2` (`core/diary.blood`). Den sendes aldri noe sted. Ingen av delene bør endres uten en plan for dem som alt har en dagbok. En egen nøkkel til Norge i bilder ligger under `soppsted.norgeibilder`.
