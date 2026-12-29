# Tredjeparter

Koden i dette repoet er lisensiert under [GNU AGPL-3.0](LICENSE). Alt under tilhører andre og beholder sine egne lisenser.

## Kode og skrifter som ligger i repoet

| Hva | Lisens | Hvor |
|---|---|---|
| [blood-web](https://github.com/anomalyco/blood-web) | [MIT](web/vendor/blood-web/LICENSE) | `web/vendor/blood-web/`, se [VENDORED.md](web/vendor/blood-web/VENDORED.md) |
| [MapLibre GL JS](https://github.com/maplibre/maplibre-gl-js) 5.24.2 | [BSD-3-Clause](web/public/vendor/maplibre-LICENSE.txt) | `web/js/vendor/maplibre-gl.{js,css}` |
| [PMTiles](https://github.com/protomaps/PMTiles) 4.5.0 | [BSD-3-Clause](web/public/vendor/pmtiles-LICENSE.txt) | `web/js/vendor/pmtiles.js` |
| [fflate](https://github.com/101arrowz/fflate) 0.8.4, pakket inn i PMTiles | [MIT](web/public/vendor/pmtiles-LICENSE.txt) | `web/js/vendor/pmtiles.js` |
| [Archivo](https://github.com/Omnibus-Type/Archivo) | [SIL OFL 1.1](web/public/fonts/archivo-OFL.txt) | `web/public/fonts/` |
| [Chivo Mono](https://github.com/Omnibus-Type/Chivo) | [SIL OFL 1.1](web/public/fonts/chivo-mono-OFL.txt) | `web/public/fonts/` |
| Kartstilen Liberty fra [OpenFreeMap](https://github.com/hyperknot/openfreemap-styles), bygd på [OSM Liberty](https://github.com/maputnik/osm-liberty) og [OpenMapTiles](https://openmaptiles.org/) | Kode: BSD-3-Clause. Design: CC BY 4.0 | [`web/public/vendor/openfreemap/`](web/public/vendor/openfreemap/README.txt) |

Python-pakkene står i [`pyproject.toml`](pyproject.toml). De installeres fra PyPI og ligger ikke her.

## Data i modellen og kartene

| Kilde | Hva vi bruker | Lisens |
|---|---|---|
| [NIBIO SR16](https://kartkatalog.geonorge.no/metadata/5de45872-f534-4e97-840e-3cfd8db04398) | Treslag, alder, høyde, grunnflate, kronedekning, bonitet og hogstår | NLOD |
| [NIBIO Markfuktighet (DTW)](https://kartkatalog.geonorge.no/metadata/e8d01d77-af2a-431c-9fa5-5894b7a40074) | Dybde til vann | CC BY 4.0 |
| [Kartverket, nasjonal høydemodell](https://kartkatalog.geonorge.no/metadata/0f0a0f38-00c4-4213-a9e5-2d861dc4abb0) | Høyde, helning, høstsol og terrengform | Ingen vilkår for tilgang og bruk. Krediteres © Kartverket |
| [Kartverket, Turrutebasen](https://kartkatalog.geonorge.no/metadata/d1422d17-6d95-4ef1-96ab-8af31744dd63) | Merkede turruter | CC BY 4.0 |
| [NGU, Kalkinnhold i berggrunn](https://kartkatalog.geonorge.no/metadata/f5aeef1c-a080-40a9-b509-5e8a2f846928) | Hvor kalkrik berggrunnen er | NLOD |
| [NGU, Løsmasser](https://kartkatalog.geonorge.no/metadata/e5847c27-0c30-44b6-9198-a797c177fa20) | Jordtype | NLOD |
| [Miljødirektoratet, Naturskog](https://kartkatalog.geonorge.no/metadata/f1a13dab-88c0-498c-afa0-87e994f5d4e1) | Naturskog og hogstår | NLOD 2.0 |
| [NVE](https://www.nve.no/om-nve/apne-data-og-api-fra-nve/) og Meteorologisk institutt | Daglig nedbør, temperatur og varsel, hentet fra NVEs GTS-tjeneste | NLOD |
| Artsdatabanken og [GBIF](https://www.gbif.org/) | Soppfunn, mest fra [Artsobservasjoner](https://www.gbif.org/dataset/b124e1e0-4755-430f-9eab-894f25a9b59c) | CC BY 4.0 for Artsobservasjoner. Enkelte andre datasett er CC0 eller CC BY-NC 4.0 |
| [AlphaEarth Foundations](https://source.coop/tge-labs/aef) | Årlige satellittmønstre som skiller treslag | CC BY 4.0 |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | Veier, stier og parkering | ODbL, © OpenStreetMap-bidragsytere |

AlphaEarth Foundations Satellite Embedding-datasettet er laget av Google og Google DeepMind. Krediteringen de ber om: *The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.*

`trails.pmtiles` på `data.soppsted.com` er en bearbeidet database med data fra OpenStreetMap og Turrutebasen, og er tilgjengelig under [ODbL](https://opendatacommons.org/licenses/odbl/). Funnene fra GBIF ligger verken i repoet eller på datatjeneren.

## Karttjenester nettsiden viser

Disse ligger ikke i repoet, men hentes direkte fra nettleseren når brukeren velger det aktuelle kartlaget.

| Tjeneste | Hva | Vilkår |
|---|---|---|
| [Kartverket](https://kartkatalog.geonorge.no/metadata/8f381180-1a47-4453-bee7-9a3d64843efa) | Topografisk kart og stedssøk | CC BY 4.0, © Kartverket |
| [OpenFreeMap](https://openfreemap.org/) og [OpenMapTiles](https://openmaptiles.org/) | Bakgrunnskartet «Kart» | © OpenMapTiles, data © OpenStreetMap-bidragsytere (ODbL) |
| [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9) | Flyfoto og stedsnavn | Esris egne vilkår, ikke åpne data |
| [Terrain Tiles på AWS](https://registry.opendata.aws/terrain-tiles/) | Høyder i 3D | [Åpne kilder med egne krav til kreditering](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) |
| [Norge i bilder](https://www.norgeibilder.no/) | Flyfoto, bare med brukerens egen nøkkel | Norge i bilders egne vilkår |
