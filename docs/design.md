# Design

## Uttrykk og retning

Soppsted er laget som et nøkternt norsk turverktøy som fungerer i dagslys, med tydelig kontrast og DNTs signalrøde T som utgangspunkt for emblemet og signalfargen. På desktop ligger kontrollene i én venstreskinne slik at mesteparten av skjermen går til kartet, mens lesesidene (`/metode/` og `/personvern/`) er ren statisk HTML uten JavaScript eller WebAssembly.

Noen bevisste rammer for grensesnittet:

- **Ingen grønnfarge i UI-et**, slik at skogen og bakgrunnskartet får stå i fred uten å kræsje med knapper og flater.
- **Lyst steingrått og hvitt underlag** i stedet for mørkt tema, så kartet kan leses ute i skogen i sollys.
- **Få synlige kontroller om gangen**, med filtre og detaljer foldet bort til du faktisk åpner dem.
- **Ingen innlogging, sporing eller opplasting** av dagboken.

## Merke og tekst

- **Emblemet** er en signalrød T formet som en sopp. Det brukes i toppfeltet, som favicon og i delingsbildet (`og-image.png`).
- **Språk:** Nøktern og rett fram. Vi er åpne om hva modellen ikke vet, at dagboken kun ligger lokalt, og at kartet aldri avgjør om en sopp kan spises.

## Farger

| Navn i CSS | Farge | Brukes til |
|---|---|---|
| `--stone` | `#e8e6e0` | Skinnen og bakgrunnen |
| `--plate` | `#f4f3ef` | Rolige underflater |
| `--white` | `#ffffff` | Knapper og felt |
| `--ink` | `#161618` | Tekst |
| `--muted` | `#57575c` | Dempet tekst |
| `--line`, `--line-up` | `#cfccc4`, `#9e9a90` | Kanter, vanlige og aktive |
| `--red`, `--red-down` | `#dc3a1c`, `#b92d14` | Signalfargen, og den samme trykket ned |
| `--slate` | `#2c3846` | Brytere og valgte kartlag |

Soppsonene går fra oker via oransje til rødt (`#eab04a` → `#d95f1a` → `#c82c18`). Veiene er blågrå slik at de ikke forveksles med sonene. Rødt er forbeholdt emblemet, hovedknappen, valgt dato, valgt punkt og merkede turruter. All tekst skal ha minst 4,5:1 i kontrast.

## Skrift

- **Archivo** (400–700) til løpende tekst og grensesnitt.
- **Chivo Mono** til tall, datoer, mål og koordinater, med lik sifferbredde.
- Begge skrifttypene ligger lokalt under `web/public/fonts/`.
- Stedsrapporten starter med en tydelig overskrift på 22–26 px. Brødtekst på lesesidene er 15–16 px med linjehøyde 1,6 og maks 64 tegn per linje.

## Oppsett på stor skjerm (fra 960 px)

En 352 px venstreskinne som kan foldes bort. Kartet fyller resten, med kartvalg øverst til høyre, tegnforklaring og målestokk nederst til venstre, og zoom og posisjon nederst til høyre.

Skinnen har tre deler:

1. **Fast øverst:** emblem, stedssøk og stripen med art og dato. Stripen blir stående også når en stedsrapport er åpen, slik at du kan sammenligne datoer eller arter på samme punkt uten å gå tilbake.
2. **Midten (ruller):** viser én ting om gangen – oversikten med sesongkurve, «Beste flekker» og filtre, stedsrapporten eller dagboken.
3. **Fast nederst:** «Dagbok» og den røde knappen «Registrer sopp».

Stedsrapporten viser hovedvurderingen først, deretter nøkkelfakta og hvilke arter som passer best der.

## Oppsett på mobil

Kartet fyller hele skjermen, med søk og kartvalg flytende øverst. Resten ligger i et bunnpanel med tre høyder:

| Høyde | Viser |
|---|---|
| Lavest | Art, dato, «Registrer» og snarveier til sesong, beste flekker, filter og dagbok |
| Halvveis | Det du har valgt, med minst halve kartet synlig over |
| Full | Hele innholdet i panelet, som kan rulles |

- Panelet følger fingeren med GPU-transform. Et raskt sveip flytter ett hakk, ellers stopper det på nærmeste høyde.
- Drar du en stedsrapport helt ned, lukkes punktet og nålen fjernes fra kartet.
- Alt som kan gjøres ved å dra, har også en vanlig knapp.
- Trykkflater er minst 44 px høye, og skriftstørrelsen i skjemafelt er minst 16 px så Safari ikke zoomer inn.

## Viktige flyter

- **Registrer sopp:** Modal som veksler mellom «Funn» og «Bomtur». Art og dato forhåndsutfylles fra kartet, mens stedet velges ved å peke i kartet eller bruke egen posisjon. Dialogen viser hva modellen mente om stedet den dagen, og minner om at turen kun lagres lokalt.
- **Dato:** Alle dager fra juni til november i 2022–2026, samt 9-dagers varsel. Utenfor sesongen åpner kartet på høsten 2026 så nye besøkende ser et ekte soppkart. Kartet sier fra når du ser på et år modellen har trent på.
- **Filter:** «Skogtype» og «Treslag» bruker NIBIOs SR16-kart (gran, furu og lauv). «Edellauv» kombinerer SR16-lauv med satellittmønstre fra AlphaEarth, siden SR16 ikke skiller edellauv fra bjørk. «Skjul hogst» har alltid hjelpeteksten «Skjul hogst fjerner skog som er hogd de siste 10 årene.»

## Flater og bevegelse

- 1,5 px kantlinjer erstatter skygger de fleste steder; bare flytende menyer over kartet har lett skygge.
- Knapper har hvit flate med en 2 px mørkere underkant som gir litt dybde.
- Avrunding: 6 px på knapper og felt, 10 px på dialoger og flytende felt, 4 px på indre elementer og 12 px øverst på mobilpanelet.
- Overganger: 120 ms på trykk, 200 ms på dialoger og 300 ms på mobilpanelet. `prefers-reduced-motion` slår av alle overganger.
