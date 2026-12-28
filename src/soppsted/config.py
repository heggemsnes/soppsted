"""Paths, species, extents and the training split that the rest of the pipeline shares."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"


@dataclass(frozen=True)
class SpeciesConfig:
    slug: str
    norwegian_name: str
    scientific_name: str
    gbif_taxon_key: int
    season_start_doy: int
    season_end_doy: int
    detectability: float = 0.65  # Field detectability given fruiting (used in Bayesian spot occupancy)
    fruitbody_persistence_days: int = 12  # Short (steinsopp ~6d) vs long (kantarell/traktkantarell ~18d)


TARGET_SPECIES: tuple[SpeciesConfig, ...] = (
    SpeciesConfig(
        slug="kantarell",
        norwegian_name="Kantarell",
        scientific_name="Cantharellus cibarius",
        gbif_taxon_key=5249504,
        season_start_doy=165,  # mid-June
        season_end_doy=315,    # mid-Nov
        detectability=0.80,
        fruitbody_persistence_days=18,
    ),
    SpeciesConfig(
        slug="steinsopp",
        norwegian_name="Steinsopp",
        scientific_name="Boletus edulis",
        gbif_taxon_key=5954958,
        season_start_doy=190,  # early July
        season_end_doy=295,    # late Oct
        detectability=0.72,
        fruitbody_persistence_days=6,
    ),
    SpeciesConfig(
        slug="traktkantarell",
        norwegian_name="Traktkantarell",
        scientific_name="Craterellus tubaeformis",
        gbif_taxon_key=2554536,
        season_start_doy=215,  # early Aug
        season_end_doy=335,    # early Dec
        detectability=0.70,
        fruitbody_persistence_days=20,
    ),
    SpeciesConfig(
        slug="blek_piggsopp",
        norwegian_name="Blek piggsopp",
        scientific_name="Hydnum repandum",
        gbif_taxon_key=2554716,
        season_start_doy=195,  # mid-July
        season_end_doy=320,    # mid-Nov
        detectability=0.68,
        fruitbody_persistence_days=14,
    ),
    SpeciesConfig(
        slug="svart_trompetsopp",
        norwegian_name="Svart trompetsopp",
        scientific_name="Craterellus cornucopioides",
        gbif_taxon_key=2554662,
        season_start_doy=200,  # late July
        season_end_doy=310,    # early Nov
        detectability=0.45,    # Famously camouflaged against dark litter!
        fruitbody_persistence_days=14,
    ),
    SpeciesConfig(
        slug="gul_trompetsopp",
        norwegian_name="Gul trompetsopp",
        scientific_name="Craterellus lutescens",
        gbif_taxon_key=8871787,
        season_start_doy=210,  # late July
        season_end_doy=325,    # late Nov
        detectability=0.65,
        fruitbody_persistence_days=18,
    ),
    SpeciesConfig(
        slug="rimsopp",
        norwegian_name="Rimsopp",
        scientific_name="Cortinarius caperatus",
        gbif_taxon_key=2529415,
        season_start_doy=200,  # late July
        season_end_doy=305,    # early Nov
        detectability=0.70,
        fruitbody_persistence_days=8,
    ),
    SpeciesConfig(
        slug="granmatriske",
        norwegian_name="Granmatriske",
        scientific_name="Lactarius deterrimus",
        gbif_taxon_key=7925734,
        season_start_doy=200,  # late July
        season_end_doy=310,    # early Nov
        detectability=0.72,
        fruitbody_persistence_days=9,
    ),
    # Species 9-16. Append only: `species_idx` in the timing model is the position in this tuple.
    SpeciesConfig(
        slug="brunskrubb",
        norwegian_name="Brunskrubb",
        scientific_name="Leccinum scabrum",
        gbif_taxon_key=9141390,
        season_start_doy=175,
        season_end_doy=300,
        detectability=0.72,
        fruitbody_persistence_days=7,
    ),
    SpeciesConfig(
        slug="rodskrubb",
        norwegian_name="Rødskrubb",
        scientific_name="Leccinum versipelle",
        gbif_taxon_key=2524490,
        season_start_doy=180,
        season_end_doy=295,
        detectability=0.75,
        fruitbody_persistence_days=7,
    ),
    SpeciesConfig(
        slug="rodgul_piggsopp",
        norwegian_name="Rødgul piggsopp",
        scientific_name="Hydnum rufescens",
        gbif_taxon_key=2544165,
        season_start_doy=195,
        season_end_doy=325,
        detectability=0.65,
        fruitbody_persistence_days=14,
    ),
    SpeciesConfig(
        slug="sandsopp",
        norwegian_name="Sandsopp",
        scientific_name="Suillus variegatus",
        gbif_taxon_key=9043861,
        season_start_doy=185,
        season_end_doy=305,
        detectability=0.72,
        fruitbody_persistence_days=8,
    ),
    SpeciesConfig(
        slug="smorsopp",
        norwegian_name="Smørsopp",
        scientific_name="Suillus luteus",
        gbif_taxon_key=7777157,
        season_start_doy=185,
        season_end_doy=310,
        detectability=0.72,
        fruitbody_persistence_days=7,
    ),
    SpeciesConfig(
        slug="furumatriske",
        norwegian_name="Furumatriske",
        scientific_name="Lactarius deliciosus",
        gbif_taxon_key=5248629,
        season_start_doy=195,
        season_end_doy=315,
        detectability=0.70,
        fruitbody_persistence_days=9,
    ),
    SpeciesConfig(
        slug="faresopp",
        norwegian_name="Fåresopp",
        scientific_name="Albatrellus ovinus",
        gbif_taxon_key=2551823,
        season_start_doy=195,
        season_end_doy=310,
        detectability=0.74,
        fruitbody_persistence_days=12,
    ),
    SpeciesConfig(
        slug="blomkalsopp",
        norwegian_name="Blomkålsopp",
        scientific_name="Sparassis crispa",
        gbif_taxon_key=2550247,
        season_start_doy=205,
        season_end_doy=315,
        detectability=0.78,
        fruitbody_persistence_days=16,
    ),
)

# Terrestrial/soil-dwelling macrofungi orders ONLY (strictly excludes wood-decay polypores!)
TERRESTRIAL_BG_ORDERS: dict[str, int] = {
    "Boletales": 1063,
    "Russulales": 1144,
    "Cantharellales": 1300,
    "Agaricales": 1499,
}

# Key Norwegian ectomycorrhizal host tree species (for AlphaEarth deciduous/conifer host classifier)
HOST_TREE_GROUPS: dict[str, tuple[str, list[int]]] = {
    "eik": ("Eik (Quercus)", [2878688, 2879737]),       # Quercus robur, Q. petraea
    "bok": ("Bøk (Fagus)", [2882316]),                  # Fagus sylvatica
    "hassel": ("Hassel (Corylus)", [2875979]),          # Corylus avellana
    "bjork": ("Bjørk (Betula)", [9118014, 5331916]),    # Betula pubescens, B. pendula
    "gran": ("Gran (Picea)", [5284884]),                # Picea abies
    "furu": ("Furu (Pinus)", [5285637]),                # Pinus sylvestris
}


@dataclass(frozen=True)
class RegionConfig:
    """A box in EPSG:25833 (EUREF89 UTM zone 33N), in metres."""

    name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int


# The weather mesh is denser inside these two. Never change them: the boxes decide which weather cells exist, and
# every timing file refers to the 626 cells by position.
REGIONS: dict[str, RegionConfig] = {
    "oslomarka": RegionConfig(name="oslomarka", xmin=236000, ymin=6618000, xmax=292000, ymax=6686000),
    "sondeled": RegionConfig(name="sondeled", xmin=136000, ymin=6510000, xmax=176000, ymax=6550000),
}

# National training extent: ALL of mainland Norway, Lindesnes to Nordkapp and Vardø.
# The polygon follows Norway's bend to the north-east. Always query GBIF with country=NO as well.
NATIONAL_TRAIN_BBOX = (4.5, 57.9, 31.3, 71.25)
NATIONAL_TRAIN_WKT = (
    "POLYGON((4.5 57.9, 12.5 57.9, 13.3 61.0, 13.3 63.2, 15.0 64.0, 15.0 65.2, 17.0 66.0, 17.0 67.0, "
    "20.6 68.3, 26.2 68.3, 29.5 68.8, 31.3 69.3, 31.3 71.25, 19.0 71.25, 11.0 68.2, 9.0 65.0, "
    "4.5 62.8, 4.5 57.9))"
)
NATIONAL_UTM33_BOUNDS = (-80000, 6440000, 1120000, 7960000)  # xmin, ymin, xmax, ymax (EPSG:25833)

# The two sectors are fetched and cached separately, so extending one never re-downloads the other.
# They meet at 64.2 N, where the first (southern) data pull ended.
SOUTH_SECTOR_WKT = "POLYGON((4.8 57.95, 13.0 57.95, 13.0 64.2, 4.8 64.2, 4.8 57.95))"
NORTH_SECTOR_LAT = (64.2, 71.3)

# Northern Norway validation zone (Saltfjellet/Helgeland to Finnmark)
NORTH_VALIDATION_MIN_LAT = 65.5
NORTH_VALIDATION_MIN_FINDS = 10

# Zero-shot Geographic Transfer Holdout: East-Agder & Søndeled coastal/inland belt
AGDER_TRANSFER_BBOX = (8.2, 58.30, 9.6, 59.10)  # lon_min, lat_min, lon_max, lat_max

# Strict temporal discipline (frozen BEFORE looking at 2026!)
DATA_START_YEAR = 2017  # Matches AlphaEarth annual embeddings start year (2017-2025)
DATA_END_YEAR = 2025    # Development window: 2017-2025
TRAIN_END_YEAR = 2023   # Temporal dev split: train 2017-2023, val 2024-2025
PROSPECTIVE_YEAR = 2026 # STRICTLY FROZEN untouched prospective test season!
