"""The two steps that have a command of their own. The rest of the pipeline runs with `python -m soppsted.<module>`."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="soppsted", description="Fetch open data and train the models behind soppsted.com")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download observations, weather and terrain, and train the host tree classifier")
    fetch.add_argument("--force", action="store_true", help="download again, even when the files are there")
    train = sub.add_parser("train", help="train the models, and test them on Agder and the frozen 2026 season")
    train.add_argument("--force-enrich", action="store_true", help="look up the map values of every observation again")
    args = parser.parse_args()

    # Imported here, so `--help` does not wait for scikit-learn
    if args.command == "fetch":
        from soppsted.ingest.alphaearth import train_host_tree_classifier
        from soppsted.ingest.gbif_v2 import fetch_national_gbif_v2
        from soppsted.ingest.national_geo import build_national_dtm_and_naturskog
        from soppsted.ingest.weather_national import fetch_national_weather

        fetch_national_gbif_v2(force=args.force)
        build_national_dtm_and_naturskog(force=args.force)
        fetch_national_weather(force=args.force)  # places its northern cells with the terrain above
        train_host_tree_classifier(force=args.force)
    else:
        from soppsted.model_v2 import train_and_evaluate_v2

        train_and_evaluate_v2(force_enrich=args.force_enrich)
