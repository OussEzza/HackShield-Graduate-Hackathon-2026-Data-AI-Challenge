"""Adapter for loading VehiDE VIA JSON annotations when the dataset is installed locally."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VehiDEAnnotationStats:
    """Summary statistics parsed from a VehiDE VIA JSON annotation file."""

    annotation_file: str
    image_count: int
    region_count: int
    class_counts: dict[str, int]


def inspect_vehide_annotations(annotation_path: Path) -> VehiDEAnnotationStats:
    """Parse a VehiDE VIA JSON file without assuming images are committed to Git.

    VehiDE is distributed separately via Kaggle (Apache 2.0) per data/vehide/README.md.
    """
    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Fichier d'annotations VehiDE introuvable: {annotation_path}. "
            "Voir data/vehide/README.md pour le telechargement local."
        )

    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    class_counts: dict[str, int] = {}
    region_count = 0

    for entry in payload.values():
        regions = entry.get("regions", [])
        regions_iter = regions.values() if isinstance(regions, dict) else regions
        for region in regions_iter:
            region_count += 1
            attrs = region.get("region_attributes", {})
            label = str(attrs.get("class") or attrs.get("damage") or "unknown")
            class_counts[label] = class_counts.get(label, 0) + 1

    return VehiDEAnnotationStats(
        annotation_file=annotation_path.name,
        image_count=len(payload),
        region_count=region_count,
        class_counts=class_counts,
    )
