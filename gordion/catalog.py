"""NASA Exoplanet Archive inputs for population-wide Gordion examples."""

from __future__ import annotations

import csv
import io
import os
import stat
import tempfile
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from tdpy.verbosity import print

from .paths import get_data_path


ARCHIVE_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
ARCHIVE_QUERY = (
    "select pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass,pl_bmassjlim,pl_radjlim,"
    "pl_orbperlim,st_masslim "
    "from pscomppars where pl_bmassj is not null and pl_radj is not null"
)


@dataclass(frozen=True)
class ExoplanetRecord:
    """A catalog row with mass, radius, orbit, and host-star mass."""

    name: str
    host_name: str
    mass_jupiter: float
    radius_jupiter: float
    mass_provenance: str
    period_days: float | None
    host_mass_solar: float | None
    mass_limit_flag: int | None = None
    radius_limit_flag: int | None = None
    period_limit_flag: int | None = None
    host_mass_limit_flag: int | None = None


def _limit_flag(row: dict, column: str) -> int | None:
    value = row.get(column)
    if value is None or not value.strip():
        return None
    try:
        flag = float(value)
    except ValueError as error:
        raise ValueError(f"{column} must be a valid limit flag") from error
    if not isfinite(flag) or flag not in (-1.0, 0.0, 1.0):
        raise ValueError(f"{column} must be a valid limit flag")
    return int(flag)


def fetch_confirmed_exoplanets(*, refresh: bool = False,
                               cache_path: str | Path | None = None) -> list[ExoplanetRecord]:
    """Load catalog planets with finite positive mass and radius.

    The first call downloads one NASA Exoplanet Archive TAP CSV snapshot. Later
    calls use the retained CSV unless ``refresh=True``. A planet's mass
    provenance is preserved because some catalog masses are minimum masses.
    Unusable orbital periods and host-star masses remain unknown.
    """

    path = Path(cache_path) if cache_path is not None else get_data_path() / "exoplanet_archive" / "planetary_systems.csv"
    downloading = refresh or not path.is_file()
    if downloading:
        url = f"{ARCHIVE_TAP_URL}?{urlencode({'query': ARCHIVE_QUERY, 'format': 'csv'})}"
        print(f"Reading from {url}...")
        request = Request(url, headers={"User-Agent": "Gordion dark-matter phase-space example"})
        with urlopen(request, timeout=90) as response:
            content = response.read().decode("utf-8")
    else:
        print(f"Reading from {path}...")
        content = path.read_text(encoding="utf-8")

    reader = csv.DictReader(io.StringIO(content), strict=True)
    if reader.fieldnames and len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError("Catalog contains duplicate columns")
    required = {"pl_name", "pl_bmassj", "pl_radj", "pl_orbper", "st_mass"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Catalog is missing required planet name, mass, radius, period, or host-mass columns")
    records = []
    seen_names = set()
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Catalog row at line {reader.line_num} has missing or surplus fields")
        mass_limit = _limit_flag(row, "pl_bmassjlim")
        radius_limit = _limit_flag(row, "pl_radjlim")
        period_limit = _limit_flag(row, "pl_orbperlim")
        host_mass_limit = _limit_flag(row, "st_masslim")
        if mass_limit in (-1, 1) or radius_limit in (-1, 1):
            continue
        try:
            mass = float(row["pl_bmassj"])
            radius = float(row["pl_radj"])
        except (TypeError, ValueError):
            continue
        if not isfinite(mass) or not isfinite(radius) or min(mass, radius) <= 0.0:
            continue
        name = row["pl_name"]
        if not name or not name.strip():
            raise ValueError("Each retained row must have a nonblank planet name")
        identity = name.strip()
        if identity in seen_names:
            raise ValueError(f"Duplicate planet name in catalog: {name}")
        seen_names.add(identity)
        try:
            period = float(row["pl_orbper"])
        except (TypeError, ValueError):
            period = None
        try:
            host_mass = float(row["st_mass"])
        except (TypeError, ValueError):
            host_mass = None
        if period is not None and (not isfinite(period) or period <= 0.0 or period_limit in (-1, 1)):
            period = None
        if host_mass is not None and (not isfinite(host_mass) or host_mass <= 0.0 or host_mass_limit in (-1, 1)):
            host_mass = None
        records.append(ExoplanetRecord(
            name=name,
            host_name=row.get("hostname", ""),
            mass_jupiter=mass,
            radius_jupiter=radius,
            mass_provenance=row.get("pl_bmassprov", "unknown"),
            period_days=period,
            host_mass_solar=host_mass,
            mass_limit_flag=mass_limit,
            radius_limit_flag=radius_limit,
            period_limit_flag=period_limit,
            host_mass_limit_flag=host_mass_limit,
        ))
    if not records:
        raise ValueError("No catalog rows have finite positive mass and radius not flagged as limits")
    if downloading:
        destination = path.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            print(f"Writing to {path}...")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                             prefix=f".{destination.name}.", delete=False) as output:
                temporary_path = output.name
                print(f"Writing to {temporary_path}...")
                if destination.exists():
                    os.chmod(temporary_path, stat.S_IMODE(destination.stat().st_mode))
                output.write(content)
            os.replace(temporary_path, destination)
        except BaseException:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise
    return records