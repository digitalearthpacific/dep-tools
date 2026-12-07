"""Generic task generator for Digital Earth Pacific processing workflows.

Command line::

    dep-print-tasks --years 2025 --regions FJI --version 1.0.0
    dep-print-tasks --datetime-period 2025-01/2025-06 --regions FJI,TON --aoi gmw.parquet
    dep-print-tasks --years 2025 --source-stac-collection dep_s2_geomad --regions FJI
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from itertools import product
import json
import sys
import threading
from typing import Annotated, Any

import boto3
import geopandas as gpd
import numpy as np
import pandas as pd
import pystac_client
from pystac_client.stac_api_io import StacApiIO
import rustac
from shapely import STRtree
import typer

from odc.geo import Geometry

from .aws import get_s3_bucket_region, object_exists
from .grids import PACIFIC_EPSG, get_tiles, grid
from .namers import S3ItemPath
from .stac_utils import (
    _DURATION_RE,
    _period_bounds,
    is_duration_period,
    period_to_rfc3339_interval,
)
from .utils import bbox_across_180

DEFAULT_DEP_STAC_URL = "https://stac.digitalearthpacific.org"


class OutputFormat(str, Enum):
    tasks = "tasks"
    tile_ids = "tile-ids"


class Frequency(str, Enum):
    annual = "annual"
    semiannual = "semiannual"
    quarterly = "quarterly"
    monthly = "monthly"


def format_tile_id(tile_id: list[str | int] | tuple[str | int, ...] | str) -> str:
    """Normalize a tile identifier to zero-padded underscore form (e.g. `064_020`)."""
    if isinstance(tile_id, (list, tuple)):
        parts = list(tile_id)
    elif "," in tile_id:
        parts = tile_id.split(",")
    elif "_" in tile_id:
        parts = tile_id.split("_")
    else:
        parts = [tile_id]

    formatted = [
        str(p).strip().zfill(3) if str(p).strip().isnumeric() else str(p).strip()
        for p in parts
    ]
    return "_".join(formatted)


def parse_years(years: str) -> list[str]:
    """Parse a year, year range (`2020-2025` or `2020_2025`), or comma-separated list."""
    result: list[str] = []
    for token in (t.strip() for t in years.split(",") if t.strip()):
        sep = "-" if "-" in token else ("_" if "_" in token else None)
        if sep is None:
            if not token.isdigit():
                raise ValueError(f"{years!r} is not a valid value for --years")
            result.append(token)
        else:
            parts = token.split(sep)
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                raise ValueError(f"{years!r} is not a valid value for --years")
            start, end = int(parts[0]), int(parts[1])
            if start > end:
                raise ValueError(f"{years!r} has start year after end year")
            result.extend(str(y) for y in range(start, end + 1))
    if not result:
        raise ValueError(f"{years!r} is not a valid value for --years")
    return result


def expand_years_with_frequency(years: list[str], frequency: Frequency) -> list[str]:
    """Expand a list of years into `odc-stats` duration period strings."""
    periods: list[str] = []
    for y in years:
        if frequency == Frequency.annual:
            periods.append(f"{y}--P1Y")
        elif frequency == Frequency.semiannual:
            periods.extend([f"{y}-01--P6M", f"{y}-07--P6M"])
        elif frequency == Frequency.quarterly:
            periods.extend([f"{y}-{m:02d}--P3M" for m in (1, 4, 7, 10)])
        elif frequency == Frequency.monthly:
            periods.extend([f"{y}-{m:02d}--P1M" for m in range(1, 13)])
    return periods


def parse_datetime_periods(datetime_period: str) -> list[str]:
    """Parse one or more comma-separated period strings.

    - `odc-stats` / ISO duration strings (`2023-01--P6M`, `2023-01/P6M`,
      `2023-01_P6M`) are validated and normalized to canonical `odc-stats` form
      (`2023-01--P6M`), which is safe for filenames and S3 paths.
    - Other ISO periods (`2025-01/2025-06`, `2025Q1`, `2025-03`) are expanded
      to RFC 3339 intervals (`<start>Z/<end>Z`).
    """
    periods: list[str] = []
    for token in (t.strip() for t in datetime_period.split(",") if t.strip()):
        try:
            _period_bounds(token)
        except Exception as exc:
            raise ValueError(f"{token!r} is not a valid ISO datetime period") from exc
        if is_duration_period(token):
            m = _DURATION_RE.match(token)
            assert m is not None
            start_str, years, months, weeks, days = m.groups()
            dur = "P" + "".join(
                f"{val}{unit}"
                for val, unit in (
                    (years, "Y"),
                    (months, "M"),
                    (weeks, "W"),
                    (days, "D"),
                )
                if val
            )
            periods.append(f"{start_str}--{dur}")
        else:
            periods.append(period_to_rfc3339_interval(token))
    if not periods:
        raise ValueError(
            f"{datetime_period!r} is not a valid value for --datetime-period"
        )
    return periods


def _read_vector(path_or_url: str) -> gpd.GeoDataFrame:
    if path_or_url.lower().endswith(".parquet"):
        return gpd.read_parquet(path_or_url)
    return gpd.read_file(path_or_url)


def _country_geometries(country_codes: list[str]) -> gpd.GeoDataFrame:
    return pd.concat(
        [
            gpd.read_file(
                f"https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_{code}.gpkg",
                layer="ADM_ADM_0",
            )
            for code in country_codes
        ],
        ignore_index=True,
    )


def _load_grid_tiles(
    regions: str,
    tile_buffer_kms: float,
    resolution: int,
    aoi: str | None,
) -> list[str]:
    country_codes = (
        None
        if regions.upper() == "ALL"
        else [c.strip() for c in regions.split(",") if c.strip()]
    )
    buffer_m = tile_buffer_kms * 1000.0
    if country_codes is not None:
        geoms = _country_geometries(country_codes)
        gridspec = grid(resolution=resolution)
        geo_dict = geoms.to_crs(PACIFIC_EPSG).simplify(0.1).to_frame().to_geo_dict()
        geometry = Geometry(geo_dict, crs=PACIFIC_EPSG).buffer(buffer_m)
        tiles = list(gridspec.tiles_from_geopolygon(geopolygon=geometry))
    else:
        tiles = list(
            get_tiles(
                country_codes=None,
                buffer_distance=buffer_m,
                resolution=resolution,
            )
        )

    if aoi is not None:
        aoi_gdf = _read_vector(aoi).to_crs(PACIFIC_EPSG)
        tree = STRtree(aoi_gdf.geometry.values)
        tiles = [
            t
            for t in tiles
            if len(
                tree.query(
                    t[1].geographic_extent.to_crs(PACIFIC_EPSG).geom,
                    predicate="intersects",
                )
            )
            > 0
        ]

    return [format_tile_id(t[0]) for t in tiles]


def _extract_tile_id_from_item(item: dict[str, Any], collection: str | None) -> str:
    props = item.get("properties") or {}
    if props.get("dep:tile_id"):
        return format_tile_id(str(props["dep:tile_id"]))
    item_id = str(item["id"])
    if collection:
        item_id = item_id.removeprefix(f"{collection}_")
    # Strip trailing time token (e.g. _2025) if present
    stem = item_id.rsplit("_", 1)[0] if "_" in item_id else item_id
    return format_tile_id(stem)


def _tiles_from_source_stac(
    catalog_url: str,
    collection: str | None,
    time_value: str,
    regions: str,
    aoi: str | None,
) -> list[str]:
    """Query an upstream STAC API or stac-geoparquet file for tile IDs."""
    intersects_geoms: list[Any] = []
    if aoi is not None:
        aoi_gdf = _read_vector(aoi).to_crs("EPSG:4326")
        intersects_geoms.append(aoi_gdf.geometry.union_all().simplify(0.0015))
    elif regions.upper() != "ALL":
        codes = [c.strip() for c in regions.split(",") if c.strip()]
        for code in codes:
            geom = _country_geometries([code]).geometry.union_all().simplify(0.0015)
            intersects_geoms.append(geom)

    stac_datetime = (
        period_to_rfc3339_interval(time_value)
        if is_duration_period(time_value)
        else time_value
    )
    tile_ids: set[str] = set()
    if catalog_url.lower().endswith(".parquet"):
        client = rustac.DuckdbClient()
        search_geoms = intersects_geoms or [None]
        for geom in search_geoms:
            kwargs: dict[str, Any] = {"datetime": stac_datetime}
            if collection:
                kwargs["collections"] = [collection]
            if geom is not None:
                kwargs["intersects"] = geom.__geo_interface__
            for item in client.search(catalog_url, **kwargs):
                tile_ids.add(_extract_tile_id_from_item(item, collection))
        return sorted(tile_ids)

    if not collection:
        raise ValueError(
            "--source-stac-collection is required when querying a STAC API catalog"
        )
    catalogue = pystac_client.Client.open(
        catalog_url, stac_io=StacApiIO(timeout=(10, 30), max_retries=0)
    )
    if not intersects_geoms and regions.upper() == "ALL":
        search_geoms = [None]
    else:
        search_geoms = intersects_geoms

    for geom in search_geoms:
        kwargs = {
            "collections": [collection],
            "datetime": stac_datetime,
            "fields": {"include": ["id", "properties.dep:tile_id"]},
            "limit": 1000,
        }
        if geom is not None:
            kwargs["intersects"] = geom
        for item in catalogue.search(**kwargs).items_as_dicts():
            tile_ids.add(_extract_tile_id_from_item(item, collection))
    return sorted(tile_ids)


def _filter_concurrent(
    items: list, predicate, max_workers: int, limit: int | None = None
) -> list:
    """Filter `items` concurrently, preserving order and stopping early at `limit`."""
    kept: set[int] = set()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(predicate, item): idx for idx, item in enumerate(items)
        }
        for future in as_completed(futures):
            if future.result():
                kept.add(futures[future])
                if limit is not None and len(kept) >= limit:
                    for pending in futures:
                        pending.cancel()
                    break
    return [items[idx] for idx in sorted(kept)]


def _filter_existing_s3(
    tasks: list[dict[str, str]],
    time_key: str,
    output_bucket: str,
    sensor: str,
    dataset_id: str,
    version: str,
    output_prefix: str | None,
    limit: int | None,
) -> list[dict[str, str]]:
    aws_region = get_s3_bucket_region(output_bucket)
    full_path_prefix = f"https://{output_bucket}.s3.{aws_region}.amazonaws.com/"
    thread_local = threading.local()

    def _is_missing(task: dict[str, str]) -> bool:
        if not hasattr(thread_local, "client"):
            thread_local.client = boto3.client("s3")
        itempath = S3ItemPath(
            bucket=output_bucket,
            sensor=sensor,
            dataset_id=dataset_id,
            version=version,
            time=str(task[time_key]),
            full_path_prefix=full_path_prefix,
        )
        stac_path = itempath.stac_path(task["tile-id"].split("_"))
        if output_prefix is not None:
            stac_path = f"{output_prefix.rstrip('/')}/{stac_path.lstrip('/')}"
        return not object_exists(output_bucket, stac_path, client=thread_local.client)

    return _filter_concurrent(tasks, _is_missing, max_workers=50, limit=limit)


def _filter_stac_has_data(
    tasks: list[dict[str, str]],
    time_key: str,
    catalog_url: str,
    collection: str,
    resolution: int,
    limit: int | None,
) -> list[dict[str, str]]:
    """Keep only tasks whose tile/period has at least one item in a STAC API."""
    gridspec = grid(resolution=resolution)
    thread_local = threading.local()

    def _has_data(task: dict[str, str]) -> bool:
        if not hasattr(thread_local, "client"):
            thread_local.client = pystac_client.Client.open(
                catalog_url, stac_io=StacApiIO(timeout=(10, 30), max_retries=0)
            )
        tile_index = tuple(int(i) for i in task["tile-id"].split("_"))
        geobox = gridspec.tile_geobox(tile_index)
        bbox = bbox_across_180(geobox)
        bboxes = bbox if isinstance(bbox, tuple) else (bbox,)
        tval = task[time_key]
        stac_datetime = (
            period_to_rfc3339_interval(tval) if is_duration_period(tval) else tval
        )
        search_kwargs = dict(
            collections=[collection], datetime=stac_datetime, max_items=1
        )
        return any(
            len(list(thread_local.client.search(bbox=b, **search_kwargs).items())) > 0
            for b in bboxes
        )

    return _filter_concurrent(tasks, _has_data, max_workers=20, limit=limit)


def _nonempty(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def generate_tasks(
    *,
    years: str | None = None,
    datetime_period: str | None = None,
    frequency: Frequency | None = None,
    version: str | None = None,
    regions: str = "ALL",
    tiles: str | None = None,
    tile_buffer_kms: float = 0.0,
    resolution: int = 10,
    aoi: str | None = None,
    source_stac_collection: str | None = None,
    source_stac_catalog: str = DEFAULT_DEP_STAC_URL,
    check_stac_catalog: str | None = None,
    check_stac_collection: str | None = None,
    output_bucket: str | None = None,
    sensor: str | None = None,
    dataset_id: str | None = None,
    output_prefix: str | None = None,
    overwrite: bool = False,
    limit: int | None = None,
) -> list[dict[str, str]]:
    """Build a list of DEP processing tasks as JSON-serializable dicts."""
    years = _nonempty(years)
    datetime_period = _nonempty(datetime_period)
    version = _nonempty(version)
    tiles = _nonempty(tiles)
    aoi = _nonempty(aoi)
    source_stac_collection = _nonempty(source_stac_collection)
    check_stac_catalog = _nonempty(check_stac_catalog)
    check_stac_collection = _nonempty(check_stac_collection)
    output_bucket = _nonempty(output_bucket)
    sensor = _nonempty(sensor)
    dataset_id = _nonempty(dataset_id)
    output_prefix = _nonempty(output_prefix)

    if bool(years) == bool(datetime_period):
        raise ValueError("Specify exactly one of --years or --datetime-period")
    if frequency is not None and years is None:
        raise ValueError("--frequency can only be used with --years")
    if bool(check_stac_catalog) != bool(check_stac_collection):
        raise ValueError(
            "--check-stac-catalog and --check-stac-collection must be provided together"
        )

    if years is not None:
        parsed_years = parse_years(years)
        if frequency is not None:
            time_key = "dt-period"
            time_values = expand_years_with_frequency(parsed_years, frequency)
        else:
            time_key = "year"
            time_values = parsed_years
    else:
        time_key = "dt-period"
        time_values = parse_datetime_periods(datetime_period)  # type: ignore[arg-type]

    tasks: list[dict[str, str]] = []
    if tiles is not None:
        tile_ids = [format_tile_id(t) for t in tiles.split(";") if t.strip()]
        pairs = list(product(tile_ids, time_values))
    elif source_stac_collection is not None or source_stac_catalog.lower().endswith(
        ".parquet"
    ):
        pairs = []
        for tval in time_values:
            for tid in _tiles_from_source_stac(
                catalog_url=source_stac_catalog,
                collection=source_stac_collection,
                time_value=tval,
                regions=regions,
                aoi=aoi,
            ):
                pairs.append((tid, tval))
    else:
        tile_ids = _load_grid_tiles(
            regions=regions,
            tile_buffer_kms=tile_buffer_kms,
            resolution=resolution,
            aoi=aoi,
        )
        pairs = list(product(tile_ids, time_values))

    for tile_id, tval in pairs:
        task: dict[str, str] = {"tile-id": tile_id, time_key: tval}
        if version is not None:
            task["version"] = version
        tasks.append(task)

    if not overwrite and output_bucket is not None:
        if not (sensor and dataset_id and version):
            raise ValueError(
                "--sensor, --dataset-id, and --version are required when checking existing outputs in --output-bucket"
            )
        s3_limit = None if check_stac_catalog else limit
        tasks = _filter_existing_s3(
            tasks=tasks,
            time_key=time_key,
            output_bucket=output_bucket,
            sensor=sensor,
            dataset_id=dataset_id,
            version=version,
            output_prefix=output_prefix,
            limit=s3_limit,
        )

    if check_stac_catalog and check_stac_collection:
        tasks = _filter_stac_has_data(
            tasks=tasks,
            time_key=time_key,
            catalog_url=check_stac_catalog,
            collection=check_stac_collection,
            resolution=resolution,
            limit=limit,
        )

    if limit is not None:
        tasks = tasks[:limit]

    return tasks


def main(
    years: Annotated[
        str | None,
        typer.Option(
            help="Year, range (`2020-2025`), or comma-separated list. Mutually exclusive with --datetime-period."
        ),
    ] = None,
    datetime_period: Annotated[
        str | None,
        typer.Option(
            "--datetime-period",
            help="ISO or odc-stats period(s), e.g. `2023-01--P6M`, `2025-01/2025-06`, `2025Q1`, or comma-separated list. Mutually exclusive with --years.",
        ),
    ] = None,
    frequency: Annotated[
        Frequency | None,
        typer.Option(
            help="Split --years into odc-stats `dt-period` bins (`annual`, `semiannual`, `quarterly`, `monthly`)."
        ),
    ] = None,
    version: Annotated[
        str | None,
        typer.Option(help="Product version string (e.g. `1.0.0`)."),
    ] = None,
    regions: Annotated[
        str,
        typer.Option(
            help="Comma-separated GADM country codes (e.g. `FJI,TON`) or `ALL`."
        ),
    ] = "ALL",
    tiles: Annotated[
        str | None,
        typer.Option(
            help="Explicit semicolon-separated tile IDs (e.g. `64,20;65,20` or `064_020;065_020`)."
        ),
    ] = None,
    tile_buffer_kms: Annotated[
        float,
        typer.Option(
            help="Coastline buffer in km around regions when generating grid tiles."
        ),
    ] = 0.0,
    resolution: Annotated[
        int,
        typer.Option(help="Pacific grid resolution in metres (`10` or `30`)."),
    ] = 10,
    aoi: Annotated[
        str | None,
        typer.Option(
            help="Path or URL to a vector mask (GeoJSON, GPKG, GeoParquet) to intersect tiles with."
        ),
    ] = None,
    source_stac_collection: Annotated[
        str | None,
        typer.Option(
            help="Upstream STAC collection ID to derive tiles from (e.g. `dep_s2_geomad`)."
        ),
    ] = None,
    source_stac_catalog: Annotated[
        str,
        typer.Option(help="Upstream STAC API URL or `.parquet` stac-geoparquet index."),
    ] = DEFAULT_DEP_STAC_URL,
    check_stac_catalog: Annotated[
        str | None,
        typer.Option(
            help="STAC API URL to verify each tile has source data (`max_items=1`), skipping empty tiles (e.g. open ocean)."
        ),
    ] = None,
    check_stac_collection: Annotated[
        str | None,
        typer.Option(
            help="Collection ID in --check-stac-catalog (e.g. `sentinel-2-l2a`)."
        ),
    ] = None,
    output_bucket: Annotated[
        str | None,
        typer.Option(
            "--output-bucket",
            "--bucket",
            help="S3 bucket to check for existing outputs.",
        ),
    ] = None,
    sensor: Annotated[
        str | None,
        typer.Option(
            help="Product sensor code for S3 output path checks (e.g. `s2`, `s1`, `ls`)."
        ),
    ] = None,
    dataset_id: Annotated[
        str | None,
        typer.Option(
            help="Product dataset ID for S3 output path checks (e.g. `geomad`, `mangroves`)."
        ),
    ] = None,
    output_prefix: Annotated[
        str | None,
        typer.Option(
            help="Optional S3 key prefix prepended before the standard item path."
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Include tasks even if their STAC item already exists in --output-bucket."
        ),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(help="Maximum number of tasks to emit."),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option(
            "--format",
            help="Output JSON shape: `tasks` (dicts) or `tile-ids` (list of strings).",
        ),
    ] = OutputFormat.tasks,
) -> None:
    """Print a JSON list of DEP processing tasks to stdout (for Argo Workflows `withParam`)."""
    try:
        tasks = generate_tasks(
            years=years,
            datetime_period=datetime_period,
            frequency=frequency,
            version=version,
            regions=regions,
            tiles=tiles,
            tile_buffer_kms=tile_buffer_kms,
            resolution=resolution,
            aoi=aoi,
            source_stac_collection=source_stac_collection,
            source_stac_catalog=source_stac_catalog,
            check_stac_catalog=check_stac_catalog,
            check_stac_collection=check_stac_collection,
            output_bucket=output_bucket,
            sensor=sensor,
            dataset_id=dataset_id,
            output_prefix=output_prefix,
            overwrite=overwrite,
            limit=limit,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output_format == OutputFormat.tile_ids:
        payload: Any = list(dict.fromkeys(t["tile-id"] for t in tasks))
    else:
        payload = tasks

    json.dump(payload, sys.stdout)


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
