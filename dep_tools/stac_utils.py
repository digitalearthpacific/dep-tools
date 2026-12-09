"""This module contains classes and functions to aid in STAC Item creation."""

from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
from importlib import metadata
import re
import warnings

import antimeridian
import boto3
import numpy as np
from pandas import DataFrame, DateOffset, Period
from PIL import Image
from pystac import Asset, Item, Link, MediaType, read_dict
import pystac_client
import rasterio
from rio_stac.stac import create_stac_item, get_asset_band_fields
from xarray import DataArray, Dataset


import rustac

from .aws import get_s3_bucket_region, object_exists, s3_dump, s3_store
from .namers import GenericItemPath, S3ItemPath
from .processors import Processor
from .stac_geoparquet import PARQUET_MEDIA_TYPE
from .utils import file_info_for_bytes, file_info_for_path

PROCESSING_SCHEMA = "https://stac-extensions.github.io/processing/v1.3.0/schema.json"
FILE_SCHEMA = "https://stac-extensions.github.io/file/v2.1.0/schema.json"

DEFAULT_PROVIDERS = [
    {
        "name": "Digital Earth Pacific",
        "roles": ["producer", "processor"],
        "url": "https://digitalearthpacific.org",
    }
]


def write_source_items(
    items: list[Item | dict], itempath: GenericItemPath, item_id: str
) -> Asset:
    """Write the source `items` as stac-geoparquet next to the outputs and
    return the `source-items` asset for it.

    Written straight to its final location: S3 if `itempath` is an
    :class:`S3ItemPath`, otherwise the local path under `itempath.full_path_prefix`.
    """
    items = [i.to_dict() if isinstance(i, Item) else i for i in items]
    if isinstance(itempath, S3ItemPath):
        key = itempath.path(item_id, "source-items", ext=".parquet").lstrip("/")
        store = s3_store(
            itempath.bucket,
            itempath.region or get_s3_bucket_region(itempath.bucket),
            default_content_type=PARQUET_MEDIA_TYPE,
        )
        rustac.write_sync(key, items, store=store)
    else:
        local = Path(
            itempath.path(item_id, "source-items", ext=".parquet", absolute=True)
        )
        local.parent.mkdir(parents=True, exist_ok=True)
        rustac.write_sync(str(local.resolve()), items)
    return Asset(
        href=itempath.path(item_id, "source-items", ext=".parquet", absolute=True),
        media_type=PARQUET_MEDIA_TYPE,
        roles=["metadata"],
        title="Input STAC Items",
    )


def write_thumbnail(
    data: DataArray,
    itempath: GenericItemPath,
    item_id: str,
    max_size: int = 512,
) -> Asset:
    """Render an RGB or RGBA DataArray to a downsampled PNG thumbnail next to
    the outputs and return the `thumbnail` asset for it.

    Written straight to its final location: S3 if `itempath` is an
    :class:`S3ItemPath`, otherwise the local path under `itempath.full_path_prefix`.
    """
    arr = np.asarray(data.squeeze().values)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(
            f"Thumbnail data must be 3D RGB or RGBA, got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr)
    img.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    if isinstance(itempath, S3ItemPath):
        key = itempath.path(item_id, "thumbnail", ext=".png").lstrip("/")
        s3_dump(
            png_bytes,
            itempath.bucket,
            key,
            client=boto3.client("s3"),
            ContentType=MediaType.PNG,
        )
    else:
        local = Path(itempath.path(item_id, "thumbnail", ext=".png", absolute=True))
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(png_bytes)

    return Asset(
        href=itempath.path(item_id, "thumbnail", ext=".png", absolute=True),
        media_type=MediaType.PNG,
        roles=["thumbnail"],
        title="Thumbnail",
        extra_fields=file_info_for_bytes(png_bytes),
    )


def _processing_from_env() -> tuple[dict[str, str], str | None, str | None, str | None]:
    """Processing extension info from the environment.

    Uses the IMAGE_TAG (e.g. ``ghcr.io/org/repo:1.0.0``), COMMIT, IMAGE_REPO
    (e.g. ``https://github.com/org/repo/tree/<commit>/``), and
    ARGO_WORKFLOW_NAME / PROCESSING_RUN_ID environment variables set in the
    processing container. Unset or empty variables are skipped.

    Returns:
        - ``processing:software``: software name to version, e.g.
          ``{"https://github.com/org/repo": "<commit>",
          "ghcr.io/org/repo": "1.0.0", "dep-tools": "0.7.0"}``. The installed
          dep-tools version is always included.
        - ``processing:version``: the image tag, if there is one.
        - The URL of the source code at the commit (IMAGE_REPO), if set.
        - ``dep:run_id``: the workflow/execution run ID, if set.
    """
    software = {}
    image = os.environ.get("IMAGE_TAG")
    commit = os.environ.get("COMMIT")
    code_url = os.environ.get("IMAGE_REPO") or None
    run_id = (
        os.environ.get("ARGO_WORKFLOW_NAME")
        or os.environ.get("PROCESSING_RUN_ID")
        or None
    )

    if commit:
        # The repo, without any /tree/<commit> suffix, names the code
        repo = code_url.split("/tree/")[0].rstrip("/") if code_url else "commit"
        software[repo] = commit

    version = None
    if image:
        name, _, tag = image.rpartition(":")
        if name and "/" not in tag:  # not a registry port, e.g. host:5000/img
            software[name] = version = tag
        else:
            software["docker-image"] = image

    try:
        software["dep-tools"] = metadata.version("dep-tools")
    except metadata.PackageNotFoundError:
        pass

    return software, version, code_url, run_id


class StacCreator(Processor):
    def __init__(
        self,
        itempath: GenericItemPath,
        collection_url_root: str = "https://stac.staging.digitalearthpacific.io/collections",
        **kwargs,
    ):
        """A :class:`Processor` which creates STAC Items.

        This is a wrapper around :func:`get_stac_item`.

        Args:
            itempath: A :class:`GenericItemPath` used to identify the output.
            collection_url_root: The collections endpoint of the target STAC
                catalog.
            **kwargs: Additional arguments to :func:`get_stac_item`.
        """
        self._itempath = itempath
        self._collection_url_root = collection_url_root
        self._kwargs = kwargs

    def process(
        self,
        data: DataArray | Dataset,
        item_id: str,
        source_items: list[Item | dict] | None = None,
        file_info: dict[str, dict] | None = None,
        band_fields: dict[str, dict] | None = None,
        sample_cog_bytes: bytes | None = None,
    ) -> Item | str:
        """Create the STAC Item for `data`.

        Args:
            data: The data the Item describes.
            item_id: The identifier passed to the itempath.
            source_items: The input STAC Items `data` was made from, see
                :func:`get_stac_item`.
            file_info: Optional per-asset STAC File Info fields (e.g.
                `{"red": {"file:size": ..., "file:checksum": ...}}`), typically
                recorded by :class:`DsCogWriter`.
            band_fields: Optional precomputed band fields (see
                :func:`rio_stac.stac.get_asset_band_fields`) per variable,
                avoiding re-reading written COGs from storage, typically
                recorded by :class:`DsCogWriter`.
            sample_cog_bytes: Optional bytes of one written COG to pass to
                `rio_stac.create_stac_item` in memory instead of re-reading it
                from storage.
        """
        return get_stac_item(
            itempath=self._itempath,
            item_id=item_id,
            data=data,
            source_items=source_items,
            file_info=file_info,
            band_fields=band_fields,
            sample_cog_bytes=sample_cog_bytes,
            collection_url_root=self._collection_url_root,
            **self._kwargs,
        )


def _has_band_fields(fields: dict, with_raster: bool, with_statistics: bool) -> bool:
    """Whether precomputed band `fields` include the fields that `with_raster`
    and `with_statistics` ask for."""
    keys = {key for band in [fields, *fields.get("bands", [])] for key in band}
    return (not with_statistics or "statistics" in keys) and (
        not with_raster or any(key.startswith("raster:") for key in keys)
    )


def get_stac_item(
    itempath: GenericItemPath,
    item_id: str,
    data: DataArray | Dataset,
    collection_url_root: str = "https://stac.staging.digitalearthpacific.io/collections",
    set_geometry_from_input: bool = False,
    asset_overrides: dict[str, dict] | None = None,
    disable_derived_from: bool = False,
    processing: dict[str, str] | None = None,
    source_items: list[Item | dict] | None = None,
    providers: list[dict] | None = None,
    parameters: dict | None = None,
    thumbnail: str | None = None,
    thumbnail_max_size: int = 512,
    file_info: dict[str, dict] | None = None,
    band_fields: dict[str, dict] | None = None,
    sample_cog_bytes: bytes | None = None,
    with_raster: bool = False,
    with_statistics: bool = False,
    **kwargs,
) -> Item:
    """Create a STAC Item.

    This is a wrapper around :func:`rio_stac.create_stac_item` which adds the following
    functionality:

    - It copies information at the "stac_properties" attribute of `data` to the
      properties of the output.
    - The STAC 1.1 band fields are added to each variable's asset, from
      `band_fields` or by reading the written COG: always `data_type`,
      `nodata` and `unit`, with `with_raster=True` also the raster extension
      fields (`raster:scale`, `raster:histogram`, ...), and with
      `with_statistics=True` also `statistics`.
    - The self href of the output is set, using `itempath.stac_path`.
    - Provenance: `processing:datetime` is set to the current UTC time (processing
      extension). The input Items given as `source_items` are written as a
      stac-geoparquet file next to the outputs and added as a `source-items` asset (see
      :func:`write_source_items`).
      `processing:software` records the source repo and commit, the image and
      its tag, and the dep-tools version; `processing:version` is the image tag;
      and a `processing-software` link points at the source code at that commit
      (from the `IMAGE_TAG`, `COMMIT` and `IMAGE_REPO` environment variables,
      see :func:`_processing_from_env`).

    Args:
        itempath: The :class:`ItemPath` for the raster output.
        item_id: The identifier passed to `itempath.path`.
        data: The data for which this item is to be created. Anything at the
            `stac_properties` attribute will be copied to the properties of
            the output.
        collection_url_root: The URL to the collections endpoint where this STAC Item
            belongs.
        set_geometry_from_input: Whether the geometry property should be copied from
            the `stac_properties` attribute of `data`. If this property is missing,
            a warning is emitted and nothing is set.
        asset_overrides: Optional per-asset (variable name) overrides of the
            default asset fields, e.g.
            `{"visual": {"roles": ["visual"], "title": "True colour image"}}`.
            Keys can be any :class:`pystac.Asset` argument (such as `roles`, `title`,
            `media_type`, and `extra_fields`), except `href`. `extra_fields` is
            merged with the generated band fields; a `bands` list is merged
            band by band, e.g. `{"bands": [{"eo:common_name": "red"}, ...]}`.
            The projection, raster and eo extensions are added to
            `item.stac_extensions` by rio-stac when their fields are present.
        disable_derived_from: Set to True to not write the input Items or add
            the `source-items` asset. They are written by default.
        processing: Static processing extension fields describing the product,
            without the `processing:` prefix, e.g.
            `{"lineage": "Annual GeoMAD of Sentinel-2 L2A ...",
            "facility": "Digital Earth Pacific"}`. These are added as
            `processing:lineage` etc., and override values derived from the
            environment.
        source_items: The input STAC Items `data` was made from, as dicts or
            :class:`pystac.Item`. Written as the `source-items` asset unless
            `disable_derived_from` is set.
        providers: The `providers` property. Defaults to Digital Earth Pacific
            as producer and processor; pass `[]` to leave it unset.
        parameters: Optional processing parameters, written as `dep:parameters`.
        thumbnail: Optional variable name in `data` (an RGB or RGBA uint8
            DataArray, e.g. `"visual"`) to render as a downsampled PNG thumbnail
            and attach as the `thumbnail` asset (`roles: ["thumbnail"]`).
        thumbnail_max_size: Maximum width/height in pixels for the thumbnail PNG.
        file_info: Optional per-asset STAC File Info fields (e.g.
            `{"red": {"file:size": ..., "file:checksum": ...}}`), typically
            recorded by :class:`DsCogWriter`.
        band_fields: Optional precomputed band fields (see
            :func:`rio_stac.stac.get_asset_band_fields`) per variable, avoiding
            re-reading written COGs from storage. :class:`DsCogWriter` records
            them when its write function is :func:`write_to_s3`. A COG is
            still read if its fields lack what `with_raster` or
            `with_statistics` ask for.
        sample_cog_bytes: Optional bytes of one written COG to pass to
            :func:`rio_stac.create_stac_item` in memory (for the geometry and
            `proj:*` properties) instead of re-reading it from storage.
        with_raster: Also add the raster extension fields to the band fields.
            `raster:histogram` reads the pixels, which takes extra time.
        with_statistics: Also add `statistics` to the band fields. This reads
            the pixels, which takes extra time.
        **kwargs: Additional arguments to :func:`rio_stac.create_stac_item`.

    Returns:
        A STAC Item.
    """
    properties = {}
    if "stac_properties" in data.attrs:
        # Copying properties or `create_stac_item` modifies them.
        data_properties = data.attrs["stac_properties"].copy()
        properties = (
            json.loads(data_properties.replace("'", '"'))
            if isinstance(data.attrs["stac_properties"], str)
            else data_properties
        )

    assets = {}
    for variable in data:
        full_path = itempath.path(item_id, variable, absolute=True)
        precomputed = (band_fields or {}).get(variable)
        if precomputed and _has_band_fields(precomputed, with_raster, with_statistics):
            asset_band_fields = precomputed
        else:
            with rasterio.open(full_path) as src_dst:
                asset_band_fields = get_asset_band_fields(
                    src_dst, with_raster=with_raster, with_statistics=with_statistics
                )

        override = dict((asset_overrides or {}).get(variable, {}))
        override_extra = override.pop("extra_fields", {})
        asset_file_info = (file_info or {}).get(variable, {})
        asset_args = {
            "media_type": MediaType.COG,
            "roles": ["data"],
            **override,
        }
        extra_fields = {**asset_band_fields, **asset_file_info, **override_extra}
        # TODO: Is this needed? Does dep-tools ever have multi-band COGs?
        if "bands" in asset_band_fields and "bands" in override_extra:
            extra_fields["bands"] = [
                {**generated, **override_band}
                for generated, override_band in zip(
                    asset_band_fields["bands"], override_extra["bands"], strict=True
                )
            ]
        assets[variable] = Asset(
            href=full_path, extra_fields=extra_fields, **asset_args
        )
    stac_id = itempath.basename(item_id)
    collection = itempath.item_prefix
    collection_url = f"{collection_url_root}/{collection}"

    input_datetime = properties.get("datetime", None)
    if input_datetime is not None:
        format_string = (
            "%Y-%m-%dT%H:%M:%S.%fZ" if "." in input_datetime else "%Y-%m-%dT%H:%M:%SZ"
        )
        input_datetime = datetime.strptime(input_datetime, format_string)

    stac_kwargs = dict(
        id=stac_id,
        input_datetime=input_datetime,
        assets=assets,
        with_proj=True,
        properties=properties,
        collection_url=collection_url,
        collection=collection,
        **kwargs,
    )
    if sample_cog_bytes is not None:
        with rasterio.io.MemoryFile(sample_cog_bytes) as mem, mem.open() as src_dst:
            item = create_stac_item(src_dst, **stac_kwargs)
    else:
        an_href = next(iter(assets.values())).href
        item = create_stac_item(an_href, **stac_kwargs)
    if source_items and not disable_derived_from:
        item.add_asset(
            "source-items", write_source_items(source_items, itempath, item_id)
        )
    if thumbnail:
        thumb_da = (
            data[thumbnail]
            if isinstance(data, Dataset) and thumbnail in data
            else (data if isinstance(data, DataArray) else None)
        )
        if thumb_da is not None:
            item.add_asset(
                "thumbnail",
                write_thumbnail(
                    thumb_da, itempath, item_id, max_size=thumbnail_max_size
                ),
            )

    item.properties["processing:datetime"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    item.stac_extensions.append(PROCESSING_SCHEMA)
    if (
        any(
            "file:checksum" in a.extra_fields or "file:size" in a.extra_fields
            for a in item.assets.values()
        )
        and FILE_SCHEMA not in item.stac_extensions
    ):
        item.stac_extensions.append(FILE_SCHEMA)
    software, version, code_url, run_id = _processing_from_env()
    if software:
        item.properties["processing:software"] = software
    if version:
        item.properties["processing:version"] = version
    if run_id:
        item.properties["dep:run_id"] = run_id
    if parameters:
        item.properties["dep:parameters"] = parameters
    item.properties.setdefault(
        "dep:tile_id", itempath._format_item_id(item_id, join_str="_")
    )
    if providers is None:
        item.properties.setdefault("providers", [dict(p) for p in DEFAULT_PROVIDERS])
    elif providers:
        item.properties["providers"] = providers
    for key, value in (processing or {}).items():
        item.properties[f"processing:{key.removeprefix('processing:')}"] = value
    if code_url:
        item.add_link(
            Link(
                "processing-software",
                code_url,
                media_type="text/html",
                title="Source code used for processing",
            )
        )

    if set_geometry_from_input:
        if "stac_geometry" in data.attrs:
            item.geometry = data.attrs["stac_geometry"]
        else:
            warnings.warn(
                "set_geometry_from_input=True, but no geometry found in 'stac_properties' attribute of input data, skipping."
            )

    # rio-stac computes bbox via rasterio.features.bounds, which yields
    # [-180, ..., 180, ...] when a geometry is split across the antimeridian
    # (or an inverted bbox when left unsplit). Recompute with antimeridian so
    # both geometry and bbox adhere to RFC 7946 §3.1.9 / §5.2 (west > east).
    # (antimeridian.bbox only supports polygons.)
    if item.geometry and item.geometry.get("type") in ("Polygon", "MultiPolygon"):
        fixed = antimeridian.fix_geojson(item.geometry, fix_winding=True)
        if fixed["type"] != item.geometry["type"]:
            item.geometry = fixed
        bbox = antimeridian.bbox(fixed)
        # Parts on both sides of the antimeridian that don't touch it aren't
        # seen as crossing, giving a near-global bbox, see
        # https://github.com/gadomski/antimeridian/issues/134 (and the same
        # workaround in utils.bbox_across_180). Nothing here is over 180
        # degrees wide, so that bbox is the wrong way around.
        if bbox[2] - bbox[0] > 180:
            bbox = antimeridian.bbox(fixed, force_over_antimeridian=True)
        item.bbox = bbox

    item.set_self_href(itempath.stac_path(item_id, absolute=True))

    return item


def write_stac_local(item: Item, stac_path: str) -> None:
    """Writes a STAC Item to a local file.

    The item is converted to json with appropriate indentation.

    Args:
        item: A STAC Item.
        stac_path: The output path.
    """
    with open(stac_path, "w") as f:
        json.dump(item.to_dict(), f, indent=4)


def existing_stac_items(possible_ids: list, itempath: S3ItemPath) -> list:
    """Return the list of input IDs which have an existing STAC Item.

    Args:
        possible_ids: Identifiers, each passed as the first argument
            to `itempath.stac_path`.
        itempath: The S3ItemPath which identifies the STAC Items to compare.

    Returns:
        A list of IDs, filtered to those for which a STAC Item already exists.
    """
    return [
        id
        for id in possible_ids
        if object_exists(itempath.bucket, itempath.stac_path(id))
    ]


def remove_items_with_existing_stac(grid: DataFrame, itempath: S3ItemPath) -> DataFrame:
    """Filter a dataframe to only include items which don't have an existing stac output.

    Args:
        grid: A DataFram, whose index corresponds to ids for the given itempath.
        itempath: The :class:`S3ItemPath` used to identify Items.

    Returns:
        The input :class:`DataFrame`, only including rows which don't already
        have a STAC Item (as identified by the dataframe index).
    """
    return grid[~grid.index.isin(existing_stac_items(list(grid.index), itempath))]


_DURATION_RE = re.compile(
    r"^(.+?)(?:--|/|_)P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?$"
)


def is_duration_period(period: str) -> bool:
    """Whether `period` is a `<start>--P<duration>` (or `/P`, `_P`) string."""
    m = _DURATION_RE.match(period.strip())
    return bool(m and any(m.groups()[1:]))


def _period_bounds(period: str) -> tuple[np.datetime64, np.datetime64]:
    """Start and (exclusive) end of an ISO or odc-stats period, as `datetime64[s]`.

    `period` may be:
    - a partial ISO date understood by :class:`pandas.Period`
      (e.g. `"2024"`, `"2024-03"`, `"2024Q1"`, `"2024-03-05"`),
    - an interval of two of them separated by `/`
      (e.g. `"2020/2022"`, `"2024-04/2024-09"`), or
    - an `odc-stats` / ISO duration string
      (e.g. `"2023--P1Y"`, `"2023-01--P6M"`, `"2023-01/P6M"`, `"2023-01_P6M"`,
      `"2023-01-01--P14D"`).
    """
    m = _DURATION_RE.match(period.strip())
    if m and any(m.groups()[1:]):
        start_str, years, months, weeks, days = m.groups()
        start_ts = Period(start_str).start_time
        end_ts = start_ts + DateOffset(
            years=int(years or 0),
            months=int(months or 0),
            weeks=int(weeks or 0),
            days=int(days or 0),
        )
        return (
            start_ts.to_datetime64().astype("datetime64[s]"),
            end_ts.to_datetime64().astype("datetime64[s]"),
        )

    first, _, last = period.partition("/")
    return (
        Period(first).start_time.to_datetime64().astype("datetime64[s]"),
        Period(last or first)
        .end_time.floor("s")
        .to_datetime64()
        .astype("datetime64[s]")
        + np.timedelta64(1, "s"),
    )


def period_to_rfc3339_interval(period: str) -> str:
    """Convert any period accepted by :func:`_period_bounds` into an inclusive
    RFC 3339 STAC datetime interval (`<start>Z/<end>Z`)."""
    start, end_excl = _period_bounds(period)
    end = end_excl - np.timedelta64(1, "s")
    start_s = np.datetime_as_string(start, unit="s", timezone="UTC")
    end_s = np.datetime_as_string(end, unit="s", timezone="UTC")
    return f"{start_s}/{end_s}"


def _data_bounds(time: DataArray) -> tuple[np.datetime64, np.datetime64]:
    """Start and (exclusive) end of the period covered by `time`, snapped
    outwards to whole years if it spans more than about half a year, otherwise to
    whole months."""
    first, last = time.min().values, time.max().values
    # A six month period spans at most 184 days between its first and last scene
    unit = "M" if (last - first) <= np.timedelta64(190, "D") else "Y"
    return (
        np.datetime64(first, unit).astype("datetime64[s]"),
        (np.datetime64(last, unit) + np.timedelta64(1, unit)).astype("datetime64[s]"),
    )


def set_stac_properties(
    input_xr: DataArray | Dataset,
    output_xr: DataArray | Dataset,
    period: str | None = None,
    window: str | None = None,
    nominal_datetime: str | None = None,
) -> Dataset | DataArray:
    """Set the `"stac_properties"` attribute of an Xarray object based on another.

    Sets an attribute called `"stac_properties"` in the output which is a
    dictionary containing the following properties for use in stac writing:
    `"start_datetime"`, `"end_datetime"`, `"datetime"`, and `"created"` (the
    current time in UTC). Typically, `input_xr` would be an array of EO data
    (e.g. Landsat) containing data over a range of dates (such as a year).

    The preferred way to set the dates is to say what period the output
    represents with `period`. The start and end are then exact, whatever scenes
    happened to be found, and `"datetime"` is the centre of the period.

    Without `period` (or `window`), the period is worked out from the
    `input_xr.time` coordinate, snapped outwards to calendar boundaries so that
    a sparse start or end (e.g. a cloudy January) doesn't shorten it: whole
    years (Jan 1 to Dec 31) if the data spans more than about half a year,
    otherwise whole months (first day of the first month to last day of the last
    month). `"datetime"` is the centre of that.

    Args:
        input_xr: The object whose `time` coordinate is used if neither `period`
            nor `window` is given.
        output_xr: The object whose properties are set.
        period: The period the output represents, as a partial ISO date
            (`"2024"`, `"2024-03"`, `"2024Q1"`) or an interval of two of them
            separated by `/` (`"2024-04/2024-09"`).
        window: The time span of the input observations, in the same format, if
            it is different from `period`, e.g. `"2011/2013"` for a nominal
            2012 made from inputs with a buffer year either side. Sets
            `"start_datetime"` and `"end_datetime"`; `"datetime"` is still the
            centre of `period` (or of `window` if there is no `period`).
        nominal_datetime: An exact value for `"datetime"` (an RFC 3339 string),
            used instead of the centre of `period`. `"start_datetime"` and
            `"end_datetime"` are not affected.

    Returns:
        `output_xr` with the `"stac_properties"` attribute set as described.
    """
    if period is None and window is None:
        start, end = centre_span = _data_bounds(input_xr.time)
    else:
        centre_span = _period_bounds(period or window)
        start, end = _period_bounds(window) if window else centre_span
    centre = centre_span[0] + (centre_span[1] - centre_span[0]) // 2

    def fmt(t):
        return np.datetime_as_string(t, unit="s", timezone="UTC")

    output_xr.attrs["stac_properties"] = dict(
        start_datetime=fmt(start),
        datetime=nominal_datetime or fmt(centre),
        end_datetime=fmt(end - np.timedelta64(1, "s")),
        created=datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
    )

    return output_xr


def copy_stac_properties(item: Item, ds: Dataset) -> Dataset:
    """Copy properties from an :class:`pystac.Item` to the attrs of an :class:`xarray.Dataset`.

    Copy `item`'s properties, except `proj:*`, to `ds["stac_properties"]`,
    merging/updating any existing values. The output's projection comes from its
    own COG (`with_proj=True`), and the input's (e.g. `proj:epsg`) would make the
    output invalid against projection v2. Sets `ds.attrs["stac_properties"]["start_datetime"]` and
    `ds.attrs["stac_properties"]["end_datetime"]` to `item.properties["datetime"]`.
    Finally, `item.geometry` is copied to the `ds.attrs["stac_geometry"]`.

    Args:
        item: A STAC Item.
        ds: An xarray Dataset.

    Returns:
        The input dataset with additional attributes as described above.

    """
    properties = {k: v for k, v in item.properties.items() if not k.startswith("proj:")}
    ds.attrs["stac_properties"] = {**ds.attrs.get("stac_properties", {}), **properties}
    ds.attrs["stac_properties"]["start_datetime"] = ds.attrs["stac_properties"][
        "datetime"
    ]
    ds.attrs["stac_properties"]["end_datetime"] = ds.attrs["stac_properties"][
        "datetime"
    ]
    ds.attrs["stac_geometry"] = item.geometry
    return ds


def use_alternate_s3_href(modifiable: pystac_client.Modifiable) -> None:
    """Fixes the urls in the official USGS Landsat Stac Server
    (https://landsatlook.usgs.gov/stac-server) so the alternate (s3)
    urls are used. Can be used like::

        client = pystac_client.Client.open(
            "https://landsatlook.usgs.gov/stac-server",
            modifier=use_alternate_s3_href,
        )

    Modifies in place, according to best practices from
    https://pystac-client.readthedocs.io/en/stable/usage.html#automatically-modifying-results.
    """
    if isinstance(modifiable, dict):
        if modifiable["type"] == "FeatureCollection":
            new_features = list()
            for item_dict in modifiable["features"]:
                use_alternate_s3_href(item_dict)
                new_features.append(item_dict)
            modifiable["features"] = new_features
        else:
            stac_object = read_dict(modifiable)
            use_alternate_s3_href(stac_object)
            modifiable.update(stac_object.to_dict())
    else:
        for _, asset in modifiable.assets.items():
            asset_dict = asset.to_dict()
            if "alternate" in asset_dict.keys():
                asset.href = asset.to_dict()["alternate"]["s3"]["href"]
