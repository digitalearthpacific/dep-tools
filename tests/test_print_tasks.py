import json
import re

import geopandas as gpd
import pytest
import rustac
from shapely.geometry import box
import typer
from typer.testing import CliRunner

from dep_tools import print_tasks
from dep_tools.grids import PACIFIC_GRID_10
from dep_tools.print_tasks import (
    DEFAULT_DEP_STAC_URL,
    format_tile_id,
    generate_tasks,
    parse_datetime_periods,
    parse_years,
)
from dep_tools.stac_geoparquet import main as stac_geoparquet_main


def test_format_tile_id():
    assert format_tile_id((64, 20)) == "064_020"
    assert format_tile_id(["64", "20"]) == "064_020"
    assert format_tile_id("64,20") == "064_020"
    assert format_tile_id("64_20") == "064_020"
    assert format_tile_id("064_020") == "064_020"
    assert format_tile_id("custom") == "custom"


def test_parse_years():
    assert parse_years("2025") == ["2025"]
    assert parse_years("2020-2022") == ["2020", "2021", "2022"]
    assert parse_years("2020_2022") == ["2020", "2021", "2022"]
    assert parse_years("2020,2022-2023") == ["2020", "2022", "2023"]
    with pytest.raises(ValueError):
        parse_years("2020-2021-2022")
    with pytest.raises(ValueError):
        parse_years("2025-2020")


def test_parse_datetime_periods():
    assert parse_datetime_periods("2025-01/2025-06") == [
        "2025-01-01T00:00:00Z/2025-06-30T23:59:59Z"
    ]
    assert parse_datetime_periods("2025Q1,2025Q2") == [
        "2025-01-01T00:00:00Z/2025-03-31T23:59:59Z",
        "2025-04-01T00:00:00Z/2025-06-30T23:59:59Z",
    ]
    with pytest.raises(ValueError):
        parse_datetime_periods("not-a-period")


def test_years_and_datetime_period_mutually_exclusive():
    with pytest.raises(ValueError, match="exactly one"):
        generate_tasks(tiles="64,20")
    with pytest.raises(ValueError, match="exactly one"):
        generate_tasks(tiles="64,20", years="2025", datetime_period="2025Q1")


def test_generate_tasks_explicit_tiles_years_and_dt_period():
    by_year = generate_tasks(tiles="64,20;65_20", years="2024-2025", version="1.0.0")
    assert by_year == [
        {"tile-id": "064_020", "year": "2024", "version": "1.0.0"},
        {"tile-id": "064_020", "year": "2025", "version": "1.0.0"},
        {"tile-id": "065_020", "year": "2024", "version": "1.0.0"},
        {"tile-id": "065_020", "year": "2025", "version": "1.0.0"},
    ]

    by_period = generate_tasks(tiles="64,20", datetime_period="2025Q1")
    assert by_period == [
        {"tile-id": "064_020", "dt-period": "2025-01-01T00:00:00Z/2025-03-31T23:59:59Z"}
    ]


def test_aoi_spatial_filtering(tmp_path, monkeypatch):
    t_suva = ((64, 20), PACIFIC_GRID_10.tile_geobox((64, 20)))
    t_far = ((50, 10), PACIFIC_GRID_10.tile_geobox((50, 10)))
    monkeypatch.setattr(print_tasks, "get_tiles", lambda **kw: [t_suva, t_far])

    # Small polygon over Suva (inside tile 064_020)
    aoi_path = tmp_path / "suva.geojson"
    gpd.GeoDataFrame(
        geometry=[box(178.35, -18.20, 178.55, -18.05)], crs="EPSG:4326"
    ).to_file(aoi_path, driver="GeoJSON")

    tasks = generate_tasks(years="2025", regions="ALL", aoi=str(aoi_path))
    assert tasks == [{"tile-id": "064_020", "year": "2025"}]


def test_aoi_spatial_filtering_antimeridian(tmp_path, monkeypatch):
    t_cross = ((66, 20), PACIFIC_GRID_10.tile_geobox((66, 20)))
    t_suva = ((64, 20), PACIFIC_GRID_10.tile_geobox((64, 20)))
    monkeypatch.setattr(print_tasks, "get_tiles", lambda **kw: [t_cross, t_suva])

    # Small polygon on the -179° side of 180°, inside antimeridian-crossing tile 066_020
    aoi_path = tmp_path / "taveuni_east.geojson"
    gpd.GeoDataFrame(
        geometry=[box(-179.5, -18.1, -179.3, -17.9)], crs="EPSG:4326"
    ).to_file(aoi_path, driver="GeoJSON")

    tasks = generate_tasks(years="2025", regions="ALL", aoi=str(aoi_path))
    assert tasks == [{"tile-id": "066_020", "year": "2025"}]


def test_source_stac_geoparquet(tmp_path):
    items = [
        {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": "dep_s2_geomad_064_020_2025",
            "collection": "dep_s2_geomad",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [178.0, -18.5],
                        [178.8, -18.5],
                        [178.8, -17.7],
                        [178.0, -17.7],
                        [178.0, -18.5],
                    ]
                ],
            },
            "bbox": [178.0, -18.5, 178.8, -17.7],
            "properties": {
                "datetime": "2025-07-02T12:00:00Z",
                "dep:tile_id": "064_020",
            },
            "links": [],
            "assets": {},
        },
        {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": "dep_s2_geomad_065_020_2025",
            "collection": "dep_s2_geomad",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [178.9, -18.5],
                        [179.7, -18.5],
                        [179.7, -17.7],
                        [178.9, -17.7],
                        [178.9, -18.5],
                    ]
                ],
            },
            "bbox": [178.9, -18.5, 179.7, -17.7],
            "properties": {"datetime": "2025-07-02T12:00:00Z"},
            "links": [],
            "assets": {},
        },
    ]
    pq = tmp_path / "geomad.parquet"
    rustac.write_sync(str(pq), items)

    tasks = generate_tasks(
        years="2025",
        source_stac_catalog=str(pq),
        source_stac_collection="dep_s2_geomad",
        version="0.1.0",
    )
    assert tasks == [
        {"tile-id": "064_020", "year": "2025", "version": "0.1.0"},
        {"tile-id": "065_020", "year": "2025", "version": "0.1.0"},
    ]


def test_source_stac_api_defaults_to_dep_prod(monkeypatch):
    seen = {}

    class FakeSearch:
        def items_as_dicts(self):
            return [
                {
                    "id": "dep_s2_geomad_064_020_2025",
                    "properties": {"dep:tile_id": "64,20"},
                },
                {"id": "dep_s2_geomad_066_020_2025", "properties": {}},
            ]

    class FakeClient:
        def search(self, **kwargs):
            seen["search"] = kwargs
            return FakeSearch()

    def fake_open(url, **kwargs):
        seen["url"] = url
        return FakeClient()

    monkeypatch.setattr(print_tasks.pystac_client.Client, "open", fake_open)

    tasks = generate_tasks(years="2025", source_stac_collection="dep_s2_geomad")
    assert seen["url"] == DEFAULT_DEP_STAC_URL
    assert seen["search"]["collections"] == ["dep_s2_geomad"]
    assert tasks == [
        {"tile-id": "064_020", "year": "2025"},
        {"tile-id": "066_020", "year": "2025"},
    ]


def test_filter_existing_s3_outputs_with_limit(monkeypatch):
    monkeypatch.setattr(print_tasks, "get_s3_bucket_region", lambda b: "us-west-2")
    monkeypatch.setattr(print_tasks.boto3, "client", lambda *a, **k: object())
    monkeypatch.setattr(
        print_tasks,
        "object_exists",
        lambda bucket, key, client=None: "/064/020/" in key,
    )

    tasks = generate_tasks(
        tiles="64,20;65,20;66,20",
        years="2025",
        version="1.0.0",
        output_bucket="dep-public-staging",
        sensor="s2",
        dataset_id="geomad",
        overwrite=False,
        limit=1,
    )
    assert len(tasks) == 1
    assert tasks[0]["tile-id"] in {"065_020", "066_020"}


def test_cli_invocation_and_stac_geoparquet_typer():
    runner = CliRunner()

    app = typer.Typer()
    app.command()(print_tasks.main)
    res = runner.invoke(
        app,
        ["--tiles", "64,20;65,20", "--datetime-period", "2025Q1", "--version", "1.0.0"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data == [
        {
            "tile-id": "064_020",
            "dt-period": "2025-01-01T00:00:00Z/2025-03-31T23:59:59Z",
            "version": "1.0.0",
        },
        {
            "tile-id": "065_020",
            "dt-period": "2025-01-01T00:00:00Z/2025-03-31T23:59:59Z",
            "version": "1.0.0",
        },
    ]

    res_ids = runner.invoke(
        app,
        ["--tiles", "64,20;65,20", "--years", "2025", "--format", "tile-ids"],
    )
    assert res_ids.exit_code == 0
    assert json.loads(res_ids.output) == ["064_020", "065_020"]

    res_bad = runner.invoke(
        app, ["--tiles", "64,20", "--years", "2025", "--datetime-period", "2025Q1"]
    )
    assert res_bad.exit_code != 0

    pq_app = typer.Typer()
    pq_app.command()(stac_geoparquet_main)
    res_help = runner.invoke(
        pq_app, ["--help"], env={"NO_COLOR": "1", "COLUMNS": "200"}
    )
    assert res_help.exit_code == 0
    plain_help = re.sub(r"\x1b\[[0-9;]*m", "", res_help.output)
    assert "--no-sign-request" in plain_help


def test_odc_stats_duration_periods_end_to_end():
    import xarray as xr
    from dep_tools.namers import S3ItemPath
    from dep_tools.print_tasks import Frequency
    from dep_tools.searchers import PystacSearcher
    from dep_tools.stac_utils import period_to_rfc3339_interval, set_stac_properties

    # All separator variants resolve to the exact same RFC 3339 interval
    expected = "2023-01-01T00:00:00Z/2023-06-30T23:59:59Z"
    assert period_to_rfc3339_interval("2023-01--P6M") == expected
    assert period_to_rfc3339_interval("2023-01/P6M") == expected
    assert period_to_rfc3339_interval("2023-01_P6M") == expected
    assert (
        period_to_rfc3339_interval("2023--P1Y")
        == "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z"
    )
    assert (
        period_to_rfc3339_interval("2023-01-01--P14D")
        == "2023-01-01T00:00:00Z/2023-01-14T23:59:59Z"
    )

    # parse_datetime_periods normalizes duration strings to canonical `--` form
    assert parse_datetime_periods("2023-01_P6M,2023-07/P6M") == [
        "2023-01--P6M",
        "2023-07--P6M",
    ]

    # --frequency expands --years into odc-stats dt-period strings
    tasks = generate_tasks(
        tiles="64,20",
        years="2023-2024",
        frequency=Frequency.semiannual,
        version="1.0.0",
    )
    assert tasks == [
        {"tile-id": "064_020", "dt-period": "2023-01--P6M", "version": "1.0.0"},
        {"tile-id": "064_020", "dt-period": "2023-07--P6M", "version": "1.0.0"},
        {"tile-id": "064_020", "dt-period": "2024-01--P6M", "version": "1.0.0"},
        {"tile-id": "064_020", "dt-period": "2024-07--P6M", "version": "1.0.0"},
    ]

    # S3ItemPath names folders and STAC files cleanly with `2023-01--P6M`
    itempath = S3ItemPath(
        bucket="dep-public-data",
        sensor="s2",
        dataset_id="geomad",
        version="1.0.0",
        time="2023-01--P6M",
        region="us-west-2",
    )
    assert (
        itempath.stac_path("064_020".split("_"))
        == "dep_s2_geomad/1-0-0/064/020/2023-01--P6M/dep_s2_geomad_064_020_2023-01--P6M.stac-item.json"
    )

    # set_stac_properties handles period="2023-01--P6M"
    out_ds = set_stac_properties(xr.Dataset(), xr.Dataset(), period="2023-01--P6M")
    props = out_ds.attrs["stac_properties"]
    assert props["start_datetime"] == "2023-01-01T00:00:00Z"
    assert props["end_datetime"] == "2023-06-30T23:59:59Z"

    # PystacSearcher translates duration strings to RFC 3339 for STAC API search
    searcher = PystacSearcher(client=object(), datetime="2023-01--P6M")
    assert searcher._kwargs["datetime"] == expected


def test_empty_tiles_falls_back_to_regions_and_check_stac_filters(monkeypatch):
    from dep_tools.print_tasks import Frequency

    monkeypatch.setattr(
        print_tasks,
        "_load_grid_tiles",
        lambda **_kw: ["064_020", "065_020", "066_020"],
    )

    search_calls = []

    class FakeSearch:
        def __init__(self, has_data: bool):
            self._has_data = has_data

        def items(self):
            return [object()] if self._has_data else []

    class FakeClient:
        def search(self, **kwargs):
            search_calls.append(kwargs)
            return FakeSearch(kwargs["bbox"] != [0, 0, 0, 0])

    monkeypatch.setattr(
        print_tasks.pystac_client.Client,
        "open",
        lambda _url, **_kw: FakeClient(),
    )
    monkeypatch.setattr(
        print_tasks,
        "bbox_across_180",
        lambda geobox: (
            [0, 0, 0, 0]
            if geobox == PACIFIC_GRID_10.tile_geobox((65, 20))
            else [177, -18, 178, -17]
        ),
    )

    tasks = generate_tasks(
        years="2025",
        frequency=Frequency.annual,
        version="1.0.0",
        tiles="",  # empty Argo parameter should fall back to regions
        regions="FJI",
        check_stac_catalog="https://earth-search.aws.element84.com/v1",
        check_stac_collection="sentinel-2-l2a",
    )
    assert tasks == [
        {"tile-id": "064_020", "dt-period": "2025--P1Y", "version": "1.0.0"},
        {"tile-id": "066_020", "dt-period": "2025--P1Y", "version": "1.0.0"},
    ]
    assert all(
        c["datetime"] == "2025-01-01T00:00:00Z/2025-12-31T23:59:59Z"
        and c["collections"] == ["sentinel-2-l2a"]
        and c["max_items"] == 1
        for c in search_calls
    )
