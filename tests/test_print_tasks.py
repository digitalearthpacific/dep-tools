import json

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
    res_help = runner.invoke(pq_app, ["--help"])
    assert res_help.exit_code == 0
    assert "--no-sign-request" in res_help.output
