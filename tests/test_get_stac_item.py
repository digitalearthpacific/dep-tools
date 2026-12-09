from datetime import datetime, timezone
import shutil
from importlib import metadata
from pathlib import Path
from pystac import Item
import numpy as np
import pytest
import rioxarray
import boto3
import rustac
from moto.server import ThreadedMotoServer
from obstore.auth.boto3 import Boto3CredentialProvider
from obstore.store import S3Store
from xarray import Dataset

from dep_tools.namers import GenericItemPath

from dep_tools.stac_utils import get_stac_item, write_source_items
from dep_tools.namers import S3ItemPath
from dep_tools.utils import join_path_or_url

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def itempath() -> GenericItemPath:
    return GenericItemPath(
        sensor="spysat",
        dataset_id="wofs",
        version="1.0.0",
        time="2021-01-01",
        zero_pad_numbers=False,
        full_path_prefix=str(DATA_DIR),
    )


@pytest.fixture
def dataset(itempath: GenericItemPath) -> Dataset:
    tif = itempath.path("12,34", asset_name="wofs", absolute=True)
    return rioxarray.open_rasterio(tif).to_dataset(name="wofs")


@pytest.fixture
def stac_item(itempath: GenericItemPath, dataset: Dataset) -> Item:
    item = get_stac_item(itempath=itempath, item_id="12,34", data=dataset)
    return item


def test_dont_set_geometry_from_input(stac_item):
    # ensure the geometry is set from the data by default
    assert stac_item.geometry["type"] == "Polygon"
    np.testing.assert_allclose(
        stac_item.geometry["coordinates"][0],
        [
            (178.419653974838, -18.27433771663508),
            (178.73756194627958, -18.27433771663508),
            (178.73756194627958, -17.97026123112962),
            (178.419653974838, -17.97026123112962),
            (178.419653974838, -18.27433771663508),
        ],
    )


def test_set_geometry_from_input(itempath, dataset):
    # test that we can set the geometry to what we want if necessary
    test_geometry = {"type": "Point", "coordinates": [0, 0]}
    test_dataset = dataset.assign_attrs(
        stac_geometry=test_geometry,
        stac_properties={
            "datetime": "2020-01-01T12:00:00.123Z",
        },
    )
    stac_item = get_stac_item(
        itempath, "12,34", test_dataset, set_geometry_from_input=True
    )
    assert stac_item.geometry == test_geometry


def test_get_stac_item_properties(stac_item):
    properties = stac_item.properties
    assert "proj:geometry" in properties
    assert properties["proj:code"] == "EPSG:3832"
    assert properties["proj:bbox"] == pytest.approx(
        [3163661.409, -2056292.8907, 3199050.7625, -2020891.9408]
    )
    assert properties["proj:shape"] == [118, 118]
    assert properties["proj:transform"] == pytest.approx(
        [
            299.90977542373,
            0.0,
            3163661.409,
            0.0,
            -300.00805,
            -2020891.9408,
            0.0,
            0.0,
            1.0,
        ]
    )


def test_stac_v1_1_and_v2_extensions(itempath, dataset):
    item = get_stac_item(
        itempath, "12,34", dataset, with_raster=True, with_statistics=True
    )
    assert item.to_dict()["stac_version"] == "1.1.0"
    assert {
        "https://stac-extensions.github.io/projection/v2.1.0/schema.json",
        "https://stac-extensions.github.io/raster/v2.0.0/schema.json",
    } <= set(item.stac_extensions)
    assert not [
        url
        for url in item.stac_extensions
        if any(f"/{name}/v1." in url for name in ("projection", "raster", "eo"))
    ]
    asset = item.assets["wofs"].extra_fields
    assert {"data_type", "statistics", "raster:scale"} <= asset.keys()
    assert "raster:bands" not in asset


def test_with_statistics_without_with_raster(itempath, dataset):
    asset = (
        get_stac_item(itempath, "12,34", dataset, with_statistics=True)
        .assets["wofs"]
        .extra_fields
    )
    assert "statistics" in asset
    assert not any(key.startswith("raster:") for key in asset)


def test_precomputed_band_fields(itempath, dataset):
    # Used when they have what is asked for
    precomputed = {"wofs": {"data_type": "precomputed"}}
    asset = get_stac_item(itempath, "12,34", dataset, band_fields=precomputed)
    assert asset.assets["wofs"].extra_fields["data_type"] == "precomputed"

    # Otherwise the COG is read
    asset = get_stac_item(
        itempath, "12,34", dataset, band_fields=precomputed, with_statistics=True
    )
    assert asset.assets["wofs"].extra_fields["data_type"] == "float32"
    assert "statistics" in asset.assets["wofs"].extra_fields


def test_core_band_fields_without_with_raster(itempath, dataset):
    asset = get_stac_item(itempath, "12,34", dataset).assets["wofs"].extra_fields
    assert "data_type" in asset
    assert "statistics" not in asset
    assert not any(key.startswith("raster:") for key in asset)


def test_get_stac_item_collection_id(stac_item):
    assert stac_item.collection_id == "dep_spysat_wofs"


def test_stac_asset_href_is_valid(stac_item):
    assert stac_item.assets["wofs"].href == str(
        DATA_DIR
        / "dep_spysat_wofs/1-0-0/12/34/2021-01-01/dep_spysat_wofs_12_34_2021-01-01_wofs.tif"
    )


def test_join_path_or_url_file():
    joined = join_path_or_url("/home/data/", "test.txt")
    assert joined == "/home/data/test.txt"


def test_join_path_or_url_slashes_everywhere():
    joined = join_path_or_url("/home/data/", "/test.txt")
    assert joined == "/home/data/test.txt"


def test_join_path_or_url_s3():
    joined = join_path_or_url("s3://home/data", "test.txt")
    assert joined == "s3://home/data/test.txt"


def test_join_path_or_url_https():
    joined = join_path_or_url("https://home.com/data", "test.txt")
    assert joined == "https://home.com/data/test.txt"


def test_stac_url():
    item_path = S3ItemPath(
        "test-bucket",
        "nose",
        "aroma",
        "test",
        "2024",
        make_hrefs_https=True,
        full_path_prefix="https://test.com/",
    )

    assert item_path.full_path_prefix == "https://test.com/"

    assert (
        item_path.stac_path((99, 66), absolute=True)
        == "https://test.com/dep_nose_aroma/test/099/066/2024/dep_nose_aroma_099_066_2024.stac-item.json"
    )


def test_processing_software_from_env(itempath, dataset, monkeypatch):
    monkeypatch.setenv("IMAGE_TAG", "ghcr.io/org/repo:1.0.0b1-1-gabc123")
    monkeypatch.setenv("COMMIT", "abc123")
    monkeypatch.setenv("IMAGE_REPO", "https://github.com/org/repo/tree/abc123/")
    item = get_stac_item(itempath, "12,34", dataset)
    assert item.properties["processing:software"] == {
        "https://github.com/org/repo": "abc123",
        "ghcr.io/org/repo": "1.0.0b1-1-gabc123",
        "dep-tools": metadata.version("dep-tools"),
    }
    assert item.properties["processing:version"] == "1.0.0b1-1-gabc123"
    link = item.get_single_link("processing-software")
    assert link.target == "https://github.com/org/repo/tree/abc123/"
    assert link.media_type == "text/html"
    assert item.get_single_link("via") is None
    assert any("processing" in e for e in item.stac_extensions)


@pytest.mark.parametrize(
    "env,software,version",
    [
        # registry with a port and no tag: keep the whole image reference
        (
            {"IMAGE_TAG": "localhost:5000/img"},
            {"docker-image": "localhost:5000/img"},
            None,
        ),
        # registry with a port and a tag
        ({"IMAGE_TAG": "localhost:5000/img:2"}, {"localhost:5000/img": "2"}, "2"),
        # repo URL without /tree/<commit>
        (
            {"COMMIT": "abc", "IMAGE_REPO": "https://github.com/org/repo/"},
            {"https://github.com/org/repo": "abc"},
            None,
        ),
        # commit without a repo URL
        ({"COMMIT": "abc"}, {"commit": "abc"}, None),
    ],
)
def test_processing_software_edge_cases(
    itempath, dataset, monkeypatch, env, software, version
):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    props = get_stac_item(itempath, "12,34", dataset).properties
    expected = {**software, "dep-tools": metadata.version("dep-tools")}
    assert props["processing:software"] == expected
    assert props.get("processing:version") == version


def test_processing_datetime(stac_item):
    assert any("processing" in e for e in stac_item.stac_extensions)
    dt = datetime.strptime(
        stac_item.properties["processing:datetime"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=timezone.utc)
    assert abs((datetime.now(timezone.utc) - dt).total_seconds()) < 60


def test_only_dep_tools_without_env(stac_item):
    assert stac_item.properties["processing:software"] == {
        "dep-tools": metadata.version("dep-tools")
    }
    assert "processing:version" not in stac_item.properties
    assert stac_item.get_single_link("processing-software") is None


def test_asset_overrides(itempath, dataset):
    item = get_stac_item(
        itempath,
        "12,34",
        dataset,
        asset_overrides={"wofs": {"roles": ["visual"], "title": "True colour"}},
    )
    asset = item.assets["wofs"]
    assert asset.roles == ["visual"]
    assert asset.title == "True colour"
    assert (
        asset.media_type == "image/tiff; application=geotiff; profile=cloud-optimized"
    )


def test_asset_defaults_without_overrides(stac_item):
    assert stac_item.assets["wofs"].roles == ["data"]


def test_static_processing_fields(itempath, dataset, monkeypatch):
    monkeypatch.setenv("IMAGE_TAG", "ghcr.io/org/repo:1.0.0")
    item = get_stac_item(
        itempath,
        "12,34",
        dataset,
        processing={
            "lineage": "Annual GeoMAD of Sentinel-2 L2A",
            "facility": "Digital Earth Pacific",
            "processing:level": "L3",  # prefix is optional
        },
    )
    props = item.properties
    assert props["processing:lineage"] == "Annual GeoMAD of Sentinel-2 L2A"
    assert props["processing:facility"] == "Digital Earth Pacific"
    assert props["processing:level"] == "L3"
    assert props["processing:version"] == "1.0.0"  # still from the environment


@pytest.fixture
def tmp_itempath(tmp_path, itempath) -> GenericItemPath:
    """An itempath writing to `tmp_path`, holding a copy of the test raster."""
    out = GenericItemPath(
        sensor="spysat",
        dataset_id="wofs",
        version="1.0.0",
        time="2021-01-01",
        zero_pad_numbers=False,
        full_path_prefix=str(tmp_path),
    )
    tif = Path(out.path("12,34", asset_name="wofs", absolute=True))
    tif.parent.mkdir(parents=True)
    shutil.copy(itempath.path("12,34", asset_name="wofs", absolute=True), tif)
    return out


def _source_items() -> list[Item]:
    items = []
    for i in range(3):
        item = Item(
            id=f"scene-{i}",
            geometry={"type": "Point", "coordinates": [178.0, -18.0]},
            bbox=[178.0, -18.0, 178.0, -18.0],
            datetime=datetime(2021, 1, i + 1),
            properties={"eo:cloud_cover": 10.0 * i},
        )
        item.set_self_href(f"https://example.com/items/scene-{i}")
        items.append(item)
    return items


def test_source_items_asset(tmp_itempath, dataset):
    item = get_stac_item(tmp_itempath, "12,34", dataset, source_items=_source_items())

    asset = item.assets["source-items"]
    assert asset.media_type == "application/vnd.apache.parquet"
    assert asset.roles == ["metadata"]
    assert asset.href == tmp_itempath.path(
        "12,34", "source-items", ext=".parquet", absolute=True
    )
    # an asset, not one derived_from link per input
    assert item.get_links("derived_from") == []

    inputs = rustac.read_sync(asset.href)["features"]
    assert [i["id"] for i in inputs] == ["scene-0", "scene-1", "scene-2"]
    assert inputs[2]["properties"]["eo:cloud_cover"] == 20.0
    self_links = [l["href"] for l in inputs[0]["links"] if l["rel"] == "self"]
    assert self_links == ["https://example.com/items/scene-0"]


def test_disable_derived_from(tmp_itempath, dataset):
    item = get_stac_item(
        tmp_itempath,
        "12,34",
        dataset,
        source_items=_source_items(),
        disable_derived_from=True,
    )
    assert "source-items" not in item.assets
    parquet = tmp_itempath.path("12,34", "source-items", ext=".parquet", absolute=True)
    assert not Path(parquet).exists()
    # the rest of the provenance is unaffected
    assert "processing:datetime" in item.properties


def test_disable_derived_from_via_stac_creator(tmp_itempath, dataset):
    from dep_tools.stac_utils import StacCreator

    items = _source_items()
    off = StacCreator(tmp_itempath, disable_derived_from=True).process(
        dataset, "12,34", source_items=items
    )
    assert "source-items" not in off.assets
    on = StacCreator(tmp_itempath).process(dataset, "12,34", source_items=items)
    assert "source-items" in on.assets


def test_write_source_items_to_s3(monkeypatch):
    """Streams straight to the final key, through a real S3 API (a local moto
    server; the in-process moto mock can't intercept obstore)."""
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    endpoint = f"http://127.0.0.1:{server.get_host_and_port()[1]}"
    try:
        session = boto3.Session(
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-west-2",
        )
        s3 = session.client("s3", endpoint_url=endpoint)
        s3.create_bucket(
            Bucket="test-bucket",
            CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
        )
        store = S3Store(
            "test-bucket",
            region="us-west-2",
            endpoint=endpoint,
            credential_provider=Boto3CredentialProvider(session),
            client_options={
                "allow_http": True,
                "default_content_type": "application/vnd.apache.parquet",
            },
        )
        monkeypatch.setattr("dep_tools.stac_utils.s3_store", lambda *a, **k: store)

        # The itempath's region is used, without a HeadBucket request.
        def lookup(bucket):
            raise AssertionError("looked up the region")

        monkeypatch.setattr("dep_tools.stac_utils.get_s3_bucket_region", lookup)
        itempath = S3ItemPath(
            bucket="test-bucket",
            sensor="spysat",
            dataset_id="wofs",
            version="1.0.0",
            time="2021",
            full_path_prefix="https://test-bucket.s3.us-west-2.amazonaws.com/",
            region="us-west-2",
        )
        asset = write_source_items(_source_items(), itempath, "12,34")

        key = itempath.path("12,34", "source-items", ext=".parquet")
        assert [
            o["Key"] for o in s3.list_objects_v2(Bucket="test-bucket")["Contents"]
        ] == [key]
        obj = s3.get_object(Bucket="test-bucket", Key=key)
        assert obj["ContentType"] == "application/vnd.apache.parquet"
        assert obj["Body"].read()[:4] == b"PAR1"
        assert asset.href.endswith(key)
    finally:
        server.stop()


def test_antimeridian_bbox_rfc7946(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    # Tile (66, 20) in EPSG:3832 straddles 180° (~179.97°E to -179.17°W)
    itempath = GenericItemPath(
        sensor="s2",
        dataset_id="geomad",
        version="1.0.0",
        time="2025",
        full_path_prefix=str(tmp_path),
    )
    tif_path = Path(itempath.path("66,20", asset_name="red", absolute=True))
    tif_path.parent.mkdir(parents=True, exist_ok=True)

    # Bounds in EPSG:3832 crossing the antimeridian (x=3339584.72 is ~180°)
    transform = from_bounds(3336000.0, -2080000.0, 3432000.0, -1984000.0, 10, 10)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint16",
        crs="EPSG:3832",
        transform=transform,
    ) as dst:
        dst.write(np.ones((1, 10, 10), dtype="uint16"))

    ds = rioxarray.open_rasterio(tif_path).to_dataset(name="red")
    item = get_stac_item(itempath=itempath, item_id="66,20", data=ds)

    assert item.geometry["type"] == "MultiPolygon"
    west, south, east, north = item.bbox
    assert west > east  # RFC 7946 §5.2 antimeridian bbox
    assert 179.9 < west < 180.0
    assert -180.0 < east < -179.0
    assert south < north


def test_antimeridian_bbox_already_split_multipolygon(itempath, dataset):
    # Geometry already split at ±180° (as produced by newer GDAL / rio-stac)
    split_geom = {
        "type": "MultiPolygon",
        "coordinates": [
            [
                [
                    [179.96779787822723, -18.477669425954506],
                    [179.96779787822723, -17.65281330691017],
                    [180.0, -17.65281330691017],
                    [180.0, -18.477669425954506],
                    [179.96779787822723, -18.477669425954506],
                ]
            ],
            [
                [
                    [-179.169819449018, -17.65281330691017],
                    [-179.169819449018, -18.477669425954506],
                    [-180.0, -18.477669425954506],
                    [-180.0, -17.65281330691017],
                    [-179.169819449018, -17.65281330691017],
                ]
            ],
        ],
    }
    ds = dataset.assign_attrs(stac_geometry=split_geom)
    item = get_stac_item(itempath, "12,34", ds, set_geometry_from_input=True)

    assert item.bbox == pytest.approx(
        [179.96779787822723, -18.477669425954506, -179.169819449018, -17.65281330691017]
    )


def test_antimeridian_bbox_parts_either_side(itempath, dataset):
    # Parts on both sides of the antimeridian, neither touching it, see
    # https://github.com/gadomski/antimeridian/issues/134
    def box(west, south, east, north):
        return [
            [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]
        ]

    geom = {
        "type": "MultiPolygon",
        "coordinates": [
            box(179.5, -19.0, 179.97, -18.5),
            box(-179.93, -19.0, -179.8, -18.6),
        ],
    }
    ds = dataset.assign_attrs(stac_geometry=geom)
    item = get_stac_item(itempath, "12,34", ds, set_geometry_from_input=True)

    assert item.bbox == pytest.approx([179.5, -19.0, -179.8, -18.5])


def test_line_geometry_keeps_raster_bbox(itempath, dataset):
    # antimeridian.bbox doesn't support lines, so the bbox is left alone
    geom = {"type": "LineString", "coordinates": [[179.0, -17.0], [-179.0, -18.0]]}
    ds = dataset.assign_attrs(stac_geometry=geom)
    item = get_stac_item(itempath, "12,34", ds, set_geometry_from_input=True)

    assert item.geometry == geom
    assert item.bbox == get_stac_item(itempath, "12,34", dataset).bbox


def test_default_and_custom_providers(itempath, dataset):
    default_item = get_stac_item(itempath, "12,34", dataset)
    assert default_item.properties["providers"] == [
        {
            "name": "Digital Earth Pacific",
            "roles": ["producer", "processor"],
            "url": "https://digitalearthpacific.org",
        }
    ]

    custom = [{"name": "SPC", "roles": ["host"], "url": "https://spc.int"}]
    custom_item = get_stac_item(itempath, "12,34", dataset, providers=custom)
    assert custom_item.properties["providers"] == custom

    empty_item = get_stac_item(itempath, "12,34", dataset, providers=[])
    assert "providers" not in empty_item.properties


def test_run_id_from_env(itempath, dataset, monkeypatch):
    monkeypatch.delenv("ARGO_WORKFLOW_NAME", raising=False)
    monkeypatch.delenv("PROCESSING_RUN_ID", raising=False)
    assert "dep:run_id" not in get_stac_item(itempath, "12,34", dataset).properties

    monkeypatch.setenv("PROCESSING_RUN_ID", "local-run-1")
    assert (
        get_stac_item(itempath, "12,34", dataset).properties["dep:run_id"]
        == "local-run-1"
    )

    monkeypatch.setenv("ARGO_WORKFLOW_NAME", "sentinel-2-geomad-abcde")
    assert (
        get_stac_item(itempath, "12,34", dataset).properties["dep:run_id"]
        == "sentinel-2-geomad-abcde"
    )


def test_structured_parameters(itempath, dataset):
    from dep_tools.stac_utils import StacCreator

    params = {"collection": "sentinel-2-l2a", "include_s2_jp2": True, "scale": 0.0001}
    item = StacCreator(itempath, parameters=params).process(dataset, "12,34")
    assert item.properties["dep:parameters"] == params


def test_tile_id_property(itempath, dataset, tmp_path):
    assert (
        get_stac_item(itempath, "12,34", dataset).properties["dep:tile_id"] == "12_34"
    )
    assert (
        get_stac_item(itempath, (12, 34), dataset).properties["dep:tile_id"] == "12_34"
    )
    assert (
        get_stac_item(itempath, ["12", "34"], dataset).properties["dep:tile_id"]
        == "12_34"
    )

    padded = GenericItemPath(
        sensor="spysat",
        dataset_id="wofs",
        version="1.0.0",
        time="2021-01-01",
        zero_pad_numbers=True,
        full_path_prefix=str(tmp_path),
    )
    tif = Path(padded.path("12,34", asset_name="wofs", absolute=True))
    tif.parent.mkdir(parents=True)
    shutil.copy(itempath.path("12,34", asset_name="wofs", absolute=True), tif)

    assert (
        get_stac_item(padded, "12,34", dataset).properties["dep:tile_id"] == "012_034"
    )
    assert (
        get_stac_item(padded, (12, 34), dataset).properties["dep:tile_id"] == "012_034"
    )
    assert (
        get_stac_item(padded, ["12", "34"], dataset).properties["dep:tile_id"]
        == "012_034"
    )


def test_asset_overrides_extra_fields_and_eo_extension(itempath, dataset):
    eo_schema = "https://stac-extensions.github.io/eo/v2.0.0/schema.json"

    base_item = get_stac_item(itempath, "12,34", dataset, with_raster=True)
    assert eo_schema not in base_item.stac_extensions

    # A single band is written directly on the asset (STAC 1.1 best practice)
    eo_fields = {"eo:common_name": "red", "eo:center_wavelength": 0.665}
    overrides = {
        "wofs": {
            "title": "Water observations",
            "extra_fields": eo_fields,
        }
    }
    item = get_stac_item(
        itempath, "12,34", dataset, with_raster=True, asset_overrides=overrides
    )
    assert eo_schema in item.stac_extensions
    asset = item.assets["wofs"]
    assert asset.title == "Water observations"
    assert asset.extra_fields.items() >= eo_fields.items()
    # Preserves generated band fields alongside custom extra_fields
    assert "raster:scale" in asset.extra_fields
    # Does not mutate caller's overrides dict
    assert "extra_fields" in overrides["wofs"]


def test_thumbnail_asset_local(tmp_itempath, dataset):
    import numpy as np
    from PIL import Image
    import xarray as xr

    ny, nx = dataset.sizes["y"], dataset.sizes["x"]
    rgba = xr.DataArray(
        np.full((ny, nx, 4), 128, dtype=np.uint8), dims=("y", "x", "rgba")
    )
    ds = dataset.assign(visual=rgba)
    # Create dummy visual.tif so rio-stac can open it if needed
    visual_tif = Path(tmp_itempath.path("12,34", asset_name="visual", absolute=True))
    shutil.copy(
        tmp_itempath.path("12,34", asset_name="wofs", absolute=True), visual_tif
    )

    item = get_stac_item(
        tmp_itempath, "12,34", ds, thumbnail="visual", thumbnail_max_size=16
    )
    asset = item.assets["thumbnail"]
    assert asset.media_type == "image/png"
    assert asset.roles == ["thumbnail"]
    assert asset.title == "Thumbnail"
    assert asset.href.endswith("_thumbnail.png")

    with Image.open(asset.href) as img:
        assert img.format == "PNG"
        assert img.mode == "RGBA"
        assert img.size == (16, 16)

    # Missing thumbnail variable is silently skipped
    no_thumb = get_stac_item(tmp_itempath, "12,34", dataset, thumbnail="visual")
    assert "thumbnail" not in no_thumb.assets


def test_write_thumbnail_band_first_and_s3(monkeypatch):
    import numpy as np
    import xarray as xr
    from dep_tools.stac_utils import write_thumbnail

    uploaded = {}

    def fake_s3_dump(data, bucket, key, client, **kwargs):
        uploaded.update(data=data, bucket=bucket, key=key, kwargs=kwargs)
        return True

    monkeypatch.setattr("dep_tools.stac_utils.s3_dump", fake_s3_dump)
    monkeypatch.setattr("dep_tools.stac_utils.boto3.client", lambda *a, **k: object())

    rgb = xr.DataArray(np.zeros((3, 20, 40), dtype=np.uint8), dims=("band", "y", "x"))
    itempath = S3ItemPath(
        bucket="test-bucket",
        sensor="s2",
        dataset_id="geomad",
        version="1.0.0",
        time="2025",
        full_path_prefix="https://example.com/",
    )
    asset = write_thumbnail(rgb, itempath, "66,20", max_size=10)
    assert asset.media_type == "image/png"
    assert asset.roles == ["thumbnail"]
    assert asset.href.startswith("https://example.com/")
    assert asset.href.endswith("_thumbnail.png")
    assert uploaded["bucket"] == "test-bucket"
    assert uploaded["kwargs"]["ContentType"] == "image/png"
    assert uploaded["data"][:8] == b"\x89PNG\r\n\x1a\n"
    assert asset.extra_fields["file:size"] == len(uploaded["data"])
    assert asset.extra_fields["file:checksum"].startswith("1220")
    assert len(asset.extra_fields["file:checksum"]) == 68


def test_file_info_extension_and_writer_hashing(tmp_itempath, dataset, monkeypatch):
    import hashlib
    from dep_tools.aws import write_to_s3
    from dep_tools.stac_utils import FILE_SCHEMA, StacCreator
    from dep_tools.utils import file_info_for_bytes, file_info_for_path
    from dep_tools.writers import DsCogWriter

    # Without file_info (and no thumbnail), FILE_SCHEMA is not added
    plain = get_stac_item(tmp_itempath, "12,34", dataset)
    assert FILE_SCHEMA not in plain.stac_extensions

    # Local helper matches bytes helper
    payload = b"hello geomad"
    expected_hash = "1220" + hashlib.sha256(payload).hexdigest()
    assert file_info_for_bytes(payload) == {
        "file:size": len(payload),
        "file:checksum": expected_hash,
    }
    tif_path = Path(tmp_itempath.path("12,34", asset_name="wofs", absolute=True))
    expected_tif_info = file_info_for_path(tif_path)
    assert expected_tif_info["file:size"] == tif_path.stat().st_size
    assert expected_tif_info["file:checksum"].startswith("1220")

    # write_to_s3 returns file_info and DsCogWriter records it per variable
    uploaded = {}

    def fake_s3_dump(data, bucket, key, client, **kwargs):
        uploaded[key] = data
        return True

    monkeypatch.setattr("dep_tools.aws.s3_dump", fake_s3_dump)
    monkeypatch.setattr("dep_tools.aws.boto3.client", lambda *a, **k: object())

    writer = DsCogWriter(
        tmp_itempath,
        write_multithreaded=True,
        write_function=write_to_s3,
        bucket="test-bucket",
    )
    writer.write(dataset, "12,34")
    assert "wofs" in writer.file_info
    # Only the core band fields are computed on write without with_raster
    assert "data_type" in writer.band_fields["wofs"]
    assert "statistics" not in writer.band_fields["wofs"]
    s3_key = tmp_itempath.path("12,34", "wofs").lstrip("/")
    assert writer.file_info["wofs"] == file_info_for_bytes(uploaded[s3_key])

    # StacCreator attaches file:size / file:checksum and FILE_SCHEMA
    item = StacCreator(tmp_itempath, with_raster=True).process(
        dataset, "12,34", file_info=writer.file_info
    )
    assert FILE_SCHEMA in item.stac_extensions
    asset = item.assets["wofs"]
    assert asset.extra_fields["file:size"] == writer.file_info["wofs"]["file:size"]
    assert (
        asset.extra_fields["file:checksum"] == writer.file_info["wofs"]["file:checksum"]
    )
    assert "raster:scale" in asset.extra_fields


def test_in_memory_rio_stac_avoids_rereading_written_cogs(dataset, monkeypatch):
    import rasterio
    from dep_tools.aws import write_to_s3
    from dep_tools.stac_utils import StacCreator
    from dep_tools.writers import DsCogWriter

    # Two bands with different compressibility so one COG is strictly smaller
    ds = dataset.assign(zeros=dataset["wofs"] * 0)

    uploaded = {}

    def fake_s3_dump(data, bucket, key, client, **kwargs):
        uploaded[key] = data
        return True

    monkeypatch.setattr("dep_tools.aws.s3_dump", fake_s3_dump)
    monkeypatch.setattr("dep_tools.aws.boto3.client", lambda *a, **k: object())

    s3_itempath = S3ItemPath(
        bucket="test-bucket",
        sensor="spysat",
        dataset_id="wofs",
        version="1.0.0",
        time="2021",
        full_path_prefix="https://example.com/",
    )
    writer = DsCogWriter(
        s3_itempath,
        write_multithreaded=True,
        write_function=write_to_s3,
        bucket="test-bucket",
        with_raster=True,
        with_statistics=True,
    )
    writer.write(ds, "12,34")

    # Writer kept the smallest real COG bytes and precomputed band fields
    assert set(writer.band_fields.keys()) == {"wofs", "zeros"}
    smallest_len = min(len(b) for b in uploaded.values())
    assert writer.sample_cog_bytes is not None
    assert len(writer.sample_cog_bytes) == smallest_len

    # Prove StacCreator makes ZERO external rasterio.open() calls
    def fail_open(*args, **kwargs):
        raise AssertionError(f"Unexpected rasterio.open call: {args}")

    monkeypatch.setattr(rasterio, "open", fail_open)

    item = StacCreator(s3_itempath, with_raster=True, with_statistics=True).process(
        ds,
        "12,34",
        file_info=writer.file_info,
        band_fields=writer.band_fields,
        sample_cog_bytes=writer.sample_cog_bytes,
    )
    assert item.geometry is not None
    assert item.bbox is not None
    assert item.properties["proj:code"] == "EPSG:3832"
    for var in ("wofs", "zeros"):
        assert "statistics" in item.assets[var].extra_fields
        assert "file:checksum" in item.assets[var].extra_fields
        assert "file:size" in item.assets[var].extra_fields
