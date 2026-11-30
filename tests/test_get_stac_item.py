from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from pystac import Item
import pytest
import rioxarray
from xarray import Dataset

from dep_tools.namers import GenericItemPath

from dep_tools.stac_utils import get_stac_item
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
    assert stac_item.geometry == {
        "type": "Polygon",
        "coordinates": [
            [
                (178.419653974838, -18.27433771663508),
                (178.73756194627958, -18.27433771663508),
                (178.73756194627958, -17.97026123112962),
                (178.419653974838, -17.97026123112962),
                (178.419653974838, -18.27433771663508),
            ]
        ],
    }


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
    keys = [
        "proj:epsg",
        "proj:geometry",
        "proj:bbox",
        "proj:shape",
        "proj:transform",
    ]
    assert all([key in properties.keys() for key in keys])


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


def test_derived_from_links(itempath, dataset):
    href = "https://example.com/stac/items/abc"
    stac_item = get_stac_item(
        itempath, "12,34", dataset.assign_attrs(stac_derived_from=[href])
    )
    assert [l.target for l in stac_item.get_links("derived_from")] == [href]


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


def test_disable_derived_from(itempath, dataset):
    href = "https://example.com/stac/items/abc"
    data = dataset.assign_attrs(stac_derived_from=[href])
    assert len(get_stac_item(itempath, "12,34", data).get_links("derived_from")) == 1
    item = get_stac_item(itempath, "12,34", data, disable_derived_from=True)
    assert item.get_links("derived_from") == []
    # the rest of the provenance is unaffected
    assert "processing:datetime" in item.properties


def test_disable_derived_from_via_stac_creator(itempath, dataset):
    from dep_tools.stac_utils import StacCreator

    data = dataset.assign_attrs(stac_derived_from=["https://example.com/a"])
    creator = StacCreator(itempath, disable_derived_from=True)
    assert creator.process(data, "12,34").get_links("derived_from") == []
    assert (
        len(StacCreator(itempath).process(data, "12,34").get_links("derived_from")) == 1
    )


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
