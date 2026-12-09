from datetime import datetime

from pystac import Item, ItemCollection
import pytest

from dep_tools.utils import fix_bad_epsgs

PROJ_V1 = "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
PROJ_V2 = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"


def landsat_item(properties: dict, extension: str) -> Item:
    return Item(
        "a",
        None,
        None,
        datetime(2020, 1, 1),
        properties,
        stac_extensions=[extension],
        collection="landsat-c2-l2",
    )


@pytest.mark.parametrize(
    "properties, extension",
    [({"proj:epsg": 3261}, PROJ_V1), ({"proj:code": "EPSG:3261"}, PROJ_V2)],
)
def test_fix_bad_epsgs(properties, extension):
    item = landsat_item(properties, extension)
    fix_bad_epsgs(ItemCollection([item], clone_items=False))
    assert item.properties == {"proj:code": "EPSG:32601"}


def test_fix_bad_epsgs_ignores_good_and_other_items():
    good = landsat_item({"proj:code": "EPSG:32601"}, PROJ_V2)
    other = landsat_item({"proj:code": "EPSG:3261"}, PROJ_V2)
    other.collection_id = "sentinel-2-l2a"
    no_ext = landsat_item({}, PROJ_V2)
    no_ext.stac_extensions = []
    fix_bad_epsgs(ItemCollection([good, other, no_ext], clone_items=False))
    assert good.properties["proj:code"] == "EPSG:32601"
    assert other.properties["proj:code"] == "EPSG:3261"
