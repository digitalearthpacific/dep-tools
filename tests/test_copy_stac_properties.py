from datetime import datetime

import odc.stac
from pystac import Item
from pystac_client import Client
import pytest
from xarray import Dataset

from dep_tools.stac_utils import copy_stac_properties, use_alternate_s3_href


@pytest.fixture
def item():
    client = Client.open(
        "https://landsatlook.usgs.gov/stac-server",
        modifier=use_alternate_s3_href,
    )
    return next(
        client.search(ids=["LC08_L2SR_076068_20201231_20210308_02_T2_SR"]).items()
    )


@pytest.fixture
def ds(item):
    return odc.stac.load([item], chunks=dict(x=1024, y=1024))


def test_copy_stac_properties(item, ds):
    output = copy_stac_properties(item, ds)
    props = {k: v for k, v in item.properties.items() if not k.startswith("proj:")}
    output_props = output.attrs["stac_properties"]
    props["start_datetime"] = output_props["start_datetime"]
    props["end_datetime"] = output_props["end_datetime"]
    assert props == output_props


def test_copy_stac_properties_with_existings(item, ds):
    ds.attrs["stac_properties"] = {"a": 1}
    output = copy_stac_properties(item, ds)
    output_props = output.attrs["stac_properties"]
    props = {k: v for k, v in item.properties.items() if not k.startswith("proj:")}
    props["start_datetime"] = output_props["start_datetime"]
    props["end_datetime"] = output_props["end_datetime"]
    props["a"] = 1
    assert props == output.attrs["stac_properties"]


def test_copy_stac_properties_drops_proj():
    item = Item(
        "a",
        None,
        None,
        datetime(2020, 1, 1),
        {
            "datetime": "2020-01-01T00:00:00Z",
            "proj:epsg": 32601,
            "proj:shape": [1, 1],
            "eo:cloud_cover": 1,
        },
    )
    output = copy_stac_properties(item, Dataset())
    assert not any(k.startswith("proj:") for k in output.attrs["stac_properties"])
    assert output.attrs["stac_properties"]["eo:cloud_cover"] == 1
