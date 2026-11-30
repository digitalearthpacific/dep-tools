import asyncio
import json

import obstore
import rustac
from obstore.store import MemoryStore

from dep_tools.stac_geoparquet import read_stac_items, write_stac_geoparquet


def _item(i: int) -> dict:
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": f"item-{i}",
        "geometry": {"type": "Point", "coordinates": [178.0 + i / 100, -18.0]},
        "bbox": [178.0 + i / 100, -18.0, 178.0 + i / 100, -18.0],
        "properties": {"datetime": "2025-01-01T00:00:00Z"},
        "links": [],
        "assets": {"red": {"href": f"s3://bucket/item-{i}_red.tif"}},
    }


def test_stac_items_to_geoparquet(tmp_path, monkeypatch):
    store = MemoryStore()
    for i in range(7):
        obstore.put(
            store,
            f"prefix/{i:03d}/item-{i}.stac-item.json",
            json.dumps(_item(i)).encode(),
        )
    obstore.put(store, "prefix/000/item-0_red.tif", b"not a STAC item")
    obstore.put(store, "other/item-99.stac-item.json", json.dumps(_item(99)).encode())

    monkeypatch.chdir(tmp_path)
    out = "items.parquet"  # relative, resolved against the cwd
    # A batch size of 3 makes the writer stream across several batches
    count = asyncio.run(
        write_stac_geoparquet(read_stac_items(store, "prefix/", batch_size=3), out)
    )

    assert count == 7
    ids = sorted(f["id"] for f in rustac.read_sync(out)["features"])
    assert ids == [f"item-{i}" for i in range(7)]
