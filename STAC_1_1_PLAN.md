# dep-tools → STAC v1.1 + projection/raster/eo v2.x

## Context
rio-stac PR #97 (your fork, pinned in `pyproject.toml` `[tool.uv.sources]`) writes STAC 1.1 band metadata (`bands`, `data_type`, `nodata`, `statistics`, `raster:*`/`eo:*` v2) and `proj:code`, and auto-declares the proj/raster/eo extension URLs. dep-tools passes its own `assets=` to `create_stac_item`, so rio-stac writes those as-is — dep-tools must compute band fields per asset itself. The uncommitted working tree already does a first pass (`utils.band_fields`, EO_SCHEMA removed, `bands` override merge). This plan finishes it, moves the band-field logic upstream, and deletes what dep-tools no longer needs.

## 1. rio-stac PR #97: public band-field function
In a clone of `willjnz/rio-stac` branch `stac-v1.1-eo-raster-v2.0`, `rio_stac/stac.py`:
- Add `get_asset_band_fields(src_dst, with_raster=False, with_eo=False, with_statistics=True, max_size=1024, histogram_bins=10, histogram_range=None) -> Dict` — the existing `merge_and_deduplicate_asset_band_fields(get_core_asset_bands_info, get_eo_info, get_raster_info, get_pixel_info)` block lifted out of `create_stac_item`.
- `create_stac_item` calls it (no behaviour change). Add a test; push; bump the `rev` in dep-tools `pyproject.toml`.

## 2. dep-tools band fields (`only with_raster`, warn otherwise)
- Delete `band_fields` from `dep_tools/utils.py` (and its rio-stac imports); call `rio_stac.stac.get_asset_band_fields(src, with_raster=True)` in `aws._cog_write_metadata` and `stac_utils.get_stac_item`.
- `get_stac_item`: when `with_raster` is falsy, `warnings.warn(...)` that assets will lack STAC 1.1 band fields (`data_type`, `nodata`, `statistics`); pass `with_raster=True` to get them.
- Rename the unreleased `raster_info` param/attr → `band_fields` in `stac_utils.py` (`StacCreator.process`, `get_stac_item`), `writers.py` (`DsCogWriter`), `task.py:171-179`. Type `dict[str, dict]`.
- Keep the `bands` list merge for `asset_overrides["extra_fields"]` (already in tree); docstring already updated.

## 3. Remove v1 leftovers / unneeded code
- `stac_utils.copy_stac_properties`: drop `proj:*` keys copied from the input Item — the output's projection comes from its own COG via `with_proj=True`, and stale `proj:epsg`/`proj:wkt2` would make the item invalid against projection v2.1.
- `utils.fix_bad_epsgs`: collapse the `proj:epsg`/`proj:code` branches into one using `item.ext.proj.epsg` (pystac reads/writes either field).
- EO_SCHEMA + `has_eo_bands` already deleted (rio-stac declares eo/raster/proj from the fields).

## 4. Best-practices (v1.1.0) check — no change needed
Single band fields on the asset, shared fields hoisted (rio-stac); roles `data`/`metadata`/`thumbnail`; absolute self href + collection link; PNG thumbnail ≤512px; projection at item level (all assets share a grid); `start/end_datetime` ranges; `stac_version` 1.1.0 (pystac ≥1.16). File v2.1.0 and processing v1.3.0 are the latest.

## 5. Tests (`tests/test_get_stac_item.py`)
- Line ~770: `assert item.properties["proj:code"] == "EPSG:3832"` (replaces the always-true `in` check).
- New: no `with_raster` → `pytest.warns(UserWarning)` and no `data_type` on assets.
- New: `copy_stac_properties` drops input `proj:epsg`.
- New: `item.stac_version == "1.1.0"` and extension list contains raster/projection v2 URLs, no v1 ones.

## Verification
- `uv run pytest -q` (all pass, no `is replaced by` warnings from rio-stac).
- `uv run python` snippet: build an item from `tests/data/...wofs.tif` with `with_raster=True`, print JSON; check `data_type`/`nodata`/`statistics`/`raster:*` on the asset, `proj:code`, and `item.validate()` passes (needs network for schemas).
