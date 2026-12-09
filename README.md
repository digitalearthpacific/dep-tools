# dep-tools Python Package

This repository hosts a python package containing a set of tools to help load,
process, write, and keep track of geospatial products created as part of the
Digital Earth Pacific project. It was conceived to provide a framework to aid
scaling products across the Pacific.

## What dep-tools does

Digital Earth Pacific (DEP) makes products from free satellite data, such as
Landsat and Sentinel-2. Each product covers many Pacific countries over many
years. That is too much data for one computer at one time. dep-tools splits the
work into small tasks and runs each task the same way.

A product goes through five steps:

1. **Divide the area into tiles.** A fixed grid covers the Pacific in one
   projection (EPSG:3832), which works across the 180° meridian. Each tile is
   one task. Many tasks can run at the same time, for example in Argo
   Workflows.
2. **Find the input data.** A search of a STAC catalog, such as Microsoft
   Planetary Computer or the USGS Landsat catalog, finds the scenes for the
   tile and the time period. dep-tools also corrects some known errors in
   these catalogs.
3. **Load and process the data.** The scenes load into Xarray, and Dask reads
   them only when needed. A processor then makes the product, for example a
   cloud-free composite or a water map. The processor is usually the only part
   that each product writes itself.
4. **Write the outputs.** Each output variable becomes a cloud-optimized
   GeoTIFF (COG). The path comes from the product name, version, tile and time.
   Outputs go to S3 or to a local disk.
5. **Describe the outputs.** Each tile gets a STAC Item. The Item records the
   time period, the area and the projection. It can also record the data type
   and statistics of each band, and the size and checksum of each file. It
   also records the input scenes and the software version, so
   you can see how the output was made.

Each product repository uses these same steps. So all DEP products have the
same file layout and the same metadata, and you can find and load them with
the same tools.

The STAC Items follow STAC 1.1 and version 2 of the projection, raster and eo
extensions. dep-tools can also collect the Items of a product into one
stac-geoparquet file, so you can search a whole product quickly.

## Installation

GDAL comes bundled in the rasterio and pyogrio (via geopandas) wheels, so you
don't need to install it yourself.

dep-tools itself can be installed using pip:

```
$ pip install git+https://github.com/digitalearthpacific/dep-tools.git
```

## Development

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and listed in
`pyproject.toml`. There's no lock file: development and CI use the newest
versions `pyproject.toml` allows, as users do.

```
$ uv sync                # Install dep-tools and the test dependencies
$ uv run pytest tests    # Run the tests
$ uv sync --group docs   # Add the docs dependencies
$ uv sync --upgrade      # Update to the newest versions
```

## What is here

### Grid definition

[dep_tools/grids.py](dep_tools/grids.py) contains definitions of commonly used
tiling schemes for DE Pacific products at 10 or 30 meter resolution.

### STAC to stac-geoparquet

[dep_tools/stac_geoparquet.py](dep_tools/stac_geoparquet.py) streams STAC items into a
[stac-geoparquet](https://github.com/stac-utils/stac-geoparquet) file with
[rustac](https://github.com/stac-utils/rustac-py) and
[obstore](https://developmentseed.org/obstore/). `write_stac_geoparquet` writes
batches of items from anywhere; the `dep-stac-geoparquet` command finds every
STAC item under an S3 prefix and writes them to a local or S3 file:

```
$ dep-stac-geoparquet s3://dep-public-staging/dep_s2_geomad/1-0-0b1/ items.parquet --no-sign-request
```

### Utility functions

There are general and specific functions that can be applied
primarily to Xarray datasets and arrays related to AWS (dep_tools/aws.py),
Landsat (dep_tools/landsat_utils.py), Sentinel-2 (dep_tools/s2_utils.py) and
spatial temporal asset catalogs (i.e. STAC, dep_tools./stac_utils.py).

### Naming

[dep_tools/namers.py](dep_tools/namers.py) contains the definition
implementation to represent the local or remote (network) paths for dep products
for given arguments such as satellite sensor, dataset name, version, date, etc.

### Task framework

The DEP tools task framework is an attempt to break down the typical product
workflow into a series of common steps. It is an experimental approach whose
main goals are to avoid code redundancy and make processing steps more easily
understanding and modifiable.

The task framework consists of five primary classes:

- [Searcher](dep_tools/searchers.py): A Searcher searches for data for a given
  area or location id, typically via a STAC endpoint.
- [Loader](dep_tools/loaders.py): A Loader loads data for a given area, or other
  identifier.
- [Processor](dep_tools/processors.py): A Processor processes data to produce a
  given output. This is typically the portion of the workflow that needs
  implementation for a given product.
- [Writer](dep_tools/writers.py): A Writer takes output data and writes it
  somewhere.
- [Task](dep_tools/task.py): A Task orchestrates the steps above.
