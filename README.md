# dep-tools Python Package

This repository hosts a python package containing a set of tools to help load,
process, write, and keep track of geospatial products created as part of the
Digital Earth Pacific project. It was conceived to provide a framework to aid
scaling products across the Pacific.

## Installation

GDAL comes bundled in the rasterio and pyogrio (via geopandas) wheels, so you
don't need to install it yourself.

Install `depacific-tools` from PyPI (the Python import name is `dep_tools`):

```
$ pip install depacific-tools
```

Or with uv:

```
$ uv add depacific-tools
```

To install the latest unreleased commits directly from GitHub:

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

## Releasing

Versions are derived from git tags via `setuptools-scm`. Publishing a GitHub
Release with a version tag (e.g. `v0.7.0`) triggers
[`.github/workflows/publish.yml`](.github/workflows/publish.yml) to build and
publish `depacific-tools` to PyPI using Trusted Publishing (OIDC). Running the
workflow manually via `workflow_dispatch` publishes to TestPyPI.
