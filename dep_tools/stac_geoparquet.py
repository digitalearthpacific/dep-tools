"""Write STAC items to stac-geoparquet, streaming, with rustac and obstore.

Command line::

    dep-stac-geoparquet s3://dep-public-staging/dep_s2_geomad/1-0-0b1/ items.parquet --no-sign-request
"""

import asyncio
import json
import os
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from typing import Annotated, Any
from urllib.parse import urlparse

import obstore
from obstore.store import ObjectStore, S3Store
from pystac import Item
from rustac import GeoparquetWriter
import typer

from .aws import s3_store

Batch = list[dict[str, Any] | Item]
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"


async def write_stac_geoparquet(
    batches: Iterable[Batch] | AsyncIterable[Batch],
    path: str,
    store: ObjectStore | None = None,
) -> int:
    """Stream batches of STAC items into a stac-geoparquet file.

    Args:
        batches: Lists of STAC items, as dicts or pystac Items. The first
            non-empty batch sets the file's schema, so later items must match it.
        path: Where to write the file: a local path, or a path within `store`.
        store: An obstore store to write to. Writes locally if not given.

    Returns:
        The number of items written.
    """
    writer, count = None, 0
    async for batch in _aiter(batches):
        items = [_to_dict(i) for i in batch]
        if not items:
            continue
        if writer is None:
            # rustac resolves relative local paths against /, not the cwd
            target = path if store is not None else os.path.abspath(path)
            writer = await GeoparquetWriter.open(items, target, store=store)
        else:
            await writer.write(items)
        count += len(items)
    if writer is None:
        raise ValueError("No STAC items to write")
    await writer.finish()
    return count


async def read_stac_items(
    store: ObjectStore,
    prefix: str = "",
    suffix: str = ".stac-item.json",
    batch_size: int = 500,
    concurrency: int = 64,
) -> AsyncIterator[list[dict[str, Any]]]:
    """List `prefix` in `store` and yield the STAC items found, in batches.

    Objects whose path ends with `suffix` are read as STAC JSON, `concurrency`
    at a time, while the listing continues.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def read(path: str) -> dict[str, Any]:
        async with semaphore:
            result = await obstore.get_async(store, path)
            return json.loads(bytes(await result.bytes_async()))

    paths: list[str] = []
    async for page in obstore.list(store, prefix=prefix):
        paths += [meta["path"] for meta in page if meta["path"].endswith(suffix)]
        while len(paths) >= batch_size:
            batch, paths = paths[:batch_size], paths[batch_size:]
            yield await asyncio.gather(*map(read, batch))
    if paths:
        yield await asyncio.gather(*map(read, paths))


def _to_dict(item: dict[str, Any] | Item) -> dict[str, Any]:
    return item.to_dict() if isinstance(item, Item) else item


async def _aiter(xs):
    if isinstance(xs, AsyncIterable):
        async for x in xs:
            yield x
    else:
        for x in xs:
            yield x


def _s3(url: str, region: str, skip_signature: bool = False) -> tuple[S3Store, str]:
    """Split s3://bucket/key into a store for the bucket and the key."""
    parsed = urlparse(url)
    if parsed.scheme != "s3":
        raise ValueError(f"Expected an s3:// URL, got {url}")
    store = s3_store(parsed.netloc, region, skip_signature, PARQUET_MEDIA_TYPE)
    return store, parsed.path.lstrip("/")


def main(
    source: Annotated[
        str,
        typer.Argument(help="S3 prefix to search, e.g. s3://bucket/path/"),
    ],
    output: Annotated[
        str,
        typer.Argument(help="Output .parquet file: a local path or s3://bucket/key"),
    ],
    suffix: Annotated[
        str,
        typer.Option(help="Suffix of the STAC item files"),
    ] = ".stac-item.json",
    region: Annotated[
        str | None,
        typer.Option(
            help="AWS region of the buckets (defaults to AWS_REGION/us-west-2)"
        ),
    ] = None,
    no_sign_request: Annotated[
        bool,
        typer.Option(
            "--no-sign-request",
            help="Read the source bucket anonymously",
        ),
    ] = False,
) -> None:
    """Find the STAC items under an S3 prefix and write them to a stac-geoparquet file."""
    aws_region = (
        region
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-west-2"
    )
    source_store, prefix = _s3(source, aws_region, skip_signature=no_sign_request)
    if output.startswith("s3://"):
        store, path = _s3(output, aws_region)
    else:
        store, path = None, output

    count = asyncio.run(
        write_stac_geoparquet(
            read_stac_items(source_store, prefix, suffix), path, store
        )
    )
    print(f"Wrote {count} STAC items to {output}")


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
