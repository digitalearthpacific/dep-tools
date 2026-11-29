"""Write STAC items to stac-geoparquet, streaming, with rustac and obstore.

Command line::

    dep-stac-geoparquet s3://dep-public-staging/dep_s2_geomad/1-0-0b1/ items.parquet --no-sign-request
"""

import argparse
import asyncio
import json
import os
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from typing import Any
from urllib.parse import urlparse

import boto3
import obstore
from obstore.auth.boto3 import Boto3CredentialProvider
from obstore.store import ObjectStore, S3Store
from pystac import Item
from rustac import GeoparquetWriter

Batch = list[dict[str, Any] | Item]
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"


def s3_store(bucket: str, region: str, skip_signature: bool = False) -> S3Store:
    """An obstore store for `bucket`, using boto3's credentials (as the rest of
    dep-tools does, including SSO profiles) unless `skip_signature` is set.
    Parquet is the default content type for objects written through it."""
    credentials = (
        {}
        if skip_signature
        else dict(credential_provider=Boto3CredentialProvider(boto3.Session()))
    )
    return S3Store(
        bucket,
        region=region,
        skip_signature=skip_signature,
        client_options={"default_content_type": PARQUET_MEDIA_TYPE},
        **credentials,
    )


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
    return s3_store(parsed.netloc, region, skip_signature), parsed.path.lstrip("/")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dep-stac-geoparquet",
        description="Find the STAC items under an S3 prefix and write them to a stac-geoparquet file.",
    )
    parser.add_argument("source", help="S3 prefix to search, e.g. s3://bucket/path/")
    parser.add_argument(
        "output", help="Output .parquet file: a local path or s3://bucket/key"
    )
    parser.add_argument(
        "--suffix",
        default=".stac-item.json",
        help="Suffix of the STAC item files (default: %(default)s)",
    )
    parser.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-west-2",
        help="AWS region of the buckets (default: %(default)s)",
    )
    parser.add_argument(
        "--no-sign-request",
        action="store_true",
        help="Read the source bucket anonymously",
    )
    args = parser.parse_args(argv)

    source, prefix = _s3(args.source, args.region, skip_signature=args.no_sign_request)
    if args.output.startswith("s3://"):
        store, path = _s3(args.output, args.region)
    else:
        store, path = None, args.output

    count = asyncio.run(
        write_stac_geoparquet(read_stac_items(source, prefix, args.suffix), path, store)
    )
    print(f"Wrote {count} STAC items to {args.output}")


if __name__ == "__main__":
    main()
