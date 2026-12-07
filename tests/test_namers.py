import pytest
from datetime import datetime
from dep_tools.namers import DailyItemPath, DepItemPath, S3ItemPath

bucket = "test-bucket"
sensor = "ls"
dataset_id = "wofs"
version = "1.0.1"
time = "2045"
testItemPath = DepItemPath(sensor, dataset_id, version, time)
paddedItemPath = DepItemPath(sensor, dataset_id, version, time, zero_pad_numbers=True)
nonPaddedItemPath = DepItemPath(
    sensor, dataset_id, version, time, zero_pad_numbers=False
)
item_id = "001,002"
asset_name = "mean"


def test_path():
    assert (
        testItemPath.path(item_id, asset_name)
        == "dep_ls_wofs/1-0-1/001/002/2045/dep_ls_wofs_001_002_2045_mean.tif"
    )


def test_log_path():
    assert testItemPath.log_path() == "dep_ls_wofs/1-0-1/logs/dep_ls_wofs_2045_log.csv"


@pytest.mark.parametrize(
    "time, expected",
    [
        ("2045", "dep_ls_wofs/1-0-1/001/002/2045/dep_ls_wofs_001_002_2045_mean.tif"),
        (
            "1999/2000",
            "dep_ls_wofs/1-0-1/001/002/1999_2000/dep_ls_wofs_001_002_1999_2000_mean.tif",
        ),
        (
            "2023-01/2023-02",
            "dep_ls_wofs/1-0-1/001/002/2023-01_2023-02/dep_ls_wofs_001_002_2023-01_2023-02_mean.tif",
        ),
    ],
)
def test_split_date(time, expected):
    split_testItemPath = DepItemPath(sensor, dataset_id, version, time)
    assert split_testItemPath.path(item_id, asset_name) == expected


def test_basename():
    assert testItemPath.basename(item_id) == "dep_ls_wofs_001_002_2045"


def set_item_prefix():
    assert testItemPath.item_prefix == "dep_ls_wofs"


def test_padded_format_item_id_iterable():
    assert paddedItemPath._format_item_id(("66", "23"), "_") == "066_023"


def test_padded_format_item_id_iterable_int():
    assert paddedItemPath._format_item_id((66, 23), "_") == "066_023"


def test_padded_format_item_id_list_as_string():
    assert paddedItemPath._format_item_id("001,002", "_") == "001_002"


def test_padded_format_item_id_string():
    assert paddedItemPath._format_item_id("66", "_") == "066"


def test_format_item_id_iterable():
    assert testItemPath._format_item_id(("66", "23"), "_") == "066_023"


def test_format_item_id_iterable_int():
    assert testItemPath._format_item_id((66, 23), "_") == "066_023"


def test_format_item_id_list_as_string():
    assert testItemPath._format_item_id("001,002", "_") == "001_002"


def test_format_item_id_string():
    assert testItemPath._format_item_id("66", "_") == "066"


def test_format_item_id_underscore_numeric():
    assert testItemPath._format_item_id("064_020", "/") == "064/020"
    assert testItemPath._format_item_id("64_20", "/") == "064/020"
    assert testItemPath._format_item_id("64_20", "_") == "064_020"
    assert (
        testItemPath.path("064_020", asset_name)
        == "dep_ls_wofs/1-0-1/064/020/2045/dep_ls_wofs_064_020_2045_mean.tif"
    )


def test_format_item_id_underscore_non_numeric_not_split():
    assert testItemPath._format_item_id("cook_islands", "/") == "cook_islands"


def test_non_padded_format_item_id_iterable():
    assert nonPaddedItemPath._format_item_id(("66", "23"), "_") == "66_23"


def test_non_padded_format_item_id_iterable_int():
    assert nonPaddedItemPath._format_item_id((66, 23), "_") == "66_23"


def test_non_padded_format_item_id_list_as_string():
    assert nonPaddedItemPath._format_item_id("001,002", "_") == "001_002"


def test_daily_path(s3):
    s3.create_bucket(
        Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "us-west-2"}
    )
    dailyItemPath = DailyItemPath(
        bucket=bucket,
        sensor=sensor,
        dataset_id=dataset_id,
        version=version,
        time="2025-07-28 15:44:14.926241",
    )

    assert (
        dailyItemPath.path(item_id, asset_name)
        == "dep_ls_wofs/1-0-1/001/002/2025/07/28/dep_ls_wofs_001_002_2025-07-28_mean.tif"
    )


def test_daily_path_datetime(s3):
    s3.create_bucket(
        Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "us-west-2"}
    )
    dailyItemPath = DailyItemPath(
        bucket=bucket,
        sensor=sensor,
        dataset_id=dataset_id,
        version=version,
        time=datetime.fromisoformat("2025-07-28 15:44:14.926241"),
    )

    assert (
        dailyItemPath.path(item_id, asset_name)
        == "dep_ls_wofs/1-0-1/001/002/2025/07/28/dep_ls_wofs_001_002_2025-07-28_mean.tif"
    )


def test_s3_item_path_region_skips_the_lookup(monkeypatch):
    """With a region, hrefs are built without a HeadBucket request."""

    def lookup(bucket):
        raise AssertionError("looked up the region")

    monkeypatch.setattr("dep_tools.namers.get_s3_bucket_region", lookup)
    itempath = S3ItemPath(bucket, sensor, dataset_id, version, time, region="us-east-1")
    assert itempath.full_path_prefix == f"https://{bucket}.s3.us-east-1.amazonaws.com/"
