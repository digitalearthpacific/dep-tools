from io import BytesIO

from geopandas import GeoDataFrame, read_file
from shapely.geometry import box

from dep_tools.aws import get_s3_bucket_region, write_to_s3

TEST_BUCKET_NAME = "dep-test-bucket"


def test_get_s3_bucket_region(s3):
    s3.create_bucket(
        Bucket=TEST_BUCKET_NAME,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    region = get_s3_bucket_region(TEST_BUCKET_NAME)
    assert region == "us-west-2"


def test_write_to_s3_geodataframe(s3):
    s3.create_bucket(
        Bucket=TEST_BUCKET_NAME,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    d = GeoDataFrame(geometry=[box(-170, 0, -169, 1)], crs=4326)
    write_to_s3(d, path="test.gpkg", bucket=TEST_BUCKET_NAME, driver="GPKG", client=s3)
    body = s3.get_object(Bucket=TEST_BUCKET_NAME, Key="test.gpkg")["Body"].read()
    assert read_file(BytesIO(body)).geometry[0].equals(d.geometry[0])
