"""Offline checks for the CloudFront template and the static deployment planner."""

import base64
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = b"<html>public offline app</html>"
BUILD = {"index.html": PAGE, "_headers": b"host policy"}


@pytest.fixture
def planner(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import plan_aws_v25

    monkeypatch.setattr(plan_aws_v25, "rebuild", lambda: BUILD)
    site = tmp_path / "site"
    site.mkdir()
    for name, content in BUILD.items():
        (site / name).write_bytes(content)
    return plan_aws_v25, site


def test_only_the_reviewed_index_is_planned(planner, capsys):
    tool, site = planner
    (site.parent / ".env").write_bytes(b"private")
    tool.main(["--site", str(site)])
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["dry_run"] is True
    assert result["invalidate"] == ["/", "/index.html"]
    assert "private" not in output and "_headers" not in output and str(site) not in output
    obj = result["upload"]
    assert obj["key"] == "index.html" and obj["bytes"] == len(PAGE)
    assert obj["sha256"] == hashlib.sha256(PAGE).hexdigest()
    assert obj["content_type"] == "text/html; charset=utf-8"
    assert obj["cache_control"] == "public, max-age=0, s-maxage=300, must-revalidate"
    tool.main(["--site", str(site), "--checksum"])
    assert (
        base64.b64decode(capsys.readouterr().out.strip(), validate=True)
        == hashlib.sha256(PAGE).digest()
    )
    assert {p.name: p.read_bytes() for p in site.iterdir()} == BUILD
    with pytest.raises(SystemExit, match="2"):
        tool.main(["--apply"])


@pytest.mark.parametrize("extra", [".env", "notes.jsonl", "app.html", "images"])
def test_reject_extra_paths(planner, extra):
    tool, site = planner
    if extra == "images":
        (site / extra).mkdir()
    else:
        (site / extra).write_text("extra")
    with pytest.raises(ValueError, match="exactly"):
        tool.plan(site)


@pytest.mark.parametrize("name", list(BUILD))
def test_missing_directory_or_edited_file_fails(planner, name):
    tool, site = planner
    p = site / name
    p.write_bytes(b"x" * len(BUILD[name]))
    with pytest.raises(ValueError, match="differs"):
        tool.plan(site)
    p.unlink()
    with pytest.raises(ValueError, match="exactly"):
        tool.plan(site)
    p.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        tool.plan(site)


@pytest.mark.parametrize("name", ["index.html", "_headers", "site", "ancestor"])
def test_reject_symlinked_inputs(planner, name):
    tool, site = planner
    try:
        if name in BUILD:
            original = site.parent / name
            (site / name).rename(original)
            (site / name).symlink_to(original)
        else:
            alias = site.parent / "alias"
            alias.symlink_to(site if name == "site" else site.parent, target_is_directory=True)
            site = alias if name == "site" else alias / "site"
    except OSError as exc:
        pytest.skip(f"Filesystem does not permit symlinks: {exc}")
    with pytest.raises(ValueError, match="symlinks"):
        tool.plan(site)


def test_cloudfront_is_the_only_origin_reader_and_serves_only_the_index():
    template = json.loads((ROOT / "infra/aws-v25/site.json").read_text())
    resources = template["Resources"]
    assert sorted(r["Type"] for r in resources.values()) == [
        "AWS::CloudFront::Distribution",
        "AWS::CloudFront::OriginAccessControl",
        "AWS::CloudFront::ResponseHeadersPolicy",
        "AWS::S3::Bucket",
        "AWS::S3::BucketPolicy",
    ]
    props = {k: r["Properties"] for k, r in resources.items()}
    bucket = props["SiteBucket"]
    assert "WebsiteConfiguration" not in bucket
    assert bucket["PublicAccessBlockConfiguration"] == dict.fromkeys(
        ("BlockPublicAcls", "BlockPublicPolicy", "IgnorePublicAcls", "RestrictPublicBuckets"), True
    )
    assert bucket["OwnershipControls"]["Rules"] == [{"ObjectOwnership": "BucketOwnerEnforced"}]
    statements = props["SiteBucketPolicy"]["PolicyDocument"]["Statement"]
    [allow] = [s for s in statements if s["Effect"] == "Allow"]
    assert allow["Principal"] == {"Service": "cloudfront.amazonaws.com"}
    assert allow["Action"] == "s3:GetObject"
    assert allow["Resource"] == {"Fn::Sub": "${SiteBucket.Arn}/index.html"}
    assert allow["Condition"]["StringEquals"]["AWS:SourceArn"] == {
        "Fn::Sub": "arn:${AWS::Partition}:cloudfront::${AWS::AccountId}:distribution/${SiteDistribution}"
    }
    signing = props["OriginControl"]["OriginAccessControlConfig"]
    assert signing["SigningBehavior"] == "always" and signing["SigningProtocol"] == "sigv4"
    dist = props["SiteDistribution"]["DistributionConfig"]
    assert dist["DefaultRootObject"] == "index.html" and not dist.get("CacheBehaviors")
    [origin] = dist["Origins"]
    assert origin["DomainName"] == {"Fn::GetAtt": ["SiteBucket", "RegionalDomainName"]}
    assert origin["OriginAccessControlId"] == {"Fn::GetAtt": ["OriginControl", "Id"]}
    behavior = dist["DefaultCacheBehavior"]
    assert behavior["TargetOriginId"] == origin["Id"]
    assert behavior["AllowedMethods"] == ["GET", "HEAD"]
    assert behavior["ViewerProtocolPolicy"] == "redirect-to-https"
    assert behavior["ResponseHeadersPolicyId"] == {"Ref": "SiteHeaders"}
    headers = props["SiteHeaders"]["ResponseHeadersPolicyConfig"]["SecurityHeadersConfig"]
    assert headers["FrameOptions"]["FrameOption"] == "DENY"
    assert "connect-src 'none'" in headers["ContentSecurityPolicy"]["ContentSecurityPolicy"]
    assert set(template["Outputs"]) == {"SiteBucketName", "DistributionId", "SiteUrl"}
