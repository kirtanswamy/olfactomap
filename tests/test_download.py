import pytest

from scripts.download_openpom import URL, validate_source_url


def test_validated_openpom_url_is_https_and_allowlisted():
    validate_source_url(URL)


def test_downloader_rejects_unexpected_host_or_path():
    with pytest.raises(ValueError):
        validate_source_url("https://example.com/curated.csv")


def test_ci_does_not_download_external_data():
    from pathlib import Path

    workflow = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"
    assert "download_openpom.py" not in workflow.read_text(encoding="utf-8")
