"""How the public files are checked: gzipped grids whole, and everything else by a range."""

import gzip

import httpx
import pytest

from soppsted import national_upload as nu

GRID = b"SCTG" + bytes(range(256)) * 40


def _client(answer) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(answer))


def _grid_response(body: bytes, **changed: str) -> httpx.Response:
    headers = {
        "content-encoding": "gzip", "content-type": "application/octet-stream", "access-control-allow-origin": "*",
    } | {k.replace("_", "-"): v for k, v in changed.items()}
    return httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))


@pytest.fixture
def grid(tmp_path):
    path = tmp_path / "timing_2026.bin"
    path.write_bytes(GRID)
    return path


def test_only_the_timing_grids_are_gzipped() -> None:
    assert all(nu.is_gzipped(name) for name in nu.DAILY_FILES)
    assert not any(nu.is_gzipped(name) for name in (*nu.TILE_FILES, nu.TRAILS, nu.REPORT, "norway_manifest.json"))


def test_a_gzipped_grid_is_fetched_whole_and_compared_unpacked(grid) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        assert "range" not in request.headers and request.headers["accept-encoding"] == "gzip"
        return _grid_response(gzip.compress(GRID))

    failed, line = nu.check_public_file(_client(answer), "https://example.com/timing_2026.bin", grid)
    assert failed == [] and "200" in line


@pytest.mark.parametrize(("response", "wrong"), [
    (_grid_response(gzip.compress(GRID[:-1])), ["bytes"]),
    (_grid_response(gzip.compress(GRID)[:-20]), ["bytes"]),
    (_grid_response(GRID, content_encoding="identity"), ["gzip", "bytes"]),
    (_grid_response(gzip.compress(GRID), access_control_allow_origin="https://example.org"), ["CORS *"]),
])
def test_a_grid_that_is_not_served_right_is_reported(grid, response, wrong) -> None:
    failed, _ = nu.check_public_file(_client(lambda _: response), "https://example.com/timing_2026.bin", grid)
    assert failed == wrong


def test_an_archive_must_answer_ranges_and_stay_uncompressed(tmp_path) -> None:
    path = tmp_path / "hab_group0.pmtiles"
    path.write_bytes(GRID)

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.headers["range"] == "bytes=0-126" and request.headers["accept-encoding"] == "identity"
        headers = {"access-control-allow-origin": "*", "content-range": f"bytes 0-126/{len(GRID)}"}
        return httpx.Response(206, headers=headers, stream=httpx.ByteStream(GRID[:127]))

    assert nu.check_public_file(_client(answer), "https://example.com/hab_group0.pmtiles", path)[0] == []
    whole = httpx.Response(200, headers={"access-control-allow-origin": "*"}, stream=httpx.ByteStream(GRID))
    failed, _ = nu.check_public_file(_client(lambda _: whole), "https://example.com/hab_group0.pmtiles", path)
    assert failed == ["status 206", "size", "bytes"]
