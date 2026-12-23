"""/api/file-write refuses a save whose ``expected`` text differs from the disk."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dashboard_owner_helpers import as_owner

from kiro_crew.dashboard.handlers import api_file_write

OPENED = "opened\r\ntext é\n"


@pytest.fixture
def opened(tmp_path):
    """A file as the editor read it, under a tmp_path treated as $HOME."""
    f = tmp_path / "notes.md"
    f.write_bytes(OPENED.encode())
    with (
        patch("kiro_crew.sel.sel", return_value=MagicMock()),
        patch("os.path.expanduser", side_effect=lambda p: p.replace("~", str(tmp_path))),
        patch("os.path.realpath", side_effect=os.path.realpath),
        patch("pathlib.Path.home", return_value=tmp_path),
    ):
        yield f


async def _save(body: dict) -> tuple[int, dict]:
    app = web.Application()
    app.router.add_post("/api/file-write", api_file_write)
    async with TestClient(TestServer(as_owner(app))) as client:
        resp = await client.post("/api/file-write", json=body)
        return resp.status, await resp.json()


@pytest.mark.asyncio
async def test_matching_expected_writes(opened):
    status, _ = await _save({"path": str(opened), "content": "mine", "expected": OPENED})
    assert status == 200
    assert opened.read_bytes() == b"mine"


@pytest.mark.asyncio
@pytest.mark.parametrize("on_disk", ["agent wrote this", "opened\r\ntext è\n", "opened\ntext é\n"])
async def test_changed_file_is_kept_and_answers_409(opened, on_disk):
    """A new length, a same-length edit and a line-ending change are all caught."""
    opened.write_bytes(on_disk.encode())
    status, body = await _save({"path": str(opened), "content": "mine", "expected": OPENED})
    assert (status, body["code"]) == (409, "file_changed")
    assert opened.read_bytes() == on_disk.encode()


@pytest.mark.asyncio
async def test_save_without_expected_overwrites(opened):
    """An older client, or an explicit overwrite, sends no base and writes."""
    opened.write_bytes(b"agent wrote this")
    status, _ = await _save({"path": str(opened), "content": "mine"})
    assert status == 200
    assert opened.read_bytes() == b"mine"


@pytest.mark.asyncio
async def test_non_string_expected_is_rejected(opened):
    status, body = await _save({"path": str(opened), "content": "mine", "expected": 3})
    assert (status, body["code"]) == (400, "invalid_request")
    assert opened.read_bytes() == OPENED.encode()
