"""The Provider panel must be able to *remove* a key, not only set one.

The panel's contract was "an empty field keeps the current value", which is
what lets the form change only the model.  That same rule made removal
impossible: an operator who cleared the key field and pressed apply got the
old key straight back, and the only way to drop it was to edit ``.env`` by
hand.  ``clear_key`` is the explicit removal, and these tests pin it:

* an empty ``api_key`` still means "unchanged";
* ``clear_key`` empties the stored key and rewrites ``.env`` with an empty
  value;
* asking for both at once is an error, not a silent conflict resolution;
* the file is rewritten byte for byte otherwise - CRLF stays CRLF, comments
  and unrelated keys survive.
"""
from __future__ import annotations

import pytest

from app import main
from app.main import _requested_key
from app.schemas import ProviderIn


# -- the request contract ---------------------------------------------------


def test_an_empty_key_field_means_unchanged() -> None:
    # The rule the form relies on: change only the model, keep the key.
    assert _requested_key(ProviderIn(model="glm-5-3")) is None
    assert _requested_key(ProviderIn(api_key="   ")) is None


def test_a_pasted_key_is_the_new_key() -> None:
    assert _requested_key(ProviderIn(api_key="venice-abc")) == "venice-abc"
    assert _requested_key(ProviderIn(api_key="  venice-abc  ")) == "venice-abc"


def test_clear_key_asks_for_the_key_to_be_removed() -> None:
    # The empty string, not None: "set the key to nothing" is a change.
    assert _requested_key(ProviderIn(clear_key=True)) == ""


def test_clearing_and_pasting_at_once_is_refused() -> None:
    with pytest.raises(ValueError):
        _requested_key(ProviderIn(api_key="venice-abc", clear_key=True))


def test_the_schema_defaults_to_not_clearing_the_key() -> None:
    # A form that posts an empty key field must not wipe the key by accident.
    assert ProviderIn().clear_key is False
    assert ProviderIn(api_key="venice-abc").clear_key is False


# -- the .env rewrite --------------------------------------------------------


def _env(tmp_path, body: str, monkeypatch):
    """A throwaway .env, wired in place of the repository one.

    ``_write_env`` edits the real ``.env`` in the repository root, so the
    tests must redirect it - otherwise a test run would rewrite (or worse,
    empty) the operator's live configuration.
    """
    path = tmp_path / ".env"
    path.write_bytes(body.encode("utf-8"))
    monkeypatch.setattr(main, "_env_path", lambda: path)
    return path


def test_writing_an_empty_key_removes_it_from_the_file(tmp_path, monkeypatch) -> None:
    path = _env(
        tmp_path,
        "# Written by the operator console (/api/provider).\r\n"
        "AV2_LLM_PROVIDER=venice\r\n"
        "AV2_OLLAMA_API_KEY=venice-secret\r\n"
        "AV2_PLANNER_MODEL=glm-5-3-flash-uncensored\r\n",
        monkeypatch,
    )
    main._write_env({"AV2_OLLAMA_API_KEY": ""})
    text = path.read_bytes().decode("utf-8")
    assert "AV2_OLLAMA_API_KEY=\r\n" in text
    assert "venice-secret" not in text


def test_the_rewrite_keeps_crlf_comments_and_unrelated_keys(tmp_path, monkeypatch) -> None:
    path = _env(
        tmp_path,
        "# a comment\r\n"
        "AV2_LLM_PROVIDER=venice\r\n"
        "AV2_OLLAMA_API_KEY=venice-secret\r\n"
        "AV2_SOMETHING_ELSE=keep me\r\n",
        monkeypatch,
    )
    main._write_env({"AV2_OLLAMA_API_KEY": ""})
    raw = path.read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")  # no stray bare LF
    text = raw.decode("utf-8")
    assert "# a comment" in text
    assert "AV2_SOMETHING_ELSE=keep me" in text
    assert text.endswith("\r\n")


def test_the_rewrite_keeps_lf_line_endings(tmp_path, monkeypatch) -> None:
    path = _env(tmp_path, "AV2_OLLAMA_API_KEY=venice-secret\nAV2_OTHER=1\n", monkeypatch)
    main._write_env({"AV2_OLLAMA_API_KEY": ""})
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw == b"AV2_OLLAMA_API_KEY=\nAV2_OTHER=1\n"


def test_a_missing_key_is_added_rather_than_dropped(tmp_path, monkeypatch) -> None:
    path = _env(tmp_path, "AV2_LLM_PROVIDER=venice\n", monkeypatch)
    main._write_env({"AV2_OLLAMA_API_KEY": ""})
    text = path.read_bytes().decode("utf-8")
    assert "AV2_OLLAMA_API_KEY=" in text
    assert "AV2_LLM_PROVIDER=venice" in text


def test_a_key_that_is_not_writable_is_ignored(tmp_path, monkeypatch) -> None:
    path = _env(tmp_path, "AV2_OLLAMA_API_KEY=venice-secret\n", monkeypatch)
    main._write_env({"AV2_SOME_OTHER_KEY": "x"})
    text = path.read_bytes().decode("utf-8")
    assert "venice-secret" in text
    assert "AV2_SOME_OTHER_KEY" not in text
