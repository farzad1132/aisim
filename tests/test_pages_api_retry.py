# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import http.client
import urllib.error

import pytest

from scripts.pages.prepare_e2e_accuracy_pages import with_retry


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com/x", code, "err", {}, None)


def _flaky(errors, result="ok"):
    calls = []

    def call():
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return result

    return call, calls


def test_retries_502_then_succeeds():
    call, calls = _flaky([_http_error(502), http.client.RemoteDisconnected("gone")])
    sleeps = []
    assert with_retry(call, sleep=sleeps.append) == "ok"
    assert len(calls) == 3
    assert sleeps == [2, 4]


def test_gives_up_after_five_tries_and_reraises_last_error():
    errors = [_http_error(503) for _ in range(5)]
    call, calls = _flaky(errors)
    sleeps = []
    with pytest.raises(urllib.error.HTTPError) as exc:
        with_retry(call, sleep=sleeps.append)
    assert exc.value is errors[-1]
    assert len(calls) == 5
    assert sleeps == [2, 4, 8, 16]


@pytest.mark.parametrize("code", [302, 400, 403, 404])
def test_does_not_retry_non_transient_http_errors(code):
    call, calls = _flaky([_http_error(code)])
    sleeps = []
    with pytest.raises(urllib.error.HTTPError):
        with_retry(call, sleep=sleeps.append)
    assert len(calls) == 1
    assert sleeps == []
