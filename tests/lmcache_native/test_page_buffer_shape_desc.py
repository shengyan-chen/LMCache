# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared native page buffer descriptor."""

# First Party
from lmcache.lmcache_native import PageBufferShapeDesc


def test_per_head_kv_packing_is_opt_in() -> None:
    desc = PageBufferShapeDesc()
    assert desc.pack_kv_per_head is False

    desc.pack_kv_per_head = True
    assert desc.pack_kv_per_head is True
    assert PageBufferShapeDesc().pack_kv_per_head is False
