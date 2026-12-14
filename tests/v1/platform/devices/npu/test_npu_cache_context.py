# SPDX-License-Identifier: Apache-2.0

"""Tests for NPU cache-context helpers.

``_TempNpuBuffer`` is built from a real :class:`KVLayerGroupsManager` on CPU,
the same way ``test_gpu_cache_context.py`` builds ``_TempGPUBuffer``.
``NpuCacheContext`` itself requires ``device.type == "npu"``, so close / spec /
pointer tests use test doubles (same pattern as ``test_musa_cache_context.py``).
One ``@requires_npu`` case checks staging actually lands on device.
"""

# Standard
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
import contextlib

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.buffer_registration import BufferRegistration
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_format.types import LayoutHints
from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
from lmcache.v1.common.utils import get_group_data_ptrs
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.devices.cpu.stub_cpu_device import StubCPUDevice
from lmcache.v1.platform.devices.npu import NpuDeviceSpec
from lmcache.v1.platform.devices.npu import cache_context as npu_ctx_mod
from lmcache.v1.platform.devices.npu.cache_context import (
    NpuCacheContext,
    _NpuHostCallbackStream,
    _TempNpuBuffer,
)
import lmcache.lmcache_native as lmcache_native

requires_npu = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU hardware is required",
)

NL, NB, BS, W, NH, HS = 4, 8, 16, 576, 2, 8
CHUNK = 256
DT = torch.float32
F = lmcache_native.EngineKVFormat

_RANK3 = (F.NL_X_NB_BS_HS, F.NL_X_NP_X_NB_BS_ONE_HS)
_ALL = tuple(range(NL))
_DENSE = (EngineGroupInfo(0, _ALL, BS),)
_NHD: LayoutHints = {"kv_layout": "NHD"}


def _packed_planes(widths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    # Independently-allocated unequal-width planes disagree on dim-0 byte
    # stride; vLLM-Ascend packs them in one buffer so KVLayerGroupsManager
    # can store a single block_stride_elems.
    packed = torch.zeros(NB, BS, 1, sum(widths), dtype=DT)
    planes: list[torch.Tensor] = []
    offset = 0
    for width in widths:
        planes.append(packed[..., offset : offset + width])
        offset += width
    return tuple(planes)


def _caches(kind: str) -> tuple[list[Any], Any]:
    if kind == "mla":
        return [torch.zeros(NB, BS, W, dtype=DT) for _ in range(NL)], F.NL_X_NB_BS_HS
    if kind == "mla_tuple":
        return [_packed_planes((8, 2)) for _ in range(NL)], F.NL_X_NP_X_NB_BS_ONE_HS
    if kind == "dsa_tuple":
        return [_packed_planes((8, 2, 4)) for _ in range(NL)], F.NL_X_NP_X_NB_BS_ONE_HS
    if kind == "fused":
        return [
            torch.zeros(NB, BS, NH, 2 * HS, dtype=DT) for _ in range(NL)
        ], F.NL_X_NB_BS_NH_CS
    raise ValueError(kind)


def _manager(kind: str, compress_ratio: int = 1) -> KVLayerGroupsManager:
    caches, fmt = _caches(kind)
    infos: tuple[EngineGroupInfo, ...] = ()
    if compress_ratio > 1:
        infos = (
            EngineGroupInfo(0, tuple(range(NL)), tokens_per_block=BS * compress_ratio),
        )
    return KVLayerGroupsManager(
        caches,
        engine_kv_formats=[fmt] * NL,
        engine_group_infos=infos,
        lmcache_tokens_per_chunk=CHUNK,
    )


def _expected_kernel_group_shape(
    manager: KVLayerGroupsManager, num_tokens: int, kernel_group_idx: int
) -> torch.Size:
    """MLA/DSA tuples are rank-3 ``[L, slots, W]``; fused KV is rank-4."""
    group = manager.kernel_groups[kernel_group_idx]
    num_slots = num_tokens * group.slots_per_block // group.tokens_per_block
    if group.engine_kv_format in _RANK3:
        return torch.Size((group.num_layers, num_slots, group.hidden_dim_size))
    sd = group.shape_desc
    return torch.Size((sd.kv_size, group.num_layers, num_slots, group.hidden_dim_size))


def _make_temp_buffer(
    manager: KVLayerGroupsManager,
    max_batch_size: int = 4,
) -> _TempNpuBuffer:
    return _TempNpuBuffer(
        kv_layer_groups_manager=manager,
        transfer_descs=tuple(group.shape_desc for group in manager.kernel_groups),
        lmcache_tokens_per_chunk=CHUNK,
        device=torch.device("cpu"),
        max_batch_size=max_batch_size,
    )


@dataclass
class _Layer:
    planes: tuple[torch.Tensor, ...] | torch.Tensor

    def to_tensor(self) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """Supply real layer views without sharing CPU storage over NPU IPC."""
        return self.planes


def _register_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    layers: list[_Layer],
    hints: LayoutHints,
    groups: tuple[EngineGroupInfo, ...],
) -> NpuCacheContext:
    """Exercise NPU registration with CPU allocation and stream stand-ins."""

    class _CpuAllocation(str):
        # The context probes device.type. Torch factories accept a device string.
        type = "npu"

    monkeypatch.setattr(npu_ctx_mod, "get_device", lambda _: _CpuAllocation("cpu"))
    monkeypatch.setattr(npu_ctx_mod, "torch_dev", StubCPUDevice())
    return NpuCacheContext(cast(KVCache, layers), CHUNK, hints, groups)


@pytest.mark.parametrize(("heads", "width"), [(1, 256), (2, 512)])
@pytest.mark.parametrize("interleaved", [False, True])
def test_registration_packs_bf16_nhd_per_head(
    monkeypatch: pytest.MonkeyPatch, heads: int, width: int, interleaved: bool
) -> None:
    """Staging, Host objects and kernel descriptors agree even for padded blocks."""
    shape = (NB, 2, BS, heads, 128) if interleaved else (2, NB, BS, heads, 128)
    layers = [
        _Layer(torch.empty(shape, dtype=torch.bfloat16).unbind(int(interleaved)))
        for _ in range(NL)
    ]
    with contextlib.closing(_register_on_cpu(monkeypatch, layers, _NHD, _DENSE)) as ctx:
        assert ctx.get_temp_kernel_group_buffer(0, 0).shape == (1, NL, CHUNK, width)
        assert ctx.get_kernel_group_shape_dtype(2 * CHUNK, 0) == (
            torch.Size((1, NL, 2 * CHUNK, width)),
            torch.bfloat16,
        )
        assert ctx.get_kv_buffer_shape(BS) == (1, NL, BS, width)
        assert ctx.cache_size_per_token() == NL * width * 2
        desc = ctx.get_shape_desc(0)
        assert desc.pack_kv_per_head
        assert (desc.kv_size, desc.num_planes, desc.nh, desc.hs) == (2, 2, heads, 128)
        assert desc.plane_block_stride_bytes == tuple(
            t.stride(0) * 2 for t in layers[0].planes
        )
        assert not ctx.kv_layer_groups_manager.get_shape_desc(0).pack_kv_per_head


@pytest.mark.parametrize("fmt", [F.NL_X_NB_TWO_BS_NH_HS, F.NL_X_NP_X_NB_BS_ONE_HS])
def test_registration_preserves_other_bf16_layouts(
    monkeypatch: pytest.MonkeyPatch, fmt: lmcache_native.EngineKVFormat
) -> None:
    """Opaque pages and unequal-width MLA planes keep their original layouts."""
    expected: tuple[int, ...]
    if fmt == F.NL_X_NB_TWO_BS_NH_HS:
        layers = [
            _Layer(torch.empty(NB, 2, BS, NH, HS, dtype=torch.bfloat16))
            for _ in range(NL)
        ]
        expected = (2, NL, CHUNK, NH * HS)
    else:
        layers = [
            _Layer(tuple(t.bfloat16() for t in _packed_planes((8, 2))))
            for _ in range(NL)
        ]
        expected = (NL, CHUNK, 10)
    with contextlib.closing(_register_on_cpu(monkeypatch, layers, _NHD, _DENSE)) as ctx:
        assert ctx.get_engine_kv_format(0) == fmt
        assert not ctx.get_shape_desc(0).pack_kv_per_head
        assert ctx.get_temp_kernel_group_buffer(0, 0).shape == expected


@pytest.mark.parametrize(
    ("hints", "groups"),
    [
        pytest.param({}, _DENSE, id="unknown-layout"),
        pytest.param({"kv_layout": "HND"}, _DENSE, id="hnd"),
        pytest.param(_NHD, (), id="no-engine-metadata"),
        pytest.param(_NHD, (EngineGroupInfo(0, _ALL),), id="unknown-bs"),
        pytest.param(_NHD, (EngineGroupInfo(0, _ALL, 2 * BS),), id="sub-page"),
        pytest.param(
            _NHD, (EngineGroupInfo(0, _ALL, BS, sw_size_tokens=BS),), id="window"
        ),
        pytest.param(
            _NHD, (EngineGroupInfo(0, _ALL, BS, recurrent_state=True),), id="recurrent"
        ),
        pytest.param(
            _NHD, (EngineGroupInfo(0, _ALL, BS, extra_object_group_tag=1),), id="aux"
        ),
        pytest.param(
            _NHD, (EngineGroupInfo(0, _ALL, BS, tp_replicas=2, dcp_shards=2),), id="dcp"
        ),
        pytest.param(_NHD, (EngineGroupInfo(0, _ALL[:-1], BS),), id="excluded-layer"),
        pytest.param(
            _NHD,
            (EngineGroupInfo(0, (0, 1), BS), EngineGroupInfo(1, (2, 3), BS)),
            id="multiple-groups",
        ),
    ],
)
def test_registration_keeps_split_for_other_groups(
    monkeypatch: pytest.MonkeyPatch,
    hints: LayoutHints,
    groups: tuple[EngineGroupInfo, ...],
) -> None:
    """Only a single complete, explicitly described dense group can opt in."""
    layers = [
        _Layer(torch.empty(2, NB, BS, NH, HS, dtype=torch.bfloat16).unbind())
        for _ in range(NL)
    ]
    with contextlib.closing(
        _register_on_cpu(monkeypatch, layers, hints, groups)
    ) as ctx:
        for i in range(ctx.kv_layer_groups_manager.num_kernel_groups):
            assert not ctx.get_shape_desc(i).pack_kv_per_head
            assert ctx.get_temp_kernel_group_buffer(0, i).shape[0] == 2


@pytest.mark.parametrize("case", ["fp16", "v-dtype", "v-width", "v-stride"])
def test_registration_checks_both_planes_on_every_layer(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The first layer's K geometry alone cannot establish a packed layout."""
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    layers = [
        _Layer(torch.empty(2, NB, BS, NH, HS, dtype=dtype).unbind()) for _ in range(NL)
    ]
    k, v = layers[-1].planes
    if case == "v-dtype":
        v = v.half()
    elif case == "v-width":
        v = torch.empty(NB, BS, NH, 2 * HS, dtype=dtype)
    elif case == "v-stride":
        v = torch.empty(NB, 2, BS, NH, HS, dtype=dtype)[:, 1]
    layers[-1] = _Layer((k, v))
    with contextlib.closing(_register_on_cpu(monkeypatch, layers, _NHD, _DENSE)) as ctx:
        assert not ctx.get_shape_desc(0).pack_kv_per_head
        assert ctx.get_temp_kernel_group_buffer(0, 0).shape == (2, NL, CHUNK, NH * HS)


class _FakeStream:
    def __init__(self) -> None:
        self.npu_stream = 0x1234
        self.synchronized = 0

    def synchronize(self) -> None:
        self.synchronized += 1


def test_host_callback_stream_ptr_reads_npu_stream() -> None:
    adapter = _NpuHostCallbackStream(_FakeStream())
    assert adapter.ptr == 0x1234


def test_host_callback_stream_launch_runs_callback_inline_after_sync() -> None:
    stream = _FakeStream()
    adapter = _NpuHostCallbackStream(stream)
    seen: list[Any] = []
    adapter.launch_host_func(seen.append, 42)
    assert seen == [42]
    assert stream.synchronized == 1


class TestTempNpuBuffer:
    @pytest.mark.parametrize("kind", ["mla", "mla_tuple", "fused"])
    @pytest.mark.parametrize("compress_ratio", [1, 2], ids=["1x", "2x"])
    def test_temp_buffer_shape_and_dtype(self, kind: str, compress_ratio: int) -> None:
        manager = _manager(kind, compress_ratio=compress_ratio)
        buf = _make_temp_buffer(manager)
        kg = manager.kernel_groups[0]
        assert kg.tokens_per_block // kg.slots_per_block == compress_ratio
        for num_tokens in (CHUNK, 2 * CHUNK):
            shape, dtype = buf.get_kernel_group_shape_dtype(num_tokens, 0)
            assert shape == _expected_kernel_group_shape(manager, num_tokens, 0)
            assert dtype == kg.dtype
        assert buf.buffer.data_ptr() % (2 * 1024 * 1024) == 0
        assert buf.buffer.is_contiguous()
        view = buf.get_temp_kernel_group_buffer(0, 0)
        chunk_shape, _ = buf.get_kernel_group_shape_dtype(CHUNK, 0)
        assert view.shape == chunk_shape
        flat = buf.get_temp_object_group_buffer(0, 0)
        assert flat.dtype == torch.uint8
        assert flat.nbytes == chunk_shape.numel() * kg.dtype.itemsize

    @pytest.mark.parametrize("kind", ["mla", "mla_tuple", "fused"])
    def test_temp_buffer_object_group_view_is_contiguous_union(self, kind: str) -> None:
        buf = _make_temp_buffer(_manager(kind), max_batch_size=2)
        kg0 = buf.get_temp_kernel_group_buffer(1, 0)
        flat = buf.get_temp_object_group_buffer(1, 0)
        assert kg0.data_ptr() == flat.data_ptr()
        assert buf.max_batch_size == 2


@pytest.mark.parametrize("kind", ["mla", "mla_tuple", "dsa_tuple", "fused"])
def test_kernel_group_kv_pointers_returns_int64_pointer_table(kind: str) -> None:
    """CUDA-shaped int64 table: one ptr/layer, or interleaved planes for tuples."""
    caches, fmt = _caches(kind)
    ptrs = get_group_data_ptrs(caches, fmt, list(range(NL)))
    table = torch.tensor(ptrs, dtype=torch.int64)

    class _TestContext(NpuCacheContext):
        def __init__(self) -> None:
            self.group_kv_pointers_ = [table]  # type: ignore[assignment]

    entries = _TestContext().get_kernel_group_kv_pointers(0)
    assert isinstance(entries, torch.Tensor)
    assert entries.dtype == torch.int64
    assert entries.dim() == 1
    assert entries.tolist() == ptrs


@pytest.mark.parametrize("with_stream", [True, False], ids=["stream", "no_stream"])
@pytest.mark.parametrize("n_wrappers", [0, 1, 2], ids=["empty", "one", "two"])
def test_close_synchronizes_before_releasing_ipc_owners(
    with_stream: bool, n_wrappers: int
) -> None:
    """Context close waits for transfers, releases owners, and is idempotent."""
    calls: list[str] = []

    class _Stream:
        def synchronize(self) -> None:
            calls.append("synchronize")

    class _Wrapper:
        def __init__(self, name: str) -> None:
            self.name = name

        def close(self) -> None:
            calls.append(self.name)

    names = ["first", "second"][:n_wrappers]
    expected = (["synchronize"] if with_stream and n_wrappers else []) + names

    class _TestContext(NpuCacheContext):
        def __init__(self) -> None:
            if with_stream:
                self.stream_ = _Stream()  # type: ignore[assignment]
            self._ipc_wrappers = tuple(_Wrapper(n) for n in names)  # type: ignore[assignment]
            self._buffer_registration = None
            self.kv_caches_ = ["keep"]  # type: ignore[assignment]

    context = _TestContext()
    context.close()
    context.close()
    assert calls == expected
    assert context.kv_caches_ == ([] if n_wrappers else ["keep"])


def test_close_deregisters_gds_staging_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close deregisters the staging buffer before IPC release."""
    calls: list[str] = []
    staging = torch.empty(1, dtype=torch.uint8)

    class _Stream:
        def synchronize(self) -> None:
            calls.append("synchronize")

    class _Wrapper:
        def close(self) -> None:
            calls.append("wrapper.close")

    class _TestContext(NpuCacheContext):
        def __init__(self) -> None:
            self.stream_ = _Stream()  # type: ignore[assignment]
            self._ipc_wrappers = (_Wrapper(),)  # type: ignore[assignment]
            self._buffer_registration = None
            self._temp_buffer = cast(Any, SimpleNamespace(buffer=staging))
            self.kv_caches_ = []

    class _Registration(BufferRegistration):
        def register(self, buffer: torch.Tensor) -> None:
            assert buffer is staging

        def deregister(self, buffer: torch.Tensor) -> None:
            assert buffer is staging
            calls.append("deregister")

    monkeypatch.setattr(
        npu_ctx_mod.torch_dev, "stream", lambda _s: contextlib.nullcontext()
    )

    context = _TestContext()
    context.register_staging_buffer(_Registration())
    context.close()
    context.close()

    assert calls == ["synchronize", "deregister", "wrapper.close"]
    assert context._buffer_registration is None


def test_device_spec_creates_npu_cache_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spec hook constructs NpuCacheContext with forwarded arguments."""

    class _Sentinel:
        pass

    created: dict[str, object] = {}

    def _fake_init(
        self: object,
        kv_caches: object,
        lmcache_tokens_per_chunk: int = 256,
        **kwargs: object,
    ) -> None:
        created["kv_caches"] = kv_caches
        created["chunk"] = lmcache_tokens_per_chunk

    monkeypatch.setattr(NpuCacheContext, "__init__", _fake_init)
    context = NpuDeviceSpec().create_cache_context([_Sentinel()], 128)
    assert isinstance(context, NpuCacheContext)
    assert isinstance(created["kv_caches"], list)
    assert created["chunk"] == 128


@requires_npu
@pytest.mark.npu
def test_temp_buffer_allocates_on_device() -> None:
    device = torch.device("npu:0")
    tensors = [torch.zeros(NB, BS, W, dtype=DT, device=device) for _ in range(NL)]
    manager = KVLayerGroupsManager(
        tensors,
        engine_kv_formats=[F.NL_X_NB_BS_HS] * NL,
        engine_group_infos=(),
        lmcache_tokens_per_chunk=CHUNK,
    )
    buffer = _TempNpuBuffer(
        kv_layer_groups_manager=manager,
        transfer_descs=tuple(group.shape_desc for group in manager.kernel_groups),
        lmcache_tokens_per_chunk=CHUNK,
        device=device,
        max_batch_size=4,
    )
    assert buffer.buffer.data_ptr() % (2 * 1024 * 1024) == 0
    view = buffer.get_temp_kernel_group_buffer(0, 0)
    assert view.device.type == "npu"
    view.fill_(1.0)
    flat = buffer.get_temp_object_group_buffer(0, 0)
    assert flat.view(torch.float32).sum().item() == float(view.numel())
