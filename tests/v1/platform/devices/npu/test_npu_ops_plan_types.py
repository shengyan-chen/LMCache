# SPDX-License-Identifier: Apache-2.0
"""``lmcache.npu_ops`` consumes the plan types registered by ``lmcache_native``.

The server builds shape descriptors through
:func:`~lmcache.v1.common.utils.make_page_buffer_shape_desc` and kernel-group
specs through :mod:`lmcache.v1.common.ops_types`. ``lmcache.npu_ops``
registers neither type, so the contract is cross-module and can only be
checked against the compiled extension: a descriptor from the production
factory, plane geometry included, must drive a real multi-plane transfer,
both through the direct entry point and through the plan executor. The torch
baseline serves as the oracle.
"""

# Standard
from typing import NamedTuple, cast
import math

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_format.types import DiscoverableKVCache
from lmcache.v1.common.ops_types import KernelGroupSpec, PageBufferShapeDesc
from lmcache.v1.common.utils import make_page_buffer_shape_desc
from lmcache.v1.platform import torch_ops
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps
import lmcache.lmcache_native as lmcache_native

pytestmark = pytest.mark.npu

requires_npu = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU hardware is required",
)

F = lmcache_native.EngineKVFormat
D2H = lmcache_native.TransferDirection.D2H
H2D = lmcache_native.TransferDirection.H2D

NL, NB, BS = 2, 4, 4
BLOCK_IDS = [2, 0]
CHUNK = BS * len(BLOCK_IDS)

#: Per format: the per-plane ``[NB, BS, NH, HS]`` engine shapes, the dtype,
#: and the LMCache object shape.
_Layout = tuple[tuple[tuple[int, ...], ...], torch.dtype, tuple[int, ...]]
_LAYOUTS: dict[lmcache_native.EngineKVFormat, _Layout] = {
    # K slab, then V slab.
    F.NL_X_TWO_X_NB_BS_NH_HS: (
        ((NB, BS, 2, 8), (NB, BS, 2, 8)),
        torch.float16,
        (2, NL, CHUNK, 16),
    ),
    # One packed row per token: latent, then rope.
    F.NL_X_NP_X_NB_BS_ONE_HS: (
        ((NB, BS, 1, 128), (NB, BS, 1, 64)),
        torch.bfloat16,
        (NL, CHUNK, 192),
    ),
}
_LAYOUT_IDS = ["kv_tuple", "mla_tuple"]


class _Built(NamedTuple):
    layers: list[list[torch.Tensor]]
    desc: PageBufferShapeDesc
    table: torch.Tensor


def _fill(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, salt: int
) -> torch.Tensor:
    values = torch.arange(math.prod(shape), dtype=torch.int32) + salt
    return values.remainder(1009).to(dtype).to(device).view(shape)


def _build(fmt: lmcache_native.EngineKVFormat, device: torch.device) -> _Built:
    """Build engine planes, their pointer table and the factory descriptor."""
    shapes, dtype, _ = _LAYOUTS[fmt]
    layers = [
        [
            _fill(shape, dtype, device, 137 * (2 * layer + plane))
            for plane, shape in enumerate(shapes)
        ]
        for layer in range(NL)
    ]
    desc = make_page_buffer_shape_desc(
        cast("list[DiscoverableKVCache]", layers),
        fmt,
        layer_idx=0,
        num_layers_in_group=NL,
        num_blocks=NB,
        block_size=BS,
    )
    table = torch.tensor(
        [int(plane.data_ptr()) for layer in layers for plane in layer],
        dtype=torch.int64,
        device=device,
    )
    return _Built(layers, desc, table)


def _object(fmt: lmcache_native.EngineKVFormat, device: torch.device) -> torch.Tensor:
    _, dtype, shape = _LAYOUTS[fmt]
    return torch.zeros(shape, dtype=dtype, device=device)


def _native_ops() -> NpuDeviceOps:
    """Bind the compiled module directly; the plugin hook has its own tests."""
    # First Party
    import lmcache.npu_ops as npu_ops

    ops = NpuDeviceOps()
    ops.bind_native(npu_ops)
    return ops


def _transfer_natively(
    ops: NpuDeviceOps,
    path: str,
    built: _Built,
    obj: torch.Tensor,
    block_ids: torch.Tensor,
    device: torch.device,
    direction: lmcache_native.TransferDirection,
    fmt: lmcache_native.EngineKVFormat,
    chunk_size: int = CHUNK,
    skip_blocks: int = 0,
) -> None:
    if path == "direct":
        ops.multi_layer_block_kv_transfer(
            built.table,
            [int(obj.data_ptr())],
            block_ids,
            device,
            direction,
            built.desc,
            chunk_size,
            fmt,
            skip_blocks,
        )
    else:
        spec = KernelGroupSpec(
            paged_buffer_ptrs=int(built.table.data_ptr()),
            lmcache_objects_ptrs=[int(obj.data_ptr())],
            shape_desc=built.desc,
            lmcache_chunk_size=chunk_size,
            engine_kv_format=int(fmt),
            block_ids_base=int(block_ids.data_ptr()),
            block_ids_capacity=block_ids.numel(),
        )
        launch = ops.LaunchVar(0, 0, block_ids.numel(), 1, skip_blocks)
        ops.execute_object_group_transfer(
            int(direction), device, 1 << 26, [spec], [ops.BatchStep([], [launch])]
        )
    assert hasattr(torch, "npu")
    torch.npu.synchronize()


@requires_npu
def test_binding_keeps_shared_plan_types() -> None:
    """``lmcache.npu_ops`` must not shadow the shared types with its own.

    The server creates descriptors and kernel-group specs through the shared
    classes; a native copy of either would make every transfer fail to cast.
    """
    ops = _native_ops()
    assert ops.PageBufferShapeDesc is PageBufferShapeDesc
    assert ops.KernelGroupSpec is KernelGroupSpec
    assert type(ops.BatchStep([], [])).__module__ == "lmcache.npu_ops"


@requires_npu
@pytest.mark.parametrize("path", ["direct", "plan"])
@pytest.mark.parametrize("direction", [D2H, H2D], ids=["d2h", "h2d"])
@pytest.mark.parametrize("fmt", list(_LAYOUTS), ids=_LAYOUT_IDS)
def test_factory_desc_moves_the_baseline_bytes(
    path: str,
    direction: lmcache_native.TransferDirection,
    fmt: lmcache_native.EngineKVFormat,
) -> None:
    """A factory-built descriptor drives the same bytes as the torch baseline."""
    device = torch.device("npu:0")
    ops = _native_ops()
    native, reference = _build(fmt, device), _build(fmt, device)

    desc = native.desc
    assert isinstance(desc, ops.PageBufferShapeDesc)
    shapes, dtype, _ = _LAYOUTS[fmt]
    assert desc.num_planes == len(shapes)
    assert tuple(desc.plane_slot_bytes) == tuple(
        shape[2] * shape[3] * dtype.itemsize for shape in shapes
    )
    assert tuple(desc.plane_block_stride_bytes) == tuple(
        BS * shape[2] * shape[3] * dtype.itemsize for shape in shapes
    )

    block_ids = torch.tensor(BLOCK_IDS, dtype=torch.int64, device=device)
    if direction == H2D:
        # A valid source object comes from a D2H pass over a third layout.
        source = _object(fmt, device)
        torch_ops.multi_layer_block_kv_transfer(
            _build(fmt, device).layers,
            [source],
            block_ids,
            device,
            D2H,
            desc,
            CHUNK,
            fmt,
            0,
        )
        native_obj, reference_obj = source.clone(), source.clone()
        for planes in native.layers + reference.layers:
            for plane in planes:
                plane.zero_()
    else:
        native_obj, reference_obj = _object(fmt, device), _object(fmt, device)

    _transfer_natively(ops, path, native, native_obj, block_ids, device, direction, fmt)
    torch_ops.multi_layer_block_kv_transfer(
        reference.layers,
        [reference_obj],
        block_ids,
        device,
        direction,
        reference.desc,
        CHUNK,
        fmt,
        0,
    )

    if direction == D2H:
        assert torch.any(native_obj.cpu() != 0)
        assert torch.equal(native_obj.cpu(), reference_obj.cpu())
    else:
        for native_planes, reference_planes in zip(
            native.layers, reference.layers, strict=True
        ):
            for got, expected in zip(native_planes, reference_planes, strict=True):
                assert torch.any(got.cpu() != 0)
                assert torch.equal(got.cpu(), expected.cpu())


@requires_npu
@pytest.mark.parametrize("path", ["direct", "plan"])
@pytest.mark.parametrize("direction", [D2H, H2D], ids=["d2h", "h2d"])
@pytest.mark.parametrize(
    "bs, heads, dim, padding, skip",
    [
        (4, 1, 8, 0, 0),
        (4, 2, 8, 2, 0),  # K/V share 32B lines; device blocks have gaps.
        (4, 3, 8, 2, 1),  # Skip a whole block, not a head row.
        (4, 2, 8, 0, 2),  # All blocks skipped: preserve destinations.
        (2048, 4, 8, 0, 0),  # More than 4095 copy rows per block.
        (1024, 8, 128, 0, 0),  # Multiple UB segments for full-width heads.
    ],
    ids=["one-head", "padded", "skip-prefix", "skip-all", "row-limit", "ub-limit"],
)
def test_format16_per_head_packing(
    path: str,
    direction: lmcache_native.TransferDirection,
    bs: int,
    heads: int,
    dim: int,
    padding: int,
    skip: int,
) -> None:
    """Explicit packing matches a CPU K/V stack, including untouched bytes.

    Store and load use independent reference data: a matching inverse bug
    cannot hide behind a round trip. Engine block padding is also checked.
    The LMC object here is the NPU staging buffer; no Host DMA is involved.
    """
    device = torch.device("npu:0")
    fmt = F.NL_X_TWO_X_NB_BS_NH_HS
    chunk = bs * len(BLOCK_IDS)
    source = [
        [
            _fill(
                (NB, bs, heads, dim),
                torch.bfloat16,
                torch.device("cpu"),
                137 * (2 * layer + plane),
            )
            for plane in range(2)
        ]
        for layer in range(NL)
    ]
    fused = torch.stack(
        [torch.stack([plane[BLOCK_IDS] for plane in layer], dim=-2) for layer in source]
    ).reshape(1, NL, chunk, heads * 2 * dim)
    storage = [
        [
            torch.full(
                (NB, bs + padding, heads, dim), -1, dtype=torch.bfloat16, device=device
            )
            for _ in range(2)
        ]
        for _ in range(NL)
    ]
    layers = [[plane[:, :bs] for plane in layer] for layer in storage]
    if direction == D2H:
        for layer, reference in zip(layers, source, strict=True):
            for plane, value in zip(layer, reference, strict=True):
                plane.copy_(value)

    expected_storage = [[plane.cpu() for plane in layer] for layer in storage]
    desc = make_page_buffer_shape_desc(
        cast("list[DiscoverableKVCache]", layers),
        fmt,
        layer_idx=0,
        num_layers_in_group=NL,
        num_blocks=NB,
        block_size=bs,
    )
    desc.pack_kv_per_head = True
    table = torch.tensor(
        [int(plane.data_ptr()) for layer in layers for plane in layer],
        dtype=torch.int64,
        device=device,
    )
    ids = torch.tensor(BLOCK_IDS, dtype=torch.int64, device=device)
    obj = (
        fused.to(device) if direction == H2D else torch.full_like(fused, -1).to(device)
    )
    expected_obj = obj.cpu()
    if direction == D2H:
        expected_obj[:, :, skip * bs :] = fused[:, :, skip * bs :]
    else:
        for layer_idx, layer in enumerate(expected_storage):
            for plane_idx, plane in enumerate(layer):
                for block_id in BLOCK_IDS[skip:]:
                    plane[block_id, :bs] = source[layer_idx][plane_idx][block_id]

    _transfer_natively(
        _native_ops(),
        path,
        _Built(layers, desc, table),
        obj,
        ids,
        device,
        direction,
        fmt,
        chunk_size=chunk,
        skip_blocks=skip,
    )
    assert torch.equal(obj.cpu().view(torch.uint8), expected_obj.view(torch.uint8))
    for layer, reference in zip(storage, expected_storage, strict=True):
        for plane, expected in zip(layer, reference, strict=True):
            assert torch.equal(
                plane.cpu().view(torch.uint8), expected.view(torch.uint8)
            )


@requires_npu
@pytest.mark.parametrize("path", ["direct", "plan"])
@pytest.mark.parametrize(
    "fmt",
    [F.NL_X_NB_TWO_BS_NH_HS, F.NL_X_NB_BS_NH_CS, F.NL_X_NP_X_NB_BS_ONE_HS],
)
def test_per_head_packing_rejects_other_formats(
    path: str,
    fmt: lmcache_native.EngineKVFormat,
) -> None:
    """An unsupported packing request fails before touching the destination."""
    device = torch.device("npu:0")
    built = _build(F.NL_X_TWO_X_NB_BS_NH_HS, device)
    built.desc.pack_kv_per_head = True
    obj = _object(F.NL_X_TWO_X_NB_BS_NH_HS, device)
    ids = torch.tensor(BLOCK_IDS, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="pack_kv_per_head.*format 16"):
        _transfer_natively(_native_ops(), path, built, obj, ids, device, D2H, fmt)
    torch.npu.synchronize()
    assert torch.count_nonzero(obj.cpu()) == 0
