"""Cooperative primitives for full, uniform GPU workgroups."""

import taichi_forge as ti
from taichi_forge.lang import impl
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template


@func
def warp_sum(value, dtype: template() = ti.f32, broadcast: template() = True):
    """Sum 32 CUDA lanes in a fixed tree. All lanes must participate.

    Supply explicit zeros for padding. With broadcast=False only lane 0
    has the sum. Integer intermediates must fit i32.
    """
    # In a portable capture the enclosing CUDA branch has a symbolic target.
    # Keep the CUDA intrinsics in that branch for target admission at prepare.
    if ti.static(not impl.inside_portable_capture()):
        ti.static_assert(impl.current_cfg().arch == ti.cuda)
    ti.static_assert(dtype == ti.f32 or dtype == ti.i32)
    result = ti.cast(value, dtype)
    mask = ti.u32(0xFFFFFFFF)
    for offset in ti.static((16, 8, 4, 2, 1)):
        if ti.static(dtype == ti.f32):
            result += ti.simt.warp.shfl_down_f32(mask, result, offset)
        else:
            result += ti.simt.warp.shfl_down_i32(mask, result, offset)
    if ti.static(broadcast):
        if ti.static(dtype == ti.f32):
            result = ti.simt.warp.shfl_sync_f32(mask, result, 0)
        else:
            result = ti.simt.warp.shfl_sync_i32(mask, result, 0)
    return result


@func
def workgroup_exclusive_sum(value, width: template()):
    """Return (exclusive prefix, total) in local lane order for i32 inputs.

    Launch full power-of-two blocks of exactly width lanes. All lanes must
    participate, including padded lanes (contribute zero). No i32 overflow.
    """
    ti.static_assert(width > 0 and (width & (width - 1)) == 0)
    lane = ti.simt.block.thread_idx()
    if ti.static(width == 128 and impl.current_cfg().arch == ti.cuda and not impl.inside_portable_capture()):
        # Four full warps. Only their totals cross a warp boundary.
        totals = ti.simt.block.SharedArray((4,), ti.i32)
        local = lane % 32
        prefix = ti.cast(value, ti.i32)
        for k in ti.static(range(5)):
            previous = ti.simt.warp.shfl_up_i32(ti.u32(0xFFFFFFFF), prefix, 1 << k)
            if local >= (1 << k):
                prefix += previous
        if local == 31:
            totals[lane // 32] = prefix
        ti.simt.block.sync()
        total = 0
        for part in ti.static(range(4)):
            total += totals[part]
            if part < lane // 32:
                prefix += totals[part]
        # A later tile must not reuse this storage until all lanes are done.
        ti.simt.block.sync()
        return prefix - value, total
    else:
        return _shared_exclusive_sum(value, lane, width)


@func
def _shared_exclusive_sum(value, lane, width: template()):
    scratch = ti.simt.block.SharedArray((width,), ti.i32)
    scratch[lane] = value
    ti.simt.block.sync()
    for k in ti.static(range(width.bit_length() - 1)):
        step = 1 << k
        prev = scratch[ti.max(0, lane - step)]
        ti.simt.block.sync()
        if lane >= step:
            scratch[lane] = scratch[lane] + prev
        ti.simt.block.sync()
    prefix = scratch[lane] - value
    total = scratch[width - 1]
    ti.simt.block.sync()
    return prefix, total


@func
def workgroup_mask_indices(
    words: template(),
    indices: template(),
    size: ti.i32,
    capacity: ti.i32,
    width: template(),
    word_offset: ti.i32 = 0,
    index_offset: ti.i32 = 0,
):
    """Emit the first capacity set-bit indices in increasing order.

    Bit zero is the high bit of the first 32-bit word. Return the full
    population, or -1 for invalid spans. Pass that result to one writer
    of device_extent_publish. Use one full GPU block, or one serial
    invocation with width=1. Inputs must be uniform and spans disjoint.
    """
    return _walk_mask(words, indices, size, capacity, width, word_offset, index_offset)


@func
def workgroup_mask_map(
    words: template(),
    source: template(),
    output: template(),
    size: ti.i32,
    capacity: ti.i32,
    width: template(),
    transform: template(),
    word_offset: ti.i32 = 0,
    output_offset: ti.i32 = 0,
):
    """Apply transform(value, source_index, rank) while compacting a packed set.

    Use disjoint one-dimensional arrays and a lane-local @ti.func. The same
    bit order, full population and bounds rules as workgroup_mask_indices apply.
    Rank starts at zero even when output_offset is nonzero.
    """
    ti.static_assert(transform is not None)
    return _walk_mask(words, output, size, capacity, width, word_offset, output_offset, source, transform)


@func
def device_mask_map(
    words: template(),
    source: template(),
    output: template(),
    offsets: template(),
    state: template(),
    size: ti.i32,
    capacity: ti.i32,
    width: template(),
    transform: template(),
    word_offset: ti.i32 = 0,
    output_offset: ti.i32 = 0,
):
    """Compact and transform a packed mask across multiple blocks.

    Call once at kernel scope with disjoint arrays. Supply one i32 offset
    per mask word and a DeviceExtent state. Use width=1 on CPU. The first
    pass publishes the bounded count and overflow. Consume the result only
    after both passes. Invalid spans publish [0, 1] and leave output intact.
    """
    ti.static_assert(transform is not None)
    ti.loop_config(block_dim=width)
    for lane in range(width):
        count = _walk_mask(
            words, output, size, capacity, width, word_offset, output_offset, source, transform, offsets
        )
        if lane == 0:
            ti.device_extent_publish(state, capacity, count)

    # The top-level loop boundary makes the word prefixes visible to all blocks.
    # An empty extent also covers invalid spans and stale scratch from prior calls.
    for index in range(ti.select(ti.device_extent_count(state) > 0, size, 0)):
        group = index // 32
        high = ti.cast(words[word_offset + group], ti.u32) >> (31 - index % 32)
        if high & ti.u32(1):
            rank = offsets[group] + (ti.cast(ti.math.popcnt(high), ti.i32) - 1)
            if rank < capacity:
                output[output_offset + rank] = transform(source[index], index, rank)


@func
def _walk_mask(
    words: template(), output: template(), size: ti.i32, capacity: ti.i32, width: template(),
    word_offset: ti.i32, output_offset: ti.i32, source: template() = None, transform: template() = None,
    offsets: template() = None,
):
    ti.static_assert(width > 0 and (width & (width - 1)) == 0)
    lane = 0
    if ti.static(width > 1):
        lane = ti.simt.block.thread_idx()

    # Round up without overflowing a signed i32 at its largest valid size.
    groups = 0
    total = -1
    if size >= 0 and capacity >= 0 and word_offset >= 0 and output_offset >= 0:
        required = size // 32 + ti.cast(size % 32 != 0, ti.i32)
        if word_offset <= words.shape[0] - required and output_offset <= output.shape[0] - capacity:
            groups = required
            total = 0

    if ti.static(transform is not None):
        if size > source.shape[0]:
            groups = 0
            total = -1

    if ti.static(offsets is not None):
        if groups > offsets.shape[0]:
            groups = 0
            total = -1

    if ti.static(width == 1):
        ti.loop_config(serialize=True)
    for tile in range((groups + width - 1) // width):
        group = tile * width + lane
        word = ti.u32(0)
        if group < groups:
            word = ti.cast(words[word_offset + group], ti.u32)
            if group == groups - 1 and size % 32 != 0:
                word &= ti.u32(0xFFFFFFFF) << (32 - size % 32)

        slot = total
        if ti.static(width > 1):
            prefix, count = workgroup_exclusive_sum(ti.cast(ti.math.popcnt(word), ti.i32), width)
            slot += prefix
            total += count
        if ti.static(offsets is not None):
            if group < groups:
                offsets[group] = slot
            if ti.static(width == 1):
                total += ti.cast(ti.math.popcnt(word), ti.i32)
        else:
            while word != 0 and slot < capacity:
                bit = ti.cast(ti.math.clz(word), ti.i32)
                index = 32 * group + bit
                if ti.static(transform is not None):
                    output[output_offset + slot] = transform(source[index], index, slot)
                else:
                    output[output_offset + slot] = index
                slot += 1
                word ^= ti.u32(1) << (31 - bit)
            if ti.static(width == 1):
                # Count remaining bits even when no more indices can be stored.
                total = slot + ti.cast(ti.math.popcnt(word), ti.i32)
    return total
