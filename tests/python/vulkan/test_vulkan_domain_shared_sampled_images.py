"""Same-Program borrowed sampled images keep one immutable read boundary.

Run on the paired candidate with Vulkan synchronization validation enabled.
These are integration tests; the admission-only CPU tests are not a substitute.
"""

from contextlib import ExitStack

import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils
from tests.python.graph.test_graph_binding_frame_recipe import _catalog
from tests.python.vulkan.test_vulkan_graph_execution_domain import domains


def fixture_graphs():
    @ti.kernel
    def sample(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 2)):
        for x, y in output:
            output[x, y] = image.fetch(ti.Vector([x, y]), 0).x

    @ti.kernel
    def write(image: ti.types.rw_texture(2, fmt=ti.Format.r32f),
              values: ti.types.ndarray(ti.f32, 2)):
        for x, y in values:
            image.store(ti.Vector([x, y]), ti.Vector([values[x, y], 0, 0, 0]))

    sampled = ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2)
    storage = ti.graph.Arg(ti.graph.ArgKind.RWTEXTURE, "writable", ndim=2, fmt=ti.Format.r32f)
    output = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=2)
    values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.f32, ndim=2)
    reader = ti.graph.GraphBuilder()
    reader.dispatch(sample, sampled, output)
    cycle = ti.graph.GraphBuilder()
    # Both entry and final layout are shader_read. The complete recording still
    # contains a storage write and must be blocked even without a layout repair.
    cycle.dispatch(sample, sampled, output)
    cycle.dispatch(write, storage, values)
    cycle.dispatch(sample, sampled, output)
    return sample, write, reader.compile(), cycle.freeze()


def prepared_writer(stack, definition, texture, values, output):
    catalog = _catalog(definition)
    recipe = next(entry.recipe for entry in catalog.entries() if entry.recipe.fragments)
    context = stack.enter_context(definition.materialization_context(provider_set=catalog.provider_set))
    materialized = stack.enter_context(context.materialize(recipe))
    graph = materialized.executor
    binding = graph.bind(dict(image=texture, writable=texture, values=values, output=output))
    assert binding._version.execution_frame.uses_secondary_commands()
    return graph, binding


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_two_shared_readers_block_prepared_writer_and_restore_same_recording():
    sample, write, reader, cycle = fixture_graphs()
    texture = ti.Texture(ti.Format.r32f, (2, 2))
    values = ti.ndarray(ti.f32, (2, 2))
    expected = np.asarray([[2, 3], [5, 7]], np.float32)
    values.from_numpy(expected)
    texture.from_ndarray(values)
    outputs = [ti.ndarray(ti.f32, (2, 2)) for _ in range(3)]
    queues = domains(capacity=2, instance_capacity=2)
    calls = []
    try:
        with ExitStack() as stack:
            writer, binding = prepared_writer(stack, cycle, texture, values, outputs[2])
            writer.run(binding)
            ti.sync()
            frame = binding._version.execution_frame
            fixed_bytes = frame.argument_bytes()
            calls = [reader.prepare(dict(image=texture, output=output), execution_domain=queue)
                     for output, queue in zip(outputs, queues)]
            for call in calls:
                call.initialize()
            # Both domains borrow the same existing Texture lease generation;
            # observing the first completion does not consume the prefix.
            for call in calls:
                ticket = call.submit()
                ticket.wait()
                ticket.close()
            for output in outputs[:2]:
                np.testing.assert_array_equal(output.to_numpy(), expected)
            reader.run(dict(image=texture, output=outputs[2]))
            np.testing.assert_array_equal(outputs[2].to_numpy(), expected)

            values.fill(11)
            for operation in (lambda: texture.from_ndarray(values),
                              lambda: write(texture, values),
                              lambda: writer.run(binding)):
                with pytest.raises((ValueError, RuntimeError), match="image loan"):
                    operation()
            assert frame.argument_bytes() == fixed_bytes
            # Ordinary sampled dispatch remains legal after all rejections.
            sample(texture, outputs[2])
            np.testing.assert_array_equal(outputs[2].to_numpy(), expected)
            calls[0].close()
            with pytest.raises((ValueError, RuntimeError), match="image loan"):
                writer.run(binding)
            # A completed submit does not release the surviving instance loan.
            remaining = calls[1].submit()
            remaining.wait()
            remaining.close()
            with pytest.raises((ValueError, RuntimeError), match="image loan"):
                texture.from_ndarray(values)
            calls[1].close()
            # Reuse the exact previously blocked recording: no re-prepare.
            writer.run(binding)
            np.testing.assert_array_equal(outputs[2].to_numpy(), np.full((2, 2), 11, np.float32))
            assert frame.argument_bytes() == fixed_bytes
            texture.from_ndarray(values)
            replacement = reader.prepare(dict(image=texture, output=outputs[0]), execution_domain=queues[0])
            calls.append(replacement)
            replacement.initialize()
            reader.close()
            ticket = replacement.submit()
            ticket.wait()
            ticket.close()
            np.testing.assert_array_equal(outputs[0].to_numpy(), np.full((2, 2), 11, np.float32))
    finally:
        for call in calls:
            call.close()
        for queue in queues:
            queue.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_read_loan_survives_handle_release_until_domain_retirement():
    _, _, reader, _ = fixture_graphs()
    texture = ti.Texture(ti.Format.r32f, (2, 2))
    source = ti.ndarray(ti.f32, (2, 2))
    output = ti.ndarray(ti.f32, (2, 2))
    source.fill(13)
    texture.from_ndarray(source)
    queues = domains(capacity=2, instance_capacity=1)
    call = reader.prepare(dict(image=texture, output=output), execution_domain=queues[0])
    call.initialize()
    reader.close()
    pending = call.submit()
    # release does not wait or retire the logical instance, even if the GPU
    # happens to complete this small dispatch before the following assertion.
    call.release()
    with pytest.raises((ValueError, RuntimeError), match="image loan"):
        texture.from_ndarray(source)
    queues[0].close()
    assert pending.done()
    np.testing.assert_array_equal(output.to_numpy(), np.full((2, 2), 13, np.float32))
    source.fill(17)
    texture.from_ndarray(source)
    queues[1].close()
    pending.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_failed_prepare_after_read_boundary_does_not_poison_image_or_domain():
    _, write, reader, _ = fixture_graphs()
    texture = ti.Texture(ti.Format.r32f, (2, 2))
    source = ti.ndarray(ti.f32, (2, 2))
    output = ti.ndarray(ti.f32, (2, 2))
    source.fill(19)
    texture.from_ndarray(source)
    queues = domains(capacity=2, instance_capacity=1)
    # Reserving the image and publishing the read boundary precedes logical
    # instance admission. Fill the queue's one instance slot to fail afterward.
    @ti.kernel
    def ordinary(value: ti.types.ndarray(ti.f32, 2)):
        for x, y in value:
            value[x, y] += 0

    builder = ti.graph.GraphBuilder()
    builder.dispatch(ordinary, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "value", ti.f32, ndim=2))
    occupied_graph = builder.compile()
    occupied = occupied_graph.prepare(dict(value=output), execution_domain=queues[0])
    occupied.initialize()
    try:
        with pytest.raises(RuntimeError):
            reader.prepare(dict(image=texture, output=output), execution_domain=queues[0])
        # The prefix transition is real and must not be rolled back in the
        # tracker; no retained reservation may remain after failed preparation.
        source.fill(23)
        texture.from_ndarray(source)
        write(texture, source)
        healthy = reader.prepare(dict(image=texture, output=output), execution_domain=queues[1])
        healthy.initialize()
        ticket = healthy.submit()
        ticket.wait()
        ticket.close()
        np.testing.assert_array_equal(output.to_numpy(), np.full((2, 2), 23, np.float32))
        healthy.close()
    finally:
        occupied.close()
        for queue in queues:
            queue.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_initialized_reader_without_replay_releases_loan():
    _, _, reader, _ = fixture_graphs()
    texture = ti.Texture(ti.Format.r32f, (2, 2))
    source = ti.ndarray(ti.f32, (2, 2))
    output = ti.ndarray(ti.f32, (2, 2))
    source.fill(37)
    texture.from_ndarray(source)
    queues = domains(capacity=2, instance_capacity=1)
    call = reader.prepare(dict(image=texture, output=output), execution_domain=queues[0])
    try:
        call.initialize()
        with pytest.raises((ValueError, RuntimeError), match="image loan"):
            texture.from_ndarray(source)
        call.close()
        # Initialization itself submitted Commands that retain the workspace.
        # Closing without any replay must collect that completed queue slot.
        texture.from_ndarray(source)
        reader.run(dict(image=texture, output=output))
        np.testing.assert_array_equal(output.to_numpy(), np.full((2, 2), 37, np.float32))
    finally:
        call.close()
        for queue in queues:
            queue.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_shared_mip_chain_readers_hold_all_levels_until_last_retirement():
    @ti.kernel
    def sample(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
        output[0] = image.fetch(ti.Vector([6, 4]), 0).x
        output[1] = image.fetch(ti.Vector([2, 1]), 1).x
        output[2] = image.fetch(ti.Vector([0, 0]), 2).x
        output[3] = image.sample_lod(ti.Vector([0.5, 0.5]), 1.5).x

    builder = ti.graph.GraphBuilder()
    builder.dispatch(sample, ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
                     ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1))
    reader = builder.compile()
    texture = ti.Texture(ti.Format.r32f, (7, 5), mip_levels=3,
                         sampler=ti.hardware.sampling.SamplerConfig(mip_filter="linear"))
    levels = [ti.ndarray(ti.f32, shape=n) for n in (35, 6, 1)]
    uploads = [ti.hardware.image.VulkanBufferToImageRecording(
        image_region=ti.hardware.image.VulkanImageRegion(mip_level=i)) for i in range(3)]
    for upload, level, value in zip(uploads, levels, (11, 17, 29)):
        level.fill(value)
        upload.execute(dict(source=level, destination=texture))

    outputs = [ti.ndarray(ti.f32, shape=4) for _ in range(2)]
    with ExitStack() as stack:
        stack.callback(reader.close)
        # A transfer prepared before the loan must still check for readers
        # at submission. Reuse the same binding when both readers retire.
        updates = ti.graph.GraphBuilder()
        updates.append_native(uploads[1], admission="auto")
        writer = updates.compile()
        bound = writer.bind(dict(source=levels[1], destination=texture))
        queues = domains(capacity=2, instance_capacity=1)
        for queue in queues:
            stack.callback(queue.close)
        calls = [stack.enter_context(reader.prepare(
            dict(image=texture, output=output), execution_domain=queue))
            for output, queue in zip(outputs, queues)]
        for call in calls:
            call.initialize()
        tickets = [call.submit() for call in calls]
        for ticket, output in zip(tickets, outputs):
            ticket.wait()
            ticket.close()
            np.testing.assert_allclose(output.to_numpy(), [11, 17, 29, 23], atol=1e-5)

        # A completed submission is still a live reader of the entire image.
        levels[1].fill(41)
        with pytest.raises((ValueError, RuntimeError), match="image loan"):
            uploads[0].execute(dict(source=levels[0], destination=texture))
        calls[0].close()
        with pytest.raises((ValueError, RuntimeError), match="image loan"):
            uploads[1].execute(dict(source=levels[1], destination=texture))
        with pytest.raises((ValueError, RuntimeError), match="image loan"):
            writer.run(bound)
        calls[1].close()
        writer.run(bound)
        writer.close()
        del bound, writer
        replacement = stack.enter_context(reader.prepare(
            dict(image=texture, output=outputs[0]), execution_domain=queues[0]))
        replacement.initialize()
        reader.close()
        del texture
        ticket = replacement.submit()
        ticket.wait()
        ticket.close()
        np.testing.assert_allclose(outputs[0].to_numpy(), [11, 41, 29, 35], atol=1e-5)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_shared_mip_chain_rejects_mixed_writer_then_reuses_domain():
    sample, write, reader, _ = fixture_graphs()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(sample, ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2),
                     ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=2))
    builder.dispatch(write, ti.graph.Arg(ti.graph.ArgKind.RWTEXTURE, "writable", ndim=2,
                                         fmt=ti.Format.r32f),
                     ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.f32, ndim=2))
    mixed = builder.compile()
    texture = ti.Texture(ti.Format.r32f, (2, 2), mip_levels=2)
    values = ti.ndarray(ti.f32, (2, 2))
    output = ti.ndarray(ti.f32, (2, 2))
    values.fill(29)
    texture.from_ndarray(values)
    with ExitStack() as stack:
        stack.callback(mixed.close)
        stack.callback(reader.close)
        queues = domains(capacity=2, instance_capacity=1)
        for queue in queues:
            stack.callback(queue.close)
        with pytest.raises(RuntimeError, match="require sampled-only access"):
            mixed.prepare(dict(image=texture, writable=texture, output=output, values=values),
                          execution_domain=queues[0])
        call = stack.enter_context(reader.prepare(
            dict(image=texture, output=output), execution_domain=queues[0]))
        call.initialize()
        ticket = call.submit()
        ticket.wait()
        ticket.close()
        np.testing.assert_array_equal(output.to_numpy(), np.full((2, 2), 29, np.float32))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_canvas_transfer_source_conflicts_with_shared_sampled_boundary():
    if not ti._lib.core.GGUI_AVAILABLE:
        pytest.skip("GGUI is not built")
    _, _, reader, _ = fixture_graphs()
    texture = ti.Texture(ti.Format.r32f, (2, 2))
    source = ti.ndarray(ti.f32, (2, 2))
    output = ti.ndarray(ti.f32, (2, 2))
    source.fill(31)
    texture.from_ndarray(source)
    window = ti.ui.Window("shared image layout admission", (64, 64), show_window=False)
    queues = domains(capacity=2, instance_capacity=1)
    call = reader.prepare(dict(image=texture, output=output), execution_domain=queues[0])
    call.initialize()
    try:
        with pytest.raises((ValueError, RuntimeError), match="image loan"):
            window.get_canvas().set_image(texture)
        ticket = call.submit()
        ticket.wait()
        ticket.close()
        np.testing.assert_array_equal(output.to_numpy(), np.full((2, 2), 31, np.float32))
        call.close()
        window.get_canvas().set_image(texture)
        window.get_image_buffer_as_numpy()
    finally:
        call.close()
        for queue in queues:
            queue.close()
        window.destroy()
