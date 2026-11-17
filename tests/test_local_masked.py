"""Mark & remove on the local GPU: Qwen edit or MOSS AnyPaint, composited back."""

import pytest
from PIL import Image

from app.config.models import AppConfig, ProcessingConfig
from app.core.engines import LocalEngine, working_size
from app.core.faces import FaceBox, FaceDetector
from app.core.operations import get_operation
from app.core.pipeline import ANYPAINT_PROMPT, run_local_masked


class FakeLocal:
    """Returns a solid blue frame at half size, recording how it was called."""

    def __init__(self):
        self.calls = []

    async def edit(self, image, instruction, seed):
        self.calls.append(("edit", instruction))
        return Image.new("RGB", (image.width // 2, image.height // 2), (0, 0, 255))

    async def inpaint(self, image, mask, prompt, seed):
        self.calls.append(("inpaint", prompt))
        half = (image.width // 2, image.height // 2)
        return Image.new("RGB", half, (0, 0, 255)), mask.resize(half, Image.NEAREST)


class NoFaces(FaceDetector):
    def detect(self, image):
        return []


class FaceAt(FaceDetector):
    def detect(self, image):
        return [FaceBox(x=60, y=60, width=30, height=30, confidence=0.9)]


def red(size=(200, 100)):
    return Image.new("RGB", size, (255, 0, 0))


def corner_mask(size=(200, 100)):
    mask = Image.new("L", size, 0)
    mask.paste(255, (150, 50, 200, 100))
    return mask


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["qwen", "moss_anypaint"])
async def test_only_the_marked_area_changes_at_full_size(method):
    out = await run_local_masked(FakeLocal(), get_operation("remove_object"), red(), corner_mask(),
                                 ProcessingConfig(), method, detector=NoFaces(), seed=1)
    assert out.success
    assert out.image.size == (200, 100)
    assert out.image.getpixel((10, 10)) == (255, 0, 0)
    assert out.image.getpixel((180, 80)) == (0, 0, 255)


@pytest.mark.asyncio
async def test_anypaint_is_never_told_what_to_remove():
    engine = FakeLocal()
    out = await run_local_masked(engine, get_operation("remove_object"), red(), corner_mask(), ProcessingConfig(),
                                 "moss_anypaint", params={"object_description": "the lamppost"}, detector=NoFaces())
    assert engine.calls == [("inpaint", ANYPAINT_PROMPT)]
    assert "lamppost" not in out.instruction


@pytest.mark.asyncio
async def test_qwen_gets_the_operations_instruction():
    engine = FakeLocal()
    await run_local_masked(engine, get_operation("remove_object"), red(), corner_mask(), ProcessingConfig(),
                           "qwen", params={"object_description": "the lamppost"}, detector=NoFaces())
    assert engine.calls[0][0] == "edit" and "the lamppost" in engine.calls[0][1]


@pytest.mark.asyncio
async def test_a_mask_across_a_face_is_flagged_for_anypaint_only():
    mask = Image.new("L", (200, 100), 0)
    mask.paste(255, (70, 0, 75, 100))
    anypaint = await run_local_masked(FakeLocal(), get_operation("remove_object"), red(), mask, ProcessingConfig(),
                                      "moss_anypaint", detector=FaceAt())
    qwen = await run_local_masked(FakeLocal(), get_operation("remove_object"), red(), mask, ProcessingConfig(),
                                  "qwen", detector=FaceAt())
    assert any("crosses a face" in n for n in anypaint.notes)
    assert not any("crosses a face" in n for n in qwen.notes)


@pytest.mark.asyncio
async def test_no_mask_is_refused_before_the_gpu_is_used():
    engine = FakeLocal()
    out = await run_local_masked(engine, get_operation("remove_object"), red(), None, ProcessingConfig(), "qwen")
    assert not out.success and engine.calls == []


@pytest.mark.asyncio
async def test_an_engine_failure_is_reported_not_raised():
    class Broken(FakeLocal):
        async def inpaint(self, *a):
            raise RuntimeError("node MOSSAnyPaintPrepare not found")

    out = await run_local_masked(Broken(), get_operation("remove_object"), red(), corner_mask(), ProcessingConfig(),
                                 "moss_anypaint", detector=NoFaces())
    assert not out.success and "MOSSAnyPaintPrepare" in out.message


def test_working_size_is_a_multiple_of_16_and_never_upscales():
    assert working_size((4000, 3000), 1.5) == (1408, 1056)
    assert working_size((640, 480), 1.5) == (640, 480)
    assert all(v % 16 == 0 for v in working_size((3333, 2111), 1.5))


def test_mark_and_remove_defaults_to_the_cloud():
    assert AppConfig().processing.inpaint_engine == "cloud"


@pytest.mark.asyncio
async def test_anypaint_reports_the_16px_blocks_it_redrew():
    class FakeComfy:
        def __init__(self):
            self.uploads = []

        async def upload(self, image, name=None):
            self.uploads.append(image)
            return f"u{len(self.uploads)}.png"

        async def run(self, graph, output_node):
            return Image.new("RGB", self.uploads[0].size, (0, 0, 255))

    comfy = FakeComfy()
    mask = Image.new("L", (640, 480), 0)
    mask.paste(255, (100, 100, 103, 300))  # a 3px scratch
    result, redrawn = await LocalEngine(comfy, edit_megapixels=1.5).inpaint(red((640, 480)), mask, "p", 1)

    assert result.size == redrawn.size == (640, 480)
    assert comfy.uploads[1].getpixel((101, 200)) == 255                # the scratch is sent as white
    assert redrawn.getbbox() == (96, 96, 112, 304)                     # snapped out to the block grid
