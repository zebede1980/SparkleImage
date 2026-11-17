"""One interface over the two places a restoration can run.

`LocalEngine` is Qwen-Image 2.1 Edit and SeedVR2 on the home PC's GPU via
ComfyUI. `CloudEngine` is any nano-gpt image-to-image model. The pipeline asks
an engine for an edit and doesn't care which it is talking to.
"""

from __future__ import annotations

from typing import Optional, Protocol

from PIL import Image

from app.clients import workflows
from app.clients.catalog import ImageModel
from app.clients.comfy import ComfyClient
from app.clients.image_api import ImageAPIClient
from app.core.geometry import grow_mask


# The edit model works at ~1.5MP; a 20MP scan would only be shrunk again on the
# PC after a slow trip through the gateway. Comfortably above the working size.
UPLOAD_MEGAPIXELS = 4.0

# MOSS's Flux2 VAE turns each 16x16 pixel block into one latent token.
LATENT_BLOCK = 16


def working_size(size: tuple[int, int], megapixels: float, multiple: int = 16) -> tuple[int, int]:
    """`size` scaled to about `megapixels` (never up), each side a multiple of `multiple`."""
    width, height = size
    scale = min(1.0, (megapixels * 1e6 / (width * height)) ** 0.5)
    return (max(multiple, round(width * scale / multiple) * multiple),
            max(multiple, round(height * scale / multiple) * multiple))


def _capped(image: Image.Image, megapixels: float) -> Image.Image:
    pixels = image.width * image.height
    if pixels <= megapixels * 1e6:
        return image
    scale = (megapixels * 1e6 / pixels) ** 0.5
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


class Engine(Protocol):
    name: str
    is_local: bool

    async def edit(self, image: Image.Image, instruction: str, seed: int) -> Image.Image: ...


class LocalEngine:
    """Qwen-Image 2.1 Edit + SeedVR2 on ComfyUI."""

    name = "local/qwen-image-2.1"
    is_local = True

    def __init__(self, client: ComfyClient, edit_megapixels: float = 1.5, steps: int = 25) -> None:
        self.client = client
        self.edit_megapixels = edit_megapixels
        self.steps = steps
        self._last_upload: Optional[tuple[Image.Image, str]] = None

    async def _upload(self, image: Image.Image) -> str:
        # Seeds of the same photo share one upload rather than re-sending it each time.
        if self._last_upload is None or self._last_upload[0] is not image:
            self._last_upload = (image, await self.client.upload(_capped(image, UPLOAD_MEGAPIXELS)))
        return self._last_upload[1]

    async def edit(self, image: Image.Image, instruction: str, seed: int) -> Image.Image:
        source = await self._upload(image)
        graph = workflows.qwen_edit(source, instruction, seed, self.edit_megapixels, self.steps)
        return await self.client.run(graph, workflows.OUTPUT_NODE)

    async def upscale(self, image: Image.Image, short_edge: int) -> Image.Image:
        source = await self.client.upload(image)
        return await self.client.run(workflows.seedvr2_upscale(source, short_edge), workflows.OUTPUT_NODE)

    async def inpaint(
        self, image: Image.Image, mask: Image.Image, prompt: str, seed: int
    ) -> tuple[Image.Image, Image.Image]:
        """Regenerate the masked part with MOSS AnyPaint.

        Returns the working-size result and the region it actually redrew: the
        mask snapped out to MOSS's 16px latent blocks. AnyPaint blends its new
        content into the photo at the edge of that region, not at the mask's,
        so that is the region to composite back; cut at the mask's edge it shows
        a seam wherever the redraw differs from what was there.
        """
        size = working_size(image.size, self.edit_megapixels)
        # Box-filtered then any-coverage, so a scratch thinner than the scale
        # factor still gets marked; AnyPaint itself thresholds at half-grey.
        hole = grow_mask(mask, 0).resize(size, Image.BOX).point(lambda v: 255 if v > 0 else 0)
        blocks = (size[0] // LATENT_BLOCK, size[1] // LATENT_BLOCK)
        redrawn = hole.resize(blocks, Image.BOX).point(lambda v: 255 if v > 0 else 0).resize(size, Image.NEAREST)
        source = await self.client.upload(image.convert("RGB").resize(size, Image.LANCZOS))
        hole_name = await self.client.upload(hole)
        result = await self.client.run(workflows.moss_anypaint(source, hole_name, prompt, seed), workflows.OUTPUT_NODE)
        return result.convert("RGB").crop((0, 0, *size)), redrawn


class CloudEngine:
    """A nano-gpt image-to-image model."""

    is_local = False

    def __init__(self, client: ImageAPIClient, model: ImageModel) -> None:
        self.client = client
        self.model = model
        self.name = model.id

    async def edit(self, image: Image.Image, instruction: str, seed: int) -> Image.Image:
        return (await self.client.edit(image, instruction, self.model, seed=seed)).convert("RGB")


def short_edge_for(size: tuple[int, int], target: int) -> int:
    """SeedVR2's target: `target` on the short side, but never smaller than the input already is."""
    return max(min(size), target)
