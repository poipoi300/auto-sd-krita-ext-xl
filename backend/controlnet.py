"""Adapt a Krita unit to Mikubill ControlNet's A1111 script arguments."""

from base64 import b64decode
from io import BytesIO
import logging
from pathlib import Path
import sys

from fastapi import HTTPException
from PIL import Image

from .config import LOGGER_NAME
from .script_hack import _get_runner_scripts, _get_script_runner, _get_script_slot
from .structs import ControlNetOptions, ControlNetRequest
from .utils import img_to_b64


log = logging.getLogger(LOGGER_NAME)


def _find_slot(api, runner, script_path: Path) -> tuple[int, int] | None:
    script = api.find_cn_script(runner)
    filename = getattr(script, "filename", None)
    if not filename or Path(filename).resolve() != script_path:
        return None
    slot = _get_script_slot(script)
    if slot is None:
        return None

    start, end = slot
    other_slots = (
        _get_script_slot(other) for other in _get_runner_scripts(runner) if other is not script
    )
    if any(other and start < other[1] and end > other[0] for other in other_slots):
        return None
    return slot


def _discover() -> tuple[ControlNetOptions, dict[str, tuple[int, int]]] | None:
    # Inspect the loaded API only. An optional extension should never be imported by /config.
    api = sys.modules.get("internal_controlnet.external_code")
    if api is None:
        return None
    try:
        if api.get_api_version() != 3 or "save_detected_map" not in api.ControlNetUnit.__fields__:
            return None
        extension_path = Path(api.__file__).resolve().parent.parent
        script_path = (extension_path / "scripts" / "controlnet.py").resolve()
        slots = {}
        for mode, is_img2img in (("txt2img", False), ("img2img", True)):
            slot = _find_slot(api, _get_script_runner(is_img2img), script_path)
            if slot is not None:
                slots[mode] = slot
        if not slots:
            return None
        if "img2img" in slots:
            slots["inpaint"] = slots["img2img"]
        models = list(dict.fromkeys(
            name for name in api.get_models(update=False) if name and name.lower() != "none"
        ))
        modules = list(dict.fromkeys(api.get_modules()))
        if models and modules:
            return ControlNetOptions(models=models, modules=modules, modes=list(slots)), slots
    except Exception as exc:
        log.debug("ControlNet discovery unavailable (%s)", type(exc).__name__)
    return None


def get_controlnet_options() -> ControlNetOptions | None:
    discovery = _discover()
    return discovery[0] if discovery is not None else None


def _normalize_png(image: Image.Image) -> Image.Image:
    if image.mode in {"I", "I;16"}:
        grayscale = image.convert("I")
        scaled = grayscale.point(lambda sample: sample / 257 + 0.5).convert("L")
        if (transparent := scaled.info.pop("transparency", None)) is None:
            return scaled.convert("RGB")
        # Match transparency against the original samples before quantizing them.
        alpha = bytearray(b"\xff") * 65536
        alpha[transparent] = 0
        scaled.putalpha(grayscale.point(alpha, "L"))
        return scaled.convert("RGBA")

    has_alpha = "A" in image.getbands() or "transparency" in image.info
    return image.convert("RGBA" if has_alpha else "RGB")


def apply_controlnet(unit: ControlNetRequest | None, args: list, mode: str) -> None:
    """Fill just the ControlNet slots of this request's existing script arguments."""
    if unit is None or not unit.enabled:
        return

    discovery = _discover()
    if discovery is None or mode not in discovery[1]:
        raise HTTPException(400, "ControlNet is unavailable for this generation mode.")
    options, slots = discovery
    if unit.model not in options.models:
        raise HTTPException(400, "Select a ControlNet model available on the backend.")
    if unit.module not in options.modules:
        raise HTTPException(400, "Select a ControlNet preprocessor available on the backend.")
    if not 0 <= unit.weight <= 2:
        raise HTTPException(400, "ControlNet weight must be between 0 and 2.")
    if mode == "inpaint" and unit.image is not None and "inpaint" in unit.module:
        raise HTTPException(400, "Use the generation source with a ControlNet inpaint preprocessor to include the mask.")

    payload = {
        "enabled": True, "model": unit.model, "module": unit.module,
        "weight": unit.weight, "save_detected_map": False,
    }
    if unit.image is not None:
        encoded = unit.image
        try:
            data = b64decode(encoded, validate=True)
            with Image.open(BytesIO(data), formats=("PNG",)) as image:
                image.load()
                # The provider reads PNG pixels as an array, including raw indices for palettes.
                if image.mode not in {"RGB", "RGBA"} or "transparency" in image.info:
                    encoded = img_to_b64(_normalize_png(image))
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            raise HTTPException(400, "ControlNet image must be a valid base64-encoded PNG.") from None
        payload["image"] = f"data:image/png;base64,{encoded}"
    elif mode == "txt2img":
        raise HTTPException(400, "Choose a ControlNet image for txt2img.")
    # Leaving image unset lets the provider use the current init image and inpaint mask.

    start, end = slots[mode]
    if end > len(args):
        raise HTTPException(400, "ControlNet script arguments are unavailable. Refresh backend options.")
    args[start:end] = [payload, *({"enabled": False} for _ in range(start + 1, end))]
