from __future__ import annotations

import base64
from dataclasses import dataclass, field
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

REPO_ROOT = str(Path(__file__).resolve().parents[1])


class FakeComponent:
    def __init__(self, value=None, label="", **kwargs):
        self.value = value
        self.label = label
        for k, v in kwargs.items():
            setattr(self, k, v)


class FakeCheckbox(FakeComponent):
    pass


class FakeSlider(FakeComponent):
    def __init__(self, value=0, label="", minimum=0, maximum=100, step=1, **kwargs):
        super().__init__(value=value, label=label, minimum=minimum, maximum=maximum, step=step, **kwargs)


class FakeDropdown(FakeComponent):
    def __init__(self, value="", label="", choices=None, type="value", **kwargs):
        super().__init__(value=value, label=label, choices=choices or [], type=type, **kwargs)


class FakeRadio(FakeDropdown):
    pass


class FakeTextbox(FakeComponent):
    pass


class FakeCheckboxGroup(FakeDropdown):
    pass


class FakeHTML(FakeComponent):
    pass


class FakeMarkdown(FakeComponent):
    pass


class FakeFile(FakeComponent):
    pass


class FakeBlocks:
    enter_count = 0

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __enter__(self):
        FakeBlocks.enter_count += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeRequest:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class FakeScriptArg:
    def __init__(self, value=None, label=""):
        self.value = value
        self.label = label


class FakeScriptInfo:
    def __init__(self, name, args, is_alwayson=False, is_img2img=False):
        self.name = name
        self.args = args
        self.is_alwayson = is_alwayson
        self.is_img2img = is_img2img


class FakeScript:
    setup_for_ui_only = False
    alwayson = False
    args_from = 0
    args_to = 0
    controls = None
    api_info = None
    is_img2img = False
    filename = "fake_script.py"

    def title(self):
        return self.__class__.__name__

    def ui(self, is_img2img):
        return []

    def setup(self, p, *args):
        pass

    def process(self, p, *args):
        pass

    def run(self, p, *args):
        return None


class FakeScriptBuiltinUI(FakeScript):
    setup_for_ui_only = True
    alwayson = True


class ScriptRefinerFixture(FakeScriptBuiltinUI):
    filename = "modules/processing_scripts/refiner.py"

    def __init__(self):
        self.setup_calls = []
        self.ui_calls = 0

    def title(self):
        return "Refiner"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return (
            FakeCheckbox(False, label="Refiner"),
            FakeDropdown("", label="Checkpoint", choices=[]),
            FakeSlider(0.8, label="Switch at", minimum=0.01, maximum=1.0, step=0.01),
        )

    def setup(self, p, enable_refiner, refiner_checkpoint, refiner_switch_at):
        self.setup_calls.append((enable_refiner, refiner_checkpoint, refiner_switch_at))
        if not enable_refiner or refiner_checkpoint in (None, "", "None"):
            p.refiner_checkpoint = None
            p.refiner_switch_at = None
        else:
            p.refiner_checkpoint = refiner_checkpoint
            p.refiner_switch_at = refiner_switch_at


class ScriptSamplerFixture(FakeScriptBuiltinUI):
    filename = "modules/processing_scripts/sampler.py"

    def __init__(self):
        self.setup_calls = []
        self.ui_calls = 0

    def title(self):
        return "Sampler"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return (
            FakeSlider(20, label="Sampling steps", minimum=1, maximum=150, step=1),
            FakeDropdown("Euler a", label="Sampling method", choices=["Euler a", "DPM++ 2M"]),
            FakeDropdown("Automatic", label="Schedule type", choices=["Automatic", "Karras"]),
        )

    def setup(self, p, steps, sampler_name, scheduler):
        self.setup_calls.append((steps, sampler_name, scheduler))
        p.steps = steps
        p.sampler_name = sampler_name
        p.scheduler = scheduler


class ScriptSeedFixture(FakeScriptBuiltinUI):
    filename = "modules/processing_scripts/seed.py"

    def __init__(self):
        self.setup_calls = []
        self.ui_calls = 0

    def title(self):
        return "Seed"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return (
            FakeComponent(-1, label="Seed"),
            FakeCheckbox(False, label="Extra"),
            FakeComponent(-1, label="Variation seed"),
            FakeSlider(0.0, label="Variation strength", minimum=0.0, maximum=1.0, step=0.01),
            FakeSlider(0, label="Resize seed from width", minimum=0, maximum=2048, step=64),
            FakeSlider(0, label="Resize seed from height", minimum=0, maximum=2048, step=64),
        )

    def setup(self, p, seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h):
        self.setup_calls.append(
            (seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h)
        )
        p.seed = seed


class SoftInpaintingFixture(FakeScript):
    alwayson = True
    setup_for_ui_only = False
    filename = "extensions-builtin/soft-inpainting/scripts/soft_inpainting.py"

    def __init__(self):
        self.process_calls = []
        self.ui_calls = 0

    def title(self):
        return "Soft Inpainting"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return [
            FakeCheckbox(False, label="Soft inpainting"),
            FakeSlider(2.0, label="Schedule bias", minimum=0.0, maximum=8.0, step=0.1),
            FakeSlider(0.5, label="Preservation strength", minimum=0.0, maximum=8.0, step=0.05),
            FakeSlider(4.0, label="Transition contrast boost", minimum=1.0, maximum=32.0, step=0.5),
            FakeSlider(0.0, label="Mask influence", minimum=0.0, maximum=1.0, step=0.05),
            FakeSlider(0.5, label="Difference threshold", minimum=0.0, maximum=8.0, step=0.25),
            FakeSlider(2.0, label="Difference contrast", minimum=0.0, maximum=8.0, step=0.25),
        ]

    def process(self, p, enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr):
        self.process_calls.append(
            (enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr)
        )


class CustomAlwaysOnSetupFixture(FakeScript):
    alwayson = True
    setup_for_ui_only = False
    filename = "extensions/custom/scripts/alwayson_setup.py"

    def __init__(self):
        self.setup_calls = []
        self.process_calls = []
        self.ui_calls = 0

    def title(self):
        return "Custom AlwaysOn"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return [
            FakeCheckbox(False, label="Enable custom"),
            FakeTextbox("default-tag", label="Tag"),
            FakeCheckboxGroup([{"nested": ["a"]}], label="Flags", choices=["a", "b"]),
        ]

    def setup(self, p, enabled, tag, flags):
        self.setup_calls.append((enabled, tag, flags))

    def process(self, p, enabled, tag, flags):
        self.process_calls.append((enabled, tag, flags))


class IndexControlsAlwaysOnFixture(FakeScript):
    alwayson = True
    setup_for_ui_only = False
    filename = "extensions/indexed/scripts/indexed_alwayson.py"

    def __init__(self):
        self.process_calls = []
        self.ui_calls = 0

    def title(self):
        return "Indexed AlwaysOn"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return [
            FakeRadio("Bicubic", label="Resize", choices=["Nearest", "Bicubic", "Lanczos"], type="index"),
            FakeDropdown("fast", label="Mode", choices=[("Balanced", "bal"), ("Fast", "fast")], type="index"),
            FakeCheckboxGroup(["b", "a"], label="Passes", choices=["a", "b", "c"], type="index"),
            FakeDropdown(1, label="PreIndexed", choices=["x", "y"], type="index"),
            FakeDropdown(None, label="Nullable", choices=["x", "y"], type="index"),
        ]

    def process(self, p, resize_idx, mode_idx, passes_idx, pre_idx, nullable_idx):
        self.process_calls.append((resize_idx, mode_idx, passes_idx, pre_idx, nullable_idx))


class SelectableDemoScriptFixture(FakeScript):
    alwayson = False
    filename = "scripts/demo_selectable.py"

    def __init__(self, title_text="Demo Selectable"):
        self._title = title_text
        self.run_calls = []

    def title(self):
        return self._title

    def ui(self, is_img2img):
        return [
            FakeRadio("Nearest", label="Mode", choices=["Nearest", "Lanczos"], type="index"),
            FakeSlider(64, label="Overlap", minimum=0, maximum=256, step=8),
            FakeCheckbox(True, label="Keep detail"),
        ]

    def run(self, p, mode_idx, overlap, keep_detail):
        self.run_calls.append((mode_idx, overlap, keep_detail))
        return None


class ZeroArgSelectableFixture(FakeScript):
    alwayson = False
    filename = "scripts/zero_arg_selectable.py"

    def __init__(self, title_text="Zero Arg Script"):
        self._title = title_text
        self.run_calls = []

    def title(self):
        return self._title

    def ui(self, is_img2img):
        return []

    def run(self, p, *args):
        self.run_calls.append(args)
        return None


class FakeScriptRunner:
    def __init__(self, alwayson_scripts, selectable_scripts, is_img2img=False, layout="a1111"):
        self.is_img2img = is_img2img
        self.alwayson_scripts = list(alwayson_scripts)
        self.selectable_scripts = list(selectable_scripts)
        self.scripts = self.alwayson_scripts + self.selectable_scripts
        self.titles = [s.title() for s in self.selectable_scripts]
        self.inputs = [FakeDropdown("None", label="Script", choices=["None"] + self.titles, type="index")]
        self.errors = []

        for script in self.scripts:
            script.is_img2img = is_img2img
            script.args_from = len(self.inputs)
            controls = script.ui(is_img2img) or []
            self.inputs.extend(controls)
            script.args_to = len(self.inputs)

            if layout == "a1111":
                script.controls = list(controls)
                script.api_info = FakeScriptInfo(
                    name=script.title().lower(),
                    args=[FakeScriptArg(value=getattr(c, "value", None), label=getattr(c, "label", "")) for c in controls],
                    is_alwayson=script.alwayson,
                    is_img2img=is_img2img,
                )
            elif layout == "controls_only":
                script.controls = list(controls)
                script.api_info = None
            elif layout == "sdnext":
                script.controls = None
                script.api_info = FakeScriptInfo(
                    name=script.title().lower(),
                    args=[FakeScriptArg(value=getattr(c, "value", None), label=getattr(c, "label", "")) for c in controls],
                    is_alwayson=script.alwayson,
                    is_img2img=is_img2img,
                )
            elif layout == "api_info_only":
                script.controls = None
                script.api_info = FakeScriptInfo(
                    name=script.title().lower(),
                    args=[FakeScriptArg(value=getattr(c, "value", None), label=getattr(c, "label", "")) for c in controls],
                    is_alwayson=script.alwayson,
                    is_img2img=is_img2img,
                )
            elif layout == "headless_no_ui_cache":
                script.controls = None
                script.api_info = None
            elif layout == "legacy_inputs_only":
                script.controls = None
                script.api_info = None

        if layout in ("headless_no_ui_cache", "api_info_only", "controls_only"):
            self.inputs = [None]

    def setup_scrips(self, p, *, is_ui=True):
        for script in self.alwayson_scripts:
            if not is_ui and script.setup_for_ui_only:
                continue
            if type(script).setup is FakeScript.setup:
                continue
            try:
                script_args = p.script_args[script.args_from:script.args_to]
                script.setup(p, *script_args)
            except Exception as exc:
                self.errors.append(("setup", script.filename, exc))

    def process(self, p):
        for script in self.alwayson_scripts:
            if type(script).process is FakeScript.process:
                continue
            try:
                script_args = p.script_args[script.args_from:script.args_to]
                script.process(p, *script_args)
            except Exception as exc:
                self.errors.append(("process", script.filename, exc))

    def run(self, p, *args):
        script_index = args[0] if len(args) > 0 else 0
        if script_index == 0 or script_index is None:
            return None
        script = self.selectable_scripts[script_index - 1]
        script_args = args[script.args_from:script.args_to]
        return script.run(p, *script_args)


class FakeSamplerData:
    def __init__(self, name, aliases=None, options=None):
        self.name = name
        self.aliases = aliases or []
        self.options = options or {}


class FakeProcessed:
    def __init__(self, width=64, height=64):
        self.images = [Image.new("RGB", (width, height), (128, 64, 32))]

    def js(self):
        return '{"prompt": "dog"}'


@dataclass
class A1111ProcessingBase:
    sd_model: object = None
    outpath_samples: str = None
    outpath_grids: str = None
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0.0
    seed_resize_from_h: int = -1
    seed_resize_from_w: int = -1
    seed_enable_extras: bool = True
    sampler_name: str = None
    scheduler: str = None
    batch_size: int = 1
    n_iter: int = 1
    steps: int = 50
    cfg_scale: float = 7.0
    width: int = 512
    height: int = 512
    restore_faces: bool = None
    tiling: bool = None
    override_settings: dict = None
    sampler_index: int = None
    refiner_checkpoint: str = None
    refiner_switch_at: float = None
    extra_generation_params: dict = field(default_factory=dict)

    scripts_value: object = field(default=None, init=False)
    script_args_value: list = field(default=None, init=False)
    scripts_setup_complete: bool = field(default=False, init=False)
    is_api: bool = field(default=False, init=False)

    warnings_emitted: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.sampler_index is not None:
            msg = "sampler_index argument for StableDiffusionProcessing does not do anything; use sampler_name"
            self.warnings_emitted.append(msg)
        if self.extra_generation_params is None:
            self.extra_generation_params = {}

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value
        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value
        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    def setup_scripts(self):
        self.scripts_setup_complete = True
        self.scripts.setup_scrips(self, is_ui=not self.is_api)

    def close(self):
        pass


@dataclass
class A1111ProcessingTxt2Img(A1111ProcessingBase):
    enable_hr: bool = False
    denoising_strength: float = 0.75
    hr_scale: float = 2.0
    hr_upscaler: str = None
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint_name: str = None
    hr_sampler_name: str = None
    hr_scheduler: str = None
    hr_prompt: str = ""
    hr_negative_prompt: str = ""


@dataclass
class A1111ProcessingImg2Img(A1111ProcessingBase):
    init_images: list = None
    resize_mode: int = 0
    denoising_strength: float = 0.75
    image_cfg_scale: float = None
    mask: object = None
    mask_blur: int = None
    inpainting_fill: int = 0
    inpaint_full_res: bool = True
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: int = 0


class LegacySamplerIndexOnlyProcessing:
    def __init__(self, prompt="", steps=20, sampler_index=0, hr_sampler_index=0, width=512, height=512):
        self.prompt = prompt
        self.steps = steps
        self.sampler_index = sampler_index
        self.hr_sampler_index = hr_sampler_index
        self.width = width
        self.height = height


class SDNextProcessing:
    def __init__(
        self,
        prompt="",
        negative_prompt="",
        steps=20,
        width=512,
        height=512,
        sampler_index=None,
        sampler_name=None,
        hr_sampler_name=None,
        refiner_steps=5,
        refiner_start=0.0,
        **kwargs,
    ):
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.steps = steps
        self.width = width
        self.height = height
        self.sampler_index = sampler_index
        self.sampler_name = sampler_name
        self.hr_sampler_name = hr_sampler_name
        self.refiner_steps = refiner_steps
        self.refiner_start = refiner_start
        self.is_api = False
        self.extra_generation_params = {}
        self.refiner_checkpoint = None
        self.warnings_emitted = []
        if sampler_index is not None:
            self.warnings_emitted.append("deprecated sampler_index")

    def close(self):
        pass


def _default_shared_opts():
    return types.SimpleNamespace(
        outdir_grids="",
        outdir_txt2img_grids="out/t2i-grids",
        outdir_img2img_grids="out/i2i-grids",
        outdir_samples="",
        outdir_txt2img_samples="out/t2i",
        outdir_img2img_samples="out/i2i",
        return_grid=False,
    )


def _install_minimal_runtime_stubs():
    """Install stand-in modules for A1111/Gradio (and FastAPI/Pydantic if absent in stdlib unittest)."""
    stubs = {}

    gr_mod = types.ModuleType("gradio")
    gr_mod.Blocks = FakeBlocks
    gr_mod.Request = FakeRequest
    gr_mod.HTML = FakeHTML
    gr_mod.Markdown = FakeMarkdown
    gr_mod.Slider = FakeSlider
    gr_mod.Radio = FakeRadio
    gr_mod.Dropdown = FakeDropdown
    gr_mod.Textbox = FakeTextbox
    gr_mod.Checkbox = FakeCheckbox
    gr_mod.CheckboxGroup = FakeCheckboxGroup
    gr_mod.File = FakeFile
    stubs["gradio"] = gr_mod

    try:
        import pydantic  # noqa: F401
    except ImportError:
        pydantic_mod = types.ModuleType("pydantic")

        class _FieldInfo:
            def __init__(self, default=None, default_factory=None, required=False, is_any=False):
                self.default = default
                self.default_factory = default_factory
                self.required = required
                self.is_any = is_any

        def _Field(default=..., default_factory=None):
            return _FieldInfo(
                default=default,
                default_factory=default_factory,
                required=(default is ... and default_factory is None),
            )

        class _BaseModelMeta(type):
            def __new__(mcls, name, bases, namespace):
                cls = super().__new__(mcls, name, bases, namespace)
                fields = {}
                for base in reversed(bases):
                    if hasattr(base, "__fields__"):
                        for k, v in base.__fields__.items():
                            fields[k] = _FieldInfo(
                                default=v.default,
                                default_factory=v.default_factory,
                                required=v.required,
                                is_any=v.is_any,
                            )
                annotations = namespace.get("__annotations__", {})
                for field_name, ann in annotations.items():
                    is_any = ann == "Any" or getattr(ann, "__name__", None) == "Any"
                    if field_name in namespace:
                        val = namespace[field_name]
                        if isinstance(val, _FieldInfo):
                            val.is_any = is_any
                            fields[field_name] = val
                        else:
                            fields[field_name] = _FieldInfo(default=val, required=False, is_any=is_any)
                    else:
                        fields[field_name] = _FieldInfo(default=None, required=True, is_any=is_any)
                cls.__fields__ = fields
                return cls

        class _ValidationError(Exception):
            pass

        class _BaseModel(metaclass=_BaseModelMeta):
            def __init__(self, **data):
                self.__fields_set__ = set(data.keys())
                for fname, finfo in self.__fields__.items():
                    if fname in data:
                        val = data[fname]
                        if not finfo.is_any:
                            if val is None and finfo.default is not None:
                                raise _ValidationError(f"none is not an allowed value for {fname}")
                            if isinstance(finfo.default, bool):
                                if not isinstance(val, bool):
                                    raise _ValidationError(f"invalid bool for {fname}")
                            elif isinstance(finfo.default, int):
                                if isinstance(val, bool) or not isinstance(val, int):
                                    raise _ValidationError(f"invalid int for {fname}")
                            elif isinstance(finfo.default, float):
                                if isinstance(val, bool) or not isinstance(val, (int, float)):
                                    raise _ValidationError(f"invalid float for {fname}")
                            elif isinstance(finfo.default, str):
                                if not isinstance(val, str):
                                    raise _ValidationError(f"invalid str for {fname}")
                            elif finfo.default_factory is not None:
                                default_sample = finfo.default_factory()
                                if isinstance(default_sample, list) and not isinstance(val, list):
                                    raise _ValidationError(f"invalid list for {fname}")
                        setattr(self, fname, val)
                    elif finfo.default_factory is not None:
                        setattr(self, fname, finfo.default_factory())
                    elif not finfo.required:
                        setattr(self, fname, finfo.default)
                    else:
                        raise _ValidationError(f"Missing required field: {fname}")

            def dict(self, exclude=None):
                exclude = exclude or set()
                result = {}
                for fname in self.__fields__:
                    if fname in exclude:
                        continue
                    val = getattr(self, fname)
                    if isinstance(val, _BaseModel):
                        result[fname] = val.dict()
                    else:
                        result[fname] = val
                return result

            @classmethod
            def parse_obj(cls, obj):
                if not isinstance(obj, dict):
                    raise _ValidationError(f"{cls.__name__} expected dict")
                data = {}
                for fname, val in obj.items():
                    if fname not in cls.__fields__:
                        continue
                    default_val = cls.__fields__[fname].default
                    if isinstance(default_val, _BaseModel):
                        if not isinstance(val, dict):
                            raise _ValidationError(f"{fname} expected dict")
                        data[fname] = type(default_val).parse_obj(val)
                        continue
                    data[fname] = val
                return cls(**data)

        pydantic_mod.BaseModel = _BaseModel
        pydantic_mod.Field = _Field
        pydantic_mod.StrictBool = bool
        pydantic_mod.StrictFloat = float
        pydantic_mod.StrictInt = int
        pydantic_mod.StrictStr = str
        pydantic_mod.ValidationError = _ValidationError
        stubs["pydantic"] = pydantic_mod

    try:
        import fastapi  # noqa: F401
    except ImportError:
        fastapi_mod = types.ModuleType("fastapi")

        class _APIRouter:
            def get(self, *args, **kwargs):
                return lambda fn: fn

            def post(self, *args, **kwargs):
                return lambda fn: fn

        class _Request:
            pass

        class _HTTPException(Exception):
            def __init__(self, status_code: int, detail=None):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        fastapi_mod.APIRouter = _APIRouter
        fastapi_mod.HTTPException = _HTTPException
        fastapi_mod.Request = _Request

        fastapi_resp = types.ModuleType("fastapi.responses")

        class _StreamingResponse:
            pass

        fastapi_resp.StreamingResponse = _StreamingResponse
        stubs["fastapi"] = fastapi_mod
        stubs["fastapi.responses"] = fastapi_resp

    try:
        import starlette.concurrency  # noqa: F401
    except ImportError:
        starlette_mod = types.ModuleType("starlette")
        starlette_conc = types.ModuleType("starlette.concurrency")
        starlette_conc.iterate_in_threadpool = lambda it: it
        starlette_mod.concurrency = starlette_conc
        stubs["starlette"] = starlette_mod
        stubs["starlette.concurrency"] = starlette_conc

    modules_pkg = types.ModuleType("modules")
    modules_scripts = types.ModuleType("modules.scripts")
    modules_scripts.Script = FakeScript
    modules_scripts.scripts_txt2img = None
    modules_scripts.scripts_img2img = None

    modules_shared = types.ModuleType("modules.shared")
    modules_shared.opts = _default_shared_opts()
    modules_shared.cmd_opts = types.SimpleNamespace(enable_console_prompts=False)
    modules_shared.progress_print_out = io.StringIO()
    modules_shared.total_tqdm = types.SimpleNamespace(clear=lambda: None)
    modules_shared.sd_model = object()
    modules_shared.sd_upscalers = [types.SimpleNamespace(name="None")]
    modules_shared.face_restorers = [types.SimpleNamespace(name=lambda: "CodeFormer")]

    modules_call_queue = types.ModuleType("modules.call_queue")
    modules_call_queue.wrap_gradio_gpu_call = lambda fn: fn

    modules_processing = types.ModuleType("modules.processing")
    modules_processing.StableDiffusionProcessingTxt2Img = A1111ProcessingTxt2Img
    modules_processing.StableDiffusionProcessingImg2Img = A1111ProcessingImg2Img
    modules_processing.process_images = lambda p: FakeProcessed(p.width, p.height)

    modules_copypaste = types.ModuleType("modules.generation_parameters_copypaste")
    modules_copypaste.create_override_settings_dict = lambda texts: {}

    modules_sd_samplers = types.ModuleType("modules.sd_samplers")
    samplers_list = [
        FakeSamplerData("Euler a", ["k_euler_a"], {}),
        FakeSamplerData("DPM++ 2M", ["k_dpmpp_2m"], {"scheduler": "karras"}),
        FakeSamplerData("DPM++ SDE", ["k_dpmpp_sde"], {"scheduler": "karras"}),
    ]
    modules_sd_samplers.samplers = samplers_list
    modules_sd_samplers.samplers_for_img2img = samplers_list

    def fake_get_sampler_and_scheduler(sampler_name, scheduler_name):
        schedulers = [
            ("automatic", "Automatic"),
            ("karras", "Karras"),
            ("exponential", "Exponential"),
        ]
        found_sched = ("automatic", "Automatic")
        name = sampler_name or samplers_list[0].name
        for sched_name, sched_label in schedulers:
            if name.endswith(" " + sched_label):
                found_sched = (sched_name, sched_label)
                name = name[: -(len(sched_label) + 1)]
                break
        by_name = {s.name: s for s in samplers_list}
        sampler = by_name.get(name, samplers_list[0])
        if sampler.options.get("scheduler") == found_sched[0]:
            found_sched = ("automatic", "Automatic")
        return sampler.name, found_sched[1]

    modules_sd_samplers.get_sampler_and_scheduler = fake_get_sampler_and_scheduler

    modules_sd_models = types.ModuleType("modules.sd_models")
    modules_sd_models.reload_model_weights = lambda model=None: None
    modules_sd_models.checkpoint_tiles = lambda: ["sdxl.safetensors"]

    modules_sd_vae = types.ModuleType("modules.sd_vae")
    modules_sd_vae.reload_vae_weights = lambda: None
    modules_sd_vae.vae_dict = {}

    modules_images = types.ModuleType("modules.images")
    modules_images.resize_image = lambda mode, img, w, h: img.resize((w, h))

    modules_pkg.scripts = modules_scripts
    modules_pkg.shared = modules_shared
    modules_pkg.call_queue = modules_call_queue
    modules_pkg.processing = modules_processing
    modules_pkg.generation_parameters_copypaste = modules_copypaste
    modules_pkg.sd_samplers = modules_sd_samplers
    modules_pkg.sd_models = modules_sd_models
    modules_pkg.sd_vae = modules_sd_vae
    modules_pkg.images = modules_images

    stubs.update(
        {
            "modules": modules_pkg,
            "modules.scripts": modules_scripts,
            "modules.shared": modules_shared,
            "modules.call_queue": modules_call_queue,
            "modules.processing": modules_processing,
            "modules.generation_parameters_copypaste": modules_copypaste,
            "modules.sd_samplers": modules_sd_samplers,
            "modules.sd_models": modules_sd_models,
            "modules.sd_vae": modules_sd_vae,
            "modules.images": modules_images,
        }
    )

    for name, mod in stubs.items():
        sys.modules[name] = mod

    return modules_pkg


class BackendIssue11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        orig_sys_modules = sys.modules.copy()
        added_repo_root = REPO_ROOT not in sys.path

        def _restore_env():
            for mod_name in list(sys.modules):
                if mod_name not in orig_sys_modules:
                    del sys.modules[mod_name]
            sys.modules.update(orig_sys_modules)
            if added_repo_root and REPO_ROOT in sys.path:
                sys.path.remove(REPO_ROOT)

        cls.addClassCleanup(_restore_env)

        if added_repo_root:
            sys.path.insert(0, REPO_ROOT)
        cls.modules = _install_minimal_runtime_stubs()
        for mod_name in list(sys.modules):
            if mod_name == "backend" or mod_name.startswith("backend."):
                del sys.modules[mod_name]
        cls.script_hack = importlib.import_module("backend.script_hack")
        cls.backend_app = importlib.import_module("backend.app")
        cls.backend_utils = importlib.import_module("backend.utils")
        cls.backend_config = importlib.import_module("backend.config")
        cls.structs = importlib.import_module("backend.structs")

    def setUp(self):
        FakeBlocks.enter_count = 0
        self.script_hack.img2img_script_meta = None
        self.script_hack.txt2img_script_meta = None
        self.script_hack._fallback_ui_defaults_cache.clear()
        self.backend_utils._logged_config_issues.clear()
        self.modules.shared.opts = _default_shared_opts()
        self.backend_app.opts = self.modules.shared.opts

        # Distinct txt2img vs img2img always-on script sets & slot offsets (matching real A1111 where Soft Inpainting is img2img-only)
        self.refiner_t2i = ScriptRefinerFixture()
        self.sampler_t2i = ScriptSamplerFixture()
        self.seed_t2i = ScriptSeedFixture()
        self.custom_t2i = CustomAlwaysOnSetupFixture()
        self.indexed_t2i = IndexControlsAlwaysOnFixture()
        self.selectable_t2i = SelectableDemoScriptFixture("Demo Selectable")

        self.refiner_i2i = ScriptRefinerFixture()
        self.sampler_i2i = ScriptSamplerFixture()
        self.seed_i2i = ScriptSeedFixture()
        self.soft_i2i = SoftInpaintingFixture()
        self.custom_i2i = CustomAlwaysOnSetupFixture()
        self.selectable_i2i = SelectableDemoScriptFixture("Img2Img Selectable")

        self.modules.scripts.scripts_txt2img = FakeScriptRunner(
            [self.refiner_t2i, self.sampler_t2i, self.seed_t2i, self.custom_t2i, self.indexed_t2i],
            [self.selectable_t2i],
            is_img2img=False,
            layout="a1111",
        )
        self.modules.scripts.scripts_img2img = FakeScriptRunner(
            [self.refiner_i2i, self.sampler_i2i, self.seed_i2i, self.soft_i2i, self.custom_i2i],
            [self.selectable_i2i],
            is_img2img=True,
            layout="a1111",
        )

        self.modules.processing.StableDiffusionProcessingTxt2Img = A1111ProcessingTxt2Img
        self.modules.processing.StableDiffusionProcessingImg2Img = A1111ProcessingImg2Img
        self.captured_p = []

        def fake_process_images(p):
            self.captured_p.append(p)
            if p.refiner_checkpoint not in (None, "", "None", "none"):
                raise RuntimeError(f"Could not find checkpoint with name {p.refiner_checkpoint}")
            p.scripts.process(p)
            return FakeProcessed(p.width, p.height)

        self.modules.processing.process_images = fake_process_images

    def _make_b64_png(self, size=(64, 64), mode="RGBA"):
        buf = io.BytesIO()
        Image.new(mode, size, (255, 255, 255, 255) if mode == "RGBA" else (255, 255, 255)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def test_txt2img_populates_alwayson_defaults_sets_is_api_and_omits_sampler_index(self):
        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            prompt="a sunset",
            sampler_name="DPM++ 2M",
            steps=37,
            seed=123456,
            sd_model="missing_old_model.ckpt",
            script="None",
            script_args=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_txt2img(req)
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(len(res["outputs"]), 1)
        self.assertEqual(len(self.captured_p), 1)
        p = self.captured_p[0]

        self.assertEqual(p.warnings_emitted, [])
        self.assertIsNone(p.sampler_index)
        self.assertEqual(p.sampler_name, "DPM++ 2M")

        self.assertTrue(p.is_api)
        self.assertEqual(self.refiner_t2i.setup_calls, [])
        self.assertEqual(self.sampler_t2i.setup_calls, [])
        self.assertEqual(self.seed_t2i.setup_calls, [])
        self.assertEqual(p.steps, 37)
        self.assertEqual(p.seed, 123456)
        self.assertIsNone(p.refiner_checkpoint)
        self.assertIsNone(p.refiner_switch_at)

        self.assertEqual(self.modules.scripts.scripts_txt2img.errors, [])
        self.assertEqual(self.custom_t2i.setup_calls, [(False, "default-tag", [{"nested": ["a"]}])])
        self.assertEqual(self.custom_t2i.process_calls, [(False, "default-tag", [{"nested": ["a"]}])])
        # type="index" controls on always-on scripts receive integer indices, not raw choice strings
        self.assertEqual(self.indexed_t2i.process_calls, [(1, 1, [1, 0], 1, None)])

    def test_img2img_populates_alwayson_defaults_and_runs_soft_inpainting_cleanly(self):
        req = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            mask_img=self._make_b64_png(),
            is_inpaint=True,
            prompt="inpaint test",
            sampler_name="DPM++ 2M Karras",
            steps=42,
            seed=999,
            sd_model="missing_old_model.ckpt",
            script="None",
            script_args=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_img2img(req)
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(len(res["outputs"]), 1)
        p = self.captured_p[0]
        self.assertEqual(p.warnings_emitted, [])
        self.assertIsNone(p.sampler_index)
        self.assertEqual(p.sampler_name, "DPM++ 2M")
        self.assertEqual(p.scheduler, "Automatic")
        self.assertEqual(p.steps, 42)
        self.assertEqual(p.seed, 999)
        self.assertTrue(p.is_api)

        self.assertEqual(self.modules.scripts.scripts_img2img.errors, [])
        self.assertEqual(self.soft_i2i.process_calls, [(False, 2.0, 0.5, 4.0, 0.0, 0.5, 2.0)])
        self.assertEqual(self.custom_i2i.setup_calls, [(False, "default-tag", [{"nested": ["a"]}])])

    def test_txt2img_end_to_end_selectable_script_runs_with_alwayson_defaults(self):
        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            prompt="selectable test",
            sampler_name="Euler a",
            steps=24,
            seed=77,
            script="Demo Selectable",
            script_args=["Lanczos", 96],  # omit trailing bool to verify default preserved
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_txt2img(req)
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(len(res["outputs"]), 1)
        self.assertEqual(self.selectable_t2i.run_calls, [(1, 96, True)])
        self.assertEqual(self.indexed_t2i.process_calls, [(1, 1, [1, 0], 1, None)])
        self.assertEqual(self.modules.scripts.scripts_txt2img.errors, [])

    def test_legacy_combined_sampler_with_non_default_scheduler_preserves_scheduler(self):
        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            sampler_name="Euler a Karras",
            steps=25,
            seed=10,
        )
        params = self.backend_app.get_required_params(A1111ProcessingTxt2Img, req, 64, 64)
        self.assertNotIn("sampler_index", params)
        self.assertNotIn("hr_sampler_index", params)
        self.assertEqual(params["sampler_name"], "Euler a")
        self.assertEqual(params["scheduler"], "Karras")
        self.assertEqual(params["hr_sampler_name"], "Euler a")
        self.assertEqual(params["hr_scheduler"], "Karras")

    def test_pre_v19_a1111_without_get_sampler_and_scheduler_still_omits_sampler_index(self):
        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            sampler_name="DPM++ 2M",
            steps=22,
            seed=5,
        )
        with mock.patch.object(self.modules.sd_samplers, "get_sampler_and_scheduler", None):
            params = self.backend_app.get_required_params(A1111ProcessingTxt2Img, req, 64, 64)
        self.assertEqual(params["sampler_name"], "DPM++ 2M")
        self.assertNotIn("sampler_index", params)
        self.assertNotIn("scheduler", params)

    def test_legacy_webui_without_sampler_name_still_receives_sampler_index(self):
        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            sampler_name="DPM++ 2M",
            steps=20,
            seed=1,
        )
        with mock.patch.object(self.modules.sd_samplers, "get_sampler_and_scheduler", None):
            params = self.backend_app.get_required_params(LegacySamplerIndexOnlyProcessing, req, 64, 64)
        self.assertEqual(params["sampler_index"], 1)
        self.assertEqual(params["hr_sampler_index"], 1)
        self.assertNotIn("sampler_name", params)

    def test_sdnext_end_to_end_txt2img_and_script_runner_layout(self):
        soft = SoftInpaintingFixture()
        indexed = IndexControlsAlwaysOnFixture()
        sdnext_runner = FakeScriptRunner(
            [soft, indexed],
            [SelectableDemoScriptFixture("SDNext Script")],
            is_img2img=False,
            layout="sdnext",
        )
        self.modules.scripts.scripts_txt2img = sdnext_runner
        self.modules.processing.StableDiffusionProcessingTxt2Img = SDNextProcessing

        req = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            sampler_name="DPM++ 2M",
            steps=28,
            seed=7,
            script="None",
            script_args=[],
        )
        with mock.patch.object(self.modules.sd_samplers, "get_sampler_and_scheduler", None):
            with tempfile.TemporaryDirectory() as tmpdir:
                orig_cwd = os.getcwd()
                os.chdir(tmpdir)
                try:
                    res = self.backend_app.f_txt2img(req)
                finally:
                    os.chdir(orig_cwd)

        self.assertEqual(len(res["outputs"]), 1)
        p = self.captured_p[0]
        self.assertEqual(p.warnings_emitted, [])
        self.assertIsNone(p.sampler_index)
        self.assertEqual(p.sampler_name, "DPM++ 2M")
        self.assertTrue(p.is_api)
        self.assertEqual(soft.process_calls, [(False, 2.0, 0.5, 4.0, 0.0, 0.5, 2.0)])
        # SD.Next keeps runner.inputs populated, so type="index" resolves to integer indices
        self.assertEqual(indexed.process_calls, [(1, 1, [1, 0], 1, None)])
        self.assertEqual(FakeBlocks.enter_count, 0)

    def test_controls_only_and_api_info_only_runner_layouts(self):
        indexed = IndexControlsAlwaysOnFixture()
        controls_runner = FakeScriptRunner([indexed], [], is_img2img=False, layout="controls_only")
        indexed.ui_calls = 0
        self.modules.scripts.scripts_txt2img = controls_runner

        args = self.script_hack.get_default_script_args(False)
        self.assertEqual(indexed.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)
        self.assertEqual(args[indexed.args_from:indexed.args_to], [1, 1, [1, 0], 1, None])

        soft = SoftInpaintingFixture()
        api_runner = FakeScriptRunner([soft], [], is_img2img=True, layout="api_info_only")
        soft.ui_calls = 0
        self.modules.scripts.scripts_img2img = api_runner

        args_i2i = self.script_hack.get_default_script_args(True)
        self.assertEqual(soft.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)
        self.assertEqual(args_i2i[soft.args_from:soft.args_to], [False, 2.0, 0.5, 4.0, 0.0, 0.5, 2.0])

    def test_headless_fallback_caches_ui_defaults_and_preserves_index_and_none_slots(self):
        class NoneSlotScript(FakeScript):
            alwayson = True

            def __init__(self):
                self.ui_calls = 0

            def ui(self, is_img2img):
                self.ui_calls += 1
                return [
                    FakeCheckbox(True),
                    None,
                    FakeRadio("Lanczos", choices=["Nearest", "Lanczos"], type="index"),
                ]

        none_slot = NoneSlotScript()
        custom = CustomAlwaysOnSetupFixture()
        runner = FakeScriptRunner([none_slot, custom], [], is_img2img=False, layout="headless_no_ui_cache")
        none_slot.ui_calls = 0
        custom.ui_calls = 0
        self.modules.scripts.scripts_txt2img = runner

        args1 = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)
        args2 = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)

        # Fallback ui() is invoked once and cached across subsequent requests
        self.assertEqual(none_slot.ui_calls, 1)
        self.assertEqual(custom.ui_calls, 1)
        self.assertEqual(FakeBlocks.enter_count, 1)
        self.assertEqual(args1[none_slot.args_from:none_slot.args_to], [True, None, 1])
        self.assertEqual(args2[none_slot.args_from:none_slot.args_to], [True, None, 1])
        self.assertEqual(args1[custom.args_from:custom.args_to], [False, "default-tag", [{"nested": ["a"]}]])

        # Nested mutable default values are cloned per request even from fallback cache
        args1[custom.args_from + 2][0]["nested"].append("mutated")
        args3 = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)
        self.assertEqual(args3[custom.args_from + 2], [{"nested": ["a"]}])

    def test_controls_with_none_placeholder_stays_on_cached_path_without_shifting(self):
        class ControlsWithNone(FakeScript):
            alwayson = True

            def __init__(self):
                self.ui_calls = 0

            def ui(self, is_img2img):
                self.ui_calls += 1
                return [FakeCheckbox(True), None, FakeCheckbox(False)]

        script = ControlsWithNone()
        runner = FakeScriptRunner([script], [], is_img2img=False, layout="controls_only")
        script.ui_calls = 0
        self.modules.scripts.scripts_txt2img = runner

        args = self.script_hack.get_default_script_args(False)
        self.assertEqual(script.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)
        self.assertEqual(args[script.args_from:script.args_to], [True, None, False])

    def test_selectable_script_preserves_alwayson_defaults_and_does_not_mutate_input(self):
        script_ind, script, meta = self.script_hack.get_script_info("Demo Selectable", False)
        raw_args = ["Lanczos", 128]
        args = self.script_hack.process_script_args(script_ind, script, meta, raw_args, is_img2img=False)

        self.assertEqual(raw_args, ["Lanczos", 128])
        self.assertEqual(args[0], 1)
        self.assertEqual(args[self.custom_t2i.args_from:self.custom_t2i.args_to], [False, "default-tag", [{"nested": ["a"]}]])
        self.assertEqual(args[self.indexed_t2i.args_from:self.indexed_t2i.args_to], [1, 1, [1, 0], 1, None])
        self.assertEqual(args[script.args_from:script.args_to], [1, 128, True])

        # Empty args for a selectable script with type="index" control keeps integer index default 0
        args_empty = self.script_hack.process_script_args(script_ind, script, meta, [], is_img2img=False)
        self.assertEqual(args_empty[script.args_from:script.args_to], [0, 64, True])

    def test_get_scripts_metadata_cache_does_not_cross_contaminate_txt2img_and_img2img(self):
        t2i_meta = self.script_hack.get_scripts_metadata(False)
        i2i_meta = self.script_hack.get_scripts_metadata(True)
        self.assertIn("Demo Selectable", t2i_meta)
        self.assertNotIn("Img2Img Selectable", t2i_meta)
        self.assertIn("Img2Img Selectable", i2i_meta)
        self.assertNotIn("Demo Selectable", i2i_meta)

    def test_default_script_args_deeply_clones_mutable_defaults_between_requests(self):
        args1 = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)
        args1[self.custom_t2i.args_from + 2][0]["nested"].append("mutated")
        args2 = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)
        self.assertEqual(args2[self.custom_t2i.args_from + 2], [{"nested": ["a"]}])

    def test_legacy_inputs_only_runner_uses_inputs_without_rebuilding_blocks(self):
        soft = SoftInpaintingFixture()
        indexed = IndexControlsAlwaysOnFixture()
        runner = FakeScriptRunner([soft, indexed], [], is_img2img=False, layout="legacy_inputs_only")
        soft.ui_calls = 0
        indexed.ui_calls = 0
        self.modules.scripts.scripts_txt2img = runner

        args = self.script_hack.process_script_args(0, None, [], [], is_img2img=False)
        self.assertEqual(soft.ui_calls, 0)
        self.assertEqual(indexed.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)
        self.assertEqual(args[soft.args_from:soft.args_to], [False, 2.0, 0.5, 4.0, 0.0, 0.5, 2.0])
        self.assertEqual(args[indexed.args_from:indexed.args_to], [1, 1, [1, 0], 1, None])

    def test_headless_fallback_does_not_mask_ui_exceptions(self):
        class BrokenUIScript(FakeScript):
            alwayson = True
            filename = "broken_ui.py"

            def ui(self, is_img2img):
                raise RuntimeError("third-party ui failure")

        broken = BrokenUIScript()
        broken.args_from = 1
        broken.args_to = 3
        runner = types.SimpleNamespace(
            scripts=[broken],
            alwayson_scripts=[broken],
            selectable_scripts=[],
            titles=[],
            inputs=[None],
        )
        self.modules.scripts.scripts_txt2img = runner

        with self.assertRaisesRegex(RuntimeError, "third-party ui failure"):
            self.script_hack.get_default_script_args(False)

    def test_headless_fallback_mismatched_ui_length_does_not_shift_subsequent_slots(self):
        class ShortUIScript(FakeScript):
            alwayson = True

            def ui(self, is_img2img):
                return [FakeCheckbox(True)]

        short = ShortUIScript()
        short.args_from = 1
        short.args_to = 4
        custom = CustomAlwaysOnSetupFixture()
        custom.args_from = 4
        custom.args_to = 7
        runner = types.SimpleNamespace(
            scripts=[short, custom],
            alwayson_scripts=[short, custom],
            selectable_scripts=[],
            titles=[],
            inputs=[None],
        )
        self.modules.scripts.scripts_txt2img = runner

        args = self.script_hack.get_default_script_args(False)
        self.assertEqual(len(args), 7)
        self.assertEqual(args[1:4], [True, None, None])
        self.assertEqual(args[4:7], [False, "default-tag", [{"nested": ["a"]}]])

    def test_selectable_script_extra_args_do_not_clobber_adjacent_script_slots(self):
        first = SelectableDemoScriptFixture("First")
        second = SelectableDemoScriptFixture("Second")
        runner = FakeScriptRunner([self.custom_t2i], [first, second], is_img2img=False, layout="a1111")
        self.modules.scripts.scripts_txt2img = runner

        script_ind, script, meta = self.script_hack.get_script_info("First", False)
        args = self.script_hack.process_script_args(
            script_ind,
            script,
            meta,
            ["Lanczos", 128, False, "extra-should-not-spill"],
            is_img2img=False,
        )
        self.assertEqual(args[first.args_from:first.args_to], [1, 128, False])
        # Second selectable script keeps its integer index default 0 for type="index" Radio
        self.assertEqual(args[second.args_from:second.args_to], [0, 64, True])

    def test_zero_arg_selectable_script_does_not_overwrite_adjacent_script_slots(self):
        zero_arg = ZeroArgSelectableFixture("Zero Arg Script")
        following = SelectableDemoScriptFixture("Following")
        runner = FakeScriptRunner([], [zero_arg, following], is_img2img=False, layout="a1111")
        self.modules.scripts.scripts_txt2img = runner

        script_ind, script, meta = self.script_hack.get_script_info("Zero Arg Script", False)
        self.assertEqual(script.args_from, 1)
        self.assertEqual(script.args_to, 1)
        args = self.script_hack.process_script_args(
            script_ind,
            script,
            meta,
            ["stale-arg-should-not-overwrite"],
            is_img2img=False,
        )
        self.assertEqual(args[0], 1)
        self.assertEqual(args[following.args_from:following.args_to], [0, 64, True])

    def test_process_script_args_remains_backwards_compatible_with_four_args(self):
        script_ind, script, meta = self.script_hack.get_script_info("Img2Img Selectable", True)
        args = self.script_hack.process_script_args(script_ind, script, meta, ["Nearest", 32, False])
        self.assertEqual(args[0], 1)
        self.assertEqual(args[self.soft_i2i.args_from:self.soft_i2i.args_to], [False, 2.0, 0.5, 4.0, 0.0, 0.5, 2.0])
        self.assertEqual(args[script.args_from:script.args_to], [0, 32, False])

    def test_load_config_recovers_stale_yaml_per_field_without_mutating_file_and_dedups_warnings(self):
        cases = [
            (
                "empty_file",
                "",
                lambda cfg: (cfg.txt2img.steps == 30 and cfg.plugin.sample_path == "outputs/krita-in"),
            ),
            (
                "non_dict_root",
                "- just\n- a\n- list\n",
                lambda cfg: cfg.txt2img.steps == 30,
            ),
            (
                "malformed_yaml",
                "txt2img:\n  prompt: [unclosed\n",
                lambda cfg: cfg.txt2img.steps == 30,
            ),
            (
                "null_section_preserves_sibling_section",
                "txt2img:\nimg2img:\n  prompt: preserve img2img prompt\n  steps: 45\n",
                lambda cfg: (
                    cfg.txt2img.steps == 30
                    and cfg.img2img.prompt == "preserve img2img prompt"
                    and cfg.img2img.steps == 45
                ),
            ),
            (
                "invalid_and_null_fields_preserve_valid_fields_and_ignore_unknown",
                (
                    "txt2img:\n"
                    "  prompt:\n"
                    "    - masterpiece\n"
                    "    - portrait\n"
                    "  steps: not_an_int\n"
                    "  script_args: null\n"
                    "  sample_path: '   '\n"
                    "  legacy_removed_option: 999\n"
                    "  on: true\n"
                    "  123: numeric_key\n"
                    "plugin:\n"
                    "  sample_path: ''\n"
                ),
                lambda cfg: (
                    cfg.txt2img.prompt == ["masterpiece", "portrait"]
                    and cfg.txt2img.steps == 30
                    and cfg.txt2img.script_args == []
                    and cfg.txt2img.sample_path == "outputs/krita-out"
                    and cfg.plugin.sample_path == "outputs/krita-in"
                ),
            ),
            (
                "invalid_utf8_bytes",
                b"\xff\xfe\x00\x80not-utf8",
                lambda cfg: cfg.txt2img.steps == 30 and cfg.plugin.sample_path == "outputs/krita-in",
            ),
        ]

        for name, content, predicate in cases:
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmpdir:
                    orig_cwd = os.getcwd()
                    os.chdir(tmpdir)
                    try:
                        yaml_path = Path(tmpdir) / self.backend_config.CONFIG_PATH
                        if isinstance(content, bytes):
                            yaml_path.write_bytes(content)
                        else:
                            yaml_path.write_text(content, encoding="utf-8")
                        before_bytes = yaml_path.read_bytes()

                        with self.assertLogs(self.backend_config.LOGGER_NAME, level="WARNING") as logs:
                            cfg1 = self.backend_utils.load_config()
                            cfg2 = self.backend_utils.load_config()

                        self.assertTrue(predicate(cfg1), f"Failed predicate for {name}")
                        self.assertEqual(cfg1.dict(), cfg2.dict())
                        # Never overwrite or delete the user's YAML file on disk
                        self.assertEqual(yaml_path.read_bytes(), before_bytes)
                        # Repeated loads of the unchanged file do not spam duplicate warnings
                        self.assertEqual(len(logs.records), 1)
                    finally:
                        os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
