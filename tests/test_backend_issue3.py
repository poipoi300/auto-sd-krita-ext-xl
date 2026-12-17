"""Synthetic reproduction and regression tests for issue #3 ("Most scripts don't work").

Uses only stand-in Gradio/WebUI runner stubs and synthetic in-memory images; never loads
real models, checkpoints, extensions, user configs, WebUI, Krita, or GPU.
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

from PIL import Image

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.test_backend_issue11 import (
    A1111ProcessingImg2Img,
    A1111ProcessingTxt2Img,
    FakeBlocks,
    FakeCheckbox,
    FakeCheckboxGroup,
    FakeComponent,
    FakeDropdown,
    FakeFile,
    FakeHTML,
    FakeMarkdown,
    FakeProcessed,
    FakeRadio,
    FakeScript,
    FakeScriptRunner,
    FakeSlider,
    FakeTextbox,
    SDNextProcessing,
    _default_shared_opts,
    _install_minimal_runtime_stubs,
)


class FakeNumber(FakeComponent):
    def __init__(self, value=0, label="", minimum=None, maximum=None, step=None, precision=None, **kwargs):
        super().__init__(
            value=value,
            label=label,
            minimum=minimum,
            maximum=maximum,
            step=step,
            precision=precision,
            **kwargs,
        )


class FakeState(FakeComponent):
    def __init__(self, value=None, **kwargs):
        # Real Gradio gr.State often has no label attribute
        self.value = value
        for k, v in kwargs.items():
            setattr(self, k, v)


class FakeImage(FakeComponent):
    def __init__(self, value=None, label="Input image", **kwargs):
        super().__init__(value=value, label=label, **kwargs)


class SDUpscaleSDNextFixture(FakeScript):
    """Mirrors SD.Next scripts/sd_upscale.py where default 'Nearest' is missing from sd_upscalers."""

    filename = "scripts/sd_upscale.py"

    def __init__(self, upscalers_getter, default_upscaler="Nearest"):
        self._upscalers_getter = upscalers_getter
        self._default_upscaler = default_upscaler
        self.run_calls = []
        self.ui_calls = 0

    def title(self):
        return "SD upscale"

    def ui(self, is_img2img):
        self.ui_calls += 1
        return [
            FakeHTML("<p>SD Upscale info</p>", label=""),
            FakeSlider(64, label="Tile overlap", minimum=0, maximum=256, step=16),
            FakeRadio(
                self._default_upscaler,
                label="Upscaler",
                choices=[u.name for u in self._upscalers_getter()],
                type="index",
            ),
            FakeSlider(1.0, label="Scale Factor", minimum=1.0, maximum=4.0, step=0.05),
        ]

    def run(self, p, _, overlap, upscaler_index, scale_factor):
        self.run_calls.append((_, overlap, upscaler_index, scale_factor, p.width, p.height))
        upscalers = self._upscalers_getter()
        # Real sd_upscale.py indexes shared.sd_upscalers[upscaler_index]
        _chosen = upscalers[upscaler_index]
        return FakeProcessed(int(p.width * scale_factor), int(p.height * scale_factor))


class XYZPlotFixture(FakeScript):
    """Mirrors X/Y/Z plot with Gradio 4 tuples, multiselect Dropdown, empty choices, and Number."""

    filename = "scripts/xyz_grid.py"

    def __init__(self):
        self.run_calls = []

    def title(self):
        return "X/Y/Z plot"

    def ui(self, is_img2img):
        return [
            FakeDropdown(
                "Prompt S/R",
                label="X type",
                choices=[("Nothing", "nothing"), ("Seed", "seed"), ("Prompt S/R", "prompt_sr")],
                type="index",
            ),
            FakeTextbox("", label="X values"),
            FakeDropdown(
                [],
                label="X values dropdown",
                choices=[],
                multiselect=True,
                type="value",
            ),
            FakeDropdown(
                ["fast"],
                label="Presets",
                choices=[("Fast Mode", "fast"), ("Quality Mode", "quality")],
                multiselect=True,
                type="value",
            ),
            FakeNumber(0, label="Margin size", precision=0),
            FakeCheckbox(True, label="Draw legend"),
        ]

    def run(self, p, x_type, x_values, x_dropdown, presets, margin_size, draw_legend):
        self.run_calls.append((x_type, x_values, x_dropdown, presets, margin_size, draw_legend))
        return FakeProcessed(p.width, p.height)


class TupleAndNumericChoiceFixture(FakeScript):
    """Tests is_index=False display-label -> raw-value mapping, numeric choices, allow_custom_value, State/File/Image."""

    filename = "scripts/typed_controls.py"

    def __init__(self):
        self.run_calls = []
        self.opaque_state = object()

    def title(self):
        return "Typed Controls"

    def ui(self, is_img2img):
        return [
            FakeDropdown("fast", label="Speed", choices=[("Fast Mode", "fast"), ("Slow Mode", "slow")], type="value"),
            FakeRadio(20, label="Steps Preset", choices=[10, 20, 30], type="index"),
            FakeDropdown(2, label="Factor", choices=[1, 2, 4], type="value"),
            FakeDropdown("custom-init", label="Tag", choices=["alpha", "beta"], allow_custom_value=True, type="value"),
            FakeState(self.opaque_state),
            FakeFile(None, label="Prompt file"),
            FakeImage(Image.new("RGB", (4, 4)), label="Ref image"),
            None,
            FakeCheckboxGroup(["b"], label="Directions", choices=["a", "b", "c"], type="value"),
        ]

    def run(self, p, speed, steps_idx, factor, tag, state, file_obj, img_obj, none_slot, directions):
        self.run_calls.append((speed, steps_idx, factor, tag, state, file_obj, img_obj, none_slot, directions))
        return FakeProcessed(p.width, p.height)


class BrokenSelectableFixture(FakeScript):
    filename = "scripts/broken_third_party.py"

    def title(self):
        return "Broken Third Party"

    def ui(self, is_img2img):
        raise RuntimeError("broken script ui boom")


class BackendIssue3Tests(unittest.TestCase):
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
        # Add optional Gradio classes to gradio stub for issue #3 tests
        gr_mod = sys.modules["gradio"]
        gr_mod.Number = FakeNumber
        gr_mod.State = FakeState
        gr_mod.Image = FakeImage

        # Ensure fastapi stub has HTTPException if fastapi isn't installed in stdlib env
        fastapi_mod = sys.modules["fastapi"]
        if not hasattr(fastapi_mod, "HTTPException"):
            class _HTTPException(Exception):
                def __init__(self, status_code: int, detail=None):
                    super().__init__(detail)
                    self.status_code = status_code
                    self.detail = detail

            fastapi_mod.HTTPException = _HTTPException

        for mod_name in list(sys.modules):
            if mod_name == "backend" or mod_name.startswith("backend."):
                del sys.modules[mod_name]

        cls.script_hack = importlib.import_module("backend.script_hack")
        cls.backend_app = importlib.import_module("backend.app")
        cls.backend_utils = importlib.import_module("backend.utils")
        cls.backend_config = importlib.import_module("backend.config")
        cls.structs = importlib.import_module("backend.structs")
        cls.http_exc_cls = sys.modules["fastapi"].HTTPException

    def setUp(self):
        FakeBlocks.enter_count = 0
        self.script_hack.img2img_script_meta = None
        self.script_hack.txt2img_script_meta = None
        self.script_hack._fallback_ui_defaults_cache.clear()
        self.backend_utils._logged_config_issues.clear()
        self.modules.shared.opts = _default_shared_opts()
        self.backend_app.opts = self.modules.shared.opts
        self.modules.shared.sd_upscalers = [
            types.SimpleNamespace(name="None"),
            types.SimpleNamespace(name="Lanczos"),
            types.SimpleNamespace(name="ESRGAN_4x"),
        ]
        self.reload_calls = []
        self.modules.sd_models.reload_model_weights = lambda model=None: self.reload_calls.append(("model", model))
        self.modules.sd_vae.reload_vae_weights = lambda: self.reload_calls.append(("vae", None))
        self.modules.processing.StableDiffusionProcessingTxt2Img = A1111ProcessingTxt2Img
        self.modules.processing.StableDiffusionProcessingImg2Img = A1111ProcessingImg2Img
        self.modules.processing.process_images = lambda p: FakeProcessed(p.width, p.height)

    def _make_b64_png(self, size=(64, 64)):
        buf = io.BytesIO()
        Image.new("RGBA", size, (255, 255, 255, 255)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def test_sd_upscale_sdnext_obsolete_nearest_metadata_and_actionable_400_before_prepare_backend(self):
        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Nearest")
        runner = FakeScriptRunner([], [sd_upscale], is_img2img=True, layout="sdnext")
        self.modules.scripts.scripts_img2img = runner
        self.modules.scripts.scripts_txt2img = FakeScriptRunner([], [], is_img2img=False, layout="sdnext")

        meta = self.script_hack.get_scripts_metadata(True)
        # Must be strictly JSON-serializable for GET /config
        json.dumps(meta)

        upscaler_meta = meta["SD upscale"][2]
        self.assertEqual(upscaler_meta["type"], "combo")
        self.assertTrue(upscaler_meta["is_index"])
        self.assertEqual(upscaler_meta["opts"], ["None", "Lanczos", "ESRGAN_4x"])
        self.assertIsNone(upscaler_meta["val"])
        self.assertFalse(upscaler_meta.get("default_available", True))
        self.assertEqual(upscaler_meta.get("unavailable_default"), "Nearest")
        self.assertIn("Nearest", upscaler_meta.get("reason", ""))

        # Exact Issue #3 payload: ['' , 64, 'Nearest', 1.0] must fail with HTTP 400 (NOT raw 500 ValueError)
        # AND must not mutate shared.opts or reload models/VAEs!
        req_bad = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64, "Nearest", 1.0],
            sd_model="some_model.safetensors",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with self.assertRaises(self.http_exc_cls) as ctx:
                    self.backend_app.f_img2img(req_bad)
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(ctx.exception.status_code, 400)
        detail = str(ctx.exception.detail)
        self.assertIn("SD upscale", detail)
        self.assertIn("Upscaler", detail)
        self.assertIn("Nearest", detail)
        self.assertIn("Lanczos", detail)
        # prepare_backend must NOT have run before validation failed
        self.assertEqual(self.reload_calls, [])
        self.assertEqual(sd_upscale.run_calls, [])

        # Partial/omitted upscaler arg when default_available=False must ALSO fail with HTTP 400
        req_partial = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with self.assertRaises(self.http_exc_cls) as ctx2:
                    self.backend_app.f_img2img(req_partial)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(ctx2.exception.status_code, 400)
        self.assertIn("Upscaler", str(ctx2.exception.detail))
        self.assertEqual(self.reload_calls, [])

        # Selecting a valid available upscaler ('Lanczos') succeeds and passes integer index 1!
        req_good = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64, "Lanczos", 2.0],
            base_size=128,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_img2img(req_good)
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(len(res["outputs"]), 1)
        self.assertEqual(len(sd_upscale.run_calls), 1)
        _, overlap, upscaler_idx, scale_factor, p_w, p_h = sd_upscale.run_calls[0]
        self.assertEqual((overlap, upscaler_idx, scale_factor, p_w, p_h), (64, 1, 2.0, 128, 128))

    def test_sd_upscale_a1111_with_nearest_present_remains_backwards_compatible(self):
        self.modules.shared.sd_upscalers = [
            types.SimpleNamespace(name="None"),
            types.SimpleNamespace(name="Nearest"),
            types.SimpleNamespace(name="Lanczos"),
        ]
        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Nearest")
        runner = FakeScriptRunner([], [sd_upscale], is_img2img=True, layout="a1111")
        sd_upscale.ui_calls = 0
        self.modules.scripts.scripts_img2img = runner

        meta = self.script_hack.get_scripts_metadata(True)
        # Live controls reused without re-invoking ui() or creating gr.Blocks
        self.assertEqual(sd_upscale.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)
        upscaler_meta = meta["SD upscale"][2]
        self.assertEqual(upscaler_meta["val"], "Nearest")
        self.assertTrue(upscaler_meta.get("default_available", True))

        req = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64, "Nearest", 1.5],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_img2img(req)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(len(res["outputs"]), 1)
        self.assertEqual(sd_upscale.run_calls[0][2], 1)

    def test_xyz_plot_and_typed_controls_tuples_multiselect_number_and_backend_defaults(self):
        xyz = XYZPlotFixture()
        typed = TupleAndNumericChoiceFixture()
        runner = FakeScriptRunner([], [xyz, typed], is_img2img=False, layout="a1111")
        self.modules.scripts.scripts_txt2img = runner
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [], is_img2img=True, layout="a1111")

        meta = self.script_hack.get_scripts_metadata(False)
        # Must be JSON-serializable despite opaque gr.State(object()) and gr.Image(PIL.Image)
        json.dumps(meta)

        xyz_meta = meta["X/Y/Z plot"]
        self.assertEqual(xyz_meta[0]["type"], "combo")
        self.assertEqual(xyz_meta[0]["opts"], ["Nothing", "Seed", "Prompt S/R"])
        self.assertEqual(xyz_meta[0]["val"], "Prompt S/R")
        self.assertEqual(xyz_meta[2]["type"], "multiselect")
        self.assertEqual(xyz_meta[2]["opts"], [])
        self.assertEqual(xyz_meta[3]["type"], "multiselect")
        self.assertEqual(xyz_meta[3]["opts"], ["Fast Mode", "Quality Mode"])
        self.assertEqual(xyz_meta[3]["val"], ["Fast Mode"])
        self.assertEqual(xyz_meta[4]["type"], "range")
        self.assertEqual(xyz_meta[4]["component"], "Number")
        self.assertIsNone(xyz_meta[4]["min"])
        self.assertIsNone(xyz_meta[4]["max"])

        req_xyz = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            script="X/Y/Z plot",
            script_args=["Seed", "1, 2", [], ["Quality Mode"], 12.0, True],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                self.backend_app.f_txt2img(req_xyz)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(xyz.run_calls, [(1, "1, 2", [], ["quality"], 12, True)])

        typed_meta = meta["Typed Controls"]
        self.assertEqual(typed_meta[0]["val"], "Fast Mode")
        self.assertEqual(typed_meta[1]["val"], "20")
        self.assertEqual(typed_meta[2]["val"], "2")
        self.assertTrue(typed_meta[3].get("allow_custom_value"))
        self.assertTrue(typed_meta[4].get("use_backend_default"))
        self.assertIsNone(typed_meta[4]["val"])
        self.assertFalse(typed_meta[5].get("supported", True))
        self.assertTrue(typed_meta[5].get("use_backend_default"))
        self.assertFalse(typed_meta[6].get("supported", True))
        self.assertEqual(typed_meta[8]["type"], "multiselect")

        req_typed = self.structs.Txt2ImgRequest(
            orig_width=64,
            orig_height=64,
            script="Typed Controls",
            script_args=["Slow Mode", "30", "4", "brand-new-custom", "", "", "", "", ["a", "c"]],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                self.backend_app.f_txt2img(req_typed)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(len(typed.run_calls), 1)
        speed, steps_idx, factor, tag, state, file_obj, img_obj, none_slot, directions = typed.run_calls[0]
        self.assertEqual(speed, "slow")
        self.assertEqual(steps_idx, 2)
        self.assertEqual(factor, 4)
        self.assertEqual(tag, "brand-new-custom")
        self.assertIs(state, typed.opaque_state)
        self.assertIsNone(file_obj)
        self.assertIsInstance(img_obj, Image.Image)
        self.assertIsNone(none_slot)
        self.assertEqual(directions, ["a", "c"])

    def test_broken_third_party_selectable_script_isolated_and_refresh_once_recovers(self):
        broken = BrokenSelectableFixture()
        broken.args_from = 1
        broken.args_to = 2
        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Lanczos")
        sd_upscale.args_from = 2
        sd_upscale.args_to = 6
        # Headless layout where ui() must be called
        class HeadlessRunnerWithBroken:
            def __init__(self, selectables):
                self.scripts = list(selectables)
                self.alwayson_scripts = []
                self.selectable_scripts = list(selectables)
                self.titles = [s.title() for s in selectables]
                self.inputs = [None]

            def setup_scrips(self, p, *, is_ui=True):
                pass

            def process(self, p):
                pass

            def run(self, p, *args):
                idx = args[0] if args else 0
                if not idx:
                    return None
                s = self.selectable_scripts[idx - 1]
                return s.run(p, *args[s.args_from : s.args_to])

        runner = HeadlessRunnerWithBroken([broken, sd_upscale])
        self.modules.scripts.scripts_img2img = runner
        self.modules.scripts.scripts_txt2img = FakeScriptRunner([], [], is_img2img=False, layout="headless_no_ui_cache")

        # GET /config metadata must NOT crash when one selectable script's ui() fails
        meta = self.script_hack.get_scripts_metadata(True)
        self.assertIn("Broken Third Party", meta)
        self.assertTrue(meta["Broken Third Party"][0].get("unavailable_script"))
        self.assertIn("SD upscale", meta)

        # Running broken script returns HTTP 400
        req_broken = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="Broken Third Party",
            script_args=[],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with self.assertRaises(self.http_exc_cls) as ctx:
                    self.backend_app.f_img2img(req_broken)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Broken Third Party", str(ctx.exception.detail))

        # Running script="None" still succeeds even though broken selectable script exists
        req_none = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="None",
            script_args=[],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_img2img(req_none)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(len(res["outputs"]), 1)

        # Dynamic upscaler added AFTER initial metadata cache: refresh-once retry succeeds!
        self.modules.shared.sd_upscalers.append(types.SimpleNamespace(name="4x-UltraSharp"))
        req_new_upscaler = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64, "4x-UltraSharp", 1.0],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res2 = self.backend_app.f_img2img(req_new_upscaler)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(len(res2["outputs"]), 1)
        self.assertEqual(sd_upscale.run_calls[-1][2], 3)

    def test_validation_matrix_yaml_duplicates_zero_arg_and_coercion(self):
        class PartialUnavailableMultiScript(FakeScript):
            filename = "scripts/partial_multi.py"

            def __init__(self, title_text="Partial Multi"):
                self._title = title_text
                self.run_calls = []

            def title(self):
                return self._title

            def ui(self, is_img2img):
                return [
                    FakeCheckboxGroup(
                        ["Nearest", "Lanczos"],
                        label="Modes",
                        choices=["None", "Lanczos", "ESRGAN_4x"],
                        type="index",
                    ),
                    FakeSlider(64, label="Overlap", minimum=0, maximum=256, step=16),
                    FakeCheckbox(False, label="Flag"),
                    FakeTextbox("", label="Notes"),
                ]

            def run(self, p, modes, overlap, flag, notes):
                self.run_calls.append((modes, overlap, flag, notes))
                return FakeProcessed(p.width, p.height)

        class ZeroArgScript(FakeScript):
            filename = "scripts/zero_arg.py"

            def __init__(self):
                self.ui_calls = 0

            def title(self):
                return "Zero Arg"

            def ui(self, is_img2img):
                self.ui_calls += 1
                return []

        class ReservedNoneTitleScript(FakeScript):
            filename = "scripts/reserved_none.py"

            def title(self):
                return "None"

            def ui(self, is_img2img):
                return [FakeTextbox("should-not-override-none")]

        s1 = PartialUnavailableMultiScript("Dup Script")
        s2 = PartialUnavailableMultiScript("Dup Script")
        zero = ZeroArgScript()
        reserved = ReservedNoneTitleScript()
        runner = FakeScriptRunner([], [reserved, s1, s2, zero], is_img2img=False, layout="a1111")
        zero.ui_calls = 0
        FakeBlocks.enter_count = 0
        self.modules.scripts.scripts_txt2img = runner
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [], is_img2img=True, layout="a1111")

        meta = self.script_hack.get_scripts_metadata(False)
        # Reserved "None" stays empty, duplicate title deduplicated first-wins, zero-arg stays live
        self.assertEqual(meta["None"], [])
        self.assertEqual(list(meta.keys()), ["None", "Dup Script", "Zero Arg"])
        self.assertEqual(zero.ui_calls, 0)
        self.assertEqual(FakeBlocks.enter_count, 0)

        # Partial unavailable multiselect default recorded accurately
        multi_meta = meta["Dup Script"][0]
        self.assertEqual(multi_meta["val"], ["Lanczos"])
        self.assertFalse(multi_meta.get("default_available", True))
        self.assertEqual(multi_meta.get("unavailable_default"), ["Nearest"])

        script_ind, script_obj, script_meta = self.script_hack.get_script_info("Dup Script", False)
        self.assertIs(script_obj, s1)
        self.assertEqual(script_ind, 2)
        with self.assertRaisesRegex(ValueError, "Nearest"):
            self.script_hack.process_script_args(script_ind, script_obj, script_meta, [])
        cleared = self.script_hack.process_script_args(script_ind, script_obj, script_meta, [[]])
        self.assertEqual(cleared[s1.args_from], [])

        # Valid integer index, integral float -> int, bool string, numeric YAML -> text all coerce cleanly
        args = self.script_hack.process_script_args(
            script_ind, script_obj, script_meta, [[1, "ESRGAN_4x"], 64.0, "true", 42], is_img2img=False
        )
        self.assertEqual(args[s1.args_from : s1.args_to], [[1, 2], 64, True, "42"])

        # Reject bool as index, out-of-range int index, non-integral float, NaN/inf, bad bool, list for text
        bad_cases = [
            ([[True], 64, False, ""], "not available"),
            ([[-1], 64, False, ""], "not available"),
            ([[99], 64, False, ""], "not available"),
            (["not-a-list", 64, False, ""], "expects a list"),
            ([[], True, False, ""], "expects a number"),
            ([[], 64.5, False, ""], "expects an integer"),
            ([[], float("nan"), False, ""], "finite number"),
            ([[], float("inf"), False, ""], "finite number"),
            ([[], 64, "maybe", ""], "expects a boolean"),
            ([[], 64, False, ["bad"]], "expects text"),
        ]
        for bad_args, expected_substr in bad_cases:
            with self.subTest(bad_args=bad_args):
                with self.assertRaisesRegex(ValueError, expected_substr):
                    self.script_hack.process_script_args(
                        script_ind, script_obj, script_meta, bad_args, is_img2img=False
                    )

        # Unknown script name -> HTTP 400 before prepare_backend
        req_unknown = self.structs.Txt2ImgRequest(
            orig_width=64, orig_height=64, script="No Such Script", script_args=[]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with self.assertRaises(self.http_exc_cls) as ctx:
                    self.backend_app.f_txt2img(req_unknown)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.reload_calls, [])

        # just_use_yaml path: YAML supplies invalid SD upscale 'Nearest' -> HTTP 400 before prepare_backend
        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Nearest")
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [sd_upscale], is_img2img=True, layout="sdnext")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path(self.backend_config.CONFIG_PATH).write_text(
                    "img2img:\n  script: SD upscale\n  script_args:\n    - ''\n    - 64\n    - Nearest\n    - 1.0\n",
                    encoding="utf-8",
                )
                req_yaml = self.structs.Img2ImgRequest(src_img=self._make_b64_png())
                with self.assertRaises(self.http_exc_cls) as ctx_yaml:
                    self.backend_app.f_img2img(req_yaml)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(ctx_yaml.exception.status_code, 400)
        self.assertIn("Nearest", str(ctx_yaml.exception.detail))
        self.assertEqual(self.reload_calls, [])

    def test_fastapi_http_400_and_xor_middleware_round_trip(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("real fastapi/httpx not installed in stdlib test env")

        from backend.middleware import XorBodyMiddleware

        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Nearest")
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [sd_upscale], is_img2img=True, layout="sdnext")
        self.modules.scripts.scripts_txt2img = FakeScriptRunner([], [], is_img2img=False, layout="sdnext")

        app = FastAPI()
        app.include_router(self.backend_app.router, prefix=self.backend_config.ROUTE_PREFIX)
        app.add_middleware(XorBodyMiddleware)
        client = TestClient(app)

        payload = {
            "src_img": self._make_b64_png(),
            "script": "SD upscale",
            "script_args": ["", 64, "Nearest", 1.0],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                resp = client.post(f"{self.backend_config.ROUTE_PREFIX}/img2img", json=payload)
                self.assertEqual(resp.status_code, 400)
                body = resp.json()
                self.assertIn("Nearest", body["detail"])
                self.assertIn("Lanczos", body["detail"])

                # Encrypted XOR round-trip on HTTP 400
                key = b"test-xor-key"
                Path(self.backend_config.ENCRYPT_FILE).write_text("test-xor-key", encoding="utf-8")
                enc_req = self.backend_utils.bytewise_xor(json.dumps(payload).encode("utf-8"), key)
                resp_enc = client.post(
                    f"{self.backend_config.ROUTE_PREFIX}/img2img",
                    content=enc_req,
                    headers={"Content-Type": "application/json", "X-Encrypted-Body": "XOR"},
                )
                self.assertEqual(resp_enc.status_code, 400)
                self.assertEqual(resp_enc.headers.get("X-Encrypted-Body"), "XOR")
                dec_body = json.loads(
                    self.backend_utils.bytewise_xor(resp_enc.content, key).decode("utf-8")
                )
                self.assertIn("Nearest", dec_body["detail"])
            finally:
                os.chdir(orig_cwd)

    def test_float_number_stepless_slider_bool_choices_small_int_indices_empty_index_and_scoped_refresh(self):
        class EdgeCasesScript(FakeScript):
            filename = "scripts/edge_cases.py"

            def __init__(self):
                self.run_calls = []

            def title(self):
                return "Edge Cases"

            def ui(self, is_img2img):
                return [
                    FakeNumber(0, label="Unbounded Float Num", precision=None),
                    FakeNumber(1.0, label="Float Scale Num", precision=None),
                    FakeSlider(0.0, label="Weight", minimum=0.0, maximum=1.0, step=None),
                    FakeRadio(True, label="Enabled Choice", choices=[("Yes", True), ("No", False)], type="value"),
                    FakeRadio(2, label="Small Int Index", choices=[1, 2, 4], type="index"),
                    FakeRadio("Nearest", label="Empty Index", choices=[], type="index"),
                ]

            def run(self, p, n1, n2, weight, enabled_choice, small_idx, empty_idx):
                self.run_calls.append((n1, n2, weight, enabled_choice, small_idx, empty_idx))
                return FakeProcessed(p.width, p.height)

        edge = EdgeCasesScript()
        runner = FakeScriptRunner([], [edge], is_img2img=False, layout="a1111")
        self.modules.scripts.scripts_txt2img = runner
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [], is_img2img=True, layout="a1111")

        meta = self.script_hack.get_scripts_metadata(False)["Edge Cases"]
        # Float Number (precision=None) and stepless float Slider stay float, not int
        self.assertEqual(meta[0]["value_type"], "float")
        self.assertEqual(meta[1]["value_type"], "float")
        self.assertEqual(meta[2]["value_type"], "float")
        # Boolean choices resolve cleanly
        self.assertEqual(meta[3]["val"], "Yes")
        self.assertTrue(meta[3].get("default_available", True))
        # Small int choices default matches value 2 -> label "2"
        self.assertEqual(meta[4]["val"], "2")
        # Empty choices with non-int default on is_index=True flagged unavailable
        self.assertIsNone(meta[5]["val"])
        self.assertFalse(meta[5].get("default_available", True))
        self.assertEqual(meta[5].get("unavailable_default"), "Nearest")

        script_ind, script_obj, script_meta = self.script_hack.get_script_info("Edge Cases", False)
        # Runtime fractional floats, bool choice value, small int index (1 -> 1, 2 -> 2), and valid int 0 for empty index
        args = self.script_hack.process_script_args(
            script_ind,
            script_obj,
            script_meta,
            [2.5, 1.5, 0.5, False, 1, 0],
            is_img2img=False,
        )
        self.assertEqual(args[edge.args_from : edge.args_to], [2.5, 1.5, 0.5, False, 1, 0])

        args2 = self.script_hack.process_script_args(
            script_ind,
            script_obj,
            script_meta,
            [0.25, 0.75, 0.25, "Yes", 2, 0],
            is_img2img=False,
        )
        self.assertEqual(args2[edge.args_from : edge.args_to], [0.25, 0.75, 0.25, True, 2, 0])

        # Scoped refresh=True on live-controls A1111 runner: only refreshes requested script,
        # never calls sibling ui(), and keeps GET /config coherent with refreshed upscalers!
        class SiblingScript(FakeScript):
            filename = "scripts/sibling.py"

            def __init__(self):
                self.ui_calls = 0

            def title(self):
                return "Sibling"

            def ui(self, is_img2img):
                self.ui_calls += 1
                return [FakeCheckbox(False, label="Toggle")]

        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Lanczos")
        sibling = SiblingScript()
        live_runner = FakeScriptRunner([], [sd_upscale, sibling], is_img2img=True, layout="a1111")
        sd_upscale.ui_calls = 0
        sibling.ui_calls = 0
        self.modules.scripts.scripts_img2img = live_runner

        # Initial GET /config reads live controls without invoking ui()
        initial_meta = self.script_hack.get_scripts_metadata(True)
        self.assertEqual(initial_meta["SD upscale"][2]["opts"], ["None", "Lanczos", "ESRGAN_4x"])
        self.assertEqual(sd_upscale.ui_calls, 0)
        self.assertEqual(sibling.ui_calls, 0)

        # Runtime upscaler added while script.controls[2].choices still has startup snapshot
        self.modules.shared.sd_upscalers.append(types.SimpleNamespace(name="4x-UltraSharp"))
        req_new = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(),
            script="SD upscale",
            script_args=["", 64, "4x-UltraSharp", 1.0],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                res = self.backend_app.f_img2img(req_new)
            finally:
                os.chdir(orig_cwd)
        self.assertEqual(len(res["outputs"]), 1)
        self.assertEqual(sd_upscale.run_calls[-1][2], 3)
        # The registry changed without needing to rebuild either script UI.
        self.assertEqual(sd_upscale.ui_calls, 0)
        self.assertEqual(sibling.ui_calls, 0)

        # Subsequent GET /config (refresh=False) retains refreshed opts instead of reverting to stale script.controls
        after_meta = self.script_hack.get_scripts_metadata(True)
        self.assertIn("4x-UltraSharp", after_meta["SD upscale"][2]["opts"])
        self.assertEqual(sibling.ui_calls, 0)

        # Second dynamic upscaler addition stays fresh on GET /config without reverting to stale script.controls
        self.modules.shared.sd_upscalers.append(types.SimpleNamespace(name="R-ESRGAN"))
        after_meta2 = self.script_hack.get_scripts_metadata(True)
        self.assertIn("R-ESRGAN", after_meta2["SD upscale"][2]["opts"])
        self.assertEqual(sibling.ui_calls, 0)

    def test_sd_upscale_uses_current_registry_before_converting_indices(self):
        script = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Lanczos")
        cached_controls = script.ui(True)
        script.ui = lambda _: cached_controls
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [script], is_img2img=True, layout="a1111")

        def startup_only(_):
            raise RuntimeError("UI only available at startup")

        script.ui = startup_only
        self.script_hack.get_scripts_metadata(True)

        upscalers = self.modules.shared.sd_upscalers
        upscalers[1], upscalers[2] = upscalers[2], upscalers[1]
        req = self.structs.Img2ImgRequest(
            src_img=self._make_b64_png(), script="SD upscale", script_args=["", 64, "Lanczos", 1.0]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                self.backend_app.f_img2img(req)
                selected = script.run_calls[-1][2]
                self.assertEqual(upscalers[selected].name, "Lanczos")
                self.assertEqual(
                    self.script_hack.get_scripts_metadata(True)["SD upscale"][2]["opts"],
                    [upscaler.name for upscaler in upscalers],
                )
                removed = self.structs.Img2ImgRequest(
                    src_img=req.src_img, script=req.script, script_args=["", 64, "Removed", 1.0]
                )
                with self.assertRaises(self.http_exc_cls) as bad_choice:
                    self.backend_app.f_img2img(removed)
                self.assertIn("Removed", bad_choice.exception.detail)
                omitted = self.structs.Img2ImgRequest(
                    src_img=req.src_img, script=req.script, script_args=["", 64]
                )
                for next_request in (req, omitted):
                    self.backend_app.f_img2img(next_request)
                    self.assertEqual(script.run_calls[-1][2], selected)

                upscalers.pop(selected)
                with self.assertRaises(self.http_exc_cls) as error:
                    self.backend_app.f_img2img(req)
                self.assertIn("Lanczos", error.exception.detail)
                self.assertNotIn("Lanczos", self.script_hack.get_scripts_metadata(True)["SD upscale"][2]["opts"])
            finally:
                os.chdir(orig_cwd)

    def test_sd_upscale_requires_a_current_upscaler_before_backend_prepare(self):
        cases = [
            (False, None, ["", 64]),
            (True, "Lanczos", ["", 64, 0, 1.0]),
        ]
        for empty_registry, default_upscaler, script_args in cases:
            with self.subTest(empty_registry=empty_registry), tempfile.TemporaryDirectory() as tmpdir:
                script = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler)
                self.modules.scripts.scripts_img2img = FakeScriptRunner([], [script], is_img2img=True, layout="a1111")
                if empty_registry:
                    self.modules.shared.sd_upscalers.clear()
                req = self.structs.Img2ImgRequest(
                    src_img=self._make_b64_png(), script="SD upscale", script_args=script_args
                )
                orig_cwd = os.getcwd()
                os.chdir(tmpdir)
                try:
                    with self.assertRaises(self.http_exc_cls) as error:
                        self.backend_app.f_img2img(req)
                finally:
                    os.chdir(orig_cwd)
                self.assertEqual(error.exception.status_code, 400)
                self.assertIn("Upscaler", error.exception.detail)
                self.assertEqual(self.reload_calls, [])
                self.assertEqual(script.run_calls, [])

    def test_sd_upscale_out_of_range_scale_returns_400_before_backend_prepare(self):
        script = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Lanczos")
        controls = script.ui(True)
        controls[-1].value = -1
        script.ui = lambda _: controls
        self.modules.scripts.scripts_img2img = FakeScriptRunner([], [script], is_img2img=True, layout="a1111")
        for scale_args in ([], [-1], [10**309]):
            with self.subTest(scale_args=scale_args), tempfile.TemporaryDirectory() as tmpdir:
                req = self.structs.Img2ImgRequest(
                    src_img=self._make_b64_png(), script="SD upscale", script_args=["", 64, "Lanczos", *scale_args]
                )
                orig_cwd = os.getcwd()
                os.chdir(tmpdir)
                try:
                    with self.assertRaises(self.http_exc_cls) as error:
                        self.backend_app.f_img2img(req)
                finally:
                    os.chdir(orig_cwd)
                self.assertEqual(error.exception.status_code, 400)
                self.assertIn("Scale Factor", error.exception.detail)
                self.assertEqual(self.reload_calls, [])
                self.assertEqual(script.run_calls, [])

    def test_tuple_default_label_and_raw_value_collision(self):
        class ChoiceScript(FakeScript):
            filename = "scripts/choice.py"

            def title(self):
                return "Choice Script"

            def ui(self, is_img2img):
                choices = [("B", "a"), ("C", "B")]
                return [
                    FakeDropdown("a", label="Mode", choices=choices),
                    FakeCheckboxGroup(["a"], label="Modes", choices=choices),
                    FakeCheckboxGroup([0], label="Indices", choices=[], type="index"),
                    FakeDropdown("second", label="Duplicate Labels", choices=[("Same", "first"), ("Same", "second")]),
                    FakeDropdown(42, label="Custom", choices=["Preset"], allow_custom_value=True),
                ]

        script = ChoiceScript()
        self.modules.scripts.scripts_txt2img = FakeScriptRunner([], [script], is_img2img=False, layout="a1111")
        index, _, meta = self.script_hack.get_script_info("Choice Script", False)
        for supplied in ([], ["a", ["a"], ["0"]]):
            with self.subTest(supplied=supplied):
                args = self.script_hack.process_script_args(index, script, meta, supplied)
                self.assertEqual(args[script.args_from:script.args_to], ["a", ["a"], [0], "second", 42])
        raw = self.script_hack.process_script_args(index, script, meta, ["B", ["B"], [0]])
        self.assertEqual(raw[script.args_from:script.args_to], ["B", ["B"], [0], "second", 42])

    def test_round2_regressions_empty_opts_none_multiselect_and_api_info_omitted_args(self):
        class EmptyIndexChoicesScript(FakeScript):
            filename = "scripts/empty_idx.py"

            def title(self):
                return "Empty Index Script"

            def ui(self, is_img2img):
                return [
                    FakeRadio("Nearest", label="Upscaler", choices=[], type="index"),
                    FakeCheckboxGroup(["Nearest"], label="Passes", choices=[], type="index"),
                ]

        empty_script = EmptyIndexChoicesScript()
        self.modules.scripts.scripts_txt2img = FakeScriptRunner(
            [], [empty_script], is_img2img=False, layout="a1111"
        )
        idx, scr, meta = self.script_hack.get_script_info("Empty Index Script", False)

        # Passing explicit None for empty-choices combo with default_available=False must fail (not pass None)
        with self.assertRaisesRegex(ValueError, "Nearest"):
            self.script_hack.process_script_args(idx, scr, meta, [None, []], is_img2img=False)

        # Empty-choices multiselect with non-int default ("Nearest") must be flagged default_available=False
        self.assertEqual(meta[1]["val"], [])
        self.assertFalse(meta[1].get("default_available", True))
        self.assertEqual(meta[1].get("unavailable_default"), ["Nearest"])

        # Omitted trailing choice arg on api_info_only runner converts string default ("Lanczos") to int index 1
        sd_upscale = SDUpscaleSDNextFixture(lambda: self.modules.shared.sd_upscalers, default_upscaler="Lanczos")
        self.modules.scripts.scripts_img2img = FakeScriptRunner(
            [], [sd_upscale], is_img2img=True, layout="api_info_only"
        )
        sd_idx, sd_scr, sd_meta = self.script_hack.get_script_info("SD upscale", True)
        full_args = self.script_hack.process_script_args(
            sd_idx, sd_scr, sd_meta, ["", 64], is_img2img=True
        )
        self.assertEqual(full_args[sd_scr.args_from + 2], 1)


if __name__ == "__main__":
    unittest.main()
