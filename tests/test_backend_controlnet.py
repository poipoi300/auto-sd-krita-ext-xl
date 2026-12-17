"""ControlNet integration with a synthetic WebUI runner and PNGs."""

import base64
import importlib
import io
import json
import struct
import sys
import types
import unittest
from unittest.mock import patch
from zlib import crc32

from PIL import Image

from tests import test_backend_issue11 as fixtures


MODEL = "synthetic-line [12345678]"
MODULE = "lineart"


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class ControlNetScript(fixtures.FakeScript):
    alwayson = True
    filename = "/synthetic/webui/extensions/controlnet/scripts/controlnet.py"

    def __init__(self):
        self.default = {"enabled": False}
        self.calls = []

    def title(self):
        return "ControlNet"

    def ui(self, is_img2img):
        return [fixtures.FakeComponent(self.default), fixtures.FakeComponent(self.default)]

    def setup(self, p, *units):
        self.calls.append((p, units))


class BackendControlNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
        except ImportError:
            raise unittest.SkipTest("FastAPI and httpx are required for HTTP contract tests")

        snapshot = patch.dict(sys.modules)
        snapshot.start()
        cls.addClassCleanup(snapshot.stop)
        cls.modules = fixtures._install_minimal_runtime_stubs()
        for name in list(sys.modules):
            if name == "backend" or name.startswith("backend."):
                del sys.modules[name]
        cls.backend = importlib.import_module("backend.app")
        from backend import middleware

        app = FastAPI()
        app.include_router(cls.backend.router)
        app.add_middleware(middleware.XorBodyMiddleware)
        key_patch = patch.object(middleware, "get_encrypt_key", return_value=b"synthetic-key")
        key_patch.start()
        cls.addClassCleanup(key_patch.stop)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        self.opts = self.start_patch(patch.object(self.backend, "load_config"))
        from backend.config import MainConfig

        self.opts.return_value = MainConfig()
        self.prepare = self.start_patch(patch.object(self.backend, "prepare_backend"))
        self.modules.shared.opts = fixtures._default_shared_opts()
        self.backend.opts = self.modules.shared.opts
        self.modules.processing.StableDiffusionProcessingTxt2Img = fixtures.A1111ProcessingTxt2Img
        self.modules.processing.StableDiffusionProcessingImg2Img = fixtures.A1111ProcessingImg2Img
        self.modules.processing.process_images = self.process_images
        self.txt_cn = ControlNetScript()
        self.img_cn = ControlNetScript()
        self.selectable = fixtures.SelectableDemoScriptFixture()
        self.txt_runner = fixtures.FakeScriptRunner([self.txt_cn], [])
        self.img_runner = fixtures.FakeScriptRunner(
            [fixtures.ScriptSeedFixture(), self.img_cn, fixtures.ScriptSamplerFixture()],
            [self.selectable], is_img2img=True,
        )
        self.modules.scripts.scripts_txt2img = self.txt_runner
        self.modules.scripts.scripts_img2img = self.img_runner
        self.api = types.ModuleType("internal_controlnet.external_code")
        self.api.__file__ = "/synthetic/webui/extensions/controlnet/internal_controlnet/external_code.py"
        self.api.get_api_version = lambda: 3
        self.api.ControlNetUnit = types.SimpleNamespace(__fields__={"save_detected_map": object()})
        self.api.get_models = lambda update=False: ["None", MODEL]
        self.api.get_modules = lambda: ["none", MODULE]
        self.api.find_cn_script = lambda runner: next(
            (script for script in runner.alwayson_scripts if script.title().lower() == "controlnet"),
            None,
        )
        self.start_patch(patch.dict(sys.modules, {self.api.__name__: self.api}))
        self.control_image = encode_png(Image.new("RGB", (64, 64), (30, 188, 72)))
        self.source_image = encode_png(Image.new("RGB", (64, 64), (192, 50, 89)))
        self.unit = {"enabled": True, "model": MODEL, "module": MODULE, "weight": 0.65}

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def process_images(self, p):
        result = fixtures.FakeProcessed(p.width, p.height)
        script = self.img_cn if p.scripts is self.img_runner else self.txt_cn
        if any(unit["enabled"] and unit.get("save_detected_map", True)
               for unit in p.script_args[script.args_from:script.args_to]):
            result.images.append(Image.new("L", (p.width, p.height), 127))
        return result

    def test_config_and_txt2img_wire_contract(self):
        config = self.client.get("/config")
        self.assertEqual(config.status_code, 200)
        self.assertEqual(config.json()["controlnet"], {
            "models": [MODEL], "modules": ["none", MODULE],
            "modes": ["txt2img", "img2img", "inpaint"],
        })
        payload = {"orig_width": 64, "orig_height": 64,
                   "controlnet": {**self.unit, "image": self.control_image}}
        from backend.utils import bytewise_xor

        key = b"synthetic-key"
        with self.assertLogs(self.backend.log.name, "INFO") as logs:
            response = self.client.post(
                "/txt2img", content=bytewise_xor(json.dumps(payload).encode(), key),
                headers={"Content-Type": "application/json", "X-Encrypted-Body": "XOR"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Encrypted-Body"], "XOR")
        self.assertEqual(len(json.loads(bytewise_xor(response.content, key))["outputs"]), 1)
        self.assertNotIn(self.control_image, "\n".join(logs.output))
        _, units = self.txt_cn.calls[-1]
        self.assertEqual(units[0], {
            **self.unit, "image": f"data:image/png;base64,{self.control_image}",
            "save_detected_map": False,
        })
        self.assertEqual(units[1], {"enabled": False})
        self.assertEqual(self.txt_cn.default, {"enabled": False})

    def test_img2img_and_inpaint_use_existing_source_mask_and_typed_script(self):
        source_and_script = {
            "src_img": self.source_image, "script": self.selectable.title(),
            "script_args": ["Lanczos", 48, False], "disable_sddebz_highres": True,
        }
        response = self.client.post("/img2img", json=source_and_script)
        self.assertEqual(response.status_code, 200)
        baseline, defaults = self.img_cn.calls[-1]
        start, end = self.img_cn.args_from, self.img_cn.args_to

        mask = Image.new("RGBA", (64, 64), (1, 2, 3, 0))
        mask.putpixel((2, 2), (1, 2, 3, 223))
        scenarios = [
            ({}, None),
            ({"mask_img": encode_png(mask), "is_inpaint": True}, None),
            ({"mask_img": encode_png(mask), "is_inpaint": True, "invert_mask": True}, self.control_image),
        ]
        for extra_args, control_image in scenarios:
            unit = dict(self.unit, image=control_image)
            with self.subTest(inpaint=extra_args.get("is_inpaint"), override=control_image is not None):
                response = self.client.post("/img2img", json={
                    **source_and_script, **extra_args, "controlnet": unit,
                })
                self.assertEqual(response.status_code, 200)
                p, units = self.img_cn.calls[-1]
                self.assertEqual(p.script_args[:start], baseline.script_args[:start])
                self.assertEqual(p.script_args[end:], baseline.script_args[end:])
                self.assertEqual(self.selectable.run_calls[-1], (1, 48, False))
                self.assertEqual(p.init_images[0].getpixel((0, 0)), (192, 50, 89))
                self.assertEqual(units[0].get("image"), f"data:image/png;base64,{control_image}" if control_image else None)
                self.assertEqual(units[1], {"enabled": False})
                output, = response.json()["outputs"]
                image = self.backend.b64_to_img(output)
                self.assertEqual(image.getpixel((0, 0))[:3], (128, 64, 32))
                if extra_args.get("is_inpaint"):
                    self.assertEqual(p.mask.getpixel((2, 2)), 223)
                    self.assertEqual(image.getpixel((2, 2))[3], 32 if extra_args.get("invert_mask") else 223)

        off = {"enabled": False, "image": "unused", "model": "stale"}
        response = self.client.post("/img2img", json={**source_and_script, "controlnet": off})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.img_cn.calls[-1][1], defaults)
        self.assertEqual(self.img_cn.default, {"enabled": False})

    def test_reject_enabled_invalid_request_before_backend_preparation(self):
        raw = base64.b64decode(self.control_image)
        start = raw.index(b"IDAT") - 4
        size = int.from_bytes(raw[start:start + 4], "big")
        pixels = raw[start + 8:start + 8 + size]

        def chunk(tag, data):
            contents = tag + data
            return len(data).to_bytes(4, "big") + contents + crc32(contents).to_bytes(4, "big")

        # The header opens successfully. The invalid chunk fails during pixel decoding.
        invalid_chunk = chunk(bytes(range(4)), b"")
        corrupt_png = raw[:start] + chunk(b"IDAT", pixels[:5]) + invalid_chunk + chunk(b"IDAT", pixels[5:]) + raw[start + size + 12:]
        truncated = base64.b64encode(base64.b64decode(self.control_image)[:65]).decode("ascii")
        invalid_units = (
            ({"model": "stale model"}, 400, "model"),
            ({"module": "stale preprocessor"}, 400, "preprocessor"),
            ({"weight": -0.1}, 400, "weight"),
            ({"weight": "1"}, 422, "weight"),
            ({"weight": True}, 422, "weight"),
            ({"image": None}, 400, "image"),
            ({"image": "http://invalid.test/image.png"}, 400, "PNG"),
            ({"image": truncated}, 400, "PNG"),
            ({"image": base64.b64encode(corrupt_png).decode("ascii")}, 400, "PNG"),
        )
        for override, code, detail in invalid_units:
            with self.subTest(override=next(iter(override)), detail=detail):
                response = self.client.post("/txt2img", json={
                    "orig_width": 64, "orig_height": 64,
                    "controlnet": {**self.unit, "image": self.control_image, **override},
                })
                self.assertEqual(response.status_code, code)
                self.assertIn(detail, str(response.json()["detail"]))
                self.prepare.assert_not_called()
        self.assertEqual(self.txt_cn.calls, [])

    def test_unavailable_or_empty_provider_preserves_ordinary_requests(self):
        self.api.get_models = lambda update=False: ["None"]
        self.assertIsNone(self.client.get("/config").json()["controlnet"])
        self.api.get_models = lambda update=False: [MODEL]
        self.api.__file__ = "/synthetic/other/internal_controlnet/external_code.py"
        self.assertIsNone(self.client.get("/config").json()["controlnet"])

        self.prepare.reset_mock()
        payload = {"orig_width": 64, "orig_height": 64}
        response = self.client.post("/txt2img", json={**payload, "controlnet": self.unit})
        self.assertEqual(response.status_code, 400)
        self.prepare.assert_not_called()
        for legacy in (payload, {**payload, "controlnet": {"enabled": False}}):
            response = self.client.post("/txt2img", json=legacy)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(self.txt_cn.calls[-1][1], ({"enabled": False}, {"enabled": False}))

    def test_discovery_uses_each_runners_registered_slot(self):
        self.img_cn.args_from = 0
        self.assertEqual(self.client.get("/config").json()["controlnet"]["modes"], ["txt2img"])
        self.api.ControlNetUnit.__fields__ = {}
        self.assertIsNone(self.client.get("/config").json()["controlnet"])

    def test_duplicate_title_does_not_advertise_an_unused_slot(self):
        shadow = ControlNetScript()
        shadow.filename = "/synthetic/webui/extensions/other/scripts/controlnet.py"
        self.modules.scripts.scripts_txt2img = fixtures.FakeScriptRunner([shadow, self.txt_cn], [])
        response = self.client.get("/config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["controlnet"]["modes"], ["img2img", "inpaint"])

    def test_palette_colors_are_preserved_for_the_provider(self):
        palette = Image.new("P", (2, 1))
        palette.putpalette([255, 0, 0, 0, 128, 0])
        palette.putdata([0, 1])
        palette.info["transparency"] = 1
        response = self.client.post("/txt2img", json={
            "orig_width": 64, "orig_height": 64,
            "controlnet": {**self.unit, "module": "none", "image": encode_png(palette)},
        })
        self.assertEqual(response.status_code, 200)
        _, units = self.txt_cn.calls[-1]
        raw_png = units[0]["image"].split(",", 1)[1]
        image = self.backend.b64_to_img(raw_png)
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 255))
        self.assertEqual(image.getpixel((1, 0)), (0, 128, 0, 0))

    def test_mask_aware_preprocessor_uses_inpaint_source(self):
        self.api.get_modules = lambda: ["none", "inpaint_only"]
        mask = Image.new("RGBA", (64, 64), (255, 255, 255, 127))
        generation = {"src_img": self.source_image, "mask_img": encode_png(mask), "is_inpaint": True}
        unit = {**self.unit, "module": "inpaint_only"}
        response = self.client.post("/img2img", json={
            **generation, "controlnet": {**unit, "image": self.control_image},
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("generation source", response.json()["detail"])
        self.prepare.assert_not_called()

        response = self.client.post("/img2img", json={**generation, "controlnet": unit})
        self.assertEqual(response.status_code, 200)
        p, units = self.img_cn.calls[-1]
        self.assertNotIn("image", units[0])
        self.assertEqual(p.mask.getpixel((0, 0)), 127)

    def test_16bit_control_image_preserves_intermediate_tones(self):
        samples = Image.frombytes("I;16", (5, 1), struct.pack("<5H", 0, 256, 16384, 32768, 65535))
        samples.info["transparency"] = 16384
        response = self.client.post("/txt2img", json={
            "orig_width": 64, "orig_height": 64,
            "controlnet": {**self.unit, "image": encode_png(samples)},
        })
        self.assertEqual(response.status_code, 200)
        _, units = self.txt_cn.calls[-1]
        image = self.backend.b64_to_img(units[0]["image"].split(",", 1)[1])
        self.assertEqual([image.getpixel((x, 0)) for x in range(5)], [
            (0, 0, 0, 255), (1, 1, 1, 255), (64, 64, 64, 0),
            (128, 128, 128, 255), (255, 255, 255, 255),
        ])
