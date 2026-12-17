"""Headless PyQt5 + loopback HTTP tests for stale persisted Krita QSettings (#11 part 2).

Uses throwaway synthetic INI files under tmp_path and a loopback stub backend
on 127.0.0.1:0. Never touches real user QSettings, Krita, or any WebUI/model.
"""

from __future__ import annotations

import copy
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from krita_diff.client import Client
from krita_diff.config import Config
from krita_diff.defaults import DEFAULTS, EXT_CFG_NAME, ROUTE_PREFIX
from krita_diff.pages.extension import ExtSectionLayout, ExtWidget
from krita_diff.script import script as stub_script
from krita_diff.utils import get_ext_args, get_ext_key


def _make_backend_config(sample_path: str, **overrides):
    base = {
        "sample_path": sample_path,
        "save_samples": False,
        "upscalers": ["None", "Lanczos", "ESRGAN_4x"],
        "samplers": ["Euler a", "DPM++ 2M", "DPM++ SDE"],
        "samplers_img2img": ["Euler a", "DPM++ 2M", "DPM++ SDE"],
        "scripts_txt2img": {
            "None": [],
            "Demo Script": [
                {
                    "type": "combo",
                    "label": "Mode",
                    "val": "Fast",
                    "is_index": False,
                    "opts": ["Fast", "Balanced", "Quality", "Fast"],
                },
                {
                    "type": "range",
                    "label": "Strength",
                    "val": 50,
                    "is_index": False,
                    "min": 0,
                    "max": 100,
                    "step": 0.1,
                },
                {
                    "type": "combo",
                    "label": "Optional Tag",
                    "val": None,
                    "is_index": False,
                    "opts": ["Option A", "Option B"],
                },
            ],
        },
        "scripts_img2img": {
            "None": [],
            "Img Script": [
                {
                    "type": "combo",
                    "label": "Filter",
                    "val": "Alpha",
                    "is_index": False,
                    "opts": [["Alpha", "Beta"], "Gamma", "Alpha"],
                },
                {
                    "type": "range",
                    "label": "Padding",
                    "val": 20,
                    "is_index": False,
                    "min": 10,
                    "max": None,
                    "step": None,
                },
            ],
        },
        "face_restorers": ["CodeFormer", "GFPGAN"],
        # Place the unique hash-migration target at index 1 (non-zero) so fallback cannot mask it
        "sd_models": [
            "other.safetensors [11111111]",
            "animagine [v3.1].safetensors [deadbeef]",
            "dup.safetensors [aaaa1111]",
            "dup.safetensors [bbbb2222]",
        ],
        "sd_vaes": ["None", "Automatic", "sdxl_vae.safetensors"],
    }
    base.update(overrides)
    return base


class _StubBackendServer:
    def __init__(self, sample_path: str, config_payload=None):
        self.sample_path = sample_path
        self.config_payload = (
            config_payload if config_payload is not None else _make_backend_config(sample_path)
        )
        self.config_status = 200
        self.received_posts = []

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == f"{ROUTE_PREFIX}config":
                    body = json.dumps(outer.config_payload).encode("utf-8")
                    self.send_response(outer.config_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                outer.received_posts.append((self.path, payload))

                if self.path == f"{ROUTE_PREFIX}upscale":
                    resp = {"output": ""}
                else:
                    resp = {"outputs": [], "info": "{}"}
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def isolated_qsettings(_isolate_qsettings_paths):
    """Return the per-test isolated QSettings root and krita/ subdirectory."""
    krita_dir = _isolate_qsettings_paths / "krita"
    krita_dir.mkdir(parents=True, exist_ok=True)
    return _isolate_qsettings_paths, krita_dir


@pytest.fixture
def loopback_server(tmp_path):
    sample_dir = tmp_path / "synthetic-samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    srv = _StubBackendServer(str(sample_dir))
    try:
        yield srv
    finally:
        srv.close()


def _wait_for_requests(client: Client, qapp, timeout_ms: int = 5000):
    tracked = list(client.short_reqs | client.long_reqs)
    try:
        deadline = QtCore.QElapsedTimer()
        deadline.start()
        while (client.short_reqs or client.long_reqs) and deadline.elapsed() < timeout_ms:
            qapp.processEvents()
            QtCore.QThread.msleep(10)
        qapp.processEvents()
        assert not client.short_reqs and not client.long_reqs, "Timed out waiting for AsyncRequest"
    finally:
        for req in tracked:
            thread = getattr(req, "thread", None)
            if thread is not None:
                if thread.isRunning():
                    thread.quit()
                assert thread.wait(timeout_ms), "Timed out joining AsyncRequest QThread"


def _run_get_config(client: Client, qapp, timeout_ms: int = 5000):
    done = []
    errors = []

    def on_updated():
        done.append("updated")

    def on_status(msg):
        if "error" in msg.lower() or "incompatible" in msg.lower():
            errors.append(msg)

    client.config_updated.connect(on_updated)
    client.status.connect(on_status)
    try:
        client.get_config()
        _wait_for_requests(client, qapp, timeout_ms=timeout_ms)
    finally:
        client.config_updated.disconnect(on_updated)
        client.status.disconnect(on_status)
    return done, errors


def _make_cfg(settings_root: Path):
    cfg = Config()
    ext_cfg = Config(name=EXT_CFG_NAME, model=None)
    assert Path(cfg.config.fileName()).resolve().is_relative_to(settings_root.resolve())
    assert Path(ext_cfg.config.fileName()).resolve().is_relative_to(settings_root.resolve())
    return cfg, ext_cfg


def test_config_get_handles_corrupt_types_invalid_nonfinite_and_comma_lists(
    qapp, isolated_qsettings
):
    settings_root, krita_dir = isolated_qsettings
    ini_path = krita_dir / "krita_diff_plugin.ini"
    ini_path.write_text(
        "[General]\n"
        "txt2img_steps=not_an_int\n"
        "txt2img_cfg_scale=not_a_float\n"
        "img2img_cfg_scale=nan\n"
        "inpaint_cfg_scale=inf\n"
        "sd_base_size=@Invalid()\n"
        "disable_sddebz_highres=not_a_bool\n"
        "txt2img_prompt=dog, cat\n"
        "img2img_prompt=keep my img2img prompt\n"
        "sd_tiling=yes_a, yes_b\n"
        "legacy_unknown_key=preserve_me\n",
        encoding="utf-8",
    )

    cfg, _ = _make_cfg(settings_root)

    # Corrupt / non-finite scalar values fall back cleanly to DEFAULTS without crashing or deadlocking
    assert cfg("txt2img_steps", int) == DEFAULTS.txt2img_steps
    assert cfg("txt2img_cfg_scale", float) == DEFAULTS.txt2img_cfg_scale
    assert cfg("img2img_cfg_scale", float) == DEFAULTS.img2img_cfg_scale
    assert cfg("inpaint_cfg_scale", float) == DEFAULTS.inpaint_cfg_scale
    assert cfg("sd_base_size", int) == DEFAULTS.sd_base_size
    assert cfg("disable_sddebz_highres", bool) == DEFAULTS.disable_sddebz_highres
    assert cfg("sd_tiling", bool) == DEFAULTS.sd_tiling

    # Unquoted comma-separated string is coerced back to str rather than returning list
    prompt_val = cfg("txt2img_prompt", str)
    assert isinstance(prompt_val, str)
    assert "dog" in prompt_val and "cat" in prompt_val

    # Unrelated valid keys are preserved untouched
    assert cfg("img2img_prompt", str) == "keep my img2img prompt"
    assert cfg.config.value("legacy_unknown_key") == "preserve_me"

    # Legitimate empty QStringList (@Invalid()) remains []
    cfg.set("upscaler_list", [])
    assert cfg("upscaler_list", "QStringList") == []

    # Missing key for a known DEFAULTS field falls back without AssertionError
    cfg.config.remove("txt2img_steps")
    assert cfg("txt2img_steps", int) == DEFAULTS.txt2img_steps

    # type(None) does not raise in PyQt5 even when stored value is non-None
    cfg.set("txt2img_seed", "42")
    assert cfg("txt2img_seed", type(None)) == "42"
    assert cfg.contains("txt2img_seed")


def test_get_config_reconciles_stale_selections_preserves_user_data_and_is_idempotent(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, krita_dir = isolated_qsettings
    ini_path = krita_dir / "krita_diff_plugin.ini"
    ini_path.write_text(
        "[General]\n"
        f"base_url={loopback_server.base_url}\n"
        "txt2img_prompt=masterpiece portrait\n"
        "txt2img_negative_prompt=blurry\n"
        "txt2img_steps=33\n"
        "txt2img_seed=not_a_number\n"
        "txt2img_sampler=DPM++ 2M Karras\n"
        "img2img_sampler=PLMS\n"
        "inpaint_sampler=LMS\n"
        "txt2img_script=Removed Script\n"
        "img2img_script=Removed Img Script\n"
        "inpaint_script=Removed Inpaint Script\n"
        "upscaler_name=Removed Upscaler\n"
        "upscale_upscaler_name=Removed Upscaler\n"
        "face_restorer_model=Removed Restorer\n"
        "sd_model=animagine [v3.1].safetensors [cafe0000]\n"
        "sd_vae=deleted_vae.pt\n"
        "inpaint_fill=obsolete_fill\n"
        "inpaint_fill_list=bad1, bad2\n"
        "legacy_custom_key=keep_me\n",
        encoding="utf-8",
    )

    cfg, ext_cfg = _make_cfg(settings_root)
    client = Client(cfg, ext_cfg)

    done, errors = _run_get_config(client, qapp)
    assert done == ["updated"]
    assert errors == []

    # Stale selections reconciled cleanly (including non-zero index unique hex hash match!)
    assert cfg("txt2img_sampler", str) == "DPM++ 2M"
    assert cfg("img2img_sampler", str) == "Euler a"
    assert cfg("inpaint_sampler", str) == "Euler a"
    assert cfg("txt2img_script", str) == "None"
    assert cfg("img2img_script", str) == "None"
    assert cfg("inpaint_script", str) == "None"
    assert cfg("upscaler_name", str) == "None"
    assert cfg("upscale_upscaler_name", str) == "None"
    assert cfg("face_restorer_model", str) == "None"
    assert cfg("sd_model", str) == "animagine [v3.1].safetensors [deadbeef]"
    assert cfg("sd_vae", str) == "Automatic"
    assert cfg("inpaint_fill_list", "QStringList") == list(DEFAULTS.inpaint_fill_list)
    assert cfg("inpaint_fill", str) == DEFAULTS.inpaint_fill
    assert cfg("sd_vae_list", "QStringList") == ["Automatic", "None", "sdxl_vae.safetensors"]

    # Unrelated user values and legacy keys are completely preserved
    assert cfg("txt2img_prompt", str) == "masterpiece portrait"
    assert cfg("txt2img_negative_prompt", str) == "blurry"
    assert cfg("txt2img_steps", int) == 33
    assert cfg("base_url", str) == loopback_server.base_url
    assert cfg.config.value("legacy_custom_key") == "keep_me"

    # Snapshot all keys and verify a second sync is 100% idempotent (even after restart)
    cfg.config.sync()
    ext_cfg.config.sync()
    snapshot_main = {k: cfg.config.value(k) for k in cfg.config.allKeys()}
    snapshot_ext = {k: ext_cfg.config.value(k) for k in ext_cfg.config.allKeys()}

    cfg2, ext_cfg2 = _make_cfg(settings_root)
    client2 = Client(cfg2, ext_cfg2)
    done2, errors2 = _run_get_config(client2, qapp)
    assert done2 == ["updated"]
    assert errors2 == []
    assert {k: cfg2.config.value(k) for k in cfg2.config.allKeys()} == snapshot_main
    assert {k: ext_cfg2.config.value(k) for k in ext_cfg2.config.allKeys()} == snapshot_ext

    # End-to-end loopback POST requests serialize cleanly with reconciled values & bad seed -> -1
    results = []
    client2.post_txt2img(lambda r: results.append(("t2i", r)), 64, 64, False)
    _wait_for_requests(client2, qapp)

    img = QtGui.QImage(16, 16, QtGui.QImage.Format_RGBA8888)
    img.fill(QtGui.QColor(255, 255, 255, 255))
    client2.post_inpaint(lambda r: results.append(("inp", r)), img, img, False)
    _wait_for_requests(client2, qapp)

    client2.post_upscale(lambda r: results.append(("up", r)), img)
    _wait_for_requests(client2, qapp)

    assert len(results) == 3
    posts = {path: body for path, body in loopback_server.received_posts}
    t2i_body = posts[f"{ROUTE_PREFIX}txt2img"]
    assert t2i_body["sampler_name"] == "DPM++ 2M"
    assert t2i_body["script"] == "None"
    assert t2i_body["seed"] == -1
    assert t2i_body["sd_model"] == "animagine [v3.1].safetensors [deadbeef]"
    assert t2i_body["prompt"] == "masterpiece portrait"

    inp_body = posts[f"{ROUTE_PREFIX}img2img"]
    assert inp_body["inpainting_fill"] == DEFAULTS.inpaint_fill_list.index(DEFAULTS.inpaint_fill)
    assert inp_body["sampler_name"] == "Euler a"

    up_body = posts[f"{ROUTE_PREFIX}upscale"]
    assert up_body["upscaler_name"] == "None"


def test_ambiguous_hash_restore_defaults_and_steady_poll_typing_preservation(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)
    # Valid hex suffix [cccc3333] matches two candidates ([aaaa1111] and [bbbb2222]) -> ambiguous fallback
    cfg.set("sd_model", "dup.safetensors [cccc3333]")

    client = Client(cfg, ext_cfg)
    _run_get_config(client, qapp)
    assert cfg("sd_model", str) == "other.safetensors [11111111]"

    # Steady-state 3-second poll with unchanged backend lists must NOT clobber active combobox typing
    cfg.set("sd_model", "partial_user_typing")
    _run_get_config(client, qapp)
    assert cfg("sd_model", str) == "partial_user_typing"

    # Running Restore Defaults while connected resets lists to [ERROR_MSG] and selections to DEFAULTS;
    # the next get_config() must reconcile them against the live backend lists!
    cfg.restore_defaults(overwrite=True)
    cfg.set("base_url", loopback_server.base_url)
    assert cfg("sd_model", str) == DEFAULTS.sd_model
    assert cfg("inpaint_sampler", str) == DEFAULTS.inpaint_sampler
    assert client.is_connected is True
    _run_get_config(client, qapp)
    assert cfg("sd_model", str) == "other.safetensors [11111111]"
    assert cfg("inpaint_sampler", str) == "Euler a"

    # When backend model list actually changes, stale selection IS reconciled
    cfg.set("sd_model", "removed_mid_session.safetensors [00001111]")
    loopback_server.config_payload = _make_backend_config(
        loopback_server.sample_path,
        sd_models=["brand_new.safetensors [99999999]"],
    )
    _run_get_config(client, qapp)
    assert cfg("sd_model", str) == "brand_new.safetensors [99999999]"


def test_offline_or_invalid_backend_response_never_clobbers_persisted_settings(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)
    cfg.set("sd_model", "my_saved_model.safetensors [12345678]")
    cfg.set("txt2img_sampler", "DPM++ 2M")

    loopback_server.config_payload = _make_backend_config(
        loopback_server.sample_path, sd_models=[]
    )
    client = Client(cfg, ext_cfg)
    done, errors = _run_get_config(client, qapp)
    assert done == []
    assert errors
    assert cfg("sd_model", str) == "my_saved_model.safetensors [12345678]"
    assert cfg("txt2img_sampler", str) == "DPM++ 2M"


def test_ext_cfg_recovery_on_same_meta_connect_invalid_slots_focus_and_offline_null_opts(
    qapp, isolated_qsettings, loopback_server, monkeypatch
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)

    # Pre-seed an older unordered ext_cfg (as written by the old list(set(...)) code)
    old_meta = [
        {
            "type": "combo",
            "label": "Mode",
            "val": "Fast",
            "is_index": False,
            "opts": ["Quality", "Fast", "Balanced"],
        },
        {
            "type": "range",
            "label": "Strength",
            "val": 50,
            "is_index": False,
            "min": 0,
            "max": 100,
            "step": 0.1,
        },
        {
            "type": "combo",
            "label": "Optional Tag",
            "val": None,
            "is_index": False,
            "opts": ["Option A", "Option B"],
        },
    ]
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script"), json.dumps(old_meta))
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 0), "Quality")
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 1), 50.5)
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 2), "Option A")

    client = Client(cfg, ext_cfg)
    _run_get_config(client, qapp)

    # Order-preserving dedup normalized metadata, AND valid user args were preserved!
    assert get_ext_args(ext_cfg, "scripts_txt2img", "Demo Script") == ["Quality", 50.5, "Option A"]

    # Img2Img and Inpaint script metadata were NOT double-mutated via dict aliasing
    img_meta = json.loads(ext_cfg(get_ext_key("scripts_img2img", "Img Script")))
    inp_meta = json.loads(ext_cfg(get_ext_key("scripts_inpaint", "Img Script")))
    assert img_meta[0]["opts"] == ["Alpha", "Beta", "Gamma"]
    assert inp_meta[0]["opts"] == ["Alpha", "Beta", "Gamma"]

    # Corrupt ext_cfg values with UNCHANGED metadata: get_ext_args falls back safely
    # (including @Invalid() on non-None combo default and deleted combo choice),
    # AND reconnecting (new Client, was_connected=False) repairs them even when new_val == old_val!
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 0), None)  # @Invalid()
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 1), "corrupt_float")
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 2), "DeletedChoice")
    assert get_ext_args(ext_cfg, "scripts_txt2img", "Demo Script") == ["Fast", 50.0, None]

    reconnected_client = Client(cfg, ext_cfg)
    _run_get_config(reconnected_client, qapp)
    assert ext_cfg(get_ext_key("scripts_txt2img", "Demo Script", 0), str) == "Fast"
    assert ext_cfg(get_ext_key("scripts_txt2img", "Demo Script", 1), float) == 50.0
    assert ext_cfg(get_ext_key("scripts_txt2img", "Demo Script", 2), None) is None

    # Update metadata: Mode removes "Quality" while Strength=50.5 and Optional Tag="Option A" stay valid
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 0), "Quality")
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 1), 50.5)
    ext_cfg.set(get_ext_key("scripts_txt2img", "Demo Script", 2), "Option A")
    updated = copy.deepcopy(_make_backend_config(loopback_server.sample_path))
    updated["scripts_txt2img"]["Demo Script"][0]["opts"] = ["Fast", "Balanced"]
    loopback_server.config_payload = updated
    _run_get_config(reconnected_client, qapp)
    assert get_ext_args(ext_cfg, "scripts_txt2img", "Demo Script") == ["Fast", 50.5, "Option A"]

    # Offline startup with stale "opts": null and nested opts in ext_cfg must not crash ExtWidget
    stale_offline_meta = [
        {"type": "combo", "label": "NullOpts", "val": "", "is_index": False, "opts": None},
        {"type": "multiselect", "label": "NullMulti", "val": [], "is_index": False, "opts": None},
        {"type": "multiselect", "label": "NestedMulti", "val": [], "is_index": False, "opts": [["A", "B"], "C"]},
    ]
    ext_cfg.set(get_ext_key("scripts_txt2img", "StaleOffline"), json.dumps(stale_offline_meta))
    stale_widget = ExtWidget(ext_cfg, "scripts_txt2img", "StaleOffline")
    try:
        stale_widget.cfg_init()
        assert len(stale_widget.widgets) == 3
    finally:
        stale_widget.deleteLater()
        qapp.processEvents()

    # Exercise headless ExtSectionLayout + ExtWidget: None slider bounds, focus preservation on poll,
    # and live metadata rebuild with QMultiCheckBoxLayout
    monkeypatch.setattr(stub_script, "cfg", cfg, raising=False)
    monkeypatch.setattr(stub_script, "ext_cfg", ext_cfg, raising=False)
    cfg.set("img2img_script", "Img Script")

    host = QtWidgets.QWidget()
    try:
        layout = ExtSectionLayout("img2img")
        host.setLayout(layout)
        layout.cfg_init()
        layout.cfg_connect()
        host.show()
        qapp.processEvents()

        img_widget = layout.ext_widgets["Img Script"]
        assert img_widget.isVisibleTo(host)
        spin_layout = img_widget.widgets[1]
        assert spin_layout.qspin.value() == 20

        # Steady-state cfg_init poll must NOT drop focus from a focused child widget in active panel
        spin_layout.qspin.setFocus()
        qapp.processEvents()
        assert spin_layout.qspin.hasFocus()
        layout.cfg_init()
        qapp.processEvents()
        assert spin_layout.qspin.hasFocus()

        # Corrupt ext_cfg on startup does not crash ExtWidget.cfg_init()
        ext_cfg.set(get_ext_key("scripts_img2img", "Img Script", 1), "not_a_number")
        img_widget.cfg_init()

        # Updating Img Script metadata (same script name) rebuilds widgets, keeps active panel
        # visible, and preserves QMultiCheckBoxLayout values without corruption
        updated2 = copy.deepcopy(loopback_server.config_payload)
        updated2["scripts_img2img"]["Img Script"].extend(
            [
                {"type": "checkbox", "label": "Extra Toggle", "val": True, "is_index": False},
                {
                    "type": "multiselect",
                    "label": "Flags",
                    "val": ["FlagA", "FlagB"],
                    "is_index": False,
                    "opts": ["FlagA", "FlagB", "FlagC"],
                },
            ]
        )
        loopback_server.config_payload = updated2
        _run_get_config(reconnected_client, qapp)
        layout.cfg_init()

        rebuilt = layout.ext_widgets["Img Script"]
        assert rebuilt is not img_widget
        assert len(rebuilt.widgets) == 4
        assert rebuilt.isVisibleTo(host)
        assert ext_cfg(get_ext_key("scripts_img2img", "Img Script", 3), "QStringList") == [
            "FlagA",
            "FlagB",
        ]
    finally:
        host.deleteLater()
        qapp.processEvents()
