"""Headless PyQt5 + loopback HTTP reproduction & regression tests for issue #3.

Uses throwaway synthetic INI files under tmp_path and a loopback stub backend
on 127.0.0.1:0. Never touches real user QSettings, Krita, or any WebUI/model.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from krita_diff.client import Client
from krita_diff.config import Config
from krita_diff.defaults import EXT_CFG_NAME, ROUTE_PREFIX, STATE_DONE, STATE_READY
from krita_diff.pages.extension import ExtSectionLayout, ExtWidget
from krita_diff.script import script as stub_script
from krita_diff.utils import (
    bytewise_xor,
    get_ext_args,
    get_ext_key,
    normalize_range_meta,
    validate_ext_args,
)
from krita_diff.widgets.combo_box import QComboBoxLayout
from krita_diff.widgets.status_bar import StatusBar


def _make_issue3_backend_config(sample_path: str, **overrides):
    base = {
        "sample_path": sample_path,
        "save_samples": False,
        "upscalers": ["None", "Lanczos", "ESRGAN_4x"],
        "samplers": ["Euler a", "DPM++ 2M"],
        "samplers_img2img": ["Euler a", "DPM++ 2M"],
        "scripts_txt2img": {
            "None": [],
            "Unbounded Number Script": [
                {
                    "type": "range",
                    "component": "Number",
                    "value_type": "int",
                    "label": "Iterations",
                    "val": 0,
                    "is_index": False,
                    "min": None,
                    "max": None,
                    "step": 1,
                },
                {
                    "type": "combo",
                    "component": "Dropdown",
                    "label": "Custom Tag",
                    "val": "alpha",
                    "is_index": False,
                    "opts": ["alpha", "beta"],
                    "allow_custom_value": True,
                },
            ],
            "Broken Script": [
                {
                    "type": "None",
                    "label": "Broken Script",
                    "val": None,
                    "is_index": False,
                    "supported": False,
                    "unavailable_script": True,
                    "reason": "Script 'Broken Script' failed to load UI: boom",
                }
            ],
            "Unsupported Control Script": [
                {
                    "type": "checkbox",
                    "label": "Enable",
                    "val": True,
                    "is_index": False,
                },
                {
                    "type": "None",
                    "component": "File",
                    "label": "Prompt File",
                    "val": None,
                    "is_index": False,
                    "supported": False,
                    "use_backend_default": True,
                    "reason": "Unsupported Gradio input 'File' for 'Prompt File'",
                },
            ],
        },
        "scripts_img2img": {
            "None": [],
            "SD upscale": [
                {
                    "type": "None",
                    "component": "HTML",
                    "label": "",
                    "val": "",
                    "is_index": False,
                    "use_backend_default": True,
                },
                {
                    "type": "range",
                    "component": "Slider",
                    "value_type": "int",
                    "label": "Tile overlap",
                    "val": 64,
                    "is_index": False,
                    "min": 0,
                    "max": 256,
                    "step": 16,
                },
                {
                    "type": "combo",
                    "component": "Radio",
                    "label": "Upscaler",
                    "val": None,
                    "is_index": True,
                    "opts": ["None", "Lanczos", "ESRGAN_4x"],
                    "default_available": False,
                    "unavailable_default": "Nearest",
                    "reason": "Default choice 'Nearest' for 'Upscaler' is not available on this backend",
                },
                {
                    "type": "range",
                    "component": "Slider",
                    "value_type": "float",
                    "label": "Scale Factor",
                    "val": 1.0,
                    "is_index": False,
                    "min": 1.0,
                    "max": 4.0,
                    "step": 0.05,
                },
            ],
        },
        "face_restorers": ["CodeFormer", "None"],
        "sd_models": ["model_a.safetensors [11111111]"],
        "sd_vaes": ["None", "Automatic"],
    }
    base.update(overrides)
    return base


class _Issue3LoopbackServer:
    def __init__(self, sample_path: str, config_payload=None):
        self.sample_path = sample_path
        self.config_payload = (
            config_payload
            if config_payload is not None
            else _make_issue3_backend_config(sample_path)
        )
        self.config_status = 200
        self.config_requests = 0
        self.post_status = 200
        self.post_response = {"outputs": [], "info": "{}"}
        self.post_raw_body = None
        self.encrypt_key: bytes | None = None
        self.received_posts = []

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send(self, status: int, body: bytes, content_type="application/json"):
                headers = {}
                if outer.encrypt_key is not None and self.headers.get("X-Encrypted-Body") == "XOR":
                    body = bytewise_xor(body, outer.encrypt_key)
                    headers["X-Encrypted-Body"] = "XOR"
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == f"{ROUTE_PREFIX}config":
                    outer.config_requests += 1
                    body = json.dumps(outer.config_payload).encode("utf-8")
                    self._send(outer.config_status, body)
                    return
                if self.path == "/sdapi/v1/progress":
                    body = json.dumps(
                        {"state": {"sampling_step": 0, "sampling_steps": 0}}
                    ).encode("utf-8")
                    self._send(200, body)
                    return
                self._send(404, b'{"detail":"Not Found"}')

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                if outer.encrypt_key is not None and self.headers.get("X-Encrypted-Body") == "XOR":
                    raw = bytewise_xor(raw, outer.encrypt_key)
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                outer.received_posts.append((self.path, payload))

                if outer.post_raw_body is not None:
                    self._send(outer.post_status, outer.post_raw_body, content_type="text/plain")
                    return
                body = json.dumps(outer.post_response).encode("utf-8")
                self._send(outer.post_status, body)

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
    krita_dir = _isolate_qsettings_paths / "krita"
    krita_dir.mkdir(parents=True, exist_ok=True)
    return _isolate_qsettings_paths, krita_dir


@pytest.fixture
def loopback_server(tmp_path):
    sample_dir = tmp_path / "synthetic-samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    srv = _Issue3LoopbackServer(str(sample_dir))
    try:
        yield srv
    finally:
        srv.close()


def _wait_for_requests(client: Client, qapp, timeout_ms: int = 5000):
    seen = set()
    deadline = QtCore.QElapsedTimer()
    deadline.start()
    while (client.short_reqs or client.long_reqs) and deadline.elapsed() < timeout_ms:
        seen.update(client.short_reqs | client.long_reqs)
        qapp.processEvents()
        QtCore.QThread.msleep(10)
    qapp.processEvents()
    seen.update(client.short_reqs | client.long_reqs)
    try:
        assert not client.short_reqs and not client.long_reqs, "Timed out waiting for AsyncRequest"
    finally:
        for req in seen:
            thread = getattr(req, "thread", None)
            if thread is not None:
                if thread.isRunning():
                    thread.quit()
                assert thread.wait(timeout_ms), "Timed out joining AsyncRequest QThread"


def _make_cfg(settings_root: Path):
    cfg = Config()
    ext_cfg = Config(name=EXT_CFG_NAME, model=None)
    assert Path(cfg.config.fileName()).resolve().is_relative_to(settings_root.resolve())
    assert Path(ext_cfg.config.fileName()).resolve().is_relative_to(settings_root.resolve())
    return cfg, ext_cfg


def test_combo_box_populates_dropdown_items_and_preserves_unset_none(qapp, isolated_qsettings):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    ext_cfg.set("scripts_img2img_sdupscale_2", None)

    combo = QComboBoxLayout(ext_cfg, ["None", "Lanczos", "ESRGAN_4x"], "scripts_img2img_sdupscale_2", label="Upscaler")
    combo.cfg_init()
    combo.cfg_connect()

    # Dropdown popup MUST contain the actual selectable items (fixes commit 93245c05 regression!)
    assert combo.qcombo.count() == 3
    items = [combo.qcombo.itemText(i) for i in range(combo.qcombo.count())]
    assert items == ["None", "ESRGAN_4x", "Lanczos"]
    # Unset None choice must NOT auto-select index 0 or overwrite None with "" in ext_cfg
    assert combo.qcombo.currentIndex() == -1
    assert combo.qcombo.currentText() == ""
    assert ext_cfg("scripts_img2img_sdupscale_2", None) is None


def test_sd_upscale_unavailable_nearest_ui_preflight_and_recovery(
    qapp, isolated_qsettings, loopback_server, monkeypatch
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)

    client = Client(cfg, ext_cfg)
    statuses = []
    client.status.connect(statuses.append)

    client.get_config()
    _wait_for_requests(client, qapp)

    # SD upscale's Upscaler default ('Nearest') was unavailable -> stored as None, NOT 'Nearest'
    upscaler_key = get_ext_key("scripts_img2img", "SD upscale", 2)
    assert ext_cfg(upscaler_key, None) is None

    monkeypatch.setattr(stub_script, "cfg", cfg, raising=False)
    monkeypatch.setattr(stub_script, "ext_cfg", ext_cfg, raising=False)
    cfg.set("img2img_script", "SD upscale")

    host = QtWidgets.QWidget()
    try:
        layout = ExtSectionLayout("img2img")
        host.setLayout(layout)
        layout.cfg_init()
        layout.cfg_connect()
        host.show()
        qapp.processEvents()

        # Dropdown itself has SD upscale populated
        assert layout.dropdown.qcombo.count() == 2

        sd_widget = layout.ext_widgets["SD upscale"]
        assert sd_widget.isVisibleTo(host)
        # Warning label surfaces obsolete 'Nearest' and available choices
        warnings = [
            lbl.text()
            for lbl in host.findChildren(QtWidgets.QLabel)
            if lbl.isVisibleTo(host) and "Nearest" in lbl.text()
        ]
        assert warnings, "Expected visible actionable warning mentioning obsolete 'Nearest'"
        assert "Lanczos" in warnings[0]

        # Pre-flight blocks POST when Upscaler is still unset/unavailable
        img = QtGui.QImage(16, 16, QtGui.QImage.Format_RGBA8888)
        img.fill(QtGui.QColor(255, 255, 255, 255))
        statuses.clear()
        client.post_img2img(lambda r: None, img, None, False)
        assert loopback_server.received_posts == []
        assert any("Upscaler" in s and "Nearest" in s for s in statuses)

        # User picks 'Lanczos' -> warning hides, survives 3s poll, and POST succeeds!
        upscaler_combo = sd_widget.widgets[1]
        upscaler_combo.qcombo.setEditText("Lanczos")
        qapp.processEvents()

        # Survives another 3s config poll
        client.get_config()
        _wait_for_requests(client, qapp)
        layout.cfg_init()
        qapp.processEvents()

        visible_warnings_after = [
            lbl.text()
            for lbl in host.findChildren(QtWidgets.QLabel)
            if lbl.isVisibleTo(host) and "Nearest" in lbl.text()
        ]
        assert visible_warnings_after == []

        results = []
        client.post_img2img(results.append, img, None, False)
        _wait_for_requests(client, qapp)
        assert len(results) == 1
        assert loopback_server.received_posts[-1][1]["script"] == "SD upscale"
        assert loopback_server.received_posts[-1][1]["script_args"] == ["", 64, "Lanczos", 1.0]
    finally:
        host.deleteLater()
        qapp.processEvents()


def test_http_400_preserves_actionable_detail_refreshes_config_and_never_clobbers_with_done(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)

    client = Client(cfg, ext_cfg)
    statuses = []
    client.status.connect(statuses.append)

    client.get_config()
    _wait_for_requests(client, qapp)
    initial_config_fetches = loopback_server.config_requests

    # Simulate backend returning HTTP 400 with actionable detail (e.g. choice removed mid-session)
    loopback_server.post_status = 400
    loopback_server.post_response = {
        "detail": "Script 'SD upscale': choice '<Nearest>' for 'Upscaler' is not available. Available options: None, Lanczos"
    }

    statuses.clear()
    client.post_txt2img(lambda r: None, 64, 64, False)
    _wait_for_requests(client, qapp)

    # Error detail MUST be emitted, MUST NOT be overwritten by STATE_DONE, and client stays connected
    assert STATE_DONE not in statuses
    assert any("Upscaler" in s and "<Nearest>" in s for s in statuses)
    assert client.is_connected is True
    # Action route HTTP 400 triggers automatic config refresh
    assert loopback_server.config_requests == initial_config_fetches + 1

    # StatusBar escapes HTML angle brackets cleanly and preserves backend error across STATE_READY
    bar = StatusBar()
    for msg in statuses:
        bar.set_status(msg)
    assert "&lt;Nearest&gt;" in bar.text()


def test_unbounded_number_meta_does_not_clamp_to_zero_one():
    entry = {
        "type": "range",
        "component": "Number",
        "value_type": "int",
        "label": "Iterations",
        "val": 0,
        "min": None,
        "max": None,
        "step": 1,
    }
    min_val, max_val, step_val, is_int = normalize_range_meta(entry)
    assert is_int is True
    assert min_val < 0
    assert max_val > 1000
    assert step_val == 1


def test_encrypted_400_422_list_502_plain_404_and_config_400_no_loop(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)

    # 1. HTTP 404 on initial /config keeps is_connected == False
    loopback_server.config_status = 404
    client = Client(cfg, ext_cfg)
    statuses = []
    client.status.connect(statuses.append)
    client.get_config()
    _wait_for_requests(client, qapp)
    assert client.is_connected is False
    assert any("404" in s for s in statuses)

    # 2. HTTP 400 on /config does NOT trigger an infinite refresh loop and keeps is_connected == False
    loopback_server.config_status = 400
    loopback_server.config_payload = {"detail": "bad config request"}
    before = loopback_server.config_requests
    client.get_config()
    _wait_for_requests(client, qapp)
    assert loopback_server.config_requests == before + 1
    assert client.is_connected is False

    # Connect cleanly with XOR encryption enabled
    loopback_server.config_status = 200
    loopback_server.config_payload = _make_issue3_backend_config(loopback_server.sample_path)
    loopback_server.encrypt_key = b"secret-key"
    cfg.set("encryption_key", "secret-key")
    client.get_config()
    _wait_for_requests(client, qapp)
    assert client.is_connected is True

    # 3. Encrypted HTTP 400 decrypts JSON detail properly
    loopback_server.post_status = 400
    loopback_server.post_response = {"detail": "Encrypted script error detail"}
    statuses.clear()
    client.post_txt2img(lambda r: None, 64, 64, False)
    _wait_for_requests(client, qapp)
    assert any("Encrypted script error detail" in s for s in statuses)
    assert STATE_DONE not in statuses
    assert client.is_connected is True

    # 4. FastAPI 422 list-of-dicts detail formatted cleanly
    loopback_server.post_status = 422
    loopback_server.post_response = {
        "detail": [{"loc": ["body", "script_args"], "msg": "value is not a valid list"}]
    }
    statuses.clear()
    client.post_txt2img(lambda r: None, 64, 64, False)
    _wait_for_requests(client, qapp)
    assert any("script_args: value is not a valid list" in s for s in statuses)

    # 5. Non-JSON 502 plain text does NOT crash with AssertionError
    loopback_server.encrypt_key = None
    cfg.set("encryption_key", "")
    loopback_server.post_status = 502
    loopback_server.post_raw_body = b"Bad Gateway from reverse proxy"
    statuses.clear()
    client.post_txt2img(lambda r: None, 64, 64, False)
    _wait_for_requests(client, qapp)
    assert any("502" in s and "Bad Gateway" in s for s in statuses)


def test_malformed_scripts_config_is_atomic_and_legacy_backend_nearest_inferred(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)
    cfg.set("sd_model", "keep_this_model.safetensors [11111111]")

    # Malformed scripts_img2img must reject BEFORE mutating cfg or ext_cfg
    bad_cfg = _make_issue3_backend_config(loopback_server.sample_path)
    bad_cfg["scripts_img2img"] = {"SD upscale": "not-a-list"}
    loopback_server.config_payload = bad_cfg

    client = Client(cfg, ext_cfg)
    client.get_config()
    _wait_for_requests(client, qapp)
    assert client.is_connected is False
    assert cfg("sd_model", str) == "keep_this_model.safetensors [11111111]"

    # Legacy backend payload (no default_available key, raw val='Nearest' not in opts)
    legacy_cfg = _make_issue3_backend_config(loopback_server.sample_path)
    legacy_cfg["scripts_img2img"]["SD upscale"] = [
        {"type": "None", "label": "", "val": "", "is_index": False},
        {"type": "range", "label": "Tile overlap", "val": 64, "is_index": False, "min": 0, "max": 256, "step": 16},
        {
            "type": "combo",
            "label": "Upscaler",
            "val": "Nearest",
            "is_index": True,
            "opts": ["None", "Lanczos", "ESRGAN_4x"],
        },
        {"type": "range", "label": "Scale Factor", "val": 1.0, "is_index": False, "min": 1.0, "max": 4.0, "step": 0.05},
    ]
    loopback_server.config_payload = legacy_cfg
    client.get_config()
    _wait_for_requests(client, qapp)
    assert client.is_connected is True

    meta = json.loads(ext_cfg(get_ext_key("scripts_img2img", "SD upscale")))
    assert meta[2]["default_available"] is False
    assert meta[2]["unavailable_default"] == "Nearest"
    assert meta[2]["val"] is None
    assert ext_cfg(get_ext_key("scripts_img2img", "SD upscale", 2), None) is None


def test_ext_widget_broken_script_unsupported_control_unbounded_number_and_restart(
    qapp, isolated_qsettings, loopback_server, monkeypatch
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)

    client = Client(cfg, ext_cfg)
    client.get_config()
    _wait_for_requests(client, qapp)

    # Broken script renders notice and empty widgets list; pre-flight blocks it
    broken_widget = ExtWidget(ext_cfg, "scripts_txt2img", "Broken Script")
    try:
        assert broken_widget.widgets == []
        assert any("boom" in lbl.text() for lbl in broken_widget.notice_labels)
    finally:
        broken_widget.deleteLater()

    # Unsupported control (File) keeps notice outside self.widgets and keeps real widgets intact
    unsup_widget = ExtWidget(ext_cfg, "scripts_txt2img", "Unsupported Control Script")
    try:
        assert len(unsup_widget.widgets) == 1
        assert any("Prompt File" in lbl.text() and "File" in lbl.text() for lbl in unsup_widget.notice_labels)
    finally:
        unsup_widget.deleteLater()

    # Unbounded Number spinbox accepts negative and large values + allow_custom_value combo accepts custom text
    num_widget = ExtWidget(ext_cfg, "scripts_txt2img", "Unbounded Number Script")
    try:
        num_widget.cfg_init()
        num_widget.cfg_connect()
        assert len(num_widget.widgets) == 2
        spin = num_widget.widgets[0].qspin
        spin.setValue(-25)
        assert spin.value() == -25
        spin.setValue(5000)
        assert spin.value() == 5000
        custom_combo = num_widget.widgets[1]
        assert custom_combo.qcombo.validator() is None
        custom_combo.qcombo.setEditText("my-custom-tag")
        assert get_ext_args(ext_cfg, "scripts_txt2img", "Unbounded Number Script") == [5000, "my-custom-tag"]
    finally:
        num_widget.deleteLater()

    # Img2Img vs Inpaint script isolation + restart persistence after picking 'Lanczos'
    ext_cfg.set(get_ext_key("scripts_img2img", "SD upscale", 2), "Lanczos")
    # Inpaint still has unset Upscaler -> isolated from img2img!
    assert ext_cfg(get_ext_key("scripts_inpaint", "SD upscale", 2), None) is None

    cfg.config.sync()
    ext_cfg.config.sync()
    cfg2, ext_cfg2 = _make_cfg(settings_root)
    client2 = Client(cfg2, ext_cfg2)
    client2.get_config()
    _wait_for_requests(client2, qapp)
    assert ext_cfg2(get_ext_key("scripts_img2img", "SD upscale", 2), str) == "Lanczos"

    # Typed garbage in combo caught by pre-flight validation; just_use_yaml bypasses pre-flight
    cfg2.set("img2img_script", "SD upscale")
    ext_cfg2.set(get_ext_key("scripts_img2img", "SD upscale", 2), "TypedGarbage")
    img = QtGui.QImage(16, 16, QtGui.QImage.Format_RGBA8888)
    img.fill(QtGui.QColor(255, 255, 255, 255))
    statuses = []
    client2.status.connect(statuses.append)
    assert client2.post_img2img(lambda r: None, img, None, False) is False
    assert any("TypedGarbage" in s for s in statuses)

    cfg2.set("just_use_yaml", True)
    assert client2.post_img2img(lambda r: None, img, None, False) is True
    _wait_for_requests(client2, qapp)
    qapp.processEvents()


def test_real_script_rollback_on_sync_preflight_offline_and_async_http_400(
    qapp, isolated_qsettings, loopback_server
):
    """Load real Script class safely after QSettings isolation and verify rollback on all error paths."""
    script_path = Path(__file__).resolve().parents[1] / "krita_diff" / "script.py"
    source = script_path.read_text(encoding="utf-8")
    # Load Script class without executing the module-level `script = Script()` singleton
    marker = "\nscript = Script()"
    assert marker in source
    trimmed = source[: source.rindex(marker)] + "\n"

    ns = {"__name__": "krita_diff._test_real_script", "__package__": "krita_diff"}
    exec(compile(trimmed, str(script_path), "exec"), ns)
    RealScript = ns["Script"]

    class FakeNode:
        def __init__(self, visible=True):
            self._visible = visible

        def type(self):
            return "paintlayer"

        def visible(self):
            return self._visible

        def setVisible(self, val):
            self._visible = bool(val)

        def pixelData(self, x, y, w, h):
            return bytes([255] * (w * h * 4))

    class FakeDoc:
        def __init__(self, node):
            self._node = node
            self.refresh_calls = 0
            self.mask_visible_on_capture = []

        def width(self):
            return 16

        def height(self):
            return 16

        def activeNode(self):
            return self._node

        def selection(self):
            return None

        def colorDepth(self):
            return "U8"

        def colorModel(self):
            return "RGBA"

        def pixelData(self, x, y, w, h):
            self.mask_visible_on_capture.append(self._node.visible())
            return bytes([255] * (w * h * 4))

        def createGroupLayer(self, name):
            return object()

        def refreshProjection(self):
            self.refresh_calls += 1

    class FakeApp:
        def action(self, _name):
            return object()

    s = RealScript()
    s.cfg.set("base_url", loopback_server.base_url)
    s.cfg.set("no_groups", True)
    s.client.get_config()
    _wait_for_requests(s.client, qapp)

    mask_node = FakeNode(visible=True)
    other_node = FakeNode(visible=True)
    doc = FakeDoc(mask_node)
    s.app = FakeApp()
    s.doc = doc
    s.node = mask_node
    s.selection = None
    s.x = s.y = 0
    s.width = s.height = 16

    statuses = []
    s.status_changed.connect(statuses.append)

    # 1. Synchronous pre-flight rejection: mask stays visible and eta_timer never starts
    s.cfg.set("inpaint_script", "SD upscale")
    s.apply_img2img(is_inpaint=True)
    assert mask_node.visible() is True
    assert s.eta_timer.isActive() is False
    assert any("Upscaler" in msg for msg in statuses)

    # 2. Async HTTP 400 rollback: restores ORIGINAL mask_node even if user switched active layer mid-request,
    # stops eta_timer despite error-before-finished signal order, and blocks late progress ETA overwrites
    s.ext_cfg.set(get_ext_key("scripts_inpaint", "SD upscale", 2), "Lanczos")
    loopback_server.post_status = 400
    loopback_server.post_response = {"detail": "Upscaler became unavailable"}
    statuses.clear()
    s.apply_img2img(is_inpaint=True)
    assert mask_node.visible() is True
    assert s.eta_timer.isActive() is True
    # Simulate user switching active layer while request is in flight
    s.node = other_node
    _wait_for_requests(s.client, qapp)

    assert s.eta_timer.isActive() is False
    assert mask_node.visible() is True
    assert other_node.visible() is True
    assert doc.refresh_calls >= 2
    assert doc.mask_visible_on_capture == [False]
    assert any("Upscaler became unavailable" in msg for msg in statuses)
    assert STATE_DONE not in statuses

    # Late progress after a failed request must leave the error status intact.
    statuses.clear()
    s.update_status_bar_eta({"state": {"sampling_step": 0, "sampling_steps": 0}})
    assert statuses == []

    s.node = mask_node
    s.client.is_connected = False
    s.apply_img2img(is_inpaint=True)
    assert s.eta_timer.isActive() is False
    assert mask_node.visible() is True

    # Overlapping requests both see the original state; two failures cannot hide the mask.
    pending = []
    s.client.post_inpaint = lambda cb, *_args, error_cb: pending.append((cb, error_cb))
    for _ in range(2):
        s.apply_img2img(is_inpaint=True)
    for _, fail in pending:
        fail(RuntimeError("synthetic failure"))
    assert mask_node.visible() is True

    ns["get_desc_from_resp"] = lambda *_: ("", [])
    s.apply_img2img(is_inpaint=True)
    pending[-1][0]({"outputs": []})
    assert mask_node.visible() is True

    inserted = []
    s.img_inserter = lambda *_: (lambda _name, output: inserted.append(output), None)
    ns["get_desc_from_resp"] = lambda *_: ("", ["output"])
    interrupt_replies = []
    s.client.post_interrupt = interrupt_replies.append
    s.apply_img2img(is_inpaint=True)
    s.action_interrupt()
    pending[-1][0]({"outputs": ["partial"]})
    assert inserted == ["partial"]
    assert mask_node.visible() is True
    interrupt_replies.pop()({})

    s.apply_img2img(is_inpaint=True)
    pending[-1][0]({"outputs": ["synthetic"]})
    assert inserted == ["partial", "synthetic"]
    assert mask_node.visible() is False


def test_script_refresh_preserves_user_choices_and_serializes_typed_values(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, _ = isolated_qsettings
    cfg, ext_cfg = _make_cfg(settings_root)
    cfg.set("base_url", loopback_server.base_url)
    client = Client(cfg, ext_cfg)
    scripts = loopback_server.config_payload["scripts_img2img"]
    scripts["SD upscale"][2].update(val="Lanczos", default_available=True)
    scripts["Choice Script"] = [
        {"type": "combo", "label": "Mode", "opts": ["B", "C"], "choice_values": ["a", "B"], "val": "B"},
        {"type": "multiselect", "label": "Passes", "opts": ["B", "C"], "choice_values": ["a", "B"],
         "val": ["B"], "default_available": False, "unavailable_default": ["Gone"]},
    ]
    client.get_config()
    _wait_for_requests(client, qapp)
    ext_type = "scripts_img2img"
    choice_key = get_ext_key(ext_type, "Choice Script", 1)
    assert any("Gone" in issue for issue in validate_ext_args(cfg, ext_cfg, "img2img", "Choice Script"))
    ext_cfg.set(choice_key, [])
    assert validate_ext_args(cfg, ext_cfg, "img2img", "Choice Script") == []
    assert get_ext_args(ext_cfg, ext_type, "Choice Script") == ["a", []]
    ext_cfg.set(choice_key, ["B"])
    assert get_ext_args(ext_cfg, ext_type, "Choice Script") == ["a", ["a"]]

    upscaler_key = get_ext_key(ext_type, "SD upscale", 2)
    overlap_key = get_ext_key(ext_type, "SD upscale", 1)
    ext_cfg.set(upscaler_key, "ESRGAN_4x")
    ext_cfg.set(overlap_key, 96)
    scripts["SD upscale"][2].update(opts=[], val=None, default_available=False)
    client.get_config()
    _wait_for_requests(client, qapp)
    assert ext_cfg(upscaler_key, str) == "ESRGAN_4x"
    assert any("ESRGAN_4x" in issue for issue in validate_ext_args(cfg, ext_cfg, "img2img", "SD upscale"))
    scripts["SD upscale"][2].update(val="Lanczos", default_available=True)
    scripts["SD upscale"][2]["opts"] = ["None", "Lanczos"]
    healthy_meta = scripts["SD upscale"]
    scripts["SD upscale"] = [{"type": "None", "val": None, "unavailable_script": True}]
    client.get_config()
    _wait_for_requests(client, qapp)
    scripts["SD upscale"] = healthy_meta
    client.get_config()
    _wait_for_requests(client, qapp)

    assert ext_cfg(upscaler_key, str) == "ESRGAN_4x"
    assert ext_cfg(overlap_key, int) == 96
    notice = validate_ext_args(cfg, ext_cfg, "img2img", "SD upscale")[0]
    assert "ESRGAN_4x" in notice and "Lanczos" in notice


def test_typed_widgets_keep_custom_selections_and_small_steps(qapp, isolated_qsettings):
    settings_root, _ = isolated_qsettings
    _, ext_cfg = _make_cfg(settings_root)
    ext_type, name = "scripts_img2img", "Typed Script"
    opts = [
        {"type": "multiselect", "label": "Modes", "val": ["custom"], "opts": ["Known"],
         "allow_custom_value": True},
        {"type": "range", "label": "Amount", "val": 0.005, "min": 0, "max": 1, "step": 0.001,
         "value_type": "float"},
    ]
    ext_cfg.set(get_ext_key(ext_type, name), json.dumps(opts))
    ext_cfg.set(get_ext_key(ext_type, name, 0), ["custom"])
    ext_cfg.set(get_ext_key(ext_type, name, 1), 0.005)
    widget = ExtWidget(ext_cfg, ext_type, name)
    try:
        widget.cfg_init()
        widget.cfg_connect()
        combo, spin = widget.widgets
        assert spin.qspin.value() == pytest.approx(0.005)
        spin.qspin.stepUp()
        assert spin.qspin.value() == pytest.approx(0.006)
        combo.qcheckboxes[0].setChecked(True)
        args = get_ext_args(ext_cfg, ext_type, name)
        assert args[0] == ["Known", "custom"]
        assert args[1] == pytest.approx(0.006)
    finally:
        widget.deleteLater()
        qapp.processEvents()


def test_review_round1_regressions_float_spinbox_comma_ini_empty_opts_legacy_int_and_status_recovery(
    qapp, isolated_qsettings, loopback_server
):
    settings_root, krita_dir = isolated_qsettings

    # 1. Unquoted comma-separated INI value in ext_cfg renders as "Scale, 2x", not "['Scale', '2x']"
    ext_ini = krita_dir / f"{EXT_CFG_NAME}.ini"
    ext_ini.write_text("[General]\nk_unquoted_comma=Scale, 2x\n", encoding="utf-8")
    cfg, ext_cfg = _make_cfg(settings_root)
    combo = QComboBoxLayout(ext_cfg, ["Scale, 2x", "Other"], "k_unquoted_comma", label="Mode")
    combo.cfg_init()
    assert combo.qcombo.currentText() == "Scale, 2x"
    assert combo.qcombo.currentIndex() == combo.qcombo.findText("Scale, 2x")

    # 2. ExtWidget honors explicit is_integer=False for float Number with integer min/max/step
    float_meta = [
        {
            "type": "range",
            "component": "Number",
            "value_type": "float",
            "label": "Scale",
            "val": 1.5,
            "is_index": False,
            "min": 0,
            "max": 10,
            "step": 1,
        }
    ]
    ext_cfg.set(get_ext_key("scripts_txt2img", "FloatNum"), json.dumps(float_meta))
    ext_cfg.set(get_ext_key("scripts_txt2img", "FloatNum", 0), 1.5)
    float_widget = ExtWidget(ext_cfg, "scripts_txt2img", "FloatNum")
    try:
        float_widget.cfg_init()
        assert isinstance(float_widget.widgets[0].qspin, QtWidgets.QDoubleSpinBox)
        assert float_widget.widgets[0].cast is float
        assert float_widget.widgets[0].qspin.value() == pytest.approx(1.5)
    finally:
        float_widget.deleteLater()

    # 3. Empty opts=[] with default_available=False is flagged by validate_ext_args() and ExtWidget
    empty_meta = [
        {
            "type": "combo",
            "label": "Upscaler",
            "val": None,
            "is_index": True,
            "opts": [],
            "default_available": False,
            "unavailable_default": "Nearest",
            "reason": "Default choice 'Nearest' for 'Upscaler' is not available (no options available on this backend)",
        }
    ]
    cfg.set("img2img_script_list", ["None", "EmptyOptScript"])
    ext_cfg.set(get_ext_key("scripts_img2img", "EmptyOptScript"), json.dumps(empty_meta))
    ext_cfg.set(get_ext_key("scripts_img2img", "EmptyOptScript", 0), None)
    issues = validate_ext_args(cfg, ext_cfg, "img2img", "EmptyOptScript")
    assert issues and "Nearest" in issues[0]
    empty_widget = ExtWidget(ext_cfg, "scripts_img2img", "EmptyOptScript")
    try:
        empty_widget.cfg_init()
        assert any("Nearest" in lbl.text() for lbl in empty_widget.notice_labels)
    finally:
        empty_widget.deleteLater()

    # 4. Legacy is_index=True integer default val=1 resolves to opts[1] ("Lanczos")
    cfg.set("base_url", loopback_server.base_url)
    legacy_int_cfg = _make_issue3_backend_config(loopback_server.sample_path)
    legacy_int_cfg["scripts_img2img"]["LegacyInt"] = [
        {"type": "combo", "label": "Upscaler", "val": 1, "is_index": True, "opts": ["None", "Lanczos"]}
    ]
    loopback_server.config_payload = legacy_int_cfg
    client = Client(cfg, ext_cfg)
    statuses = []
    client.status.connect(statuses.append)

    # 5. Reconnecting after /config 404 clears StatusBar back to Ready; steady-state poll preserves action 400
    bar = StatusBar()
    client.status.connect(bar.set_status)
    loopback_server.config_status = 404
    client.get_config()
    _wait_for_requests(client, qapp)
    assert "404" in bar.text()

    loopback_server.config_status = 200
    client.get_config()
    _wait_for_requests(client, qapp)
    assert STATE_READY in bar.text()
    assert ext_cfg(get_ext_key("scripts_img2img", "LegacyInt", 0), str) == "Lanczos"

    loopback_server.post_status = 400
    loopback_server.post_response = {"detail": "Action failed clearly"}
    client.post_txt2img(lambda r: None, 64, 64, False)
    _wait_for_requests(client, qapp)
    # Auto-refresh get_config ran while still connected -> StatusBar preserves action error!
    assert "Action failed clearly" in bar.text()

    # 6. Empty opts=[] with is_index=True valid integer default 0 preserves int 0 in get_ext_args(),
    # and empty opts=[] multiselect with default_available=False is caught by validate_ext_args()
    empty_idx_meta = [
        {"type": "combo", "label": "Idx", "val": 0, "is_index": True, "opts": []},
        {
            "type": "multiselect",
            "label": "Passes",
            "val": [],
            "is_index": True,
            "opts": [],
            "default_available": False,
            "unavailable_default": ["Nearest"],
            "reason": "Default choice(s) 'Nearest' for 'Passes' not available on this backend",
        },
    ]
    cfg.set("txt2img_script_list", ["None", "EmptyIdxTest"])
    ext_cfg.set(get_ext_key("scripts_txt2img", "EmptyIdxTest"), json.dumps(empty_idx_meta))
    ext_cfg.set(get_ext_key("scripts_txt2img", "EmptyIdxTest", 0), 0)
    passes_key = get_ext_key("scripts_txt2img", "EmptyIdxTest", 1)
    ext_cfg.set(passes_key, None)
    assert get_ext_args(ext_cfg, "scripts_txt2img", "EmptyIdxTest") == [0, None]
    empty_issues = validate_ext_args(cfg, ext_cfg, "txt2img", "EmptyIdxTest")
    assert empty_issues and "Passes" in empty_issues[0]
    ext_cfg.set(passes_key, [])
    assert get_ext_args(ext_cfg, "scripts_txt2img", "EmptyIdxTest") == [0, []]
    assert validate_ext_args(cfg, ext_cfg, "txt2img", "EmptyIdxTest") == []
    qapp.processEvents()
