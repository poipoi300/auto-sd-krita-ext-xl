import copy
import json
import re
import socket
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from krita import QImage, QObject, QThread, pyqtSignal

from .config import Config
from .defaults import (
    DEFAULTS,
    ERR_BAD_URL,
    ERR_NO_CONNECTION,
    ERROR_MSG,
    LONG_TIMEOUT,
    OFFICIAL_ROUTE_PREFIX,
    ROUTE_PREFIX,
    SHORT_TIMEOUT,
    STATE_DONE,
    STATE_READY,
    STATE_URLERROR,
    THREADED,
)
from .utils import (
    bytewise_xor,
    dedup_preserve_order,
    fix_prompt,
    get_ext_arg_type,
    get_ext_args,
    get_ext_key,
    img_to_b64,
    normalize_ext_opts,
    parse_ext_meta,
    validate_ext_args,
)

# Longest-first A1111 v1.9+ scheduler suffixes previously appended to sampler names
_LEGACY_SCHEDULER_SUFFIXES = (
    " Align Your Steps",
    " Polyexponential",
    " SGM Uniform",
    " Exponential",
    " KL Optimal",
    " SGMUniform",
    " Automatic",
    " Uniform",
    " Karras",
    " Normal",
    " Simple",
    " Turbo",
    " DDIM",
    " Beta",
)
_TRAILING_HASH_RE = re.compile(r" \[[0-9a-fA-F]+\]$")


class APIError(Exception):
    """Structured HTTP error returned by a reachable backend."""

    def __init__(self, status_code: int, detail: str, reason: str = ""):
        super().__init__(detail or reason or f"HTTP {status_code}")
        self.status_code = status_code
        self.detail = detail or reason or f"HTTP {status_code}"
        self.reason = reason


def _extract_error_detail(raw_body: bytes, default_reason: str) -> str:
    if not raw_body:
        return default_reason
    text = raw_body.decode("utf-8", errors="replace").strip()
    if not text:
        return default_reason
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return text[:300]
    if isinstance(payload, dict):
        if "detail" in payload and payload["detail"]:
            detail = payload["detail"]
            if isinstance(detail, str):
                return detail
            if isinstance(detail, list):
                parts = []
                for entry in detail:
                    if isinstance(entry, dict):
                        loc = ".".join(str(x) for x in entry.get("loc", []) if x != "body")
                        msg = str(entry.get("msg", ""))
                        parts.append(f"{loc}: {msg}" if loc else msg)
                    else:
                        parts.append(str(entry))
                joined = "; ".join(p for p in parts if p)
                if joined:
                    return joined
            return str(detail)
        if "errors" in payload and payload["errors"]:
            return str(payload["errors"])
        if "error" in payload and payload["error"]:
            return str(payload["error"])
    return text[:300]


def _is_valid_scripts_payload(scripts_obj: Any) -> bool:
    if not isinstance(scripts_obj, dict) or len(scripts_obj) == 0:
        return False
    for name, entries in scripts_obj.items():
        if not isinstance(name, str) or not isinstance(entries, list):
            return False
        if any(not isinstance(entry, dict) for entry in entries):
            return False
    return True


def _normalize_ext_meta(ext_meta: List[dict]) -> List[dict]:
    normalized = []
    for raw_item in ext_meta:
        if not isinstance(raw_item, dict):
            continue
        item = copy.deepcopy(raw_item)
        widget_type = item.get("type")
        if widget_type in ("combo", "multiselect"):
            raw_opts = item.get("opts")
            opts = item["opts"] = normalize_ext_opts(raw_opts)
            raw_values = item.pop("choice_values", None)
            if (
                isinstance(raw_opts, list)
                and isinstance(raw_values, list)
                and len(raw_opts) == len(raw_values)
                and all(isinstance(label, str) for label in raw_opts)
            ):
                values_by_label = {}
                for index, (label, value) in enumerate(zip(raw_opts, raw_values)):
                    values_by_label.setdefault(label, index if item.get("is_index") else value)
                item["choice_values"] = [values_by_label[label] for label in opts]

            # Protect against older backends that emit integer indices or unavailable defaults (e.g. 'Nearest')
            if (
                widget_type == "combo"
                and "default_available" not in item
                and not item.get("allow_custom_value")
                and item["opts"]
                and item.get("val") is not None
            ):
                raw_default = item["val"]
                if (
                    item.get("is_index")
                    and isinstance(raw_default, int)
                    and not isinstance(raw_default, bool)
                    and 0 <= raw_default < len(item["opts"])
                ):
                    item["val"] = item["opts"][raw_default]
                elif str(raw_default) not in item["opts"]:
                    item["unavailable_default"] = str(raw_default)
                    item["default_available"] = False
                    item["val"] = None
        normalized.append(item)
    return normalized


def _parse_seed(raw: Any) -> int:
    if not isinstance(raw, str):
        return -1
    stripped = raw.strip()
    if not stripped:
        return -1
    try:
        return int(stripped)
    except ValueError:
        return -1


def _strip_trailing_hash(name: str) -> str:
    return _TRAILING_HASH_RE.sub("", name)

# NOTE: backend queues up responses, so no explicit need to block multiple requests
# except to prevent user from spamming themselves

# TODO: tab showing all queued up requests (local plugin instance only)


def get_url(cfg: Config, route: str = ..., prefix: str = ROUTE_PREFIX):
    base = cfg("base_url", str)
    if not urlparse(base).scheme in {"http", "https"}:
        return None
    url = urljoin(base, prefix)
    if route is not ...:
        url = urljoin(url, route)
    # print("url:", url)
    return url


# krita doesn't reexport QtNetwork
class AsyncRequest(QObject):
    timeout = None
    finished = pyqtSignal()
    result = pyqtSignal(object)
    error = pyqtSignal(Exception)

    def __init__(
        self,
        url: str,
        data: Any = None,
        timeout: int = ...,
        method: str = ...,
        headers: dict = ...,
        key: str = None,
    ):
        """Create an AsyncRequest object.

        By default, AsyncRequest has no timeout, will infer whether it is "POST"
        or "GET" based on the presence of `data` and uses JSON to transmit. It
        also assumes the response is JSON.

        Args:
            url (str): URL to request from.
            data (Any, optional): Payload to send. Defaults to None.
            timeout (int, optional): Timeout for request. Defaults to `...`.
            method (str, optional): Which HTTP method to use. Defaults to `...`.
            key (Union[str, None], Optional): Key to use for encryption/decryption. Defaults to None.
        """
        super(AsyncRequest, self).__init__()
        self.url = url
        self.data = None if data is None else json.dumps(data).encode("utf-8")
        self.headers = {} if headers is ... else headers

        self.key = None
        if isinstance(key, str) and key.strip() != "":
            self.key = key.strip().encode("utf-8")

        if self.key is not None:
            self.headers["X-Encrypted-Body"] = "XOR"
        if timeout is not ...:
            self.timeout = timeout
        if method is ...:
            self.method = "GET" if data is None else "POST"
        else:
            self.method = method
        if self.data is not None:
            if self.key is not None:
                # print(f"Encrypting with ${self.key}:\n{self.data}")
                self.data = bytewise_xor(self.data, self.key)
                # print(f"Encrypt Result:\n{self.data}")
            self.headers["Content-Type"] = "application/json"
            self.headers["Content-Length"] = str(len(self.data))

    def run(self):
        req = Request(self.url, headers=self.headers, method=self.method)
        try:
            with urlopen(req, self.data, self.timeout) as res:
                data = res.read()
                enc_type = res.getheader("X-Encrypted-Body", None)
                assert enc_type in {"XOR", None}, "Unknown server encryption!"
                if enc_type == "XOR":
                    assert self.key, f"Key needed to decrypt server response!"
                    # print(f"Decrypting with ${self.key}:\n{data}")
                    data = bytewise_xor(data, self.key)
                    # print(f"Decrypt Result:\n{data}")
                self.result.emit(json.loads(data))
        except HTTPError as e:
            raw_body = b""
            enc_type = None
            try:
                enc_type = e.headers.get("X-Encrypted-Body") if e.headers is not None else None
                raw_body = e.read() or b""
            except Exception:
                raw_body = b""
            finally:
                try:
                    e.close()
                except Exception:
                    pass
            if enc_type == "XOR" and self.key is not None and raw_body:
                raw_body = bytewise_xor(raw_body, self.key)
            detail = _extract_error_detail(raw_body, str(e.reason))
            self.error.emit(APIError(e.code, detail, str(e.reason)))
        except Exception as e:
            self.error.emit(e)
        finally:
            self.finished.emit()

    @classmethod
    def request(cls, *args, **kwargs):
        req = cls(*args, **kwargs)
        if THREADED:
            thread = QThread()
            # NOTE: need to keep reference to thread or it gets destroyed
            req.thread = thread
            req.moveToThread(thread)
            thread.started.connect(req.run)
            req.finished.connect(thread.quit)
            # NOTE: is this a memory leak?
            # For some reason, deleteLater occurs while thread is still running, resulting in crash
            # req.finished.connect(req.deleteLater)
            # thread.finished.connect(thread.deleteLater)
            return req, lambda: thread.start()
        else:
            return req, lambda: req.run()


@dataclass
class ControlNetSettings:
    enabled: bool = False
    model: str = ""
    module: str = "none"
    weight: float = 1.0
    image: Optional[QImage] = None
    image_name: str = ""


class Client(QObject):
    status = pyqtSignal(str)
    config_updated = pyqtSignal()
    controlnet_updated = pyqtSignal()

    def __init__(self, cfg: Config, ext_cfg: Config):
        """It is highly dependent on config's structure to the point it writes directly to it. :/"""
        super(Client, self).__init__()
        self.cfg = cfg
        self.ext_cfg = ext_cfg
        self.short_reqs = set()
        self.long_reqs = set()
        # NOTE: this is a hacky workaround for detecting if backend is reachable
        self.is_connected = False
        self.controlnet_settings = {
            mode: ControlNetSettings() for mode in ("txt2img", "img2img", "inpaint")
        }
        self._controlnet_modes = {}
        self._controlnet_url = cfg("base_url", str)

    def handle_api_error(self, exc: Exception, route: str = None):
        """Handle exceptions that can occur while interacting with the backend."""
        if isinstance(exc, APIError):
            if exc.status_code in (400, 422):
                if route == "config":
                    self.is_connected = False
                self.status.emit(f"Backend error: {exc.detail}")
                if route not in ("config", "progress", "interrupt"):
                    self.get_config()
                return
            if route == "config" or exc.status_code == 404:
                self.is_connected = False
            self.status.emit(f"Backend error ({exc.status_code}): {exc.detail}")
            return

        self.is_connected = False
        try:
            # wtf python? socket raises an error that isnt an Exception??
            if isinstance(exc, socket.timeout):
                raise TimeoutError
            else:
                raise exc
        except URLError as e:
            self.status.emit(f"{STATE_URLERROR}: {e.reason}")
        except TimeoutError as e:
            self.status.emit(f"{STATE_URLERROR}: response timed out")
        except json.JSONDecodeError as e:
            self.status.emit(f"{STATE_URLERROR}: invalid JSON response")
        except ValueError as e:
            self.status.emit(f"{STATE_URLERROR}: Invalid backend URL")
        except ConnectionError as e:
            self.status.emit(f"{STATE_URLERROR}: connection error during request")
        except Exception as e:
            # self.status.emit(f"{STATE_URLERROR}: Unexpected Error")
            # self.status.emit(str(e))
            assert False, e

    def post(
        self,
        route,
        body,
        cb,
        base_url=...,
        is_long=True,
        ignore_no_connection=False,
        error_cb=None,
    ):
        if not ignore_no_connection and not self.is_connected:
            self.status.emit(ERR_NO_CONNECTION)
            if error_cb is not None:
                error_cb(ConnectionError(ERR_NO_CONNECTION))
            return False
        url = get_url(self.cfg, route) if base_url is ... else urljoin(base_url, route)
        if not url:
            self.status.emit(ERR_BAD_URL)
            if error_cb is not None:
                error_cb(ValueError(ERR_BAD_URL))
            return False
        req, start = AsyncRequest.request(
            url,
            body,
            LONG_TIMEOUT if is_long else SHORT_TIMEOUT,
            key=self.cfg("encryption_key"),
        )

        if is_long:
            self.long_reqs.add(req)
        else:
            self.short_reqs.add(req)

        had_error = False

        def on_error(e):
            nonlocal had_error
            had_error = True
            self.long_reqs.discard(req)
            self.short_reqs.discard(req)
            self.handle_api_error(e, route=route)
            if error_cb is not None:
                error_cb(e)

        def handler():
            self.long_reqs.discard(req)
            self.short_reqs.discard(req)
            if is_long and len(self.long_reqs) == 0 and not had_error:
                self.status.emit(STATE_DONE)

        req.result.connect(cb)
        req.error.connect(on_error)
        req.finished.connect(handler)
        start()
        return True

    def get(
        self,
        route,
        cb,
        base_url=...,
        is_long=False,
        ignore_no_connection=False,
        error_cb=None,
    ):
        return self.post(
            route,
            None,
            cb,
            base_url=base_url,
            is_long=is_long,
            ignore_no_connection=ignore_no_connection,
            error_cb=error_cb,
        )

    def common_params(self, has_selection):
        """Parameters nearly all the post routes share."""
        tiling = self.cfg("sd_tiling", bool) and not (
            self.cfg("only_full_img_tiling", bool) and has_selection
        )

        # its fine to stuff extra stuff here; pydantic will shave off irrelevant params
        params = dict(
            sd_model=self.cfg("sd_model", str),
            sd_vae=self.cfg("sd_vae", str),
            clip_skip=self.cfg("clip_skip", int),
            batch_count=self.cfg("sd_batch_count", int),
            batch_size=self.cfg("sd_batch_size", int),
            base_size=self.cfg("sd_base_size", int),
            max_size=self.cfg("sd_max_size", int),
            disable_sddebz_highres=self.cfg("disable_sddebz_highres", bool),
            tiling=tiling,
            upscaler_name=self.cfg("upscaler_name", str),
            restore_faces=self.cfg("face_restorer_model", str) != "None",
            face_restorer=self.cfg("face_restorer_model", str),
            codeformer_weight=self.cfg("codeformer_weight", float),
            filter_nsfw=self.cfg("filter_nsfw", bool),
            do_exact_steps=self.cfg("do_exact_steps", bool),
            include_grid=self.cfg("include_grid", bool),
            save_samples=self.cfg("save_temp_images", bool),
        )
        return params

    def _reconcile_selection(
        self,
        key: str,
        options: List[str],
        *,
        prev_options: List[str] = None,
        was_connected: bool = False,
        preferred_default: str = None,
        sampler_compat: bool = False,
        model_compat: bool = False,
        allow_first_fallback: bool = True,
    ):
        """Reconcile a stale persisted selection on initial sync or when its backend list changed."""
        if not options or options == [ERROR_MSG]:
            return
        if was_connected and prev_options == options:
            return

        current = self.cfg(key, str)
        if current in options:
            return

        if sampler_compat and isinstance(current, str):
            for suffix in _LEGACY_SCHEDULER_SUFFIXES:
                if current.endswith(suffix):
                    base = current[: -len(suffix)]
                    if base in options:
                        self.cfg.set(key, base)
                        return

        if model_compat and isinstance(current, str):
            target_stem = _strip_trailing_hash(current)
            matches = [opt for opt in options if _strip_trailing_hash(opt) == target_stem]
            if len(matches) == 1:
                self.cfg.set(key, matches[0])
                return

        if preferred_default is not None and preferred_default in options:
            self.cfg.set(key, preferred_default)
            return

        model_default = getattr(DEFAULTS, key, None)
        if isinstance(model_default, str) and model_default in options:
            self.cfg.set(key, model_default)
            return

        if sampler_compat and "Euler a" in options:
            self.cfg.set(key, "Euler a")
            return

        if allow_first_fallback:
            self.cfg.set(key, options[0])
        elif preferred_default is not None:
            self.cfg.set(key, preferred_default)

    def _is_ext_arg_still_valid(self, key: str, new_opt: dict) -> bool:
        if not self.ext_cfg.contains(key):
            return False
        widget_type = new_opt.get("type")
        if widget_type == "None" or new_opt.get("use_backend_default"):
            return False
        default_val = new_opt.get("val")
        raw = self.ext_cfg(key, None)
        if raw is None:
            return default_val is None and new_opt.get("default_available", True) is not False
        typ = get_ext_arg_type(new_opt)
        try:
            val = self.ext_cfg(key, typ)
        except (TypeError, ValueError):
            return False
        allow_custom = bool(new_opt.get("allow_custom_value", False))
        if widget_type == "combo" and not allow_custom:
            opts = new_opt.get("opts")
            if isinstance(opts, list) and opts and val not in opts:
                return False
        elif widget_type == "multiselect" and not allow_custom:
            opts = new_opt.get("opts")
            if isinstance(opts, list) and opts and (
                not isinstance(val, list) or any(v not in opts for v in val)
            ):
                return False
        return True

    def _update_controlnet_options(self, raw):
        modes = {}
        if isinstance(raw, dict):
            lists = [raw.get(key) for key in ("models", "modules", "modes")]
            if all(isinstance(items, list) and items and all(isinstance(x, str) and x for x in items)
                   for items in lists):
                models, modules, advertised_modes = lists
                modes = {mode: (tuple(models), tuple(modules)) for mode in self.controlnet_settings
                         if mode in advertised_modes}
        if modes == self._controlnet_modes:
            return
        for mode in self._controlnet_modes.keys() - modes.keys():
            settings = self.controlnet_settings[mode]
            settings.enabled = False
            settings.image = None
            settings.image_name = ""
        self._controlnet_modes = modes
        self.controlnet_updated.emit()

    def controlnet_options(self, mode):
        if self.cfg("base_url", str) == self._controlnet_url:
            return self._controlnet_modes.get(mode)
        return None

    def controlnet_error(self, mode):
        choices = self.controlnet_options(mode)
        settings = self.controlnet_settings[mode]
        if self.cfg("just_use_yaml", bool) or choices is None or not settings.enabled:
            return None
        models, modules = choices
        if settings.model not in models:
            return "ControlNet: select a model."
        if settings.module not in modules:
            return "ControlNet: select a preprocessor."
        if mode == "txt2img" and settings.image is None:
            return "ControlNet: choose an image for txt2img."
        if mode == "inpaint" and settings.image is not None and "inpaint" in settings.module:
            return "ControlNet: clear the chosen image to use the generation source with this inpaint preprocessor."
        return None

    def get_config(self):
        config_url = self.cfg("base_url", str)
        if config_url != self._controlnet_url:
            self._controlnet_url = config_url
            self._update_controlnet_options(None)

        def cb(obj):
            current_controlnet_source = config_url == self._controlnet_url == self.cfg("base_url", str)
            try:
                assert isinstance(obj, dict)
                assert "sample_path" in obj
                assert len(obj["upscalers"]) > 0
                assert len(obj["samplers"]) > 0
                assert len(obj["samplers_img2img"]) > 0
                assert len(obj["face_restorers"]) > 0
                assert len(obj["sd_models"]) > 0
                assert len(obj["sd_vaes"]) > 0
                assert _is_valid_scripts_payload(obj["scripts_txt2img"])
                assert _is_valid_scripts_payload(obj["scripts_img2img"])
            except Exception:
                if current_controlnet_source:
                    self._update_controlnet_options(None)
                self.status.emit(
                    f"{STATE_URLERROR}: incompatible response, are you running the right API?"
                )
                print("Invalid Response:\n", obj)
                return

            face_restorers = list(obj["face_restorers"])
            if "None" not in face_restorers:
                face_restorers.append("None")
            sd_vae_list = dedup_preserve_order(["Automatic", "None"] + list(obj["sd_vaes"]))
            txt2img_scripts = list(obj["scripts_txt2img"].keys())
            img2img_scripts = list(obj["scripts_img2img"].keys())
            inpaint_fill_list = list(DEFAULTS.inpaint_fill_list)

            was_connected = self.is_connected

            # Snapshot persisted option lists from cfg before overwriting so startup,
            # option-list changes, and Restore Defaults all trigger reconciliation while
            # steady-state 3-second polls do not clobber active typing.
            option_lists = (
                ("upscaler_list", list(obj["upscalers"])),
                ("txt2img_sampler_list", list(obj["samplers"])),
                ("img2img_sampler_list", list(obj["samplers_img2img"])),
                ("inpaint_sampler_list", list(obj["samplers_img2img"])),
                ("txt2img_script_list", txt2img_scripts),
                ("img2img_script_list", img2img_scripts),
                ("inpaint_script_list", img2img_scripts),
                ("face_restorer_model_list", face_restorers),
                ("sd_model_list", list(obj["sd_models"])),
                ("sd_vae_list", sd_vae_list),
                ("inpaint_fill_list", inpaint_fill_list),
            )
            prev_lists = {
                list_key: self.cfg(list_key, "QStringList")
                for list_key, _ in option_lists
            }

            # replace only after verifying
            self.cfg.set("sample_path", obj["sample_path"])
            # NOTE: sorting these lists is risky; ivent 100% verified that I removed all reliance on indexes
            for list_key, new_list in option_lists:
                if list_key != "inpaint_fill_list" or prev_lists[list_key] != new_list:
                    self.cfg.set(list_key, new_list)

            new_lists = dict(option_lists)
            reconcile_specs = (
                ("upscaler_name", "upscaler_list", dict(preferred_default="None")),
                ("upscale_upscaler_name", "upscaler_list", dict(preferred_default="None")),
                ("txt2img_sampler", "txt2img_sampler_list", dict(sampler_compat=True)),
                ("img2img_sampler", "img2img_sampler_list", dict(sampler_compat=True)),
                ("inpaint_sampler", "inpaint_sampler_list", dict(sampler_compat=True)),
                (
                    "txt2img_script",
                    "txt2img_script_list",
                    dict(preferred_default="None", allow_first_fallback=False),
                ),
                (
                    "img2img_script",
                    "img2img_script_list",
                    dict(preferred_default="None", allow_first_fallback=False),
                ),
                (
                    "inpaint_script",
                    "inpaint_script_list",
                    dict(preferred_default="None", allow_first_fallback=False),
                ),
                ("face_restorer_model", "face_restorer_model_list", dict(preferred_default="None")),
                ("sd_model", "sd_model_list", dict(model_compat=True)),
                ("sd_vae", "sd_vae_list", dict(preferred_default="Automatic")),
                ("inpaint_fill", "inpaint_fill_list", dict(preferred_default=DEFAULTS.inpaint_fill)),
            )
            for sel_key, list_key, kwargs in reconcile_specs:
                self._reconcile_selection(
                    sel_key,
                    new_lists[list_key],
                    prev_options=prev_lists[list_key],
                    was_connected=was_connected,
                    **kwargs,
                )

            # extension script cfg (iterate deterministically without aliasing dicts)
            script_sources = (
                ("scripts_txt2img", obj["scripts_txt2img"]),
                ("scripts_img2img", obj["scripts_img2img"]),
                ("scripts_inpaint", obj["scripts_img2img"]),
            )
            for ext_type, metadata in script_sources:
                for ext_name, raw_ext_meta in metadata.items():
                    ext_meta = _normalize_ext_meta(raw_ext_meta)
                    meta_key = get_ext_key(ext_type, ext_name)
                    old_val = self.ext_cfg(meta_key)
                    new_val = json.dumps(ext_meta)
                    meta_changed = new_val != old_val
                    # Don't overwrite valid saved script values unless script options changed;
                    # on initial connect, also repair stale/invalid arg values even when metadata matches.
                    if meta_changed or not was_connected:
                        old_meta = parse_ext_meta(old_val) if meta_changed else []
                        if meta_changed:
                            self.ext_cfg.set(meta_key, new_val)
                        if ext_meta and ext_meta[0].get("unavailable_script"):
                            continue
                        was_unavailable = bool(old_meta and old_meta[0].get("unavailable_script"))
                        for i, opt in enumerate(ext_meta):
                            widget_type = opt.get("type")
                            if widget_type == "None" or opt.get("use_backend_default"):
                                continue
                            key = get_ext_key(ext_type, ext_name, i)
                            same_type = was_unavailable or not meta_changed or (
                                i < len(old_meta)
                                and old_meta[i].get("type") == widget_type
                            )
                            if same_type:
                                # Typed choices can show a stale saved value
                                # and let the user choose its replacement.
                                if (
                                    opt.get("component")
                                    and widget_type in ("combo", "multiselect")
                                    and self.ext_cfg(key, None) is not None
                                ) or self._is_ext_arg_still_valid(key, opt):
                                    continue
                            default_to_store = (
                                None
                                if opt.get("default_available") is False
                                and widget_type in ("combo", "multiselect")
                                else opt.get("val")
                            )
                            self.ext_cfg.set(key, default_to_store)

            self.is_connected = True
            if not was_connected:
                self.status.emit(STATE_READY)
            if current_controlnet_source:
                self._update_controlnet_options(obj.get("controlnet"))
            self.config_updated.emit()

        self.get("config", cb, ignore_no_connection=True)

    def _preflight_script(self, mode_prefix: str, ext_name: str, error_cb=None) -> bool:
        issues = validate_ext_args(self.cfg, self.ext_cfg, mode_prefix, ext_name)
        if not issues:
            return True
        msg = f"Script error: {issues[0]}"
        self.status.emit(msg)
        if error_cb is not None:
            error_cb(ValueError(msg))
        return False

    def _post_generation(self, mode, params, cb, error_cb):
        settings = self.controlnet_settings[mode]
        if (not self.cfg("just_use_yaml", bool) and self.controlnet_options(mode) is not None
                and settings.enabled):
            issue = self.controlnet_error(mode)
            if issue:
                self.status.emit(issue)
                if error_cb is not None:
                    error_cb(ValueError(issue))
                return False
            unit = dict(enabled=True, model=settings.model, module=settings.module, weight=settings.weight)
            if settings.image is not None:
                unit["image"] = img_to_b64(settings.image)
            params["controlnet"] = unit

        return self.post("img2img" if mode == "inpaint" else mode, params, cb, error_cb=error_cb)

    def post_txt2img(self, cb, width, height, has_selection, error_cb=None):
        params = dict(orig_width=width, orig_height=height)
        if not self.cfg("just_use_yaml", bool):
            seed = _parse_seed(self.cfg("txt2img_seed", str))
            ext_name = self.cfg("txt2img_script", str)
            if not self._preflight_script("txt2img", ext_name, error_cb=error_cb):
                return False
            ext_args = get_ext_args(self.ext_cfg, "scripts_txt2img", ext_name)
            params.update(self.common_params(has_selection))
            params.update(
                prompt=fix_prompt(self.cfg("txt2img_prompt", str)),
                negative_prompt=fix_prompt(self.cfg("txt2img_negative_prompt", str)),
                sampler_name=self.cfg("txt2img_sampler", str),
                steps=self.cfg("txt2img_steps", int),
                cfg_scale=self.cfg("txt2img_cfg_scale", float),
                seed=seed,
                highres_fix=self.cfg("txt2img_highres", bool),
                denoising_strength=self.cfg("txt2img_denoising_strength", float),
                script=ext_name,
                script_args=ext_args,
            )

        return self._post_generation("txt2img", params, cb, error_cb)

    def post_img2img(self, cb, src_img, mask_img, has_selection, error_cb=None):
        params = dict(is_inpaint=False, src_img=img_to_b64(src_img))
        if not self.cfg("just_use_yaml", bool):
            seed = _parse_seed(self.cfg("img2img_seed", str))
            ext_name = self.cfg("img2img_script", str)
            if not self._preflight_script("img2img", ext_name, error_cb=error_cb):
                return False
            ext_args = get_ext_args(self.ext_cfg, "scripts_img2img", ext_name)
            params.update(self.common_params(has_selection))
            params.update(
                prompt=fix_prompt(self.cfg("img2img_prompt", str)),
                negative_prompt=fix_prompt(self.cfg("img2img_negative_prompt", str)),
                sampler_name=self.cfg("img2img_sampler", str),
                steps=self.cfg("img2img_steps", int),
                cfg_scale=self.cfg("img2img_cfg_scale", float),
                denoising_strength=self.cfg("img2img_denoising_strength", float),
                color_correct=self.cfg("img2img_color_correct", bool),
                script=ext_name,
                script_args=ext_args,
                seed=seed,
            )

        return self._post_generation("img2img", params, cb, error_cb)

    def post_inpaint(self, cb, src_img, mask_img, has_selection, error_cb=None):
        assert mask_img, "Inpaint layer is needed for inpainting!"
        params = dict(
            is_inpaint=True, src_img=img_to_b64(src_img), mask_img=img_to_b64(mask_img)
        )
        if not self.cfg("just_use_yaml", bool):
            seed = _parse_seed(self.cfg("inpaint_seed", str))
            fill_list = list(DEFAULTS.inpaint_fill_list)
            fill_val = self.cfg("inpaint_fill", str)
            if fill_val not in fill_list:
                fill_val = DEFAULTS.inpaint_fill
            fill = fill_list.index(fill_val)
            ext_name = self.cfg("inpaint_script", str)
            if not self._preflight_script("inpaint", ext_name, error_cb=error_cb):
                return False
            ext_args = get_ext_args(self.ext_cfg, "scripts_inpaint", ext_name)
            params.update(self.common_params(has_selection))
            params.update(
                prompt=fix_prompt(self.cfg("inpaint_prompt", str)),
                negative_prompt=fix_prompt(self.cfg("inpaint_negative_prompt", str)),
                sampler_name=self.cfg("inpaint_sampler", str),
                steps=self.cfg("inpaint_steps", int),
                cfg_scale=self.cfg("inpaint_cfg_scale", float),
                denoising_strength=self.cfg("inpaint_denoising_strength", float),
                color_correct=self.cfg("inpaint_color_correct", bool),
                script=ext_name,
                script_args=ext_args,
                seed=seed,
                invert_mask=self.cfg("inpaint_invert_mask", bool),
                # mask_blur=self.cfg("inpaint_mask_blur", int),
                inpainting_fill=fill,
                # inpaint_full_res=self.cfg("inpaint_full_res", bool),
                # inpaint_full_res_padding=self.cfg("inpaint_full_res_padding", int),
                inpaint_mask_weight=self.cfg("inpaint_mask_weight", float),
                include_grid=False,  # it is never useful for inpaint mode
            )

        return self._post_generation("inpaint", params, cb, error_cb)

    def post_upscale(self, cb, src_img):
        params = (
            {
                "src_img": img_to_b64(src_img),
                "upscaler_name": self.cfg("upscale_upscaler_name", str),
                "downscale_first": self.cfg("upscale_downscale_first", bool),
            }
            if not self.cfg("just_use_yaml", bool)
            else {"src_img": img_to_b64(src_img)}
        )
        self.post("upscale", params, cb)

    def post_interrupt(self, cb):
        # get official API url
        url = get_url(self.cfg, prefix=OFFICIAL_ROUTE_PREFIX)
        self.post("interrupt", {}, cb, base_url=url)

    def get_progress(self, cb):
        # get official API url
        url = get_url(self.cfg, prefix=OFFICIAL_ROUTE_PREFIX)
        self.get("progress", cb, base_url=url)
