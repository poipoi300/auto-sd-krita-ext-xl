"""
Attempting to map Gradio UI elements present in scripts to allow
converting to pyQt elements on the plugin side.
"""

from __future__ import annotations

import logging
import math
from typing import Any, List, Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

import gradio as gr
import modules

from .config import LOGGER_NAME, NAME_SCRIPT_UPSCALE

log = logging.getLogger(LOGGER_NAME)

_fallback_ui_defaults_cache: WeakKeyDictionary = WeakKeyDictionary()
_script_meta_cache_sig: dict[bool, Any] = {False: None, True: None}
_refreshed_script_meta: dict[bool, dict[str, Tuple[Any, List[dict]]]] = {False: {}, True: {}}
_TRUE_STRINGS = {"true", "1", "yes", "on"}
_FALSE_STRINGS = {"false", "0", "no", "off"}


def _get_script_runner(is_img2img: bool):
    if is_img2img:
        return modules.scripts.scripts_img2img
    return modules.scripts.scripts_txt2img


def _is_non_string_sequence(obj) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val) -> bool:
    return _is_int(val) or (isinstance(val, float) and math.isfinite(val))


def _is_json_primitive(val) -> bool:
    if val is None or isinstance(val, (str, bool, int)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _strict_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _is_gradio_instance(elem: Any, *class_names: str) -> bool:
    for name in class_names:
        cls = getattr(gr, name, None)
        if isinstance(cls, type) and isinstance(elem, cls):
            return True
    return False


def _clone_default_value(val):
    if isinstance(val, list):
        return [_clone_default_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _clone_default_value(v) for k, v in val.items()}
    if isinstance(val, set):
        return {_clone_default_value(v) for v in val}
    return val


def _normalize_choices(raw_choices: Any) -> List[Tuple[str, Any]]:
    """Normalize Gradio 3/4 choices (plain values or (label, value) pairs) preserving order."""
    if not _is_non_string_sequence(raw_choices):
        return []
    normalized: List[Tuple[str, Any]] = []
    for choice in raw_choices:
        if isinstance(choice, (tuple, list)) and len(choice) == 2:
            label, raw_value = str(choice[0]), choice[1]
        else:
            label, raw_value = str(choice), choice
        normalized.append((label, raw_value))
    return normalized


def _match_choice_index(
    normalized_choices: Sequence[Tuple[str, Any]],
    value: Any,
    *,
    is_index: bool = False,
    prefer_index: bool = False,
) -> Optional[int]:
    """Match a choice value or display label to its index, rejecting bool-as-int confusion."""
    if value is None:
        return None
    if prefer_index and is_index and _is_int(value) and 0 <= value < len(normalized_choices):
        return value
    for idx, (_label, raw_value) in enumerate(normalized_choices):
        if _strict_equal(raw_value, value):
            return idx
    if isinstance(value, str):
        for idx, (label, _raw_value) in enumerate(normalized_choices):
            if label == value:
                return idx
    if is_index and _is_int(value) and 0 <= value < len(normalized_choices):
        return value
    return None


def _choice_to_index(choices: Sequence, value: Any):
    if value is None:
        return None
    normalized = _normalize_choices(choices)
    if not normalized:
        return value if _is_int(value) and value >= 0 else None
    matched = _match_choice_index(normalized, value, is_index=True)
    return matched


def _extract_control_default(control):
    if control is None:
        return None
    val = getattr(control, "value", None)
    if getattr(control, "type", None) == "index" and val is not None:
        choices = getattr(control, "choices", None)
        if _is_non_string_sequence(choices):
            if isinstance(val, list):
                resolved = [_choice_to_index(choices, item) for item in val]
                return [idx for idx in resolved if idx is not None]
            return _choice_to_index(choices, val)
    return _clone_default_value(val)


def _get_runner_scripts(runner) -> list:
    scripts = getattr(runner, "scripts", None)
    if scripts is not None:
        return list(scripts)
    combined = []
    for attr in ("alwayson_scripts", "selectable_scripts"):
        items = getattr(runner, attr, None)
        if items:
            combined.extend(items)
    return combined


def _get_script_slot(script) -> Optional[Tuple[int, int]]:
    args_from = getattr(script, "args_from", None)
    args_to = getattr(script, "args_to", None)
    if _is_int(args_from) and _is_int(args_to) and args_from >= 1 and args_to > args_from:
        return args_from, args_to
    return None


def _get_live_controls(script, runner_inputs) -> Optional[list]:
    """Return live Gradio controls for a script without instantiating gr.Blocks, if available."""
    args_from = getattr(script, "args_from", None)
    args_to = getattr(script, "args_to", None)
    if not _is_int(args_from) or not _is_int(args_to) or args_from < 1 or args_to < args_from:
        return None
    slot_len = args_to - args_from
    if slot_len == 0:
        return []

    controls = getattr(script, "controls", None)
    if _is_non_string_sequence(controls) and len(controls) == slot_len:
        return list(controls)

    if _is_non_string_sequence(runner_inputs) and len(runner_inputs) >= args_to:
        slice_inputs = runner_inputs[args_from:args_to]
        if any(c is not None for c in slice_inputs):
            return list(slice_inputs)

    return None


def _extract_cached_script_defaults(script, runner_inputs, args_from: int, args_to: int) -> Optional[list]:
    slot_len = args_to - args_from

    # Prefer live Gradio control objects first so type="index" metadata is preserved
    live_controls = _get_live_controls(script, runner_inputs)
    if live_controls is not None and len(live_controls) == slot_len:
        return [_extract_control_default(c) for c in live_controls]

    api_info = getattr(script, "api_info", None)
    api_args = getattr(api_info, "args", None)
    if _is_non_string_sequence(api_args) and len(api_args) == slot_len:
        return [_clone_default_value(getattr(arg, "value", None)) for arg in api_args]

    return None


def _get_cached_fallback_ui_defaults(script, cache_key: Tuple[bool, int, int]) -> Optional[list]:
    try:
        script_cache = _fallback_ui_defaults_cache.get(script)
    except TypeError:
        return None
    if script_cache is None or cache_key not in script_cache:
        return None
    return [_clone_default_value(v) for v in script_cache[cache_key]]


def _set_cached_fallback_ui_defaults(script, cache_key: Tuple[bool, int, int], values: list) -> None:
    try:
        script_cache = _fallback_ui_defaults_cache.setdefault(script, {})
        script_cache[cache_key] = [_clone_default_value(v) for v in values]
    except TypeError:
        pass


def _clear_fallback_ui_defaults_for_script(script) -> None:
    try:
        _fallback_ui_defaults_cache.pop(script, None)
    except TypeError:
        pass


def _clear_fallback_ui_defaults_for_runner(runner) -> None:
    if runner is None:
        return
    for script in _get_runner_scripts(runner):
        _clear_fallback_ui_defaults_for_script(script)


def get_default_script_args(is_img2img: bool) -> list:
    """Build the default positional script_args vector for all scripts in the runner."""
    runner = _get_script_runner(is_img2img)
    if runner is None:
        return [0]

    runner_scripts = _get_runner_scripts(runner)
    runner_inputs = getattr(runner, "inputs", None)

    last_arg_index = 1
    for script in runner_scripts:
        slot = _get_script_slot(script)
        if slot is not None and slot[1] > last_arg_index:
            last_arg_index = slot[1]
    if _is_non_string_sequence(runner_inputs) and len(runner_inputs) > last_arg_index:
        last_arg_index = len(runner_inputs)

    script_args = [None] * last_arg_index
    script_args[0] = 0

    fallback_scripts = []
    for script in runner_scripts:
        slot = _get_script_slot(script)
        if slot is None:
            continue
        args_from, args_to = slot
        values = _extract_cached_script_defaults(script, runner_inputs, args_from, args_to)
        if values is None:
            cache_key = (is_img2img, args_from, args_to)
            values = _get_cached_fallback_ui_defaults(script, cache_key)
        if values is None:
            fallback_scripts.append((script, args_from, args_to))
            continue
        slot_len = args_to - args_from
        for idx, val in enumerate(values[:slot_len]):
            script_args[args_from + idx] = val

    if fallback_scripts:
        with gr.Blocks(visible=False, analytics_enabled=False):
            for script, args_from, args_to in fallback_scripts:
                try:
                    elems = script.ui(is_img2img)
                except Exception as exc:
                    if getattr(script, "alwayson", False):
                        raise
                    log.warning(
                        f"Failed to inspect defaults for selectable script "
                        f"{getattr(script, 'filename', repr(script))}: {exc}"
                    )
                    _set_cached_fallback_ui_defaults(script, (is_img2img, args_from, args_to), [])
                    continue
                if not _is_non_string_sequence(elems):
                    _set_cached_fallback_ui_defaults(script, (is_img2img, args_from, args_to), [])
                    continue
                values = [_extract_control_default(elem) for elem in elems]
                _set_cached_fallback_ui_defaults(script, (is_img2img, args_from, args_to), values)
                slot_len = args_to - args_from
                for idx, val in enumerate(values[:slot_len]):
                    script_args[args_from + idx] = val

    return script_args


def _infer_numeric_value_type(
    min_val: Any,
    max_val: Any,
    step_val: Any,
    default_val: Any,
    *,
    is_number_widget: bool = False,
    precision: Any = None,
) -> str:
    if is_number_widget:
        # In Gradio, gr.Number defaults to precision=None (arbitrary floats); only precision==0 is int-only.
        return "int" if _is_int(precision) and precision == 0 else "float"
    if _is_int(precision):
        return "int" if precision == 0 else "float"
    # For sliders, infer int only when an explicit integer step is given and no bound/default is a float literal.
    if not _is_int(step_val) or step_val <= 0:
        return "float"
    present = [v for v in (min_val, max_val, default_val) if _is_number(v)]
    if any(isinstance(v, float) for v in present):
        return "float"
    return "int"


def _attach_choice_metadata(
    data: dict,
    normalized_choices: List[Tuple[str, Any]],
    *,
    is_index: bool,
    allow_custom_value: bool,
) -> None:
    opts = [label for label, _ in normalized_choices]
    data["opts"] = opts
    data["is_index"] = is_index
    if allow_custom_value:
        data["allow_custom_value"] = True
    if normalized_choices and any(
        not _strict_equal(raw_value, label) for label, raw_value in normalized_choices
    ):
        raw_values = [raw_value for _, raw_value in normalized_choices]
        if all(_is_json_primitive(v) for v in raw_values):
            data["choice_values"] = raw_values


def _inspect_control(elem: Any, *, upscalers: Optional[Tuple[str, ...]] = None) -> dict:
    """Convert a single Gradio component (or None placeholder) into JSON-safe typed metadata."""
    if elem is None:
        return {
            "type": "None",
            "label": "",
            "val": None,
            "is_index": False,
            "component": "None",
            "value_type": "none",
            "use_backend_default": True,
        }

    raw_label = getattr(elem, "label", "")
    label = "" if raw_label is None else str(raw_label)
    raw_val = getattr(elem, "value", None)
    component_name = type(elem).__name__

    data: dict[str, Any] = {
        "type": "None",
        "label": label,
        "val": None,
        "is_index": False,
        "component": component_name,
    }

    if _is_gradio_instance(elem, "HTML", "Markdown"):
        data["val"] = ""
        data["value_type"] = "none"
        data["use_backend_default"] = True
        return data

    if _is_gradio_instance(elem, "State", "Button"):
        data["val"] = None
        data["value_type"] = "none"
        data["use_backend_default"] = True
        return data

    if _is_gradio_instance(elem, "Slider"):
        min_val = getattr(elem, "minimum", None)
        max_val = getattr(elem, "maximum", None)
        step_val = getattr(elem, "step", None)
        val = raw_val if _is_number(raw_val) else None
        data.update(
            type="range",
            val=val,
            min=min_val if _is_number(min_val) else None,
            max=max_val if _is_number(max_val) else None,
            step=step_val if _is_number(step_val) and step_val > 0 else None,
            value_type=_infer_numeric_value_type(min_val, max_val, step_val, val),
        )
        return data

    if _is_gradio_instance(elem, "Number"):
        min_val = getattr(elem, "minimum", None)
        max_val = getattr(elem, "maximum", None)
        step_val = getattr(elem, "step", None)
        precision = getattr(elem, "precision", None)
        val = raw_val if _is_number(raw_val) else None
        value_type = _infer_numeric_value_type(
            min_val, max_val, step_val, val, is_number_widget=True, precision=precision
        )
        resolved_step = step_val if _is_number(step_val) and step_val > 0 else (1 if value_type == "int" else None)
        data.update(
            type="range",
            component="Number",
            val=val,
            min=min_val if _is_number(min_val) else None,
            max=max_val if _is_number(max_val) else None,
            step=resolved_step,
            value_type=value_type,
        )
        return data

    # Check CheckboxGroup and Radio before Dropdown (stubs/subclasses may inherit Dropdown)
    is_checkbox_group = _is_gradio_instance(elem, "CheckboxGroup")
    is_radio = _is_gradio_instance(elem, "Radio")
    is_dropdown = _is_gradio_instance(elem, "Dropdown")

    if is_checkbox_group or (is_dropdown and bool(getattr(elem, "multiselect", False))):
        is_index = getattr(elem, "type", "value") == "index"
        allow_custom = bool(getattr(elem, "allow_custom_value", False))
        normalized = _normalize_choices(getattr(elem, "choices", None))
        data["type"] = "multiselect"
        data["value_type"] = "list"
        _attach_choice_metadata(
            data,
            normalized,
            is_index=is_index,
            allow_custom_value=allow_custom,
        )

        if raw_val is None or raw_val == []:
            data["val"] = []
            data["runner_default"] = []
        else:
            raw_items = list(raw_val) if _is_non_string_sequence(raw_val) else [raw_val]
            resolved_labels: List[str] = []
            resolved_values = []
            missing: List[str] = []
            for item in raw_items:
                if normalized:
                    idx = _match_choice_index(normalized, item, is_index=is_index)
                    if idx is not None:
                        resolved_labels.append(normalized[idx][0])
                        resolved_values.append(idx if is_index else normalized[idx][1])
                    elif allow_custom and not is_index and _is_json_primitive(item) and item is not None:
                        resolved_labels.append(str(item))
                        resolved_values.append(item)
                    else:
                        missing.append(str(item))
                elif is_index and not (_is_int(item) and item >= 0):
                    missing.append(str(item))
                elif _is_json_primitive(item) and item is not None:
                    resolved_labels.append(str(item))
                    resolved_values.append(item)
            data["val"] = resolved_labels
            if all(_is_json_primitive(value) for value in resolved_values):
                data["runner_default"] = resolved_values
            if missing and not allow_custom and (normalized or is_index):
                data["default_available"] = False
                data["unavailable_default"] = missing
                data["reason"] = (
                    f"Default choice(s) {', '.join(repr(m) for m in missing)} "
                    f"for '{label or 'parameter'}' not available on this backend"
                )
        return data

    if is_radio or is_dropdown:
        is_index = getattr(elem, "type", "value") == "index"
        allow_custom = bool(getattr(elem, "allow_custom_value", False))
        normalized = _normalize_choices(getattr(elem, "choices", None))
        registry_choice = is_index and label.casefold() == "upscaler" and upscalers is not None
        choice_default = raw_val
        if registry_choice:
            # SD upscale indexes the runtime registry. Its Gradio controls can
            # retain the startup order even when script.ui() is called again.
            if _is_int(raw_val):
                index = _match_choice_index(normalized, raw_val, is_index=True)
                choice_default = normalized[index][0] if index is not None else None
            normalized = [(name, name) for name in upscalers]
            data["required_choice"] = True
        data["type"] = "combo"
        data["value_type"] = "int" if is_index else "str"
        _attach_choice_metadata(
            data,
            normalized,
            is_index=is_index,
            allow_custom_value=allow_custom,
        )

        if raw_val is None:
            data["val"] = None
            if registry_choice:
                data["default_available"] = False
        elif normalized or registry_choice:
            idx = _match_choice_index(normalized, choice_default, is_index=is_index)
            if idx is not None:
                data["val"] = normalized[idx][0]
                value = idx if is_index else normalized[idx][1]
                if _is_json_primitive(value):
                    data["runner_default"] = value
            elif allow_custom and not is_index and _is_json_primitive(raw_val):
                data["val"] = str(raw_val)
                data["runner_default"] = raw_val
            else:
                data["val"] = None
                data["default_available"] = False
                data["unavailable_default"] = str(choice_default if choice_default is not None else raw_val)
                data["reason"] = (
                    f"Default choice {data['unavailable_default']!r} for '{label or 'parameter'}' "
                    f"is not available on this backend"
                )
        else:
            if is_index and not (_is_int(raw_val) and raw_val >= 0):
                data["val"] = None
                data["default_available"] = False
                data["unavailable_default"] = str(raw_val)
                data["reason"] = (
                    f"Default choice {raw_val!r} for '{label or 'parameter'}' "
                    f"is not available (no options available on this backend)"
                )
            else:
                data["val"] = raw_val if _is_json_primitive(raw_val) else None
                data["runner_default"] = data["val"]
        return data

    if _is_gradio_instance(elem, "Textbox"):
        data["type"] = "text"
        data["val"] = "" if raw_val is None else str(raw_val)
        data["value_type"] = "str"
        return data

    if _is_gradio_instance(elem, "Checkbox"):
        data["type"] = "checkbox"
        data["val"] = bool(raw_val)
        data["value_type"] = "bool"
        return data

    # Unsupported interactive controls (File, Image, Audio, Video, Dataframe, custom)
    data["val"] = None
    data["value_type"] = "none"
    data["supported"] = False
    data["use_backend_default"] = True
    data["reason"] = f"Unsupported Gradio input '{component_name}' for '{label or 'parameter'}'"
    return data


def _inspect_controls_sequence(
    elems: Any, name: str, upscalers: Optional[Tuple[str, ...]]
) -> List[dict]:
    if not _is_non_string_sequence(elems):
        return []
    registry = upscalers if name.casefold() == NAME_SCRIPT_UPSCALE.casefold() else None
    return [_inspect_control(elem, upscalers=registry) for elem in elems]


def inspect_ui(
    script: modules.scripts.Script, is_img2img: bool, name: str = "", upscalers: Optional[Tuple[str, ...]] = None
):
    """Get metadata about accepted arguments by inspecting GUI. Needs Gradio Blocks context."""
    return _inspect_controls_sequence(script.ui(is_img2img), name, upscalers)


def _upscalers_signature() -> Optional[Tuple[str, ...]]:
    shared_mod = getattr(modules, "shared", None)
    upscalers = getattr(shared_mod, "sd_upscalers", None)
    if not _is_non_string_sequence(upscalers):
        return None
    return tuple(str(getattr(u, "name", "")) for u in upscalers)


def _iter_unique_selectable_scripts(runner) -> List[Tuple[int, str, Any]]:
    """Yield (1-based script_ind, title, script) deduplicating titles and protecting 'None'."""
    titles = getattr(runner, "titles", None) or []
    selectables = getattr(runner, "selectable_scripts", None) or []
    seen = {"None"}
    result: List[Tuple[int, str, Any]] = []
    for idx, (name, script) in enumerate(zip(titles, selectables), start=1):
        if name in seen:
            log.warning(f"Skipping duplicate or reserved selectable script title: {name!r}")
            continue
        seen.add(name)
        result.append((idx, name, script))
    return result


def _make_unavailable_script_meta(name: str, exc: Exception) -> List[dict]:
    return [
        {
            "type": "None",
            "label": name,
            "val": None,
            "is_index": False,
            "component": "Script",
            "value_type": "none",
            "supported": False,
            "use_backend_default": True,
            "unavailable_script": True,
            "reason": f"Script '{name}' failed to load UI: {exc}",
        }
    ]


img2img_script_meta = None
txt2img_script_meta = None


def _inspect_single_script_fresh(
    name: str, script: Any, is_img2img: bool, upscalers: Optional[Tuple[str, ...]]
) -> List[dict]:
    """Re-inspect a single selectable script via gr.Blocks, isolating UI failures."""
    _clear_fallback_ui_defaults_for_script(script)
    with gr.Blocks(visible=False, analytics_enabled=False):
        try:
            return inspect_ui(script, is_img2img, name, upscalers)
        except Exception as exc:
            log.warning(f"Failed to inspect UI for script {name!r}: {exc}")
            return _make_unavailable_script_meta(name, exc)


def get_scripts_metadata(is_img2img: bool, refresh: bool = False):
    """Get typed metadata about accepted arguments for selectable scripts."""
    global txt2img_script_meta, img2img_script_meta
    runner = _get_script_runner(is_img2img)
    if runner is None:
        return {"None": []}

    cached = img2img_script_meta if is_img2img else txt2img_script_meta
    if cached is None:
        _refreshed_script_meta[is_img2img].clear()
        _script_meta_cache_sig[is_img2img] = None

    if refresh:
        _clear_fallback_ui_defaults_for_runner(runner)
        _refreshed_script_meta[is_img2img].clear()
        _script_meta_cache_sig[is_img2img] = None
        if is_img2img:
            img2img_script_meta = None
        else:
            txt2img_script_meta = None
        cached = None

    entries = _iter_unique_selectable_scripts(runner)
    expected_keys = ["None"] + [name for _, name, _ in entries]
    runner_inputs = getattr(runner, "inputs", None)
    upscalers_sig = _upscalers_signature()

    cache_sig = (
        id(runner),
        tuple(expected_keys),
        tuple(id(script) for _, _, script in entries),
        upscalers_sig,
    )

    refreshed_for_mode = _refreshed_script_meta[is_img2img]
    live_map: dict[str, list] = {}
    if not refresh:
        for _, name, script in entries:
            script_sig = (id(runner), id(script), upscalers_sig)
            if name in refreshed_for_mode:
                prev_sig = refreshed_for_mode[name][0]
                if prev_sig == script_sig:
                    continue
                # Previously refreshed because live controls went stale; re-inspect fresh on subsequent upscaler change
                if prev_sig[:2] == (id(runner), id(script)):
                    continue
            live = _get_live_controls(script, runner_inputs)
            if live is not None:
                live_map[name] = live

    all_live_or_refreshed = (not refresh) and all(
        (name in live_map)
        or (
            name in refreshed_for_mode
            and refreshed_for_mode[name][0] == (id(runner), id(script), upscalers_sig)
        )
        for _, name, script in entries
    )

    if (
        not refresh
        and not all_live_or_refreshed
        and cached is not None
        and list(cached.keys()) == expected_keys
        and _script_meta_cache_sig.get(is_img2img) == cache_sig
    ):
        # Refresh live-control scripts in place while reusing cached fallback scripts
        if live_map:
            updated = dict(cached)
            for name, live_controls in live_map.items():
                updated[name] = _inspect_controls_sequence(live_controls, name, upscalers_sig)
            if is_img2img:
                img2img_script_meta = updated
            else:
                txt2img_script_meta = updated
            return updated
        return cached

    metadata: dict[str, List[dict]] = {"None": []}
    fallback_entries: List[Tuple[str, Any]] = []

    for _, name, script in entries:
        script_sig = (id(runner), id(script), upscalers_sig)
        if not refresh and name in refreshed_for_mode and refreshed_for_mode[name][0] == script_sig:
            metadata[name] = refreshed_for_mode[name][1]
        elif name in live_map:
            metadata[name] = _inspect_controls_sequence(live_map[name], name, upscalers_sig)
        else:
            fallback_entries.append((name, script))

    if fallback_entries:
        with gr.Blocks(visible=False, analytics_enabled=False):
            for name, script in fallback_entries:
                try:
                    inspected = inspect_ui(script, is_img2img, name, upscalers_sig)
                except Exception as exc:
                    log.warning(f"Failed to inspect UI for script {name!r}: {exc}")
                    inspected = _make_unavailable_script_meta(name, exc)
                metadata[name] = inspected
                if refresh or (
                    name in refreshed_for_mode
                    and refreshed_for_mode[name][0][:2] == (id(runner), id(script))
                ):
                    refreshed_for_mode[name] = ((id(runner), id(script), upscalers_sig), inspected)

    # Preserve canonical key order matching expected_keys
    ordered_metadata = {k: metadata[k] for k in expected_keys if k in metadata}
    if is_img2img:
        img2img_script_meta = ordered_metadata
    else:
        txt2img_script_meta = ordered_metadata
    _script_meta_cache_sig[is_img2img] = cache_sig
    return ordered_metadata


def get_script_info(
    script_name: str, is_img2img: bool, refresh: bool = False
) -> Tuple[int, modules.scripts.Script, List[dict]]:
    """Get index of script, script instance and argument metadata by name.

    Args:
        script_name (str): Exact name of script.
        is_img2img (bool): Whether the script is for img2img or txt2img.
        refresh (bool): Force-refresh metadata and cached fallback defaults for this script.

    Raises:
        KeyError: Script cannot be found.

    Returns:
        Tuple[int, Script, List[dict]]: Index of script, script itself and arguments metadata.
    """
    global txt2img_script_meta, img2img_script_meta
    runner = _get_script_runner(is_img2img)
    if script_name == "None":
        return 0, None, []
    if runner is not None:
        for script_ind, name, script in _iter_unique_selectable_scripts(runner):
            if name == script_name:
                if refresh:
                    upscalers = _upscalers_signature()
                    if name.casefold() == NAME_SCRIPT_UPSCALE.casefold() and upscalers is not None:
                        live = _get_live_controls(script, getattr(runner, "inputs", None))
                        if live is not None:
                            return script_ind, script, _inspect_controls_sequence(live, name, upscalers)
                    fresh_meta = _inspect_single_script_fresh(name, script, is_img2img, upscalers)
                    script_sig = (id(runner), id(script), upscalers)
                    _refreshed_script_meta[is_img2img][name] = (script_sig, fresh_meta)
                    cached = img2img_script_meta if is_img2img else txt2img_script_meta
                    if cached is not None and name in cached:
                        cached[name] = fresh_meta
                    return script_ind, script, fresh_meta
                meta = get_scripts_metadata(is_img2img, refresh=False)[name]
                return script_ind, script, meta
    mode_name = "img2img" if is_img2img else "txt2img"
    raise KeyError(f"script not found for type {mode_name}: {script_name}")


def _format_available_options(opts: Sequence[str]) -> str:
    if not opts:
        return "none"
    return ", ".join(str(o) for o in opts)


def _meta_normalized_choices(meta_entry: dict) -> List[Tuple[str, Any]]:
    raw_opts = meta_entry.get("opts")
    if not _is_non_string_sequence(raw_opts):
        return []
    choice_values = meta_entry.get("choice_values")
    if _is_non_string_sequence(choice_values) and len(choice_values) == len(raw_opts):
        return [(str(lbl), val) for lbl, val in zip(raw_opts, choice_values)]
    return _normalize_choices(raw_opts)


def _resolve_single_choice(
    script_name: str,
    label: str,
    meta_entry: dict,
    arg: Any,
) -> Any:
    is_index = bool(meta_entry.get("is_index", False))
    allow_custom = bool(meta_entry.get("allow_custom_value", False))
    normalized = _meta_normalized_choices(meta_entry)
    opts = [lbl for lbl, _ in normalized]
    required = meta_entry.get("required_choice", False)

    if arg is None:
        if not required and meta_entry.get("default_available", True) and (
            not normalized or meta_entry.get("val") is None
        ):
            return None
        unavailable = meta_entry.get("unavailable_default")
        if unavailable is not None:
            raise ValueError(
                f"Script '{script_name}': default choice {unavailable!r} for '{label}' "
                f"is not available. Available options: {_format_available_options(opts)}"
            )
        raise ValueError(
            f"Script '{script_name}': a valid choice is required for '{label}'. "
            f"Available options: {_format_available_options(opts)}"
        )

    if not normalized:
        if required:
            raise ValueError(
                f"Script '{script_name}': '{label}' has no available choices on this backend."
            )
        if is_index:
            if isinstance(arg, str):
                try:
                    arg = int(arg)
                except ValueError:
                    pass
            if _is_int(arg) and arg >= 0:
                return arg
            raise ValueError(
                f"Script '{script_name}': choice {arg!r} for '{label}' is not available "
                f"(no options available on this backend)"
            )
        return arg

    matched_idx = _match_choice_index(normalized, arg, is_index=is_index, prefer_index=True)
    if matched_idx is not None:
        return matched_idx if is_index else normalized[matched_idx][1]

    if allow_custom and not is_index:
        return arg

    raise ValueError(
        f"Script '{script_name}': choice {arg!r} for '{label}' is not available. "
        f"Available options: {_format_available_options(opts)}"
    )


def _convert_script_arg(script_name: str, index: int, meta_entry: dict, arg: Any) -> Any:
    widget_type = meta_entry.get("type")
    label = meta_entry.get("label") or f"argument #{index + 1}"

    if widget_type == "combo":
        return _resolve_single_choice(script_name, label, meta_entry, arg)

    if widget_type == "multiselect":
        if arg is None and meta_entry.get("default_available") is False:
            missing = meta_entry.get("unavailable_default")
            opts = _format_available_options(meta_entry.get("opts", []))
            raise ValueError(
                f"Script '{script_name}': default choices {missing!r} for '{label}' "
                f"are not available. Available options: {opts}"
            )
        if arg is None:
            return []
        if not _is_non_string_sequence(arg):
            raise ValueError(
                f"Script '{script_name}': argument '{label}' expects a list of selections, got {type(arg).__name__}"
            )
        return [
            _resolve_single_choice(script_name, label, meta_entry, item)
            for item in arg
        ]

    if widget_type == "range":
        if arg is None and meta_entry.get("val") is None:
            return None
        if isinstance(arg, bool):
            raise ValueError(
                f"Script '{script_name}': argument '{label}' expects a number, got bool"
            )
        num: Any = arg
        if isinstance(arg, str):
            try:
                num = float(arg.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Script '{script_name}': argument '{label}' expects a number, got {arg!r}"
                ) from exc
        if not _is_number(num):
            raise ValueError(
                f"Script '{script_name}': argument '{label}' expects a finite number, got {arg!r}"
            )
        lower = meta_entry.get("min")
        upper = meta_entry.get("max")
        if _is_number(lower) and num < lower:
            raise ValueError(f"Script '{script_name}': '{label}' must be at least {lower}, got {num}")
        if _is_number(upper) and num > upper:
            raise ValueError(f"Script '{script_name}': '{label}' must be at most {upper}, got {num}")
        value_type = meta_entry.get("value_type")
        if value_type == "int":
            if isinstance(num, float) and not num.is_integer():
                raise ValueError(
                    f"Script '{script_name}': argument '{label}' expects an integer, got {arg!r}"
                )
            return int(num)
        if value_type == "float":
            try:
                return float(num)
            except OverflowError as exc:
                raise ValueError(f"Script '{script_name}': '{label}' exceeds the supported numeric range") from exc
        return num

    if widget_type == "checkbox":
        if isinstance(arg, bool):
            return arg
        if isinstance(arg, str):
            lower = arg.strip().lower()
            if lower in _TRUE_STRINGS:
                return True
            if lower in _FALSE_STRINGS:
                return False
        raise ValueError(
            f"Script '{script_name}': argument '{label}' expects a boolean, got {arg!r}"
        )

    if widget_type == "text":
        if arg is None:
            return ""
        if isinstance(arg, str):
            return arg
        if _is_number(arg):
            return str(arg)
        raise ValueError(
            f"Script '{script_name}': argument '{label}' expects text, got {type(arg).__name__}"
        )

    return arg


def process_script_args(
    script_ind: int,
    script: modules.scripts.Script,
    meta: List[dict],
    args: list,
    is_img2img: Optional[bool] = None,
) -> list:
    """Get the positional script_args vector with defaults for always-on scripts."""
    resolved_is_img2img = (
        is_img2img
        if is_img2img is not None
        else bool(getattr(script, "is_img2img", False))
    )
    full_args = get_default_script_args(resolved_is_img2img)

    if script is None:
        full_args[0] = 0
        return full_args

    script_name = (
        script.title()
        if callable(getattr(script, "title", None))
        else getattr(script, "filename", repr(script))
    )

    if meta and isinstance(meta[0], dict) and meta[0].get("unavailable_script"):
        raise ValueError(
            meta[0].get("reason") or f"Script '{script_name}' is unavailable on this backend"
        )

    if not _is_non_string_sequence(args):
        raise ValueError(
            f"Script '{script_name}': script_args must be a list, got {type(args).__name__}"
        )

    args_from = getattr(script, "args_from", None)
    args_to = getattr(script, "args_to", None)
    if not _is_int(args_from) or args_from < 1:
        raise ValueError(f"Invalid script.args_from for {script.filename}: {args_from!r}")

    log.info(
        f"Script selected: {script.filename}, Args Range: [{args_from}:{args_to}]"
    )

    slot_len: Optional[int] = None
    if _is_int(args_to) and args_to >= args_from:
        slot_len = args_to - args_from
        if len(full_args) < args_to:
            full_args.extend([None] * (args_to - len(full_args)))
        provided_args = list(args[:slot_len])
        effective_meta = list(meta[:slot_len])
    else:
        provided_args = list(args)
        effective_meta = list(meta)
        target_end = args_from + max(len(provided_args), len(effective_meta))
        if len(full_args) < target_end:
            full_args.extend([None] * (target_end - len(full_args)))

    write_args = list(full_args[args_from : args_from + (slot_len if slot_len is not None else max(len(provided_args), len(effective_meta)))])

    for i, meta_entry in enumerate(effective_meta):
        if not isinstance(meta_entry, dict):
            if i < len(provided_args):
                write_args[i] = provided_args[i]
            continue

        use_backend_default = (
            meta_entry.get("type") == "None"
            or bool(meta_entry.get("use_backend_default", False))
        )

        if i < len(provided_args):
            incoming = provided_args[i]
            if use_backend_default:
                # Preserve real backend default (e.g. gr.State/gr.File/gr.Image) when frontend sends placeholder
                if incoming is not None and incoming != "":
                    write_args[i] = incoming
                continue
            write_args[i] = _convert_script_arg(script_name, i, meta_entry, incoming)
        elif not use_backend_default:
            widget_type = meta_entry.get("type")
            if widget_type in ("combo", "multiselect"):
                if meta_entry.get("default_available") is False:
                    write_args[i] = _convert_script_arg(script_name, i, meta_entry, None)
                elif "runner_default" in meta_entry:
                    write_args[i] = _clone_default_value(meta_entry["runner_default"])
                else:
                    write_args[i] = _convert_script_arg(script_name, i, meta_entry, meta_entry.get("val"))
            elif widget_type == "range":
                default = write_args[i] if write_args[i] is not None else meta_entry.get("val")
                write_args[i] = _convert_script_arg(script_name, i, meta_entry, default)

    for i in range(len(effective_meta), len(provided_args)):
        write_args[i] = provided_args[i]

    full_args[0] = script_ind
    for idx, val in enumerate(write_args):
        full_args[args_from + idx] = val

    log.info(f"Script args:\n{write_args}")
    log.debug(f"Full script args vector:\n{full_args}")
    return full_args
