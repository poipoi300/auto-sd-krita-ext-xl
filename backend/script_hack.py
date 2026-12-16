"""
Attempting to map Gradio UI elements present in scripts to allow
converting to pyQt elements on the plugin side.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

import gradio as gr
import modules

from .config import LOGGER_NAME

log = logging.getLogger(LOGGER_NAME)

_fallback_ui_defaults_cache: WeakKeyDictionary = WeakKeyDictionary()


def _get_script_runner(is_img2img: bool):
    if is_img2img:
        return modules.scripts.scripts_img2img
    return modules.scripts.scripts_txt2img


def _is_non_string_sequence(obj) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _clone_default_value(val):
    if isinstance(val, list):
        return [_clone_default_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _clone_default_value(v) for k, v in val.items()}
    if isinstance(val, set):
        return {_clone_default_value(v) for v in val}
    return val


def _choice_to_index(choices: Sequence, value):
    if _is_int(value):
        return value
    for idx, choice in enumerate(choices):
        if choice == value:
            return idx
        if isinstance(choice, tuple) and len(choice) >= 2 and (choice[1] == value or choice[0] == value):
            return idx
    return value


def _extract_control_default(control):
    val = getattr(control, "value", None)
    if getattr(control, "type", None) == "index" and val is not None:
        choices = getattr(control, "choices", None)
        if _is_non_string_sequence(choices):
            if isinstance(val, list):
                return [_choice_to_index(choices, item) for item in val]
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


def _extract_cached_script_defaults(script, runner_inputs, args_from: int, args_to: int) -> Optional[list]:
    slot_len = args_to - args_from

    # Prefer Gradio control objects first so type="index" metadata is preserved
    controls = getattr(script, "controls", None)
    if _is_non_string_sequence(controls) and len(controls) == slot_len:
        return [_extract_control_default(c) for c in controls]

    if _is_non_string_sequence(runner_inputs) and len(runner_inputs) >= args_to:
        slice_inputs = runner_inputs[args_from:args_to]
        if any(c is not None for c in slice_inputs):
            return [_extract_control_default(c) for c in slice_inputs]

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
                elems = script.ui(is_img2img)
                if not _is_non_string_sequence(elems):
                    _set_cached_fallback_ui_defaults(script, (is_img2img, args_from, args_to), [])
                    continue
                values = [_extract_control_default(elem) for elem in elems]
                _set_cached_fallback_ui_defaults(script, (is_img2img, args_from, args_to), values)
                slot_len = args_to - args_from
                for idx, val in enumerate(values[:slot_len]):
                    script_args[args_from + idx] = val

    return script_args


def inspect_ui(script: modules.scripts.Script, is_img2img: bool):
    """Get metadata about accepted arguments by inspecting GUI. Needs Gradio Blocks context."""
    elems = script.ui(is_img2img)

    metadata = []
    if not isinstance(elems, Sequence):
        return metadata

    for elem in elems:
        data = {
            "type": "None",
            "label": elem.label,
            "val": elem.value,
            "is_index": False,
        }
        if isinstance(elem, gr.HTML):
            data.update(val="")
        elif isinstance(elem, gr.Markdown):
            data.update(val="")
        elif isinstance(elem, gr.Slider):
            data.update(
                type="range",
                min=elem.minimum,
                max=elem.maximum,
                step=elem.step,
            )
        elif isinstance(elem, gr.Radio):
            data.update(
                type="combo",
                is_index=elem.type == "index",
                opts=elem.choices,
            )
        elif isinstance(elem, gr.Dropdown):
            data.update(
                type="combo",
                is_index=elem.type == "index",
                opts=elem.choices,
            )
        elif isinstance(elem, gr.Textbox):
            data.update(
                type="text",
            )
        elif isinstance(elem, gr.Checkbox):
            data.update(
                type="checkbox",
            )
        elif isinstance(elem, gr.CheckboxGroup):
            data.update(
                type="multiselect",
                is_index=elem.type == "index",
                opts=elem.choices,
            )
        elif isinstance(elem, gr.File):
            data.update(val="")  # unsupported
        else:
            data.update(val="")  # unsupported
        metadata.append(data)

    return metadata


img2img_script_meta = None
txt2img_script_meta = None


def get_scripts_metadata(is_img2img: bool):
    """Get metadata about accepted arguments for scripts."""
    # NOTE: inspect_ui is quite slow, so cache this
    global txt2img_script_meta, img2img_script_meta
    runner = _get_script_runner(is_img2img)
    metadata = {"None": []}
    expected_keys = ["None"] + list(runner.titles)
    # Check if cache is still valid
    if (
        is_img2img
        and img2img_script_meta
        and list(img2img_script_meta.keys()) == expected_keys
    ):
        return img2img_script_meta
    elif (
        not is_img2img
        and txt2img_script_meta
        and list(txt2img_script_meta.keys()) == expected_keys
    ):
        return txt2img_script_meta

    # NOTE: scripts are loaded before our extension is registered so metadata should be valid
    with gr.Blocks(visible=False, analytics_enabled=False):
        for name, script in zip(runner.titles, runner.selectable_scripts):
            metadata[name] = inspect_ui(script, is_img2img)
    if is_img2img:
        img2img_script_meta = metadata
    else:
        txt2img_script_meta = metadata
    return metadata


def get_script_info(
    script_name: str, is_img2img: bool
) -> Tuple[int, modules.scripts.Script, List[dict]]:
    """Get index of script, script instance and argument metadata by name.

    Args:
        script_name (str): Exact name of script.
        is_img2img (bool): Whether the script is for img2img or txt2img.

    Raises:
        KeyError: Script cannot be found.

    Returns:
        Tuple[int, Script, List[dict]]: Index of script, script itself and arguments metadata.
    """
    runner = _get_script_runner(is_img2img)
    # in API, index 0 means no script, scripts are indexed from 1 onwards
    names = ["None"] + runner.titles
    if script_name == "None":
        return 0, None, []
    for i, n in enumerate(names):
        if n == script_name:
            script = runner.selectable_scripts[i - 1]
            return i, script, get_scripts_metadata(is_img2img)[n]
    mode_name = "img2img" if is_img2img else "txt2img"
    raise KeyError(f"script not found for type {mode_name}: {script_name}")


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

    # convert strings back to indexes without mutating the caller's list
    converted_args = list(args)
    for i, (o, arg) in enumerate(zip(meta, converted_args)):
        if o["is_index"]:
            if isinstance(arg, list):
                converted_args[i] = [o["opts"].index(v) for v in arg]
            else:
                converted_args[i] = o["opts"].index(arg)

    args_from = getattr(script, "args_from", None)
    args_to = getattr(script, "args_to", None)
    if not _is_int(args_from) or args_from < 1:
        raise ValueError(f"Invalid script.args_from for {script.filename}: {args_from!r}")

    log.info(
        f"Script selected: {script.filename}, Args Range: [{args_from}:{args_to}]"
    )

    if _is_int(args_to) and args_to >= args_from:
        slot_len = args_to - args_from
        if len(full_args) < args_to:
            full_args.extend([None] * (args_to - len(full_args)))
        write_args = converted_args[:slot_len]
    else:
        target_end = args_from + len(converted_args)
        if len(full_args) < target_end:
            full_args.extend([None] * (target_end - len(full_args)))
        write_args = converted_args

    full_args[0] = script_ind
    for idx, val in enumerate(write_args):
        full_args[args_from + idx] = val

    log.info(f"Script args:\n{write_args}")
    log.debug(f"Full script args vector:\n{full_args}")
    return full_args
