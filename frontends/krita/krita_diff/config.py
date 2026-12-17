from dataclasses import asdict
import math
from typing import Any

from krita import QObject, QReadWriteLock, QSettings

from .defaults import CFG_FOLDER, CFG_NAME, DEFAULTS, ERR_MISSING_CONFIG


_TRUE_STRINGS = {"true", "1", "yes", "on"}
_FALSE_STRINGS = {"false", "0", "no", "off"}
_NONE_TYPE = type(None)


def _copy_default(val: Any) -> Any:
    if isinstance(val, list):
        return list(val)
    if isinstance(val, dict):
        return dict(val)
    return val


class Config(QObject):
    def __init__(self, folder=CFG_FOLDER, name=CFG_NAME, model=DEFAULTS):
        """Sorta like a controller for QSettings.

        I'm going to treat this as a singleton global app state, but implemented
        correctly such that it should be theoretically possible to have multiple
        instances (maybe multiple dockers controlling multiple remotes?)

        If model is None, Config will not check if keys exist.

        Args:
            folder (str, optional): Which folder to store settings in. Defaults to CFG_FOLDER.
            name (str, optional): Name of settings file. Defaults to CFG_NAME.
            model (Any, optional): Data model representing config & defaults. Defaults to DEFAULTS.
        """
        # See: https://doc.qt.io/qt-6/qsettings.html#accessing-settings-from-multiple-threads-or-processes-simultaneously
        # but im too lazy to figure out creating separate QSettings per worker, so we will just lock
        super(Config, self).__init__()
        self.model = model  # is immutable
        self.lock = QReadWriteLock()
        self.config = QSettings(QSettings.IniFormat, QSettings.UserScope, folder, name)

        # add in new config settings
        self.restore_defaults(overwrite=False)

    def __call__(self, key: str, type: type = str):
        """Shorthand for Config.get()"""
        return self.get(key, type)

    def contains(self, key: str) -> bool:
        """Check whether key exists in QSettings under the read lock."""
        self.lock.lockForRead()
        try:
            return self.config.contains(key)
        finally:
            self.lock.unlock()

    def _model_default(self, key: str) -> Any:
        return _copy_default(getattr(self.model, key))

    def get(self, key: str, type: type = str):
        """Get config value by key & cast to type.

        Pure read-only lookup: when a persisted INI value is missing, invalid,
        or type-mismatched for a known model field, falls back to the model
        default without mutating QSettings under the read lock.

        Args:
            key (str): Name of config option.
            type (type, optional): Type to cast config value to. Defaults to str.

        Returns:
            Any: Config value.
        """
        self.lock.lockForRead()
        try:
            if self.model is not None:
                assert hasattr(self.model, key), ERR_MISSING_CONFIG
                if not self.config.contains(key):
                    return self._model_default(key)

            raw = self.config.value(key)

            if type is None or type is _NONE_TYPE:
                return raw

            if type in (str, int, float, bool):
                # QSettings writes @Invalid() -> raw None; treat as corrupted for known scalar model keys
                if raw is None:
                    if self.model is not None:
                        return self._model_default(key)
                    if not self.config.contains(key):
                        return self.config.value(key, type=type)
                    if type is str:
                        return ""
                    raise ValueError(f"Invalid scalar value for key {key}")

                # Unquoted comma-separated INI lines are returned as list by QSettings(IniFormat)
                if isinstance(raw, list):
                    if type is str:
                        return ", ".join(str(x) for x in raw)
                    if self.model is not None:
                        return self._model_default(key)
                    raise TypeError(f"Expected {type.__name__} for key {key}, got list")

                if type is bool:
                    if isinstance(raw, bool):
                        return raw
                    if isinstance(raw, str):
                        lower = raw.strip().lower()
                        if lower in _TRUE_STRINGS:
                            return True
                        if lower in _FALSE_STRINGS:
                            return False
                    if self.model is not None:
                        return self._model_default(key)
                    raise ValueError(f"Invalid bool value for key {key}: {raw!r}")

            try:
                val = self.config.value(key, type=type)
            except (TypeError, ValueError):
                if self.model is not None:
                    return self._model_default(key)
                raise

            if type in (str, int, float, bool) and not isinstance(val, type):
                if self.model is not None:
                    return self._model_default(key)
                raise TypeError(
                    f"Expected {type.__name__} for key {key}, got {val.__class__.__name__}"
                )

            if type is float and not math.isfinite(val):
                if self.model is not None:
                    return self._model_default(key)
                raise ValueError(f"Non-finite float value for key {key}: {val!r}")

            return val
        finally:
            self.lock.unlock()

    def set(self, key: str, val: Any, overwrite: bool = True):
        """Set config value by key.

        Args:
            key (str): Name of config option.
            val (Any): Config value.
            overwrite (bool, optional): Whether to overwrite an existing value. Defaults to False.
        """
        self.lock.lockForWrite()
        try:
            if self.model is not None:
                assert hasattr(self.model, key), ERR_MISSING_CONFIG
            if overwrite or not self.config.contains(key):
                self.config.setValue(key, val)
        finally:
            self.lock.unlock()

    def restore_defaults(self, overwrite: bool = True):
        """Reset settings to default.

        Args:
            overwrite (bool, optional): Whether to overwrite existing settings, else add only new ones. Defaults to True.
        """
        if self.model is None:
            return
        defaults = asdict(self.model)
        for k, v in defaults.items():
            self.set(k, v, overwrite)
