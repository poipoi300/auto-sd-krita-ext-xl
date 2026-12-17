"""Run krita_diff widgets under plain PyQt5, without Krita.

Krita's `krita` module re-exports PyQt5's QtCore, QtGui and QtWidgets, so a
stand-in module with the same names is enough for widget code. The real
`krita_diff/__init__.py` registers dockers with a running Krita, so the
package and its `script` singleton are replaced by stubs here.

Run from frontends/krita:
    uv run --no-project --with PyQt5 --with pytest python -m pytest tests
"""

import os
import sys
import types
from pathlib import Path

# Never open test windows on a real display.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "krita_diff"


def _install_krita_stub():
    krita = types.ModuleType("krita")
    for qt_module in (QtCore, QtGui, QtWidgets):
        for name in dir(qt_module):
            if not name.startswith("_"):
                setattr(krita, name, getattr(qt_module, name))
    # Krita's own API is only used at runtime, never at import.
    krita.Krita = None
    krita.Document = object
    krita.Node = object
    krita.Selection = object
    sys.modules["krita"] = krita


class _ScriptStub(QtCore.QObject):
    status_changed = QtCore.pyqtSignal(str)
    progress_update = QtCore.pyqtSignal(object)

    def action_interrupt(self):
        pass


def _install_package_stubs():
    for name, path in (
        ("krita_diff", PLUGIN_DIR),
        ("krita_diff.pages", PLUGIN_DIR / "pages"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    script_module = types.ModuleType("krita_diff.script")
    script_module.script = _ScriptStub()
    sys.modules["krita_diff.script"] = script_module


_install_krita_stub()
_install_package_stubs()


_keep_alive = []


@pytest.fixture(autouse=True)
def _isolate_qsettings_paths(tmp_path):
    """Redirect IniFormat QSettings (UserScope and SystemScope) into tmp_path for every test."""
    user_dir = tmp_path / "qsettings_user"
    sys_dir = tmp_path / "qsettings_system"
    user_dir.mkdir(parents=True, exist_ok=True)
    sys_dir.mkdir(parents=True, exist_ok=True)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(user_dir))
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.SystemScope, str(sys_dir))
    yield user_dir


@pytest.fixture(scope="session")
def qapp():
    from PyQt5 import sip

    # Let the process exit without PyQt deleting Qt objects in arbitrary
    # order, which crashes once the touch device is registered.
    sip.setdestroyonexit(False)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _keep_alive.append(app)
    yield app


@pytest.fixture(scope="session")
def touch_device(qapp):
    """A touchscreen registered with Qt so QTest touch events are delivered.

    PyQt5 does not wrap QTest::createTouchDevice(), which is inline in Qt's
    headers; it calls the exported QWindowSystemInterface function used here.
    These are emulated events routed through Qt's window and hit-testing
    path, not input from physical hardware.
    """
    import ctypes

    from PyQt5 import sip

    # PyQt5's QtGui extension links Qt5Gui, so the symbol resolves through it
    # wherever Qt is installed.
    lib = ctypes.CDLL(QtGui.__file__)
    register = lib._ZN22QWindowSystemInterface19registerTouchDeviceEPK12QTouchDevice
    register.restype = None
    register.argtypes = [ctypes.c_void_p]

    device = QtGui.QTouchDevice()
    device.setName("emulated touchscreen")
    device.setType(QtGui.QTouchDevice.TouchScreen)
    device.setCapabilities(QtGui.QTouchDevice.Position)
    device.setMaximumTouchPoints(10)
    register(sip.unwrapinstance(device))
    # Qt keeps a raw pointer to the device for the rest of the process.
    _keep_alive.append(device)
    yield device
