"""Native VST search loading and logging, independent of Python planners."""
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
from common.paths import ROOT

DEFAULT_MAP = ROOT / 'datasets/wfc_capability_dr_v2/scene_20261109/vst_nominal.pickle'
NATIVE = ROOT / 'third_party_lib/vst_global_planner/native'

def fingerprint(path):
    with Path(path).open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_native():
    sources = [NATIVE / 'src/a_star' / file for file in ('a_star_search.cc', 'python_interface.cc')]
    headers = [NATIVE / 'src/a_star/a_star_search.h', NATIVE / 'src/common/data_types.h']
    digest = sha256(''.join(fingerprint(p) for p in sources + headers).encode()).hexdigest()[:16]
    build = ROOT / '.cache/native/vst_search' / digest
    build.mkdir(parents=True, exist_ok=True)
    name = 'a_star_learning'
    library = build / (name + sysconfig.get_config_var('EXT_SUFFIX'))
    if not library.exists():
        with NamedTemporaryFile(dir=build, suffix='.so') as tmp:
            subprocess.run(['g++', '-O3', '-DNDEBUG', '-std=c++17', '-shared', '-fPIC',
                            '-DVST_ASTAR_MODULE=' + name, '-I/usr/include/eigen3',
                            '-I' + sysconfig.get_path('include'), '-I' + str(NATIVE / 'src'),
                            '-I' + str(NATIVE / '3rdparty/pybind11/include'),
                            *map(str, sources), '-o', tmp.name], check=True)
            # Publish atomically. Concurrent readers only see a complete library.
            os.link(tmp.name, build / (Path(tmp.name).name + '.ready'))
            os.replace(build / (Path(tmp.name).name + '.ready'), library)
    spec = importlib.util.spec_from_file_location(name, library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def native_log(path):
    # The native API writes using printf; capture its per-query timings separately.
    sys.stdout.flush()
    with path.open('w') as log:
        original = os.dup(1)
        try:
            os.dup2(log.fileno(), 1)
            yield
        finally:
            import ctypes
            ctypes.CDLL(None).fflush(None)
            os.dup2(original, 1)
            os.close(original)
