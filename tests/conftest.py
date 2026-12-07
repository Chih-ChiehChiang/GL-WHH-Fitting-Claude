import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hc2 import synth  # noqa: E402
from hc2.pipeline import analyse_file  # noqa: E402
from hc2.session import Settings  # noqa: E402


@pytest.fixture(scope="session")
def truth():
    return synth.Truth()


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    synth.write_examples(d)
    return d


@pytest.fixture(scope="session")
def rt(synth_dir):
    return analyse_file(synth_dir / "synthetic_RT.csv", Settings())


@pytest.fixture(scope="session")
def rh(synth_dir):
    return analyse_file(synth_dir / "synthetic_RH.csv", Settings())
