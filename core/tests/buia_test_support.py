import atexit
import shutil
import tempfile
from pathlib import Path


_DATA = Path(tempfile.mkdtemp()).resolve()
atexit.register(shutil.rmtree, _DATA, ignore_errors=True)


def configure_agent_data(agent):
    agent.DATA = _DATA
    agent.ROOTS = [(_DATA / "buia").resolve(), (_DATA / "vault").resolve()]
    agent.CHATS = _DATA / "buia" / "chats"
    agent.GENERATED = _DATA / "buia" / "generated"
    agent.INPUTS = _DATA / "buia" / "inputs"
    agent.models.SETTINGS = _DATA / "buia" / ".buia-settings.json"
