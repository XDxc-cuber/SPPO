
from pathlib import Path as _Path
__path__.append(str(_Path(__file__).resolve().parents[5] / "agent_system/environments/prompts"))
from .webshop import *
