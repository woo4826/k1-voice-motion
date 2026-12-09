"""Apply a fixed command remapping at the actor observation only; cache repeated commands."""
from functools import lru_cache
from pathlib import Path
import json
from .static_inverse import StaticInverse
class PolicyVelocity:
    def __init__(self,path):
        self.model=StaticInverse(json.loads(Path(path).read_bytes()))
        self.map=lru_cache(maxsize=256)(self.model.command)
    def __call__(self,command):
        return self.map(*map(float,command))
