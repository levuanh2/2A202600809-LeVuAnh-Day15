from __future__ import annotations
import json
from pathlib import Path
from src.reflexion_lab.agents import ReActAgent, ReflexionAgent
from src.reflexion_lab.utils import load_dataset

examples = load_dataset("data/test_set.json")[:1]
print("loaded", len(examples))
react = ReActAgent()
r = react.run(examples[0])
print(json.dumps(r.model_dump(), ensure_ascii=False, indent=2))
