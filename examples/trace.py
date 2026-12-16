"""Replay a single decision with the evaluator kept off the decision branch."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'vendor'),str(root)]
from gnn_execute.study import admit,world
plan,module=admit(root,sys.argv[1] if len(sys.argv)>1 else "primary")
print(json.dumps(world(plan,module,"stress",60000),indent=2))
