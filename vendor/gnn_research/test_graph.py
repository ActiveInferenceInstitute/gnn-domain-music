"""Run graph admission and causal intervention checks against the local study pair."""

import copy
import json
import unittest
from .runtime import project_root


class GraphTests(unittest.TestCase):
    def test_information_boundary(self):
        from gnn_execute.study import read_graph

        for key in ("primary", "second"):
            r = json.loads((project_root() / "studies" / key / "model.record.json").read_bytes())
            original, _ = read_graph(r)
            role = r["ontology_resolution"]["labels"]
            for name in ("HiddenState", "Observation", "Action"):
                self.assertEqual(role[name]["status"], "resolved")
            for i in range(4):
                changed = copy.deepcopy(r)
                edge = changed["model"]["connections"][i]
                edge["sources"], edge["targets"] = edge["targets"], edge["sources"]
                self.assertRaises(ValueError, read_graph, changed)
            changed = copy.deepcopy(r)
            changed["model"]["connections"].append(
                dict(sources=[original[0]], targets=[original[2]], type="directed")
            )
            self.assertRaises(ValueError, read_graph, changed)

    def test_intervention(self):
        from gnn_execute.study import world, admit

        for key in ("primary", "second"):
            plan, ops = admit(project_root(), key)
            self.assertRaises(ValueError, world, plan, ops, "stress", 60000, {"absent_setting": 1})
            stress = plan["settings"]["stress"]
            changed = False
            for seed in range(60000, 60128):
                a = world(plan, ops, "mechanism", seed)
                b = world(plan, ops, "stress", seed)
                if a != b:
                    override = plan["parameters"] | stress
                    self.assertEqual(b, world(plan, ops, "mechanism", seed, override))
                    changed = True
                    break
            self.assertTrue(changed, key)

    def test_replay(self):
        from gnn_execute.study import admit, execute, encode

        root = project_root()
        for key in ("primary", "second"):
            plan, ops = admit(root, key)
            data = (root / "evidence" / (key + ".json")).read_bytes()
            self.assertEqual(data, encode(execute(plan, ops, json.loads(data))))
