"""Controls for held-out study admission and paired inference."""
import json, unittest
from pathlib import Path
from .validation import binding, registration, evaluate, seeds, summary, compare, PHASES, N
from .validation_rx import filters,exact
from .evidence import encode

class ValidationTests(unittest.TestCase):
    root=Path(__file__).resolve().parents[2]
    def test_streams_are_disjoint(self):
        a=set(seeds("01.primary","1a"*32))
        b=set(seeds("01.second","1a"*32))
        self.assertEqual(len(a),N)
        self.assertFalse(a&b)
        self.assertGreater(min(a),60127)
        with self.assertRaises(ValueError):seeds("a","12")
    def test_bad_values(self):
        with self.assertRaises(ValueError):compare(.1,float("nan"))
        with self.assertRaises(ValueError):compare([1],[1,0])
        with self.assertRaises(ValueError):summary([{"seed":0}]*2)
    def test_controlled_filter(self):
        law=filters("07.primary",dict(weak_noisy=.5,persistence=.93),"stress")[0]
        self.assertEqual(exact(law),[[.5,.5],[.5,.5]])
        law["likelihood"]=[[1,1],[0,0]]
        with self.assertRaises(ValueError):exact(law)
    def test_balanced_signs(self):
        rows=[dict(seed=s,gain=x,delta_recovery=-x,score=[0,x],changed=bool(x),components={}) for s,x in enumerate((-1,0,1))]
        out=summary(rows)
        self.assertEqual(out["gain"][0],0)
        self.assertEqual([out[k] for k in ("wins","ties","losses")],[1,1,1])
        self.assertAlmostEqual(out["gain"][1],3**-.5)
    def test_protocol_and_labels(self):
        for key in ("primary","second"):
            reg,op,alt,labels=binding(self.root,key)
            result=json.loads((self.root/"evidence"/f"validation-{key}.json").read_bytes())
            self.assertEqual(result["study"],reg["study"])
            self.assertEqual(set(result["phases"]),set(PHASES))
            for ph,group in result["phases"].items():
                self.assertEqual([r["seed"] for r in group["rows"]],labels)
                self.assertEqual(summary(group["rows"]),group["summary"])
                self.assertEqual(reg["arms"],[op.SPEC["baseline"],op.SPEC["proposal"]])
    def test_development_cross_scoring(self):
        for key in ("primary","second"):
            reg,op,alt,_=binding(self.root,key)
            p=op.SPEC["parameters"]|op.SPEC["settings"]["development"]
            for generate in (op.generate,alt.generate):
                world=generate(10002,p)
                obs=op.observe(world,p)
                row=evaluate(world,obs,p,op,alt,reg,10002)
                self.assertEqual(len(row["actions"]),2)
