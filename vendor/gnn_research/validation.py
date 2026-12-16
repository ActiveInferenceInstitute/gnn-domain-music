"""Registered paired experiments. Only load trusted local components."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import statistics as stats
import sys

from .evidence import encode, fingerprint, stable
from .paired_inference import predictive, require

PHASES = ("mechanism", "stress")
N = 512
BASE = Path(__file__).resolve().parent


def load(path):
    spec = importlib.util.spec_from_file_location("local_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def registration(root, key):
    from gnn_execute import study
    require(key in ("primary","second"), "study key")
    folder=root/"studies"/key
    plan, op = study.admit(root, key)
    require(plan["binding"]["key"]==key,"binding")
    return dict(schema="gnn-independent/v1", study=plan["binding"]["id"],
        plan=study.sha(study.encode(plan)), validator=fingerprint(folder/"validation.py"),
        runner=fingerprint(BASE/"validation.py"), statistics=fingerprint(BASE/"paired_inference.py"),
        design=fingerprint(folder/"design.json"), preregistration=fingerprint(folder/"validation.md"),
        phases=list(PHASES), n=N, orientation=op.SPEC["direction"], metric=op.SPEC["unit"],
        recovery=op.SPEC["recovery"], arms=[op.SPEC["baseline"],op.SPEC["proposal"]],
        primary_contrast="paired signed gain within mechanism, stress and stress minus mechanism",
        inference="mean, paired Monte Carlo SE, symmetric beta shapes 0.5 and 1")


def seeds(study, salt):
    require(len(bytes.fromhex(salt))==32, "expected 256-bit draw")
    result=[int.from_bytes(sha256(f"{study}:{salt}:{i}".encode()).digest()[:8],"big") for i in range(N)]
    require(len(set(result))==N and min(result)>60127,"draw collision")
    return result


def meanse(vals):
    require(len(vals)>1 and all(math.isfinite(x) for x in vals),"invalid sample")
    return [stats.fmean(vals),stats.stdev(vals)/math.sqrt(len(vals))]


def summary(rows):
    require(len(rows)==len({r["seed"] for r in rows}), "repeated seed")
    gain=[r["gain"] for r in rows]
    counts=dict(wins=sum(v>0 for v in gain),losses=sum(v<0 for v in gain),ties=gain.count(0))
    return stable(dict(**counts, n=len(rows),gain=meanse(gain),
        actions_changed=sum(r["changed"] for r in rows),
        recovery=meanse([r["delta_recovery"] for r in rows]),
        means=[stats.fmean(r["score"][i] for r in rows) for i in range(2)],
        endpoints={k:meanse([r["components"][k] for r in rows]) for k in rows[0]["components"]},
        posterior={str(a):predictive(**counts,prior=a) for a in (0.5,1)}))


def binding(root,key):
    from gnn_execute import study
    folder=root/"studies"/key
    reg=json.loads((folder/"freeze.json").read_bytes())
    require(reg==registration(root,key),f"{key} protocol drift")
    draw=json.loads((folder/"draw.json").read_bytes())
    require(draw["frozen"]==fingerprint(folder/"freeze.json"),"wrong protocol")
    _,op=study.admit(root,key)
    return reg,op,load(folder/"validation.py"),seeds(reg["study"],draw["salt"])


def evaluate(world,obs,p,op,alt,reg,seed,predictions=None):
    from gnn_execute import study
    def digest(x):
        return study.sha(study.encode(study.canonical(x)))
    scores=[]; decisions=[]
    for index,arm in enumerate(reg["arms"]):
        action=getattr(alt,"decide",op.decide)(copy.deepcopy(obs),p.copy(),arm)
        if predictions is not None:
            actual=predictions[index]
            compare(action,actual)
            action=actual
        scores.append(alt.score(copy.deepcopy(world),copy.deepcopy(action),p.copy()))
        gold=op.score(copy.deepcopy(world),action,p.copy())
        for k in ("score","recovery"):
            require(math.isclose(scores[-1][k],gold[k],abs_tol=1e-9,rel_tol=1e-12),
                    f"{seed} {arm} {k}: {scores[-1][k]} vs {gold[k]}")
        decisions.append(digest(action))
    a,b=scores
    gain=(b["score"]-a["score"])*(1 if reg["orientation"]=="max" else -1)
    return stable(dict(seed=seed,score=[a["score"],b["score"]],gain=gain if abs(gain)>1e-11 else 0,
        delta_recovery=b["recovery"]-a["recovery"],changed=decisions[0]!=decisions[1],
        actions=decisions, observation=digest(obs),
        components={k:b[k]-a[k] for k in a if k not in ("score","recovery")
                    and isinstance(a[k],(int,float)) and isinstance(b[k],(int,float))}))


def compare(expected,actual):
    if isinstance(expected,dict):
        require(expected.keys()==actual.keys(),"action fields")
        for k in expected:compare(expected[k],actual[k])
    elif isinstance(expected,(tuple,list)):
        for x,y in zip(expected,actual,strict=True):compare(x,y)
    elif isinstance(expected,float):
        require(math.isclose(expected,actual,abs_tol=1e-10,rel_tol=1e-12),"numerical action drift")
    else:
        require(expected==actual,"choice drift")


def execute(root,key,backend="reference",quick=False):
    reg,op,alt,labels=binding(root,key)
    if quick:labels=labels[:2]+labels[-2:]
    results={}
    for phase in PHASES:
        p=op.SPEC["parameters"]|op.SPEC["settings"][phase]
        rows=[]
        # Separate the evaluation of a batch from later observation releases.
        for start in range(0,len(labels),128):
            batch=labels[start:start+128]
            worlds=[alt.generate(s,p.copy()) for s in batch]
            view=[getattr(alt,"observe",op.observe)(copy.deepcopy(w),p.copy()) for w in worlds]
            predictions=[None]*len(batch)
            if backend=="jax":
                kernel=load(root/"studies"/key/"jax_policy.py").KERNELS[root.name.removeprefix("gnn-domain-")]
                predictions=list(zip(*(kernel(copy.deepcopy(view),p.copy(),arm) for arm in (False,True)),strict=True))
            else:require(backend=="reference","unsupported policy engine")
            for w,o,s,a in zip(worlds,view,batch,predictions,strict=True):
                rows.append(evaluate(w,o,p,op,alt,reg,s,a))
        results[phase]=dict(rows=rows,summary=summary(rows))
    shift=[r["gain"]-l["gain"] for l,r in zip(*(results[k]["rows"] for k in PHASES),strict=True)]
    return dict(study=reg["study"],freeze=fingerprint(root/"studies"/key/"freeze.json"),
                draw=fingerprint(root/"studies"/key/"draw.json"),phases=results,shift=stable(meanse(shift)))


def run(root,key,backend="reference",quick=False,write=False):
    result=execute(root,key,backend,quick)
    dst=root/"evidence"/("validation-"+key+".json")
    if write:
        require(not quick and backend=="reference","only full reference ledgers may be written")
        with dst.open("xb") as stream:stream.write(encode(result))
    else:
        expected=json.loads(dst.read_bytes())
        for ph,entry in result["phases"].items():
            saved=expected["phases"][ph]["rows"]
            if quick:saved=saved[:2]+saved[-2:]
            for a,b in zip(entry["rows"],saved,strict=True):
                if backend=="reference":require(a==b,f"{ph} {a['seed']} replay drift")
                else:
                    for k in ("seed","observation","changed"):require(a[k]==b[k],f"JAX {k}")
                    for k in ("score","gain","delta_recovery","components"):compare(b[k],a[k])
        if not quick and backend=="reference":require(result==expected,"summary drift")
    return dict(study=result["study"],backend=backend,pairs=sum(len(x["rows"]) for x in result["phases"].values()),
        ledger=fingerprint(dst),shift=result["shift"])


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key",choices=("primary","second"),nargs="?")
    parser.add_argument("--backend",choices=("reference","jax","rxinfer"),default="reference")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--prior",type=float,default=0.5)
    args=parser.parse_args()
    if bool(args.key)==args.all:parser.error("choose one study or --all")
    for key in (("primary","second") if args.all else [args.key]):
        if args.backend=="rxinfer":
            from .validation_rx import infer
            require(not args.write and not args.quick,"RxInfer uses completed ledgers")
            print(json.dumps(infer([Path.cwd()],[key],args.prior),sort_keys=True))
        else:print(json.dumps(run(Path.cwd(),key,args.backend,args.quick,args.write),sort_keys=True),flush=True)


if __name__=="__main__":cli()
