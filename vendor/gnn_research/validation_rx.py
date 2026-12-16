"""RxInfer models for one or many registered studies, with finite-state controls."""
from pathlib import Path
import json, os, math, subprocess, itertools
from .validation import binding, summary, PHASES, N, require
from .evidence import encode, fingerprint,verify_package
from .paired_inference import predictive

PROJECT=Path(__file__).resolve().parent/"rx"

def filters(study,p,phase):
    """Controlled prefixes, conditional on the availability of each named channel."""
    def packet(label,likelihood,obs,persist=1.0):
        return dict(generated_model=f"{study}/{phase}/{label}",prior=[0.5,0.5],likelihood=likelihood,
            transition=[[persist,1-persist],[1-persist,persist]],observations=obs)
    def binary(x):return [[x,1-x],[1-x,x]]
    if study=="07.primary":
        return [packet("detected-weak-contact",binary(p["weak_noisy"]),[1,0],p["persistence"])]
    if study=="06.primary":
        return [packet("released-first-exposure",binary(p["accuracy"]),[1])]
    if study=="05.primary":
        return [packet("purchased-at-snapshot",binary(p["accuracy"]),[0])]
    if study=="10.primary":
        return [packet("opened-opinion-clues",binary(p["clue_accuracy"]),[1,1])]
    if study=="08.primary":
        a=p["accuracy"]; c=p["compliance"]
        # Row order is (no audit,0), (no audit,1), (audit,0), (audit,1).
        law=[[sum((c if x else 1-c)*(a if x==u else 1-a)*
                  (.5+(2*y-1)*p["strength"]*x*h) for x in (0,1))
                for h in (0,1)] for u,y in itertools.product((0,1),repeat=2)]
        return [packet("actual-compliance",law,[3,1])]
    if study=="02.second":
        def cells(effect):
            q=.5+p["signal"]*effect
            plus=q*p["publish_positive"]; minus=(1-q)*p["publish_negative"]
            return [plus,minus,1-plus-minus]
        return [packet("registered-track-zero",list(map(list,zip(cells(-1),cells(1)))),[2,0])]
    return []

def exact(case):
    prior,a,b=case["prior"],case["likelihood"],case["transition"]
    def update(weights):
        z=sum(weights);require(z>0,"impossible observation")
        return [v/z for v in weights]
    out=[]
    for i,y in enumerate(case["observations"]):
        if i:prior=[sum(x*m for x,m in zip(prior,row,strict=True)) for row in b]
        prior=update([x*m for x,m in zip(prior,a[y],strict=True)])
        out.append(prior)
    return out

def infer(roots,keys=("primary","second"),prior=.5):
    require(math.isfinite(prior) and prior>0,"invalid prior")
    batch={"rows":[],"filters":[]}
    for root in roots:
        verify_package(root)
        for key in keys:
            reg,op,_,labels=binding(root,key)
            record=json.loads((root/"evidence"/f"validation-{key}.json").read_bytes())
            require(record["study"]==reg["study"] and record["freeze"]==fingerprint(root/"studies"/key/"freeze.json"),"input identity")
            for phase in PHASES:
                rows=record["phases"][phase]["rows"]
                require([r["seed"] for r in rows]==labels and len(rows)==N,"seed mismatch")
                s=summary(rows)
                require(s==record["phases"][phase]["summary"],"counts drift")
                batch["rows"].append(dict(study=reg["study"],phase=phase,shape=prior,
                    **{k:s[k] for k in ("wins","losses","ties")}))
                batch["filters"].extend(filters(reg["study"],op.SPEC["parameters"]|op.SPEC["settings"][phase],phase))
    env=dict(os.environ,JULIA_PKG_OFFLINE="true",JULIA_PKG_SERVER="",JULIA_LOAD_PATH="@:@stdlib",
             JULIA_PKG_PRECOMPILE_AUTO="0",JULIA_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CI="true",LOG_USING_RXINFER="false")
    raw=encode(batch)
    ans=json.loads(subprocess.check_output(["julia","--startup-file=no","--history-file=no",f"--project={PROJECT}",str(PROJECT/"worker.jl")],input=raw,env=env,timeout=1200))
    errors=[]
    def check(x,y):
        for a,b in zip(x,y,strict=True):
            require(math.isfinite(b) and abs(a-b)<=1e-12,"RxInfer disagreement")
            errors.append(abs(a-b))
    for row,fit in zip(batch["rows"],ans["results"],strict=True):
        require(all(row[k]==fit[k] for k in ("study","phase")),"wrong study")
        ref=predictive(row["wins"],row["losses"],row["ties"],prior)
        for k in ("conditional","decisive","predictive"):check(ref[k],fit[k])
    for row,fit in zip(batch["filters"],ans["filters"],strict=True):
        require(row["generated_model"]==fit["generated_model"],"wrong filter")
        for x,y in zip(exact(row),fit["worker_posteriors"],strict=True):check(x,y)
    import hashlib
    return dict(ans,input_sha256=hashlib.sha256(raw).hexdigest(),prior=prior,max_abs_error=max(errors),
                worker=fingerprint(PROJECT/"worker.jl"),project=fingerprint(PROJECT/"Manifest.toml"))
