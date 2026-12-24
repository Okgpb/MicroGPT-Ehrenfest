"""Recompute data, initial conditions, matched controls, references and generation metrics."""
import numpy as np
import torch

from core.common import array_hash, read_json, write_json
from core.generation import rollout_dir, trajectory_metrics
from core.model import PositionTokenLookup
from core.training import architecture_for, load_final
from phase3.verify import check_training, check_conditional, check_rollout, require
from .protocol import BUDGETS, manifest, run_dir, runs, starts, status


@torch.inference_mode()
def verify(root, mode):
    b = BUDGETS[mode]
    record = dict(mode=mode, models=0, batches=0, complete=False, errors=[], controls={})
    references, common = set(), set()
    device = torch.device(read_json(root/"execution.json")["device"])
    try:
        require(read_json(root/"experiment_manifest.json")==manifest(mode),"Manifest differs")
        require(read_json(root/"experiment_status.json")==status(root,mode),"Stale status")
        for r in runs(mode):
            d = run_dir(root,r)
            train = read_json(d/"training.json")
            meta = check_training(d,r,b,train)
            require(train["parameter_count"] == train["trainable_parameters"] == r.parameters, "Parameter count")
            require(train["seeds"] == r.seeds and train["device_type"] == device.type, "Device or seed")
            require(train["architecture"] == architecture_for(r), "Architecture")
            np.testing.assert_array_equal([e["lr"] for e in train["history"]],
                                          [.01*(1-i/b.train) for i in range(b.train)])
            model = load_final(d,r,meta,device,torch.float64)
            with np.load(d/"dataset.npz") as data:
                x = torch.as_tensor(data["test"][:2,:-1],dtype=torch.long,device=device)
                torch.testing.assert_close(model(x)[:,-1],PositionTokenLookup(model)(x),rtol=0,atol=1e-10)
            probe = check_conditional(root,d,r,b,train,common)
            with np.load(d/"conditional_probabilities.npz") as arrays:
                ids = torch.arange(r.n+1,device=device)[:,None]
                np.testing.assert_allclose(model(ids)[:,0].softmax(-1).cpu().numpy(), arrays["single"],
                                           rtol=0,atol=1e-11)
            shuffle = np.random.default_rng(r.seeds["shuffle"]).permutation(b.train)
            controls = dict(data=meta["hashes"], order=array_hash(shuffle), common=probe["common_dataset"]["hash"],
                            streams=r.seeds, updates=train["updates"], tokens=train["supervised_tokens"],
                            lr=array_hash(np.array([e["lr"] for e in train["history"]])))
            key = f"{r.component}_{r.seed}"
            require(record["controls"].setdefault(key,controls)==controls,"Width pairing differs")
            for start in starts(r):
                path = rollout_dir(d,start)/"metrics.json"
                check_rollout(root,path,r,b,train,probe,references)
                record["batches"] += 1
            record["models"] += 1
            print("verified", r.key, record["batches"], flush=True)
        for _, start in references:
            folder = root/"reference"/f"N{r.n}_ehrenfest"/f"start{start:03d}"
            reference = read_json(folder/"metrics.json")
            with np.load(folder/"trajectories.npz") as f, np.load(folder/"theory.npz") as theory:
                for h in b.horizons:
                    stats,_ = trajectory_metrics(f["paths"],theory["probabilities"],theory["mean"],theory["stationary"],h)
                    require(stats==reference["horizons"][str(h)], "Reference metrics")
        require(len(references)==len(starts(r)) and len(common)==1,"Missing shared comparisons")
        record.update(complete=True, paths=record["batches"]*b.rollouts, reference_starts=len(references))
    except Exception as exc:
        record["errors"].append(repr(exc))
        raise
    finally:
        write_json(root/"integrity_audit.json",record)
