import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from core.common import array_hash
from core.model import initialize, PositionTokenLookup
from core.training import architecture_for, load_final, train, window_loss
from core.generation import generate
from phase3.mixtures import build_data, describe
from phase3.protocol import Run as Legacy
from width_study.protocol import BUDGETS, WIDTHS, manifest, runs


class WidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_design(self):
        m = manifest("formal")
        self.assertEqual(len(set(r["run_id"] for r in m["runs"])), 24)
        self.assertEqual(m["planned_transitions"], 1224000000)
        self.assertEqual(m["tokens_per_model"], 1000000)
        with self.assertRaises(ValueError):
            replace(runs("smoke")[0], width=18)

    def test_matched_data(self):
        seen = {}
        for run in runs("formal"):
            data, _ = build_data(run, BUDGETS["formal"])
            hashes = {key: array_hash(v) for key,v in data.items()}
            key = (run.component, run.seed)
            self.assertEqual(seen.setdefault(key, hashes), hashes)
            if run.width == 16:
                reference = Legacy("3A", run.mixture_tenths, None, run.seed, run.mode)
                old, _ = build_data(reference, BUDGETS["formal"])
                for split in data:
                    np.testing.assert_array_equal(data[split], old[split])
        self.assertEqual(len(seen), 6)

    def test_baseline_equivalence(self):
        run = next(r for r in runs("formal") if r.width == 16)
        previous = Legacy("3A", 0, None, run.seed, run.mode)
        a,b = [initialize(r, torch.device("cpu"), torch.float64) for r in (run, previous)]
        for k,w in a.state_dict().items():
            self.assertTrue(torch.equal(w, b.state_dict()[k]))

    def exercise(self, name):
        device, dtype = torch.device(name), torch.float64
        budget = BUDGETS["smoke"]
        for run in runs("smoke")[:4]:
            with self.subTest(width=run.width), TemporaryDirectory() as tmp:
                d = Path(tmp)
                net = initialize(run, device, dtype)
                self.assertEqual(net.fc1.out_features, 4*run.width)
                self.assertEqual(architecture_for(run)["head_dim"], run.width//4)
                self.assertEqual(sum(p.numel() for p in net.parameters()), run.parameters)
                data,members = build_data(run,budget)
                meta = describe(run,data,members)
                ids = torch.as_tensor(data["train"],device=device,dtype=torch.long)
                window_loss(net,ids,backward=True)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertIsNone(train(d,run,budget,data,meta,device,dtype,{},max_updates=2))
                wrong = replace(run,width=WIDTHS[(WIDTHS.index(run.width)+1)%4])
                with self.assertRaises(ValueError):
                    train(d,wrong,budget,data,meta,device,dtype,{})
                train(d,run,budget,data,meta,device,dtype,{})
                loaded = load_final(d,run,meta,device,dtype)
                with self.assertRaises(ValueError):
                    load_final(d,wrong,meta,device,dtype)
                lookup = PositionTokenLookup(loaded)
                for t in (1,5,run.context):
                    x = ids[:,:t]
                    torch.testing.assert_close(loaded(x)[:,-1],lookup(x),atol=1e-11,rtol=0)
                paths = generate(lookup,0,8,13,42)
                np.testing.assert_array_equal(paths,generate(lookup,0,8,13,42))
                self.assertTrue(np.any(np.abs(np.diff(paths.astype(int))) != 1))

    def test_cpu(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.exercise("cuda")
