"""Cross-study regression tests executed against the actual original repository."""
import unittest
import torch
import numpy as np
from core import model, training, generation
from phase2a import model as a_model, training as a_train, rollout as a_rollout
from phase2b import model as b_model, training as b_train, rollout as b_rollout
from phase2 import model as legacy_model
from phase2 import protocol as legacy_protocol
from phase2a import protocol as a_protocol
from phase2b import protocol as b_protocol
from phase3 import protocol as p3_protocol

class SharedIntegration(unittest.TestCase):
    def test_single_active_core(self):
        self.assertIs(a_model.Phase2GPT, model.MicroGPT)
        self.assertIs(b_model.Phase2GPT, model.MicroGPT)
        self.assertIs(a_train.train, training.train)
        self.assertIs(b_train.train, training.train)
        self.assertIs(a_rollout.generate, generation.generate)
        self.assertIs(b_rollout.generate, generation.generate)

    def test_protocols_separate_and_unchanged(self):
        a=a_protocol.manifest('formal'); old=legacy_protocol.manifest('formal')
        self.assertEqual(len(a),120)
        self.assertEqual([r.record() for r in a],[r.record() for r in old])
        self.assertEqual(sum(len(b_protocol.manifest(f'study_n{n}_l{l}')) for n in (50,100) for l in (10,100,1000)),90)
        self.assertEqual(len(p3_protocol.manifest('formal')),201)
        self.assertEqual(sum(r.n+1 for r in a),7620)
        self.assertEqual(sum(r.n+1 for r in p3_protocol.manifest('formal')),10251)
        for left,right in zip(a[:2]+a[-2:],old[:2]+old[-2:]):
            data=a_protocol.build_data(left,a_protocol.BUDGETS['smoke'])
            ref=legacy_protocol.build_data(right,legacy_protocol.BUDGETS['smoke'])
            for split in data: np.testing.assert_array_equal(data[split],ref[split])

    def test_seeded_weights_logits_and_sampling_legacy(self):
        for run in a_protocol.manifest('formal')[:6]:
            device=torch.device('cpu'); dtype=torch.float64
            old=legacy_model.initialize(run,device,dtype).eval()
            shared=model.initialize(run,device,dtype).eval()
            for key,value in old.state_dict().items():
                torch.testing.assert_close(value,shared.state_dict()[key],atol=0,rtol=0)
            ids=torch.arange(min(run.context,8)).reshape(1,-1)
            torch.testing.assert_close(old(ids),shared(ids),atol=1e-12,rtol=1e-12)
            original_lookup=legacy_model.PositionTokenLookup(old)
            new_lookup=model.PositionTokenLookup(shared)
            np.testing.assert_array_equal(generation.generate(original_lookup,0,3,12,123),generation.generate(new_lookup,0,3,12,123))

if __name__=='__main__': unittest.main()
