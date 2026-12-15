"""Regression gates for matched outputs and timing contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import torch


class ControlledTest(unittest.TestCase):
    def test_encoder_matches_every_frozen_tensor(self):
        from controlled import Neural

        root = Path(__file__).resolve().parent
        raw = json.loads((root/'scenarios.json').read_text())
        saved = torch.load(root.parent/'phase11/scenarios.pt',weights_only=True)
        group = next(g for g in saved['groups']['4c'] if g['n']==g['m']==32)
        neural = Neural(raw['arch'],raw['weights'],'cpu')
        (static,recurrent,order),_ = neural.prepare(raw['cases'])
        for index,(item,original) in enumerate(zip(raw['cases'],group['items'])):
            self.assertEqual(item['name'],original['name'])
            self.assertEqual(order[index].tolist(),[*original['order'],original['order'][-1]])
            for packed,record in zip((static,recurrent),original['synth']):
                for actual,expected in zip(packed,record.values()):
                    torch.testing.assert_close(actual[index],expected,rtol=0,atol=0)

    def test_exact_trace_and_matched_boundaries(self):
        from controlled import C, Neural, measure

        root = Path(__file__).resolve().parent
        data = json.loads((root/'scenarios.json').read_text())
        items = data['cases']
        with tempfile.TemporaryDirectory() as directory:
            c = C(root.parent/'phase11/conventional.c', Path(directory)/'advance.so')
            neural = Neural(data['arch'],data['weights'],'cpu')
            for engine in (c,neural):
                prepared,_ = engine.prepare(items)
                for mode in ('prepared','end_to_end','trace'):
                    with self.subTest(engine=type(engine).__name__,mode=mode):
                        result,times = measure(engine,items,mode,prepared)
                        expected = [i['gold'] if mode=='trace' else i['gold'][-1] for i in items]
                        self.assertEqual(json.loads(json.dumps(result)),expected)
                        self.assertEqual(times['total_ns'],sum(v for k,v in times.items() if k!='total_ns'))
                        if mode=='prepared':
                            self.assertEqual(times['encoding_ns']+times['decode_ns'],0)
                        if mode!='trace':
                            self.assertEqual(times['trace_capture_ns']+times['trace_assembly_ns'],0)
