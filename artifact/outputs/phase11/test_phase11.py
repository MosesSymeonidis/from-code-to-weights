import unittest

import torch


class PortTest(unittest.TestCase):
    def test_all_categories_and_policies_in_both_cpu_precisions(self):
        from prepare import bundle
        from benchmark import check, make_runner

        torch.set_num_threads(1)
        data = bundle(((4, 4),), 3)
        for model in data['models']:
            group = data['groups'][model['policy']][0]
            for dtype in (torch.float32, torch.float64):
                with self.subTest(model=model['name'], dtype=dtype):
                    run, args = make_runner(model, group, 3, 'cpu', dtype)
                    self.assertIsNone(check(run, args, model, group, 3))


if __name__ == '__main__':
    unittest.main()
