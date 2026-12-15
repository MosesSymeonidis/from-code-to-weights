import sqlite3

import numpy as np

from dataset import prepare, fixture
from scenarios import generate, pack_dense, penalty_witness
from engines import engine, models


def test_preprocess_resume(tmp_path):
    source = tmp_path / 'trace.db'
    with sqlite3.connect(source) as db:
        db.execute('create table arbitrary (vmId, tenantId, vmTypeId, priority, starttime, endtime)')
        db.execute('create table flavors (id, vmTypeId, machineId, core, memory)')
        db.executemany('insert into arbitrary values (?,0,1,0,?,NULL)', [(i, i / 10) for i in range(32)])
        db.execute('insert into flavors values (1,1,1,0.07,0.2)')
    payload = prepare(source, tmp_path / 'cache', 2, 2, 4)
    assert payload == prepare(source, tmp_path / 'cache', 2, 2, 4)
    assert len({r[1] for group in payload['cohorts'] for lane in group for r in lane}) == 16


def test_placement(tmp_path):
    specs = fixture(1, 3, 16)['cohorts'][0]
    for policy in ('B', 'C'):
        items = [generate(rows, 16, policy, seed, case_index=i) for i, (seed, rows) in enumerate(enumerate(specs))]
        expected = engine('python', policy, items, 'cpu').trace()
        assert {lane[-1][2] for lane in expected} == {'done', 'dead_end'}
        for name in ['c', 'torch', *models(policy)]:
            observed = engine(name, policy, items, 'cpu', build_dir=tmp_path).trace()
            assert observed == expected, name
        assert pack_dense(items[-1], frozen=True)[0].dtype == np.float32


def test_penalty_rank(tmp_path):
    for n, s2_agrees in ((33, True), (34, False)):
        items = [penalty_witness(n, 2)]
        expected = engine('python', 'C', items, 'cpu').trace()
        assert expected[0][-1][2] == 'done'
        for name, agrees in [('c', True), ('torch', True), ('C2-1', s2_agrees), ('C3-1', True)]:
            observed = engine(name, 'C', items, 'cpu', build_dir=tmp_path).trace()
            assert (observed == expected) == agrees, (n, name)
            if agrees:
                assert observed[0][-2] == observed[0][-1]


if __name__ == '__main__':
    from pathlib import Path
    from tempfile import TemporaryDirectory
    for test in (test_preprocess_resume, test_placement, test_penalty_rank):
        with TemporaryDirectory() as directory:
            test(Path(directory))
        print(f'{test.__name__} passed')
