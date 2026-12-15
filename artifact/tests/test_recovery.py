import unittest

from bp_wsp.recovery import candidate_rows,fingerprint_groups,ml_results,ratio


class RecoveryTests(unittest.TestCase):
    def row(self,metric,filename='mlO_stm_nc1.csv',value='100'):
        return {'Filename':filename,'Application Metric':metric,'Performance':value}

    def trial(self,id,scenario,profile='resnet50-onnxruntime',queries=100,peer=False):
        line=f'--RESULTS:TestScenario.SingleStream qps=1.00, mean=1.0, time=100.0, acc=74%, queries={queries}'
        ml=dict(workload_conf=dict(workload_name='mlperf',cluster=['nc1'],parameters={'profile':profile}),
                workload_record={'logs':[{'test_MlPerf_worker_0':line+'\nENDING RUN AT 2024-03-26 12:05:00 PM'}]})
        items={'ml':ml}
        if peer:
            items['stm']=dict(workload_conf=dict(workload_name='marketing-campaign',cluster=['nc1']),
                              workload_record=dict(starting_timestamp='2024-03-26T12:03:00Z',
                                                   ending_timestamp='2024-03-26T12:06:00Z',logs=[]))
        return dict(run_id=id,source=id+'.json',scenario=scenario,trial_id=0,timestamp='2024-03-26T12:03:00Z',items=items)

    def test_trial_counter_and_window(self):
        w=self.trial('p','mlO_nc1')['items']['ml']
        m,=ml_results(w)
        self.assertEqual((m['queries'],m['value'],m['seconds']), (100,1,100))
        self.assertEqual(m['start'],'2024-03-26T12:03:20')

    def test_same_application_two_metrics_do_not_qualify(self):
        f=[self.row('stm_latency.csv','stm_svm_nc1.csv'),self.row('stm_tuples.csv','stm_svm_nc1.csv')]
        self.assertEqual(fingerprint_groups(f),{})

    def test_matching_isolated_runtime_and_ambiguous_lineage(self):
        co=self.trial('b','mlO_stm_nc1',peer=True)
        solo=self.trial('a','mlO_nc1',queries=80)
        groups=fingerprint_groups([self.row('ml.csv'),self.row('stm_latency.csv')])
        export={('ml.csv','mlO_nc1'):'80'}
        records={'mlO_stm_nc1':[co],'mlO_nc1':[solo]}
        candidates,matched=candidate_rows(groups,records,export)
        self.assertEqual([r['grade'] for r in candidates],['B','C'])
        self.assertAlmostEqual(matched[0]['signed_degradation'],-.25)
        solo['items']['ml']['workload_conf']['parameters']['profile']='resnet50-tf'
        self.assertFalse(candidate_rows(groups,records,export)[1])
        records['mlO_stm_nc1'].append(self.trial('duplicate-token','mlO_stm_nc1',peer=True))
        self.assertIn('No unique raw observation',candidate_rows(groups,records,export)[0][0]['reason'])

    def test_signed_degradation(self):
        self.assertEqual(ratio(4,3,True),-.25)
        self.assertEqual(ratio(4,4,False),0)
        with self.assertRaises(ValueError):
            ratio(0,1,False)
