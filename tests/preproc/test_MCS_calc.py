from src.preproc.MCS_calc import MCSBatchRun

import time
import pickle
import pytest

"""""""""
m1 = Chem.MolFromSmiles()
m2 = Chem.MolFromSmiles()

m3 = Chem.MolFromSmiles()
m4 = Chem.MolFromSmiles()

m5 = Chem.MolFromSmiles()
m6 = Chem.MolFromSmiles()




"""""""""

class TestMCSBatchRun:
    def test_construct(self):
        mcs_batch_run = MCSBatchRun('test_run_space/save_mcs.pkl')

    def test_run(self):
        s1 = 'c1ccccc1'
        s2 = 'c1ccccc1OO'
        s3 = 'CCOC'
        s4 = 'CC'
        s5 = 'C1CC(ON)CC1'
        s6 = 'C1CC(O)CC(O)1'

        mcs_batch_run = MCSBatchRun('test_run_space/save_mcs.pkl')
        mcs_batch_run.run(
            [(s1, s2), (s3, s4), (s5, s6)],
            timeout=10,
            num_workers=2
        )

        with open('test_run_space/save_mcs.pkl', 'rb') as f:
            save_file_data = pickle.load(f)

        assert (s1,s2) in save_file_data
        assert (s3,s4) in save_file_data
        assert (s5,s6) in save_file_data

        smarts1 = "[#6]1:&@[#6]:&@[#6]:&@[#6]:&@[#6]:&@[#6]:&@1"
        smarts2 = "[#6&!R]-&!@[#6&!R]"
        smarts3 = "[#6]1-&@[#6]-&@[#6](-&@[#6]-&@[#6]-&@1)-&!@[#8&!R]"

        assert save_file_data[(s1, s2)][0] == smarts1
        assert save_file_data[(s3, s4)][0] == smarts2
        assert save_file_data[(s5, s6)][0] == smarts3

    def test_run_irregular_run_times(self, monkeypatch): 
        s1 = 'c1ccccc1'
        s2 = 'c1ccccc1OO'
        s3 = 'CCOC'
        s4 = 'CC'
        s5 = 'C1CC(ON)CC1'
        s6 = 'C1CC(O)CC(O)1'

        def run_mcs_pair_mock(my_self, smile1, smile2, timeout):
            run_times = {
                (s1, s2): 5,
                (s3, s4): 2,
                (s5, s6): 1
            }
            run_time = run_times[(smile1, smile2)]
            if run_time < timeout:
                time.sleep(run_time)
                return 'Success SMARTS', run_time
            else:
                time.sleep(timeout)
                return None, timeout

        monkeypatch.setattr(MCSBatchRun, 'run_MCS_pair', run_mcs_pair_mock)

        mcs_batch_run = MCSBatchRun('test_run_space/save_mcs.pkl', disk_write_period=1)
        start_time = time.time()
        mcs_batch_run.run(
            [(s1, s2), (s3, s4), (s5, s6)],
            timeout=10,
            num_workers=2
        )
        total_time = time.time() - start_time

        assert abs(total_time - 5) < 0.1

        with open('test_run_space/save_mcs.pkl', 'rb') as f:
            save_file_data = pickle.load(f)

        assert (s1,s2) in save_file_data
        assert (s3,s4) in save_file_data
        assert (s5,s6) in save_file_data

        assert save_file_data[(s1, s2)][0] == 'Success SMARTS'
        assert save_file_data[(s3, s4)][0] == 'Success SMARTS'
        assert save_file_data[(s5, s6)][0] == 'Success SMARTS'

        assert abs(save_file_data[(s1, s2)][1] - 5) < 0.1
        assert abs(save_file_data[(s3, s4)][1] - 2) < 0.1
        assert abs(save_file_data[(s5, s6)][1] - 1) < 0.1

    def test_run_irregular_run_times_with_timeout(self, monkeypatch): 
        s1 = 'c1ccccc1'
        s2 = 'c1ccccc1OO'
        s3 = 'CCOC'
        s4 = 'CC'
        s5 = 'C1CC(ON)CC1'
        s6 = 'C1CC(O)CC(O)1'

        def run_mcs_pair_mock(my_self, smile1, smile2, timeout):
            run_times = {
                (s1, s2): 5,
                (s3, s4): 2,
                (s5, s6): 1
            }
            run_time = run_times[(smile1, smile2)]
            if run_time < timeout:
                time.sleep(run_time)
                return 'Success SMARTS', run_time
            else:
                time.sleep(timeout)
                return None, timeout

        monkeypatch.setattr(MCSBatchRun, 'run_MCS_pair', run_mcs_pair_mock)

        mcs_batch_run = MCSBatchRun('test_run_space/save_mcs.pkl', disk_write_period=1)
        start_time = time.time()
        mcs_batch_run.run(
            [(s1, s2), (s3, s4), (s5, s6)],
            timeout=4,
            num_workers=2
        )
        total_time = time.time() - start_time

        assert abs(total_time - 4) < 0.1

        with open('test_run_space/save_mcs.pkl', 'rb') as f:
            save_file_data = pickle.load(f)

        assert (s1,s2) in save_file_data
        assert (s3,s4) in save_file_data
        assert (s5,s6) in save_file_data

        assert save_file_data[(s1, s2)][0] == None
        assert save_file_data[(s3, s4)][0] == 'Success SMARTS'
        assert save_file_data[(s5, s6)][0] == 'Success SMARTS'

        assert abs(save_file_data[(s1, s2)][1] - 4) < 0.1
        assert abs(save_file_data[(s3, s4)][1] - 2) < 0.1
        assert abs(save_file_data[(s5, s6)][1] - 1) < 0.1

    def test_run_from_file(self):
        s1 = 'c1ccccc1'
        s2 = 'c1ccccc1OO'
        s3 = 'CCOC'
        s4 = 'CC'
        s5 = 'C1CC(ON)CC1'
        s6 = 'C1CC(O)CC(O)1'

        smarts1 = "[#6]1:&@[#6]:&@[#6]:&@[#6]:&@[#6]:&@[#6]:&@1"
        smarts2 = "[#6&!R]-&!@[#6&!R]"
        smarts3 = "[#6]1-&@[#6]-&@[#6](-&@[#6]-&@[#6]-&@1)-&!@[#8&!R]"

        with open('test_run_space/save_mcs.pkl', 'wb') as f:
            pickle.dump(
                {
                    (s1, s2): (smarts1, 0.1),
                    (s3, s4): (None, 2),
                    (s5, s6): (None, 1)
                },
            f)

        mcs_batch_run = MCSBatchRun('test_run_space/save_mcs.pkl')
        mcs_batch_run.run(
            timeout=10,
            num_workers=2
        )

        with open('test_run_space/save_mcs.pkl', 'rb') as f:
            save_file_data = pickle.load(f)

        assert (s1,s2) in save_file_data
        assert (s3,s4) in save_file_data
        assert (s5,s6) in save_file_data


        assert save_file_data[(s1, s2)][0] == smarts1
        assert save_file_data[(s3, s4)][0] == smarts2
        assert save_file_data[(s5, s6)][0] == smarts3
