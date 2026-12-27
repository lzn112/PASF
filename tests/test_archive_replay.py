from pathlib import Path
import shutil
import pandas as pd
import pytest
from scripts.analyze_pasf_oracle_reliability import load_archive

ARCHIVE = Path(__file__).resolve().parents[1]/'runs/pasf_oracle_reliability_20260830'

def copy_inputs(tmp_path):
    for name in ('reliability_by_seed_recording.csv','oracle_by_seed_recording.csv'):
        shutil.copy2(ARCHIVE/name,tmp_path/name)

def test_locked_archive_has_complete_cohort():
    per_seed, oracle, _ = load_archive(ARCHIVE)
    assert len(per_seed)==2*5*740
    assert len(oracle)==2*740

def test_dropping_recording_from_every_seed_is_rejected(tmp_path):
    copy_inputs(tmp_path)
    path = tmp_path/'reliability_by_seed_recording.csv'
    data = pd.read_csv(path)
    first = data.iloc[0]
    mask = (data.backbone==first.backbone)&(data.target==first.target)&(data.recording_id==first.recording_id)
    data[~mask].to_csv(path,index=False)
    with pytest.raises(ValueError,match='Incomplete archive'):
        load_archive(tmp_path)

def test_dropping_ineligible_oracle_recording_is_rejected(tmp_path):
    copy_inputs(tmp_path)
    path = tmp_path/'oracle_by_seed_recording.csv'
    data = pd.read_csv(path)
    data.drop(data.index[~data.oracle_eligible][0]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='all recordings'):
        load_archive(tmp_path)
