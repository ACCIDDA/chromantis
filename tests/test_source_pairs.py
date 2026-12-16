import numpy as np
import pytest

from chromantis.experiment.source_pairs import historical_pair


def test_rate_and_lab_pretraining_share_state_weeks_and_exclude_modern_dates():
    dates = np.datetime64('2021-01-02') + 7*np.arange(30)
    v = np.arange(60,dtype=float).reshape(30,2)/100
    panel = dict(dates=dates,locations=['ny','ca'],matched=v.copy(),positivity=v.copy(),flusurv=(1+v)**3)
    panel['positivity'][7,0]=np.nan
    panel['flusurv'][19,1]=np.nan
    def windows(mode):
        return historical_pair(panel,['US','CA','NY'],12,mode)
    lab,days = windows('matched_lab_pair')
    rate,other = windows('matched_rate_pair')
    np.testing.assert_array_equal(days,other)
    np.testing.assert_array_equal(np.isfinite(lab),np.isfinite(rate))
    np.testing.assert_array_equal(lab[:,:,1],rate[:,:,1])
    assert np.isnan(rate[:,:,:,0]).all() and np.isnan(rate[0,7,:,2]).all()
    assert np.isnan(lab[5,14,:,1]).all()
    assert days[0]=='2021-03-20'
    panel['dates'] += 730
    with pytest.raises(ValueError):
        windows('matched_rate_pair')
