import numpy as np
import pytest

from chromantis.experiment.source_pairs import historical_pair, simulated_pair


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


def test_simulated_labels_never_cross_seasons_or_change_state_order():
    values = np.arange(2*19*2*3,dtype=float).reshape(2,19,2,3)
    values[1,12,0,1] = np.nan
    data = dict(days=np.datetime64('2021-07-03')+7*np.arange(19),locations=['NY','CA','US'],
                async_pair=values)
    windows,days = simulated_pair(data,['CA','NY'],12,'async_pair')
    assert len(windows)==8
    for i in range(8):
        season,start = divmod(i,4)
        assert days[i]==str(data['days'][start+11])
        np.testing.assert_array_equal(windows[i],values[season,start:start+16][:,:,[1,0]])
