import numpy as np

import sensors


def test_parse_and_resample_ts_file(tmp_path):
    p = tmp_path / "toy.ts"
    p.write_text("#comment\n@problemName toy\n@data\n1,2,3,4:5,6,7,8:a\n9,8,7,6:1,2,3,4:b\n")
    series, labels = sensors._parse(str(p))
    assert labels == ["a", "b"] and len(series[0]) == 2          # two channels
    v = sensors._resample(series[0][0], 8)
    assert len(v) == 8 and abs(v.mean()) < 1e-9 and abs(v.std() - 1) < 1e-9


def test_resample_handles_missing_values_and_flat_signals():
    ch = np.array([1.0, np.nan, 3.0, 3.0])
    assert not np.isnan(sensors._resample(ch, 5)).any()
    assert np.allclose(sensors._resample(np.ones(10), 4), 0.0)
