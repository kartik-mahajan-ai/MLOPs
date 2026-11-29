from mp088.monitor import should_promote


def test_promote_when_exactly_10_percent_better():
    assert should_promote(10.0, 9.0) is True


def test_keep_when_only_9_percent_better():
    assert should_promote(10.0, 9.1) is False


def test_keep_when_v2_is_worse():
    assert should_promote(10.0, 11.0) is False
