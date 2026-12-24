import check

def test_each_fabric_goes_to_its_reader():
    assert check.reader(None) == 'faults' and check.reader('k2, p2 / p2, k2') == 'written' and check.reader('k2, yo, k2tog / p4') == 'chart'
    assert check.reader('p2, c4f, p2 / k2, p4, k2') == check.reader('k1, sl1 wyif / p2') == check.reader('round: k2, yo, k2tog / k4') == check.reader('p2, c4f, yo, k2tog / p6, k2') == 'cables'
