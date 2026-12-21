import json, numpy as np
from joins import join, score
def test_rule_on_marked_legs():
    """The joining rule against hand-marked photos; no picture needed."""
    D = json.load(open('examples/joins.json')); right = wrong = n = 0
    for d in D['dev'] + D['test']:
        t = [np.array(l, float) for l in d['legs']]; s = score(t, join(t, d['width']), t, d['joins'], d['width']); right += s['right']; wrong += s['wrong']; n += len(d['joins'])
    assert (right, wrong, n) == (43, 2, 47)
def test_rule_either_way_up():
    d = json.load(open('examples/joins.json'))['dev'][0]; t = [np.array(l, float) for l in d['legs']]; f = [-x for x in t]
    assert {frozenset([x[:2], x[2:]]) for x in join(t, 12)} == {frozenset([x[:2], x[2:]]) for x in join(f, 12)}
