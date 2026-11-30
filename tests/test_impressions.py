from pathlib import Path
from src.eval.impressions import parse_impression_items,read_behaviors,validate_disjoint_impressions

def test_impression_candidates_remain_grouped(tmp_path):
    path=tmp_path/"behaviors.tsv";path.write_text("1\tU1\t11/15/2019 10:00:00 AM\tN1 N2\tN3-0 N4-1 N5-0\n2\tU2\t11/15/2019 11:00:00 AM\tN2\tN6-1 N7-0\n")
    rows=list(read_behaviors(path))
    assert len(rows)==2
    assert rows[0].article_ids==("N3","N4","N5")
    assert rows[0].labels==(0,1,0)
    assert rows[1].article_ids==("N6","N7")

def test_source_qualified_impression_ids_do_not_collide(tmp_path):
    train=tmp_path/"train.tsv";dev=tmp_path/"dev.tsv"
    train.write_text("1\tU1\t11/15/2019 10:00:00 AM\tN1\tN2-1 N3-0\n")
    dev.write_text("1\tU2\t11/16/2019 10:00:00 AM\tN4\tN5-1 N6-0\n")
    result=validate_disjoint_impressions(train,dev)
    assert result=={"train_impressions":1,"dev_impressions":1,"source_qualified_overlap":0}

def test_invalid_item_label_rejected():
    try:parse_impression_items("N1-clicked")
    except ValueError:pass
    else:raise AssertionError("invalid labels must fail")
