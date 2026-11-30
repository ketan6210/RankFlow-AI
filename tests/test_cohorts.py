from src.eval.full_catalog import cohort
from src.eval.official_mind import history_cohort

def test_cold_medium_warm_boundaries():
    for fn in (cohort,history_cohort):
        assert fn(0)=="cold" and fn(4)=="cold"
        assert fn(5)=="medium" and fn(19)=="medium"
        assert fn(20)=="warm"
