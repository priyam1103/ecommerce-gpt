from ecommerce_gpt import category_metrics as cm

EXP = ["H > A > B > C", "H > A > B > C", "H > A > X", "H > D"]
PRED = ["H > A > B > C", "H > A > B > Z", "H > Q > X", "H > D > E"]


def test_level_accuracy_cumulative_and_conditional():
    rows = {r["level"]: r for r in cm.level_accuracy(EXP, PRED)}
    assert rows[2]["cumulative_accuracy"] == 75.0 and rows[2]["first_errors"] == 1
    assert rows[3]["cumulative_denominator"] == 3 and rows[3]["conditional_denominator"] == 2
    assert rows[4]["cumulative_denominator"] == 2 and rows[4]["first_errors"] == 1


def test_prediction_types():
    assert [cm.prediction_type(e, p) for e, p in zip(EXP, PRED)] == [
        "exact_match", "same_parent_error", "different_branch_error", "over_specific"]


def test_one_vs_rest_counts():
    r = cm.one_vs_rest(EXP, PRED, "H > A > B > C")
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 0, 1, 2)


def test_paired_comparison_wins_and_regressions():
    r = cm.paired_comparison([1, 1, 0, 0], [1, 0, 1, 1], n_boot=200)
    assert (r["both_correct"], r["b_only_correct_wins"], r["a_only_correct_regressions"]) == (1, 2, 1)
    assert r["difference_points"] == 25.0
