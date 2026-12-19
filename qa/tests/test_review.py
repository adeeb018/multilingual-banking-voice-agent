import hashlib
import json

import pytest

from qa.runner.review import Review, ReviewedObservation, apply_review


def test_review_is_bound_to_report_and_cannot_replace_observed_result():
    source = json.dumps({"cases": [{"case_id": "T", "status": "blocked", "replay": {"status": "completed"},
                                    "assertions": [{"field": "reply_content_matches", "status": "blocked", "expected": True, "observed": None}]}]}).encode()
    observation = ReviewedObservation(case_id="T", field="reply_content_matches", observed=True, evidence="Reviewed reply text.")
    review = Review(report_sha256=hashlib.sha256(source).hexdigest(), reviewer="test reviewer", observations=[observation])
    assert apply_review(source, review)["counts"]["passed"] == 1
    with pytest.raises(ValueError, match="different report"):
        apply_review(source + b" ", review)
    with pytest.raises(ValueError, match="no missing observation"):
        apply_review(source, review.model_copy(update={"observations": [observation, observation]}))


def test_review_does_not_turn_blocked_transport_into_pass():
    source = json.dumps({"cases": [{"case_id": "T", "status": "blocked", "replay": {"status": "blocked"},
                                    "assertions": [{"field": "reply_content_matches", "status": "blocked", "expected": True, "observed": None}]}]}).encode()
    review = Review(report_sha256=hashlib.sha256(source).hexdigest(), reviewer="test reviewer", observations=[
        ReviewedObservation(case_id="T", field="reply_content_matches", observed=True, evidence="Partial reply reviewed.")])
    assert apply_review(source, review)["counts"]["blocked"] == 1
