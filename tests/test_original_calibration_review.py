import json

import pytest

from scripts.ch09 import verified_calibration_cases


def test_original_calibration_requires_review_and_excludes_conflicts(tmp_path):
    cases = [
        {"id": "A1", "dataset_version": "python-original-20261029", "should_refuse": False},
        {"id": "D1", "dataset_version": "python-original-20261029", "should_refuse": True},
        {"id": "A2", "dataset_version": "python-original-20261029", "should_refuse": False},
    ]
    review = tmp_path / "review.json"
    with pytest.raises(ValueError, match="尚无阈值复核标注"):
        verified_calibration_cases(cases, review)
    review.write_text(json.dumps({"A1": {"status": "verified", "should_refuse": False},
                                  "D1": {"status": "verified", "should_refuse": True},
                                  "A2": {"status": "conflict", "should_refuse": False}}))
    assert [case['id'] for case in verified_calibration_cases(cases, review)] == ['A1', 'D1']
    review.write_text(json.dumps({"A1": {"status": "verified", "should_refuse": True}}))
    with pytest.raises(ValueError, match="与原题不一致"):
        verified_calibration_cases(cases, review)


def test_existing_calibration_dataset_remains_usable(tmp_path):
    cases = [{"id": "old", "dataset_version": "pet300-v2", "should_refuse": False}]
    assert verified_calibration_cases(cases, tmp_path / "absent.json") == cases
