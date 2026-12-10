"""Invariants of the curated tier-3 OTC table (data/otc_reference)."""

import json
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "data" / "otc_reference" / "otc_symptom_groups_v1.json"
FORBIDDEN = ("mycin", "cillin", "cycline", "floxacin", "cef", "sulfa", "neomycin",
             "ibuprofen", "naproxen", "aspirin", "loperamide", "famotidine")


def _table():
    return json.loads(TABLE.read_text(encoding="utf-8"))


def test_every_allowed_ingredient_cites_both_sources():
    for group in _table()["groups"]:
        for item in group["allowed"]:
            assert item["fda"].startswith("M0"), item
            assert item["tt07"], item
            assert item["name_vi"] and item["route"], item


def test_no_forbidden_ingredient_is_allowed():
    for group in _table()["groups"]:
        for item in group["allowed"]:
            name = item["ingredient"].casefold()
            assert not any(bad in name for bad in FORBIDDEN), name


def test_allowed_and_excluded_do_not_overlap_within_a_group():
    for group in _table()["groups"]:
        allowed = {i["ingredient"].casefold() for i in group["allowed"]}
        excluded = {i["ingredient"].casefold() for i in group["excluded"]}
        assert not allowed & excluded, group["id"]


def test_groups_without_ingredients_say_so():
    for group in _table()["groups"]:
        if not group["allowed"]:
            assert group.get("self_care_only"), group["id"]


def test_notice_and_legal_status_are_present():
    table = _table()
    assert "dược sĩ hoặc bác sĩ" in table["mandatory_notice_vi"]
    assert "01/07/2025" in table["legal_status"]["tt_07_2017"]
