"""Invariants of the curated tier-3 OTC table (data/otc_reference)."""

import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data" / "otc_reference"
TABLES = (DATA / "otc_symptom_groups_v1.json", DATA / "otc_symptom_groups_v2.json")
FORBIDDEN = ("mycin", "cillin", "cycline", "floxacin", "cef", "sulfa", "neomycin",
             "ibuprofen", "naproxen", "aspirin", "loperamide", "famotidine")


@pytest.fixture(params=TABLES, ids=lambda p: p.stem)
def table_path(request):
    return request.param


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_allowed_ingredient_cites_both_sources(table_path):
    for group in _load(table_path)["groups"]:
        for item in group["allowed"]:
            assert item["fda"].startswith("M0"), item
            assert item["tt07"], item
            assert item["name_vi"] and item["route"], item


def test_no_forbidden_ingredient_is_allowed(table_path):
    for group in _load(table_path)["groups"]:
        for item in group["allowed"]:
            name = item["ingredient"].casefold()
            assert not any(bad in name for bad in FORBIDDEN), name


def test_allowed_and_excluded_do_not_overlap_within_a_group(table_path):
    for group in _load(table_path)["groups"]:
        allowed = {i["ingredient"].casefold() for i in group["allowed"]}
        excluded = {i["ingredient"].casefold() for i in group["excluded"]}
        assert not allowed & excluded, group["id"]


def test_groups_without_ingredients_say_so(table_path):
    for group in _load(table_path)["groups"]:
        if not group["allowed"]:
            assert group.get("self_care_only"), group["id"]


def test_notice_and_legal_status_are_present(table_path):
    table = _load(table_path)
    assert "dược sĩ hoặc bác sĩ" in table["mandatory_notice_vi"]
    assert "01/07/2025" in table["legal_status"]["tt_07_2017"]


def test_v2_has_matching_cautions_and_doctor_signs():
    table = _load(TABLES[1])
    keys = set(table["condition_words_vi"])
    for group in table["groups"]:
        assert group["match"]["en"] and group["match"]["vi"], group["id"]
        assert group["see_doctor_if_vi"], group["id"]
        for item in group["allowed"]:
            assert all(c["condition"] in keys and c["fda"] for c in item["ask_doctor_if"]), item
    # generic words that would match dangerous complaints (chest/abdominal pain, rashes)
    pain = next(g for g in table["groups"] if g["id"] == "pain_fever")
    assert "pain" not in pain["match"]["en"] and "ache" not in pain["match"]["en"]
    assert all("rash" not in g["match"]["en"] for g in table["groups"])
