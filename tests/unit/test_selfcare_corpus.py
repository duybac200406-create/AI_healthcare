from datetime import datetime, timezone

from ai_healthcare.schemas.document import MedicalDocument
from scripts.build_selfcare_corpus import extract
from scripts.index_knowledge_corpus import _validate_selfcare

PAGE = """<html><body><nav><a>Home</a></nav>
<main>
<ul><li>Home</li><li>Health Information</li><li>Treatment</li></ul>
<h1>Treatment for Constipation</h1>
<p>You can most often treat your constipation at home by doing the following things that help many people.</p>
<ul><li>eating more fiber</li><li>drinking plenty of liquids</li></ul>
<script>var x = 1;</script>
<p>Share</p>
</main><footer>Contact us</footer></body></html>"""


def test_extract_keeps_main_text_and_drops_breadcrumbs_and_scripts():
    text = extract(PAGE)
    assert text.splitlines() == [
        "Treatment for Constipation",
        "You can most often treat your constipation at home by doing the following things that help many people.",
        "- eating more fiber",
        "- drinking plenty of liquids",
    ]


def _doc(**overrides):
    fields = dict(
        document_id="doc_selfcare_test", title="Test", source_type="public_health_guidance",
        source_name="NIDDK, National Institutes of Health",
        source_url="https://www.niddk.nih.gov/health-information/x",
        retrieved_at=datetime.now(timezone.utc), language="en",
        license="Public domain – U.S. federal government work; attribution required: Source: NIDDK.",
        content="Drink plenty of liquids. " * 60,
    )
    fields.update(overrides)
    return MedicalDocument(**fields)


def test_selfcare_validator_accepts_an_approved_page():
    assert _validate_selfcare(_doc()) == []


def test_selfcare_validator_rejects_unapproved_host_and_us_numbers():
    assert "source host not approved" in _validate_selfcare(_doc(source_url="https://example.com/x"))
    assert "contains a US phone number" in _validate_selfcare(_doc(content="Call 911 now. " * 100))
