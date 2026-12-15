"""Accounts, sessions, profiles and conversations (contract: docs/architecture/profile_and_auth_contract_v1.md)."""

from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.schemas.profile import MedicalProfile, ProfileItem
from ai_healthcare.web.store import AppStore, AuthError


@pytest.fixture
def store(tmp_path):
    return AppStore(tmp_path / "app.sqlite3")


# ------------------------------------------------------------------ auth
def test_register_login_and_session_roundtrip(store):
    user = store.register("lan.anh", "matkhau123", "Lan Anh")
    assert user.username == "lan.anh" and user.display_name == "Lan Anh"
    logged = store.authenticate("LAN.ANH", "matkhau123")  # usernames are case-insensitive
    token = store.create_session(logged.id)
    assert store.user_for_session(token).id == user.id
    store.delete_session(token)
    assert store.user_for_session(token) is None


def test_password_is_hashed_not_stored(store, tmp_path):
    store.register("minh", "bimat-rat-dai", "Minh")
    raw = (tmp_path / "app.sqlite3").read_bytes()
    assert b"bimat-rat-dai" not in raw


def test_session_token_is_stored_only_as_a_hash(store, tmp_path):
    user = store.register("hoa", "matkhau123", "Hoa")
    token = store.create_session(user.id)
    assert token.encode() not in (tmp_path / "app.sqlite3").read_bytes()


@pytest.mark.parametrize("username,password", [
    ("ab", "matkhau123"),            # too short
    ("có dấu", "matkhau123"),        # not allowed characters
    ("hop.le", "ngan"),              # password too short
])
def test_invalid_registration_is_rejected(store, username, password):
    with pytest.raises(AuthError):
        store.register(username, password, "Tên")


def test_duplicate_username_is_rejected(store):
    store.register("trung", "matkhau123", "A")
    with pytest.raises(AuthError):
        store.register("TRUNG", "matkhau456", "B")


def test_wrong_user_and_wrong_password_give_the_same_message(store):
    store.register("khanh", "matkhau123", "Khanh")
    with pytest.raises(AuthError) as wrong_password:
        store.authenticate("khanh", "sai-mat-khau")
    with pytest.raises(AuthError) as wrong_user:
        store.authenticate("khong-co", "matkhau123")
    assert str(wrong_password.value) == str(wrong_user.value)


def test_repeated_failures_lock_the_account_for_a_while(store):
    store.register("binh", "matkhau123", "Binh")
    for _ in range(5):
        with pytest.raises(AuthError):
            store.authenticate("binh", "sai")
    with pytest.raises(AuthError) as locked:
        store.authenticate("binh", "matkhau123")  # right password, still locked
    assert "thử lại sau" in str(locked.value)


def test_expired_session_is_rejected(store):
    user = store.register("an.nh", "matkhau123", "An")
    token = store.create_session(user.id, ttl=timedelta(seconds=-1))
    assert store.user_for_session(token) is None


# --------------------------------------------------------------- profile
def test_profile_roundtrip_and_isolation(store):
    a = store.register("user.a", "matkhau123", "A")
    b = store.register("user.b", "matkhau123", "B")
    profile = MedicalProfile(sex="nữ", pregnant=True,
                             allergies=(ProfileItem(text="penicillin", term="penicillin", rxcui="70618"),))
    store.save_profile(a.id, profile)
    assert store.get_profile(a.id) == profile
    assert store.get_profile(b.id) == MedicalProfile()


def test_profile_validation():
    with pytest.raises(ValidationError):
        MedicalProfile(sex="nam", pregnant=True)
    with pytest.raises(ValidationError):
        MedicalProfile(date_of_birth=date.today() + timedelta(days=1))
    with pytest.raises(ValidationError):
        ProfileItem(text="x", term="amoxicillin", rxcui=None)  # resolved needs both
    with pytest.raises(ValidationError):
        MedicalProfile(allergies=tuple(ProfileItem(text=f"t{i}") for i in range(21)))


def test_age_in_months():
    today = date(2026, 12, 2)
    assert MedicalProfile(date_of_birth=date(2026, 10, 15)).age_months(today) == 1
    assert MedicalProfile(date_of_birth=date(1990, 12, 3)).age_months(today) // 12 == 35
    assert MedicalProfile().age_months(today) is None


# --------------------------------------------------------- conversations
def test_conversations_persist_across_store_instances_and_are_isolated(tmp_path):
    path = tmp_path / "app.sqlite3"
    store = AppStore(path)
    a = store.register("chu.a", "matkhau123", "A")
    b = store.register("chu.b", "matkhau123", "B")
    conv = store.create_conversation(a.id, "medication")
    state = ConversationState.new(conv.id)
    store.save_conversation(a.id, conv.id, state=state, title="Paracetamol",
                            messages=[{"role": "user", "text": "Paracetamol?"}])

    reopened = AppStore(path)
    loaded = reopened.get_conversation(a.id, conv.id)
    assert loaded.title == "Paracetamol" and loaded.state == state
    assert loaded.messages == [{"role": "user", "text": "Paracetamol?"}]
    assert reopened.get_conversation(b.id, conv.id) is None
    assert [c.id for c in reopened.list_conversations(a.id)] == [conv.id]
    assert reopened.list_conversations(b.id) == []
    assert reopened.delete_conversation(b.id, conv.id) is False
    assert reopened.delete_conversation(a.id, conv.id) is True
