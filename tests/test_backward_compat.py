"""
Integration tests: a User row stored with the OLD single-embedding format
must keep working after the V2 multi-sample enrollment changes — both
for load_registered_faces() and for actual matching via
identify_best_match(). Uses small synthetic vectors, never real face data.
"""
import json

import numpy as np

from conftest import vision_app
from enrollment import identify_best_match, serialize_embeddings


def test_legacy_single_embedding_user_loads_correctly(app_context):
    legacy_vector = [0.1] * 128
    user = vision_app.User(nama="LegacyUser", encoding=json.dumps(legacy_vector))
    vision_app.db.session.add(user)
    vision_app.db.session.commit()

    vision_app.load_registered_faces()
    assert "LegacyUser" in vision_app.known_face_names
    idx = vision_app.known_face_names.index("LegacyUser")
    embeddings = vision_app.known_face_encodings[idx]
    assert len(embeddings) == 1
    assert np.allclose(embeddings[0], legacy_vector)


def test_v2_multi_embedding_user_loads_correctly(app_context):
    embeddings_in = [np.array([0.1] * 128), np.array([0.2] * 128), np.array([0.3] * 128)]
    user = vision_app.User(nama="V2User", encoding=serialize_embeddings(embeddings_in))
    vision_app.db.session.add(user)
    vision_app.db.session.commit()

    vision_app.load_registered_faces()
    idx = vision_app.known_face_names.index("V2User")
    loaded = vision_app.known_face_encodings[idx]
    assert len(loaded) == 3
    assert np.allclose(loaded[2], [0.3] * 128)


def test_legacy_and_v2_users_both_matchable_together(app_context):
    legacy_vec = [0.0] * 128
    v2_vecs = [np.array([5.0] * 128), np.array([5.1] * 128)]

    vision_app.db.session.add(vision_app.User(nama="Legacy", encoding=json.dumps(legacy_vec)))
    vision_app.db.session.add(vision_app.User(nama="V2Person", encoding=serialize_embeddings(v2_vecs)))
    vision_app.db.session.commit()

    vision_app.load_registered_faces()

    # A query close to the legacy user's single embedding should match them
    query_near_legacy = np.array([0.01] * 128)
    name, dist = identify_best_match(vision_app.known_face_names, vision_app.known_face_encodings, query_near_legacy)
    assert name == "Legacy"

    # A query close to one of the V2 user's references should match them
    query_near_v2 = np.array([5.05] * 128)
    name, dist = identify_best_match(vision_app.known_face_names, vision_app.known_face_encodings, query_near_v2)
    assert name == "V2Person"
