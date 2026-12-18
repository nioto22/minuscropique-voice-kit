"""Hallucination filter, dedup, confidence, keyterms.

Cases ported from the watcher's test/transcription.test.py, sections 2 to 5.
"""

import pytest

from minuscropique_ai_kit.voice.stt import Config, keyterms, postprocess
from minuscropique_ai_kit.voice.stt.schema import Segment


def segment(text, **kwargs):
    defaults = dict(index=0, start_ms=0, end_ms=2000)
    defaults.update(kwargs)
    return Segment(text=text, **defaults)


def test_normalize_strips_accents_and_punctuation():
    assert (postprocess.normalize("Sous-titres réalisés par la communauté d'Amara.org")
            == "sous titres realises par la communaute d amara org")
    assert postprocess.normalize("") == postprocess.normalize("   ") == ""


@pytest.mark.parametrize("text, no_speech, logprob, ratio, expected", [
    ("Sous-titres réalisés par la communauté d'Amara.org", 0.01, -0.1, 1.2, "signature d'hallucination"),
    ("Merci d'avoir regardé cette vidéo.", 0.01, -0.1, 1.2, "signature d'hallucination"),
    ("Merci.", 0.02, -0.2, 1.1, None),
    ("Merci.", 0.95, -0.2, 1.1, "formule generique sur silence"),
    ("   ", 0.0, -0.1, 1.0, "vide"),
    ("une phrase quelconque", 0.9, -1.4, 1.5, "silence probable"),
    ("du texte", 0.1, -0.2, 3.0, "texte repetitif"),
    ("oui oui oui oui oui oui oui oui", 0.1, -0.2, 1.0, "boucle de repetition"),
    ("J'ai signé le mandat exclusif avec Madame Durand rue Vauban.", 0.001, -0.15, 1.3, None),
    ("texte incertain", 0.1, -2.0, 1.2, "confiance trop faible"),
    # Substring trap: a first name followed by a verb, "par" prefixes.
    ("Amara organise la visite de samedi avec les acquereurs.", 0.01, -0.2, 1.3, None),
    ("Sous-titres pardon je reprends, le mandat est signe.", 0.01, -0.2, 1.3, None),
    ("C'est parfaitement clair pour ce particulier.", 0.01, -0.2, 1.3, None),
    ("Le mandat est signe. Sous-titres réalisés par la communauté d'Amara.org", 0.01, -0.2, 1.3,
     "signature d'hallucination"),
    # Deepgram gives no decoder signals: only text tests apply.
    ("Merci.", None, None, None, None),
])
def test_evaluate_segment(text, no_speech, logprob, ratio, expected):
    assert postprocess.evaluate_segment(text, no_speech, logprob, ratio) == expected


def test_thresholds_can_be_overridden():
    assert postprocess.evaluate_segment("du texte", 0.1, -0.2, 3.0, compression_threshold=5.0) is None


def test_contains_phrase_needs_whole_words():
    assert not postprocess.contains_phrase("amara organise la visite", "amara org")
    assert postprocess.contains_phrase("bonjour amara org bonsoir", "amara org")


def test_consecutive_duplicate_dropped_not_the_first():
    segments = [
        segment("Bonjour, je passe voir le bien.", index=0),
        segment("Bonjour, je passe voir le bien.", index=1, start_ms=2000, end_ms=4000),
        segment("Le DPE est en cours.", index=2, start_ms=4000, end_ms=6000),
        segment("Bonjour, je passe voir le bien.", index=3, start_ms=6000, end_ms=8000),
    ]
    postprocess.drop_consecutive_duplicates(segments)
    assert [s.dropped for s in segments] == [False, True, False, False]
    assert segments[1].drop_reason == "doublon consecutif"


def test_apply_filter_marks_and_text_keeps_only_kept_segments():
    segments = [
        segment("Première phrase.", index=0, no_speech_prob=0.01, avg_logprob=-0.2),
        segment("Sous-titres réalisés par la communauté d'Amara.org", index=1),
        segment("Deuxième phrase.", index=2, no_speech_prob=0.01, avg_logprob=-0.2),
    ]
    postprocess.apply_filter(segments, Config())
    assert [s.dropped for s in segments] == [False, True, False]
    assert postprocess.assemble_text(segments) == "Première phrase. Deuxième phrase."


def test_overall_confidence_is_duration_weighted_and_ignores_dropped():
    segments = [
        segment("court", index=0, start_ms=0, end_ms=1000, confidence=0.5),
        segment("long", index=1, start_ms=1000, end_ms=10000, confidence=1.0),
        segment("ecarte", index=2, confidence=0.0, dropped=True),
    ]
    assert postprocess.overall_confidence(segments) == 0.95
    assert postprocess.overall_confidence([segment("sans score")]) is None


def test_confidence_from_logprob():
    assert postprocess.confidence_from_logprob(0.0) == 1.0
    assert 0.0 < postprocess.confidence_from_logprob(-1.0) < 1.0
    assert postprocess.confidence_from_logprob(None) is None
    assert postprocess.confidence_from_logprob(float("nan")) is None


def test_levenshtein():
    assert postprocess.levenshtein("bring", "brink") == 1
    assert postprocess.levenshtein("", "abc") == 3


def test_merge_terms_dedups_case_insensitively():
    assert keyterms.merge_terms(["Mandat", "DPE"], ["mandat", "compromis", " "]) == ["Mandat", "DPE", "compromis"]


def test_whisper_prompt_respects_cap_and_cuts_on_a_whole_term():
    prompt = keyterms.whisper_initial_prompt(["terme"] * 500)
    assert len(prompt) <= keyterms.WHISPER_PROMPT_MAX_CHARS
    assert prompt.endswith("terme.")
    assert keyterms.whisper_initial_prompt([]) is None


def test_no_keyterms_means_no_whisper_priming_by_default():
    assert Config().whisper_prompt() is None
    assert Config(keyterms=("Mealie",)).whisper_prompt() == "Vocabulaire : Mealie."
    assert Config(keyterms=("Mealie",), initial_prompt="mon contexte").whisper_prompt() == "mon contexte"
