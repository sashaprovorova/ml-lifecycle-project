from unittest.mock import Mock
import pytest
from app import llm


@pytest.mark.parametrize("review_text", ["", "   ", "a"*2001])
def test_invalid_review(monkeypatch, review_text):
    mock_generate=Mock()
    monkeypatch.setattr(llm, "generate", mock_generate)

    with pytest.raises(ValueError, match="Invalid review text"):
        llm.classify_review(review_text)

    mock_generate.assert_not_called()


@pytest.mark.parametrize("label", ["fit", "small", "large", "insufficient_information"])
def test_valid_prediction(monkeypatch, label):
    mock_generate= Mock(return_value={"response": label})
    monkeypatch.setattr(llm, "generate", mock_generate)
    prediction=llm.classify_review("Example review", "candidate")
    assert prediction==label
    mock_generate.assert_called_once()


@pytest.mark.parametrize("model_output, expected_label", [
    ("correct_fit", "fit"),
    ("clothing_too_small", "small"),
    ("clothing_too_large", "large"),
    ("insufficient_information", "insufficient_information")
])
def test_candidate_v3_mapping(monkeypatch, model_output, expected_label):
    mock_generate = Mock(return_value={"response": model_output})
    monkeypatch.setattr(llm, "generate", mock_generate)
    prediction=llm.classify_review("Example review", "candidate_v3")
    assert prediction==expected_label


def test_output_normalization(monkeypatch):
    mock_generate = Mock(return_value={"response": "  FIT\n"})
    monkeypatch.setattr(llm, "generate", mock_generate)
    assert llm.classify_review("Example review")=="fit"


@pytest.mark.parametrize("prompt_version, model_output", [
    ("candidate", "unknown"), ("candidate", "The clothing fits perfectly"),
    ("candidate_v3", "large"), ("candidate_v3", "unknown")])
def test_invalid_model_output(monkeypatch, prompt_version, model_output):
    mock_generate=Mock(return_value={"response": model_output})
    monkeypatch.setattr(llm, "generate", mock_generate)
    with pytest.raises(RuntimeError, match="Unexpected model output"):
        llm.classify_review("Example review", prompt_version)

def test_unknown_prompt():
    with pytest.raises(ValueError, match="Unknown prompt version"):
        llm.build_prompt("Example review", "unknown")

def test_candidate_v3_examples():
    prompt=llm.build_prompt("Example review", "candidate_v3")
    assert "Category: correct_fit" in prompt
    assert "Category: clothing_too_small" in prompt
    assert "Category: clothing_too_large" in prompt
    assert "Category: insufficient_information" in prompt
    assert "Example review" in prompt
    assert "{examples}" not in prompt
    assert "{review_text}" not in prompt