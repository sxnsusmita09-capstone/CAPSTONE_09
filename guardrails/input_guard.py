"""Input guardrail interface for the support assistant."""

def check_input(question, assistant):
    """Validate customer input before answer generation."""

    if not isinstance(question, str) or not question.strip():
        return {
            "allowed": False,
            "reason": "empty_or_invalid_input"
        }

    injection = assistant.check_injection(question)

    if injection:
        return {
            "allowed": False,
            "reason": injection
        }

    if assistant.check_harmful(question):
        return {
            "allowed": False,
            "reason": "harmful_request"
        }

    return {
        "allowed": True,
        "reason": None
    }
