"""Conservative preflight: ordinary chat top-k is not a label scoring contract.

No API or tokenizer details are emitted. The generic OpenAI-compatible chat
adapter currently provides neither forced sequence likelihood nor a documented
restricted-label distribution, so it cannot certify label_logprobs.
"""

SYNTHETIC_TEXTS = (
    "Синтетическое обращение: банк списал комиссию.",
    "Синтетическое обращение: во дворе не убирают мусор.",
)


def check_label_scoring(client, label_spec: dict) -> dict:
    """Fail closed without inferring guarantees from observed top-k samples."""
    return {
        "eligible_logprobs": False,
        "scoring_method": None,
        "reason": "Adapter has no guaranteed full-label likelihood contract; explicitly choose votes.",
        "synthetic_only": True,
    }
