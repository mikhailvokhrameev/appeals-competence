"""Vote fraction followed by an independently scored verification prompt."""
from appeals.models.hybrid import Hybrid
from appeals.models.llm.prompting import LLMPrompt
from appeals.models.llm.client import DEFAULT_MAX_TOKENS


class Cascade(Hybrid):
    name = 'cascade'

    def __init__(self, client, classify_prompt, verify_prompt, n_runs=3, k_shot=0,
                 max_chars=None, temperature=None, seed=20261022,
                 max_tokens=DEFAULT_MAX_TOKENS, scoring_mode=None,
                 verify_scoring='votes', verify_runs=3, verify_temperature=.7,
                 verify_max_tokens=DEFAULT_MAX_TOKENS, n_splits=3, beta=.5):
        if scoring_mode not in (None, 'votes'):
            raise ValueError('cascade first stage requires complete votes')
        def first():
            return LLMPrompt(client, classify_prompt, k_shot=k_shot, n_runs=n_runs,
                             temperature=temperature, max_chars=max_chars, seed=seed,
                             votes_only=True, max_tokens=max_tokens, scoring_mode='votes')
        def second():
            return LLMPrompt(client, verify_prompt, n_runs=verify_runs,
                             temperature=verify_temperature, max_chars=max_chars,
                             max_tokens=verify_max_tokens, scoring_mode=verify_scoring)
        super().__init__(first(), second(), n_splits=n_splits, seed=seed, beta=beta,
                         cheap_factory=first, llm_factory=second)
        self.classifier, self.verifier = self.cheap, self.llm
