"""open-argo — an open reimplementation of OpenAI's ARGO.

ARGO (Sodhi et al., OpenAI Alignment blog, March 2026) interprets a black-box
reward model (RM) by searching for a natural-language *rubric* that, when handed
to a frozen rubric-conditioned LLM judge, makes the judge reproduce the RM's
preferences. This package is a from-scratch, community reimplementation built
from the public blog write-up.

See ``NOTES.md`` for the objective, reproduction targets, and every place where
the paper underspecifies a detail and we made an explicit choice.
"""

__version__ = "0.1.0"
