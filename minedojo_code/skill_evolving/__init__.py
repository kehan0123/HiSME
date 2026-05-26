"""skill_evolving — HiSME online skill evolution modules.

Implements the MineDojo skill evolution pipeline:

  * Algo 1 main loop (orchestrated by ``run_evolve.py`` outside the package)
  * Algo 2 ExecuteWithRetrievedSkills — see ``dynamic_client.py``
  * Algo 3 AssignCredit + BuildFocusedBundleCases
        - :mod:`skill_evolving.credit_assigner`
        - :mod:`skill_evolving.bundle_cases`
  * Algo 4 MicroMaintenance
        - :mod:`skill_evolving.micro_maintenance`
        - :mod:`skill_evolving.bundle_tester`
        - :mod:`skill_evolving.skill_refiner`
  * Algo 5 MacroMaintenance with Heterogeneous Refactoring
        - :mod:`skill_evolving.macro_maintenance`
        - :mod:`skill_evolving.refactor`
        - :mod:`skill_evolving.overlap_graph` (paper §3.1.2 G)
        - :mod:`skill_evolving.extractor_feedback` (paper §3.1.1 M + Trl())
  * §3.1.4 Step-level retrieval — :mod:`skill_evolving.skill_retriever`
  * §3.1.1 ExtractPendingSkills — :mod:`skill_evolving.extract_skills`

The data layer (`SkillStore`, `Skill`) lives in
:mod:`minedojo_code.skill_evolving.skill_manager`.
"""

# Re-export the most-used public symbols at package level.
from .credit_assigner import (  # noqa: F401
    CreditEvent,
    CreditReport,
    BundleCaseSuggestion,
    assign_credit,
    retrieved_or_used_skills,
)
from .bundle_cases import (  # noqa: F401
    build_focused_bundle_cases,
    append_cases_to_store,
    build_initial_bundle,
)
from .bundle_tester import bundle_test_minedojo  # noqa: F401
from .extract_skills import (  # noqa: F401
    extract_skills_into_store,
    productive_round_ids,
    normalize_rounds,
    load_trace,
)
from .skill_refiner import RefineDecision, refine_skill_llm  # noqa: F401
from .skill_retriever import SkillEvolvingRetriever  # noqa: F401
from .micro_maintenance import run_micro_maintenance  # noqa: F401
from .macro_maintenance import (  # noqa: F401
    MaintenanceWindow,
    run_macro_maintenance,
)
from .extractor_feedback import ExtractorFeedbackRules  # noqa: F401
from .overlap_graph import OverlapGraph, SegmentNode, GraphNode, Clique  # noqa: F401
from .refactor import build_clique_refactor_hook  # noqa: F401

__all__ = [
    # paper §3.1.5 credit
    "CreditEvent",
    "CreditReport",
    "BundleCaseSuggestion",
    "assign_credit",
    "retrieved_or_used_skills",
    # paper §3.1.5 bundle cases
    "build_focused_bundle_cases",
    "append_cases_to_store",
    "build_initial_bundle",
    # paper §3.1.6 bundle tester
    "bundle_test_minedojo",
    # paper §3.1.1 extractor
    "extract_skills_into_store",
    "productive_round_ids",
    "normalize_rounds",
    "load_trace",
    # paper §3.1.6 refiner
    "RefineDecision",
    "refine_skill_llm",
    # paper §3.1.4 retriever
    "SkillEvolvingRetriever",
    # paper §3.1.6 / §3.1.8 maintenance
    "run_micro_maintenance",
    "MaintenanceWindow",
    "run_macro_maintenance",
    # paper §3.1.1 M + Trl()
    "ExtractorFeedbackRules",
    # paper §3.1.2 G
    "OverlapGraph",
    "SegmentNode",
    "GraphNode",
    "Clique",
    # paper §3.1.8 refactor
    "build_clique_refactor_hook",
]
