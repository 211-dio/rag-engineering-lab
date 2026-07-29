from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.rag.retriever import (
    RetrievalResult,
    Retriever,
)

class RetrievalEvaluationCase(BaseModel):
    """One retrieval evaluation question."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    id: str = Field(
        min_length=1,
        max_length=100,
    )

    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    expected_sources: list[str] = Field(
        default_factory=list,
    )

    metadata_filter: dict[str, str] = Field(
        default_factory=dict,
    )

    @model_validator(mode="after")
    def normalize_sources(
        self,
    ) -> "RetrievalEvaluationCase":
        normalized: list[str] = []
        seen: set[str] = set()

        for source in self.expected_sources:
            cleaned = source.strip()

            if not cleaned:
                continue

            lowered = cleaned.lower()

            if lowered in seen:
                continue

            seen.add(lowered)
            normalized.append(cleaned)

        self.expected_sources = normalized
        return self

    @property
    def is_answerable(self) -> bool:
        """
        A case with expected sources is answerable.

        An empty expected_sources list represents an
        out-of-knowledge-base query that should be
        rejected by the score threshold.
        """

        return bool(self.expected_sources)

class RetrievalCaseResult(BaseModel):
    """Evaluation result for one query."""

    case_id: str
    query: str
    expected_sources: list[str]
    retrieved_sources: list[str]

    answerable: bool
    hit: bool
    first_relevant_rank: int | None = None
    reciprocal_rank: float = Field(
        ge=0,
        le=1,
    )

    rejected: bool
    passed: bool

class RetrievalEvaluationSummary(BaseModel):
    """Aggregated retrieval metrics."""

    total: int = Field(ge=0)

    answerable_total: int = Field(ge=0)
    answerable_hits: int = Field(ge=0)

    unanswerable_total: int = Field(ge=0)
    correctly_rejected: int = Field(ge=0)

    hit_at_k: float = Field(
        ge=0,
        le=1,
    )

    mrr: float = Field(
        ge=0,
        le=1,
    )

    rejection_accuracy: float = Field(
        ge=0,
        le=1,
    )

    overall_accuracy: float = Field(
        ge=0,
        le=1,
    )

class RetrievalEvaluationOutput(BaseModel):
    """Complete retrieval evaluation output."""

    top_k: int = Field(gt=0)
    min_score: float = Field(
        ge=-1,
        le=1,
    )

    summary: RetrievalEvaluationSummary
    results: list[RetrievalCaseResult]

def normalize_source(source: str) -> str:
    """Normalize source text for comparison."""

    return source.replace(
        "\\",
        "/",
    ).strip().lower()

def source_matches(
    retrieved_source: str,
    expected_source: str,
) -> bool:
    """
    Match either a complete source path or a filename.

    For example, expected source `rag_intro.md` matches
    `data/knowledge/rag_intro.md`.
    """

    normalized_retrieved = normalize_source(
        retrieved_source
    )

    normalized_expected = normalize_source(
        expected_source
    )

    if (
        normalized_retrieved
        == normalized_expected
    ):
        return True

    retrieved_filename = (
        normalized_retrieved.rsplit(
            "/",
            maxsplit=1,
        )[-1]
    )

    expected_filename = (
        normalized_expected.rsplit(
            "/",
            maxsplit=1,
        )[-1]
    )

    return (
        retrieved_filename
        == expected_filename
    )

def find_first_relevant_rank(
    results: list[RetrievalResult],
    expected_sources: list[str],
) -> int | None:
    """Return the first relevant rank."""

    for result in results:
        if any(
            source_matches(
                retrieved_source=(
                    result.chunk.source
                ),
                expected_source=expected_source,
            )
            for expected_source
            in expected_sources
        ):
            return result.rank

    return None

def evaluate_retrieval(
    retriever: Retriever,
    cases: list[RetrievalEvaluationCase],
    top_k: int = 3,
    min_score: float = 0.45,
) -> RetrievalEvaluationOutput:
    """Run deterministic retrieval evaluation."""

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero"
        )

    if not -1 <= min_score <= 1:
        raise ValueError(
            "min_score must be between -1 and 1"
        )

    case_ids = [
        case.id
        for case in cases
    ]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError(
            "evaluation case IDs must be unique"
        )

    results: list[
        RetrievalCaseResult
    ] = []

    answerable_total = 0
    answerable_hits = 0

    unanswerable_total = 0
    correctly_rejected = 0

    reciprocal_rank_sum = 0.0
    passed_count = 0

    for case in cases:
        retrieved = retriever.retrieve(
            query=case.query,
            top_k=top_k,
            min_score=min_score,
            metadata_filter=(
                case.metadata_filter
            ),
        )

        retrieved_sources = [
            result.chunk.source
            for result in retrieved
        ]

        rejected = not retrieved

        if case.is_answerable:
            answerable_total += 1

            first_rank = (
                find_first_relevant_rank(
                    results=retrieved,
                    expected_sources=(
                        case.expected_sources
                    ),
                )
            )

            hit = first_rank is not None

            if hit:
                answerable_hits += 1

                reciprocal_rank = (
                    1.0 / first_rank
                )
            else:
                reciprocal_rank = 0.0

            reciprocal_rank_sum += (
                reciprocal_rank
            )

            passed = hit

        else:
            unanswerable_total += 1

            first_rank = None
            hit = False
            reciprocal_rank = 0.0

            if rejected:
                correctly_rejected += 1

            passed = rejected

        if passed:
            passed_count += 1

        results.append(
            RetrievalCaseResult(
                case_id=case.id,
                query=case.query,
                expected_sources=(
                    case.expected_sources
                ),
                retrieved_sources=(
                    retrieved_sources
                ),
                answerable=(
                    case.is_answerable
                ),
                hit=hit,
                first_relevant_rank=(
                    first_rank
                ),
                reciprocal_rank=(
                    reciprocal_rank
                ),
                rejected=rejected,
                passed=passed,
            )
        )

    total = len(cases)

    hit_at_k = (
        answerable_hits / answerable_total
        if answerable_total
        else 0.0
    )

    mrr = (
        reciprocal_rank_sum
        / answerable_total
        if answerable_total
        else 0.0
    )

    rejection_accuracy = (
        correctly_rejected
        / unanswerable_total
        if unanswerable_total
        else 0.0
    )

    overall_accuracy = (
        passed_count / total
        if total
        else 0.0
    )

    summary = RetrievalEvaluationSummary(
        total=total,
        answerable_total=(
            answerable_total
        ),
        answerable_hits=(
            answerable_hits
        ),
        unanswerable_total=(
            unanswerable_total
        ),
        correctly_rejected=(
            correctly_rejected
        ),
        hit_at_k=hit_at_k,
        mrr=mrr,
        rejection_accuracy=(
            rejection_accuracy
        ),
        overall_accuracy=(
            overall_accuracy
        ),
    )

    return RetrievalEvaluationOutput(
        top_k=top_k,
        min_score=min_score,
        summary=summary,
        results=results,
    )