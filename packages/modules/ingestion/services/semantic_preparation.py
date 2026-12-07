"""Worker-only orchestration for source mapping, cached sectioning and enrichment."""

import json
from dataclasses import asdict, replace
from hashlib import sha256

from packages.modules.ingestion.domain.chunking import ChunkingResult
from packages.modules.ingestion.integrations.semantic_cache import (
    CachedJsonLLMClient,
    SemanticCache,
)
from packages.modules.ingestion.services.chunking.book_chunker import BookSemanticChunker
from packages.modules.ingestion.services.chunking.book_source import BOOK_PROFILE, BookSourceParser
from packages.modules.ingestion.services.chunking.llm_sectioner import (
    SECTIONING_PROMPT_VERSION,
    LLMSectioner,
)
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter
from packages.modules.ingestion.services.search_enrichment.contextual import (
    ENRICHMENT_PROMPT_VERSION,
    ContextualEnricher,
    PreparedSearchDocuments,
)
from packages.modules.ingestion.services.search_enrichment.enricher import SearchEnricher


class BookPreparation:
    def __init__(self, *, settings, client, artifacts, token_counter=None):
        self.settings = settings
        self.inner = client
        self.artifacts = artifacts
        self.counter = token_counter or RegexTokenCounter()

    async def prepare(self, document):
        job = document.metadata["ingestion_job_id"]
        source_hash = sha256(document.text.encode()).hexdigest()
        fingerprint = sha256(json.dumps({
            "source": source_hash, "model": self.inner.config.model,
            "endpoint": self.inner.config.base_url, "profile": BOOK_PROFILE,
            "section_prompt": SECTIONING_PROMPT_VERSION,
            "enrichment_prompt": ENRICHMENT_PROMPT_VERSION,
            "enrichment_enabled": self.settings.book_enrichment_enabled,
            "budgets": [self.settings.chunk_target_tokens, self.settings.chunk_soft_max_tokens,
                        self.settings.chunk_hard_max_tokens, self.settings.indexing_embedding_max_input_tokens],
        }, sort_keys=True).encode()).hexdigest()
        previous = self.artifacts.semantic(job, include_source=False)
        if previous and previous.get("fingerprint") != fingerprint:
            raise ValueError("Semantic preparation configuration changed; start a new ingestion job")
        state = {
            "source_hash": source_hash, "processing_profile": BOOK_PROFILE,
            "fingerprint": fingerprint, "model": self.inner.config.model,
            "sectioning_prompt_version": SECTIONING_PROMPT_VERSION,
            "enrichment_prompt_version": ENRICHMENT_PROMPT_VERSION,
            "enrichment_enabled": self.settings.book_enrichment_enabled,
            "state": "running", "phases": {},
        }
        client = CachedJsonLLMClient(
            self.inner, cache=SemanticCache(self.settings.artifacts_dir / "semantic-cache"),
            source_hash=source_hash,
            profile=f"{BOOK_PROFILE}:{fingerprint}",
        )
        phase = "source_mapping"

        def update(name, status, metrics=None):
            state["phase"] = name
            state["phases"][name] = {"status": status, **(metrics or {})}
            state["stats"] = {"calls": client.calls, "cache_hits": client.cache_hits,
                              "usage": self.inner.usage}
            self.artifacts.semantic(job, state)

        try:
            update(phase, "running")
            source = BookSourceParser().parse(document)
            self.artifacts.sentence_map(job, {
                "numbered_text": source.numbered_text,
                "units": [asdict(unit) for unit in source.units],
                "headings": [asdict(heading) for heading in source.headings],
            })
            update(phase, "completed", {"units_total": len(source.units), "units_done": len(source.units)})
            phase = "semantic_sectioning"
            update(phase, "running")
            sectioner = LLMSectioner(client=client, token_counter=self.counter,
                                     progress=lambda stats: update("semantic_sectioning", "running", stats))
            chunker = BookSemanticChunker(sectioner=sectioner, settings=self.settings,
                                          token_counter=self.counter)
            chunking = await chunker.chunk(document)
            update(phase, "completed", sectioner.stats)
            phase = "chunk_enrichment"
            update(phase, "running")
            if self.settings.book_enrichment_enabled:
                result = await ContextualEnricher(
                    client=client, settings=self.settings, token_counter=self.counter,
                    max_search_tokens=self.settings.indexing_embedding_max_input_tokens,
                    progress=lambda stats: update("chunk_enrichment", "running", stats),
                ).enrich(document=document, source=source, chunking=chunking)
                update(phase, "completed", result.stats)
            else:
                chunks = tuple(replace(chunk, metadata={
                    **chunk.metadata, "enrichment": {"status": "disabled"},
                    "enrichment_enabled": False,
                }) for chunk in chunking.chunks)
                tree = chunker.tree_builder.build(document, chunks)
                result = PreparedSearchDocuments(
                    ChunkingResult(tree.content_chunks(), tree),
                    SearchEnricher().enrich(tree, source_snapshot=document.text), {"status": "disabled"},
                )
                update(phase, "disabled")
            state["state"] = "completed"
            self.artifacts.semantic(job, state)
            return result
        except Exception as error:
            state["state"] = "failed"
            update(phase, "failed", {"error_type": type(error).__name__, "detail": str(error)[:800]})
            error.ingestion_stage = phase
            raise

    async def close(self):
        await self.inner.close()
