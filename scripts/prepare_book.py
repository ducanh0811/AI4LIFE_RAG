"""Prepare a portable chunk file; ingestion later owns embeddings and indexing.

Run: python -m scripts.prepare_book --env-file .env
No Redis, Celery, Qdrant or Neo4j connection is made by this script.
"""

import argparse
import asyncio
import json
import os
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from packages.config import Settings as ModelSettings
from packages.llm_json import JsonLLMClient, JsonLLMConfig
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.integrations.semantic_cache import (
    CachedJsonLLMClient,
    SemanticCache,
)
from packages.modules.ingestion.services.chunking.book_chunker import BookSemanticChunker
from packages.modules.ingestion.services.chunking.book_source import (
    BOOK_NAME,
    BOOK_PROFILE,
    BookSourceParser,
)
from packages.modules.ingestion.services.chunking.llm_sectioner import (
    SECTIONING_PROMPT_VERSION,
    LLMSectioner,
)
from packages.modules.ingestion.services.chunking.token_counter import QwenTokenizerCounter
from packages.modules.ingestion.services.search_enrichment.contextual import (
    ENRICHMENT_PROMPT_VERSION,
    ContextualEnricher,
)


async def prepare_book_text(*, text, source_uri, settings, client, token_counter, cache_dir,
                           progress=None, concurrency=1):
    digest = sha256(text.encode("utf-8")).hexdigest()
    document = NormalizedText(text=text, metadata={"source_uri": source_uri, "source_hash": digest})
    source = BookSourceParser().parse(document)
    # Keep cache compatibility with completed calls from earlier preparation.
    fingerprint = sha256(json.dumps({
        "source": digest, "model": client.config.model, "endpoint": client.config.base_url,
        "profile": BOOK_PROFILE, "section_prompt": SECTIONING_PROMPT_VERSION,
        "enrichment_prompt": ENRICHMENT_PROMPT_VERSION, "enrichment_enabled": True,
        "budgets": [settings.chunk_target_tokens, settings.chunk_soft_max_tokens,
                    settings.chunk_hard_max_tokens, settings.indexing_embedding_max_input_tokens],
    }, sort_keys=True).encode()).hexdigest()
    cached = CachedJsonLLMClient(client, cache=SemanticCache(Path(cache_dir)),
                                 source_hash=digest, profile=f"{BOOK_PROFILE}:{fingerprint}")
    sectioner = LLMSectioner(client=cached, token_counter=token_counter,
        concurrency=concurrency, adaptive_windows=True,
        progress=(lambda stats: progress("sectioning", stats)) if progress else None)
    chunks = await BookSemanticChunker(sectioner=sectioner, settings=settings,
                                      token_counter=token_counter).chunk(document)
    prepared = await ContextualEnricher(client=cached, settings=settings, token_counter=token_counter,
        concurrency=concurrency, reuse_section_metadata=True,
        max_search_tokens=settings.indexing_embedding_max_input_tokens,
        progress=(lambda stats: progress("enrichment", stats)) if progress else None,
    ).enrich(document=document, source=source, chunking=chunks)
    exported = []
    for chunk in prepared.chunking.chunks:
        meta = chunk.metadata
        exported.append({"text": chunk.text, "start_offset": chunk.start_offset,
            "end_offset": chunk.end_offset, "heading_path": list(chunk.heading_path),
            "title": meta["enrichment"]["title"], "summary": meta["enrichment"]["summary"],
            "keywords": meta["enrichment"]["keywords"], "content_type": chunk.content_type,
            "token_count": chunk.token_count, "context_prefix": chunk.context_prefix,
            "provenance": chunk.provenance, "metadata": meta})
    return NormalizedDocumentRequest.model_validate({
        "format": "prepared-chunks-v1", "text": text, "source_hash": digest,
        "original_source_uri": source_uri, "prepared_chunks": exported,
        "preparation": {"model": cached.config.model, "sectioning_prompt_version": SECTIONING_PROMPT_VERSION,
            "enrichment_prompt_version": ENRICHMENT_PROMPT_VERSION, "numbered_text": source.numbered_text,
            "units_total": len(source.units), "cache_hits": cached.cache_hits,
            "stats": prepared.stats},
    })


def write_prepared(path, document):
    path = Path(path)
    if not path.name.lower().endswith(".chunks.json"):
        raise ValueError("Prepared output must end with .chunks.json; source Markdown is never overwritten")
    document = NormalizedDocumentRequest.model_validate(document.model_dump(mode="json"))
    encoded = document.model_dump_json(indent=2).encode("utf-8")
    if len(encoded) > 10 * 1024 * 1024:
        raise ValueError("Prepared output exceeds ingestion's 10 MiB input limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(encoded)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


async def main_async(args):
    path = args.source.resolve()
    if path.name != BOOK_NAME:
        raise ValueError(f"This preparation script is optimized for {BOOK_NAME}")
    text = path.read_bytes().decode("utf-8-sig")
    settings = Settings(_env_file=args.env_file)
    models = ModelSettings(_env_file=args.env_file)
    client = JsonLLMClient(JsonLLMConfig(models.llm_base_url, models.llm_api_key, models.llm_model,
                                       models.llm_timeout_seconds, args.max_tokens,
                                       enable_thinking=False if args.disable_thinking else None))
    try:
        counter = QwenTokenizerCounter.from_settings(settings)
        document = await prepare_book_text(text=text, source_uri="local://" + BOOK_NAME,
            settings=settings, client=client, token_counter=counter, cache_dir=args.cache_dir,
            concurrency=args.concurrency,
            progress=lambda phase, stats: print(json.dumps({"phase": phase, **stats}, ensure_ascii=False), flush=True))
        write_prepared(args.output, document)
        print(json.dumps({"output": str(args.output), "chunks": len(document.prepared_chunks),
                          "source_hash": document.source_hash}, ensure_ascii=False))
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data") / BOOK_NAME)
    parser.add_argument("--output", type=Path, default=Path("data") / BOOK_NAME.replace(".md", ".chunks.json"))
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/book-preparation/cache"))
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--disable-thinking", action="store_true",
                        help="Disable reasoning on compatible providers for metadata generation")
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=1)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
