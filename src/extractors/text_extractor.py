"""Text semantic extractor using spaCy.

Extracts named entities, noun chunks (objects/concepts), relations, and events from text.
"""

from enum import Enum
from typing import Any

import structlog

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)

# Noun chunk root POS tags that indicate meaningful objects/concepts
OBJECT_POS_TAGS = {"NOUN", "PROPN"}

# Skip these generic/determiner-heavy chunks
SKIP_CHUNKS = {"it", "this", "that", "they", "them", "these", "those", "which", "what"}

# Module-level model cache to avoid reloading heavy transformer models
_MODEL_CACHE: dict[str, Any] = {}


class SpacyModel(str, Enum):
    """Available spaCy models with different speed/accuracy tradeoffs.
    
    Attributes:
        SM: Small model (~12MB) - fastest, lower accuracy
        MD: Medium model (~40MB) - balanced
        LG: Large model (~560MB) - good accuracy, reasonable speed
        TRF: Transformer model (~500MB) - best accuracy, slowest
    """
    SM = "en_core_web_sm"
    MD = "en_core_web_md"
    LG = "en_core_web_lg"
    TRF = "en_core_web_trf"


def preload_model(model_name: str = "en_core_web_trf") -> None:
    """Preload a spaCy model into the cache.
    
    Call this at startup to avoid cold-start latency.
    
    Args:
        model_name: The spaCy model to preload.
    """
    if model_name not in _MODEL_CACHE:
        import spacy
        logger.info("preloading_spacy_model", model=model_name)
        _MODEL_CACHE[model_name] = spacy.load(model_name)


def clear_model_cache() -> None:
    """Clear the model cache to free memory."""
    _MODEL_CACHE.clear()
    logger.info("model_cache_cleared")


class TextExtractor(BaseExtractor):
    """Extract semantic elements from text using spaCy.

    Uses spaCy's transformer-based model (en_core_web_trf) for:
    - Named Entity Recognition (NER)
    - Dependency parsing for relations
    - Event detection via verb phrases

    Example:
        >>> extractor = TextExtractor()
        >>> entities, relations = extractor.extract("John works at Google.")
    """

    def __init__(self, model_name: str = "en_core_web_trf") -> None:
        """Initialize the text extractor.

        Args:
            model_name: spaCy model to load. Defaults to en_core_web_trf.
        """
        super().__init__(modality="text", model_name=model_name)
        self._nlp = None  # Lazy loading

    @property
    def nlp(self) -> Any:
        """Lazy-load spaCy model on first access, with module-level caching."""
        if self._nlp is None:
            # Check module-level cache first
            if self.model_name in _MODEL_CACHE:
                logger.debug("using_cached_spacy_model", model=self.model_name)
                self._nlp = _MODEL_CACHE[self.model_name]
            else:
                import spacy
                logger.info("loading_spacy_model", model=self.model_name)
                self._nlp = spacy.load(self.model_name)
                _MODEL_CACHE[self.model_name] = self._nlp
        return self._nlp

    def extract_entities(self, data: str) -> list[Entity]:
        """Extract named entities AND noun chunks from text.

        Extracts both:
        - Named entities (PERSON, ORG, GPE, etc.) via NER
        - Noun chunks (objects/concepts like "dog", "ball") for semantic coverage

        Args:
            data: Input text string.

        Returns:
            List of Entity objects with NER labels and confidence.
        """
        doc = self.nlp(data)
        entities = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. Extract named entities (high priority)
        for ent in doc.ents:
            span_key = (ent.start_char, ent.end_char)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            entity = Entity(
                id=f"text_e{len(entities)}",
                label=ent.text,
                type=ent.label_,
                source_modality="text",
                confidence=self._estimate_ner_confidence(ent),
                attributes={
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "label_description": self._get_label_description(ent.label_),
                    "extraction_method": "ner",
                },
            )
            entities.append(entity)

        # 2. Extract noun chunks as objects/concepts (fills gap for common nouns)
        for chunk in doc.noun_chunks:
            # Skip if overlaps with named entity
            span_key = (chunk.start_char, chunk.end_char)
            if span_key in seen_spans:
                continue
            
            # Skip pronouns and generic determiners
            root_text = chunk.root.text.lower()
            if root_text in SKIP_CHUNKS:
                continue
            
            # Only include if root is a noun
            if chunk.root.pos_ not in OBJECT_POS_TAGS:
                continue

            seen_spans.add(span_key)

            # Use the root noun as the canonical label (strip determiners)
            label = chunk.root.text
            
            entity = Entity(
                id=f"text_e{len(entities)}",
                label=label,
                type="OBJECT",  # Generic type for noun chunks
                source_modality="text",
                confidence=self._estimate_chunk_confidence(chunk),
                attributes={
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "full_phrase": chunk.text,
                    "pos": chunk.root.pos_,
                    "extraction_method": "noun_chunk",
                },
            )
            entities.append(entity)

        logger.debug("extracted_text_entities", count=len(entities), ner=sum(1 for e in entities if e.attributes and e.attributes.get("extraction_method") == "ner"), chunks=sum(1 for e in entities if e.attributes and e.attributes.get("extraction_method") == "noun_chunk"))
        return entities

    def extract_relations(
        self, data: str, entities: list[Entity]
    ) -> list[Relation]:
        """Extract relations via dependency parsing.

        Handles both named entities and noun chunks for comprehensive
        relation extraction.

        Args:
            data: Input text string.
            entities: Previously extracted entities.

        Returns:
            List of Relation objects linking entities.
        """
        if len(entities) < 2:
            logger.debug("extracted_text_relations", count=0, reason="insufficient_entities")
            return []

        doc = self.nlp(data)
        relations = []

        # Build entity lookup by character span
        entity_spans = {
            (e.attributes.get("start_char"), e.attributes.get("end_char")): e
            for e in entities
            if e.attributes
        }

        # Extract subject-verb-object patterns
        for token in doc:
            if token.dep_ in ("nsubj", "nsubjpass"):
                subj = token
                verb = token.head
                
                for child in verb.children:
                    if child.dep_ in ("dobj", "pobj", "attr", "prep"):
                        # Handle prepositional objects
                        if child.dep_ == "prep":
                            for pobj in child.children:
                                if pobj.dep_ == "pobj":
                                    self._try_add_relation(
                                        subj, pobj, f"{verb.lemma_}_{child.text}",
                                        entity_spans, relations
                                    )
                        else:
                            self._try_add_relation(
                                subj, child, verb.lemma_,
                                entity_spans, relations
                            )

        # Extract direct noun-noun relations (e.g., "dog with ball")
        for token in doc:
            if token.dep_ == "prep" and token.head.pos_ in OBJECT_POS_TAGS:
                for pobj in token.children:
                    if pobj.dep_ == "pobj":
                        self._try_add_relation(
                            token.head, pobj, token.text,
                            entity_spans, relations
                        )

        logger.debug("extracted_text_relations", count=len(relations))
        return relations

    def _try_add_relation(
        self,
        subj_token: Any,
        obj_token: Any,
        label: str,
        entity_spans: dict[tuple[int, int], Entity],
        relations: list[Relation],
    ) -> None:
        """Attempt to add a relation between two tokens if they map to entities."""
        subj_ent = self._find_entity_for_token(subj_token, entity_spans)
        obj_ent = self._find_entity_for_token(obj_token, entity_spans)

        if subj_ent and obj_ent and subj_ent.id != obj_ent.id:
            # Avoid duplicate relations
            existing = {(r.source, r.target, r.label) for r in relations}
            if (subj_ent.id, obj_ent.id, label) not in existing:
                relation = Relation(
                    source=subj_ent.id,
                    target=obj_ent.id,
                    type="semantic",
                    label=label,
                    confidence=0.75,
                )
                relations.append(relation)

    def _estimate_ner_confidence(self, ent: Any) -> float:
        """Estimate confidence for a named entity.

        Args:
            ent: spaCy entity span.

        Returns:
            Confidence score in [0, 1].
        """
        # NER entities get higher base confidence
        base_confidence = 0.88
        length_bonus = min(len(ent.text.split()) * 0.02, 0.07)
        return min(base_confidence + length_bonus, 0.95)

    def _estimate_chunk_confidence(self, chunk: Any) -> float:
        """Estimate confidence for a noun chunk.

        Args:
            chunk: spaCy noun chunk span.

        Returns:
            Confidence score in [0, 1].
        """
        # Noun chunks get slightly lower confidence than NER
        base_confidence = 0.75
        
        # Proper nouns get a boost
        if chunk.root.pos_ == "PROPN":
            base_confidence = 0.82
        
        return base_confidence

    def _get_label_description(self, label: str) -> str:
        """Get human-readable description of NER label."""
        descriptions = {
            "PERSON": "Person name",
            "ORG": "Organization",
            "GPE": "Geopolitical entity",
            "DATE": "Date or time period",
            "MONEY": "Monetary value",
            "PRODUCT": "Product name",
            "EVENT": "Event name",
            "LOC": "Location",
            "OBJECT": "Object or concept",
        }
        return descriptions.get(label, label)

    def _find_entity_for_token(
        self, token: Any, entity_spans: dict[tuple[int, int], Entity]
    ) -> Entity | None:
        """Find entity that contains the given token.
        
        Searches both exact matches and overlapping spans.
        """
        token_start = token.idx
        token_end = token.idx + len(token.text)
        
        for (start, end), entity in entity_spans.items():
            if start is not None and end is not None:
                # Check if token is within entity span
                if start <= token_start and token_end <= end:
                    return entity
                # Also check if entity is within token's noun chunk
                if token_start <= start and end <= token_end:
                    return entity
        return None
