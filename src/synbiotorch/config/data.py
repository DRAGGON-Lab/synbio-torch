"""Input sources, tokenization, encoding, splits and packing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator

from synbiotorch.exceptions import ConfigError


class CorpusConfig(BaseModel):
    source: Literal["fasta", "sbol", "genbank", "table", "synthetic", "sbol_db"] = "synthetic"

    # sbol_db source
    base_url: str | None = None
    username: str | None = None
    password: str | None = None
    record_class: str | None = None
    role: str | None = None
    document_id: str | None = None

    # file sources (fasta / sbol / genbank)
    path: str | None = None
    # Roots identities for GenBank import and the SBOL2->3 upgrade fallback.
    namespace: str | None = None
    # FASTA/table alphabet; "auto" detects DNA/RNA/protein from sequence content.
    alphabet: Literal["auto", "dna", "rna", "protein"] = "auto"

    # table source (CSV/TSV): which columns hold the sequence, label, and id.
    sequence_column: str | None = None
    label_column: str | None = None
    id_column: str | None = None

    # synthetic source (in-memory fixture generator, for development/testing)
    n: int = 64
    synthetic_seed: int = 0

    # Where to read the supervised label from. For sbol_db this is a predicate
    # local-name looked up in the object's `data` slice; for FASTA it is parsed
    # from the header; for SBOL files it is an annotation predicate local-name.
    # None means unlabeled (pretraining).
    label_key: str | None = None

    cache_dir: str = ".synbiotorch_cache"
    # Rows per Parquet shard when materializing. Sharding keeps both writing and
    # streaming memory-bounded over a corpus larger than RAM.
    shard_size: int = 50_000

    @model_validator(mode="after")
    def _check_source(self) -> "CorpusConfig":
        if self.source == "sbol_db" and not self.base_url:
            raise ConfigError("corpus.base_url is required when source is 'sbol_db'")
        if self.source in ("fasta", "sbol", "genbank", "table") and not self.path:
            raise ConfigError(f"corpus.path is required when source is '{self.source}'")
        if self.source == "genbank" and not self.namespace:
            raise ConfigError("corpus.namespace is required when source is 'genbank'")
        if self.source == "table" and not self.sequence_column:
            raise ConfigError("corpus.sequence_column is required when source is 'table'")
        return self


class TokenizerConfig(BaseModel):
    kind: Literal["hf", "kmer", "nonoverlap_kmer", "char"] = "hf"
    k: int = 6
    stride: int = 1
    max_length: int = 512
    model_name: str = "zhihan1996/DNABERT-2-117M"
    # char tokenizer alphabet: nucleotide or protein.
    alphabet: Literal["dna", "protein"] = "dna"


class EncoderConfig(BaseModel):
    kind: Literal["sequence", "structure_aware", "graph"] = "sequence"
    # structure_aware: role IRIs that get dedicated boundary markers (None = a
    # default SO set); whether to mark reverse-complement features.
    roles: tuple[str, ...] | None = None
    mark_orientation: bool = True


class SplitConfig(BaseModel):
    # ``hash`` assigns each record to a partition by hashing its IRI, so the split
    # needs no global index and is stable as the corpus grows — required for the
    # streaming path. ``random``/``stratified`` are the in-memory index splits.
    # ``column`` honors a partition the source already carries (a ``split`` field
    # per record valued ``train``/``val``/``test``), for datasets that ship a
    # fixed, published split; ``ratios`` are unused in that case.
    strategy: Literal["random", "stratified", "hash", "column"] = "random"
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    # Raw-field key read when ``strategy == 'column'``.
    column: str = "split"

    @model_validator(mode="after")
    def _check_ratios(self) -> "SplitConfig":
        if abs(sum(self.ratios) - 1.0) > 1e-6:
            raise ConfigError(f"splits.ratios must sum to 1.0, got {self.ratios}")
        return self


class PackingConfig(BaseModel):
    """Token packing for language-model pretraining: concatenate tokenized
    documents into fixed-length ``block_size`` blocks with no padding."""

    enabled: bool = False
    block_size: int = 512
