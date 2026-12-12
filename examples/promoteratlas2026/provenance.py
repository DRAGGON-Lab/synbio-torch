"""Static release pins. No user-supplied manifests or network fallback."""

import hashlib
from datetime import date
from pathlib import Path
from typing import Annotated, Literal
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

HERE = Path(__file__).parent
SUPPLEMENT = "41467_2026_72837_MOESM3_ESM.csv"
METRICS = "outputs/transcription_prediction/comprehensive_metrics.csv"
SUMMARY = "outputs/transcription_prediction/summary_table.csv"
ORDER = ("lafleur3a", "urtecho3c", "hossain3d", "yuS3")
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Pin(Strict):
    sha256: SHA256
    size: PositiveInt

    def verify(self, data: bytes, label: str) -> bytes:
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"{label} size or SHA256 mismatch")
        return data

    def check_file(self, path: Path) -> None:
        with path.open("rb") as stream:
            if path.stat().st_size != self.size or hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"{path} size or SHA256 mismatch")


class Source(Pin):
    url: str = Field(pattern="^https://")


class Archive(Source):
    repository: str
    commit: str = Field(pattern="^[0-9a-f]{40}$")
    version: Literal["Main"]
    doi: str
    prefix: str
    license: Literal["MIT"]
    license_sha256: SHA256
    md5: str

    def member(self, archive: ZipFile, name: str, pin: Pin) -> bytes:
        if archive.comment != self.commit.encode():
            raise ValueError("Archive commit mismatch")
        return pin.verify(archive.read(self.prefix + name), name)


class Checkpoint(Pin):
    software_member: str
    paper_member: str


class Dataset(Pin):
    member: str
    rows: PositiveInt
    paper_n: PositiveInt
    display: str


class Architecture(Strict):
    input_channels: Literal[4]
    width: Literal[128]
    blocks: Literal[8]
    heads: Literal[8]
    expression_length: Literal[86]
    output_channels: Literal[4]


class Manifest(Strict):
    doi: Literal["10.1038/s41467-026-72837-3"]
    version: Literal["PMC13377108.1"]
    retrieved_utc: date
    base_commit: str = Field(pattern="^[0-9a-f]{40}$")
    publication: dict[str, Source]
    archives: dict[str, Archive]
    checkpoints: dict[str, Checkpoint]
    datasets: dict[str, Dataset]
    analysis: dict[str, Pin]
    architecture: Architecture
    evidence: dict[str, list[str]]
    corpus: dict[str, str | int | None]


def manifest() -> Manifest:
    m = Manifest.model_validate_json((HERE / "manifest.json").read_bytes())
    if (
        set(m.datasets) != set(ORDER)
        or set(m.archives) != {"PromoterAtlas", "PromoterAtlas_paper"}
        or SUPPLEMENT not in m.publication
        or not {METRICS, SUMMARY} <= m.analysis.keys()
        or "promoteratlas-base.pt" not in m.checkpoints
        or len(m.checkpoints) != 6
    ):
        raise ValueError("Incomplete release manifest")
    return m
