from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

CURRENT_SCHEMA_VERSION = 1

_DOC_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_CATALOG_FIELDS = {
    "schema_version",
    "content_roots",
    "taxonomy",
    "documents",
}
_DOCUMENT_FIELDS = {
    "title",
    "content_uri",
    "media_type",
    "source",
    "attraction",
    "category",
    "last_verified_at",
    "review_after",
}


class CatalogError(ValueError):
    """Raised when the document catalog violates its contract."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys."""


def _construct_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}

    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise CatalogError(f"目录中存在重复键：{key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)

    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


@dataclass(frozen=True)
class CatalogEntry:
    doc_id: str
    title: str
    content_uri: str
    content_path: Path
    media_type: str
    source: str
    attraction: str | None = None
    category: str | None = None
    last_verified_at: str | None = None
    review_after: str | None = None

    def to_metadata(self) -> dict[str, str]:
        metadata = {
            "doc_id": self.doc_id,
            "title": self.title,
            "content_uri": self.content_uri,
            "media_type": self.media_type,
            "source": self.source,
        }

        for key in (
            "attraction",
            "category",
            "last_verified_at",
            "review_after",
        ):
            value = getattr(self, key)
            if value is not None:
                metadata[key] = value

        return metadata


@dataclass(frozen=True)
class Catalog:
    schema_version: int
    project_root: Path
    catalog_path: Path
    content_roots: tuple[str, ...]
    attractions: tuple[str, ...]
    categories: tuple[str, ...]
    entries: tuple[CatalogEntry, ...]


def _require_text(value: Any, field: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{context}: {field} 必须是非空字符串")
    return value.strip()


def _normalize_relative_path(value: Any, field: str, context: str) -> str:
    raw_path = _require_text(value, field, context).replace("\\", "/")
    path = PurePosixPath(raw_path)

    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise CatalogError(f"{context}: {field} 必须是项目内的相对路径")

    return path.as_posix()


def _normalize_date(value: Any, field: str, context: str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()).isoformat()
        except ValueError as error:
            raise CatalogError(
                f"{context}: {field} 必须是 YYYY-MM-DD 日期"
            ) from error
    raise CatalogError(f"{context}: {field} 必须是 YYYY-MM-DD 日期")


def _read_taxonomy(
    raw_taxonomy: Any,
    name: str,
) -> tuple[str, ...]:
    if raw_taxonomy is None:
        return ()
    if not isinstance(raw_taxonomy, dict):
        raise CatalogError("taxonomy 必须是映射")

    values = raw_taxonomy.get(name, {})
    if not isinstance(values, dict):
        raise CatalogError(f"taxonomy.{name} 必须是映射")

    normalized: list[str] = []
    for key, label in values.items():
        normalized.append(_require_text(key, f"{name} 键", "taxonomy"))
        _require_text(label, f"{name}.{key} 标签", "taxonomy")
    return tuple(normalized)


def _resolve_inside_root(
    project_root: Path,
    relative_path: str,
    context: str,
) -> Path:
    resolved_root = project_root.resolve()
    resolved_path = (resolved_root / relative_path).resolve()

    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as error:
        raise CatalogError(f"{context}: 路径超出项目范围") from error

    return resolved_path


def _parse_entry(
    doc_id: Any,
    raw_entry: Any,
    *,
    project_root: Path,
    content_root_paths: tuple[Path, ...],
    attractions: tuple[str, ...],
    categories: tuple[str, ...],
) -> CatalogEntry:
    if not isinstance(doc_id, str) or not _DOC_ID_PATTERN.fullmatch(doc_id):
        raise CatalogError(f"非法 doc_id：{doc_id!r}")
    context = f"documents.{doc_id}"

    if not isinstance(raw_entry, dict):
        raise CatalogError(f"{context} 必须是映射")

    missing = {"title", "content_uri", "media_type", "source"} - set(raw_entry)
    unexpected = set(raw_entry) - _DOCUMENT_FIELDS
    if missing:
        raise CatalogError(f"{context} 缺少字段：{sorted(missing)}")
    if unexpected:
        raise CatalogError(f"{context} 存在未知字段：{sorted(unexpected)}")

    content_uri = _normalize_relative_path(
        raw_entry["content_uri"],
        "content_uri",
        context,
    )
    content_path = _resolve_inside_root(project_root, content_uri, context)

    if not any(content_path.is_relative_to(root) for root in content_root_paths):
        raise CatalogError(f"{context}: content_uri 不在 content_roots 中")
    if not content_path.is_file():
        raise CatalogError(f"{context}: 内容文件不存在：{content_uri}")

    attraction = raw_entry.get("attraction")
    if attraction is not None:
        attraction = _require_text(attraction, "attraction", context)
        if attractions and attraction not in attractions:
            raise CatalogError(f"{context}: 未登记的 attraction：{attraction}")

    category = raw_entry.get("category")
    if category is not None:
        category = _require_text(category, "category", context)
        if categories and category not in categories:
            raise CatalogError(f"{context}: 未登记的 category：{category}")

    last_verified_at = raw_entry.get("last_verified_at")
    review_after = raw_entry.get("review_after")
    if last_verified_at is not None:
        last_verified_at = _normalize_date(
            last_verified_at,
            "last_verified_at",
            context,
        )
    if review_after is not None:
        review_after = _normalize_date(review_after, "review_after", context)
    if (
        last_verified_at is not None
        and review_after is not None
        and date.fromisoformat(review_after) < date.fromisoformat(last_verified_at)
    ):
        raise CatalogError(f"{context}: review_after 不能早于 last_verified_at")

    return CatalogEntry(
        doc_id=doc_id,
        title=_require_text(raw_entry["title"], "title", context),
        content_uri=content_uri,
        content_path=content_path,
        media_type=_require_text(
            raw_entry["media_type"],
            "media_type",
            context,
        ),
        source=_require_text(raw_entry["source"], "source", context),
        attraction=attraction,
        category=category,
        last_verified_at=last_verified_at,
        review_after=review_after,
    )


def load_catalog(
    catalog_path: str | Path = "catalog/catalog.yaml",
    *,
    project_root: str | Path | None = None,
) -> Catalog:
    """Load the control-plane catalog at the system boundary."""
    resolved_catalog_path = Path(catalog_path).resolve()
    if not resolved_catalog_path.is_file():
        raise CatalogError(f"Catalog 不存在：{resolved_catalog_path}")

    root = (
        Path(project_root).resolve()
        if project_root is not None
        else resolved_catalog_path.parent.parent
    )

    try:
        raw = yaml.load(
            resolved_catalog_path.read_text(encoding="utf-8"),
            Loader=_UniqueKeyLoader,
        )
    except yaml.YAMLError as error:
        raise CatalogError(f"Catalog YAML 解析失败：{error}") from error

    if not isinstance(raw, dict):
        raise CatalogError("Catalog 根节点必须是映射")
    if set(raw) != _CATALOG_FIELDS:
        raise CatalogError(
            f"Catalog 字段必须为：{sorted(_CATALOG_FIELDS)}"
        )

    schema_version = raw["schema_version"]
    if schema_version != CURRENT_SCHEMA_VERSION:
        raise CatalogError(
            f"不支持的 Catalog Schema：{schema_version!r}；"
            "请先通过 Catalog 迁移层转换"
        )

    raw_roots = raw["content_roots"]
    if not isinstance(raw_roots, list) or not raw_roots:
        raise CatalogError("content_roots 必须是非空列表")

    content_roots = tuple(
        dict.fromkeys(
            _normalize_relative_path(
                item,
                "content_roots[]",
                "Catalog",
            )
            for item in raw_roots
        )
    )
    content_root_paths = tuple(
        _resolve_inside_root(root, item, "content_roots")
        for item in content_roots
    )
    for content_root in content_root_paths:
        if not content_root.is_dir():
            raise CatalogError(f"内容目录不存在：{content_root}")

    attractions = _read_taxonomy(raw["taxonomy"], "attractions")
    categories = _read_taxonomy(raw["taxonomy"], "categories")

    raw_documents = raw["documents"]
    if not isinstance(raw_documents, dict) or not raw_documents:
        raise CatalogError("documents 必须是非空映射")

    entries = tuple(
        _parse_entry(
            doc_id,
            raw_entry,
            project_root=root,
            content_root_paths=content_root_paths,
            attractions=attractions,
            categories=categories,
        )
        for doc_id, raw_entry in raw_documents.items()
    )

    content_uris = [entry.content_uri for entry in entries]
    if len(content_uris) != len(set(content_uris)):
        raise CatalogError("多个 doc_id 指向了同一个 content_uri")

    registered_paths = {entry.content_path for entry in entries}
    discovered_paths = {
        path.resolve()
        for content_root in content_root_paths
        for path in content_root.rglob("*")
        if path.is_file()
    }
    unregistered = sorted(
        path.relative_to(root).as_posix()
        for path in discovered_paths - registered_paths
    )
    if unregistered:
        raise CatalogError(f"发现未登记的内容文件：{unregistered}")

    return Catalog(
        schema_version=CURRENT_SCHEMA_VERSION,
        project_root=root,
        catalog_path=resolved_catalog_path,
        content_roots=content_roots,
        attractions=attractions,
        categories=categories,
        entries=entries,
    )
