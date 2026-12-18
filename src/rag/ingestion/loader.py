from __future__ import annotations

import re
from pathlib import Path

import yaml
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

FRONT_MATTER_PATTERN = re.compile(
    r"\A---\r?\n"
    r"(?P<metadata>.*?)"
    r"\r?\n---\r?\n?"
    r"(?P<body>.*)"
    r"\Z",
    flags=re.DOTALL,
)


REQUIRED_METADATA = (
    "doc_id",
    "title",
    "attraction",
    "category",
    "source",
    "updated_at",
)

ALLOWED_ATTRACTIONS = {
    "forbidden_city",
    "temple_of_heaven",
    "summer_palace",
}

ALLOWED_CATEGORIES = {
    "history",
    "highlights",
    "culture",
    "visiting",
}


class DocumentFormatError(ValueError):
    """知识库文档不符合项目约定时抛出。"""


def load_manifest(knowledge_base_dir: Path) -> dict[str, str]:
    """读取并校验 文件路径 -> 预期 doc_id 的门禁清单。"""
    manifest_path = knowledge_base_dir / "manifest.yaml"
    if not manifest_path.is_file():
        raise DocumentFormatError(f"缺少门禁清单：{manifest_path}")
    
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise DocumentFormatError("manifest.yaml 的 version 必须为 1")

    documents = raw.get("documents")
    if not isinstance(documents, dict) or not documents:
        raise DocumentFormatError("manifest.yaml 缺少 documents 映射")

    manifest: dict[str, str] = {}

    for raw_path, raw_doc_id in documents.items():
        if not isinstance(raw_path, str) or not isinstance(raw_doc_id, str):
            raise DocumentFormatError("manifest 的文件路径和 doc_id 必须是字符串")

        relative_path = Path(raw_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise DocumentFormatError(f"非法文件路径：{raw_path}")
        file_path = relative_path.as_posix()
        doc_id = raw_doc_id.strip()

        if not doc_id:
            raise DocumentFormatError(f"{file_path} 的预期 doc_id 不能为空")

        manifest[file_path] = doc_id
    if len(set(manifest.values())) != len(manifest):
        raise DocumentFormatError("manifest 中存在重复的 doc_id")

    return manifest

def parse_markdown_document(
    path: Path,
    file_path: str,
    expected_doc_id: str,
) -> Document:
    """使用 LangChain TextLoader 读取文件，再转换为规范的 Document。"""
    loaded = TextLoader(str(path), encoding="utf-8").load()
    raw_text = loaded[0].page_content

    match = FRONT_MATTER_PATTERN.match(raw_text)
    if match is None:
        raise DocumentFormatError(f"{file_path} 缺少 YAML Front Matter")

    parsed = yaml.safe_load(match.group("metadata"))
    if not isinstance(parsed, dict):
        raise DocumentFormatError(f"{file_path} 的 Front Matter 必须是键值对")
    
    keys = set(parsed)
    missing = set(REQUIRED_METADATA) - keys
    unexpected = keys - set(REQUIRED_METADATA)

    if missing:
        raise DocumentFormatError(f"{file_path} 缺少字段：{sorted(missing)}")

    if unexpected:
        raise DocumentFormatError(f"{file_path} 存在多余字段：{sorted(unexpected)}")

    if any(parsed.get(key) is None for key in REQUIRED_METADATA):
        raise DocumentFormatError(f"{file_path} 存在空 Metadata 字段")

    metadata = {
        key: str(parsed[key]).strip()
        for key in REQUIRED_METADATA
    }

    if any(not value for value in metadata.values()):
        raise DocumentFormatError(f"{file_path} 存在空白 Metadata 值")
    
    actual_doc_id = metadata["doc_id"]
    if actual_doc_id != expected_doc_id:
        raise DocumentFormatError(
            f"{file_path} 的 doc_id 应为 {expected_doc_id!r}，"
            f"实际为 {actual_doc_id!r}"
        )

    if metadata["attraction"] not in ALLOWED_ATTRACTIONS:
        raise DocumentFormatError(
            f"{file_path} 的 attraction 非法：{metadata['attraction']!r}"
        )

    if metadata["category"] not in ALLOWED_CATEGORIES:
        raise DocumentFormatError(
            f"{file_path} 的 category 非法：{metadata['category']!r}"
        )

    body = match.group("body").strip()
    if not body:
        raise DocumentFormatError(f"{file_path} 的正文为空")

    metadata["file_path"] = file_path
    return Document(page_content=body, metadata=metadata)

def load_knowledge_base(
    knowledge_base_dir: str | Path,
) -> list[Document]:
    """加载整个知识库，并执行文件集合与文档身份门禁。"""
    root = Path(knowledge_base_dir)

    if not root.is_dir():
        raise FileNotFoundError(f"知识库目录不存在：{root}")

    manifest = load_manifest(root)

    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.glob("*/*.md")
    }
    expected_paths = set(manifest)

    unregistered = sorted(actual_paths - expected_paths)
    missing = sorted(expected_paths - actual_paths)

    if unregistered:
        raise DocumentFormatError(
            f"发现未登记文档：{unregistered}"
        )

    if missing:
        raise DocumentFormatError(
            f"Manifest 登记的文档不存在：{missing}"
        )

    documents: list[Document] = []

    for file_path in sorted(actual_paths):
        document = parse_markdown_document(
            path=root / file_path,
            file_path=file_path,
            expected_doc_id=manifest[file_path],
        )
        documents.append(document)

    return documents