"""RAG 引擎：基于 LlamaIndex 检索 + OpenAI SDK 生成的药品说明书问答系统

本模块对外提供：
    - build_index / load_index：构建或加载向量索引
    - get_query_engine：一键获取可查询的 RAG 引擎
    - RAGEngine：执行检索 + 生成的查询引擎类
    - RAGResponse：统一返回格式
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 优先使用本地缓存，避免 sentence-transformers 启动时去 HF 验证更新而被网络抖动卡死。
# 模型首次下载仍会联网（走上面的 mirror）；缓存命中后即视为离线可用。
os.environ.setdefault('HF_HUB_OFFLINE', '1')

from data.loader import load_documents_from_json
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor.metadata_replacement import MetadataReplacementPostProcessor
from llama_index.core import VectorStoreIndex
from llama_index.core import load_index_from_storage
from llama_index.core import StorageContext
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# OpenAI 客户端：绕过 llama-index 的 LLM 包装器，直接通过中转站调用
_llm_client = OpenAI(
    api_key=os.getenv("OPENAI_KEY"),
    base_url="https://api.ofox.ai/v1",
    timeout=120.0,
    max_retries=3,
)
_LLM_MODEL = "gpt-4o-mini"


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """通过 OpenAI SDK 调用 LLM。

    Args:
        system_prompt: 系统提示词。
        user_prompt: 用户提示词。

    Returns:
        LLM 生成的文本回复。
    """
    resp = _llm_client.chat.completions.create(
        model=_LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content


def build_index(data_dir: str, persist_dir: str):
    """从 JSON 文件构建向量索引并持久化到磁盘。

    Args:
        data_dir: 包含药品说明书 JSON 文件的目录路径。
        persist_dir: 索引持久化目标目录。

    Returns:
        构建完成的 VectorStoreIndex 实例。
    """
    print("Loading documents...")
    documents = load_documents_from_json(data_dir)
    print(f"Loaded {len(documents)} documents")
    node_parser = SentenceWindowNodeParser.from_defaults(window_size=2)

    print("Building index (this may take a while)...")
    index = VectorStoreIndex.from_documents(documents, transformations=[node_parser])
    print("Index built successfully")
    index.storage_context.persist(persist_dir)
    print(f"Index persisted to {persist_dir}")
    return index


def load_index(persist_dir: str):
    """从磁盘加载已持久化的向量索引。

    Args:
        persist_dir: 索引持久化所在目录。

    Returns:
        加载完成的 VectorStoreIndex 实例。
    """
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)
    return index


class RAGEngine:
    """自定义 Query Engine：LlamaIndex 负责检索 + OpenAI SDK 负责生成。"""

    def __init__(self, index, similarity_top_k: int = 3):
        """初始化 RAG 引擎。

        Args:
            index: 已构建的 VectorStoreIndex 实例。
            similarity_top_k: 检索返回的 top-k 节点数量。
        """
        self._retriever = index.as_retriever(similarity_top_k=similarity_top_k)
        self._postprocessor = MetadataReplacementPostProcessor(target_metadata_key="window")

    def query(self, query_str: str):
        """执行一次完整的 RAG 查询：检索 → 后处理 → 生成。

        Args:
            query_str: 用户的自然语言问题。

        Returns:
            RAGResponse 对象，包含答案文本与引用来源 metadata。
        """
        nodes = self._retriever.retrieve(query_str)
        nodes = self._postprocessor.postprocess_nodes(nodes)

        context_parts = []
        sources = []
        for node in nodes:
            context_parts.append(node.node.text)
            sources.append(node.node.metadata)
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are a pharmaceutical knowledge assistant. Answer the question STRICTLY "
            "based on the provided drug label context. Always cite the drug name and "
            "section name as source.\n\n"
            "IMPORTANT — recognize the limits of drug labels:\n"
            "A drug label only contains information about ONE drug, approved at the time "
            "of labeling. It does NOT contain:\n"
            "  - recent clinical trials or post-marketing studies\n"
            "  - FDA safety updates issued after labeling\n"
            "  - comparisons against other drugs not mentioned in the label\n"
            "  - alternative treatments or treatment guidelines\n"
            "  - real-world evidence, meta-analyses, or expert recommendations\n\n"
            "If the question asks for ANY of the above, do not attempt to answer from the "
            "label. Instead, respond with EXACTLY this phrase:\n"
            "\"This question requires information beyond the drug label and I don't know "
            "the answer from the provided context.\"\n\n"
            "Otherwise, answer strictly from the context. If the context is insufficient "
            "even for a label-scope question, say \"I don't know.\""
        )
        user_prompt = (
            f"Context from drug labels:\n{context}\n\n"
            f"Question: {query_str}\n\n"
            f"Answer based strictly on the context above:"
        )
        answer = _call_llm(system_prompt, user_prompt)

        return RAGResponse(answer, sources)

    def retrieve_with_scores(self, query_str: str):
        """仅执行检索，返回带 score 的节点列表（不调用 LLM，供 Router 决策使用）。

        Args:
            query_str: 用户的自然语言问题。

        Returns:
            带 score 字段的节点列表。
        """
        return self._retriever.retrieve(query_str)


class RAGResponse:
    """RAG 查询的统一返回格式，与 LlamaIndex QueryEngine 输出兼容。"""

    def __init__(self, response: str, sources: list):
        """初始化返回对象。

        Args:
            response: LLM 生成的答案文本。
            sources: 检索命中节点的 metadata 列表。
        """
        self.response = response
        self.source_nodes = sources


def get_query_engine(data_dir: str, persist_dir: str) -> RAGEngine:
    """获取 RAG 查询引擎；若索引已存在则加载，否则构建。

    Args:
        data_dir: 药品说明书 JSON 文件目录。
        persist_dir: 索引持久化目录。

    Returns:
        已就绪的 RAGEngine 实例。
    """
    if os.path.exists(persist_dir):
        index = load_index(persist_dir)
    else:
        index = build_index(data_dir, persist_dir)
    return RAGEngine(index)
