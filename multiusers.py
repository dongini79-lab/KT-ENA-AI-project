"""멀티유저/멀티세션 RAG 챗봇 — user 테이블 인증 + Supabase 세션/벡터 저장."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ──────────────────────────────────────────────
# 경로 및 환경 변수
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 10
PBKDF2_ITERATIONS = 120_000
CHATBOT_NAME = "ENA RAG 챗봇"

ANSWER_FORMAT_INSTRUCTION = """
답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요.
주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요.
답변은 서술형으로 작성하되 존대말을 사용하세요.
완전한 문장으로 서술하세요.
구분선(---, ===, ___) 사용 금지.
취소선(~~텍스트~~) 사용 금지.
참조 표시나 출처 문구 사용 금지.
"""

RAG_SYSTEM_PROMPT = (
    "너는 매우 친절한 선생님이야. 답변은 매우 쉽게 중학생 레벨에서 이해할 수 있도록 해줘. "
    "그러나 내용은 생략하는 것 없이 모두 답을 해줘. 모르면 모른다고 답해줘. 말투는 존대말 한글로 해줘. "
    + ANSWER_FORMAT_INSTRUCTION
)

DIRECT_LLM_SYSTEM_PROMPT = (
    "당신은 친절하고 유능한 AI 어시스턴트입니다. "
    + ANSWER_FORMAT_INSTRUCTION
)

FOLLOW_UP_SYSTEM_PROMPT = (
    "사용자와 AI의 대화를 바탕으로, 사용자가 이어서 물어볼 만한 질문 3개를 생성하세요. "
    "각 질문은 한 줄로 작성하고, 번호 없이 질문만 줄바꿈으로 구분하세요. "
    "질문만 출력하고 다른 설명은 하지 마세요."
)

TITLE_SYSTEM_PROMPT = (
    "다음 질문과 답변을 바탕으로 세션 제목을 만드세요. "
    "제목은 한글로 8~20자 이내로 작성하고, 제목만 출력하세요. "
    "따옴표·번호·설명은 넣지 마세요."
)


# ──────────────────────────────────────────────
# 시크릿 로딩 (st.secrets > .env)
# ──────────────────────────────────────────────
def _read_secret(key: str) -> str:
    """Streamlit Cloud secrets 우선, 없으면 환경변수/.env."""
    try:
        if key in st.secrets:
            value = st.secrets[key]
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        pass
    return (os.getenv(key) or "").strip()


def load_api_keys() -> tuple[str, str, str]:
    return (
        _read_secret("OPENAI_API_KEY"),
        _read_secret("SUPABASE_URL"),
        _read_secret("SUPABASE_ANON_KEY"),
    )


OPENAI_API_KEY = ""
SUPABASE_URL = ""
SUPABASE_ANON_KEY = ""


def refresh_api_keys() -> None:
    """Streamlit 런타임에서 secrets/.env 키를 다시 로드한다."""
    global OPENAI_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY
    OPENAI_API_KEY, SUPABASE_URL, SUPABASE_ANON_KEY = load_api_keys()


# 초기 로드 (.env). st.secrets는 main()에서 재로드.
refresh_api_keys()


# ──────────────────────────────────────────────
# 로깅
# ──────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("multiusers_chatbot")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Streamlit Cloud 등 읽기 전용 배포 환경에서는 파일 로그 생성이 실패할 수 있음
    log_file: Path | None = None
    for candidate_dir in (
        PROJECT_ROOT / "logs",
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ):
        try:
            candidate_dir.mkdir(parents=True, exist_ok=True)
            log_file = candidate_dir / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.WARNING)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            break
        except OSError:
            log_file = None
            continue

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.propagate = False

    for noisy_logger in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
        "supabase",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logger


LOGGER = setup_logging()


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────
def remove_separators(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"~~(.+?)~~", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"^[\-\=_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_memory_context(memory: list[dict[str, str]], limit: int = 50) -> str:
    recent = memory[-limit:]
    lines: list[str] = []
    for item in recent:
        role = "사용자" if item["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def append_follow_up_section(answer: str, follow_up_questions: list[str]) -> str:
    section_lines = ["### 💡 다음에 물어볼 수 있는 질문들"]
    for idx, question in enumerate(follow_up_questions[:3], start=1):
        section_lines.append(f"{idx}. {question.strip()}")
    return f"{answer.rstrip()}\n\n" + "\n".join(section_lines)


def parse_follow_up_questions(raw_text: str) -> list[str]:
    questions: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            questions.append(cleaned)
    return questions[:3]


def missing_keys_message() -> str | None:
    missing: list[str] = []
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")
    if not SUPABASE_URL:
        missing.append("SUPABASE_URL")
    if not SUPABASE_ANON_KEY:
        missing.append("SUPABASE_ANON_KEY")
    if not missing:
        return None
    return f"다음 키가 설정되지 않았습니다: {', '.join(missing)}"


def current_user_id() -> str | None:
    return st.session_state.get("user_id")


# ──────────────────────────────────────────────
# 비밀번호 해시 (평문 저장 금지)
# ──────────────────────────────────────────────
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algo, iterations_s, salt, stored_hex = password_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations_s),
        )
        return secrets.compare_digest(digest.hex(), stored_hex)
    except Exception:
        return False


# ──────────────────────────────────────────────
# Supabase 클라이언트
# ──────────────────────────────────────────────
@st.cache_resource
def get_supabase_client() -> Client | None:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        return None
    try:
        return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    except Exception as exc:
        LOGGER.error("Supabase 클라이언트 생성 실패: %s", exc)
        return None


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        openai_api_key=OPENAI_API_KEY,
    )


# ──────────────────────────────────────────────
# 사용자 인증 (user 테이블) — Supabase Auth 미사용
# ──────────────────────────────────────────────
def register_user(
    supabase: Client,
    login_id: str,
    password: str,
) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."
    if len(login_id) < 3:
        return False, "아이디는 3자 이상이어야 합니다."
    if len(password) < 8:
        return False, "비밀번호는 8자 이상이어야 합니다."

    try:
        existing = (
            supabase.table("user")
            .select("id")
            .eq("login_id", login_id)
            .limit(1)
            .execute()
        )
        if existing.data:
            return False, "이미 사용 중인 아이디입니다."

        supabase.table("user").insert(
            {
                "login_id": login_id,
                "password_hash": hash_password(password),
            }
        ).execute()
        return True, "회원가입이 완료되었습니다. 로그인해 주세요."
    except Exception as exc:
        LOGGER.error("회원가입 실패: %s", exc)
        return False, f"회원가입 중 오류가 발생했습니다: {exc}"


def authenticate_user(
    supabase: Client,
    login_id: str,
    password: str,
) -> tuple[dict[str, Any] | None, str | None]:
    login_id = login_id.strip()
    if not login_id or not password:
        return None, "아이디와 비밀번호를 입력해 주세요."

    try:
        result = (
            supabase.table("user")
            .select("id, login_id, password_hash")
            .eq("login_id", login_id)
            .limit(1)
            .execute()
        )
        rows = result.data or []
        if not rows:
            return None, "아이디 또는 비밀번호가 올바르지 않습니다."

        row = rows[0]
        if not verify_password(password, row.get("password_hash") or ""):
            return None, "아이디 또는 비밀번호가 올바르지 않습니다."

        return {"id": row["id"], "login_id": row["login_id"]}, None
    except Exception as exc:
        LOGGER.error("로그인 실패: %s", exc)
        return None, f"로그인 중 오류가 발생했습니다: {exc}"


def set_logged_in_user(user: dict[str, Any]) -> None:
    st.session_state.authenticated = True
    st.session_state.user_id = user["id"]
    st.session_state.login_id = user["login_id"]
    reset_screen_state()


def logout_user() -> None:
    st.session_state.authenticated = False
    st.session_state.user_id = None
    st.session_state.login_id = None
    reset_screen_state()


# ──────────────────────────────────────────────
# 세션 DB 헬퍼 (항상 user_id 필터)
# ──────────────────────────────────────────────
def fetch_sessions(supabase: Client, user_id: str) -> list[dict[str, Any]]:
    try:
        result = (
            supabase.table("chat_sessions")
            .select("id, title, created_at, updated_at")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .execute()
        )
        return result.data or []
    except Exception as exc:
        LOGGER.error("세션 목록 조회 실패: %s", exc)
        return []


def ensure_session_row(
    supabase: Client,
    session_id: str,
    user_id: str,
    title: str = "새 세션",
) -> bool:
    try:
        existing = (
            supabase.table("chat_sessions")
            .select("id")
            .eq("id", session_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if existing.data:
            return True
        supabase.table("chat_sessions").insert(
            {"id": session_id, "user_id": user_id, "title": title}
        ).execute()
        return True
    except Exception as exc:
        LOGGER.error("세션 행 생성 실패: %s", exc)
        return False


def update_session_title(
    supabase: Client,
    session_id: str,
    user_id: str,
    title: str,
) -> None:
    try:
        supabase.table("chat_sessions").update(
            {"title": title, "updated_at": datetime.utcnow().isoformat()}
        ).eq("id", session_id).eq("user_id", user_id).execute()
    except Exception as exc:
        LOGGER.error("세션 제목 갱신 실패: %s", exc)


def replace_session_messages(
    supabase: Client,
    session_id: str,
    user_id: str,
    chat_history: list[dict[str, str]],
) -> bool:
    try:
        supabase.table("chat_messages").delete().eq(
            "session_id", session_id
        ).eq("user_id", user_id).execute()
        if not chat_history:
            return True
        rows = [
            {
                "session_id": session_id,
                "user_id": user_id,
                "role": msg["role"],
                "content": msg["content"],
            }
            for msg in chat_history
            if msg.get("role") in ("user", "assistant") and msg.get("content")
        ]
        if rows:
            supabase.table("chat_messages").insert(rows).execute()
        supabase.table("chat_sessions").update(
            {"updated_at": datetime.utcnow().isoformat()}
        ).eq("id", session_id).eq("user_id", user_id).execute()
        return True
    except Exception as exc:
        LOGGER.error("메시지 저장 실패: %s", exc)
        return False


def load_session_messages(
    supabase: Client,
    session_id: str,
    user_id: str,
) -> list[dict[str, str]]:
    try:
        result = (
            supabase.table("chat_messages")
            .select("role, content, created_at")
            .eq("session_id", session_id)
            .eq("user_id", user_id)
            .order("created_at")
            .execute()
        )
        return [
            {"role": row["role"], "content": row["content"]}
            for row in (result.data or [])
        ]
    except Exception as exc:
        LOGGER.error("메시지 로드 실패: %s", exc)
        return []


def session_belongs_to_user(
    supabase: Client,
    session_id: str,
    user_id: str,
) -> bool:
    try:
        result = (
            supabase.table("chat_sessions")
            .select("id")
            .eq("id", session_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        return bool(result.data)
    except Exception as exc:
        LOGGER.error("세션 소유권 확인 실패: %s", exc)
        return False


def fetch_vector_file_names(supabase: Client, session_id: str) -> list[str]:
    try:
        result = (
            supabase.table("vector_documents")
            .select("file_name")
            .eq("session_id", session_id)
            .execute()
        )
        names = sorted(
            {row["file_name"] for row in (result.data or []) if row.get("file_name")}
        )
        return names
    except Exception as exc:
        LOGGER.error("벡터 파일명 조회 실패: %s", exc)
        return []


def count_vector_docs(supabase: Client, session_id: str) -> int:
    try:
        result = (
            supabase.table("vector_documents")
            .select("id", count="exact")
            .eq("session_id", session_id)
            .execute()
        )
        if result.count is not None:
            return int(result.count)
        return len(result.data or [])
    except Exception as exc:
        LOGGER.error("벡터 문서 수 조회 실패: %s", exc)
        return 0


def delete_session(supabase: Client, session_id: str, user_id: str) -> bool:
    try:
        if not session_belongs_to_user(supabase, session_id, user_id):
            return False
        supabase.table("chat_sessions").delete().eq("id", session_id).eq(
            "user_id", user_id
        ).execute()
        return True
    except Exception as exc:
        LOGGER.error("세션 삭제 실패: %s", exc)
        return False


def copy_vector_documents(
    supabase: Client,
    source_session_id: str,
    target_session_id: str,
) -> bool:
    try:
        result = (
            supabase.table("vector_documents")
            .select("content, metadata, embedding, file_name")
            .eq("session_id", source_session_id)
            .execute()
        )
        rows = result.data or []
        if not rows:
            return True

        payload = [
            {
                "session_id": target_session_id,
                "content": row["content"],
                "metadata": row.get("metadata") or {},
                "embedding": row.get("embedding"),
                "file_name": row["file_name"],
            }
            for row in rows
            if row.get("file_name") and row.get("content")
        ]
        for start in range(0, len(payload), EMBEDDING_BATCH_SIZE):
            batch = payload[start : start + EMBEDDING_BATCH_SIZE]
            supabase.table("vector_documents").insert(batch).execute()
        return True
    except Exception as exc:
        LOGGER.error("벡터 문서 복제 실패: %s", exc)
        return False


# ──────────────────────────────────────────────
# 제목 / 후속 질문 / 스트리밍
# ──────────────────────────────────────────────
def generate_session_title(user_query: str, answer: str) -> str:
    try:
        llm = get_llm(temperature=0.3)
        messages = [
            SystemMessage(content=TITLE_SYSTEM_PROMPT),
            HumanMessage(
                content=f"질문:\n{user_query}\n\n답변:\n{answer[:800]}"
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        title = remove_separators(str(content)).splitlines()[0].strip()
        title = title.strip("\"'`“”‘’")
        if not title:
            return user_query[:20] or "새 세션"
        return title[:40]
    except Exception as exc:
        LOGGER.warning("세션 제목 생성 실패: %s", exc)
        return (user_query[:20] or "새 세션").strip()


def generate_follow_up_questions(llm: Any, user_query: str, answer: str) -> list[str]:
    try:
        messages = [
            SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"사용자 질문:\n{user_query}\n\n"
                    f"AI 답변:\n{answer}\n\n"
                    "위 대화를 바탕으로 후속 질문 3개를 생성하세요."
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        questions = parse_follow_up_questions(str(content))
        while len(questions) < 3:
            questions.append("이 주제에 대해 더 자세히 설명해 주실 수 있나요?")
        return questions[:3]
    except Exception as exc:
        LOGGER.warning("후속 질문 생성 실패: %s", exc)
        return [
            "이 내용을 더 쉽게 설명해 주실 수 있나요?",
            "관련된 다른 주제도 알려 주실 수 있나요?",
            "실생활에서 어떻게 활용할 수 있나요?",
        ]


def stream_llm_response(llm: Any, messages: list[Any], placeholder: Any) -> str:
    full_response = ""
    for chunk in llm.stream(messages):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if isinstance(piece, list):
            piece = "".join(
                getattr(p, "text", str(p)) if not isinstance(p, str) else p for p in piece
            )
        if piece:
            full_response += piece
            placeholder.markdown(remove_separators(full_response))
    return remove_separators(full_response)


# ──────────────────────────────────────────────
# PDF → Supabase 벡터 직접 저장
# ──────────────────────────────────────────────
def process_pdf_files_to_supabase(
    uploaded_files: list[Any],
    supabase: Client,
    session_id: str,
    user_id: str,
) -> tuple[list[str], str | None]:
    if not OPENAI_API_KEY:
        return [], "OPENAI_API_KEY가 설정되지 않았습니다."

    if not ensure_session_row(supabase, session_id, user_id):
        return [], "세션을 Supabase에 생성하지 못했습니다."

    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed_names: list[str] = []

    for uploaded_file in uploaded_files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            if not docs:
                return [], f"'{uploaded_file.name}'에서 텍스트를 추출하지 못했습니다."

            file_name = uploaded_file.name
            for doc in docs:
                doc.metadata["file_name"] = file_name
                doc.metadata["source"] = file_name

            chunks = splitter.split_documents(docs)
            texts = [chunk.page_content for chunk in chunks]
            if not texts:
                return [], f"'{file_name}' 분할 결과가 비어 있습니다."

            supabase.table("vector_documents").delete().eq(
                "session_id", session_id
            ).eq("file_name", file_name).execute()

            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                batch_chunks = chunks[start : start + EMBEDDING_BATCH_SIZE]
                batch_texts = texts[start : start + EMBEDDING_BATCH_SIZE]
                batch_embeddings = embeddings.embed_documents(batch_texts)

                rows = []
                for chunk, embedding in zip(batch_chunks, batch_embeddings):
                    rows.append(
                        {
                            "session_id": session_id,
                            "content": chunk.page_content,
                            "metadata": chunk.metadata or {"file_name": file_name},
                            "embedding": embedding,
                            "file_name": file_name,
                        }
                    )
                supabase.table("vector_documents").insert(rows).execute()

            processed_names.append(file_name)
        except Exception as exc:
            LOGGER.error("PDF 처리 실패 (%s): %s", uploaded_file.name, exc)
            return [], f"'{uploaded_file.name}' 파일 처리 중 오류가 발생했습니다: {exc}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    st.session_state.processed_files = fetch_vector_file_names(supabase, session_id)
    st.session_state.has_vectors = count_vector_docs(supabase, session_id) > 0
    return processed_names, None


def retrieve_documents(
    supabase: Client,
    session_id: str,
    user_id: str,
    query: str,
    k: int = 10,
) -> list[Document]:
    if not session_belongs_to_user(supabase, session_id, user_id):
        LOGGER.warning("다른 사용자 세션 벡터 접근 차단: %s", session_id)
        return []

    embeddings = get_embeddings()
    query_embedding = embeddings.embed_query(query)

    try:
        result = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        rows = result.data or []
        documents: list[Document] = []
        for row in rows:
            metadata = row.get("metadata") or {}
            if isinstance(metadata, str):
                metadata = {"raw": metadata}
            metadata["file_name"] = row.get("file_name") or metadata.get("file_name")
            metadata["session_id"] = row.get("session_id") or session_id
            metadata["similarity"] = row.get("similarity")
            documents.append(
                Document(page_content=row.get("content") or "", metadata=metadata)
            )
        return documents
    except Exception as exc:
        LOGGER.warning("RPC 검색 실패, 대체 검색 사용: %s", exc)

    try:
        result = (
            supabase.table("vector_documents")
            .select("content, metadata, file_name, embedding")
            .eq("session_id", session_id)
            .execute()
        )
        rows = result.data or []
        scored: list[tuple[float, Document]] = []
        for row in rows:
            emb = row.get("embedding")
            if not emb or isinstance(emb, str):
                continue
            score = sum(float(a) * float(b) for a, b in zip(query_embedding, emb))
            metadata = row.get("metadata") or {}
            if isinstance(metadata, str):
                metadata = {"raw": metadata}
            metadata["file_name"] = row.get("file_name")
            scored.append(
                (
                    score,
                    Document(page_content=row.get("content") or "", metadata=metadata),
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]
    except Exception as fallback_exc:
        LOGGER.error("대체 검색도 실패: %s", fallback_exc)
        return []


# ──────────────────────────────────────────────
# 답변 생성 (스트림)
# ──────────────────────────────────────────────
def generate_direct_llm_answer(
    llm: Any,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    memory_context = format_memory_context(conversation_memory)
    messages = [
        SystemMessage(content=DIRECT_LLM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"현재 질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_rag_answer(
    llm: Any,
    user_query: str,
    supabase: Client,
    session_id: str,
    user_id: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    docs = retrieve_documents(supabase, session_id, user_id, user_query, k=10)
    context = "\n\n".join(doc.page_content for doc in docs) if docs else "(관련 문서 없음)"
    memory_context = format_memory_context(conversation_memory)

    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"참고 문서:\n{context}\n\n"
                f"질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def update_conversation_memory(
    user_query: str,
    assistant_answer: str,
    conversation_memory: list[dict[str, str]],
) -> None:
    conversation_memory.append({"role": "user", "content": user_query})
    conversation_memory.append({"role": "assistant", "content": assistant_answer})
    if len(conversation_memory) > 50:
        del conversation_memory[:-50]


# ──────────────────────────────────────────────
# 세션 저장 / 로드 / 자동저장
# ──────────────────────────────────────────────
def auto_save_current_session(supabase: Client, user_id: str) -> str | None:
    session_id = st.session_state.current_session_id
    chat_history = st.session_state.chat_history

    title = st.session_state.session_title or "새 세션"
    if len(chat_history) >= 2 and not st.session_state.get("title_generated"):
        first_q = next((m["content"] for m in chat_history if m["role"] == "user"), "")
        first_a = next(
            (m["content"] for m in chat_history if m["role"] == "assistant"), ""
        )
        if first_q and first_a:
            title = generate_session_title(first_q, first_a)
            st.session_state.session_title = title
            st.session_state.title_generated = True

    if not ensure_session_row(supabase, session_id, user_id, title=title):
        return "세션 자동 저장에 실패했습니다."
    update_session_title(supabase, session_id, user_id, title)
    if not replace_session_messages(supabase, session_id, user_id, chat_history):
        return "대화 자동 저장에 실패했습니다."
    return None


def save_session_as_new_insert(
    supabase: Client,
    user_id: str,
) -> tuple[str | None, str | None]:
    chat_history = st.session_state.chat_history
    if not chat_history:
        return None, "저장할 대화가 없습니다."

    first_q = next((m["content"] for m in chat_history if m["role"] == "user"), "")
    first_a = next((m["content"] for m in chat_history if m["role"] == "assistant"), "")
    if not first_q or not first_a:
        return None, "첫 질문과 답변이 있어야 세션을 저장할 수 있습니다."

    title = generate_session_title(first_q, first_a)
    new_session_id = str(uuid.uuid4())
    source_session_id = st.session_state.current_session_id

    try:
        supabase.table("chat_sessions").insert(
            {"id": new_session_id, "user_id": user_id, "title": title}
        ).execute()
    except Exception as exc:
        LOGGER.error("세션 INSERT 실패: %s", exc)
        return None, f"세션 저장 실패: {exc}"

    if not replace_session_messages(supabase, new_session_id, user_id, chat_history):
        return None, "메시지 저장에 실패했습니다."

    ensure_session_row(
        supabase,
        source_session_id,
        user_id,
        title=st.session_state.session_title or "새 세션",
    )
    if not copy_vector_documents(supabase, source_session_id, new_session_id):
        return None, "벡터 DB 복제에 실패했습니다."

    st.session_state.current_session_id = new_session_id
    st.session_state.session_title = title
    st.session_state.title_generated = True
    st.session_state.processed_files = fetch_vector_file_names(supabase, new_session_id)
    st.session_state.has_vectors = count_vector_docs(supabase, new_session_id) > 0
    st.session_state.loaded_session_label = f"{title} ({new_session_id[:8]})"
    return title, None


def apply_loaded_session(
    supabase: Client,
    session_id: str,
    user_id: str,
    title: str,
) -> None:
    if not session_belongs_to_user(supabase, session_id, user_id):
        st.sidebar.error("해당 세션에 접근할 수 없습니다.")
        return

    messages = load_session_messages(supabase, session_id, user_id)
    st.session_state.current_session_id = session_id
    st.session_state.session_title = title
    st.session_state.title_generated = title != "새 세션"
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]
    st.session_state.processed_files = fetch_vector_file_names(supabase, session_id)
    st.session_state.has_vectors = count_vector_docs(supabase, session_id) > 0
    st.session_state.loaded_session_label = f"{title} ({session_id[:8]})"


def reset_screen_state() -> None:
    st.session_state.current_session_id = str(uuid.uuid4())
    st.session_state.session_title = "새 세션"
    st.session_state.title_generated = False
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_files = []
    st.session_state.has_vectors = False
    st.session_state.loaded_session_label = "(새 세션)"
    st.session_state.pending_load_session_id = None


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.9rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.6rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.35rem !important; }

        div[data-testid="stChatMessage"] {
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.75rem;
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatInput"] textarea {
            font-size: 1.2rem !important;
        }

        div[data-testid="stChatMessage"][data-testid*="user"] {
            background-color: rgba(31, 119, 180, 0.08);
        }

        div[data-testid="stChatMessage"][data-testid*="assistant"] {
            background-color: rgba(255, 215, 0, 0.08);
        }

        div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
        }

        div.stButton > button:hover {
            background-color: #ff85c1 !important;
            color: white !important;
        }

        .ena-header-title {
            text-align: center !important;
            font-size: 2.4rem !important;
            line-height: 1.15 !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 1rem 0 !important;
        }

        .ena-header-title .ena-blue {
            color: #1f77b4 !important;
            font-size: 2.4rem !important;
        }

        .ena-header-title .ena-gold {
            color: #ffd700 !important;
            font-size: 2.4rem !important;
        }

        .ena-auth-box {
            max-width: 420px;
            margin: 2rem auto;
            padding: 1.5rem;
            border-radius: 12px;
            background: rgba(31, 119, 180, 0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    left_col, center_col, right_col = st.columns([1, 2, 1])

    with left_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("## 📚")

    with center_col:
        st.markdown(
            """
            <div class="ena-header-title">
                <span class="ena-blue">ENA</span>
                <span class="ena-gold"> RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.empty()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "authenticated": False,
        "user_id": None,
        "login_id": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_files": [],
        "has_vectors": False,
        "current_session_id": str(uuid.uuid4()),
        "session_title": "새 세션",
        "title_generated": False,
        "loaded_session_label": "(새 세션)",
        "pending_load_session_id": None,
        "initialized": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_auth_page(supabase: Client | None) -> None:
    st.markdown('<div class="ena-auth-box">', unsafe_allow_html=True)
    st.subheader("로그인 / 회원가입")
    st.caption("Supabase Auth가 아닌 `user` 테이블로 계정을 관리합니다.")

    if supabase is None:
        st.error("Supabase 연결이 필요합니다. 환경변수/시크릿을 확인해 주세요.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    tab_login, tab_register = st.tabs(["로그인", "회원가입"])

    with tab_login:
        login_id = st.text_input("아이디", key="login_login_id")
        password = st.text_input("비밀번호", type="password", key="login_password")
        if st.button("로그인", width="stretch", key="btn_login"):
            user, err = authenticate_user(supabase, login_id, password)
            if err:
                st.error(err)
            elif user:
                set_logged_in_user(user)
                st.success(f"{user['login_id']}님, 환영합니다!")
                st.rerun()

    with tab_register:
        reg_id = st.text_input("아이디", key="reg_login_id")
        reg_pw = st.text_input(
            "비밀번호",
            type="password",
            key="reg_password",
            help="비밀번호는 8글자 이상이어야 합니다.",
        )
        st.caption("※ 비밀번호는 8글자 이상으로 설정해 주세요.")
        reg_pw2 = st.text_input("비밀번호 확인", type="password", key="reg_password2")
        if st.button("회원가입", width="stretch", key="btn_register"):
            if reg_pw != reg_pw2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            else:
                ok, message = register_user(supabase, reg_id, reg_pw)
                if ok:
                    st.success(message)
                else:
                    st.error(message)

    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        role = "user" if message["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])


def render_sidebar(supabase: Client | None, user_id: str) -> str:
    st.sidebar.header("⚙️ 설정")
    st.sidebar.text(f"로그인: {st.session_state.login_id}")
    if st.sidebar.button("로그아웃", width="stretch"):
        logout_user()
        st.rerun()

    st.sidebar.radio("LLM 모델 선택", [MODEL_NAME], index=0)

    rag_option = st.sidebar.radio(
        "RAG (PDF 검색) 선택",
        ["사용 안 함", "RAG 사용"],
        index=0,
    )

    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.sidebar.button("파일 처리하기"):
        if supabase is None:
            st.sidebar.error("Supabase 연결이 필요합니다.")
        elif not uploaded_files:
            st.sidebar.warning("업로드할 PDF 파일을 선택해 주세요.")
        else:
            with st.sidebar.spinner("PDF 파일을 처리하는 중..."):
                processed_names, error_message = process_pdf_files_to_supabase(
                    uploaded_files,
                    supabase,
                    st.session_state.current_session_id,
                    user_id,
                )
            if error_message:
                st.sidebar.error(error_message)
            else:
                st.sidebar.success(
                    f"{len(processed_names)}개 PDF 파일 처리가 완료되었습니다."
                )
                auto_err = auto_save_current_session(supabase, user_id)
                if auto_err:
                    st.sidebar.warning(auto_err)
                else:
                    st.sidebar.info("세션이 자동 저장되었습니다.")

    if st.session_state.processed_files:
        st.sidebar.write("처리된 파일:")
        for file_name in st.session_state.processed_files:
            st.sidebar.write(f"- {file_name}")

    st.sidebar.subheader("📂 세션 관리")

    session_options: dict[str, str | None] = {"(새 세션)": None}
    sessions: list[dict[str, Any]] = []
    if supabase is not None:
        sessions = fetch_sessions(supabase, user_id)
        for row in sessions:
            label = f"{row.get('title') or '제목 없음'} ({str(row['id'])[:8]})"
            session_options[label] = row["id"]

    labels = list(session_options.keys())
    current_label = st.session_state.loaded_session_label
    if current_label not in labels:
        current_label = "(새 세션)"
        st.session_state.loaded_session_label = current_label

    selected_label = st.sidebar.selectbox(
        "세션 선택",
        labels,
        index=labels.index(current_label),
    )
    selected_session_id = session_options[selected_label]

    if (
        selected_label != st.session_state.loaded_session_label
        and selected_session_id is not None
        and supabase is not None
    ):
        title = selected_label.rsplit(" (", 1)[0]
        apply_loaded_session(supabase, selected_session_id, user_id, title)
        st.rerun()

    if selected_label == "(새 세션)" and st.session_state.loaded_session_label != "(새 세션)":
        reset_screen_state()
        st.rerun()

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("세션저장", width="stretch"):
            if supabase is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                with st.spinner("세션을 저장하는 중..."):
                    title, err = save_session_as_new_insert(supabase, user_id)
                if err:
                    st.sidebar.error(err)
                else:
                    st.sidebar.success(f"세션이 저장되었습니다: {title}")
                    st.rerun()

    with col2:
        if st.button("세션로드", width="stretch"):
            if supabase is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            elif selected_session_id is None:
                st.sidebar.warning("로드할 세션을 선택해 주세요.")
            else:
                title = selected_label.rsplit(" (", 1)[0]
                apply_loaded_session(supabase, selected_session_id, user_id, title)
                st.sidebar.success(f"세션을 불러왔습니다: {title}")
                st.rerun()

    col3, col4 = st.sidebar.columns(2)
    with col3:
        if st.button("세션삭제", width="stretch"):
            if supabase is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                target_id = selected_session_id or st.session_state.current_session_id
                if selected_session_id is None and not any(
                    s["id"] == st.session_state.current_session_id for s in sessions
                ):
                    st.sidebar.warning("삭제할 저장된 세션이 없습니다.")
                elif delete_session(supabase, target_id, user_id):
                    st.sidebar.success("세션이 삭제되었습니다.")
                    reset_screen_state()
                    st.rerun()
                else:
                    st.sidebar.error("세션 삭제에 실패했습니다.")

    with col4:
        if st.button("화면초기화", width="stretch"):
            reset_screen_state()
            st.sidebar.info("화면을 초기화했습니다.")
            st.rerun()

    if st.sidebar.button("vectordb", width="stretch"):
        if supabase is None:
            st.sidebar.error("Supabase 연결이 필요합니다.")
        elif not session_belongs_to_user(
            supabase, st.session_state.current_session_id, user_id
        ) and not st.session_state.has_vectors:
            # 아직 DB에 없는 신규 작업 세션은 로컬 상태 기준
            files = st.session_state.processed_files
            if files:
                st.sidebar.write("현재 Vector DB 파일:")
                for name in files:
                    st.sidebar.write(f"- {name}")
            else:
                st.sidebar.info("현재 세션의 Vector DB에 파일이 없습니다.")
        else:
            files = fetch_vector_file_names(
                supabase, st.session_state.current_session_id
            )
            if files:
                st.sidebar.write("현재 Vector DB 파일:")
                for name in files:
                    st.sidebar.write(f"- {name}")
            else:
                st.sidebar.info("현재 세션의 Vector DB에 파일이 없습니다.")

    st.sidebar.subheader("현재 설정")
    st.sidebar.text(f"모델: {MODEL_NAME}")
    st.sidebar.text(f"RAG: {rag_option}")
    st.sidebar.text(f"세션: {st.session_state.session_title}")
    st.sidebar.text(f"처리된 파일 수: {len(st.session_state.processed_files)}")
    st.sidebar.text(f"대화 기록 수: {len(st.session_state.chat_history)}")
    st.sidebar.text(f"벡터 문서: {'있음' if st.session_state.has_vectors else '없음'}")

    return rag_option


def handle_user_input(
    user_query: str,
    rag_option: str,
    supabase: Client | None,
    user_id: str,
) -> None:
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.markdown(user_query)

    key_msg = missing_keys_message()
    if key_msg and ((rag_option == "RAG 사용") or (not OPENAI_API_KEY)):
        error_message = (
            f"⚠️ {key_msg}\n\n"
            "필요한 API 키를 설정한 뒤 다시 시도해 주세요."
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": error_message}
        )
        update_conversation_memory(
            user_query, error_message, st.session_state.conversation_memory
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            if not OPENAI_API_KEY:
                raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다.")

            llm = get_llm()

            if rag_option == "RAG 사용":
                if supabase is None:
                    warning_message = "⚠️ Supabase 연결이 없어 RAG를 사용할 수 없습니다."
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": warning_message}
                    )
                    update_conversation_memory(
                        user_query, warning_message, st.session_state.conversation_memory
                    )
                    placeholder.warning(warning_message)
                    return

                if not st.session_state.has_vectors:
                    warning_message = (
                        "⚠️ RAG를 사용하려면 먼저 PDF 파일을 업로드하고 "
                        "'파일 처리하기' 버튼을 눌러 주세요."
                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": warning_message}
                    )
                    update_conversation_memory(
                        user_query, warning_message, st.session_state.conversation_memory
                    )
                    placeholder.warning(warning_message)
                    return

                final_answer = generate_rag_answer(
                    llm=llm,
                    user_query=user_query,
                    supabase=supabase,
                    session_id=st.session_state.current_session_id,
                    user_id=user_id,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )
            else:
                final_answer = generate_direct_llm_answer(
                    llm=llm,
                    user_query=user_query,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )

            st.session_state.chat_history.append(
                {"role": "assistant", "content": final_answer}
            )
            update_conversation_memory(
                user_query, final_answer, st.session_state.conversation_memory
            )

            if supabase is not None:
                auto_err = auto_save_current_session(supabase, user_id)
                if auto_err:
                    LOGGER.warning(auto_err)

        except Exception as exc:
            LOGGER.error("답변 생성 중 오류: %s", exc)
            friendly_message = (
                "답변 생성 중 오류가 발생했습니다. "
                "잠시 후 다시 시도해 주세요."
            )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": friendly_message}
            )
            update_conversation_memory(
                user_query, friendly_message, st.session_state.conversation_memory
            )
            placeholder.error(friendly_message)


def main() -> None:
    st.set_page_config(
        page_title=CHATBOT_NAME,
        page_icon="📚",
        layout="wide",
    )

    refresh_api_keys()
    inject_custom_css()
    init_session_state()
    render_header()

    key_msg = missing_keys_message()
    supabase = get_supabase_client() if not key_msg else None

    if key_msg:
        st.warning(
            f"{key_msg}\n\n"
            "로컬: KTENA/.env 또는 Streamlit Cloud Secrets에 키를 설정해 주세요."
        )

    if not st.session_state.authenticated or not st.session_state.user_id:
        render_auth_page(supabase)
        return

    user_id = st.session_state.user_id
    rag_option = render_sidebar(supabase, user_id)
    render_chat_history()

    user_query = st.chat_input("메시지를 입력하세요...")
    if user_query:
        handle_user_input(user_query, rag_option, supabase, user_id)


if __name__ == "__main__":
    main()
